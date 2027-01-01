"""Portfolio metrics extraction, return-series/audit artifact writing, and formatting."""

from __future__ import annotations

from collections import Counter
from contextlib import suppress
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from backtest_and_analysis.execution_record.metrics import compute_record_metrics, resolve_session_date
from utils.contracts.execution_result import RATIO_KEYS, comparable_ratio, ratio_status
from utils.contracts.execution_record import (
    BackendId,
    ExecutionRecordError,
    RECORD_METADATA_FILENAME,
    TABLE_SCHEMAS,
    empty_cashflows_table,
    read_execution_record,
    write_execution_record,
)
from utils.data_store import binding_contract, publish_outputs
from utils.local_outputs import write_json
from utils.session_calendar import CalendarCoverageError, SessionCalendar, calendar_annual_periods
from utils.time_axis import BarSchedule, Frequency


EXPERIMENT_SEMANTICS_VERSION = 3


def resolve_return_series_frequency(
    frequency: Any,
    *,
    slot: Optional[Any] = None,
    index: Optional[pd.DatetimeIndex] = None,
) -> str:
    """Resolve canonical return-series artifact frequency (``'daily'`` for 1d)."""
    raw_freq = str(frequency).strip() if frequency is not None else ""
    parsed = Frequency.parse(raw_freq) if raw_freq else Frequency(None)
    if parsed.is_valid and parsed.canonical is not None and parsed.canonical != "1d":
        return parsed.canonical

    def _slot_bar_feed_frequency() -> Optional[str]:
        if slot is None:
            return None
        bar_feed = getattr(slot, "bar_feed", None)
        if bar_feed is None:
            return None
        candidates = [getattr(bar_feed, "frequency", None)]
        options = getattr(bar_feed, "options", None)
        if isinstance(options, dict):
            candidates.append(options.get("frequency"))
        for candidate in candidates:
            if candidate is None:
                continue
            cand_freq = (
                candidate
                if isinstance(candidate, Frequency)
                else Frequency.parse(str(candidate).strip())
            )
            if cand_freq.is_valid and cand_freq.canonical is not None:
                return "daily" if cand_freq.canonical == "1d" else cand_freq.canonical
        return None

    slot_freq = _slot_bar_feed_frequency()
    if index is None:
        return slot_freq or "daily"

    dt_index = pd.DatetimeIndex(index)
    if dt_index.empty:
        return slot_freq or "daily"

    if dt_index.equals(dt_index.normalize()):
        return "daily"

    cal = getattr(slot, "calendar", None) if slot is not None else None
    if cal is not None and hasattr(cal, "bar_grid") and dt_index.tz is not None:
        try:
            utc_idx = dt_index.tz_convert("UTC")
            grid = cal.bar_grid(
                "1d",
                (utc_idx.min() - pd.Timedelta(days=1)).date().isoformat(),
                (utc_idx.max() + pd.Timedelta(days=1)).date().isoformat(),
            )
            grid_ts = pd.DatetimeIndex(pd.to_datetime(grid["timestamp_utc"], utc=True))
            if utc_idx.isin(grid_ts).all():
                return "daily"
        except Exception:
            pass

    if len(dt_index) >= 3:
        inferred = pd.infer_freq(dt_index)
        if inferred:
            normalized_inferred = inferred.strip()
            alias_map = {"h": "1h", "H": "1h", "min": "1min", "T": "1min"}
            normalized_inferred = alias_map.get(
                normalized_inferred,
                normalized_inferred[:-1] + "min"
                if normalized_inferred.endswith("T")
                else normalized_inferred.lower(),
            )
            inferred_freq = Frequency.parse(normalized_inferred)
            if (
                inferred_freq.is_valid
                and inferred_freq.kind == "intraday"
                and inferred_freq.canonical is not None
            ):
                return inferred_freq.canonical
    if len(dt_index) >= 2:
        deltas = dt_index.to_series().diff().dropna()
        pos_deltas = deltas[deltas > pd.Timedelta(0)]
        if not pos_deltas.empty:
            min_delta = pos_deltas.min()
            has_intraday_spacing = bool(
                dt_index.normalize().duplicated().any()
                or min_delta <= pd.Timedelta(hours=4)
            )
            if (
                has_intraday_spacing
                and pd.Timedelta(minutes=1) <= min_delta < pd.Timedelta(hours=20)
                and min_delta % pd.Timedelta(minutes=1) == pd.Timedelta(0)
            ):
                minutes = int(min_delta // pd.Timedelta(minutes=1))
                delta_freq = Frequency.parse(f"{minutes}min")
                if delta_freq.is_valid and delta_freq.canonical is not None:
                    return delta_freq.canonical

    if slot_freq is not None and not dt_index.normalize().is_unique:
        return slot_freq
    if len(dt_index) == 1 and slot_freq is not None:
        return slot_freq

    return "daily"


def _resolve_orders_frame(
    runner: Any,
    portfolio: Any,
    orders_frame: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Return ``portfolio.orders.records_readable`` once per portfolio on ``runner``."""
    if orders_frame is not None:
        return orders_frame
    cached = getattr(runner, "_cached_orders_frame", None)
    if (
        isinstance(cached, tuple)
        and len(cached) == 2
        and cached[0] is portfolio
        and cached[1] is not None
    ):
        return cached[1]
    frame = portfolio.orders.records_readable
    if runner is not None:
        try:
            setattr(runner, "_cached_orders_frame", (portfolio, frame))
        except Exception:
            pass
    return frame


def _compute_annual_returns(portfolio: Any, runner: Any = None) -> pd.Series:
    """Compound by trading session year, independently of the annualization factor."""
    if hasattr(portfolio, "lots_history") or not hasattr(portfolio, "returns"):
        return portfolio.annual_returns()
    returns = portfolio.returns()
    if isinstance(returns, pd.DataFrame):
        if returns.empty:
            return pd.Series(dtype=float)
        series = returns.iloc[:, 0] if returns.shape[1] == 1 else returns.mean(axis=1)
    else:
        series = pd.Series(returns)
    if series.empty:
        return pd.Series(dtype=float)
    dates = pd.DatetimeIndex(series.index)
    slot = getattr(runner, "slot", None) or getattr(getattr(runner, "_slot_provider", None), "_auto_slot", None)
    calendar = getattr(slot, "calendar", None)
    frequency = _resolve_declared_record_frequency(runner)
    if dates.tz is not None and frequency and hasattr(calendar, "session_at"):
        utc = dates.tz_convert("UTC")
        if Frequency.parse(frequency).kind == "intraday" and hasattr(calendar, "session_dates_at"):
            dates = pd.DatetimeIndex(calendar.session_dates_at(utc))
            if dates.hasnans:
                raise ValueError("Return bar outside declared trading sessions")
        else:
            dates = pd.DatetimeIndex([
                resolve_session_date(calendar, ts, bar_frequency=frequency) for ts in utc
            ])
    numeric = pd.to_numeric(series, errors="coerce")
    return (1.0 + numeric).groupby(dates.year).prod() - 1.0


def _max_drawdown(portfolio: Any) -> float:
    if hasattr(portfolio, "lots_history") or not hasattr(portfolio, "returns"):
        return portfolio.max_drawdown()
    returns = portfolio.returns()
    if isinstance(returns, pd.DataFrame):
        returns = returns.iloc[:, 0]
    returns = pd.Series(returns)
    # The native peak already covers initial NAV unless the first fill lost money.
    if returns.empty or returns.iloc[0] >= 0:
        return portfolio.max_drawdown()
    nav = (1.0 + returns).cumprod()
    return (nav / nav.cummax().clip(lower=1.0) - 1.0).min()


def compute_turnover_metrics(
    runner: Any,
    portfolio: Any,
    exposure_by_date: Optional[Dict[Any, float]],
    *,
    orders_frame: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Best-effort annualized one-way turnover + average exposure diagnostics."""
    metrics: Dict[str, Any] = {
        "annual_turnover": None,
        "avg_holding_count": None,
        "max_holding_count": None,
        "holding_count_violation_days": 0,
        "max_excess_holding_notional": 0.0,
        "holding_count_violation_dates": [],
        "holding_count_violation_details": [],
        "avg_exposure": None,
    }
    resolved_orders: Optional[pd.DataFrame] = None
    try:
        resolved_orders = _resolve_orders_frame(runner, portfolio, orders_frame)
        traded_value = float(
            (resolved_orders["Size"] * resolved_orders["Price"]).abs().sum()
        )
        value_series = portfolio.value()
        if isinstance(value_series, pd.DataFrame):
            value_series = value_series.mean(axis=1)
        avg_value = float(value_series.mean())
        n_bars = int(len(value_series))
        _, _, bars_per_year = runner._slot_provider.annualization_spec(
            runner.price_db_conn, runner.price_db_path
        )
        years = max(n_bars / bars_per_year, 1e-9)
        if avg_value > 0:
            # buys ~= sells, so half of total traded value approximates one-way turnover
            metrics["annual_turnover"] = traded_value / avg_value / years / 2.0
    except Exception as e:
        runner.logger.debug(f"[Overlay] turnover metric failed: {e}")
    try:
        assets = portfolio.asset_value(group_by=False)
        if isinstance(assets, pd.DataFrame):
            daily_count = (assets.abs() > 1e-9).sum(axis=1)
            active = daily_count[daily_count > 0]
            metrics["avg_holding_count"] = (
                float(active.mean()) if len(active) else 0.0
            )
            metrics["max_holding_count"] = (
                int(daily_count.max()) if len(daily_count) else 0
            )
            if runner.top_k is not None and not getattr(runner, "all_equal_weight", False):
                cap = max(0, int(runner.top_k) * (2 if runner.allow_short else 1))
                violations = daily_count[daily_count > cap]
                metrics["holding_count_violation_days"] = int(len(violations))
                metrics["holding_count_violation_dates"] = [
                    pd.Timestamp(value).strftime("%Y-%m-%d")
                    for value in violations.index[:20]
                ]
                if len(violations):
                    excess_values = assets.abs().apply(
                        lambda row: float(
                            row.sort_values(ascending=False).iloc[cap:].sum()
                        ),
                        axis=1,
                    )
                    metrics["max_excess_holding_notional"] = float(
                        excess_values.loc[violations.index].max()
                    )
                    details: List[Dict[str, Any]] = []
                    for violation_date in violations.index[:3]:
                        values = assets.loc[violation_date].abs()
                        values = values[values > 1e-9].sort_values(ascending=False)
                        excess_names = list(values.index[cap:])
                        order_history: List[Dict[str, Any]] = []
                        if resolved_orders is not None and not resolved_orders.empty:
                            for excess_name in excess_names:
                                normalized_name = (
                                    excess_name[-1]
                                    if isinstance(excess_name, tuple)
                                    else excess_name
                                )
                                column_labels = {
                                    str(excess_name),
                                    str(normalized_name),
                                }
                                matching = resolved_orders[
                                    resolved_orders["Column"]
                                    .astype(str)
                                    .isin(column_labels)
                                    & (
                                        pd.to_datetime(resolved_orders["Timestamp"])
                                        <= pd.Timestamp(violation_date)
                                    )
                                ].tail(5)
                                for record in matching.to_dict(orient="records"):
                                    order_history.append(
                                        {
                                            str(key): (
                                                pd.Timestamp(value).strftime(
                                                    "%Y-%m-%d"
                                                )
                                                if isinstance(value, pd.Timestamp)
                                                else value
                                            )
                                            for key, value in record.items()
                                        }
                                    )
                        details.append(
                            {
                                "date": pd.Timestamp(violation_date).strftime(
                                    "%Y-%m-%d"
                                ),
                                "holdings": {
                                    str(stock): float(value)
                                    for stock, value in values.items()
                                },
                                "excess_names": [
                                    str(stock) for stock in excess_names
                                ],
                                "excess_order_history": order_history,
                            }
                        )
                    metrics["holding_count_violation_details"] = details
    except Exception as e:
        runner.logger.debug(f"[Overlay] holding-count metric failed: {e}")
    if exposure_by_date:
        values = [float(v) for v in exposure_by_date.values()]
        if values:
            metrics["avg_exposure"] = float(np.mean(values))
    elif runner.overlay_active:
        metrics["avg_exposure"] = 1.0
    return metrics


def _extract_ratios(portfolio: Any, freq: Any, year_freq: Any, max_dd: float, annual_ret: float) -> dict:
    basis = {"freq": str(freq), "year_freq": str(year_freq)}
    n_obs = 0
    try:
        returns = portfolio.returns()
        if isinstance(returns, pd.DataFrame):
            returns = returns.iloc[:, 0]
        returns = np.asarray(returns, dtype=float)
        observed = returns[np.isfinite(returns)]
        n_obs = len(observed)
        input_error = "non_finite_returns" if np.isinf(returns).any() else None
    except Exception as exc:
        input_error = type(exc).__name__

    values = {}
    statuses = {}
    for key in RATIO_KEYS:
        value = None
        if input_error:
            status, reason = "error", input_error
        elif not n_obs and len(returns):
            status, reason = "undefined", "all_returns_missing"
        elif n_obs < (1 if key == "calmar_ratio" else 2):
            status, reason = "insufficient_sample", "too_few_returns"
        elif key == "calmar_ratio" and np.isnan(annual_ret) and getattr(portfolio, "has_nonpositive_nav", False):
            status, reason = "undefined", "nonpositive_futures_nav"
        elif key == "sharpe_ratio" and np.all(observed == observed[0]):
            status, reason = "undefined", "zero_volatility"
        else:
            try:
                if key == "calmar_ratio" and max_dd < 0:
                    raw = annual_ret / abs(max_dd)
                else:
                    raw = getattr(portfolio, key)(year_freq=year_freq)
                if isinstance(raw, pd.Series):
                    raw = raw.iloc[0] if len(raw) else np.nan
                if np.isfinite(raw):
                    value = float(raw)
                    status, reason = "valid", None
                elif key == "calmar_ratio" and max_dd == 0:
                    status, reason = "undefined", "zero_drawdown"
                elif key == "sortino_ratio" and np.all(observed >= 0):
                    status, reason = "undefined", "zero_downside_deviation"
                else:
                    status, reason = "undefined", "non_finite_ratio"
            except Exception as exc:
                status, reason = "error", type(exc).__name__
        statuses[key] = {"status": status, "reason": reason, "n_obs": n_obs, "basis": basis}
        values[key] = value
    return {**values, "metric_status": statuses}


def extract_results(
    runner: Any,
    portfolio: Any,
    exposure_by_date: Optional[Dict[Any, float]] = None,
    *,
    orders_frame: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Extract performance metrics from a VectorBT portfolio."""

    def _scalar(val: Any, default: float = 0.0) -> float:
        if isinstance(val, pd.Series):
            val = val.iloc[0] if len(val) > 0 else default
        return float(val) if not pd.isna(val) else default

    try:
        freq, year_freq = runner._vbt_freq_and_year_freq(
            pd.DatetimeIndex(portfolio.wrapper.index)
        )
        total_ret = _scalar(portfolio.total_return())
        annual_ret = _scalar(portfolio.annualized_return(year_freq=year_freq), default=np.nan)
        max_dd = _scalar(_max_drawdown(portfolio))
        ratios = _extract_ratios(portfolio, freq, year_freq, max_dd, annual_ret)
        for key, detail in ratios["metric_status"].items():
            if detail["status"] == "error":
                return {**ratios, "error": f"{key}: {detail['reason']}", "portfolio": portfolio}

        annual_rets: Dict[int, Optional[float]] = {}
        try:
            ar = _compute_annual_returns(portfolio, runner)
            if isinstance(ar, pd.Series) and not ar.empty:
                for k, v in ar.items():
                    year = k.year if hasattr(k, "year") else int(k)
                    annual_rets[year] = None if pd.isna(v) or not np.isfinite(v) else float(v)
            else:
                runner.logger.warning(
                    f"[VectorBT] annual_returns() returned empty: type={type(ar)}, value={ar}"
                )
        except Exception as e:
            runner.logger.warning(f"[VectorBT] annual_returns() failed: {e}")

        trade_count = 0
        win_rate = 0.0
        try:
            trades = portfolio.trades
            tc = trades.count() if hasattr(trades, "count") else 0
            wr = trades.win_rate() if hasattr(trades, "win_rate") else 0.0
            trade_count = int(_scalar(tc, default=0))
            win_rate = _scalar(wr)
        except Exception:
            pass

        return_series_artifact = runner._write_return_series_artifact(portfolio)
        execution_record_path, record_metrics = write_execution_record_artifact(
            runner,
            portfolio,
            orders_frame=orders_frame,
            return_series_artifact=return_series_artifact,
        )

        results = {
            "annual_return": annual_ret if np.isfinite(annual_ret) else None,
            "total_return": float(total_ret),
            **ratios,
            "max_drawdown": float(max_dd),
            "win_rate": float(win_rate),
            "trade_count": trade_count,
            "annual_returns": annual_rets,
            "portfolio": portfolio,
            "top_pct": runner.top_pct,
            "top_k": runner.top_k,
            "return_series_artifact": return_series_artifact,
        }
        if execution_record_path is not None:
            results["execution_record_path"] = execution_record_path
        if record_metrics is not None:
            results["record_metrics"] = record_metrics
        turnover_metrics = (
            runner._compute_turnover_metrics(portfolio, exposure_by_date)
            if orders_frame is None
            else runner._compute_turnover_metrics(
                portfolio, exposure_by_date, orders_frame=orders_frame
            )
        )
        results.update(runner._slot_provider.market_db_identity | turnover_metrics)
        if runner.overlay_active:
            results["overlay"] = runner._overlay_summary(runner.overlay)
        return results

    except FileExistsError:
        raise
    except Exception as e:
        runner.logger.error(f"[VectorBT] Failed to extract results: {e}")
        return {
            "error": str(e),
            "portfolio": portfolio,
        }


def _decision_nav_and_weights(
    dates: pd.DatetimeIndex, values: np.ndarray, decision_values: Any
) -> Tuple[np.ndarray, np.ndarray]:
    """Divide target values by pre-trade decision NAV (shared with audit CSV)."""
    nav = pd.Series(dates).map(decision_values).to_numpy(float, na_value=np.nan)
    denom = np.where(np.isfinite(nav) & (nav > 0), nav, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        return nav, values / (denom[:, None] if values.ndim == 2 else denom)


def write_portfolio_audit_artifacts(
    runner: Any,
    *,
    portfolio: Any,
    target_values: pd.DataFrame,
    orders_frame: Optional[pd.DataFrame] = None,
) -> Optional[Dict[str, Any]]:
    """Export the order instructions, fills, and realized daily book."""
    if (
        not getattr(runner, "portfolio_audit_enabled", False)
        or not runner.diagnostics_output_dir
        or not runner.return_series_trial_id
    ):
        return None
    try:
        safe_trial_id = "".join(
            ch if ch.isalnum() or ch in {"-", "_", "."} else "_"
            for ch in str(runner.return_series_trial_id)
        ).strip("._") or "trial"
        output_dir = runner.diagnostics_output_dir / "portfolio_audit"
        output_dir.mkdir(parents=True, exist_ok=True)

        value = portfolio.value()
        if isinstance(value, pd.DataFrame):
            value = value.mean(axis=1)
        value = pd.Series(value)
        value.index = pd.to_datetime(value.index)

        tv_vals = target_values.to_numpy(dtype=float, na_value=np.nan, copy=False)
        req_rows, req_cols = np.nonzero(~np.isnan(tv_vals))
        tv_dates = pd.to_datetime(target_values.index)
        tv_cols = np.asarray(
            [str(c[-1] if isinstance(c, tuple) else c) for c in target_values.columns],
            dtype=object,
        )
        pv_by_row = pd.Series(tv_dates).map(value).to_numpy(dtype=float, na_value=np.nan, copy=False)
        target_vals_sparse = tv_vals[req_rows, req_cols]
        requested = pd.DataFrame(
            {
                "date": tv_dates.take(req_rows),
                "stock_code": tv_cols[req_cols],
                "target_value": target_vals_sparse,
                "portfolio_value": pv_by_row[req_rows],
            }
        )
        requested["target_weight"] = (
            requested["target_value"] / requested["portfolio_value"]
        )
        decision_values = target_values.attrs.get("decision_portfolio_values")
        if decision_values is not None:
            dec_by_row, dec_w_matrix = _decision_nav_and_weights(
                tv_dates, tv_vals, decision_values
            )
            requested["decision_portfolio_value"] = dec_by_row[req_rows]
            requested["decision_target_weight"] = dec_w_matrix[req_rows, req_cols]
        requested_path = output_dir / f"{safe_trial_id}.target_instructions.csv"
        requested.to_csv(requested_path, index=False)

        assets = portfolio.asset_value(group_by=False)
        if isinstance(assets, pd.Series):
            assets = assets.to_frame()
        asset_dates = pd.to_datetime(assets.index)
        asset_cols = np.asarray(
            [str(column[-1] if isinstance(column, tuple) else column) for column in assets.columns],
            dtype=object,
        )
        nav_vals = value.reindex(asset_dates).to_numpy(dtype=float, na_value=np.nan, copy=False)
        assets_vals = assets.to_numpy(dtype=float, na_value=np.nan, copy=False)
        with np.errstate(divide="ignore", invalid="ignore"):
            actual_vals = assets_vals / nav_vals[:, None]
        act_rows, act_cols = np.nonzero(
            ~np.isnan(actual_vals) & (np.abs(actual_vals) > 1e-12)
        )
        actual = pd.DataFrame(
            {
                "date": asset_dates.take(act_rows),
                "stock_code": asset_cols[act_cols],
                "actual_weight": actual_vals[act_rows, act_cols],
            }
        )
        actual_path = output_dir / f"{safe_trial_id}.actual_weights.csv"
        actual.to_csv(actual_path, index=False)

        orders = _resolve_orders_frame(runner, portfolio, orders_frame).copy()
        orders["stock_code"] = orders["Column"].map(
            lambda column: str(column[-1] if isinstance(column, tuple) else column)
        )
        orders["gross_notional"] = (
            pd.to_numeric(orders["Size"], errors="coerce")
            * pd.to_numeric(orders["Price"], errors="coerce")
        ).abs()
        orders["modeled_price_impact"] = orders["gross_notional"] * max(
            float(runner.slippage), 0.0
        )
        orders_path = output_dir / f"{safe_trial_id}.orders.csv"
        orders.to_csv(orders_path, index=False)
        logs = portfolio.logs.records_readable.copy()
        logs = logs[logs["Result Status"].isin(["Filled", "Rejected"])].copy()
        logs_path = output_dir / f"{safe_trial_id}.execution_logs.csv"
        logs.to_csv(logs_path, index=False)
        rejected = logs[logs["Result Status"] == "Rejected"].copy()
        rejected["unfilled_notional"] = (
            pd.to_numeric(rejected["Request Size"], errors="coerce")
            - (
                pd.to_numeric(rejected["Position"], errors="coerce")
                * pd.to_numeric(rejected["Val Price"], errors="coerce")
            )
        ).abs()
        status_counts = {
            str(status): int(count)
            for status, count in logs["Result Status"].value_counts().items()
        }
        mvo_path = output_dir / f"{safe_trial_id}.mvo_diagnostics.json"
        mvo_path.write_text(
            json.dumps(runner._mvo_diagnostics, ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )

        manifest = {
            "schema_version": "1.0",
            "target_semantics": "daily target-value instructions; NaN means hold",
            "actual_weight_semantics": "close-valued realized asset weight",
            "order_count": int(len(orders)),
            "execution_log_count": int(len(logs)),
            "unfilled_order_count": int(len(rejected)),
            "unfilled_notional": float(rejected["unfilled_notional"].sum()),
            "execution_status_counts": status_counts,
            "blocked_exit_events": int(
                runner._execution_diagnostics.get("blocked_exit_events", 0) or 0
            ),
            "slippage_rate": float(runner.slippage),
            "target_instructions_path": str(requested_path),
            "actual_weights_path": str(actual_path),
            "orders_path": str(orders_path),
            "execution_logs_path": str(logs_path),
            "mvo_diagnostics_path": str(mvo_path),
        }
        if decision_values is not None:
            manifest["decision_target_weight_semantics"] = (
                "target_value divided by the planner's pre-order NAV at execution prices"
            )
            manifest["decision_price_field"] = runner.effective_entry_price_field
        manifest_path = output_dir / f"{safe_trial_id}.manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        manifest["data_refs"] = publish_outputs({
            "backtest.requested_targets": requested_path,
            "backtest.actual_weights": actual_path,
            "backtest.orders": orders_path,
            "backtest.logs": logs_path,
            "meta.audit_manifest": manifest_path,
        })
        write_json(manifest_path, manifest)
        return {**manifest, "manifest_path": str(manifest_path)}
    except Exception as exc:
        runner.logger.warning(
            f"[VectorBT] portfolio audit artifact export failed: {exc}"
        )
        if binding_contract().get("output_db"):
            raise
        return None


def is_current_experiment(metadata: Any) -> bool:
    version = metadata.get("experiment_semantics_version") if isinstance(metadata, dict) else None
    return type(version) is int and version == EXPERIMENT_SEMANTICS_VERSION


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate experiment metadata field")
    return fields


def _reject_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def read_experiment_metadata(path: Path) -> dict:
    try:
        metadata = json.loads(
            path.read_bytes(), object_pairs_hook=_unique_fields, parse_constant=_reject_constant,
        )
    except ValueError as exc:
        raise FileExistsError(f"Invalid experiment metadata: {path}") from exc
    if not isinstance(metadata, dict):
        raise FileExistsError(f"Invalid experiment metadata: {path}")
    return metadata


def check_experiment_output(
    path: Path, *, embedded_index: bool = False, companions: tuple[Path, ...] = (),
) -> None:
    """Protect historical metadata and its companion files before writing either."""
    try:
        metadata = read_experiment_metadata(path)
    except FileNotFoundError:
        if any(companion.exists() for companion in companions):
            raise FileExistsError(f"Cannot verify experiment without metadata: {path}") from None
        return
    if embedded_index:
        if "experiment_semantics_version" in metadata and not is_current_experiment(metadata):
            raise FileExistsError(f"Cannot overwrite incompatible experiment metadata: {path}")
        metadata = metadata.get("index")
    if not is_current_experiment(metadata):
        raise FileExistsError(f"Cannot overwrite incompatible experiment metadata: {path}")
    syntheses = metadata.get("syntheses", {})
    if not isinstance(syntheses, dict) or not all(map(is_current_experiment, syntheses.values())):
        raise FileExistsError(f"Cannot overwrite incompatible synthesis evidence: {path}")


def write_return_series_artifact_body(
    runner: Any, portfolio: Any
) -> Optional[Dict[str, Any]]:
    """Write per-period portfolio returns as CSV plus metadata."""
    try:
        returns = portfolio.returns()
        if isinstance(returns, pd.DataFrame):
            if returns.empty:
                return None
            if returns.shape[1] == 1:
                series = returns.iloc[:, 0]
            else:
                series = returns.mean(axis=1)
        else:
            series = pd.Series(returns)

        series.index = pd.to_datetime(series.index)
        series = pd.to_numeric(series, errors="coerce").dropna()
        if series.empty:
            return None

        runner.return_series_output_dir.mkdir(parents=True, exist_ok=True)
        safe_trial_id = "".join(
            ch if ch.isalnum() or ch in {"-", "_", "."} else "_"
            for ch in str(runner.return_series_trial_id)
        ).strip("._")
        if not safe_trial_id:
            safe_trial_id = "trial"
        csv_path = runner.return_series_output_dir / f"{safe_trial_id}.csv"
        metadata_path = (
            runner.return_series_output_dir / f"{safe_trial_id}.metadata.json"
        )
        check_experiment_output(metadata_path, companions=(csv_path,))

        resolved_frequency = resolve_return_series_frequency(
            runner.frequency, slot=runner.slot, index=series.index
        )
        is_daily_series = bool(
            resolved_frequency == "daily"
            and series.index.tz is None
            and series.index.equals(series.index.normalize())
        )
        date_values = (
            series.index.strftime("%Y-%m-%d")
            if is_daily_series
            else [pd.Timestamp(ts).isoformat() for ts in series.index]
        )
        frame = pd.DataFrame(
            {
                "date": date_values,
                "net_return": series.astype(float).values,
            }
        )
        frame.to_csv(csv_path, index=False)
        sha256 = hashlib.sha256(csv_path.read_bytes()).hexdigest()

        metadata: Dict[str, Any] = {
            "schema_version": "1.0",
            "run_id": runner.return_series_metadata.get("run_id", ""),
            "trial_id": safe_trial_id,
            "selected_config_path": runner.return_series_metadata.get(
                "selected_config_path", ""
            ),
            "selection_mode": "top_pct" if runner.top_pct is not None else "top_k",
            "top_pct": runner.top_pct,
            "top_k": runner.top_k if runner.top_pct is None else None,
            "start_date": frame["date"].iloc[0],
            "end_date": frame["date"].iloc[-1],
            "row_count": int(len(frame)),
            "sha256": sha256,
            "created_at": datetime.now(timezone.utc)
            .isoformat()
            .replace("+00:00", "Z"),
            "producer": "factor_synthesis.vectorbt_adapter",
        }
        metadata.update(
            {
                key: value
                for key, value in runner.return_series_metadata.items()
                if key not in metadata and value is not None
            } | runner._slot_provider.market_db_identity
        )
        metadata["experiment_semantics_version"] = EXPERIMENT_SEMANTICS_VERSION
        write_json(metadata_path, metadata)

        refs = publish_outputs({"backtest.returns": csv_path})
        metadata["data_refs"] = refs
        write_json(metadata_path, metadata)
        refs = {**refs, **publish_outputs({"meta.return_metadata": metadata_path})}
        return {
            "data_refs": refs,
            "artifact_type": "algorithm_return_series",
            "format": "csv",
            "path": str(csv_path),
            "metadata_path": str(metadata_path),
            "trial_id": safe_trial_id,
            "selection_mode": metadata["selection_mode"],
            "top_pct": metadata["top_pct"],
            "top_k": metadata["top_k"],
            "frequency": resolved_frequency,
            "return_column": "net_return",
        }
    except FileExistsError:
        raise
    except Exception as exc:
        runner.logger.warning(
            f"[VectorBT] return series artifact export failed: {exc}"
        )
        if binding_contract().get("output_db"):
            raise
        return None


def _json_sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()


def _safe_trial_slug(trial_id: Any) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in str(trial_id)).strip("._") or "trial"


def _resolve_init_cash(runner: Any, portfolio: Any) -> float:
    raw = getattr(portfolio, "_init_cash", None)
    if raw is None:
        raw = getattr(portfolio, "init_cash", None)
    if isinstance(raw, pd.Series):
        raw = raw.iloc[0] if len(raw) else None
    elif isinstance(raw, np.ndarray):
        raw = raw.flat[0] if raw.size else None
    if raw is not None and not pd.isna(raw) and float(raw) > 0.0:
        return float(raw)
    runner_cash = getattr(runner, "init_cash", 100_000.0)
    return float(runner_cash) if runner_cash and float(runner_cash) > 0.0 else 100_000.0


def _daily_anchor_map(cal: SessionCalendar, start_d: str, end_d: str) -> Dict[str, pd.Timestamp]:
    grid = cal.bar_grid("1d", start_d, end_d)
    ts_utc = pd.to_datetime(grid["timestamp_utc"], utc=True)
    return {str(sid): pd.Timestamp(ts).tz_convert("UTC") for sid, ts in zip(grid["session_id"].tolist(), ts_utc.tolist())}


def _frame_sha256(*objs: Any) -> str:
    h = hashlib.sha256()
    for obj in objs:
        if obj is None:
            h.update(b"NONE\x00")
            continue
        frame = obj.to_frame() if isinstance(obj, pd.Series) else obj if isinstance(obj, pd.DataFrame) else None
        if frame is None:
            h.update(repr(obj).encode("utf-8") + b"\x00")
            continue
        arr = np.asarray(frame.to_numpy(dtype=np.float64, na_value=np.nan), dtype=np.float64)
        arr = np.where(arr == 0.0, 0.0, arr)
        h.update("|".join(map(str, frame.index)).encode("utf-8") + b"\x00" + "|".join(map(str, frame.columns)).encode("utf-8") + b"\x00" + arr.tobytes() + b"\x00")
    return h.hexdigest()


def _table_content_sha256(table: pa.Table) -> str:
    h = hashlib.sha256()
    for f in table.schema:
        col = table[f.name]
        h.update(f.name.encode("utf-8") + b"\x00")
        if pa.types.is_floating(f.type):
            arr = np.asarray(col.to_numpy(zero_copy_only=False), dtype=np.float64)
            h.update(np.where(arr == 0.0, 0.0, arr).tobytes())
        elif pa.types.is_timestamp(f.type):
            h.update(col.cast(pa.timestamp("ns", tz="UTC")).cast(pa.int64()).to_numpy(zero_copy_only=False).tobytes())
        else:
            h.update(json.dumps(col.to_pylist(), ensure_ascii=False).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def _compute_record_key(
    bundle_hash: str, signal_sha: str, snapshot_sha: str, backend_cfg_sha: str,
    backend_id: str, backend_version: str,
    fills: pa.Table, daily_positions: pa.Table, equity: pa.Table, costs: pa.Table,
    cashflows: pa.Table | None = None,
) -> str:
    cf = empty_cashflows_table() if cashflows is None else cashflows
    return _json_sha256([
        bundle_hash, signal_sha, snapshot_sha, backend_cfg_sha, backend_id, backend_version,
        _table_content_sha256(fills), _table_content_sha256(daily_positions),
        _table_content_sha256(equity), _table_content_sha256(costs), _table_content_sha256(cf),
    ])


def _resolve_record_periods_per_year(
    cal: SessionCalendar,
    bar_freq: str,
    eq_dates: List[str],
    *,
    slot_provider: Any = None,
    slot: Any = None,
    view: str | None = None,
    bucket_strategy: str | None = None,
) -> Optional[float]:
    del eq_dates
    freq_obj = Frequency.parse(bar_freq)
    if freq_obj.kind in ("session", "week"):
        return float(calendar_annual_periods(cal, freq_obj))
    sessions_per_year = float(calendar_annual_periods(cal, freq_obj, series_unit="session"))
    profile = getattr(slot, "market_db_profile", None) if slot is not None else None
    if profile is not None:
        for raw_f, count in (getattr(profile, "market_rules", None) or {}).get("bars_per_session", {}).items():
            if Frequency.parse(raw_f).canonical == freq_obj.canonical and float(count) > 0.0:
                return float(sessions_per_year * float(count))
    if slot_provider is not None and hasattr(slot_provider, "annualization_spec"):
        try:
            ppy = float(slot_provider.annualization_spec(calendar=cal)[2])
            if np.isfinite(ppy) and ppy > 0.0:
                return ppy
        except (ValueError, KeyError, LookupError, TypeError, CalendarCoverageError):
            pass
    if freq_obj.kind == "intraday":
        bar_feed = getattr(slot, "bar_feed", None) if slot is not None else None
        eff_view = view or str(getattr(bar_feed, "view", "ETH") or "ETH")
        eff_bucket = bucket_strategy if bucket_strategy is not None else getattr(bar_feed, "bucket_strategy", None)
        try:
            sched = BarSchedule(cal, freq_obj, view=eff_view, bucket_strategy=eff_bucket)
            sess_idx = cal.sessions()
            counts = [
                n for sid in sess_idx[: min(10, len(sess_idx))]
                if (n := len(sched.for_session(sid.strftime("%Y-%m-%d")))) > 0
            ]
            if counts:
                regular_bars = max(Counter(counts).items(), key=lambda kv: (kv[1], kv[0]))[0]
                return float(sessions_per_year * regular_bars)
        except (ValueError, KeyError, LookupError, TypeError, CalendarCoverageError):
            pass
    return None


def _resolve_declared_record_frequency(runner: Any) -> Optional[str]:
    """Return canonical declared bar frequency from runner or its slot provider."""
    provider = getattr(runner, "_slot_provider", None)
    for raw in (getattr(runner, "frequency", None), getattr(provider, "frequency", None)):
        if raw is None:
            continue
        parsed = raw if isinstance(raw, Frequency) else Frequency.parse(str(raw).strip())
        if parsed.is_valid and parsed.canonical is not None:
            return parsed.canonical
    return None


def _resolve_record_calendar_and_axis(
    runner: Any, index: pd.DatetimeIndex
) -> Optional[Tuple[SessionCalendar, List[pd.Timestamp], List[str], Dict[str, pd.Timestamp], str]]:
    bar_freq = _resolve_declared_record_frequency(runner)
    if bar_freq is None:
        (getattr(runner, "logger", None) or logging.getLogger(__name__)).warning(
            "[VectorBT] skipping execution_record export: no valid declared frequency"
        )
        return None
    slot = getattr(runner, "slot", None) or getattr(getattr(runner, "_slot_provider", None), "_auto_slot", None)
    cand_cal = getattr(slot, "calendar", None) if slot is not None else None
    has_clock = cand_cal is not None and hasattr(cand_cal, "_intervals")

    if has_clock:
        if index.tz is not None:
            utc_idx = index.tz_convert("UTC")
            resolved_dates = [resolve_session_date(cand_cal, pd.Timestamp(ts), bar_frequency=bar_freq) for ts in utc_idx]
            uniq = sorted(set(resolved_dates))
            return cand_cal, [pd.Timestamp(t) for t in utc_idx], resolved_dates, _daily_anchor_map(cand_cal, uniq[0], uniq[-1]), bar_freq
        if bar_freq != "1d":
            if (log := getattr(runner, "logger", None)) is not None:
                log.warning("[VectorBT] skipping execution_record export: tz-naive intraday index with frequency=%r", bar_freq)
            return None
        naive_dates = index.strftime("%Y-%m-%d").tolist()
        uniq = sorted(set(naive_dates))
        try:
            anchors = _daily_anchor_map(cand_cal, uniq[0], uniq[-1])
        except (CalendarCoverageError, ValueError) as exc:
            raise ExecutionRecordError(f"equity.session_date: dates {uniq[0]}..{uniq[-1]} outside slot calendar {cand_cal.calendar_id!r} ({exc})") from exc
        if missing := [d for d in uniq if d not in anchors]:
            raise ExecutionRecordError(f"equity.session_date: date(s) {missing[:3]} not in slot calendar {cand_cal.calendar_id!r}")
        return cand_cal, [anchors[d] for d in naive_dates], naive_dates, anchors, "1d"

    if index.tz is not None or bar_freq != "1d" or not index.equals(index.normalize()):
        if (log := getattr(runner, "logger", None)) is not None:
            log.warning("[VectorBT] skipping execution_record export: tz-aware or intraday index without declared SessionCalendar")
        return None
    naive_dates = index.strftime("%Y-%m-%d").tolist()
    uniq = sorted(set(naive_dates))
    cal = SessionCalendar.from_verified_sessions(uniq, uniq[0], uniq[-1], calendar_id=str(getattr(cand_cal, "calendar_id", "XSHG") or "XSHG"), template_calendar="XSHG")
    anchors = _daily_anchor_map(cal, uniq[0], uniq[-1])
    return cal, [anchors[d] for d in naive_dates], naive_dates, anchors, "1d"


def write_execution_record_artifact(
    runner: Any,
    portfolio: Any,
    *,
    orders_frame: Optional[pd.DataFrame] = None,
    return_series_artifact: Optional[Dict[str, Any]] = None,
    provenance_overrides: Optional[Dict[str, str]] = None,
    output_record_dir: str | Path | None = None,
    fill_timestamp_lookup: Optional[Mapping[str, pd.Timestamp]] = None,
) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    """Write ``execution_record.v2`` for a vectorbt/futures portfolio and compute unified metrics."""
    base_dir = getattr(runner, "return_series_output_dir", None)
    trial_id = getattr(runner, "return_series_trial_id", None)
    if (output_record_dir is None and (not base_dir or not trial_id)) or not hasattr(portfolio, "value"):
        return None, None
    raw_value = portfolio.value()
    if isinstance(raw_value, pd.DataFrame):
        if raw_value.empty:
            return None, None
        value = raw_value.iloc[:, 0] if raw_value.shape[1] == 1 else raw_value.mean(axis=1)
    else:
        value = pd.Series(raw_value)
    if value.empty:
        return None, None

    raw_index = pd.DatetimeIndex(pd.to_datetime(value.index))
    eq_vals = value.to_numpy(dtype=np.float64, copy=False)
    if not bool(np.all(np.isfinite(eq_vals))):
        return None, None
    axis_info = _resolve_record_calendar_and_axis(runner, raw_index)
    if axis_info is None:
        return None, None
    cal, eq_ts_list, eq_dates, anchors, bar_freq = axis_info
    init_cash = _resolve_init_cash(runner, portfolio)
    pnl_vals = np.empty_like(eq_vals)
    pnl_vals[0] = eq_vals[0] - init_cash
    if len(eq_vals) > 1:
        pnl_vals[1:] = np.diff(eq_vals)

    eq_ts_by_raw = {pd.Timestamp(r): (t, d) for r, t, d in zip(raw_index, eq_ts_list, eq_dates)}
    unique_dates = list(dict.fromkeys(eq_dates))
    orders = _resolve_orders_frame(runner, portfolio, orders_frame)
    is_futures = bool(hasattr(portfolio, "lots_history") or (isinstance(orders, pd.DataFrame) and {"Lots", "Contract Multiplier", "Concrete Instrument"}.issubset(orders.columns)))
    safe_trial_id = _safe_trial_slug(trial_id or "vbt")
    slippage_rate = max(float(getattr(runner, "slippage", 0.0) or 0.0), 0.0)

    fill_records: List[Tuple[pd.Timestamp, int, str, str, str, float, float, float, float, Optional[str], Optional[str]]] = []
    if isinstance(orders, pd.DataFrame) and not orders.empty:
        cols = set(orders.columns)
        for row_idx, row in enumerate(orders.to_dict(orient="records")):
            raw_qty = row["Lots"] if (is_futures and "Lots" in cols) else row.get("Size", 0.0)
            qty = abs(float(raw_qty)) if raw_qty is not None and not pd.isna(raw_qty) else 0.0
            if qty <= 0.0:
                continue
            price = float(row["Price"])
            mult = float(row["Contract Multiplier"]) if (is_futures and "Contract Multiplier" in cols and not pd.isna(row["Contract Multiplier"])) else 1.0
            fee_raw = row["Fees"] if "Fees" in cols else 0.0
            fee = float(fee_raw) if (fee_raw is not None and not pd.isna(fee_raw)) else 0.0
            raw_col = row["Concrete Instrument"] if (is_futures and "Concrete Instrument" in cols and row.get("Concrete Instrument") and not pd.isna(row["Concrete Instrument"])) else row["Column"]
            inst_id = str(raw_col[-1] if isinstance(raw_col, tuple) else raw_col)
            side = "buy" if str(row["Side"]).strip().lower() == "buy" else "sell"
            raw_ts = pd.Timestamp(row["Timestamp"])
            if (mapped := eq_ts_by_raw.get(raw_ts)) is not None:
                f_ts, f_date = mapped
            elif raw_ts.tzinfo is not None:
                f_ts = raw_ts.tz_convert("UTC")
                f_date = resolve_session_date(cal, f_ts, bar_frequency=bar_freq)
            else:
                f_date = raw_ts.strftime("%Y-%m-%d")
                f_ts = anchors[f_date]
            if fill_timestamp_lookup is not None and f_date in fill_timestamp_lookup:
                f_ts = pd.Timestamp(fill_timestamp_lookup[f_date]).tz_convert("UTC")
            leg = str(row["Leg Id"]) if ("Leg Id" in cols and row.get("Leg Id") is not None and not pd.isna(row.get("Leg Id"))) else None
            sg = str(row["Spread Group Id"]) if ("Spread Group Id" in cols and row.get("Spread Group Id") is not None and not pd.isna(row.get("Spread Group Id"))) else None
            fill_records.append((f_ts, row_idx, f_date, inst_id, side, qty, price, mult, fee, leg, sg))
    fill_records.sort(key=lambda item: (item[0].value, item[1]))

    fills_by_date: Dict[str, List[Tuple[str, float]]] = {}
    comm_by_date: Dict[str, float] = {d: 0.0 for d in unique_dates}
    slip_by_date: Dict[str, float] = {d: 0.0 for d in unique_dates}
    for _ts, _seq, f_date, inst_id, side, qty, price, mult, fee, _leg, _sg in fill_records:
        fills_by_date.setdefault(f_date, []).append((inst_id, qty if side == "buy" else -qty))
        notional = abs(qty * price * mult)
        if is_futures:
            slip_part = min(max(fee, 0.0), notional * slippage_rate)
        else:
            if slippage_rate <= 0.0:
                slip_part = 0.0
            elif side == "buy":
                slip_part = notional * slippage_rate / (1.0 + slippage_rate)
            else:
                slip_part = notional * slippage_rate / (1.0 - slippage_rate) if slippage_rate < 1.0 else 0.0
        if f_date in comm_by_date:
            comm_by_date[f_date] += fee
            slip_by_date[f_date] += slip_part

    running_pos: Dict[str, float] = {}
    pos_dates, pos_insts, pos_qtys = [], [], []
    for d in unique_dates:
        for inst_id, signed_qty in fills_by_date.get(d, ()):
            new_qty = running_pos.get(inst_id, 0.0) + signed_qty
            if abs(new_qty) <= 1e-12:
                running_pos.pop(inst_id, None)
            else:
                running_pos[inst_id] = new_qty
        for inst_id in sorted(running_pos):
            pos_dates.append(d); pos_insts.append(inst_id); pos_qtys.append(running_pos[inst_id])

    ts_type = pa.timestamp("ns", tz="UTC")
    fills_table = pa.table({
        "fill_id": pa.array([f"{safe_trial_id}:{i}" for i in range(len(fill_records))], type=pa.string()),
        "timestamp_utc": pa.array([r[0] for r in fill_records], type=ts_type),
        "instrument_id": pa.array([r[3] for r in fill_records], type=pa.string()),
        "side": pa.array([r[4] for r in fill_records], type=pa.string()),
        "qty": pa.array([r[5] for r in fill_records], type=pa.float64()),
        "price": pa.array([r[6] for r in fill_records], type=pa.float64()),
        "multiplier": pa.array([r[7] for r in fill_records], type=pa.float64()),
        "fee": pa.array([r[8] for r in fill_records], type=pa.float64()),
        "leg_id": pa.array([r[9] for r in fill_records], type=pa.string()),
        "spread_group_id": pa.array([r[10] for r in fill_records], type=pa.string()),
        "fill_kind": pa.array(["regular"] * len(fill_records), type=pa.string()),
    }, schema=TABLE_SCHEMAS["fills"])
    positions_table = pa.table({"session_date": pa.array(pos_dates, type=pa.string()), "instrument_id": pa.array(pos_insts, type=pa.string()), "qty": pa.array(pos_qtys, type=pa.float64())}, schema=TABLE_SCHEMAS["daily_positions"])
    equity_table = pa.table({"timestamp_utc": pa.array(eq_ts_list, type=ts_type), "session_date": pa.array(eq_dates, type=pa.string()), "equity": pa.array(eq_vals, type=pa.float64()), "pnl": pa.array(pnl_vals, type=pa.float64())}, schema=TABLE_SCHEMAS["equity"])
    costs_table = pa.table({"session_date": pa.array(unique_dates, type=pa.string()), "commission": pa.array([comm_by_date[d] for d in unique_dates], type=pa.float64()), "slippage": pa.array([slip_by_date[d] for d in unique_dates], type=pa.float64()), "other": pa.array([0.0] * len(unique_dates), type=pa.float64())}, schema=TABLE_SCHEMAS["costs"])
    cashflows_table = empty_cashflows_table()

    vbt_mod = sys.modules.get("vectorbt")
    vbt_ver = str(getattr(vbt_mod, "__version__", "unknown")) if vbt_mod is not None else "unknown"
    backend_version = f"futures_contract:{vbt_ver}" if is_futures else f"vectorbt:{vbt_ver}"
    slot_provider = getattr(runner, "_slot_provider", None)
    market_identity = getattr(slot_provider, "market_db_identity", {}) if slot_provider is not None else {}
    ret_meta = getattr(runner, "return_series_metadata", {}) or {}
    bundle_file = Path(bp) if (bp := getattr(runner, "bundle_path", None)) else None
    if bundle_file is not None and bundle_file.is_dir() and (bundle_file / "manifest.json").is_file():
        bundle_hash = hashlib.sha256((bundle_file / "manifest.json").read_bytes()).hexdigest()
    elif bundle_file is not None and bundle_file.is_file():
        bundle_hash = hashlib.sha256(bundle_file.read_bytes()).hexdigest()
    else:
        bundle_fallback = {"run_id": ret_meta.get("run_id", ""), "trial_id": safe_trial_id, "top_pct": getattr(runner, "top_pct", None), "top_k": getattr(runner, "top_k", None), "score_source": getattr(runner, "score_source", None)}
        plan_meta = ret_meta.get("rebalance_plan")
        if plan_meta is None:
            runner_cfg = getattr(runner, "config", None)
            if isinstance(runner_cfg, Mapping):
                plan_meta = runner_cfg.get("rebalance_plan")
        if plan_meta is not None:
            bundle_fallback["rebalance_plan"] = {"version": plan_meta["version"], "input_digest": plan_meta["input_digest"]}
        bundle_hash = _json_sha256(bundle_fallback)
    target_w = getattr(runner, "_last_target_weights", None)
    signal_sha = _json_sha256({"trial_id": safe_trial_id, "top_pct": getattr(runner, "top_pct", None), "top_k": getattr(runner, "top_k", None), "target_weights_sha256": _frame_sha256(target_w) if target_w is not None else None, "fills_digest": [(r[0].value, r[3], r[4], r[5]) for r in fill_records] if target_w is None else None})
    price_frames = getattr(runner, "_last_price_snapshot_frames", None)
    pf_close = getattr(portfolio, "close", None)
    pf_assets = portfolio.asset_value(group_by=False) if (price_frames is None and pf_close is None and hasattr(portfolio, "asset_value")) else None
    snapshot_sha = _json_sha256({
        "market_db_identity": market_identity, "calendar_id": cal.calendar_id,
        "calendar_hash": getattr(cal, "calendar_hash", None) or getattr(cal, "fingerprint", ""),
        "price_panel_sha256": _frame_sha256(*(price_frames if price_frames is not None else (pf_close, pf_assets))),
        "concrete_bars_sha256": getattr(portfolio, "_consumed_bars_sha256", None),
    })
    fcfg = getattr(runner, "futures_config", None) or getattr(runner, "futures_execution_config", None)
    fcfg_dict = asdict(fcfg) if is_dataclass(fcfg) else ({k: pf_diag[k] for k in ("margin_rate", "margin_rates", "maintenance_margin_rate", "lot_rounding", "leverage", "target_weight_basis", "insufficient_margin_policy", "liquidation_policy", "roll_sizing", "missing_execution_bar_policy", "roll_close_fallback_policy") if k in pf_diag} if isinstance(pf_diag := getattr(portfolio, "diagnostics", None), dict) else {})
    backend_cfg_sha = _json_sha256({"execution_mode": getattr(runner, "execution_mode", "futures_contract" if is_futures else "nominal_weight"), "init_cash": init_cash, "buy_cost_rate": getattr(runner, "buy_cost_rate", 0.0), "sell_cost_rate": getattr(runner, "sell_cost_rate", 0.0), "slippage": slippage_rate, "allow_short": bool(getattr(runner, "allow_short", False)), "top_k": getattr(runner, "top_k", None), "top_pct": getattr(runner, "top_pct", None), "frequency": bar_freq, "entry_price_field": getattr(runner, "effective_entry_price_field", None), "futures_config": fcfg_dict})

    if provenance_overrides:
        bundle_hash = provenance_overrides.get("bundle_hash", bundle_hash)
        signal_sha = provenance_overrides.get("signal_file_sha256", signal_sha)
        snapshot_sha = provenance_overrides.get("snapshot_manifest_sha256", snapshot_sha)
        backend_cfg_sha = provenance_overrides.get("backend_config_sha256", backend_cfg_sha)

    eff_slot = getattr(runner, "slot", None) or getattr(slot_provider, "_auto_slot", None)
    bar_feed = getattr(eff_slot, "bar_feed", None) if eff_slot is not None else None
    slot_view = str(getattr(bar_feed, "view", "ETH") or "ETH")
    slot_bucket = getattr(bar_feed, "bucket_strategy", None)
    record_ppy = _resolve_record_periods_per_year(
        cal, bar_freq, eq_dates, slot_provider=slot_provider, slot=eff_slot,
        view=slot_view, bucket_strategy=slot_bucket,
    )
    record_key = _compute_record_key(
        bundle_hash, signal_sha, snapshot_sha, backend_cfg_sha,
        BackendId.VECTORBT_NATIVE.value, backend_version,
        fills_table, positions_table, equity_table, costs_table, cashflows_table,
    )
    if output_record_dir is None:
        records_root = Path(base_dir).resolve() / "execution_records"
        trial_root = records_root / safe_trial_id
        for d_check in (records_root, trial_root):
            if d_check.is_symlink() or (d_check.exists() and not d_check.is_dir()):
                raise ExecutionRecordError(f"record_dir: invalid directory ({d_check})")
        record_dir = trial_root / record_key[:16]
    else:
        record_dir = Path(output_record_dir)
        if record_dir.is_symlink():
            raise ExecutionRecordError(f"record_dir: invalid directory ({record_dir})")

    def _ppy_matches(existing_ppy: Optional[float], target_ppy: Optional[float]) -> bool:
        if existing_ppy is None or target_ppy is None:
            return existing_ppy is target_ppy
        return math.isclose(float(existing_ppy), float(target_ppy), rel_tol=1e-9, abs_tol=1e-9)

    def _refresh_record_metadata(target_dir: Path) -> Any:
        if record_ppy is not None and (not math.isfinite(record_ppy) or record_ppy <= 0.0):
            raise ExecutionRecordError(f"record_dir: invalid periods_per_year ({record_ppy!r})")
        meta_path = target_dir / RECORD_METADATA_FILENAME
        if meta_path.is_symlink() or not meta_path.is_file():
            raise ExecutionRecordError(f"record_dir: invalid metadata file ({meta_path})")
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        if record_ppy is None:
            payload.pop("periods_per_year", None)
        else:
            payload["periods_per_year"] = float(record_ppy)
        if cal.calendar_id is not None and payload.get("calendar_id") is None:
            payload["calendar_id"] = cal.calendar_id
        fd, tmp_name = tempfile.mkstemp(prefix=".record_meta_tmp_", suffix=".json", dir=target_dir)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
            os.replace(tmp_path, meta_path)
        except (OSError, TypeError, ValueError):
            with suppress(OSError):
                tmp_path.unlink()
            raise
        return read_execution_record(target_dir)

    def _load_matching_record(target_dir: Path, *, allow_ppy_refresh: bool) -> Tuple[Optional[Any], bool]:
        if not (target_dir.is_dir() and not target_dir.is_symlink()):
            return None, False
        existing = read_execution_record(target_dir)
        m = existing.metadata
        existing_key = _compute_record_key(
            m.bundle_hash, m.signal_file_sha256, m.snapshot_manifest_sha256,
            m.backend_config_sha256, m.backend_id.value, m.backend_version,
            existing.fills, existing.daily_positions, existing.equity, existing.costs, existing.cashflows,
        )
        if existing_key != record_key:
            return None, False
        if _ppy_matches(m.periods_per_year, record_ppy):
            return existing, True
        if allow_ppy_refresh:
            return _refresh_record_metadata(target_dir), True
        return None, True

    def _publish_or_load(target_dir: Path, *, allow_ppy_refresh: bool) -> Tuple[Optional[Path], Optional[Any], bool]:
        if os.path.lexists(target_dir):
            rec, matched = _load_matching_record(target_dir, allow_ppy_refresh=allow_ppy_refresh)
            return target_dir, rec, matched
        try:
            w_dir = write_execution_record(
                target_dir, fills=fills_table, daily_positions=positions_table,
                equity=equity_table, costs=costs_table, cashflows=cashflows_table,
                bundle_hash=bundle_hash, signal_file_sha256=signal_sha,
                snapshot_manifest_sha256=snapshot_sha, backend_id=BackendId.VECTORBT_NATIVE,
                backend_version=backend_version, backend_config_sha256=backend_cfg_sha,
                periods_per_year=record_ppy, calendar_id=cal.calendar_id,
            )
            return w_dir, read_execution_record(w_dir), True
        except (ExecutionRecordError, OSError):
            rec, matched = None, False
            if os.path.lexists(target_dir):
                try:
                    rec, matched = _load_matching_record(target_dir, allow_ppy_refresh=allow_ppy_refresh)
                except (OSError, ValueError):
                    rec, matched = None, False
            if rec is not None or (matched and not allow_ppy_refresh):
                return target_dir, rec, matched
            raise

    if output_record_dir is None:
        written_dir, record, content_matched = _publish_or_load(record_dir, allow_ppy_refresh=False)
        if record is None and content_matched:
            ppy_token = "none" if record_ppy is None else f"{float(record_ppy):.12g}"
            record_dir = trial_root / f"{record_key[:16]}_{_json_sha256([record_key, ppy_token])[:8]}"
            written_dir, record, _ = _publish_or_load(record_dir, allow_ppy_refresh=False)
        if record is None:
            raise ExecutionRecordError(f"record_dir: content key collision or invalid path ({record_dir})")
    else:
        written_dir, record, _ = _publish_or_load(record_dir, allow_ppy_refresh=True)
        if record is None:
            raise ExecutionRecordError(f"record_dir: content key collision or invalid path ({record_dir})")
    metrics = compute_record_metrics(
        record, book=init_cash, capital_base=init_cash,
        session_calendar=cal, bar_frequency=None if fill_timestamp_lookup is not None else bar_freq,
        annual_trading_days=float(calendar_annual_periods(cal, bar_freq)),
    ).to_dict()
    return str(written_dir), metrics


def write_futures_target_positions_artifact(
    runner: Any,
    *,
    target_values: Optional[pd.DataFrame],
    active_contract: Optional[Mapping[Tuple[int, str], str]],
) -> Tuple[Optional[str], Optional[str]]:
    """Atomically write concrete-contract target weights Parquet for a futures trial."""
    if getattr(runner, "execution_mode", None) != "futures_contract":
        return None, "emit_target_positions requires execution_mode='futures_contract'"
    base_dir = getattr(runner, "return_series_output_dir", None)
    trial_id = getattr(runner, "return_series_trial_id", None)
    if not base_dir or not trial_id:
        return None, "missing return_series_output_dir or return_series_trial_id"
    if not isinstance(target_values, pd.DataFrame) or target_values.empty:
        return None, "target_weights is missing or empty"
    decision_values = target_values.attrs.get("decision_portfolio_values")
    if decision_values is None:
        return None, "missing decision_portfolio_values (capture_decisions disabled)"
    if not isinstance(active_contract, Mapping):
        return None, "missing active_contract mapping from futures simulation"

    tv_vals = target_values.to_numpy(dtype=float, na_value=np.nan, copy=False)
    tv_dates = pd.DatetimeIndex(pd.to_datetime(target_values.index))
    roots = [str(c[-1] if isinstance(c, tuple) else c) for c in target_values.columns]
    _, dec_w = _decision_nav_and_weights(tv_dates, tv_vals, decision_values)
    inst_mask = ~np.isnan(tv_vals)
    bad_rows, _ = np.nonzero(inst_mask & ~np.isfinite(dec_w))
    if bad_rows.size:
        dt_bad = tv_dates[int(bad_rows[0])]
        return None, f"missing or non-positive decision NAV at {dt_bad}"
    try:
        axis_info = _resolve_record_calendar_and_axis(runner, tv_dates)
    except ExecutionRecordError as exc:
        return None, str(exc)
    if axis_info is None:
        return None, "unable to resolve declared calendar/frequency axis"
    cal, ts_list, session_ids, _, bar_freq = axis_info
    if bar_freq == "1d":
        slot = getattr(runner, "slot", None) or getattr(getattr(runner, "_slot_provider", None), "_auto_slot", None)
        view = str(getattr(getattr(slot, "bar_feed", None), "view", "ETH") or "ETH")
        try:
            sched = BarSchedule(cal, "1d", view=view, bucket_strategy="session")
            start_map: Dict[str, pd.Timestamp] = {}
            for day in sorted(set(session_ids)):
                slots_df = sched.for_session(day)
                if slots_df.empty:
                    return None, f"missing 1d bar start for session {day!r}"
                start_map[day] = pd.Timestamp(slots_df["start_utc"].iloc[0]).tz_convert("UTC")
            ts_list = [start_map[day] for day in session_ids]
        except (CalendarCoverageError, ValueError) as exc:
            return None, str(exc)

    expanded = pd.DataFrame(dec_w, index=tv_dates).ffill().fillna(0.0).to_numpy(float)
    prev_active: List[Optional[str]] = [None] * len(roots)
    prev_nonzero: Dict[str, float] = {}
    rows: List[Tuple[pd.Timestamp, str, str, float]] = []

    for i in range(len(tv_dates)):
        is_roll = False
        cids: List[Optional[str]] = []
        for j, root in enumerate(roots):
            raw = active_contract.get((i, root))
            cid = str(raw).strip() if raw is not None and not pd.isna(raw) else ""
            w = float(expanded[i, j])
            if w != 0.0 and (not cid or cid == root):
                return None, f"unresolved active_contract for root {root!r} at {ts_list[i]}"
            is_roll = is_roll or (
                w != 0.0 and prev_active[j] is not None and cid != prev_active[j]
            )
            cids.append(cid or None)
        if bool(inst_mask[i].any()) or is_roll:
            snap: Dict[str, float] = {}
            for j, root in enumerate(roots):
                cid = cids[j]
                if not cid or cid == root:
                    return None, f"unresolved active_contract for root {root!r} at {ts_list[i]}"
                if cid in snap:
                    return None, f"duplicate active_contract {cid!r} at bar {i}"
                w = float(expanded[i, j])
                snap[cid] = 0.0 if w == 0.0 else w
            for old_cid in prev_nonzero:
                snap.setdefault(old_cid, 0.0)
            for inst_id in sorted(snap):
                rows.append((ts_list[i], session_ids[i], inst_id, snap[inst_id]))
            prev_nonzero = {k: v for k, v in snap.items() if v != 0.0}
        prev_active = [c if c is not None else p for c, p in zip(cids, prev_active)]

    if not rows:
        return None, "no target instructions to export"
    slug = _safe_trial_slug(trial_id)
    table = pa.table(
        {
            "timestamp_utc": pa.array([r[0] for r in rows], type=pa.timestamp("ns", tz="UTC")),
            "session_id": pa.array([r[1] for r in rows], type=pa.string()),
            "instrument_id": pa.array([r[2] for r in rows], type=pa.string()),
            "target_weight": pa.array([r[3] for r in rows], type=pa.float64()),
        }
    )
    tmp_path: Optional[Path] = None
    try:
        out_dir = Path(base_dir).resolve() / "target_positions"
        out_path = out_dir / f"{slug}.target_positions.parquet"
        if out_dir.is_symlink() or (out_dir.exists() and not out_dir.is_dir()):
            return None, f"invalid target_positions directory: {out_dir}"
        if out_path.is_symlink() or (out_path.exists() and out_path.is_dir()):
            return None, f"invalid target_positions output path: {out_path}"
        out_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{slug}.", suffix=".tmp", dir=str(out_dir))
        tmp_path = Path(tmp_name)
        os.close(fd)
        pq.write_table(table, tmp_path)
        os.replace(tmp_path, out_path)
    except (OSError, pa.ArrowException) as exc:
        if tmp_path is not None:
            with suppress(OSError):
                tmp_path.unlink()
        return None, f"failed to write target_positions: {exc}"
    return str(out_path), None


def format_results(results: Dict[str, Any]) -> str:
    """Format backtest results dict into human-readable summary lines."""
    if "error" in results:
        return f"📊 VectorBT 回测失败: {results['error']}"

    def ratio_text(key: str) -> str:
        value = comparable_ratio(results, key)
        return f"{value:.2f}" if value is not None else str(ratio_status(results, key).get("status"))

    top_pct = results.get("top_pct")
    top_k = results.get("top_k")
    if top_pct is not None:
        header = f"📊 VectorBT 回测结果 (top_pct={top_pct}):"
    elif top_k is not None:
        header = f"📊 VectorBT 回测结果 (top_k={top_k}):"
    else:
        header = "📊 VectorBT 回测结果:"

    annual = results.get("annual_return")
    annual_text = f"{annual:.1%}" if annual is not None and np.isfinite(annual) else "N/A"
    lines = [
        header,
        f"  年化收益: {annual_text}",
        f"  夏普比率: {ratio_text('sharpe_ratio')}",
        f"  Calmar比率: {ratio_text('calmar_ratio')}",
        f"  Sortino比率: {ratio_text('sortino_ratio')}",
        f"  最大回撤: {results.get('max_drawdown', 0) * 100:.1f}%",
        f"  总收益: {results.get('total_return', 0) * 100:.1f}%",
        f"  交易次数: {results.get('trade_count', 0):.0f}",
    ]

    annual_rets = results.get("annual_returns", {})
    if annual_rets:
        lines.append("📅 年度收益分解:")
        for year in sorted(annual_rets.keys()):
            value = annual_rets[year]
            lines.append(f"  {year}: undefined" if value is None else f"  {year}: {value * 100:.1f}%")

    return "\n".join(lines)
