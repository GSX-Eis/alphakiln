"""Portfolio metrics extraction, return-series/audit artifact writing, and formatting."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils.data_store import binding_contract, publish_outputs
from utils.local_outputs import write_json
from utils.time_axis import Frequency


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


def _resolve_year_freq_timedelta(portfolio: Any) -> pd.Timedelta:
    """Resolve VectorBT's annualization resample window without triggering Numba."""
    raw_yf = getattr(portfolio, "_default_year_freq", None)
    if raw_yf is None:
        vbt_mod = sys.modules.get("vectorbt")
        if vbt_mod is not None:
            try:
                raw_yf = vbt_mod._settings.settings["returns"]["year_freq"]
            except Exception:
                raw_yf = None
    if raw_yf is None:
        raw_yf = "365D"
    if isinstance(raw_yf, pd.Timedelta):
        return raw_yf
    text = str(raw_yf).strip()
    if text and not text[0].isdigit():
        return pd.Timedelta(1, unit=text)
    return pd.Timedelta(text)


def _compute_annual_returns(portfolio: Any) -> pd.Series:
    """Compute annual returns in pure Pandas/NumPy matching VectorBT without JIT."""
    if not hasattr(portfolio, "returns"):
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
    if not isinstance(series.index, pd.DatetimeIndex):
        series = series.copy()
        series.index = pd.to_datetime(series.index)
    yf_td = _resolve_year_freq_timedelta(portfolio)
    wrapper_freq = getattr(getattr(portfolio, "wrapper", None), "freq", None)
    if wrapper_freq is not None and wrapper_freq == yf_td:
        return series
    numeric = (
        series.astype(float, copy=False)
        if np.issubdtype(series.dtype, np.number)
        else pd.to_numeric(series, errors="coerce")
    )
    resampled = (1.0 + numeric).resample(yf_td)
    ar = resampled.prod() - 1.0
    sizes = numeric.resample(yf_td).size()
    return ar.where(sizes > 0, np.nan)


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
            if runner.top_k is not None:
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
        _, year_freq = runner._vbt_freq_and_year_freq(
            pd.DatetimeIndex(portfolio.wrapper.index)
        )
        total_ret = _scalar(portfolio.total_return())
        annual_ret = _scalar(portfolio.annualized_return(year_freq=year_freq))
        sharpe = _scalar(portfolio.sharpe_ratio(year_freq=year_freq), default=np.nan)
        max_dd = _scalar(portfolio.max_drawdown())

        try:
            calmar = _scalar(
                portfolio.calmar_ratio(year_freq=year_freq), default=np.nan
            )
        except Exception:
            calmar = np.nan
        try:
            sortino = _scalar(
                portfolio.sortino_ratio(year_freq=year_freq), default=np.nan
            )
        except Exception:
            sortino = np.nan

        annual_rets: Dict[int, float] = {}
        try:
            ar = _compute_annual_returns(portfolio)
            if isinstance(ar, pd.Series) and not ar.empty:
                for k, v in ar.items():
                    year = k.year if hasattr(k, "year") else int(k)
                    annual_rets[year] = float(v)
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

        results = {
            "annual_return": float(annual_ret),
            "total_return": float(total_ret),
            "sharpe_ratio": float(sharpe) if not np.isnan(sharpe) else 0.0,
            "calmar_ratio": float(calmar) if not np.isnan(calmar) else 0.0,
            "sortino_ratio": float(sortino) if not np.isnan(sortino) else 0.0,
            "max_drawdown": float(max_dd),
            "win_rate": float(win_rate),
            "trade_count": trade_count,
            "annual_returns": annual_rets,
            "portfolio": portfolio,
            "top_pct": runner.top_pct,
            "top_k": runner.top_k,
            "return_series_artifact": return_series_artifact,
        }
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

    except Exception as e:
        runner.logger.error(f"[VectorBT] Failed to extract results: {e}")
        return {
            "error": str(e),
            "portfolio": portfolio,
        }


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
            dec_by_row = (
                pd.Series(tv_dates)
                .map(decision_values)
                .to_numpy(dtype=float, na_value=np.nan, copy=False)
            )
            decision_nav = dec_by_row[req_rows]
            requested["decision_portfolio_value"] = decision_nav
            with np.errstate(divide="ignore", invalid="ignore"):
                requested["decision_target_weight"] = target_vals_sparse / np.where(
                    np.isfinite(decision_nav) & (decision_nav > 0),
                    decision_nav,
                    np.nan,
                )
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
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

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
    except Exception as exc:
        runner.logger.warning(
            f"[VectorBT] return series artifact export failed: {exc}"
        )
        if binding_contract().get("output_db"):
            raise
        return None


def format_results(results: Dict[str, Any]) -> str:
    """Format backtest results dict into human-readable summary lines."""
    if "error" in results:
        return f"📊 VectorBT 回测失败: {results['error']}"

    top_pct = results.get("top_pct")
    top_k = results.get("top_k")
    if top_pct is not None:
        header = f"📊 VectorBT 回测结果 (top_pct={top_pct}):"
    elif top_k is not None:
        header = f"📊 VectorBT 回测结果 (top_k={top_k}):"
    else:
        header = "📊 VectorBT 回测结果:"

    lines = [
        header,
        f"  年化收益: {results.get('annual_return', 0) * 100:.1f}%",
        f"  夏普比率: {results.get('sharpe_ratio', 0):.2f}",
        f"  Calmar比率: {results.get('calmar_ratio', 0):.2f}",
        f"  Sortino比率: {results.get('sortino_ratio', 0):.2f}",
        f"  最大回撤: {results.get('max_drawdown', 0) * 100:.1f}%",
        f"  总收益: {results.get('total_return', 0) * 100:.1f}%",
        f"  交易次数: {results.get('trade_count', 0):.0f}",
    ]

    annual_rets = results.get("annual_returns", {})
    if annual_rets:
        lines.append("📅 年度收益分解:")
        for year in sorted(annual_rets.keys()):
            lines.append(f"  {year}: {annual_rets[year] * 100:.1f}%")

    return "\n".join(lines)
