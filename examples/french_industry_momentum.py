"""Evaluate 12-1 month industry momentum on the Kenneth French 49-industry DuckDB."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import replace
from datetime import date
import json
import math
import os
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

from backtest_and_analysis.evaluation.cross_section import evaluate_cross_section
from backtest_and_analysis.evaluation.panel import EvaluationPanel
from backtest_and_analysis.time_series.evaluator import EvaluationResult, evaluate_slot
from backtest_and_analysis.time_series.factor_bridge import bar_factor_frame
from tools.agent_harness.causal_gate import verify_factor_causality
from utils.factor_base import FactorBase
from utils.market_db.research import open_research_slot
from utils.slots.schema import SlotConfig, load_slot_config

DB_ID, DEFAULT_WORK_DIR = "kf_us_portfolios_v1", Path("work/french")
DEFAULT_START_DATE, DEFAULT_END_DATE, DEFAULT_HORIZONS = "2022-01-03", "2026-09-30", (1, 5, 20)
DEFAULT_MIN_CS_SIZE = 3
_SOURCE_DESC = "Kenneth R. French Data Library (49 Industry Portfolios, Value-Weighted Daily)"


class FrenchIndustryMomentum(FactorBase):
    """Cross-sectional 12-1 month industry momentum: close[t-21] / close[t-252] - 1."""

    CAUSAL_VECTORIZED = True

    def __init__(self, *args: Any, lookback: int = 252, skip: int = 21, **kwargs: Any) -> None:
        if lookback <= skip or skip < 0:
            raise ValueError("Require lookback > skip >= 0")
        self.lookback, self.skip = int(lookback), int(skip)
        super().__init__(*args, **kwargs)

    def _get_cache_inputs(self) -> dict[str, int]:
        return {"lookback": self.lookback, "skip": self.skip}

    def _get_raw_data_for_factor(self) -> pd.DataFrame:
        return self._fetch_raw_data(["close"], table_name="price_data")

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        time_col = "date" if "date" in data else "timestamp_utc"
        inst_col = "code" if "code" in data else "instrument_id"
        prices = data.pivot(index=time_col, columns=inst_col, values="close").sort_index()
        return prices.shift(self.skip) / prices.shift(self.lookback) - 1.0


@contextmanager
def _bound_market_db(db_id: str, db_path: Path) -> Iterator[None]:
    raw = os.environ.get("QUANT_DATA_BINDINGS")
    payload = json.loads(raw) if raw and raw not in ("null", "{}") else {}
    os.environ["QUANT_DATA_BINDINGS"] = json.dumps(
        {**payload, "market_dbs": {**payload.get("market_dbs", {}), db_id: str(db_path.resolve())}}
    )
    try:
        yield
    finally:
        if raw is None:
            os.environ.pop("QUANT_DATA_BINDINGS", None)
        else:
            os.environ["QUANT_DATA_BINDINGS"] = raw


def _warmup_start(start_date: str, slot_start: str, lookback_days: int) -> str:
    # Reserve ~1.6x calendar days so lookback trading sessions precede start_date.
    candidate = (pd.Timestamp(start_date) - pd.Timedelta(days=max(30, int(lookback_days * 1.6) + 15))).date()
    return max(date.fromisoformat(slot_start), candidate).isoformat()


def _narrow_slot_calendar(config: SlotConfig, start_date: str, end_date: str) -> SlotConfig:
    return replace(config, calendar=replace(config.calendar, options={**config.calendar.options, "start": start_date, "end": end_date}))


def _opt_float(value: Any) -> float | None:
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _opt_float(obj)
    return obj


def _horizon_summary(row: dict[str, Any], trial_entry: dict[str, Any] | None = None) -> dict[str, Any]:
    ic, hac, usability = row.get("ic") or {}, row.get("hac") or {}, row.get("interval_usability") or {}
    ic_mean, variance, reason, lag = _opt_float(ic.get("mean")), _opt_float(hac.get("variance")), hac.get("reason"), hac.get("lag")
    t_stat = ic_mean / math.sqrt(variance) if (reason is None and ic_mean is not None and variance is not None and variance > 0.0) else None
    return {
        "horizon_bars": int(row["horizon_bars"]),
        "valid_cross_sections": int(hac.get("n_valid") if hac.get("n_valid") is not None else ic.get("n_valid") or 0),
        "mean_spearman_ic": ic_mean,
        "ic_reason": ic.get("reason"),
        "adaptive_hac": {
            "method_version": hac.get("method_version"),
            "bandwidth_method": hac.get("bandwidth_method"),
            "lag": None if lag is None else int(lag),
            "t_stat": _opt_float(t_stat),
            "p_value": _opt_float(row.get("p_value")),
            "p_value_method": row.get("p_value_method"),
            "effective_df": _opt_float(hac.get("effective_df")),
            "ci_lower": _opt_float(hac.get("lower")),
            "ci_upper": _opt_float(hac.get("upper")),
            "reason": reason,
        },
        "holm": {
            "method": "holm",
            "adjusted_p_value": _opt_float(trial_entry.get("adjusted_p_value")) if trial_entry else None,
            "inference_adjusted_p_value": _opt_float(trial_entry.get("inference_adjusted_p_value")) if trial_entry else None,
            "significant": bool(trial_entry.get("significant", False)) if trial_entry else False,
        },
        "interval_usability": {
            "calibration_status": usability.get("calibration_status", "uncalibrated"),
            "descriptive_stats_usable": usability.get("descriptive_stats_usable"),
            "significance_interpretation_usable": usability.get("significance_interpretation_usable"),
            "reason": usability.get("reason"),
        },
    }


def _quantile_curves(
    result: EvaluationResult, *, horizon: int = 1, n_quantiles: int = 5, min_cross_section_size: int = DEFAULT_MIN_CS_SIZE,
) -> pd.DataFrame:
    rows = result.per_bar_labels[result.per_bar_labels["horizon_bars"] == horizon].copy()
    if rows.empty:
        raise ValueError(f"No labeled observations for horizon={horizon}")
    if "instrument_id" not in rows:
        rows["instrument_id"] = rows.groupby("signal_timestamp").cumcount().astype(str)
    factor_df = rows.pivot(index="signal_timestamp", columns="instrument_id", values="factor_value").sort_index()
    ret_df = rows.pivot(index="signal_timestamp", columns="instrument_id", values="return_pct").reindex(index=factor_df.index, columns=factor_df.columns)
    valid_df = rows.assign(_v=rows["status"] == "valid").pivot(index="signal_timestamp", columns="instrument_id", values="_v").reindex(
        index=factor_df.index, columns=factor_df.columns
    ).fillna(False)
    times = pd.DatetimeIndex(pd.to_datetime(factor_df.index, utc=True))
    factor_mat, ret_mat = factor_df.to_numpy(dtype=float), ret_df.to_numpy(dtype=float)
    signal_valid = np.isfinite(factor_mat)
    valid_mat = valid_df.to_numpy(dtype=bool) & signal_valid & np.isfinite(ret_mat)
    panel = EvaluationPanel(
        times, factor_df.columns, factor_mat, {horizon: ret_mat}, {horizon: valid_mat},
        pd.MultiIndex.from_product([times, factor_df.columns]), pd.Index(["factor", horizon]),
    )
    cs = evaluate_cross_section(
        panel, frequency="bar", hac_lag=0, n_quantiles=n_quantiles, min_samples=min_cross_section_size,
        signal_valid=signal_valid, signal_diagnostics=False, return_diagnostics=True,
    )
    res_h = cs.horizons[horizon]
    invalid_cs = (cs.quantiles.n_bins < 2) | (res_h.ic.counts < min_cross_section_size) | ((res_h.bucket_counts > 0).sum(axis=1) < 2)
    bucket_returns = np.where((res_h.bucket_counts > 0) & ~invalid_cs[:, None], res_h.bucket_returns, np.nan)
    return pd.DataFrame(bucket_returns, index=times.tz_convert("America/New_York").tz_localize(None), columns=range(1, n_quantiles + 1)).dropna(how="all")


def save_evaluation_plot(result: EvaluationResult, summary: dict[str, Any], plot_path: Path, *, rolling_window: int = 126) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    daily_q = _quantile_curves(result, horizon=1, n_quantiles=5)
    if daily_q.empty or 1 not in daily_q or 5 not in daily_q or daily_q[1].dropna().empty or daily_q[5].dropna().empty:
        raise ValueError("Insufficient valid quantile buckets to plot evaluation figure")
    wealth = (1.0 + daily_q.fillna(0.0)).cumprod()
    ls_ret = (daily_q[5] - daily_q[1]).dropna()
    ls_wealth = (1.0 + ls_ret).cumprod()
    ls_sr = float(ls_ret.mean() / ls_ret.std(ddof=1) * np.sqrt(252.0)) if len(ls_ret) > 1 and ls_ret.std(ddof=1) > 0 else 0.0

    cs_1d = result.cross_sections[(result.cross_sections["horizon_bars"] == 1) & (result.cross_sections["cs_status"] == "ok")].copy()
    cs_1d["date"] = pd.to_datetime(cs_1d["signal_timestamp"]).dt.tz_convert("America/New_York").dt.tz_localize(None)
    cs_1d = cs_1d.sort_values("date").set_index("date")["spearman_ic"]
    roll_win = min(rolling_window, max(5, len(cs_1d) // 4))
    rolling_ic = cs_1d.rolling(roll_win, min_periods=max(5, roll_win // 2)).mean()

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=160, facecolor="white")
    fig.subplots_adjust(left=0.065, right=0.975, top=0.79, bottom=0.14, wspace=0.22)
    palette = {1: "#cf222e", 2: "#9a6700", 3: "#6e7781", 4: "#54aeff", 5: "#0969da"}
    names = {1: "Q1 (Low Mom)", 2: "Q2", 3: "Q3", 4: "Q4", 5: "Q5 (High Mom)"}
    for q in (1, 2, 3, 4, 5):
        ax_l.plot(wealth.index, wealth[q], color=palette[q], lw=2.0 if q in (1, 5) else 1.15, alpha=0.95 if q in (1, 5) else 0.60, label=f"{names[q]} ({wealth[q].iloc[-1]:.2f}x)")
    ax_l.plot(ls_wealth.index, ls_wealth, color="#1a7f37", lw=2.1, ls="--", label=f"Q5-Q1 ({ls_wealth.iloc[-1]:.2f}x, SR={ls_sr:.2f})")
    ax_l.axhline(1.0, color="#8c959f", lw=0.8, ls=":")
    ax_l.set_title("Descriptive Close-Only Quintile Growth (1d, Uncosted)", fontsize=10.2, fontweight="bold", color="#1f2328", pad=8)
    ax_l.set_ylabel("Cumulative Growth ($1 Initial)", fontsize=9.5, color="#1f2328")
    ax_l.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#d0d7de", ncol=2)

    by_h = {item["horizon_bars"]: item for item in summary["horizons"]}
    h1 = by_h[1]
    mean_ic = h1["mean_spearman_ic"] or 0.0
    ax_r.plot(rolling_ic.index, rolling_ic, color="#0969da", lw=1.8, label=f"{roll_win}d Rolling Spearman IC (1d)")
    ax_r.fill_between(rolling_ic.index, 0.0, rolling_ic, where=rolling_ic >= 0, color="#0969da", alpha=0.14)
    ax_r.fill_between(rolling_ic.index, 0.0, rolling_ic, where=rolling_ic < 0, color="#cf222e", alpha=0.12)
    ax_r.axhline(0.0, color="#8c959f", lw=0.8, ls=":")
    ax_r.axhline(mean_ic, color="#1a7f37", lw=1.4, ls="--", label=f"Full-Sample Mean IC = {mean_ic:+.4f}")
    ax_r.set_title("Cross-Sectional Rank IC & Uncalibrated HAC", fontsize=10.2, fontweight="bold", color="#1f2328", pad=8)
    ax_r.set_ylabel("Spearman Rank IC", fontsize=9.5, color="#1f2328")
    ymin, ymax = ax_r.get_ylim()
    ax_r.set_ylim(ymin, ymax + 0.44 * (ymax - ymin))
    ax_r.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#d0d7de")

    def _fmt(h: int) -> str:
        item = by_h[h]
        hac, ic = item["adaptive_hac"], item["mean_spearman_ic"]
        adj_p = (item.get("holm") or {}).get("adjusted_p_value")
        holm_str = f", p_holm={adj_p:.3g}" if adj_p is not None else ""
        stat = f"t={hac['t_stat']:+.2f}, p={hac['p_value']:.3g}{holm_str}" if hac["t_stat"] is not None and hac["p_value"] is not None else f"reason={hac['reason']}"
        return f"{h}d IC={f'{ic:+.4f}' if ic is not None else 'null'} | {stat} (uncalib.)"

    lines = [
        f"Causal Gate: {summary['causal_gate']['status'].upper()} ({summary['causal_gate']['resolved_mode']})",
        *(_fmt(h) for h in (1, 5, 20) if h in by_h),
        f"Sample: {summary['start_date']}..{summary['end_date']} ({summary['instruments']} ind., N={h1['valid_cross_sections']})",
    ]
    ax_r.text(0.025, 0.965, "\n".join(lines), transform=ax_r.transAxes, va="top", ha="left", fontsize=7.0, family="monospace", color="#1f2328",
              bbox={"boxstyle": "round,pad=0.38", "facecolor": "#f6f8fa", "edgecolor": "#d0d7de", "alpha": 0.96})
    for ax in (ax_l, ax_r):
        ax.set_facecolor("white")
        ax.grid(True, linestyle="--", alpha=0.30, color="#afb8c1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(colors="#24292f", labelsize=8.5)
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=7))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.suptitle("Kenneth French 49 US Industry Portfolios — 12-1 Month Momentum Evaluation", fontsize=12.2, fontweight="bold", color="#1f2328", y=0.95)
    fig.text(0.5, 0.885, "Exploratory Diagnostic Output | Causal Gate != Statistical Significance | Close-Only Descriptive Buckets", ha="center", fontsize=8.8, color="#57606a")
    fig.text(0.5, 0.025, "Source: Kenneth R. French Data Library (49 Industry Portfolios, Daily). Reproduce with examples/french_industry_momentum.py.", ha="center", fontsize=8.0, color="#57606a")
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=160, facecolor="white", metadata={"Software": None})
    plt.close(fig)
    return plot_path


def run_french_example(
    *, work_dir: Path = DEFAULT_WORK_DIR, db_path: Path | None = None, slot_path: Path | None = None,
    start_date: str = DEFAULT_START_DATE, end_date: str = DEFAULT_END_DATE, lookback: int = 252, skip: int = 21,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS, n_quantiles: int = 5, n_truncations: int = 2, n_pit_samples: int = 1,
    plot_out: Path | None = None,
) -> dict[str, Any]:
    work_dir = Path(work_dir).expanduser().resolve()
    resolved_db = (Path(db_path).expanduser() if db_path is not None else work_dir / "market.duckdb").resolve()
    resolved_slot = (Path(slot_path).expanduser() if slot_path is not None else work_dir / "slots/kf_us_portfolios_v1_1d.json").resolve()
    if not resolved_db.is_file():
        raise FileNotFoundError(f"French DuckDB not found: {resolved_db}")
    if not resolved_slot.is_file():
        raise FileNotFoundError(f"French slot config not found: {resolved_slot}")

    slot_config = load_slot_config(resolved_slot)
    warmup = _warmup_start(start_date, slot_config.calendar.options["start"], lookback)
    bounded_config = _narrow_slot_calendar(slot_config, warmup, end_date)
    industries = sorted(k for k in slot_config.universe.options["instruments"] if k.endswith("_VW.KFDL"))
    if len(industries) < n_quantiles:
        raise ValueError(f"Expected at least {n_quantiles} value-weighted industries, found {len(industries)}")

    with _bound_market_db(DB_ID, resolved_db), open_research_slot(DB_ID, bounded_config, resolved_slot.parent, declared_db=str(resolved_db)) as (slot, _):
        factor = FrenchIndustryMomentum(
            None, "french_industry_momentum_12_1", warmup, end_date, lookback=lookback, skip=skip,
            stock_pool=industries, slot=slot, data_frequency="1d", analysis_mode="cross_sectional",
        )
        gate = verify_factor_causality(factor, on_failure="reject", n_truncations=n_truncations, n_pit_samples=n_pit_samples, apply_to_factor=True)
        gate_summary = {
            "ok": bool(getattr(gate, "ok", False)),
            "status": str(getattr(gate, "status", "failed_rejected")),
            "resolved_mode": getattr(gate, "resolved_mode", None),
            "failure_reason": getattr(gate, "failure_reason", None),
            "checks_performed": list(getattr(gate, "checks_performed", ())),
        }
        base = {
            "dataset": DB_ID, "source": _SOURCE_DESC, "evaluation_scope": "exploratory_diagnostic_uncalibrated",
            "factor": f"industry_momentum_{lookback}_{skip}", "start_date": start_date, "end_date": end_date,
            "instruments": len(industries), "causal_gate": gate_summary,
        }
        if not gate_summary["ok"]:
            return _json_safe({**base, "ok": False, "horizons": [], "quantiles_1d": [], "trial_ledger": None, "error": gate_summary["failure_reason"] or gate_summary["status"]})
        panel = factor.get_factor_values().loc[start_date:end_date]
        grid = slot.calendar.bar_grid("1d", start_date, end_date)
        mapped = panel.index.strftime("%Y-%m-%d").map(grid.groupby("session_id")["timestamp_utc"].max())
        if pd.isna(mapped).any():
            raise ValueError("Failed to align factor dates to XNYS session timestamps")
        factor_values = bar_factor_frame(panel.set_axis(pd.DatetimeIndex(mapped)))
        result = evaluate_slot(
            slot, factor_values[["timestamp_utc", "instrument_id", "factor_value"]], frequency="1d",
            start_date=start_date, end_date=end_date, instruments=industries, horizons=list(horizons),
            n_quantiles=n_quantiles, analysis_mode="cross_sectional", trial_selection={"method": "holm"},
        )

    trial_by_horizon = {int(c["horizon"]): c for c in (result.trial_ledger or {}).get("candidates", [])}
    summary = _json_safe({
        **base, "ok": True,
        "horizons": [_horizon_summary(row, trial_by_horizon.get(int(row["horizon_bars"]))) for row in result.splits["full"]["horizons"]],
        "quantiles_1d": [
            {"quantile": int(r.quantile), "mean_return_pct": _opt_float(r.mean_return_pct), "positive_ratio": _opt_float(r.positive_ratio)}
            for r in result.quantile_stats.itertuples(index=False) if r.horizon_bars == 1
        ],
        "trial_ledger": result.trial_ledger,
    })
    if plot_out is not None:
        summary["plot_path"] = str(save_evaluation_plot(result, summary, Path(plot_out).expanduser().resolve()))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("--slot", type=Path, default=None)
    parser.add_argument("--start-date", default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", default=DEFAULT_END_DATE)
    parser.add_argument("--lookback", type=int, default=252)
    parser.add_argument("--skip", type=int, default=21)
    parser.add_argument("--truncations", type=int, default=2)
    parser.add_argument("--pit-samples", type=int, default=1)
    parser.add_argument("--plot-out", type=Path, default=None)
    args = parser.parse_args(argv)
    summary = run_french_example(
        work_dir=args.work_dir, db_path=args.db, slot_path=args.slot, start_date=args.start_date, end_date=args.end_date,
        lookback=args.lookback, skip=args.skip, n_truncations=args.truncations, n_pit_samples=args.pit_samples, plot_out=args.plot_out,
    )
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
