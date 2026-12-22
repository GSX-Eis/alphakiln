"""Date-only rebalance planning and comparison with legacy schedules."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Any

import pandas as pd

from factor_synthesis.core.factor_ops import resolve_label_definition
from utils.execution_schedule import validate_non_bool_int


class UnifiedRebalancePlanError(ValueError):
    """The explicit unified plan cannot be used by this research path."""


@dataclass(frozen=True)
class RebalancePlan:
    dates: pd.DatetimeIndex
    version: int
    input_digest: str

    def identity(self) -> dict[str, Any]:
        return {"version": self.version, "input_digest": self.input_digest}

    @property
    def cache_namespace(self) -> str:
        return f"rebalance-v{self.version}-{self.input_digest}"

    def between(self, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
        return list(self.dates[(self.dates >= start) & (self.dates <= end)])


def unified_holding_period(config: Mapping[str, Any], frequency: str, method: str) -> int | None:
    top = config.get("performance_evaluation", {}).get("top_k_strategy", {})
    if "rebalance_plan" not in top:
        return None
    if top["rebalance_plan"] != "unified":
        raise UnifiedRebalancePlanError("top_k_strategy.rebalance_plan must be 'unified' or omitted")
    if "holding_period" not in top:
        raise UnifiedRebalancePlanError(
            "Unified rebalance plan requires explicit positive integer holding_period. "
            "Legacy defaults differ: labels use 1, simulation and first-bar reuse use 5."
        )
    try:
        step = validate_non_bool_int(top["holding_period"], "holding_period", 1)
    except ValueError as exc:
        raise UnifiedRebalancePlanError(f"{exc}; got {top['holding_period']!r}") from exc
    label_mode = resolve_label_definition(config.get("label_definition"))["mode"]
    if frequency != "1d" or not top.get("enabled") or not config.get("stock_pool", {}).get("use_dynamic_pools"):
        raise UnifiedRebalancePlanError("Unified rebalance plan requires daily Top-K and a dynamic stock pool")
    if label_mode not in ("next_rebalance_open", "next_rebalance_close"):
        raise UnifiedRebalancePlanError("Unified rebalance plan requires next_rebalance_open or next_rebalance_close labels")
    if method not in ("lasso", "lightgbm", "size_conditional_elasticnet"):
        raise UnifiedRebalancePlanError(f"Unified rebalance plan does not support synthesis method {method!r}")
    if (config.get("synthesis_reuse") or {}).get("enabled"):
        raise UnifiedRebalancePlanError("Unified rebalance plan does not support synthesis_reuse from existing bundles")
    overlay = top.get("risk_overlay") or {}
    if (
        top.get("strategy_plugin")
        or top.get("rebalance_dates") is not None
        or (top.get("quality_filter") or {}).get("enabled")
        or (overlay.get("external_regime") or {}).get("enabled")
    ):
        raise UnifiedRebalancePlanError(
            "Unified rebalance plan does not support plugins, quality filters or external rebalance dates"
        )
    return step


def build_rebalance_plan(
    eligible_dates: Iterable, *, anchor: pd.Timestamp | str, holding_period: int
) -> RebalancePlan:
    """Select every Nth eligible session starting at an anchor on the full axis."""
    try:
        step = validate_non_bool_int(holding_period, "holding_period", 1)
    except ValueError as exc:
        raise ValueError(f"{exc}; got {holding_period!r}") from exc
    dates = pd.DatetimeIndex(eligible_dates)
    if (
        dates.tz is not None
        or dates.hasnans
        or dates.has_duplicates
        or not dates.is_monotonic_increasing
        or not dates.equals(dates.normalize())
    ):
        raise ValueError("eligible_dates must contain unique, increasing, timezone-naive session dates")
    anchor = pd.Timestamp(anchor)
    if anchor not in dates:
        raise ValueError(f"anchor must be an eligible date; got {anchor!r}")
    payload = [dates.strftime("%Y-%m-%d").tolist(), anchor.date().isoformat(), step]
    digest = sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
    return RebalancePlan(dates[dates.get_loc(anchor)::step], 1, digest)


@dataclass(frozen=True)
class LabelSchedule:
    window_start: pd.Timestamp
    window_end: pd.Timestamp
    eligible_dates: pd.DatetimeIndex
    dates: pd.DatetimeIndex
    holding_period: int


def _date_range(dates: pd.DatetimeIndex) -> list[str] | None:
    return [dates[0].date().isoformat(), dates[-1].date().isoformat()] if len(dates) else None


def compare_rebalance_schedules(
    label: LabelSchedule | None,
    simulation_days: pd.DatetimeIndex,
    simulation_candidates: pd.DatetimeIndex,
    top_k_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Describe legacy planned events on common sessions plus an anchored shadow plan."""
    step_is_explicit = "holding_period" in top_k_cfg
    simulation_step = validate_non_bool_int(top_k_cfg.get("holding_period", 5), "holding_period", 1)
    simulation_dates = simulation_candidates[::simulation_step]

    def describe(candidates, window_start, step, default_source):
        return {
            "window_start": window_start.date().isoformat(),
            "start": candidates[0].date().isoformat() if len(candidates) else None,
            "holding_period": step,
            "source": "explicit" if step_is_explicit else default_source,
        }

    report = {
        "diagnostic_type": "rebalance_plan_comparison",
        "label": None,
        "first_bar_reuse": describe(
            simulation_candidates, simulation_days[0], simulation_step, "_check_first_bar_prewindow_signal"
        ),
        "simulation": describe(
            simulation_candidates, simulation_days[0], simulation_step, "VectorBTBacktestRunner"
        ),
        "comparison_window": None,
        "first_difference_date": None,
        "affected_interval": None,
        "difference_count": None,
        "unified_plan": {"status": "holding_period_missing" if not step_is_explicit else "label_schedule_unavailable"},
    }
    if label is None:
        return report
    report["label"] = describe(
        label.eligible_dates, label.window_start, label.holding_period, "_label_rebalance_dates"
    )
    common = simulation_days[
        (simulation_days >= label.window_start) & (simulation_days <= label.window_end)
    ]
    report["comparison_window"] = _date_range(common)
    if len(common):
        differences = label.dates.symmetric_difference(simulation_dates).intersection(common).sort_values()
        affected = _date_range(differences)
        report.update(
            first_difference_date=affected[0] if affected else None,
            affected_interval=affected,
            difference_count=len(differences),
        )
    if step_is_explicit:
        # The label axis already covers training and the overlap. Extend it only
        # with observed simulation sessions outside that coverage.
        extension = simulation_candidates.intersection(simulation_days)
        extension = extension[(extension < label.window_start) | (extension > label.window_end)]
        dates = label.eligible_dates.union(extension).sort_values()
        plan = build_rebalance_plan(dates, anchor=dates[0], holding_period=simulation_step)
        plan_common = plan.dates.intersection(common)
        report["unified_plan"] = {
            "status": "computed",
            "version": plan.version,
            "input_digest": plan.input_digest,
            "anchor": dates[0].date().isoformat(),
            "label_difference_count": len(plan_common.symmetric_difference(label.dates.intersection(common))) if len(common) else None,
            "simulation_difference_count": len(plan_common.symmetric_difference(simulation_dates.intersection(common))) if len(common) else None,
        }
    return report
