"""Assemble structured synthesis metrics, extract warnings, and parse symbolic mining JSON."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Mapping

from utils.contracts.execution_result import RATIO_KEYS, comparable_ratio, ratio_status

_LOG_PREFIX_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3} - .*? - [A-Z]+ - "
)
_BENCHMARK_DETAIL_KEYS = {
    "excess_names",
    "excess_order_history",
    "holding_count_violation_dates",
    "holding_count_violation_details",
}
_NEUTRALIZED_INPUT_WARNING_TOKEN = "[中性化输入缺失]"


def _strip_log_prefix(line: str) -> str:
    return _LOG_PREFIX_RE.sub("", line.rstrip("\n"))


def _extract_neutralized_input_warnings(stdout: str, stderr: str) -> List[str]:
    warnings: List[str] = []
    seen: set[str] = set()
    for text in (stdout, stderr):
        for raw_line in text.splitlines():
            line = _strip_log_prefix(raw_line).strip()
            if _NEUTRALIZED_INPUT_WARNING_TOKEN not in line or line in seen:
                continue
            warnings.append(line)
            seen.add(line)
    return warnings


def _coerce_signature_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return round(float(value), 6)
    except (TypeError, ValueError):
        return None


def _build_backtest_signature(run: Mapping[str, Any]) -> Dict[str, Any]:
    annual_returns = run.get("annual_returns")
    yearly: Dict[str, float] = {}
    if isinstance(annual_returns, Mapping):
        for year, value in annual_returns.items():
            numeric = _coerce_signature_float(value)
            if numeric is not None:
                yearly[str(year)] = numeric
    signature = {
        "annual_return": _coerce_signature_float(run.get("annual_return")),
        "total_return": _coerce_signature_float(run.get("total_return")),
        "max_drawdown": _coerce_signature_float(run.get("max_drawdown")),
        "sharpe_ratio": _coerce_signature_float(comparable_ratio(run, "sharpe_ratio")),
        "sortino_ratio": _coerce_signature_float(comparable_ratio(run, "sortino_ratio")),
        "top_pct": _coerce_signature_float(run.get("top_pct")),
        "yearly_returns": yearly,
    }
    return signature


def _compact_benchmark_report(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _compact_benchmark_report(item)
            for key, item in value.items()
            if key not in _BENCHMARK_DETAIL_KEYS
        }
    if isinstance(value, list):
        return [_compact_benchmark_report(item) for item in value]
    return value


def _assemble_factor_synthesis_metrics(
    config_payload, ic_sections, backtest_runs, diagnostics, benchmark_reports,
    neutralized_input_warnings,
) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    if neutralized_input_warnings:
        metrics["neutralized_input_warnings"] = neutralized_input_warnings
        metrics["neutralized_input_warning_count"] = len(neutralized_input_warnings)
        metrics["_warnings"] = neutralized_input_warnings

    if ic_sections:
        ic_summary = ic_sections[-1]
        metrics["ic_summary"] = ic_summary
        if isinstance(ic_summary, Mapping):
            overall_ic = ic_summary.get("overall_ic")
            overall_ir = ic_summary.get("overall_ir")
            if overall_ic is not None:
                metrics["overall_ic"] = overall_ic
            if overall_ir is not None:
                metrics["overall_ir"] = overall_ir
        if len(ic_sections) > 1:
            metrics["ic_summaries"] = ic_sections

    if backtest_runs:
        for run in backtest_runs:
            run.pop("benchmark_report", None)
            for key in RATIO_KEYS:
                if key not in run:
                    continue
                status = ratio_status(run, key)
                if status.get("status") == "legacy_unknown":
                    run.setdefault("metric_status", {})[key] = dict(status)
                run[key] = comparable_ratio(run, key)
            run["backtest_signature"] = _build_backtest_signature(run)
        metrics["backtest_summary"] = backtest_runs[-1]
        metrics["backtest_runs"] = backtest_runs

    if diagnostics:
        metrics["synthesis_diagnostic"] = diagnostics[-1]
        metrics["synthesis_diagnostics"] = diagnostics

    if benchmark_reports:
        compact_reports = [
            _compact_benchmark_report(item) for item in benchmark_reports
        ]
        metrics["benchmark_report"] = compact_reports[-1]
        metrics["benchmark_reports"] = compact_reports
        # The bridge emits one P2 report and marks the trial that produced it.
        owners = [run for run in backtest_runs if run.get("trial_id") and (
            run.get("benchmark_report_path") or "benchmark_cache_hit" in run
        )]
        if len(compact_reports) == len(owners) == 1:
            owners[0]["benchmark_report"] = compact_reports[0]

    synthesis_names = list((config_payload.get("synthesis_methods") or {}).keys())
    if synthesis_names:
        metrics["synthesis_method_names"] = synthesis_names

    quality_metrics: Dict[str, Any] = {
        "has_ic_summary": "ic_summary" in metrics,
        "has_backtest_summary": "backtest_summary" in metrics,
        "has_synthesis_diagnostic": "synthesis_diagnostic" in metrics,
        "has_benchmark_report": "benchmark_report" in metrics,
    }
    if "ic_summary" in metrics:
        quality_metrics["ic_summary"] = metrics["ic_summary"]
        ic_summary = metrics["ic_summary"]
        if isinstance(ic_summary, Mapping):
            quality_metrics["overall_ic"] = ic_summary.get("overall_ic")
            quality_metrics["overall_ir"] = ic_summary.get("overall_ir")
            quality_metrics["periods"] = ic_summary.get("periods", {})
            quality_metrics["ir_periods"] = ic_summary.get("ir_periods", {})
    if "backtest_summary" in metrics:
        quality_metrics["backtest_summary"] = metrics["backtest_summary"]
        backtest_summary = metrics["backtest_summary"]
        if isinstance(backtest_summary, Mapping):
            for key in (
                "annual_return",
                "total_return",
                "max_drawdown",
                "sharpe_ratio",
                "sortino_ratio",
                "calmar_ratio",
                "trade_count",
                "top_pct",
            ):
                quality_metrics[key] = backtest_summary.get(key)
            if "metric_status" in backtest_summary:
                quality_metrics["metric_status"] = backtest_summary["metric_status"]
    if "synthesis_diagnostic" in metrics:
        quality_metrics["synthesis_diagnostic"] = metrics["synthesis_diagnostic"]

    if any(
        quality_metrics.get(key)
        for key in (
            "has_ic_summary",
            "has_backtest_summary",
            "has_synthesis_diagnostic",
            "has_benchmark_report",
        )
    ):
        metrics["quality_metrics"] = quality_metrics

    return metrics


def _extract_symbolic_factor_mining_metrics(stdout: str, stderr: str) -> Dict[str, Any]:
    payload: Dict[str, Any] = {}
    for text in (stdout, stderr):
        text = (text or "").strip()
        if not text:
            continue
        try:
            parsed = json.loads(text[text.find("{") :])
        except Exception:
            continue
        if isinstance(parsed, dict):
            payload = parsed
            break

    metrics: Dict[str, Any] = {}
    if not payload:
        return metrics

    metrics["pipeline_ok"] = payload.get("ok")
    metrics["pipeline_exit_code"] = payload.get("exit_code")
    if payload.get("failure_reason"):
        metrics["failure_reason"] = payload.get("failure_reason")
    error = payload.get("error")
    if isinstance(error, Mapping):
        if error.get("code"):
            metrics["error_code"] = error.get("code")
        if error.get("message"):
            metrics["error_message"] = error.get("message")
    metrics["symbolic_run_id"] = payload.get("run_id")
    metrics["symbolic_factor_file"] = payload.get("factor_file")
    best = payload.get("best_expression")
    if isinstance(best, Mapping):
        metrics["best_expression"] = best.get("expression")
        metrics["best_score"] = best.get("score")
        metrics["best_complexity"] = best.get("complexity")
        metrics["valid_metrics"] = best.get("valid_metrics", {})
    selected = payload.get("selected_best")
    if isinstance(selected, Mapping):
        metrics["selected_expression"] = selected.get("expression")
        metrics["selected_score"] = selected.get("score")
        metrics["selected_complexity"] = selected.get("complexity")
    post_rerank = payload.get("post_rerank")
    if isinstance(post_rerank, Mapping):
        metrics["post_rerank"] = {
            "enabled": post_rerank.get("enabled"),
            "required": post_rerank.get("required"),
            "dual_gate_passed": post_rerank.get("dual_gate_passed"),
            "selected_rank": post_rerank.get("selected_rank"),
            "selected_reason": post_rerank.get("selected_reason"),
            "quality_gate_failure_reason": post_rerank.get(
                "quality_gate_failure_reason"
            ),
            "top_k": post_rerank.get("top_k"),
            "seed_count": post_rerank.get("seed_count"),
            "seed_variant_lightweight_pass_count": post_rerank.get(
                "seed_variant_lightweight_pass_count"
            ),
            "qd_bucket_count": post_rerank.get("qd_bucket_count"),
        }
    panel = payload.get("panel")
    if isinstance(panel, Mapping):
        metrics["panel"] = dict(panel)
    validation = payload.get("validation")
    if isinstance(validation, Mapping):
        metrics["validation_ok"] = validation.get("ok")
    return metrics
