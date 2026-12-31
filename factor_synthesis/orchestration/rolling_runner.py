"""Three-stage rolling-window synthesis runner (planning, fit dispatch, aggregation)."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import duckdb
import numpy as np
import pandas as pd

from factor_synthesis.core import (
    LABEL_MODE_NEXT_REBALANCE_CLOSE,
    LABEL_MODE_NEXT_REBALANCE_OPEN,
    resolve_label_definition as core_resolve_label_definition,
)
from factor_synthesis.core.feature_preprocessor import (
    SIGNAL_CROSS_SECTION_ATTR, SignalCrossSection, restore_pandas_attrs, strip_pandas_attrs,
)
from factor_synthesis.core.factor_data_loader import (
    PIT_DYNAMIC_POOL_ATTR, PIT_NEUTRALIZATION_SAMPLE_ATTR, synthesis_neutralization_config,
    uses_live_dynamic_pool, uses_frozen_factor_bindings,
)
from factor_synthesis.factor_reader import DEFAULT_SLOT_ID
from factor_synthesis.pipeline.preprocessing import format_panel_time
from factor_synthesis.qlib_adapter.panel_purged_kfold import LabelIsolationError
from factor_synthesis.vectorbt_adapter.equity_runner.artifacts import (
    EXPERIMENT_SEMANTICS_VERSION, check_experiment_output, is_current_experiment,
    read_experiment_metadata,
)
from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider
from utils.config.schemas.synthesis import validate_synthesis_options
from utils.local_outputs import json_compatible, write_json
from utils.market_db.guards import require_single_market_db
from utils.market_db.identity import slot_market_db_identity
from utils.session_calendar import calendar_annual_periods

from .backtest_bridge import (
    build_backtest_signature as _build_backtest_signature,
    rebalance_plan_diagnostic_enabled,
    safe_float as _safe_float,
)
from .bundle_emitter import (
    build_lasso_bundle_model as _build_lasso_bundle_model,
    build_lasso_selection_record as _build_lasso_selection_record,
    build_lightgbm_bundle_payload as _build_lightgbm_bundle_payload,
    collect_lasso_model_artifacts as _collect_lasso_model_artifacts,
    finite_float as _finite_float,
    materialize_parent_baseline_contract as _materialize_parent_baseline_contract,
)
from .rebalance_plan import unified_holding_period

_LABEL_SCHEDULED_MODES = {
    LABEL_MODE_NEXT_REBALANCE_OPEN,
    LABEL_MODE_NEXT_REBALANCE_CLOSE,
}


def _uses_live_ashare_neutralization(synth, config, slot):
    if not (config.get("neutralization") or {}).get("enabled", False):
        return False
    from utils.data_store import binding_contract

    return (
        getattr(slot, "slot_id", DEFAULT_SLOT_ID) == DEFAULT_SLOT_ID
        and not uses_frozen_factor_bindings(synth.config, binding_contract(synth.config.get("data_bindings")))
    )


def _bounded_prediction_window(train_end, requested_days: int, analysis_end):
    predict_start = pd.to_datetime(train_end) + timedelta(days=1)
    predict_end = min(
        predict_start + timedelta(days=requested_days), pd.to_datetime(analysis_end)
    )
    return predict_start, predict_end, max((predict_end - predict_start).days, 0)


def _number_summary(values: List[Any]) -> Dict[str, Optional[float]]:
    numbers = [number for value in values if (number := _finite_float(value)) is not None]
    if not numbers:
        return {"median": None, "min": None, "max": None}
    return {
        "median": float(np.median(numbers)),
        "min": float(np.min(numbers)),
        "max": float(np.max(numbers)),
    }


def _model_attributions(method: str, model_info: Dict[str, Any]) -> Tuple[str, Dict[str, float]]:
    raw: Any
    if method == "lightgbm":
        raw = model_info.get("feature_importance", {})
        kind = "feature_importance"
    else:
        raw = model_info.get("coefficients", {})
        if isinstance(raw, dict) and isinstance(raw.get("global_coefficients"), dict):
            raw = raw["global_coefficients"]
        kind = "coefficient"
    if not isinstance(raw, dict):
        return kind, {}
    return kind, {
        str(factor): number
        for factor, value in raw.items()
        if (number := _finite_float(value)) is not None
    }


def _build_algorithm_model_evidence(
    *,
    method: str,
    synthesis_name: str,
    model_infos: List[dict],
    diagnostics: Dict[str, Any],
    synthesis_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the compact, model-family-aware evidence used by research agents."""
    outer_folds = diagnostics.get("outer_folds", []) if isinstance(diagnostics, dict) else []
    outer_by_start = {
        str(fold.get("start")): dict(fold)
        for fold in outer_folds
        if isinstance(fold, dict) and fold.get("start")
    }
    factor_values: Dict[str, List[float]] = {}
    factor_selected: Dict[str, int] = {}
    factor_survived: Dict[str, int] = {}
    factor_missing: Dict[str, List[float]] = {}
    factor_removed: Dict[str, int] = {}
    windows: List[Dict[str, Any]] = []

    for index, raw_info in enumerate(model_infos, start=1):
        info = raw_info if isinstance(raw_info, dict) else {}
        audit = info.get("training_window_audit")
        audit = audit if isinstance(audit, dict) else {}
        missing = audit.get("missing_rate_by_factor")
        missing = missing if isinstance(missing, dict) else {}
        removed = {str(value) for value in audit.get("removed_factors", [])}
        attribution_kind, attributions = _model_attributions(method, info)
        feature_names = {str(value) for value in info.get("feature_names", [])}
        ranked = sorted(attributions.items(), key=lambda item: (-abs(item[1]), item[0]))
        ranks = {factor: rank for rank, (factor, _value) in enumerate(ranked, start=1)}
        factors = []
        factor_universe = sorted(set(attributions) | set(missing) | removed | feature_names)
        for factor in factor_universe:
            value = attributions.get(factor)
            rank = ranks.get(factor)
            selected = value is not None and abs(value) > 1e-12
            factors.append(
                {
                    "factor_id": factor,
                    "attribution": value,
                    "abs_rank": rank,
                    "selected": selected,
                    "sign": (
                        1
                        if attribution_kind == "coefficient" and value is not None and value > 0
                        else -1
                        if attribution_kind == "coefficient" and value is not None and value < 0
                        else 0
                        if attribution_kind == "coefficient" and value is not None
                        else None
                    ),
                    "missing_rate": _finite_float(missing.get(factor)),
                    "removed": factor in removed,
                }
            )
            if value is not None:
                factor_values.setdefault(factor, []).append(value)
            factor_selected[factor] = factor_selected.get(factor, 0) + int(selected)
            factor_survived[factor] = factor_survived.get(factor, 0) + int(factor not in removed)
            factor_removed[factor] = factor_removed.get(factor, 0) + int(factor in removed)
            if (missing_value := _finite_float(missing.get(factor))) is not None:
                factor_missing.setdefault(factor, []).append(missing_value)

        prediction_start = str(info.get("predict_start") or info.get("validation_start") or "")
        prediction_end = str(info.get("predict_end") or info.get("validation_end") or "")
        window_outer = outer_by_start.get(prediction_start)
        if window_outer is None and index <= len(outer_folds) and isinstance(outer_folds[index - 1], dict):
            window_outer = dict(outer_folds[index - 1])
        outer_evidence = dict(window_outer or {})
        outer_evidence.setdefault("annual_return", None)
        outer_evidence.setdefault("sharpe_ratio", None)
        outer_evidence.setdefault("max_drawdown", None)
        outer_evidence.setdefault("observations", None)
        outer_evidence.setdefault("turnover", outer_evidence.get("mean_turnover"))
        outer_evidence.setdefault("cost_rate", diagnostics.get("cost_rate"))
        outer_evidence.setdefault("slippage", diagnostics.get("slippage"))
        outer_evidence.setdefault("realized_cost", None)
        if method == "pca":
            selection = {
                "n_components": info.get("n_components"),
                "feature_names": list(info.get("feature_names") or []),
            }
        elif method != "lightgbm":
            selection = _build_lasso_selection_record(info, synthesis_config or {})
        else:
            selection = {
                "cv_score": _finite_float(info.get("cv_score")),
                "cv_metric": info.get("cv_metric"),
                "cv_candidate_count": info.get("cv_candidate_count"),
                "cv_folds": info.get("cv_folds"),
                "cv_fallback_reason": info.get("cv_fallback_reason"),
                "n_selected": info.get("n_selected"),
                "n_features": info.get("n_features"),
            }
        pinball = {}
        if method == "lasso":
            for key in ("train_pinball", "validation_pinball"):
                if (score := _finite_float(info.get(key))) is not None:
                    pinball[key] = score
        windows.append(
            {
                "window": index,
                "dates": {
                    "train_start": info.get("train_start"),
                    "train_end": info.get("train_end"),
                    "validation_start": info.get("validation_start"),
                    "validation_end": info.get("validation_end"),
                    "prediction_start": prediction_start or None,
                    "prediction_end": prediction_end or None,
                },
                "model_family": method,
                "attribution_kind": attribution_kind,
                "factors": factors,
                "fit": {
                    "train_r2": _finite_float(info.get("train_r2", info.get("r2_score"))),
                    "validation_r2": _finite_float(info.get("validation_r2")),
                    **pinball,
                    "best_iteration": info.get("best_iteration"),
                    "objective": info.get("objective"),
                },
                "selection": selection,
                "training_audit": {
                    "survival_ratio": _finite_float(audit.get("survival_ratio")),
                    "surviving_factor_count": audit.get("surviving_factor_count"),
                    "removed_factors": sorted(removed),
                },
                "outer_fold": outer_evidence,
            }
        )

    factor_summary: Dict[str, Any] = {}
    window_count = len(windows)
    for factor in sorted(set(factor_values) | set(factor_survived)):
        values = factor_values.get(factor, [])
        nonzero = [value for value in values if abs(value) > 1e-12]
        signs = [1 if value > 0 else -1 for value in nonzero]
        factor_summary[factor] = {
            "selection_frequency": factor_selected.get(factor, 0) / window_count if window_count else 0.0,
            "window_survival_rate": factor_survived.get(factor, 0) / window_count if window_count else 0.0,
            "removed_window_count": factor_removed.get(factor, 0),
            "missing_rate": _number_summary(factor_missing.get(factor, [])),
            "attribution_median": float(np.median(values)) if values else None,
            "attribution_iqr": (
                float(np.percentile(values, 75) - np.percentile(values, 25)) if values else None
            ),
            "sign_stability": (
                max(signs.count(1), signs.count(-1)) / len(signs)
                if attribution_kind == "coefficient" and signs
                else None
            ),
            "mean_abs_drift": (
                float(np.mean(np.abs(np.diff(values)))) if len(values) > 1 else 0.0
            ),
        }

    return {
        "version": "1.0",
        "experiment_semantics_version": EXPERIMENT_SEMANTICS_VERSION,
        "synthesis_name": synthesis_name,
        "method": method,
        "windows": windows,
        "summary": {
            "window_count": window_count,
            "factors": factor_summary,
            "train_r2": _number_summary([window["fit"]["train_r2"] for window in windows]),
            "validation_r2": _number_summary(
                [window["fit"]["validation_r2"] for window in windows]
            ),
            "cv_score": _number_summary([window["selection"].get("cv_score") for window in windows]),
            "outer": {
                "worst_outer_fold": diagnostics.get("worst_outer_fold"),
                "annual_turnover": diagnostics.get("annual_turnover"),
                "net_annual_return": diagnostics.get("net_annual_return"),
                "net_max_drawdown": diagnostics.get("net_max_drawdown"),
            },
        },
    }


def _write_algorithm_model_evidence(
    output_dir: Optional[Path], evidence: Dict[str, Any], *, syntheses=None
) -> Optional[Path]:
    path = output_dir / "algorithm_model_evidence.json" if output_dir is not None else None
    if path is not None:
        check_experiment_output(path)
    syntheses = syntheses if syntheses is not None else {}
    if not is_current_experiment(evidence) or not all(map(is_current_experiment, syntheses.values())):
        raise ValueError("Incompatible experiment_semantics_version in synthesis evidence")
    name = str(evidence["synthesis_name"])
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, {
            "version": "1.0",
            "experiment_semantics_version": EXPERIMENT_SEMANTICS_VERSION,
            "syntheses": {**syntheses, name: evidence},
        })
    syntheses[name] = evidence
    return path


def _lasso_outer_fold_diagnostics(
    model_infos: List[dict],
    backtests: List[dict],
    *,
    periods_per_year: float = calendar_annual_periods(None),
) -> dict:
    """Summarize untouched rolling OOS returns by prediction window."""
    summary = next(
        (
            item
            for item in reversed(backtests)
            if isinstance(item.get("return_series_artifact"), dict)
        ),
        None,
    )
    if not summary:
        return {}
    path = Path(summary["return_series_artifact"].get("path", ""))
    if not path.exists():
        return {}
    returns = pd.read_csv(path, parse_dates=["date"]).set_index("date")["net_return"].sort_index()
    windows = sorted(
        (
            pd.Timestamp(info["validation_start"]),
            pd.Timestamp(info.get("validation_end")) if info.get("validation_end") else None,
        )
        for info in model_infos
        if info.get("validation_start")
    )
    folds = []
    bankrupt = []
    for index, (start, configured_end) in enumerate(windows):
        left = returns.index.searchsorted(start)
        next_start = windows[index + 1][0] if index + 1 < len(windows) else None
        if next_start is not None and (configured_end is None or configured_end >= next_start):
            right = returns.index.searchsorted(next_start)
            configured_end = None
        elif configured_end is not None:
            right = returns.index.searchsorted(configured_end, side="right")
        else:
            right = len(returns)
        fold = returns.iloc[left:right].dropna()
        # Preserve the window position used to join diagnostics to rolling model evidence.
        if configured_end is None and not fold.empty:
            configured_end = fold.index[-1]
        metrics = {
            "fold": index + 1,
            "start": format_panel_time(start),
            "end": format_panel_time(configured_end) if configured_end is not None else None,
            "observations": None,
            "annual_return": None,
            "annual_return_status": "empty",
            "sharpe_ratio": None,
            "max_drawdown": None,
        }
        folds.append(metrics)
        if fold.empty:
            continue
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            changes = fold.to_numpy(dtype=float)
            # Only a nonpositive gross return can take an initially positive NAV through zero.
            if (changes <= -1).any():
                status, annual_return = "bankrupt", None
                gross = 1.0 + changes
                signs = np.cumprod(np.sign(gross))
                log_size = np.cumsum(np.log(np.abs(gross)), dtype=np.longdouble)
                log_peak = np.maximum.accumulate(np.where(signs > 0, log_size, 0).clip(min=0))
                # A zero stays zero. Among negative NAVs the largest magnitude is worst.
                depth = np.max((log_size - log_peak)[signs < 0], initial=-np.inf)
                drawdown = -1.0 - float(np.exp(depth))
                bankrupt.append((depth, metrics))
            else:
                log_nav = np.log1p(changes).cumsum()
                log_peak = np.maximum.accumulate(log_nav.clip(min=0))
                drawdown = np.expm1((log_nav - log_peak).min())
                annual_return = _finite_float(np.expm1(log_nav[-1] * periods_per_year / len(fold)))
                status = "ok" if annual_return is not None else "overflow"
            volatility = fold.std()
            metrics.update(
                observations=len(fold),
                annual_return=annual_return,
                annual_return_status=status,
                sharpe_ratio=(
                    np.sqrt(periods_per_year) * fold.mean() / volatility if volatility > 0 else 0.0
                ),
                max_drawdown=drawdown,
            )
    if bankrupt:
        # Compare before rounding or overflow. max keeps the earliest fold on ties.
        worst = max(bankrupt, key=lambda pair: pair[0])[1]
    else:
        worst = min(
            (item for item in folds if item["annual_return"] is not None),
            key=lambda item: item["annual_return"],
            default=None,
        )
    return json_compatible({
        "method": "lasso",
        "outer_fold_count": len(folds),
        "outer_folds": folds,
        "worst_outer_fold": worst,
        "net_annual_return": _finite_float(summary.get("annual_return")),
        "net_max_drawdown": summary.get("max_drawdown"),
        "annual_turnover": summary.get("annual_turnover"),
        "cost_rate": summary.get("cost_rate"),
        "slippage": summary.get("slippage"),
    })


def _mean_or_none(values: List[float]) -> Optional[float]:
    return float(np.mean(values)) if values else None


def _max_or_none(values: List[float]) -> Optional[float]:
    return float(np.max(values)) if values else None


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _lightgbm_synthesis_diagnostics(
    *,
    config_path: str,
    synthesis_name: str,
    composite_name: str,
    synthesis_config: Dict[str, Any],
    model_infos: List[dict],
    final_composite: pd.Series,
    vectorbt_summaries: List[dict],
) -> Dict[str, Any]:
    importance_sums: List[float] = []
    nonzero_counts: List[float] = []
    blend_ratios: List[float] = []
    dynamic_blend_count = 0
    for info in model_infos:
        if not isinstance(info, dict):
            continue
        importances = info.get("feature_importance", {})
        if isinstance(importances, dict):
            values = [_safe_float(value) or 0.0 for value in importances.values()]
            importance_sums.append(float(sum(abs(value) for value in values)))
            nonzero_counts.append(float(sum(1 for value in values if abs(value) > 0.0)))
        blend_info = info.get("blend_info", {})
        if isinstance(blend_info, dict):
            if blend_info.get("dynamic_blend_enabled"):
                dynamic_blend_count += 1
            blend_ratio = _safe_float(blend_info.get("blend_ratio_used"))
        else:
            blend_ratio = None
        if blend_ratio is None:
            blend_ratio = _safe_float(info.get("blend_with_original_ratio"))
        if blend_ratio is not None:
            blend_ratios.append(blend_ratio)

    matching_backtests = [
        item
        for item in vectorbt_summaries
        if isinstance(item, dict)
        and item.get("factor_name") == composite_name
        and "error" not in item
    ]
    selected_backtest = matching_backtests[-1] if matching_backtests else {}
    composite_values = final_composite.dropna()
    composite_std = (
        _safe_float(composite_values.std()) if not composite_values.empty else None
    )
    return {
        "synthesis_name": synthesis_name,
        "composite_factor_name": composite_name,
        "method_family": "lightgbm",
        "factor_group": synthesis_config.get("factor_group"),
        "target_period": synthesis_config.get("target_period"),
        "config_sha256": _sha256_file(config_path)
        if config_path and os.path.exists(config_path)
        else "",
        "model_count": len([info for info in model_infos if isinstance(info, dict)]),
        "nonzero_feature_count_mean": _mean_or_none(nonzero_counts),
        "feature_importance_sum_mean": _mean_or_none(importance_sums),
        "final_composite_std": composite_std,
        "dynamic_blend_enabled_count": dynamic_blend_count,
        "blend_ratio_mean": _mean_or_none(blend_ratios),
        "blend_ratio_max": _max_or_none(blend_ratios),
        "backtest_signature": _build_backtest_signature(selected_backtest)
        if selected_backtest
        else {},
    }


# ---------------------------------------------------------------------------
# Stage 1: Window Planning & Data Preparation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RollingWindowTask:
    """One scheduled rolling train/predict window."""

    train_start: pd.Timestamp
    train_end: pd.Timestamp
    train_start_str: str
    train_end_str: str
    predict_start: pd.Timestamp
    predict_end: pd.Timestamp
    bounded_predict_window_days: int


@dataclass
class RollingExecutionPlan:
    """Prepared inputs and window schedule for rolling synthesis."""

    synthesis_name: str
    synthesis_config: dict
    method: str
    factor_group: str
    training_factor_names: List[str]
    all_factor_names: List[str]
    factor_df: pd.DataFrame
    forward_returns: pd.Series
    log_market_cap: pd.Series
    prepared_panel: Optional[Dict[str, Any]]
    market_inputs_kwargs: Dict[str, Any]
    model_output_dir: Optional[str]
    diagnostics_output_dir: Optional[Path]
    windows: List[RollingWindowTask]


@dataclass
class RollingFitState:
    """Mutable accumulator populated across dispatched rolling windows."""

    all_composite_factors: List[pd.Series] = field(default_factory=list)
    model_infos: List[dict] = field(default_factory=list)
    prev_pca_state: Optional[Dict[str, Any]] = None
    lasso_weight_rows: Optional[List[pd.Series]] = None
    lasso_selection_records: List[Dict[str, Any]] = field(default_factory=list)
    training_window_audits: List[Dict[str, Any]] = field(default_factory=list)


def plan_rolling_windows(
    *,
    start_date: str,
    end_date: str,
    train_window_days: int,
    predict_window_days: int,
    step_size_days: int,
) -> List[RollingWindowTask]:
    """Generate the non-leaking sequence of rolling train/predict window tasks."""
    # start_date defines the synthesis output start; the first training window ends at start_date.
    current_date = pd.to_datetime(start_date)
    end_date_dt = pd.to_datetime(end_date)
    tasks: List[RollingWindowTask] = []
    while current_date <= end_date_dt:
        train_start = current_date - timedelta(days=train_window_days)
        train_end = current_date
        predict_start, predict_end, bounded_days = _bounded_prediction_window(
            train_end,
            predict_window_days,
            end_date_dt,
        )
        tasks.append(
            RollingWindowTask(
                train_start=train_start,
                train_end=train_end,
                train_start_str=train_start.strftime("%Y-%m-%d"),
                train_end_str=train_end.strftime("%Y-%m-%d"),
                predict_start=predict_start,
                predict_end=predict_end,
                bounded_predict_window_days=bounded_days,
            )
        )
        current_date += timedelta(days=step_size_days)
    return tasks


def _inject_global_method_defaults(
    synth: Any, synthesis_config: dict, training_factor_names: List[str]
) -> List[str]:
    if "data_quality" not in synthesis_config and "data_quality" in synth.config:
        synthesis_config["data_quality"] = synth.config["data_quality"]
        synth.logger.info(f"应用全局 data_quality 配置: {synth.config['data_quality']}")

    if (
        "distribution_prefilter" not in synthesis_config
        and "distribution_prefilter" in synth.config
    ):
        synthesis_config["distribution_prefilter"] = synth.config["distribution_prefilter"]
        synth.logger.info(
            f"应用全局 distribution_prefilter 配置: enabled={synth.config['distribution_prefilter'].get('enabled', False)}"
        )

    blend_weights = synthesis_config.get("blend_weights", {})
    all_factor_names = list(training_factor_names)
    if blend_weights:
        blend_factor_names = set(blend_weights.keys())
        blend_only_factors = blend_factor_names - set(training_factor_names)
        if blend_only_factors:
            synth.logger.info(
                "[因子加载] blend_weights 包含 %d 个仅用于混合的因子（不参与LASSO训练）: %s",
                len(blend_only_factors),
                list(blend_only_factors),
            )
            all_factor_names.extend(list(blend_only_factors))
        else:
            synth.logger.info(
                "[因子加载] blend_weights 中的 %d 个因子均已在训练因子列表中",
                len(blend_factor_names),
            )

    synthesis_config["_training_factor_names"] = training_factor_names
    synth.logger.info(
        "[因子加载] 训练因子: %d 个, 总加载因子: %d 个 (包含 %d 个仅用于混合)",
        len(training_factor_names),
        len(all_factor_names),
        len(all_factor_names) - len(training_factor_names),
    )
    return all_factor_names


def _resolve_data_window(
    synth: Any,
    method: str,
    synthesis_config: Mapping[str, Any],
    all_factor_names: Sequence[str],
    start_date: str,
) -> Tuple[int, Optional[int], str, Any]:
    from factor_synthesis.pipeline.preprocessing import resolve_ts_preprocess_config

    raw_pre = synthesis_config.get("preprocess")
    preprocess_cfg = (raw_pre if raw_pre is not None else synthesis_config.get("preprocessing")) or {}
    standardize = bool(synthesis_config.get("standardize", True))
    _, uses_ts, ts_window, _, ts_max_staleness = resolve_ts_preprocess_config(
        preprocess_cfg, outer_cfg=synthesis_config, feature_names=list(all_factor_names), standardize=standardize,
    )
    train_window_days = 0 if method == "weighted_sum" else synth.config["rolling_window"]["train_window_days"]
    ws_ts_window: Optional[int] = ts_window if (method == "weighted_sum" and uses_ts) else None
    lookback_span: Optional[int] = (
        (int(ts_window) if ts_max_staleness == "unbounded" else max(int(ts_window), int(ts_max_staleness)))
        if (uses_ts and ts_window is not None)
        else None
    )
    buffer_days = max(30, lookback_span * 2 + 15) if lookback_span is not None else 30
    start_ts = pd.to_datetime(start_date)
    data_start_dt = start_ts - timedelta(days=train_window_days + buffer_days)
    active_slot = synth._get_slot() if synth._use_slot_feeds() else None
    cal = getattr(active_slot, "calendar", None) if active_slot is not None else getattr(synth, "trading_calendar", None)
    if cal is None and callable(getattr(synth, "_get_price_conn", None)):
        conn = synth._get_price_conn()
        if conn is not None:
            from utils.trading_calendar import load_trading_calendar
            cal = load_trading_calendar(conn)
    if cal is not None:
        cal_start = pd.Timestamp(cal.start)
        if uses_ts and lookback_span is not None and start_ts >= cal_start:
            sessions = cal.sessions(cal_start, min(pd.Timestamp(cal.end), start_ts))
            if len(sessions):
                anchor_pos = sessions.searchsorted(start_ts - timedelta(days=train_window_days), side="left")
                data_start_dt = min(data_start_dt, sessions[max(0, anchor_pos - lookback_span)])
        if data_start_dt < cal_start <= start_ts:
            data_start_dt = cal_start
    data_start_date = data_start_dt.strftime("%Y-%m-%d")
    synth.logger.info(
        f"[日期范围] 合成结果范围: {start_date} ~ {synth.config['analysis_period']['end_date']}, "
        f"数据读取范围自动扩展为: {data_start_date} ~ {synth.config['analysis_period']['end_date']} "
        f"(向前扩展 {train_window_days}+{buffer_days} 天以满足训练窗口需求)"
    )
    return train_window_days, ws_ts_window, data_start_date, active_slot


def _merge_backfill_attrs(
    frame_attrs: Mapping[str, Any],
    backfill_attrs: Mapping[str, Any],
    *,
    market_factor_inputs: Any,
    panel_date_alignment: Any,
) -> Dict[str, Any]:
    """Combine compatible source and TS calendar metadata after backfill."""
    merged: Dict[str, Any] = {**backfill_attrs, **frame_attrs}
    main_sample = frame_attrs.get(SIGNAL_CROSS_SECTION_ATTR)
    earlier_sample = backfill_attrs.get(SIGNAL_CROSS_SECTION_ATTR)
    if main_sample is not None and earlier_sample is not None:
        dates = earlier_sample.frame.index.get_level_values("date")
        earlier_rows = earlier_sample.frame.loc[dates < main_sample.trade_dates.min()]
        trade_dates = main_sample.trade_dates.combine_first(earlier_sample.trade_dates)
        sample = pd.concat([earlier_rows, main_sample.frame]).sort_index()
        merged[SIGNAL_CROSS_SECTION_ATTR] = SignalCrossSection(sample, trade_dates)
    for key in ("_ts_trading_dates", "_ts_raw_dates"):
        by_ts = {
            pd.Timestamp(v): v if isinstance(v, str) else pd.Timestamp(v).isoformat()
            for v in (*(frame_attrs.get(key) or ()), *(backfill_attrs.get(key) or ()))
            if pd.notna(pd.Timestamp(v))
        }
        if by_ts:
            merged[key] = tuple(by_ts[ts] for ts in sorted(by_ts))
    sm_a, sm_b = frame_attrs.get("_ts_session_map"), backfill_attrs.get("_ts_session_map")
    if sm_a is not None or sm_b is not None:
        merged["_ts_session_map"] = {**(sm_b or {}), **(sm_a or {})}
    dbs = [*(frame_attrs.get("market_databases") or ()), *(backfill_attrs.get("market_databases") or ())]
    if dbs:
        seen = set()
        merged["market_databases"] = [
            d for d in dbs if not ((m := tuple(sorted(d.items())) if isinstance(d, Mapping) else d) in seen or seen.add(m))
        ]
    if market_factor_inputs is not None:
        merged["market_factor_inputs"] = market_factor_inputs
    if panel_date_alignment is not None:
        merged["panel_date_alignment"] = panel_date_alignment
    return merged


def _backfill_weighted_sum_ts(
    synth: Any,
    frame: pd.DataFrame,
    *,
    synthesis_config: Mapping[str, Any],
    all_factor_names: List[str],
    all_pool_stocks: Optional[set],
    active_slot: Any,
    start_date: str,
    end_date: str,
    data_start_date: str,
    ws_ts_window: int,
    market_factor_inputs: Any,
    panel_date_alignment: Any,
) -> pd.DataFrame:
    orig_attrs = dict(getattr(frame, "attrs", {}) or {})
    plain_frame = strip_pandas_attrs(frame)
    weights_cfg = synthesis_config.get("weights") or {}
    used_cols = [
        f for f in all_factor_names
        if f in plain_frame.columns and (not weights_cfg or abs(float(weights_cfg.get(f, 0.0))) > 0.0)
    ]
    if not used_cols:
        return frame

    from factor_synthesis.pipeline.preprocessing import resolve_ts_preprocess_config
    from utils.strategy_kernel import _align_timestamp_to_index, resolve_preprocess_method

    raw_pre = synthesis_config.get("preprocess")
    preprocess_cfg = (raw_pre if raw_pre is not None else synthesis_config.get("preprocessing")) or {}
    preprocess, _, ts_window, _, ts_max_staleness = resolve_ts_preprocess_config(
        preprocess_cfg,
        outer_cfg=synthesis_config,
        feature_names=list(all_factor_names),
        standardize=bool(synthesis_config.get("standardize", True)),
    )
    dates = plain_frame.index.get_level_values("date")
    start = _align_timestamp_to_index(start_date, dates)
    end = _align_timestamp_to_index(end_date, dates)
    if dates.tz is not None and pd.Timestamp(end_date).tz is None and end == end.normalize():
        end += pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    valid = plain_frame[used_cols].replace([np.inf, -np.inf], np.nan).notna()
    # Every valid observation before the first evaluation value is before start.
    present = valid.loc[(dates >= start) & (dates <= end)].groupby(level="stock_code").any()
    prior_counts = valid.loc[dates < start].groupby(level="stock_code").sum()
    deficits = present & prior_counts.reindex(present.index, fill_value=0).lt(ts_window or ws_ts_window)
    if ts_max_staleness == "unbounded" and synth.config.get("missing_data_strategy") == "ffill":
        default_mode = resolve_preprocess_method(preprocess, "ALL", default="none")
        zscore_cols = [
            f for f in used_cols
            if resolve_preprocess_method(preprocess, f, default=default_mode) == "time_series_zscore"
        ]
        # Rolling mean and variance carry floating-point state from earlier windows.
        deficits[zscore_cols] = present[zscore_cols]
    deficits = deficits.loc[deficits.any(axis=1)]
    if deficits.empty:
        return frame

    cal = None
    if active_slot is not None:
        cal = active_slot.calendar
    else:
        try:
            from utils.trading_calendar import load_trading_calendar

            cal = load_trading_calendar(synth._get_price_conn())
        except Exception as exc:
            synth.logger.warning(
                "time-series backfill skipped: trading calendar unavailable (%s)", exc
            )
            cal = None
    live_neutralization = _uses_live_ashare_neutralization(synth, synthesis_config, active_slot)
    dynamic_pool = (synth.config.get("stock_pool") or {}).get("use_dynamic_pools", False)
    earliest_start: Optional[str] = None
    if cal is not None:
        if ts_max_staleness == "unbounded":
            earliest_start = pd.Timestamp(cal.start).strftime("%Y-%m-%d")
            if live_neutralization and dynamic_pool and earliest_start < data_start_date:
                from factor_synthesis.core.pool_manager import earliest_neutralization_pool_date
                from slots.jq_ashare_local.feed import PRICE_TABLES

                get_conn = getattr(synth, "_get_price_conn", None)
                conn = get_conn() if get_conn is not None else None
                if conn is None:
                    conn = active_slot.aux_features.connection
                first_pool = earliest_neutralization_pool_date(
                    conn, synth.config, getattr(synth, "price_table", None) or PRICE_TABLES["1d"], data_start_date,
                )
                earliest_start = max(earliest_start, first_pool) if first_pool else None
        else:
            start_day = min(pd.Timestamp(start_date).normalize(), pd.Timestamp(cal.end))
            if start_day >= pd.Timestamp(cal.start):
                sessions = cal.sessions(cal.start, start_day)
                if not sessions.empty:
                    idx = max(0, len(sessions) - 1 - (int(ts_max_staleness) + 2))
                    earliest_start = pd.Timestamp(sessions[idx]).strftime("%Y-%m-%d")
    if earliest_start is None or earliest_start >= data_start_date:
        return frame

    neu_enabled = bool((synthesis_config.get("neutralization") or {}).get("enabled", False))
    if live_neutralization:
        backfill_filter = None
    elif neu_enabled and dynamic_pool:
        backfill_filter = synth._get_all_pool_stocks(earliest_start, end_date)
    else:
        backfill_filter = all_pool_stocks if neu_enabled else set(deficits.index)
    backfill = synth.load_factor_data(
        all_factor_names,
        earliest_start,
        end_date,
        stock_filter=backfill_filter,
        neutralization_config=synthesis_neutralization_config(synthesis_config, method="weighted_sum"),
    )
    require_single_market_db(frame, backfill, slot_market_db_identity(active_slot))
    backfill_attrs = dict(getattr(backfill, "attrs", {}) or {})
    backfill = strip_pandas_attrs(backfill)
    if not (backfill_attrs.get(PIT_NEUTRALIZATION_SAMPLE_ATTR) or backfill_attrs.get(PIT_DYNAMIC_POOL_ATTR)):
        backfill = synth._apply_dynamic_stock_pool_filter(backfill, start_date=earliest_start, end_date=end_date)
    backfill = backfill.sort_index()
    if getattr(synth, "skip_months_training", False) and getattr(synth, "skip_months", None):
        backfill = synth._apply_skip_months(backfill)
    if backfill.empty:
        return frame
    # Shift and PIT membership can delay the first usable row past the read bound.
    history_dates = backfill.index.get_level_values("date")
    history = backfill.loc[history_dates < start, used_cols].replace([np.inf, -np.inf], np.nan)
    needed = deficits.reindex(history.index.get_level_values("stock_code"), fill_value=False)
    missing = ~valid.reindex(history.index, fill_value=False)
    history = history.where(needed.set_axis(history.index) & missing).dropna(how="all")
    out = plain_frame
    if not history.empty:
        restored = plain_frame.reindex(history.index)
        restored[used_cols] = history.combine_first(restored[used_cols])
        out = pd.concat([plain_frame.loc[~plain_frame.index.isin(history.index)], restored]).sort_index()
    merged_attrs = _merge_backfill_attrs(
        orig_attrs,
        backfill_attrs,
        market_factor_inputs=market_factor_inputs,
        panel_date_alignment=panel_date_alignment,
    )
    return restore_pandas_attrs(out, merged_attrs)


def _load_filtered_factor_panel(
    synth: Any,
    *,
    method: str,
    synthesis_config: Mapping[str, Any],
    all_factor_names: List[str],
    start_date: str,
    end_date: str,
    data_start_date: str,
    ws_ts_window: Optional[int],
    active_slot: Any,
    pool_state: Dict[str, Optional[set]],
) -> pd.DataFrame:
    from utils.data_store import binding_contract

    live_neutralization = _uses_live_ashare_neutralization(synth, synthesis_config, active_slot)
    bound = uses_frozen_factor_bindings(synth.config, binding_contract(synth.config.get("data_bindings")))
    loader_resolves_pool = live_neutralization or uses_live_dynamic_pool(
        synth.config, bound=bound, slot_id=getattr(active_slot, "slot_id", DEFAULT_SLOT_ID),
    )
    if not loader_resolves_pool and pool_state["stocks"] is None and synth.config.get(
        "stock_pool", {}
    ).get("use_dynamic_pools", False):
        pool_state["stocks"] = synth._get_all_pool_stocks(data_start_date, end_date)
    frame = synth.load_factor_data(
        all_factor_names,
        data_start_date,
        end_date,
        stock_filter=None if loader_resolves_pool else pool_state["stocks"],
        neutralization_config=synthesis_neutralization_config(synthesis_config, method=method),
    )
    require_single_market_db(frame, slot_market_db_identity(active_slot))
    orig_attrs = dict(getattr(frame, "attrs", {}) or {})
    market_factor_inputs = orig_attrs.get("market_factor_inputs")
    panel_date_alignment = orig_attrs.get("panel_date_alignment")
    frame = strip_pandas_attrs(frame)
    if orig_attrs.get(PIT_NEUTRALIZATION_SAMPLE_ATTR) or orig_attrs.get(PIT_DYNAMIC_POOL_ATTR):
        if not frame.empty:
            pool_state["stocks"] = set(frame.index.get_level_values("stock_code"))
    else:
        frame = synth._apply_dynamic_stock_pool_filter(frame, start_date=data_start_date, end_date=end_date)
    frame = frame.sort_index()
    if getattr(synth, "skip_months_training", False) and getattr(synth, "skip_months", None):
        frame = synth._apply_skip_months(frame)
    frame = restore_pandas_attrs(frame, orig_attrs)
    if method == "weighted_sum" and ws_ts_window is not None and not frame.empty:
        frame = _backfill_weighted_sum_ts(
            synth,
            frame,
            synthesis_config=synthesis_config,
            all_factor_names=all_factor_names,
            all_pool_stocks=pool_state["stocks"],
            active_slot=active_slot,
            start_date=start_date,
            end_date=end_date,
            data_start_date=data_start_date,
            ws_ts_window=ws_ts_window,
            market_factor_inputs=market_factor_inputs,
            panel_date_alignment=panel_date_alignment,
        )
    return frame


def _prepare_size_conditional_inputs(
    synth: Any,
    *,
    synthesis_name: str,
    synthesis_config: dict,
    all_factor_names: List[str],
    effective_label: Mapping[str, Any],
    data_start_date: str,
    end_date: str,
    frame: pd.DataFrame,
    all_pool_stocks: Optional[set],
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    if frame.empty:
        raise ValueError(f"无因子数据可用于 {synthesis_name}")
    size_cfg = synthesis_config.get("size_conditioning", {})
    prepared_cache_cfg = size_cfg.get("prepared_cache", {})
    market_factor_inputs = frame.attrs.get("market_factor_inputs")
    plain_frame = strip_pandas_attrs(frame)
    aligned_factor_panel = {
        "columns": list(plain_frame.columns),
        "dtypes": [str(dtype) for dtype in plain_frame.dtypes],
        "sha256": hashlib.sha256(
            pd.util.hash_pandas_object(plain_frame, index=True).to_numpy(dtype="<u8").tobytes()
        ).hexdigest(),
    }
    if context := frame.attrs.get(SIGNAL_CROSS_SECTION_ATTR):
        aligned_factor_panel["signal_sample_sha256"] = hashlib.sha256(
            pd.util.hash_pandas_object(context.frame, index=True).to_numpy(dtype="<u8").tobytes()
        ).hexdigest()
    price_source = synth.config.get("database", {}).get("price_db", {}).get("duckdb_path")
    from utils.trading_calendar import load_trading_calendar

    market_cap_calendar = load_trading_calendar(synth._get_price_conn())
    market_cap_sessions = market_cap_calendar.sessions(data_start_date, end_date)
    market_cap_alignment = {
        "contract": "market-cap-calendar-shift1-v1",
        "calendar_id": market_cap_calendar.calendar_id,
        "sessions_sha256": hashlib.sha256(
            json.dumps(
                market_cap_sessions.strftime("%Y-%m-%d").tolist(),
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
        "start": pd.Timestamp(data_start_date).normalize().strftime("%Y-%m-%d"),
        "end": pd.Timestamp(end_date).normalize().strftime("%Y-%m-%d"),
    }
    # Runtime metadata from a previous window/run cannot identify this producer.
    snapshot_config = dict(synthesis_config)
    for key in (
        "_label_exit_dates",
        "_label_trading_calendar",
        "_label_effective_period",
        "_label_calendar_source",
    ):
        snapshot_config.pop(key, None)
    snapshot_config["_effective_label_definition"] = dict(effective_label)
    load_snapshot_fn = synth._resolve_pipeline_symbol("load_or_build_size_conditional_snapshot")
    prepare_panel_fn = synth._resolve_pipeline_symbol("prepare_size_conditional_panel")
    snapshot_identity_fn = synth._resolve_pipeline_symbol("size_conditional_snapshot_identity")
    source_markers = {
        "market_cap_alignment": market_cap_alignment,
        "market_factor_inputs": market_factor_inputs,
        "aligned_factor_panel": aligned_factor_panel,
    }
    plan = getattr(synth, "_active_rebalance_plan", None)
    if plan is not None:
        source_markers["rebalance_plan"] = plan.identity()
    snapshot_identity = snapshot_identity_fn(
        synth.config,
        snapshot_config,
        all_factor_names,
        data_start_date,
        end_date,
        [price_source] if price_source else [],
        source_markers=source_markers,
    )

    def _build_prepared_panel():
        returns = synth.calculate_forward_returns(frame, synthesis_config.get("target_period", 5))
        market_cap = synth._load_market_cap_data(
            data_start_date,
            end_date,
            stock_filter=all_pool_stocks,
            trading_calendar=market_cap_calendar,
        )
        return prepare_panel_fn(synth, frame, returns, market_cap, snapshot_config)

    cache_root = Path(
        prepared_cache_cfg.get("cache_root")
        or synth.config.get("cache_settings", {}).get("cache_dir", "./cache/factor_data")
    )
    prepared_panel, snapshot_info = load_snapshot_fn(
        cache_root,
        snapshot_identity,
        _build_prepared_panel,
        enabled=bool(prepared_cache_cfg.get("enabled", True)),
        logger=synth.logger,
    )
    if snapshot_info.get("status") == "hit" and effective_label.get("mode") in _LABEL_SCHEDULED_MODES:
        # The snapshot skips the builder and its observation of the original panel.
        try:
            top_k_cfg = synth.config.get("performance_evaluation", {}).get("top_k_strategy", {})
            frequency = getattr(synth, "frequency", "1d")
            if rebalance_plan_diagnostic_enabled(synth, top_k_cfg, frequency):
                dates = pd.DatetimeIndex(frame.index.get_level_values("date"))
                if dates.tz is None and dates.equals(dates.normalize()):
                    synth._label_rebalance_dates(frame)
        except (KeyError, OSError, OverflowError, RuntimeError, TypeError, ValueError, duckdb.Error):
            synth.logger.debug("Unable to observe rebalance plan on prepared snapshot hit", exc_info=True)
    synthesis_config.update(prepared_panel["label_context"])
    synthesis_config["_prepared_snapshot"] = snapshot_info
    synth.logger.info(
        "[SIZE_PREPARED_CACHE] status=%s key=%s",
        snapshot_info.get("status"),
        snapshot_info.get("key"),
    )
    return prepared_panel["predict_factors"], prepared_panel["raw_returns"], prepared_panel


def _run_weighted_sum_path(
    synth: Any,
    *,
    synthesis_name: str,
    method: str,
    synthesis_config: dict,
    training_factor_names: List[str],
    factor_df: pd.DataFrame,
    market_inputs_kwargs: Dict[str, Any],
) -> None:
    synth.logger.info(f"使用 weighted_sum 固定权重合成: {synthesis_name}")
    synth._record_bundle_synthesis(
        synthesis_name=synthesis_name,
        method=method,
        synthesis_config=synthesis_config,
        training_factor_names=training_factor_names,
        factor_df=factor_df,
        model_artifact_files=[],
    )
    run_weighted_sum_fn = synth._resolve_pipeline_symbol("run_weighted_sum_synthesis")
    run_weighted_sum_fn(synth, synthesis_name, synthesis_config, factor_df, **market_inputs_kwargs)
    weights_dir = synth.config.get("output_settings", {}).get("weights_output_dir", "./results")
    ws_bundle = Path(weights_dir) / f"weighted_sum_bundle_{synthesis_name}.json"
    syntheses_map = getattr(synth, "_bundle_syntheses", {})
    ws_entry = syntheses_map.get(synthesis_name)
    if ws_entry is not None and ws_bundle.is_file():
        ws_entry["model_artifact_files"] = [("model_bundle", str(ws_bundle.resolve()))]
    if synth._last_bundle_synthesis is not None and ws_bundle.is_file():
        synth._last_bundle_synthesis["model_artifact_files"] = [
            ("model_bundle", str(ws_bundle.resolve()))
        ]


def prepare_rolling_execution(
    synth: Any, synthesis_name: str, synthesis_config: dict
) -> Optional[RollingExecutionPlan]:
    """Stage 1: resolve label/data contracts, load panels, and plan rolling windows."""
    synth.logger.info(f"开始滚动窗口合成: {synthesis_name}")

    validate_synthesis_options(synthesis_config)
    factor_group = synthesis_config["factor_group"]
    training_factor_names = list(synth.config["factor_groups"][factor_group]["factors"])
    method = synthesis_config["method"]
    unified_step = unified_holding_period(synth.config, getattr(synth, "frequency", "1d"), method)
    label_fn = synth._runtime_dep("core_resolve_label_definition", core_resolve_label_definition)
    effective_label = label_fn(synth.config.get("label_definition"))
    label_mode = effective_label["mode"]
    if label_mode in _LABEL_SCHEDULED_MODES:
        top_k_cfg = synth.config.get("performance_evaluation", {}).get("top_k_strategy", {})
        holding_period = max(1, int(top_k_cfg.get("holding_period", 1)))
        cadence = synth.config.get("stock_pool", {}).get("rebalance_schedule", "weekly")
        cadence_days = {"daily": 1, "weekly": 5, "monthly": 23, "quarterly": 66}
        embargo_days = int(
            effective_label.get("embargo_trading_days")
            or cadence_days.get(str(cadence).strip().lower(), 5) * holding_period
        )
        synthesis_config["_label_embargo_days"] = embargo_days
        synthesis_config["_label_inner_embargo_observations"] = 1
        synth.logger.info("[LABEL] 有效合同=%s，outer embargo=%d个交易日", effective_label, embargo_days)

    if label_mode not in _LABEL_SCHEDULED_MODES and synth._maybe_reuse_synthesis(
        synthesis_name, synthesis_config, method
    ):
        synth.logger.info(f"[REUSE] 合成复用完成，跳过完整滚动合成: {synthesis_name}")
        return None

    all_factor_names = _inject_global_method_defaults(
        synth, synthesis_config, training_factor_names
    )
    start_date = synth.config["analysis_period"]["start_date"]
    end_date = synth.config["analysis_period"]["end_date"]
    train_window_days, ws_ts_window, data_start_date, active_slot = _resolve_data_window(
        synth, method, synthesis_config, all_factor_names, start_date
    )
    if unified_step is not None:
        synth._prepare_unified_rebalance_plan(data_start_date, end_date, unified_step, active_slot)

    pool_state: Dict[str, Optional[set]] = {"stocks": None}
    loaded_frame = _load_filtered_factor_panel(
        synth,
        method=method,
        synthesis_config=synthesis_config,
        all_factor_names=all_factor_names,
        start_date=start_date,
        end_date=end_date,
        data_start_date=data_start_date,
        ws_ts_window=ws_ts_window,
        active_slot=active_slot,
        pool_state=pool_state,
    )

    prepared_panel: Optional[Dict[str, Any]] = None
    forward_returns = pd.Series(dtype=float)
    log_market_cap = pd.Series(dtype=float)
    if method == "size_conditional_elasticnet":
        factor_df, forward_returns, prepared_panel = _prepare_size_conditional_inputs(
            synth,
            synthesis_name=synthesis_name,
            synthesis_config=synthesis_config,
            all_factor_names=all_factor_names,
            effective_label=effective_label,
            data_start_date=data_start_date,
            end_date=end_date,
            frame=loaded_frame,
            all_pool_stocks=pool_state["stocks"],
        )
    else:
        factor_df = loaded_frame

    market_inputs_kwargs: Dict[str, Any] = {}
    if synth._use_slot_feeds() or getattr(synth, "factor_values_store", None) is not None:
        market_inputs_kwargs = {
            "slot": active_slot,
            "slot_id": synth._slot_id,
            "frequency": synth.frequency,
            "factor_values_store": synth.factor_values_store,
            "factor_identities": synth.factor_identities,
        }

    if method == "weighted_sum":
        _run_weighted_sum_path(
            synth,
            synthesis_name=synthesis_name,
            method=method,
            synthesis_config=synthesis_config,
            training_factor_names=training_factor_names,
            factor_df=factor_df,
            market_inputs_kwargs=market_inputs_kwargs,
        )
        return None

    if factor_df.empty:
        raise RuntimeError(f"no factor data for {synthesis_name}")

    if method in ["lasso", "lightgbm", "pca"]:
        target_period = synthesis_config.get("target_period", 5)
        forward_returns = synth.calculate_forward_returns(factor_df, target_period)
        if forward_returns.attrs.get("label_exit_dates"):
            synthesis_config["_label_exit_dates"] = dict(forward_returns.attrs["label_exit_dates"])
            synthesis_config["_effective_label_definition"] = dict(effective_label)

    rolling_cfg = synth.config["rolling_window"]
    step_size_days = rolling_cfg["step_size_days"]
    predict_window_days = rolling_cfg["predict_window_days"]
    windows = plan_rolling_windows(
        start_date=start_date,
        end_date=end_date,
        train_window_days=train_window_days,
        predict_window_days=predict_window_days,
        step_size_days=step_size_days,
    )

    model_output_dir = None
    if method == "lightgbm":
        output_settings = synth.config.get("output_settings", {})
        base_model_dir = output_settings.get("model_output_dir", "./results/lightgbm_models")
        try:
            os.makedirs(base_model_dir, exist_ok=True)
        except Exception as exc:
            synth.logger.error(f"创建 LightGBM 模型输出目录失败: {exc}")
        model_output_dir = base_model_dir

    raw_diag_dir = synth.config.get("output_settings", {}).get("diagnostics_output_dir")
    diagnostics_output_dir = Path(raw_diag_dir).expanduser() if raw_diag_dir else None

    first_train_start = (pd.to_datetime(start_date) - timedelta(days=train_window_days)).strftime("%Y-%m-%d")
    synth.logger.info(
        f"滚动窗口参数: 训练窗口={train_window_days}天, "
        f"预测窗口={predict_window_days}天, 步长={step_size_days}天, "
        f"首个训练期: {first_train_start} ~ {pd.to_datetime(start_date).strftime('%Y-%m-%d')}"
    )
    return RollingExecutionPlan(
        synthesis_name=synthesis_name,
        synthesis_config=synthesis_config,
        method=method,
        factor_group=factor_group,
        training_factor_names=training_factor_names,
        all_factor_names=all_factor_names,
        factor_df=factor_df,
        forward_returns=forward_returns,
        log_market_cap=log_market_cap,
        prepared_panel=prepared_panel,
        market_inputs_kwargs=market_inputs_kwargs,
        model_output_dir=model_output_dir,
        diagnostics_output_dir=diagnostics_output_dir,
        windows=windows,
    )


# ---------------------------------------------------------------------------
# Stage 2: Fit Dispatch
# ---------------------------------------------------------------------------


def _write_training_window_audits(
    diagnostics_output_dir: Optional[Path],
    synthesis_name: str,
    method: str,
    training_window_audits: List[Dict[str, Any]],
) -> None:
    if diagnostics_output_dir is None:
        return
    diagnostics_output_dir.mkdir(parents=True, exist_ok=True)
    (diagnostics_output_dir / "training_window_factor_audit.json").write_text(
        json.dumps(
            {
                "synthesis_name": synthesis_name,
                "method": method,
                "windows": training_window_audits,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _record_survival_failure(
    plan: RollingExecutionPlan,
    window: RollingWindowTask,
    state: RollingFitState,
    exc: Any,
) -> None:
    state.training_window_audits.append(
        {
            "train_start": window.train_start_str,
            "train_end": window.train_end_str,
            "status": "failed_survival_gate",
            **exc.audit,
        }
    )
    _write_training_window_audits(
        plan.diagnostics_output_dir,
        plan.synthesis_name,
        plan.method,
        state.training_window_audits,
    )


def _record_supervised_window_outcome(
    synth: Any,
    plan: RollingExecutionPlan,
    window: RollingWindowTask,
    state: RollingFitState,
    composite_result: pd.Series,
    model_info: Any,
) -> None:
    if isinstance(model_info, dict):
        model_info.setdefault("train_start", window.train_start_str)
        model_info.setdefault("train_end", window.train_end_str)
        model_info.setdefault("predict_start", window.predict_start.strftime("%Y-%m-%d"))
        model_info.setdefault(
            "predict_end",
            model_info.get("validation_end") or window.predict_end.strftime("%Y-%m-%d"),
        )
    if not composite_result.empty:
        state.all_composite_factors.append(composite_result)
        state.model_infos.append(model_info)
    if (
        plan.method == "lasso"
        and isinstance(model_info, dict)
        and (
            model_info.get("alpha") is not None
            or model_info.get("validation_start") is not None
        )
    ):
        state.lasso_selection_records.append(
            _build_lasso_selection_record(model_info, plan.synthesis_config)
        )
    if isinstance(model_info, dict) and model_info.get("training_window_audit"):
        state.training_window_audits.append(
            {
                "train_start": window.train_start_str,
                "train_end": window.train_end_str,
                "status": "passed",
                **model_info["training_window_audit"],
            }
        )
    if (
        state.lasso_weight_rows is not None
        and isinstance(model_info, dict)
        and model_info.get("coefficients")
    ):
        try:
            weight_series = pd.Series(
                model_info.get("coefficients", {}), name=model_info.get("validation_start")
            )
            state.lasso_weight_rows.append(weight_series)
        except Exception as exc:
            synth.logger.warning(f"记录LASSO权重失败: {exc}")


def dispatch_single_window(
    synth: Any,
    plan: RollingExecutionPlan,
    window: RollingWindowTask,
    state: RollingFitState,
) -> None:
    """Dispatch one rolling window fit and collect outputs/audits."""
    synth.logger.info(
        f"处理窗口: 训练期 {window.train_start_str} ~ {window.train_end_str}, "
        f"预测期 {window.predict_start.strftime('%Y-%m-%d')} ~ {window.predict_end.strftime('%Y-%m-%d')}"
    )
    method = plan.method
    if method == "pca":
        run_pca_fn = synth._resolve_pipeline_symbol("run_pca_synthesis")
        composite_results, model_info = run_pca_fn(
            synth,
            plan.factor_df,
            plan.forward_returns,
            window.train_start_str,
            window.train_end_str,
            plan.synthesis_config,
            prev_components=state.prev_pca_state,
            **plan.market_inputs_kwargs,
        )
        if composite_results:
            state.all_composite_factors.extend(composite_results)
            state.model_infos.append(model_info)
            if (
                isinstance(model_info, dict)
                and model_info.get("components") is not None
                and model_info.get("feature_names")
            ):
                state.prev_pca_state = {
                    "components": model_info["components"],
                    "feature_names": model_info["feature_names"],
                }
        return

    dispatch_specs = {
        "lasso": ("Lasso", "run_lasso_synthesis"),
        "lightgbm": ("LightGBM", "run_lightgbm_synthesis"),
        "size_conditional_elasticnet": ("SizeConditionalElasticNet", "run_size_conditional_synthesis"),
    }
    if method not in dispatch_specs:
        return
    pool_label, symbol_name = dispatch_specs[method]
    insufficient_error_cls = synth._resolve_pipeline_symbol("InsufficientSurvivingFactorsError")
    fit_fn = synth._resolve_pipeline_symbol(symbol_name)
    daily_pools = synth._compute_predict_period_dynamic_pools(
        window.train_end, window.bounded_predict_window_days, method_name=pool_label
    )
    try:
        if method == "lasso":
            composite_result, model_info = fit_fn(
                synth,
                plan.factor_df,
                plan.forward_returns,
                window.train_start_str,
                window.train_end_str,
                plan.synthesis_config,
                daily_pools=daily_pools,
                **plan.market_inputs_kwargs,
            )
        elif method == "lightgbm":
            composite_result, model_info = fit_fn(
                synth,
                plan.factor_df,
                plan.forward_returns,
                window.train_start_str,
                window.train_end_str,
                plan.synthesis_config,
                output_dir=plan.model_output_dir,
                daily_pools=daily_pools,
                **plan.market_inputs_kwargs,
            )
        else:
            composite_result, model_info = fit_fn(
                synth,
                plan.factor_df,
                plan.forward_returns,
                plan.log_market_cap,
                window.train_start_str,
                window.train_end_str,
                plan.synthesis_config,
                daily_pools=daily_pools,
                prepared_panel=plan.prepared_panel,
                **plan.market_inputs_kwargs,
            )
    except insufficient_error_cls as exc:
        _record_survival_failure(plan, window, state, exc)
        raise

    _record_supervised_window_outcome(synth, plan, window, state, composite_result, model_info)


def dispatch_rolling_windows(synth: Any, plan: RollingExecutionPlan) -> RollingFitState:
    """Stage 2: execute fit dispatch across all planned rolling windows."""
    state = RollingFitState(
        lasso_weight_rows=[] if plan.method == "lasso" else None,
    )
    for window in plan.windows:
        dispatch_single_window(synth, plan, window, state)
    return state


# ---------------------------------------------------------------------------
# Stage 3: Cross-Window Aggregation & Diagnostics
# ---------------------------------------------------------------------------


def _concat_and_dedup_series(
    series_list: List[pd.Series], logger: Any, warning_prefix: str = ""
) -> pd.Series:
    combined = pd.concat(series_list).sort_index()
    if combined.index.duplicated().any():
        duplicates_count = combined.index.duplicated().sum()
        prefix = f"{warning_prefix} " if warning_prefix else ""
        logger.warning(f"{prefix}发现 {duplicates_count} 个重复索引，保留最后出现的值")
        combined = combined[~combined.index.duplicated(keep="last")]
    return combined


def _checked_lasso_paths(synth: Any, name: str) -> tuple[Path, Path, Path]:
    root = Path(synth.config.get("output_settings", {}).get("weights_output_dir", "./results"))
    selection = root / f"lasso_model_selection_{name}.json"
    weights = root / f"lasso_weights_{name}.csv"
    bundle = root / f"lasso_model_bundle_{name}.json"
    cache_path = getattr(synth, "_composite_cache_path", None)
    cache = cache_path(name) if cache_path else root / f"composite_cache_{name}.parquet"
    check_experiment_output(selection, companions=(weights, bundle, cache))
    return selection, weights, bundle


def _persist_lasso_outputs(
    synth: Any, plan: RollingExecutionPlan, state: RollingFitState
) -> None:
    if not state.lasso_weight_rows:
        return
    try:
        coef_df = pd.DataFrame(state.lasso_weight_rows).reindex(
            columns=plan.training_factor_names
        ).fillna(0.0)
        if coef_df.index.duplicated().any():
            dup_count = int(coef_df.index.duplicated().sum())
            synth.logger.warning(
                f"LASSO权重表存在 {dup_count} 个重复验证起始日，保留最后一个"
            )
            coef_df = coef_df[~coef_df.index.duplicated(keep="last")]

        selection_path, output_path, bundle_path = _checked_lasso_paths(synth, plan.synthesis_name)
        output_dir = selection_path.parent
        output_dir.mkdir(parents=True, exist_ok=True)
        coef_df.to_csv(output_path, encoding="utf-8-sig")
        synth.logger.info(f"已保存LASSO权重CSV: {output_path} (形状={coef_df.shape})")

        records = state.lasso_selection_records
        selection_data = {
            "version": "1.0",
            "experiment_semantics_version": EXPERIMENT_SEMANTICS_VERSION,
            "synthesis_name": plan.synthesis_name,
            "method": plan.method,
            "windows": records,
            "summary": {
                "window_count": len(records),
                "alpha_lower_boundary_count": sum(bool(r.get("alpha_at_lower_bound")) for r in records),
                "alpha_upper_boundary_count": sum(bool(r.get("alpha_at_upper_bound")) for r in records),
                "alpha_invalid_count": sum(bool(r.get("alpha_invalid")) for r in records),
                "l1_lower_boundary_count": sum(bool(r.get("l1_at_lower_bound")) for r in records),
                "l1_upper_boundary_count": sum(bool(r.get("l1_at_upper_bound")) for r in records),
            },
        }
        write_json(selection_path, selection_data)
        synth.logger.info(
            "已保存LASSO参数选择审计: %s (窗口=%d)", selection_path, len(records)
        )

        try:
            parent_baseline_contract = _materialize_parent_baseline_contract(
                plan.synthesis_config, output_dir
            )
            model_info_by_date = {
                str(mi["validation_start"]): mi
                for mi in state.model_infos
                if isinstance(mi, dict) and mi.get("validation_start")
            }
            bundle_models = []
            dynamic_blend_count = 0
            for train_end in coef_df.index:
                weights = {
                    factor: float(coef)
                    for factor in coef_df.columns
                    if pd.notna(coef := coef_df.loc[train_end, factor]) and coef != 0
                }
                model = _build_lasso_bundle_model(
                    train_end=train_end,
                    weights=weights,
                    model_info=model_info_by_date.get(str(train_end)),
                    synthesis_config=plan.synthesis_config,
                    parent_baseline=parent_baseline_contract,
                )
                if model and model["blend_info"].get("dynamic_blend_enabled"):
                    dynamic_blend_count += 1
                if model:
                    bundle_models.append(model)
            if bundle_models:
                bundle_data = {
                    "version": "1.0",
                    "model_type": "lasso",
                    "experiment": synth.config.get("output_settings", {}).get(
                        "composite_factor_prefix", "LASSO"
                    ),
                    "index": {
                        "synthesis_name": plan.synthesis_name,
                        "factor_group": plan.factor_group,
                        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "requires_parent_baseline": bool(parent_baseline_contract),
                        "expected_model_count": len(coef_df.index),
                        "models": sorted(bundle_models, key=lambda x: x["train_end"]),
                    },
                }
                if prepared_plan := getattr(synth, "_active_rebalance_plan", None):
                    bundle_data["rebalance_plan"] = prepared_plan.identity()
                write_json(bundle_path, bundle_data)
                if dynamic_blend_count > 0:
                    synth.logger.info(
                        f"已生成 Lasso 模型打包文件: {bundle_path} "
                        f"(包含 {len(bundle_models)} 个模型, 其中 {dynamic_blend_count} 个使用动态 blend ratio)"
                    )
                else:
                    synth.logger.info(
                        f"已生成 Lasso 模型打包文件: {bundle_path} (包含 {len(bundle_models)} 个模型)"
                    )
            else:
                synth.logger.warning("Lasso Bundle 没有可用的模型信息，跳过打包")
        except Exception as exc:
            synth.logger.error(f"生成 Lasso 模型打包文件失败: {exc}")
    except FileExistsError:
        raise
    except Exception as exc:
        synth.logger.error(f"保存LASSO权重CSV失败: {exc}")


def _checked_lightgbm_index_path(plan: RollingExecutionPlan) -> Path:
    path = Path(plan.model_output_dir) / f"model_index_{plan.synthesis_name}.json"
    check_experiment_output(path)
    check_experiment_output(
        path.with_name(f"lgb_model_bundle_{plan.synthesis_name}.json"), embedded_index=True,
    )
    return path


def _lightgbm_model_paths(path: Path, index: Any) -> set[Path]:
    if not isinstance(index, dict) or not isinstance(index.get("models"), list):
        raise FileExistsError(f"Cannot verify LightGBM model references: {path}")
    references = set()
    for model in index["models"]:
        if not isinstance(model, dict):
            raise FileExistsError(f"Invalid LightGBM model reference: {path}")
        for key in ("model_file", "model_path"):
            ref = model.get(key)
            if not ref:
                continue
            if not isinstance(ref, str):
                raise FileExistsError(f"Invalid LightGBM model reference: {path}")
            references.add((path.parent / ref).resolve())
            # The fitting process may have stored a working-directory-relative path.
            if key == "model_path":
                references.add(Path(ref).resolve())
    return references


def _check_lightgbm_model_writes(plan: RollingExecutionPlan) -> None:
    """Model filenames depend on train_end alone, even across synthesis names."""
    root = Path(plan.model_output_dir)
    targets = {root / f"lgb_model_{window.train_end_str}.txt" for window in plan.windows}
    existing = {path.resolve() for path in targets if path.exists()}
    if not existing:
        return
    verified = set()
    for pattern, embedded in (("model_index_*.json", False), ("lgb_model_bundle_*.json", True)):
        for path in root.glob(pattern):
            metadata = read_experiment_metadata(path)
            index = metadata.get("index") if embedded else metadata
            overlap = existing.intersection(_lightgbm_model_paths(path, index))
            if not overlap:
                continue
            if not is_current_experiment(index) or (
                embedded and "experiment_semantics_version" in metadata and not is_current_experiment(metadata)
            ):
                raise FileExistsError(f"Cannot overwrite LightGBM model referenced by {path}")
            verified.update(overlap)
    if unverified := existing - verified:
        raise FileExistsError(f"Cannot verify LightGBM model version: {min(unverified)}")


def _preemit_lightgbm_bundle(
    synth: Any, plan: RollingExecutionPlan, state: RollingFitState
) -> None:
    if not (state.model_infos and plan.model_output_dir):
        return
    try:
        _checked_lightgbm_index_path(plan)
        os.makedirs(plan.model_output_dir, exist_ok=True)
        bundle_path = os.path.join(
            plan.model_output_dir, f"lgb_model_bundle_{plan.synthesis_name}.json"
        )
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        experiment = synth.config.get("output_settings", {}).get(
            "composite_factor_prefix", "LightGBM"
        )
        index_models, index_data, bundle_data = _build_lightgbm_bundle_payload(
            state.model_infos,
            plan.synthesis_name,
            plan.factor_group,
            experiment,
            created_at=created_at,
        )
        if index_models:
            index_data["experiment_semantics_version"] = EXPERIMENT_SEMANTICS_VERSION
            if prepared_plan := getattr(synth, "_active_rebalance_plan", None):
                bundle_data["rebalance_plan"] = prepared_plan.identity()
            write_json(bundle_path, bundle_data)
            synth.logger.info(
                f"已在回测前生成 LightGBM 模型打包文件: {bundle_path} (包含 {len(bundle_data['models'])} 个模型)"
            )
        else:
            synth.logger.warning(
                "LightGBM 没有可用于预生成 bundle 的模型信息，VectorBT 回测将被跳过"
            )
    except FileExistsError:
        raise
    except Exception as exc:
        synth.logger.error(f"回测前生成 LightGBM 模型打包文件失败: {exc}")


def _run_lasso_multicollinearity(
    synth: Any, plan: RollingExecutionPlan, state: RollingFitState
) -> None:
    if not state.lasso_weight_rows:
        return
    try:
        from factor_synthesis.diagnostics import run_multicollinearity_diagnostics

        diagnostic_result = run_multicollinearity_diagnostics(
            lasso_weight_rows=state.lasso_weight_rows,
            training_factor_names=plan.training_factor_names,
            factor_df=strip_pandas_attrs(plan.factor_df),
            config=synth.config,
            logger=synth.logger,
        )
        if diagnostic_result:
            synth.logger.info(
                f"多重共线性诊断完成，诊断通过: {diagnostic_result.get('diagnostics_passed', False)}"
            )
            if not diagnostic_result.get("diagnostics_passed", False):
                synth.logger.warning(
                    f"发现 {len(diagnostic_result.get('issues_found', []))} 个潜在问题"
                )
    except ImportError:
        synth.logger.warning("诊断模块未安装，跳过多重共线性检查")
    except LabelIsolationError:
        raise
    except Exception as exc:
        synth.logger.error(f"多重共线性诊断异常（不影响后续流程）: {exc}", exc_info=True)


def _collect_supervised_artifacts(
    synth: Any, plan: RollingExecutionPlan, state: RollingFitState
) -> List[Tuple[str, str]]:
    if plan.method == "lasso":
        weights_dir = Path(
            synth.config.get("output_settings", {}).get("weights_output_dir", "./results")
        )
        artifacts, _ = _collect_lasso_model_artifacts(
            plan.synthesis_name, dest_dir=weights_dir, source_dir=None
        )
        return artifacts
    if plan.method == "lightgbm" and plan.model_output_dir:
        artifacts: List[Tuple[str, str]] = []
        lgb_dir = Path(plan.model_output_dir)
        lgb_bundle = lgb_dir / f"lgb_model_bundle_{plan.synthesis_name}.json"
        if lgb_bundle.is_file():
            artifacts.append(("model_bundle", str(lgb_bundle.resolve())))
        for info in state.model_infos:
            if isinstance(info, dict) and info.get("model_path"):
                mp = Path(str(info["model_path"]))
                if mp.is_file():
                    artifacts.append(("lgb_model", str(mp.resolve())))
        return artifacts
    if plan.method == "size_conditional_elasticnet":
        weights_dir = Path(
            synth.config.get("output_settings", {}).get("weights_output_dir", "./results")
        )
        prepared_plan = getattr(synth, "_active_rebalance_plan", None)
        sc_bundle_path = synth._write_size_conditional_model_bundle(
            output_dir=weights_dir,
            synthesis_name=plan.synthesis_name,
            factor_group=plan.factor_group,
            model_infos=state.model_infos,
            synthesis_config=plan.synthesis_config,
            **(
                {"rebalance_plan": prepared_plan.identity()}
                if prepared_plan is not None
                else {}
            ),
        )
        if sc_bundle_path is not None and sc_bundle_path.is_file():
            return [("model_bundle", str(sc_bundle_path.resolve()))]
    return []


def _emit_method_diagnostics_and_evidence(
    synth: Any,
    plan: RollingExecutionPlan,
    state: RollingFitState,
    composite_name: str,
    final_composite: pd.Series,
) -> None:
    model_evidence_diagnostics: Dict[str, Any] = {}
    if plan.method == "lasso" and getattr(synth, "_vectorbt_result_summaries", None):
        slot = plan.market_inputs_kwargs.get("slot")
        frequency = plan.market_inputs_kwargs.get("frequency", getattr(synth, "frequency", "1d"))
        if slot is not None:
            provider = SlotDataProvider(slot=slot, frequency=frequency)
            _, _, periods_per_year = provider.annualization_spec(calendar=slot.calendar)
        else:
            periods_per_year = calendar_annual_periods(
                getattr(synth, "trading_calendar", None), frequency, series_unit="period",
            )
        diagnostics = _lasso_outer_fold_diagnostics(
            state.model_infos,
            synth._vectorbt_result_summaries,
            periods_per_year=periods_per_year,
        )
        model_evidence_diagnostics = diagnostics
        if diagnostics:
            synth.logger.info(
                "ALGORITHM_SYNTHESIS_DIAGNOSTICS: %s",
                json.dumps(diagnostics, ensure_ascii=False, sort_keys=True),
            )
    elif plan.method == "size_conditional_elasticnet":
        if plan.diagnostics_output_dir is None:
            raise ValueError(
                "output_settings.diagnostics_output_dir is required for size_conditional_elasticnet"
            )
        write_diagnostics_fn = synth._resolve_pipeline_symbol("write_size_conditional_diagnostics")
        diagnostic_paths = write_diagnostics_fn(
            state.model_infos,
            plan.diagnostics_output_dir,
            plan.synthesis_name,
            state.model_infos[0]["protocol"],
        )
        model_evidence_diagnostics = {
            "method": plan.method,
            "outer_fold_count": len(state.model_infos),
            "candidate_trial_count": state.model_infos[0]["protocol"]["candidate_trial_count"],
            "artifact_paths": diagnostic_paths,
            "outer_folds": [
                {
                    "fold": index,
                    "start": info.get("validation_start"),
                    "end": info.get("validation_end"),
                    "sharpe_ratio": info.get("outer_proxy", {}).get("net_sharpe"),
                    "turnover": info.get("outer_proxy", {}).get("mean_turnover"),
                }
                for index, info in enumerate(state.model_infos, start=1)
            ],
        }
        synth.logger.info(
            "ALGORITHM_SYNTHESIS_DIAGNOSTICS: %s",
            json.dumps(
                {
                    "method": "size_conditional_elasticnet",
                    "outer_fold_count": len(state.model_infos),
                    "candidate_trial_count": state.model_infos[0]["protocol"]["candidate_trial_count"],
                    "artifact_paths": diagnostic_paths,
                },
                ensure_ascii=False,
                sort_keys=True,
            ),
        )
    elif plan.method == "lightgbm":
        try:
            diagnostics = _lightgbm_synthesis_diagnostics(
                config_path=synth.config_path,
                synthesis_name=plan.synthesis_name,
                composite_name=composite_name,
                synthesis_config=plan.synthesis_config,
                model_infos=state.model_infos,
                final_composite=final_composite,
                vectorbt_summaries=getattr(synth, "_vectorbt_result_summaries", []),
            )
            model_evidence_diagnostics = diagnostics
            synth.logger.info(
                "ALGORITHM_SYNTHESIS_DIAGNOSTICS: %s",
                json.dumps(diagnostics, ensure_ascii=False, sort_keys=True),
            )
        except LabelIsolationError:
            raise
        except Exception as exc:
            synth.logger.warning("LightGBM structured diagnostics failed: %s", exc)

    if model_evidence_diagnostics and hasattr(synth, "_execution_metrics"):
        synth._execution_metrics["synthesis_diagnostics"].append(model_evidence_diagnostics)
    _write_algorithm_model_evidence(
        plan.diagnostics_output_dir,
        _build_algorithm_model_evidence(
            method=plan.method,
            synthesis_name=plan.synthesis_name,
            model_infos=state.model_infos,
            diagnostics=model_evidence_diagnostics,
            synthesis_config=plan.synthesis_config,
        ),
        syntheses=getattr(synth, "_model_evidence", None),
    )


def _persist_lightgbm_index_and_bundle(
    synth: Any, plan: RollingExecutionPlan, state: RollingFitState
) -> None:
    if not (state.model_infos and plan.model_output_dir):
        return
    try:
        synth.logger.info("=" * 60)
        synth.logger.info("🔍 LightGBM Feature Importance Analysis")
        synth.logger.info("=" * 60)
        feature_stats: Dict[str, List[Any]] = {}
        for info in state.model_infos:
            if not isinstance(info, dict):
                continue
            for feat, imp in info.get("feature_importance", {}).items():
                feature_stats.setdefault(feat, []).append(imp)
        if feature_stats:
            stats_list = [
                {
                    "Feature": feat,
                    "Mean Importance": np.mean(values),
                    "Std Dev": np.std(values),
                    "N_Periods": len(values),
                }
                for feat, values in feature_stats.items()
                if values
            ]
            stats_df = pd.DataFrame(stats_list).sort_values("Mean Importance", ascending=False)
            synth.logger.info(f"\n{stats_df.to_string(index=False)}")
            synth.logger.info("-" * 60)
        else:
            synth.logger.warning("No feature importance data found.")

        index_path = _checked_lightgbm_index_path(plan)
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        experiment = synth.config.get("output_settings", {}).get(
            "composite_factor_prefix", "LightGBM"
        )
        index_models, index_data, bundle_data = _build_lightgbm_bundle_payload(
            state.model_infos,
            plan.synthesis_name,
            plan.factor_group,
            experiment,
            created_at=created_at,
        )
        if not index_models:
            synth.logger.warning("LightGBM 没有可用于索引的模型信息，跳过索引文件生成")
            return
        if prepared_plan := getattr(synth, "_active_rebalance_plan", None):
            bundle_data["rebalance_plan"] = prepared_plan.identity()
        index_data["experiment_semantics_version"] = EXPERIMENT_SEMANTICS_VERSION
        write_json(index_path, index_data)
        synth.logger.info(
            f"已保存 LightGBM 模型索引文件: {index_path} (模型数={len(index_models)})"
        )
        try:
            bundle_path = os.path.join(
                plan.model_output_dir, f"lgb_model_bundle_{plan.synthesis_name}.json"
            )
            write_json(bundle_path, bundle_data)
            synth.logger.info(
                f"已生成 LightGBM 模型打包文件: {bundle_path} (包含 {len(bundle_data['models'])} 个模型)"
            )
        except Exception as exc:
            synth.logger.error(f"生成 LightGBM 模型打包文件失败: {exc}")

        updated_files: List[Tuple[str, str]] = []
        for role, fname in (
            ("model_bundle", f"lgb_model_bundle_{plan.synthesis_name}.json"),
            ("model_index", f"model_index_{plan.synthesis_name}.json"),
        ):
            p = Path(plan.model_output_dir) / fname
            if p.is_file():
                updated_files.append((role, str(p.resolve())))
        for info in state.model_infos:
            if isinstance(info, dict) and info.get("model_path"):
                mp = Path(str(info["model_path"]))
                if mp.is_file():
                    updated_files.append(("lgb_model", str(mp.resolve())))
        syntheses_map = getattr(synth, "_bundle_syntheses", {})
        if plan.synthesis_name in syntheses_map:
            syntheses_map[plan.synthesis_name]["model_artifact_files"] = list(updated_files)
        if (
            getattr(synth, "_last_bundle_synthesis", None) is not None
            and synth._last_bundle_synthesis.get("synthesis_name") == plan.synthesis_name
        ):
            synth._last_bundle_synthesis["model_artifact_files"] = list(updated_files)
    except FileExistsError:
        raise
    except Exception as exc:
        synth.logger.error(f"保存 LightGBM 模型索引失败: {exc}")


def _aggregate_pca_components(
    synth: Any, plan: RollingExecutionPlan, state: RollingFitState
) -> None:
    from utils.contracts.execution_result import DEFAULT_PCA_COMPONENTS

    raw_n = plan.synthesis_config.get("n_components")
    target_n = DEFAULT_PCA_COMPONENTS if raw_n is None else int(raw_n)
    actual_indices = {
        int(cf.name.rsplit("_", 1)[-1])
        for cf in state.all_composite_factors
        if isinstance(getattr(cf, "name", None), str)
        and cf.name.startswith("pca_component_")
        and cf.name.rsplit("_", 1)[-1].isdigit()
    }
    if actual_indices:
        n_components = min(target_n, max(actual_indices))
    elif plan.training_factor_names:
        n_components = min(target_n, len(plan.training_factor_names))
    else:
        n_components = target_n

    prefix = synth.config["output_settings"]["composite_factor_prefix"]
    for i in range(n_components):
        component_series_list = [
            cf for cf in state.all_composite_factors if cf.name == f"pca_component_{i + 1}"
        ]
        if not component_series_list:
            continue
        final_component = _concat_and_dedup_series(
            component_series_list, synth.logger, f"PCA成分 {i + 1}"
        )
        composite_name = f"{prefix}_{plan.synthesis_name}_PC{i + 1}"
        synth._record_bundle_synthesis(
            synthesis_name=plan.synthesis_name,
            method=plan.method,
            synthesis_config=plan.synthesis_config,
            training_factor_names=plan.training_factor_names,
            factor_df=plan.factor_df,
            model_artifact_files=[],
            model_infos=state.model_infos,
        )
        synth.direct_analyze_composite_factor(final_component, composite_name)
        synth.logger.info(f"完成PCA合成因子分析: {composite_name}")
    if state.model_infos:
        _write_algorithm_model_evidence(
            plan.diagnostics_output_dir,
            _build_algorithm_model_evidence(
                method=plan.method,
                synthesis_name=plan.synthesis_name,
                model_infos=state.model_infos,
                diagnostics={},
                synthesis_config=plan.synthesis_config,
            ),
            syntheses=getattr(synth, "_model_evidence", None),
        )


def aggregate_rolling_results(
    synth: Any, plan: RollingExecutionPlan, state: RollingFitState
) -> None:
    """Stage 3: merge window predictions, persist bundles/artifacts, and evaluate."""
    if plan.method == "lasso":
        _checked_lasso_paths(synth, plan.synthesis_name)
    _write_training_window_audits(
        plan.diagnostics_output_dir,
        plan.synthesis_name,
        plan.method,
        state.training_window_audits,
    )
    if not state.all_composite_factors:
        if plan.method == "size_conditional_elasticnet":
            raise RuntimeError("size_conditional_elasticnet produced no outer-OOS composite factors")
        raise RuntimeError(f"no composite factors produced: {plan.synthesis_name}")

    if plan.method in ["lasso", "lightgbm", "size_conditional_elasticnet"]:
        final_composite = _concat_and_dedup_series(state.all_composite_factors, synth.logger)

        composite_name = (
            f"{synth.config['output_settings']['composite_factor_prefix']}_{plan.synthesis_name}"
        )
        if plan.method == "lasso":
            _persist_lasso_outputs(synth, plan, state)
            synth._save_composite_cache(plan.synthesis_name, final_composite)
        if plan.method == "lightgbm":
            _preemit_lightgbm_bundle(synth, plan, state)
        if plan.method == "lasso":
            _run_lasso_multicollinearity(synth, plan, state)

        model_artifact_files = _collect_supervised_artifacts(synth, plan, state)
        synth._record_bundle_synthesis(
            synthesis_name=plan.synthesis_name,
            method=plan.method,
            synthesis_config=plan.synthesis_config,
            training_factor_names=plan.training_factor_names,
            factor_df=plan.factor_df,
            model_artifact_files=model_artifact_files,
            model_infos=state.model_infos,
        )
        synth.direct_analyze_composite_factor(
            final_composite, composite_name, synthesis_name=plan.synthesis_name,
            **({"pit_replay_panel": plan.factor_df} if SIGNAL_CROSS_SECTION_ATTR in plan.factor_df.attrs else {}),
        )
        synth.logger.info(f"完成{plan.method.upper()}合成因子分析: {composite_name}")
        _emit_method_diagnostics_and_evidence(
            synth, plan, state, composite_name, final_composite
        )
        if plan.method == "lightgbm":
            _persist_lightgbm_index_and_bundle(synth, plan, state)
    elif plan.method == "pca":
        _aggregate_pca_components(synth, plan, state)

    synth.logger.info(f"滚动窗口合成和分析完成: {plan.synthesis_name}")


def run_rolling_window_synthesis(
    synth: Any, synthesis_name: str, synthesis_config: dict
) -> None:
    """Execute rolling-window synthesis in three stages: plan, dispatch, aggregate."""
    plan = prepare_rolling_execution(synth, synthesis_name, synthesis_config)
    if plan is None:
        return
    # Window fitting can write model files before the final evidence and index.
    if plan.diagnostics_output_dir is not None:
        check_experiment_output(plan.diagnostics_output_dir / "algorithm_model_evidence.json")
    if plan.method == "lasso":
        _checked_lasso_paths(synth, plan.synthesis_name)
    if plan.method == "lightgbm" and plan.model_output_dir:
        _checked_lightgbm_index_path(plan)
        _check_lightgbm_model_writes(plan)
    state = dispatch_rolling_windows(synth, plan)
    aggregate_rolling_results(synth, plan, state)
