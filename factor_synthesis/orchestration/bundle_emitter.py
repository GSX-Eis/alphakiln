"""StrategyBundle construction, model-bundle emission, and provenance helpers."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from contextlib import suppress
from dataclasses import asdict, replace
from datetime import datetime
from numbers import Real
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from utils.contracts.execution_result import RATIO_KEYS
from utils.market_db.identity import slot_market_db_identity


def finite_float(value: Any) -> Optional[float]:
    """Return *value* as a finite float, or ``None`` if non-numeric/non-finite."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _bundle_metric_provenance(value: Any) -> Any:
    """Keep v1 provenance bytes for results with only valid ratios."""
    if isinstance(value, list):
        return [_bundle_metric_provenance(item) for item in value]
    if not isinstance(value, dict):
        return value
    snapshot = {}
    for key, item in value.items():
        if key == "metric_status":
            item = {name: entry for name, entry in item.items() if entry["status"] != "valid"}
            if not item:
                continue
        snapshot[key] = _bundle_metric_provenance(item)
    return snapshot


def _performance_summary(summary: Mapping[str, Any]) -> dict:
    performance = {
        "annual_return": finite_float(summary.get("annual_return")),
        "sharpe_ratio": finite_float(summary.get("sharpe_ratio")),
        "max_drawdown": finite_float(summary.get("max_drawdown")),
        "annual_turnover": finite_float(summary.get("annual_turnover")),
        "total_return": finite_float(summary.get("total_return")),
        "calmar_ratio": finite_float(summary.get("calmar_ratio")),
        "sortino_ratio": finite_float(summary.get("sortino_ratio")),
        "trade_count": int(summary.get("trade_count") or 0),
    }
    statuses = {
        key: entry for key, entry in summary.get("metric_status", {}).items()
        if key in RATIO_KEYS and entry["status"] != "valid"
    }
    if statuses:
        performance["metric_status"] = statuses
    return performance


def build_lasso_selection_record(model_info: dict, synthesis_config: dict) -> dict:
    """Return the auditable CV selection for one rolling Lasso/EN window."""
    alpha = model_info.get("alpha")
    l1_ratio = model_info.get("l1_ratio")
    alpha_min = model_info.get("alpha_grid_min")
    alpha_max = model_info.get("alpha_grid_max")
    if alpha_min is None or alpha_max is None:
        raw_alpha_range = synthesis_config.get("lasso_alpha_range", [])
        if isinstance(raw_alpha_range, (list, tuple)) and raw_alpha_range:
            alpha_min = float(min(raw_alpha_range))
            alpha_max = float(max(raw_alpha_range))
    l1_grid = model_info.get("l1_ratio_grid") or synthesis_config.get(
        "l1_ratio_range", []
    )
    l1_grid = [float(value) for value in l1_grid]
    alpha_value = float(alpha) if alpha is not None else None
    l1_value = float(l1_ratio) if l1_ratio is not None else None
    tolerance = 1e-10
    alpha_in_grid = (
        alpha_value is not None
        and alpha_min is not None
        and alpha_max is not None
        and float(alpha_min) - tolerance <= alpha_value <= float(alpha_max) + tolerance
    )
    return {
        "train_start": model_info.get("train_start"),
        "train_end": model_info.get("train_end"),
        "validation_start": model_info.get("validation_start"),
        "validation_end": model_info.get("validation_end"),
        "alpha": alpha_value,
        "l1_ratio": l1_value,
        "cv_score": model_info.get("cv_score"),
        "cv_metric": model_info.get(
            "cv_metric", synthesis_config.get("param_search_metric")
        ),
        "cv_folds": int(
            model_info.get("cv_folds", synthesis_config.get("lasso_cv_folds", 0))
        ),
        "cv_candidate_count": int(
            model_info.get("cv_candidate_count", 0)
            or len(model_info.get("cv_results", []))
        ),
        "alpha_grid_min": alpha_min,
        "alpha_grid_max": alpha_max,
        "alpha_in_grid": alpha_in_grid,
        "alpha_invalid": alpha_value is not None and not alpha_in_grid,
        "l1_ratio_grid": l1_grid,
        "alpha_at_lower_bound": (
            alpha_value is not None
            and alpha_min is not None
            and abs(alpha_value - float(alpha_min)) <= tolerance
        ),
        "alpha_at_upper_bound": (
            alpha_value is not None
            and alpha_max is not None
            and abs(alpha_value - float(alpha_max)) <= tolerance
        ),
        "l1_at_lower_bound": (
            l1_value is not None
            and bool(l1_grid)
            and abs(l1_value - min(l1_grid)) <= tolerance
        ),
        "l1_at_upper_bound": (
            l1_value is not None
            and bool(l1_grid)
            and abs(l1_value - max(l1_grid)) <= tolerance
        ),
        "n_selected": model_info.get("n_selected"),
        "n_features": model_info.get("n_features"),
        "residual_sleeve_n_selected": model_info.get("residual_sleeve_n_selected"),
        "residual_sleeve_selected_features": model_info.get(
            "residual_sleeve_selected_features", []
        ),
        "residual_sleeve_coefficients": model_info.get(
            "residual_sleeve_coefficients"
        ),
        "cv_factor_count": model_info.get("cv_factor_count"),
        "factor_count_grid": model_info.get("factor_count_grid", []),
        "selected_residual_gamma": model_info.get("selected_residual_gamma"),
        "selected_blend_ratio": model_info.get("selected_blend_ratio"),
        "pooled_oof_periods": model_info.get("pooled_oof_periods"),
        "cv_dsr_min_threshold": model_info.get("cv_dsr_min_threshold"),
        "cv_fallback_reason": model_info.get("cv_fallback_reason"),
        "target_residualization_applied": model_info.get(
            "target_residualization_applied", False
        ),
        "selection_baseline_attached": model_info.get(
            "selection_baseline_attached", False
        ),
        "preselection_diagnostics": model_info.get("preselection_diagnostics", {}),
        "model_type": synthesis_config.get("model_type", model_info.get("method")),
        "sample_weight_decay": synthesis_config.get("sample_weight_decay"),
        "neutralization": synthesis_config.get("neutralization"),
        "target_period": synthesis_config.get("target_period"),
    }


def lasso_bundle_blend_ratio(
    model_info: Optional[dict], configured_ratio: float
) -> Tuple[float, dict]:
    """Resolve effective blend ratio and info from a rolling window result."""
    if not model_info:
        return float(configured_ratio), {}
    raw_blend_info = model_info.get("blend_info")
    blend_info = dict(raw_blend_info) if isinstance(raw_blend_info, dict) else {}
    ratio = blend_info.get("blend_ratio_used")
    if ratio is None:
        ratio = model_info.get("selected_blend_ratio")
    return float(configured_ratio if ratio is None else ratio), blend_info


def materialize_parent_baseline_contract(
    synthesis_config: Mapping[str, Any], output_dir: str | Path
) -> Dict[str, str]:
    """Copy the frozen parent signal beside the deployable model bundle.

    A leaf bundle must be self-contained: keeping only the absolute research
    path would make replay depend on task-manager state and allowed the parent
    signal to disappear silently.  The copied artifact remains content-addressed
    by the hash frozen in the candidate configuration.
    """
    raw_contract = synthesis_config.get("parent_baseline")
    if not isinstance(raw_contract, Mapping):
        return {}
    source_value = str(raw_contract.get("path", "")).strip()
    expected_sha256 = str(raw_contract.get("sha256", "")).strip()
    if not source_value or not expected_sha256:
        raise ValueError("parent_baseline requires path and sha256")
    source = Path(source_value).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"parent baseline not found: {source}")
    actual_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(f"parent baseline hash mismatch: {source}")

    destination_dir = Path(output_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / f"parent_baseline_{expected_sha256[:16]}.parquet"
    if source != destination.resolve():
        if destination.exists():
            copied_sha256 = hashlib.sha256(destination.read_bytes()).hexdigest()
            if copied_sha256 != expected_sha256:
                raise ValueError(
                    f"existing parent baseline hash mismatch: {destination}"
                )
        else:
            shutil.copy2(source, destination)
    if hashlib.sha256(destination.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError(f"materialized parent baseline hash mismatch: {destination}")

    contract = {
        key: str(raw_contract.get(key, ""))
        for key in ("parent_winner_id", "parent_run_id")
        if str(raw_contract.get(key, "")).strip()
    }
    contract.update({"path": destination.name, "sha256": expected_sha256})
    return contract


def collect_lasso_model_artifacts(
    synthesis_name: str,
    *,
    dest_dir: Path,
    source_dir: Optional[Path] = None,
) -> Tuple[List[Tuple[str, str]], List[Dict[str, Any]]]:
    """Collect and hash-verify LASSO bundle, companion files, and parent_baseline dependencies."""
    dest_root = Path(dest_dir).expanduser().resolve()
    src_root = Path(source_dir).expanduser().resolve() if source_dir is not None else dest_root
    bundle_filename = f"lasso_model_bundle_{synthesis_name}.json"
    src_bundle = src_root / bundle_filename
    dest_bundle = dest_root / bundle_filename
    if source_dir is not None:
        if not src_bundle.is_file():
            raise FileNotFoundError(f"LASSO model bundle not found: {src_bundle}")
        if src_root != dest_root:
            from factor_synthesis.vectorbt_adapter.equity_runner.artifacts import check_experiment_output

            check_experiment_output(
                dest_root / f"lasso_model_selection_{synthesis_name}.json",
                companions=(dest_bundle, dest_root / f"lasso_weights_{synthesis_name}.csv"),
            )
        dest_root.mkdir(parents=True, exist_ok=True)
        if src_bundle.resolve() != dest_bundle.resolve():
            shutil.copy2(src_bundle, dest_bundle)
    elif not dest_bundle.is_file():
        return [], []

    model_artifact_files: List[Tuple[str, str]] = [
        ("model_bundle", str(dest_bundle.resolve()))
    ]
    for role, fname in (
        ("model_weights", f"lasso_weights_{synthesis_name}.csv"),
        ("model_selection", f"lasso_model_selection_{synthesis_name}.json"),
    ):
        src_companion = src_root / fname
        dest_companion = dest_root / fname
        if src_companion.is_file():
            if src_companion.resolve() != dest_companion.resolve():
                shutil.copy2(src_companion, dest_companion)
            model_artifact_files.append((role, str(dest_companion.resolve())))

    bundle_payload = json.loads(dest_bundle.read_text(encoding="utf-8"))
    if not isinstance(bundle_payload, Mapping):
        raise ValueError(f"Invalid LASSO model bundle JSON object: {dest_bundle}")
    index_block = bundle_payload.get("index")
    if not isinstance(index_block, Mapping):
        raise ValueError(f"Invalid LASSO model bundle index: {dest_bundle}")
    bundle_models = index_block.get("models")
    if not isinstance(bundle_models, list):
        raise ValueError(f"Invalid LASSO model bundle index.models: {dest_bundle}")

    requires_parent = bool(index_block.get("requires_parent_baseline", False))
    if requires_parent:
        expected_count = index_block.get("expected_model_count")
        if type(expected_count) is not int or expected_count != len(bundle_models):
            raise ValueError(
                f"LASSO bundle {dest_bundle} incomplete parent bundle: "
                f"expected {expected_count!r} models, found {len(bundle_models)}"
            )
    seen_pb: set[str] = set()
    for model_entry in bundle_models:
        if not isinstance(model_entry, Mapping):
            continue
        pb = model_entry.get("parent_baseline")
        if requires_parent and (not isinstance(pb, Mapping) or not pb):
            raise ValueError(
                f"LASSO bundle {dest_bundle} requires parent_baseline for model {model_entry.get('train_end')!r}"
            )
        if not isinstance(pb, Mapping) or not pb:
            continue
        pb_rel = str(pb.get("path", "")).strip()
        expected_sha = str(pb.get("sha256", "")).strip()
        if not pb_rel or not expected_sha:
            raise ValueError(
                f"LASSO bundle {dest_bundle} has incomplete parent_baseline contract"
            )
        rel_path = Path(pb_rel)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            raise ValueError(
                f"parent_baseline path must be relative without traversal: {pb_rel!r}"
            )
        src_pb = (src_root / rel_path).resolve()
        if not src_pb.is_relative_to(src_root):
            raise ValueError(
                f"parent_baseline source path escapes {src_root}: {pb_rel!r}"
            )
        if not src_pb.is_file():
            raise FileNotFoundError(
                f"parent_baseline file missing for {synthesis_name!r}: {src_pb}"
            )
        src_sha = hashlib.sha256(src_pb.read_bytes()).hexdigest()
        if src_sha != expected_sha:
            raise ValueError(
                f"parent_baseline sha256 mismatch for {src_pb}: expected {expected_sha}, got {src_sha}"
            )
        dest_pb = (dest_root / rel_path).resolve()
        if not dest_pb.is_relative_to(dest_root):
            raise ValueError(
                f"parent_baseline destination path escapes {dest_root}: {pb_rel!r}"
            )
        dest_pb.parent.mkdir(parents=True, exist_ok=True)
        if src_pb != dest_pb:
            shutil.copy2(src_pb, dest_pb)
        dest_sha = hashlib.sha256(dest_pb.read_bytes()).hexdigest()
        if dest_sha != expected_sha:
            raise ValueError(
                f"copied parent_baseline sha256 mismatch for {dest_pb}: expected {expected_sha}, got {dest_sha}"
            )
        dest_key = str(dest_pb)
        if dest_key not in seen_pb:
            seen_pb.add(dest_key)
            model_artifact_files.append(("parent_baseline", dest_key))

    return model_artifact_files, [dict(m) for m in bundle_models if isinstance(m, Mapping)]


def build_lasso_bundle_model(
    *,
    train_end: Any,
    weights: Mapping[str, float],
    model_info: Optional[Mapping[str, Any]],
    synthesis_config: Mapping[str, Any],
    parent_baseline: Mapping[str, str],
) -> Optional[Dict[str, Any]]:
    """Build one replay model, retaining parent-only fallback windows."""
    configured_ratio = float(
        synthesis_config.get("blend_with_original_ratio", 0.0)
    )
    blend_weights = synthesis_config.get("blend_weights", {})
    blend_weights = dict(blend_weights) if isinstance(blend_weights, Mapping) else {}
    info = dict(model_info) if isinstance(model_info, Mapping) else None
    blend_ratio, blend_info = lasso_bundle_blend_ratio(info, configured_ratio)
    clean_weights = {str(key): float(value) for key, value in weights.items()}
    parent_contract = dict(parent_baseline)
    # With an active blend, research uses an empty model score for zero support.
    has_blend = blend_ratio > 0 and bool(blend_weights or parent_contract)
    if not clean_weights and not has_blend and info and not info.get("blend_only"):
        # Rolling exports omit zeros. Retain the fitted feature mask for intercept-only replay.
        coefficients = info.get("coefficients")
        if isinstance(coefficients, Mapping) and coefficients and all(
            isinstance(value, Real) and not isinstance(value, bool) and value == 0
            for value in coefficients.values()
        ):
            clean_weights = {str(name): 0.0 for name in coefficients}
    if not clean_weights and not has_blend:
        return None

    actual_preprocess = (
        info.get("preprocess_config", synthesis_config.get("preprocess", {}))
        if info
        else synthesis_config.get("preprocess", {})
    )
    selection = (
        build_lasso_selection_record(info, dict(synthesis_config)) if info else None
    )
    raw_intercept = (info or {}).get("intercept", 0.0)
    if isinstance(raw_intercept, bool):
        raise ValueError("lasso intercept must be finite")
    intercept = float(0.0 if raw_intercept is None else raw_intercept)
    if not np.isfinite(intercept):
        raise ValueError("lasso intercept must be finite")
    model = {
        "train_end": str(train_end),
        "model_id": f"lasso_{str(train_end).replace('-', '_')}",
        "feature_names": list(clean_weights),
        "weights": clean_weights,
        "blend_only": not clean_weights,
        "standardize": synthesis_config.get("standardize", True),
        "standardization_method": actual_preprocess,
        "postprocess_cs_standardize": (info or {}).get(
            "postprocess_cs_standardize",
            synthesis_config.get("postprocess_cs_standardize", True),
        ),
        "blend_with_original_ratio": blend_ratio,
        "blend_weights": blend_weights,
        "parent_baseline": parent_contract,
        "blend_info": blend_info,
        "selection": selection,
    }
    if clean_weights:
        model["intercept"] = intercept
    return model


def build_lightgbm_selection_record(info: dict) -> dict:
    """Use the penalized winner for selection, preserving validation as a separate diagnostic."""
    search = info.get("param_search_info") or {}
    record = {
        "cv_metric": search.get("metric", info.get("cv_metric")),
        "cv_folds": search.get("n_folds", info.get("cv_folds")),
        "cv_candidate_count": search.get("n_candidates", info.get("cv_candidate_count")),
        "cv_evaluated_candidate_count": search.get("n_evaluated"),
        "cv_fallback_reason": info.get("cv_fallback_reason"),
        "n_selected": info.get("n_selected"),
        "n_features": info.get("n_features"),
    }
    ranked = search.get("top3_results") or []
    best = ranked[0] if ranked else {}
    final = finite_float(search.get("best_final_score", best.get("final_score")))
    record["cv_score"] = final if search else finite_float(info.get("cv_score"))
    if search:
        record.update(
            final_score=final, val_score=finite_float(search.get("best_val_score", best.get("val_score"))),
            top3_results=ranked,
        )
        for key in ("top_k_size", "periods_per_year", "target_period", "effective_periods_per_year",
                    "lgb_max_overfitting_gap"):
            record[key] = search.get(key)
    return record


def collect_lightgbm_index_models(model_infos: List[dict]) -> List[Dict[str, Any]]:
    """Normalize LightGBM model metadata for bundle/index generation."""
    index_models: List[Dict[str, Any]] = []
    for mi in model_infos:
        if not isinstance(mi, dict):
            continue

        model_path = mi.get("model_path")
        if not model_path:
            continue

        model_file = os.path.basename(str(mi.get("model_file") or model_path))
        mi["model_file"] = model_file

        index_models.append(
            {
                "train_start": mi.get("train_start"),
                "train_end": mi.get("train_end"),
                "predict_start": mi.get("predict_start"),
                "predict_end": mi.get("predict_end"),
                "model_file": model_file,
                "selection": build_lightgbm_selection_record(mi),
                "model_path": model_path,
                "n_train_samples": mi.get("n_train_samples"),
                "n_features": mi.get("n_features"),
                "train_score": mi.get("train_score"),
                "best_iteration": mi.get("best_iteration"),
                "objective": mi.get("objective"),
                "feature_names": mi.get("feature_names"),
                "blend_with_original_ratio": mi.get("blend_with_original_ratio", 0.0),
                "blend_weights": mi.get("blend_weights", {}),
                "postprocess_cs_standardize": mi.get(
                    "postprocess_cs_standardize", True
                ),
                "standardize": mi.get("standardize", True),
                "standardization_method": mi.get("standardization_method"),
                **({"direct_cs_features": mi["direct_cs_features"]} if mi.get("direct_cs_features") else {}),
            }
        )

    def _safe_date(value: Any) -> str:
        return str(value) if value is not None else ""

    return sorted(index_models, key=lambda model: _safe_date(model.get("train_end")))


def build_lightgbm_bundle_payload(
    model_infos: List[dict],
    synthesis_name: str,
    factor_group: str,
    experiment: str,
    *,
    created_at: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    """Build normalized LightGBM index/bundle payloads from saved model files."""
    index_models = collect_lightgbm_index_models(model_infos)
    if not index_models:
        return [], {}, {}

    created_at = created_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    index_data = {
        "synthesis_name": synthesis_name,
        "factor_group": factor_group,
        "created_at": created_at,
        "models": index_models,
    }
    bundle_data = {
        "version": "1.0",
        "model_type": "lightgbm",
        "experiment": experiment,
        "index": index_data,
        "models": {},
    }

    missing_model_paths: List[str] = []
    for model in index_models:
        model_path = model.get("model_path")
        model_file = model.get("model_file")
        if not model_path or not os.path.exists(model_path):
            missing_model_paths.append(str(model_path))
            continue

        with open(model_path, "r", encoding="utf-8") as model_file_handle:
            bundle_data["models"][model_file] = model_file_handle.read()

    if missing_model_paths:
        raise FileNotFoundError(
            "LightGBM bundle 缺少模型文件: " + ", ".join(missing_model_paths)
        )

    return index_models, index_data, bundle_data


def compute_execution_bars_fingerprint(
    *,
    price_wide: Optional[pd.DataFrame],
    open_wide: Optional[pd.DataFrame],
    factor_ratio_df: Optional[pd.DataFrame],
    slot: Any,
    price_conn: Any,
    frequency: str = "1d",
    instruments: Optional[Sequence[str]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    top_k_cfg: Optional[Mapping[str, Any]] = None,
    price_table: str = "price_data_daily",
) -> Dict[str, Any]:
    """Compute a deterministic digest of execution bar inputs and revisions."""
    from utils.data_revision import connection_revision, frame_digest
    from utils.time_axis import Frequency

    payload: Dict[str, Any] = {
        "close_frame_sha256": frame_digest(price_wide)
        if price_wide is not None and not price_wide.empty
        else None,
        "open_frame_sha256": frame_digest(open_wide)
        if open_wide is not None and not open_wide.empty
        else None,
        "factor_ratio_sha256": frame_digest(factor_ratio_df)
        if factor_ratio_df is not None and not factor_ratio_df.empty
        else None,
    }
    bar_instruments = sorted(
        {str(s) for s in (instruments or ()) if str(s).strip()}
        | (set(map(str, price_wide.columns)) if price_wide is not None and not price_wide.empty else set())
    )
    has_loaded_frames = price_wide is not None and not price_wide.empty
    loaded_cover_instruments = has_loaded_frames and set(bar_instruments).issubset(
        set(map(str, price_wide.columns))
    )
    if loaded_cover_instruments and open_wide is not None and not open_wide.empty:
        loaded_cover_instruments = set(bar_instruments).issubset(set(map(str, open_wide.columns)))
    needs_lookback_bars = False
    parsed_overlay: Optional[Dict[str, Any]] = None
    if slot is not None or price_conn is not None:
        from factor_synthesis.vectorbt_adapter.backtest_runner import (
            VectorBTBacktestRunner,
        )

        parsed_overlay = VectorBTBacktestRunner._parse_overlay_config(dict(top_k_cfg or {}))
        cg_cfg = parsed_overlay["risk_overlay"]["crisis_guard"]
        liq_cfg = parsed_overlay["liquidity_cap"]
        vt_cfg = parsed_overlay["risk_overlay"]["vol_targeting"]
        w_cfg = parsed_overlay["weighting"]
        needs_lookback_bars = bool(
            cg_cfg["enabled"]
            or liq_cfg["enabled"]
            or vt_cfg["enabled"]
            or w_cfg["scheme"] not in ("equal", "signal")
        )

    def _conn_rev_verified(conn: Any) -> Optional[Tuple[Any, ...]]:
        with suppress(Exception):
            rev = connection_revision(conn) if conn is not None else ()
            if rev and all(isinstance(r, tuple) and len(r) == 3 and isinstance(r[2], str) and bool(r[2].strip()) for r in rev):
                return rev
        return None

    def _slot_rev_verified(sl: Any) -> bool:
        fp = getattr(sl, "slot_data_fingerprint", None) if sl is not None else None
        if isinstance(fp, str) and fp.strip():
            return True
        if isinstance(fp, Mapping) and fp:
            with suppress(Exception):
                if dict(fp) != dict(slot_market_db_identity(sl)):
                    return True
        return _conn_rev_verified(getattr(getattr(sl, "bar_feed", None), "connection", None)) is not None

    def _axis_set(df: pd.DataFrame, *, daily: bool) -> set[pd.Timestamp]:
        idx = pd.DatetimeIndex(df.index)
        if daily:
            return set((idx.tz_localize(None) if idx.tz is None else idx.tz_convert("UTC")).normalize())
        return set(idx.tz_convert("UTC") if idx.tz is not None else idx.tz_localize("UTC"))

    def _frames_cover_window() -> bool:
        if not (has_loaded_frames and start_date and end_date):
            return False
        cal = getattr(slot, "calendar", None) if slot is not None else None
        if cal is None and price_conn is not None:
            with suppress(Exception):
                from utils.trading_calendar import load_trading_calendar
                cal = load_trading_calendar(price_conn)
        if cal is None:
            return False
        with suppress(Exception):
            freq_obj = Frequency.parse(frequency)
            daily = freq_obj.canonical == "1d" and hasattr(cal, "sessions")
            if daily:
                expected = set(pd.DatetimeIndex(cal.sessions(start_date, end_date)).normalize())
            elif hasattr(cal, "bar_grid"):
                from factor_synthesis.core.pool_manager import call_bar_grid

                grid = call_bar_grid(cal, freq_obj, pd.Timestamp(start_date), pd.Timestamp(end_date), slot=slot)
                if grid.empty:
                    return False
                g_idx = pd.DatetimeIndex(grid["timestamp_utc"])
                expected = set(g_idx.tz_convert("UTC") if g_idx.tz is not None else g_idx.tz_localize("UTC"))
            else:
                return False
            if not expected or not expected.issubset(_axis_set(price_wide, daily=daily)):
                return False
            return open_wide is None or open_wide.empty or expected.issubset(_axis_set(open_wide, daily=daily))
        return False

    bar_conn = getattr(getattr(slot, "bar_feed", None), "connection", None) if slot is not None else None
    micro_conn = getattr(getattr(slot, "microstructure", None), "connection", None) if slot is not None else None
    bar_conn_rev = _conn_rev_verified(bar_conn)
    micro_conn_rev = _conn_rev_verified(micro_conn)
    conn_rev = _conn_rev_verified(price_conn)
    any_unverified_conn = (
        (bar_conn is not None and bar_conn_rev is None)
        or (micro_conn is not None and micro_conn_rev is None)
        or (price_conn is not None and conn_rev is None)
    )
    has_verified_rev = (
        False
        if any_unverified_conn
        else (_slot_rev_verified(slot) if slot is not None else conn_rev is not None)
    )
    reuse_in_memory = bool(
        (slot is not None or price_conn is not None)
        and loaded_cover_instruments
        and not needs_lookback_bars
        and has_verified_rev
        and _frames_cover_window()
    )
    if slot is not None:
        payload.update(slot_market_db_identity(slot))
        if getattr(slot, "slot_data_fingerprint", None) is not None:
            payload["slot_registered"] = slot.slot_data_fingerprint
        bar_feed = getattr(slot, "bar_feed", None)
        if getattr(bar_feed, "data_version", None):
            payload["bar_data_version"] = str(bar_feed.data_version)
        if getattr(bar_feed, "source_name", None):
            payload["bar_source_name"] = str(bar_feed.source_name)
        if bar_conn_rev is not None:
            payload["bar_feed_db_revision"] = bar_conn_rev
        if micro_conn_rev is not None:
            payload["microstructure_db_revision"] = micro_conn_rev
        cal = getattr(slot, "calendar", None)
        if reuse_in_memory:
            if getattr(cal, "calendar_hash", None):
                payload["slot_calendar_hash"] = str(cal.calendar_hash)
        elif bar_feed is not None and hasattr(bar_feed, "read_execution_bars") and bar_instruments and cal is not None:
            try:
                assert parsed_overlay is not None
                freq_obj = Frequency.parse(frequency)
                cg_cfg = parsed_overlay["risk_overlay"]["crisis_guard"]
                tc_cfg = cg_cfg["signals"]["turnover_collapse"]
                long_win = int(tc_cfg["long_window"]) if cg_cfg["enabled"] else 0
                liq_cfg = parsed_overlay["liquidity_cap"]
                adv_win = int(liq_cfg["adv_lookback_days"]) if liq_cfg["enabled"] else 0
                vt_cfg = parsed_overlay["risk_overlay"]["vol_targeting"]
                vol_win = int(vt_cfg["lookback_days"]) if vt_cfg["enabled"] else 0
                w_cfg = parsed_overlay["weighting"]
                w_vol_win = int(w_cfg["vol_lookback_days"]) if w_cfg["scheme"] != "equal" else 0
                mvo_win = (
                    int(w_cfg["mvo"]["cov_lookback_days"])
                    if w_cfg["scheme"] == "mvo"
                    else 0
                )
                buf_days = max(
                    90, long_win * 2, adv_win * 4, vol_win * 2, w_vol_win * 2, mvo_win * 2
                )

                if start_date and end_date:
                    min_day = pd.Timestamp(start_date).normalize()
                    max_day = pd.Timestamp(end_date).normalize()
                elif price_wide is not None and not price_wide.empty:
                    ts_min = pd.Timestamp(price_wide.index.min())
                    ts_max = pd.Timestamp(price_wide.index.max())
                    if ts_min.tzinfo is not None:
                        ts_min = ts_min.tz_convert("UTC").tz_localize(None)
                        ts_max = ts_max.tz_convert("UTC").tz_localize(None)
                    min_day = ts_min.normalize()
                    max_day = ts_max.normalize()
                else:
                    min_day = cal.start
                    max_day = cal.end

                cal_start = max(cal.start, min_day - pd.Timedelta(days=buf_days))
                cal_end = min(cal.end, max_day)
                bars = None
                for candidate_start in (cal_start, max(cal.start, min_day)):
                    if candidate_start > cal_end:
                        continue
                    from factor_synthesis.core.pool_manager import call_bar_grid

                    grid = call_bar_grid(cal, freq_obj, candidate_start, cal_end, slot=slot)
                    if grid.empty:
                        continue
                    start_utc = pd.Timestamp(grid["timestamp_utc"].min()).to_pydatetime()
                    end_utc = pd.Timestamp(grid["timestamp_utc"].max()).to_pydatetime()
                    try:
                        bars = bar_feed.read_execution_bars(
                            bar_instruments, freq_obj, start_utc=start_utc, end_utc=end_utc
                        )
                        break
                    except Exception:
                        bars = None
                        continue
                if bars is not None:
                    bars_clean = bars.copy()
                    bars_clean.attrs = {}
                    sort_cols = [
                        c
                        for c in ("timestamp_utc", "session_id", "instrument_id")
                        if c in bars_clean.columns
                    ]
                    if sort_cols and not bars_clean.empty:
                        bars_clean = bars_clean.sort_values(sort_cols)
                    bars_clean = bars_clean.reindex(sorted(bars_clean.columns), axis=1).reset_index(drop=True)
                    payload["execution_bars_content_sha256"] = frame_digest(bars_clean)
            except Exception:
                pass
    if reuse_in_memory:
        payload["execution_bars_reuse_mode"] = "in_memory_frames"
        payload["bar_instruments_sha256"] = hashlib.sha256(
            json.dumps(bar_instruments, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if start_date and end_date:
            payload["analysis_window"] = [str(start_date), str(end_date)]
    elif "execution_bars_content_sha256" not in payload and price_conn is not None and bar_instruments and start_date and end_date:
        with suppress(Exception):
            assert parsed_overlay is not None
            from utils.data_store import identifier

            cg_cfg = parsed_overlay["risk_overlay"]["crisis_guard"]
            tc_cfg = cg_cfg["signals"]["turnover_collapse"]
            long_win = int(tc_cfg["long_window"]) if cg_cfg["enabled"] else 0
            liq_cfg = parsed_overlay["liquidity_cap"]
            adv_win = int(liq_cfg["adv_lookback_days"]) if liq_cfg["enabled"] else 0
            sql_buf_days = max(90, long_win * 2, adv_win * 4)
            sql_start = (
                pd.Timestamp(start_date).normalize() - pd.Timedelta(days=sql_buf_days)
            ).strftime("%Y-%m-%d")
            sql_df = price_conn.execute(
                f"SELECT * FROM {identifier(price_table)} "
                f"WHERE stock_code IN (SELECT unnest(?)) AND date BETWEEN ? AND ? "
                f"ORDER BY stock_code, date",
                [bar_instruments, sql_start, end_date],
            ).fetchdf()
            sql_df = sql_df.reindex(sorted(sql_df.columns), axis=1).reset_index(drop=True)
            payload["execution_bars_content_sha256"] = frame_digest(sql_df)
    if price_conn is not None:
        with suppress(Exception):
            payload["price_db_revision"] = connection_revision(price_conn)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    payload["execution_bars_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return payload


def write_size_conditional_model_bundle(
    *,
    output_dir: Path,
    synthesis_name: str,
    factor_group: str,
    model_infos: Sequence[Mapping[str, Any]],
    synthesis_config: Mapping[str, Any],
    rebalance_plan: Optional[Mapping[str, Any]] = None,
) -> Optional[Path]:
    """Persist a replayable size-conditional ElasticNet model bundle atomically."""
    if not model_infos:
        return None
    from utils.contracts.execution_result import _json_values

    output_dir.mkdir(parents=True, exist_ok=True)
    models_payload: List[Dict[str, Any]] = []
    for info in model_infos:
        if not isinstance(info, Mapping):
            continue
        coeffs = info.get("coefficients")
        policy = info.get("selected_policy")
        intercept = info.get("intercept")
        if (
            not isinstance(coeffs, Mapping)
            or not coeffs.get("global_coefficients")
            or not isinstance(policy, Mapping)
            or intercept is None
        ):
            raise RuntimeError(
                f"size_conditional_elasticnet model_info incomplete for {synthesis_name}"
            )
        feature_names = list(coeffs["global_coefficients"].keys())
        models_payload.append(
            {
                "train_start": info.get("train_start"),
                "train_end": info.get("train_end"),
                "embargo_train_end": info.get("embargo_train_end"),
                "validation_start": info.get("validation_start"),
                "validation_end": info.get("validation_end"),
                "feature_names": feature_names,
                "selected_policy": dict(policy),
                "stable_support": list(info.get("stable_support") or ()),
                "stability_fallback": info.get("stability_fallback"),
                "coefficients": dict(coeffs),
                "intercept": float(intercept),
                "bucket_edges": list(
                    (info.get("protocol") or {}).get("bucket_edges") or ()
                ),
                "preprocess_config": dict(synthesis_config.get("preprocess") or {}),
                "standardize": bool(synthesis_config.get("standardize", True)),
            }
        )
    if not models_payload:
        raise RuntimeError(
            f"size_conditional_elasticnet produced no replayable models for {synthesis_name}"
        )
    models_payload.sort(key=lambda item: str(item.get("validation_start") or ""))
    bundle_payload = {
        "version": "1.0",
        "model_type": "size_conditional_elasticnet",
        "synthesis_name": synthesis_name,
        "factor_group": factor_group,
        "protocol": dict(model_infos[0].get("protocol") or {}),
        "index": {
            "synthesis_name": synthesis_name,
            "factor_group": factor_group,
            "model_count": len(models_payload),
            "models": models_payload,
        },
    }
    if rebalance_plan is not None:
        bundle_payload["rebalance_plan"] = dict(rebalance_plan)
    bundle_path = output_dir / f"size_conditional_model_bundle_{synthesis_name}.json"
    tmp_path = bundle_path.with_suffix(".tmp")
    tmp_path.write_text(
        json.dumps(
            _json_values(bundle_payload),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, bundle_path)
    return bundle_path


def resolve_effective_execution_profile(
    *, runner: Any, slot: Any
) -> Dict[str, Any]:
    """Resolve and validate the effective ExecutionProfile dictionary for *runner*."""
    from utils.execution_schedule import (
        ExecutionScheduler,
        resolve_slot_backtest_profile,
        validate_effective_execution_profile,
    )
    from utils.slots.contracts import ExecutionProfile

    base = resolve_slot_backtest_profile(slot) or ExecutionProfile(
        "close", "close", 0, 0, "decimal", "endpoints_only", "cross_session"
    )
    allow_entry_override = slot is None or slot.slot_id == "jq_ashare_local"
    effective_entry = (
        getattr(runner, "effective_entry_price_field", None)
        or base.entry_price_field
    )
    commission_bps = round(float(runner.buy_cost_rate) * 10_000.0, 12)
    sell_tax_bps = round(
        max(0.0, float(runner.sell_cost_rate) - float(runner.buy_cost_rate)) * 10_000.0,
        12,
    )
    slippage_bps = round(float(runner.slippage) * 10_000.0, 12)

    runner_profile = getattr(runner, "effective_execution_profile", None)
    if isinstance(runner_profile, ExecutionProfile):
        if (
            getattr(runner, "effective_entry_price_field", None) is not None
            and runner.effective_entry_price_field != runner_profile.entry_price_field
        ):
            raise ValueError(
                f"Runner effective_entry_price_field={runner.effective_entry_price_field!r} "
                f"disagrees with effective_execution_profile.entry_price_field={runner_profile.entry_price_field!r}"
            )
        effective = replace(
            runner_profile,
            allow_short=bool(runner.allow_short),
            benchmark_instrument=runner.benchmark_instrument,
            commission_bps=commission_bps,
            sell_tax_bps=sell_tax_bps,
            slippage_bps=slippage_bps,
        )
    else:
        scheduler = ExecutionScheduler.for_backtest(
            base,
            entry_offset_bars=getattr(runner, "entry_offset_bars", None),
            effective_entry_price_field=effective_entry,
            allow_entry_field_override=allow_entry_override,
            holding_period=getattr(runner, "holding_period", 1),
        )
        effective_exit = effective_entry if allow_entry_override else base.exit_price_field
        effective = scheduler.effective_profile(
            entry_price_field=effective_entry,
            exit_price_field=effective_exit,
            allow_short=bool(runner.allow_short),
            benchmark_instrument=runner.benchmark_instrument,
            update_benchmark=True,
            commission_bps=commission_bps,
            sell_tax_bps=sell_tax_bps,
            slippage_bps=slippage_bps,
        )

    ExecutionScheduler.for_backtest(
        effective,
        entry_offset_bars=effective.min_entry_offset_bars,
        effective_entry_price_field=effective.entry_price_field,
        allow_entry_field_override=allow_entry_override,
        holding_period=getattr(runner, "holding_period", 1),
    )
    validate_effective_execution_profile(
        base,
        effective,
        allow_entry_field_override=allow_entry_override,
    )
    return asdict(effective)


def resolve_universe_filter_snapshot(
    synth: Any,
    top_k_cfg: Mapping[str, Any],
    *,
    runner: Any = None,
    slot: Any = None,
) -> Dict[str, Any]:
    """Capture the universe and quality filter settings used for a backtest run."""
    stock_pool_cfg = synth.config.get("stock_pool", {})
    slot_obj = slot if slot is not None else (synth._get_slot() if hasattr(synth, "_get_slot") else None)
    has_plugin = bool(
        (runner is not None and getattr(runner, "universe_filter_plugin", None) is not None)
        or (
            slot_obj is not None
            and getattr(slot_obj.aux_features, "universe_filter_plugin", None) is not None
        )
    )
    effective_qf = (
        dict(getattr(runner, "quality_filter", None) or {})
        if runner is not None
        else (dict(top_k_cfg.get("quality_filter") or {}) if isinstance(top_k_cfg.get("quality_filter"), Mapping) else {})
    )
    effective_sq = (
        dict(getattr(runner, "selection_quality", None) or {})
        if runner is not None
        else (dict(top_k_cfg.get("selection_quality") or {}) if isinstance(top_k_cfg.get("selection_quality"), Mapping) else {})
    )
    enable_tday = (
        bool(runner.enable_tday_filter)
        if runner is not None and hasattr(runner, "enable_tday_filter")
        else bool(top_k_cfg.get("enable_tday_filter", True))
    )
    strict_max = (
        bool(runner.strict_max_actual_holdings)
        if runner is not None and hasattr(runner, "strict_max_actual_holdings")
        else bool(top_k_cfg.get("strict_max_actual_holdings", False))
    )
    return {
        "use_dynamic_pools": bool(stock_pool_cfg.get("use_dynamic_pools", False)),
        "filters": list(stock_pool_cfg.get("filters") or []),
        "max_stocks": stock_pool_cfg.get("max_stocks"),
        "enable_tday_filter": enable_tday,
        "has_slot_universe_filter_plugin": has_plugin,
        "quality_filter_enabled": bool(effective_qf.get("enabled", False)),
        "quality_filter": effective_qf,
        "selection_quality": effective_sq,
        "strict_max_actual_holdings": strict_max,
    }


def record_bundle_synthesis(
    synth: Any,
    *,
    synthesis_name: str,
    method: str,
    synthesis_config: Mapping[str, Any],
    training_factor_names: List[str],
    factor_df: pd.DataFrame,
    model_artifact_files: List[Tuple[str, str]],
    model_infos: Optional[List[dict]] = None,
    default_random_seed: int = 42,
) -> None:
    """Record synthesis provenance on *synth* for subsequent StrategyBundle emission."""
    from utils.data_revision import frame_digest

    market_inputs = (
        dict(factor_df.attrs.get("market_factor_inputs") or {})
        if hasattr(factor_df, "attrs")
        else {}
    )
    factor_panel_sha256 = (
        frame_digest(factor_df)
        if factor_df is not None and not factor_df.empty
        else None
    )
    preprocess_cfg = dict(synthesis_config.get("preprocess") or {})
    neutral_cfg = dict(synthesis_config.get("neutralization") or {})
    aux_features: List[str] = []
    slot_id = getattr(synth, "_slot_id", "jq_ashare_local")
    if neutral_cfg.get("enabled") and (
        slot_id == "jq_ashare_local"
        or neutral_cfg.get("on_missing_aux", "skip") == "error"
    ):
        if neutral_cfg.get("market_cap", True):
            aux_features.append("factor_data.natural_log_of_market_cap")
        if neutral_cfg.get("industry", True):
            aux_features.append("industry_membership.sw_l1_code")
    if method == "size_conditional_elasticnet" and (
        "factor_data.natural_log_of_market_cap" not in aux_features
    ):
        aux_features.append("factor_data.natural_log_of_market_cap")

    blend_weights = synthesis_config.get("blend_weights")
    blend_factor_names = (
        [str(k) for k in blend_weights.keys()]
        if isinstance(blend_weights, Mapping)
        else []
    )
    target_res = synthesis_config.get("target_residualization")
    baseline_factor_names: List[str] = []
    if isinstance(target_res, Mapping) and target_res.get("enabled"):
        raw_bf = target_res.get("baseline_factors")
        if isinstance(raw_bf, list):
            baseline_factor_names.extend(str(item) for item in raw_bf if item)
        elif target_res.get("baseline_factor"):
            baseline_factor_names.append(str(target_res["baseline_factor"]))

    if method == "lightgbm":
        from factor_synthesis.qlib_adapter.qlib_lgb_model import _resolve_lgb_random_state

        random_seed = _resolve_lgb_random_state(
            synthesis_config, default=default_random_seed
        )
    else:
        raw_seed = synthesis_config.get("random_state", default_random_seed)
        random_seed = int(raw_seed) if raw_seed is not None else default_random_seed
    record = {
        "synthesis_name": synthesis_name,
        "method": method,
        "training_factor_names": list(training_factor_names),
        "blend_factor_names": blend_factor_names,
        "baseline_factor_names": baseline_factor_names,
        "blend_with_original_ratio": float(
            synthesis_config.get("blend_with_original_ratio", 0.0) or 0.0
        ),
        "dynamic_blend_enabled": bool(
            (synthesis_config.get("dynamic_blend") or {}).get("enabled", False)
        ),
        "market_factor_inputs": market_inputs,
        "factor_panel_sha256": factor_panel_sha256,
        "preprocess_cfg": preprocess_cfg,
        "preprocessing_params": {
            "preprocess": preprocess_cfg,
            "neutralization": neutral_cfg,
            "missing_data_strategy": synth.config.get("missing_data_strategy", "drop"),
            "ffill_limit": synth.config.get("ffill_limit", 30),
            "distribution_prefilter": dict(
                synthesis_config.get("distribution_prefilter") or {}
            ),
            "postprocess_cs_standardize": bool(
                synthesis_config.get("postprocess_cs_standardize", True)
            ),
        },
        "aux_features_required": sorted(aux_features),
        "random_seed": random_seed,
        "model_artifact_files": list(model_artifact_files),
        "model_infos": list(model_infos or []),
    }
    synth._last_bundle_synthesis = record
    if not hasattr(synth, "_bundle_syntheses") or synth._bundle_syntheses is None:
        synth._bundle_syntheses = {}
    synth._bundle_syntheses[synthesis_name] = record


def collect_effective_factor_names(
    synthesis_info: Mapping[str, Any],
    backtest_info: Mapping[str, Any],
    model_artifact_files: Sequence[Tuple[str, str]],
) -> List[str]:
    """Collect ordered unique factor IDs required to replay a StrategyBundle."""
    ordered: List[str] = []

    def _add(name: Any) -> None:
        if name is None:
            return
        text = str(name).strip()
        if text and text not in ordered:
            ordered.append(text)

    for fid in synthesis_info.get("training_factor_names") or ():
        _add(fid)

    include_blend = bool(
        float(synthesis_info.get("blend_with_original_ratio", 0.0) or 0.0) > 0.0
        or synthesis_info.get("dynamic_blend_enabled")
        or backtest_info.get("pure_blend_factor")
    )
    if include_blend:
        for fid in synthesis_info.get("blend_factor_names") or ():
            _add(fid)
    for fid in synthesis_info.get("baseline_factor_names") or ():
        _add(fid)
    if backtest_info.get("pure_blend_factor"):
        _add(backtest_info["pure_blend_factor"])

    for info in synthesis_info.get("model_infos") or ():
        if not isinstance(info, Mapping):
            continue
        for fid in info.get("feature_names") or ():
            _add(fid)
        coeffs = info.get("coefficients")
        if isinstance(coeffs, Mapping):
            if isinstance(coeffs.get("global_coefficients"), Mapping):
                for fid in coeffs["global_coefficients"].keys():
                    _add(fid)
            else:
                for fid in coeffs.keys():
                    _add(fid)
        blend_map = info.get("blend_weights")
        if isinstance(blend_map, Mapping) and (
            include_blend or float(info.get("blend_with_original_ratio", 0.0) or 0.0) > 0.0
        ):
            for fid in blend_map.keys():
                _add(fid)
        for item in info.get("market_factor_inputs") or ():
            if isinstance(item, Mapping) and item.get("factor_id"):
                _add(item["factor_id"])

    for role, raw_src in model_artifact_files:
        if role != "model_bundle":
            continue
        src = Path(raw_src)
        if not src.is_file():
            continue
        try:
            payload = json.loads(src.read_text(encoding="utf-8"))
        except Exception:
            continue
        models = (
            payload.get("index", {}).get("models", [])
            if isinstance(payload, Mapping)
            else []
        )
        for m in models:
            if not isinstance(m, Mapping):
                continue
            for fid in m.get("feature_names") or ():
                _add(fid)
            if isinstance(m.get("weights"), Mapping):
                for fid in m["weights"].keys():
                    _add(fid)
            if isinstance(m.get("blend_weights"), Mapping) and (
                include_blend
                or m.get("blend_only")
                or float(m.get("blend_with_original_ratio", 0.0) or 0.0) > 0.0
            ):
                for fid in m["blend_weights"].keys():
                    _add(fid)

    return ordered


def emit_strategy_bundle(
    synth: Any, *, execution: Mapping[str, Any], metrics: Dict[str, Any]
) -> None:
    """Emit verified StrategyBundle artifact(s) for completed synthesis backtests."""
    from factor_synthesis.strategy_bundle import (
        BundleArtifactRef,
        StrategyBundle,
        StrategyBundleError,
        StrategyFactorSpec,
        sha256_file,
        write_strategy_bundle,
    )
    from utils.contracts.execution_result import (
        SCHEMA_VERSION as EXEC_SCHEMA_VERSION,
        _json_values,
        config_sha256,
    )
    from utils.market_factor import MarketFactorValueStore

    execution_dir = getattr(synth, "execution_dir", None)
    if execution_dir is None:
        return
    if not execution or int(execution.get("completed", 0)) < 1:
        return

    syntheses_map: Dict[str, Dict[str, Any]] = dict(
        getattr(synth, "_bundle_syntheses", None) or {}
    )
    if not syntheses_map and getattr(synth, "_last_bundle_synthesis", None):
        last_s = synth._last_bundle_synthesis
        syntheses_map[str(last_s["synthesis_name"])] = last_s

    candidates: List[Dict[str, Any]] = list(
        getattr(synth, "_bundle_backtests", None) or []
    )
    if not candidates and getattr(synth, "_last_bundle_backtest", None):
        last_b = dict(synth._last_bundle_backtest)
        if "synthesis_name" not in last_b and syntheses_map:
            last_b["synthesis_name"] = next(iter(syntheses_map))
        if "trial_id" not in last_b:
            last_b["trial_id"] = str(
                (last_b.get("summary") or {}).get("trial_id") or "default"
            )
        candidates = [last_b]

    top_k_enabled = (
        synth.config.get("performance_evaluation", {})
        .get("top_k_strategy", {})
        .get("enabled", False)
    )
    if not candidates:
        if top_k_enabled:
            raise RuntimeError("backtest_metrics_missing")
        return

    slot = synth._get_slot() if hasattr(synth, "_get_slot") else None
    if slot is None:
        return

    store = None
    store_root = getattr(synth, "factor_values_store", None)
    if store_root:
        store = MarketFactorValueStore(store_root)
    elif getattr(synth, "factor_duckdb_path", None):
        candidate_store = MarketFactorValueStore.beside_results_database(
            synth.factor_duckdb_path
        )
        if candidate_store.identities_path.is_file():
            store = candidate_store

    identity_meta: Dict[str, Dict[str, Any]] = {}
    identities_by_factor: Dict[str, List[str]] = {}
    if store is not None:
        try:
            id_df = store.list_identities(
                slot_id=slot.slot_id, frequency=synth.frequency
            )
            for row in id_df.to_dict("records"):
                fhash = str(row["factor_identity_hash"])
                identity_meta[fhash] = row
                identities_by_factor.setdefault(str(row["factor_id"]), []).append(fhash)
        except Exception:
            identity_meta = {}
            identities_by_factor = {}

    method_candidate_counts: Dict[str, int] = {}
    for cand in candidates:
        sname = str(cand.get("synthesis_name") or "")
        method_candidate_counts[sname] = method_candidate_counts.get(sname, 0) + 1

    multi_candidate = len(candidates) > 1
    emitted_bundles: List[Dict[str, Any]] = []
    used_bundle_dirs: set[Path] = set()

    for cand_idx, backtest_info in enumerate(candidates):
        synthesis_name = str(backtest_info.get("synthesis_name") or "")
        synthesis_info = syntheses_map.get(synthesis_name)
        if not synthesis_info:
            raise StrategyBundleError(
                f"Missing synthesis metadata for backtest candidate {synthesis_name!r}"
            )

        raw_model_files = list(synthesis_info.get("model_artifact_files") or [])
        staging_dir = Path(execution_dir) / f".strategy_bundle_staging_{cand_idx}"
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        staging_dir.mkdir(parents=True, exist_ok=True)

        try:
            # 1. Stage replayable model artifacts (fail-closed if missing).
            source_files: Dict[str, Path] = {}
            model_refs: List[BundleArtifactRef] = []
            used_rel_paths: set[str] = set()
            for role, raw_src in raw_model_files:
                src = Path(raw_src)
                if not src.is_file():
                    continue
                rel = f"models/{src.name}"
                if rel in used_rel_paths:
                    rel = f"models/{len(used_rel_paths)}_{src.name}"
                used_rel_paths.add(rel)
                source_files[rel] = src
                model_refs.append(
                    BundleArtifactRef(
                        path=rel,
                        sha256=sha256_file(src),
                        artifact_type=role,
                        size_bytes=src.stat().st_size,
                    )
                )
            if not model_refs or not any(
                ref.artifact_type in {"model_bundle", "model_weights", "lgb_model", "model_index"}
                for ref in model_refs
            ):
                raise StrategyBundleError(
                    f"Cannot emit StrategyBundle for {synthesis_name!r}: missing required replayable model/weights artifacts"
                )

            # 2. Resolve effective factor dependencies (training, blend, fallback).
            market_inputs = dict(synthesis_info.get("market_factor_inputs") or {})
            identities_map = dict(market_inputs.get("identities") or {})
            extra_inputs = backtest_info.get("extra_market_factor_inputs")
            if isinstance(extra_inputs, Mapping):
                for k, v in (extra_inputs.get("identities") or {}).items():
                    identities_map.setdefault(str(k), str(v))
            for info in synthesis_info.get("model_infos") or ():
                if isinstance(info, Mapping):
                    for item in info.get("market_factor_inputs") or ():
                        if isinstance(item, Mapping) and item.get("factor_id") and item.get("factor_identity_hash"):
                            identities_map.setdefault(
                                str(item["factor_id"]),
                                str(item["factor_identity_hash"]),
                            )

            effective_factors = synth._collect_effective_factor_names(
                synthesis_info, backtest_info, raw_model_files
            )
            pinned_identities = getattr(synth, "factor_identities", None) or {}
            preprocess_cfg = synthesis_info["preprocess_cfg"]
            default_prep = preprocess_cfg.get("ALL", "none")
            blend_names_set = set(synthesis_info.get("blend_factor_names") or ())
            factor_specs: List[StrategyFactorSpec] = []
            for fid in effective_factors:
                fhash = identities_map.get(fid)
                if not fhash and fid in pinned_identities:
                    fhash = str(pinned_identities[fid])
                if not fhash and len(identities_by_factor.get(fid, ())) == 1:
                    fhash = identities_by_factor[fid][0]
                if fhash:
                    identities_map[fid] = fhash
                if not fhash:
                    fallback_payload = {
                        "slot_id": slot.slot_id,
                        "frequency": synth.frequency,
                        "factor_id": fid,
                        "factor_panel_sha256": synthesis_info.get("factor_panel_sha256"),
                        "factor_duckdb_path": getattr(synth, "factor_duckdb_path", None),
                        "data_bindings": synth.config.get("data_bindings") or {},
                    }
                    fhash = hashlib.sha256(
                        json.dumps(fallback_payload, sort_keys=True, default=str).encode("utf-8")
                    ).hexdigest()
                meta = identity_meta.get(fhash, {})
                source_module = meta.get("source_module") or meta.get("factor_class")
                if source_module is not None:
                    source_module = str(source_module).strip() or None
                prep_value = preprocess_cfg.get(
                    fid, "zscore" if fid in blend_names_set and fid not in preprocess_cfg else default_prep
                )
                factor_specs.append(
                    StrategyFactorSpec(
                        factor_id=fid,
                        factor_identity_hash=fhash,
                        frequency=synth.frequency,
                        preprocessing=prep_value,
                        aux_features_required=tuple(
                            synthesis_info["aux_features_required"]
                        ),
                        source_module=source_module,
                    )
                )

            # 3. Stage backtest returns & NAV CSVs.
            returns_series = backtest_info.get("returns_series")
            if returns_series is None or returns_series.empty:
                ret_art = backtest_info.get("return_series_artifact") or {}
                ret_csv = ret_art.get("path")
                if ret_csv and Path(ret_csv).is_file():
                    df_ret = pd.read_csv(ret_csv)
                    returns_series = pd.Series(
                        pd.to_numeric(df_ret["net_return"], errors="coerce").values,
                        index=pd.to_datetime(df_ret["date"]),
                    ).dropna()
            if returns_series is None or returns_series.empty:
                raise StrategyBundleError(
                    f"Missing backtest returns series for {synthesis_name!r} ({backtest_info.get('trial_id')})"
                )

            is_daily = bool(
                synth.frequency == "1d"
                and returns_series.index.tz is None
                and returns_series.index.equals(returns_series.index.normalize())
            )
            date_strs = (
                returns_series.index.strftime("%Y-%m-%d")
                if is_daily
                else [pd.Timestamp(ts).isoformat() for ts in returns_series.index]
            )
            ret_df = pd.DataFrame(
                {"date": date_strs, "net_return": returns_series.astype(float).values}
            )
            nav_values = (1.0 + returns_series.astype(float)).cumprod()
            nav_df = pd.DataFrame({"date": date_strs, "nav": nav_values.values})

            ret_stage = staging_dir / "returns.csv"
            nav_stage = staging_dir / "nav.csv"
            ret_df.to_csv(ret_stage, index=False)
            nav_df.to_csv(nav_stage, index=False)
            source_files["backtest/returns.csv"] = ret_stage
            source_files["backtest/nav.csv"] = nav_stage

            backtest_returns_ref = BundleArtifactRef(
                path="backtest/returns.csv",
                sha256=sha256_file(ret_stage),
                artifact_type="backtest_returns",
                size_bytes=ret_stage.stat().st_size,
            )
            backtest_nav_ref = BundleArtifactRef(
                path="backtest/nav.csv",
                sha256=sha256_file(nav_stage),
                artifact_type="backtest_nav",
                size_bytes=nav_stage.stat().st_size,
            )

            # 4. Stage execution_result.v1 provenance snapshot.
            exec_snapshot = {
                "schema_version": EXEC_SCHEMA_VERSION,
                "command": "factor-synthesis",
                "run_id": synth.run_id or Path(execution_dir).name,
                "execution_id": Path(execution_dir).name,
                "config_sha256": config_sha256(synth.config_path),
                "execution": {**dict(execution), "status": "succeeded"},
                "metrics": _json_values(_bundle_metric_provenance(
                    {
                        k: v
                        for k, v in metrics.items()
                        if k not in ("strategy_bundle", "strategy_bundles")
                    }
                )),
                "artifacts": [],
            }
            exec_stage = staging_dir / "execution_result.json"
            exec_stage.write_text(
                json.dumps(
                    _json_values(exec_snapshot),
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                    default=str,
                )
                + "\n",
                encoding="utf-8",
            )
            exec_rel = "provenance/execution_result.json"
            source_files[exec_rel] = exec_stage
            exec_sha256 = sha256_file(exec_stage)

            perf_summary = _performance_summary(backtest_info["summary"])

            # 5. Bind real data digests for bars and factor shards read.
            shard_paths: List[str] = []
            for raw_p in (market_inputs.get("shard_paths") or ()):
                if str(raw_p) not in shard_paths:
                    shard_paths.append(str(raw_p))
            if isinstance(extra_inputs, Mapping):
                for raw_p in (extra_inputs.get("shard_paths") or ()):
                    if str(raw_p) not in shard_paths:
                        shard_paths.append(str(raw_p))
            factor_shards = [
                {
                    "path": str(Path(p).name),
                    "sha256": sha256_file(p),
                }
                for p in sorted(shard_paths)
                if Path(p).is_file()
            ]
            slot_fingerprint: Dict[str, Any] = {
                **slot_market_db_identity(slot),
                "slot_id": slot.slot_id,
                "frequency": synth.frequency,
                "analysis_period": dict(synth.config.get("analysis_period") or {}),
                "factor_identities": identities_map,
                "factor_shards": factor_shards,
                "factor_panel_sha256": synthesis_info.get("factor_panel_sha256"),
            }
            exec_fp = backtest_info.get("execution_bars_fingerprint")
            if isinstance(exec_fp, Mapping):
                slot_fingerprint.update(exec_fp)
            if slot.slot_data_fingerprint is not None:
                slot_fingerprint["registered"] = slot.slot_data_fingerprint

            slot_config_hash = (
                slot.slot_config_hash
                or getattr(synth._slot_config_obj, "slot_config_hash", None)
            )

            trial_id = str(backtest_info.get("trial_id") or f"trial_{cand_idx}")
            if not multi_candidate:
                bundle_dir = Path(execution_dir) / "strategy_bundle"
                strategy_id = synthesis_name
            else:
                safe_trial = "".join(
                    ch if ch.isalnum() or ch in {"-", "_", "."} else "_"
                    for ch in trial_id
                ).strip("._") or f"candidate_{cand_idx}"
                bundle_dir = Path(execution_dir) / "strategy_bundles" / safe_trial
                if bundle_dir in used_bundle_dirs:
                    bundle_dir = Path(execution_dir) / "strategy_bundles" / f"{cand_idx}_{safe_trial}"
                strategy_id = (
                    synthesis_name
                    if method_candidate_counts.get(synthesis_name, 0) == 1
                    else f"{synthesis_name}__{trial_id}"
                )
            used_bundle_dirs.add(bundle_dir)

            rebalance_cfg = dict(backtest_info["rebalance_config"])
            rebalance_cfg["synthesis_name"] = synthesis_name
            rebalance_cfg["trial_id"] = trial_id

            bundle = StrategyBundle(
                strategy_id=strategy_id,
                slot_id=slot.slot_id,
                slot_config_hash=slot_config_hash,
                calendar_hash=slot.calendar.calendar_hash,
                slot_data_fingerprint=slot_fingerprint,
                frequency=synth.frequency,
                factors=tuple(factor_specs),
                synthesis_method=str(synthesis_info["method"]),
                model_artifacts=tuple(model_refs),
                preprocessing_params=synthesis_info["preprocessing_params"],
                random_seed=int(synthesis_info["random_seed"]),
                rebalance_config=rebalance_cfg,
                execution_profile=backtest_info["execution_profile"],
                universe_filter=backtest_info["universe_filter"],
                allow_short=bool(backtest_info["allow_short"]),
                benchmark_instrument=backtest_info["benchmark_instrument"],
                performance_summary=perf_summary,
                backtest_returns=backtest_returns_ref,
                backtest_nav=backtest_nav_ref,
                execution_result_ref=exec_rel,
                execution_result_sha256=exec_sha256,
            )

            written_dir = write_strategy_bundle(
                bundle, bundle_dir, source_files=source_files
            )
            if not multi_candidate:
                manifest_copy = Path(execution_dir) / "strategy_bundle_manifest.json"
                shutil.copy2(written_dir / "manifest.json", manifest_copy)
                manifest_path_str = str(manifest_copy.resolve())
            else:
                manifest_path_str = str((written_dir / "manifest.json").resolve())

            emitted_bundles.append(
                {
                    "schema_version": bundle.schema_version,
                    "strategy_id": bundle.strategy_id,
                    "synthesis_name": synthesis_name,
                    "trial_id": trial_id,
                    "selection_mode": rebalance_cfg.get("selection_mode"),
                    "top_k": rebalance_cfg.get("top_k"),
                    "top_pct": rebalance_cfg.get("top_pct"),
                    "bundle_dir": str(written_dir.resolve()),
                    "manifest_path": manifest_path_str,
                    "bundle_hash": bundle.bundle_hash,
                    "slot_id": bundle.slot_id,
                    "frequency": bundle.frequency,
                    "synthesis_method": bundle.synthesis_method,
                    "factor_count": len(bundle.factors),
                }
            )
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)

    if emitted_bundles:
        if top_k_enabled and isinstance(synth.config.get("synthesis_methods"), Mapping):
            emitted_trial_ids_list = [
                str(item.get("trial_id") or "").strip()
                for item in emitted_bundles
            ]
            if len(emitted_trial_ids_list) != len(set(emitted_trial_ids_list)):
                raise StrategyBundleError(
                    f"Duplicate emitted StrategyBundle trial_id(s): {emitted_trial_ids_list}"
                )
            emitted_trial_ids = set(emitted_trial_ids_list)
            expected_trial_ids: List[str] = []
            for sname, scfg in synth.config["synthesis_methods"].items():
                for exp in synth._expected_backtest_trials(sname, scfg):
                    if exp.get("method") != "pca":
                        expected_trial_ids.append(exp["trial_id"])
            missing_bundle_trials = [
                tid for tid in expected_trial_ids if tid not in emitted_trial_ids
            ]
            if missing_bundle_trials:
                raise StrategyBundleError(
                    f"Missing emitted StrategyBundle for expected trial_id(s): {missing_bundle_trials}"
                )
        metrics["strategy_bundles"] = emitted_bundles
        metrics["strategy_bundle"] = emitted_bundles[-1]
