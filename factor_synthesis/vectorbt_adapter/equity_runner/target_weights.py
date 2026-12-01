"""Target-weight construction, overlay selection/weighting, and bundle scoring."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple

import numpy as np
import pandas as pd

from utils.strategy_kernel import (
    DEFAULT_TS_MAX_STALENESS,
    TIME_SERIES_METHODS,
    _align_timestamp_to_index,
    _normalize_ts_history_panel,
    _validate_time_series_params,
    _validate_ts_max_staleness,
    equal_target_weights,
    linear_signal,
    model_for_date,
    preprocess_cross_section_series,
    resolve_preprocess_method,
    resolve_time_series_params,
    resolve_ts_max_staleness,
    standardize_composite_scores,
    time_series_standardize_at_asof,
    valid_factor_mask,
)
from utils.output_paths import open_diagnostic

from ..portfolio_policy import SharedPortfolioPolicy

try:
    import lightgbm as lgb

    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    lgb = None


_CS_PREPROCESS_METHODS = frozenset(
    {
        "zscore",
        "winsorize_zscore",
        "raw_zscore",
        "rank_zscore",
        "rank",
        "binning",
        "gauss_rank",
    }
)
_SESSION_DATE_KEY_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def select_with_overlays(
    ranked: pd.Series,
    effective_top_k: int,
    held: Set[str],
    overlay: Mapping[str, Any],
) -> List[str]:
    """Apply banding (hysteresis) and tranche turnover throttle to selection."""
    ranked_list = list(ranked.index)
    n = len(ranked_list)
    if n == 0 or effective_top_k <= 0:
        return ranked_list[:effective_top_k]
    rank_of = {stock: idx for idx, stock in enumerate(ranked_list)}

    banding = overlay["banding"]
    if banding["enabled"]:
        # The entry band must always be wide enough to establish a full
        # Top-K book. Otherwise a small universe starts under-invested.
        buy_n = max(effective_top_k, int(round(n * banding["buy_rank_pct"])))
        sell_n = max(buy_n, int(round(n * banding["sell_rank_pct"])))
        sell_n = min(sell_n, n)
        kept = [s for s in ranked_list if s in held and rank_of[s] < sell_n]
        kept = kept[:effective_top_k]
        buy_candidates = [s for s in ranked_list[:buy_n] if s not in held]
        free_slots = max(0, effective_top_k - len(kept))
        selected = kept + buy_candidates[:free_slots]
    else:
        selected = ranked_list[:effective_top_k]

    tranches = overlay["tranches"]
    if tranches["enabled"] and tranches["n_tranches"] > 1:
        max_new = max(1, math.ceil(effective_top_k / tranches["n_tranches"]))
        kept_selected = [s for s in selected if s in held]
        new_selected = [s for s in selected if s not in held]
        if len(new_selected) > max_new:
            allowed_new = new_selected[:max_new]
            backfill = [
                s
                for s in ranked_list
                if s in held and s not in kept_selected and s not in allowed_new
            ]
            free = effective_top_k - len(kept_selected) - len(allowed_new)
            selected = kept_selected + allowed_new + backfill[: max(0, free)]

    selected = sorted(set(selected), key=lambda s: rank_of.get(s, n))
    return selected[:effective_top_k]


def apply_max_weight_cap(
    weights: Dict[str, float], max_weight: float
) -> Dict[str, float]:
    """Cap each weight at max_weight, redistributing excess to uncapped names."""
    if max_weight <= 0 or not weights:
        return weights
    n = len(weights)
    if max_weight * n < 1.0 - 1e-9:
        return {stock: 1.0 / n for stock in weights}
    result = dict(weights)
    for _ in range(100):
        capped = {s: w for s, w in result.items() if w > max_weight + 1e-12}
        if not capped:
            break
        excess = sum(result[s] - max_weight for s in capped)
        for s in capped:
            result[s] = max_weight
        uncapped = [s for s in result if s not in capped]
        uncapped_total = sum(result[s] for s in uncapped)
        if not uncapped or uncapped_total <= 0:
            break
        for s in uncapped:
            result[s] += excess * (result[s] / uncapped_total)
    return result


def blend_partial_rebalance(
    target_map: Dict[str, float],
    prev_weight_map: Dict[str, float],
    partial_rebalance_cfg: Mapping[str, Any],
) -> Dict[str, float]:
    """Garleanu-Pedersen style partial adjustment toward the target book."""
    rate = float(partial_rebalance_cfg["trade_rate"])
    min_weight = float(partial_rebalance_cfg["min_weight"])
    prev_total = sum(w for w in prev_weight_map.values() if w > 0)
    if prev_total <= 1e-12:
        return dict(target_map)
    prev_norm = {s: w / prev_total for s, w in prev_weight_map.items() if w > 0}
    names = sorted(set(prev_norm) | set(target_map))
    blended = {
        s: (1.0 - rate) * prev_norm.get(s, 0.0) + rate * target_map.get(s, 0.0)
        for s in names
    }
    blended = {s: w for s, w in blended.items() if w >= max(min_weight, 1e-9)}
    total = sum(blended.values())
    if total <= 1e-12:
        return dict(target_map)
    return {s: w / total for s, w in blended.items()}


def compute_overlay_weights(
    runner: Any,
    selected: List[str],
    score_series: pd.Series,
    price_df: pd.DataFrame,
    as_of_date: Any,
    prev_weights: Optional[Dict[str, float]] = None,
    *,
    returns_df: Optional[pd.DataFrame] = None,
) -> Dict[str, float]:
    """Compute normalized intra-portfolio weights for the selected names."""
    if not selected:
        return {}
    scheme = runner.overlay["weighting"]["scheme"]
    raw: Dict[str, float] = {}
    if scheme == "mvo":
        mvo_weights_val = (
            runner._mvo_weights(
                selected,
                score_series,
                price_df,
                as_of_date,
                prev_weights or {},
                returns_df=returns_df,
            )
            if returns_df is not None
            else runner._mvo_weights(
                selected, score_series, price_df, as_of_date, prev_weights or {}
            )
        )
        if mvo_weights_val is not None:
            raw = mvo_weights_val
            runner._mvo_diagnostics.append(
                {"date": str(as_of_date), "state": "optimized"}
            )
        else:
            runner._mvo_diagnostics.append(
                {"date": str(as_of_date), "state": "fallback_signal"}
            )
            runner.logger.debug(
                f"[Overlay] MVO unavailable at {as_of_date}; falling back to signal weights"
            )
            k = len(selected)
            raw = {stock: float(k - idx) for idx, stock in enumerate(selected)}
    elif scheme == "inverse_vol":
        vols = (
            runner._trailing_volatility(
                selected, price_df, as_of_date, returns_df=returns_df
            )
            if returns_df is not None
            else runner._trailing_volatility(selected, price_df, as_of_date)
        )
        for stock in selected:
            vol = vols.get(stock)
            raw[stock] = (1.0 / vol) if (vol is not None and vol > 1e-9) else 0.0
        if sum(raw.values()) <= 0:
            raw = {stock: 1.0 for stock in selected}
    elif scheme == "raw_score":
        values = pd.to_numeric(score_series.reindex(selected), errors="coerce")
        raw = {
            stock: max(0.0, float(value)) if pd.notna(value) else 0.0
            for stock, value in values.items()
        }
        if sum(raw.values()) <= 0:
            raw = {stock: 1.0 for stock in selected}
    elif scheme == "signal":
        k = len(selected)
        for idx, stock in enumerate(selected):
            raw[stock] = float(k - idx)
    else:  # equal
        raw = {stock: 1.0 for stock in selected}

    total = sum(raw.values())
    if total <= 0:
        weights = equal_target_weights(selected)
    else:
        weights = {stock: value / total for stock, value in raw.items()}

    max_weight = runner.overlay["weighting"]["max_weight"]
    if max_weight is not None:
        if float(max_weight) * len(weights) < 1.0 - 1e-9:
            runner.logger.warning(
                f"[Overlay] max_weight={max_weight} infeasible for {len(weights)} names "
                f"({float(max_weight) * len(weights):.2f} < 1.0): falling back to EQUAL "
                f"weight; the '{scheme}' scheme is NOT applied"
            )
        weights = runner._apply_max_weight_cap(weights, float(max_weight))
    return weights


def load_bundle(runner: Any) -> dict:
    """Load and cache Lasso/LightGBM model bundle."""
    if runner._bundle_data is not None:
        return runner._bundle_data

    if not runner.bundle_path or not os.path.exists(runner.bundle_path):
        runner.logger.warning(f"[BUNDLE] Bundle not found: {runner.bundle_path}")
        runner._bundle_data = {}
        runner._bundle_models = []
        return runner._bundle_data

    try:
        with open(runner.bundle_path, "r", encoding="utf-8") as f:
            runner._bundle_data = json.load(f)

        index = runner._bundle_data.get("index", {})
        runner._bundle_models = index.get("models", [])
        if index.get("requires_parent_baseline", False):
            expected_count = int(index.get("expected_model_count", -1))
            if expected_count != len(runner._bundle_models):
                raise ValueError(
                    "incomplete parent bundle: "
                    f"expected {expected_count} models, found {len(runner._bundle_models)}"
                )
            missing_parent = [
                str(model.get("train_end", "unknown"))
                for model in runner._bundle_models
                if not isinstance(model.get("parent_baseline"), dict)
                or not model.get("parent_baseline")
            ]
            if missing_parent:
                raise ValueError(
                    "incomplete parent bundle: parent_baseline missing for "
                    + ", ".join(missing_parent)
                )

        model_dates = [m.get("train_end") for m in runner._bundle_models]
        blend_only_count = sum(
            1 for m in runner._bundle_models if m.get("blend_only", False)
        )

        runner.logger.info(
            f"[BUNDLE_LOADED] n_models={len(runner._bundle_models)}, blend_only_models={blend_only_count}"
        )
        runner.logger.info(f"[BUNDLE_INFO] model_train_ends={model_dates}")

    except ValueError as e:
        runner.logger.error(f"[BUNDLE_ERROR] Failed to load bundle: {e}")
        runner._bundle_data = {}
        runner._bundle_models = []
        raise
    except Exception as e:
        runner.logger.error(f"[BUNDLE_ERROR] Failed to load bundle: {e}")
        runner._bundle_data = {}
        runner._bundle_models = []

    return runner._bundle_data


def get_model_for_date(runner: Any, current_date_str: str) -> Optional[dict]:
    """Get latest bundle model with ``train_end < current_date_str``."""
    runner._load_bundle()

    if not runner._bundle_models:
        runner.logger.warning(
            f"[MODEL_SELECT] No models in bundle for date={current_date_str}"
        )
        return None

    best_model = model_for_date(runner._bundle_models, current_date_str)

    if best_model:
        is_blend_only = best_model.get("blend_only", False)
        n_features = len(best_model.get("feature_names", []))
        if runner.verbose_alignment:
            runner.logger.info(
                f"[MODEL_SELECT] date={current_date_str}|"
                f"selected_train_end={best_model.get('train_end')}|"
                f"n_features={n_features}|blend_only={is_blend_only}"
            )
    else:
        if runner.verbose_alignment:
            runner.logger.warning(
                f"[MODEL_SELECT] date={current_date_str}|no_model_available "
                f"(all train_end >= current_date)"
            )

    return best_model


def parent_baseline_scores_for_model(
    runner: Any, model_info: dict, date_str: str, stock_list: List[str]
) -> Optional[pd.Series]:
    """Load the frozen parent composite used by a leaf model."""
    contract = model_info.get("parent_baseline")
    if not isinstance(contract, dict) or not contract:
        return None
    path_value = str(contract.get("path", "")).strip()
    expected_sha256 = str(contract.get("sha256", "")).strip()
    if not path_value or not expected_sha256:
        raise ValueError("parent_baseline requires path and sha256")
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        if not runner.bundle_path:
            raise ValueError("relative parent baseline requires bundle_path")
        path = Path(runner.bundle_path).expanduser().resolve().parent / path
    path = path.resolve()
    cache_key = (str(path), expected_sha256)
    baseline = runner._parent_baseline_cache.get(cache_key)
    if baseline is None:
        if not path.is_file():
            raise FileNotFoundError(f"parent baseline not found: {path}")
        actual_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual_sha256 != expected_sha256:
            raise ValueError(f"parent baseline hash mismatch: {path}")
        frame = pd.read_parquet(path)
        if "composite_value" not in frame or not isinstance(
            frame.index, pd.MultiIndex
        ):
            raise ValueError(f"invalid parent baseline cache: {path}")
        if (
            "date" not in frame.index.names
            or "stock_code" not in frame.index.names
        ):
            raise ValueError(f"invalid parent baseline index: {path}")
        baseline = pd.to_numeric(frame["composite_value"], errors="coerce")
        if baseline.index.duplicated().any() or baseline.isna().any():
            raise ValueError(f"invalid parent baseline values: {path}")
        baseline = baseline.sort_index()
        runner._parent_baseline_cache[cache_key] = baseline

    try:
        scores = baseline.xs(pd.Timestamp(date_str), level="date")
    except KeyError as exc:
        raise ValueError(
            f"parent baseline has no scores for replay date {date_str}"
        ) from exc
    scores = pd.to_numeric(scores.reindex(stock_list), errors="coerce").dropna()
    if scores.empty:
        raise ValueError(
            f"parent baseline has no stock overlap for replay date {date_str}"
        )
    return scores


def is_lightgbm_bundle(runner: Any) -> bool:
    """Return True if the loaded bundle uses LightGBM models."""
    bundle = runner._load_bundle()

    if "models" in bundle and isinstance(bundle.get("models"), dict):
        index = bundle.get("index", {})
        models = index.get("models", [])
        if models and not models[0].get("weights"):
            return True

    return False


def load_lgb_booster_for_date(runner: Any, date_str: str) -> Optional["lgb.Booster"]:
    """Load LightGBM booster for a given date from bundle."""
    if not LIGHTGBM_AVAILABLE:
        runner.logger.warning("[LGB_LOAD] LightGBM not available")
        return None

    model_info = runner._get_model_for_date(date_str)
    if not model_info:
        return None

    model_file = model_info.get("model_file")
    if not model_file:
        runner.logger.warning(
            f"[LGB_LOAD] No model_file in model_info for {date_str}"
        )
        return None

    bundle = runner._load_bundle()
    models_dict = bundle.get("models", {})

    model_content = models_dict.get(model_file)
    if not model_content:
        runner.logger.warning(
            f"[LGB_LOAD] Model file {model_file} not found in bundle"
        )
        return None

    try:
        booster = lgb.Booster(model_str=model_content)

        if runner.verbose_alignment:
            runner.logger.info(
                f"[LGB_LOAD] Loaded booster for {date_str} from {model_file}"
            )

        return booster

    except Exception as e:
        runner.logger.error(f"[LGB_LOAD] Failed to load booster: {e}")
        return None


def preprocess_lgb_series(
    raw_series: pd.Series,
    fname: str,
    mode: Any,
    preprocess_cfg: Mapping[str, Any],
    *,
    date_str: str,
    history_panel: Optional[pd.DataFrame],
    context_tag: str,
    logger: logging.Logger,
    trading_dates: Any = None,
) -> pd.Series:
    """Apply unified cross-sectional, time-series, or no-op preprocessing for LGB."""
    if mode in (None, "", "none"):
        return raw_series.copy()
    if mode in TIME_SERIES_METHODS:
        return time_series_standardize_at_asof(
            raw_series,
            fname,
            mode,
            preprocess_cfg,
            history=history_panel,
            asof=date_str,
            trading_dates=trading_dates,
        )
    if mode in _CS_PREPROCESS_METHODS:
        return preprocess_cross_section_series(raw_series, mode, preprocess_cfg)
    logger.warning(
        f"[{context_tag}] Unknown method '{mode}' for {fname}, falling back to zscore"
    )
    return preprocess_cross_section_series(raw_series, "zscore", preprocess_cfg)


def compute_lgb_prediction(
    runner: Any,
    date_str: str,
    stock_list: List[str],
    return_raw_factors: bool = False,
) -> Tuple[pd.Series, Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Compute LightGBM predictions for a given date."""
    model_info = runner._get_model_for_date(date_str)
    if not model_info:
        return pd.Series(dtype=float), None, None

    booster = runner._load_lgb_booster_for_date(date_str)
    if booster is None:
        return pd.Series(dtype=float), None, None

    feature_names = model_info.get("feature_names", [])
    if not feature_names:
        runner.logger.warning(
            f"[LGB_PREDICT] No feature_names in model_info for {date_str}"
        )
        return pd.Series(dtype=float), None, None

    if runner._factor_loader is None:
        runner._factor_loader = runner._slot_provider.create_factor_loader(
            factor_db_path=runner.factor_db_path,
            factor_db_conn=runner.factor_db_conn,
            shared_cache=runner._factor_load_cache,
            price_db_path=runner.price_db_path,
            price_db_conn=runner.price_db_conn,
        )
        if runner._factor_loader is None:
            runner.logger.warning("[LGB_PREDICT] No factor database or store configured")
            return pd.Series(dtype=float), None, None

    canonical_stocks = sorted(set(stock_list))
    factor_df = runner._factor_loader.load_factors(
        date_str, canonical_stocks, feature_names
    )

    if factor_df.empty:
        runner.logger.debug(f"[LGB_PREDICT] No factor data for {date_str}")
        return pd.Series(dtype=float), None, None

    preprocess = model_info.get("standardization_method", {})
    preprocess_cfg = preprocess if isinstance(preprocess, Mapping) else {}
    blend_ratio = float(model_info.get("blend_with_original_ratio", 0.0) or 0.0)
    blend_weights = model_info.get("blend_weights", {})
    blend_standardize = (
        True
        if model_info.get("standardize") is None
        else bool(model_info.get("standardize"))
    )
    ts_needed: Set[str] = set()
    for fname in feature_names:
        mode = resolve_preprocess_method(preprocess_cfg, fname, default="rank_zscore")
        if mode in TIME_SERIES_METHODS:
            ts_needed.add(fname)
    if blend_ratio > 0 and blend_weights and blend_standardize:
        for fname in blend_weights:
            mode = resolve_preprocess_method(preprocess_cfg, fname, default="zscore")
            if mode in TIME_SERIES_METHODS:
                ts_needed.add(fname)

    history_panel: Optional[pd.DataFrame] = None
    ts_trading_dates: Any = None
    if ts_needed:
        ts_window, ts_min_periods = resolve_time_series_params(preprocess_cfg)
        ts_max_staleness = resolve_ts_max_staleness(preprocess_cfg)
        first_ts_mode = next(resolve_preprocess_method(preprocess_cfg, f, default="rank_zscore" if f in feature_names else "zscore") for f in sorted(ts_needed))
        _validate_time_series_params(first_ts_mode, ts_window, ts_min_periods, max_staleness=ts_max_staleness)
        history_panel = runner._load_ts_history_panel(date_str, canonical_stocks, ts_needed, ts_window, max_staleness=ts_max_staleness)
        ts_trading_dates = history_panel.attrs.get("_ts_trading_dates") if history_panel is not None else None

    processed = pd.DataFrame(index=factor_df.index)
    for fname in feature_names:
        if fname in factor_df.columns:
            raw = factor_df[fname]
            mode = resolve_preprocess_method(
                preprocess_cfg, fname, default="rank_zscore"
            )
            processed[fname] = runner._preprocess_lgb_series(
                raw,
                fname,
                mode,
                preprocess_cfg,
                date_str=date_str,
                history_panel=history_panel,
                context_tag="LGB_PREPROCESS",
                trading_dates=ts_trading_dates,
            )
        else:
            processed[fname] = 0.0

    processed = processed.reindex(columns=feature_names, fill_value=0.0)
    X = processed.fillna(0.0).values

    try:
        predictions = booster.predict(X)
        score = pd.Series(predictions, index=processed.index, name="lgb_score")

        if runner.verbose_alignment:
            runner.logger.info(
                f"[LGB_PREDICT] {date_str}: {len(score)} predictions generated"
            )

    except Exception as e:
        runner.logger.error(f"[LGB_PREDICT] Prediction failed: {e}")
        return pd.Series(dtype=float), None, None

    will_blend = bool(blend_ratio > 0 and blend_weights)
    raw_postprocess = model_info.get("postprocess_cs_standardize")
    postprocess_cs_standardize = (
        will_blend if raw_postprocess is None else bool(raw_postprocess)
    )

    if postprocess_cs_standardize and not score.empty:
        score = standardize_composite_scores(score)

    if will_blend:
        original_composite = pd.Series(0.0, index=score.index)

        for fname, bw in blend_weights.items():
            blend_factor_df = runner._factor_loader.load_factors(
                date_str, list(score.index), [fname]
            )

            if not blend_factor_df.empty and fname in blend_factor_df.columns:
                raw = blend_factor_df[fname].reindex(score.index)
                if blend_standardize:
                    preprocess_method = resolve_preprocess_method(
                        preprocess_cfg, fname, default="zscore"
                    )
                    std_series = runner._preprocess_lgb_series(
                        raw,
                        fname,
                        preprocess_method,
                        preprocess_cfg,
                        date_str=date_str,
                        history_panel=history_panel,
                        context_tag="LGB_BLEND",
                        trading_dates=ts_trading_dates,
                    )
                else:
                    std_series = raw

                original_composite += std_series.fillna(0.0) * bw

        score = score * (1 - blend_ratio) + original_composite * blend_ratio

        if runner.verbose_alignment:
            runner.logger.info(f"[LGB_BLEND] Applied blend_ratio={blend_ratio}")

    if return_raw_factors:
        return score, processed, factor_df
    return score, None, None


def apply_score_decay(runner: Any, scores: pd.Series, score_date: Any) -> pd.Series:
    """Smooth final composite scores without changing Top-K execution."""
    if not runner.score_decay_enabled:
        return scores

    current = pd.to_numeric(scores, errors="coerce").dropna().astype(float)
    current_date = pd.Timestamp(score_date).normalize()
    if runner._score_decay_date is None or runner._score_decay_state.empty:
        smoothed = current
    else:
        elapsed_days = (current_date - runner._score_decay_date).days
        if elapsed_days <= 0:
            raise ValueError("score decay dates must be strictly increasing")
        retention = 2.0 ** (
            -elapsed_days / runner.score_decay_half_life_days
        )
        previous = runner._score_decay_state.reindex(current.index)
        smoothed = current.copy()
        overlap = previous.notna()
        smoothed.loc[overlap] = (
            retention * previous.loc[overlap]
            + (1.0 - retention) * current.loc[overlap]
        )

    runner._score_decay_state = smoothed.copy()
    runner._score_decay_date = current_date
    return smoothed


def required_ts_window(model_info: Mapping[str, Any], needed: Set[str]) -> Optional[int]:
    """Return validated time-series lookback window when any active factor uses TS preprocessing."""
    if not model_info.get("standardize", True):
        return None
    methods = model_info.get("standardization_method", {})
    ts_modes = [
        resolve_preprocess_method(methods, name, default="zscore")
        for name in sorted(needed)
    ]
    first_ts = next((m for m in ts_modes if m in TIME_SERIES_METHODS), None)
    if first_ts is None:
        return None

    window, min_periods = resolve_time_series_params(methods)
    max_staleness = resolve_ts_max_staleness(methods)
    _validate_time_series_params(
        first_ts, window, min_periods, max_staleness=max_staleness
    )
    return int(window)


def resolve_ts_lookback_start(
    runner: Any, date_str: str, window: int, *, target_bars: Optional[int] = None
) -> str:
    """Resolve a strictly causal warmup start key covering ``window`` prior bars."""
    target_bars = max(30, int(window) * 2 + 15) if target_bars is None else int(target_bars)
    is_session_key = (
        runner.frequency == "1d"
        and bool(_SESSION_DATE_KEY_RE.fullmatch(str(date_str).strip()))
    )
    cal = None
    try:
        cal = runner._trading_calendar()
    except Exception:
        cal = None

    if cal is not None:
        try:
            if is_session_key:
                end_day = pd.Timestamp(date_str).normalize()
                if end_day >= cal.start:
                    sessions = cal.sessions(cal.start, min(end_day, cal.end))
                    if not sessions.empty:
                        idx = max(0, len(sessions) - target_bars)
                        return sessions[idx].strftime("%Y-%m-%d")
            elif hasattr(cal, "bar_grid"):
                end_ts = pd.Timestamp(date_str)
                end_utc = (
                    end_ts.tz_localize("UTC")
                    if end_ts.tz is None
                    else end_ts.tz_convert("UTC")
                )
                sess = (
                    cal.session_at(end_utc, frequency=runner.frequency)
                    or cal.session_at(end_utc)
                )
                anchor_day = (
                    pd.Timestamp(sess.session_date)
                    if sess is not None
                    else end_utc.tz_localize(None).normalize()
                )
                anchor_day = min(anchor_day, cal.end)
                if anchor_day >= cal.start:
                    days_back = max(30, target_bars * 7)
                    start_day = max(cal.start, anchor_day - pd.Timedelta(days=days_back))
                    grid = cal.bar_grid(runner.frequency, start_day, anchor_day)
                    prior = grid.loc[grid["timestamp_utc"] <= end_utc, "timestamp_utc"]
                    if len(prior) < target_bars and start_day > cal.start:
                        grid = cal.bar_grid(runner.frequency, cal.start, anchor_day)
                        prior = grid.loc[grid["timestamp_utc"] <= end_utc, "timestamp_utc"]
                    if not prior.empty:
                        idx = max(0, len(prior) - target_bars)
                        return pd.Timestamp(prior.iloc[idx]).isoformat()
        except Exception:
            pass

    if is_session_key:
        return (
            pd.Timestamp(date_str) - pd.Timedelta(days=max(30, int(window) * 3 + 15))
        ).strftime("%Y-%m-%d")
    end_ts = pd.Timestamp(date_str)
    end_utc = (
        end_ts.tz_localize("UTC")
        if end_ts.tz is None
        else end_ts.tz_convert("UTC")
    )
    return (
        end_utc - pd.Timedelta(days=max(30, int(window) * 7 + 15))
    ).isoformat()


def resolve_ts_earliest_start(runner: Any, date_str: str) -> Optional[str]:
    """Resolve earliest available calendar key strictly <= ``date_str``."""
    is_session_key = (
        runner.frequency == "1d"
        and bool(_SESSION_DATE_KEY_RE.fullmatch(str(date_str).strip()))
    )
    cal = None
    try:
        cal = runner._trading_calendar()
    except Exception:
        cal = None
    if cal is None:
        return None
    try:
        cal_start = pd.Timestamp(cal.start)
        if is_session_key:
            return cal_start.normalize().strftime("%Y-%m-%d")
        start_utc = (
            cal_start.tz_localize("UTC")
            if cal_start.tz is None
            else cal_start.tz_convert("UTC")
        )
        return start_utc.isoformat()
    except Exception:
        return None


def panels_to_ts_history_frame(
    panels: Mapping[str, pd.DataFrame],
    ordered_stocks: List[str],
    factors_sorted: List[str],
    date_str: str,
) -> pd.DataFrame:
    """Stack wide factor panels into sparse MultiIndex (date, stock_code) <= date_str."""
    if not ordered_stocks or not factors_sorted:
        return pd.DataFrame(
            columns=factors_sorted,
            index=pd.MultiIndex.from_tuples([], names=["date", "stock_code"]),
            dtype=float,
        )
    panel_map = {
        fname: (
            panels[fname]
            if fname in panels and isinstance(panels[fname], pd.DataFrame)
            else pd.DataFrame(columns=ordered_stocks, dtype=float)
        )
        for fname in factors_sorted
    }
    frame, _ = _normalize_ts_history_panel(
        panel_map, factors_sorted, pd.Index(ordered_stocks), asof=date_str
    )
    return frame.reindex(columns=factors_sorted)


def _runner_slot_view(runner: Any):
    slot = getattr(runner, "slot", None) or getattr(runner, "_auto_slot", None)
    return slot, (getattr(getattr(slot, "bar_feed", None), "view", None) or "ETH")


def _resolve_ts_staleness_start(runner: Any, date_str: str, staleness_limit: int) -> str:
    """Resolve strictly causal start key covering ``staleness_limit`` prior trading sessions."""
    is_session = runner.frequency == "1d" and bool(_SESSION_DATE_KEY_RE.fullmatch(str(date_str).strip()))
    try:
        cal = runner._trading_calendar()
    except Exception:
        cal = None
    slot, view = _runner_slot_view(runner)
    approx = None
    if is_session:
        approx = resolve_ts_lookback_start(runner, date_str, staleness_limit, target_bars=int(staleness_limit) + 1)
    elif cal is not None and hasattr(cal, "sessions"):
        from factor_synthesis.pipeline.preprocessing import _session_day_for_ts
        asof_day = min(_session_day_for_ts(cal, date_str, view=view, frequency=runner.frequency), pd.Timestamp(cal.end))
        sessions = cal.sessions(cal.start, asof_day) if asof_day >= pd.Timestamp(cal.start) else pd.DatetimeIndex([])
        if len(sessions):
            start_day = sessions[max(0, len(sessions) - 1 - int(staleness_limit))]
            if slot is not None and getattr(slot, "bar_feed", None) is not None:
                from factor_synthesis.core.pool_manager import market_bar_grid
                grid = market_bar_grid(slot, runner.frequency, start_day, start_day)
            elif hasattr(cal, "bar_grid"):
                grid = cal.bar_grid(runner.frequency, start_day, start_day, view=view)
            else:
                grid = pd.DataFrame()
            approx_ts = pd.Timestamp(grid["timestamp_utc"].iloc[0]) if (not grid.empty and "timestamp_utc" in grid.columns) else (start_day - pd.Timedelta(days=1)).tz_localize("UTC")
            approx = approx_ts.isoformat()
    if approx is None:
        end_ts = pd.Timestamp(date_str)
        end_utc = end_ts.tz_localize("UTC") if end_ts.tz is None else end_ts.tz_convert("UTC")
        approx = (end_utc - pd.Timedelta(days=max(30, int(staleness_limit) * 3 + 15))).isoformat()
    earliest_start = runner._resolve_ts_earliest_start(date_str)
    return earliest_start if (earliest_start is not None and pd.Timestamp(approx) < pd.Timestamp(earliest_start)) else approx


def _collect_ts_trading_dates(runner: Any, date_str: str, start_key: Optional[str], panels_list: Sequence[Mapping[str, pd.DataFrame]]) -> Optional[pd.DatetimeIndex]:
    """Return confirmed calendar session dates <= date_str, or None when no calendar exists."""
    from factor_synthesis.pipeline.preprocessing import extract_slot_trading_dates

    try:
        cal = runner._trading_calendar()
    except Exception:
        cal = None
    if cal is None:
        return None
    _, view = _runner_slot_view(runner)
    cal_dates = extract_slot_trading_dates(cal, start_key or cal.start, date_str, frequency=runner.frequency, view=view)
    if cal_dates is None or not len(cal_dates):
        return None
    return pd.DatetimeIndex(cal_dates).dropna().unique().sort_values()


def load_ts_history_panel(
    runner: Any,
    date_str: str,
    stock_list: List[str],
    needed: Set[str],
    ts_window: int,
    *,
    current_raw: Optional[pd.DataFrame] = None,
    max_staleness: Any = DEFAULT_TS_MAX_STALENESS,
) -> Optional[pd.DataFrame]:
    """Load strictly causal ``<= date_str`` MultiIndex factor history for TS standardization."""
    staleness_limit = _validate_ts_max_staleness(max_staleness, 1)
    if runner._factor_loader is None or not hasattr(
        runner._factor_loader, "load_factor_panel"
    ):
        return None
    ordered_stocks = list(dict.fromkeys(stock_list))
    factors_sorted = sorted(needed)
    if not ordered_stocks or not factors_sorted:
        return pd.DataFrame(
            columns=factors_sorted,
            index=pd.MultiIndex.from_tuples([], names=["date", "stock_code"]),
            dtype=float,
        )
    lookback_start = runner._resolve_ts_lookback_start(date_str, ts_window)
    panels = runner._factor_loader.load_factor_panel(
        lookback_start, date_str, ordered_stocks, factors_sorted
    )
    history_panel = runner._panels_to_ts_history_frame(
        panels, ordered_stocks, factors_sorted, date_str
    )
    loaded_panels: List[Mapping[str, pd.DataFrame]] = [panels]
    effective_start: Optional[str] = lookback_start

    def _finalize(frame: pd.DataFrame) -> pd.DataFrame:
        td = _collect_ts_trading_dates(runner, date_str, effective_start, loaded_panels)
        if td is not None:
            frame.attrs["_ts_trading_dates"] = tuple(pd.Timestamp(t).isoformat() for t in td)
        else:
            frame.attrs.pop("_ts_trading_dates", None)
            raw_parts: List[pd.DatetimeIndex] = []
            for p_map in loaded_panels:
                for df in (p_map or {}).values():
                    if not isinstance(df, pd.DataFrame) or df.empty:
                        continue
                    idx = pd.DatetimeIndex(df.index).dropna()
                    if not len(idx):
                        continue
                    idx = idx[idx <= _align_timestamp_to_index(date_str, idx)]
                    if len(idx):
                        raw_parts.append(idx)
            if raw_parts:
                ref_tz = (
                    frame.index.get_level_values("date").tz
                    if (not frame.empty and isinstance(frame.index, pd.MultiIndex))
                    else None
                ) or next((p.tz for p in raw_parts if p.tz is not None), None)
                raw_dates = pd.DatetimeIndex([], tz=ref_tz)
                for p in raw_parts:
                    aligned = p if p.tz == ref_tz else (p.tz_localize(ref_tz) if p.tz is None else (p.tz_convert("UTC").tz_localize(None) if ref_tz is None else p.tz_convert(ref_tz)))
                    raw_dates = raw_dates.union(aligned)
                raw_dates = raw_dates.dropna().unique().sort_values()
                if len(raw_dates):
                    frame.attrs["_ts_raw_dates"] = tuple(pd.Timestamp(t).isoformat() for t in raw_dates)
        if not frame.empty and isinstance(frame.index, pd.MultiIndex):
            idx = pd.DatetimeIndex(frame.index.get_level_values("date")).unique()
            if idx.tz is not None and (cal := runner._trading_calendar()) is not None:
                from factor_synthesis.pipeline.preprocessing import extract_timestamp_session_map
                _, view = _runner_slot_view(runner)
                sm = extract_timestamp_session_map(cal, idx, view=view, frequency=runner.frequency)
                if sm is not None:
                    frame.attrs["_ts_session_map"] = sm
        return frame

    if current_raw is not None:
        observed_mask = valid_factor_mask(
            current_raw.reindex(index=ordered_stocks, columns=factors_sorted),
            factors_sorted,
        )
        active_stocks = [
            stock for stock in ordered_stocks if bool(observed_mask.get(stock, False))
        ]
    elif not history_panel.empty:
        date_idx = pd.DatetimeIndex(history_panel.index.get_level_values("date"))
        asof_ts = _align_timestamp_to_index(date_str, date_idx)
        present_at_asof = set(
            history_panel.index.get_level_values("stock_code")[date_idx == asof_ts]
        )
        active_stocks = [stock for stock in ordered_stocks if stock in present_at_asof]
    else:
        active_stocks = []

    if not active_stocks:
        return _finalize(history_panel)

    req_window = int(ts_window)
    if req_window <= 0:
        deficit_stocks = []
    elif history_panel.empty:
        deficit_stocks = list(active_stocks)
    else:
        date_idx = pd.DatetimeIndex(history_panel.index.get_level_values("date"))
        asof_ts = _align_timestamp_to_index(date_str, date_idx)
        prior_panel = history_panel.loc[date_idx < asof_ts]
        if prior_panel.empty:
            deficit_stocks = list(active_stocks)
        else:
            prior_stocks = prior_panel.index.get_level_values("stock_code")
            remaining = list(active_stocks)
            for factor in factors_sorted:
                if not remaining:
                    break
                if factor not in prior_panel.columns:
                    remaining = []
                    break
                vals = np.asarray(
                    pd.to_numeric(prior_panel[factor], errors="coerce"),
                    dtype=float,
                )
                finite_counts = pd.Index(prior_stocks[np.isfinite(vals)]).value_counts()
                remaining = [
                    stock
                    for stock in remaining
                    if int(finite_counts.get(stock, 0)) >= req_window
                ]
            remaining_set = set(remaining)
            deficit_stocks = [
                stock for stock in active_stocks if stock not in remaining_set
            ]

    if not deficit_stocks:
        return _finalize(history_panel)

    backfill_panels: Optional[Mapping[str, pd.DataFrame]] = None
    if staleness_limit is not None:
        staleness_start = _resolve_ts_staleness_start(runner, date_str, staleness_limit)
        if pd.Timestamp(staleness_start) >= pd.Timestamp(lookback_start):
            return _finalize(history_panel)
        effective_start = staleness_start
        backfill_panels = runner._factor_loader.load_factor_panel(staleness_start, date_str, deficit_stocks, factors_sorted)
    else:
        effective_start = runner._resolve_ts_earliest_start(date_str)
        try:
            backfill_panels = runner._factor_loader.load_factor_panel(
                None, date_str, deficit_stocks, factors_sorted
            )
        except (TypeError, ValueError):
            earliest_start = effective_start
            if earliest_start is not None and earliest_start < lookback_start:
                backfill_panels = runner._factor_loader.load_factor_panel(
                    earliest_start, date_str, deficit_stocks, factors_sorted
                )

    if not backfill_panels:
        return _finalize(history_panel)

    loaded_panels.append(backfill_panels)
    backfill_frame = runner._panels_to_ts_history_frame(
        backfill_panels, deficit_stocks, factors_sorted, date_str
    )
    if backfill_frame.empty:
        return _finalize(history_panel)

    if history_panel.empty:
        return _finalize(backfill_frame)

    keep_mask = ~history_panel.index.get_level_values("stock_code").isin(
        deficit_stocks
    )
    merged = pd.concat([history_panel.loc[keep_mask], backfill_frame], axis=0)
    return _finalize(merged.dropna(how="all").sort_index())


def get_synthesis_score(
    runner: Any, date_str: str, stock_list: List[str]
) -> Tuple[pd.Series, Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Return cached or freshly computed composite factor scores for ``date_str``."""
    if runner._synthesis_score_cache is None or runner.score_source == "input_factor":
        return runner._compute_synthesis_score(
            date_str, stock_list, return_raw_factors=True
        )

    key = (runner.bundle_path, date_str, tuple(stock_list))
    cached = runner._synthesis_score_cache.get(key)
    if cached is None:
        cached = runner._compute_synthesis_score(
            date_str, stock_list, return_raw_factors=True
        )
        runner._synthesis_score_cache[key] = tuple(
            value.copy() if value is not None else None for value in cached
        )
    return tuple(value.copy() if value is not None else None for value in cached)


def compute_synthesis_score(
    runner: Any,
    date_str: str,
    stock_list: List[str],
    return_raw_factors: bool = False,
) -> Tuple[pd.Series, Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Compute composite factor score by loading raw factors and applying preprocessing."""
    if runner.score_source == "input_factor":
        source = getattr(runner, "_input_factor_df", None)
        if source is None:
            return pd.Series(dtype=float), None, None
        try:
            row = source.loc[pd.Timestamp(date_str)]
        except KeyError:
            return pd.Series(dtype=float), None, None
        if isinstance(row, pd.DataFrame):
            row = row.iloc[-1]
        scores = pd.to_numeric(row.reindex(stock_list), errors="coerce").dropna()
        scores = scores * runner.score_direction
        return scores, None, None

    if runner._is_lightgbm_bundle():
        return runner._compute_lgb_prediction(
            date_str, stock_list, return_raw_factors
        )

    model_info = runner._get_model_for_date(date_str)

    if not model_info:
        runner.logger.debug(
            f"[DEBUG _compute_synthesis_score] No model available for {date_str}"
        )
        return pd.Series(dtype=float), None, None

    weights = model_info.get("weights", {})
    preprocess = model_info.get("standardization_method", {})
    blend_ratio = float(model_info.get("blend_with_original_ratio", 0.0))
    blend_weights = model_info.get("blend_weights", {})
    is_blend_only = model_info.get("blend_only", False)
    parent_scores = runner._parent_baseline_scores_for_model(
        model_info, date_str, stock_list
    )

    if (not weights or is_blend_only) and parent_scores is not None:
        if blend_ratio <= 0:
            raise ValueError(
                "parent-only bundle model requires a positive blend ratio"
            )
        return parent_scores, None, None

    if not runner.factor_values_store and not runner.factor_db_conn and not runner.factor_db_path:
        runner.logger.debug(
            "[DEBUG _compute_synthesis_score] No factor_db_conn/path/store, returning empty"
        )
        return pd.Series(dtype=float), None, None

    if runner._factor_loader is None:
        runner._factor_loader = runner._slot_provider.create_factor_loader(
            factor_db_path=runner.factor_db_path,
            factor_db_conn=runner.factor_db_conn,
            shared_cache=runner._factor_load_cache,
            price_db_path=runner.price_db_path,
            price_db_conn=runner.price_db_conn,
        )
        dates = getattr(runner, "_factor_replay_dates", [])
        if dates and runner._factor_loader is not None:
            try:
                factors = set()
                for model in runner._bundle_models or []:
                    factors.update(model.get("weights", {}))
                    if float(model.get("blend_with_original_ratio", 0.0)) > 0 and not model.get("parent_baseline"):
                        factors.update(model.get("blend_weights", {}))
                runner._factor_loader.prefetch(dates, list(runner._input_factor_df.columns), sorted(factors))
            except Exception as exc:
                runner.logger.warning("[FactorLoader] Batch read failed; using per-date queries: %s", exc)

    needed = set(weights) | (set(blend_weights) if blend_ratio > 0 and parent_scores is None else set())
    raw = runner._factor_loader.load_factors(date_str, stock_list, sorted(needed)).reindex(stock_list)
    history_panel: Optional[pd.DataFrame] = None
    active_factors = (set() if is_blend_only else set(weights)) | (
        set(blend_weights) if blend_ratio > 0 and parent_scores is None else set()
    )
    ts_needed = (
        {
            name
            for name in active_factors
            if resolve_preprocess_method(preprocess, name, default="zscore")
            in TIME_SERIES_METHODS
        }
        if model_info.get("standardize", True)
        else set()
    )
    ts_window = runner._required_ts_window(model_info, ts_needed)
    ts_trading_dates: Any = None
    if ts_window is not None:
        ts_max_staleness = resolve_ts_max_staleness(preprocess)
        history_panel = runner._load_ts_history_panel(
            date_str,
            stock_list,
            ts_needed,
            ts_window,
            current_raw=raw,
            max_staleness=ts_max_staleness,
        )
        if history_panel is not None:
            ts_trading_dates = history_panel.attrs.get("_ts_trading_dates")
    score, processed = linear_signal(
        raw,
        model_info,
        parent_scores,
        history=history_panel,
        asof=date_str,
        trading_dates=ts_trading_dates,
    )
    return (score, processed, raw) if return_raw_factors else (score, None, None)


def log_rebalance_debug(
    runner: Any,
    date_str: str,
    prev_date_str: str,
    ranked: pd.Series,
    raw_factors_df: Optional[pd.DataFrame],
    score_series: pd.Series,
) -> None:
    """Write alignment diagnostic logs for rebalance dates when ``verbose_alignment`` is enabled."""
    if not runner.verbose_alignment:
        return

    try:
        runner.logger.info(
            f"FACTOR_ALIGNMENT|{date_str}|T-1={prev_date_str}|n_stocks={len(ranked)}"
        )
        runner.logger.info(f"FACTOR_ALIGNMENT|{date_str}|TOP10_COMPOSITE_SCORES")

        top10 = ranked.head(10)
        for i, (stock, score_val) in enumerate(top10.items()):
            runner.logger.info(f"  [{i + 1}] {stock}: CompositeScore={score_val:.6f}")

        runner.logger.info(f"FACTOR_ALIGNMENT|{date_str}|END")

        if raw_factors_df is not None and not raw_factors_df.empty:
            factor_cols = list(raw_factors_df.columns)
            n_factors = len(factor_cols)

            runner.logger.info(
                f"FACTOR_DETAIL|{date_str}|START|n_factors={n_factors}"
            )
            runner.logger.info(
                f"FACTOR_DETAIL|{date_str}|FACTORS|{','.join(factor_cols[:10])}"
            )

            weights = {}
            model_info = runner._get_model_for_date(prev_date_str)
            if model_info:
                weights = model_info.get("weights", {})
                if not weights:
                    weights = model_info.get("blend_weights", {})

            for i, stock in enumerate(top10.index[:5]):
                if stock not in raw_factors_df.index:
                    continue

                runner.logger.info(
                    f"FACTOR_DETAIL|{date_str}|STOCK|{stock}|rank={i + 1}"
                )

                stock_factors = raw_factors_df.loc[stock]
                total_contrib = 0.0

                for factor_name in factor_cols[:8]:
                    raw_val = stock_factors.get(factor_name, float("nan"))
                    weight = weights.get(factor_name, 0.0)
                    contrib = raw_val * weight if pd.notna(raw_val) else 0.0
                    total_contrib += contrib

                    runner.logger.info(
                        f"    FACTOR|{factor_name}|raw={raw_val:.6f}|weight={weight:.4f}|contrib={contrib:.6f}"
                    )

                final_score = score_series.get(stock, float("nan"))
                runner.logger.info(
                    f"    TOTAL|weighted_sum={total_contrib:.6f}|final_score={final_score:.6f}"
                )

            runner.logger.info(f"FACTOR_DETAIL|{date_str}|END")

            if model_info:
                blend_ratio = model_info.get("blend_with_original_ratio", 0.0)
                blend_weights = model_info.get("blend_weights", {})

                if blend_ratio > 0 and blend_weights:
                    runner.logger.info(
                        f"BLEND_DEBUG|{date_str}|ratio={blend_ratio}|weights={blend_weights}"
                    )

                    for i, stock in enumerate(top10.index[:3]):
                        if stock not in raw_factors_df.index:
                            continue

                        stock_factors = raw_factors_df.loc[stock]
                        blend_score = 0.0

                        for fname, w in blend_weights.items():
                            if fname in stock_factors.index:
                                raw_val = stock_factors[fname]
                                blend_score += raw_val * w

                        model_score = (
                            score_series.get(stock, 0.0) - blend_score * blend_ratio
                        )
                        final_score = score_series.get(stock, float("nan"))

                        runner.logger.info(
                            f"BLEND_DEBUG|{date_str}|{stock}|"
                            f"model={model_score:.6f}|blend_factor={blend_score:.6f}|"
                            f"ratio={blend_ratio}|final={final_score:.6f}"
                        )

        with open_diagnostic(
            "local_factor_values.txt",
            "a",
            directory=runner.diagnostics_output_dir,
            enabled=runner.verbose_alignment or bool(runner.diagnostics_output_dir),
        ) as f:
            f.write(f"\n{'=' * 60}\n")
            f.write(f"REBALANCE_DATE: {date_str} (T-1: {prev_date_str})\n")
            f.write(f"POOL_SIZE: {len(ranked)}\n")
            f.write(f"FACTOR_ALIGNMENT|{date_str}|TOP10_COMPOSITE_SCORES\n")

            for i, (stock, score_val) in enumerate(top10.items()):
                if raw_factors_df is not None and stock in raw_factors_df.index:
                    factor_vals = raw_factors_df.loc[stock]
                    factor_str = "|".join(
                        [
                            f"{c}={factor_vals.get(c, float('nan')):.4f}"
                            for c in list(raw_factors_df.columns)[:5]
                        ]
                    )
                    f.write(
                        f"  [{i + 1}] {stock}: Score={score_val:.6f}|{factor_str}\n"
                    )
                else:
                    f.write(f"  [{i + 1}] {stock}: Score={score_val:.6f}\n")

            f.write(f"FACTOR_ALIGNMENT|{date_str}|END\n")

    except Exception as e:
        runner.logger.debug(f"[REBALANCE DEBUG] 日志记录失败: {e}")


def compute_target_weights(
    runner: Any,
    factor_df: pd.DataFrame,
    price_df: pd.DataFrame,
    dynamic_pools: Dict[str, List[str]],
    rebalance_dates: List[datetime],
    open_df: Optional[pd.DataFrame] = None,
    factor_ratio_df: Optional[pd.DataFrame] = None,
    exposure_by_date: Optional[Dict[Any, float]] = None,
) -> pd.DataFrame:
    """Compute target VALUE matrix (dates x stocks) for ``size_type='targetvalue'``."""
    del factor_ratio_df
    policy = SharedPortfolioPolicy(runner)
    ctx = policy.prepare(
        factor_df=factor_df,
        price_df=price_df,
        dynamic_pools=dynamic_pools,
        rebalance_dates=rebalance_dates,
        open_df=open_df,
    )

    weights = pd.DataFrame(
        np.nan,
        index=ctx.all_dates,
        columns=ctx.all_stocks,
        dtype=np.float64,
    )
    order_fees = pd.DataFrame(
        float(runner.buy_cost_rate),
        index=ctx.all_dates,
        columns=ctx.all_stocks,
        dtype=np.float64,
    )

    sim_cash = float(runner.init_cash)
    sim_positions: Dict[str, float] = {}
    decision_portfolio_values: dict[pd.Timestamp, float] = {}
    pending_sells: set[str] = set()
    pending_sell_since: Dict[str, pd.Timestamp] = {}
    blocked_exit_notional = 0.0
    completed_exit_delays: List[int] = []
    blocked_exit_events = 0
    strict_position_buys_skipped = 0
    buy_cost_multiplier = ctx.buy_cost_multiplier
    sell_proceeds_multiplier = ctx.sell_proceeds_multiplier
    exec_price_df = ctx.exec_price_df

    def _valid_positive_price(value: Any) -> Optional[float]:
        if pd.isna(value):
            return None
        px = float(value)
        return px if np.isfinite(px) and px > 0 else None

    def mark_price(current_date: Any, stock: str) -> Optional[float]:
        """Return an observable mark without inventing an executable price."""
        for frame in (exec_price_df, price_df):
            if stock in frame.columns and current_date in frame.index:
                px = _valid_positive_price(frame.loc[current_date, stock])
                if px is not None:
                    return px
        if stock in price_df.columns:
            history = pd.to_numeric(price_df.loc[:current_date, stock], errors="coerce")
            history = history[np.isfinite(history) & (history > 0)]
            if not history.empty:
                return float(history.iloc[-1])
        return None

    def execution_price(current_date: Any, stock: str) -> Optional[float]:
        """Return only the price VectorBT can actually execute at."""
        if (
            stock not in exec_price_df.columns
            or current_date not in exec_price_df.index
        ):
            return None
        return _valid_positive_price(exec_price_df.loc[current_date, stock])

    def block_exit(current_date: Any, stock: str) -> None:
        nonlocal blocked_exit_events, blocked_exit_notional
        if stock not in pending_sells:
            blocked_exit_events += 1
            pending_sell_since[stock] = pd.Timestamp(current_date).normalize()
            px = mark_price(current_date, stock)
            if px is not None and stock in sim_positions:
                blocked_exit_notional += abs(sim_positions[stock]) * px
        pending_sells.add(stock)

    def finish_exit(current_date: Any, stock: str) -> None:
        started = pending_sell_since.pop(stock, None)
        if started is not None:
            completed_exit_delays.append(
                max(0, int((pd.Timestamp(current_date).normalize() - started).days))
            )
        pending_sells.discard(stock)

    def cancel_exit(stock: str) -> None:
        pending_sells.discard(stock)
        pending_sell_since.pop(stock, None)

    def _closable_for_positions(date_str: str, targets: Iterable[str]) -> set[str]:
        longs = sorted(s for s in targets if sim_positions.get(s, 0.0) > 0)
        shorts = sorted(s for s in targets if sim_positions.get(s, 0.0) < 0)
        closable: set[str] = set()
        if longs:
            closable.update(
                runner._filter_tradeable_stocks(
                    date_str, longs, side="sell", require_non_st=False
                )
            )
        if shorts:
            closable.update(
                runner._filter_tradeable_stocks(
                    date_str, shorts, side="buy", require_non_st=False
                )
            )
        return closable

    def _close_positions(
        current_date: Any,
        date_str: str,
        targets: Iterable[str],
        *,
        retry_only: bool = False,
    ) -> None:
        nonlocal sim_cash
        target_list = sorted(set(targets))
        if not target_list:
            return
        closable = _closable_for_positions(date_str, target_list)
        for stock in target_list:
            if stock not in sim_positions:
                continue
            px = execution_price(current_date, stock)
            if stock not in closable or px is None:
                if not retry_only:
                    weights.loc[current_date, stock] = np.nan
                    block_exit(current_date, stock)
                continue
            shares = sim_positions.pop(stock)
            weights.loc[current_date, stock] = 0.0
            if shares > 0:
                sim_cash += shares * px * sell_proceeds_multiplier
                order_fees.loc[current_date, stock] = float(runner.sell_cost_rate)
            else:
                sim_cash += shares * px * buy_cost_multiplier
                order_fees.loc[current_date, stock] = float(runner.buy_cost_rate)
            finish_exit(current_date, stock)

    class _EquityAccountView:
        def __init__(self, current_date: Any) -> None:
            self._date = current_date

        def held_instruments(self) -> Set[str]:
            return set(sim_positions.keys())

        def held_notional(self, instrument: str) -> float:
            shares = sim_positions.get(instrument, 0.0)
            if shares == 0.0:
                return 0.0
            if self.allow_short_only_exec():
                px = execution_price(self._date, instrument)
            else:
                px = mark_price(self._date, instrument)
            return float(shares * px) if px is not None else 0.0

        def held_budget_value(self, instrument: str) -> float:
            return self.held_notional(instrument)

        def target_margin_rate(self, instrument: str) -> float:
            del instrument
            return 1.0

        def allow_short_only_exec(self) -> bool:
            return bool(runner.allow_short and not runner.overlay_active)

        def nav(self) -> float:
            val = sim_cash
            for s, shares in sorted(sim_positions.items(), key=lambda x: x[0]):
                px = mark_price(self._date, s)
                if px is not None:
                    val += shares * px
            return val

        def prev_weight_map(self) -> Dict[str, float]:
            nav_val = self.nav()
            out: Dict[str, float] = {}
            if nav_val > 0:
                for s, shares in sorted(sim_positions.items(), key=lambda x: x[0]):
                    px = mark_price(self._date, s)
                    if px is not None:
                        out[s] = shares * px / nav_val
            return out

        def execution_price(self, instrument: str) -> Optional[float]:
            return execution_price(self._date, instrument)

        def mark_price(self, instrument: str) -> Optional[float]:
            return mark_price(self._date, instrument)

        def filter_tradeable(
            self,
            date_str: str,
            instruments: List[str],
            *,
            side: str,
            require_non_st: bool,
        ) -> List[str]:
            return runner._filter_tradeable_stocks(
                date_str, list(instruments), side=side, require_non_st=require_non_st
            )

        def deployed_capital_for_liquidity(self, exposure: float) -> float:
            return self.nav() * float(exposure)

        def base_capital(self, exposure: float) -> float:
            return self.nav() * float(exposure) / buy_cost_multiplier

        def branch3_buy_target_value(
            self,
            *,
            executed_sells: Set[str],
            remaining_held: Set[str],
            effective_top_k: int,
            buy_count: int,
            exposure: float,
        ) -> float:
            del remaining_held, exposure
            if not sim_positions:
                return (
                    sim_cash / effective_top_k / buy_cost_multiplier
                    if effective_top_k > 0
                    else 0.0
                )
            if buy_count <= 0:
                return 0.0
            projected_cash = sim_cash
            for stock in sorted(executed_sells):
                shares = sim_positions.get(stock, 0.0)
                px = execution_price(self._date, stock)
                if shares > 0 and px is not None:
                    projected_cash += shares * px * sell_proceeds_multiplier
            return projected_cash / buy_count / buy_cost_multiplier

    for date in ctx.all_dates:
        date_normalized = ctx.norm_bar_fn(date)
        date_key = ctx.bar_key_fn(date)

        if ctx.capture_decisions and (
            date_normalized in ctx.rebalance_set
            or date_normalized in ctx.skip_liquidation_bars
            or pending_sells
            or not sim_positions
        ):
            decision_nav = sim_cash
            for stock, shares in sorted(sim_positions.items()):
                price = execution_price(date, stock)
                if price is None:
                    decision_nav = np.nan
                    break
                decision_nav += shares * price
            decision_portfolio_values[date] = decision_nav

        if pending_sells and date_normalized not in ctx.rebalance_set:
            _close_positions(date, date_key, pending_sells, retry_only=True)

        decision = policy.evaluate_bar(
            ctx=ctx,
            date=date,
            account=_EquityAccountView(date),
            exposure_by_date=exposure_by_date,
        )
        strict_position_buys_skipped += int(decision.strict_buys_skipped)

        if decision.kind == "noop":
            continue

        if decision.kind == "skip_liquidate":
            held = set(sim_positions)
            weights.loc[date, :] = 0.0
            _close_positions(date, date_key, held)
            continue

        if decision.kind == "liquidate_targetless":
            _close_positions(date, date_key, sim_positions.keys())
            continue

        if decision.kind == "no_signal":
            weights.loc[date, :] = 0.0
            continue

        if decision.kind == "branch_long_short":
            for stock in decision.cancelled_exits:
                cancel_exit(stock)
            for stock in decision.blocked_exits:
                weights.loc[date, stock] = np.nan
                block_exit(date, stock)
            for stock in decision.hold_instruments:
                weights.loc[date, stock] = np.nan
            for stock, tgt_val in decision.target_values.items():
                px = execution_price(date, stock)
                if px is None:
                    continue
                old_shares = sim_positions.get(stock, 0.0)
                cur_val = old_shares * px
                delta = tgt_val - cur_val
                if abs(delta) > 1e-12:
                    fee_r = ctx.buy_fee_rate if delta > 0.0 else ctx.sell_fee_rate
                    sim_cash -= delta + abs(delta) * fee_r
                weights.loc[date, stock] = tgt_val
                if stock in decision.order_fees:
                    order_fees.loc[date, stock] = decision.order_fees[stock]
                if abs(tgt_val) > 1e-12:
                    sim_positions[stock] = tgt_val / px
                else:
                    sim_positions.pop(stock, None)
                    finish_exit(date, stock)
            continue

        if decision.kind == "branch_overlay":
            pending_sells.difference_update(decision.cancelled_exits)
            for stock in decision.cancelled_exits:
                cancel_exit(stock)
            for stock in decision.blocked_exits:
                block_exit(date, stock)
            for stock in decision.hold_instruments:
                weights.loc[date, stock] = np.nan
            nav_before = sim_cash
            for s, shares in sorted(sim_positions.items()):
                px_m = mark_price(date, s)
                if px_m is not None:
                    nav_before += shares * px_m
            for stock, target in decision.target_values.items():
                px = execution_price(date, stock)
                if px is None:
                    continue
                current = sim_positions.get(stock, 0.0) * px
                if target < current - 1e-12:
                    sim_cash += (current - target) * sell_proceeds_multiplier
                elif target > current + 1e-12:
                    sim_cash -= (target - current) * buy_cost_multiplier
                weights.loc[date, stock] = target
                if stock in decision.order_fees:
                    order_fees.loc[date, stock] = decision.order_fees[stock]
                if abs(target) > 1e-12:
                    sim_positions[stock] = target / px
                else:
                    sim_positions.pop(stock, None)
                    finish_exit(date, stock)
            sim_cash = max(0.0, sim_cash)
            if runner._alignment_writer is not None and decision.snapshot_payload is not None:
                snap = decision.snapshot_payload
                runner._alignment_writer.add_rebalance_snapshot(
                    rebalance_date=snap["rebalance_date"],
                    factor_date=snap["factor_date"],
                    stock_pool=snap["stock_pool"],
                    raw_factors=snap["raw_factors"],
                    processed_factors=snap["processed_factors"],
                    composite_scores=snap["composite_scores"],
                    target_holdings=snap["target_holdings"],
                    target_values=snap["target_values"],
                    pool_size=snap["pool_size"],
                    nav=nav_before / runner.init_cash,
                )
            continue

        # branch_topk
        pending_sells.difference_update(decision.cancelled_exits)
        for stock in decision.cancelled_exits:
            cancel_exit(stock)
        for stock in decision.blocked_exits:
            block_exit(date, stock)
        for stock in sorted(decision.sell_instruments):
            if stock in sim_positions and sim_positions[stock] > 0:
                sell_price = execution_price(date, stock)
                if sell_price is None:
                    block_exit(date, stock)
                    weights.loc[date, stock] = np.nan
                    continue
                net_sell_value = sim_positions.pop(stock) * sell_price * sell_proceeds_multiplier
                sim_cash += net_sell_value
                weights.loc[date, stock] = 0.0
                order_fees.loc[date, stock] = float(runner.sell_cost_rate)
                finish_exit(date, stock)
        for stock in decision.hold_instruments:
            weights.loc[date, stock] = np.nan
        for stock, target_val in decision.target_values.items():
            if stock in decision.sell_instruments:
                continue
            weights.loc[date, stock] = target_val
            order_fees.loc[date, stock] = float(runner.buy_cost_rate)
            buy_price = execution_price(date, stock)
            if buy_price is not None:
                sim_positions[stock] = target_val / buy_price
                sim_cash -= target_val * buy_cost_multiplier

        if runner._alignment_writer is not None and decision.snapshot_payload is not None:
            snap = decision.snapshot_payload
            snap_target_values: Dict[str, float] = {}
            buy_set = set(snap["buy_stocks"])
            for s in snap["target_holdings"]:
                if s in buy_set:
                    snap_target_values[s] = snap["value_per_new_stock"]
                elif s in sim_positions:
                    price = execution_price(date, s)
                    if price is not None:
                        snap_target_values[s] = sim_positions[s] * price
            current_nav = sim_cash
            for s, shares in sorted(sim_positions.items(), key=lambda x: x[0]):
                price = execution_price(date, s)
                if price is not None:
                    current_nav += shares * price
            runner._alignment_writer.add_rebalance_snapshot(
                rebalance_date=snap["rebalance_date"],
                factor_date=snap["factor_date"],
                stock_pool=snap["stock_pool"],
                raw_factors=snap["raw_factors"],
                processed_factors=snap["processed_factors"],
                composite_scores=snap["composite_scores"],
                target_holdings=snap["target_holdings"],
                target_values=snap_target_values,
                actions=snap["actions"],
                pool_size=snap["pool_size"],
                nav=current_nav / runner.init_cash,
            )

    has_values = weights.notna().any(axis=1)
    if has_values.any():
        first_valid_idx = has_values.idxmax()
        before_first = weights.index < first_valid_idx
        weights.loc[before_first] = 0.0

    runner._last_order_fees = order_fees
    runner._execution_diagnostics = {
        "strict_max_actual_holdings": runner.strict_max_actual_holdings,
        "strict_position_buys_skipped": strict_position_buys_skipped,
        "blocked_exit_events": blocked_exit_events,
        "blocked_exit_notional": blocked_exit_notional,
        "completed_blocked_exits": len(completed_exit_delays),
        "open_blocked_exits_at_end": len(pending_sells),
        "average_calendar_days_to_exit": (
            float(np.mean(completed_exit_delays)) if completed_exit_delays else None
        ),
        "max_calendar_days_to_exit": (
            int(max(completed_exit_delays)) if completed_exit_delays else None
        ),
    }
    if ctx.capture_decisions:
        weights.attrs["decision_portfolio_values"] = decision_portfolio_values
    return weights
