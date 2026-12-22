"""Vectorized cross-sectional scoring, LightGBM Booster caching, and rolling-window batch prediction."""

from __future__ import annotations

from bisect import bisect_right
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import pandas.core.nanops as _pd_nanops
from scipy.stats import norm as _scipy_norm, rankdata as _scipy_rankdata

from factor_synthesis.core.calendar_skip import date_in_skip
from factor_synthesis.factor_reader import PreloadedFactorPanelCache, _CachedPanelEntry, _normalize_bound_ts
from utils.strategy_kernel import TIME_SERIES_METHODS, model_for_date, preprocess_cross_section_series, preprocess_signal_series, resolve_preprocess_method

CS_PREPROCESS_METHODS = frozenset({"zscore", "winsorize_zscore", "raw_zscore", "residual_zscore", "rank_zscore", "rank", "binning", "gauss_rank"})
_NOOP_METHODS = frozenset({None, "", "none"})
_RUNNER_OVERRIDE_HOOKS = frozenset({
    "_get_synthesis_score", "_compute_synthesis_score", "_compute_lgb_prediction",
    "_get_model_for_date", "_load_lgb_booster_for_date",
    "_parent_baseline_scores_for_model", "_preprocess_lgb_series",
})


def get_cached_lgb_booster(
    runner: Any, model_info: Mapping[str, Any], lgb_module: Any, *, date_str: str = ""
) -> Optional[Any]:
    """Load and cache ``lgb.Booster`` by ``model_file`` and serialized model content."""
    model_file = model_info.get("model_file")
    if not model_file:
        runner.logger.warning(f"[LGB_LOAD] No model_file in model_info for {date_str}")
        return None
    model_content = runner._load_bundle().get("models", {}).get(model_file)
    if not model_content:
        runner.logger.warning(f"[LGB_LOAD] Model file {model_file} not found in bundle")
        return None
    cache = getattr(runner, "_lgb_booster_cache", None)
    if cache is None:
        cache = {}
        runner._lgb_booster_cache = cache
    cached = cache.get(model_file)
    if cached is not None and (cached[0] is model_content or cached[0] == model_content):
        return cached[1]
    try:
        booster = lgb_module.Booster(model_str=model_content)
    except Exception as exc:
        runner.logger.error(f"[LGB_LOAD] Failed to load booster: {exc}")
        return None
    cache[model_file] = (model_content, booster)
    if runner.verbose_alignment:
        runner.logger.info(f"[LGB_LOAD] Loaded booster for {date_str} from {model_file}")
    return booster


def _zscore_2d(values: np.ndarray) -> np.ndarray:
    """Standardize columns using sample std (ddof=1), preserving NaNs and zeroing degenerate columns."""
    nan_mask = np.isnan(values)
    n_valid = values.shape[0] - nan_mask.sum(axis=0)
    res = np.where(nan_mask, np.nan, 0.0)
    for j in np.flatnonzero(n_valid >= 2):
        # Reduce 1D C-contiguous slices so nanops pairwise summation matches pd.Series.mean/std bit-for-bit.
        col = np.ascontiguousarray(values[:, j], dtype=np.float64)
        mean = _pd_nanops.nanmean(col)
        std = np.sqrt(_pd_nanops.nanvar(col, ddof=1))
        if not np.isnan(std) and std > 0.0:
            res[:, j] = (col - mean) / std
    return res


def _rank_pct_2d(sub: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute column-wise percentile ranks (average ties, NaNs preserved) and valid counts."""
    n_valid = sub.shape[0] - np.isnan(sub).sum(axis=0)
    pct = np.full_like(sub, np.nan, dtype=np.float64)
    nonempty = n_valid > 0
    if nonempty.any():
        pct[:, nonempty] = _scipy_rankdata(sub[:, nonempty], method="average", axis=0, nan_policy="omit") / n_valid[nonempty]
    return pct, n_valid


def _standardize_composite_array(scores: np.ndarray) -> np.ndarray:
    """Array equivalent of ``utils.strategy_kernel.standardize_composite_scores``."""
    valid_mask = ~np.isnan(scores)
    if int(valid_mask.sum()) <= 1:
        return scores
    v = scores[valid_mask]
    out = scores.copy()
    mean = float(_pd_nanops.nanmean(v))
    std = float(np.sqrt(_pd_nanops.nanvar(v, ddof=1)))
    out[valid_mask] = (v - mean) / (std + 1e-8)
    return out


def _fallback_cs_cols(
    sub: np.ndarray, cols: List[int], mask: np.ndarray, method: str, cfg: Mapping[str, Any], out: np.ndarray
) -> None:
    for idx_sub in np.flatnonzero(mask):
        out[:, cols[idx_sub]] = preprocess_cross_section_series(pd.Series(sub[:, idx_sub]), method, cfg).to_numpy(dtype=np.float64, copy=False)


def _apply_zscore_or_winsorize(sub: np.ndarray, cols: List[int], pct: Optional[float], cfg: Mapping[str, Any], out: np.ndarray) -> None:
    method = "raw_zscore" if pct is None else "winsorize_zscore"
    has_inf = np.isinf(sub).any(axis=0)
    if has_inf.any():
        _fallback_cs_cols(sub, cols, has_inf, method, cfg, out)
    fin_idx = np.flatnonzero(~has_inf)
    if not len(fin_idx):
        return
    sub_fin = sub[:, fin_idx]
    if pct is None:
        z = _zscore_2d(sub_fin)
        for k, idx_sub in enumerate(fin_idx):
            out[:, cols[idx_sub]] = z[:, k]
        return
    n_valid = sub_fin.shape[0] - np.isnan(sub_fin).sum(axis=0)
    for k in np.flatnonzero(n_valid <= 1):
        out[:, cols[fin_idx[k]]] = np.nan if n_valid[k] == 0 else np.where(np.isnan(sub_fin[:, k]), np.nan, 0.0)
    multi = n_valid >= 2
    if multi.any():
        m_sub = sub_fin[:, multi]
        q = np.nanquantile(m_sub, [pct, 1.0 - pct], axis=0)
        z = _zscore_2d(np.clip(m_sub, q[0], q[1]))
        for pos, k in enumerate(np.flatnonzero(multi)):
            out[:, cols[fin_idx[k]]] = z[:, pos]


def _apply_binning_group(sub: np.ndarray, cols: List[int], n_bins: Any, cfg: Mapping[str, Any], out: np.ndarray) -> None:
    valid_nb = isinstance(n_bins, int) and not isinstance(n_bins, bool) and n_bins >= 2
    quantiles = np.linspace(0.0, 1.0, int(n_bins) + 1) if valid_nb else None
    for idx_sub, col_out in enumerate(cols):
        col = sub[:, idx_sub]
        valid = ~np.isnan(col)
        n = int(valid.sum())
        if n == 0:
            out[:, col_out] = np.nan
            continue
        v = col[valid]
        if not valid_nb or np.isinf(v).any():
            out[:, col_out] = preprocess_cross_section_series(pd.Series(col), "binning", cfg).to_numpy(dtype=np.float64, copy=False)
            continue
        bins = np.unique(np.quantile(v, quantiles)) if n >= n_bins else ()
        if n < n_bins or len(bins) <= 1:
            out[valid, col_out] = _scipy_rankdata(v, method="average") / n
        else:
            ids = np.searchsorted(bins, v, side="left")
            ids[v == bins[0]] = 1
            binned = np.where((ids == len(bins)) | (ids == 0), np.nan, (ids - 1).astype(np.float64))
            max_b = np.nanmax(binned) if not np.all(np.isnan(binned)) else np.nan
            out[valid, col_out] = (binned / max_b) if max_b > 0.0 else (_scipy_rankdata(v, method="average") / n)
        out[~valid, col_out] = np.nan


def preprocess_cs_matrix(
    raw_mat: np.ndarray, factor_names: Sequence[str], preprocess_cfg: Mapping[str, Any], *, default_method: str
) -> np.ndarray:
    """Vectorized batch equivalent of ``preprocess_cross_section_series`` over an ``(N, F)`` matrix."""
    n_rows, n_cols = raw_mat.shape
    if n_rows == 0 or n_cols == 0:
        return raw_mat.astype(np.float64, copy=True)
    groups: Dict[Tuple[str, Any], List[int]] = {}
    for j, fname in enumerate(factor_names):
        mode = resolve_preprocess_method(preprocess_cfg, fname, default=default_method)
        if mode in _NOOP_METHODS:
            groups.setdefault(("none", None), []).append(j)
        elif mode in ("zscore", "winsorize_zscore"):
            pct = float(preprocess_cfg.get("_winsorize_percentile", 0.025))
            if not 0.0 <= pct < 0.5:
                raise ValueError("invalid_winsorize_percentile")
            groups.setdefault(("winsorize_zscore", pct), []).append(j)
        elif mode in ("raw_zscore", "residual_zscore", "rank", "rank_zscore", "gauss_rank"):
            groups.setdefault((mode, None), []).append(j)
        elif mode == "binning":
            groups.setdefault(("binning", preprocess_cfg.get("_binning_n_bins", 5)), []).append(j)
        else:
            raise ValueError("unsupported_preprocessing: " + str(mode))

    out = np.empty((n_rows, n_cols), dtype=np.float64)
    for (kind, param), cols in groups.items():
        sub = raw_mat[:, cols]
        if kind == "none":
            out[:, cols] = sub
        elif kind in ("winsorize_zscore", "raw_zscore"):
            _apply_zscore_or_winsorize(sub, cols, param, preprocess_cfg, out)
        elif kind == "residual_zscore":
            _fallback_cs_cols(sub, cols, np.ones(len(cols), dtype=bool), kind, preprocess_cfg, out)
        elif kind == "rank":
            out[:, cols] = _rank_pct_2d(sub)[0]
        elif kind == "rank_zscore":
            out[:, cols] = _zscore_2d(_rank_pct_2d(sub)[0])
        elif kind == "gauss_rank":
            pct_r, n_valid = _rank_pct_2d(sub)
            res = np.full_like(sub, np.nan, dtype=np.float64)
            lt2, ge2 = n_valid < 2, n_valid >= 2
            if lt2.any():
                res[:, lt2] = sub[:, lt2] * 0.0
            if ge2.any():
                nv = n_valid[ge2]
                res[:, ge2] = _scipy_norm.ppf(pct_r[:, ge2] * nv / (nv + 1.0))
            out[:, cols] = res
        else:
            _apply_binning_group(sub, cols, param, preprocess_cfg, out)
    return out


def preprocess_signal_sample(sample, raw, preprocess_cfg, *, default_method, direct_cs_features=()):
    """Preprocess the full signal cross section before selecting execution rows."""
    modes = {name: resolve_preprocess_method(preprocess_cfg, name, default_method) for name in raw}
    # Preserve pandas qcut boundaries for both direct and training binning.
    exact = [
        name for name, mode in modes.items()
        if mode == "binning" or (
            name not in direct_cs_features and mode in ("zscore", "winsorize_zscore", "raw_zscore")
        )
    ]
    vector = [name for name in raw if name not in exact]
    values = preprocess_cs_matrix(
        sample[vector].to_numpy(dtype=np.float64, copy=False),
        vector, preprocess_cfg, default_method=default_method,
    )
    result = pd.DataFrame(values, index=sample.index, columns=vector)
    for name in exact:
        transform = (
            preprocess_cross_section_series if name in direct_cs_features else preprocess_signal_series
        )
        result[name] = transform(sample[name], modes[name], preprocess_cfg)
    return result.reindex(index=raw.index, columns=raw.columns)


def _slice_preloaded_matrix(row_idx: Optional[int], dst_idx: Optional[np.ndarray], src_idx: Optional[np.ndarray], n_stocks: int, src_arrays: Sequence[Optional[np.ndarray]]) -> np.ndarray:
    mat = np.full((n_stocks, len(src_arrays)), np.nan, dtype=np.float64)
    if row_idx is not None and dst_idx is not None and src_idx is not None:
        for j, arr in enumerate(src_arrays):
            if arr is not None:
                mat[dst_idx, j] = arr[row_idx, src_idx]
    return mat


def _col_map_for_stocks(entry: _CachedPanelEntry, stocks: Sequence[str]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    pairs = [(dst, src) for dst, s in enumerate(stocks) if (src := entry.stock_pos.get(s, -1)) >= 0]
    if not pairs:
        return None, None
    return np.fromiter((p[0] for p in pairs), dtype=np.intp, count=len(pairs)), np.fromiter((p[1] for p in pairs), dtype=np.intp, count=len(pairs))


def _is_finite_number(val: Any) -> bool:
    try:
        return not isinstance(val, bool) and bool(np.isfinite(float(val)))
    except (TypeError, ValueError):
        return False


def _is_model_batch_eligible(model_info: Mapping[str, Any], is_lgb: bool) -> bool:
    if model_info.get("parent_baseline"):
        return False
    cfg = model_info.get("standardization_method", {})
    preprocess_cfg = cfg if isinstance(cfg, Mapping) else {}
    raw_pct = preprocess_cfg.get("_winsorize_percentile", 0.025)
    if not _is_finite_number(raw_pct) or not 0.0 <= float(raw_pct) < 0.5:
        return False
    if is_lgb:
        features = model_info.get("feature_names") or []
        if not features or not model_info.get("model_file"):
            return False
        blend_ratio = float(model_info.get("blend_with_original_ratio", 0.0) or 0.0)
        blend_weights = model_info.get("blend_weights") or {}
        blend_std = True if model_info.get("standardize") is None else bool(model_info.get("standardize"))
        checks = [(f, "rank_zscore") for f in features] + ([(f, "zscore") for f in blend_weights] if (blend_ratio > 0 and blend_weights and blend_std) else [])
        return all((m := resolve_preprocess_method(preprocess_cfg, f, default=d)) not in TIME_SERIES_METHODS and (m in _NOOP_METHODS or m in CS_PREPROCESS_METHODS) for f, d in checks)
    weights = model_info.get("weights", {}) if not model_info.get("blend_only", False) else {}
    blend = model_info.get("blend_weights", {})
    raw_ratio, raw_intercept = model_info.get("blend_with_original_ratio", 0.0), model_info.get("intercept", 0.0)
    if not _is_finite_number(raw_ratio) or not 0.0 <= float(raw_ratio) <= 1.0 or not _is_finite_number(0.0 if raw_intercept is None else raw_intercept):
        return False
    ratio = float(raw_ratio)
    if any(not _is_finite_number(v) for v in weights.values()) or (ratio > 0 and any(not _is_finite_number(v) for v in blend.values())):
        return False
    needed = set(weights) | (set(blend) if ratio > 0 else set())
    return not model_info.get("standardize", True) or all((m := resolve_preprocess_method(preprocess_cfg, f, default="zscore")) not in TIME_SERIES_METHODS and (m in _NOOP_METHODS or m in CS_PREPROCESS_METHODS) for f in needed)


def _model_needed_factors(model_info: Mapping[str, Any], is_lgb: bool) -> Set[str]:
    if is_lgb:
        factors = set(model_info.get("feature_names") or ())
        if float(model_info.get("blend_with_original_ratio", 0.0) or 0.0) > 0:
            factors.update(model_info.get("blend_weights") or ())
        return factors
    weights = model_info.get("weights", {}) if not model_info.get("blend_only", False) else {}
    return set(weights) | (set(model_info.get("blend_weights", {})) if float(model_info.get("blend_with_original_ratio", 0.0)) > 0 else set())


def _date_ts_for_key(loader: Any, date_str: str) -> pd.Timestamp:
    is_session = loader._is_session_key(date_str)
    return _normalize_bound_ts(date_str if is_session else loader._parse_utc_key(date_str), is_utc=not is_session)


def _score_lgb_window_batch(
    runner: Any, cache: PreloadedFactorPanelCache, entry: _CachedPanelEntry, loader: Any,
    model_info: Mapping[str, Any],
    items: Sequence[Tuple[str, List[str], Any, Tuple[Optional[np.ndarray], Optional[np.ndarray]]]],
    lgb_module: Any,
) -> Dict[Tuple[str, Any], pd.Series]:
    booster = get_cached_lgb_booster(runner, model_info, lgb_module, date_str=items[0][0])
    if booster is None:
        return {}
    feature_names = list(model_info.get("feature_names", []))
    cfg = model_info.get("standardization_method", {})
    preprocess_cfg = cfg if isinstance(cfg, Mapping) else {}
    blend_ratio = float(model_info.get("blend_with_original_ratio", 0.0) or 0.0)
    blend_weights = model_info.get("blend_weights", {})
    will_blend = bool(blend_ratio > 0 and blend_weights)
    blend_std = True if model_info.get("standardize") is None else bool(model_info.get("standardize"))
    raw_post = model_info.get("postprocess_cs_standardize")
    post_cs_std = will_blend if raw_post is None else bool(raw_post)

    src_arrays = [entry.arrays.get(src) for _, src in cache._resolve_source_names(entry, feature_names)]
    x_blocks, valid_items, lengths = [], [], []
    for date_str, stocks, fset, col_map in items:
        if not stocks:
            continue
        row_idx = entry.date_pos.get(_date_ts_for_key(loader, date_str))
        proc_mat = preprocess_cs_matrix(
            _slice_preloaded_matrix(row_idx, col_map[0], col_map[1], len(stocks), src_arrays),
            feature_names, preprocess_cfg, default_method="rank_zscore",
        )
        x_blocks.append(np.where(np.isnan(proc_mat), 0.0, proc_mat))
        valid_items.append((date_str, stocks, fset, col_map, row_idx))
        lengths.append(len(stocks))
    if not x_blocks:
        return {}
    try:
        raw_preds = np.asarray(booster.predict(x_blocks[0] if len(x_blocks) == 1 else np.vstack(x_blocks)), dtype=np.float64)
    except Exception as exc:
        runner.logger.error(f"[LGB_PREDICT] Batch prediction failed: {exc}")
        return {}
    if raw_preds.ndim != 1 or raw_preds.shape != (sum(lengths),):
        return {}

    blend_names = list(blend_weights) if will_blend else []
    blend_w_arr = np.asarray([float(blend_weights[k]) for k in blend_names], dtype=np.float64) if will_blend else None
    blend_arrays = [entry.arrays.get(src) for _, src in cache._resolve_source_names(entry, blend_names)] if will_blend else []
    out: Dict[Tuple[str, Any], pd.Series] = {}
    offset = 0
    for (date_str, stocks, fset, col_map, row_idx), n_rows in zip(valid_items, lengths):
        preds = raw_preds[offset : offset + n_rows]
        offset += n_rows
        if post_cs_std and n_rows > 1:
            preds = _standardize_composite_array(preds)
        if will_blend and blend_w_arr is not None:
            b_raw = _slice_preloaded_matrix(row_idx, col_map[0], col_map[1], n_rows, blend_arrays)
            b_proc = preprocess_cs_matrix(b_raw, blend_names, preprocess_cfg, default_method="zscore") if blend_std else b_raw
            orig_comp = np.zeros(n_rows, dtype=np.float64)
            for j, bw in enumerate(blend_w_arr):
                orig_comp += np.where(np.isnan(b_proc[:, j]), 0.0, b_proc[:, j]) * bw
            preds = preds * (1.0 - blend_ratio) + orig_comp * blend_ratio
        out[(date_str, fset)] = pd.Series(preds, index=stocks, name=None if will_blend else "lgb_score", dtype=np.float64)
    return out


def _score_linear_window_batch(
    cache: PreloadedFactorPanelCache, entry: _CachedPanelEntry, loader: Any, model_info: Mapping[str, Any],
    items: Sequence[Tuple[str, List[str], Any, Tuple[Optional[np.ndarray], Optional[np.ndarray]]]],
) -> Dict[Tuple[str, Any], pd.Series]:
    weights = model_info.get("weights", {}) if not model_info.get("blend_only", False) else {}
    blend = model_info.get("blend_weights", {})
    ratio = float(model_info.get("blend_with_original_ratio", 0.0))
    needed_sorted = sorted(set(weights) | (set(blend) if ratio > 0 else set()))
    if not needed_sorted:
        return {(date_str, fset): pd.Series(dtype=np.float64) for date_str, _, fset, _ in items}
    cfg = model_info.get("standardization_method", {})
    preprocess_cfg = cfg if isinstance(cfg, Mapping) else {}
    standardize = model_info.get("standardize", True)
    raw_intercept = model_info.get("intercept", 0.0)
    intercept = float(0.0 if raw_intercept is None else raw_intercept)
    post_cs_std = bool(model_info.get("postprocess_cs_standardize", True))

    col_pos = {name: i for i, name in enumerate(needed_sorted)}
    w_names = sorted(weights)
    w_idx = np.asarray([col_pos[n] for n in w_names], dtype=np.intp)
    w_vec = np.asarray([float(weights[n]) for n in w_names], dtype=np.float64)
    b_names = sorted(blend) if ratio > 0 and blend else []
    b_idx = np.asarray([col_pos[n] for n in b_names], dtype=np.intp)
    b_vec = np.asarray([float(blend[n]) for n in b_names], dtype=np.float64)
    src_arrays = [entry.arrays.get(src) for _, src in cache._resolve_source_names(entry, needed_sorted)]
    out: Dict[Tuple[str, Any], pd.Series] = {}

    for date_str, stocks, fset, col_map in items:
        if not stocks:
            out[(date_str, fset)] = pd.Series(dtype=np.float64)
            continue
        row_idx = entry.date_pos.get(_date_ts_for_key(loader, date_str))
        raw_mat = _slice_preloaded_matrix(row_idx, col_map[0], col_map[1], len(stocks), src_arrays)
        proc = preprocess_cs_matrix(raw_mat, needed_sorted, preprocess_cfg, default_method="zscore") if standardize else raw_mat
        valid_w = (~np.isnan(proc[:, w_idx])).any(axis=1) if len(w_idx) else np.zeros(len(stocks), dtype=bool)
        s_w = np.empty(0, dtype=np.float64)
        if len(w_idx) and valid_w.any():
            sub_w = proc[valid_w][:, w_idx]
            s_w = _pd_nanops.nansum(np.where(np.isnan(sub_w), 0.0, sub_w) * w_vec, axis=1)
            if intercept != 0.0:
                s_w = s_w + intercept
            if post_cs_std:
                s_w = _standardize_composite_array(s_w)
        if ratio <= 0.0 or not len(b_idx):
            out[(date_str, fset)] = pd.Series(s_w, index=[stocks[i] for i in np.flatnonzero(valid_w)], dtype=np.float64) if (len(w_idx) and valid_w.any()) else pd.Series(dtype=np.float64)
            continue
        valid_b = (~np.isnan(proc[:, b_idx])).any(axis=1)
        s_b = _pd_nanops.nansum(np.where(np.isnan(proc[valid_b][:, b_idx]), 0.0, proc[valid_b][:, b_idx]) * b_vec, axis=1) if valid_b.any() else np.empty(0, dtype=np.float64)
        if not len(w_idx):
            out[(date_str, fset)] = pd.Series(s_b * ratio, index=[stocks[i] for i in np.flatnonzero(valid_b)], dtype=np.float64) if valid_b.any() else pd.Series(dtype=np.float64)
            continue
        combined = valid_w | valid_b
        if not combined.any():
            out[(date_str, fset)] = pd.Series(dtype=np.float64)
            continue
        full_w, full_b = np.zeros(len(stocks), dtype=np.float64), np.zeros(len(stocks), dtype=np.float64)
        if valid_w.any():
            full_w[valid_w] = np.where(np.isnan(s_w), 0.0, s_w)
        if valid_b.any():
            full_b[valid_b] = np.where(np.isnan(s_b), 0.0, s_b)
        out[(date_str, fset)] = pd.Series(
            full_w[combined] * (1.0 - ratio) + full_b[combined] * ratio,
            index=[stocks[i] for i in np.flatnonzero(combined)], dtype=np.float64,
        )
    return out


def precompute_rebalance_scores(
    runner: Any, ctx: Any, lgb_module: Any, lgb_available: bool
) -> Dict[Tuple[str, Any], pd.Series]:
    """Batch-score all eligible rebalance dates per rolling model window using ``PreloadedFactorPanelCache``."""
    if getattr(runner, "_pit_replay_panel", None) is not None:
        # This cache contains raw store values rather than the live residual sample.
        return {}
    if getattr(runner, "score_source", "bundle") == "input_factor" or getattr(runner, "save_alignment_data", False) or getattr(runner, "verbose_alignment", False) or getattr(runner, "_alignment_writer", None) is not None:
        return {}
    if any(hook in getattr(runner, "__dict__", {}) for hook in _RUNNER_OVERRIDE_HOOKS):
        return {}
    if getattr(runner, "_preloaded_factor_cache", None) is None and getattr(getattr(runner, "_factor_loader", None), "_preloaded_factor_cache", None) is None:
        return {}
    runner._load_bundle()
    bundle_models = getattr(runner, "_bundle_models", None) or []
    is_lgb = runner._is_lightgbm_bundle()
    if not bundle_models or (is_lgb and not lgb_available):
        return {}
    if runner._factor_loader is None:
        if not (getattr(runner, "factor_values_store", None) or getattr(runner, "factor_db_conn", None) or getattr(runner, "factor_db_path", None)):
            return {}
        runner._factor_loader = runner._slot_provider.create_factor_loader(
            factor_db_path=runner.factor_db_path, factor_db_conn=runner.factor_db_conn,
            shared_cache=runner._factor_load_cache, price_db_path=runner.price_db_path,
            price_db_conn=runner.price_db_conn, preloaded_factor_cache=getattr(runner, "_preloaded_factor_cache", None),
        )
    loader = runner._factor_loader
    preloaded_cache = getattr(loader, "_preloaded_factor_cache", None)
    if loader is None or preloaded_cache is None or getattr(loader, "_market_store", None) is None or not hasattr(loader, "_match_preloaded"):
        return {}

    model_groups: Dict[int, Tuple[dict, List[Tuple[str, Any, List[str]]]]] = {}
    seen_req, pool_memo = set(), {}
    shared_score_cache, bundle_path, skip_months = getattr(runner, "_synthesis_score_cache", None), getattr(runner, "bundle_path", None), getattr(runner, "skip_months", None)

    for date in ctx.all_dates:
        date_norm = ctx.norm_bar_fn(date)
        if date_norm in ctx.skip_liquidation_bars or date_norm not in ctx.rebalance_set:
            continue
        if skip_months and date_in_skip(runner._slot_provider.session_date_for_bar(date, daily_naive=ctx.is_daily_naive, cal=ctx.market_cal), skip_months):
            continue
        if not ctx.sorted_pool_dates:
            valid_stocks = ctx.all_stocks_set
        else:
            pos = bisect_right(ctx.sorted_pool_dates, date_norm) - 1
            if pos < 0:
                continue
            valid_stocks = ctx.normalized_pools[ctx.sorted_pool_dates[pos]] & ctx.all_stocks_set
        prev_date_str = runner._backtest_previous_dates.get(ctx.bar_key_fn(date)) if valid_stocks else None
        if not valid_stocks or prev_date_str is None:
            continue
        memo = pool_memo.get(id(valid_stocks))
        if memo is None or memo[1] is not valid_stocks:
            stock_list = list(valid_stocks)
            compute_stocks = sorted(valid_stocks) if is_lgb else stock_list
            memo = (tuple(stock_list), valid_stocks, compute_stocks)
            pool_memo[id(valid_stocks)] = memo
        skey, _, compute_stocks = memo
        if (prev_date_str, skey) in seen_req:
            continue
        seen_req.add((prev_date_str, skey))
        if shared_score_cache is not None and (bundle_path, prev_date_str, skey) in shared_score_cache:
            continue
        model_info = model_for_date(bundle_models, prev_date_str)
        if model_info is not None and _is_model_batch_eligible(model_info, is_lgb):
            model_groups.setdefault(id(model_info), (model_info, []))[1].append((prev_date_str, skey, compute_stocks))

    if not model_groups:
        return {}
    all_replay_dates = sorted({d for _, grp in model_groups.values() for d, _, _ in grp})
    all_session = all(loader._is_session_key(d) for d in all_replay_dates)
    if not all_session and any(loader._is_session_key(d) for d in all_replay_dates):
        return {}
    all_factors = {f for m, _ in model_groups.values() for f in _model_needed_factors(m, is_lgb)}
    all_stocks_union = {s for _, grp in model_groups.values() for _, _, vset in grp for s in vset}
    if not all_factors or not all_stocks_union:
        return {}

    p_start = min(all_replay_dates) if all_session else min(loader._parse_utc_key(d) for d in all_replay_dates)
    p_end = max(all_replay_dates) if all_session else max(loader._parse_utc_key(d) for d in all_replay_dates)
    entry = loader._match_preloaded(p_start, p_end, sorted(all_stocks_union), sorted(all_factors), is_utc=not all_session, bounds_kind="session" if all_session else "utc")
    if entry is None:
        return {}
    cmap_memo: Dict[Any, Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = {}
    results: Dict[Tuple[str, Any], pd.Series] = {}
    for model_info, grp in model_groups.values():
        items = [
            (d, ss, skey, cmap_memo[ck] if (ck := tuple(ss)) in cmap_memo else cmap_memo.setdefault(ck, _col_map_for_stocks(entry, ss)))
            for d, skey, ss in grp
        ]
        results.update(_score_lgb_window_batch(runner, preloaded_cache, entry, loader, model_info, items, lgb_module) if is_lgb else _score_linear_window_batch(preloaded_cache, entry, loader, model_info, items))
    return results
