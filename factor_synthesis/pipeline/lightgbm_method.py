# -*- coding: utf-8 -*-
"""
LightGBM Factor Synthesis - Qlib Adapter Only

This module provides LightGBM-based factor synthesis using the Qlib adapter.
All model training and prediction is delegated to QlibLGBWrapper.

[ALIGNED WITH LASSO] This module is kept in sync with lasso_method.py.
Input data flow, preprocessing, embargo, NaN handling, and blending
must match lasso_method.py to ensure comparable results.

Shared pipeline (identical to LASSO):
    1. Embargo cutoff (_compute_embargo_cutoff)
    2. Train mask + filter _training_factor_names
    3. Freeze purged train and validation keys before fitting feature rules
    4. Missing rate filter (_filter_by_missing_rate)
    5. Phase 1: Distribution analysis
    6. Phase 2: Feature preprocessing (_apply_feature_preprocessing)
    7. Phase 3: Preselection (barra / hierarchical_clustering / ic_ir)
    8. Phase 4: X = X_preprocessed[selected_features]
    9. Drop NaN, target CS preprocessing
    10. Predict: features -> pool_filter -> preprocess -> fillna(0)
    11. Qlib adapter: merge -> dataset -> train -> predict
    12. Post-process (cs_standardize) -> blend

Intentional LightGBM-specific differences (NOT alignment bugs):
    - distribution_prefilter uses model_type="lightgbm" (event -> binning, not winsorize_zscore)
    - _create_interaction_features: optional product-term feature engineering
    - target_winsorize: optional clipping fitted on the purged training fold
    - _prepare_lgb_data: date-sort + ranking label transform
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import timedelta
from typing import Any, Dict, NamedTuple, Optional, Tuple, Unpack

import numpy as np
import pandas as pd

# Qlib Adapter (required)
from factor_synthesis.qlib_adapter import DataConverter, QlibLGBWrapper
from factor_synthesis.qlib_adapter.cv_metrics import ANNUALIZED_METRICS, _fixed_label
from factor_synthesis.qlib_adapter.qlib_lgb_model import SHARPE_OBJECTIVES, search_splits, validate_search_config
from factor_synthesis.qlib_adapter.panel_purged_kfold import LabelIsolationError, label_clock

# Dynamic blend module
from ..core.factor_ops import WINSORIZED_BEFORE_NEUTRALIZATION_ATTR, residual_preprocess_config
from ..core.feature_preprocessor import (
    SIGNAL_CROSS_SECTION_ATTR, signal_cross_section_sample, strip_pandas_attrs,
)
from .preprocessing import (
    MarketInputOptions, bind_synthesis_panel, format_panel_time, prediction_bounds,
    preprocess_synthesis_features, resolve_ts_preprocess_config, selected_market_inputs,
    training_bounds,
)
from .dynamic_blend import (
    DynamicBlendConfig,
    compute_dynamic_blend_ratio,
)

# [ALIGNED] Import shared utilities from lasso_method to avoid duplication
from utils.config.schemas.synthesis import validate_synthesis_options
from utils.strategy_kernel import (
    preprocess_cross_section_series, standardize_composite_scores,
)
from .lasso_method import (
    _bind_label_annualization,
    _strict_label_exit_index,
    _outer_prediction_index,
    _resolve_inner_train_valid_indices,
    _filter_by_missing_rate,
    InsufficientSurvivingFactorsError,
    _filter_by_pool_date_range as _lasso_filter_by_pool_date_range,
    _blend_with_original as _lasso_blend_with_original,
    _run_blend_only_mode,
)

QLIB_ADAPTER_AVAILABLE = True

RANKING_OBJECTIVES = {"lambdarank", "rank_xendcg"}


def _validate_preselection_exclusivity(config: Dict) -> None:
    """检查预筛选配置互斥性
    
    确保barra_preselection、pre_selection和hierarchical_clustering
    三种预筛选方法同时只能启用一个。
    
    Args:
        config: 合成配置字典
        
    Raises:
        ValueError: 如果多个预筛选方法同时启用
    """
    enabled_methods = []
    
    if config.get('barra_preselection', {}).get('enabled', False):
        enabled_methods.append('barra_preselection')
    if config.get('pre_selection', {}).get('enabled', False):
        enabled_methods.append('pre_selection')
    if config.get('hierarchical_clustering', {}).get('enabled', False):
        enabled_methods.append('hierarchical_clustering')
    
    if len(enabled_methods) > 1:
        raise ValueError(
            f"❌ 预筛选方法互斥错误: 同时启用了 {enabled_methods}。\n"
            f"请确保只启用以下方法之一: barra_preselection, pre_selection, hierarchical_clustering"
        )


# =============================================================================
# Shared Utility Functions
# =============================================================================


def _create_interaction_features(X: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Create factor interaction features (product terms).

    Args:
        X: Original factor data
        config: Config dict containing feature_interaction flag

    Returns:
        DataFrame with interaction features added
    """
    if not config.get("feature_interaction", False):
        return X

    X = X.copy()
    cols = X.columns.tolist()
    for i, col1 in enumerate(cols):
        for col2 in cols[i + 1:]:
            interaction_col = f"{col1}_x_{col2}"
            X[interaction_col] = X[col1] * X[col2]

    return X


# [ALIGNED] Use _filter_by_pool_date_range from lasso_method.py (imported above)
_filter_by_pool_date_range = _lasso_filter_by_pool_date_range


# [ALIGNED] Use _blend_with_original from lasso_method.py (cloud-aligned, verified correct)
# LASSO version uses simple groupby zscore + fillna(0) - no pool-aware logic needed
# because predictions.index already reflects the pool-filtered stock universe.
_blend_with_original = _lasso_blend_with_original


def _predict_lightgbm_in_sample(model: object, X: pd.DataFrame) -> pd.Series:
    """Predict on already-prepared LightGBM feature rows without rebuilding a Qlib dataset."""
    feature_names = getattr(model, "feature_names", None)
    X_input = X
    if feature_names:
        ordered_features = list(feature_names)
        missing = [name for name in ordered_features if name not in X.columns]
        if missing:
            raise ValueError(f"LightGBM model is missing input features: {missing}")
        X_input = X.loc[:, ordered_features]

    raw_model = None
    qlib_model = getattr(model, "qlib_model", None)
    if qlib_model is not None:
        raw_model = getattr(qlib_model, "model", None)
    if raw_model is None:
        raw_model = getattr(model, "model", None)
    if raw_model is None or not hasattr(raw_model, "predict"):
        raise ValueError("LightGBM raw model is not available for in-sample prediction")

    pred_values = np.asarray(raw_model.predict(X_input.values)).reshape(-1)
    if len(pred_values) != len(X_input):
        raise ValueError(
            f"LightGBM prediction length mismatch: {len(pred_values)} != {len(X_input)}"
        )
    return pd.Series(pred_values, index=X.index, name="lightgbm_train_prediction")


def _prepare_lgb_data(
    X: pd.DataFrame,
    y: pd.Series,
    config: dict,
) -> Tuple[pd.DataFrame, pd.Series, Optional[np.ndarray]]:
    """
    Prepare LightGBM ranking / regression data (sorting, grouping, label transform).
    
    Args:
        X: Factor data
        y: Target variable
        config: Configuration dict
        
    Returns:
        X_sorted, y_sorted, groups
    """
    data = X.copy()
    data["__target__"] = y
    # DuckDB does not guarantee row order without ORDER BY.  Sorting only the
    # date level leaves the within-date instrument order unstable, which makes
    # LightGBM bagging select different rows across otherwise identical runs.
    # The full MultiIndex sort is part of the experiment reproducibility
    # contract: identical point-in-time inputs must produce identical models.
    data = data.sort_index()

    X_sorted = data.drop(columns=["__target__"])
    y_sorted = data["__target__"]

    objective = config.get("objective", "regression")
    groups = None

    if objective in RANKING_OBJECTIVES:
        label_type = config.get("label_type", "raw")

        if label_type == "rank_pct":
            y_rank = y_sorted.groupby(level="date").rank(pct=True)
            y_rank = y_rank.fillna(0.0)
            y_sorted = (y_rank * 4.99).astype(int).clip(lower=0, upper=4)
        elif label_type == "binning":
            def _bin_labels(x: pd.Series) -> pd.Series:
                return pd.qcut(x, 5, labels=False, duplicates="drop")

            y_sorted = y_sorted.groupby(level="date").transform(_bin_labels)
        elif label_type == "topk_vs_rest":
            top_k = int(config.get("label_top_k", 4))

            def _topk_binary(x: pd.Series) -> pd.Series:
                if x.empty:
                    return x
                ranks = x.rank(ascending=False, method="first")
                return (ranks <= top_k).astype(int)

            y_sorted = y_sorted.groupby(level="date").transform(_topk_binary)

        # Drop cross-sections with non-finite ranking labels (e.g., constant-return
        # dates under qcut binning) before computing LightGBM group sizes.
        finite_mask = np.isfinite(y_sorted.to_numpy(dtype=float, na_value=np.nan))
        if not finite_mask.all():
            X_sorted = X_sorted.loc[finite_mask]
            y_sorted = y_sorted.loc[finite_mask]
        groups = X_sorted.groupby(level="date").size().values

    return X_sorted, y_sorted, groups


def _run_lightgbm_with_qlib_adapter(
    synthesizer,
    X_final: pd.DataFrame,
    y_final: pd.Series,
    predict_factors: pd.DataFrame,
    train_start: str,
    train_end: str,
    config: dict,
    logger,
    y_raw: Optional[pd.Series] = None,
    inner_folds: Optional[Tuple[pd.MultiIndex, pd.MultiIndex]] = None,
    search_folds=None,
) -> Tuple[pd.Series, Dict]:
    """
    Run LightGBM training and prediction using Qlib adapter.
    
    [ALIGNED WITH LASSO] Matches _run_lasso_with_qlib_adapter structure:
    - Embargo gap between train and valid periods
    - Keyed raw returns for scoring and training weights
    - Precomputed neutralized inputs are loaded before training when enabled
    
    Args:
        synthesizer: FactorSynthesizer instance
        X_final: Preprocessed training features (MultiIndex: date, stock_code)
        y_final: Preprocessed training labels
        predict_factors: Prediction period factor data
        train_start/end: Training period dates
        config: Synthesis configuration
        logger: Logger instance
        y_raw: Forward returns before clipping or label transforms
        
    Returns:
        composite_series: Prediction Series
        model_info: Model information dict
        model: Trained model object (for saving/in-sample prediction)
    """
    n_outer_samples = len(X_final)
    if X_final.empty or y_final.empty:
        logger.warning(
            "[Qlib Adapter] Skipping training: no usable samples after non-finite label cleaning (X=%d, y=%d)",
            len(X_final),
            len(y_final),
        )
        return pd.Series(dtype=float), {}, None
    if inner_folds is not None:
        train_keys, valid_keys = inner_folds
    else:
        train_keys, valid_keys = _resolve_inner_train_valid_indices(
            X_final, config, logger, fraction_key="lgb_validation_fraction"
        )
    train_y = y_final.reindex(train_keys).to_numpy(dtype=float, na_value=np.nan)
    valid_y = y_final.reindex(valid_keys).to_numpy(dtype=float, na_value=np.nan)
    if (
        not len(train_keys)
        or not len(valid_keys)
        or not np.isfinite(train_y).any()
        or not np.isfinite(valid_y).any()
    ):
        logger.warning(
            "[Qlib Adapter] Skipping training: empty inner fold after non-finite label cleaning "
            "(train_rows=%d, train_finite=%d, valid_rows=%d, valid_finite=%d)",
            len(train_keys),
            int(np.isfinite(train_y).sum()),
            len(valid_keys),
            int(np.isfinite(valid_y).sum()),
        )
        return pd.Series(dtype=float), {}, None
    keep = X_final.index.isin(train_keys) | X_final.index.isin(valid_keys)
    X_final = X_final.loc[keep]
    y_final = y_final.reindex(X_final.index)
    train_end_adj = format_panel_time(train_keys.get_level_values("date").max())
    valid_start = format_panel_time(valid_keys.get_level_values("date").min())
    valid_end = format_panel_time(valid_keys.get_level_values("date").max())

    # Prediction period dates
    predict_dates = predict_factors.index.get_level_values("date").unique().sort_values()
    test_start = format_panel_time(predict_dates[0]) if len(predict_dates) > 0 else valid_end
    test_end = format_panel_time(predict_dates[-1]) if len(predict_dates) > 0 else valid_end
    
    logger.info(
        "[Qlib Adapter] 创建数据集: train=%s~%s, valid=%s~%s, test=%s~%s",
        train_start, train_end_adj, valid_start, valid_end, test_start, test_end
    )
    
    # Merge training and prediction data
    all_factors = pd.concat([X_final, predict_factors], axis=0)
    all_factors = all_factors[~all_factors.index.duplicated(keep='first')]
    
    neutralization_cfg = config.get("neutralization", {})
    if neutralization_cfg.get("enabled", False):
        logger.info("[中性化] 使用已加载的中性化输入")
    
    # Labels (only training period has labels)
    all_labels = y_final.reindex(all_factors.index)
    
    # Create Qlib-compatible dataset
    dataset = DataConverter.create_dataset_from_factors(
        factor_df=all_factors,
        forward_returns=all_labels,
        train_start=format_panel_time(train_keys.get_level_values("date").min()) if train_keys.get_level_values("date").tz is not None else train_start,
        train_end=train_end_adj,
        valid_start=valid_start,
        valid_end=valid_end,
        test_start=test_start,
        test_end=test_end,
        config=config,
        logger=logger
    )
    
    if y_raw is not None:
        dataset.raw_returns = y_raw.reindex(X_final.index).set_axis(
            DataConverter.convert_index_to_qlib_format(X_final.index)
        )

    model = QlibLGBWrapper(config, logger)
    model_info = model.fit(dataset, search_folds=search_folds)

    # Predict
    predictions = model.predict(dataset, segment="test")
    
    # Convert back to original format
    composite_series = DataConverter.convert_predictions_to_series(
        predictions, predict_factors.index
    )
    composite_series.name = "lightgbm_composite"
    
    # Add model info
    # [ALIGNED WITH LASSO] Include validation_start for bundle export consistency
    model_info.update({
        "train_start": train_start,
        "train_end": train_end,
        "n_train_samples": n_outer_samples,
        "label_isolation_version": "strict_label_exit_v2",
        "predict_start": test_start,
        "predict_end": test_end,
        "validation_start": test_start,  # [ALIGNED] Same key as LASSO for bundle index
        "qlib_adapter": True,
    })
    
    return composite_series, model_info, model


def _preprocess_implicit_blend_features(
    frame: pd.DataFrame, features: list[str], config: dict, history: pd.DataFrame,
) -> pd.DataFrame:
    """Apply the replay cross-sectional rules to implicit blend features used by the model."""
    context = history.attrs.get(SIGNAL_CROSS_SECTION_ATTR)
    sample = signal_cross_section_sample(frame, context, features)
    by_date = sample.groupby(level="date", sort=False)
    return pd.DataFrame({
        name: by_date[name].transform(preprocess_cross_section_series, config[name], config)
        for name in features
    }, index=frame.index)


class _EmptyBinnedFold(Exception):
    """Ranking bins emptied a scheduled fold. Skip the window without resplitting."""


class _PreparedFold(NamedTuple):
    X: pd.DataFrame
    y: pd.Series
    train: pd.MultiIndex
    valid: pd.MultiIndex | None
    selected: list
    implicit: list
    preprocess: dict
    audit: dict
    emptied_by_binning: bool = False


def _prepare_lgb_fold(
    synthesizer, raw_factor_df, X_raw, y, train_keys, valid_keys, config, blend_enabled, standardize_flag,
) -> _PreparedFold | None:
    """Fit all learned transforms on one purged prefix, then freeze them for validation."""
    logger = synthesizer.logger
    training_factor_names = config.get("_training_factor_names")
    blend_weights = config.get("blend_weights", {})
    winsorize = config.get("target_winsorize", False)
    common_index = y.index
    outer_keys = X_raw.index
    # [ALIGNED WITH LASSO] 按训练窗口过滤高缺失率因子
    data_quality_cfg = config.get('data_quality', {})
    max_missing_rate = data_quality_cfg.get('max_factor_missing_rate', 0.05)
    min_surviving_ratio = float(data_quality_cfg.get('min_surviving_factor_ratio', 0.0))
    configured_factor_count = len(training_factor_names or X_raw.columns)
    fit_features, _, training_window_audit = _filter_by_missing_rate(
        X_raw.loc[train_keys],
        max_missing_rate,
        logger,
        min_surviving_ratio=min_surviving_ratio,
        configured_factor_count=configured_factor_count,
        configured_factor_names=training_factor_names,
        return_audit=True,
    )
    if fit_features.empty:
        logger.warning("No LightGBM features survived missing-rate filtering")
        return None

    # Preserve outer-window coverage for reporting only. Decisions use fold rates.
    fit_rates = training_window_audit["missing_rate_by_factor"]
    if fit_rates:
        training_window_audit["inner_train_missing_rate_by_factor"] = fit_rates
        coverage = X_raw.isna().mean()
        coverage.index = coverage.index.map(str)
        training_window_audit["missing_rate_by_factor"] = coverage.reindex(fit_rates, fill_value=1.).to_dict()
    X_raw = X_raw.reindex(columns=fit_features.columns)

    # =========================================================================
    # Phase 1: 分布分析 + 预处理配置（在筛选之前！）
    # (Aligned with lasso_method.py pipeline)
    # =========================================================================
    dist_cfg = config.get('distribution_prefilter', {})
    if dist_cfg.get('enabled', False):
        from factor_synthesis.preselection.distribution_analyzer import (
            DistributionAnalyzer,
            DistributionConfig,
        )
        
        logger.info("[分布分析] 启用偏度/峰度分类预处理")
        
        analyzer = DistributionAnalyzer(
            config=DistributionConfig(
                skew_normal_threshold=dist_cfg.get('skew_normal_threshold', 2.0),
                kurtosis_normal_threshold=dist_cfg.get('kurtosis_normal_threshold', 6.0),
                skew_event_threshold=dist_cfg.get('skew_event_threshold', 3.0),
                kurtosis_event_threshold=dist_cfg.get('kurtosis_event_threshold', 10.0),
                binning_n_bins=dist_cfg.get('binning_n_bins', 5),
                winsorize_percentile=dist_cfg.get('winsorize_percentile', 0.025),
                min_samples_per_date=dist_cfg.get('min_samples_per_date', 10),
                max_sample_dates=dist_cfg.get('max_sample_dates', 100),
                use_vectorized=dist_cfg.get('use_vectorized', True),
            ),
            custom_logger=logger,
        )
        
        # 分析因子分布
        dist_report = analyzer.analyze(fit_features)
        logger.info("[分布配置] distribution_config_version=sampling_controls_v2")
        
        # 获取 Config 中的显式覆盖配置
        config_preprocess = dict(config.get('preprocess', config.get('preprocessing', {})) or {})
        config_overrides = {k: v for k, v in config_preprocess.items() if k != 'ALL'}
        
        # 构建最终预处理配置: 分布分析默认 + Config覆盖
        # [INTENTIONAL DIFF vs LASSO] model_type="lightgbm" makes event_driven factors
        # use "binning" instead of "winsorize_zscore" (trees handle discrete bins well)
        final_preprocess_cfg = analyzer.build_preprocess_config(
            dist_report.results,
            config_overrides,
            model_type=config.get("model_type", "lightgbm"),
        )
        
        # 添加分箱/缩尾及保留时序参数
        final_preprocess_cfg['_binning_n_bins'] = dist_cfg.get('binning_n_bins', 5)
        final_preprocess_cfg['_winsorize_percentile'] = dist_cfg.get('winsorize_percentile', 0.025)
        for ts_key in ("_ts_window", "_ts_min_periods", "_ts_max_staleness", "ts_max_staleness", "max_staleness"):
            if ts_key in config_preprocess and config_preprocess[ts_key] is not None:
                final_preprocess_cfg[ts_key] = config_preprocess[ts_key]

        logger.info(
            f"[分布分析] 预处理配置: {dist_report.category_counts}"
        )
    else:
        # 未启用分布分析，使用原 Config 配置
        final_preprocess_cfg = config.get('preprocess', config.get('preprocessing', {}))
        if not isinstance(final_preprocess_cfg, dict):
            final_preprocess_cfg = {}
    final_preprocess_cfg, _, _, _, _ = resolve_ts_preprocess_config(
        final_preprocess_cfg,
        outer_cfg=config,
    )
    final_preprocess_cfg = residual_preprocess_config(final_preprocess_cfg, raw_factor_df)

    # =========================================================================
    # Phase 2: 统一预处理（在筛选之前！）
    # [ALIGNED WITH LASSO] Always preprocess if config exists (no standardize guard)
    # =========================================================================
    if isinstance(final_preprocess_cfg, dict) and final_preprocess_cfg:
        X_preprocessed = preprocess_synthesis_features(synthesizer, X_raw, final_preprocess_cfg, history=raw_factor_df)
        logger.info(f"[预处理] 已对 {len(X_raw.columns)} 个因子执行预处理（筛选前）")
    else:
        X_preprocessed = X_raw.copy()

    # Only supervised steps require a non-null label for every row.
    if len(outer_keys) != len(common_index):
        X_preprocessed = X_preprocessed.loc[common_index]

    # =========================================================================
    # Phase 3: 预筛选（接收预处理后的因子！）
    # (Ported from lasso_method.py for architecture alignment)
    # =========================================================================
    # [NEW] 预筛选方法互斥检查
    _validate_preselection_exclusivity(config)
    
    # 检查三种预筛选方法
    barra_cfg = config.get('barra_preselection', {})
    pre_sel_cfg = config.get('pre_selection', {})
    hierarchical_cfg = config.get('hierarchical_clustering', {})
    
    selector = None
    if barra_cfg.get('enabled', False):
        # Barra 分组预筛选 - 忽略传统 pre_selection 和 factor_groups
        from factor_synthesis.preselection.barra_grouped_strategy import BarraGroupedPreSelector
        
        config_path = barra_cfg.get('config_path', 'config/factors/barra_groups.yaml')
        group_overrides = barra_cfg.get('group_overrides', {})
        cross_group_cfg = barra_cfg.get('cross_group_correlation_filter', {})
        
        logger.info("[Barra预筛选] 启用分组因子筛选（接收预处理后数据）")
        
        selector = BarraGroupedPreSelector(
            config_path=config_path,
            group_overrides=group_overrides,
            cross_group_config=cross_group_cfg,
            logger=logger
        )
    elif hierarchical_cfg.get("enabled") or pre_sel_cfg.get("enabled"):
        from factor_synthesis.preselection import get_preselection_strategy

        if hierarchical_cfg.get("enabled"):
            selector = get_preselection_strategy("hierarchical_clustering", hierarchical_cfg, logger)
        else:
            selector = get_preselection_strategy(pre_sel_cfg.get("strategy", "ic_ir"), pre_sel_cfg, logger)

    if selector is None:
        selected_features = list(X_preprocessed.columns)
    else:
        selected_features = selector.select(X_preprocessed.loc[train_keys], y.loc[train_keys])
        if barra_cfg.get("enabled"):
            group_report = selector.get_group_report()
            if not group_report.empty:
                logger.debug("[Barra] Group selection report\n%s", group_report)

    if not selected_features:
        return _PreparedFold(X_preprocessed, y, train_keys, valid_keys, [], [], final_preprocess_cfg, training_window_audit)

    X_selected = X_preprocessed[selected_features]
    implicit_blend_features = []
    clipped = raw_factor_df.attrs.get(WINSORIZED_BEFORE_NEUTRALIZATION_ATTR)
    if clipped is not None and clipped is not False and "ALL" not in final_preprocess_cfg:
        implicit_blend = {}
        if blend_enabled and standardize_flag:
            implicit_blend = {name: "zscore" for name in blend_weights if name not in final_preprocess_cfg}
        # Record the training default and resolve the modes and parameters together.
        final_preprocess_cfg = residual_preprocess_config(
            {"ALL": "none", **implicit_blend, **final_preprocess_cfg}, raw_factor_df,
        )
        implicit_blend_features = [name for name in selected_features if name in implicit_blend]
        if implicit_blend_features:
            X_selected = X_selected.copy()
            X_selected[implicit_blend_features] = _preprocess_implicit_blend_features(
                X_raw, implicit_blend_features, final_preprocess_cfg, raw_factor_df,
            )

    # [INTENTIONAL DIFF vs LASSO] Feature interaction: tree models benefit from
    # explicit product-term features. LASSO does not have this step.
    if config.get("feature_interaction", False):
        n_before = X_selected.shape[1]
        X_selected = _create_interaction_features(X_selected, config)
        logger.info(
            "[特征交互] 添加交互特征: %d -> %d 列", n_before, X_selected.shape[1]
        )

    # [REMOVED] Preprocessing now happens in Phase 2
    X = X_selected

    objective = config.get("objective", "regression")
    is_ranking = objective in RANKING_OBJECTIVES

    complete_features = X.notna().all(axis=1)
    if winsorize:
        # Fit only on rows that survive feature cleaning. Apply the frozen
        # bounds before the existing full cross-section target transforms.
        usable = X.index[complete_features]
        train_keys = train_keys.intersection(usable)
        valid_keys = valid_keys.intersection(usable)
        if train_keys.empty or valid_keys.empty:
            raise LabelIsolationError("empty LightGBM inner fold before target winsorization")
        lower = float(config.get("target_winsorize_lower", 0.01))
        upper = float(config.get("target_winsorize_upper", 0.99))
        bounds = y.loc[train_keys].quantile([lower, upper])
        y = y.clip(*bounds)
        logger.info("[Winsorize] Training bounds: %g, %g", *bounds)

    # [ALIGNED WITH LASSO] Target CS preprocessing BEFORE Drop-NaN
    # LASSO computes cross-sectional mean/std using ALL stocks per date
    # (including those with NaN features), then drops NaN.
    # Previously this was AFTER Drop-NaN, causing slightly different target
    # values due to different cross-sectional universes.
    if not is_ranking:
        try:
            from .preprocessing import apply_target_cs_preprocessing
            
            target_cs_demean = bool(config.get("target_cs_demean", True))
            target_cs_standardize = bool(config.get("target_cs_standardize", False))
            target_cs_rank = bool(config.get("target_cs_rank", False))
            eps = float(config.get("target_cs_eps", 1e-8))

            if target_cs_demean or target_cs_standardize or target_cs_rank:
                y = apply_target_cs_preprocessing(
                    y,
                    cs_demean=target_cs_demean,
                    cs_rank=target_cs_rank,
                    cs_standardize=target_cs_standardize,
                    eps=eps,
                    logger=logger,
                )
        except Exception as e:
            logger.exception("[目标处理] 按日截面处理失败: %s", e)
            raise

    # [ALIGNED WITH LASSO] Drop-NaN: drop rows where any feature or target is NaN
    # Moved AFTER target CS preprocessing to match LASSO pipeline order.
    initial_len = len(X)
    valid_mask = complete_features & y.notna()
    X = X.loc[valid_mask]
    y = y.loc[valid_mask]
    
    dropped = initial_len - len(X)
    if dropped > 0:
        logger.info(
            "[Drop-NaN] 训练数据: 丢弃 %d 行含缺失值的样本 (%.2f%%)",
            dropped, dropped / initial_len * 100
        )

    # [INTENTIONAL DIFF vs LASSO] _prepare_lgb_data: sorts data by date and
    # transforms labels for ranking objectives. LASSO skips this step.
    X_final, y_final, groups = _prepare_lgb_data(X, y, config)
    dropped_ranking_rows = len(X) - len(X_final)
    if dropped_ranking_rows > 0:
        logger.warning(
            "[RankingLabelClean] Dropped %d non-finite ranking label rows (remaining=%d)",
            dropped_ranking_rows,
            len(X_final),
        )
    # Count only rows that can reach the estimator after feature and label cleaning.
    usable = X_final.index[np.isfinite(y_final.to_numpy(dtype=float, na_value=np.nan))]
    nonempty_before_binning = (
        dropped_ranking_rows > 0 and config.get("label_type") == "binning"
        and valid_keys is not None and X.index.isin(train_keys).any() and X.index.isin(valid_keys).any()
    )
    train_keys = usable[usable.isin(train_keys)]
    if valid_keys is not None:
        valid_keys = usable[usable.isin(valid_keys)]
    return _PreparedFold(
        X_final, y_final, train_keys, valid_keys, selected_features, implicit_blend_features,
        final_preprocess_cfg, training_window_audit,
        emptied_by_binning=nonempty_before_binning and (train_keys.empty or valid_keys.empty),
    )


def run_lightgbm_synthesis(
    synthesizer,
    factor_df: pd.DataFrame | None,
    forward_returns: pd.Series,
    train_start: str,
    train_end: str,
    config: dict,
    output_dir: Optional[str] = None,
    daily_pools: Optional[Dict] = None,
    **market_inputs: Unpack[MarketInputOptions],
) -> Tuple[pd.Series, Dict]:
    """
    LightGBM gradient-boosting based factor synthesis using Qlib adapter.

    Args:
        synthesizer: FactorSynthesizer instance
        factor_df: Factor data DataFrame
        forward_returns: Forward returns Series
        train_start: Training start date
        train_end: Training end date
        config: Synthesis configuration
        output_dir: Optional output directory for model saving
        daily_pools: Optional dynamic pool dict

    Returns:
        composite_series: Synthesized factor Series
        model_info: Model information dict
    """
    if isinstance(config, Mapping):
        validate_synthesis_options(config)
    factor_df, config = bind_synthesis_panel(
        synthesizer, factor_df, config, market_inputs, forward_returns, method="lightgbm",
    )
    validate_search_config(config)
    annualized_search = (
        config.get("lgb_enable_param_search") and config.get("lgb_param_search_metric") in ANNUALIZED_METRICS
    )
    if annualized_search or config.get("lgb_custom_objective") in SHARPE_OBJECTIVES:
        config = _bind_label_annualization(synthesizer, factor_df, forward_returns, config, market_inputs)
    elif config.get("lgb_enable_param_search") and "label_definition" in forward_returns.attrs:
        config = dict(config, _effective_label_definition=forward_returns.attrs["label_definition"])
    raw_factor_df = factor_df
    factor_df = strip_pandas_attrs(raw_factor_df)
    forward_returns = strip_pandas_attrs(forward_returns)
    logger = synthesizer.logger
    DataConverter.convert_index_to_qlib_format(factor_df.index)
    DataConverter.convert_index_to_qlib_format(forward_returns.index)

    # [ALIGNED WITH LASSO] Training window with embargo using trading days
    # Purge by the configured label horizon in trading days. This equals
    # target_period for legacy labels and may be longer for rebalance labels.
    train_start_dt, train_end_dt = training_bounds(factor_df, train_start, train_end)

    # Actual prediction membership defines label availability, not sparse history.
    prediction_index = _outer_prediction_index(
        synthesizer, factor_df, train_end, daily_pools, logger
    )
    if not len(prediction_index):
        return pd.Series(dtype=float), {}
    prediction_boundary = prediction_index.get_level_values("date").min()
    train_end_adj = train_end_dt

    dates = factor_df.index.get_level_values("date")
    train_mask = (dates >= train_start_dt) & (dates <= train_end_adj)

    train_factors = factor_df.loc[train_mask]

    # [DEBUG] 诊断训练窗口数据问题
    if train_factors.empty:
        all_dates = pd.to_datetime(dates.unique()).sort_values()
        logger.warning(
            "[DEBUG] train_factors 为空! "
            f"factor_df 日期范围: {all_dates.min().date()} ~ {all_dates.max().date()}, "
            f"请求范围: {train_start} ~ {train_end_adj.strftime('%Y-%m-%d')}"
        )
    else:
        train_dates_range = train_factors.index.get_level_values('date').unique()
        logger.info(
            f"[DEBUG] train_factors: {len(train_factors)} 行, "
            f"日期范围: {train_dates_range.min().date()} ~ {train_dates_range.max().date()}"
        )

    # [ALIGNED WITH LASSO] 仅使用训练因子列（排除仅用于混合的因子）
    training_factor_names = config.get('_training_factor_names')
    if training_factor_names:
        available_training_cols = [c for c in training_factor_names if c in train_factors.columns]
        excluded_cols = set(train_factors.columns) - set(available_training_cols)
        if excluded_cols:
            logger.info(
                "[LightGBM训练] 排除 %d 个仅用于混合的因子: %s",
                len(excluded_cols), list(excluded_cols)
            )
        train_factors = train_factors[available_training_cols]
        logger.info("[LightGBM训练] 使用 %d 个训练因子", len(available_training_cols))

    valid_returns = forward_returns.dropna()
    winsorize = config.get("target_winsorize", False)
    exits = config.get("_label_exit_dates")
    if exits is None:
        outer_keys = train_factors.index.intersection(forward_returns.index)
    else:
        # Scheduled labels may omit an entire day of missing returns. Keep
        # planned dates for splitting and require exit evidence for active keys.
        try:
            mapped = label_clock([pd.Timestamp(day) for day in exits.keys()])
        except (AttributeError, TypeError, ValueError, OverflowError) as exc:
            raise LabelIsolationError("invalid label exit mapping") from exc
        planned = label_clock(train_factors.index.get_level_values("date")).isin(mapped)
        outer_keys = train_factors.index[planned | train_factors.index.isin(valid_returns.index)]
    if len(outer_keys):
        outer_keys = _strict_label_exit_index(outer_keys, config, prediction_boundary)
    common_index = outer_keys.intersection(valid_returns.index)
    blend_weights = config.get("blend_weights", {})
    # Skip a provably undersized window before a split can fail. Preserve
    # strict winsorization checks and the model-free blend fallback.
    rolling = synthesizer.config["rolling_window"]
    if not winsorize and (
        common_index.empty or (not blend_weights and len(common_index) < rolling["min_train_samples"])
    ):
        logger.warning("Insufficient labeled samples in training window: %d", len(common_index))
        return pd.Series(dtype=float), {}

    # A single-date blend can finish without fitting a model. The adapter
    # still requires a strict split if this path reaches actual training.
    X_raw = train_factors.loc[outer_keys]
    if blend_weights and not winsorize and outer_keys.get_level_values("date").nunique() == 1:
        search_keys, train_keys, valid_keys = common_index, common_index, None
    else:
        # Freeze membership before any column selection or complete-case filtering.
        search_keys, valid_keys = _resolve_inner_train_valid_indices(
            X_raw, config, logger, fraction_key="lgb_validation_fraction"
        )
        train_keys = search_keys.intersection(common_index)
        valid_keys = valid_keys.intersection(common_index)
        if train_keys.empty or valid_keys.empty:
            raise LabelIsolationError("empty LightGBM inner fold before feature filtering")
    y = valid_returns.loc[common_index]
    dynamic_blend_cfg = config.get("dynamic_blend", {})
    static_blend_ratio = float(config.get("blend_with_original_ratio", 0.0))
    blend_enabled = bool(blend_weights) and (static_blend_ratio > 0 or dynamic_blend_cfg.get("enabled", False))
    standardize = config.get("standardize")
    standardize_flag = standardize is None or bool(standardize)

    def prepare(raw, labels, train, valid):
        return _prepare_lgb_fold(
            synthesizer, raw_factor_df, raw, labels, train, valid, config, blend_enabled, standardize_flag,
        )

    fold = prepare(X_raw, y, train_keys, valid_keys)
    if fold is None:
        return pd.Series(dtype=float), {}
    if not fold.selected:
        if static_blend_ratio > 0 and blend_weights:
            return _run_blend_only_mode(
                synthesizer=synthesizer, factor_df=raw_factor_df, train_end=train_end, config=config,
                daily_pools=daily_pools, logger=logger, preprocess_config=fold.preprocess,
            )
        return pd.Series(dtype=float), {}

    def search_folds():
        # Preserve scheduled dates even when a whole validation day has no labels.
        for number, (train, valid) in enumerate(search_splits(search_keys, config), 1):
            # Cross-sectional transforms need the whole planned universe, even for missing labels.
            planned = train.append(valid)
            train = train.intersection(common_index)
            valid = valid.intersection(common_index)
            if train.empty or valid.empty:
                raise LabelIsolationError(f"fold={number}: empty LightGBM search fold before filtering")
            part = prepare(X_raw.loc[planned], y.loc[train.append(valid)], train, valid)
            if part is not None and part.emptied_by_binning:
                raise _EmptyBinnedFold
            if part is None or not part.selected or part.train.empty or part.valid.empty:
                raise LabelIsolationError(f"fold={number}: empty LightGBM search fold after cleaning")
            index = DataConverter.convert_index_to_qlib_format(part.X.index)
            x = part.X.set_axis(index)
            target = part.y.set_axis(index)
            raw = y.loc[part.X.index].set_axis(index)
            tr = part.X.index.isin(part.train)
            va = part.X.index.isin(part.valid)
            yield x.loc[tr], target.loc[tr], x.loc[va], target.loc[va], raw, raw

    use_cv = config.get("lgb_enable_param_search") and config.get("lgb_search_cv_folds") is not None
    X_final, y_final = fold.X, fold.y
    selected_features, implicit_blend_features = fold.selected, fold.implicit
    final_preprocess_cfg, training_window_audit = fold.preprocess, fold.audit
    final_train, valid_keys = fold.train, fold.valid

    if final_train.empty or len(final_train) < rolling["min_train_samples"]:
        logger.warning("Insufficient inner training samples after cleaning: %d", len(final_train))
        return pd.Series(dtype=float), {}

    inner_folds = None
    if valid_keys is not None:
        if valid_keys.empty:
            logger.warning("Empty original LightGBM validation fold after cleaning, skipping training")
            return pd.Series(dtype=float), {}
        inner_folds = (final_train, valid_keys)
    # Scoring and blending require returns from before clipping and ranking.
    scoring_returns = valid_returns.reindex(y_final.index)

    # =========================================================================
    # Qlib Adapter - Main Training Path
    # =========================================================================
    logger.info("=" * 60)
    logger.info("[LightGBM] 使用 Qlib 适配器模式")
    logger.info("=" * 60)
    
    try:
        # Prepare prediction period data
        predict_start, predict_end = prediction_bounds(
            factor_df, train_end, synthesizer.config["rolling_window"]["predict_window_days"],
        )
        
        # [FIX] Use factor_df directly - it's already T-1 aligned via shift(1) in process_raw_factor_df()
        # Previous code did an explicit T-1 lookup on already-shifted data, causing double T-1 shift (T-2 bug)
        # Now aligned with Lasso method behavior
        predict_mask = (factor_df.index.get_level_values("date") >= predict_start) & (
            factor_df.index.get_level_values("date") <= predict_end
        )
        predict_factors_raw = factor_df.loc[predict_mask]
        
        if predict_factors_raw.empty:
            logger.warning("[Qlib] 预测期无有效因子数据")
            return pd.Series(dtype=float), {}
        
        # [ALIGNED WITH LASSO] Select features FIRST, then apply pool filter
        # This matches lasso_method.py prediction pipeline order:
        #   1. Column selection (selected_features)
        #   2. Row filtering (_filter_by_pool_date_range)
        if selected_features:
            predict_factors_raw = predict_factors_raw[selected_features]
        
        if daily_pools and not predict_factors_raw.empty:
            valid_indices = _filter_by_pool_date_range(
                predict_factors_raw.index, daily_pools, logger
            )
            predict_factors_raw = predict_factors_raw.loc[valid_indices]
            
            if predict_factors_raw.empty:
                logger.warning("[Qlib] 动态池过滤后预测期无数据")
                return pd.Series(dtype=float), {}

        trade_index = predict_factors_raw.index
        raw_postprocess = config.get("postprocess_cs_standardize")
        may_standardize = blend_enabled if raw_postprocess is None else bool(raw_postprocess)
        if may_standardize:
            predict_factors_raw = signal_cross_section_sample(
                predict_factors_raw, raw_factor_df.attrs.get(SIGNAL_CROSS_SECTION_ATTR),
                list(predict_factors_raw.columns),
            )
        
        # =========================================================================
        # 预测期预处理：使用与训练期相同的预处理配置 final_preprocess_cfg
        # [ALIGNED WITH LASSO] Always preprocess if config exists (no standardize guard)
        # =========================================================================
        if isinstance(final_preprocess_cfg, dict) and final_preprocess_cfg:
            ordinary_features = (
                predict_factors_raw.drop(columns=implicit_blend_features)
                if implicit_blend_features else predict_factors_raw
            )
            predict_factors_processed = preprocess_synthesis_features(
                synthesizer, ordinary_features, final_preprocess_cfg, history=raw_factor_df,
            )
            if implicit_blend_features:
                predict_factors_processed[implicit_blend_features] = _preprocess_implicit_blend_features(
                    predict_factors_raw, implicit_blend_features, final_preprocess_cfg, raw_factor_df,
                )
                predict_factors_processed = predict_factors_processed.reindex(columns=predict_factors_raw.columns)
            logger.debug(f"[预测期预处理] 已对 {len(predict_factors_raw.columns)} 个因子执行预处理")
        else:
            predict_factors_processed = predict_factors_raw.copy()
        
        # [FIX] Feature interaction AFTER preprocessing to match training order
        # Training: Phase 2 preprocess -> Phase 4 select -> interaction
        # Prediction must follow: select -> preprocess -> interaction
        if config.get("feature_interaction", False):
            predict_factors_processed = _create_interaction_features(predict_factors_processed, config)
        
        # [ALIGNED WITH LASSO] Fill NaN with 0 (mean of z-scored data) to preserve all stocks
        # LASSO uses fillna(0.0) to ensure all pool stocks are present in predictions
        nan_mask = predict_factors_processed.isna().any(axis=1)
        nan_count = nan_mask.sum()
        
        if nan_count > 0:
            logger.info(
                "[Fill-NaN] 预测数据: %d 行含缺失值 (%.2f%%), 填充为 0 (均值) 以保留样本",
                nan_count, nan_count / len(predict_factors_processed) * 100
            )
            predict_factors = predict_factors_processed.fillna(0.0)
        else:
            predict_factors = predict_factors_processed
        
        if len(predict_factors) == 0:
            logger.warning("[Qlib] 预测期无有效数据")
            return pd.Series(dtype=float), {}
        
        # [ALIGNED WITH LASSO] Use Qlib adapter
        # Note: predict_factors already has the correct columns (selected_features + interaction)
        # Do NOT re-filter with selected_features here as that would drop interaction columns
        model_config = config
        if (config.get("lgb_enable_param_search") and not annualized_search
                and "_annualization_horizon" not in config and not _fixed_label(config, synthesizer.config)):
            # A bar rate alone cannot describe scheduled labels. Keep it for preprocessing only.
            model_config = {k: v for k, v in config.items() if k not in {"frequency", "periods_per_year"}}
        composite_series, model_info, model = _run_lightgbm_with_qlib_adapter(
            synthesizer=synthesizer,
            X_final=X_final,
            y_final=y_final,
            predict_factors=predict_factors,
            train_start=train_start,
            train_end=train_end,
            config=model_config,
            logger=logger,
            y_raw=scoring_returns,
            inner_folds=inner_folds,
            search_folds=search_folds() if use_cv else None,
        )
        if model is None and composite_series.empty and not model_info:
            return pd.Series(dtype=float), {}
        
        # Save model if output_dir is provided
        if output_dir and model is not None:
            import os
            model_filename = f"lgb_model_{train_end}.txt"
            model_path = os.path.join(output_dir, model_filename)
            try:
                model.save_model(model_path)
                model_info["model_path"] = model_path
                model_info["model_file"] = os.path.basename(model_path)
                logger.info(f"[LightGBM] 模型已保存: {model_path}")
            except Exception as e:
                logger.exception(f"[LightGBM] 保存模型失败: {e}")
                raise
        
        # [ALIGNED WITH LASSO] Compute dynamic/static blend ratio first so omitted
        # postprocess_cs_standardize defaults to True whenever blending is active.
        # Initialize blend info for model_info
        blend_info = {
            "static_blend_ratio": static_blend_ratio,
            "dynamic_blend_enabled": False,
            "blend_ratio_used": static_blend_ratio,
        }

        if blend_enabled:
            # Compute dynamic blend ratio if enabled
            if dynamic_blend_cfg.get("enabled", False):
                try:
                    # [ALIGNED WITH LASSO] Create DynamicBlendConfig with all fields
                    dyn_config = DynamicBlendConfig(
                        enabled=True,
                        base_ratio=dynamic_blend_cfg.get("base_ratio", 0.5),
                        max_delta=dynamic_blend_cfg.get("max_delta", 0.3),
                        bias=dynamic_blend_cfg.get("bias", 0.0),
                        lookback_window=dynamic_blend_cfg.get("lookback_window", 60),
                        use_icir=dynamic_blend_cfg.get("use_icir", False),
                        smoothing_scale=dynamic_blend_cfg.get("smoothing_scale", 0.1),
                        min_samples=dynamic_blend_cfg.get("min_samples", 20),
                        correlation_aware=dynamic_blend_cfg.get("correlation_aware", False),
                        shrinkage=dynamic_blend_cfg.get("shrinkage", 0.5),
                        topk_ic_pct=dynamic_blend_cfg.get("topk_ic_pct", 0.0),
                    )
                    if dyn_config.topk_ic_pct > 0:
                        blend_info["topk_ic_version"] = "configured_fraction_v2"

                    # For LightGBM, we compute IC using training data (continuous forward returns)
                    # and model predictions on training features.
                    if model is not None and hasattr(model, 'predict') and len(X_final) > 0:
                        try:
                            # Get in-sample predictions from LightGBM
                            ml_train_pred = _predict_lightgbm_in_sample(model, X_final)

                            # [ALIGNED WITH LASSO] Reuse _blend_with_original contract so the
                            # evaluated training prior matches actual prediction-time blending
                            # (preserving per-factor "none"/"rank"/"binning" and standardize=False).
                            prior_composite_train = _blend_with_original(
                                pd.Series(0.0, index=y_final.index, dtype=float),
                                factor_df.loc[train_mask],
                                blend_weights,
                                1.0,
                                logger,
                                daily_pools,
                                preprocess_config=final_preprocess_cfg,
                                standardize=standardize_flag,
                                history=raw_factor_df,
                            )

                            # Compute dynamic blend ratio against raw continuous forward returns
                            blend_result = compute_dynamic_blend_ratio(
                                ml_predictions=ml_train_pred,
                                prior_composite=prior_composite_train,
                                forward_returns=scoring_returns,
                                config=dyn_config,
                                logger=logger,
                            )
                            blend_info["sample_contract_version"] = blend_result.sample_contract_version
                            blend_info["diagnostic_version"] = blend_result.diagnostic_version

                            if blend_result.computation_successful:
                                blend_ratio = blend_result.blend_ratio
                                blend_info.update({
                                    "dynamic_blend_enabled": True,
                                    "blend_ratio_used": blend_ratio,
                                    "ml_ic": blend_result.ml_ic,
                                    "ml_ic_std": blend_result.ml_ic_std,
                                    "prior_ic": blend_result.prior_ic,
                                    "prior_ic_std": blend_result.prior_ic_std,
                                    "adjustment": blend_result.adjustment,
                                    "n_samples": blend_result.n_samples,
                                    "signal_correlation": blend_result.signal_correlation,
                                    "raw_optimal_ratio": blend_result.raw_optimal_ratio,
                                })
                            else:
                                logger.warning(
                                    "[DynamicBlend] Falling back to static ratio: %s",
                                    blend_result.fallback_reason
                                )
                                blend_ratio = static_blend_ratio
                        except Exception as e:
                            logger.exception(f"[DynamicBlend] Computation failed: {e}")
                            raise
                    else:
                        logger.warning("[DynamicBlend] Model not available, using static ratio")
                        blend_ratio = static_blend_ratio

                except Exception as e:
                    logger.exception(f"[DynamicBlend] Failed: {e}")
                    raise
            else:
                blend_ratio = static_blend_ratio
        else:
            blend_ratio = 0.0

        will_blend = bool(blend_ratio > 0 and blend_weights)
        postprocess_cs_standardize = (
            will_blend if raw_postprocess is None else bool(raw_postprocess)
        )

        # [ALIGNED WITH LASSO] Post-processing: cross-sectional standardization BEFORE blending
        # so return-scale O(0.01) predictions are not swamped by O(1.0) Z-scored factors.
        if postprocess_cs_standardize and not composite_series.empty:
            try:
                composite_series = composite_series.groupby(level="date").transform(
                    standardize_composite_scores
                )
                logger.info("[后处理] 应用截面标准化")
            except Exception as e:
                logger.exception("[后处理] 截面标准化失败: %s", e)
                raise

        composite_series = composite_series.loc[composite_series.index.isin(trade_index)]

        # [ALIGNED WITH LASSO] Blend with original factors AFTER standardization
        if will_blend:
            factors_for_blend = factor_df.loc[predict_mask]
            composite_series = _blend_with_original(
                composite_series,
                factors_for_blend,
                blend_weights,
                blend_ratio,
                logger,
                daily_pools,
                preprocess_config=final_preprocess_cfg,
                standardize=standardize_flag,
                history=raw_factor_df,
            )

        # Add blend info to model_info
        model_info["blend_info"] = blend_info

        # [ALIGNED WITH LASSO] Add model info with preprocessing config for bundle export
        # These fields are read by run_factor_synthesis.py for LightGBM bundle/index export.
        # Previously missing, causing bundle to have wrong defaults (standardize=False, etc.)
        model_info["blend_with_original_ratio"] = blend_info["blend_ratio_used"]
        model_info["blend_weights"] = blend_weights
        model_info["preprocess_config"] = final_preprocess_cfg
        if config.get("distribution_prefilter", {}).get("enabled", False):
            model_info["distribution_config_version"] = "sampling_controls_v2"
        model_info["standardize"] = standardize_flag
        model_info["standardization_method"] = final_preprocess_cfg
        direct_cs_features = [
            name for name in implicit_blend_features if final_preprocess_cfg[name] == "zscore"
        ]
        if direct_cs_features:
            model_info["direct_cs_features"] = direct_cs_features
        model_info["postprocess_cs_standardize"] = postprocess_cs_standardize
        model_info["training_window_audit"] = training_window_audit
        
        logger.info(
            "LightGBM训练完成 (%s), 最佳迭代: %s",
            config.get("objective", "regression"),
            model_info.get("best_iteration", 0),
        )
        
        sources = selected_market_inputs(raw_factor_df, set(selected_features).union(blend_weights or {}))
        if sources:
            model_info["market_factor_inputs"] = sources
        return composite_series, model_info
        
    except _EmptyBinnedFold:
        return pd.Series(dtype=float), {}
    except InsufficientSurvivingFactorsError:
        raise
    except Exception as e:
        logger.error("LightGBM训练失败: %s", e)
        import traceback
        logger.debug(traceback.format_exc())
        raise
