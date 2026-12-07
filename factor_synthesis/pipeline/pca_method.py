import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional, Sequence, Tuple, Unpack

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Core utilities
from factor_synthesis.core.feature_preprocessor import cross_sectional_standardize, strip_pandas_attrs
from .preprocessing import (
    MarketInputOptions, bind_synthesis_panel,
    preprocess_synthesis_features, selected_market_inputs, training_bounds,
)
from .lasso_method import _outer_prediction_index, _strict_label_exit_index

DEFAULT_PCA_COMPONENTS = 3


def align_pca_components(
    components: np.ndarray,
    feature_names: Sequence[str],
    prev_components: Optional[np.ndarray] = None,
    prev_feature_names: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Orient PCA loadings deterministically on window 0 and causally vs previous window."""
    aligned = np.array(components, dtype=float, copy=True)
    if aligned.ndim != 2 or aligned.size == 0:
        return aligned
    curr_features = list(feature_names)
    if len(curr_features) != aligned.shape[1]:
        raise ValueError("feature_names length must match components feature dimension")
    prev_arr = None if prev_components is None else np.asarray(prev_components, dtype=float)
    prev_index: Dict[str, int] = {}
    if prev_arr is not None and prev_arr.ndim == 2 and prev_arr.size > 0:
        if prev_feature_names is None:
            if prev_arr.shape[1] == aligned.shape[1]:
                prev_index = {f: i for i, f in enumerate(curr_features)}
        else:
            prev_feats = list(prev_feature_names)
            if len(prev_feats) != prev_arr.shape[1]:
                raise ValueError("prev_feature_names length must match prev_components feature dimension")
            prev_index = {f: i for i, f in enumerate(prev_feats)}

    for comp_idx, vec in enumerate(aligned):
        flip = False
        aligned_prev = False
        if prev_arr is not None and comp_idx < prev_arr.shape[0] and prev_index:
            shared = [(j, prev_index[f]) for j, f in enumerate(curr_features) if f in prev_index]
            if shared:
                ci, pi = zip(*shared)
                dot = float(np.dot(vec[list(ci)], prev_arr[comp_idx, list(pi)]))
                if dot != 0.0:
                    flip, aligned_prev = dot < 0.0, True
        if not aligned_prev and np.any(vec != 0.0):
            flip = bool(vec[int(np.argmax(np.abs(vec)))] < 0.0)
        if flip:
            aligned[comp_idx] = -vec
    return aligned


def run_pca_synthesis(
    synthesizer,
    factor_df: pd.DataFrame | None,
    forward_returns: pd.Series,
    train_start: str,
    train_end: str,
    config: dict,
    *,
    prev_components: Optional[Dict[str, Any]] = None,
    **market_inputs: Unpack[MarketInputOptions],
) -> Tuple[List[pd.Series], Dict]:
    """
    PCA-based factor synthesis, extracted from the original
    `FactorSynthesizer.pca_synthesis` method.
    """
    factor_df, config = bind_synthesis_panel(
        synthesizer, factor_df, config, market_inputs, forward_returns,
    )
    raw_factor_df = factor_df
    factor_df = strip_pandas_attrs(raw_factor_df)
    forward_returns = strip_pandas_attrs(forward_returns)
    logger = synthesizer.logger

    train_start_dt, train_end_dt = training_bounds(factor_df, train_start, train_end)

    train_mask = (factor_df.index.get_level_values("date") >= train_start_dt) & (
        factor_df.index.get_level_values("date") <= train_end_dt
    )

    train_factors = factor_df.loc[train_mask]

    if len(train_factors) == 0:
        logger.warning("训练期 %s 到 %s 无有效数据", train_start, train_end)
        return [], {}

    predict_index = _outer_prediction_index(
        synthesizer, factor_df, train_end_dt, None, logger
    )
    if len(predict_index) == 0:
        logger.warning("预测期无数据")
        return [], {}
    boundary = predict_index.get_level_values("date").min()
    train_factors = train_factors.loc[
        _strict_label_exit_index(train_factors.index, config, boundary)
    ]

    # Optional: factor pre-selection using forward returns
    if not forward_returns.empty:
        common_index = train_factors.index.intersection(forward_returns.index)
        X_filter = train_factors.loc[common_index]
        y_filter = forward_returns.loc[common_index]

        # Pre-selection based on IC/IR/t-stat (using pluggable strategy)
        from factor_synthesis.preselection import get_preselection_strategy
        
        pre_sel_cfg = config.get('pre_selection', {})
        if pre_sel_cfg.get('enabled', False):
            strategy_name = pre_sel_cfg.get('strategy', 'ic_ir')
            strategy = get_preselection_strategy(strategy_name, pre_sel_cfg, logger)
            selected_features = strategy.select(X_filter, y_filter)
        else:
            selected_features = list(X_filter.columns)
            
        if not selected_features:
            logger.warning("预筛选后无有效因子，跳过本窗口")
            return [], {}

        train_factors = train_factors[selected_features]
    else:
        selected_features = list(train_factors.columns)

    # Per-factor preprocessing (zscore / rank_zscore / rank)
    # Support both "preprocessing" (new) and "preprocess" (legacy) config keys
    preprocess_cfg = config.get("preprocessing", config.get("preprocess", {}))
    if isinstance(preprocess_cfg, dict) and preprocess_cfg:
        train_factors = preprocess_synthesis_features(synthesizer, train_factors, preprocess_cfg, history=raw_factor_df)

    train_factors = train_factors.fillna(0.0)

    # Standardization
    standardization_method = config.get("standardization_method", "global")
    scaler: Optional[StandardScaler] = None

    if standardization_method == "cross_sectional":
        logger.info("使用截面标准化 (Cross-Sectional Standardization)")
        X_scaled = cross_sectional_standardize(train_factors).values
    elif config.get("standardize", True):
        logger.info("使用全局时间序列标准化 (Global Standardization)")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(train_factors)
    else:
        X_scaled = train_factors.values

    raw_n_components = config.get("n_components")
    if raw_n_components is None:
        requested_n = DEFAULT_PCA_COMPONENTS
    elif (
        isinstance(raw_n_components, (bool, np.bool_))
        or not isinstance(raw_n_components, (int, np.integer))
        or int(raw_n_components) < 1
    ):
        raise ValueError(f"invalid PCA n_components: {raw_n_components!r}")
    else:
        requested_n = int(raw_n_components)
    n_components = min(requested_n, len(train_factors.columns))
    pca = PCA(n_components=n_components, random_state=42)

    try:
        pca.fit(X_scaled)
        prior_state = prev_components if prev_components is not None else config.get("_prev_pca_components")
        prior_components = None
        prior_features = None
        if isinstance(prior_state, dict):
            prior_components = prior_state.get("components")
            prior_features = prior_state.get("feature_names")
        elif prior_state is not None:
            prior_components = prior_state
        # Mutate pca.components_ before transform so loadings and predictions share the aligned sign.
        pca.components_ = align_pca_components(
            pca.components_,
            train_factors.columns.tolist(),
            prev_components=prior_components,
            prev_feature_names=prior_features,
        )

        predict_factors = factor_df.loc[predict_index]

        if selected_features:
            predict_factors = predict_factors[selected_features]

        if isinstance(preprocess_cfg, dict) and preprocess_cfg:
            predict_factors = preprocess_synthesis_features(
                synthesizer, predict_factors, preprocess_cfg, history=raw_factor_df,
            )

        predict_factors = predict_factors.fillna(0.0)

        if len(predict_factors) == 0:
            logger.warning("预测期无数据")
            return [], {}

        if standardization_method == "cross_sectional":
            X_predict_scaled = cross_sectional_standardize(
                predict_factors
            ).values
        elif scaler is not None:
            X_predict_scaled = scaler.transform(predict_factors)
        else:
            X_predict_scaled = predict_factors.values

        components = pca.transform(X_predict_scaled)

        component_series_list: List[pd.Series] = []
        for i in range(n_components):
            component_series = pd.Series(
                components[:, i],
                index=predict_factors.index,
                name=f"pca_component_{i+1}",
            )
            component_series_list.append(component_series)

        model_info: Dict = {
            "method": "pca",
            "label_isolation_version": "strict_label_exit_v2",
            "preprocessing_version": "shared_config_v2",
            "n_components": n_components,
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "cumulative_variance_ratio": np.cumsum(pca.explained_variance_ratio_).tolist(),
            "components": pca.components_.tolist(),
            "feature_names": train_factors.columns.tolist(),
            "train_start": train_start,
            "train_end": train_end,
            "n_train_samples": len(train_factors),
        }

        total_variance = float(sum(pca.explained_variance_ratio_))
        logger.info(
            "PCA降维完成，主成分数: %d，累计方差解释率: %.3f",
            n_components,
            total_variance,
        )
        sources = selected_market_inputs(raw_factor_df, model_info["feature_names"])
        if sources:
            model_info["market_factor_inputs"] = sources
        return component_series_list, model_info

    except Exception as e:
        logger.error("PCA降维失败: %s", e)
        raise


