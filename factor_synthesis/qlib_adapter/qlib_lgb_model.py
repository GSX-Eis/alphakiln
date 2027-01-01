# -*- coding: utf-8 -*-
"""
Qlib LightGBM模型包装器

封装Qlib的LGBModel，提供与现有接口兼容的调用方式。
支持自定义目标函数(IC Loss)和参数搜索(Top-K, Sharpe)。
"""

from collections.abc import Mapping
from itertools import product
from numbers import Integral, Real
from typing import Any, Dict, List, Optional, Tuple
import warnings
import pandas as pd
import numpy as np
import logging
import os
from copy import copy

try:
    import qlib
    from qlib.contrib.model.gbdt import LGBModel
    QLIB_LGB_AVAILABLE = True
except ImportError:
    QLIB_LGB_AVAILABLE = False
    LGBModel = None
    qlib = None

# Qlib initialization flag
_QLIB_INITIALIZED = False


def _ensure_qlib_initialized():
    """
    Ensure Qlib is initialized before using Qlib models.
    Uses a minimal configuration that doesn't require external data.
    """
    global _QLIB_INITIALIZED
    if _QLIB_INITIALIZED:
        return True
    
    if not QLIB_LGB_AVAILABLE or qlib is None:
        return False
    
    try:
        # Check if already initialized
        try:
            from qlib.config import C
            if C.registered:
                _QLIB_INITIALIZED = True
                return True
        except Exception:
            pass
        
        from utils.output_paths import qlib_tracking_config
        # Skip qlib's default StreamHandler dictConfig so it never binds a
        # transient test capture stream that raises ValueError on atexit flush.
        qlib.init(
            provider_uri="~/.qlib/qlib_data/cn_data",
            region="cn",
            exp_manager=qlib_tracking_config(),
            logging_config={},
        )
        _QLIB_INITIALIZED = True
        return True
    except Exception as e:
        # If init fails (e.g., no data), try with skip_if_fail
        try:
            # Use a dummy provider that won't fail
            import tempfile
            import os
            dummy_dir = os.path.join(tempfile.gettempdir(), "qlib_dummy_data")
            os.makedirs(dummy_dir, exist_ok=True)
            qlib.init(
                provider_uri=dummy_dir,
                region="cn",
                exp_manager=qlib_tracking_config(),
                logging_config={},
            )
            _QLIB_INITIALIZED = True
            return True
        except Exception:
            return False

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    lgb = None

from factor_synthesis.lgb_compat import lgb_eval_kwargs
from utils.config.schemas.synthesis import resolve_cv_options, validate_synthesis_options
from .data_converter import FactorPilotDataset
from .panel_purged_kfold import LabelIsolationError, PanelPurgedKFold, resolve_label_exit_dates
from .custom_objectives import QlibCustomObjectives
from .cv_metrics import ANNUALIZED_METRICS, CVMetricEvaluator, RETURN_METRICS, aligned_returns, label_annualization


RANKING_OBJECTIVES = {"lambdarank", "rank_xendcg"}
SHARPE_OBJECTIVES = {"sharpe_surrogate", "topk_sharpe"}


def _resolve_lgb_random_state(cfg: Mapping[str, Any], default: int = 42) -> int:
    """Resolve LightGBM seed consistently: lgb_random_state -> random_state -> default."""
    lgb_seed = cfg.get("lgb_random_state")
    generic_seed = cfg.get("random_state")
    for key, val in (("lgb_random_state", lgb_seed), ("random_state", generic_seed)):
        if val is not None and (isinstance(val, bool) or not isinstance(val, Integral)):
            raise ValueError(f"{key} must be an integer, got {val!r}")
    if lgb_seed is not None and generic_seed is not None and int(lgb_seed) != int(generic_seed):
        raise ValueError(
            f"Conflicting LightGBM random seeds: lgb_random_state={int(lgb_seed)} "
            f"!= random_state={int(generic_seed)}"
        )
    if lgb_seed is not None:
        return int(lgb_seed)
    if generic_seed is not None:
        return int(generic_seed)
    return int(default)


def _resolve_lgb_bagging_freq(cfg: Mapping[str, Any], default: int = 5) -> int:
    """Resolve LightGBM bagging_freq identically for Qlib and Native backends."""
    val = cfg.get("lgb_bagging_freq")
    if val is None:
        return int(default)
    if isinstance(val, bool) or not isinstance(val, Integral) or val < 0:
        raise ValueError(f"lgb_bagging_freq must be a nonnegative integer, got {val!r}")
    return int(val)


def validate_search_config(config: dict) -> None:
    validate_synthesis_options(dict(config, method="lightgbm"))
    _resolve_lgb_random_state(config)
    _resolve_lgb_bagging_freq(config)
    enabled = config.get("lgb_enable_param_search", False)
    if not isinstance(enabled, bool):
        raise ValueError("lgb_enable_param_search must be boolean")
    if not enabled:
        return
    if config.get("lgb_backend", "native") != "native":
        raise ValueError("lgb_backend must be native for parameter search")
    for key, minimum in (("lgb_search_cv_folds", 2), ("lgb_search_n_candidates", 1)):
        value = config.get(key, minimum)
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    gap = config.get("lgb_max_overfitting_gap")
    if gap is not None and (isinstance(gap, bool) or not isinstance(gap, Real)
                            or not np.isfinite(gap) or gap < 0):
        raise ValueError("lgb_max_overfitting_gap must be nonnegative and finite")
    for key, kind, minimum in (("lgb_lr_grid", Real, 0), ("lgb_num_leaves_grid", Integral, 1),
                               ("lgb_max_depth_grid", Integral, 0)):
        if key not in config:
            continue
        grid = config[key]
        if not isinstance(grid, (list, tuple)) or not grid or any(
            isinstance(n, bool) or not isinstance(n, kind) or not np.isfinite(n)
            or (n <= minimum and not (key == "lgb_max_depth_grid" and n == -1)) for n in grid
        ):
            raise ValueError(f"Invalid {key}")


def search_splits(index, config):
    """Only the outer fit prefix (never the early-stopping set) can enter CV."""
    exits = resolve_label_exit_dates(
        index, config.get("_label_exit_dates"),
        trading_calendar=config.get("_label_trading_calendar"),
        label_period=config.get("_label_effective_period"),
        calendar_source=config.get("_label_calendar_source"),
    )
    splitter = PanelPurgedKFold(n_splits=config["lgb_search_cv_folds"])
    for train, valid in splitter.split(index, groups=index.get_level_values(0), label_exit_dates=exits):
        yield index[train], index[valid]


def _monotone_constraints(constraints, features: List[str], declared: List[str]) -> List[int]:
    """Bind named constraints after selection. Positional lists use final column order."""
    if not features or len(set(features)) != len(features):
        raise ValueError("monotone_constraints require unique final feature names")
    if isinstance(constraints, dict):
        unknown = set(constraints).difference(features, declared)
        if unknown:
            raise ValueError(f"monotone_constraints contain unknown features: {unknown}")
        values = constraints.values()
    elif isinstance(constraints, (list, tuple)) and len(constraints) == len(features):
        values = constraints
    else:
        raise ValueError("monotone_constraints require a mapping or one direction per final feature")
    if any(isinstance(v, bool) or not isinstance(v, Integral) or v not in (-1, 0, 1) for v in values):
        raise ValueError("monotone_constraints directions must be integers in {-1, 0, 1}")
    if isinstance(constraints, dict):
        return [int(constraints.get(name, 0)) for name in features]
    return list(map(int, constraints))


class QlibLGBWrapper:
    """
    Qlib LightGBM模型包装器
    
    封装Qlib的LGBModel或原生lightgbm，提供统一接口。
    支持:
    - 自定义目标函数 (Pearson IC, Cross-Sectional IC)
    - 参数搜索 (基于Top-K, IC, Sharpe等指标)
    """
    
    def __init__(self, config: dict, logger: Optional[logging.Logger] = None):
        """
        初始化模型
        
        Args:
            config: dict, 来自 synthesis_config (如 "lightgbm_comprehensive")
                - lgb_learning_rate: float
                - lgb_max_depth: int
                - lgb_num_leaves: int
                - lgb_reg_alpha: float
                - lgb_reg_lambda: float
                - lgb_n_estimators: int
                - objective: str ("regression", "lambdarank", or "rank_xendcg")
                - lgb_custom_objective: str ("pearson_ic", "cross_sectional_ic", None)
                - lgb_param_search_metric: str ("topk_return", "ic", "sharpe", "topk_sharpe")
                - lgb_enable_param_search: bool
                - 等等...
                
            logger: logging.Logger
        """
        validate_search_config(config)
        self.config = dict(config)
        if "lgb_param_search_top_k" in self.config:
            self.config["top_k_size"] = self.config.pop("lgb_param_search_top_k")
        self.logger = logger or logging.getLogger(__name__)
        self.model = None
        self.qlib_model: Optional[LGBModel] = None
        self.feature_names: List[str] = []
        self._is_ranking = config.get('objective', 'regression') in RANKING_OBJECTIVES

        # Custom objective handling
        self.custom_objective_name = config.get('lgb_custom_objective', None)
        if isinstance(self.custom_objective_name, bool) and self.custom_objective_name:
            self.custom_objective_name = "pearson_ic"
        
        if self._is_ranking and self.custom_objective_name:
            raise ValueError("A custom objective cannot be combined with a ranking objective")

        self.enable_param_search = config.get('lgb_enable_param_search', False)
        self.param_search_metric = config.get('lgb_param_search_metric', 'mse')
        
    def _map_config_to_qlib_params(self) -> dict:
        """
        将现有配置映射到Qlib LGBModel参数
        
        配置映射表:
            lgb_learning_rate -> learning_rate
            lgb_max_depth -> max_depth
            lgb_num_leaves -> num_leaves
            lgb_reg_alpha -> lambda_l1
            lgb_reg_lambda -> lambda_l2
            lgb_feature_fraction -> colsample_bytree
            lgb_bagging_fraction -> subsample
            lgb_n_estimators -> num_boost_round
            lgb_bagging_freq -> bagging_freq (explicit only)
            lgb_min_child_samples -> min_child_samples (explicit only)
            lgb_random_state -> random_state (explicit only)
        """
        cfg = self.config
        
        # 目标函数映射
        objective = cfg.get('objective', 'regression')
        loss = 'mse' if objective == 'regression' else 'mse'
        
        params = {
            'loss': loss,
            'learning_rate': cfg.get('lgb_learning_rate', 0.01),
            'max_depth': cfg.get('lgb_max_depth', 3),
            'num_leaves': cfg.get('lgb_num_leaves', 7),
            'lambda_l1': cfg.get('lgb_reg_alpha', 0.1),
            'lambda_l2': cfg.get('lgb_reg_lambda', 0.1),
            'colsample_bytree': cfg.get('lgb_feature_fraction', 0.8),
            'subsample': cfg.get('lgb_bagging_fraction', 0.8),
            'bagging_freq': _resolve_lgb_bagging_freq(cfg),
            'num_boost_round': cfg.get('lgb_n_estimators', 200),
            'random_state': _resolve_lgb_random_state(cfg),
            'num_threads': cfg.get('lgb_n_jobs', -1),
            'early_stopping_rounds': cfg.get('lgb_early_stopping_rounds', 50),
        }
        
        if 'lgb_min_child_samples' in cfg and cfg['lgb_min_child_samples'] is not None:
            params['min_child_samples'] = cfg['lgb_min_child_samples']

        # 移除None值
        params = {k: v for k, v in params.items() if v is not None}
        
        return params
    
    def _map_config_to_native_params(self) -> dict:
        """
        将现有配置映射到原生LightGBM参数
        """
        cfg = self.config
        
        objective = cfg.get('objective', 'regression')
        
        metric = cfg.get("metric", "ndcg" if self._is_ranking else "rmse")
        if objective in ("regression_l1", "l1"):
            metric = "mae"
        if self.custom_objective_name in SHARPE_OBJECTIVES:
            metric = "None"  # Early stopping uses only the custom evaluation function.

        params = {
            'objective': self.custom_objective_name or objective,
            'metric': metric,
            'learning_rate': cfg.get('lgb_learning_rate', 0.01),
            'max_depth': cfg.get('lgb_max_depth', 3),
            'num_leaves': cfg.get('lgb_num_leaves', 7),
            'reg_alpha': cfg.get('lgb_reg_alpha', 0.1),
            'reg_lambda': cfg.get('lgb_reg_lambda', 0.1),
            'feature_fraction': cfg.get('lgb_feature_fraction', 0.8),
            'bagging_fraction': cfg.get('lgb_bagging_fraction', 0.8),
            'bagging_freq': _resolve_lgb_bagging_freq(cfg),
            'min_child_samples': cfg.get('lgb_min_child_samples', 20),
            'n_estimators': cfg.get('lgb_n_estimators', 200),
            'random_state': _resolve_lgb_random_state(cfg),
            'n_jobs': cfg.get('lgb_n_jobs', -1),
            'verbose': -1,
        }
        
        linear = cfg.get("linear_tree")
        if linear is not None:
            if not isinstance(linear, bool):
                raise ValueError("linear_tree must be a boolean")
            params["linear_tree"] = linear
        constraints = cfg.get("monotone_constraints")
        if constraints is not None:
            directions = _monotone_constraints(
                constraints, self.feature_names, cfg.get("_training_factor_names") or []
            )
            params["monotone_constraints"] = directions
            if linear and any(directions):
                warnings.warn(
                    "With linear_tree=True monotone constraints apply to splits, "
                    "not to the fitted models in linear leaves.",
                    UserWarning, stacklevel=3,
                )

        # Ranking specific
        if objective in RANKING_OBJECTIVES:
            params['eval_at'] = cfg.get('ndcg_eval_at', [1, 3, 5])
            params['label_gain'] = [0, 1, 3, 7, 15]
        
        return params
    
    def _generate_param_grid(self, n_samples: int, n_features: int) -> List[Dict]:
        """
        Generate adaptive parameter grid for search
        """
        cfg = self.config
        is_small_sample = n_samples < 3000
        
        if is_small_sample:
            max_depths = [2, 3]
            num_leaves_options = [3, 7]
            learning_rates = [0.005, 0.01]
        else:
            max_depths = [3, 4]
            num_leaves_options = [7, 15]
            learning_rates = [0.01, 0.05]
        
        # Override from config if provided
        max_depths = cfg.get('lgb_max_depth_grid', max_depths)
        num_leaves_options = cfg.get('lgb_num_leaves_grid', num_leaves_options)
        learning_rates = cfg.get('lgb_lr_grid', learning_rates)
        
        base = self._map_config_to_native_params()
        children = cfg.get("lgb_min_child_samples_grid")
        if children is None:
            children = [base["min_child_samples"]]
        if not isinstance(children, (list, tuple)) or not children or any(
            isinstance(n, bool) or not isinstance(n, Integral) or n < 0 for n in children
        ):
            raise ValueError("lgb_min_child_samples_grid requires nonnegative integers")

        # Put child sizes first so budgeted strides still cover distinct sizes.
        param_grid = [
            dict(base, min_child_samples=int(n), learning_rate=lr, max_depth=depth, num_leaves=leaves)
            for n, lr, depth, leaves in product(children, learning_rates, max_depths, num_leaves_options)
        ]
        max_candidates = cfg.get('lgb_search_n_candidates', 12)
        if len(param_grid) > max_candidates:
            step = len(param_grid) / max_candidates
            param_grid = [param_grid[int(i * step)] for i in range(max_candidates)]
        
        return param_grid
    
    def _run_param_search(self, folds, n_samples, final_weights) -> Tuple[Dict, Dict]:
        """Evaluate a fixed budget on every fold. Keep only complete candidates."""
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM not available")
        from factor_synthesis.pipeline.sample_weighting import training_weights

        param_grid = self._generate_param_grid(n_samples, len(self.feature_names))
        metric = self.param_search_metric
        evaluator = CVMetricEvaluator(
            metric, self.config, self.logger, n_trials=len(param_grid)
        )

        def score(model, X, truth):
            pred = model.predict(X.values)
            return evaluator.evaluate(
                pred, truth, X.index.get_level_values("datetime"), X.index.get_level_values("instrument"),
            )

        max_gap = self.config.get("lgb_max_overfitting_gap")
        if max_gap is None:
            max_gap = 0.0 if metric in ("top_k", "topk_return") else 0.1

        annualization = {}
        if metric in ANNUALIZED_METRICS:
            annualization = label_annualization(self.config)
        scores = [[] for _ in param_grid]
        n_folds = self.config.get("lgb_search_cv_folds", 1)
        for X_train, y_train, X_valid, y_valid, raw, returns in folds:
            weights = final_weights if n_folds == 1 else training_weights(X_train, raw, self.config, self.logger)
            if metric in RETURN_METRICS:
                train_truth = aligned_returns(returns, X_train.index)
                valid_truth = aligned_returns(returns, X_valid.index)
            else:
                train_truth, valid_truth = y_train.values, y_valid.values

            trial = copy(self)
            trial.feature_names = list(X_train.columns)
            constraints = self.config.get("monotone_constraints")
            fold_grid = param_grid
            if constraints is not None and trial.feature_names != self.feature_names:
                if not isinstance(constraints, dict):
                    constraints = dict(zip(self.feature_names, param_grid[0]["monotone_constraints"]))
                    if set(trial.feature_names).difference(constraints):
                        raise ValueError("Use named monotone_constraints for different fold features")
                # The validated final columns include interactions absent from earlier folds.
                declared = self.config.get("_training_factor_names") or []
                directions = _monotone_constraints(constraints, trial.feature_names, [*declared, *self.feature_names])
                fold_grid = [dict(p, monotone_constraints=directions) for p in param_grid]
            for params, history in zip(fold_grid, scores):
                fit_kwargs = {"params": params}
                if self.custom_objective_name in SHARPE_OBJECTIVES and returns is not None:
                    fit_kwargs["raw_returns"] = returns
                trial._fit_with_native(
                    X_train, y_train, X_valid, y_valid, weights, **fit_kwargs
                )
                val = score(trial.model, X_valid, valid_truth)
                train = score(trial.model, X_train, train_truth)
                gap = train - val
                final = val - 0.5 * max(0, gap - max_gap)
                history.append((val, train, gap, final))

        results = []
        for params, history in zip(param_grid, scores):
            if len(history) != n_folds:
                raise LabelIsolationError(f"Expected {n_folds} LightGBM search folds, got {len(history)}")
            if not np.isfinite(history).all():
                continue
            means = np.mean(history, axis=0)
            if np.isfinite(means).all():
                results.append({
                    "params": params, "val_score": float(means[0]), "train_score": float(means[1]),
                    "gap": float(means[2]), "final_score": float(means[3]),
                    "fold_scores": [float(row[0]) for row in history],
                })

        if not results:
            raise ValueError(
                "LightGBM parameter search has no candidate with finite train/validation/final scores"
            )

        # Sort results
        results.sort(key=lambda x: x['final_score'], reverse=True)
        
        search_info = {
            'n_folds': n_folds,
            'n_candidates': len(param_grid),
            'n_evaluated': len(results),
            'best_final_score': results[0]['final_score'],
            'best_val_score': results[0]['val_score'],
            'lgb_max_overfitting_gap': float(max_gap),
            'top_k_size': resolve_cv_options(self.config)[0],
            **annualization,
            'best_train_score': results[0]['train_score'],
            'metric': self.param_search_metric,
            'top3_results': results[:3],
        }
        
        self.logger.info(
            "[QlibLGBWrapper] Best final score=%.4f", search_info["best_final_score"]
        )
        
        return results[0]['params'], search_info
        
    def fit(
        self,
        dataset: FactorPilotDataset,
        sample_weight: Optional[np.ndarray] = None,
        *,
        search_folds=None,
    ) -> dict:
        """
        训练模型
        
        Args:
            dataset: FactorPilotDataset, 由DataConverter.create_dataset_from_factors创建
            search_folds: Pipeline folds with independently prepared targets and keyed raw returns.
            
        Returns:
            model_info: dict
                - method: str = "lightgbm"
                - objective: str
                - feature_importance: Dict[str, float]
                - best_iteration: int
                - n_features: int
                - train_score: float
                - feature_names: List[str]
        """
        if sample_weight is not None:
            raise ValueError("Configure fold weights instead of passing positional sample_weight")
        self.logger.info("[QlibLGBWrapper] 开始训练模型...")
        
        # 准备训练和验证数据
        df_train = dataset.prepare("train", col_set=["feature", "label"])
        df_valid = dataset.prepare("valid", col_set=["feature", "label"])
        
        # Apply the exact eligible keys before weights, search or any backend fit.
        # Qlib prepares the dataset again, so filtering only local arrays is unsafe.
        exits = resolve_label_exit_dates(
            df_train.index, self.config.get("_label_exit_dates"),
            trading_calendar=self.config.get("_label_trading_calendar"),
            label_period=self.config.get("_label_effective_period"),
            calendar_source=self.config.get("_label_calendar_source"),
        )
        valid_dates = pd.DatetimeIndex(df_valid.index.get_level_values(0))
        if valid_dates.tz is None:
            valid_dates = valid_dates.normalize()
        if not len(valid_dates) or valid_dates.hasnans or str(valid_dates.tz) not in ("None", "UTC"):
            raise LabelIsolationError("LightGBM validation requires valid nonempty dates")
        eligible = exits < valid_dates.min()
        if not eligible.any():
            raise LabelIsolationError("LightGBM has no training labels exiting before validation")
        train_labels = df_train["label"].to_numpy(dtype=float, na_value=np.nan)
        valid_labels = df_valid["label"].to_numpy(dtype=float, na_value=np.nan)
        train_ok = eligible.to_numpy() & np.isfinite(train_labels).reshape(len(df_train), -1).all(axis=1)
        valid_ok = np.isfinite(valid_labels).reshape(len(df_valid), -1).all(axis=1)
        if not train_ok.any() or not valid_ok.any():
            raise ValueError("LightGBM requires finite labels in both training and validation")
        if not train_ok.all() or not valid_ok.all():
            rejected_keys = df_train.index[~train_ok].append(df_valid.index[~valid_ok])
            dataset = copy(dataset)
            dataset.feature_df = dataset.feature_df.loc[
                ~dataset.feature_df.index.isin(rejected_keys)
            ]
            dataset._segment_cache = {}
            df_train, df_valid = dataset.prepare(["train", "valid"], col_set=["feature", "label"])

        X_train = df_train["feature"]
        y_train = df_train["label"]
        X_valid = df_valid["feature"]
        y_valid = df_valid["label"]
        
        # 处理标签维度
        if isinstance(y_train, pd.DataFrame):
            y_train = y_train.iloc[:, 0]
        if isinstance(y_valid, pd.DataFrame):
            y_valid = y_valid.iloc[:, 0]
        
        self.feature_names = list(X_train.columns)
        
        self.logger.info(
            f"[QlibLGBWrapper] 训练数据: {len(X_train)} 样本, {len(self.feature_names)} 特征"
        )
        
        from factor_synthesis.pipeline.sample_weighting import training_weights

        raw_ret = getattr(dataset, "raw_returns", None)
        scoring = getattr(dataset, "scoring_returns", raw_ret)
        # Standalone regression datasets may supply untransformed returns as labels.
        weight_returns = raw_ret
        if raw_ret is None and not self._is_ranking and not any(self.config.get(key) for key in (
            "target_cs_rank", "target_cs_demean", "target_cs_standardize", "target_winsorize",
        )):
            weight_returns = y_train
        sample_weight = training_weights(X_train, weight_returns, self.config, self.logger)

        if self.enable_param_search:
            if search_folds is not None:
                folds = search_folds
            elif self.config.get("lgb_search_cv_folds") is not None:
                # Standalone datasets supply ready-to-fit features and targets.
                folds = (
                    (X_train.loc[t], y_train.loc[t], X_train.loc[v], y_train.loc[v], weight_returns, scoring)
                    for t, v in search_splits(X_train.index, self.config)
                )
            else:
                folds = [(X_train, y_train, X_valid, y_valid, weight_returns, scoring)]
            best_params, search_info = self._run_param_search(folds, len(X_train), sample_weight)
            refit_kwargs = {"params": best_params}
            if self.custom_objective_name in SHARPE_OBJECTIVES and scoring is not None:
                refit_kwargs["raw_returns"] = scoring
            model_info = self._fit_with_native(
                X_train, y_train, X_valid, y_valid, sample_weight, **refit_kwargs
            )
            model_info["param_search_info"] = search_info
            return model_info

        linear = self.config.get("linear_tree")
        if (QLIB_LGB_AVAILABLE and not self.custom_objective_name
                and self.config.get("objective", "regression") == "regression"
                and (linear is None or linear is False)
                and self.config.get("monotone_constraints") is None
                and _ensure_qlib_initialized()):
            keyed_weight = (None if sample_weight is None else
                            pd.Series(sample_weight, index=X_train.index))
            return self._fit_with_qlib(dataset, keyed_weight)
        native_kwargs = {}
        if self.custom_objective_name in SHARPE_OBJECTIVES and scoring is not None:
            native_kwargs["raw_returns"] = scoring
        return self._fit_with_native(
            X_train, y_train, X_valid, y_valid, sample_weight, **native_kwargs
        )

    def _annotate_degenerate_model(
        self,
        model_info: dict,
        predictor,
        booster,
        X_valid: Optional[pd.DataFrame] = None,
    ) -> None:
        """Detect degenerate zero-split / single-leaf / constant models (D1=B: warn & tag, never raise)."""
        feature_importance = model_info.get("feature_importance") or {}
        total_importance = sum(float(v) for v in feature_importance.values())
        is_degenerate = not feature_importance or total_importance <= 0.0
        if not is_degenerate and booster is not None:
            if hasattr(booster, "num_trees") and booster.num_trees() <= 0:
                is_degenerate = True
            elif hasattr(booster, "feature_importance"):
                split_imp = booster.feature_importance(importance_type="split")
                if len(split_imp) == 0 or float(np.sum(split_imp)) <= 0.0:
                    is_degenerate = True
        if not is_degenerate and predictor is not None and X_valid is not None and len(X_valid) >= 2:
            if hasattr(predictor, "predict"):
                preds = np.asarray(predictor.predict(X_valid.values), dtype=float).reshape(-1)
                if len(preds) >= 2 and (not np.isfinite(preds).all() or np.all(preds == preds[0])):
                    is_degenerate = True
        model_info["degenerate_model"] = bool(is_degenerate)
        if is_degenerate:
            self.logger.warning(
                "[QlibLGBWrapper] Degenerate LightGBM model detected "
                "(objective=%s, best_iteration=%s, total_importance=%.4f); "
                "continuing without raising (D1=B).",
                model_info.get("objective"),
                model_info.get("best_iteration"),
                total_importance,
            )

    def _fit_with_custom_objective(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_valid: pd.DataFrame,
        y_valid: pd.Series,
        sample_weight: Optional[np.ndarray] = None,
        *,
        params: Optional[dict] = None,
        raw_returns: Optional[pd.Series] = None,
    ) -> dict:
        """使用自定义目标函数训练 (Pearson IC Loss / Sharpe Surrogate Loss)"""
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM未安装")
        
        self.logger.info(
            f"[QlibLGBWrapper] 使用自定义目标函数: {self.custom_objective_name}"
        )
        
        # Get custom objective function
        objective_fn = QlibCustomObjectives.get_lgb_objective(self.custom_objective_name)

        # This wrapper does not supply a nonconstant init_score. IC callbacks
        # return zero gradients at its constant initial predictions.
        if self.custom_objective_name in {'pearson_ic', 'global_ic', 'cross_sectional_ic'}:
            raise ValueError(
                "IC training cannot start from constant predictions. "
                "Set lgb_custom_objective=None to use the configured standard objective; "
                "nonconstant initialization is not supported by this wrapper."
            )
        
        # Select appropriate eval metric based on objective type
        # Sharpe objectives use sharpe eval metric, others use IC
        if self.custom_objective_name in SHARPE_OBJECTIVES:
            annualization = label_annualization(self.config)
            eval_metric_fn = QlibCustomObjectives.get_lgb_eval_metric(
                "sharpe", periods_per_year=annualization["periods_per_year"],
                target_period=annualization["target_period"],
            )
            self.logger.info("[QlibLGBWrapper] 使用 Sharpe 评估指标")
        else:
            eval_metric_fn = QlibCustomObjectives.get_lgb_eval_metric('ic')
        
        # Prepare params
        if params is None:
            params = self._map_config_to_native_params()
        fit_options = {}
        early_rounds = self.config.get('lgb_early_stopping_rounds')
        if early_rounds is not None and early_rounds > 0:
            fit_options['callbacks'] = [lgb.early_stopping(early_rounds, first_metric_only=True)]
        
        if self.custom_objective_name in SHARPE_OBJECTIVES:
            # Use native lgb.train() API for access to groups
            # Group sizes are date-sorted; rows must follow the same order.
            # Keep each date's existing order and align labels/weights by position.
            train_order = np.argsort(X_train.index.get_level_values('datetime'), kind='stable')
            valid_order = np.argsort(X_valid.index.get_level_values('datetime'), kind='stable')
            X_train, y_train = X_train.iloc[train_order], y_train.iloc[train_order]
            X_valid, y_valid = X_valid.iloc[valid_order], y_valid.iloc[valid_order]
            if sample_weight is not None:
                sample_weight = np.asarray(sample_weight)[train_order]
            groups = X_train.groupby(level='datetime').size().values
            
            dtrain = lgb.Dataset(
                X_train.values, 
                label=y_train.values,
                group=groups,
                weight=sample_weight
            )
            if raw_returns is not None:
                valid_labels = aligned_returns(raw_returns, X_valid.index)
                valid_ok = np.isfinite(valid_labels)
                if not valid_ok.all():
                    if not valid_ok.any():
                        raise ValueError("Sharpe early stopping requires finite raw_returns on validation")
                    X_valid = X_valid.loc[valid_ok]
                    valid_labels = valid_labels[valid_ok]
            else:
                valid_labels = y_valid.values
            dvalid = lgb.Dataset(
                X_valid.values,
                label=valid_labels,
                group=X_valid.groupby(level='datetime').size().values,
            )
            
            # Native LightGBM 4 accepts the objective directly in the parameter map.
            lgb_params = dict(params, objective=objective_fn)
            rounds = lgb_params.pop("n_estimators")
            self.model = lgb.train(
                lgb_params, dtrain, num_boost_round=rounds,
                valid_sets=[dvalid], valid_names=["valid"], feval=eval_metric_fn, **fit_options,
            )

            feature_importance = dict(zip(
                self.feature_names,
                self.model.feature_importance().astype(float)
            ))
            best_iteration = self.model.best_iteration or self.model.num_trees()
            train_score = 0.0  # Not easily available for native API
            
        else:
            # Use sklearn API for global IC (no groups needed)
            self.model = lgb.LGBMRegressor(**dict(params, objective=objective_fn))
            
            fit_kwargs = {
                'X': X_train.values,
                'y': y_train.values,
                **lgb_eval_kwargs(self.model, X_valid.values, y_valid.values),
                'eval_names': ['valid'],
                'eval_metric': eval_metric_fn,
            }
            if sample_weight is not None:
                fit_kwargs['sample_weight'] = sample_weight
            
            self.model.fit(**fit_kwargs, **fit_options)
            
            feature_importance = {
                name: float(imp)
                for name, imp in zip(self.feature_names, self.model.feature_importances_)
            }
            booster = getattr(self.model, 'booster_', None)
            best_iteration = (
                getattr(self.model, 'best_iteration_', 0)
                or (booster.num_trees() if booster is not None else self.model.n_estimators)
            )
            train_score = 0.0  # Custom objective, score not meaningful
        
        model_info = {
            'method': 'lightgbm',
            'objective': self.custom_objective_name,
            'custom_objective': True,
            'feature_importance': feature_importance,
            'best_iteration': int(best_iteration),
            'n_features': len(self.feature_names),
            'train_score': train_score,
            'feature_names': self.feature_names,
            'lgb_params': params,
        }
        booster = getattr(self.model, 'booster_', self.model)
        self._annotate_degenerate_model(model_info, self.model, booster, X_valid)
        
        self.logger.info(
            f"[QlibLGBWrapper] 自定义目标训练完成, best_iteration={best_iteration}"
        )
        
        return model_info
    
    def _fit_with_qlib(
        self,
        dataset: FactorPilotDataset,
        sample_weight: Optional[pd.Series] = None,
    ) -> dict:
        """使用Qlib LGBModel训练"""
        params = self._map_config_to_qlib_params()
        
        self.logger.info(f"[QlibLGBWrapper] 使用Qlib LGBModel, params: {params}")
        
        self.qlib_model = LGBModel(**params)
        if sample_weight is None:
            self.qlib_model.fit(dataset)
        else:
            from qlib.data.dataset.weight import Reweighter

            valid_index = dataset.prepare("valid", col_set=["feature", "label"]).index
            if not sample_weight.index.is_unique or not valid_index.is_unique:
                raise ValueError("Qlib sample weights require unique sample keys")
            if (len(valid_index) == len(sample_weight)
                    and valid_index.isin(sample_weight.index).all()):
                raise ValueError("Qlib weighted train and validation keys must be distinguishable")

            class TrainingReweighter(Reweighter):
                def __init__(self):
                    pass

                def reweight(self, data):
                    # Qlib asks the same reweighter for train and valid. Preserve
                    # unweighted validation; align training by full sample keys.
                    if len(data) == len(valid_index) and data.index.isin(valid_index).all():
                        return None
                    if not data.index.is_unique or not data.index.isin(sample_weight.index).all():
                        raise ValueError("Qlib training keys are missing from sample weights")
                    return sample_weight.reindex(data.index).to_numpy()

            self.qlib_model.fit(dataset, reweighter=TrainingReweighter())
        
        # 提取模型信息
        booster = getattr(self.qlib_model, 'model', None)
        
        feature_importance = {}
        best_iteration = 0
        
        if booster is not None:
            importance = booster.feature_importance()
            feature_importance = {
                name: float(imp) 
                for name, imp in zip(self.feature_names, importance)
            }
            best_iteration = getattr(booster, 'best_iteration', 0) or booster.num_trees()
        
        model_info = {
            'method': 'lightgbm',
            'objective': self.config.get('objective', 'regression'),
            'feature_importance': feature_importance,
            'best_iteration': int(best_iteration),
            'n_features': len(self.feature_names),
            'train_score': 0.0,
            'feature_names': self.feature_names,
            'lgb_params': params,
        }
        X_valid = None
        if booster is not None:
            df_valid = dataset.prepare("valid", col_set="feature")
            X_valid = df_valid if isinstance(df_valid, pd.DataFrame) else df_valid["feature"]
        self._annotate_degenerate_model(model_info, booster, booster, X_valid)
        
        self.logger.info(
            f"[QlibLGBWrapper] Qlib训练完成, best_iteration={best_iteration}"
        )
        
        return model_info
    
    def _fit_with_native(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_valid: pd.DataFrame,
        y_valid: pd.Series,
        sample_weight: Optional[np.ndarray] = None,
        *,
        params: Optional[dict] = None,
        raw_returns: Optional[pd.Series] = None,
    ) -> dict:
        """Fit one candidate or the final native estimator with identical semantics."""
        if self.custom_objective_name:
            return self._fit_with_custom_objective(
                X_train, y_train, X_valid, y_valid, sample_weight,
                params=params, raw_returns=raw_returns,
            )
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM未安装")
        
        if params is None:
            params = self._map_config_to_native_params()
        fit_options = {}
        early_rounds = self.config.get('lgb_early_stopping_rounds')
        if early_rounds is not None and early_rounds > 0:
            fit_options['callbacks'] = [lgb.early_stopping(early_rounds, first_metric_only=True)]
        
        self.logger.info(f"[QlibLGBWrapper] 使用原生LightGBM, objective={params.get('objective')}")
        
        if self._is_ranking:
            train_order = np.argsort(X_train.index.get_level_values('datetime'), kind='stable')
            valid_order = np.argsort(X_valid.index.get_level_values('datetime'), kind='stable')
            X_train, y_train = X_train.iloc[train_order], y_train.iloc[train_order]
            X_valid, y_valid = X_valid.iloc[valid_order], y_valid.iloc[valid_order]
            if sample_weight is not None:
                sample_weight = np.asarray(sample_weight)[train_order]
            # Ranking模式需要group信息
            group_train = X_train.groupby(level='datetime').size().values
            group_valid = X_valid.groupby(level='datetime').size().values
            
            self.model = lgb.LGBMRanker(**params)
            fit_kwargs = {
                'X': X_train.values,
                'y': y_train.values,
                'group': group_train,
                **lgb_eval_kwargs(self.model, X_valid.values, y_valid.values),
                'eval_group': [group_valid],
                'eval_names': ['valid'],
            }
            if sample_weight is not None:
                fit_kwargs['sample_weight'] = sample_weight
            self.model.fit(**fit_kwargs, **fit_options)
        else:
            self.model = lgb.LGBMRegressor(**params)
            fit_kwargs = {
                'X': X_train.values,
                'y': y_train.values,
                **lgb_eval_kwargs(self.model, X_valid.values, y_valid.values),
                'eval_names': ['valid'],
            }
            if sample_weight is not None:
                fit_kwargs['sample_weight'] = sample_weight
            
            self.model.fit(**fit_kwargs, **fit_options)
        
        # 提取模型信息
        feature_importance = {
            name: float(imp)
            for name, imp in zip(self.feature_names, self.model.feature_importances_)
        }
        
        booster = getattr(self.model, 'booster_', None)
        best_iteration = (
            getattr(self.model, 'best_iteration_', 0)
            or (booster.num_trees() if booster is not None else self.model.n_estimators)
        )
        
        train_score = 0.0
        if not self._is_ranking:
            train_score = float(self.model.score(X_train.values, y_train.values))
        
        model_info = {
            'method': 'lightgbm',
            'objective': self.config.get('objective', 'regression'),
            'feature_importance': feature_importance,
            'best_iteration': int(best_iteration),
            'n_features': len(self.feature_names),
            'train_score': train_score,
            'feature_names': self.feature_names,
            'lgb_params': params,
        }
        self._annotate_degenerate_model(model_info, self.model, booster, X_valid)
        
        self.logger.info(
            f"[QlibLGBWrapper] 原生训练完成, best_iteration={best_iteration}, "
            f"train_score={train_score:.4f}"
        )
        
        return model_info
    
    def predict(
        self,
        dataset: FactorPilotDataset,
        segment: str = "test"
    ) -> pd.Series:
        """
        生成预测
        
        Args:
            dataset: FactorPilotDataset
            segment: str, "train"/"valid"/"test"
            
        Returns:
            pd.Series
                - Index: MultiIndex (datetime, instrument)
                - Values: float, 预测分数
        """
        # 准备预测数据
        df_segment = dataset.prepare(segment, col_set="feature")
        X = df_segment if isinstance(df_segment, pd.DataFrame) else df_segment["feature"]

        if not self.feature_names or not pd.Index(self.feature_names).is_unique:
            raise ValueError("Fitted feature names are missing or duplicated")
        if not X.columns.is_unique:
            raise ValueError("Prediction feature columns must be unique")
        if set(X.columns) != set(self.feature_names):
            raise ValueError("Prediction feature columns must exactly match fitted feature names")
        X = X.loc[:, self.feature_names]
        
        # 预测
        # [FIX] Use underlying booster directly instead of qlib_model.predict()
        # to avoid requiring qlib.init() which is not needed for our use case
        if self.qlib_model is not None:
            # Get the underlying LightGBM booster from Qlib model
            booster = getattr(self.qlib_model, 'model', None)
            if booster is not None:
                pred_values = booster.predict(X.values)
                predictions = pd.Series(pred_values, index=X.index, name='prediction')
            else:
                raise ValueError("Qlib模型内部booster为空")
        elif self.model is not None:
            # Handle both sklearn API and native API
            if hasattr(self.model, 'predict'):
                pred_values = self.model.predict(X.values)
            else:
                # Native Booster
                pred_values = self.model.predict(X.values)
            predictions = pd.Series(pred_values, index=X.index, name='prediction')
        else:
            raise ValueError("模型未训练")
        
        self.logger.info(
            f"[QlibLGBWrapper] 预测完成, segment={segment}, "
            f"样本数={len(predictions)}"
        )
        
        return predictions
    
    def save_model(self, path: str):
        """保存模型到文件"""
        if path:
            os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        
        if self.qlib_model is not None:
            booster = getattr(self.qlib_model, 'model', None)
            if booster is not None:
                booster.save_model(path)
        elif self.model is not None:
            if hasattr(self.model, 'booster_'):
                self.model.booster_.save_model(path)
            elif hasattr(self.model, 'save_model'):
                self.model.save_model(path)
        
        self.logger.info(f"[QlibLGBWrapper] 模型已保存到: {path}")
