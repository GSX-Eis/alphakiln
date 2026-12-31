"""Small synthetic-data example using the synchronized synthesis pipelines."""
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any


METHODS = ("weighted_sum", "pca", "lasso", "ridge", "elasticnet", "quantile_elasticnet", "lightgbm")


def synthetic_price_panel(*, seed: int = 42, sessions: int = 110, assets: int = 12):
    """Causal synthetic OHLC close/open panels and their declarative TradingCalendar."""
    import numpy as np
    import pandas as pd
    from utils.trading_calendar import TradingCalendar

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=sessions)
    codes = [f"DEMO{i:03d}" for i in range(assets)]
    open_mat = np.zeros((sessions, assets), dtype=float)
    close_mat = np.zeros((sessions, assets), dtype=float)
    open_mat[0] = 100.0 + np.arange(assets, dtype=float)
    intraday = rng.normal(0.0, 0.012, size=(sessions, assets))
    close_mat[0] = open_mat[0] * (1.0 + intraday[0])
    for t in range(1, sessions):
        overnight = -0.35 * intraday[t - 1] + rng.normal(0.0002, 0.004, size=assets)
        open_mat[t] = close_mat[t - 1] * (1.0 + overnight)
        close_mat[t] = open_mat[t] * (1.0 + intraday[t])
    open_wide = pd.DataFrame(open_mat, index=dates, columns=codes)
    close_wide = pd.DataFrame(close_mat, index=dates, columns=codes)
    calendar = TradingCalendar(dates, dates[0], dates[-1], "SYNTHETIC_DEMO")
    return open_wide, close_wide, calendar


def synthetic_panel(price_panel=None):
    """Causal price-derived features and calendar-verified forward returns."""
    import pandas as pd
    from backtest_and_analysis.evaluation.labels import ExecutionConvention, UnifiedReturnLabeler

    open_wide, close_wide, calendar = synthetic_price_panel() if price_panel is None else price_panel
    sessions = calendar.sessions()
    open_aligned = open_wide.reindex(sessions)
    close_aligned = close_wide.reindex(sessions)
    feature_frames = {
        "signal_0": close_aligned.pct_change(3, fill_method=None),
        "signal_1": close_aligned.pct_change(5, fill_method=None),
        "signal_2": close_aligned / close_aligned.rolling(10).mean() - 1.0,
        "signal_3": close_aligned / open_aligned - 1.0,
    }
    features = pd.DataFrame(
        {name: frame.stack(future_stack=True) for name, frame in feature_frames.items()},
    ).dropna().sort_index()
    features.index.names = ["date", "stock_code"]
    features.attrs["panel_date_alignment"] = "raw_signal"

    labeler = UnifiedReturnLabeler._from_convention(
        ExecutionConvention.CLOSE_TO_CLOSE, "cross_session",
    )
    forward_returns = labeler.label_wide_panel(
        features.index,
        close_aligned,
        1,
        execution_lag=0,
        daily=True,
    )
    return features, forward_returns


def run_demo(
    method: str, output_dir: Path | None = None, *, overwrite: bool = False, dry_run: bool = False,
) -> dict[str, Any]:
    """Run one teaching window with a completion marker for its outputs."""
    if method not in METHODS:
        raise ValueError(f"Unknown synthesis method: {method}")
    if dry_run:
        return {"dry_run": True, "plan": {"method": method, "data": "synthetic"}}

    import numpy as np
    from factor_synthesis.core.factor_ops import apply_feature_preprocessing
    from factor_synthesis.pipeline import (
        run_lasso_synthesis,
        run_lightgbm_synthesis,
        run_pca_synthesis,
        run_weighted_sum_synthesis,
    )
    from utils.local_outputs import new_run_directory, stage_demo_output

    X, y = synthetic_panel()
    unique_dates = X.index.get_level_values("date").unique().sort_values()
    train_dates = unique_dates[:-20]
    train_start = str(train_dates[0].date())
    train_end = str(train_dates[-1].date())
    preprocess = {name: "rank_zscore" for name in X.columns}

    captured = []
    context = SimpleNamespace(
        logger=logging.getLogger(__name__),
        config={
            "rolling_window": {"predict_window_days": 30, "min_train_samples": 100},
            "factor_groups": {"demo": {"factors": list(X.columns)}},
            "output_settings": {"composite_factor_prefix": "demo"},
            "performance_evaluation": {"skip_alphalens_analysis": True},
        },
        _apply_feature_preprocessing=apply_feature_preprocessing,
        direct_analyze_composite_factor=lambda values, *_args, **_kwargs: captured.append(values),
    )
    if output_dir is None:
        target = new_run_directory(Path("outputs/synthesis"))
    else:
        path = Path(output_dir).expanduser()
        target = path.parent.resolve() / path.name
    with stage_demo_output(target, overwrite=overwrite or output_dir is None) as staging:
        context.config["output_settings"]["weights_output_dir"] = str(staging)
        if method == "weighted_sum":
            run_weighted_sum_synthesis(context, "demo", {
                "factor_group": "demo", "weights": {name: 0.25 for name in X.columns},
                "preprocess": preprocess,
            }, X)
            predictions = captured[0]
        else:
            label_exits = y.attrs.get("label_exit_dates")
            common_cfg = {
                "preprocess": preprocess,
                "standardize": True,
                "_label_exit_dates": label_exits,
            }
            if method == "pca":
                components, _ = run_pca_synthesis(
                    context, X, y, train_start, train_end,
                    {**common_cfg, "method": "pca", "n_components": 3},
                )
                predictions = components[0] if components else None
            elif method == "lightgbm":
                predictions, _ = run_lightgbm_synthesis(
                    context, X, y, train_start, train_end,
                    {
                        **common_cfg,
                        "objective": "regression_l1",
                        "lgb_n_estimators": 20,
                        "lgb_learning_rate": 0.05,
                        "lgb_num_leaves": 7,
                        "lgb_min_child_samples": 5,
                        "lgb_n_jobs": 1,
                    },
                    output_dir=str(staging),
                )
            else:
                if method in ("elasticnet", "quantile_elasticnet"):
                    common_cfg["l1_ratio_range"] = [0.2, 0.5, 0.8]
                predictions, _ = run_lasso_synthesis(
                    context, X, y, train_start, train_end,
                    {
                        **common_cfg,
                        "model_type": method,
                        "lasso_cv_folds": 3,
                        "lasso_alpha_range": [1e-3, 1e-1],
                        "n_alphas": 5,
                        "lasso_n_jobs": 1,
                    },
                )
        if predictions is None or predictions.empty or not np.isfinite(predictions.to_numpy()).all():
            raise RuntimeError("Synthesis returned no finite predictions")
        predictions.rename("score").to_csv(staging / "scores.csv")
        summary = {
            "method": method,
            "data": "synthetic",
            "rows": len(predictions),
            "features": list(X.columns),
            "training_end": None if method == "weighted_sum" else train_end,
            "calendar_id": None if method == "weighted_sum" else "SYNTHETIC_DEMO",
            "label_exit_dates_verified": method != "weighted_sum",
            "output_dir": str(target),
            "purpose": "API demonstration; not historical investment performance",
        }
        (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
