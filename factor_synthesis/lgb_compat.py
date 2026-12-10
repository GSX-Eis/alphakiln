"""Compatibility helpers for LightGBM scikit-learn API versions."""
from __future__ import annotations

import inspect
from typing import Any, Dict

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover - optional dependency fallback
    lgb = None


def lgb_eval_kwargs(estimator: Any, eval_X: Any, eval_y: Any) -> Dict[str, Any]:
    """Return validation kwargs compatible with both LightGBM <4.7 and >=4.7.

    LightGBM 4.7 deprecated ``eval_set`` in favor of ``eval_X`` / ``eval_y``,
    while LightGBM <=4.6 only accepts ``eval_set``.
    """
    if _supports_eval_xy(estimator):
        return {"eval_X": eval_X, "eval_y": eval_y}
    return {"eval_set": [(eval_X, eval_y)]}


def _supports_eval_xy(estimator: Any) -> bool:
    try:
        params = inspect.signature(estimator.fit).parameters
    except (TypeError, ValueError):
        return False
    if "eval_X" in params and "eval_y" in params:
        return True
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_var_kw and lgb is not None and isinstance(estimator, lgb.LGBMModel):
        try:
            base_params = inspect.signature(lgb.LGBMModel.fit).parameters
        except (TypeError, ValueError):
            return False
        return "eval_X" in base_params and "eval_y" in base_params
    return False
