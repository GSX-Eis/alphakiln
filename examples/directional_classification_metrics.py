"""Offline directional classification metrics example with scikit-learn and AlphaKiln.

Demonstrates how to combine ``scikit-learn`` probabilistic metrics
(``roc_auc_score``, ``brier_score_loss``, ``log_loss``) with AlphaKiln's
Purged Train/OOS split evaluation (``SplitConfig`` / ``evaluate_splits``) and
``evaluate_time_series`` across two practical diagnostics:

1. **Probability Overfitting Diagnosis**: compares a Train-calibrated logistic
   model against an overconfident (temperature-sharpened) model and the prior
   base-rate baseline on OOS ROC-AUC, Brier Score, and Log-Loss.
2. **High Win-Rate Negative-Skew Trap**: constructs an asymmetric payoff regime
   with high OOS ROC-AUC (> 0.70) and win rate (> 0.65) whose expected return
   is strictly negative due to left-tail losses, illustrating why Rank IC and
   full return distributions remain primary.

Requires the ``[synthesis]`` optional extra (``scikit-learn``).

Run:
    python -m examples.directional_classification_metrics
    python -m examples.directional_classification_metrics --output-json summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from backtest_and_analysis.evaluation.panel import EvaluationPanel
from backtest_and_analysis.evaluation.split import SplitConfig, evaluate_splits
from backtest_and_analysis.evaluation.time_series import evaluate_time_series


def _load_sklearn() -> tuple[Any, Any, Any, Any]:
    """Import scikit-learn dependencies lazily with a clear [synthesis] extra hint."""
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    except ImportError as exc:
        raise ImportError(
            "scikit-learn is required for directional classification metrics. "
            'Install the [synthesis] extra (for example `pip install -e ".[synthesis]"` '
            "or `pip install scikit-learn`)."
        ) from exc
    return LogisticRegression, roc_auc_score, brier_score_loss, log_loss


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _build_overfitting_panel(
    n_periods: int = 240,
    horizon: int = 3,
    seed: int = 1940,
) -> tuple[EvaluationPanel, pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """Create a deterministic time-series panel with scheduled holding intervals."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2024-01-02T14:30:00Z", periods=n_periods + horizon, freq="B")
    signal_times = times[:n_periods]
    signal = rng.normal(0.0, 1.0, size=n_periods)
    forward_return = 0.008 * signal + rng.normal(0.0005, 0.011, size=n_periods)

    index = pd.MultiIndex.from_product([signal_times, ["SYNTH_EQ"]], names=["datetime", "asset"])
    frame = pd.DataFrame({"factor": signal, horizon: forward_return}, index=index)
    panel = EvaluationPanel.from_long(frame, factor_column="factor")

    entry = times[:n_periods].tz_convert("UTC").tz_localize(None).to_numpy()[:, None]
    exit_ = times[horizon : n_periods + horizon].tz_convert("UTC").tz_localize(None).to_numpy()[:, None]
    return panel, signal_times, entry, exit_


def _build_negative_skew_trap_panel(
    n_periods: int = 180,
    seed: int = 2026,
) -> tuple[EvaluationPanel, np.ndarray, np.ndarray, np.ndarray]:
    """Create a deterministic high-win-rate, high-AUC regime with negative expected return."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2024-01-02T14:30:00Z", periods=n_periods + 1, freq="B")
    signal_times = times[:n_periods]

    # 75% bullish regime (+signal), 25% bearish regime (-signal)
    bullish = (np.arange(n_periods) % 4) != 0
    signal = np.where(bullish, 0.8 + rng.normal(0.0, 0.12, n_periods), -0.8 + rng.normal(0.0, 0.12, n_periods))
    prob_pred = _sigmoid(2.2 * signal)

    returns = np.empty(n_periods, dtype=np.float64)
    bull_idx = np.flatnonzero(bullish)
    # Periodic left-tail crashes on ~14% of bullish signals wipe out the small steady wins.
    crash_mask = (np.arange(len(bull_idx)) % 7) == 3
    bull_noise = np.abs(rng.normal(0.0, 1.0, size=len(bull_idx)))
    returns[bull_idx] = np.where(crash_mask, -0.095 - 0.01 * bull_noise, 0.005 + 0.002 * bull_noise)
    bear_idx = np.flatnonzero(~bullish)
    returns[bear_idx] = -0.004 - abs(rng.normal(0.0, 0.002, size=len(bear_idx)))

    index = pd.MultiIndex.from_product([signal_times, ["TRAP_EQ"]], names=["datetime", "asset"])
    panel = EvaluationPanel.from_long(
        pd.DataFrame({"factor": signal, 1: returns}, index=index),
        factor_column="factor",
    )
    entry = times[:n_periods].tz_convert("UTC").tz_localize(None).to_numpy()[:, None]
    exit_ = times[1 : n_periods + 1].tz_convert("UTC").tz_localize(None).to_numpy()[:, None]
    return panel, prob_pred, entry, exit_


def run_example() -> dict[str, Any]:
    """Run both scikit-learn + AlphaKiln classification diagnostic comparisons."""
    LogisticRegression, roc_auc_score, brier_score_loss, log_loss = _load_sklearn()

    # --- Case 1: Probability Overfitting Diagnosis with AlphaKiln Purged Splits ---
    horizon = 3
    panel, signal_times, entry, exit_ = _build_overfitting_panel(horizon=horizon)
    split_cfg = SplitConfig(train_end=signal_times[149], oos_start=signal_times[150])
    splits = evaluate_splits(
        panel,
        split_cfg,
        mode="time_series",
        signal_available_at=signal_times,
        entry_timestamps={horizon: entry},
        exit_timestamps={horizon: exit_},
        n_boot=49,
        min_valid_replicates=40,
        seed=42,
    )

    train_valid = splits["train"].valid[horizon][:, 0]
    oos_valid = splits["oos"].valid[horizon][:, 0]
    train_rows = signal_times <= split_cfg.train_end
    oos_rows = signal_times >= split_cfg.oos_start

    x_train = panel.factor[train_rows, 0][train_valid]
    y_train = (panel.returns[horizon][train_rows, 0][train_valid] > 0.0).astype(int)
    x_oos = panel.factor[oos_rows, 0][oos_valid]
    r_oos = panel.returns[horizon][oos_rows, 0][oos_valid]
    y_oos = (r_oos > 0.0).astype(int)

    clf = LogisticRegression(C=1.0)
    clf.fit(x_train[:, None], y_train)
    logits_cal = clf.decision_function(x_oos[:, None])
    p_calibrated = clf.predict_proba(x_oos[:, None])[:, 1]

    # Overconfident model scales decision logits by 8x: ranking (ROC-AUC on unclipped
    # logits) stays identical, while clipped probabilities degrade calibration (Brier/Log-Loss).
    logits_overconf = 8.0 * logits_cal
    p_overconfident = np.clip(_sigmoid(logits_overconf), 1e-4, 1.0 - 1e-4)
    p_prior = np.full(len(y_oos), float(np.mean(y_train)), dtype=np.float64)

    oos_ts = splits["oos"].statistics.horizons[horizon].instruments["SYNTH_EQ"]

    # --- Case 2: High Win-Rate Negative-Skew Trap with evaluate_time_series ---
    trap_panel, trap_prob, trap_entry, trap_exit = _build_negative_skew_trap_panel()
    trap_ts = evaluate_time_series(
        trap_panel,
        {1: (trap_entry, trap_exit)},
        n_boot=49,
        min_valid_replicates=40,
        seed=42,
    )
    trap_returns = trap_panel.returns[1][:, 0]
    trap_y = (trap_returns > 0.0).astype(int)
    trap_inst = trap_ts.horizons[1].instruments["TRAP_EQ"]
    # Directional strategy return taking long/short sign of predicted direction
    strategy_returns = np.where(trap_panel.factor[:, 0] >= 0.0, trap_returns, -trap_returns)

    return {
        "example": "directional_classification_metrics",
        "probability_overfitting_diagnosis": {
            "split_purged_train_count": int(splits["train"].split_purged_count[horizon]),
            "n_train_valid": int(len(y_train)),
            "n_oos_valid": int(len(y_oos)),
            "prior_baseline": {
                "positive_rate": float(p_prior[0]),
                "roc_auc": float(roc_auc_score(y_oos, p_prior)),
                "brier_score": float(brier_score_loss(y_oos, p_prior)),
                "log_loss": float(log_loss(y_oos, p_prior, labels=[0, 1])),
            },
            "calibrated_model": {
                "roc_auc": float(roc_auc_score(y_oos, logits_cal)),
                "brier_score": float(brier_score_loss(y_oos, p_calibrated)),
                "log_loss": float(log_loss(y_oos, p_calibrated, labels=[0, 1])),
            },
            "overconfident_model": {
                "roc_auc": float(roc_auc_score(y_oos, logits_overconf)),
                "brier_score": float(brier_score_loss(y_oos, p_overconfident)),
                "log_loss": float(log_loss(y_oos, p_overconfident, labels=[0, 1])),
            },
            "alphakiln_oos_time_series": {
                "spearman_ic": float(oos_ts.spearman_ic.values[0]),
                "directional_accuracy": float(oos_ts.direction.accuracy),
                "mean_return": float(oos_ts.returns.mean),
            },
        },
        "high_win_rate_negative_skew_trap": {
            "n_observations": int(len(trap_y)),
            "roc_auc": float(roc_auc_score(trap_y, trap_prob)),
            "brier_score": float(brier_score_loss(trap_y, trap_prob)),
            "log_loss": float(log_loss(trap_y, trap_prob, labels=[0, 1])),
            "win_rate": float(np.mean((trap_prob >= 0.5) == (trap_y == 1))),
            "expected_strategy_return": float(np.mean(strategy_returns)),
            "alphakiln_time_series": {
                "spearman_ic": float(trap_inst.spearman_ic.values[0]),
                "directional_accuracy": float(trap_inst.direction.accuracy),
                "mean_return": float(trap_inst.returns.mean),
                "p5_return": float(trap_inst.returns.p5),
                "mean_le_p5": float(trap_inst.returns.mean_le_p5),
            },
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write the JSON summary.",
    )
    args = parser.parse_args(argv)
    try:
        summary = run_example()
    except ImportError as exc:
        print(f"Missing optional dependency: {exc}", file=sys.stderr)
        return 1
    encoded = json.dumps(summary, indent=2, sort_keys=True)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    sys.exit(main())
