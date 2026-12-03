"""Offline Fama-MacBeth cross-sectional regression example with AlphaKiln panels.

Demonstrates how to combine an AlphaKiln-aligned ``EvaluationPanel`` and
cross-sectional style neutralization with a two-step Fama-MacBeth regression
(including style control variables and Newey-West HAC t-statistics), and
contrasts those risk-premia estimates against AlphaKiln's native neutralized
Rank IC.

For full panel econometrics (unbalanced panels, entity/time clustering, or
formula specifications), convert the aligned ``(datetime, asset)`` DataFrame
via ``frame.swaplevel().sort_index()`` and pass it to ``linearmodels.panel.FamaMacBeth``.

Run:
    python -m examples.fama_macbeth_cross_section
    python -m examples.fama_macbeth_cross_section --output-json summary.json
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
from scipy.stats import t as student_t

from backtest_and_analysis.evaluation.cross_section import evaluate_cross_section
from backtest_and_analysis.evaluation.panel import EvaluationPanel


def _nw94_lag(centered: np.ndarray) -> int:
    """Automatic Bartlett bandwidth (Newey-West 1994) for a 1D time series."""
    n = len(centered)
    if n <= 2:
        return 0
    max_lag = n - 1
    pilot = min(max_lag, max(1, int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))))
    gamma = np.array([float(np.dot(centered[lag:], centered[: n - lag])) / n for lag in range(pilot + 1)])
    s0 = float(gamma[0] + 2.0 * gamma[1:].sum())
    s1 = float(2.0 * np.dot(np.arange(1, pilot + 1, dtype=np.float64), gamma[1:]))
    if not np.isfinite([s0, s1, gamma[0]]).all() or gamma[0] <= 0.0 or s0 <= 1e-12 * gamma[0]:
        return pilot
    bandwidth = 1.1447 * np.cbrt(n * (s1 / s0) ** 2)
    return pilot if not np.isfinite(bandwidth) else int(np.clip(np.floor(bandwidth), 0, max_lag))


def _time_series_means_and_t(series: np.ndarray) -> dict[str, float | int]:
    """Compute Fama-MacBeth mean, FM t-stat, and Bartlett Newey-West HAC t-stat."""
    n = len(series)
    mean = float(np.mean(series))
    centered = series - mean
    fm_se = float(np.std(series, ddof=1) / np.sqrt(n))
    fm_t = float(mean / fm_se)

    lag = _nw94_lag(centered)
    s0 = float(np.dot(centered, centered))
    hac_sum = s0
    for offset in range(1, lag + 1):
        weight = 1.0 - offset / (lag + 1)
        hac_sum += 2.0 * weight * float(np.dot(centered[offset:], centered[:-offset]))
    nw_se = float(np.sqrt(max(hac_sum, 1e-30) / (n**2)))
    nw_t = float(mean / nw_se)
    df = max(n - 1, 1)
    return {
        "lambda_mean": mean,
        "fm_se": fm_se,
        "fm_t_stat": fm_t,
        "fm_p_value": float(2.0 * student_t.sf(abs(fm_t), df)),
        "nw_hac_lag": int(lag),
        "nw_hac_se": nw_se,
        "nw_hac_t_stat": nw_t,
        "nw_hac_p_value": float(2.0 * student_t.sf(abs(nw_t), df)),
    }


def _standardize_cross_section(values: np.ndarray) -> np.ndarray:
    mean = values.mean(axis=1, keepdims=True)
    std = values.std(axis=1, ddof=0, keepdims=True)
    return (values - mean) / np.where(std > 0.0, std, 1.0)


def _neutralize_cross_section(
    frame: pd.DataFrame,
    target_col: str,
    control_cols: tuple[str, ...],
) -> pd.Series:
    """Cross-sectionally residualize ``target_col`` on an intercept and ``control_cols``."""
    residuals = pd.Series(index=frame.index, dtype=np.float64, name=f"{target_col}_neutralized")
    for _, group in frame.groupby(level="datetime", sort=False):
        y = group[target_col].to_numpy(dtype=np.float64)
        x = np.column_stack([np.ones(len(group)), group[list(control_cols)].to_numpy(dtype=np.float64)])
        coef, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
        residuals.loc[group.index] = y - x @ coef
    return residuals


def build_synthetic_multifactor_frame(
    n_dates: int = 80,
    n_assets: int = 60,
    seed: int = 1940,
) -> pd.DataFrame:
    """Build a deterministic panel where raw factor is confounded by style exposures."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    assets = pd.Index([f"ASSET_{i:03d}" for i in range(n_assets)], name="asset")

    size = _standardize_cross_section(rng.normal(0.0, 1.0, size=(n_dates, n_assets)))
    volatility = _standardize_cross_section(rng.normal(0.0, 1.0, size=(n_dates, n_assets)))
    raw_alpha_noise = rng.normal(0.0, 1.0, size=(n_dates, n_assets))

    # Orthogonalize pure_alpha against [1, size, volatility] per date so ground-truth alpha
    # represents true incremental predictability after style controls.
    pure_alpha = np.empty_like(raw_alpha_noise)
    for t in range(n_dates):
        x_style = np.column_stack([np.ones(n_assets), size[t], volatility[t]])
        coef, _, _, _ = np.linalg.lstsq(x_style, raw_alpha_noise[t], rcond=None)
        resid = raw_alpha_noise[t] - x_style @ coef
        pure_alpha[t] = resid / np.std(resid)

    # Raw factor loads heavily on size (+0.85) whose risk premium is negative (-0.0040),
    # masking the positive true alpha unless neutralized or controlled in Fama-MacBeth.
    raw_factor = 0.65 * pure_alpha + 0.85 * size - 0.35 * volatility
    noise = rng.normal(0.0, 0.015, size=(n_dates, n_assets))
    forward_return = 0.0004 + 0.0035 * pure_alpha - 0.0040 * size + 0.0012 * volatility + noise

    index = pd.MultiIndex.from_product([dates, assets], names=["datetime", "asset"])
    return pd.DataFrame(
        {
            "raw_factor": raw_factor.ravel(),
            "size": size.ravel(),
            "volatility": volatility.ravel(),
            "1D": forward_return.ravel(),
        },
        index=index,
    )


def run_example() -> dict[str, Any]:
    """Run the Fama-MacBeth + AlphaKiln Rank IC comparison on synthetic panel data."""
    frame = build_synthetic_multifactor_frame()
    controls = ("size", "volatility")
    frame["neutralized_factor"] = _neutralize_cross_section(frame, "raw_factor", controls)

    # 1. AlphaKiln EvaluationPanel + native cross-sectional Rank IC (raw vs neutralized)
    raw_panel = EvaluationPanel.from_long(
        frame[["raw_factor", "1D"]].rename(columns={"raw_factor": "factor"}),
        factor_column="factor",
    )
    neutral_panel = EvaluationPanel.from_long(
        frame[["neutralized_factor", "1D"]].rename(columns={"neutralized_factor": "factor"}),
        factor_column="factor",
    )
    raw_cs = evaluate_cross_section(raw_panel, frequency="daily", hac_lag="auto", n_quantiles=5)
    neutral_cs = evaluate_cross_section(neutral_panel, frequency="daily", hac_lag="auto", n_quantiles=5)

    # 2. Fama-MacBeth two-step cross-sectional regression with style controls.
    # For unbalanced panels or clustered SEs, swap to (asset, datetime) index via
    # ``frame.swaplevel().sort_index()`` before passing to linearmodels.panel.FamaMacBeth.
    regressors = ["intercept", "raw_factor", *controls]
    lambdas: list[np.ndarray] = []
    r2_values: list[float] = []
    for _, cross_section in frame.groupby(level="datetime", sort=True):
        y = cross_section["1D"].to_numpy(dtype=np.float64)
        x = np.column_stack([np.ones(len(cross_section)), cross_section[["raw_factor", *controls]].to_numpy()])
        coef, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
        resid = y - x @ coef
        tss = float(np.sum((y - np.mean(y)) ** 2))
        lambdas.append(coef)
        r2_values.append(1.0 - float(resid @ resid) / tss if tss > 0.0 else np.nan)

    lambda_matrix = np.vstack(lambdas)
    fm_factors = {
        name: _time_series_means_and_t(lambda_matrix[:, idx])
        for idx, name in enumerate(regressors)
    }

    def _ic_payload(cs_horizon: Any) -> dict[str, Any]:
        mean_ic = float(cs_horizon.ic_summary.mean)
        hac_var = float(cs_horizon.hac.variance)
        hac_t = float(mean_ic / np.sqrt(hac_var)) if np.isfinite(hac_var) and hac_var > 0.0 else np.nan
        return {
            "mean_rank_ic": mean_ic,
            "icir": float(cs_horizon.ic_summary.icir),
            "hac_t_stat": hac_t,
            "hac_lag": int(cs_horizon.hac.lag),
            "hac_ci_lower": float(cs_horizon.hac.lower),
            "hac_ci_upper": float(cs_horizon.hac.upper),
            "spread_mean": float(cs_horizon.spread_summary.mean),
            "calibration_status": cs_horizon.hac.calibration_status,
        }

    return {
        "example": "fama_macbeth_cross_section",
        "panel_shape": {
            "n_dates": int(len(neutral_panel.datetimes)),
            "n_assets": int(len(neutral_panel.assets)),
            "horizon": "1D",
        },
        "fama_macbeth": {
            "mean_cross_sectional_r2": float(np.nanmean(r2_values)),
            "factors": fm_factors,
            "linearmodels_note": "For full panel econometrics, use linearmodels.panel.FamaMacBeth.",
        },
        "alphakiln_rank_ic": {
            "raw_factor": _ic_payload(raw_cs.horizons["1D"]),
            "style_neutralized_factor": _ic_payload(neutral_cs.horizons["1D"]),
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
    summary = run_example()
    encoded = json.dumps(summary, indent=2, sort_keys=True)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    sys.exit(main())
