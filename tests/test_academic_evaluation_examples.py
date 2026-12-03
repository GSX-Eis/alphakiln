"""Integration tests for offline academic evaluation examples."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pytest

from examples import directional_classification_metrics as dcm
from examples import fama_macbeth_cross_section as fm


def test_fama_macbeth_example_deterministic_and_recovers_true_alpha() -> None:
    first = fm.run_example()
    second = fm.run_example()
    assert first == second
    assert first["example"] == "fama_macbeth_cross_section"
    assert first["panel_shape"] == {"n_dates": 80, "n_assets": 60, "horizon": "1D"}

    fm_res = first["fama_macbeth"]
    assert "linearmodels.panel.FamaMacBeth" in fm_res["linearmodels_note"]
    assert fm_res["mean_cross_sectional_r2"] > 0.05

    factors = fm_res["factors"]
    assert set(factors) == {"intercept", "raw_factor", "size", "volatility"}
    for stats in factors.values():
        assert set(stats) >= {
            "lambda_mean",
            "fm_se",
            "fm_t_stat",
            "fm_p_value",
            "nw_hac_lag",
            "nw_hac_se",
            "nw_hac_t_stat",
            "nw_hac_p_value",
        }
        assert stats["nw_hac_lag"] >= 0

    # Controlling for size/volatility isolates the positive incremental alpha premium.
    assert factors["raw_factor"]["lambda_mean"] > 0.0
    assert factors["raw_factor"]["fm_t_stat"] > 5.0
    assert factors["raw_factor"]["nw_hac_t_stat"] > 5.0
    assert factors["size"]["lambda_mean"] < 0.0
    assert factors["size"]["fm_t_stat"] < -5.0
    assert factors["volatility"]["lambda_mean"] > 0.0
    assert factors["volatility"]["fm_t_stat"] > 3.0

    # Style neutralization in AlphaKiln unmasks the confounded raw Rank IC.
    ic_comp = first["alphakiln_rank_ic"]
    raw_ic = ic_comp["raw_factor"]
    neutral_ic = ic_comp["style_neutralized_factor"]
    assert raw_ic["calibration_status"] == "uncalibrated"
    assert neutral_ic["calibration_status"] == "uncalibrated"
    assert neutral_ic["mean_rank_ic"] > 0.10
    assert neutral_ic["hac_t_stat"] > 5.0
    assert neutral_ic["mean_rank_ic"] > raw_ic["mean_rank_ic"]


def test_directional_classification_example_deterministic_and_diagnostics() -> None:
    first = dcm.run_example()
    second = dcm.run_example()
    assert first == second
    assert first["example"] == "directional_classification_metrics"

    overfit = first["probability_overfitting_diagnosis"]
    assert overfit["split_purged_train_count"] > 0
    assert overfit["n_train_valid"] > 0 and overfit["n_oos_valid"] > 0

    prior = overfit["prior_baseline"]
    cal = overfit["calibrated_model"]
    overconf = overfit["overconfident_model"]
    assert cal["roc_auc"] > 0.65
    assert cal["brier_score"] < prior["brier_score"]
    assert cal["log_loss"] < prior["log_loss"]
    assert cal["brier_score"] < overconf["brier_score"]
    assert cal["log_loss"] < overconf["log_loss"]
    assert overconf["log_loss"] > prior["log_loss"]
    assert overfit["alphakiln_oos_time_series"]["spearman_ic"] > 0.30

    trap = first["high_win_rate_negative_skew_trap"]
    assert trap["roc_auc"] > 0.70
    assert trap["win_rate"] > 0.65
    assert trap["alphakiln_time_series"]["directional_accuracy"] > 0.65
    assert trap["expected_strategy_return"] < 0.0
    assert trap["alphakiln_time_series"]["mean_return"] < 0.0
    assert trap["alphakiln_time_series"]["mean_le_p5"] < -0.05


def test_directional_classification_missing_sklearn_shows_synthesis_hint(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setitem(sys.modules, "sklearn", None)
    monkeypatch.setitem(sys.modules, "sklearn.linear_model", None)
    monkeypatch.setitem(sys.modules, "sklearn.metrics", None)

    with pytest.raises(ImportError, match=r"\[synthesis\]"):
        dcm.run_example()

    exit_code = dcm.main([])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "[synthesis]" in captured.err
    assert "scikit-learn" in captured.err


@pytest.mark.parametrize(
    ("module", "expected_name"),
    [
        (fm, "fama_macbeth_cross_section"),
        (dcm, "directional_classification_metrics"),
    ],
)
def test_academic_example_cli_outputs_valid_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    module: Any,
    expected_name: str,
) -> None:
    out_path = tmp_path / f"{expected_name}.json"
    exit_code = module.main(["--output-json", str(out_path)])
    assert exit_code == 0

    stdout_payload = json.loads(capsys.readouterr().out)
    file_payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert stdout_payload == file_payload
    assert file_payload["example"] == expected_name


def test_calibration_only_changes_confidence() -> None:
    r = dcm.run_example()["probability_overfitting_diagnosis"]
    assert r["prior_baseline"]["roc_auc"] == pytest.approx(0.5)
    assert r["calibrated_model"]["roc_auc"] == pytest.approx(
        r["overconfident_model"]["roc_auc"], abs=1e-12, rel=0
    )


@pytest.mark.parametrize("cutoff", [7, 10])
def test_fm_neutralization_prefix(cutoff: int) -> None:
    import pandas as pd

    full = fm.build_synthetic_multifactor_frame(n_dates=15, n_assets=8)
    prefix = full.iloc[: cutoff * 8].copy()
    altered = full.copy()
    altered.iloc[cutoff * 8 :, :] = 1e6

    def neutral(x: pd.DataFrame) -> pd.Series:
        return fm._neutralize_cross_section(x, "raw_factor", ("size", "volatility"))

    for source in (full, altered):
        pd.testing.assert_series_equal(neutral(prefix), neutral(source).loc[prefix.index])


def test_classifier_prefix_and_purge(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    klass, *metrics = dcm._load_sklearn()
    records: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    class RecordingLR(klass):
        def predict_proba(self, x: np.ndarray) -> np.ndarray:
            p = super().predict_proba(x)
            records.append((self.coef_.copy(), self.intercept_.copy(), p[:40].copy()))
            return p

    monkeypatch.setattr(dcm, "_load_sklearn", lambda: (RecordingLR, *metrics))
    panel, times, entry, exit_ = dcm._build_overfitting_panel()
    full = panel.to_long()
    altered = full.copy()
    altered.iloc[190:, 0] = 1e6
    altered.iloc[190:, 1] = -1e6
    altered.iloc[148:150, 1] = 1e6
    for source in (full, altered, full.iloc[:190].copy()):
        n = len(source)
        monkeypatch.setattr(
            dcm,
            "_build_overfitting_panel",
            lambda _s=source, _k=n, **_: (dcm.EvaluationPanel.from_long(_s), times[:_k], entry[:_k], exit_[:_k]),
        )
        dcm.run_example()
    assert len(records) == 3
    for got in records[1:]:
        for expected, actual in zip(records[0], got):
            np.testing.assert_array_equal(expected, actual)
