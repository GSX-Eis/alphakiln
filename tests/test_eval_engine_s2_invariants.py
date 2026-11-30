"""Tier 1/2 invariant tests for evaluation kernels, splits, and engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest_and_analysis.evaluation import kernels
from backtest_and_analysis.evaluation.cross_section import bartlett_hac, evaluate_cross_section
from backtest_and_analysis.evaluation.engine import EvaluationEngine
from backtest_and_analysis.evaluation.panel import EvaluationPanel
from backtest_and_analysis.evaluation.split import SplitConfig
from backtest_and_analysis.evaluation.time_series import evaluate_time_series

SEEDS = list(range(16))


def _make_panel(seed: int, n_times: int = 12, n_assets: int = 8) -> EvaluationPanel:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-02", periods=n_times, freq="B", tz="UTC", name="datetime")
    assets = pd.Index([f"A{i}" for i in range(n_assets)], name="asset")
    factor = rng.normal(0.0, 2.0, size=(n_times, n_assets))
    returns = 0.25 * factor + rng.normal(0.0, 1.0, size=(n_times, n_assets))
    factor[rng.random((n_times, n_assets)) < 0.1] = np.nan
    index = pd.MultiIndex.from_product([dates, assets], names=["datetime", "asset"])
    return EvaluationPanel.from_long(pd.DataFrame({"factor": factor.ravel(), 1: returns.ravel()}, index=index))


def _slice_panel(panel: EvaluationPanel, stop: int) -> EvaluationPanel:
    return EvaluationPanel(
        panel.datetimes[:stop], panel.assets, panel.factor[:stop],
        {1: panel.returns[1][:stop]}, {1: panel.valid[1][:stop]},
        panel._index[: stop * len(panel.assets)], panel._columns,
    )


@pytest.mark.parametrize("chunk", [0, 1, 2, 3])
def test_cross_section_causal_truncation_invariance(chunk: int) -> None:
    """Tampering future t > T or truncating at T never alters historical <= T IC, quantiles, or buckets (16 seeds)."""
    for seed in SEEDS[chunk * 4 : (chunk + 1) * 4]:
        panel = _make_panel(seed, n_times=14, n_assets=8)
        cutoff = 6 + (seed % 4)
        baseline = evaluate_cross_section(panel, frequency="bar", hac_lag=0, min_samples=3)
        tf, tr = panel.factor.copy(), panel.returns[1].copy()
        tf[cutoff + 1 :] = np.where(seed % 2 == 0, tf[cutoff + 1 :] * 1e6, np.nan)
        tr[cutoff + 1 :] = np.where(seed % 2 == 0, -1e6, np.nan)
        tampered = evaluate_cross_section(
            EvaluationPanel(panel.datetimes, panel.assets, tf, {1: tr},
                            {1: panel.valid[1] & np.isfinite(tf) & np.isfinite(tr)}, panel._index, panel._columns),
            frequency="bar", hac_lag=0, min_samples=3,
        )
        truncated = evaluate_cross_section(_slice_panel(panel, cutoff + 1), frequency="bar", hac_lag=0, min_samples=3)
        sl = slice(None, cutoff + 1)
        for other in (tampered, truncated):
            np.testing.assert_allclose(other.horizons[1].ic.values[sl], baseline.horizons[1].ic.values[sl], atol=0, rtol=0, equal_nan=True)
            np.testing.assert_array_equal(other.horizons[1].ic.counts[sl], baseline.horizons[1].ic.counts[sl])
            np.testing.assert_array_equal(other.horizons[1].ic.reasons[sl], baseline.horizons[1].ic.reasons[sl])
            np.testing.assert_array_equal(other.quantiles.labels[sl], baseline.quantiles.labels[sl])
            np.testing.assert_allclose(other.horizons[1].bucket_returns[sl], baseline.horizons[1].bucket_returns[sl], atol=0, rtol=0, equal_nan=True)
            np.testing.assert_allclose(other.horizons[1].spread[sl], baseline.horizons[1].spread[sl], atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("chunk", [0, 1, 2, 3])
def test_engine_split_train_invariant_to_oos_tampering_and_prefix_truncation(chunk: int) -> None:
    """Train split equals both OOS-tampered split and true truncated historical-prefix evaluation (16 seeds)."""
    for seed in SEEDS[chunk * 4 : (chunk + 1) * 4]:
        panel = _make_panel(seed, n_times=14, n_assets=6)
        avail = panel.datetimes
        exits = np.broadcast_to((avail + pd.Timedelta(hours=1)).tz_convert("UTC").tz_localize(None).to_numpy()[:, None], panel.factor.shape).copy()
        entries = np.broadcast_to(avail.tz_convert("UTC").tz_localize(None).to_numpy()[:, None], panel.factor.shape).copy()
        split = SplitConfig(train_end=avail[7], oos_start=avail[9])
        tf, tr = panel.factor.copy(), panel.returns[1].copy()
        tf[9:], tr[9:] = 1e6, np.nan
        tampered = EvaluationPanel(panel.datetimes, panel.assets, tf, {1: tr},
                                   {1: panel.valid[1] & np.isfinite(tf) & np.isfinite(tr)}, panel._index, panel._columns)
        prefix_panel = _slice_panel(panel, 8)

        for mode in ("cross_sectional", "time_series"):
            engine = EvaluationEngine(analysis_mode=mode, frequency="bar")
            kwargs = (dict(split=split, signal_available_at=avail, exit_timestamps={1: exits}, n_quantiles=3, hac_lag=0)
                      if mode == "cross_sectional"
                      else dict(split=split, signal_available_at=avail, entry_timestamps={1: entries},
                                exit_timestamps={1: exits}, n_quantiles=3, block_length=2, seed=seed, n_boot=8, min_valid_replicates=3))
            base_train = engine.evaluate(panel, **kwargs).splits["train"]
            assert base_train.split_purged_count[1] == 0
            new_train = engine.evaluate(tampered, **kwargs).splits["train"]
            assert new_train.fit_identity == base_train.fit_identity
            if mode == "cross_sectional":
                prefix_stats = evaluate_cross_section(prefix_panel, frequency="bar", n_quantiles=3, hac_lag=0)
                np.testing.assert_allclose(new_train.statistics.horizons[1].ic.values, base_train.statistics.horizons[1].ic.values, atol=0, rtol=0, equal_nan=True)
                np.testing.assert_allclose(prefix_stats.horizons[1].ic.values, base_train.statistics.horizons[1].ic.values, atol=0, rtol=0, equal_nan=True)
                np.testing.assert_array_equal(prefix_stats.quantiles.labels, base_train.statistics.quantiles.labels)
            else:
                prefix_stats = evaluate_time_series(prefix_panel, {1: (entries[:8], exits[:8])}, n_quantiles=3,
                                                    block_length=2, seed=seed, n_boot=8, min_valid_replicates=3)
                for asset in panel.assets:
                    a = new_train.statistics.horizons[1].instruments[asset]
                    b = base_train.statistics.horizons[1].instruments[asset]
                    c = prefix_stats.horizons[1].instruments[asset]
                    np.testing.assert_allclose(a.ic.values, b.ic.values, atol=0, rtol=0, equal_nan=True)
                    np.testing.assert_allclose(c.ic.values, b.ic.values, atol=0, rtol=0, equal_nan=True)
                    np.testing.assert_array_equal(a.ic.counts, b.ic.counts)
                    np.testing.assert_array_equal(c.ic.counts, b.ic.counts)


@pytest.mark.parametrize("chunk", [0, 1, 2, 3])
def test_spearman_positive_affine_invariance_and_negation_symmetry(chunk: int) -> None:
    """Rank IC is non-degenerate, invariant to a*x+b (a>0), and flips sign under -x (16 seeds)."""
    for seed in SEEDS[chunk * 4 : (chunk + 1) * 4]:
        scale = 0.01 if seed % 3 == 0 else (7.5 if seed % 3 == 1 else 0.5 + 0.3 * seed)
        shift = -100.0 if seed % 2 == 0 else 42.0 + seed
        panel = _make_panel(seed, n_times=10, n_assets=9)
        x, y, valid = panel.factor, panel.returns[1], panel.valid[1]
        base = kernels.spearman(x, y, valid=valid, min_samples=3)
        finite = base.values[np.isfinite(base.values)]
        assert finite.size >= len(base.values) // 2 and np.any(np.abs(finite) > 0.05)

        scaled = kernels.spearman(scale * x + shift, y, valid=valid, min_samples=3)
        negated = kernels.spearman(-x, y, valid=valid, min_samples=3)
        np.testing.assert_allclose(scaled.values, base.values, atol=1e-12, rtol=0, equal_nan=True)
        np.testing.assert_array_equal(scaled.counts, base.counts)
        np.testing.assert_array_equal(scaled.reasons, base.reasons)
        np.testing.assert_allclose(negated.values, -base.values, atol=1e-12, rtol=0, equal_nan=True)
        cs_base = evaluate_cross_section(panel, frequency="bar", hac_lag=0, min_samples=3)
        cs_aff = evaluate_cross_section(EvaluationPanel(panel.datetimes, panel.assets, scale * x + shift, panel.returns, panel.valid, panel._index, panel._columns), frequency="bar", hac_lag=0, min_samples=3)
        np.testing.assert_allclose(cs_aff.horizons[1].ic.values, cs_base.horizons[1].ic.values, atol=1e-12, rtol=0, equal_nan=True)


@pytest.mark.parametrize("shape", [(0, 0), (0, 4), (4, 0), (3, 1), (3, 5)])
def test_degenerate_boundary_panels_never_crash(shape: tuple[int, int]) -> None:
    """All-NaN, constant, single-sample, and empty panels return contract NaNs and reasons."""
    all_nan, const = np.full(shape, np.nan), np.full(shape, 3.14)
    y = np.arange(max(1, shape[0] * shape[1]), dtype=float)[: shape[0] * shape[1]].reshape(shape)
    for method in (kernels.spearman, kernels.pearson):
        res_nan = method(all_nan, y)
        assert res_nan.values.shape == (shape[0],) and np.isnan(res_nan.values).all()
        assert all(r == "insufficient_cross_section" for r in res_nan.reasons)
        res_const = method(const, y)
        assert np.isnan(res_const.values).all()
        if shape[1] >= 2:
            assert all(r == "constant_factor" for r in res_const.reasons)
    q_nan = kernels.quantile_buckets(all_nan, 4)
    assert q_nan.labels.shape == shape and (q_nan.labels == 0).all() and (q_nan.n_bins == 0).all()
    hac_empty = bartlett_hac(np.array([np.nan, np.nan]))
    assert np.isnan(hac_empty.variance) and hac_empty.reason == "insufficient_valid_cross_sections"
