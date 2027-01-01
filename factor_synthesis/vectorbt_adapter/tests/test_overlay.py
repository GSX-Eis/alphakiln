"""Unit tests for portfolio-overlay logic in VectorBTBacktestRunner.

Covers turnover-control selection (banding hysteresis + tranche throttle),
risk-aware weighting (inverse-vol / signal / max-weight cap) and the
endogenous tail-risk exposure schedule (vol targeting / drawdown control).
These exercise the pure overlay helpers without running a full VectorBT
simulation so they stay fast and deterministic.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from factor_synthesis.vectorbt_adapter.backtest_runner import VectorBTBacktestRunner
from factor_synthesis.vectorbt_adapter.equity_runner import (
    apply_max_weight_cap,
    compute_exposure_by_date,
    load_external_regime_signal,
    mvo_weights,
    parse_overlay_config,
    shrunk_covariance,
    trailing_volatility,
)
from factor_synthesis.vectorbt_adapter.slot_provider import apply_magnitude_caps
from utils.trading_calendar import TradingCalendar


def _runner(overlay: dict) -> VectorBTBacktestRunner:
    cfg = {"top_k_strategy": {"top_k": 5, **overlay}}
    return VectorBTBacktestRunner(cfg)


class TestOverlayConfig:
    def test_defaults_inactive(self):
        runner = _runner({})
        assert runner.overlay_active is False

    def test_banding_activates(self):
        runner = _runner({"banding": {"enabled": True}})
        assert runner.overlay_active is True

    def test_equal_weight_not_active(self):
        runner = _runner({"weighting": {"scheme": "equal"}})
        assert runner.overlay_active is False

    def test_inverse_vol_activates(self):
        runner = _runner({"weighting": {"scheme": "inverse_vol"}})
        assert runner.overlay_active is True

    def test_raw_score_activates(self):
        runner = _runner({"weighting": {"scheme": "raw_score"}})
        assert runner.overlay_active is True

    def test_max_weight_activates(self):
        runner = _runner({"weighting": {"max_weight": 0.2}})
        assert runner.overlay_active is True

    def test_single_tranche_not_active(self):
        runner = _runner({"tranches": {"enabled": True, "n_tranches": 1}})
        assert runner.overlay_active is False


class TestSelectionOverlays:
    def _ranked(self, n: int) -> pd.Series:
        return pd.Series(
            np.linspace(1.0, 0.0, n),
            index=[f"S{i:03d}" for i in range(n)],
        )

    def test_no_overlay_is_plain_topk(self):
        runner = _runner({})
        ranked = self._ranked(100)
        # overlay inactive -> helper still mirrors head(k) when called directly
        selected = runner._select_with_overlays(ranked, 5, set())
        assert selected == ["S000", "S001", "S002", "S003", "S004"]

    def test_banding_retains_held_in_sell_band(self):
        runner = _runner(
            {"banding": {"enabled": True, "buy_rank_pct": 0.04, "sell_rank_pct": 0.10}}
        )
        ranked = self._ranked(100)
        # A held name now ranked 7th (inside 10% sell band) should be retained
        held = {"S007"}
        selected = runner._select_with_overlays(ranked, 5, held)
        assert "S007" in selected
        assert len(selected) == 5

    def test_banding_fills_topk_from_empty_book(self):
        runner = _runner(
            {"banding": {"enabled": True, "buy_rank_pct": 0.04, "sell_rank_pct": 0.10}}
        )
        selected = runner._select_with_overlays(self._ranked(100), 5, set())
        assert selected == ["S000", "S001", "S002", "S003", "S004"]

    def test_banding_drops_held_outside_sell_band(self):
        runner = _runner(
            {"banding": {"enabled": True, "buy_rank_pct": 0.04, "sell_rank_pct": 0.10}}
        )
        ranked = self._ranked(100)
        held = {"S050"}  # ranked 50th, far outside 10% band
        selected = runner._select_with_overlays(ranked, 5, held)
        assert "S050" not in selected

    def test_tranche_throttles_new_entries(self):
        base = {"banding": {"enabled": True, "buy_rank_pct": 0.10, "sell_rank_pct": 0.20}}
        ranked = self._ranked(100)
        held = {"S050", "S051", "S052"}  # all stale, would all be replaced
        no_tranche = _runner(base)
        full = no_tranche._select_with_overlays(ranked, 5, held)
        new_full = [s for s in full if s not in held]

        tranche = _runner({**base, "tranches": {"enabled": True, "n_tranches": 5}})
        throttled = tranche._select_with_overlays(ranked, 5, held)
        new_throttled = [s for s in throttled if s not in held]
        # tranche throttle must not add more new names than the no-throttle case
        assert len(new_throttled) <= len(new_full)
        assert len(new_throttled) <= 1  # ceil(5/5) == 1

    def test_selection_diagnostic_keeps_actual_books(self):
        runner = _runner({})
        runner._record_selection_diagnostic(
            date=pd.Timestamp("2023-01-03"),
            pool_count=3,
            valid_score_count=3,
            tradeable_count=3,
            ranked=pd.Series([3.0, 2.0, 1.0], index=["C", "A", "B"]),
            selected=["C", "A"],
            previous_holdings={"A", "B"},
        )
        row = runner._selection_diagnostics[0]
        assert row["selected_stocks"] == ["A", "C"]
        assert row["previous_holdings"] == ["A", "B"]


class TestWeighting:
    def test_mvo_records_fallback_state(self, monkeypatch):
        runner = _runner({"weighting": {"scheme": "mvo", "max_weight": 0.2}})
        monkeypatch.setattr(runner, "_mvo_weights", lambda *args, **kwargs: None)
        selected = ["A", "B", "C", "D", "E"]

        weights = runner._compute_overlay_weights(
            selected,
            pd.Series([5, 4, 3, 2, 1], index=selected),
            pd.DataFrame(),
            "2024-01-02",
        )

        assert sum(weights.values()) == pytest.approx(1.0)
        assert runner._mvo_diagnostics == [
            {"date": "2024-01-02", "state": "fallback_signal"}
        ]

    def test_equal_weights_sum_to_one(self):
        runner = _runner({"weighting": {"scheme": "equal"}})
        w = runner._compute_overlay_weights(["A", "B", "C", "D"], pd.Series(dtype=float), pd.DataFrame(), None)
        assert abs(sum(w.values()) - 1.0) < 1e-9
        assert all(abs(v - 0.25) < 1e-9 for v in w.values())

    def test_signal_weighting_monotonic(self):
        runner = _runner({"weighting": {"scheme": "signal"}})
        # selected is already best-first
        w = runner._compute_overlay_weights(["A", "B", "C"], pd.Series(dtype=float), pd.DataFrame(), None)
        assert w["A"] > w["B"] > w["C"]
        assert abs(sum(w.values()) - 1.0) < 1e-9

    def test_raw_score_preserves_positive_magnitudes(self):
        runner = _runner({"weighting": {"scheme": "raw_score"}})
        w = runner._compute_overlay_weights(
            ["A", "B", "C"], pd.Series({"A": 2.0, "B": 6.0, "C": -1.0}), pd.DataFrame(), None
        )
        assert w == {"A": 0.25, "B": 0.75, "C": 0.0}

    def test_raw_score_falls_back_equal_when_no_positive_score(self):
        runner = _runner({"weighting": {"scheme": "raw_score"}})
        w = runner._compute_overlay_weights(
            ["A", "B"], pd.Series({"A": float("nan"), "B": -1.0}), pd.DataFrame(), None
        )
        assert w == {"A": 0.5, "B": 0.5}

    def test_inverse_vol_weighting(self):
        dates = pd.date_range("2023-01-01", periods=40, freq="B")
        # A: low vol (small wiggle), B: high vol (big wiggle)
        a = 100 + np.sin(np.arange(40)) * 0.1
        b = 100 + np.sin(np.arange(40)) * 5.0
        price = pd.DataFrame({"A": a, "B": b}, index=dates)
        runner = _runner({"weighting": {"scheme": "inverse_vol", "vol_lookback_days": 20}})
        w = runner._compute_overlay_weights(["A", "B"], pd.Series(dtype=float), price, dates[-1])
        assert w["A"] > w["B"]  # low-vol name gets more weight
        assert abs(sum(w.values()) - 1.0) < 1e-9

    def test_max_weight_cap_redistributes(self):
        runner = _runner({"weighting": {"scheme": "signal", "max_weight": 0.3}})
        w = runner._compute_overlay_weights(["A", "B", "C", "D"], pd.Series(dtype=float), pd.DataFrame(), None)
        assert all(v <= 0.3 + 1e-9 for v in w.values())
        assert abs(sum(w.values()) - 1.0) < 1e-9

    def test_max_weight_cap_infeasible_leaves_excess_in_cash(self):
        runner = _runner({"weighting": {"scheme": "signal"}})
        # C3: cap * n < 1 -> cap each at max_weight and leave remaining 0.8 in cash
        capped = runner._apply_max_weight_cap({"A": 0.6, "B": 0.4}, 0.1)
        assert capped["A"] == pytest.approx(0.1, abs=1e-12)
        assert capped["B"] == pytest.approx(0.1, abs=1e-12)
        assert sum(capped.values()) == pytest.approx(0.2, abs=1e-12)
        assert max(capped.values()) <= 0.1 + 1e-9

    def test_max_weight_cap_locks_capped_with_zero_weights_c1_c2(self, caplog):
        # C1: zero weight C=0 must never receive excess and capped A/B stay locked at 0.40
        runner = _runner({"weighting": {"scheme": "raw_score", "max_weight": 0.40}})
        c1 = runner._apply_max_weight_cap({"A": 0.94, "B": 0.06, "C": 0.0}, 0.40)
        assert c1["A"] == pytest.approx(0.40, abs=1e-12)
        assert c1["B"] == pytest.approx(0.40, abs=1e-12)
        assert c1["C"] == pytest.approx(0.0, abs=1e-12)
        assert sum(c1.values()) == pytest.approx(0.80, abs=1e-12)

        # C2: all-positive weights converge to exact 0.40 / 0.40 / 0.20 (sum = 1.0)
        c2 = runner._apply_max_weight_cap({"A": 0.80, "B": 0.15, "C": 0.05}, 0.40)
        assert c2["A"] == pytest.approx(0.40, abs=1e-12)
        assert c2["B"] == pytest.approx(0.40, abs=1e-12)
        assert c2["C"] == pytest.approx(0.20, abs=1e-12)
        assert sum(c2.values()) == pytest.approx(1.0, abs=1e-12)

        # compute_overlay_weights warns about cash retention rather than equal fallback
        with caplog.at_level("WARNING"):
            w = runner._compute_overlay_weights(
                ["A", "B", "C"],
                pd.Series({"A": 0.94, "B": 0.06, "C": -0.10}),
                pd.DataFrame(),
                None,
            )
        assert w == pytest.approx({"A": 0.40, "B": 0.40, "C": 0.0}, abs=1e-12)
        assert any("cash" in rec.message for rec in caplog.records)

    @pytest.mark.parametrize("case_idx", range(20))
    def test_max_weight_cap_random_nonneg_invariants_c4(self, case_idx: int):
        # C4: 20 deterministic random non-negative normalized weight vectors + edge shapes
        runner = _runner({"weighting": {"scheme": "raw_score"}})
        rng = np.random.default_rng(2233 + case_idx)
        n = int(rng.integers(2, 9))
        names = [f"S{i}" for i in range(n)]
        if case_idx == 0:
            raw = np.array([1.0] + [0.0] * (n - 1), dtype=float)
        elif case_idx == 1:
            raw = np.ones(n, dtype=float)
        elif case_idx == 2:
            raw = np.array([0.72, 0.20, 0.08] + [0.0] * max(0, n - 3), dtype=float)[:n]
        else:
            raw = rng.dirichlet(np.ones(n))
            zero_mask = rng.random(n) < 0.35
            if not zero_mask.all():
                raw[zero_mask] = 0.0
        raw = raw / raw.sum()
        weights = dict(zip(names, raw.tolist()))
        zero_names = {s for s, val in weights.items() if val == 0.0}
        max_weight = float(rng.uniform(0.05, 1.0))

        capped = runner._apply_max_weight_cap(weights, max_weight)
        assert set(capped) == set(weights)
        assert all(math.isfinite(v) and v >= 0.0 for v in capped.values())
        assert max(capped.values()) <= max_weight + 1e-9
        assert sum(capped.values()) <= 1.0 + 1e-9
        for s in zero_names:
            assert capped[s] == 0.0

    def test_max_weight_cap_rejects_non_finite_inputs(self):
        runner = _runner({"weighting": {"scheme": "signal"}})
        with pytest.raises(ValueError, match="finite"):
            runner._apply_max_weight_cap({"A": 0.6, "B": 0.4}, float("nan"))
        with pytest.raises(ValueError, match="non-finite"):
            runner._apply_max_weight_cap({"A": float("nan"), "B": 0.4}, 0.5)

    @pytest.mark.parametrize("cap", [0.0, -0.1])
    def test_max_weight_cap_rejects_non_positive(self, cap: float):
        runner = _runner({"weighting": {"scheme": "raw_score"}})
        with pytest.raises(ValueError, match="max_weight"):
            runner._apply_max_weight_cap({"A": 0.6, "B": 0.4}, cap)
        with pytest.raises(ValueError, match="max_weight"):
            _runner({"weighting": {"scheme": "raw_score", "max_weight": cap}})

    def test_apply_magnitude_caps_waterfill_and_constraints(self):
        # 2-level cascade (CB1 slice): excess from B overflows C and drains into D/E.
        two_level = apply_magnitude_caps(
            {"B": 0.30 / 0.65, "C": 0.20 / 0.65, "D": 0.10 / 0.65, "E": 0.05 / 0.65},
            {"B": 0.35, "C": 0.35, "D": 0.35, "E": 0.35},
            tol=1e-9,
        )
        assert two_level == pytest.approx(
            {"B": 0.35, "C": 0.35, "D": 0.20, "E": 0.10}, abs=1e-12
        )

        # 3-level cascade: A -> B -> C -> D/E preserving D:E == 7:3.
        three_level = apply_magnitude_caps(
            {"A": 0.51, "B": 0.24, "C": 0.15, "D": 0.07, "E": 0.03},
            {k: 0.25 for k in ("A", "B", "C", "D", "E")},
        )
        assert three_level == pytest.approx(
            {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.175, "E": 0.075}, abs=1e-12
        )

        # Signed (long/short), heterogeneous caps, zero-weight isolation, cap <= 0 zeroing.
        signed = apply_magnitude_caps(
            {
                "L1": 0.50,
                "L2": 0.25,
                "L3": 0.15,
                "Z": 0.0,
                "C0": 0.10,
                "Cneg": -0.05,
                "S1": -0.50,
                "S2": -0.25,
                "S3": -0.15,
            },
            {
                "L1": 0.30,
                "L2": 0.30,
                "L3": 0.40,
                "Z": 0.50,
                "C0": 0.0,
                "Cneg": -0.1,
                "S1": 0.30,
                "S2": 0.30,
                "S3": 0.40,
            },
        )
        assert signed == pytest.approx(
            {
                "L1": 0.30,
                "L2": 0.30,
                "L3": 0.40,
                "Z": 0.0,
                "C0": 0.0,
                "Cneg": 0.0,
                "S1": -0.30,
                "S2": -0.30,
                "S3": -0.35,
            },
            abs=1e-12,
        )

        # True headroom exhaustion leaves residual in cash.
        exhausted = apply_magnitude_caps(
            {"A": 0.60, "B": 0.30, "C": 0.10},
            {"A": 0.35, "B": 0.35, "C": 0.20},
        )
        assert exhausted == pytest.approx({"A": 0.35, "B": 0.35, "C": 0.20}, abs=1e-12)

    @pytest.mark.parametrize("case_idx", range(20))
    def test_apply_magnitude_caps_matches_apply_max_weight_cap_differential(self, case_idx: int):
        rng = np.random.default_rng(2274 + case_idx)
        n = int(rng.integers(2, 10))
        names = [f"S{i}" for i in range(n)]
        if case_idx == 0:
            raw = np.array([0.46153846, 0.30769231, 0.15384615, 0.07692308])
            names = ["B", "C", "D", "E"]
            max_weight = 0.35
        else:
            raw = rng.dirichlet(np.ones(n))
            zero_mask = rng.random(n) < 0.30
            if not zero_mask.all():
                raw[zero_mask] = 0.0
            raw = raw / raw.sum()
            max_weight = float(rng.uniform(0.08, 0.60))
        weights = dict(zip(names, raw.tolist()))
        caps = {s: max_weight for s in names}

        got_mag = apply_magnitude_caps(weights, caps)
        got_max = apply_max_weight_cap(weights, max_weight)
        assert got_mag == pytest.approx(got_max, abs=1e-11)
        assert max(abs(v) for v in got_mag.values()) <= max_weight + 1e-12
        for s, w in weights.items():
            if w == 0.0:
                assert got_mag[s] == 0.0

    @pytest.mark.parametrize(
        ("weights", "max_weight", "expected"),
        [
            (
                {"A": 0.7, "B": -0.7, "C": 0.3, "D": -0.3},
                0.5,
                {"A": 0.5, "B": -0.5, "C": 0.5, "D": -0.5},
            ),
            (
                {"A": -0.8, "B": -0.8},
                0.5,
                {"A": -0.5, "B": -0.5},
            ),
            (
                {"L1": 0.7, "L2": 0.2, "Z": 0.0, "S1": -0.7, "S2": -0.2},
                0.5,
                {"L1": 0.5, "L2": 0.4, "Z": 0.0, "S1": -0.5, "S2": -0.4},
            ),
        ],
        ids=["balanced_ls", "short_exhausted_cash", "signed_zero_isolated"],
    )
    def test_apply_max_weight_cap_signed_symmetry_and_cash_retention(
        self, weights: dict[str, float], max_weight: float, expected: dict[str, float]
    ):
        """NERE-3883 (I6): apply_max_weight_cap delegates to apply_magnitude_caps for symmetric signed capping."""
        got = apply_max_weight_cap(weights, max_weight)
        ref = apply_magnitude_caps(weights, dict.fromkeys(weights, max_weight))
        assert got == pytest.approx(expected, abs=1e-12)
        assert got == pytest.approx(ref, abs=1e-12)
        assert max(abs(v) for v in got.values()) <= max_weight + 1e-12

    @pytest.mark.parametrize(
        ("weights", "max_weight", "expected"),
        [
            (
                {"A": 0.7, "B": 2e-13, "C": 3e-13},
                1e-12,
                {"A": 1e-12, "B": 1e-12, "C": 1e-12},
            ),
            (
                {"A": -0.7, "B": -2e-13, "C": -3e-13},
                1e-12,
                {"A": -1e-12, "B": -1e-12, "C": -1e-12},
            ),
            (
                {"A": 1.2e-12, "B": 2e-13, "C": 3e-13},
                1e-12,
                {"A": 1e-12, "B": 2.8e-13, "C": 4.2e-13},
            ),
        ],
        ids=["small_cap_nonneg_full", "small_cap_short_full", "small_cap_partial_redistrib"],
    )
    def test_apply_max_weight_cap_preserves_small_positive_headroom(
        self, weights: dict[str, float], max_weight: float, expected: dict[str, float]
    ):
        """NERE-3883 R2 P1.3 (I6): small positive/signed caps scale tolerance so remaining headroom still fills."""
        got = apply_max_weight_cap(weights, max_weight)
        assert got == pytest.approx(expected, rel=1e-12, abs=1e-18)

    @pytest.mark.parametrize("case_idx", range(20))
    def test_apply_max_weight_cap_signed_differential_matches_magnitude_caps(
        self, case_idx: int
    ):
        """NERE-3883 (I6): 20 random signed portfolios match apply_magnitude_caps with same-sign conservation."""
        rng = np.random.default_rng(3883 + case_idx)
        n = int(rng.integers(2, 10))
        names = [f"S{i}" for i in range(n)]
        signs = rng.choice([-1.0, 0.0, 1.0], size=n, p=[0.4, 0.2, 0.4])
        if not np.any(signs < 0):
            signs[0] = -1.0
        raw = rng.uniform(0.05, 1.0, size=n) * signs
        gross = float(np.abs(raw).sum())
        if gross > 0:
            raw = raw / gross * float(rng.uniform(0.8, 2.0))
        weights = dict(zip(names, raw.tolist()))
        max_weight = float(rng.uniform(0.08, 0.60))

        got = apply_max_weight_cap(weights, max_weight)
        ref = apply_magnitude_caps(weights, dict.fromkeys(names, max_weight))
        assert got == pytest.approx(ref, abs=1e-12)
        assert all(abs(v) <= max_weight + 1e-12 for v in got.values())
        for s, w in weights.items():
            if w == 0.0:
                assert got[s] == 0.0
            else:
                assert math.copysign(1.0, got[s]) == math.copysign(1.0, w)
        assert sum(v for v in got.values() if v > 0) <= sum(v for v in weights.values() if v > 0) + 1e-11
        assert sum(-v for v in got.values() if v < 0) <= sum(-v for v in weights.values() if v < 0) + 1e-11

    @pytest.mark.parametrize("sign", [1, -1])
    @pytest.mark.parametrize("total,tol", [(1.0, 1e-12), (100_000.0, 1e-9)])
    def test_apply_magnitude_caps_tiny_nonzero_weight(self, sign, total, tol):
        weights = {"A": sign * (total - tol / 2), "B": sign * tol / 2, "Z": 0.0}
        caps = dict.fromkeys(weights, 0.6 * total)
        got = apply_magnitude_caps(weights, caps, tol=tol)
        assert got == pytest.approx(
            {"A": sign * 0.6 * total, "B": sign * 0.4 * total, "Z": 0.0},
            rel=1e-12,
            abs=tol,
        )
        assert sum(map(abs, got.values())) == pytest.approx(total, abs=tol)

    def test_apply_magnitude_caps_large_portfolio_and_invalid_inputs(self):
        # Large portfolio (>100 names) verifies cap convergence under len(result) + 1 bound.
        weights = {f"S{i:03d}": 0.015 if i < 105 else 0.001 for i in range(120)}
        caps = {s: 0.01 for s in weights}
        capped = apply_magnitude_caps(weights, caps)
        assert all(abs(v) <= 0.01 + 1e-12 for v in capped.values())
        assert sum(capped.values()) == pytest.approx(min(sum(weights.values()), len(weights) * 0.01), abs=1e-9)

        with pytest.raises(ValueError, match="non-finite"):
            apply_magnitude_caps({"A": float("nan"), "B": 0.5}, {"A": 0.5, "B": 0.5})
        with pytest.raises(ValueError, match="NaN"):
            apply_magnitude_caps({"A": 0.5, "B": 0.5}, {"A": float("nan"), "B": 0.5})
        with pytest.raises(ValueError, match="tol"):
            apply_magnitude_caps({"A": 0.5}, {"A": 0.4}, tol=-1e-9)


class TestExposureSchedule:
    def _returns(self, vals) -> pd.Series:
        dates = pd.date_range("2023-01-01", periods=len(vals), freq="B")
        return pd.Series(vals, index=dates)

    def test_vol_targeting_scales_down_high_vol(self):
        runner = _runner(
            {
                "risk_overlay": {
                    "vol_targeting": {
                        "enabled": True,
                        "target_annual_vol": 0.10,
                        "lookback_days": 10,
                        "min_exposure": 0.1,
                        "max_exposure": 1.0,
                    }
                }
            }
        )
        # high realized vol -> exposure < 1
        rng = np.random.default_rng(0)
        rets = self._returns(rng.normal(0, 0.05, 60))
        reb_dates = list(rets.index[::10])
        exposure = runner._compute_exposure_by_date(rets, reb_dates, pd.DataFrame(), [])
        later = [v for d, v in exposure.items() if d > rets.index[15]]
        assert later
        assert all(v < 1.0 for v in later)

    def test_drawdown_control_derisks(self):
        runner = _runner(
            {
                "risk_overlay": {
                    "drawdown_control": {
                        "enabled": True,
                        "derisk_dd": -0.05,
                        "derisk_exposure": 0.5,
                        "exit_dd": -0.50,
                        "reentry_dd": -0.02,
                    }
                }
            }
        )
        # steady losses build a drawdown beyond -5%
        rets = self._returns([-0.01] * 40)
        reb_dates = list(rets.index[::5])
        exposure = runner._compute_exposure_by_date(rets, reb_dates, pd.DataFrame(), [])
        later = [v for d, v in exposure.items() if d > rets.index[20]]
        assert later
        assert all(v <= 0.5 + 1e-9 for v in later)

    def test_no_risk_overlay_returns_unit_exposure(self):
        runner = _runner({"banding": {"enabled": True}})
        rets = self._returns([0.001] * 30)
        reb_dates = list(rets.index[::5])
        exposure = runner._compute_exposure_by_date(rets, reb_dates, pd.DataFrame(), [])
        assert all(abs(v - 1.0) < 1e-9 for v in exposure.values())


class TestPartialRebalance:
    def test_activates_overlay(self):
        runner = _runner({"partial_rebalance": {"enabled": True, "trade_rate": 0.3}})
        assert runner.overlay_active is True
        assert runner.overlay["partial_rebalance"]["trade_rate"] == 0.3

    def test_blend_moves_partially_toward_target(self):
        runner = _runner(
            {"partial_rebalance": {"enabled": True, "trade_rate": 0.5, "min_weight": 0.0}}
        )
        prev = {"A": 0.5, "B": 0.5}
        target = {"B": 0.5, "C": 0.5}
        blended = runner._blend_partial_rebalance(target, prev)
        assert abs(blended["A"] - 0.25) < 1e-9
        assert abs(blended["B"] - 0.50) < 1e-9
        assert abs(blended["C"] - 0.25) < 1e-9
        assert abs(sum(blended.values()) - 1.0) < 1e-9

    def test_empty_book_jumps_to_target(self):
        runner = _runner({"partial_rebalance": {"enabled": True, "trade_rate": 0.3}})
        target = {"A": 0.5, "B": 0.5}
        assert runner._blend_partial_rebalance(target, {}) == target

    def test_dust_positions_liquidated_and_renormalized(self):
        runner = _runner(
            {"partial_rebalance": {"enabled": True, "trade_rate": 0.5, "min_weight": 0.05}}
        )
        prev = {"A": 0.04, "B": 0.96}  # A is decaying out
        target = {"B": 1.0}
        blended = runner._blend_partial_rebalance(target, prev)
        # A blends to 0.02 < min_weight -> dropped, B renormalized to 1.0
        assert "A" not in blended
        assert abs(blended["B"] - 1.0) < 1e-9

    def test_geometric_convergence_to_target(self):
        runner = _runner(
            {"partial_rebalance": {"enabled": True, "trade_rate": 0.5, "min_weight": 0.0}}
        )
        weights = {"A": 1.0}
        target = {"B": 1.0}
        for _ in range(12):
            weights = runner._blend_partial_rebalance(target, weights)
        assert weights.get("B", 0.0) > 0.999

    @pytest.mark.parametrize(
        "target,prev",
        [
            ({"A": float("nan"), "B": -0.5}, {"A": 0.5, "B": -0.5}),
            ({"A": 0.5, "B": float("inf")}, {"A": 0.5, "B": -0.5}),
            ({"A": 0.5, "B": -0.5}, {"A": float("-inf"), "B": 0.5}),
        ],
    )
    def test_nere3546_ce5_rejects_non_finite_weights(self, target, prev):
        runner = _runner(
            {"partial_rebalance": {"enabled": True, "trade_rate": 0.5, "min_weight": 0.0}}
        )
        with pytest.raises(ValueError, match="non-finite"):
            runner._blend_partial_rebalance(target, prev)

    def test_nere3546_ce5a_long_short_rotation_preserves_shorts(self):
        """CE-5a: Long-short rotation keeps shorts, net=0, gross=1."""
        runner = _runner(
            {"partial_rebalance": {"enabled": True, "trade_rate": 0.5, "min_weight": 0.02}}
        )
        blended = runner._blend_partial_rebalance(
            {"C": 0.5, "D": -0.5}, {"A": 0.5, "B": -0.5}
        )
        assert blended == pytest.approx(
            {"A": 0.25, "B": -0.25, "C": 0.25, "D": -0.25}, abs=1e-12
        )
        assert sum(blended.values()) == pytest.approx(0.0, abs=1e-12)
        assert sum(abs(v) for v in blended.values()) == pytest.approx(1.0, abs=1e-12)

    def test_nere3546_ce5b_long_short_full_reversal_has_no_fixed_point_trap(self):
        """CE-5b: Full sign reversal converges geometrically without L1 re-amplification trap."""
        runner = _runner(
            {"partial_rebalance": {"enabled": True, "trade_rate": 0.3, "min_weight": 0.0}}
        )
        target = {"A": -0.5, "B": 0.5}
        w1 = runner._blend_partial_rebalance(target, {"A": 0.5, "B": -0.5})
        assert w1 == pytest.approx({"A": 0.2, "B": -0.2}, abs=1e-12)
        w2 = runner._blend_partial_rebalance(target, w1)
        assert w2 == pytest.approx({"A": -0.01, "B": 0.01}, abs=1e-12)

        w = w2
        for _ in range(18):
            w = runner._blend_partial_rebalance(target, w)
        assert w == pytest.approx(target, abs=1e-3)

        # Over-gross prev scales down to target_gross, never up
        scaled_down = runner._blend_partial_rebalance(
            {"C": 0.5, "D": -0.5}, {"A": 1.0, "B": -1.0}
        )
        assert scaled_down == pytest.approx(
            {"A": 0.35, "B": -0.35, "C": 0.15, "D": -0.15}, abs=1e-12
        )

    def test_nere3546_ce5c_pure_short_partial_rebalance(self):
        """CE-5c (unit): Pure short book preserves negative weights during rotation."""
        runner = _runner(
            {"partial_rebalance": {"enabled": True, "trade_rate": 0.5, "min_weight": 0.02}}
        )
        blended = runner._blend_partial_rebalance({"S2": -1.0}, {"S1": -1.0})
        assert blended == pytest.approx({"S1": -0.5, "S2": -0.5}, abs=1e-12)

    @pytest.mark.parametrize(
        "prev_map",
        [{}, {"A": 0.0, "B": 0.0}, {"C": 1e-15}],
    )
    def test_nere3555_cb7_allow_zero_prev_blends_signed_and_keeps_cold_start_and_long_only(
        self, prev_map: dict[str, float]
    ):
        """CB-7 (I6): allow_zero_prev blends 0 + rate*target on signed books; default & long-only unchanged."""
        runner = _runner(
            {"partial_rebalance": {"enabled": True, "trade_rate": 0.5, "min_weight": 0.0}}
        )
        signed_target = {"A": -0.5, "B": 0.5}
        assert runner._blend_partial_rebalance(signed_target, prev_map) == pytest.approx(
            signed_target, abs=1e-12
        )
        assert runner._blend_partial_rebalance(
            signed_target, prev_map, allow_zero_prev=True
        ) == pytest.approx({"A": -0.25, "B": 0.25}, abs=1e-12)

        # min_weight filtering still applies when allow_zero_prev=True.
        filtered_runner = _runner(
            {"partial_rebalance": {"enabled": True, "trade_rate": 0.5, "min_weight": 0.3}}
        )
        assert (
            filtered_runner._blend_partial_rebalance(
                signed_target, prev_map, allow_zero_prev=True
            )
            == {}
        )

        # Pure short respects allow_zero_prev=True/False.
        assert runner._blend_partial_rebalance({"S": -1.0}, prev_map) == pytest.approx(
            {"S": -1.0}, abs=1e-12
        )
        assert runner._blend_partial_rebalance(
            {"S": -1.0}, prev_map, allow_zero_prev=True
        ) == pytest.approx({"S": -0.5}, abs=1e-12)

        # Long-only branch stays 100% unchanged regardless of allow_zero_prev.
        long_target = {"A": 0.5, "B": 0.5}
        assert runner._blend_partial_rebalance(
            long_target, prev_map, allow_zero_prev=True
        ) == pytest.approx(long_target, abs=1e-12)

    def test_nere3555_cb7_signed_reversal_through_flat_geometric_convergence(self):
        """CB-7 (I6): Reversal at trade_rate=0.5 converges geometrically after hitting flat."""
        runner = _runner(
            {"partial_rebalance": {"enabled": True, "trade_rate": 0.5, "min_weight": 0.0}}
        )
        target = {"A": -0.5, "B": 0.5}
        w1 = runner._blend_partial_rebalance(
            target, {"A": 0.5, "B": -0.5}, allow_zero_prev=True
        )
        assert w1 == {}
        w2 = runner._blend_partial_rebalance(target, w1, allow_zero_prev=True)
        assert w2 == pytest.approx({"A": -0.25, "B": 0.25}, abs=1e-12)
        w3 = runner._blend_partial_rebalance(target, w2, allow_zero_prev=True)
        assert w3 == pytest.approx({"A": -0.375, "B": 0.375}, abs=1e-12)
        w4 = runner._blend_partial_rebalance(target, w3, allow_zero_prev=True)
        assert w4 == pytest.approx({"A": -0.4375, "B": 0.4375}, abs=1e-12)


class TestCrisisGuard:
    def _runner_cg(self, **cg_kwargs) -> VectorBTBacktestRunner:
        cg = {
            "enabled": True,
            "min_triggers": 2,
            "derisk_exposure": 0.3,
            "hard_exit_triggers": 3,
            "cooldown_days": 2,
            "signals": {
                # DB-backed signals off so unit tests stay offline.
                "limit_down": {"enabled": False},
                "turnover_collapse": {"enabled": False},
                "breadth": {"enabled": True, "loss_threshold": -0.05, "breadth_threshold": 0.4},
                "spread": {"enabled": False},
            },
        }
        cg.update(cg_kwargs)
        return _runner({"risk_overlay": {"crisis_guard": cg}})

    def test_activates_risk_overlay(self):
        runner = self._runner_cg()
        assert runner.overlay_active is True
        assert runner._risk_overlay_active(runner.overlay) is True

    def test_single_signal_below_min_triggers_keeps_full_exposure(self):
        runner = self._runner_cg(min_triggers=2)
        dates = pd.date_range("2023-01-02", periods=10, freq="B")
        # all 4 pool names crash every day -> breadth fires, but it is the
        # only enabled signal and min_triggers=2 -> never de-risk
        price = pd.DataFrame(
            {f"S{i}": 100 * (0.9 ** np.arange(len(dates))) for i in range(4)}, index=dates
        )
        rets = pd.Series(-0.02, index=dates)
        exposure = runner._compute_exposure_by_date(rets, list(dates[2:]), price, list(price.columns))
        assert all(abs(v - 1.0) < 1e-9 for v in exposure.values())

    def test_min_triggers_one_breadth_derisks_with_cooldown(self):
        runner = self._runner_cg(min_triggers=1, hard_exit_triggers=9, cooldown_days=2)
        dates = pd.date_range("2023-01-02", periods=12, freq="B")
        # crash for the first 4 days, flat afterwards
        path = [0.9] * 4 + [1.0] * 8
        levels = 100 * np.cumprod(path)
        price = pd.DataFrame({f"S{i}": levels for i in range(4)}, index=dates)
        rets = pd.Series(0.0, index=dates)
        reb = list(dates)
        exposure = runner._compute_exposure_by_date(rets, reb, price, list(price.columns))
        # day after a crash day -> derisk_exposure
        assert abs(exposure[dates[2]] - 0.3) < 1e-9
        # cooldown keeps the book de-risked right after the crash stops
        assert abs(exposure[dates[5]] - 0.3) < 1e-9
        assert abs(exposure[dates[6]] - 0.3) < 1e-9
        # exposure recovers once cooldown has elapsed
        assert abs(exposure[dates[-1]] - 1.0) < 1e-9

    def test_hard_exit_zeroes_exposure(self):
        runner = self._runner_cg(min_triggers=1, hard_exit_triggers=1, cooldown_days=0)
        dates = pd.date_range("2023-01-02", periods=6, freq="B")
        levels = 100 * np.cumprod([0.9] * 6)
        price = pd.DataFrame({f"S{i}": levels for i in range(4)}, index=dates)
        rets = pd.Series(0.0, index=dates)
        exposure = runner._compute_exposure_by_date(rets, list(dates[2:]), price, list(price.columns))
        assert all(v == 0.0 for v in exposure.values())

    @pytest.mark.parametrize("scale_k", [0.01, 3.7, 100.0])
    def test_nere3546_ce3a_breadth_excludes_nan_denominator_and_is_scale_invariant(
        self, scale_k: float
    ):
        """CE-3a & I7: 6 NaN + 4 active names down -8% yields breadth 1.0 and triggers derisk."""
        dates = pd.bdate_range("2024-01-02", periods=5)
        cols = [f"S{i}" for i in range(10)]
        prices = pd.DataFrame(np.nan, index=dates, columns=cols)
        for col in cols[:4]:
            prices[col] = np.array([100.0, 100.0, 92.0, 92.0, 92.0]) * scale_k

        runner = _runner(
            {
                "risk_overlay": {
                    "breadth_filter": {
                        "enabled": True,
                        "loss_threshold": -0.05,
                        "breadth_threshold": 0.5,
                        "derisk_exposure": 0.5,
                    },
                    "crisis_guard": {
                        "enabled": True,
                        "min_triggers": 1,
                        "hard_exit_triggers": 9,
                        "derisk_exposure": 0.4,
                        "cooldown_days": 0,
                        "signals": {
                            "limit_down": {"enabled": False},
                            "turnover_collapse": {"enabled": False},
                            "spread": {"enabled": False},
                            "breadth": {
                                "enabled": True,
                                "loss_threshold": -0.05,
                                "breadth_threshold": 0.5,
                            },
                        },
                    },
                }
            }
        )
        votes = runner._crisis_guard_vote_series(
            runner.overlay["risk_overlay"]["crisis_guard"], cols, prices
        )
        assert len(votes) == 1
        assert bool(votes[0].loc[dates[2]]) is True
        assert bool(votes[0].loc[dates[3]]) is False

        rets = pd.Series(0.0, index=dates)
        exposure = runner._compute_exposure_by_date(rets, [dates[3]], prices, cols)
        # Both breadth_filter (0.5) and crisis_guard (0.4) fire on dates[2] -> 0.20 at dates[3]
        assert exposure[dates[3]] == pytest.approx(0.20, abs=1e-12)

    def test_nere3546_ce3b_all_nan_roll_day_does_not_trigger_or_fallback_to_prior_crash(self):
        """CE-3b (I3): All-NaN roll day after crash yields NaN breadth -> False, exposure=1.0."""
        dates = pd.bdate_range("2024-01-02", periods=5)
        cols = ["S0", "S1", "S2", "S3"]
        rets_panel = pd.DataFrame(
            [
                [0.0, 0.0, 0.0, 0.0],
                [-0.10, -0.10, -0.10, -0.10],
                [np.nan, np.nan, np.nan, np.nan],
                [0.01, 0.01, 0.01, 0.01],
                [0.0, 0.0, 0.0, 0.0],
            ],
            index=dates,
            columns=cols,
        )
        price_stub = pd.DataFrame(100.0, index=dates, columns=cols)
        price_stub.attrs["continuous_returns"] = rets_panel

        runner = _runner(
            {
                "risk_overlay": {
                    "breadth_filter": {
                        "enabled": True,
                        "loss_threshold": -0.05,
                        "breadth_threshold": 0.5,
                        "derisk_exposure": 0.5,
                    },
                    "crisis_guard": {
                        "enabled": True,
                        "min_triggers": 1,
                        "hard_exit_triggers": 9,
                        "derisk_exposure": 0.4,
                        "cooldown_days": 0,
                        "signals": {
                            "limit_down": {"enabled": False},
                            "turnover_collapse": {"enabled": False},
                            "spread": {"enabled": False},
                            "breadth": {
                                "enabled": True,
                                "loss_threshold": -0.05,
                                "breadth_threshold": 0.5,
                            },
                        },
                    },
                }
            }
        )
        from factor_synthesis.vectorbt_adapter.equity_runner.risk_overlay import (
            _loss_breadth_series,
        )

        breadth = _loss_breadth_series(rets_panel, -0.05)
        assert float(breadth.loc[dates[1]]) == pytest.approx(1.0, abs=1e-12)
        assert pd.isna(breadth.loc[dates[2]])

        votes = runner._crisis_guard_vote_series(
            runner.overlay["risk_overlay"]["crisis_guard"], cols, price_stub
        )
        assert len(votes) == 1
        assert bool(votes[0].loc[dates[1]]) is True
        assert bool(votes[0].loc[dates[2]]) is False

        exposure = runner._compute_exposure_by_date(
            pd.Series(0.0, index=dates), [dates[2], dates[3]], price_stub, cols
        )
        # dates[2] reacts to dates[1] crash; dates[3] reacts to dates[2] all-NaN roll -> 1.0
        assert exposure[dates[2]] == pytest.approx(0.20, abs=1e-12)
        assert exposure[dates[3]] == pytest.approx(1.0, abs=1e-12)

    def test_nere3546_ce3c_strict_returns_and_limit_down_reject_gaps_and_nonpositive(self):
        """CE-3c (I1): Suspended/<=0 prices produce NaN returns and are excluded from limit-down."""
        from factor_synthesis.vectorbt_adapter.slot_provider import (
            SlotDataProvider,
            risk_breadth_returns,
            strict_returns_from_prices,
        )

        dates = pd.bdate_range("2024-01-02", periods=6)
        prices = pd.DataFrame(
            {
                "GAP": [100.0, np.nan, np.nan, 80.0, np.nan, 75.0],
                "NONPOS": [100.0, 0.0, 100.0, -5.0, 100.0, np.inf],
            },
            index=dates,
        )
        r_strict = strict_returns_from_prices(prices)
        assert r_strict.isna().all().all()
        r_breadth = risk_breadth_returns(
            prices, ["GAP", "NONPOS"], attr_rets=None, concrete_df=None
        )
        assert r_breadth is not None and r_breadth.isna().all().all()
        assert trailing_volatility(["GAP", "NONPOS"], prices, dates[-1], 6) == {
            "GAP": None,
            "NONPOS": None,
        }

        provider = SlotDataProvider(frequency="1d")
        spread_frame = pd.DataFrame(
            {
                "date": list(dates[:4]) * 2,
                "index_code": ["MICRO"] * 4 + ["BENCH"] * 4,
                "close": [100.0, np.nan, np.nan, 80.0, 100.0, 101.0, 102.0, 103.0],
            }
        )
        z = provider._compute_spread_z(
            spread_frame,
            "MICRO",
            "BENCH",
            {"spread_window_days": 1, "zscore_window_days": 20},
            ("k",),
        )
        assert z is not None and list(z.index) == list(dates[:4]) and z.isna().all()

        # pool_limit_down_fraction excludes close=NaN and close<=0 from denominator
        d0 = pd.Timestamp("2024-01-02", tz="UTC")
        d1 = pd.Timestamp("2024-01-03", tz="UTC")
        bars_mixed = pd.DataFrame(
            {
                "timestamp_utc": [d0, d0, d0, d1, d1],
                "close": [9.0, np.nan, 0.0, np.nan, -1.0],
                "low_limit": [9.0, 9.0, 9.0, 9.0, 9.0],
                "paused": [0, 0, 0, 0, 0],
            }
        )
        fake_slot = SimpleNamespace(
            bar_feed=SimpleNamespace(read_execution_bars=lambda *a, **k: bars_mixed)
        )
        provider._resolve_slot_and_conn = lambda *a, **k: (fake_slot, None, None)
        provider._window_utc_bounds = lambda *a, **k: (d0, d1)
        frac = provider.pool_limit_down_fraction(["S0", "S1", "S2"], None, None)
        assert frac is not None
        assert list(frac.index) == [d0, d1]
        assert float(frac.loc[d0]) == pytest.approx(1.0, abs=1e-12)
        assert pd.isna(frac.loc[d1])

        bars_all_bad = pd.DataFrame(
            {
                "timestamp_utc": [d0, d0],
                "close": [np.nan, -2.0],
                "low_limit": [9.0, 9.0],
            }
        )
        fake_slot_bad = SimpleNamespace(
            bar_feed=SimpleNamespace(read_execution_bars=lambda *a, **k: bars_all_bad)
        )
        provider._resolve_slot_and_conn = lambda *a, **k: (fake_slot_bad, None, None)
        assert provider.pool_limit_down_fraction(["S0", "S1"], None, None) is None

    def test_nere3546_p1_1_empty_limit_down_session_does_not_reuse_prior_vote(self):
        """P1-1 (#3): All-invalid limit-down session preserves date slot as NaN -> False vote."""
        from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider

        dates = pd.bdate_range("2024-01-02", periods=4)
        bars = pd.DataFrame(
            {
                "session_id": dates[:2],
                "timestamp_utc": dates[:2].tz_localize("UTC"),
                "close": [9.0, np.nan],
                "low_limit": [9.0, 9.0],
            }
        )
        provider = SlotDataProvider(frequency="1d")
        feed = SimpleNamespace(read_execution_bars=lambda *a, **k: bars)
        provider._resolve_slot_and_conn = lambda *a, **k: (SimpleNamespace(bar_feed=feed), None, None)
        provider._window_utc_bounds = lambda *a, **k: (dates[0], dates[-1])
        cg = {
            "enabled": True,
            "min_triggers": 1,
            "hard_exit_triggers": 2,
            "derisk_exposure": 0.5,
            "cooldown_days": 0,
            "signals": {
                "limit_down": {"enabled": True, "fraction_threshold": 0.5},
                "breadth": {"enabled": False},
                "turnover_collapse": {"enabled": False},
                "spread": {"enabled": False},
            },
        }
        risk = parse_overlay_config({"risk_overlay": {"crisis_guard": cg}})["risk_overlay"]
        exposure = compute_exposure_by_date(
            pd.Series(0.0, index=dates),
            list(dates[1:3]),
            pd.DataFrame({"A": 10.0}, index=dates),
            ["A"],
            risk,
            slot_provider=provider,
        )
        assert exposure == {dates[1]: 0.5, dates[2]: 1.0}

    def test_nere3546_p1_2_spread_z_excludes_missing_and_nonpositive_endpoints(self):
        """P1-2 (CE-3c) & H3: Warm-history spread z-score masks gap/<=0 without compressing rolling windows."""
        from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider

        dates = pd.bdate_range("2024-01-02", periods=60)
        t = np.arange(len(dates), dtype=float)
        micro = 100.0 + 0.1 * t**2
        micro[26:28] = np.nan
        micro[32] = 0.0
        frame = pd.DataFrame(
            {
                "date": list(dates) * 2,
                "index_code": ["M"] * 60 + ["B"] * 60,
                "close": np.r_[micro, 100.0 + t],
            }
        )
        z = SlotDataProvider(frequency="1d")._compute_spread_z(
            frame,
            "M",
            "B",
            {"spread_window_days": 2, "zscore_window_days": 20},
            ("spread",),
        )
        assert z is not None and z.index.equals(dates)
        assert z.iloc[[25, 54, 59]].notna().all()
        assert z.iloc[26:54].isna().all()


class TestEquityRunnerInvariantsAndAnnualization:
    @staticmethod
    def _panel(n_bars: int = 30, n_assets: int = 4, seed: int = 19) -> tuple[pd.DataFrame, pd.Series]:
        rng = np.random.default_rng(seed)
        dates = pd.bdate_range("2024-01-02", periods=n_bars)
        cols = [f"S{i}" for i in range(n_assets)]
        rets_mat = rng.normal(0.0005, 0.02, size=(n_bars, n_assets))
        prices = 100.0 * np.cumprod(1.0 + rets_mat, axis=0)
        return pd.DataFrame(prices, index=dates, columns=cols), pd.Series(rets_mat.mean(axis=1), index=dates)

    @pytest.mark.parametrize("tamper_mode", ["scale_100x", "nan_future", "scale_0_01x"])
    def test_prefix_invariance_causal_slicing_2a1_ce1(self, tamper_mode: str) -> None:
        """2A1-CE1 (I1): Future perturbations after T1 must not alter outputs at t <= T1."""
        price_df, port_rets = self._panel(n_bars=30, n_assets=4, seed=23)
        stocks, cutoff_idx = list(price_df.columns), 19
        t1 = price_df.index[cutoff_idx]
        trunc_prices, trunc_rets = price_df.iloc[: cutoff_idx + 1].copy(), port_rets.iloc[: cutoff_idx + 1].copy()
        tamp_prices, tamp_rets = price_df.copy(), port_rets.copy()
        if tamper_mode == "scale_100x":
            tamp_prices.iloc[cutoff_idx + 1 :] *= 100.0
            tamp_rets.iloc[cutoff_idx + 1 :] = 2.5
        elif tamper_mode == "nan_future":
            tamp_prices.iloc[cutoff_idx + 1 :], tamp_rets.iloc[cutoff_idx + 1 :] = np.nan, np.nan
        else:
            tamp_prices.iloc[cutoff_idx + 1 :] *= 0.01
            tamp_rets.iloc[cutoff_idx + 1 :] = -0.95

        runner = _runner({
            "weighting": {"scheme": "mvo", "vol_lookback_days": 15,
                          "mvo": {"cov_lookback_days": 20, "cov_min_obs": 10, "style_dev_limit": None, "industry_dev_limit": None}},
            "risk_overlay": {
                "vol_targeting": {"enabled": True, "target_annual_vol": 0.15, "lookback_days": 10, "min_exposure": 0.2, "max_exposure": 1.0},
                "drawdown_control": {"enabled": True, "derisk_dd": -0.02, "derisk_exposure": 0.5, "exit_dd": -0.20, "reentry_dd": -0.01},
                "breadth_filter": {"enabled": True, "loss_threshold": -0.02, "breadth_threshold": 0.5, "derisk_exposure": 0.5},
                "crisis_guard": {"enabled": True, "min_triggers": 1, "hard_exit_triggers": 2, "derisk_exposure": 0.4, "cooldown_days": 2,
                                 "signals": {"limit_down": {"enabled": False}, "turnover_collapse": {"enabled": False}, "spread": {"enabled": False},
                                             "breadth": {"enabled": True, "loss_threshold": -0.02, "breadth_threshold": 0.5}}},
            },
        })
        mvo_cfg = runner.overlay["weighting"]["mvo"]

        cov_trunc = runner._shrunk_covariance(stocks, trunc_prices, t1, mvo_cfg)
        cov_tamp = runner._shrunk_covariance(stocks, tamp_prices, t1, mvo_cfg)
        cov_direct = shrunk_covariance(stocks, tamp_prices, t1, mvo_cfg)
        assert cov_trunc is not None and cov_tamp is not None and cov_direct is not None
        np.testing.assert_allclose(cov_tamp, cov_trunc, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(cov_direct, cov_trunc, rtol=0.0, atol=0.0)

        vol_trunc = runner._trailing_volatility(stocks, trunc_prices, t1)
        vol_tamp = runner._trailing_volatility(stocks, tamp_prices, t1)
        vol_direct = trailing_volatility(stocks, tamp_prices, t1, 15)
        for s in stocks:
            assert vol_trunc[s] is not None
            np.testing.assert_allclose(vol_tamp[s], vol_trunc[s], rtol=0.0, atol=0.0)
            np.testing.assert_allclose(vol_direct[s], vol_trunc[s], rtol=0.0, atol=0.0)

        reb_prefix = list(price_df.index[10 : cutoff_idx + 1])
        exp_trunc = runner._compute_exposure_by_date(trunc_rets, reb_prefix, trunc_prices, stocks)
        exp_tamp = runner._compute_exposure_by_date(tamp_rets, reb_prefix, tamp_prices, stocks)
        exp_direct = compute_exposure_by_date(tamp_rets, reb_prefix, tamp_prices, stocks, runner.overlay["risk_overlay"])
        for d in reb_prefix:
            np.testing.assert_allclose(exp_tamp[d], exp_trunc[d], rtol=0.0, atol=0.0)
            np.testing.assert_allclose(exp_direct[d], exp_trunc[d], rtol=0.0, atol=0.0)

    @pytest.mark.parametrize("case_id", ["before_start", "not_in_index_insufficient_prefix", "nat_cutoff", "none_cutoff", "invalid_str", "tz_mismatch", "non_monotonic_index"])
    def test_as_of_date_fail_closed_no_tail_fallback_2a1_ce2(self, case_id: str) -> None:
        """2A1-CE2: Early, insufficient-prefix, invalid, or non-monotonic inputs fail closed without .tail() leakage."""
        price_df, port_rets = self._panel(n_bars=30, n_assets=4, seed=31)
        stocks = list(price_df.columns)
        price_df.iloc[3:] = price_df.iloc[3:] * np.cumprod(np.full((27, 4), 0.85), axis=0)
        port_rets.iloc[:] = -0.15

        if case_id == "before_start":
            as_of: object = price_df.index[0] - pd.Timedelta(days=10)
        elif case_id == "not_in_index_insufficient_prefix":
            # Mid-day timestamp after bar 0: not in daily index, only 1 bar (0 returns) <= cutoff.
            as_of = price_df.index[0] + pd.Timedelta(hours=12)
        elif case_id == "nat_cutoff":
            as_of = pd.NaT
        elif case_id == "none_cutoff":
            as_of = None
        elif case_id == "invalid_str":
            as_of = "not-a-valid-date"
        elif case_id == "non_monotonic_index":
            perm = list(range(len(price_df)))
            perm[5], perm[6] = perm[6], perm[5]
            price_df = price_df.iloc[perm]
            as_of = price_df.index[-1]
        else:
            as_of = pd.Timestamp(price_df.index[-1]).tz_localize("UTC")

        runner = _runner({
            "weighting": {"scheme": "mvo", "vol_lookback_days": 10,
                          "mvo": {"cov_lookback_days": 20, "cov_min_obs": 10, "style_dev_limit": None, "industry_dev_limit": None}},
            "risk_overlay": {
                "vol_targeting": {"enabled": True, "target_annual_vol": 0.10, "lookback_days": 5, "min_exposure": 0.2, "max_exposure": 1.0},
                "drawdown_control": {"enabled": True, "derisk_dd": -0.05, "derisk_exposure": 0.5, "exit_dd": -0.20, "reentry_dd": -0.02},
            },
        })
        mvo_cfg = runner.overlay["weighting"]["mvo"]
        scores = pd.Series({s: float(i + 1) for i, s in enumerate(stocks)})
        assert runner._shrunk_covariance(stocks, price_df, as_of, mvo_cfg) is None
        assert runner._mvo_weights(stocks, scores, price_df, as_of, {}) is None
        assert runner._trailing_volatility(stocks, price_df, as_of) == {s: None for s in stocks}
        if case_id == "before_start":
            assert runner._compute_exposure_by_date(port_rets, [as_of], price_df, stocks) == {pd.Timestamp(as_of).normalize(): 1.0}
        assert runner._compute_exposure_by_date(port_rets, [], price_df, stocks) == {}

    @pytest.mark.parametrize("tamper_mode", ["scale_100x", "nan_future", "scale_0_01x"])
    def test_off_grid_cutoff_with_sufficient_history_2a1_ce2(self, tamper_mode: str) -> None:
        """2A1-CE2 positive case: valid off-grid cutoff uses <= cutoff history with zero future leakage."""
        price_df, _ = self._panel(n_bars=30, n_assets=4, seed=811)
        stocks, cutoff_idx = list(price_df.columns), 20
        as_of = price_df.index[cutoff_idx] + pd.Timedelta(hours=12)
        assert as_of not in price_df.index
        trunc_df, tamp_df = price_df.iloc[: cutoff_idx + 1].copy(), price_df.copy()
        if tamper_mode == "scale_100x":
            tamp_df.iloc[cutoff_idx + 1 :] *= 100.0
        elif tamper_mode == "nan_future":
            tamp_df.iloc[cutoff_idx + 1 :] = np.nan
        else:
            tamp_df.iloc[cutoff_idx + 1 :] *= 0.01
        cfg = parse_overlay_config({"weighting": {"scheme": "mvo", "mvo": {"cov_lookback_days": 20, "cov_min_obs": 10}}})["weighting"]["mvo"]
        cov_trunc = shrunk_covariance(stocks, trunc_df, as_of, cfg)
        cov_tamp = shrunk_covariance(stocks, tamp_df, as_of, cfg)
        assert cov_trunc is not None and cov_tamp is not None
        np.testing.assert_allclose(cov_tamp, cov_trunc, rtol=0.0, atol=0.0)
        vol_trunc = trailing_volatility(stocks, trunc_df, as_of, 20)
        vol_tamp = trailing_volatility(stocks, tamp_df, as_of, 20)
        for s in stocks:
            assert vol_trunc[s] is not None
            np.testing.assert_allclose(vol_tamp[s], vol_trunc[s], rtol=0.0, atol=0.0)

    @pytest.mark.parametrize("bars_per_year,expected_ratio", [(252.0, 1.0), (12096.0, 48.0), (1008.0, 4.0), (52.0, 52.0 / 252.0)])
    def test_shrunk_covariance_annualization_scaling_2a1_ce3(self, bars_per_year: float, expected_ratio: float) -> None:
        """2A1-CE3: Covariance scales linearly with explicit bars_per_year; daily stays identical."""
        price_df, _ = self._panel(n_bars=35, n_assets=4, seed=41)
        stocks, as_of = list(price_df.columns), price_df.index[-1]
        cfg = parse_overlay_config({"weighting": {"scheme": "mvo", "mvo": {"cov_lookback_days": 30, "cov_min_obs": 15}}})["weighting"]["mvo"]
        cov_daily = shrunk_covariance(stocks, price_df, as_of, cfg, bars_per_year=252.0)
        cov_scaled = shrunk_covariance(stocks, price_df, as_of, cfg, bars_per_year=bars_per_year)
        runner_daily = _runner({"weighting": {"scheme": "mvo", "mvo": {"cov_lookback_days": 30, "cov_min_obs": 15}}})
        cov_r_def = runner_daily._shrunk_covariance(stocks, price_df, as_of, cfg)
        cov_r_exp = runner_daily._shrunk_covariance(stocks, price_df, as_of, cfg, bars_per_year=bars_per_year)
        assert cov_daily is not None and cov_scaled is not None and cov_r_def is not None and cov_r_exp is not None
        np.testing.assert_allclose(cov_r_def, cov_daily, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(cov_r_exp, cov_scaled, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(cov_scaled, cov_daily * expected_ratio, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(np.diag(cov_scaled) / np.diag(cov_daily), expected_ratio, rtol=1e-12, atol=0.0)

    def test_slot_provider_passes_non_daily_bars_per_year_to_mvo(self) -> None:
        """VectorBTBacktestRunner forwards slot annualization_spec bars_per_year to optimizer."""
        price_df, _ = self._panel(n_bars=35, n_assets=4, seed=55)
        stocks = list(price_df.columns)
        price_utc = price_df.copy()
        price_utc.index = price_df.index.tz_localize("UTC")
        as_of = price_utc.index[-1]
        sessions = pd.bdate_range("2024-01-02", "2024-12-31")
        slot_5m = SimpleNamespace(
            slot_id="probe_5m",
            calendar=TradingCalendar(sessions, sessions[0], sessions[-1]),
            market_db_profile=SimpleNamespace(market_rules={"bars_per_session": {"5min": 48}}),
            microstructure=SimpleNamespace(execution_profile=None),
        )
        cfg = {"top_k_strategy": {"top_k": 4, "weighting": {"scheme": "mvo", "mvo": {
            "cov_lookback_days": 30, "cov_min_obs": 15, "style_dev_limit": None, "industry_dev_limit": None}}}}
        r_1d, r_5m = VectorBTBacktestRunner(cfg, slot=slot_5m, frequency="1d"), VectorBTBacktestRunner(cfg, slot=slot_5m, frequency="5min")
        mvo_cfg = r_5m.overlay["weighting"]["mvo"]
        cov_1d = r_1d._shrunk_covariance(stocks, price_utc, as_of, mvo_cfg)
        cov_5m = r_5m._shrunk_covariance(stocks, price_utc, as_of, mvo_cfg)
        assert cov_1d is not None and cov_5m is not None
        np.testing.assert_allclose(cov_5m, cov_1d * 48.0, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(np.diag(cov_5m) / np.diag(cov_1d), 48.0, rtol=1e-12, atol=0.0)
        scores = pd.Series({"S0": 3.0, "S1": 2.0, "S2": 1.0, "S3": 0.5})
        w_direct = mvo_weights(stocks, scores, price_utc, as_of, {}, mvo_cfg, bars_per_year=12096.0)
        w_runner = r_5m._mvo_weights(stocks, scores, price_utc, as_of, {})
        assert w_direct is not None and w_runner is not None
        for s in stocks:
            assert w_runner[s] == pytest.approx(w_direct[s], rel=1e-12, abs=1e-12)

    def test_daily_calendar_annualization_alignment_2a1_ce3(self) -> None:
        """2A1-CE3: Weekday/slot=None daily preserves 252.0; 24x7 daily aligns to annualization_spec=365.0."""
        dates_7d = pd.date_range("2024-01-01", periods=30)
        stocks = list("ABCD")
        x = np.random.default_rng(811).normal(0, 0.04, (30, 4))
        price_7d = pd.DataFrame(100.0 * np.cumprod(1.0 + x, axis=0), index=dates_7d, columns=stocks)
        slot_7d = SimpleNamespace(
            slot_id="7d", calendar=TradingCalendar(dates_7d, dates_7d[0], dates_7d[-1]),
            market_db_profile=SimpleNamespace(market_rules={}),
            microstructure=SimpleNamespace(execution_profile=None),
        )
        b_dates = pd.bdate_range("2024-01-01", periods=30)
        slot_5d = SimpleNamespace(
            slot_id="5d", calendar=TradingCalendar(b_dates, b_dates[0], b_dates[-1]),
            market_db_profile=SimpleNamespace(market_rules={}),
            microstructure=SimpleNamespace(execution_profile=None),
        )
        cfg_dict = {"top_k_strategy": {"top_k": 4, "weighting": {"scheme": "mvo", "mvo": {
            "cov_min_obs": 10, "cov_lookback_days": 20, "style_dev_limit": None, "industry_dev_limit": None}}}}
        r_7d, r_5d, r_none = VectorBTBacktestRunner(cfg_dict, slot=slot_7d, frequency="1d"), VectorBTBacktestRunner(cfg_dict, slot=slot_5d, frequency="1d"), VectorBTBacktestRunner(cfg_dict, frequency="1d")
        mvo_cfg, scores = r_7d.overlay["weighting"]["mvo"], pd.Series([3.0, 2.0, 1.0, 0.5], index=stocks)
        cov_252 = shrunk_covariance(stocks, price_7d, dates_7d[-1], mvo_cfg, bars_per_year=252.0)
        cov_365 = shrunk_covariance(stocks, price_7d, dates_7d[-1], mvo_cfg, bars_per_year=365.0)
        cov_7d = r_7d._shrunk_covariance(stocks, price_7d, dates_7d[-1], mvo_cfg)
        assert cov_252 is not None and cov_365 is not None and cov_7d is not None
        np.testing.assert_allclose(cov_7d, cov_365, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(cov_7d, cov_252 * (365.0 / 252.0), rtol=1e-12, atol=0.0)
        assert r_7d._mvo_weights(stocks, scores, price_7d, dates_7d[-1], {}) == r_7d._mvo_weights(stocks, scores, price_7d, dates_7d[-1], {}, bars_per_year=365.0)
        price_5d = pd.DataFrame(price_7d.to_numpy(), index=b_dates, columns=stocks)
        cov_5d_exp = shrunk_covariance(stocks, price_5d, b_dates[-1], mvo_cfg, bars_per_year=252.0)
        np.testing.assert_allclose(r_5d._shrunk_covariance(stocks, price_5d, b_dates[-1], mvo_cfg), cov_5d_exp, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(r_none._shrunk_covariance(stocks, price_5d, b_dates[-1], mvo_cfg), cov_5d_exp, rtol=0.0, atol=0.0)

    @pytest.mark.parametrize("bad_bars", [0.0, -252.0, float("nan"), float("inf")])
    def test_shrunk_covariance_rejects_non_positive_bars_per_year(self, bad_bars: float) -> None:
        price_df, _ = self._panel(n_bars=25, n_assets=2, seed=7)
        cfg = parse_overlay_config({})["weighting"]["mvo"]
        with pytest.raises(ValueError, match="bars_per_year"):
            shrunk_covariance(["S0", "S1"], price_df, price_df.index[-1], cfg, bars_per_year=bad_bars)

    def test_load_external_regime_signal_resolves_relative_path_from_repo_root(self, tmp_path: Path) -> None:
        path = tmp_path / "ext_sig.parquet"
        pd.DataFrame({
            "effective_date": pd.to_datetime(["2024-02-01"]),
            "observed_through": pd.to_datetime(["2024-01-31"]),
            "regime_score": [0.25],
        }).to_parquet(path, index=False)
        cfg = parse_overlay_config({"risk_overlay": {"external_regime": {
            "enabled": True, "position_plugin_id": "one_sided_linear_v1",
            "signal_path": str(path.relative_to(tmp_path)),
            "signal_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }}})["risk_overlay"]["external_regime"]
        loaded = load_external_regime_signal(cfg, repo_root=tmp_path)
        assert len(loaded) == 1 and float(loaded["score"].iloc[0]) == pytest.approx(0.25)

    def test_branch_overlay_uses_execution_price_not_mark_price_2a2_ce1(self, monkeypatch) -> None:
        """2A2-CE1 (I6): branch_overlay aligns with branch_topk on 5% open/close gap and conserves cash+holdings."""
        dates = pd.bdate_range("2024-02-01", periods=4)
        cal = TradingCalendar(dates, dates[0], dates[-1])
        monkeypatch.setattr("utils.trading_calendar.load_trading_calendar", lambda *a, **k: cal)

        scores_flip = pd.DataFrame([[2.0, 1.0], [1.0, 2.0], [1.0, 2.0], [1.0, 2.0]], index=dates, columns=["A", "B"])
        open_gap = pd.DataFrame(100.0, index=dates, columns=["A", "B"])
        open_gap.loc[dates[2], :] = 105.0
        close_gap = pd.DataFrame(100.0, index=dates, columns=["A", "B"])
        close_gap.loc[dates[1], "A"] = 105.0

        base_cfg = {"top_k": 1, "cost_rate": 0.0, "slippage": 0.0, "init_cash": 100_000.0,
                    "score_source": "input_factor", "enable_tday_filter": False}
        r_topk = VectorBTBacktestRunner({"top_k_strategy": dict(base_cfg)})
        r_overlay = VectorBTBacktestRunner(
            {"top_k_strategy": {**base_cfg, "banding": {"enabled": True, "buy_rank_pct": 0.5, "sell_rank_pct": 0.5}}}
        )
        res_topk = r_topk.run_backtest(scores_flip, close_gap, open_df=open_gap, rebalance_dates=[dates[1], dates[2]])
        res_overlay = r_overlay.run_backtest(scores_flip, close_gap, open_df=open_gap, rebalance_dates=[dates[1], dates[2]])
        assert r_overlay._last_target_weights.loc[dates[2], "B"] == pytest.approx(105_000.0, abs=1e-9)
        np.testing.assert_allclose(r_overlay._last_target_weights.fillna(0.0).to_numpy(float),
                                   r_topk._last_target_weights.fillna(0.0).to_numpy(float), rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(res_overlay["portfolio"].value().to_numpy(float),
                                   res_topk["portfolio"].value().to_numpy(float), rtol=0.0, atol=1e-9)
        pf = res_overlay["portfolio"]
        nav = pf.cash() + pf.asset_value(group_by=False).sum(axis=1)
        np.testing.assert_allclose(nav.to_numpy(float), pf.value().to_numpy(float), rtol=0.0, atol=1e-9)

    def test_overlay_holds_when_unchanged_target_has_no_open(self, monkeypatch) -> None:
        """B2 (2A2-CE1 / I6): Held position with unchanged notional and missing open must emit NaN and hold."""
        dates = pd.bdate_range("2024-02-01", periods=4)
        cal = TradingCalendar(dates, dates[0], dates[-1])
        monkeypatch.setattr("utils.trading_calendar.load_trading_calendar", lambda *a, **k: cal)

        scores = pd.DataFrame(1.0, index=dates, columns=["A", "B"])
        close = pd.DataFrame(100.0, index=dates, columns=scores.columns)
        op = close.copy()
        op.loc[dates[2], "A"] = np.nan

        r = VectorBTBacktestRunner({"top_k_strategy": {
            "top_k": 2, "cost_rate": 0.0, "slippage": 0.0, "init_cash": 100_000.0,
            "score_source": "input_factor", "enable_tday_filter": False, "weighting": {"scheme": "signal"},
        }})
        res = r.run_backtest(scores, close, open_df=op, rebalance_dates=[dates[1], dates[2]])
        assert "error" not in res and r.overlay_active
        assert pd.isna(r._last_target_weights.loc[dates[2], "A"])
        pf = res["portfolio"]
        assert pf.assets().loc[dates[1], "A"] == pytest.approx(666.6666666666666)
        assert pf.assets().loc[dates[2], "A"] == pytest.approx(pf.assets().loc[dates[1], "A"])
        assert pf.cash().loc[dates[2]] == pytest.approx(pf.cash().loc[dates[1]])
        assert not (pf.orders.records_readable["Timestamp"] == dates[2]).any()

    def test_overlay_blocked_exit_strict_holdings_and_skip_liquidation_2169_ce2(self, monkeypatch) -> None:
        """CE-2 (I6): NumPy 2D target_weights preserves frozen values, asymmetric fees, pending_sells, strict_max_actual_holdings, and call_seq parity."""
        from factor_synthesis.vectorbt_adapter.equity_runner.target_weights import compute_target_weights
        from factor_synthesis.vectorbt_adapter.futures_execution import FuturesExecutionConfig, execute_portfolio_simulation

        dates, cols = pd.bdate_range("2024-02-01", periods=8), ["A", "B", "C", "D"]
        monkeypatch.setattr("utils.trading_calendar.load_trading_calendar", lambda *a, **k: TradingCalendar(dates, dates[0], dates[-1]))
        scores = pd.DataFrame([[4., 3., 2., 1.]] * 2 + [[1., 4., 3., 2.]] * 2 + [[1., 2., 4., 3.]] * 2 + [[1., 2., 3., 4.]] * 2, index=dates, columns=cols)
        close_df = pd.DataFrame(100.0, index=dates, columns=cols)
        runner = VectorBTBacktestRunner({
            "top_k_strategy": {"top_k": 2, "score_source": "input_factor", "enable_tday_filter": True, "strict_max_actual_holdings": True, "cost_rate": 0.001, "init_cash": 100_000.0, "weighting": {"scheme": "signal"}},
            "calendar_filters": {"skip_months": ["02-09:02-12"]},
        })
        runner.buy_cost_rate, runner.sell_cost_rate, runner.cost_rate = 0.001, 0.002, 0.001
        assert runner.buy_cost_rate == 0.001 and runner.sell_cost_rate == 0.002
        monkeypatch.setattr(runner, "_filter_tradeable_stocks", lambda d, s, *, side="both", require_non_st=True: [x for x in reversed(s) if not (d == "2024-02-06" and side == "sell" and x == "A")])
        w = compute_target_weights(runner, scores, close_df, {}, [dates[i].to_pydatetime() for i in (1, 3, 5)], open_df=close_df)
        n = np.nan
        expected = np.array([[0., 0., 0., 0.], [66600.06660006661, 33300.033300033305, n, n], [n, n, n, n], [n, 0., n, n], [0., n, n, n], [n, n, 66400.46600086562, 33200.23300043281], [0., 0., 0., 0.], [n, n, n, n]])
        fee = np.full((8, 4), 0.001)
        fee[3, 1] = fee[4, 0] = fee[6, 2] = fee[6, 3] = 0.002
        np.testing.assert_allclose(w.to_numpy(), expected, rtol=0.0, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(runner._last_order_fees.to_numpy(), fee, rtol=0.0, atol=1e-15)
        assert runner._execution_diagnostics["blocked_exit_events"] == 1 and runner._execution_diagnostics["completed_blocked_exits"] == 1 and runner._execution_diagnostics["strict_position_buys_skipped"] == 1
        assert runner._execution_diagnostics["blocked_exit_notional"] == pytest.approx(66600.06660006661, abs=1e-10)

        sim = lambda cs: execute_portfolio_simulation(execution_mode="nominal_weight", futures_config=FuturesExecutionConfig(), target_weights=w, price_aligned=close_df, open_aligned=close_df, use_open=True, slot=None, frequency="1d", init_cash=runner.init_cash, buy_cost_rate=runner.buy_cost_rate, sell_cost_rate=runner.sell_cost_rate, slippage=0.0, allow_short=False, vbt_freq="1D", year_freq="252D", last_order_fees=runner._last_order_fees, portfolio_audit_enabled=False, sanitize_prices_fn=lambda df: df, call_seq=cs)[0]
        pf_auto, pf_exp = sim(None), sim(runner._last_call_seq)
        np.testing.assert_allclose(pf_exp.value().to_numpy(float), pf_auto.value().to_numpy(float), rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(pf_exp.returns().to_numpy(float), pf_auto.returns().to_numpy(float), rtol=0.0, atol=1e-12)
        for pf in (pf_auto, pf_exp):
            assert pf.assets().iloc[3, 0] == pf.assets().iloc[2, 0] > 0 and pf.assets().iloc[4, 0] == 0 and (pf.assets().iloc[6] == 0).all()
            np.testing.assert_allclose((pf.cash() + pf.asset_value(group_by=True)).to_numpy(float), pf.value().to_numpy(float), rtol=0.0, atol=1e-9)
        oa, oe = pf_auto.orders.records_readable, pf_exp.orders.records_readable
        assert list(oe["Timestamp"]) == list(oa["Timestamp"]) and list(oe["Column"]) == list(oa["Column"])
        rates = oe["Fees"] / (oe["Size"] * oe["Price"])
        assert np.allclose(rates[oe["Side"] == "Buy"], 0.001, atol=1e-12) and np.allclose(rates[oe["Side"] == "Sell"], 0.002, atol=1e-12)


    @pytest.mark.parametrize("branch", ["branch_topk", "branch_overlay", "branch_long_short"])
    def test_run_backtest_call_seq_wiring_and_skip_nominal_2173(self, monkeypatch, branch: str) -> None:
        """CE-3 (I6): run_backtest wires _last_call_seq, runs 2-pass overlay, and keeps direct simulation isolated."""
        from factor_synthesis.vectorbt_adapter import backtest_runner as br_mod, futures_execution as fe_mod

        dates, cols = pd.bdate_range("2024-02-01", periods=16), ["A", "B", "C", "D"]
        monkeypatch.setattr("utils.trading_calendar.load_trading_calendar", lambda *a, **k: TradingCalendar(dates, dates[0], dates[-1]))
        scores = pd.DataFrame(np.tile([4.0, 3.0, 2.0, 1.0], (16, 1)), index=dates, columns=cols)
        scores.iloc[8:] = [1.0, 2.0, 3.0, 4.0]
        close_df = pd.DataFrame(100.0 * np.cumprod(1.0 + np.tile(np.array([[-0.03, 0.02, -0.02, 0.01], [0.04, -0.02, 0.03, -0.01]]), (8, 1)), axis=0), index=dates, columns=cols)
        tk: dict = {"top_k": 1 if branch == "branch_long_short" else 2, "score_source": "input_factor", "cost_rate": 0.001, "init_cash": 100_000.0, "portfolio_audit_enabled": False}
        if branch == "branch_overlay":
            tk.update({"weighting": {"scheme": "signal"}, "risk_overlay": {"enabled": True, "vol_targeting": {"enabled": True, "target_annual_vol": 0.05, "lookback_days": 5, "min_exposure": 0.2}}})
        elif branch == "branch_long_short":
            tk["allow_short"] = True

        seen_sim: list[tuple[bool, object]] = []
        val_calls = {"n": 0}
        orig_sim, orig_val = fe_mod.execute_portfolio_simulation, fe_mod.validate_nominal_execution_mode
        monkeypatch.setattr(fe_mod, "validate_nominal_execution_mode", lambda *a, **k: val_calls.__setitem__("n", val_calls["n"] + 1) or orig_val(*a, **k))
        monkeypatch.setattr(br_mod, "validate_nominal_execution_mode", fe_mod.validate_nominal_execution_mode)

        def _spy_sim(*a, **kw):
            seen_sim.append((bool(kw.get("skip_nominal_validation", False)), kw.get("call_seq")))
            return orig_sim(*a, **kw)

        monkeypatch.setattr(br_mod, "execute_portfolio_simulation", _spy_sim)
        runner = VectorBTBacktestRunner({"top_k_strategy": tk})
        res = runner.run_backtest(scores, close_df, open_df=close_df, rebalance_dates=[dates[i].to_pydatetime() for i in (1, 10)])
        assert "error" not in res and seen_sim and all(s[0] is True and s[1] is not None for s in seen_sim)
        assert seen_sim[-1][1] is runner._last_call_seq and val_calls["n"] == 1
        if branch == "branch_overlay":
            assert len(seen_sim) == 2 and runner._last_exposure_by_date and any(v < 1.0 for v in runner._last_exposure_by_date.values())
        pf = res["portfolio"]
        pf_auto = orig_sim(execution_mode="nominal_weight", futures_config=fe_mod.FuturesExecutionConfig(), target_weights=runner._last_target_weights, price_aligned=close_df, open_aligned=close_df, use_open=True, slot=None, frequency="1d", init_cash=runner.init_cash, buy_cost_rate=runner.buy_cost_rate, sell_cost_rate=runner.sell_cost_rate, slippage=0.0, allow_short=runner.allow_short, vbt_freq="1D", year_freq="252D", last_order_fees=runner._last_order_fees, portfolio_audit_enabled=False, sanitize_prices_fn=lambda df: df, call_seq=None, skip_nominal_validation=True)[0]
        np.testing.assert_allclose(pf.value().to_numpy(), pf_auto.value().to_numpy(), rtol=0.0, atol=1e-12)
        pd.testing.assert_frame_equal(pf.assets(), pf_auto.assets(), check_freq=False)
        np.testing.assert_allclose(pf.cash().to_numpy(), pf_auto.cash().to_numpy(), rtol=0.0, atol=1e-12)
        assert list(pf.orders.records_readable["Timestamp"]) == list(pf_auto.orders.records_readable["Timestamp"])
        assert list(pf.orders.records_readable["Column"]) == list(pf_auto.orders.records_readable["Column"])

        # Same runner reused directly with flipped targets must re-validate and NOT reuse stale call_seq
        w_flip = runner._last_target_weights.iloc[:, ::-1].set_axis(cols, axis=1)
        got_flip = runner._simulate_portfolio(w_flip, close_df, close_df, True)
        assert seen_sim[-1][0] is False and seen_sim[-1][1] is None and val_calls["n"] == 2
        ref_flip = VectorBTBacktestRunner({"top_k_strategy": tk})._simulate_portfolio(w_flip, close_df, close_df, True)
        pd.testing.assert_frame_equal(got_flip.assets(), ref_flip.assets())
        assert val_calls["n"] == 3

    def test_direct_simulation_after_run_has_no_stale_sequence(self, monkeypatch) -> None:
        """B2 (I6): Reused runner direct _simulate_portfolio clears call_seq and never wrongly liquidates on reversed targets."""
        dates = pd.bdate_range("2024-02-01", periods=10)
        p = pd.DataFrame(100.0, index=dates, columns=["A", "B"])
        s = pd.DataFrame([[2.0, 1.0]] * 5 + [[1.0, 2.0]] * 5, index=dates, columns=p.columns)
        monkeypatch.setattr("utils.trading_calendar.load_trading_calendar", lambda *a, **k: TradingCalendar(dates, dates[0], dates[-1]))
        cfg = {"top_k_strategy": {"top_k": 1, "score_source": "input_factor", "init_cash": 1000.0, "cost_rate": 0.0, "portfolio_audit_enabled": False}}
        r = VectorBTBacktestRunner(cfg)
        res = r.run_backtest(s, p, open_df=p, rebalance_dates=[dates[1].to_pydatetime(), dates[6].to_pydatetime()])
        assert "error" not in res
        w = r._last_target_weights.iloc[:, ::-1].set_axis(p.columns, axis=1)
        got = r._simulate_portfolio(w, p, p, True)
        ref = VectorBTBacktestRunner(cfg)._simulate_portfolio(w, p, p, True)
        pd.testing.assert_frame_equal(got.assets(), ref.assets())
        assert got.assets().iloc[-1]["A"] == 10.0

    def test_max_weight_cap_e2e_cash_and_position_continuity_c5_i6(self, monkeypatch) -> None:
        """C5 (I6): E2E VectorBT backtest enforces max_weight<=0.40, retains 20% cash, and holds I6 under halts."""
        dates = pd.bdate_range("2024-02-01", periods=7)
        cols = ["A", "B", "C"]
        monkeypatch.setattr(
            "utils.trading_calendar.load_trading_calendar",
            lambda *a, **k: TradingCalendar(dates, dates[0], dates[-1]),
        )
        scores = pd.DataFrame(
            [
                [0.94, 0.06, -0.10],
                [0.94, 0.06, -0.10],
                [-0.10, 0.06, 0.94],
                [-0.10, 0.06, 0.94],
                [-0.10, 0.06, 0.94],
                [-0.10, 0.06, 0.94],
                [-0.10, 0.06, 0.94],
            ],
            index=dates,
            columns=cols,
        )
        close_df = pd.DataFrame(100.0, index=dates, columns=cols)
        open_df = close_df.copy()
        # Sell-blocked halt on A at dates[3], buy-blocked halt on C at dates[5]
        open_df.loc[dates[3], "A"] = np.nan

        runner = VectorBTBacktestRunner(
            {
                "top_k_strategy": {
                    "top_k": 3,
                    "cost_rate": 0.0,
                    "slippage": 0.0,
                    "init_cash": 100_000.0,
                    "score_source": "input_factor",
                    "enable_tday_filter": False,
                    "portfolio_audit_enabled": False,
                    "weighting": {"scheme": "raw_score", "max_weight": 0.40},
                }
            }
        )
        monkeypatch.setattr(
            runner,
            "_filter_tradeable_stocks",
            lambda date_str, stocks, *, side="both", require_non_st=True: [
                s for s in stocks if not (date_str == dates[5].strftime("%Y-%m-%d") and side == "buy" and s == "C")
            ],
        )

        res = runner.run_backtest(
            scores,
            close_df,
            open_df=open_df,
            rebalance_dates=[dates[1].to_pydatetime(), dates[3].to_pydatetime(), dates[5].to_pydatetime()],
        )
        assert "error" not in res, res
        pf = res["portfolio"]
        asset_vals = pf.asset_value(group_by=False)
        nav = pf.value()
        cash = pf.cash()
        assets = pf.assets()

        # Rebalance 1: {A: 0.40, B: 0.40, C: 0.0} with 20% cash
        assert float(asset_vals.loc[dates[1], "A"]) == pytest.approx(40_000.0, abs=1e-6)
        assert float(asset_vals.loc[dates[1], "B"]) == pytest.approx(40_000.0, abs=1e-6)
        assert float(asset_vals.loc[dates[1], "C"]) == pytest.approx(0.0, abs=1e-9)
        assert float(cash.loc[dates[1]]) == pytest.approx(20_000.0, abs=1e-6)

        # Across ALL bars: max single-name weight <= 0.40 + 1e-9 and cash + holdings == NAV
        weights_by_bar = asset_vals.div(nav, axis=0)
        assert float(weights_by_bar.max().max()) <= 0.40 + 1e-9
        np.testing.assert_allclose(
            (cash + asset_vals.sum(axis=1)).to_numpy(float),
            nav.to_numpy(float),
            rtol=0.0,
            atol=1e-9,
        )

        # Suspended A at dates[3] blocks sell (A=40k, B=20k, C=20k, cash=20k);
        # buy-blocked C at dates[5] keeps C=20k and caps B=40k (cash=40k).
        np.testing.assert_allclose(
            asset_vals.loc[dates[3], ["A", "B", "C"]],
            [40_000.0, 20_000.0, 20_000.0],
            rtol=0.0,
            atol=1e-6,
        )
        assert float(cash.loc[dates[3]]) == pytest.approx(20_000.0, abs=1e-6)
        np.testing.assert_allclose(
            asset_vals.loc[dates[5], ["A", "B", "C"]],
            [0.0, 40_000.0, 20_000.0],
            rtol=0.0,
            atol=1e-6,
        )
        assert float(cash.loc[dates[5]]) == pytest.approx(40_000.0, abs=1e-6)

        # I6 position continuity: pos_t == pos_{t-1} + fills_t across all bars
        orders = pf.orders.records_readable
        for i, dt in enumerate(dates):
            for col in cols:
                prev_pos = 0.0 if i == 0 else float(assets.iloc[i - 1][col])
                bar_orders = orders[(orders["Timestamp"] == dt) & (orders["Column"] == col)]
                fills = sum(
                    float(row["Size"]) if row["Side"] == "Buy" else -float(row["Size"])
                    for _, row in bar_orders.iterrows()
                )
                assert float(assets.iloc[i][col]) == pytest.approx(prev_pos + fills, abs=1e-9)

    def test_max_weight_cap_buy_blocked_cascade_redistribution_cb1_i6(self, monkeypatch) -> None:
        """CB1 (I6): Buy-blocked reallocation with max_weight=0.35 cascades without silent cash leak."""
        dates = pd.bdate_range("2024-02-01", periods=4)
        cols = ["A", "B", "C", "D", "E"]
        monkeypatch.setattr(
            "utils.trading_calendar.load_trading_calendar",
            lambda *a, **k: TradingCalendar(dates, dates[0], dates[-1]),
        )
        scores = pd.DataFrame(
            [[0.35, 0.30, 0.20, 0.10, 0.05]] * len(dates),
            index=dates,
            columns=cols,
        )
        prices = pd.DataFrame(100.0, index=dates, columns=cols)
        runner = VectorBTBacktestRunner(
            {
                "top_k_strategy": {
                    "top_k": 5,
                    "cost_rate": 0.0,
                    "slippage": 0.0,
                    "init_cash": 100_000.0,
                    "score_source": "input_factor",
                    "enable_tday_filter": False,
                    "portfolio_audit_enabled": False,
                    "weighting": {"scheme": "raw_score", "max_weight": 0.35},
                }
            }
        )
        monkeypatch.setattr(
            runner,
            "_filter_tradeable_stocks",
            lambda date_str, stocks, *, side="both", require_non_st=True: [
                s
                for s in stocks
                if not (date_str == dates[1].strftime("%Y-%m-%d") and side == "buy" and s == "A")
            ],
        )

        res = runner.run_backtest(
            scores,
            prices,
            open_df=prices,
            rebalance_dates=[dates[1].to_pydatetime()],
        )
        assert "error" not in res, res
        pf = res["portfolio"]
        asset_vals = pf.asset_value(group_by=False)
        nav = pf.value()
        cash = pf.cash()
        assets = pf.assets()

        np.testing.assert_allclose(
            asset_vals.loc[dates[1], cols].to_numpy(float),
            [0.0, 35_000.0, 35_000.0, 20_000.0, 10_000.0],
            rtol=0.0,
            atol=1e-6,
        )
        assert float(cash.loc[dates[1]]) == pytest.approx(0.0, abs=1e-6)
        weights_by_bar = asset_vals.div(nav, axis=0)
        assert float(weights_by_bar.max().max()) <= 0.35 + 1e-9
        np.testing.assert_allclose(
            (cash + asset_vals.sum(axis=1)).to_numpy(float),
            nav.to_numpy(float),
            rtol=0.0,
            atol=1e-9,
        )

        orders = pf.orders.records_readable
        for i, dt in enumerate(dates):
            for col in cols:
                prev_pos = 0.0 if i == 0 else float(assets.iloc[i - 1][col])
                bar_orders = orders[(orders["Timestamp"] == dt) & (orders["Column"] == col)]
                fills = sum(
                    float(row["Size"]) if row["Side"] == "Buy" else -float(row["Size"])
                    for _, row in bar_orders.iterrows()
                )
                assert float(assets.iloc[i][col]) == pytest.approx(prev_pos + fills, abs=1e-9)

    def test_partial_rebalance_respects_max_weight_cap(self, monkeypatch) -> None:
        """partial_rebalance renormalization must not push weights above max_weight."""
        dates = pd.bdate_range("2024-02-01", periods=5)
        monkeypatch.setattr(
            "utils.trading_calendar.load_trading_calendar",
            lambda *a, **k: TradingCalendar(dates, dates[0], dates[-1]),
        )
        scores = pd.DataFrame({"A": 0.94, "B": 0.06, "C": -0.10}, index=dates)
        prices = pd.DataFrame(100.0, index=dates, columns=["A", "B", "C"])
        runner = VectorBTBacktestRunner(
            {
                "top_k_strategy": {
                    "top_k": 3,
                    "cost_rate": 0.0,
                    "slippage": 0.0,
                    "init_cash": 100_000.0,
                    "score_source": "input_factor",
                    "enable_tday_filter": False,
                    "portfolio_audit_enabled": False,
                    "weighting": {"scheme": "raw_score", "max_weight": 0.40},
                    "partial_rebalance": {"enabled": True, "trade_rate": 0.5, "min_weight": 0.02},
                }
            }
        )
        res = runner.run_backtest(
            scores,
            prices,
            open_df=prices,
            rebalance_dates=[dates[1].to_pydatetime(), dates[3].to_pydatetime()],
        )
        assert "error" not in res, res
        pf = res["portfolio"]
        weights_by_bar = pf.asset_value(group_by=False).div(pf.value(), axis=0)
        assert float(weights_by_bar.max().max()) <= 0.40 + 1e-9
        assert float(pf.cash().loc[dates[3]]) == pytest.approx(20_000.0, abs=1e-6)

    def test_nere3546_ce5c_long_short_partial_rebalance_e2e_max_weight_and_i6(
        self, monkeypatch
    ) -> None:
        """CE-5c (I6): E2E allow_short + partial_rebalance + max_weight keeps shorts, |w_i|<=0.35, and I6."""
        dates = pd.bdate_range("2024-02-01", periods=6)
        cols = ["A", "B", "C", "D"]
        monkeypatch.setattr(
            "utils.trading_calendar.load_trading_calendar",
            lambda *a, **k: TradingCalendar(dates, dates[0], dates[-1]),
        )
        # Days 0..2: A highest (+), D lowest (-); Days 3..5: B highest (+), C lowest (-)
        scores = pd.DataFrame(
            [
                [4.0, 3.0, 2.0, 1.0],
                [4.0, 3.0, 2.0, 1.0],
                [4.0, 3.0, 2.0, 1.0],
                [2.0, 4.0, 1.0, 3.0],
                [2.0, 4.0, 1.0, 3.0],
                [2.0, 4.0, 1.0, 3.0],
            ],
            index=dates,
            columns=cols,
        )
        prices = pd.DataFrame(100.0, index=dates, columns=cols)
        runner = VectorBTBacktestRunner(
            {
                "top_k_strategy": {
                    "top_k": 1,
                    "allow_short": True,
                    "cost_rate": 0.0,
                    "slippage": 0.0,
                    "init_cash": 100_000.0,
                    "score_source": "input_factor",
                    "enable_tday_filter": False,
                    "portfolio_audit_enabled": False,
                    "weighting": {"max_weight": 0.35},
                    "partial_rebalance": {
                        "enabled": True,
                        "trade_rate": 0.5,
                        "min_weight": 0.01,
                    },
                }
            }
        )
        res = runner.run_backtest(
            scores,
            prices,
            open_df=prices,
            rebalance_dates=[
                dates[1].to_pydatetime(),
                dates[2].to_pydatetime(),
                dates[4].to_pydatetime(),
            ],
        )
        assert "error" not in res, res
        pf = res["portfolio"]
        asset_vals = pf.asset_value(group_by=False)
        nav = pf.value()
        cash = pf.cash()
        assets = pf.assets()
        weights_by_bar = asset_vals.div(nav, axis=0)

        # Day 1 opens {A: +0.35, D: -0.35}; Day 2 unchanged signal must NOT wipe out short D
        assert float(weights_by_bar.loc[dates[1], "A"]) == pytest.approx(0.35, abs=1e-6)
        assert float(weights_by_bar.loc[dates[1], "D"]) == pytest.approx(-0.35, abs=1e-6)
        assert float(weights_by_bar.loc[dates[2], "A"]) == pytest.approx(0.35, abs=1e-6)
        assert float(weights_by_bar.loc[dates[2], "D"]) == pytest.approx(-0.35, abs=1e-6)
        # Day 4 partially rotates toward {B: +0.5, C: -0.5} while preserving residual shorts
        assert float(weights_by_bar.loc[dates[4], "D"]) < 0.0
        assert float(weights_by_bar.loc[dates[4], "C"]) < 0.0
        assert float(weights_by_bar.loc[dates[4], "B"]) > 0.0
        assert float(weights_by_bar.abs().max().max()) <= 0.35 + 1e-9

        # I6 accounting & position continuity: pos_t == pos_{t-1} + fills_t
        np.testing.assert_allclose(
            (cash + asset_vals.sum(axis=1)).to_numpy(float),
            nav.to_numpy(float),
            rtol=0.0,
            atol=1e-9,
        )
        orders = pf.orders.records_readable
        for i, dt in enumerate(dates):
            for col in cols:
                prev_pos = 0.0 if i == 0 else float(assets.iloc[i - 1][col])
                bar_orders = orders[(orders["Timestamp"] == dt) & (orders["Column"] == col)]
                fills = sum(
                    float(row["Size"]) if row["Side"] == "Buy" else -float(row["Size"])
                    for _, row in bar_orders.iterrows()
                )
                assert float(assets.iloc[i][col]) == pytest.approx(prev_pos + fills, abs=1e-9)

    def test_nere3546_p0_1_signed_partial_rebalance_keeps_stable_derisked_book(
        self, monkeypatch
    ) -> None:
        """P0-1 (#5 / I6): Signed partial rebalance rescales prev NAV weights by exposure without double-discounting."""
        dates = pd.bdate_range("2024-02-01", periods=5)
        scores = pd.DataFrame([[4.0, 3.0, 2.0, 1.0]] * 5, index=dates, columns=list("ABCD"))
        prices = pd.DataFrame(100.0, index=dates, columns=scores.columns)
        prices[["B", "C"]] = np.tile((100.0 * 0.92 ** np.arange(5))[:, None], (1, 2))
        monkeypatch.setattr(
            "utils.trading_calendar.load_trading_calendar",
            lambda *a, **k: TradingCalendar(dates, dates[0], dates[-1]),
        )
        runner = _runner(
            {
                "top_k": 1,
                "allow_short": True,
                "cost_rate": 0.0,
                "slippage": 0.0,
                "score_source": "input_factor",
                "enable_tday_filter": False,
                "portfolio_audit_enabled": False,
                "weighting": {"max_weight": 0.35},
                "partial_rebalance": {"enabled": True, "trade_rate": 0.5, "min_weight": 0.01},
                "risk_overlay": {
                    "breadth_filter": {
                        "enabled": True,
                        "loss_threshold": -0.05,
                        "breadth_threshold": 0.5,
                        "derisk_exposure": 0.5,
                    }
                },
            }
        )
        res = runner.run_backtest(
            scores, prices, open_df=prices, rebalance_dates=list(dates[2:4])
        )
        assert "error" not in res, res
        assert runner._last_exposure_by_date == dict.fromkeys(dates[2:4], 0.5)
        pf = res["portfolio"]
        weights = pf.asset_value(group_by=False).div(pf.value(), axis=0)
        np.testing.assert_allclose(
            weights.loc[dates[2:4], ["A", "D"]],
            [[0.175, -0.175]] * 2,
            rtol=0,
            atol=1e-9,
        )

    def test_reversal_through_flat_keeps_signed_trade_rate(self, monkeypatch) -> None:
        """CB-7 (NERE-3555 / I6): Reversal crossing zero keeps trade_rate step on next rebalance."""
        days = pd.bdate_range("2024-02-01", periods=5)
        monkeypatch.setattr(
            "utils.trading_calendar.load_trading_calendar",
            lambda *a, **k: TradingCalendar(days, days[0], days[-1]),
        )
        scores = pd.DataFrame([[2, 1]] + [[1, 2]] * 4, index=days, columns=["A", "B"])
        prices = pd.DataFrame(100.0, index=days, columns=scores.columns)
        runner = _runner(
            {
                "top_k": 1,
                "allow_short": True,
                "score_source": "input_factor",
                "cost_rate": 0.0,
                "slippage": 0.0,
                "init_cash": 100000.0,
                "enable_tday_filter": False,
                "portfolio_audit_enabled": False,
                "partial_rebalance": {
                    "enabled": True,
                    "trade_rate": 0.5,
                    "min_weight": 0.0,
                },
            }
        )
        result = runner.run_backtest(
            scores, prices, open_df=prices, rebalance_dates=list(days[1:4])
        )
        assert "error" not in result, result
        pf = result["portfolio"]
        w = pf.asset_value(group_by=False).div(pf.value(), axis=0)
        np.testing.assert_allclose(
            w.loc[days[1:4]], [[0.5, -0.5], [0.0, 0.0], [-0.25, 0.25]]
        )

    def test_nere3555_cb7_trade_rate_continuity_across_half(self, monkeypatch) -> None:
        """CB-7 (NERE-3555 / I6): No 2x cliff between trade_rate=0.499, 0.500, and 0.501."""
        days = pd.bdate_range("2024-02-01", periods=6)
        monkeypatch.setattr(
            "utils.trading_calendar.load_trading_calendar",
            lambda *a, **k: TradingCalendar(days, days[0], days[-1]),
        )
        scores = pd.DataFrame([[2, 1]] + [[1, 2]] * 5, index=days, columns=["A", "B"])
        prices = pd.DataFrame(100.0, index=days, columns=scores.columns)

        weights_by_rate: dict[float, pd.DataFrame] = {}
        for rate in (0.499, 0.500, 0.501):
            runner = _runner(
                {
                    "top_k": 1,
                    "allow_short": True,
                    "score_source": "input_factor",
                    "cost_rate": 0.0,
                    "slippage": 0.0,
                    "init_cash": 100000.0,
                    "enable_tday_filter": False,
                    "portfolio_audit_enabled": False,
                    "partial_rebalance": {
                        "enabled": True,
                        "trade_rate": rate,
                        "min_weight": 0.0,
                    },
                }
            )
            result = runner.run_backtest(
                scores, prices, open_df=prices, rebalance_dates=list(days[1:5])
            )
            assert "error" not in result, result
            pf = result["portfolio"]
            weights_by_rate[rate] = pf.asset_value(group_by=False).div(pf.value(), axis=0)

        np.testing.assert_allclose(
            weights_by_rate[0.500].loc[days[1:5]],
            [[0.5, -0.5], [0.0, 0.0], [-0.25, 0.25], [-0.375, 0.375]],
            rtol=0.0,
            atol=1e-9,
        )
        for neighbor in (0.499, 0.501):
            diff = (
                weights_by_rate[0.500].loc[days[1:5]]
                - weights_by_rate[neighbor].loc[days[1:5]]
            ).abs().to_numpy(float)
            assert float(diff.max()) < 2e-3
