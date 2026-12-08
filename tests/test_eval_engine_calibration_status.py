"""Calibration evidence and interpretation gates across the evaluation adapters."""

from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtest_and_analysis.alphalens_runner import AlphalensRunner
from backtest_and_analysis.evaluation import (
    REGISTERED_CALIBRATIONS,
    CalibrationMethod,
    CalibrationStatus,
    EvaluationEngine,
    evaluate_interval_usability,
    resolve_interval_calibration,
)
from backtest_and_analysis.evaluation.cross_section import bartlett_hac
from backtest_and_analysis.evaluation.panel import EvaluationPanel
from backtest_and_analysis.evaluation.types import BootstrapInterval, HACInterval
from backtest_and_analysis.forward_returns_calculator import newey_west_mean_test
from backtest_and_analysis.time_series import (
    BarCrossSectionalEvaluator, BarReturnLabeler, evaluate_bars, read_bar_csv,
)
from backtest_and_analysis.time_series.diagnostics_report import (
    DIAGNOSTICS_CSV_COLUMNS, diagnostics_rows, evaluate_diagnostics, render_diagnostics_markdown,
)
from test_time_series_evaluator import labels
from utils.session_calendar import SessionCalendar


@pytest.fixture(params=["hac", "mbb"])
def interval(request: pytest.FixtureRequest) -> HACInterval | BootstrapInterval:
    if request.param == "hac":
        return HACInterval(512, 512, 0, .05, np.array([]), .01, -.1, .1, None)
    return BootstrapInterval(512, 1, 7, 399, 399, 399, .05, -.1, .1, None)


@pytest.mark.parametrize("reason", [None, "interval_unavailable"])
@pytest.mark.parametrize("status", ["uncalibrated", "calibrated_pass", "calibrated_fail"])
def test_interval_calibration_and_estimability_are_independent(
    interval: HACInterval | BootstrapInterval, reason: str | None, status: CalibrationStatus,
) -> None:
    assert interval.calibration_status == "uncalibrated"
    assert interval.calibration_evidence is None
    method = "cross_section_hac" if isinstance(interval, HACInterval) else "time_series_mbb"
    window = interval.lag if isinstance(interval, HACInterval) else interval.block_length
    if status == "uncalibrated":
        evidence = None
    else:
        scenario = "independent_null" if status == "calibrated_pass" else "ar1_null"
        _, evidence = resolve_interval_calibration(
            scenario=scenario, method=method, window=window, sample_size=512, nominal_coverage=.95,
        )
    if isinstance(interval, BootstrapInterval):
        interval = replace(interval, n_valid_pairs=512)
    result = replace(interval, reason=reason, calibration_status=status, calibration_evidence=evidence)
    usability = evaluate_interval_usability(result, point_estimate=0.)
    assert usability.reason == reason
    assert usability.calibration_status == status
    assert usability.calibration_evidence is evidence
    assert usability.descriptive_stats_usable is True
    assert usability.significance_interpretation_usable is (reason is None and status == "calibrated_pass")
    assert not evaluate_interval_usability(result, point_estimate=np.nan).descriptive_stats_usable
    assert not evaluate_interval_usability(
        result, point_estimate=0., point_reason="not_estimable",
    ).descriptive_stats_usable


@pytest.mark.parametrize("invalid_evidence", ["missing", "altered", "wrong_grid", "failed_cell"])
def test_usability_downgrades_inconsistent_calibration(
    interval: HACInterval | BootstrapInterval, invalid_evidence: str,
) -> None:
    method = "cross_section_hac" if isinstance(interval, HACInterval) else "time_series_mbb"
    window = interval.lag if isinstance(interval, HACInterval) else interval.block_length
    scenario = "ar1_null" if invalid_evidence == "failed_cell" else "independent_null"
    _, evidence = resolve_interval_calibration(
        scenario=scenario, method=method, window=window, sample_size=512, nominal_coverage=.95,
    )
    assert evidence is not None
    if invalid_evidence == "missing":
        evidence = None
    elif invalid_evidence == "altered":
        evidence = replace(evidence, observed_coverage=.99)
    elif invalid_evidence == "wrong_grid":
        interval = replace(interval, grid_size=2)

    result = replace(interval, calibration_status="calibrated_pass", calibration_evidence=evidence)
    usability = evaluate_interval_usability(result, point_estimate=0.)
    assert usability.reason is None
    assert usability.calibration_status == "uncalibrated" and usability.calibration_evidence is None
    assert usability.descriptive_stats_usable and not usability.significance_interpretation_usable


def test_hac_with_missing_grid_slots_keeps_interval_without_significance() -> None:
    values = np.full(512, np.nan)
    values[:2] = [-1., 1.]
    interval = bartlett_hac(values, lag=0, calibration_scenario="independent_null")
    assert interval.reason is None
    assert interval.n_valid == 2 and interval.grid_size == 512
    assert interval.lower < 0 < interval.upper
    usability = evaluate_interval_usability(interval, point_estimate=0.)
    assert usability.calibration_status == "calibrated_pass"
    assert usability.calibration_evidence is not None
    assert usability.descriptive_stats_usable and not usability.significance_interpretation_usable


@pytest.mark.parametrize(("scenario", "method", "window", "coverage", "passes"), [
    ("independent_null", "cross_section_hac", 0, .9415, True),
    ("ar1_null", "cross_section_hac", 0, .6525, False),
    ("ar1_null", "cross_section_hac", 16, .9245, False),
    ("overlap_null", "cross_section_hac", 4, .9195, False),
    ("overlap_null", "cross_section_hac", 16, .9375, True),
    ("positive_effect", "cross_section_hac", 0, .9485, True),
    ("negative_effect", "cross_section_hac", 0, .9520, True),
    ("independent_null", "time_series_mbb", 1, .9400, True),
    ("ar1_null", "time_series_mbb", 1, .6200, False),
    ("ar1_null", "time_series_mbb", 17, .9140, False),
    ("overlap_null", "time_series_mbb", 5, .9160, False),
    ("overlap_null", "time_series_mbb", 17, .9320, True),
    ("positive_effect", "time_series_mbb", 1, .9380, True),
    ("negative_effect", "time_series_mbb", 1, .9680, True),
])
def test_registry_matches_all_frozen_coverage_cells(
    scenario: str, method: CalibrationMethod, window: int, coverage: float, passes: bool,
) -> None:
    assert len(REGISTERED_CALIBRATIONS) == 14
    status, evidence = resolve_interval_calibration(
        scenario=scenario, method=method, window=window, sample_size=512, nominal_coverage=.95,
    )
    assert status == ("calibrated_pass" if passes else "calibrated_fail")
    assert evidence is not None and evidence in REGISTERED_CALIBRATIONS
    assert (evidence.scenario, evidence.method, evidence.window, evidence.sample_size) == (
        scenario, method, window, 512,
    )
    assert evidence.nominal_coverage == .95
    assert evidence.bootstrap_replicates == (399 if method == "time_series_mbb" else None)
    assert evidence.observed_coverage == coverage
    repetitions = 2000 if method == "cross_section_hac" else 500
    assert evidence.tolerance == pytest.approx(3 * np.sqrt(.95 * .05 / repetitions))
    assert evidence.passes is passes
    assert evidence.report_ref.startswith("docs/EVALUATION_ENGINE.md#61-")
    with pytest.raises(FrozenInstanceError):
        setattr(evidence, "passes", not passes)


@pytest.mark.parametrize(("scenario", "method", "window", "size", "nominal_coverage"), [
    (None, "cross_section_hac", 16, 512, .95),
    ("unknown", "cross_section_hac", 16, 512, .95),
    ("ar1_null", "cross_section_hac", 17, 512, .95),
    ("ar1_null", "time_series_mbb", 16, 512, .95),
    ("ar1_null", "time_series_mbb", 17, 511, .95),
    ("ar1_null", "time_series_mbb", 17, 512, .90),
])
def test_registry_has_no_fallback_matches(
    scenario: str | None, method: CalibrationMethod, window: int, size: int, nominal_coverage: float,
) -> None:
    assert resolve_interval_calibration(
        scenario=scenario, method=method, window=window, sample_size=size, nominal_coverage=nominal_coverage,
    ) == ("uncalibrated", None)


def _panel(n_assets: int, horizon: int = 5) -> EvaluationPanel:
    times = pd.date_range("2024-01-01", periods=512)
    index = pd.MultiIndex.from_product([times, range(n_assets)], names=["date", "asset"])
    rng = np.random.default_rng(71)
    return EvaluationPanel.from_long(pd.DataFrame({
        "factor": rng.normal(size=len(index)), horizon: rng.normal(size=len(index)),
    }, index=index))


def test_engine_hac_uses_effective_lag_and_spearman_method() -> None:
    panel = _panel(32)
    engine = EvaluationEngine("cross_sectional")
    options = {"calibration_scenario": "overlap_null"}
    adaptive = engine.evaluate(panel, **options).splits["full"].statistics.horizons[5]
    failed = engine.evaluate(panel, hac_lag=0, **options).splits["full"].statistics.horizons[5]
    passed = engine.evaluate(panel, hac_lag=16, **options).splits["full"].statistics.horizons[5]
    pearson = engine.evaluate(
        panel, hac_lag=16, ic_method="pearson", **options,
    ).splits["full"].statistics.horizons[5]
    undeclared = engine.evaluate(panel, hac_lag=16).splits["full"].statistics.horizons[5]
    assert (failed.hac.lag, failed.hac.calibration_status, failed.hac.reason) == (4, "calibrated_fail", None)
    assert adaptive.hac.calibration_status == "uncalibrated" and adaptive.hac.calibration_evidence is None
    assert (passed.hac.lag, passed.hac.calibration_status, passed.hac.reason) == (16, "calibrated_pass", None)
    assert evaluate_interval_usability(passed.hac, point_estimate=passed.ic_summary.mean).significance_interpretation_usable
    assert pearson.hac.calibration_status == undeclared.hac.calibration_status == "uncalibrated"
    assert (passed.hac.lower, passed.hac.upper) == (undeclared.hac.lower, undeclared.hac.upper)


def test_engine_mbb_uses_expected_grid_and_keeps_unavailable_reason() -> None:
    panel = _panel(2)
    engine = EvaluationEngine("time_series")
    grid = np.ones(panel.factor.shape, dtype=bool)
    grid[-1, 1] = False
    entries = np.broadcast_to(panel.datetimes.to_numpy()[:, None], panel.factor.shape)
    verified = engine.evaluate(
        panel, block_length=17, calibration_scenario="overlap_null",
        n_boot=399, min_valid_replicates=399, expected_grid=grid,
        entry_timestamps={5: entries}, exit_timestamps={5: entries + np.timedelta64(5, "D")},
    ).splits["full"].statistics.horizons[5].instruments
    passed, unmatched = verified[0].bootstrap, verified[1].bootstrap
    assert (passed.grid_size, passed.reason, passed.calibration_status) == (512, None, "calibrated_pass")
    assert (unmatched.grid_size, unmatched.reason, unmatched.calibration_status) == (511, None, "uncalibrated")
    missing = engine.evaluate(
        panel, block_length=17, calibration_scenario="overlap_null",
    ).splits["full"].statistics.horizons[5].instruments[0]
    assert (missing.bootstrap.reason, missing.bootstrap.calibration_status) == (
        "holding_intervals_unavailable", "calibrated_pass",
    )
    use = evaluate_interval_usability(missing.bootstrap, point_estimate=missing.spearman_ic.values[0])
    assert use.descriptive_stats_usable and not use.significance_interpretation_usable


@pytest.mark.parametrize(("n_boot", "missing_pair", "significance_usable"), [
    (2, False, False), (399, True, False), (399, False, True),
])
def test_engine_mbb_requires_replicates_and_complete_pairs_from_registered_design(
    n_boot: int, missing_pair: bool, significance_usable: bool,
) -> None:
    panel = _panel(1, horizon=1)
    if missing_pair:
        panel.valid[1][-1, 0] = False
    entries = panel.datetimes.to_numpy()[:, None]
    engine = EvaluationEngine("time_series")
    options = dict(
        block_length=1, n_boot=n_boot, min_valid_replicates=n_boot,
        entry_timestamps={1: entries}, exit_timestamps={1: entries + np.timedelta64(1, "D")},
    )
    tested = engine.evaluate(
        panel, calibration_scenario="independent_null", **options,
    ).splits["full"].statistics.horizons[1].instruments[0]
    reference = engine.evaluate(panel, **options).splits["full"].statistics.horizons[1].instruments[0]
    interval = tested.bootstrap
    assert interval.reason is None and interval.valid_replicates == n_boot
    assert interval.n_valid_pairs == 512 - int(missing_pair)
    assert (interval.lower, interval.upper) == (reference.bootstrap.lower, reference.bootstrap.upper)
    assert tested.spearman_ic.values[0] == reference.spearman_ic.values[0]
    usability = evaluate_interval_usability(interval, point_estimate=tested.spearman_ic.values[0])
    assert usability.calibration_status == "calibrated_pass"
    assert usability.calibration_evidence is not None
    assert usability.descriptive_stats_usable
    assert usability.significance_interpretation_usable is significance_usable


def test_bar_inference_and_published_diagnostics_report_usability() -> None:
    day = "2026-12-01"
    calendar = SessionCalendar("CME Globex Equity", day, day, rth_reference_calendar="NYSE")
    labeler = BarReturnLabeler(calendar, view="RTH", horizons=[1])
    bars = read_bar_csv(Path(__file__).parent / "fixtures/eval_engine/ts_diagnostics_contract/bars.csv")
    result = evaluate_bars(bars, labeler=labeler, analysis_mode="time_series", n_quantiles=2, diagnostics=True)
    inference = result.ic_inference["1min", 1, "NQZ26"]
    assert inference.calibration_status == "uncalibrated"
    assert inference.reason == "holding_intervals_unavailable"
    assert inference.descriptive_stats_usable and not inference.significance_interpretation_usable

    report = evaluate_diagnostics(result)
    horizon, = report["horizons"]
    assert horizon["bootstrap"]["reason"] == "insufficient_bootstrap_replicates"
    assert horizon["interval_usability"] == {
        "reason": "insufficient_bootstrap_replicates",
        "calibration_status": "uncalibrated", "calibration_evidence": None,
        "descriptive_stats_usable": True, "significance_interpretation_usable": False,
    }
    rows = diagnostics_rows(report)
    assert all(set(row) <= set(DIAGNOSTICS_CSV_COLUMNS) for row in rows)
    markdown = render_diagnostics_markdown(report, rows)
    assert "Calibration **uncalibrated**" in markdown
    assert "Descriptive statistics usable **yes**" in markdown
    assert "Significance interpretation usable **no**" in markdown


def test_reversed_full_diagnostics_use_one_bootstrap_and_requested_direction(monkeypatch) -> None:
    from backtest_and_analysis.evaluation import time_series

    day = "2026-12-01"
    calendar = SessionCalendar("CME Globex Equity", day, day, rth_reference_calendar="NYSE")
    labeler = BarReturnLabeler(calendar, view="RTH", horizons=[1])
    bars = read_bar_csv(Path(__file__).parent / "fixtures/eval_engine/ts_diagnostics_contract/bars.csv")
    calls = []
    original = time_series._bootstrap_spearman

    def record(*args, **kwargs):
        interval = original(*args, **kwargs)
        calls.append(interval)
        return interval

    monkeypatch.setattr(time_series, "_bootstrap_spearman", record)
    result = evaluate_bars(
        bars, labeler=labeler, analysis_mode="time_series", n_quantiles=2, direction=-1, diagnostics=True,
        bootstrap={"block_length": 1},
    )
    inference, = evaluate_diagnostics(result)["horizons"]
    assert (inference["direction"]["hits"], inference["direction"]["denominator"]) == (1, 6)
    assert len(calls) == 1
    assert (calls[0].lower, calls[0].upper) == pytest.approx((.18786728732554484, 1.0))


def test_full_diagnostics_reuse_configured_bootstrap_without_split(monkeypatch) -> None:
    day = "2026-12-01"
    calendar = SessionCalendar("CME Globex Equity", day, day, rth_reference_calendar="NYSE")
    labeler = BarReturnLabeler(calendar, view="RTH", horizons=[1])
    bars = read_bar_csv(Path(__file__).parent / "fixtures/eval_engine/ts_diagnostics_contract/bars.csv")
    options = dict(labeler=labeler, analysis_mode="time_series", n_quantiles=2, diagnostics=True)
    result = evaluate_bars(
        bars, bootstrap=dict(block_length=1, seed=73, n_boot=21, min_valid_replicates=15), **options,
    )

    def unexpected_evaluation(*args, **kwargs):
        pytest.fail("Rendering diagnostics must reuse statistics")

    monkeypatch.setattr(EvaluationEngine, "evaluate", unexpected_evaluation)
    inference, = evaluate_diagnostics(result)["horizons"]
    assert (inference["bootstrap"]["seed"], inference["bootstrap"]["n_boot"]) == (73, 21)
    assert inference["bootstrap"]["lower"] == pytest.approx(.322322, abs=1e-6)


def test_cross_section_bar_reports_a_point_even_with_degenerate_hac() -> None:
    frame = pd.concat([labels([i, i], instrument=str(i)) for i in range(1, 4)])
    result = BarCrossSectionalEvaluator(analysis_mode="cross_sectional").evaluate(frame)
    inference = result.ic_inference["1min", 1, None]
    assert inference.reason == "degenerate_hac_variance"
    assert inference.calibration_status == "uncalibrated"
    assert inference.descriptive_stats_usable and not inference.significance_interpretation_usable


def test_daily_adapters_keep_legacy_values_and_expose_uncalibrated_hac() -> None:
    index = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-01", periods=2), list("ABC")], names=["date", "asset"],
    )
    data = pd.DataFrame({
        "factor": [1., 2., 3.] * 2, "1D": [1., 2., 3., 3., 2., 1.],
        "5D": [1., 2., 3., np.nan, np.nan, np.nan], "factor_quantile": [1, 1, 2] * 2,
    }, index=index)
    result = AlphalensRunner(n_quantiles=2)._process_alphalens_results(data)
    assert set(result) == {"ic", "ir", "quantile_returns", "std_err"}
    frame = result["ic"]
    np.testing.assert_allclose(frame["1D"], [1., -1.])
    assert result["ir"].loc["5D", "ir"] == pytest.approx(1.)
    metadata = frame.attrs["hac_inference"]
    assert metadata["1D"]["reason"] is None
    assert metadata["5D"]["reason"] == "insufficient_valid_cross_sections"
    for stats in metadata.values():
        assert stats["calibration_status"] == "uncalibrated"
        assert stats["descriptive_stats_usable"] and not stats["significance_interpretation_usable"]

    t_stat, p_value = newey_west_mean_test([.1, .2, .3], max_lag=0)
    assert t_stat == pytest.approx(4.242640687119286)
    assert p_value == pytest.approx(2.20904969985853e-5)
    assert "uncalibrated" in newey_west_mean_test.__doc__


@pytest.fixture(scope="module")
def large_public_adapter_calibration_results() -> dict[tuple[str, int, int], object]:
    import run_analysis_main
    from backtest_and_analysis.time_series import evaluator as ts_evaluator
    from utils.trading_calendar import TradingCalendar

    results: dict[tuple[str, int, int], object] = {}
    rng = np.random.default_rng(20261207)
    n_assets = 40
    assets = [f"A{i:02d}" for i in range(n_assets)]
    for n_days, horizons in ((1457, (5,)), (4200, (5, 10))):
        dates = pd.bdate_range("2008-01-01", periods=n_days)
        factor = rng.normal(size=(n_days, n_assets))
        # Vary daily cross-section widths in [35, 40] while keeping all dates valid.
        for t in range(n_days):
            drop = t % 6
            if drop:
                factor[t, :drop] = np.nan
        factor_df = pd.DataFrame(factor, index=dates, columns=assets)
        cal = TradingCalendar(dates, dates[0], dates[-1])
        p_idx = pd.MultiIndex.from_product([assets, dates], names=["asset", "date"])
        pricing = pd.Series(np.full(len(p_idx), 100.0), index=p_idx)
        pricing.attrs["trading_calendar"] = cal

        idx = pd.MultiIndex.from_product([dates, assets], names=["date", "asset"])
        ret_cols = {f"{h}D": (0.25 * factor + rng.normal(size=(n_days, n_assets))).ravel() for h in horizons}
        fwd = pd.DataFrame(ret_cols, index=idx)

        quantiles = np.where(factor > np.nanmedian(factor, axis=1, keepdims=True), 2, 1)
        clean_df = pd.DataFrame({"factor": factor.ravel(), **ret_cols, "factor_quantile": quantiles.ravel()}, index=idx)
        clean_df = clean_df.dropna(subset=["factor"])
        al_res = AlphalensRunner(n_quantiles=2, periods=horizons)._process_alphalens_results(clean_df, trading_calendar=cal)
        rm_res = run_analysis_main._evaluate_daily_with_engine(
            factor_df, pricing, fwd, periods=horizons, n_quantiles=2, execution_lag=1,
        )

        utc_dates = dates.tz_localize("UTC")
        valid_mask = np.isfinite(factor.ravel())
        ts_single = np.repeat(utc_dates.to_numpy(), n_assets)
        bar_frames = []
        for h in horizons:
            ret_flat = ret_cols[f"{h}D"]
            bar_frames.append(pd.DataFrame({
                "instrument_id": np.tile(assets, n_days),
                "frequency": ["1d"] * (n_days * n_assets),
                "entry_offset_bars": np.ones(n_days * n_assets, dtype=int),
                "horizon_bars": np.full(n_days * n_assets, h, dtype=int),
                "signal_timestamp": pd.DatetimeIndex(ts_single, tz="UTC"),
                "signal_available_at": pd.DatetimeIndex(ts_single, tz="UTC"),
                "entry_timestamp": pd.DatetimeIndex(ts_single, tz="UTC"),
                "exit_bar_timestamp": pd.DatetimeIndex(ts_single, tz="UTC"),
                "exit_timestamp": pd.DatetimeIndex(ts_single, tz="UTC"),
                "scheduled_exit_timestamp": pd.DatetimeIndex(ts_single, tz="UTC"),
                "entry_price": np.full(n_days * n_assets, 100.0),
                "exit_price": np.full(n_days * n_assets, 100.0),
                "price_change_points": np.zeros(n_days * n_assets),
                "factor_value": factor.ravel(),
                "return_pct": np.where(valid_mask, ret_flat, np.nan),
                "status": np.where(valid_mask, "valid", "excluded"),
                "exclusion_reason": np.where(valid_mask, None, "missing_bar"),
            }))
        bar_res = ts_evaluator.BarCrossSectionalEvaluator(analysis_mode="cross_sectional", n_quantiles=2).evaluate(
            pd.concat(bar_frames, ignore_index=True)
        )
        if n_days == 4200:
            # Verify B1 (I2): 5000-session calendar with 800 omitted sessions (16% > 10% max_missing_fraction)
            # and unverifiable calendar_identity (no schedule) both fail closed to uncalibrated.
            cal5k = SessionCalendar("24/7", "2010-01-01", "2023-09-09")
            dates5k = pd.DatetimeIndex(cal5k.bar_grid("1d").timestamp_utc)
            ts_omitted = np.repeat(dates5k[800:].to_numpy(), n_assets)
            omitted_5k = bar_frames[0].assign(
                signal_timestamp=pd.DatetimeIndex(ts_omitted, tz="UTC"),
                signal_available_at=pd.DatetimeIndex(ts_omitted, tz="UTC"),
                entry_timestamp=pd.DatetimeIndex(ts_omitted, tz="UTC"),
                exit_bar_timestamp=pd.DatetimeIndex(ts_omitted, tz="UTC"),
                exit_timestamp=pd.DatetimeIndex(ts_omitted, tz="UTC"),
                scheduled_exit_timestamp=pd.DatetimeIndex(ts_omitted, tz="UTC"),
            )
            omitted_5k.attrs["calendar_identity"] = {
                "calendar_id": cal5k.calendar_id,
                "calendar_hash": cal5k.calendar_hash,
                "view": "ETH",
                "schedule": {
                    "start_date": "2010-01-01",
                    "end_date": "2023-09-09",
                    "rth_reference_calendar": cal5k.rth_reference_calendar,
                },
            }
            ev_bar = ts_evaluator.BarCrossSectionalEvaluator(analysis_mode="cross_sectional", n_quantiles=2)
            results[("bar_cs_over_missing", 5000, 5)] = ev_bar.evaluate(omitted_5k).ic_inference["1d", 5, None]
            unverifiable_4200 = bar_frames[0].copy()
            unverifiable_4200.attrs["calendar_identity"] = {
                "calendar_id": cal5k.calendar_id,
                "calendar_hash": cal5k.calendar_hash,
                "view": "ETH",
            }
            results[("bar_cs_unverifiable_cal", 4200, 5)] = ev_bar.evaluate(unverifiable_4200).ic_inference["1d", 5, None]
        for h in horizons:
            results[("alphalens", n_days, h)] = al_res["ic"].attrs["hac_inference"][f"{h}D"]
            results[("run_analysis_main", n_days, h)] = rm_res["ic"].attrs["hac_inference"][f"{h}D"]
            results[("bar_cs", n_days, h)] = bar_res.ic_inference["1d", h, None]
    return results


@pytest.mark.parametrize(("n_days", "horizon", "expected_status", "mismatch_token"), [
    (1457, 5, "uncalibrated", "grid_size"),
    (4200, 5, "calibrated_pass", None),
    (4200, 10, "uncalibrated", "horizon"),
])
def test_daily_and_bar_public_paths_resolve_adaptive_calibration(
    large_public_adapter_calibration_results: dict[tuple[str, int, int], object],
    n_days: int, horizon: int, expected_status: str, mismatch_token: str | None,
) -> None:
    for path_key in ("alphalens", "run_analysis_main", "bar_cs"):
        entry = large_public_adapter_calibration_results[(path_key, n_days, horizon)]
        info = entry if isinstance(entry, dict) else vars(entry)
        assert info["calibration_status"] == expected_status
        if mismatch_token is None:
            assert info["significance_interpretation_usable"] is True
            assert info["verified_horizon"] == horizon
            obs = info["adaptive_observation"]
            obs_d = obs if isinstance(obs, dict) else vars(obs)
            ev = info["calibration_evidence"]
            ev_d = ev if isinstance(ev, dict) else vars(ev)
            assert (obs_d["grid_size"], obs_d["n_valid"], obs_d["horizon"]) == (n_days, n_days, horizon)
            assert (obs_d["cross_section_width_min"], obs_d["cross_section_width_max"]) == (35, 40)
            assert ev_d["passes"] is True
        else:
            assert info["significance_interpretation_usable"] is False
            reasons = info["calibration_mismatch_reasons"] or ()
            assert any(mismatch_token in r for r in reasons), reasons


def test_daily_paths_non_integer_horizon_and_calendar_grid_alignment(monkeypatch: pytest.MonkeyPatch) -> None:
    from backtest_and_analysis import alphalens_runner
    from utils.trading_calendar import TradingCalendar

    captured_al, orig_usability = [], alphalens_runner.evaluate_interval_usability
    monkeypatch.setattr(alphalens_runner, "evaluate_interval_usability", lambda iv, **kw: (captured_al.append(kw), orig_usability(iv, **kw))[1])
    idx = pd.MultiIndex.from_product([pd.date_range("2024-01-01", periods=3), list("ABCD")], names=["date", "asset"])
    df = pd.DataFrame({
        "factor": [1., 2., 3., 4.] * 3, "5D": [1., 2., 3., 4., 2., 3., 4., 1., 4., 3., 2., 1.],
        "custom": [1., 2., 3., 4.] * 3, "factor_quantile": [1, 1, 2, 2] * 3,
    }, index=idx)
    res = AlphalensRunner(n_quantiles=2)._process_alphalens_results(df)
    assert len(captured_al) == 2 and captured_al[0]["horizon"] == 5 and captured_al[0]["ic_method"] == "spearman"
    assert list(captured_al[0]["cross_section_sizes"]) == [4, 4, 4] and captured_al[1]["horizon"] is None
    assert res["ic"].attrs["hac_inference"]["5D"]["calibration_status"] == "uncalibrated"

    # I2: missing middle trading session restores grid_size=12 while preserving ic DataFrame index; non-session fails closed.
    sessions = pd.bdate_range("2024-01-02", periods=12)
    cal = TradingCalendar(sessions, sessions[0], sessions[-1])
    kept = sessions.delete(5)
    rng = np.random.default_rng(77)
    f_vals = np.tile([1., 2., 3., 4.], len(kept))
    r_vals = np.repeat(np.linspace(-0.02, 0.03, len(kept)), 4) * f_vals + rng.normal(0.0, 0.005, len(kept) * 4)
    sparse_df = pd.DataFrame({
        "factor": f_vals,
        "1D": r_vals,
        "factor_quantile": [1, 1, 2, 2] * len(kept),
    }, index=pd.MultiIndex.from_product([kept, list("ABCD")], names=["date", "asset"]))
    aligned_res = AlphalensRunner(n_quantiles=2, periods=(1,))._process_alphalens_results(sparse_df, trading_calendar=cal)
    assert len(aligned_res["ic"]) == 11
    obs = aligned_res["ic"].attrs["hac_inference"]["1D"]["adaptive_observation"]
    assert obs is not None and (obs["grid_size"], obs["n_valid"]) == (12, 11)

    bad_cal = TradingCalendar(sessions.delete(3), sessions[0], sessions[-1])
    bad_res = AlphalensRunner(n_quantiles=2, periods=(1,))._process_alphalens_results(sparse_df, trading_calendar=bad_cal)
    assert bad_res["ic"].attrs["hac_inference"]["1D"]["calibration_status"] == "uncalibrated"
    assert bad_res["ic"].attrs["hac_inference"]["1D"]["adaptive_observation"] is None


def _synthetic_bar_labels_df(
    cal: SessionCalendar, frequency: str, horizon: int, width: int, *, slope: float = 0.25,
) -> tuple[pd.DataFrame, pd.DatetimeIndex, dict[str, object]]:
    dates = pd.DatetimeIndex(cal.bar_grid(frequency).timestamp_utc)
    t = dates.repeat(width)
    f = np.tile(np.arange(width, dtype=float), len(dates))
    r = np.random.default_rng(4).normal(size=len(t)) + slope * f
    df = pd.DataFrame(dict(
        instrument_id=[f"I{i}" for i in range(width)] * len(dates), frequency=frequency,
        entry_offset_bars=1, horizon_bars=horizon, signal_timestamp=t,
        signal_available_at=t + pd.Timedelta(minutes=1), entry_timestamp=t,
        exit_bar_timestamp=t, exit_timestamp=t, scheduled_exit_timestamp=t,
        entry_price=100., exit_price=100., price_change_points=0., factor_value=f,
        return_pct=r, status="valid", exclusion_reason=None,
    ))
    cal_id = dict(
        calendar_id=cal.calendar_id, calendar_hash=cal.calendar_hash, view="ETH",
        schedule=dict(
            start_date=cal.start.date().isoformat(), end_date=cal.end.date().isoformat(),
            rth_reference_calendar=cal.rth_reference_calendar,
        ),
    )
    df.attrs["calendar_identity"] = cal_id
    return df, dates, cal_id


def test_bar_hac_preserves_missing_session_and_rejects_over_missing(
    large_public_adapter_calibration_results: dict[tuple[str, int, int], object],
) -> None:
    cal = SessionCalendar("24/7", "2024-01-01", "2024-01-12")
    labels_df, dates, cal_id = _synthetic_bar_labels_df(cal, "1d", 1, 4, slope=0.25)
    ev = BarCrossSectionalEvaluator(analysis_mode="cross_sectional", n_quantiles=2)
    missing = labels_df.signal_timestamp.eq(dates[5])
    full = labels_df.copy()
    full.loc[missing, ["status", "exclusion_reason"]] = ["excluded", "missing_bar"]
    full.attrs["calendar_identity"] = cal_id
    omitted = labels_df.loc[~missing].copy()
    omitted.attrs["calendar_identity"] = cal_id
    res_full, res_omitted = ev.evaluate(full), ev.evaluate(omitted)
    a = res_full.ic_inference["1d", 1, None].adaptive_observation
    b = res_omitted.ic_inference["1d", 1, None].adaptive_observation
    assert a is not None and b is not None
    assert (a.grid_size, a.n_valid) == (b.grid_size, b.n_valid) == (12, 11)
    assert len(res_omitted.cross_sections) == 11

    # Unverifiable calendar_identity (missing schedule) must fail closed rather than calibrating on compressed rows.
    unverifiable = omitted.copy()
    unverifiable.attrs["calendar_identity"] = {"calendar_id": cal.calendar_id, "calendar_hash": cal.calendar_hash, "view": "ETH"}
    u_inf = ev.evaluate(unverifiable).ic_inference["1d", 1, None]
    assert u_inf.calibration_status == "uncalibrated" and u_inf.adaptive_observation is None

    # Public evaluate_bars path checks against the declared session grid (full-day 1380 1min ETH slots).
    nq_cal = SessionCalendar("NQ", "2026-12-01", "2026-12-01")
    ts_1m = pd.date_range("2026-12-01T14:31Z", periods=12, freq="1min")
    bars = pd.DataFrame({
        "timestamp_utc": ts_1m.repeat(4), "instrument_id": list("ABCD") * 12, "frequency": "1min",
        "open": 100.0, "high": 102.0, "low": 98.0, "close": 100.0 + labels_df.return_pct.to_numpy(), "volume": 1.0,
        "source": "SYNTHETIC", "data_version": "V1", "factor_value": labels_df.factor_value.to_numpy(),
    })
    bars_omitted = bars.loc[~bars["timestamp_utc"].eq(ts_1m[5])].copy()
    eb_res = evaluate_bars(
        bars_omitted, labeler=BarReturnLabeler(nq_cal, view="ETH", horizons=[1]),
        analysis_mode="cross_sectional", n_quantiles=2,
    )
    eb_inf = eb_res.ic_inference["1min", 1, None]
    assert eb_inf.adaptive_observation is not None and eb_inf.calibration_status == "uncalibrated"
    assert eb_inf.adaptive_observation.grid_size == len(nq_cal.bar_grid("1min", view="ETH")) == 1380
    assert len(eb_res.cross_sections) == 11

    # Large-panel missing-rate gate (5000 sessions, 800 omitted = 16% > 10%) and unverifiable large calendar.
    over_inf = large_public_adapter_calibration_results[("bar_cs_over_missing", 5000, 5)]
    assert over_inf.calibration_status == "uncalibrated" and not over_inf.significance_interpretation_usable
    assert over_inf.adaptive_observation is not None
    assert (over_inf.adaptive_observation.grid_size, over_inf.adaptive_observation.n_valid) == (5000, 4200)
    assert any("missing_fraction" in reason for reason in (over_inf.calibration_mismatch_reasons or ()))

    unver_large = large_public_adapter_calibration_results[("bar_cs_unverifiable_cal", 4200, 5)]
    assert unver_large.calibration_status == "uncalibrated" and not unver_large.significance_interpretation_usable
    assert unver_large.adaptive_observation is None


def test_bar_hac_preserves_missing_intraday_window_edge() -> None:
    cal = SessionCalendar("24/7", "2024-01-01", "2024-01-04")
    df, dates, _ = _synthetic_bar_labels_df(cal, "1min", 5, 40, slope=0.025)
    missing = df.signal_timestamp.isin(dates[:900])
    full = df.copy()
    full.loc[missing, ["status", "exclusion_reason"]] = ["excluded", "missing_bar"]
    ev = BarCrossSectionalEvaluator(analysis_mode="cross_sectional", n_quantiles=2)
    for frame in (full, df.loc[~missing]):
        x = ev.evaluate(frame).ic_inference["1min", 5, None]
        assert (x.adaptive_observation.grid_size, x.adaptive_observation.n_valid, x.calibration_status) == (5760, 4860, "uncalibrated")


def test_evaluate_bars_reuses_custom_overrides_calendar_without_default_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backtest_and_analysis.evaluation.types import interval_usability_payload
    from utils import session_calendar

    custom_ov = tmp_path / "custom_calendar_overrides.json"
    custom_ov.write_bytes(session_calendar.DEFAULT_OVERRIDES.read_bytes())
    cal = SessionCalendar("XNYS", "2024-01-02", "2024-01-05", overrides_path=custom_ov)
    ts = pd.DatetimeIndex(cal.bar_grid("1h", view="ETH").timestamp_utc)
    n_b, insts = len(ts), ["AAPL", "MSFT", "NVDA"]
    rng = np.random.default_rng(17)
    f_mat = rng.normal(size=(n_b, len(insts)))
    c_mat = 100.0 + rng.normal(0.0, 2.0, size=(n_b, len(insts))) + 0.3 * f_mat
    bars = pd.DataFrame({
        "timestamp_utc": ts.repeat(len(insts)),
        "instrument_id": insts * n_b,
        "frequency": "1h",
        "open": 100.0,
        "high": np.maximum(100.0, c_mat.ravel()) + 2.0,
        "low": np.minimum(100.0, c_mat.ravel()) - 2.0,
        "close": c_mat.ravel(),
        "volume": 100.0,
        "source": "SYNTHETIC",
        "data_version": "V1",
        "factor_value": f_mat.ravel(),
    })
    bars_omitted = bars.loc[~bars["timestamp_utc"].eq(ts[3])].copy()
    labeler = BarReturnLabeler(cal, view="ETH", horizons=[1])
    expected = evaluate_bars(
        bars_omitted, labeler=labeler, analysis_mode="cross_sectional", n_quantiles=2, min_cross_section_size=2,
    )
    assert expected.ic_inference["1h", 1, None].adaptive_observation is not None

    cal_btc = SessionCalendar("24/7", "2024-01-02", "2024-01-05", overrides_path=custom_ov)
    ts_btc = pd.DatetimeIndex(cal_btc.bar_grid("1h", view="ETH").timestamp_utc)
    c_btc = 100.0 + rng.normal(0.0, 2.0, size=len(ts_btc))
    bars_multi = pd.concat([
        bars,
        pd.DataFrame({
            "timestamp_utc": ts_btc, "instrument_id": "BTC", "frequency": "1h",
            "open": 100.0, "high": np.maximum(100.0, c_btc) + 2.0, "low": np.minimum(100.0, c_btc) - 2.0,
            "close": c_btc, "volume": 100.0, "source": "SYNTHETIC", "data_version": "V1",
            "factor_value": rng.normal(size=len(ts_btc)),
        }),
    ], ignore_index=True)
    labeler_multi = BarReturnLabeler({"AAPL": cal, "MSFT": cal, "NVDA": cal, "BTC": cal_btc}, view="ETH", horizons=[1])
    expected_multi = evaluate_bars(
        bars_multi, labeler=labeler_multi, analysis_mode="cross_sectional", n_quantiles=2, min_cross_section_size=2,
    )
    assert expected_multi.ic_inference["1h", 1, None].adaptive_observation is not None

    monkeypatch.setattr(session_calendar, "DEFAULT_OVERRIDES", tmp_path / "missing_calendar_overrides.json")
    for cur_bars, cur_labeler, cur_expected in (
        (bars_omitted, labeler, expected),
        (bars_multi, labeler_multi, expected_multi),
    ):
        actual = evaluate_bars(
            cur_bars, labeler=cur_labeler, analysis_mode="cross_sectional", n_quantiles=2, min_cross_section_size=2,
        )
        assert actual.ic_inference.keys() == cur_expected.ic_inference.keys()
        for key in cur_expected.ic_inference:
            assert interval_usability_payload(actual.ic_inference[key]) == interval_usability_payload(cur_expected.ic_inference[key])
        assert actual.ic_inference["1h", 1, None].adaptive_observation is not None

    # Direct BarCrossSectionalEvaluator.evaluate (without labeler) must fail closed on missing DEFAULT_OVERRIDES.
    direct_labels = expected.per_bar_labels.copy()
    direct_labels.attrs["calendar_identity"] = expected.calendar_identity
    direct_inf = BarCrossSectionalEvaluator(
        analysis_mode="cross_sectional", n_quantiles=2, min_cross_section_size=2,
    ).evaluate(direct_labels).ic_inference["1h", 1, None]
    assert direct_inf.calibration_status == "uncalibrated"
    assert direct_inf.adaptive_observation is None
