"""Rebalance planning, legacy parity and unified execution."""

import json
import logging
import random
from types import SimpleNamespace

import duckdb
import pandas as pd
import pytest

from calendar_test_support import seed_calendar
from factor_synthesis.core.calendar_skip import parse_skip_rules
from factor_synthesis.orchestration.backtest_bridge import (
    _check_first_bar_prewindow_signal,
    _rebalance_plan_diagnostic,
    run_vectorbt_backtest,
)
from factor_synthesis.orchestration import backtest_bridge
from factor_synthesis.orchestration.rebalance_plan import (
    UnifiedRebalancePlanError, build_rebalance_plan, unified_holding_period,
)
from factor_synthesis.orchestration.rolling_runner import _prepare_size_conditional_inputs
from factor_synthesis.pipeline.lasso_method import _strict_label_exit_index
from factor_synthesis.vectorbt_adapter import benchmark_suite
from factor_synthesis.vectorbt_adapter.backtest_runner import VectorBTBacktestRunner
from factor_synthesis.vectorbt_adapter.utils import compute_rebalance_dates, intraday_rebalance_sessions
from market_db_samples import declare_market_db
from run_factor_synthesis import FactorSynthesizer
from utils.output_paths import bind_output_defaults
from utils.session_calendar import SessionCalendar
from utils.stock_pool_schedule import generate_rebalance_dates, load_pool_policy, resolve_schedule
from utils.trading_calendar import TradingCalendar, load_trading_calendar


@pytest.mark.parametrize(
    "step,missing,window_start,expected",
    [(1, False, 0, [0, 1, 2, 3, 4, 5]), (5, False, 0, [0, 5]),
     (2, False, 1, [2, 4]), (2, True, 0, [0, 3, 5])],
)
def test_plan_counts_only_eligible_sessions(step, missing, window_start, expected):
    dates = pd.bdate_range("2026-01-05", periods=6)
    eligible = dates.delete(2) if missing else dates
    plan = build_rebalance_plan(eligible, anchor=dates[0], holding_period=step)
    window = plan.dates[plan.dates >= dates[window_start]]
    pd.testing.assert_index_equal(window, dates[expected])
    if window_start == 0:
        synth = object.__new__(FactorSynthesizer)
        pairs = synth._label_entry_exit_dates(list(plan.dates), eligible)
        assert pairs == list(zip(dates[expected][:-1], dates[expected][1:]))


@pytest.mark.parametrize("invalid", [0, -1, 1.5, True, None, "2"])
def test_plan_requires_explicit_positive_integer(invalid):
    dates = pd.bdate_range("2026-01-05", periods=6)
    with pytest.raises(ValueError, match="holding_period") as error:
        build_rebalance_plan(dates, anchor=dates[0], holding_period=invalid)
    assert repr(invalid) in str(error.value)


def test_skip_window_keeps_cadence_and_forces_legacy_label_exit():
    dates = pd.bdate_range("2026-01-05", periods=7)
    plan = build_rebalance_plan(dates, anchor=dates[0], holding_period=2)
    synth = object.__new__(FactorSynthesizer)
    synth.skip_months = parse_skip_rules(["01-08:01-09"])
    pd.testing.assert_index_equal(plan.dates, dates[::2])
    assert synth._label_entry_exit_dates(list(plan.dates), dates) == [
        (dates[0], dates[2]), (dates[2], dates[3]),
    ]


def test_plan_prefix_invariance_on_twenty_date_grids():
    rng = random.Random(2845)
    sessions = pd.bdate_range("2026-01-05", periods=90)
    for _ in range(20):
        dates = sessions[sorted(rng.sample(range(len(sessions)), rng.randint(12, 35)))]
        anchor_pos = rng.randrange(len(dates) - 1)
        cutoff_pos = rng.randrange(anchor_pos, len(dates) - 1)
        anchor, cutoff, step = dates[anchor_pos], dates[cutoff_pos], rng.randint(1, 6)
        full = build_rebalance_plan(dates, anchor=anchor, holding_period=step)
        prefix = build_rebalance_plan(dates[:cutoff_pos + 1], anchor=anchor, holding_period=step)
        pd.testing.assert_index_equal(full.dates[full.dates <= cutoff], prefix.dates)
        assert full.input_digest != prefix.input_digest


@pytest.mark.parametrize(
    "holding_period,window_start,label_mode,expected_label_step,expected_sim_step,first_diff",
    [(None, 1, "next_rebalance_open", 1, 5, 1),
     (2, 2, "next_rebalance_close", 2, 2, 2),
     (2, 0, "next_rebalance_open", 2, 2, None)],
)
def test_loaded_config_reports_legacy_schedules_without_changing_outputs(
    tmp_path, monkeypatch, caplog, holding_period, window_start, label_mode,
    expected_label_step, expected_sim_step, first_diff,
):
    dates = pd.bdate_range("2026-01-05", periods=7)
    stock = "000001.XSHE"
    prices = pd.DataFrame({stock: [10., 11., 13., 14., 17., 18., 19.]}, index=dates)
    scores = pd.DataFrame({stock: [1., 2., 3., 4., 5., 6., 7.]}, index=dates)
    panel = scores.rename_axis(index="date", columns="stock_code").stack().to_frame("score")
    sim_prices = prices.iloc[window_start:]
    sim_scores = scores.iloc[window_start:]
    pricing = sim_prices.rename_axis(index="date", columns="asset").stack()
    cfg_path = tmp_path / "config.json"
    top_k = {
        "enabled": True, "top_k": 1, "enable_tday_filter": False, "allow_oos_score_reuse": True,
    }
    if holding_period is not None:
        top_k["holding_period"] = holding_period
    cfg_path.write_text(json.dumps({
        "database": {},
        "analysis_period": {"start_date": dates[window_start].date().isoformat(), "end_date": dates[-1].date().isoformat()},
        "factor_groups": {"g": {"factors": ["f"]}},
        "synthesis_methods": {"m": {"method": "lasso", "factor_group": "g", "standardize": False}},
        "label_definition": {"mode": label_mode},
        "stock_pool": {"use_dynamic_pools": True},
        "performance_evaluation": {"top_k_strategy": top_k},
    }), encoding="utf-8")
    synth = object.__new__(FactorSynthesizer)
    synth.config_path, synth.logger, synth.run_id = str(cfg_path), logging.getLogger(__name__), "synthetic"
    synth.config = bind_output_defaults(synth._load_config(), directory=tmp_path)
    bundle_dir = tmp_path / "weights"
    bundle_dir.mkdir()
    (bundle_dir / "lasso_model_bundle_m.json").write_text(json.dumps({"index": {"models": [{
        "train_end": "2025-12-30",
        "feature_names": ["f"],
        "weights": {"f": 1.0},
        "standardize": False,
        "postprocess_cs_standardize": False,
    }]}}), encoding="utf-8")
    loaded_top_k = synth.config["performance_evaluation"]["top_k_strategy"]
    assert loaded_top_k == top_k
    synth.frequency = "1d"
    synth.return_series_output_dir = synth.factor_duckdb_path = synth.price_duckdb_path = None
    synth._use_slot_feeds = lambda: False
    synth._get_slot = lambda: None
    def dynamic_pools(start, end):
        # Complete-period pools can carry one effective pool into a new window.
        offset = max(0, dates.get_loc(pd.Timestamp(start)) - 1)
        return {day.date().isoformat(): [stock] for day in dates[offset:] if day <= pd.Timestamp(end)}

    synth._compute_dynamic_pools_for_topk = dynamic_pools
    synth._get_complete_price_data_for_vectorbt = lambda _, start, end: (prices.loc[start:end], None)
    synth._get_open_price_data = lambda _, start, end, **kw: prices.loc[start:end]
    observed = []

    class RecordingRunner(VectorBTBacktestRunner):
        def _compute_target_weights(self, factor_df, price_df, dynamic_pools, rebalance_dates, **kwargs):
            assert self.score_source == "input_factor"
            targets = super()._compute_target_weights(factor_df, price_df, dynamic_pools, rebalance_dates, **kwargs)
            observed.append((pd.DatetimeIndex(rebalance_dates), targets.copy(), factor_df.copy()))
            return targets

    with duckdb.connect(":memory:", config={"threads": 1}) as conn:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2025-12-29" if window_start else "2026-01-05", "2026-01-15")
        synth._get_price_conn = lambda: conn
        pools = synth._compute_dynamic_pools_for_topk(dates[window_start], dates[-1])
        if holding_period is None:
            for cfg, expected in (
                (loaded_top_k, None),
                ({**loaded_top_k, "holding_period": 1}, "first_bar_prewindow_signal_mismatch"),
            ):
                assert _check_first_bar_prewindow_signal(
                    [{"train_end": "2025-12-30"}], price_wide=sim_prices, dynamic_pools=pools,
                    top_k_cfg=cfg, slot=None, price_conn=conn, price_db_path=None, frequency="1d",
                ) == expected

        def run():
            labels = synth.calculate_forward_returns(panel)
            synth._vectorbt_result_summaries = []
            run_vectorbt_backtest(synth, sim_scores, "m", pricing, runner_cls=RecordingRunner)
            summary, = synth._vectorbt_result_summaries
            assert "error" not in summary, summary
            backtest = synth._last_bundle_backtest
            return labels, summary, backtest["returns_series"], backtest["execution_bars_fingerprint"]

        baseline = run()
        if holding_period == 2:
            assert baseline[0].tolist() == [13 / 10 - 1, 17 / 13 - 1, 19 / 17 - 1]
            assert list(baseline[0].index.get_level_values("date")) == list(dates[[0, 2, 4]])
            assert synth._composite_cache_path("m", base_dir=str(tmp_path)) == tmp_path / "composite_cache_m.parquet"
            assert "rebalance_plan" not in baseline[1]
            fee_return = -0.0029910269192421402
            expected_returns = [fee_return, 17 / 14 - 1, 18 / 17 - 1, 19 / 18 - 1]
            if not window_start:
                expected_returns.insert(1, 14 / 13 - 1)
            expected_returns = [0.] * (2 if not window_start else 1) + expected_returns
            assert baseline[2].tolist() == pytest.approx(expected_returns, rel=0, abs=1e-15)
            cache_path = benchmark_suite.fixed_benchmark_cache_path(
                cache_dir=tmp_path, base_config={"top_k_strategy": top_k},
                price_df=sim_prices, open_df=sim_prices, factor_ratio_df=None, dynamic_pools=pools,
                factor1_panel=None, rank_average_score=None, quality_score=None, candidate_is_rank_average=False,
                random_seeds=0, rebalance_dates=list(dates[max(0, window_start - 1)::2]),
            )
            # NERE-3883 / NERE-3972 (D2=A): benchmark_suite._CACHE_KEY_VERSION bumped 4 -> 5
            # (equal-weight benchmark isolation); serialized cache payload diff is schema-only.
            frozen_digest = (
                "87abf760a23cbfd784ef7b9fa5fd55caa6570e0c0b5b1d6a99512ae02c42fdc1" if window_start
                else "20e6b7013ee89e164de0a63c4482d0bac7ac623305dc19c7ab62a4c0b5d40c72"
            )
            assert cache_path.name == f"fixed_benchmark_{frozen_digest}.pkl"
        synth._execution_metrics = {"synthesis_diagnostics": []}
        monitored = run()
        outcomes = [monitored]

        if first_diff is None:
            def fail_comparison(*args):
                raise ValueError("invalid comparison dates")

            with monkeypatch.context() as patch, caplog.at_level(logging.DEBUG):
                patch.setattr(backtest_bridge, "_rebalance_plan_diagnostic", fail_comparison)
                outcomes.append(run())
            assert "Unable to compare rebalance plans" in caplog.messages

    for labels, summary, returns, fingerprint in outcomes:
        pd.testing.assert_series_equal(labels, baseline[0], check_exact=True)
        assert labels.attrs == baseline[0].attrs
        assert summary == baseline[1] and fingerprint == baseline[3]
        pd.testing.assert_series_equal(returns, baseline[2], check_exact=True)
    assert len(observed) == len(outcomes) + 1
    pool_start = max(0, window_start - 1)
    pd.testing.assert_index_equal(observed[0][0], dates[pool_start::expected_sim_step])
    for schedule, targets, scores in observed[1:]:
        pd.testing.assert_index_equal(schedule, observed[0][0])
        pd.testing.assert_frame_equal(targets, observed[0][1], check_exact=True)
        pd.testing.assert_frame_equal(scores, observed[0][2], check_exact=True)
    diag, = synth._execution_metrics["synthesis_diagnostics"]
    assert diag["trial_id"] == monitored[1]["trial_id"]
    assert diag["oos_score_reuse_requested"] and diag["oos_score_reuse_gate_result"] == "ok"
    assert [diag[k]["holding_period"] for k in ("label", "first_bar_reuse", "simulation")] == [
        expected_label_step, expected_sim_step, expected_sim_step,
    ]
    assert diag["label"]["start"] == dates[0].date().isoformat()
    assert diag["simulation"]["start"] == diag["first_bar_reuse"]["start"] == dates[pool_start].date().isoformat()
    assert diag["simulation"]["window_start"] == dates[window_start].date().isoformat()
    assert diag["first_difference_date"] == (dates[first_diff].date().isoformat() if first_diff is not None else None)
    if holding_period is not None:
        perturbed_prices, perturbed_scores = sim_prices.copy(), sim_scores.copy()
        perturbed_prices.loc[dates[4]:] *= 2
        perturbed_scores.loc[dates[4]:] *= -1
        perturbed = _rebalance_plan_diagnostic(
            synth, loaded_top_k, pools, perturbed_prices, perturbed_scores, "1d"
        )
        assert perturbed["unified_plan"] == diag["unified_plan"]
    if first_diff is None:
        assert diag["difference_count"] == 0 and diag["affected_interval"] is None
        assert diag["unified_plan"]["simulation_difference_count"] == 0
    if holding_period is None:
        assert diag["unified_plan"] == {"status": "holding_period_missing"}
        assert [diag[k]["source"] for k in ("label", "first_bar_reuse", "simulation")] == [
            "_label_rebalance_dates", "_check_first_bar_prewindow_signal", "VectorBTBacktestRunner",
        ]


@pytest.mark.parametrize("excluded", ["static", "disabled", "plugin", "external_dates", "aware", "intraday", "fixed_label"])
def test_comparison_is_limited_to_planned_daily_dynamic_top_k(excluded):
    dates = pd.bdate_range("2026-01-05", periods=6, tz="UTC" if excluded == "aware" else None)
    frame = pd.DataFrame({"A": 1.}, index=dates)
    cfg = {
        "label_definition": {"mode": "close_to_close" if excluded == "fixed_label" else "next_rebalance_close"},
        "stock_pool": {"use_dynamic_pools": excluded != "static"},
    }
    synth = object.__new__(FactorSynthesizer)
    synth.config, synth._execution_metrics = cfg, {}
    top_k = {"enabled": excluded != "disabled"}
    if excluded == "plugin":
        top_k["strategy_plugin"] = {"plugin_id": "unused"}
    if excluded == "external_dates":
        top_k["rebalance_dates"] = []
    pools = {date.date().isoformat(): ["A"] for date in dates}
    assert _rebalance_plan_diagnostic(
        synth, top_k, pools, frame, frame, "5m" if excluded == "intraday" else "1d"
    ) is None


@pytest.mark.parametrize("label_mode", ["next_rebalance_open", "next_rebalance_close"])
def test_snapshot_plan_parity(tmp_path, monkeypatch, caplog, label_mode):
    dates = pd.bdate_range("2026-01-05", periods=6)
    prices = pd.DataFrame({"A": [10., 12., 11., 13., 16., 18.]}, index=dates)
    frame = prices.rename_axis(index="date", columns="stock_code").stack().to_frame("x")
    source = tmp_path / "p.json"
    source.write_text(prices.to_json(), encoding="utf-8")
    top = dict(enabled=True, top_k=10, holding_period=1, cost_rate=.001, enable_tday_filter=True)
    pools = {day.date().isoformat(): ["A"] for day in dates}
    label = {"mode": label_mode}
    synth = object.__new__(FactorSynthesizer)
    synth.config = {
        "label_definition": label,
        "stock_pool": {"use_dynamic_pools": True},
        "performance_evaluation": {"top_k_strategy": top},
        "database": {"price_db": {"duckdb_path": str(source)}},
    }
    synth.logger, synth._execution_metrics = logging.getLogger(__name__), {}
    synth._compute_dynamic_pools_for_topk = lambda *_: pools
    synth._load_market_cap_data = lambda *a, **k: frame.x
    label_reads = []

    def read_label_prices(stocks, start, end, **kwargs):
        label_reads.append((pd.Timestamp(start), pd.Timestamp(end)))
        return prices

    synth._get_open_price_data = read_label_prices
    synth._get_complete_price_data_for_vectorbt = lambda *a: (read_label_prices(*a), None)

    def fail_observation(*args):
        raise RuntimeError("Could not read dynamic pool schema") from duckdb.IOException("read failed")

    outcomes = []
    with duckdb.connect(":memory:", config={"threads": 1}) as conn:
        seed_calendar(conn, "2026-01-01", "2026-01-20")
        synth._get_price_conn = lambda: conn
        for expected_status, observation_fails in (("miss", False), ("hit", False), ("hit", True)):
            synth._label_rebalance_observation = None
            if observation_fails:
                monkeypatch.setattr(synth, "_label_rebalance_dates", fail_observation)
            cfg = {"size_conditioning": {"prepared_cache": {"cache_root": str(tmp_path)}}}
            with caplog.at_level(logging.DEBUG):
                factors, labels, _ = _prepare_size_conditional_inputs(
                    synth, synthesis_name="m", synthesis_config=cfg, all_factor_names=["x"],
                    effective_label=label, data_start_date="2026-01-05", end_date="2026-01-12",
                    frame=frame, all_pool_stocks=None,
                )
            snapshot = cfg["_prepared_snapshot"]
            assert snapshot["status"] == expected_status
            outcomes.append((factors, labels, cfg["_label_exit_dates"], snapshot["key"]))
            if observation_fails:
                assert "Unable to observe rebalance plan on prepared snapshot hit" in caplog.messages
                assert synth._label_rebalance_observation is None
                continue
            report = _rebalance_plan_diagnostic(synth, top, pools, prices, prices, "1d")
            assert report["difference_count"] == 0
            assert report["label"]["start"] == "2026-01-05"
            assert report["unified_plan"]["status"] == "computed"
            assert labels.notna().sum() == 5
            if expected_status == "miss":
                cold_report = report
            else:
                assert report == cold_report

    assert label_reads == [(dates[0], dates[-1])]
    cold, *warm = outcomes
    for factors, labels, exits, key in warm:
        pd.testing.assert_frame_equal(cold[0], factors, check_exact=True)
        pd.testing.assert_series_equal(cold[1], labels, check_exact=True)
        assert cold[1].attrs == labels.attrs
        assert (exits, key) == cold[2:]


@pytest.mark.parametrize("value", [True, "on", [1], 1])
def test_invalid_quality_filter_skips_diagnostic(value, caplog):
    synth = SimpleNamespace(
        config={"stock_pool": {"use_dynamic_pools": True}},
        _execution_metrics={}, logger=logging.getLogger(__name__),
    )
    top = {"enabled": True, "quality_filter": value}
    with caplog.at_level(logging.DEBUG):
        enabled = backtest_bridge.rebalance_plan_diagnostic_enabled(synth, top, "1d")
    assert enabled is False
    assert "Skipping rebalance plan diagnostic: quality_filter must be a mapping" in caplog.messages
    assert top == {"enabled": True, "quality_filter": value}


@pytest.mark.slow
def test_non_mapping_quality_filter_preserves_snapshot_and_backtest(tmp_path, caplog):
    dates = pd.bdate_range("2026-01-05", periods=7)
    prices = pd.DataFrame({"A": [10., 11., 13., 14., 17., 18., 19.]}, index=dates)
    frame = prices.rename_axis(index="date", columns="stock_code").stack().to_frame("x")
    source = tmp_path / "p.json"
    source.write_text(prices.to_json(), encoding="utf-8")
    synth = object.__new__(FactorSynthesizer)
    synth.logger, synth._execution_metrics = logging.getLogger(__name__), {}
    label = {"mode": "next_rebalance_close"}
    top = dict(enabled=True, top_k=1, holding_period=2, quality_filter=True)
    synth.config = {
        "label_definition": label,
        "stock_pool": {"use_dynamic_pools": True},
        "performance_evaluation": {"top_k_strategy": top},
        "database": {"price_db": {"duckdb_path": str(source)}},
        "analysis_period": {"start_date": "2026-01-05", "end_date": "2026-01-13"},
    }
    pools = {day.date().isoformat(): ["A"] for day in dates}
    synth._compute_dynamic_pools_for_topk = lambda *_: pools
    synth._get_complete_price_data_for_vectorbt = lambda *_: (prices, None)
    synth._load_market_cap_data = lambda *a, **k: frame.x
    snapshots, trials = [], []
    skip_message = "Skipping rebalance plan diagnostic: quality_filter must be a mapping"
    with duckdb.connect(":memory:", config={"threads": 1}) as conn, caplog.at_level(logging.DEBUG):
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2026-01-05", "2026-01-15")
        synth._get_price_conn = lambda: conn
        for status in ("miss", "hit"):
            synth._label_rebalance_observation = None
            cfg = {"size_conditioning": {"prepared_cache": {"cache_root": str(tmp_path)}}}
            factors, labels, _ = _prepare_size_conditional_inputs(
                synth, synthesis_name="m", synthesis_config=cfg,
                all_factor_names=["x"], effective_label=label, data_start_date="2026-01-05",
                end_date="2026-01-13", frame=frame, all_pool_stocks=None,
            )
            snapshot = cfg["_prepared_snapshot"]
            assert (snapshot["status"], len(factors), labels.notna().sum()) == (status, 7, 3)
            snapshots.append((factors, labels, snapshot["key"], cfg["_label_exit_dates"]))
        assert skip_message in caplog.messages
        assert synth._label_rebalance_observation is None

        synth.config_path, synth.run_id = str(tmp_path / "synthetic.json"), "synthetic"
        synth.return_series_output_dir = synth.factor_duckdb_path = synth.price_duckdb_path = None
        synth._use_slot_feeds = lambda: False
        synth._get_slot = lambda: None
        synth._get_open_price_data = lambda *_: prices
        pricing = prices.rename_axis(index="date", columns="asset").stack()
        top.update(score_source="input_factor", enable_tday_filter=False)
        top.pop("quality_filter")
        for malformed_filter in (False, True):
            caplog.clear()
            synth._execution_metrics = {}
            synth._vectorbt_result_summaries = []
            if malformed_filter:
                top["quality_filter"] = True
            run_vectorbt_backtest(synth, prices, "m", pricing)
            summary, = synth._vectorbt_result_summaries
            assert "error" not in summary, summary
            assert (skip_message in caplog.messages) == malformed_filter
            assert bool(synth._execution_metrics.get("synthesis_diagnostics")) != malformed_filter
            trials.append((summary, synth._last_bundle_backtest["returns_series"]))

    cold, warm = snapshots
    pd.testing.assert_frame_equal(cold[0], warm[0], check_exact=True)
    pd.testing.assert_series_equal(cold[1], warm[1], check_exact=True)
    assert cold[1].attrs == warm[1].attrs
    assert cold[2:] == warm[2:]
    baseline, malformed = trials
    assert malformed[0] == baseline[0]
    pd.testing.assert_series_equal(malformed[1], baseline[1], check_exact=True)


@pytest.mark.parametrize("plugin_enabled", [True, False])
def test_exclude_external_position_plugin(plugin_enabled):
    synth = object.__new__(FactorSynthesizer)
    synth._execution_metrics = {}
    synth.config = {
        "stock_pool": {"use_dynamic_pools": True},
        "label_definition": {"mode": "next_rebalance_open"},
    }
    frame = pd.DataFrame({"A": [1., 2.]}, index=pd.bdate_range("2026-01-05", periods=2))
    pools = {day.date().isoformat(): ["A"] for day in frame.index}
    external = {
        "enabled": plugin_enabled,
        "position_plugin_id": "one_sided_linear_v1",
        "signal_path": "synthetic.parquet",
        "signal_sha256": "a" * 64,
    }
    top = {"enabled": True, "top_k": 1, "holding_period": 1, "risk_overlay": {"external_regime": external}}
    report = _rebalance_plan_diagnostic(synth, top, pools, frame, frame, "1d")
    assert (report is None) == plugin_enabled


def _unified_config(step=2, *, reuse=True):
    return {
        "label_definition": {"mode": "next_rebalance_open"},
        "stock_pool": {"use_dynamic_pools": True, "rebalance_schedule": "monthly"},
        "factor_groups": {"g": {"factors": ["f"]}},
        "synthesis_methods": {"m": {"method": "lasso", "factor_group": "g", "standardize": False}},
        "performance_evaluation": {
            "top_k_strategy": {
                "enabled": True, "top_k": 1, "enable_tday_filter": False,
                "holding_period": step, "rebalance_plan": "unified", "allow_oos_score_reuse": reuse,
            }
        },
    }


@pytest.mark.parametrize("step", [None, 0, -1, 1.5, True])
def test_unified_config_requires_explicit_positive_step(step):
    cfg = _unified_config(step)
    top = cfg["performance_evaluation"]["top_k_strategy"]
    if step is None:
        del top["holding_period"]
    with pytest.raises(ValueError, match="holding_period") as error:
        unified_holding_period(cfg, "1d", "lasso")
    if step is None:
        assert "labels use 1, simulation and first-bar reuse use 5" in str(error.value)
    else:
        assert repr(step) in str(error.value)


@pytest.mark.parametrize(
    "section,key,value,frequency,method,message",
    [
        ("top", "strategy_plugin", {"rebalance_dates_source": {"path": "dates.json"}}, "1d", "lasso", "plugins"),
        ("top", "rebalance_dates", [], "1d", "lasso", "external rebalance dates"),
        ("stock_pool", "use_dynamic_pools", False, "1d", "lasso", "dynamic stock pool"),
        ("top", "enabled", False, "1d", "lasso", "daily Top-K"),
        ("top", "enabled", True, "15m", "lasso", "daily Top-K"),
        ("label_definition", "mode", "close_to_close", "1d", "lasso", "next_rebalance_open"),
        ("top", "enabled", True, "1d", "weighted_sum", "weighted_sum"),
        ("synthesis_reuse", "enabled", True, "1d", "lasso", "existing bundles"),
        ("top", "rebalance_plan", "unrecognised", "1d", "lasso", "must be 'unified'"),
    ],
)
def test_unified_config_fails_closed(section, key, value, frequency, method, message):
    cfg = _unified_config()
    top = cfg["performance_evaluation"]["top_k_strategy"]
    (top if section == "top" else cfg.setdefault(section, {}))[key] = value
    with pytest.raises(ValueError, match=message):
        unified_holding_period(cfg, frequency, method)
    top.pop("rebalance_plan")
    assert unified_holding_period(cfg, frequency, method) is None


def test_legacy_reuse_check_skips_timezone_aware_bars_before_normalizing():
    # Midnight did not exist locally on this day.
    index = pd.DatetimeIndex(["2019-09-08 03:00"], tz="America/Santiago")
    assert _check_first_bar_prewindow_signal(
        [], price_wide=pd.DataFrame({"A": [1.0]}, index=index), dynamic_pools={},
        top_k_cfg={}, slot=None, price_conn=None, price_db_path=None, frequency="1d",
    ) is None


def test_unified_label_window_keeps_its_missing_tail_after_future_price_changes():
    dates = pd.bdate_range("2026-01-05", periods=8)
    prices = pd.DataFrame({"A": [10., 12., 9., 13., 15., 14., 16., 17.]}, index=dates)
    panel = prices.rename_axis(index="date", columns="stock_code").stack().to_frame("f")
    synth = object.__new__(FactorSynthesizer)
    synth.config, synth.logger = _unified_config(), logging.getLogger(__name__)
    synth._active_rebalance_plan = build_rebalance_plan(dates, anchor=dates[0], holding_period=2)
    synth._get_open_price_data = lambda _, start, end, **kw: prices.loc[start:end]
    training_window = panel.loc[:dates[5]]
    baseline = synth.calculate_forward_returns(training_window)
    prices.loc[dates[6]:] *= 100
    perturbed = synth.calculate_forward_returns(training_window)
    pd.testing.assert_series_equal(perturbed, baseline, check_exact=True)
    assert perturbed.attrs == baseline.attrs
    assert baseline.index.get_level_values("date").tolist() == list(dates[[0, 2]])
    assert baseline.reindex(training_window.index).loc[dates[4]].isna().all()


@pytest.mark.slow
@pytest.mark.parametrize(
    "step,window_start,missing_session,reuse,planned,out_of_window",
    [
        (1, 0, False, True, [0, 1, 2, 3, 4, 5], False),
        (5, 0, False, True, [0, 5], False),
        (2, 1, False, True, [2, 4], True),
        (2, 1, False, False, [2, 4], False),
        (2, 0, True, True, [0, 3, 5], False),
        (8, 1, False, True, [], False),
    ],
)
def test_unified_plan_across_labels_gate_and_simulators(
    tmp_path, monkeypatch, step, window_start, missing_session, reuse, planned, out_of_window,
):
    dates = pd.bdate_range("2026-01-05", periods=8)
    session_dates = dates.delete(2) if missing_session else dates
    stocks = ["000001.XSHE", "000002.XSHE"]
    prices = pd.DataFrame({stocks[0]: range(100, 100 + len(session_dates)), stocks[1]: 100.},
                          index=session_dates, dtype=float)
    signs = [1 if i % 2 == 0 else -1 for i in range(len(session_dates))]
    scores = pd.DataFrame({stocks[0]: signs, stocks[1]: [-x for x in signs]}, index=session_dates, dtype=float)
    scores.index.name = "date"
    scores.columns.name = "stock_code"
    panel = scores.stack().to_frame("f")
    start, end = dates[[window_start, 5]]
    expected = list(dates[planned])
    synth = object.__new__(FactorSynthesizer)
    synth.config = cfg = _unified_config(step, reuse=reuse)
    if not reuse:
        cfg["label_definition"]["mode"] = "next_rebalance_close"
    cfg.update({
        "analysis_period": {"start_date": str(start.date()), "end_date": str(end.date())},
        "output_settings": {"weights_output_dir": str(tmp_path), "portfolio_audit_enabled": False},
    })
    benchmark = cfg["performance_evaluation"]["benchmark_suite"] = {
        "enabled": out_of_window or not planned, "random_seeds": 0,
        "fixed_cache_dir": str(tmp_path / "benchmarks"),
    }
    synth.config_path, synth.logger, synth.run_id = str(tmp_path / "cfg.json"), logging.getLogger(__name__), "unified"
    synth.frequency = "1d"
    synth.return_series_output_dir = synth.price_duckdb_path = None
    synth._use_slot_feeds = lambda: False
    synth._get_slot = lambda: None
    synth._compute_dynamic_pools_for_topk = lambda a, b: {
        str(day.date()): stocks for day in dates if pd.Timestamp(a) <= day <= pd.Timestamp(b)
    }
    synth._get_complete_price_data_for_vectorbt = lambda _, a, b: (prices.loc[a:b], None)
    synth._get_open_price_data = lambda _, a, b, **kw: prices.loc[a:b]
    synth.load_factor_data = lambda *args, **kw: panel.iloc[:0]

    synth.factor_duckdb_path = str(tmp_path / "factors.duckdb")
    with duckdb.connect(synth.factor_duckdb_path) as factor_conn:
        features = panel.rename(columns={"f": "factor_value"}).reset_index().assign(factor_name="f")
        # Row T of the composite is the feature from the preceding session.
        previous = pd.Series([pd.Timestamp("2026-01-02"), *session_dates[:-1]], index=session_dates)
        features["date"] = features["date"].map(previous)
        factor_conn.register("features", features)
        factor_conn.execute("CREATE TABLE factor_values AS SELECT * FROM features")

    gate_calls, backtests = [], []
    original_gate = backtest_bridge._check_first_bar_prewindow_signal

    def record_gate(*args, **kwargs):
        result = original_gate(*args, **kwargs)
        gate_calls.append((kwargs["rebalance_dates"], result))
        return result

    class RecordingRunner(VectorBTBacktestRunner):
        def _trading_calendar(self):
            return calendar

        def _filter_tradeable_stocks(self, date_str, stock_list, **kwargs):
            return stock_list  # These synthetic instruments have no trading restrictions.

        def run_backtest(self, *args, **kwargs):
            result = super().run_backtest(*args, **kwargs)
            assert "error" not in result, result
            backtests.append((kwargs["rebalance_dates"], self.cost_rate, self.score_source,
                              self._last_target_weights.copy(), result["portfolio"], result["actual_fill_dates"],
                              kwargs["factor_df"].copy()))
            return result

    monkeypatch.setattr(backtest_bridge, "_check_first_bar_prewindow_signal", record_gate)
    monkeypatch.setattr(benchmark_suite, "VectorBTBacktestRunner", RecordingRunner)
    with duckdb.connect(":memory:", config={"threads": 1}) as conn:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2026-01-02", "2026-01-20")
        if missing_session:
            conn.execute("UPDATE trading_calendar SET is_open = false WHERE date = ?", [dates[2].date()])
        calendar = load_trading_calendar(conn)
        synth._get_price_conn = lambda: conn

        def run(end_date):
            cfg["analysis_period"]["end_date"] = str(end_date.date())
            synth._prepare_unified_rebalance_plan(dates[0], end_date, step, None)
            plan = synth._active_rebalance_plan
            (tmp_path / "lasso_model_bundle_m.json").write_text(json.dumps({
                "rebalance_plan": plan.identity(),
                "index": {"models": [{
                    "train_end": "2025-12-30", "feature_names": ["f"], "weights": {"f": 1.0},
                    "standardize": False, "postprocess_cs_standardize": False,
                }]},
            }), encoding="utf-8")
            observed_panel = panel.loc[:end_date]
            label_plan = synth._label_rebalance_dates(observed_panel)
            labels = synth.calculate_forward_returns(observed_panel)
            synth._p2_benchmark_done = False
            synth._vectorbt_result_summaries = []
            synth._execution_metrics = {"benchmark_reports": []}
            pricing = prices.loc[start:end_date].rename_axis(index="date", columns="asset").stack()
            run_vectorbt_backtest(synth, scores.loc[start:end_date], "m", pricing, runner_cls=RecordingRunner)
            summary, = synth._vectorbt_result_summaries
            assert "error" not in summary, summary
            return label_plan, labels, summary

        label_plan, labels, summary = run(end)
        assert [date for date in label_plan if date >= start] == expected
        expected_pairs = [(str(a.date()), str(b.date())) for a, b in zip(label_plan, label_plan[1:])]
        assert labels.attrs.get("label_exit_dates", {}) == dict(expected_pairs)
        assert len(labels) == len(expected_pairs) * len(stocks)
        assert labels.reindex(panel.index).loc[label_plan[-1]].isna().all()
        if not missing_session and step == 1:
            assert set(map(str, dates[:5].date)) <= set(summary["actual_fill_dates"])
        # The simulated first bar can read the previous session's bundle score only if planned.
        assert gate_calls == ([(expected, "first_bar_prewindow_signal_mismatch" if start in expected else None)] if reuse else [])
        assert len(backtests) == (4 if benchmark["enabled"] else 1)
        assert all(row[0] is backtests[0][0] and row[0] == expected for row in backtests)
        assert backtests[0][2] == ("input_factor" if reuse and start not in expected else "bundle")
        assert summary["rebalance_plan"]["planned_rebalance_dates"] == [str(day.date()) for day in expected]
        assert summary["actual_fill_dates"] == backtests[0][5]
        portfolio = backtests[0][4]
        positions = portfolio.assets()
        orders = portfolio.orders.records_readable
        signed_fills = orders.assign(
            shares=orders["Size"].where(orders["Side"] == "Buy", -orders["Size"]),
        ).pivot_table(index="Timestamp", columns="Column", values="shares", aggfunc="sum")
        shares = signed_fills.reindex(index=positions.index, columns=positions.columns).fillna(0.0)
        pd.testing.assert_frame_equal(positions, shares.cumsum(), check_names=False, atol=1e-9)
        if benchmark["enabled"]:
            assert backtests[1][1] == backtests[3][1] == 0
            report, = synth._execution_metrics["benchmark_reports"]
            assert report["assumptions"]["rebalance_plan"] == summary["rebalance_plan"]
            assert report["benchmarks"]["candidate"]["gross"]["actual_fill_dates"] == backtests[1][5]

        if out_of_window:
            first_target, first_portfolio = backtests[0][3:5]
            first_scores = backtests[0][6]
            safe_index = _strict_label_exit_index(labels.index, {"_label_exit_dates": dict(expected_pairs)}, dates[4])
            assert safe_index.get_level_values("date").unique().tolist() == [dates[0]]
            prices.loc[dates[4]] *= 3  # exactly at the split is excluded from training
            perturbed_split = synth.calculate_forward_returns(panel.loc[:end])
            pd.testing.assert_series_equal(labels.loc[safe_index], perturbed_split.loc[safe_index], check_exact=True)
            assert not labels.loc[dates[2]].equals(perturbed_split.loc[dates[2]])
            prices.loc[dates[4]] /= 3
            prices.loc[dates[6]:] *= 100
            scores.loc[dates[6]:] *= -10
            benchmark["enabled"] = False
            extended_plan, extended_labels, extended_summary = run(dates[-1])
            assert extended_plan[:len(label_plan)] == label_plan
            assert extended_summary["rebalance_plan"]["input_digest"] != summary["rebalance_plan"]["input_digest"]
            pd.testing.assert_series_equal(labels, extended_labels.loc[labels.index], check_exact=True)
            pd.testing.assert_frame_equal(first_scores, backtests[4][6].loc[first_scores.index], check_exact=True)
            pd.testing.assert_frame_equal(first_target, backtests[4][3].loc[:end], check_exact=True)
            pd.testing.assert_frame_equal(first_portfolio.assets(), backtests[4][4].assets().loc[:end], check_exact=True)


def test_plan_identity_isolates_score_and_fixed_benchmark_caches(tmp_path):
    dates = pd.bdate_range("2026-01-05", periods=6)
    price = pd.DataFrame({"A": 10.0}, index=dates[:5])
    plans = [build_rebalance_plan(days, anchor=dates[0], holding_period=2)
             for days in (dates[:5], dates)]
    pd.testing.assert_index_equal(plans[0].dates, plans[1].dates)
    top = _unified_config()["performance_evaluation"]["top_k_strategy"]
    factor_cache, score_cache = {}, {}
    loaders = []
    cache_paths = []
    for plan in (None, *plans, plans[0]):
        config = {"top_k_strategy": {key: value for key, value in top.items() if key != "rebalance_plan"}}
        if plan is not None:
            config = {"top_k_strategy": top, "rebalance_plan": plan.identity()}
        runner = VectorBTBacktestRunner(config, factor_load_cache=factor_cache, synthesis_score_cache=score_cache)
        loaders.append((runner._factor_load_cache, runner._synthesis_score_cache))
        runner.close()
        cache_paths.append(benchmark_suite.fixed_benchmark_cache_path(
            cache_dir=tmp_path, base_config=config, price_df=price, open_df=None, factor_ratio_df=None,
            dynamic_pools={}, factor1_panel=None, rank_average_score=None, quality_score=None,
            candidate_is_rank_average=False, random_seeds=0, rebalance_dates=list(plans[0].dates),
        ))
    assert loaders[0][0] is factor_cache and loaders[0][1] is score_cache
    for column in zip(*loaders):
        assert len({id(cache) for cache in column[:3]}) == 3
        assert column[1] is column[3]
    assert len(set(cache_paths)) == 3
    assert cache_paths[1] == cache_paths[3]


@pytest.fixture
def weekly_case():
    d = pd.bdate_range("2026-01-05", periods=10)
    slot = SimpleNamespace(calendar=TradingCalendar(d, d[0], d[-1]))
    spec = resolve_schedule(load_pool_policy(), legacy="weekly")
    s = object.__new__(FactorSynthesizer)
    s.config, s.logger = _unified_config(1), logging.getLogger()
    s.config["stock_pool"]["rebalance_schedule"] = "weekly"
    s.config["synthesis_methods"]["m"]["method"] = "size_conditional_elasticnet"
    s.config["analysis_period"] = dict(start_date="2026-01-06", end_date="2026-01-16")
    s.price_duckdb_path = s.factor_duckdb_path = s.return_series_output_dir = None
    s._get_price_conn, s._use_slot_feeds = lambda: None, lambda: False
    s.config_path = s.run_id = "mem"
    s._compute_execution_bars_fingerprint = lambda **k: ""
    s._compute_dynamic_pools_for_topk = lambda a, b: {
        str(x.date()): ["A"] for x in generate_rebalance_dates(slot.calendar, a, b, spec)
    }
    return s, d, slot


@pytest.mark.parametrize("start,first_plan", [(1, 2), (3, 7)])
def test_weekly_pool(weekly_case, start, first_plan):
    s, d, slot = weekly_case
    s.config["analysis_period"]["start_date"] = str(d[start].date())
    p = pd.DataFrame({"A": 10.}, index=d[start:])
    s._get_complete_price_data_for_vectorbt, s._get_open_price_data = lambda *a: (p, None), lambda *a: p
    s._prepare_unified_rebalance_plan(d[0], d[-1], 1, slot)
    seen, s._vectorbt_result_summaries = {}, []

    class Capture(VectorBTBacktestRunner):
        def run_backtest(self, **kw):
            seen.update(kw)
            return {"error": "stop"}

    run_vectorbt_backtest(s, p, "m", p.rename_axis(index="date", columns="asset").stack(), runner_cls=Capture)
    assert seen["rebalance_dates"][0] == d[first_plan]
    assert seen["dynamic_pools"].get("2026-01-07") == ["A"]


@pytest.mark.parametrize("end,closed,expected", [(6, False, [2]), (9, False, [2, 7]), (6, True, [2, 6])])
def test_weekly_prefix(weekly_case, end, closed, expected):
    s, d, slot = weekly_case
    if closed:
        slot.calendar = TradingCalendar(d[:7], d[0], "2026-01-18")
    s.config["analysis_period"]["end_date"] = str(d[end].date())
    resolve_pools = s._compute_dynamic_pools_for_topk

    def bounded_pool_query(start, stop):
        assert pd.Timestamp(stop) <= d[end]
        return resolve_pools(start, stop)

    s._compute_dynamic_pools_for_topk = bounded_pool_query
    s._prepare_unified_rebalance_plan(d[0], d[end], 1, slot)
    assert list(s._active_rebalance_plan.dates) == list(d[expected])


@pytest.mark.parametrize("unit,session,end", [("week", -2, 6), ("week", -2, 9), ("month", 20, 6)])
def test_unified_rejects_query_window_schedules(weekly_case, unit, session, end):
    s, d, slot = weekly_case
    slot.calendar = TradingCalendar(d, d[0], "2026-01-18")
    schedule = dict(unit=unit, session=session, boundary="query_window", include_previous=False)
    s.config["stock_pool"]["schedule"] = schedule
    spec = resolve_schedule(load_pool_policy(), schedule)

    def pools(a, b):
        assert pd.Timestamp(b) <= d[end]
        return {str(x.date()): ["A"] for x in generate_rebalance_dates(slot.calendar, a, b, spec)}

    s._compute_dynamic_pools_for_topk = pools
    message = rf"unit={unit} session={session}.*prefix consistency.*Remove rebalance_plan.*complete_period"
    with pytest.raises(UnifiedRebalancePlanError, match=message):
        s._prepare_unified_rebalance_plan(d[0], d[end], 1, slot)


def test_unified_allows_complete_period_from_end(weekly_case):
    s, d, slot = weekly_case
    slot.calendar = TradingCalendar(d, d[0], "2026-01-18")
    schedule = dict(unit="week", session=-2, include_previous=False)
    s.config["stock_pool"]["schedule"] = schedule
    spec = resolve_schedule(load_pool_policy(), schedule)
    s._compute_dynamic_pools_for_topk = lambda a, b: {
        str(x.date()): ["A"] for x in generate_rebalance_dates(slot.calendar, a, b, spec)
    }
    s._prepare_unified_rebalance_plan(d[0], d[6], 1, slot)
    assert list(s._active_rebalance_plan.dates) == [d[3]]


def test_fixed_slot_cost(monkeypatch):
    d = pd.bdate_range("2026-01-05", periods=5)
    p = pd.DataFrame({"A": 10.0}, index=d)
    s = object.__new__(FactorSynthesizer)
    s.config = _unified_config(1)
    s.config["analysis_period"] = dict(start_date="2026-01-05", end_date="2026-01-09")
    s._get_price_conn, s._use_slot_feeds = lambda: None, lambda: True
    s.load_factor_data, s._wide_factor_panel = lambda *a, **k: p, lambda *a: p
    paths = []

    def record(**kw):
        paths.append(kw["fixed_cache_path"])
        return {"assumptions": {}}

    monkeypatch.setattr(backtest_bridge, "run_benchmark_suite", record)
    base = dict(top_k_strategy=s.config["performance_evaluation"]["top_k_strategy"],
                rebalance_plan=build_rebalance_plan(d, anchor=d[0], holding_period=1).identity())
    for bps in (1, 30):
        ep = SimpleNamespace(commission_bps=bps, sell_tax_bps=0, slippage_bps=0)
        slot = SimpleNamespace(slot_id="jq_ashare_local", slot_config_hash=f"{bps:064x}",
                               microstructure=SimpleNamespace(has_explicit_fees=True, execution_profile=ep))
        s._get_slot = lambda: slot
        report = backtest_bridge.run_p2_benchmark_suite(
            s, base_config=base, price_wide=p, open_wide=p, factor_ratio_df=None,
            dynamic_pools={"2026-01-07": ["A"]}, candidate_result={}, candidate_gross_result={},
            factor1_name="f", rank_average_factors=[], quality_filter_factors=[], random_seeds=0,
            rebalance_dates=list(d),
        )
        assert report["assumptions"]["cost_and_slippage"] == {
            "cost_rate": bps / 10_000, "sell_cost_rate": bps / 10_000, "slippage": 0.0,
        }
    assert paths[0] != paths[1]


@pytest.mark.parametrize("meta_source", ["return_series_metadata", "config_only"])
def test_size_conditional_bundle_and_record_bind_rebalance_plan(tmp_path, monkeypatch, meta_source):
    """(I1/I5): unified plan identity binds SC model JSON and bundle_path=None records."""
    import hashlib
    from pathlib import Path
    import vectorbt
    from factor_synthesis.orchestration.bundle_emitter import write_size_conditional_model_bundle
    from factor_synthesis.orchestration.rolling_runner import _collect_supervised_artifacts
    from factor_synthesis.vectorbt_adapter.equity_runner import write_execution_record_artifact
    from factor_synthesis.vectorbt_adapter.equity_runner.artifacts import _compute_record_key
    from utils.contracts.execution_record import read_execution_record

    monkeypatch.setattr(vectorbt, "__version__", "ref-95681fba-fixture")

    def _legacy_json_sha(payload):
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
        ).hexdigest()

    dates = pd.bdate_range("2026-01-05", periods=6)
    plans = [build_rebalance_plan(dates, anchor=dates[0], holding_period=step) for step in (1, 2)]
    model_infos = [{
        "train_start": "2025-12-01",
        "train_end": "2025-12-30",
        "validation_start": "2026-01-05",
        "validation_end": "2026-01-12",
        "selected_policy": {"mode": "global"},
        "coefficients": {
            "global_coefficients": {"f1": 0.4},
            "bucket_deviations": {"f1": {"b0": 0.0}},
            "effective_bucket_coefficients": {"f1": {"b0": 0.4}},
        },
        "intercept": 0.01,
        "protocol": {"bucket_edges": [0.0, 1.0]},
    }]
    equity = pd.Series([1000.0, 1000.0], index=dates[:2])
    pf = SimpleNamespace(value=lambda: equity)
    orders = pd.DataFrame()
    expected_legacy_bundle_hash = _legacy_json_sha({
        "run_id": "r1", "trial_id": "sc_trial", "top_pct": None, "top_k": 1, "score_source": "input_factor",
    })
    expected_legacy_backend_cfg_sha = _legacy_json_sha({
        "execution_mode": "nominal_weight", "init_cash": 1000.0, "buy_cost_rate": 0.0,
        "sell_cost_rate": 0.0, "slippage": 0.0, "allow_short": False, "top_k": 1,
        "top_pct": None, "frequency": "1d", "entry_price_field": None, "futures_config": {},
    })

    def _emit_and_record(label, plan, bundle_path=None):
        weights_dir = tmp_path / label / "weights"
        synth = SimpleNamespace(
            config={"output_settings": {"weights_output_dir": str(weights_dir)}},
            _active_rebalance_plan=plan,
            _write_size_conditional_model_bundle=write_size_conditional_model_bundle,
        )
        run_plan = SimpleNamespace(
            method="size_conditional_elasticnet",
            synthesis_name="sc",
            factor_group="g",
            synthesis_config={},
        )
        state = SimpleNamespace(model_infos=model_infos)
        artifacts = _collect_supervised_artifacts(synth, run_plan, state)
        assert len(artifacts) == 1 and artifacts[0][0] == "model_bundle"
        bundle_bytes = Path(artifacts[0][1]).read_bytes()
        bundle_json = json.loads(bundle_bytes.decode("utf-8"))

        ret_meta = {"run_id": "r1"}
        runner_cfg = {}
        if plan is not None:
            meta_payload = {**plan.identity(), "planned_rebalance_dates": [str(d.date()) for d in plan.dates]}
            if meta_source == "return_series_metadata":
                ret_meta["rebalance_plan"] = meta_payload
                runner_cfg["rebalance_plan"] = meta_payload
            else:
                runner_cfg["rebalance_plan"] = plan.identity()
        runner = SimpleNamespace(
            frequency="1d", init_cash=1000.0, bundle_path=bundle_path,
            top_pct=None, top_k=1, score_source="input_factor",
            config=runner_cfg, return_series_output_dir=tmp_path / "records",
            return_series_trial_id="sc_trial", return_series_metadata=ret_meta,
        )
        rec_dir, _ = write_execution_record_artifact(runner, pf, orders_frame=orders)
        meta = read_execution_record(rec_dir).metadata
        return bundle_bytes, bundle_json, Path(rec_dir), meta

    b1_bytes, b1_json, d1, m1 = _emit_and_record("p1", plans[0])
    _, b2_json, d2, m2 = _emit_and_record("p2", plans[1])
    _, _, d1_repeat, m1_repeat = _emit_and_record("p1_repeat", plans[0])
    leg_bytes, leg_json, d_leg, m_leg = _emit_and_record("legacy", None)

    assert b1_json["rebalance_plan"] == plans[0].identity()
    assert b2_json["rebalance_plan"] == plans[1].identity()
    assert b1_json["rebalance_plan"]["input_digest"] != b2_json["rebalance_plan"]["input_digest"]
    assert d1 != d2
    assert m1.bundle_hash != m2.bundle_hash
    assert d1_repeat == d1 and m1_repeat.bundle_hash == m1.bundle_hash

    assert "rebalance_plan" not in leg_json
    assert hashlib.sha256(leg_bytes).hexdigest() == (
        "433f27ce4e73bb55066a641090e736df239cc73fa25dd9ba3c4b56cfb559f226"
    )
    assert m_leg.bundle_hash == expected_legacy_bundle_hash
    assert m_leg.backend_config_sha256 == expected_legacy_backend_cfg_sha
    assert m1.backend_config_sha256 == expected_legacy_backend_cfg_sha
    rec_leg = read_execution_record(d_leg)
    assert m_leg.backend_version == f"vectorbt:{vectorbt.__version__}"
    assert d_leg.name == _compute_record_key(
        expected_legacy_bundle_hash, m_leg.signal_file_sha256, m_leg.snapshot_manifest_sha256,
        expected_legacy_backend_cfg_sha, m_leg.backend_id.value, m_leg.backend_version,
        rec_leg.fills, rec_leg.daily_positions, rec_leg.equity, rec_leg.costs,
    )[:16]
    assert d_leg != d1 and d_leg != d2

    # File-backed bundle (Lasso/LightGBM) keeps file-hash semantics and legacy backend_cfg_sha.
    file_bundle = tmp_path / "lasso_bundle.json"
    file_bundle.write_bytes(b1_bytes)
    _, _, d_file, m_file = _emit_and_record("file_backed", plans[0], bundle_path=str(file_bundle))
    assert m_file.bundle_hash == hashlib.sha256(b1_bytes).hexdigest()
    assert m_file.backend_config_sha256 == expected_legacy_backend_cfg_sha
    assert d_file != d_leg


@pytest.mark.parametrize("bad", ["Daily", "bar", "", 0, "unknown"])
def test_strict_daily_rebalance_freq(tmp_path, bad):
    from utils.config.schemas.synthesis import load_synthesis_config_dict

    dates = pd.bdate_range("2026-01-05", periods=5)
    cfg = tmp_path / "runtime.json"
    cfg.write_text(json.dumps({"performance_evaluation": {"top_k_strategy": {"rebalance_freq": bad}}}))
    synth = object.__new__(FactorSynthesizer)
    synth.config = load_synthesis_config_dict(cfg)
    synth.frequency = "1d"
    synth.logger = logging.getLogger(__name__)
    synth._compute_dynamic_pools_for_topk = lambda *_: {}
    panel = pd.DataFrame({"f": 1.}, index=dates.rename("date"))
    with pytest.raises(ValueError, match="rebalance_freq"):
        compute_rebalance_dates(dates, dates[0], dates[-1], bad)
    with pytest.raises(ValueError, match="rebalance_freq"):
        intraday_rebalance_sessions(pd.DatetimeIndex([]), bad, 3)
    runner = VectorBTBacktestRunner(synth.config["performance_evaluation"])
    try:
        with pytest.raises(ValueError, match="rebalance_freq"):
            runner.run_backtest(panel, panel)
    finally:
        runner.close()
    with pytest.raises(ValueError, match="rebalance_freq"):
        synth._label_rebalance_dates(panel)
    with pytest.raises(ValueError, match="rebalance_freq"):
        run_vectorbt_backtest(synth, panel, "f", panel.f)


@pytest.mark.parametrize("freq,positions", [(None, [2]), ("weekly", [2]), ("daily", range(5))])
def test_strict_daily_label_config(freq, positions):
    dates = pd.bdate_range("2026-01-05", periods=5)
    synth = object.__new__(FactorSynthesizer)
    synth.config = {"performance_evaluation": {"top_k_strategy": {"rebalance_freq": freq}}}
    synth._compute_dynamic_pools_for_topk = lambda *_: {}
    assert synth._label_rebalance_dates(pd.DataFrame(index=dates.rename("date"))) == list(dates[positions])


@pytest.mark.parametrize("option,value", [
    ("rebalance_freq", "Daily"), ("score_source", "Input_Factor"),
    ("weighting", {"scheme": "MVO"}), ("alignment_output_format", "CSV"),
])
def test_strict_runtime_options_before_fixed_labels_or_score_reuse(option, value):
    synth = object.__new__(FactorSynthesizer)
    synth.logger = logging.getLogger(__name__)
    top = {"enabled": True, "allow_oos_score_reuse": True}
    output = {}
    synth.config = {"performance_evaluation": {"top_k_strategy": top}, "output_settings": output}
    section = output if option == "alignment_output_format" else top
    section[option] = value
    panel = pd.DataFrame({"f": [1.]}, index=pd.DatetimeIndex(["2026-01-05"], name="date"))
    with pytest.raises(ValueError, match=option.removeprefix("alignment_")):
        synth.calculate_forward_returns(panel)
    with pytest.raises(ValueError, match=option.removeprefix("alignment_")):
        run_vectorbt_backtest(synth, panel, "f", panel.f)


@pytest.mark.parametrize("top", [{}, {"rebalance_freq": None}])
def test_daily_default_uses_weekly_even_with_pool_schedule(top):
    dates = pd.bdate_range("2026-01-05", periods=5, name="date")
    synth = object.__new__(FactorSynthesizer)
    synth.frequency = "1d"
    synth.config = {
        "stock_pool": {"use_dynamic_pools": False, "rebalance_schedule": "daily"},
        "performance_evaluation": {"top_k_strategy": top},
    }
    synth._compute_dynamic_pools_for_topk = lambda *_: {}
    assert synth._label_rebalance_dates(pd.DataFrame(index=dates)) == [dates[2]]


@pytest.mark.parametrize("end", ["2024-01-15", "2024-01-19"])
def test_weekly_rebalance_after_new_year_has_no_monday_cutoff_anchor(end):
    dates = pd.bdate_range("2024-01-02", end)
    expected = [pd.Timestamp("2024-01-04"), pd.Timestamp("2024-01-10")]
    for calendar in (TradingCalendar(dates, "2024-01-01", end), SessionCalendar("XSHG", dates[0], end)):
        for cutoff in dates[:10]:
            actual = compute_rebalance_dates(calendar, dates[0], cutoff, "weekly", nth_trading_day=3)
            assert actual == [day for day in expected if day <= cutoff]


@pytest.mark.parametrize("market", ["XSHG", "NYSE", "explicit"])
def test_monthly_rebalance_after_weekend(market):
    dates = pd.bdate_range("2026-03-02", periods=22)
    if market == "explicit":
        calendar = TradingCalendar(dates, "2026-03-01", dates[-1])
    else:
        calendar = SessionCalendar(market, dates[0], dates[-1])
    assert intraday_rebalance_sessions(calendar, "monthly", 3).tolist() == [dates[2]]
    assert compute_rebalance_dates(calendar, dates[1], dates[-1], "monthly", nth_trading_day=3) == [dates[2]]


def test_date_only_rebalance_uses_declared_market_at_both_edges():
    verified = TradingCalendar.from_pmc("2016-01-04", "2016-01-31")
    assert intraday_rebalance_sessions(verified, "monthly", 3).tolist() == [pd.Timestamp("2016-01-06")]
    # Memorial Day and the closing weekend leave four NYSE sessions.
    dates = pd.bdate_range("2024-05-28", "2024-05-31")
    for market, expected in [("NYSE", [dates[-1]]), ("XSHG", []), ("UTC_24X7", []), ("unknown", [])]:
        calendar = TradingCalendar(dates, dates[0], dates[-1], calendar_id=market)
        assert intraday_rebalance_sessions(calendar, "weekly", 5).tolist() == expected


def test_monthly_weekly_labels_use_rth_grid():
    cal = SessionCalendar("UTC_24X7", "2025-01-01", "2025-03-01",
                          rth_reference_calendar="NYSE")
    bars = pd.DatetimeIndex(cal.bar_grid("1w", view="RTH").timestamp_utc, name="date")
    prices = pd.DataFrame({"A": 100.0}, index=bars[bars.month == 1])
    slot = SimpleNamespace(calendar=cal, bar_feed=SimpleNamespace(view="RTH"))
    synth = SimpleNamespace(
        frequency="1w", _get_label_slot=lambda: slot,
        config={"performance_evaluation": {"top_k_strategy": {
            "rebalance_freq": "monthly", "nth_trading_day": 2}}},
        _compute_dynamic_pools_for_topk=lambda *_: {},
    )
    assert FactorSynthesizer._label_rebalance_dates(synth, prices) == [prices.index[1]]


def test_monthly_rebalance_does_not_assume_chinese_holidays():
    dates = pd.bdate_range("2024-10-08", "2024-10-31")
    synthetic = TradingCalendar(dates, dates[0], dates[-1], calendar_id="XSHG")
    synthetic._is_synthetic_fixture = True
    for calendar in (dates, TradingCalendar(dates, dates[0], dates[-1]), synthetic):
        assert compute_rebalance_dates(calendar, dates[0], dates[-1], "monthly", nth_trading_day=3) == []


@pytest.mark.parametrize("freq", ["weekly", "monthly"])
def test_rebalance_distinguishes_missing_sessions_from_closures(freq):
    start, end = pd.Timestamp("2026-01-07"), pd.Timestamp("2026-01-09")
    dates = pd.bdate_range(start, end)
    for calendar in (dates, TradingCalendar(dates, start, end), SessionCalendar("UTC_24X7", start, end)):
        assert compute_rebalance_dates(calendar, start, end, freq, nth_trading_day=3) == []
    closed = SessionCalendar("holiday", start, end, custom_sessions={
        "timezone": "UTC", "dates": dates.strftime("%Y-%m-%d").tolist(),
        "segments": [{"open": "09:00", "close": "16:00"}],
    })
    assert intraday_rebalance_sessions(closed, freq, 3).tolist() == [end]
    assert intraday_rebalance_sessions(closed, freq, 4).tolist() == ([end] if freq == "weekly" else [])
    assert compute_rebalance_dates(pd.DatetimeIndex([]), start, end, freq) == []


@pytest.mark.parametrize("freq", ["weekly", "monthly"])
def test_daily_schedule_has_no_phantom_anchor_at_cutoff(freq):
    dates = pd.bdate_range("2026-03-02", periods=5, name="date")
    synth = object.__new__(FactorSynthesizer)
    synth.frequency = "1d"
    synth.config = {
        "stock_pool": {"use_dynamic_pools": False, "rebalance_schedule": "daily"},
        "performance_evaluation": {"top_k_strategy": {"rebalance_freq": freq}},
    }
    synth._compute_dynamic_pools_for_topk = lambda *_: {}
    with duckdb.connect(":memory:") as conn:
        seed_calendar(conn, "2026-03-01", "2026-03-31")
        synth._get_slot = synth._get_label_slot = lambda: None
        synth._get_price_conn = synth._get_label_price_conn = lambda: conn
        full = synth._label_rebalance_dates(pd.DataFrame(index=dates))
        prefix = synth._label_rebalance_dates(pd.DataFrame(index=dates[:2]))
    assert full == [dates[2]]
    assert prefix == [date for date in full if date <= dates[1]]


@pytest.mark.parametrize("saturday_open", [True, False])
def test_date_only_slice_keeps_custom_open_day_at_week_end(saturday_open):
    start, cutoff, end = map(pd.Timestamp, ("2024-05-27", "2024-05-31", "2024-06-02"))
    dates = ["2024-05-28", "2024-05-29", "2024-05-30", "2024-05-31"]
    if saturday_open:
        dates.append("2024-06-01")
    calendar = SessionCalendar("NYSE", start, end, custom_sessions={
        "timezone": "UTC",
        "dates": dates,
        "segments": [{"open": "09:00", "close": "16:00"}],
    })
    full = TradingCalendar.from_calendar(calendar)
    assert compute_rebalance_dates(full, start, end, "weekly", nth_trading_day=5) == [pd.Timestamp(dates[-1])]
    for parent in (calendar, full):
        prefix = TradingCalendar.from_calendar(parent, start=start, end=cutoff)
        expected = [] if saturday_open else [cutoff]
        assert compute_rebalance_dates(prefix, start, cutoff, "weekly", nth_trading_day=5) == expected


def test_date_only_pmc_preserves_open_new_year(tmp_path):
    path = tmp_path / "overrides.json"
    path.write_text(json.dumps({"schema_version": 1, "calendars": {"XSHG": {"add_sessions": [{
        "session_date": "2024-01-01", "source": "synthetic opening",
        "segments": [["2024-01-01T01:30Z", "2024-01-01T02:30Z"]],
    }]}}}))
    start, end = "2024-01-02", "2024-01-05"
    clock = SessionCalendar("XSHG", start, end, overrides_path=path)
    snapshot = TradingCalendar.from_pmc(start, end, overrides_path=path)
    verified = TradingCalendar(clock.sessions(), start, end, calendar_id="XSHG")
    verified.verify_pmc_consistency(overrides_path=path)
    for calendar in (clock, snapshot, verified, TradingCalendar.from_calendar(verified, end="2024-01-04")):
        assert intraday_rebalance_sessions(calendar, "weekly", 3).empty


def test_monthly_rebalance_preserves_anchor_after_8day_xshg_holiday():
    start, end = pd.Timestamp("2025-10-09"), pd.Timestamp("2025-11-28")
    for left in (start, pd.Timestamp("2025-09-01")):
        cal = SessionCalendar("XSHG", left, end)
        for source in (cal, TradingCalendar.from_calendar(cal, start=start, end=end)):
            assert compute_rebalance_dates(source, start, end, "monthly") == [
                start, pd.Timestamp("2025-11-03"),
            ]
