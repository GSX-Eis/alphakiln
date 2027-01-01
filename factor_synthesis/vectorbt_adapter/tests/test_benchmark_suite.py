import numpy as np
import pandas as pd
import pytest

from factor_synthesis.vectorbt_adapter import benchmark_suite


class _Portfolio:
    def __init__(self, values):
        self._values = pd.Series(
            values, index=pd.date_range("2023-01-01", periods=len(values))
        )

    def returns(self):
        return self._values


@pytest.mark.parametrize(("candidate", "expected"), [
    ({"sharpe_ratio": None, "metric_status": {"sharpe_ratio": {"status": "undefined"}}}, None),
    ({"sharpe_ratio": 0.0}, None),
    ({"sharpe_ratio": 0.0, "metric_status": {"sharpe_ratio": {"status": "valid"}}}, 1.0),
    ({"sharpe_ratio": -0.5}, 0.5),
])
@pytest.mark.parametrize("include_invalid", [False, True])
def test_candidate_percentile_uses_only_comparable_sharpes(monkeypatch, candidate, expected, include_invalid):
    refs = [{"sharpe_ratio": -0.75}, {"sharpe_ratio": -0.25}]
    if include_invalid:
        refs += [
            {"sharpe_ratio": 0.0}, {"sharpe_ratio": None}, {"sharpe_ratio": float("inf")},
            {"sharpe_ratio": 1.0, "error": "calmar_ratio: ArithmeticError"},
        ]
    results = iter([refs[0], refs[0], *refs])  # Pool net/gross, then random draws.
    portfolio = _Portfolio([0.0, 0.01])
    monkeypatch.setattr(benchmark_suite, "_run_one", lambda *a, **k: (next(results), portfolio.returns()))
    panel = pd.DataFrame(1.0, index=portfolio.returns().index, columns=["A"])
    report = benchmark_suite.run_benchmark_suite(
        frequency="1d",
        base_config={"top_k_strategy": {"top_k": 1}}, price_df=panel,
        open_df=panel, factor_ratio_df=None, dynamic_pools={},
        candidate_result={**candidate, "portfolio": portfolio}, random_seeds=len(refs),
    )["benchmarks"]
    distribution = report["random_top_k"]["distribution"]
    legacy_rank = sum(ref["sharpe_ratio"] <= -0.5 for ref in refs[:2]) / 2
    assert distribution["seed_count"] == 2
    assert distribution.get("candidate_sharpe_percentile") == (legacy_rank if expected == 0.5 else expected)


def test_exact_rank_average_reuses_candidate_result(monkeypatch):
    calls = []

    def fake_run_one(*args, **kwargs):
        calls.append((args, kwargs))
        returns = pd.Series([0.0, 0.01], index=pd.date_range("2023-01-01", periods=2))
        return {
            "annual_return": 0.1,
            "sharpe_ratio": 1.0,
            "portfolio": _Portfolio([0.0, 0.01]),
        }, returns

    monkeypatch.setattr(benchmark_suite, "_run_one", fake_run_one)
    candidate = {
        "annual_return": 0.2,
        "sharpe_ratio": 1.5,
        "portfolio": _Portfolio([0.0, 0.02]),
    }
    gross = {
        "annual_return": 0.3,
        "sharpe_ratio": 1.7,
        "portfolio": _Portfolio([0.0, 0.03]),
    }
    panel = pd.DataFrame(
        1.0, index=pd.date_range("2023-01-01", periods=2), columns=["A"]
    )

    report = benchmark_suite.run_benchmark_suite(
        frequency="1d",
        base_config={"top_k_strategy": {"top_pct": 0.1}},
        price_df=panel,
        open_df=panel,
        factor_ratio_df=None,
        dynamic_pools={},
        rank_average_score=panel,
        candidate_result=candidate,
        candidate_gross_result=gross,
        candidate_is_rank_average=True,
        random_seeds=0,
    )

    assert (
        report["benchmarks"]["rank_average"]["net"]
        == report["benchmarks"]["candidate"]["net"]
    )
    assert (
        report["benchmarks"]["rank_average"]["gross"]
        == report["benchmarks"]["candidate"]["gross"]
    )
    assert len(calls) == 2  # pool EW net + gross; rank-average is not rerun


def test_equal_rank_average_config_detection():
    factors = ["A", "B", "C"]
    method = {
        "method": "weighted_sum",
        "weights": {name: 1 / 3 for name in factors},
        "preprocess": {name: "rank" for name in factors},
    }

    assert benchmark_suite.is_equal_rank_average_config(method, factors, factors)
    method["weights"]["A"] = 0.5
    assert not benchmark_suite.is_equal_rank_average_config(method, factors, factors)


def test_fixed_benchmark_cache_reuses_references_but_not_candidate(
    tmp_path, monkeypatch
):
    calls = []

    def fake_run_one(*args, **kwargs):
        calls.append((args, kwargs))
        returns = pd.Series([0.0, 0.01], index=pd.date_range("2023-01-01", periods=2))
        return {
            "annual_return": 0.1,
            "sharpe_ratio": 1.0,
            "portfolio": _Portfolio([0.0, 0.01]),
        }, returns

    monkeypatch.setattr(benchmark_suite, "_run_one", fake_run_one)
    panel = pd.DataFrame(
        1.0, index=pd.date_range("2023-01-01", periods=2), columns=["A"]
    )
    cache_path = tmp_path / "fixed.pkl"
    first_candidate = {
        "annual_return": 0.2,
        "sharpe_ratio": 1.5,
        "portfolio": _Portfolio([0.0, 0.02]),
    }
    first = benchmark_suite.run_benchmark_suite(
        frequency="1d",
        base_config={"top_k_strategy": {"top_k": 10}},
        price_df=panel,
        open_df=panel,
        factor_ratio_df=None,
        dynamic_pools={},
        candidate_result=first_candidate,
        random_seeds=3,
        fixed_cache_path=cache_path,
    )
    assert first["fixed_benchmark_cache"]["hit"] is False
    assert len(calls) == 5  # pool EW net/gross + three random references

    calls.clear()
    second_candidate = {
        "annual_return": 0.3,
        "sharpe_ratio": 2.0,
        "portfolio": _Portfolio([0.0, 0.03]),
    }
    second = benchmark_suite.run_benchmark_suite(
        frequency="1d",
        base_config={"top_k_strategy": {"top_k": 10}},
        price_df=panel,
        open_df=panel,
        factor_ratio_df=None,
        dynamic_pools={},
        candidate_result=second_candidate,
        random_seeds=3,
        fixed_cache_path=cache_path,
    )
    assert second["fixed_benchmark_cache"]["hit"] is True
    assert calls == []
    assert second["benchmarks"]["candidate"]["net"]["sharpe_ratio"] == 2.0
    assert "active" in second["benchmarks"]["candidate"]


def test_fixed_benchmark_cache_key_ignores_pool_member_order(tmp_path):
    panel = pd.DataFrame(
        1.0, index=pd.date_range("2023-01-01", periods=2), columns=["A", "B"]
    )
    common = dict(
        cache_dir=tmp_path,
        base_config={"top_k_strategy": {"top_k": 10}},
        price_df=panel,
        open_df=panel,
        factor_ratio_df=None,
        factor1_panel=None,
        rank_average_score=None,
        quality_score=None,
        candidate_is_rank_average=False,
        random_seeds=100,
        rebalance_dates=pd.DatetimeIndex(["2023-01-04"]),
    )
    first = benchmark_suite.fixed_benchmark_cache_path(
        dynamic_pools={"2023-01-04": ["B", "A"]}, **common
    )
    second = benchmark_suite.fixed_benchmark_cache_path(
        dynamic_pools={"2023-01-04": ["A", "B"]}, **common
    )
    assert first == second


def _make_six_rising_panel(n_days: int = 24) -> tuple[pd.DatetimeIndex, pd.DataFrame]:
    """24 trading days x 6 rising stocks: A/B +10%, C/D +15%, E/F +25%."""
    days = pd.bdate_range("2024-01-02", periods=n_days)
    targets = {"A": 1.10, "B": 1.10, "C": 1.15, "D": 1.15, "E": 1.25, "F": 1.25}
    cols = {}
    for sym, end_mult in targets.items():
        # Day 0..1 at 100.0 so entry at day 1 open captures the full move to day n_days-1.
        path = np.ones(n_days, dtype=float) * 100.0
        path[1:] = np.linspace(100.0, 100.0 * end_mult, n_days - 1)
        cols[sym] = path
    return days, pd.DataFrame(cols, index=days)


@pytest.mark.parametrize(
    ("extra_top_k", "top_level_extra", "expected_plugin"),
    [
        ({"allow_short": True, "score_decay": {"enabled": True, "half_life_days": 5.0}}, {}, None),
        (
            {
                "allow_short": True,
                "strict_max_actual_holdings": True,
                "selection_quality": {"enabled": True, "min_score": 0.1},
                "strategy_plugin": {"plugin_id": "rank_top_k_equal_weight_v1"},
                "weighting": {"scheme": "signal", "max_weight": 0.25},
                "banding": {"enabled": True, "buy_rank_pct": 0.2, "sell_rank_pct": 0.4},
                "tranches": {"enabled": True, "n_tranches": 3},
                "partial_rebalance": {"enabled": True, "trade_rate": 0.3, "min_weight": 0.0},
                "liquidity_cap": {"enabled": True, "max_participation": 0.05},
                "risk_overlay": {
                    "drawdown_control": {
                        "enabled": True,
                        "derisk_dd": -0.01,
                        "derisk_exposure": 0.2,
                    }
                },
            },
            {"liquidity_cap": {"enabled": True, "max_participation": 0.05}},
            None,
        ),
        (
            {
                "strategy_plugin": {
                    "rebalance_dates_source": {"path": "schedule.json", "sha256": "abc", "field": "dates"},
                }
            },
            {},
            {"rebalance_dates_source": {"path": "schedule.json", "sha256": "abc", "field": "dates"}},
        ),
        (
            {
                "strategy_plugin": {
                    "plugin_id": "rank_top_k_equal_weight_v1",
                    "rebalance_dates_source": {"path": "schedule.json", "sha256": "abc", "field": "dates"},
                }
            },
            {},
            {"rebalance_dates_source": {"path": "schedule.json", "sha256": "abc", "field": "dates"}},
        ),
    ],
    ids=[
        "short_only_config",
        "short_plugin_strict_and_overlays",
        "plugin_schedule_only",
        "plugin_schedule_with_plugin_id",
    ],
)
def test_run_one_equal_weight_strips_short_plugin_and_overlays_contract(
    monkeypatch, extra_top_k, top_level_extra, expected_plugin
):
    """NERE-3976 (CB6 / I5): fast (<1s) _run_one contract verifying EW strips short/plugin/overlays without mutating input."""
    captured: list[dict] = []
    days = pd.bdate_range("2024-01-02", periods=4)
    panel = pd.DataFrame(100.0, index=days, columns=["A", "B"])

    class _RecordingRunner:
        def __init__(self, runner_config, **kwargs):
            captured.append(runner_config)

        def run_backtest(self, **kwargs):
            return {"portfolio": _Portfolio([0.0, 0.01])}

        def close(self):
            pass

    monkeypatch.setattr(benchmark_suite, "VectorBTBacktestRunner", _RecordingRunner)
    cfg = {
        "top_k_strategy": {"top_k": 2, "cost_rate": 0.003, **extra_top_k},
        **top_level_extra,
    }
    snapshot = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}

    benchmark_suite._run_one(
        cfg,
        benchmark_suite.equal_score_panel(panel),
        panel,
        panel,
        None,
        {},
        all_equal_weight=True,
    )
    assert len(captured) == 1
    ew_cfg = captured[0]
    ew_top = ew_cfg["top_k_strategy"]
    assert ew_top["all_equal_weight"] is True
    assert ew_top["allow_short"] is False
    assert ew_top["selection_quality"] == {"enabled": False}
    assert "score_decay" not in ew_top
    expected_stripped_top_keys = {
        "strict_max_actual_holdings",
        "banding",
        "tranches",
        "weighting",
        "partial_rebalance",
        "liquidity_cap",
        "risk_overlay",
    }
    assert expected_stripped_top_keys.isdisjoint(ew_top)
    assert "liquidity_cap" not in ew_cfg
    if expected_plugin is None:
        assert "strategy_plugin" not in ew_top
    else:
        assert ew_top["strategy_plugin"] == expected_plugin
    # Caller config must stay untouched.
    assert cfg == snapshot

    # Non-EW mode must retain caller strategy/short/overlay config (except score_decay).
    captured.clear()
    benchmark_suite._run_one(
        cfg,
        benchmark_suite.equal_score_panel(panel),
        panel,
        panel,
        None,
        {},
        all_equal_weight=False,
    )
    non_ew_cfg = captured[0]
    non_ew_top = non_ew_cfg["top_k_strategy"]
    assert non_ew_top["all_equal_weight"] is False
    if "allow_short" in extra_top_k:
        assert non_ew_top["allow_short"] is extra_top_k["allow_short"]
    if "liquidity_cap" in top_level_extra:
        assert non_ew_cfg["liquidity_cap"] == top_level_extra["liquidity_cap"]
    if "strategy_plugin" in extra_top_k:
        assert non_ew_top["strategy_plugin"] == extra_top_k["strategy_plugin"]


def test_portfolio_policy_and_turnover_metrics_all_equal_weight_contract(monkeypatch):
    """NERE-3976 (CB6 / I5/I6): fast (<1s) SharedPortfolioPolicy EW routing and top_k violation exemption contract."""
    from factor_synthesis.vectorbt_adapter.backtest_runner import VectorBTBacktestRunner
    from factor_synthesis.vectorbt_adapter.equity_runner.artifacts import compute_turnover_metrics
    from factor_synthesis.vectorbt_adapter.portfolio_policy import SharedPortfolioPolicy
    from utils.trading_calendar import TradingCalendar

    days, prices = _make_six_rising_panel(6)
    monkeypatch.setattr(
        "utils.trading_calendar.load_trading_calendar",
        lambda *a, **k: TradingCalendar(days, days[0], days[-1]),
    )
    scores = benchmark_suite.equal_score_panel(prices)
    runner = VectorBTBacktestRunner(
        {
            "top_k_strategy": {
                "top_k": 2,
                "allow_short": True,
                "all_equal_weight": True,
                "strict_max_actual_holdings": True,
                "strategy_plugin": {"plugin_id": "rank_top_k_equal_weight_v1"},
                "weighting": {"scheme": "signal", "max_weight": 0.25},
                "score_source": "input_factor",
                "cost_rate": 0.0,
                "slippage": 0.0,
                "enable_tday_filter": False,
            }
        }
    )
    try:
        assert runner.allow_short is False
        assert runner.overlay_active is True
        assert runner._strategy_plugin is not None

        # Even if allow_short is mutated after init, SharedPortfolioPolicy keeps EW pure long-only full-pool.
        runner.allow_short = True
        policy = SharedPortfolioPolicy(runner)
        ctx = policy.prepare(
            factor_df=scores,
            price_df=prices,
            dynamic_pools={},
            rebalance_dates=[days[1]],
            open_df=prices,
        )

        class _StubAccount:
            def held_instruments(self):
                return set()

            def held_notional(self, instrument):
                return 0.0

            def held_budget_value(self, instrument):
                return 0.0

            def target_margin_rate(self, instrument):
                return 1.0

            def nav(self):
                return float(runner.init_cash)

            def prev_weight_map(self):
                return {}

            def execution_price(self, instrument):
                return 100.0

            def mark_price(self, instrument):
                return 100.0

            def filter_tradeable(self, date_str, instruments, *, side, require_non_st):
                return list(instruments)

            def deployed_capital_for_liquidity(self, exposure):
                return float(runner.init_cash) * exposure

            def base_capital(self, exposure):
                return float(runner.init_cash) * exposure

            def branch3_buy_target_value(self, *, executed_sells, remaining_held, effective_top_k, buy_count, exposure):
                return float(runner.init_cash) * exposure / max(1, buy_count)

        decision = policy.evaluate_bar(ctx=ctx, date=days[1], account=_StubAccount())
        assert decision.kind == "branch_topk"
        assert decision.strict_buys_skipped == 0
        assert set(decision.target_values) == set(prices.columns)
        expected_per_stock = runner.init_cash / len(prices.columns)
        for stock, val in decision.target_values.items():
            assert val == pytest.approx(expected_per_stock, rel=1e-12), stock

        class _SixHoldingPortfolio:
            def __init__(self, frame):
                self._assets = frame

            def asset_value(self, group_by=False):
                return self._assets

            def value(self):
                return self._assets.sum(axis=1)

        held_frame = pd.DataFrame(expected_per_stock, index=days[1:], columns=prices.columns)
        stub_pf = _SixHoldingPortfolio(held_frame)
        empty_orders = pd.DataFrame(columns=["Size", "Price", "Column", "Timestamp"])

        ew_metrics = compute_turnover_metrics(runner, stub_pf, None, orders_frame=empty_orders)
        assert ew_metrics["max_holding_count"] == 6
        assert ew_metrics["holding_count_violation_days"] == 0
        assert ew_metrics["holding_count_violation_dates"] == []
        assert ew_metrics["max_excess_holding_notional"] == 0.0

        runner.all_equal_weight = False
        runner.allow_short = False
        non_ew_metrics = compute_turnover_metrics(runner, stub_pf, None, orders_frame=empty_orders)
        assert non_ew_metrics["max_holding_count"] == 6
        assert non_ew_metrics["holding_count_violation_days"] == len(days) - 1
        assert non_ew_metrics["max_excess_holding_notional"] == pytest.approx(
            expected_per_stock * 4.0, rel=1e-12
        )
    finally:
        runner.close()


@pytest.mark.slow
@pytest.mark.parametrize(
    "extra_top_k",
    [
        {"allow_short": True},
        {
            "allow_short": True,
            "strict_max_actual_holdings": True,
            "strategy_plugin": {"plugin_id": "rank_top_k_equal_weight_v1"},
            "weighting": {"scheme": "signal", "max_weight": 0.25},
            "banding": {"enabled": True, "buy_rank_pct": 0.2, "sell_rank_pct": 0.4},
            "tranches": {"enabled": True, "n_tranches": 3},
            "partial_rebalance": {"enabled": True, "trade_rate": 0.3, "min_weight": 0.0},
            "liquidity_cap": {"enabled": True, "max_participation": 0.05},
            "risk_overlay": {
                "drawdown_control": {
                    "enabled": True,
                    "derisk_dd": -0.01,
                    "derisk_exposure": 0.2,
                }
            },
        },
    ],
    ids=["short_only_config", "short_plugin_strict_and_overlays"],
)
def test_all_equal_weight_benchmark_isolates_short_plugin_and_overlays(
    monkeypatch, extra_top_k
):
    """NERE-3883 (I5/I6): _run_one(..., all_equal_weight=True) stays pure long-only full-pool EW."""
    from utils.trading_calendar import TradingCalendar

    days, prices = _make_six_rising_panel(24)
    monkeypatch.setattr(
        "utils.trading_calendar.load_trading_calendar",
        lambda *a, **k: TradingCalendar(days, days[0], days[-1]),
    )
    scores = benchmark_suite.equal_score_panel(prices)
    rebalance_dates = [days[1]]

    pure_long_cfg = {
        "top_k_strategy": {
            "top_k": 2,
            "allow_short": False,
            "cost_rate": 0.003,
            "slippage": 0.0,
            "enable_tday_filter": False,
        }
    }
    candidate_cfg = {
        "top_k_strategy": {
            **pure_long_cfg["top_k_strategy"],
            **extra_top_k,
        }
    }

    ref_res, ref_ret = benchmark_suite._run_one(
        pure_long_cfg,
        scores,
        prices,
        prices,
        None,
        {},
        all_equal_weight=True,
        rebalance_dates=rebalance_dates,
    )
    got_res, got_ret = benchmark_suite._run_one(
        candidate_cfg,
        scores,
        prices,
        prices,
        None,
        {},
        all_equal_weight=True,
        rebalance_dates=rebalance_dates,
    )

    assert "error" not in got_res, got_res
    assert "error" not in ref_res, ref_res
    assets = got_res["portfolio"].asset_value(group_by=False)
    assert (assets.iloc[-1] > 0.0).all()
    assert got_res["max_holding_count"] == 6
    assert got_res["holding_count_violation_days"] == 0
    assert got_res["holding_count_violation_dates"] == []
    assert got_res["max_excess_holding_notional"] == 0.0
    assert "overlay" not in got_res
    assert got_res["execution_diagnostics"]["strict_max_actual_holdings"] is False
    assert got_res["total_return"] == pytest.approx(ref_res["total_return"], abs=1e-12)
    assert got_res["total_return"] > 0.15
    pd.testing.assert_series_equal(got_ret, ref_ret, check_exact=False, atol=1e-12)


@pytest.mark.slow
def test_direct_runner_all_equal_weight_beats_allow_short_and_exempts_violations(
    monkeypatch,
):
    """NERE-3883 (I5/I6): Direct runner with all_equal_weight=True + allow_short=True runs pure long-only EW."""
    from factor_synthesis.vectorbt_adapter.backtest_runner import VectorBTBacktestRunner
    from factor_synthesis.vectorbt_adapter.equity_runner.artifacts import compute_turnover_metrics
    from utils.trading_calendar import TradingCalendar

    days, prices = _make_six_rising_panel(24)
    monkeypatch.setattr(
        "utils.trading_calendar.load_trading_calendar",
        lambda *a, **k: TradingCalendar(days, days[0], days[-1]),
    )
    scores = benchmark_suite.equal_score_panel(prices)
    runner = VectorBTBacktestRunner(
        {
            "top_k_strategy": {
                "top_k": 2,
                "allow_short": True,
                "all_equal_weight": True,
                "score_source": "input_factor",
                "cost_rate": 0.0,
                "slippage": 0.0,
                "enable_tday_filter": False,
            }
        }
    )
    try:
        res = runner.run_backtest(
            factor_df=scores,
            price_df=prices,
            open_df=prices,
            dynamic_pools={},
            rebalance_dates=[days[1]],
        )
    finally:
        runner.close()

    assert "error" not in res, res
    assert runner.allow_short is False
    assert res["execution_diagnostics"]["effective_allow_short"] is False
    assets = res["portfolio"].asset_value(group_by=False)
    assert (assets.iloc[-1] > 0.0).all()
    assert res["max_holding_count"] == 6
    assert res["total_return"] == pytest.approx((0.10 + 0.10 + 0.15 + 0.15 + 0.25 + 0.25) / 6.0, rel=1e-6)
    assert res["holding_count_violation_days"] == 0

    # Non-EW mode on the exact same 6-stock portfolio with top_k=2 must still flag violations.
    runner.all_equal_weight = False
    runner.allow_short = False
    non_ew_metrics = compute_turnover_metrics(runner, res["portfolio"], None)
    assert non_ew_metrics["max_holding_count"] == 6
    assert non_ew_metrics["holding_count_violation_days"] == len(days) - 1
    assert non_ew_metrics["max_excess_holding_notional"] > 0.0


@pytest.mark.slow
@pytest.mark.parametrize(
    "plugin_extra",
    [{}, {"plugin_id": "rank_top_k_equal_weight_v1"}],
    ids=["schedule_only", "schedule_with_selection_plugin"],
)
def test_equal_weight_benchmark_preserves_plugin_schedule(
    tmp_path, monkeypatch, plugin_extra
):
    """NERE-3883 R2 P1.1 (I2): stripping strategy_plugin on EW keeps rebalance_dates_source while dropping plugin_id."""
    import json
    from hashlib import sha256
    from utils.trading_calendar import TradingCalendar

    days, prices = _make_six_rising_panel()
    monkeypatch.setattr(
        "utils.trading_calendar.load_trading_calendar",
        lambda *a, **k: TradingCalendar(days, days[0], days[-1]),
    )
    path = tmp_path / "schedule.json"
    payload = json.dumps({"dates": [days[12].strftime("%Y-%m-%d")]}).encode()
    path.write_bytes(payload)
    source = {"path": str(path), "sha256": sha256(payload).hexdigest(), "field": "dates"}
    cfg = {
        "top_k_strategy": {
            "top_k": 1,
            "enable_tday_filter": False,
            "strategy_plugin": {**plugin_extra, "rebalance_dates_source": source},
        }
    }
    result, _ = benchmark_suite._run_one(
        cfg,
        benchmark_suite.equal_score_panel(prices),
        prices,
        prices,
        None,
        {},
        all_equal_weight=True,
    )
    assert "error" not in result, result
    assert list(pd.to_datetime(result["rebalance_dates"])) == [days[12]]
    assets = result["portfolio"].asset_value(group_by=False)
    assert (assets.iloc[-1] > 0.0).all()
    assert result["max_holding_count"] == 6
    assert result["holding_count_violation_days"] == 0
