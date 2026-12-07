"""Regression tests for synthesis training label and final evaluation alignment."""

from __future__ import annotations

import inspect
import logging
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

import run_factor_synthesis
from backtest_and_analysis.alphalens_runner import AlphalensRunner
from backtest_and_analysis.forward_returns_calculator import ForwardReturnsCalculator
from calendar_test_support import seed_calendar
from factor_synthesis.core.factor_data_loader import process_raw_factor_df
from factor_synthesis.core.factor_ops import calculate_forward_returns
from utils.session_calendar import CalendarCoverageError


def _build_alternating_panel(
    *,
    n_signal_dates: int = 15,
    extra_future_sessions: int = 2,
) -> tuple[pd.DatetimeIndex, list[str], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Construct an alternating-return market and loader-shifted factor panel.

    For trading session index t:
    - 1D close-to-close return close[t+1] / close[t] - 1 = (-1)^t * s_i * delta.
    - Next-day 1D return close[t+2] / close[t+1] - 1 has strictly opposite sign.
    - Raw factor on raw date u is (-1)^(u+1) * s_i so that after loader shift(1),
      trading row t holds (-1)^t * s_i, giving +1.0 IC at lag=0 and -1.0 IC at lag=1.
    """
    stocks = ["S0", "S1", "S2", "S3", "S4"]
    scores = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=float)
    delta = 0.01

    total_sessions = 1 + n_signal_dates + extra_future_sessions
    all_dates = pd.bdate_range("2025-01-02", periods=total_sessions)

    closes = np.zeros((total_sessions, len(stocks)), dtype=float)
    closes[0, :] = 100.0
    for t in range(total_sessions - 1):
        sign = 1.0 if t % 2 == 0 else -1.0
        step_ret = sign * scores * delta
        closes[t + 1, :] = closes[t, :] * (1.0 + step_ret)

    price_rows = []
    for t, day in enumerate(all_dates):
        for i, stock in enumerate(stocks):
            price_rows.append(
                {
                    "date": day,
                    "stock_code": stock,
                    "close": float(closes[t, i]),
                    "factor": 1.0,
                    "paused": False,
                }
            )
    price_df = pd.DataFrame(price_rows)

    raw_rows = []
    for u in range(n_signal_dates):
        sign_next = 1.0 if (u + 1) % 2 == 0 else -1.0
        for i, stock in enumerate(stocks):
            raw_rows.append(
                {
                    "date": all_dates[u],
                    "stock_code": stock,
                    "factor_name": "comp_signal",
                    "factor_value": float(sign_next * scores[i]),
                }
            )
    raw_df = pd.DataFrame(raw_rows)
    close_wide = price_df.pivot(index="date", columns="stock_code", values="close").sort_index()
    return all_dates, stocks, price_df, raw_df, close_wide


def _seed_price_db(db_path: Path, price_df: pd.DataFrame, all_dates: pd.DatetimeIndex) -> None:
    start = all_dates.min().strftime("%Y-%m-%d")
    end = all_dates.max().strftime("%Y-%m-%d")
    with duckdb.connect(str(db_path)) as conn:
        conn.register("_test_prices", price_df)
        conn.execute("CREATE TABLE price_data_daily AS SELECT * FROM _test_prices")
        seed_calendar(conn, start=start, end=end)


def _make_synthesizer(
    price_db_path: Path,
    *,
    use_precomputed_returns: bool = False,
    cache_dir: Path | None = None,
    quantiles: int = 5,
    ic_periods: tuple[int, ...] = (1,),
    execution_lag: int | None = None,
) -> run_factor_synthesis.FactorSynthesizer:
    synth = object.__new__(run_factor_synthesis.FactorSynthesizer)
    synth.logger = logging.getLogger("test_run_factor_synthesis_eval_alignment")
    synth.price_duckdb_path = str(price_db_path)
    synth.price_conn = None
    synth.price_table = "price_data_daily"
    synth.fundamental_table = "factor_data"
    synth.frequency = "1d"
    synth.pit_config = {"enabled": True}
    synth.skip_months = None
    synth.skip_months_evaluation = False
    synth.result_writer = object()

    pe_cfg: dict[str, object] = {
        "quantiles": quantiles,
        "ic_periods": list(ic_periods),
        "allow_high_data_loss": True,
        "top_k_strategy": {"enabled": False},
    }
    if execution_lag is not None:
        pe_cfg["execution_lag"] = execution_lag
    if cache_dir is not None:
        pe_cfg["forward_returns_cache_dir"] = str(cache_dir)

    synth.config = {
        "use_precomputed_returns": use_precomputed_returns,
        "performance_evaluation": pe_cfg,
    }
    return synth


def _load_shifted_composite(
    raw_df: pd.DataFrame,
    price_conn: duckdb.DuckDBPyConnection,
    all_dates: pd.DatetimeIndex,
    n_signal_dates: int,
) -> pd.DataFrame:
    return process_raw_factor_df(
        raw_df,
        ["comp_signal"],
        all_dates[0].strftime("%Y-%m-%d"),
        all_dates[n_signal_dates].strftime("%Y-%m-%d"),
        config={"missing_data_strategy": "drop"},
        price_conn=price_conn,
    )


def _daily_spearman_ic(factor_wide: pd.DataFrame, returns_wide: pd.DataFrame) -> pd.Series:
    return factor_wide.corrwith(returns_wide, axis=1, method="spearman").dropna()


@pytest.mark.parametrize("use_precomputed_returns", [False, True])
def test_alternating_returns_training_and_eval_1d_ic_align(
    tmp_path: Path, use_precomputed_returns: bool
) -> None:
    """Training label IC and final 1D evaluation IC must both be +1.0 under alternating returns."""
    n_signal_dates = 15
    all_dates, stocks, price_df, raw_df, close_wide = _build_alternating_panel(
        n_signal_dates=n_signal_dates,
        extra_future_sessions=2,
    )
    db_path = tmp_path / "prices.duckdb"
    _seed_price_db(db_path, price_df, all_dates)

    cache_dir = tmp_path / "fr_cache"
    synth = _make_synthesizer(
        db_path,
        use_precomputed_returns=use_precomputed_returns,
        cache_dir=cache_dir,
    )
    try:
        conn = synth._get_price_conn()
        shifted_factor = _load_shifted_composite(raw_df, conn, all_dates, n_signal_dates)
        assert len(shifted_factor) == n_signal_dates * len(stocks)

        # Verify strict alternating 1D return signs in the synthetic market.
        ret_t = (close_wide.shift(-1) / close_wide - 1.0).loc[shifted_factor.index.get_level_values("date").unique()]
        ret_t_plus_1 = (close_wide.shift(-2) / close_wide.shift(-1) - 1.0).loc[
            shifted_factor.index.get_level_values("date").unique()
        ]
        cross_corr = ret_t.corrwith(ret_t_plus_1, axis=1, method="spearman").dropna()
        np.testing.assert_allclose(cross_corr, -1.0, rtol=0, atol=1e-12)

        # 1. Training label IC (factor_ops.calculate_forward_returns uses CLOSE_TO_CLOSE).
        train_labels = calculate_forward_returns(
            shifted_factor,
            conn,
            "price_data_daily",
            "factor_data",
            period=1,
            pit_enabled=True,
        )
        factor_wide = shifted_factor["comp_signal"].unstack("stock_code")
        train_ic = _daily_spearman_ic(factor_wide, train_labels.unstack("stock_code"))
        assert len(train_ic) == n_signal_dates
        np.testing.assert_allclose(train_ic, 1.0, rtol=0, atol=1e-12)

        # 2. Final evaluation via _get_pricing_data + _run_alphalens_analysis.
        dates = factor_wide.index
        pricing = synth._get_pricing_data(stocks, dates)
        results = synth._run_alphalens_analysis(factor_wide, pricing, "SYN_COMP", max_loss=0.99)
        assert results is not None and "ic" in results
        eval_ic = results["ic"]["1D"].dropna()
        assert len(eval_ic) == n_signal_dates
        np.testing.assert_allclose(eval_ic, 1.0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(eval_ic.mean(), train_ic.mean(), rtol=0, atol=1e-12)

        if use_precomputed_returns:
            cache_files = list(cache_dir.glob("forward_returns_*.pkl"))
            assert len(cache_files) == 1
            assert cache_files[0].name.endswith("_lag0.pkl")

            # Seed/create a lag=1 cache entry to prove lag0 does not cross-talk with lag1.
            lag1_calc = ForwardReturnsCalculator(
                cache_dir=str(cache_dir),
                trading_calendar=pricing.attrs.get("trading_calendar"),
            )
            lag1_returns = lag1_calc.calculate_or_load_forward_returns(
                pricing,
                stocks,
                dates.min().strftime("%Y-%m-%d"),
                dates.max().strftime("%Y-%m-%d"),
                (1,),
                execution_lag=1,
            )
            lag1_ic = _daily_spearman_ic(factor_wide, lag1_returns["1D"].unstack("asset"))
            np.testing.assert_allclose(lag1_ic, -1.0, rtol=0, atol=1e-12)
            assert any(p.name.endswith("_lag1.pkl") for p in cache_dir.glob("forward_returns_*.pkl"))

            # Re-running default lag0 hits lag0 cache and stays +1.0.
            reloaded = synth._run_alphalens_analysis(factor_wide, pricing, "SYN_COMP", max_loss=0.99)
            np.testing.assert_allclose(reloaded["ic"]["1D"].dropna(), 1.0, rtol=0, atol=1e-12)
    finally:
        synth._close_conn_attr("price_conn")


@pytest.mark.parametrize("use_precomputed_returns", [False, True])
def test_direct_analyze_composite_factor_boundary_and_persistence(
    tmp_path: Path, use_precomputed_returns: bool
) -> None:
    """direct_analyze_composite_factor works with exact max(ic_periods) future sessions and yields +1.0 IC."""
    n_signal_dates = 15
    # Only 1 future session after dates.max(): sufficient for lag=0, period=1; lag=1 would fail coverage.
    all_dates, _, price_df, raw_df, _ = _build_alternating_panel(
        n_signal_dates=n_signal_dates,
        extra_future_sessions=1,
    )
    db_path = tmp_path / "prices_exact_boundary.duckdb"
    _seed_price_db(db_path, price_df, all_dates)

    cache_dir = tmp_path / "fr_cache"
    synth = _make_synthesizer(
        db_path,
        use_precomputed_returns=use_precomputed_returns,
        cache_dir=cache_dir,
        ic_periods=(1,),
    )
    saved: dict[str, dict] = {}
    synth._save_analysis_results = lambda name, res: saved.update({name: res}) or True

    try:
        conn = synth._get_price_conn()
        shifted_factor = _load_shifted_composite(raw_df, conn, all_dates, n_signal_dates)
        composite_series = shifted_factor["comp_signal"]

        synth.direct_analyze_composite_factor(composite_series, "SYN_BOUNDARY")
        assert "SYN_BOUNDARY" in saved
        eval_ic = saved["SYN_BOUNDARY"]["ic"]["1D"].dropna()
        assert len(eval_ic) == n_signal_dates
        np.testing.assert_allclose(eval_ic, 1.0, rtol=0, atol=1e-12)

        # Explicitly requesting execution_lag=1 on this 1-future-session DB fails boundary coverage.
        with pytest.raises(CalendarCoverageError, match="fewer than 2 sessions"):
            synth.direct_analyze_composite_factor(
                composite_series, "SYN_BOUNDARY_LAG1", execution_lag=1
            )
    finally:
        synth._close_conn_attr("price_conn")


@pytest.mark.parametrize("via_config", [False, True])
@pytest.mark.parametrize("use_precomputed_returns", [False, True])
def test_explicit_execution_lag_override_and_validation(
    tmp_path: Path, via_config: bool, use_precomputed_returns: bool
) -> None:
    """Explicit execution_lag override (via arg or config) propagates across pricing, cache, and runner."""
    n_signal_dates = 15
    all_dates, stocks, price_df, raw_df, _ = _build_alternating_panel(
        n_signal_dates=n_signal_dates,
        extra_future_sessions=2,
    )
    db_path = tmp_path / "prices_override.duckdb"
    _seed_price_db(db_path, price_df, all_dates)

    cache_dir = tmp_path / "fr_cache"
    synth = _make_synthesizer(
        db_path,
        use_precomputed_returns=use_precomputed_returns,
        cache_dir=cache_dir,
        execution_lag=1 if via_config else None,
    )
    saved: dict[str, dict] = {}
    synth._save_analysis_results = lambda name, res: saved.update({name: res}) or True

    try:
        conn = synth._get_price_conn()
        shifted_factor = _load_shifted_composite(raw_df, conn, all_dates, n_signal_dates)
        composite_series = shifted_factor["comp_signal"]

        if via_config:
            synth.direct_analyze_composite_factor(composite_series, "SYN_LAG1")
        else:
            synth.direct_analyze_composite_factor(
                composite_series, "SYN_LAG1", execution_lag=1
            )

        eval_ic = saved["SYN_LAG1"]["ic"]["1D"].dropna()
        assert len(eval_ic) == n_signal_dates
        np.testing.assert_allclose(eval_ic, -1.0, rtol=0, atol=1e-12)

        if use_precomputed_returns:
            cache_files = list(cache_dir.glob("forward_returns_*.pkl"))
            assert len(cache_files) == 1
            assert cache_files[0].name.endswith("_lag1.pkl")

        for bad_lag in (-1, True, "0"):
            with pytest.raises(ValueError, match="execution_lag must be a non-negative integer"):
                synth._run_alphalens_analysis(
                    composite_series.unstack("stock_code"),
                    pd.Series(dtype=float),
                    "SYN_BAD",
                    execution_lag=bad_lag,  # type: ignore[arg-type]
                )
            with pytest.raises(ValueError, match="execution_lag must be a non-negative integer"):
                synth.direct_analyze_composite_factor(
                    composite_series,
                    "SYN_BAD",
                    execution_lag=bad_lag,  # type: ignore[arg-type]
                )
    finally:
        synth._close_conn_attr("price_conn")


def test_standalone_single_factor_entrypoints_keep_default_execution_lag_1(tmp_path: Path) -> None:
    """Standalone single-factor defaults must remain execution_lag=1."""
    assert inspect.signature(AlphalensRunner.__init__).parameters["execution_lag"].default == 1
    assert AlphalensRunner().execution_lag == 1
    assert (
        inspect.signature(ForwardReturnsCalculator.calculate_forward_returns)
        .parameters["execution_lag"]
        .default
        == 1
    )
    assert (
        inspect.signature(ForwardReturnsCalculator.calculate_or_load_forward_returns)
        .parameters["execution_lag"]
        .default
        == 1
    )

    n_signal_dates = 15
    all_dates, stocks, price_df, raw_df, _ = _build_alternating_panel(
        n_signal_dates=n_signal_dates,
        extra_future_sessions=2,
    )
    # Raw single-factor signal on date u predicts close[u+2]/close[u+1] - 1 (execution_lag=1).
    raw_wide = (
        raw_df.pivot(index="date", columns="stock_code", values="factor_value")
        .sort_index()
    )
    pricing = (
        price_df.set_index(["stock_code", "date"])["close"]
        .rename_axis(["asset", "date"])
        .sort_index()
    )
    from utils.trading_calendar import TradingCalendar

    calendar = TradingCalendar(all_dates, all_dates.min(), all_dates.max())
    pricing.attrs["trading_calendar"] = calendar

    # Default AlphalensRunner() uses execution_lag=1 -> +1.0 IC on unshifted raw factor.
    res_direct = AlphalensRunner(n_quantiles=5, periods=(1,)).run(raw_wide, pricing, max_loss=0.99)
    np.testing.assert_allclose(res_direct["ic"]["1D"].dropna(), 1.0, rtol=0, atol=1e-12)

    # Default ForwardReturnsCalculator.calculate_or_load_forward_returns uses execution_lag=1 -> _lag1 cache and +1.0 IC.
    calc = ForwardReturnsCalculator(cache_dir=str(tmp_path), trading_calendar=calendar)
    precomputed = calc.calculate_or_load_forward_returns(
        pricing,
        stocks,
        all_dates[0].strftime("%Y-%m-%d"),
        all_dates[n_signal_dates - 1].strftime("%Y-%m-%d"),
        (1,),
    )
    cache_files = list(tmp_path.glob("forward_returns_*.pkl"))
    assert len(cache_files) == 1 and cache_files[0].name.endswith("_lag1.pkl")
    res_precomputed = AlphalensRunner(n_quantiles=5, periods=(1,)).run(
        raw_wide, pricing, forward_returns=precomputed, max_loss=0.99
    )
    np.testing.assert_allclose(res_precomputed["ic"]["1D"].dropna(), 1.0, rtol=0, atol=1e-12)


def _synthetic_daily_panel(
    n_sessions: int, n_sig: int, seed: int, *, stocks: list[str] | None = None
) -> tuple[pd.DatetimeIndex, list[str], pd.DataFrame, pd.Series, pd.DataFrame]:
    from utils.trading_calendar import TradingCalendar

    sessions = pd.bdate_range("2025-01-02", periods=n_sessions)
    assets = stocks or list("ABCDEF")
    rng = np.random.default_rng(seed)
    closes = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, (n_sessions, len(assets))), axis=0))
    pricing_wide = pd.DataFrame(closes, index=sessions, columns=assets)
    pricing = pricing_wide.stack().reorder_levels([1, 0]).sort_index()
    pricing.index.names = ["asset", "date"]
    pricing.attrs["trading_calendar"] = TradingCalendar(sessions, sessions.min(), sessions.max())
    factor_wide = pd.DataFrame(rng.normal(size=(n_sig, len(assets))), index=sessions[:n_sig], columns=assets)
    return sessions, assets, pricing_wide, pricing, factor_wide


@pytest.mark.parametrize("perturbation", ["truncate_and_mutate_future_price", "mutate_future_factor"])
def test_synthesizer_eval_c1_prefix_invariance_and_bypasses_legacy_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, perturbation: str
) -> None:
    """C1 (I1): _run_alphalens_analysis bypasses AlphalensRunner and keeps t+lag+period<=T1 invariant."""
    from utils.trading_calendar import TradingCalendar

    monkeypatch.setattr(AlphalensRunner, "run", lambda *a, **kw: pytest.fail("AlphalensRunner must not be called"))
    sessions, stocks, pricing_wide, base_pricing, factor_wide = _synthetic_daily_panel(20, 20, 2132)
    cal = base_pricing.attrs["trading_calendar"]
    synth = _make_synthesizer(tmp_path / "unused.duckdb", quantiles=3, ic_periods=(1, 5), execution_lag=1)
    base = synth._run_alphalens_analysis(factor_wide, base_pricing, "C1", max_loss=0.99, execution_lag=1)

    t1_idx = 10
    if perturbation == "truncate_and_mutate_future_price":
        f_alt = factor_wide.iloc[: t1_idx + 1].copy()
        p_alt_wide = pricing_wide.copy()
        p_alt_wide.iloc[t1_idx + 1 :] *= 50.0
        p_alt = p_alt_wide.stack().reorder_levels([1, 0]).sort_index()
        p_alt.index.names = ["asset", "date"]
        p_alt.attrs["trading_calendar"] = cal
    else:
        f_alt = factor_wide.copy()
        f_alt.iloc[t1_idx + 1 :] = -999.0
        p_alt = base_pricing
    alt = synth._run_alphalens_analysis(f_alt, p_alt, "C1", max_loss=0.99, execution_lag=1)

    for horizon, cutoff in (("1D", sessions[t1_idx - 2]), ("5D", sessions[t1_idx - 6])):
        pd.testing.assert_series_equal(alt["ic"].loc[:cutoff, horizon], base["ic"].loc[:cutoff, horizon], rtol=0, atol=1e-12)
        q_base, q_alt = base["quantile_returns"][horizon], alt["quantile_returns"][horizon]
        pd.testing.assert_series_equal(
            q_alt[q_alt.index.get_level_values("date") <= cutoff],
            q_base[q_base.index.get_level_values("date") <= cutoff],
            rtol=0, atol=1e-12,
        )


def test_synthesizer_eval_c2_calendar_holiday_alignment_and_coverage_guard(tmp_path: Path) -> None:
    """C2 (I2): holiday gaps skip closed sessions cleanly, preserve calendar hash, and reject uncovered ranges."""
    from utils.session_calendar import SessionCalendar
    from utils.trading_calendar import TradingCalendar

    raw_bdays = pd.bdate_range("2025-01-02", periods=15)
    sessions = raw_bdays.delete([4, 5, 6])  # 12 sessions with 3-day mid-week holiday gap
    cal = TradingCalendar(sessions, sessions.min(), sessions.max(), calendar_id="SYN_HOL")
    stocks, scores = list("ABCDEF"), np.array([-2.0, -1.0, -0.2, 0.2, 1.0, 2.0])
    closes = np.zeros((len(sessions), len(stocks)))
    closes[0, :] = 100.0
    for t in range(len(sessions) - 1):
        closes[t + 1, :] = closes[t, :] * (1.0 + 0.01 * scores * (1.0 if t % 2 == 0 else -1.0))
    pricing = pd.DataFrame(closes, index=sessions, columns=stocks).stack().reorder_levels([1, 0]).sort_index()
    pricing.index.names = ["asset", "date"]
    pricing.attrs["trading_calendar"] = cal

    sig_dates = sessions[:6]
    factor_wide = pd.DataFrame([((-1.0 if (t + 1) % 2 else 1.0) * scores) for t in range(len(sig_dates))], index=sig_dates, columns=stocks)
    synth = _make_synthesizer(tmp_path / "unused.duckdb", quantiles=3, ic_periods=(1, 5), execution_lag=1)
    res = synth._run_alphalens_analysis(factor_wide, pricing, "C2", max_loss=0.35, execution_lag=1)
    assert set(res["ic"].index).issubset(set(sessions)) and not any(d in res["ic"].index for d in raw_bdays[4:7])
    assert isinstance(res["ic"].attrs.get("trading_calendar"), TradingCalendar)
    np.testing.assert_allclose(res["ic"]["1D"].iloc[: len(sig_dates)], 1.0, rtol=0, atol=1e-12)

    # Hand-calculated cross-holiday 1D (Jan 7->Jan 13) & 5D (Jan 7->Jan 17) returns for lag=1 at pre-holiday sessions[2].
    t_pre, f_pre = sessions[2], factor_wide.loc[sessions[2]].to_numpy(dtype=float)
    for col, r_hand in (("1D", closes[4] / closes[3] - 1.0), ("5D", closes[8] / closes[3] - 1.0)):
        np.testing.assert_allclose(res["ic"].loc[t_pre, col], pd.Series(f_pre).corr(pd.Series(r_hand), method="spearman"), rtol=0, atol=1e-12)
        order, excess = np.argsort(f_pre), r_hand - r_hand.mean()
        for q, idxs in ((1, order[:2]), (2, order[2:4]), (3, order[4:])):
            np.testing.assert_allclose(res["quantile_returns"].loc[(q, t_pre), col], excess[idxs].mean(), rtol=0, atol=1e-12)

    sess_cal = SessionCalendar("XSHG", start_date="2025-01-02", end_date="2025-02-28")
    s_days = sess_cal.sessions()[:12]
    p_sess = pd.DataFrame(closes, index=s_days, columns=stocks).stack().reorder_levels([1, 0]).sort_index()
    p_sess.index.names = ["asset", "date"]
    p_sess.attrs["trading_calendar"] = sess_cal
    res_sess = synth._run_alphalens_analysis(factor_wide.set_axis(s_days[:6]), p_sess, "C2_SESS", max_loss=0.35, execution_lag=1)
    assert res_sess["ic"].attrs["trading_calendar"].calendar_hash == sess_cal.calendar_hash

    bad_pricing = pricing.copy()
    bad_pricing.attrs["trading_calendar"] = TradingCalendar(sessions[:-1], sessions.min(), sessions[-2])
    with pytest.raises(CalendarCoverageError):
        synth._run_alphalens_analysis(factor_wide, bad_pricing, "C2_BAD", max_loss=0.35, execution_lag=1)


@pytest.mark.parametrize("case", ["exceed_max_loss", "single_valid_cs_ir_diff", "one_asset_col", "low_valid_asset_cs", "all_constant"])
def test_synthesizer_eval_c3_degradation_and_intentional_single_ir_contract(tmp_path: Path, case: str) -> None:
    """C3: retain MaxLoss/InsufficientCrossSectionAssets fail-closed contracts and lock single-IC NaN IR."""
    from backtest_and_analysis.alphalens_runner import InsufficientCrossSectionAssets, MaxLossExceededError

    sessions, stocks, _, pricing, factor_wide = _synthetic_daily_panel(14, 10, 7)
    synth = _make_synthesizer(tmp_path / "unused.duckdb", quantiles=3, ic_periods=(1,), execution_lag=1)

    if case == "exceed_max_loss":
        partial = pricing.loc[pricing.index.get_level_values("asset").isin(stocks[:3])].copy()
        partial.attrs = dict(pricing.attrs)
        with pytest.raises(MaxLossExceededError):
            synth._run_alphalens_analysis(factor_wide, partial, "C3_ML", max_loss=0.35, execution_lag=1)
    elif case == "single_valid_cs_ir_diff":
        res = synth._run_alphalens_analysis(factor_wide.iloc[:1], pricing, "C3_1CS", max_loss=0.35, execution_lag=1)
        assert np.isfinite(res["ic"]["1D"].iloc[0]) and np.isnan(res["ir"].loc["1D", "ir"])
        assert res["ic"].attrs["hac_inference"]["1D"]["reason"] == "insufficient_valid_cross_sections"
    elif case == "one_asset_col":
        with pytest.raises(InsufficientCrossSectionAssets):
            synth._run_alphalens_analysis(factor_wide.iloc[:, :1], pricing, "C3_1A", execution_lag=1)
    elif case == "low_valid_asset_cs":
        low = factor_wide.copy()
        low.iloc[0, 1:] = np.nan
        res = synth._run_alphalens_analysis(low, pricing, "C3_LA", max_loss=0.35, execution_lag=1)
        assert pd.isna(res["ic"].loc[sessions[0], "1D"]) and res["ic"]["1D"].dropna().shape[0] == 9
    else:
        const = factor_wide * 0.0 + 1.0
        with pytest.raises(MaxLossExceededError):
            synth._run_alphalens_analysis(const, pricing, "C3_CONST", max_loss=0.35, execution_lag=1)
        res_allow = synth._run_alphalens_analysis(const, pricing, "C3_CONST", max_loss=1.0, execution_lag=1)
        assert res_allow["ic"]["1D"].isna().all() and res_allow["quantile_returns"].empty


def test_synthesizer_eval_c4_downstream_persistence_and_harness_content(tmp_path: Path) -> None:
    """C4 (I5): _save_analysis_results -> ResultWriter -> MonthlyPoolResultWriter -> _synthesis_content E2E."""
    from backtest_and_analysis.result_writer import ResultWriter
    from factor_synthesis.core import initialize_local_tables
    from tools.agent_harness.result_content import _synthesis_content

    _, _, _, pricing, factor_wide = _synthetic_daily_panel(14, 10, 99)
    local_db = tmp_path / "local.duckdb"
    synth = _make_synthesizer(tmp_path / "unused.duckdb", quantiles=3, ic_periods=(1, 5), execution_lag=1)
    synth.local_duckdb_path, synth._conn_paths = str(local_db), {"local_conn": str(local_db)}
    synth.result_writer = ResultWriter(db_conn_str=str(local_db), duckdb_path=str(local_db), export_parquet=False)
    with synth.result_writer.duckdb_write_session() as ws:
        initialize_local_tables(ws.conn, "duckdb", synth.logger)
    synth.config.update({
        "database": {"local_db": {"duckdb_path": str(local_db), "results_table": "factor_analysis_results"}},
        "synthesis_methods": {"syn_c4": {"method": "weighted_sum", "factor_group": "g"}, "syn_c4_1cs": {"method": "weighted_sum", "factor_group": "g"}},
        "factor_groups": {"g": {"factors": ["f1"]}},
    })
    synth._execution_metrics, synth._vectorbt_result_summaries = {"ic_summaries": [], "synthesis_diagnostics": []}, []

    synth._active_synthesis_name = "syn_c4"
    res = synth._run_alphalens_analysis(factor_wide, pricing, "syn_c4", max_loss=0.35, execution_lag=1)
    assert synth._save_analysis_results("syn_c4", res) is True
    synth._active_synthesis_name = "syn_c4_1cs"
    res_1cs = synth._run_alphalens_analysis(factor_wide.iloc[:1], pricing, "syn_c4_1cs", max_loss=0.35, execution_lag=1)
    assert synth._save_analysis_results("syn_c4_1cs", res_1cs) is True

    with duckdb.connect(str(local_db), read_only=True) as conn:
        agg = conn.execute("SELECT date, ic, ir FROM factor_analysis_results WHERE factor_name='syn_c4' AND period=1 AND quantile IS NULL ORDER BY date").fetchall()
        q_rows = conn.execute("SELECT date, quantile, return FROM factor_analysis_results WHERE factor_name='syn_c4' AND period=1 AND quantile IS NOT NULL").fetchall()
        assert len(agg) == len(res["ic"]["1D"].dropna()) and len(q_rows) == len(res["quantile_returns"]["1D"])
        for dt, ic_val, ir_val in agg:
            ts = pd.Timestamp(dt)
            np.testing.assert_allclose(ic_val, res["ic"].loc[ts, "1D"], rtol=0, atol=1e-12)
            np.testing.assert_allclose(ir_val, res["ir"].loc["1D", "ir"], rtol=0, atol=1e-12)
        for dt, q, ret_val in q_rows:
            np.testing.assert_allclose(ret_val, res["quantile_returns"].loc[(q, pd.Timestamp(dt)), "1D"], rtol=0, atol=1e-12)
        agg_1cs = conn.execute("SELECT ic, ir FROM factor_analysis_results WHERE factor_name='syn_c4_1cs' AND period=1 AND quantile IS NULL").fetchall()
        assert len(agg_1cs) == 1 and agg_1cs[0][1] is None
        np.testing.assert_allclose(agg_1cs[0][0], res_1cs["ic"]["1D"].iloc[0], rtol=0, atol=1e-12)
        m_rows = conn.execute("SELECT pool_type, period_days, monthly_ic, ic_count, monthly_return, long_short_return FROM monthly_pool_results WHERE factor_name='syn_c4' ORDER BY period_days").fetchall()
        assert [r[1] for r in m_rows] == [1, 5]
        for pool_type, p_days, m_ic, ic_cnt, m_ret, ls_ret in m_rows:
            col = f"{p_days}D"
            assert pool_type == "synthesis" and ic_cnt == len(res["ic"][col].dropna()) and np.isfinite(m_ret)
            np.testing.assert_allclose(m_ic, res["ic"][col].mean(), rtol=0, atol=1e-12)
            by_q = res["quantile_returns"][col].groupby(level="factor_quantile").mean()
            np.testing.assert_allclose(ls_ret, by_q.iloc[-1] - by_q.iloc[0], rtol=0, atol=1e-12)
    assert synth._execution_metrics["ic_summaries"][1]["ir_periods"] == {}
    _synthesis_content(synth._execution_metrics, completed=2, config=synth.config)


@pytest.mark.parametrize("all_constant", [False, True])
def test_eval_missing_calendar_slots(tmp_path: Path, all_constant: bool) -> None:
    """Internal full-NaN and constant-degenerate paths preserve calendar DatetimeIndex grid & HAC state."""
    d, _, _, p, f = _synthetic_daily_panel(16, 10, 18)
    f.iloc[3] = np.nan
    if all_constant:
        f.loc[:, :] = 1.0
    s = _make_synthesizer(tmp_path / "unused.duckdb", quantiles=3, ic_periods=(1, 5), execution_lag=1)
    ic = s._run_alphalens_analysis(f, p, "synthetic", max_loss=1.0)["ic"]
    assert isinstance(ic.index, pd.DatetimeIndex) and ic.index.isin(d).all() and "hac_inference" in ic.attrs
    if not all_constant:
        assert len(ic) == 10 and pd.isna(ic.loc[d[3], "1D"])
        obs = ic.attrs["hac_inference"]["1D"]["adaptive_observation"]
        assert obs["grid_size"] == 10 and obs["n_valid"] == 9
    else:
        assert len(ic) == 10 and ic.isna().all().all()
        assert ic.attrs["hac_inference"]["1D"]["reason"] == "insufficient_valid_cross_sections"


def test_eval_tied_single_bucket_loss(tmp_path: Path) -> None:
    """Intentional behavioral diff: <2 quantile buckets clear bucket labels toward max_loss while keeping IC."""
    from backtest_and_analysis.alphalens_runner import MaxLossExceededError

    _, _, _, p, f = _synthetic_daily_panel(15, 10, 24)
    f.iloc[:5] = [0, 0, 0, 0, 0, 1]
    assert AlphalensRunner(n_quantiles=3, periods=(1,), execution_lag=1).run(f.copy(), p, max_loss=0.35)["quantile_returns"].index.get_level_values("date").nunique() == 10
    s = _make_synthesizer(tmp_path / "unused.duckdb", quantiles=3, execution_lag=1)
    with pytest.raises(MaxLossExceededError, match="retained=30/60"):
        s._run_alphalens_analysis(f, p, "synthetic", max_loss=0.35)
    res = s._run_alphalens_analysis(f, p, "synthetic", max_loss=0.99)
    assert res["ic"]["1D"].notna().sum() == 10 and res["quantile_returns"].index.get_level_values("date").nunique() == 5
