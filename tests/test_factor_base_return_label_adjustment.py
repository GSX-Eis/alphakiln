"""Regression tests for split/dividend factor-adjusted return labels across all three entry points."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from backtest_and_analysis.alphalens_runner import AlphalensRunner
from backtest_and_analysis.forward_returns_calculator import ForwardReturnsCalculator
from backtest_and_analysis.price_fetcher import PriceFetcher
from calendar_test_support import seed_calendar
from factor_synthesis.composite_factor_base import CompositeFactorBase
from factor_synthesis.factor_composer import SynthesisConfig
from market_db_samples import declare_market_db
from slots.jq_ashare_local import build_jq_ashare_local, daily_slot_config
from slots.jq_ashare_local.feed import read_analysis_price_rows
from utils.factor_base import FactorBase
from utils.market_factor import (
    MarketFactorValueStore,
    build_identity_record,
    compute_factor_identity_hash,
)
from utils.market_db.identity import bind_market_db_fingerprint, slot_market_db_identity
from utils.pit import (
    PRICE_ADJUSTED_ATTR,
    PRICE_ADJUSTMENT_MODE_ATTR,
    apply_pit_adjustment,
)
from utils.price_adjustment import (
    PRICE_SCALE_ATTR,
    ExecutionView,
    PriceScale,
    PriceScaleError,
    SignalView,
    adjust_execution_grid_prices,
    adjust_prices_by_factor,
    adjust_signal_grid_prices,
    collect_adjustment_attrs,
    require_price_scale,
    resolve_price_scale,
    tag_price_scale,
)


SPLIT_START = "2024-01-02"
SPLIT_DAY = "2024-01-03"
SPLIT_EXTENDED = "2024-01-04"


@pytest.fixture(scope="module", autouse=True)
def _isolate_pit_chunk_root(tmp_path_factory: pytest.TempPathFactory):
    """Keep PIT chunk temporary staging out of the shared repository root."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ALPHAKILN_ROOT", str(tmp_path_factory.mktemp("return_label_pit_root")))
        yield


def _create_split_db(path: Path, *, include_third_day: bool = False) -> None:
    """Create a synthetic A-share DuckDB with a 1-for-2 split on stock C (and 1-for-2 split on single stock S)."""
    rows = [
        # Single-stock 1-for-2 split: 100 -> 50, factor 1 -> 2 => 0% return
        ("S", SPLIT_START, 100.0, 100.0, 100.0, 100.0, 1000.0, 100000.0, 1.0),
        ("S", SPLIT_DAY, 50.0, 50.0, 50.0, 50.0, 2000.0, 100000.0, 2.0),
        # 3-stock Rank IC fixture: A=+1%, B=+2%, C=+3% (100 -> 51.5 with factor 1 -> 2)
        ("A", SPLIT_START, 100.0, 100.0, 100.0, 100.0, 1000.0, 100000.0, 1.0),
        ("A", SPLIT_DAY, 101.0, 101.0, 101.0, 101.0, 1000.0, 101000.0, 1.0),
        ("B", SPLIT_START, 100.0, 100.0, 100.0, 100.0, 1000.0, 100000.0, 1.0),
        ("B", SPLIT_DAY, 102.0, 102.0, 102.0, 102.0, 1000.0, 102000.0, 1.0),
        ("C", SPLIT_START, 100.0, 100.0, 100.0, 100.0, 1000.0, 100000.0, 1.0),
        ("C", SPLIT_DAY, 51.5, 51.5, 51.5, 51.5, 2000.0, 103000.0, 2.0),
    ]
    if include_third_day:
        rows.extend([
            ("S", SPLIT_EXTENDED, 26.0, 26.0, 26.0, 26.0, 4000.0, 104000.0, 4.0),
            ("A", SPLIT_EXTENDED, 102.01, 102.01, 102.01, 102.01, 1000.0, 102010.0, 1.0),
            ("B", SPLIT_EXTENDED, 104.04, 104.04, 104.04, 104.04, 1000.0, 104040.0, 1.0),
            ("C", SPLIT_EXTENDED, 26.5225, 26.5225, 26.5225, 26.5225, 4000.0, 106090.0, 4.0),
        ])
    frame = pd.DataFrame(
        rows,
        columns=["stock_code", "date", "open", "high", "low", "close", "volume", "money", "factor"],
    )
    frame["date"] = pd.to_datetime(frame["date"])
    # Place 5m bars on consecutive grid slots (14:55 and 15:00 on SPLIT_START, plus 09:35 on SPLIT_DAY)
    minute_rows = []
    for _, row in frame.iterrows():
        if row["date"] == pd.Timestamp(SPLIT_START):
            minute_rows.append({**row.to_dict(), "date": row["date"] + pd.Timedelta(hours=14, minutes=55)})
            minute_rows.append({**row.to_dict(), "date": row["date"] + pd.Timedelta(hours=15, minutes=0)})
        else:
            minute_rows.append({**row.to_dict(), "date": row["date"] + pd.Timedelta(hours=9, minutes=35)})
    minute = pd.DataFrame(minute_rows)
    with duckdb.connect(str(path)) as conn:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2024-01-01", "2024-03-01")
        conn.from_df(frame).create("price_data_daily")
        conn.from_df(minute).create("price_data_5m")


def _rank_ic_factors() -> pd.DataFrame:
    dates = pd.to_datetime([SPLIT_START, SPLIT_DAY])
    return pd.DataFrame(
        [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]],
        index=dates,
        columns=["A", "B", "C"],
    )


class _CloseFactor(FactorBase):
    def _get_raw_data_for_factor(self):
        return self._fetch_raw_data(["close"], table_name="price_data")

    def calculate_factor(self, data):
        return data.pivot(index="date", columns="code", values="close")


def test_one_to_two_split_returns_zero_across_all_three_paths(tmp_path: Path) -> None:
    db = tmp_path / "split.duckdb"
    _create_split_db(db, include_third_day=True)

    # Path 1: PriceFetcher + ForwardReturnsCalculator (no future-anchor lookahead)
    fetcher = PriceFetcher(db, "price_data_daily")
    try:
        p_short = fetcher.fetch(["S"], SPLIT_START, SPLIT_DAY, future_periods=0)
        p_long = fetcher.fetch(["S"], SPLIT_START, SPLIT_EXTENDED, future_periods=0)
        assert p_short.attrs[PRICE_ADJUSTED_ATTR] is True
        np.testing.assert_allclose(p_short.to_numpy(), [100.0, 100.0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            p_long.loc[("S", pd.Timestamp(SPLIT_START))], 100.0, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            p_long.loc[("S", pd.Timestamp(SPLIT_DAY))], 100.0, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            p_long.loc[("S", pd.Timestamp(SPLIT_EXTENDED))], 104.0, rtol=0, atol=1e-12
        )

        fwd_calc = ForwardReturnsCalculator().calculate_forward_returns(
            p_short, periods=(1,), execution_lag=0
        )
        assert fwd_calc.loc[(pd.Timestamp(SPLIT_START), "S"), "1D"] == pytest.approx(0.0, abs=1e-12)

        # Also check 5m alias through PriceFetcher
        fetcher_5m = PriceFetcher(db, "price_data_5m")
        try:
            p_5m = fetcher_5m.fetch(["S"], SPLIT_START, SPLIT_DAY, future_periods=0)
            np.testing.assert_allclose(p_5m.to_numpy(), [100.0, 100.0], rtol=0, atol=1e-12)
        finally:
            fetcher_5m.close()
    finally:
        fetcher.close()

    # Path 2: FactorBase.get_price_data + calculate_forward_returns (pit_enabled True & False, legacy & bar_grid)
    with duckdb.connect(str(db), read_only=True) as conn:
        for pit in (True, False):
            factor = _CloseFactor(
                conn, "split_probe", SPLIT_START, SPLIT_DAY, stock_pool=["S"], pit_enabled=pit,
            )
            prices = factor.get_price_data("close")
            assert prices.attrs[PRICE_ADJUSTED_ATTR] is True
            assert prices.loc[pd.Timestamp(SPLIT_DAY), "S"] / prices.loc[pd.Timestamp(SPLIT_START), "S"] - 1 == pytest.approx(0.0, abs=1e-12)
            returns = factor.calculate_forward_returns(1)
            assert returns.loc[pd.Timestamp(SPLIT_START), "S"] == pytest.approx(0.0, abs=1e-12)

            # Volume adjusts inversely across split (2000 / 2 == 1000 / 1)
            volumes = factor.get_price_data("volume")
            assert volumes.loc[pd.Timestamp(SPLIT_DAY), "S"] == pytest.approx(
                volumes.loc[pd.Timestamp(SPLIT_START), "S"], abs=1e-12
            )

        # Bar-grid A-share route (analysis_mode='cross_sectional')
        bar_factor = _CloseFactor(
            conn, "split_bar_probe", SPLIT_START, SPLIT_DAY, stock_pool=["S"],
            data_frequency="1d", analysis_mode="cross_sectional", pit_enabled=False,
        )
        bar_returns = bar_factor.calculate_forward_returns(1)
        assert bar_returns.iloc[0, 0] == pytest.approx(0.0, abs=1e-12)

        # Path 3: CompositeFactorBase._get_target_returns (1d & 5min)
        for pit in (True, False):
            comp = CompositeFactorBase(
                conn, "comp_split", ["alpha"], SynthesisConfig(prediction_window=1),
                SPLIT_START, SPLIT_DAY, stock_pool=["S"], auto_synthesize=False,
                results_database_path=str(tmp_path / "results.duckdb"), data_bindings={},
            )
            comp.pit_enabled = pit
            target_ret = comp._get_target_returns()
            assert target_ret.loc[pd.Timestamp(SPLIT_START), "S"] == pytest.approx(0.0, abs=1e-12)

        slot_5m = build_jq_ashare_local(conn, start=SPLIT_START, end=SPLIT_DAY)
        comp_5m = CompositeFactorBase(
            conn, "comp_split_5m", ["alpha"], SynthesisConfig(prediction_window=1),
            SPLIT_START, SPLIT_DAY, stock_pool=["S"], auto_synthesize=False,
            results_database_path=str(tmp_path / "results.duckdb"), data_bindings={},
            slot=slot_5m, frequency="5min",
        )
        target_5m = comp_5m._get_target_returns()
        assert not target_5m.empty
        non_null = target_5m["S"].dropna()
        assert len(non_null) == 2
        np.testing.assert_allclose(non_null.to_numpy(), 0.0, rtol=0, atol=1e-12)


def test_three_stock_split_rank_ic_is_plus_one_across_all_three_paths(tmp_path: Path) -> None:
    db = tmp_path / "rank_ic.duckdb"
    _create_split_db(db)
    factors = _rank_ic_factors()
    stocks = ["A", "B", "C"]

    # Path 1: PriceFetcher + ForwardReturnsCalculator + daily_evaluation_slot + AlphalensRunner
    fetcher = PriceFetcher(db, "price_data_daily")
    try:
        pricing = fetcher.fetch(stocks, SPLIT_START, SPLIT_DAY, future_periods=0)
        fwd_calc = (
            ForwardReturnsCalculator()
            .calculate_forward_returns(pricing, periods=(1,), execution_lag=0)["1D"]
            .xs(pd.Timestamp(SPLIT_START), level="date")
            .reindex(stocks)
        )
        assert fwd_calc["A"] == pytest.approx(0.01, abs=1e-12)
        assert fwd_calc["B"] == pytest.approx(0.02, abs=1e-12)
        assert fwd_calc["C"] == pytest.approx(0.03, abs=1e-12)
        assert factors.loc[pd.Timestamp(SPLIT_START), stocks].corr(fwd_calc, method="spearman") == pytest.approx(
            1.0, abs=1e-12
        )

        # Also check daily_evaluation_slot (anti-double-adjustment end-to-end)
        slot_cfg = daily_slot_config(start=SPLIT_START, end=SPLIT_DAY)
        eval_slot = fetcher.daily_evaluation_slot(pricing, slot_cfg)
        from backtest_and_analysis.evaluation import UnifiedReturnLabeler

        labels = UnifiedReturnLabeler.from_slot(eval_slot).label(
            stocks, "1d", start_date=SPLIT_START, end_date=SPLIT_DAY, horizons=(1,), entry_offset_bars=0,
        )
        valid = labels.loc[labels.status.eq("valid")].set_index("instrument_id")["forward_return"]
        assert valid["A"] == pytest.approx(0.01, abs=1e-12)
        assert valid["B"] == pytest.approx(0.02, abs=1e-12)
        assert valid["C"] == pytest.approx(0.03, abs=1e-12)
    finally:
        fetcher.close()

    # AlphalensRunner requires >= 50 factor observations; verify full AlphalensRunner IC == +1.0 across a split
    runner_db = tmp_path / "alphalens_rank_ic.duckdb"
    sessions = pd.bdate_range("2024-01-02", periods=22)
    al_rows = []
    for idx, day in enumerate(sessions):
        # A: +1%/day, B: +2%/day, C: +3%/day with a 1-for-2 split on day 10
        f_c = 2.0 if idx >= 10 else 1.0
        for code, daily_ret, f_val in (("A", 0.01, 1.0), ("B", 0.02, 1.0), ("C", 0.03, f_c)):
            px = 100.0 * ((1.0 + daily_ret) ** idx) / f_val
            al_rows.append((code, day, px, px, px, px, 1000.0 * f_val, px * 1000.0 * f_val, f_val))
    al_frame = pd.DataFrame(
        al_rows,
        columns=["stock_code", "date", "open", "high", "low", "close", "volume", "money", "factor"],
    )
    with duckdb.connect(str(runner_db)) as conn:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2024-01-01", "2024-03-01")
        conn.from_df(al_frame).create("price_data_daily")
    al_factors = pd.DataFrame(
        np.tile([1.0, 2.0, 3.0], (len(sessions) - 1, 1)),
        index=sessions[:-1],
        columns=stocks,
    )
    al_fetcher = PriceFetcher(runner_db, "price_data_daily")
    try:
        al_pricing = al_fetcher.fetch(
            stocks, sessions[0].strftime("%Y-%m-%d"), sessions[-2].strftime("%Y-%m-%d"), future_periods=1
        )
        runner = AlphalensRunner(n_quantiles=3, periods=(1,), execution_lag=0)
        al_res = runner.run(al_factors, al_pricing)
        np.testing.assert_allclose(al_res["ic"]["1D"].to_numpy(), 1.0, rtol=0, atol=1e-12)
    finally:
        al_fetcher.close()

    # Path 2: FactorBase.calculate_forward_returns (pit_enabled True & False)
    with duckdb.connect(str(db), read_only=True) as conn:
        for pit in (True, False):
            factor = _CloseFactor(
                conn, "ic_probe", SPLIT_START, SPLIT_DAY, stock_pool=stocks, pit_enabled=pit,
            )
            fwd = factor.calculate_forward_returns(1).loc[pd.Timestamp(SPLIT_START), stocks]
            assert fwd["A"] == pytest.approx(0.01, abs=1e-12)
            assert fwd["B"] == pytest.approx(0.02, abs=1e-12)
            assert fwd["C"] == pytest.approx(0.03, abs=1e-12)
            rank_ic = factors.loc[pd.Timestamp(SPLIT_START), stocks].corr(fwd, method="spearman")
            assert rank_ic == pytest.approx(1.0, abs=1e-12)

        # Path 3: CompositeFactorBase._get_target_returns + Rank IC
        for pit in (True, False):
            comp = CompositeFactorBase(
                conn, "comp_ic", ["alpha"], SynthesisConfig(prediction_window=1),
                SPLIT_START, SPLIT_DAY, stock_pool=stocks, auto_synthesize=False,
                results_database_path=str(tmp_path / "results.duckdb"), data_bindings={},
            )
            comp.pit_enabled = pit
            target_ret = comp._get_target_returns().loc[pd.Timestamp(SPLIT_START), stocks]
            assert target_ret["A"] == pytest.approx(0.01, abs=1e-12)
            assert target_ret["B"] == pytest.approx(0.02, abs=1e-12)
            assert target_ret["C"] == pytest.approx(0.03, abs=1e-12)
            comp_ic = factors.loc[pd.Timestamp(SPLIT_START), stocks].corr(target_ret, method="spearman")
            assert comp_ic == pytest.approx(1.0, abs=1e-12)


def test_anti_double_adjustment_contract_across_pit_and_factor_paths(tmp_path: Path) -> None:
    raw = pd.DataFrame({
        "date": pd.to_datetime([SPLIT_START, SPLIT_DAY]),
        "code": ["C", "C"],
        "close": [100.0, 51.5],
        "volume": [1000.0, 2000.0],
        "factor": [1.0, 2.0],
    })

    # 1. Calling apply_pit_adjustment twice or mixing apply_pit_adjustment + adjust_prices_by_factor is idempotent
    pit_once = apply_pit_adjustment(raw)
    assert pit_once.attrs[PRICE_ADJUSTED_ATTR] is True
    pit_twice = apply_pit_adjustment(pit_once)
    assert pit_twice is pit_once
    np.testing.assert_allclose(pit_twice["close"].to_numpy(), [50.0, 51.5], rtol=0, atol=1e-12)

    mixed_after_pit = adjust_prices_by_factor(pit_once)
    assert mixed_after_pit is pit_once

    scaled_once = adjust_prices_by_factor(raw)
    assert scaled_once.attrs[PRICE_ADJUSTED_ATTR] is True
    np.testing.assert_allclose(scaled_once["close"].to_numpy(), [100.0, 103.0], rtol=0, atol=1e-12)
    assert adjust_prices_by_factor(scaled_once) is scaled_once
    assert apply_pit_adjustment(scaled_once) is scaled_once

    # 2. FactorBase.get_price_data / calculate_forward_returns never double-adjust pre-adjusted _fetch_raw_data
    db = tmp_path / "double_guard.duckdb"
    _create_split_db(db)
    with duckdb.connect(str(db), read_only=True) as conn:
        for pit in (True, False):
            factor = _CloseFactor(
                conn, "pre_adjusted", SPLIT_START, SPLIT_DAY, stock_pool=["C"], pit_enabled=pit,
            )
            factor._fetch_raw_data = lambda *args, **kwargs: pit_once.copy()
            prices = factor.get_price_data("close")
            np.testing.assert_allclose(prices["C"].to_numpy(), [50.0, 51.5], rtol=0, atol=1e-12)
            assert factor.calculate_forward_returns(1).loc[pd.Timestamp(SPLIT_START), "C"] == pytest.approx(
                0.03, abs=1e-12
            )

        # 3. Verify explicit adjusted=False returns raw unadjusted close
        factor_raw = _CloseFactor(
            conn, "raw_opt_out", SPLIT_START, SPLIT_DAY, stock_pool=["C"], pit_enabled=False,
        )
        raw_prices = factor_raw.get_price_data("close", adjusted=False)
        np.testing.assert_allclose(raw_prices["C"].to_numpy(), [100.0, 51.5], rtol=0, atol=1e-12)


@pytest.mark.parametrize("bad_factor", [None, 0.0, -1.0, np.inf])
def test_invalid_or_missing_factor_raises_explicitly(tmp_path: Path, bad_factor) -> None:
    db = tmp_path / "bad_factor.duckdb"
    _create_split_db(db)
    with duckdb.connect(str(db)) as conn:
        conn.execute(
            "UPDATE price_data_daily SET factor = ? WHERE stock_code = 'C' AND date = ?",
            [bad_factor, pd.Timestamp(SPLIT_DAY)],
        )

    # Path 1: read_analysis_price_rows / PriceFetcher fail closed on invalid observed factor
    fetcher = PriceFetcher(db, "price_data_daily")
    try:
        with pytest.raises(ValueError, match="pit_factor_missing_or_invalid"):
            fetcher.fetch(["C"], SPLIT_START, SPLIT_DAY, future_periods=0)
    finally:
        fetcher.close()

    # Path 2: FactorBase.get_price_data fails closed even when pit_enabled=False if factor column exists and is bad
    with duckdb.connect(str(db), read_only=True) as conn:
        for pit in (True, False):
            factor = _CloseFactor(
                conn, "bad_probe", SPLIT_START, SPLIT_DAY, stock_pool=["C"], pit_enabled=pit,
            )
            with pytest.raises(ValueError, match="pit_factor_missing_or_invalid"):
                factor.get_price_data("close")


def test_read_analysis_price_rows_explicit_require_factor_and_unobserved_rows(tmp_path: Path) -> None:
    db = tmp_path / "no_factor.duckdb"
    with duckdb.connect(str(db)) as conn:
        conn.execute(
            "CREATE TABLE minimal_prices AS SELECT DATE '2024-01-02' AS date, 'A' AS stock_code, "
            "10. AS open, 10. AS high, 10. AS low, 10. AS close, 1. AS volume, 10. AS money"
        )
        # Minimal factor-free table allowed by default, rejected when require_factor=True
        df = read_analysis_price_rows(
            conn, ["A"], "2024-01-02", "2024-01-02",
            table="minimal_prices", date_column="date", instrument_column="stock_code",
        )
        assert df["close"].tolist() == [10.0]
        assert df.attrs[PRICE_ADJUSTED_ATTR] is False
        with pytest.raises(ValueError, match="pit_factor_column_missing"):
            read_analysis_price_rows(
                conn, ["A"], "2024-01-02", "2024-01-02",
                table="minimal_prices", date_column="date", instrument_column="stock_code",
                require_factor=True,
            )

        # Unobserved NaN price row with NaN/0 factor is tolerated, observed row still adjusts
        conn.execute(
            "CREATE TABLE sparse_prices AS SELECT * FROM (VALUES "
            "(DATE '2024-01-02', 'A', 10., 10., 10., 10., 100., 1000., 1.0), "
            "(DATE '2024-01-03', 'A', NULL, NULL, NULL, NULL, NULL, 0., 0.0), "
            "(DATE '2024-01-04', 'A', 5., 5., 5., 5., 200., 1000., 2.0)"
            ") t(date, stock_code, open, high, low, close, volume, money, factor)"
        )
        sparse = read_analysis_price_rows(
            conn, ["A"], "2024-01-02", "2024-01-04",
            table="sparse_prices", date_column="date", instrument_column="stock_code",
        )
        assert sparse.attrs[PRICE_ADJUSTED_ATTR] is True
        assert sparse["close"].iloc[0] == pytest.approx(10.0)
        assert pd.isna(sparse["close"].iloc[1])
        assert pd.isna(sparse["money"].iloc[1])
        assert sparse["close"].iloc[2] == pytest.approx(10.0)


def _create_full_session_5m_split_db(path: Path, *, include_third_day: bool = False) -> None:
    """Create daily + complete 5m A-share bars with a 2-for-1 split on SPLIT_DAY."""
    from utils.session_calendar import SessionCalendar

    _create_split_db(path, include_third_day=include_third_day)
    end_day = SPLIT_EXTENDED if include_third_day else SPLIT_DAY
    calendar = SessionCalendar("XSHG", SPLIT_START, end_day)
    grid = calendar.bar_grid("5min")
    with duckdb.connect(str(path)) as conn:
        daily = conn.execute("SELECT * FROM price_data_daily").fetchdf()
        minute_rows = []
        for _, row in daily.iterrows():
            session_id = pd.Timestamp(row["date"]).strftime("%Y-%m-%d")
            session_bars = grid.loc[grid["session_id"] == session_id, "timestamp_utc"]
            bar_ends = (session_bars + pd.Timedelta(minutes=5)).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
            for ts in bar_ends:
                minute_rows.append({**row.to_dict(), "date": ts})
        conn.execute("DROP TABLE price_data_5m")
        conn.from_df(pd.DataFrame(minute_rows)).create("price_data_5m")


@pytest.mark.parametrize("pit", [False, True])
def test_p103_session_daily_pricing_split_zero_return_and_idempotency(tmp_path: Path, pit: bool) -> None:
    from backtest_and_analysis.time_series.factor_bridge import session_daily_pricing
    from utils.factor_core.bar_bridge import _read_slot_bars
    from utils.session_calendar import SessionCalendar

    db = tmp_path / "p103_5m_split.duckdb"
    _create_full_session_5m_split_db(db)

    with duckdb.connect(str(db), read_only=True) as conn:
        factor = _CloseFactor(
            conn, "p103_5m", SPLIT_START, SPLIT_DAY, stock_pool=["S"],
            data_frequency="5m", analysis_mode="cross_sectional", output_frequency="1d",
            pit_enabled=pit,
        )
        pricing = factor.get_session_daily_pricing()
        assert pricing.attrs[PRICE_ADJUSTED_ATTR] is True
        series = pricing.unstack("asset")["S"]
        expected_prices = [100.0, 100.0]
        np.testing.assert_allclose(series.to_numpy(), expected_prices, rtol=0, atol=1e-12)
        assert series.pct_change().dropna().iloc[0] == pytest.approx(0.0, abs=1e-12)

        raw = factor.get_session_daily_pricing(adjusted=False)
        assert raw.attrs[PRICE_ADJUSTED_ATTR] is False
        np.testing.assert_allclose(raw.unstack("asset")["S"].to_numpy(), [100.0, 50.0], rtol=0, atol=1e-12)

        # Direct session_daily_pricing call on raw execution grid adjusts and preserves idempotency
        _, raw_grid, calendars = _read_slot_bars(factor, execution=True)
        direct = session_daily_pricing(raw_grid, calendars, pit_enabled=pit)
        assert direct.attrs[PRICE_ADJUSTED_ATTR] is True
        direct_series = direct.unstack("asset")["S"]
        np.testing.assert_allclose(direct_series.to_numpy(), expected_prices, rtol=0, atol=1e-12)
        assert direct_series.pct_change().dropna().iloc[0] == pytest.approx(0.0, abs=1e-12)

        # Pre-adjusted grid with attrs['price_adjusted']=True and factor column still present must not double-adjust
        pre_adjusted_grid = raw_grid.copy()
        pre_adjusted_grid.attrs = {**raw_grid.attrs, PRICE_ADJUSTED_ATTR: True}
        direct_pre = session_daily_pricing(pre_adjusted_grid, calendars, pit_enabled=pit)
        assert direct_pre.attrs[PRICE_ADJUSTED_ATTR] is True
        np.testing.assert_allclose(direct_pre.unstack("asset")["S"].to_numpy(), [100.0, 50.0], rtol=0, atol=1e-12)

        # FactorBase.get_session_daily_pricing also respects pre-adjusted bar_feed output
        original_read = factor.slot.bar_feed.read_execution_bars

        def read_pre_adjusted(*args, **kwargs):
            bars = original_read(*args, **kwargs).copy()
            bars.attrs[PRICE_ADJUSTED_ATTR] = True
            return bars

        factor.slot.bar_feed.read_execution_bars = read_pre_adjusted
        try:
            factor_pre = factor.get_session_daily_pricing()
            assert factor_pre.attrs[PRICE_ADJUSTED_ATTR] is True
            np.testing.assert_allclose(factor_pre.unstack("asset")["S"].to_numpy(), [100.0, 50.0], rtol=0, atol=1e-12)
        finally:
            factor.slot.bar_feed.read_execution_bars = original_read


def test_session_daily_pricing_matches_execution_panel_completeness_and_dynamic_pool(tmp_path: Path) -> None:
    db = tmp_path / "p103_parity_masks.duckdb"
    _create_full_session_5m_split_db(db, include_third_day=True)
    stocks = ["A", "C"]
    pools = {SPLIT_START: ["A", "C"], SPLIT_DAY: ["A"], SPLIT_EXTENDED: ["A", "C"]}

    with duckdb.connect(str(db), read_only=True) as conn:
        for pit in (False, True):
            factor = _CloseFactor(
                conn, "p103_pool", SPLIT_START, SPLIT_EXTENDED,
                use_dynamic_pool=True, stock_pools_by_period=pools,
                data_frequency="5m", analysis_mode="cross_sectional", output_frequency="1d",
                pit_enabled=pit,
            )
            pricing_wide = factor.get_session_daily_pricing().unstack("asset")
            exec_wide = factor.get_price_data("close")
            pd.testing.assert_frame_equal(pricing_wide, exec_wide, check_names=False, rtol=0, atol=1e-12)
            assert np.isnan(pricing_wide.loc[pd.Timestamp(SPLIT_DAY), "C"])

            # Incomplete final bar of SPLIT_DAY must be masked to NaN identically across both paths
            original_read = factor.slot.bar_feed.read_execution_bars
            last_slot_split_day = pd.Timestamp(f"{SPLIT_DAY} 07:00Z") - pd.Timedelta(minutes=5)

            def read_with_incomplete(instruments, frequency, *, start_utc, end_utc):
                bars = original_read(instruments, frequency, start_utc=start_utc, end_utc=end_utc).copy()
                bars["is_complete"] = ~(
                    bars["instrument_id"].eq("A") & bars["timestamp_utc"].eq(last_slot_split_day)
                )
                return bars

            factor.slot.bar_feed.read_execution_bars = read_with_incomplete
            try:
                masked_pricing = factor.get_session_daily_pricing().unstack("asset")
                masked_exec = factor.get_price_data("close")
                pd.testing.assert_frame_equal(masked_pricing, masked_exec, check_names=False, rtol=0, atol=1e-12)
                assert np.isnan(masked_pricing.loc[pd.Timestamp(SPLIT_DAY), "A"])
            finally:
                factor.slot.bar_feed.read_execution_bars = original_read


@pytest.mark.parametrize("pit", [False, True])
def test_evaluation_parity_across_daily_execution_panel_and_session_pricing(tmp_path: Path, pit: bool) -> None:
    db = tmp_path / "eval_parity.duckdb"
    _create_full_session_5m_split_db(db, include_third_day=True)
    stocks = ["A", "B", "C"]
    signal_scores = pd.Series([1.0, 2.0, 3.0], index=stocks)

    fetcher = PriceFetcher(db, "price_data_daily")
    try:
        pf_pricing = fetcher.fetch(stocks, SPLIT_START, SPLIT_EXTENDED, future_periods=0)
        pf_returns = (
            ForwardReturnsCalculator()
            .calculate_forward_returns(pf_pricing, periods=(1,), execution_lag=0)["1D"]
            .unstack("asset")[stocks]
        )
    finally:
        fetcher.close()

    with duckdb.connect(str(db), read_only=True) as conn:
        daily_factor = _CloseFactor(
            conn, "parity_daily", SPLIT_START, SPLIT_EXTENDED, stock_pool=stocks,
            data_frequency="daily", pit_enabled=pit,
        )
        daily_returns = daily_factor.calculate_forward_returns(1)[stocks].iloc[:-1]

        bar_5m_factor = _CloseFactor(
            conn, "parity_5m", SPLIT_START, SPLIT_EXTENDED, stock_pool=stocks,
            data_frequency="5m", analysis_mode="cross_sectional", output_frequency="1d",
            pit_enabled=pit,
        )
        exec_panel_prices = bar_5m_factor.get_price_data("close")[stocks]
        exec_panel_returns = bar_5m_factor.calculate_forward_returns(1)[stocks].iloc[:-1]
        session_pricing = bar_5m_factor.get_session_daily_pricing()
        session_prices = session_pricing.unstack("asset")[stocks]
        session_returns = (
            ForwardReturnsCalculator()
            .calculate_forward_returns(session_pricing, periods=(1,), execution_lag=0)["1D"]
            .unstack("asset")[stocks]
        )

        # Adjusted close panels and forward returns match across all evaluation paths
        pd.testing.assert_frame_equal(session_prices, exec_panel_prices, check_names=False, rtol=0, atol=1e-12)
        pd.testing.assert_frame_equal(
            session_prices, daily_factor.get_price_data("close")[stocks], check_names=False, rtol=0, atol=1e-12
        )
        pd.testing.assert_frame_equal(session_returns, exec_panel_returns, check_names=False, rtol=0, atol=1e-12)
        pd.testing.assert_frame_equal(session_returns, daily_returns, check_names=False, rtol=0, atol=1e-12)
        pd.testing.assert_frame_equal(session_returns, pf_returns, check_names=False, rtol=0, atol=1e-12)

        # Exact expected returns across split (A=+1%, B=+2%, C=+3%) and Rank IC == +1.0
        for day in (pd.Timestamp(SPLIT_START), pd.Timestamp(SPLIT_DAY)):
            row = session_returns.loc[day]
            assert row["A"] == pytest.approx(0.01, abs=1e-12)
            assert row["B"] == pytest.approx(0.02, abs=1e-12)
            assert row["C"] == pytest.approx(0.03, abs=1e-12)
            assert signal_scores.corr(row, method="spearman") == pytest.approx(1.0, abs=1e-12)


def test_session_daily_pricing_market_bars_and_alphalens_split_ic_parity(tmp_path: Path) -> None:
    from data_pipeline.loaders.market_bar_importer import import_market_bars
    from market_db_samples import declare_equity_bars
    from utils.session_calendar import SessionCalendar

    db = tmp_path / "market_bars_split.duckdb"
    stocks = ["600000.XSHG", "600001.XSHG", "600002.XSHG"]
    calendar = SessionCalendar("XSHG", "2024-01-02", "2024-02-05")
    sessions = calendar.sessions()[:19]
    grid = calendar.bar_grid("5min", sessions[0].strftime("%Y-%m-%d"), sessions[-1].strftime("%Y-%m-%d"))

    bar_frames = []
    meta_rows = []
    for code, daily_ret, has_split in zip(stocks, (0.01, 0.02, 0.03), (False, False, True)):
        meta_rows.append(
            dict(
                instrument_id=code, asset_class="equity", exchange="XSHG", timezone="Asia/Shanghai",
                contract_expiry=None, price_adjustment="split_dividend_factor",
                point_value=1.0, calendar_id="XSHG", rth_reference_calendar="XSHG",
            )
        )
        for idx, day in enumerate(sessions):
            session_id = day.strftime("%Y-%m-%d")
            times = grid.loc[grid["session_id"] == session_id, "timestamp_utc"]
            f_val = 2.0 if (has_split and idx >= 9) else 1.0
            px = 100.0 * ((1.0 + daily_ret) ** idx) / f_val
            bar_frames.append(
                pd.DataFrame(
                    dict(
                        timestamp_utc=times, instrument_id=code, frequency="5min",
                        open=px, high=px, low=px, close=px, volume=1000.0 * f_val,
                        source="SYNTHETIC", data_version="v1", factor=f_val,
                    )
                )
            )

    with duckdb.connect(str(db)) as conn:
        declare_equity_bars(conn)
        import_market_bars(conn, pd.concat(bar_frames, ignore_index=True), pd.DataFrame(meta_rows))

    al_factors = pd.DataFrame(
        np.tile([1.0, 2.0, 3.0], (len(sessions) - 1, 1)),
        index=sessions[:-1],
        columns=stocks,
    )
    with duckdb.connect(str(db), read_only=True) as conn:
        for pit in (False, True):
            factor_5m = _CloseFactor(
                conn, "mb_5m", sessions[0].strftime("%Y-%m-%d"), sessions[-1].strftime("%Y-%m-%d"),
                stock_pool=stocks, data_frequency="5m", analysis_mode="cross_sectional",
                output_frequency="1d", data_version="v1", session_calendar=calendar, pit_enabled=pit,
            )
            pricing = factor_5m.get_session_daily_pricing()
            assert pricing.attrs[PRICE_ADJUSTED_ATTR] is True
            result = AlphalensRunner(n_quantiles=3, periods=(1,), execution_lag=0).run(al_factors, pricing)
            np.testing.assert_allclose(result["ic"]["1D"].to_numpy(), 1.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("pit", [False, True])
def test_ashare_all_null_factor_raises_while_price_adjustment_none_skips(tmp_path: Path, pit: bool) -> None:
    from backtest_and_analysis.time_series.factor_bridge import session_daily_pricing
    from data_pipeline.loaders.market_bar_importer import import_market_bars
    from market_db_samples import declare_equity_bars
    from utils.factor_core.bar_bridge import _read_slot_bars
    from utils.session_calendar import SessionCalendar

    # 1. Legacy price_data_5m with all-NULL factor must fail closed on execution_panel & get_session_daily_pricing
    legacy_db = tmp_path / "all_null_legacy_5m.duckdb"
    _create_full_session_5m_split_db(legacy_db)
    with duckdb.connect(str(legacy_db)) as conn:
        conn.execute("UPDATE price_data_5m SET factor = NULL")

    with duckdb.connect(str(legacy_db), read_only=True) as conn:
        factor_legacy = _CloseFactor(
            conn, "null_legacy_5m", SPLIT_START, SPLIT_DAY, stock_pool=["S"],
            data_frequency="5m", analysis_mode="cross_sectional", output_frequency="1d",
            pit_enabled=pit,
        )
        with pytest.raises(ValueError, match="pit_factor_missing_or_invalid"):
            factor_legacy.get_price_data("close")
        with pytest.raises(ValueError, match="pit_factor_missing_or_invalid"):
            factor_legacy.calculate_forward_returns(1)
        with pytest.raises(ValueError, match="pit_factor_missing_or_invalid"):
            factor_legacy.get_session_daily_pricing()
        _, raw_grid, calendars = _read_slot_bars(factor_legacy, execution=True)
        with pytest.raises(ValueError, match="pit_factor_missing_or_invalid"):
            session_daily_pricing(raw_grid, calendars, pit_enabled=pit)

    # 2. market_bars with price_adjustment='split_dividend_factor' and all-NULL factor must fail closed
    calendar = SessionCalendar("XSHG", SPLIT_START, SPLIT_DAY)
    sessions = calendar.sessions()
    grid = calendar.bar_grid("5min", SPLIT_START, SPLIT_DAY)
    adj_db = tmp_path / "all_null_market_bars_adj.duckdb"
    bars_s0 = pd.concat([
        pd.DataFrame(dict(
            timestamp_utc=grid.loc[grid["session_id"] == day.strftime("%Y-%m-%d"), "timestamp_utc"],
            instrument_id="600000.XSHG", frequency="5min",
            open=100.0 if idx == 0 else 50.0,
            high=100.0 if idx == 0 else 50.0,
            low=100.0 if idx == 0 else 50.0,
            close=100.0 if idx == 0 else 50.0,
            volume=1000.0, source="SYNTHETIC", data_version="v1",
        ))
        for idx, day in enumerate(sessions)
    ], ignore_index=True)
    meta_s0 = pd.DataFrame([dict(
        instrument_id="600000.XSHG", asset_class="equity", exchange="XSHG",
        timezone="Asia/Shanghai", contract_expiry=None, price_adjustment="split_dividend_factor",
        point_value=1.0, calendar_id="XSHG", rth_reference_calendar="XSHG",
    )])
    with duckdb.connect(str(adj_db)) as conn:
        declare_equity_bars(conn)
        import_market_bars(conn, bars_s0, meta_s0)

    with duckdb.connect(str(adj_db), read_only=True) as conn:
        factor_mb_adj = _CloseFactor(
            conn, "null_mb_adj", SPLIT_START, SPLIT_DAY, stock_pool=["600000.XSHG"],
            data_frequency="5m", analysis_mode="cross_sectional", output_frequency="1d",
            data_version="v1", session_calendar=calendar, pit_enabled=pit,
        )
        with pytest.raises(ValueError, match="pit_factor_missing_or_invalid"):
            factor_mb_adj.get_price_data("close")
        with pytest.raises(ValueError, match="pit_factor_missing_or_invalid"):
            factor_mb_adj.get_session_daily_pricing()

    # 3. market_bars with price_adjustment='none' and all-NULL factor skips adjustment without error;
    #    mixed grid adjusts only instruments not declaring price_adjustment='none'
    mixed_db = tmp_path / "mixed_market_bars.duckdb"
    bars_split = pd.concat([
        pd.DataFrame(dict(
            timestamp_utc=grid.loc[grid["session_id"] == day.strftime("%Y-%m-%d"), "timestamp_utc"],
            instrument_id="600000.XSHG", frequency="5min",
            open=100.0 if idx == 0 else 50.0,
            high=100.0 if idx == 0 else 50.0,
            low=100.0 if idx == 0 else 50.0,
            close=100.0 if idx == 0 else 50.0,
            volume=1000.0 if idx == 0 else 2000.0,
            source="SYNTHETIC", data_version="v1",
            factor=1.0 if idx == 0 else 2.0,
        ))
        for idx, day in enumerate(sessions)
    ], ignore_index=True)
    bars_none = bars_s0.assign(instrument_id="600001.XSHG", close=20.0, open=20.0, high=20.0, low=20.0)
    meta_mixed = pd.DataFrame([
        dict(
            instrument_id="600000.XSHG", asset_class="equity", exchange="XSHG",
            timezone="Asia/Shanghai", contract_expiry=None, price_adjustment="split_dividend_factor",
            point_value=1.0, calendar_id="XSHG", rth_reference_calendar="XSHG",
        ),
        dict(
            instrument_id="600001.XSHG", asset_class="equity", exchange="XSHG",
            timezone="Asia/Shanghai", contract_expiry=None, price_adjustment="none",
            point_value=1.0, calendar_id="XSHG", rth_reference_calendar="XSHG",
        ),
    ])
    with duckdb.connect(str(mixed_db)) as conn:
        declare_equity_bars(conn)
        import_market_bars(conn, pd.concat([bars_split, bars_none], ignore_index=True), meta_mixed)

    with duckdb.connect(str(mixed_db), read_only=True) as conn:
        # Pure price_adjustment='none' stock passes with NULL factor
        factor_none = _CloseFactor(
            conn, "none_only", SPLIT_START, SPLIT_DAY, stock_pool=["600001.XSHG"],
            data_frequency="5m", analysis_mode="cross_sectional", output_frequency="1d",
            data_version="v1", session_calendar=calendar, pit_enabled=pit,
        )
        np.testing.assert_allclose(
            factor_none.get_session_daily_pricing().to_numpy(), [20.0, 20.0], rtol=0, atol=1e-12,
        )
        # Mixed grid adjusts 600000.XSHG while leaving 600001.XSHG unadjusted
        factor_mixed = _CloseFactor(
            conn, "mixed_adj", SPLIT_START, SPLIT_DAY, stock_pool=["600000.XSHG", "600001.XSHG"],
            data_frequency="5m", analysis_mode="cross_sectional", output_frequency="1d",
            data_version="v1", session_calendar=calendar, pit_enabled=pit,
        )
        mixed_pricing = factor_mixed.get_session_daily_pricing().unstack("asset")
        mixed_exec = factor_mixed.get_price_data("close")
        pd.testing.assert_frame_equal(mixed_pricing, mixed_exec, check_names=False, rtol=0, atol=1e-12)
        expected_split = [100.0, 100.0]
        np.testing.assert_allclose(mixed_pricing["600000.XSHG"].to_numpy(), expected_split, rtol=0, atol=1e-12)
        np.testing.assert_allclose(mixed_pricing["600001.XSHG"].to_numpy(), [20.0, 20.0], rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "kind",
    ["abs_close", "abs_volume", "cross_rank_close", "single_return"],
)
def test_ashare_daily_prefix_invariance_across_future_split_and_factor_mutation(
    tmp_path: Path, kind: str,
) -> None:
    """Spec-First I1: 2020-2026 daily A-share panel with 2025 split preserves t <= 2024 strictly."""
    dates = pd.to_datetime([
        "2020-01-02", "2022-06-15", "2024-12-31",
        "2025-06-16", "2026-06-15",
    ])
    rows = []
    for idx, day in enumerate(dates):
        is_future = day >= pd.Timestamp("2025-01-01")
        f_a = 2.0 if is_future else 1.0
        rows.append(("000001.XSHE", day, 100.0 * (1.05 ** idx) / f_a, 1000.0 * f_a, f_a))
        if idx == 1:
            rows.append(("000002.XSHE", day, np.nan, np.nan, np.nan))
        else:
            rows.append(("000002.XSHE", day, 80.0 * (1.03 ** idx), 2000.0, 1.0))
        rows.append(("600000.XSHG", day, 50.0 * (1.07 ** idx), 1500.0, 1.0))

    base_df = pd.DataFrame(rows, columns=["stock_code", "date", "close", "volume", "factor"])
    base_df["open"] = base_df["close"]
    base_df["high"] = base_df["close"]
    base_df["low"] = base_df["close"]
    base_df["money"] = base_df["close"] * base_df["volume"]

    class _PrefixProbeFactor(FactorBase):
        def _get_raw_data_for_factor(self):
            return self._fetch_raw_data(["close", "volume"], table_name="price_data")

        def calculate_factor(self, data):
            if kind == "abs_close":
                return data.pivot(index="date", columns="code", values="close").sort_index()
            if kind == "abs_volume":
                return data.pivot(index="date", columns="code", values="volume").sort_index()
            wide = data.pivot(index="date", columns="code", values="close").sort_index()
            if kind == "cross_rank_close":
                return wide.rank(axis=1)
            return wide.pct_change(fill_method=None)

    def _run_panel(df: pd.DataFrame, end_date: str, db_name: str) -> pd.DataFrame:
        db = tmp_path / db_name
        with duckdb.connect(str(db)) as conn:
            declare_market_db(conn, "cn_equity")
            seed_calendar(conn, "2020-01-01", "2026-12-31")
            conn.from_df(df).create("price_data_daily")
        with duckdb.connect(str(db), read_only=True) as conn:
            return _PrefixProbeFactor(conn, f"p_{kind}_{end_date}", "2020-01-02", end_date,
                                      stock_pool=["000001.XSHE", "000002.XSHE", "600000.XSHG"], pit_enabled=True).get_factor_values()

    cutoff = pd.Timestamp("2024-12-31")
    trunc_out = _run_panel(base_df.loc[base_df["date"] <= cutoff].copy(), "2024-12-31", "trunc.duckdb")
    full_out = _run_panel(base_df, "2026-06-15", "full.duckdb")
    mutated_df = base_df.copy()
    mut_mask = (mutated_df["date"] > cutoff) & mutated_df["factor"].notna()
    mutated_df.loc[mut_mask, "factor"] = mutated_df.loc[mut_mask, "factor"] * 5.0
    mutated_out = _run_panel(mutated_df, "2026-06-15", "mutated.duckdb")

    pd.testing.assert_frame_equal(full_out.loc[full_out.index <= cutoff], trunc_out, check_exact=True)
    pd.testing.assert_frame_equal(mutated_out.loc[mutated_out.index <= cutoff], trunc_out, check_exact=True)


@pytest.mark.slow
def test_ashare_5m_bar_grid_prefix_invariance_across_split_and_factor_mutation(tmp_path: Path) -> None:
    """Spec-First I1: 5m A-share bar_grid factor preserves t <= cutoff across split factor changes."""
    from utils.session_calendar import SessionCalendar

    calendar = SessionCalendar("XSHG", SPLIT_START, SPLIT_DAY)
    grid = calendar.bar_grid("5min", SPLIT_START, SPLIT_DAY)
    cutoff_utc = grid.loc[grid["session_id"] == SPLIT_START, "timestamp_utc"].max()
    rows = []
    for session_id, factor_a in ((SPLIT_START, 1.0), (SPLIT_DAY, 2.0)):
        times = (
            grid.loc[grid["session_id"] == session_id, "timestamp_utc"] + pd.Timedelta(minutes=5)
        ).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
        for step, ts in enumerate(times):
            px_a = (100.0 + 0.1 * step) / factor_a
            rows.append(("A", ts, px_a, px_a, px_a, px_a, 1000.0 * factor_a, px_a * 1000.0 * factor_a, factor_a))
            px_b = 50.0 + 0.05 * step
            rows.append(("B", ts, px_b, px_b, px_b, px_b, 2000.0, px_b * 2000.0, 1.0))

    raw_5m = pd.DataFrame(rows, columns=["stock_code", "date", "open", "high", "low", "close", "volume", "money", "factor"])

    class _FiveMinCausalFactor(FactorBase):
        def __init__(self, *args, **kwargs):
            self.seen_inputs: list[pd.DataFrame] = []
            super().__init__(*args, **kwargs)

        def calculate_factor(self, data):
            self.seen_inputs.append(data.copy())
            rolling_close = self.session_rolling(data, "close", 3, min_periods=1, within_session=False)
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=rolling_close)

    def _run_5m(df: pd.DataFrame, end_day: str, name: str, *, pit_enabled: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
        db = tmp_path / name
        with duckdb.connect(str(db)) as conn:
            declare_market_db(conn, "cn_equity")
            seed_calendar(conn, "2024-01-01", "2024-03-01")
            conn.from_df(df).create("price_data_5m")
        with duckdb.connect(str(db), read_only=True) as conn:
            f = _FiveMinCausalFactor(conn, f"5m_{end_day}_{pit_enabled}", SPLIT_START, end_day,
                                     stock_pool=["A", "B"], data_frequency="5m", analysis_mode="time_series", pit_enabled=pit_enabled)
            return f.get_factor_values(), f.seen_inputs[-1]

    trunc_5m, _ = _run_5m(raw_5m.loc[raw_5m["date"] < pd.Timestamp(SPLIT_DAY)].copy(), SPLIT_START, "5m_trunc.duckdb")
    full_5m, full_seen = _run_5m(raw_5m, SPLIT_DAY, "5m_full.duckdb")
    mut_df = raw_5m.copy()
    mut_df.loc[mut_df["date"] >= pd.Timestamp(SPLIT_DAY), "factor"] *= 3.0
    mut_5m, mut_seen = _run_5m(mut_df, SPLIT_DAY, "5m_mut.duckdb")
    unadj_5m, unadj_seen = _run_5m(raw_5m, SPLIT_DAY, "5m_unadj.duckdb", pit_enabled=False)

    pd.testing.assert_frame_equal(full_5m.loc[full_5m.index <= cutoff_utc], trunc_5m, check_exact=True)
    pd.testing.assert_frame_equal(mut_5m.loc[mut_5m.index <= cutoff_utc], trunc_5m, check_exact=True)

    # Full-window 5m signal grid must apply true backward PIT scaling anchored at f_T when pit_enabled=True.
    assert full_seen.attrs[PRICE_ADJUSTED_ATTR] is True
    assert full_seen.attrs[PRICE_SCALE_ATTR] is PriceScale.BACKWARD_PIT
    assert full_seen.attrs["pit_as_of"] == full_seen["timestamp_utc"].max() + pd.Timedelta(minutes=5)
    assert full_seen.attrs["raw_coverage_end_utc"] == full_seen["timestamp_utc"].max() <= full_seen.attrs["pit_as_of"]
    assert not unadj_seen.attrs.get(PRICE_ADJUSTED_ATTR, False)
    day2_a = full_seen["instrument_id"].eq("A") & full_seen["session_id"].eq(SPLIT_DAY)
    day1_a = full_seen["instrument_id"].eq("A") & full_seen["session_id"].eq(SPLIT_START)
    assert full_seen.loc[day2_a, "close"].iloc[0] == pytest.approx(50.0)
    assert full_seen.loc[day2_a, "volume"].iloc[0] == pytest.approx(2000.0)
    assert full_seen.loc[day1_a, "close"].iloc[0] == pytest.approx(50.0)
    assert mut_seen.loc[mut_seen["instrument_id"].eq("A") & mut_seen["session_id"].eq(SPLIT_DAY), "close"].iloc[0] == pytest.approx(50.0)
    assert mut_seen.loc[mut_seen["instrument_id"].eq("A") & mut_seen["session_id"].eq(SPLIT_START), "close"].iloc[0] == pytest.approx(100.0 / 6.0)
    assert unadj_seen.loc[day2_a, "close"].iloc[0] == pytest.approx(50.0)
    assert unadj_seen.loc[day2_a, "volume"].iloc[0] == pytest.approx(2000.0)
    assert full_5m.loc[full_5m.index > cutoff_utc, "A"].iloc[2] == pytest.approx(50.05)
    assert mut_5m.loc[mut_5m.index > cutoff_utc, "A"].iloc[2] == pytest.approx(50.05)
    assert unadj_5m.loc[unadj_5m.index > cutoff_utc, "A"].iloc[2] == pytest.approx(50.05)


@pytest.mark.parametrize("scale_k", [0.05, 0.5, 2.0, 20.0])
def test_adjustment_scale_invariance_and_idempotency(scale_k: float) -> None:
    """Spec-First I7: P'=k*P, V'=V/k with fixed money leaves dimensionless factors invariant."""
    raw = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"] * 2),
        "code": ["A"] * 4 + ["B"] * 4,
        "open": [10.0, 11.0, 5.5, 6.0, 20.0, 22.0, 24.0, 26.0],
        "high": [10.5, 11.5, 5.8, 6.2, 20.5, 22.5, 24.5, 26.5],
        "low": [9.5, 10.5, 5.2, 5.8, 19.5, 21.5, 23.5, 25.5],
        "close": [10.0, 11.0, 5.5, 6.0, 20.0, 22.0, 24.0, 26.0],
        "volume": [100.0, 120.0, 240.0, 260.0, 300.0, 330.0, 360.0, 390.0],
        "money": [1000.0, 1320.0, 1320.0, 1560.0, 6000.0, 7260.0, 8640.0, 10140.0],
        "factor": [1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0],
    })
    scaled = raw.copy()
    for col in ("open", "high", "low", "close"):
        scaled[col] = scaled[col] * scale_k
    scaled["volume"] = scaled["volume"] / scale_k

    def _dimensionless(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        adj = adjust_prices_by_factor(df, require_factor=True)
        assert adjust_prices_by_factor(adj, require_factor=True) is adj
        assert apply_pit_adjustment(adj) is adj
        close_wide = adj.pivot(index="date", columns="code", values="close").sort_index()
        vol_wide = adj.pivot(index="date", columns="code", values="volume").sort_index()
        ret = close_wide.pct_change(fill_method=None)
        ma_ratio = close_wide / close_wide.rolling(2).mean()
        vol_ratio = vol_wide / vol_wide.rolling(2).mean()
        return ret, ma_ratio, vol_ratio

    base_out = _dimensionless(raw)
    scaled_out = _dimensionless(scaled)
    for left, right in zip(base_out, scaled_out):
        pd.testing.assert_frame_equal(left, right, check_exact=False, rtol=0, atol=1e-12)

    # Shifting baseline factor multiplier preserves dimensionless factors and money invariance.
    shifted_factor = raw.copy()
    shifted_factor["factor"] = shifted_factor["factor"] * scale_k
    shifted_out = _dimensionless(shifted_factor)
    for left, right in zip(base_out, shifted_out):
        pd.testing.assert_frame_equal(left, right, check_exact=False, rtol=0, atol=1e-12)

    # Money-only frame retains invalid-factor fail-closed validation without rescaling money.
    money_only = raw[["date", "code", "money", "factor"]].copy()
    money_adj = adjust_prices_by_factor(money_only, require_factor=True)
    pd.testing.assert_series_equal(money_adj["money"], money_only["money"], check_exact=True)
    money_bad = money_only.copy()
    money_bad.loc[0, "factor"] = -1.0
    with pytest.raises(ValueError, match="pit_factor_missing_or_invalid"):
        adjust_prices_by_factor(money_bad, require_factor=True)


def test_factor_only_and_aux_factor_validation_fail_closed(tmp_path: Path) -> None:
    """Factor columns must fail closed even on factor-only and aux+factor panels without OHLCV/money."""
    base_dates = pd.to_datetime(["2024-01-02", "2024-01-03"])

    # Factor-free aux and pre-adjusted frames continue passing through unchanged.
    aux_free = pd.DataFrame({"date": base_dates, "code": ["A", "A"], "aux_val": [1.5, 2.5]})
    assert adjust_prices_by_factor(aux_free, require_factor=True) is aux_free

    pre_adj = pd.DataFrame({"date": base_dates, "code": ["A", "A"], "factor": [0.0, 1.0]})
    pre_adj.attrs[PRICE_ADJUSTED_ATTR] = True
    assert adjust_prices_by_factor(pre_adj, require_factor=True) is pre_adj

    # Valid factor-only and aux+factor frames succeed without altering aux columns.
    valid_aux = pd.DataFrame({"date": base_dates, "code": ["A", "A"], "aux_val": [1.5, 2.5], "factor": [1.0, 2.0]})
    adj_aux = adjust_prices_by_factor(valid_aux, require_factor=True)
    pd.testing.assert_series_equal(adj_aux["aux_val"], valid_aux["aux_val"], check_exact=True)
    valid_factor = pd.DataFrame({"date": base_dates, "code": ["A", "A"], "factor": [1.0, 2.0]})
    assert adjust_prices_by_factor(valid_factor, require_factor=True)["factor"].tolist() == [1.0, 2.0]

    for bad_factor in (None, 0.0, -1.0, float("inf")):
        for cols in (
            {"date": base_dates, "code": ["A", "A"], "factor": [bad_factor, 1.0]},
            {"date": base_dates, "code": ["A", "A"], "aux_val": [1.5, 2.5], "factor": [bad_factor, 1.0]},
        ):
            with pytest.raises(ValueError, match="pit_factor_missing_or_invalid"):
                adjust_prices_by_factor(pd.DataFrame(cols), require_factor=True)

    # Public FactorBase path projecting only factor from DuckDB must also fail closed on bad factors.
    class _FactorOnlyProbe(FactorBase):
        def _get_raw_data_for_factor(self):
            return self._fetch_raw_data(["factor"], table_name="price_data_daily")

        def calculate_factor(self, data):
            return data.pivot(index="date", columns="code", values="factor").sort_index()

    db = tmp_path / "factor_only_validation.duckdb"
    _create_split_db(db)
    with duckdb.connect(str(db), read_only=True) as conn:
        ok_factor = _FactorOnlyProbe(conn, "factor_only_ok", SPLIT_START, SPLIT_DAY, stock_pool=["S"], pit_enabled=True)
        assert ok_factor.get_factor_values()["S"].tolist() == [1.0, 2.0]

    for bad_factor in (None, 0.0, -1.0, float("inf")):
        with duckdb.connect(str(db)) as conn:
            conn.execute("UPDATE price_data_daily SET factor = ? WHERE stock_code = 'S' AND date = ?", [bad_factor, pd.Timestamp(SPLIT_START)])
        with duckdb.connect(str(db), read_only=True) as conn:
            bad_probe = _FactorOnlyProbe(conn, "factor_only_bad", SPLIT_START, SPLIT_DAY, stock_pool=["S"], pit_enabled=True)
            with pytest.raises(ValueError, match="pit_factor_missing_or_invalid"):
                bad_probe.get_factor_values()


@pytest.mark.parametrize("factor", [0.2, 1.0, 2.0, 10.0, 100.0])
def test_daily_evaluation_slot_tradability_adjustment_scale_invariance(tmp_path: Path, factor: float) -> None:
    """Spec-First I7/I2 (C1-C4): daily_evaluation_slot + UnifiedReturnLabeler is factor-invariant."""
    from backtest_and_analysis.evaluation import UnifiedReturnLabeler

    db = tmp_path / f"eval_tradability_{factor}.duckdb"
    days = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"]
    rows = [
        # day 0->1: normal -> normal (valid, +5%)
        ("A", days[0], 10.0, 10.5, 9.5, 10.0, 1000.0, 10000.0, factor, False, 11.0, 9.0),
        ("A", days[1], 10.5, 11.0, 10.0, 10.5, 1000.0, 10500.0, factor, False, 11.55, 9.45),
        # day 2: limit-up (entry_not_tradable on buy, valid exit on sell)
        ("A", days[2], 11.0, 11.0, 10.5, 11.0, 1000.0, 11000.0, factor, False, 11.0, 9.0),
        # day 3: limit-down (exit_not_tradable on sell, valid entry on buy)
        ("A", days[3], 9.0, 9.5, 9.0, 9.0, 1000.0, 9000.0, factor, False, 11.0, 9.0),
        # day 4: paused (entry_not_tradable / exit_not_tradable)
        ("A", days[4], 10.0, 10.0, 10.0, 10.0, 0.0, 0.0, factor, True, 11.0, 9.0),
        # day 5: normal (reachable from day 3 buy since day 3 sell was blocked, day 3->4 paused)
        ("A", days[5], 9.9, 10.2, 9.7, 9.9, 1000.0, 9900.0, factor, False, 11.0, 9.0),
    ]
    frame = pd.DataFrame(
        rows,
        columns=["stock_code", "date", "open", "high", "low", "close", "volume", "money", "factor",
                 "paused", "high_limit", "low_limit"],
    )
    frame["date"] = pd.to_datetime(frame["date"])
    with duckdb.connect(str(db)) as conn:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2024-01-01", "2024-02-01")
        conn.from_df(frame).create("price_data_daily")

    fetcher = PriceFetcher(db, "price_data_daily")
    try:
        pricing = fetcher.fetch(["A"], days[0], days[-1], future_periods=0)
        slot_cfg = daily_slot_config(start=days[0], end=days[-1])
        eval_slot = fetcher.daily_evaluation_slot(pricing, slot_cfg)
        labels = UnifiedReturnLabeler.from_slot(eval_slot, apply_tradability_mask=True).label(
            ["A"], "1d", start_date=days[0], end_date=days[-1], horizons=(1,), entry_offset_bars=0,
        )
        assert labels.exclusion_reason.tolist() == [
            None,                  # day0 -> day1: normal -> normal
            None,                  # day1 -> day2: normal -> limit-up (sell allowed)
            "entry_not_tradable",  # day2 -> day3: limit-up entry blocked
            "exit_not_tradable",   # day3 -> day4: limit-down entry ok, paused exit blocked
            "entry_not_tradable",  # day4 -> day5: paused entry blocked
            "insufficient_history",
        ]
        valid = labels.loc[labels.status.eq("valid")].set_index("signal_session_id")["forward_return"]
        assert valid[days[0]] == pytest.approx(10.5 / 10.0 - 1.0, abs=1e-12)
        assert valid[days[1]] == pytest.approx(11.0 / 10.5 - 1.0, abs=1e-12)

        # Invalid/missing pricing overrides (NaN, 0, -1, dropped date) must not be masked by DB raw prices.
        for bad_val in (np.nan, 0.0, -1.0):
            mut_pricing = pricing.copy()
            mut_pricing.loc[("A", pd.Timestamp(days[1]))] = bad_val
            mut_slot = fetcher.daily_evaluation_slot(mut_pricing, slot_cfg)
            mut_labels = UnifiedReturnLabeler.from_slot(mut_slot, apply_tradability_mask=True).label(
                ["A"], "1d", start_date=days[0], end_date=days[1], horizons=(1,), entry_offset_bars=0,
            )
            assert mut_labels.iloc[0].exclusion_reason == "invalid_price"
            bars = mut_slot.bar_feed.read_execution_bars(
                ["A"],
                mut_slot.bar_feed._frequency("1d"),
                start_utc=pd.Timestamp(f"{days[0]} 07:00Z"),
                end_utc=pd.Timestamp(f"{days[1]} 07:00Z"),
            )
            assert mut_slot.microstructure.tradability_mask(bars.assign(side="sell"), instrument_id="A").tolist() == [True, False]

        dropped_slot = fetcher.daily_evaluation_slot(pricing.drop(index=("A", pd.Timestamp(days[1]))), slot_cfg)
        dropped_labels = UnifiedReturnLabeler.from_slot(dropped_slot, apply_tradability_mask=True).label(
            ["A"], "1d", start_date=days[0], end_date=days[2], horizons=(1,), entry_offset_bars=0,
        )
        assert dropped_labels.iloc[0].exclusion_reason == "missing_bar"
    finally:
        fetcher.close()


def test_daily_evaluation_slot_vs_ashare_bar_feed_tradability_parity(tmp_path: Path) -> None:
    """Spec-First C6: AShareBarFeed and PriceFetcher.daily_evaluation_slot agree across splits."""
    from backtest_and_analysis.evaluation import UnifiedReturnLabeler

    db = tmp_path / "dual_path_parity.duckdb"
    days = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]
    # Stock S undergoes 1-for-2 split on day 2 (factor 1.0 -> 2.0), plus limit-up and limit-down days.
    rows = [
        ("S", days[0], 10.0, 10.5, 9.5, 10.0, 1000.0, 10000.0, 1.0, False, 11.0, 9.0),
        ("S", days[1], 10.2, 10.6, 9.8, 10.2, 1000.0, 10200.0, 1.0, False, 11.22, 9.18),
        ("S", days[2], 5.5, 5.5, 5.2, 5.5, 2000.0, 11000.0, 2.0, False, 5.5, 4.5),     # limit-up after split
        ("S", days[3], 5.0, 5.2, 5.0, 5.0, 2000.0, 10000.0, 2.0, False, 6.05, 4.95),   # normal after split
        ("S", days[4], 4.5, 4.8, 4.5, 4.5, 2000.0, 9000.0, 2.0, False, 5.5, 4.5),     # limit-down after split
    ]
    frame = pd.DataFrame(
        rows,
        columns=["stock_code", "date", "open", "high", "low", "close", "volume", "money", "factor",
                 "paused", "high_limit", "low_limit"],
    )
    frame["date"] = pd.to_datetime(frame["date"])
    with duckdb.connect(str(db)) as conn:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2024-01-01", "2024-02-01")
        conn.from_df(frame).create("price_data_daily")

    with duckdb.connect(str(db), read_only=True) as conn:
        native_slot = build_jq_ashare_local(conn, start=days[0], end=days[-1])
        native_labels = UnifiedReturnLabeler.from_slot(native_slot, apply_tradability_mask=True).label(
            ["S"], "1d", start_date=days[0], end_date=days[-1], horizons=(1,), entry_offset_bars=0,
        )

    fetcher = PriceFetcher(db, "price_data_daily")
    try:
        pricing = fetcher.fetch(["S"], days[0], days[-1], future_periods=0)
        eval_slot = fetcher.daily_evaluation_slot(pricing, daily_slot_config(start=days[0], end=days[-1]))
        eval_labels = UnifiedReturnLabeler.from_slot(eval_slot, apply_tradability_mask=True).label(
            ["S"], "1d", start_date=days[0], end_date=days[-1], horizons=(1,), entry_offset_bars=0,
        )
    finally:
        fetcher.close()

    pd.testing.assert_series_equal(native_labels["status"], eval_labels["status"], check_exact=True)
    pd.testing.assert_series_equal(
        native_labels["exclusion_reason"], eval_labels["exclusion_reason"], check_exact=True
    )
    np.testing.assert_allclose(
        native_labels["forward_return"].to_numpy(),
        eval_labels["forward_return"].to_numpy(),
        rtol=0, atol=1e-12, equal_nan=True,
    )
    assert eval_labels.exclusion_reason.tolist() == [
        None,                  # day0 -> day1
        None,                  # day1 -> day2 (limit-up exit ok)
        "entry_not_tradable",  # day2 limit-up entry blocked
        "exit_not_tradable",   # day3 -> day4 limit-down exit blocked
        "insufficient_history",
    ]


@pytest.mark.parametrize(
    ("scale", "legacy_mode"),
    [
        (PriceScale.RAW, "unadjusted"),
        (PriceScale.FORWARD_FACTOR, "factor_multiplied"),
        (PriceScale.BACKWARD_PIT, "pit_factor_end"),
        (PriceScale.ROLL_BACK_ADJUSTED, "roll_back_adjusted"),
    ],
)
def test_price_scale_views_and_require_guard(scale: PriceScale, legacy_mode: str) -> None:
    """TD-01: explicit PriceScale, legacy attr bridging, SignalView/ExecutionView, and fail-closed guards."""
    frame = pd.DataFrame({"date": pd.to_datetime([SPLIT_START, SPLIT_DAY]), "code": ["A", "A"], "close": [10.0, 11.0]})

    # Untagged frames fail closed on require_price_scale, ExecutionView(), and View.from_frame.
    assert resolve_price_scale(frame) is None
    with pytest.raises(TypeError):
        ExecutionView(frame)  # type: ignore[call-arg]
    with pytest.raises(PriceScaleError, match="Missing explicit price_scale"):
        require_price_scale(frame, PriceScale.RAW)
    with pytest.raises(PriceScaleError, match="Missing explicit price_scale"):
        ExecutionView.from_frame(frame)
    with pytest.raises(PriceScaleError, match="Missing explicit price_scale"):
        SignalView.from_frame(frame)

    # Gate 1 B2: In-place re-tagging of a view's frame after view creation must fail closed on resolve/require.
    mutated = pd.DataFrame({"close": [10.0], "factor": [3.5]})
    tag_price_scale(mutated, PriceScale.RAW)
    exec_mut_view = ExecutionView(mutated, PriceScale.RAW)
    mutated.loc[:, "close"] *= 3.5
    tag_price_scale(mutated, PriceScale.FORWARD_FACTOR)
    with pytest.raises(PriceScaleError, match="conflicts with frame scale"):
        resolve_price_scale(exec_mut_view)
    with pytest.raises(PriceScaleError, match="conflicts with frame scale"):
        require_price_scale(exec_mut_view, PriceScale.RAW)

    tagged = tag_price_scale(frame.copy(), scale)
    assert tagged.attrs[PRICE_SCALE_ATTR] is scale
    assert tagged.attrs[PRICE_ADJUSTED_ATTR] is scale.is_adjusted
    assert tagged.attrs[PRICE_ADJUSTMENT_MODE_ATTR] == legacy_mode
    assert resolve_price_scale(tagged) is scale
    assert require_price_scale(tagged, scale) is scale

    sig_view = SignalView.from_frame(tagged)
    assert sig_view.scale is scale
    assert resolve_price_scale(sig_view) is scale

    if scale is PriceScale.RAW:
        exec_view = ExecutionView.from_frame(tagged)
        assert exec_view.scale is PriceScale.RAW
        assert resolve_price_scale(exec_view) is PriceScale.RAW
    else:
        with pytest.raises(PriceScaleError, match="Price scale mismatch"):
            require_price_scale(tagged, PriceScale.RAW)
        with pytest.raises(PriceScaleError, match="Price scale mismatch"):
            ExecutionView.from_frame(tagged)
        with pytest.raises(PriceScaleError, match="conflicts with frame scale"):
            ExecutionView(tagged, PriceScale.RAW)
        with pytest.raises(PriceScaleError, match="requires raw price scale"):
            ExecutionView(tagged, scale)

    # Contradictory metadata fails closed rather than guessing.
    contradiction = tagged.copy()
    contradiction.attrs[PRICE_ADJUSTED_ATTR] = not scale.is_adjusted
    with pytest.raises(PriceScaleError, match="Conflicting"):
        resolve_price_scale(contradiction)

    # Legacy mode-only frames resolve cleanly to PriceScale.
    legacy_only = frame.copy()
    legacy_only.attrs[PRICE_ADJUSTMENT_MODE_ATTR] = legacy_mode
    assert resolve_price_scale(legacy_only) is scale


@pytest.mark.parametrize("scale_k", [0.05, 0.5, 3.7, 25.0])
def test_price_scale_c1_c3_c4_invariants(scale_k: float) -> None:
    """Spec-First C1/C3/C4: I7 scaling invariance, idempotency, and I1 causal prefix."""
    raw = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]),
        "code": ["A", "A", "A", "A"],
        "open": [10.0, 5.5, 6.0, 6.2],
        "high": [10.5, 5.8, 6.3, 6.5],
        "low": [9.5, 5.2, 5.8, 6.0],
        "close": [10.0, 5.5, 6.0, 6.2],
        "volume": [100.0, 200.0, 220.0, 240.0],
        "money": [1000.0, 1100.0, 1320.0, 1488.0],
        "factor": [1.0, 2.0, 2.0, 2.0],
    })
    scaled = raw.copy()
    for col in ("open", "high", "low", "close"):
        scaled[col] = scaled[col] * scale_k
    scaled["volume"] = scaled["volume"] / scale_k

    # C1 (I7): SignalView dimensionless outputs & money are invariant under P' = k*P, V' = V/k.
    def _signal_outputs(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
        adj = adjust_prices_by_factor(df, require_factor=True)
        view = SignalView.from_frame(adj, expected=PriceScale.FORWARD_FACTOR)
        f = view.frame
        return (
            f["close"].pct_change(),
            f["close"] / f["close"].rolling(2).mean(),
            f["volume"] / f["volume"].rolling(2).mean(),
            f["money"],
        )

    for left, right in zip(_signal_outputs(raw), _signal_outputs(scaled)):
        pd.testing.assert_series_equal(left, right, check_exact=False, rtol=0, atol=1e-12)

    # C3 (I7): Explicit PriceScale prevents double adjustment across adjust_prices_by_factor / grid helper.
    adj_once = adjust_prices_by_factor(raw, require_factor=True)
    assert resolve_price_scale(adj_once) is PriceScale.FORWARD_FACTOR
    assert adjust_prices_by_factor(adj_once, require_factor=True) is adj_once
    assert adjust_execution_grid_prices(adj_once, price_type="close", pit_enabled=True) is adj_once

    # Even with PRICE_ADJUSTED_ATTR omitted, explicit PRICE_SCALE_ATTR blocks double multiplication.
    scale_only = adj_once.copy()
    scale_only.attrs = {PRICE_SCALE_ATTR: PriceScale.FORWARD_FACTOR}
    assert adjust_prices_by_factor(scale_only, require_factor=True) is scale_only
    assert adjust_execution_grid_prices(scale_only, price_type="close", pit_enabled=True) is scale_only
    assert collect_adjustment_attrs([adj_once, scale_only])[PRICE_SCALE_ATTR] is PriceScale.FORWARD_FACTOR

    # C4 (I1): Truncating [t0, T1] vs perturbing t > T1 factor/price preserves t <= T1 identically.
    cutoff = pd.Timestamp("2024-01-03")
    truncated = adjust_prices_by_factor(raw.loc[raw["date"] <= cutoff].copy(), require_factor=True)
    perturbed = raw.copy()
    perturbed.loc[perturbed["date"] > cutoff, "factor"] = 1e4
    perturbed.loc[perturbed["date"] > cutoff, "close"] = np.nan
    perturbed_adj = adjust_prices_by_factor(perturbed, require_factor=True)
    pd.testing.assert_frame_equal(
        truncated,
        perturbed_adj.loc[perturbed_adj["date"] <= cutoff].reset_index(drop=True),
        check_exact=True,
    )


@pytest.mark.parametrize(
    ("scale_a", "scale_b"),
    [
        (PriceScale.FORWARD_FACTOR, PriceScale.BACKWARD_PIT),
        (PriceScale.FORWARD_FACTOR, PriceScale.RAW),
    ],
)
def test_collect_mixed_adjusted_scales_does_not_double_adjust(scale_a: PriceScale, scale_b: PriceScale) -> None:
    """Gate 1 B3: mixed adjusted scales fail closed instead of stripping scale protection."""
    a = tag_price_scale(pd.DataFrame({"instrument_id": ["A"], "close": [35.0], "factor": [3.5]}), scale_a)
    b = tag_price_scale(pd.DataFrame({"instrument_id": ["B"], "close": [10.0], "factor": [2.0]}), scale_b)
    grid = pd.concat([a, b], ignore_index=True)
    with pytest.raises(PriceScaleError, match="conflicting adjusted price scales"):
        grid.attrs = collect_adjustment_attrs([a, b])
        adjust_execution_grid_prices(grid, price_type="close", pit_enabled=True)


@pytest.mark.parametrize(
    "adjusted_scale",
    [
        PriceScale.FORWARD_FACTOR,
        PriceScale.BACKWARD_PIT,
        PriceScale.ROLL_BACK_ADJUSTED,
        "FORWARD_FACTOR",
    ],
)
def test_pit_adjustment_price_scale_idempotency_sync_and_cloud_isolation(adjusted_scale: object) -> None:
    """C2/C3/C4 (I7): apply_pit_adjustment respects PriceScale, syncs backward_pit, and stays cloud-safe."""
    import ast
    from utils.pit import PRICE_SCALE_ATTR as PIT_PRICE_SCALE_ATTR

    assert PIT_PRICE_SCALE_ATTR == PRICE_SCALE_ATTR

    base = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-05", "2026-01-06"]),
            "code": ["A", "A"],
            "close": [10.0, 20.0],
            "volume": [100.0, 200.0],
            "factor": [1.0, 2.0],
        }
    )

    # Idempotent on explicit adjusted PriceScale without legacy price_adjusted attr.
    pre_scaled = base.copy()
    pre_scaled.attrs = {PRICE_SCALE_ATTR: adjusted_scale}
    assert apply_pit_adjustment(pre_scaled) is pre_scaled
    assert pre_scaled["close"].tolist() == [10.0, 20.0]

    # C2: RAW frame adjusted by apply_pit_adjustment syncs price_scale='backward_pit' cleanly.
    raw_tagged = base.copy()
    raw_tagged.attrs = {PRICE_SCALE_ATTR: PriceScale.RAW}
    pit_out = apply_pit_adjustment(raw_tagged)
    assert pit_out.attrs[PRICE_ADJUSTED_ATTR] is True
    assert pit_out.attrs[PRICE_ADJUSTMENT_MODE_ATTR] == "pit_factor_end"
    assert pit_out.attrs[PRICE_SCALE_ATTR] == PriceScale.BACKWARD_PIT.value
    assert resolve_price_scale(pit_out) is PriceScale.BACKWARD_PIT
    assert pit_out["close"].tolist() == [5.0, 20.0]
    assert apply_pit_adjustment(pit_out) is pit_out

    # C3: Conflicting or unknown PriceScale metadata fails closed (including empty frames).
    for bad_attrs in (
        {PRICE_SCALE_ATTR: PriceScale.RAW, PRICE_ADJUSTED_ATTR: True},
        {PRICE_SCALE_ATTR: PriceScale.FORWARD_FACTOR, PRICE_ADJUSTED_ATTR: False},
        {PRICE_SCALE_ATTR: PriceScale.RAW, PRICE_ADJUSTMENT_MODE_ATTR: "pit_factor_end"},
        {PRICE_SCALE_ATTR: "unknown_scale"},
        {PRICE_SCALE_ATTR: 123},
    ):
        for frame in (base.copy(), base.iloc[:0].copy()):
            frame.attrs = dict(bad_attrs)
            with pytest.raises(PriceScaleError):
                apply_pit_adjustment(frame)

    # C4: utils/pit.py has zero imports of utils.price_adjustment (or any utils module) for JQ cloud bundling.
    pit_tree = ast.parse((Path(__file__).resolve().parents[1] / "utils" / "pit.py").read_text(encoding="utf-8"))
    for node in ast.walk(pit_tree):
        if isinstance(node, ast.Import):
            assert all(not alias.name.startswith("utils") for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("utils")


def test_ashare_true_pit_ce1_ce2_ce3_ce4_ce6_contracts() -> None:
    """Spec-First CE-1..CE-4 & CE-6: true f_T anchor, baseline invariance, suspension, long lookback, cross-entry parity."""
    from utils.pit import ADJUSTABLE_PRICE_FIELDS

    dates = pd.bdate_range("2024-01-02", periods=10)
    raw_df = pd.DataFrame([
        {"date": d, "code": c, "open": (px := bp / fv) * 0.99, "high": px * 1.02, "low": px * 0.98, "close": px,
         "pre_close": px * 0.995, "avg": px * 1.005, "high_limit": px * 1.1, "low_limit": px * 0.9,
         "volume": (vol := bv * fv), "money": px * vol, "factor": fv}
        for idx, d in enumerate(dates)
        for c, fv, bp, bv in (("A", 2.0 if idx >= 5 else 1.0, 20.0 + idx, 1000.0), ("B", 3.0 if idx >= 7 else 1.5, 40.0 + 0.5 * idx, 500.0))
    ])
    raw_snap = raw_df.copy(deep=True)
    class _NonI7MaDiffFactor(FactorBase):
        def __init__(self, *args, source_df: pd.DataFrame, record_slices: list | None = None, **kwargs):
            self._source_df, self._record_slices = source_df, record_slices; super().__init__(*args, **kwargs)
        def _get_raw_data_for_factor(self): return self._source_df.copy()
        def calculate_factor(self, data):
            if self._record_slices is not None: self._record_slices.append(data.copy(deep=True))
            w = data.pivot(index="date", columns="code", values="close").sort_index()
            return w.rolling(3, min_periods=3).mean() - w

    seen_slices: list[pd.DataFrame] = []
    mk = lambda name, end, df, **kw: _NonI7MaDiffFactor(None, name, kw.pop("start", "2024-01-02"), end, stock_pool=["A", "B"], data_bindings={}, pit_enabled=True, source_df=df, **kw)
    base_factor = mk("ce1_base", "2024-01-15", raw_df, record_slices=seen_slices)
    base_out = base_factor.get_factor_values()
    pd.testing.assert_frame_equal(raw_df, raw_snap, check_exact=True)
    assert len(seen_slices) == len(dates)
    for target_day, slc in zip(dates, seen_slices):
        assert slc.attrs.get("pit_as_of") == target_day and resolve_price_scale(slc) is PriceScale.BACKWARD_PIT and (slc["date"] <= target_day).all()
        raw_sub = raw_df.loc[raw_df["date"] <= target_day].sort_values(["code", "date"]).reset_index(drop=True)
        ratio = raw_sub["factor"] / raw_sub.groupby("code")["factor"].transform("last")
        slc_s = slc.sort_values(["code", "date"]).reset_index(drop=True)
        for field in ADJUSTABLE_PRICE_FIELDS: np.testing.assert_allclose(slc_s[field], raw_sub[field] * ratio, rtol=0, atol=1e-12)
        np.testing.assert_allclose(slc_s["volume"], raw_sub["volume"] / ratio, rtol=0, atol=1e-12)
        np.testing.assert_allclose(slc_s["money"], raw_sub["money"], rtol=0, atol=1e-12)
        at_t = slc_s["date"] == target_day
        np.testing.assert_allclose(slc_s.loc[at_t, "close"], raw_sub.loc[at_t, "close"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(slc_s.loc[at_t, "volume"], raw_sub.loc[at_t, "volume"], rtol=0, atol=1e-12)

    shifted_df = raw_df.copy(); shifted_df.loc[shifted_df["code"] == "A", "factor"] *= 0.13; shifted_df.loc[shifted_df["code"] == "B", "factor"] *= 7.4
    pd.testing.assert_frame_equal(base_out, mk("ce1_sh", "2024-01-15", shifted_df).get_factor_values(), check_exact=False, rtol=1e-10, atol=1e-10)
    pd.testing.assert_frame_equal(base_factor.get_factor_values_unfiltered(), base_out, check_exact=True)
    rebal_out = mk("ce6_rb", "2024-01-15", raw_df, start="2024-01-05", use_dynamic_pool=True, stock_pools_by_period={"2024-01-05": ["A", "B"], "2024-01-10": ["A", "B"]})._get_factor_values_by_rebalance_pool(3, False)
    pd.testing.assert_frame_equal(rebal_out, base_out.loc[rebal_out.index], check_exact=True)

    t1 = dates[5]
    trunc_out = mk("ce2_tr", t1.strftime("%Y-%m-%d"), raw_df.loc[raw_df["date"] <= t1].copy()).get_factor_values()
    mut_df = raw_df.copy(); mut_df.loc[mut_df["date"] > t1, ["factor", "close"]] *= [2.0, 0.5]
    pd.testing.assert_frame_equal(base_out.loc[base_out.index <= t1], trunc_out, check_exact=True)
    pd.testing.assert_frame_equal(mk("ce2_mu", "2024-01-15", mut_df).get_factor_values().loc[:t1], trunc_out, check_exact=True)

    d3 = pd.bdate_range("2024-02-01", periods=5)
    ce3_df = pd.DataFrame([("A", d3[0], 10.0, 100.0, 1.0), ("A", d3[1], 12.0, 100.0, 1.0), ("A", d3[4], 7.0, 200.0, 2.0)] + [("B", d, 20.0 + i, 500.0, 1.0) for i, d in enumerate(d3)], columns=["code", "date", "close", "volume", "factor"])
    s3: list[pd.DataFrame] = []
    out3 = mk("ce3", d3[-1].strftime("%Y-%m-%d"), ce3_df, start="2024-02-01", record_slices=s3).get_factor_values()
    t_slc = next(s for s in s3 if s.attrs["pit_as_of"] == d3[3])
    assert t_slc.loc[t_slc["code"] == "A", "close"].tolist() == [10.0, 12.0] and np.isnan(out3.loc[d3[3], "A"])
    bad3 = ce3_df.copy(); bad3.loc[0, "factor"] = -1.0
    with pytest.raises(ValueError, match="pit_factor_missing_or_invalid"): mk("ce3_bad", d3[-1].strftime("%Y-%m-%d"), bad3, start="2024-02-01").get_factor_values()

    d4 = pd.bdate_range("2023-01-02", periods=160)
    df4 = pd.DataFrame([{"date": d, "code": "A", "close": (100.0 + i) / (2.0 if i >= 80 else 1.0), "factor": 2.0 if i >= 80 else 1.0} for i, d in enumerate(d4)])
    class _LongMaFactor(FactorBase):
        def __init__(self, *args, lengths: list | None = None, **kwargs):
            self._lengths = lengths; super().__init__(*args, **kwargs)
        def _get_raw_data_for_factor(self): return df4.copy()
        def calculate_factor(self, data):
            if self._lengths is not None: self._lengths.append(len(data))
            return data.pivot(index="date", columns="code", values="close").sort_index().rolling(140, min_periods=140).mean()
    assert _LongMaFactor(None, "ce4_full", "2023-01-02", d4[-1].strftime("%Y-%m-%d"), stock_pool=["A"], data_bindings={}, pit_enabled=True, pit_window=None).get_factor_values().loc[d4[-1], "A"] == pytest.approx(np.mean([(100.0 + i) / 2.0 for i in range(20, 160)]), abs=1e-10)
    win_lens: list[int] = []
    _LongMaFactor(None, "ce4_w5", "2023-01-02", d4[-1].strftime("%Y-%m-%d"), stock_pool=["A"], data_bindings={}, pit_enabled=True, pit_window=5, lengths=win_lens).get_factor_values()
    assert max(win_lens) == 5
    for bad_w in (0, -3, True, False, 2.5, "5"):
        with pytest.raises(ValueError, match="pit_window must be a positive integer"):
            _LongMaFactor(None, "ce4_bw", "2023-01-02", d4[-1].strftime("%Y-%m-%d"), stock_pool=["A"], data_bindings={}, pit_enabled=True, pit_window=bad_w).get_factor_values()


def test_pit_panel_context_and_none_equity_bar_isolation() -> None:
    """B3 & B4: panel last_raw_data isolates future, none-adj equity bar replays cutoffs, missing factor fails closed."""
    from data_pipeline.loaders.market_bar_importer import import_market_bars
    from market_db_samples import declare_equity_bars
    from utils.session_calendar import SessionCalendar

    d4 = pd.bdate_range("2024-01-02", periods=4)
    raw = pd.DataFrame({"date": d4, "code": "A", "close": [10., 12., 7., 8.], "factor": [1., 1., 2., 2.]})
    class PanelCtx(FactorBase):
        def _get_raw_data_for_factor(self): return self.raw.copy()
        def calculate_factor(self, x):
            w = x.pivot(index="date", columns="code", values="close")
            return w * 0 + self.last_raw_data["close"].iloc[-1]
    fc = PanelCtx(None, "ctx", "2024-01-02", "2024-01-05", stock_pool=["A"], data_bindings={}, pit_enabled=True)
    fc.raw = raw; full = fc.get_factor_values(); fc.raw = raw.iloc[:2]
    pd.testing.assert_frame_equal(full.loc[:d4[1]], fc.get_factor_values())

    day, code = "2024-01-02", "600001.XSHG"
    cal = SessionCalendar("XSHG", day, day)
    t = cal.bar_grid("5min", day, day).timestamp_utc.iloc[:3]
    px = [10., 11., 12.]
    bars = pd.DataFrame(dict(timestamp_utc=t, instrument_id=code, frequency="5min", open=px, high=px, low=px, close=px, volume=1000., source="SYNTHETIC", data_version="v1"))
    meta = pd.DataFrame([dict(instrument_id=code, asset_class="equity", exchange="XSHG", timezone="Asia/Shanghai", contract_expiry=None, price_adjustment="none", point_value=1., calendar_id="XSHG", rth_reference_calendar="XSHG")])
    class BarLast(FactorBase):
        def calculate_factor(self, d):
            return d[["timestamp_utc", "instrument_id"]].assign(factor_value=d.groupby("instrument_id").close.transform("last"))
    with duckdb.connect(":memory:") as conn:
        declare_equity_bars(conn); import_market_bars(conn, bars, meta)
        fb = BarLast(conn, "none", day, day, stock_pool=[code], data_frequency="5m", analysis_mode="time_series", data_version="v1", session_calendar=cal, pit_enabled=True)
        assert fb.get_factor_values().loc[t.iloc[0], code] == 10. and not fb.market_bars.attrs.get("price_adjusted")
        conn.execute("UPDATE instrument_metadata SET price_adjustment='split_dividend_factor'")
        with pytest.raises(ValueError, match="pit_factor_"):
            BarLast(conn, "req", day, day, stock_pool=[code], data_frequency="5m", analysis_mode="time_series", data_version="v1", session_calendar=cal, pit_enabled=True).get_factor_values()


def test_pit_coverage_cross_suspension_is_prefix_invariant() -> None:
    d = pd.bdate_range("2024-01-02", periods=4)
    raw = pd.DataFrame({"date": [d[0], d[3], *d], "code": ["A", "A"] + ["B"] * 4,
        "close": [10., 7., 20., 21., 22., 23.], "factor": [1., 2., 1., 1., 1., 1.]})
    def stamp(x):
        x = x.copy()
        by_inst = {k: (g.date.min(), g.date.max()) for k, g in x.groupby("code")}
        x.attrs["raw_coverage_by_instrument"] = by_inst
        x.attrs["raw_coverage_by_key"] = {(k, "1d"): v for k, v in by_inst.items()}
        x.attrs["raw_coverage_start_utc"] = x.date.min()
        x.attrs["raw_coverage_end_utc"] = x.date.max()
        return x
    class F(FactorBase):
        def _get_raw_data_for_factor(self): return self.raw.copy()
        def calculate_factor(self, x):
            w = x.pivot(index="date", columns="code", values="close")
            assert self.last_raw_data.attrs["raw_coverage_by_key"][("A", "1d")] == self.last_raw_data.attrs["raw_coverage_by_instrument"]["A"]
            return w * 0 + self.last_raw_data.attrs["raw_coverage_by_instrument"]["A"][1].day
    f = F(None, "coverage", "2024-01-02", "2024-01-05", stock_pool=["A", "B"], data_bindings={}, pit_enabled=True)
    f.raw = stamp(raw); full = f.get_factor_values()
    f.raw = stamp(raw.loc[raw.date <= d[2]]); trunc = f.get_factor_values()
    pd.testing.assert_frame_equal(full.loc[:d[2]], trunc)


def test_pit_rebalance_only_context_has_no_future() -> None:
    d = pd.bdate_range("2024-01-02", periods=4)
    raw = pd.DataFrame({"date": d, "code": "A", "close": [10., 12., 7., 8.], "factor": [1., 1., 2., 2.]})
    class F(FactorBase):
        def _get_raw_data_for_factor(self): return self.raw.copy()
        def calculate_factor(self, x):
            w = x.pivot(index="date", columns="code", values="close")
            return w * 0 + self.last_raw_data.close.iloc[-1]
    f = F(None, "ctx", "2024-01-02", "2024-01-05", stock_pool=["A"],
        data_bindings={}, pit_enabled=True, use_dynamic_pool=True, stock_pools_by_period={"2024-01-05": ["A"]})
    f.raw = raw; f.get_factor_values()
    full = f._get_factor_values_by_rebalance_pool(2)
    f.raw = raw.iloc[:3]; f.get_factor_values()
    trunc = f._get_factor_values_by_rebalance_pool(2)
    pd.testing.assert_frame_equal(full, trunc)
    assert full.loc[d[2], "A"] == 7.


def test_pit_rebalance_fallback_uses_candidate_day_anchor_i1_i7() -> None:
    """Spec-First CB-1 (, I1/I7): rebalance use_last_available fallback must anchor f_t, not f_T."""
    d = pd.bdate_range("2024-01-02", periods=4)
    raw = pd.DataFrame({"date": d, "code": "A", "close": [10.0, 12.0, 7.0, 8.0], "factor": [1.0, 1.0, 2.0, 2.0]})

    class _DropFactorDate(FactorBase):
        def _get_raw_data_for_factor(self):
            return self.raw.copy()

        def calculate_factor(self, x):
            w = x.pivot(index="date", columns="code", values="close").sort_index()
            return w.loc[w.index != d[2]]

    def _mk(frame: pd.DataFrame) -> FactorBase:
        fac = _DropFactorDate(
            None, "cb1", "2024-01-02", "2024-01-05", stock_pool=["A"], data_bindings={},
            pit_enabled=True, use_dynamic_pool=True, stock_pools_by_period={"2024-01-05": ["A"]},
        )
        fac.raw = frame
        return fac

    unfiltered = _mk(raw).get_factor_values_unfiltered()
    assert unfiltered.loc[d[1], "A"] == pytest.approx(12.0, abs=1e-12)

    rebal = _mk(raw)._get_factor_values_by_rebalance_pool(3, use_last_available=True, rebalance_only=True)
    assert list(rebal.index) == [d[1]]
    assert rebal.loc[d[1], "A"] == pytest.approx(12.0, abs=1e-12)
    assert _mk(raw)._get_factor_values_by_rebalance_pool(3, use_last_available=False, rebalance_only=True).empty

    # I1: tampering future factor values on 01-04/01-05 must leave fallback 01-03 invariant.
    mut_future = raw.copy()
    mut_future.loc[mut_future["date"] >= d[2], "factor"] = [20.0, 20.0]
    rebal_mut = _mk(mut_future)._get_factor_values_by_rebalance_pool(3, use_last_available=True, rebalance_only=True)
    pd.testing.assert_frame_equal(rebal, rebal_mut, check_exact=False, rtol=1e-12, atol=1e-12)

    # I7: multiplying whole factor column by constant c leaves fallback invariant.
    scaled = raw.copy()
    scaled["factor"] = scaled["factor"] * 3.7
    rebal_scaled = _mk(scaled)._get_factor_values_by_rebalance_pool(3, use_last_available=True, rebalance_only=True)
    pd.testing.assert_frame_equal(rebal, rebal_scaled, check_exact=False, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("attr_mode", ["full", "none", "partial"])
def test_prepared_pit_stock_chunks_preserve_scale_as_of_and_coverage(attr_mode: str) -> None:
    """Spec-First CB-2 & B2 (, I1/I5): chunked prepared PIT preserves price_scale, pit_as_of, and all 4 coverage attrs."""
    d = pd.bdate_range("2024-01-02", periods=3)
    stocks = ["A", "B"]
    raw = pd.DataFrame(
        [{"date": dt, "code": code, "close": float(c), "factor": float(f)}
         for code in stocks for dt, c, f in zip(d, [2.0, 3.0, 4.0], [1.0, 1.0, 2.0])]
    )

    def _stamp(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        by_inst = {k: (g["date"].min(), g["date"].max()) for k, g in out.groupby("code")}
        out.attrs["raw_coverage_by_instrument"] = by_inst
        out.attrs["raw_coverage_by_key"] = {(k, "1d"): v for k, v in by_inst.items()}
        out.attrs["raw_coverage_start_utc"] = out["date"].min()
        out.attrs["raw_coverage_end_utc"] = out["date"].max()
        return out

    class _PreparedChunkMetadataFactor(FactorBase):
        def __init__(self, *args, **kwargs):
            self.prep_calls = 0
            super().__init__(*args, **kwargs)

        def _get_raw_data_for_factor(self):
            return _stamp(raw.loc[raw["code"].isin(self.all_stocks)].copy())

        def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
            self.prep_calls += 1
            if attr_mode == "full":
                out = df.copy()
            else:
                out = pd.DataFrame({c: df[c].to_numpy() for c in df.columns})
                if attr_mode == "partial":
                    out.attrs.update(
                        price_adjusted=True,
                        raw_coverage_end_utc=pd.to_datetime(df["date"]).max().normalize(),
                    )
            out.attrs["custom_prep_tag"] = "preserved"
            return out

        def _calc_prepared(self, prep: pd.DataFrame) -> pd.DataFrame:
            target_day = pd.to_datetime(prep["date"]).max().normalize()
            cov = prep.attrs.get("raw_coverage_by_instrument", {})
            cov_key = prep.attrs.get("raw_coverage_by_key", {})
            cov_start = prep.attrs.get("raw_coverage_start_utc")
            cov_end = prep.attrs.get("raw_coverage_end_utc")
            cov_ok = (
                set(cov.keys()) == {"A", "B"}
                and set(cov_key.keys()) == {("A", "1d"), ("B", "1d")}
                and cov_start is not None and pd.Timestamp(cov_start) == d[0]
                and cov_end is not None and pd.Timestamp(cov_end) <= target_day
                and all(pd.Timestamp(hi) <= target_day for _, hi in cov.values())
                and all(pd.Timestamp(hi) <= target_day for _, hi in cov_key.values())
            )
            ok = (
                resolve_price_scale(prep) is PriceScale.BACKWARD_PIT
                and bool(prep.attrs.get(PRICE_ADJUSTED_ATTR))
                and prep.attrs.get(PRICE_ADJUSTMENT_MODE_ATTR) == "pit_factor_end"
                and pd.Timestamp(prep.attrs.get("pit_as_of")) == target_day
                and prep.attrs.get("custom_prep_tag") == "preserved"
                and cov_ok
            )
            wide = prep.pivot(index="date", columns="code", values="close").sort_index()
            return wide if ok else (wide * 0.0)

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return self._calc_prepared(self._prepare(data))

        def _get_prepared_stock_chunk_spec(self):
            return (self._prepare, self._calc_prepared, "prepared_meta", 0)

    fac_full = _PreparedChunkMetadataFactor(
        None, "cb2_full", "2024-01-02", "2024-01-04", stock_pool=stocks, data_bindings={}, pit_enabled=True,
    )
    fac_chunk = _PreparedChunkMetadataFactor(
        None, "cb2_chunk", "2024-01-02", "2024-01-04", stock_pool=stocks, data_bindings={}, pit_enabled=True,
    )
    chunked = fac_chunk.get_factor_values_unfiltered_chunked(1)
    assert (chunked.loc[d[0], "A"], chunked.loc[d[1], "A"], chunked.loc[d[2], "A"]) == pytest.approx((2.0, 3.0, 4.0))
    assert (chunked.loc[d[0], "B"], chunked.loc[d[1], "B"], chunked.loc[d[2], "B"]) == pytest.approx((2.0, 3.0, 4.0))
    if attr_mode == "full":
        full = fac_full.get_factor_values_unfiltered()
        pd.testing.assert_frame_equal(full, chunked, check_exact=True)

    # Single-day chunk must not run prepare_chunk twice (redundant prep_0 double-eval check).
    fac_1d = _PreparedChunkMetadataFactor(
        None, "cb2_1d", "2024-01-02", "2024-01-02", stock_pool=stocks, data_bindings={}, pit_enabled=True,
    )
    raw_1d = raw.loc[raw["date"] == d[0]].copy()
    fac_1d._get_raw_data_for_factor = lambda: _stamp(raw_1d.loc[raw_1d["code"].isin(fac_1d.all_stocks)].copy())
    res_1d = fac_1d.get_factor_values_unfiltered_chunked(1)
    assert fac_1d.prep_calls == 2 and res_1d.loc[d[0], "A"] == pytest.approx(2.0)


def test_concat_prepared_parts_partial_attrs_and_conflicts() -> None:
    """Spec-First B2 (Gate 1): per-field fallback recovers scale/coverage while conflicts still fail closed."""
    from utils.data_revision import capture_factor_inputs, frame_digest
    from utils.local_outputs import managed_output
    from utils.pit_replay import concat_prepared_parts, run_prepared_pit_stock_chunks

    t = pd.Timestamp("2024-01-02")
    parts, sources = [], []
    for c in "AB":
        raw_s = tag_price_scale(pd.DataFrame({"code": [c], "date": [t], "close": [2.0]}), PriceScale.BACKWARD_PIT)
        raw_s.attrs.update(
            raw_coverage_by_instrument={c: (t, t)},
            raw_coverage_by_key={(c, "1d"): (t, t)},
            raw_coverage_start_utc=t,
            raw_coverage_end_utc=t,
        )
        sources.append(dict(raw_s.attrs))
        p = pd.DataFrame(raw_s.to_dict("list"))
        p.attrs.update(price_adjusted=True, raw_coverage_end_utc=t)
        parts.append(p)
    out = concat_prepared_parts(parts, source_attrs_list=sources, as_of=t)
    assert resolve_price_scale(out) is PriceScale.BACKWARD_PIT
    assert out.attrs[PRICE_ADJUSTMENT_MODE_ATTR] == "pit_factor_end"
    assert out.attrs["pit_as_of"] == t
    assert out.attrs["raw_coverage_by_instrument"] == {c: (t, t) for c in "AB"}
    assert out.attrs["raw_coverage_by_key"] == {(c, "1d"): (t, t) for c in "AB"}
    assert out.attrs["raw_coverage_start_utc"] == out.attrs["raw_coverage_end_utc"] == t

    p1 = pd.DataFrame({"code": ["A"], "close": [10.0]})
    p2 = pd.DataFrame({"code": ["B"], "close": [20.0]})
    p1.attrs.update({PRICE_SCALE_ATTR: PriceScale.BACKWARD_PIT, PRICE_ADJUSTED_ATTR: True})
    p2.attrs.update({PRICE_SCALE_ATTR: PriceScale.FORWARD_FACTOR, PRICE_ADJUSTED_ATTR: True})
    with pytest.raises(PriceScaleError):
        concat_prepared_parts([p1, p2])

    class _DatelessPrepared(FactorBase):
        def _get_raw_data_for_factor(self):
            df = pd.DataFrame({"code": list(self.all_stocks), "close": [10.0] * len(self.all_stocks), "factor": [1.0] * len(self.all_stocks)})
            df.attrs["raw_coverage_by_instrument"] = {c: (pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-02")) for c in self.all_stocks}
            return df

        def _apply_pit_adjustment(self, df):
            out_df = df.copy()
            tag_price_scale(out_df, PriceScale.BACKWARD_PIT)
            return out_df

        def _prepare(self, df):
            return pd.DataFrame({"code": df["code"].to_numpy(), "close": df["close"].to_numpy()})

        def _calc_prepared(self, prep):
            assert resolve_price_scale(prep) is PriceScale.BACKWARD_PIT
            assert set(prep.attrs["raw_coverage_by_instrument"]) == {"A", "B"}
            return pd.DataFrame({"A": [prep.loc[prep["code"] == "A", "close"].iloc[0]], "B": [prep.loc[prep["code"] == "B", "close"].iloc[0]]}, index=pd.DatetimeIndex(["2024-01-02"], name="date"))

    fac = _DatelessPrepared(None, "dateless_cb2", "2024-01-02", "2024-01-02", stock_pool=["A", "B"], data_bindings={}, pit_enabled=True)
    out_dl = run_prepared_pit_stock_chunks(
        fac, ["A", "B"], 1, fac._prepare, fac._calc_prepared,
        FactorBase._normalize_factor_dataframe, capture_factor_inputs, frame_digest, managed_output,
        mode="dateless", min_total_rows=0,
    )
    assert out_dl.loc[pd.Timestamp("2024-01-02"), "A"] == pytest.approx(10.0)


@pytest.mark.parametrize("entry", ["signal", "execution"])
@pytest.mark.parametrize("dup_index", [[0, 1, 0, 1], ["d0", "d1", "d0", "d1"]], ids=["int-dup", "str-dup"])
def test_mixed_price_adjustment_duplicate_index_preserves_none_instrument(entry: str, dup_index: list) -> None:
    """NERE-3774 C4 (I7): positional writeback with duplicate grid index preserves price_adjustment='none' rows."""
    grid = pd.DataFrame(
        {
            "instrument_id": ["A", "A", "B", "B"],
            "timestamp_utc": pd.to_datetime(
                ["2025-01-02", "2025-01-03", "2025-01-02", "2025-01-03"], utc=True
            ),
            "close": [10.0, 10.0, 20.0, 20.0],
            "volume": [100.0, 200.0, 300.0, 400.0],
            "factor": [1.0, 2.0, 1.0, 4.0],
        },
        index=dup_index,
    )
    grid.attrs["instrument_metadata"] = [
        {"instrument_id": "A", "price_adjustment": "split_dividend_factor"},
        {"instrument_id": "B", "price_adjustment": "none"},
    ]
    unique_grid = grid.reset_index(drop=True)
    unique_grid.attrs = dict(grid.attrs)

    if entry == "signal":
        out = adjust_signal_grid_prices(grid)
        ref = adjust_signal_grid_prices(unique_grid)
        expected_a_close, expected_a_vol = [5.0, 10.0], [200.0, 200.0]
    else:
        out = adjust_execution_grid_prices(grid, price_type="close", pit_enabled=False)
        ref = adjust_execution_grid_prices(unique_grid, price_type="close", pit_enabled=False)
        expected_a_close, expected_a_vol = [10.0, 20.0], [100.0, 100.0]

    assert out.index.tolist() == list(dup_index)
    np.testing.assert_allclose(out.iloc[0:2]["close"].to_numpy(), expected_a_close, rtol=0, atol=1e-12)
    np.testing.assert_allclose(out.iloc[0:2]["volume"].to_numpy(), expected_a_vol, rtol=0, atol=1e-12)
    np.testing.assert_allclose(out.iloc[2:4]["close"].to_numpy(), [20.0, 20.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(out.iloc[2:4]["volume"].to_numpy(), [300.0, 400.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(out.iloc[2:4]["factor"].to_numpy(), [1.0, 4.0], rtol=0, atol=1e-12)
    pd.testing.assert_frame_equal(out.reset_index(drop=True), ref, rtol=0, atol=1e-12)


@pytest.mark.parametrize("entry", ["signal", "execution"])
@pytest.mark.parametrize("scale_k", [0.01, 3.7, 100.0])
def test_mixed_price_adjustment_multi_adjusted_duplicate_index_scale_invariance(entry: str, scale_k: float) -> None:
    """NERE-3774 C5 (I7): multiple adjusted instruments with duplicate index labels obey scale invariance."""
    dup_index = [0, 1, 0, 1, 0, 1]
    base_close = np.array([10.0, 6.0, 40.0, 22.0, 20.0, 25.0])
    base_vol = np.array([100.0, 200.0, 50.0, 100.0, 300.0, 400.0])
    base_factor = np.array([1.0, 2.0, 1.0, 2.0, 1.0, 4.0])
    meta = [
        {"instrument_id": "A1", "price_adjustment": "split_dividend_factor"},
        {"instrument_id": "A2", "price_adjustment": "split_dividend_factor"},
        {"instrument_id": "B", "price_adjustment": "none"},
    ]

    def _build(close_vals, vol_vals):
        df = pd.DataFrame(
            {
                "instrument_id": ["A1", "A1", "A2", "A2", "B", "B"],
                "timestamp_utc": pd.to_datetime(
                    ["2025-01-02", "2025-01-03"] * 3, utc=True
                ),
                "close": close_vals,
                "volume": vol_vals,
                "factor": base_factor.copy(),
            },
            index=dup_index,
        )
        df.attrs["instrument_metadata"] = meta
        return df

    scaled_close = base_close.copy()
    scaled_vol = base_vol.copy()
    scaled_close[:4] *= scale_k
    scaled_vol[:4] /= scale_k

    g_base = _build(base_close.copy(), base_vol.copy())
    g_scaled = _build(scaled_close, scaled_vol)

    if entry == "signal":
        out_base = adjust_signal_grid_prices(g_base)
        out_scaled = adjust_signal_grid_prices(g_scaled)
    else:
        out_base = adjust_execution_grid_prices(g_base, price_type="close", pit_enabled=False)
        out_scaled = adjust_execution_grid_prices(g_scaled, price_type="close", pit_enabled=False)

    assert out_base.index.tolist() == dup_index
    assert out_scaled.index.tolist() == dup_index

    # Unadjusted instrument B remains strictly untouched.
    for out in (out_base, out_scaled):
        np.testing.assert_allclose(out.iloc[4:6]["close"].to_numpy(), [20.0, 25.0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(out.iloc[4:6]["volume"].to_numpy(), [300.0, 400.0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(out.iloc[4:6]["factor"].to_numpy(), [1.0, 4.0], rtol=0, atol=1e-12)

    # Dimensionless returns, volume ratios, and notional amounts on A1/A2 are invariant under (k*P, V/k).
    for sl, expected_ret in ((slice(0, 2), 0.20), (slice(2, 4), 0.10)):
        ret_base = out_base.iloc[sl]["close"].iloc[1] / out_base.iloc[sl]["close"].iloc[0] - 1.0
        ret_scaled = out_scaled.iloc[sl]["close"].iloc[1] / out_scaled.iloc[sl]["close"].iloc[0] - 1.0
        assert ret_base == pytest.approx(expected_ret, abs=1e-12)
        assert ret_scaled == pytest.approx(ret_base, abs=1e-12)
        vol_ratio_base = out_base.iloc[sl]["volume"].iloc[1] / out_base.iloc[sl]["volume"].iloc[0]
        vol_ratio_scaled = out_scaled.iloc[sl]["volume"].iloc[1] / out_scaled.iloc[sl]["volume"].iloc[0]
        assert vol_ratio_scaled == pytest.approx(vol_ratio_base, abs=1e-12)
        amt_base = (out_base.iloc[sl]["close"] * out_base.iloc[sl]["volume"]).to_numpy()
        amt_scaled = (out_scaled.iloc[sl]["close"] * out_scaled.iloc[sl]["volume"]).to_numpy()
        np.testing.assert_allclose(amt_scaled, amt_base, rtol=1e-12, atol=1e-10)
