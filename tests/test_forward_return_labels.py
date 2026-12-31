from __future__ import annotations

import duckdb
from calendar_test_support import seed_calendar
import pandas as pd
import pytest

import run_factor_synthesis
from factor_synthesis.core.factor_data_loader import process_raw_factor_df
from factor_synthesis.core.factor_ops import (
    LABEL_MODE_CLOSE_TO_CLOSE,
    LABEL_MODE_NEXT_REBALANCE_CLOSE,
    LABEL_MODE_NEXT_REBALANCE_OPEN,
    calculate_scheduled_price_returns,
    resolve_label_definition,
)
from factor_synthesis.core.calendar_skip import parse_skip_rules
from factor_synthesis.pipeline.lasso_method import (
    _filter_index_by_label_exit,
    _label_dates_exiting_before_boundary,
    _resolve_embargo_trading_days,
)




@pytest.mark.parametrize('stage', ['close', 'open'])
def test_vectorbt_does_not_swallow_pit_failure(stage):
    from unittest.mock import Mock
    from factor_synthesis.core.factor_data_loader import PITValidationError

    synth = object.__new__(run_factor_synthesis.FactorSynthesizer)
    synth.config = {'analysis_period': {'start_date': '2023-01-02', 'end_date': '2023-01-03'}}
    synth.factor_duckdb_path = synth.price_duckdb_path = 'unused.duckdb'
    synth.logger = Mock()
    synth._get_price_conn = lambda: None
    wide = pd.DataFrame({'A': [100., 50.]}, index=pd.to_datetime(['2023-01-02', '2023-01-03']))
    failure = PITValidationError('PIT invalid factor')
    synth._get_complete_price_data_for_vectorbt = Mock(return_value=(wide, None))
    synth._get_open_price_data = Mock(return_value=wide)
    if stage == 'close':
        synth._get_complete_price_data_for_vectorbt.side_effect = failure
    else:
        synth._get_open_price_data.side_effect = failure
    pricing = wide.rename_axis(index='date', columns='asset').stack().swaplevel()
    with pytest.raises(PITValidationError, match='invalid factor'):
        synth._run_vectorbt_backtest(wide, 'signal', pricing)


def test_rebalance_label_contract_is_executable_and_fail_closed() -> None:
    assert resolve_label_definition({"mode": "next_rebalance_open"}) == {
        "mode": LABEL_MODE_NEXT_REBALANCE_OPEN,
        "feature_lag_trading_days": 1,
        "entry_price": "open",
        "exit_price": "next_rebalance_open",
        "embargo_trading_days": 5,
    }
    assert (
        resolve_label_definition({"mode": "next_rebalance_close"})["mode"]
        == LABEL_MODE_NEXT_REBALANCE_CLOSE
    )
    with pytest.raises(ValueError, match="feature_lag_trading_days=1"):
        resolve_label_definition(
            {"mode": "next_rebalance_open", "feature_lag_trading_days": 2}
        )
    with pytest.raises(ValueError, match="requires entry_price='open'"):
        resolve_label_definition(
            {"mode": "next_rebalance_open", "entry_price": "close"}
        )


def test_factor_panel_row_t_contains_raw_t_minus_one_value() -> None:
    raw = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06"]),
            "stock_code": ["A", "A", "A"],
            "factor_name": ["signal", "signal", "signal"],
            "factor_value": [1.0, 2.0, 3.0],
        }
    )
    conn = duckdb.connect()
    seed_calendar(conn)
    shifted = process_raw_factor_df(
        raw,
        ["signal"],
        "2025-01-02",
        "2025-01-06",
        config={"missing_data_strategy": "drop"},
        price_conn=conn,
    )
    conn.close()
    assert shifted.loc[(pd.Timestamp("2025-01-03"), "A"), "signal"] == 1.0
    assert shifted.loc[(pd.Timestamp("2025-01-06"), "A"), "signal"] == 2.0




def test_scheduled_label_can_exit_on_forced_liquidation_date() -> None:
    dates = pd.to_datetime(["2025-01-15", "2025-01-16", "2025-01-22"])
    index = pd.MultiIndex.from_product([dates, ["A"]], names=["date", "stock_code"])
    factors = pd.DataFrame({"signal": [1.0, 2.0, 3.0]}, index=index)
    prices = pd.DataFrame({"A": [10.0, 9.0, 12.0]}, index=dates)
    result = calculate_scheduled_price_returns(
        factors,
        prices,
        [(dates[0], dates[1])],
    )
    assert result.loc[(dates[0], "A")] == pytest.approx(-0.1)
    assert result.attrs["label_exit_dates"] == {"2025-01-15": "2025-01-16"}


def test_label_schedule_reuses_production_skip_window_liquidation() -> None:
    synth = object.__new__(run_factor_synthesis.FactorSynthesizer)
    synth.skip_months_backtest = True
    synth.skip_months = parse_skip_rules(["01-16:02-05"])
    schedule = list(pd.to_datetime(["2025-01-15", "2025-01-22", "2025-02-12"]))
    calendar = pd.bdate_range("2025-01-15", "2025-02-12")
    pairs = synth._label_entry_exit_dates(schedule, calendar)
    assert pairs == [(pd.Timestamp("2025-01-15"), pd.Timestamp("2025-01-16"))]


def test_execution_aligned_label_can_use_a_longer_embargo_than_target_period() -> None:
    assert _resolve_embargo_trading_days({"target_period": 3}) == 3
    assert _resolve_embargo_trading_days({"target_period": 3, "_label_embargo_days": 5}) == 5


def test_explicit_exit_dates_purge_only_labels_crossing_boundary() -> None:
    dates = pd.to_datetime(["2025-01-08", "2025-01-15", "2025-01-22"])
    index = pd.MultiIndex.from_product([dates, ["A"]], names=["date", "stock_code"])
    exits = {
        dates[0]: dates[1],
        dates[1]: dates[2],
        dates[2]: pd.Timestamp("2025-01-29"),
    }
    kept = _filter_index_by_label_exit(index, exits, dates[1])
    assert list(kept.get_level_values("date")) == [dates[0]]

    inner_dates = _label_dates_exiting_before_boundary(dates[:2], exits, dates[1])
    assert inner_dates == []


def test_factor_synthesizer_keeps_legacy_path_unless_label_is_explicit(monkeypatch) -> None:
    dates = pd.to_datetime(["2025-01-02", "2025-01-08"])
    index = pd.MultiIndex.from_product([dates, ["A"]], names=["date", "stock_code"])
    factors = pd.DataFrame({"signal": [1.0, 2.0]}, index=index)
    legacy = pd.Series([0.1], index=index[:1], name="forward_return")
    synth = object.__new__(run_factor_synthesis.FactorSynthesizer)
    synth.config = {}
    synth.price_table = "prices"
    synth.fundamental_table = "fundamentals"
    synth.pit_config = {"enabled": True}
    synth.logger = type("Logger", (), {"info": lambda *_args, **_kwargs: None})()
    synth._get_price_conn = lambda: object()
    monkeypatch.setattr(
        run_factor_synthesis,
        "core_calculate_forward_returns",
        lambda **_kwargs: legacy,
    )
    assert synth.calculate_forward_returns(factors, 5) is legacy

    synth.config = {"label_definition": {"mode": "next_rebalance_open"}}
    synth._label_rebalance_dates = lambda _frame: list(dates)
    synth._get_open_price_data = lambda *_args, for_label: pd.DataFrame({"A": [10.0, 12.0]}, index=dates)
    opened = synth.calculate_forward_returns(factors, 5)
    assert opened.iloc[0] == pytest.approx(0.2)


@pytest.mark.parametrize("roll_jump", [0.0, 50.0])
def test_factor_ops_forward_and_scheduled_mask_futures_roll_and_prefix_invariant(roll_jump: float) -> None:
    """C2/C3/C4 (I1/I3): factor_ops delegates to UnifiedReturnLabeler with roll & prefix invariance."""
    from factor_synthesis.core.factor_ops import calculate_forward_returns

    dates = pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"])
    idx = pd.MultiIndex.from_product([dates[:3], ["CU", "RB"]], names=["date", "stock_code"])
    factors = pd.DataFrame({"signal": 1.0}, index=idx)

    with duckdb.connect(":memory:") as conn:
        seed_calendar(conn, "2025-01-01", "2025-01-15")
        conn.execute(
            "CREATE TABLE prices (date DATE, stock_code VARCHAR, close DOUBLE, factor DOUBLE, concrete_instrument_id VARCHAR)"
        )
        rows = [
            ("2025-01-02", "CU", 100.0, 1.0, "CU2502"),
            ("2025-01-03", "CU", 102.0, 1.0, "CU2502"),
            ("2025-01-06", "CU", 105.0 + roll_jump, 1.0, "CU2503"),
            ("2025-01-07", "CU", 110.0 + roll_jump, 1.0, "CU2503"),
            ("2025-01-02", "RB", 50.0, 1.0, "RB2505"),
            ("2025-01-03", "RB", 51.0, 1.0, "RB2505"),
            ("2025-01-06", "RB", 52.0, 1.0, "RB2505"),
            ("2025-01-07", "RB", 53.0, 1.0, "RB2505"),
        ]
        conn.executemany("INSERT INTO prices VALUES (?, ?, ?, ?, ?)", rows)
        fwd = calculate_forward_returns(factors, conn, "prices", "prices", period=1, pit_enabled=False)
        assert (pd.Timestamp("2025-01-03"), "CU") not in fwd.index
        assert fwd.loc[(pd.Timestamp("2025-01-02"), "CU")] == pytest.approx(0.02, abs=1e-12)
        assert fwd.loc[(pd.Timestamp("2025-01-03"), "RB")] == pytest.approx(52.0 / 51.0 - 1.0, abs=1e-12)

        # I1 prefix invariance & tail preservation: perturb/truncate inside the queried window [start, 2025-01-07].
        calc = lambda f: calculate_forward_returns(
            f, conn, "prices", "prices", period=1, pit_enabled=False
        )
        cutoff = dates[2]
        tail = (cutoff, "RB")
        assert fwd.loc[tail] == pytest.approx(53.0 / 52.0 - 1.0, abs=1e-12)
        assert fwd.attrs["label_exit_dates"]["2025-01-06"] == "2025-01-07"
        prefix = factors.loc[factors.index.get_level_values("date") < cutoff]
        expected = fwd.loc[fwd.index.get_level_values("date") < cutoff]
        conn.execute("UPDATE prices SET close=1e6 WHERE date='2025-01-07'")
        changed = calc(factors)
        assert changed.loc[tail] != fwd.loc[tail]
        pd.testing.assert_series_equal(
            changed.loc[changed.index.get_level_values("date") < cutoff],
            expected,
            check_exact=True,
        )
        conn.execute("DELETE FROM prices WHERE date>'2025-01-06'")
        truncated = calc(prefix)
        pd.testing.assert_series_equal(truncated, expected, check_exact=True)
        assert truncated.attrs["label_exit_dates"] == {
            k: v for k, v in fwd.attrs["label_exit_dates"].items() if v <= "2025-01-06"
        }


def test_scheduled_zero_column_factor_frame_remains_empty() -> None:
    """B1: zero-column factor_df with non-empty index keeps empty forward_return contract."""
    dates = pd.to_datetime(["2025-01-02", "2025-01-03"])
    idx = pd.MultiIndex.from_product([dates, ["A"]], names=["date", "stock_code"])
    factors = pd.DataFrame(index=idx)
    prices = pd.DataFrame({"A": [10.0, 12.0]}, index=dates)
    for pairs in ([(dates[0], dates[1])], []):
        actual = calculate_scheduled_price_returns(factors, prices, pairs)
        pd.testing.assert_series_equal(actual, pd.Series(dtype=float, name="forward_return"))
        assert actual.attrs == {}


@pytest.mark.parametrize("jump", [0, 50, -30])
def test_intraday_scheduled_prices_and_roll_masks(jump):
    bars = pd.to_datetime(["2026-01-05 01:30Z", "2026-01-05 02:30Z", "2026-01-06 01:30Z"])
    prices = pd.DataFrame({
        "spot": [100, 120, 110], "roll": [100, 100 + jump, 110 + jump],
        "amb": [100, 120, 110], "entry": [100, 120, 110],
    }, index=bars)
    prices.attrs["concrete_instrument_id"] = pd.DataFrame({"roll": ["F1", "F2", "F2"]}, index=bars)
    prices.attrs["_roll_ambiguous"] = pd.DataFrame({"amb": [False, True, False]}, index=bars)
    prices.attrs["_roll_entry_ambiguous"] = pd.DataFrame({"entry": [True, False, False]}, index=bars)
    index = pd.MultiIndex.from_product([bars, prices.columns], names=["date", "stock_code"])
    factors = pd.DataFrame({"signal": 1.0}, index=index)
    labels = calculate_scheduled_price_returns(factors, prices, [(bars[0], bars[2])])
    assert labels.index.tolist() == [(bars[0], "spot")]
    assert labels.iloc[0] == pytest.approx(0.1)
    assert labels.attrs["label_exit_dates"] == {bars[0].isoformat(): bars[2].isoformat()}
    within = calculate_scheduled_price_returns(factors, prices, [(bars[0], bars[1])])
    assert within.index.tolist() == [(bars[0], "spot")]
    assert within.iloc[0] == pytest.approx(0.2)
