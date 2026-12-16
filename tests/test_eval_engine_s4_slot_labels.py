"""Slot execution labels and compatibility with the historical evaluation inputs."""

from dataclasses import replace
from shutil import copyfile
import time

import duckdb

from market_db_samples import declare_market_db
import numpy as np
import pandas as pd
import pytest

from backtest_and_analysis.evaluation import UnifiedReturnLabeler
from backtest_and_analysis.evaluation.labels import _LabelAxis, label_daily_returns
from backtest_and_analysis.forward_returns_calculator import ForwardReturnsCalculator
from backtest_and_analysis.time_series import BarReturnLabeler
from factor_synthesis.core.factor_ops import calculate_forward_returns as synthesis_calculate_forward_returns
from futures_roll_samples import warm_market_calendars  # noqa: F401
from slots import build_slot_from_config
from slots.cn_futures import build_cn_futures_slot
from slots.jq_ashare_local import build_jq_ashare_local
from test_slot_declarative import CONFIG, EXAMPLE
from test_slot_futures import _populate
from test_slot_jq_ashare_local import DATES, _prices
from utils.bars.futures_roll import build_roll_schedule
from utils.slots import CalendarSlot, ExecutionProfile, ProviderConfig
from utils.time_axis import BarSchedule, Frequency
from utils.trading_calendar import TradingCalendar


@pytest.mark.parametrize("missing_last_close", [False, True])
def test_jq_slot_returns_match_daily_pit_prices_and_calendar_endpoints(tmp_path, missing_last_close):
    with duckdb.connect() as conn:
        declare_market_db(conn, 'cn_equity')
        _prices(conn, "price_data_daily", DATES)
        if missing_last_close:
            conn.execute("UPDATE price_data_daily SET close=NULL WHERE stock_code='A' AND date=?", [DATES[-1]])
        slot = build_jq_ashare_local(conn, start=DATES[0], end=DATES[-1])
        starts, ends = DATES[0], DATES[-1]
        days = pd.DatetimeIndex(DATES, name="date")
        calendar = TradingCalendar(days, days[0], days[-1])
        close_keys = slot.calendar.bar_grid("1d").timestamp_utc
        adjusted = slot.bar_feed.read_signal_bars(
            ["A", "B"], Frequency.parse("1d"), start_utc=close_keys.iloc[0],
            end_utc=close_keys.iloc[-1], as_of_utc=close_keys.iloc[-1],
        )
        pricing = adjusted.assign(date=pd.to_datetime(adjusted.session_id), asset=adjusted.instrument_id)
        pricing = pricing.set_index(["date", "asset"]).close
        reference = label_daily_returns(pricing, calendar, 0, (2, 1, 3))
        labeler = UnifiedReturnLabeler.from_slot(slot)
        labels = labeler.label(["A", "B"], "1d", start_date=starts, end_date=ends, horizons=(2, 1, 3))
        assert labels.return_unit.unique().tolist() == ["decimal"]
        for horizon in (1, 2, 3):
            rows = labels.loc[(labels.horizon_bars == horizon) & labels.instrument_id.eq("A")]
            expected_dates = reference.scheduled_exit_dates(horizon)
            expected = expected_dates.map(dict(zip(days, close_keys)))
            pd.testing.assert_series_equal(rows.scheduled_exit_timestamp.reset_index(drop=True),
                                           expected.reset_index(drop=True), check_names=False)
            actual = rows.loc[rows.status.eq("valid")]
            valid = reference.endpoints(horizon)
            assert actual.entry_timestamp.tolist() == valid.entry_date.map(dict(zip(days, close_keys))).tolist()
            assert actual.exit_timestamp.tolist() == valid.exit_date.map(dict(zip(days, close_keys))).tolist()
            np.testing.assert_allclose(
                actual[["entry_return_price", "exit_return_price"]].to_numpy(),
                valid[["entry_price", "exit_price"]].to_numpy(), rtol=0, atol=1e-12,
            )

        calculator = ForwardReturnsCalculator(cache_dir=str(tmp_path), slot=slot)
        for periods in ((2, 1, 3), (1, 1, 2)):
            expected = label_daily_returns(pricing, calendar, 0, periods).returns
            from_keys = calculator.calculate_forward_returns(pricing, periods, 0)
            from_bounds = calculator.calculate_or_load_forward_returns(None, ["A", "B"], starts, ends, periods, 0)
            for actual in (from_keys, from_bounds):
                pd.testing.assert_frame_equal(actual, expected, rtol=0, atol=1e-12)
        assert list(tmp_path.iterdir()) == []

        row = labels.loc[labels.instrument_id.eq("A") & labels.signal_session_id.eq(starts)
                         & labels.horizon_bars.eq(1)].iloc[0]
        assert (row.entry_price, row.exit_price) == (102.0, 201.0)
        assert row.forward_return == pytest.approx(100.5 / 25.5 - 1, rel=0, abs=1e-12)


def test_jq_slot_mask_is_opt_in_and_identifies_the_untradable_endpoint():
    with duckdb.connect() as conn:
        declare_market_db(conn, 'cn_equity')
        _prices(conn, "price_data_daily", DATES)
        slot = build_jq_ashare_local(conn, start=DATES[0], end=DATES[-1])
        args = dict(start_date=DATES[0], end_date=DATES[-1], horizons=(1, 2))

        def labels(mask):
            return UnifiedReturnLabeler.from_slot(slot, apply_tradability_mask=mask).label(["A"], "1d", **args)

        unfiltered = labels(False)
        assert unfiltered.status.tolist() == ["valid", "valid", "valid", "excluded", "excluded", "excluded"]
        masked = labels(True)
        assert masked.exclusion_reason.tolist() == [
            "exit_not_tradable", None, "entry_not_tradable",
            "insufficient_history", "insufficient_history", "insufficient_history",
        ]
        assert pd.isna(masked.iloc[0].forward_return)
        assert masked.iloc[0].scheduled_exit_timestamp == unfiltered.iloc[0].exit_timestamp

        conn.execute("UPDATE price_data_daily SET high_limit=close WHERE date=?", [DATES[0]])
        assert labels(True).iloc[1].exclusion_reason == "entry_not_tradable"
        conn.execute("UPDATE price_data_daily SET high_limit=close+1 WHERE date=?", [DATES[0]])
        conn.execute("CREATE TABLE historical_st_daily AS SELECT 'A' AS stock_code, ? AS date, true AS is_st",
                     [DATES[-1]])
        assert labels(True).iloc[1].exclusion_reason == "exit_not_tradable"
        conn.execute("DROP TABLE historical_st_daily")
        conn.execute("UPDATE price_data_daily SET low_limit=close WHERE date=?", [DATES[-1]])
        assert labels(True).iloc[1].exclusion_reason == "exit_not_tradable"


def test_jq_slot_mask_propagates_price_adjusted_attr_when_raw_close_absent():
    """Pre-adjusted execution bars without raw_close still trigger raw-limit fallback in tradability_mask."""
    with duckdb.connect() as conn:
        declare_market_db(conn, "cn_equity")
        _prices(conn, "price_data_daily", DATES)
        conn.execute("UPDATE price_data_daily SET paused=false WHERE stock_code='A'")
        slot = build_jq_ashare_local(conn, start=DATES[0], end=DATES[-1])
        raw_feed = slot.bar_feed

        class _PreAdjustedFeed:
            view = getattr(raw_feed, "view", "ETH")

            def read_execution_bars(self, instruments, frequency, *, start_utc, end_utc):
                bars = raw_feed.read_execution_bars(instruments, frequency, start_utc=start_utc, end_utc=end_utc).copy()
                bars["close"] = bars["close"] * 10.0  # > high_limit if unit-confused
                bars = bars.drop(columns=["factor"])
                bars.attrs = {"price_adjusted": True}
                return bars

            def read_signal_bars(self, instruments, frequency, *, start_utc, end_utc, as_of_utc):
                return raw_feed.read_signal_bars(
                    instruments, frequency, start_utc=start_utc, end_utc=end_utc, as_of_utc=as_of_utc
                )

        masked = UnifiedReturnLabeler.from_slot(
            replace(slot, bar_feed=_PreAdjustedFeed()), apply_tradability_mask=True
        ).label(["A"], "1d", start_date=DATES[0], end_date=DATES[-1], horizons=(1,))
        assert masked.status.tolist()[:2] == ["valid", "valid"]
        assert masked.exclusion_reason.tolist()[:2] == [None, None]


def test_jq_slot_adjusted_endpoint_fallback_preserves_bar_key_and_field():
    """Gate 1: pre-adjusted 5m bar-end & 1d open fallback never shift bar or switch fields."""
    with duckdb.connect() as conn:
        declare_market_db(conn, "cn_equity")
        conn.execute(
            "CREATE TABLE price_data_daily AS SELECT 'A' AS stock_code, d::DATE AS date, "
            "op::DOUBLE AS open, 11.0 AS high, 9.0 AS low, 10.0 AS close, 100.0 AS volume, "
            "1000.0 AS money, 2.0 AS factor, 11.0 AS high_limit, 9.0 AS low_limit, false AS paused "
            "FROM (VALUES ('2026-01-06', 10.0), ('2026-01-07', 11.0), ('2026-01-08', 10.0)) t(d, op)"
        )
        conn.execute(
            "CREATE TABLE price_data_5m AS SELECT 'A' AS stock_code, d::TIMESTAMP AS date, "
            "p::DOUBLE AS open, p::DOUBLE AS high, p::DOUBLE AS low, p::DOUBLE AS close, "
            "100.0 AS volume, 1000.0 AS money, 2.0 AS factor "
            "FROM (VALUES ('2026-01-06 09:35:00', 11.0), ('2026-01-06 09:40:00', 10.0), "
            "('2026-01-07 09:35:00', 10.0), ('2026-01-07 09:40:00', 10.0)) t(d, p)"
        )
        slot = build_jq_ashare_local(conn, start="2026-01-06", end="2026-01-08")
        raw_feed = slot.bar_feed

        class _PreAdjustedFeed:
            view = getattr(raw_feed, "view", "ETH")

            def read_execution_bars(self, instruments, frequency, *, start_utc, end_utc):
                bars = raw_feed.read_execution_bars(instruments, frequency, start_utc=start_utc, end_utc=end_utc).drop(
                    columns=["factor"]
                )
                for col in ("open", "high", "low", "close"):
                    bars[col] = bars[col] * 2.0
                bars.attrs = {"price_adjusted": True}
                return bars

            def read_signal_bars(self, instruments, frequency, *, start_utc, end_utc, as_of_utc):
                return raw_feed.read_signal_bars(
                    instruments, frequency, start_utc=start_utc, end_utc=end_utc, as_of_utc=as_of_utc
                )

        adj_slot = replace(slot, bar_feed=_PreAdjustedFeed())

        # Case A (5m close): 09:35 limit-up entry blocked; mutating 09:40 bar does not alter 09:35 decision.
        def first_5m_reason(target_slot):
            return (
                UnifiedReturnLabeler.from_slot(target_slot, apply_tradability_mask=True)
                .label(["A"], "5m", start_date="2026-01-06", end_date="2026-01-07", horizons=(48,), entry_offset_bars=0)
                .iloc[0]
                .exclusion_reason
            )

        assert first_5m_reason(slot) == "entry_not_tradable"
        assert first_5m_reason(adj_slot) == "entry_not_tradable"
        conn.execute("UPDATE price_data_5m SET close=11.0 WHERE date='2026-01-06 09:40:00'")
        assert first_5m_reason(slot) == "entry_not_tradable"
        assert first_5m_reason(adj_slot) == "entry_not_tradable"

        # Case B (1d open): 2026-01-07 open==high_limit==11 blocked even though 09:35 5m close==10.
        open_profile = replace(slot.microstructure.execution_profile, entry_price_field="open")
        native_1d = UnifiedReturnLabeler.from_slot(
            slot, profile=open_profile, apply_tradability_mask=True
        ).label(["A"], "1d", start_date="2026-01-06", end_date="2026-01-08", horizons=(1,), entry_offset_bars=1)
        adj_1d = UnifiedReturnLabeler.from_slot(
            adj_slot, profile=open_profile, apply_tradability_mask=True
        ).label(["A"], "1d", start_date="2026-01-06", end_date="2026-01-08", horizons=(1,), entry_offset_bars=1)
        assert native_1d.iloc[0].exclusion_reason == "entry_not_tradable"
        assert adj_1d.iloc[0].exclusion_reason == "entry_not_tradable"
        pd.testing.assert_series_equal(native_1d["exclusion_reason"], adj_1d["exclusion_reason"], check_exact=True)

        # Case C: direct call with price_adjusted=True + ambiguous timestamp/field without raw_close/bar_frequency rejects.
        ambiguous = pd.DataFrame({
            "instrument_id": ["A"],
            "timestamp_utc": [pd.Timestamp("2026-01-07 01:30Z")],
            "session_id": ["2026-01-07"],
            "execution_price_field": ["open"],
            "close": [22.0],
        })
        ambiguous.attrs["price_adjusted"] = True
        with pytest.raises(ValueError, match="Ambiguous adjusted execution price"):
            slot.microstructure.tradability_mask(ambiguous, instrument_id="A")


@pytest.mark.parametrize("halt_at_close", [False, True], ids=["regular-close", "halt-at-close"])
def test_slot_mask_checks_the_actual_close_at_a_segment_boundary(tmp_path, halt_at_close):
    copyfile(EXAMPLE / "bars.csv", tmp_path / "bars.csv")
    microstructure = CONFIG.microstructure
    if halt_at_close:
        (tmp_path / "halts.csv").write_text(
            "instrument_id,available_at_utc,tradable\nBTC-USD,2026-01-03T02:00:00Z,false\n",
            encoding="utf-8",
        )
        microstructure = ProviderConfig("csv_files", {"paths": ["halts.csv"]})
    options = CONFIG.calendar.options
    sessions = {**options["custom_sessions"], "segments": [
        {"open": "00:00", "close": "02:00"},
        {"open": "03:00", "close": "05:00"},
    ]}
    calendar = replace(CONFIG.calendar, options={**options, "custom_sessions": sessions})
    profile = replace(CONFIG.execution_profile, exit_adjustment=-1)
    slot = build_slot_from_config(
        replace(CONFIG, calendar=calendar, execution_profile=profile, microstructure=microstructure),
        base_dir=tmp_path,
    )
    args = dict(start_date="2026-01-03", end_date="2026-01-03", horizons=1)
    unmasked = UnifiedReturnLabeler.from_slot(slot).label(["BTC-USD"], "1h", **args).iloc[0]
    assert unmasked.status == "valid"
    assert unmasked.entry_timestamp == pd.Timestamp("2026-01-03T01:00:00Z")
    assert unmasked.exit_timestamp == pd.Timestamp("2026-01-03T02:00:00Z")

    masked = UnifiedReturnLabeler.from_slot(slot, apply_tradability_mask=True)
    row = masked.label(["BTC-USD"], "1h", **args).iloc[0]
    assert row.scheduled_exit_timestamp == unmasked.exit_timestamp
    if halt_at_close:
        assert row.exclusion_reason == "exit_not_tradable"
        assert pd.isna(row.forward_return)
    else:
        assert row.status == "valid"
        assert (row.entry_price, row.exit_price) == (103.0, 106.0)
        assert row.exit_timestamp == unmasked.exit_timestamp
        assert row.forward_return == 106.0 / 103.0 - 1
        opening_at_close = pd.DataFrame({
            "timestamp_utc": [row.exit_timestamp],
            "session_id": [row.signal_session_id],
            "execution_price_field": ["open"],
        })
        assert not slot.microstructure.tradability_mask(opening_at_close, instrument_id="BTC-USD").item()


def test_slot_retains_exit_schedule_beyond_the_price_query(monkeypatch):
    with duckdb.connect() as conn:
        declare_market_db(conn, 'cn_equity')
        _prices(conn, "price_data_daily", DATES)
        slot = build_jq_ashare_local(conn, start="2026-01-05", end="2026-01-09")
        read_execution_bars = slot.bar_feed.read_execution_bars
        bounds = []

        def record_bounds(instruments, frequency, *, start_utc, end_utc):
            bounds.append((start_utc, end_utc))
            return read_execution_bars(instruments, frequency, start_utc=start_utc, end_utc=end_utc)

        monkeypatch.setattr(slot.bar_feed, "read_execution_bars", record_bounds)
        labels = UnifiedReturnLabeler.from_slot(slot).label(
            ["A"], "1d", start_date=DATES[0], end_date=DATES[-1], horizons=(1, 2),
        )
        assert bounds == [(pd.Timestamp(f"{DATES[0]} 07:00Z"), pd.Timestamp(f"{DATES[-1]} 07:00Z"))]
        assert labels.signal_session_id.unique().tolist() == list(DATES)
        scheduled = labels.set_index(["signal_session_id", "horizon_bars"])
        for key in ((DATES[-1], 1), (DATES[1], 2)):
            row = scheduled.loc[key]
            assert row.scheduled_exit_timestamp == pd.Timestamp("2026-01-09 07:00Z")
            assert row.exclusion_reason == "insufficient_history"
            assert pd.isna(row.exit_timestamp)
        assert pd.isna(scheduled.loc[(DATES[-1], 2), "scheduled_exit_timestamp"])


@pytest.mark.parametrize("invalid_factor", [0, None])
def test_jq_slot_rejects_a_corrupt_pit_factor_at_an_observed_bar(invalid_factor):
    with duckdb.connect() as conn:
        declare_market_db(conn, 'cn_equity')
        _prices(conn, "price_data_daily", DATES)
        conn.execute("UPDATE price_data_daily SET factor=? WHERE stock_code='A' AND date=?",
                     [invalid_factor, DATES[1]])
        slot = build_jq_ashare_local(conn, start=DATES[0], end=DATES[-1])
        with pytest.raises(ValueError, match="pit_factor_missing_or_invalid"):
            UnifiedReturnLabeler.from_slot(slot).label(
                ["A"], "1d", start_date=DATES[0], end_date=DATES[-1], horizons=2,
            )


def test_slot_uses_only_the_public_calendar_protocol():
    with duckdb.connect() as conn:
        declare_market_db(conn, 'cn_equity')
        _prices(conn, "price_data_daily", DATES)
        slot = build_jq_ashare_local(conn, start=DATES[0], end=DATES[-1])
        calendar = slot.calendar

        class PublicCalendar:
            calendar_hash = calendar.calendar_hash
            sessions = staticmethod(calendar.sessions)
            session_at = staticmethod(calendar.session_at)
            bar_grid = staticmethod(calendar.bar_grid)

        public = PublicCalendar()
        assert isinstance(public, CalendarSlot)
        args = dict(start_date=DATES[0], end_date=DATES[-1], horizons=1)
        expected = UnifiedReturnLabeler.from_slot(slot).label(["A"], "1d", **args)
        actual = UnifiedReturnLabeler.from_slot(replace(slot, calendar=public)).label(["A"], "1d", **args)
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)

        frequency = Frequency.parse("45min")
        for strategy in ("segment_anchored", "session_clock"):
            grid = public.bar_grid(frequency, DATES[0], DATES[0], bucket_strategy=strategy)
            axis = _LabelAxis.from_slot_grid(public, grid, frequency, "ETH")
            schedule = BarSchedule(calendar, frequency, bucket_strategy=strategy).for_session(DATES[0])
            pd.testing.assert_index_equal(axis.opens, pd.DatetimeIndex(schedule.start_utc), check_names=False)
            pd.testing.assert_index_equal(axis.ends, pd.DatetimeIndex(schedule.end_utc), check_names=False)


@pytest.mark.usefixtures("warm_market_calendars")
def test_cn_futures_slot_excludes_rolls_and_uses_concrete_execution_prices():
    start, end = "2026-01-05", "2026-01-09"
    with duckdb.connect(config={"threads": 1}) as conn:
        _populate(conn, root="CU", exchange="SHFE", start=start, end=end,
                  expiries=["2026-01", "2026-03"])
        build_roll_schedule(conn, product_roots=["CU"], start="2026-01-06", end=end)
        slot = build_cn_futures_slot(conn, product_root="CU", start=start, end=end, adjustment="ratio_back",
                                     exclude_delivery_month=True)
        profile = replace(slot.microstructure.execution_profile, entry_price_field="close",
                          min_entry_offset_bars=0, exit_adjustment=0)
        labels = UnifiedReturnLabeler.from_slot(slot, profile=profile, apply_tradability_mask=True).label(
            ["CU"], "1d", start_date="2026-01-06", end_date=end, horizons=(1, 2),
        )
        rows = labels.set_index(["signal_session_id", "horizon_bars"])
        across_roll = rows.loc[("2026-01-06", 1)]
        assert across_roll.exclusion_reason == "contract_roll"
        assert pd.isna(across_roll.forward_return)
        assert pd.notna(across_roll.scheduled_exit_timestamp)
        for key, entry, exit in [(("2026-01-07", 1), 125., 127.), (("2026-01-07", 2), 125., 129.)]:
            row = rows.loc[key]
            assert row.status == "valid"
            assert (row.entry_price, row.exit_price) == (entry, exit)
            assert row.forward_return == (exit / entry - 1) * 100
        default = UnifiedReturnLabeler.from_slot(slot).label(
            ["CU"], "1d", start_date="2026-01-06", end_date=end, horizons=1,
        ).iloc[0]
        assert (default.entry_price, default.exit_price) == (124., 125.)
        assert default.forward_return == (125. / 124. - 1) * 100
        delivery = UnifiedReturnLabeler.from_slot(slot, apply_tradability_mask=True).label(
            ["CU2601.SHFE"], "1d", start_date="2026-01-06", end_date=end, horizons=1,
        ).iloc[0]
        assert delivery.exclusion_reason == "entry_not_tradable"


def test_declarative_slot_reuses_bar_window_rules_and_accepts_profile_overrides(tmp_path):
    raw = pd.DataFrame({
        "symbol": "BTC-USD",
        "time": pd.to_datetime(["2026-01-03 01:00Z", "2026-01-03 02:00Z", "2026-01-03 04:00Z"]),
        "open": [100., 103., 107.], "high": [104., 108., 111.], "low": [99., 102., 106.],
        "close": [103., 106., 110.], "volume": [12., 14., 15.],
    })
    raw.to_csv(tmp_path / "bars.csv", index=False)
    slot = build_slot_from_config(CONFIG, base_dir=tmp_path)
    day = "2026-01-03"
    args = dict(start_date=day, end_date=day, horizons=(1, 3))
    instruments = ["BTC-USD"]
    labeler = UnifiedReturnLabeler.from_slot(slot)
    default = labeler.label(instruments, "1h", **args)
    assert default.iloc[0].exclusion_reason == "missing_bar"
    factors = pd.DataFrame({
        "instrument_id": "BTC-USD",
        "timestamp_utc": pd.to_datetime([f"{day} 00:00Z", f"{day} 02:00Z"]),
        "factor_value": [np.nan, 2.],
    })
    explicit = labeler.label(instruments, "1h", start_date=day, end_date=day, horizons=1, factors=factors)
    assert explicit.signal_timestamp.tolist() == factors.timestamp_utc.tolist()
    assert explicit.exclusion_reason.tolist() == ["factor_missing", "insufficient_history"]
    override = ExecutionProfile("close", "open", 1, -1, "decimal", "endpoints_only", "cross_session")
    result = UnifiedReturnLabeler.from_slot(slot, profile=override).label(instruments, "1h", **args)
    assert result.iloc[0].exclusion_reason == "invalid_execution_order"
    across_gap = result.iloc[1]
    assert across_gap.status == "valid"
    assert (across_gap.entry_price, across_gap.exit_price) == (106., 107.)
    assert across_gap.forward_return == 107. / 106. - 1
    assert across_gap.exit_timestamp == pd.Timestamp(f"{day} 03:00Z")
    assert across_gap.scheduled_exit_timestamp == across_gap.exit_timestamp

    legacy_profile = ExecutionProfile("open", "close", 1, -1, "percent", "require_complete_bars", "same_session")
    candidate = UnifiedReturnLabeler.from_slot(slot, profile=legacy_profile, apply_tradability_mask=True)
    compared = candidate.label(instruments, "1h", **args)
    bars = slot.bar_feed.read_execution_bars(instruments, Frequency.parse("1h"),
                                             start_utc=pd.Timestamp(f"{day} 00:00Z"),
                                             end_utc=pd.Timestamp(f"{day} 23:00Z")).assign(factor_value=1.)
    baseline = BarReturnLabeler(slot.calendar, horizons=(1, 3), include_scheduled_exit=True).label(bars)
    compared = compared.drop(columns=["signal_session_id", "return_unit", "entry_return_price", "exit_return_price"]).rename(
        columns={"forward_return": "return_pct"},
    )
    pd.testing.assert_frame_equal(compared, baseline, check_exact=True)


@pytest.mark.usefixtures("warm_market_calendars")
def test_cn_futures_synthesis_forward_returns_matches_unified_labeler():
    start, end = "2026-01-05", "2026-01-09"
    with duckdb.connect(config={"threads": 1}) as conn:
        _populate(conn, root="CU", exchange="SHFE", start=start, end=end, expiries=["2026-02", "2026-03"])
        build_roll_schedule(conn, product_roots=["CU"], start="2026-01-06", end=end)
        slot = build_cn_futures_slot(
            conn, product_root="CU", start=start, end=end, adjustment="ratio_back", exclude_delivery_month=True,
        )
        profile = replace(
            slot.microstructure.execution_profile,
            entry_price_field="close",
            min_entry_offset_bars=0,
            exit_adjustment=0,
            return_unit="decimal",
        )
        unified = UnifiedReturnLabeler.from_slot(slot, profile=profile, apply_tradability_mask=False).label(
            ["CU"], "1d", start_date="2026-01-06", end_date=end, horizons=(1, 2),
        )
        days = pd.to_datetime(["2026-01-06", "2026-01-07", "2026-01-08"])
        for horizon in (1, 2):
            horizon_days = days[:len(days) - horizon + 1]
            factor_df = pd.DataFrame(
                {"alpha": [1.0] * len(horizon_days)},
                index=pd.MultiIndex.from_product([horizon_days, ["CU"]], names=["date", "stock_code"]),
            )
            expected = unified.loc[(unified.horizon_bars == horizon) & unified.status.eq("valid")].copy()
            expected_index = pd.MultiIndex.from_arrays(
                [pd.to_datetime(expected.signal_session_id), expected.instrument_id],
                names=["date", "stock_code"],
            )
            actual = synthesis_calculate_forward_returns(factor_df, None, "", "", period=horizon, slot=slot)
            pd.testing.assert_index_equal(actual.index, expected_index)
            np.testing.assert_allclose(actual.to_numpy(), expected.forward_return.to_numpy(), rtol=0, atol=1e-12)
            roll_rows = unified.loc[(unified.horizon_bars == horizon) & unified.signal_session_id.eq("2026-01-06")]
            assert roll_rows.exclusion_reason.item() == "contract_roll"
            assert (pd.Timestamp("2026-01-06"), "CU") not in actual.index


@pytest.mark.parametrize(
    ("start_date", "end_date", "apply_mask"),
    [
        pytest.param("2026-01-05", "2026-01-07", False, id="ref-01e470c2-i1-cutoff-2026-01-07"),
        pytest.param("2026-01-05", "2026-01-09", True, id="ref-01e470c2-i1-cutoff-2026-01-09-masked"),
    ],
)
def test_slot_label_prefix_invariance_blocks_post_end_date_bars(monkeypatch, start_date, end_date, apply_mask):
    """(I1): future DB bars beyond end_date never alter labels or execution_bars_sha256."""
    all_days = ("2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09", "2026-01-12", "2026-01-13")
    with duckdb.connect() as conn:
        declare_market_db(conn, "cn_equity")
        conn.execute(
            "CREATE TABLE price_data_daily (stock_code VARCHAR, date TIMESTAMP, "
            "open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, money DOUBLE, "
            "factor DOUBLE, paused BOOLEAN, high_limit DOUBLE, low_limit DOUBLE)"
        )
        conn.executemany(
            "INSERT INTO price_data_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("A", day, 100.0 + idx, 105.0 + idx, 95.0 + idx, 101.0 + idx, 1000.0, 100000.0, 1.0, False, 150.0, 50.0)
                for idx, day in enumerate(all_days)
            ],
        )
        slot = build_jq_ashare_local(conn, start=all_days[0], end=all_days[-1])
        orig_read = slot.bar_feed.read_execution_bars
        queried_bounds = []

        def tracked_read(instruments, frequency, *, start_utc, end_utc):
            queried_bounds.append((start_utc, end_utc))
            return orig_read(instruments, frequency, start_utc=start_utc, end_utc=end_utc)

        monkeypatch.setattr(slot.bar_feed, "read_execution_bars", tracked_read)
        labeler = UnifiedReturnLabeler.from_slot(slot, apply_tradability_mask=apply_mask)
        before = labeler.label(
            ["A"], "1d", start_date=start_date, end_date=end_date, horizons=(1, 2), capture_data_identity=True,
        )

        expected_end_utc = pd.Timestamp(f"{end_date} 07:00Z")
        assert queried_bounds == [(pd.Timestamp(f"{start_date} 07:00Z"), expected_end_utc)]
        assert before.attrs["raw_coverage_end_utc"] <= expected_end_utc
        tail = before.loc[before.signal_session_id.eq(end_date)]
        assert tail.status.tolist() == ["excluded", "excluded"]
        assert tail.exclusion_reason.tolist() == ["insufficient_history", "insufficient_history"]
        assert tail.exit_timestamp.isna().all()
        assert tail.scheduled_exit_timestamp.notna().all()

        # Tamper all prices and limits strictly after end_date; prefix output and digest must stay byte-identical.
        conn.execute(
            "UPDATE price_data_daily SET open=999999.0, high=999999.0, low=999999.0, close=999999.0, "
            "factor=99.0, paused=true, high_limit=999999.0, low_limit=999999.0 WHERE date > ?",
            [end_date],
        )
        after = labeler.label(
            ["A"], "1d", start_date=start_date, end_date=end_date, horizons=(1, 2), capture_data_identity=True,
        )
        pd.testing.assert_frame_equal(before, after, check_exact=True)
        assert before.attrs["execution_bars_sha256"] == after.attrs["execution_bars_sha256"]

        # Fail-closed guard: a feed leaking a post-end_date bar from the lookahead grid is rejected.
        def leaky_read(instruments, frequency, *, start_utc, end_utc):
            return orig_read(instruments, frequency, start_utc=start_utc, end_utc=pd.Timestamp("2026-01-13 07:00Z"))

        monkeypatch.setattr(slot.bar_feed, "read_execution_bars", leaky_read)
        with pytest.raises(ValueError, match="scheduled Slot session and grid"):
            labeler.label(["A"], "1d", start_date=start_date, end_date=end_date, horizons=(1, 2))


@pytest.mark.parametrize(
    ("cal_start", "cal_end", "start_date", "end_date", "expected_exits"),
    [
        pytest.param(
            "2026-01-05", "2026-01-16", "2026-01-05", "2026-01-09",
            ("2026-01-12 07:00Z", "2026-01-13 07:00Z"),
            id="ref-01e470c2-i2-weekend-boundary",
        ),
        pytest.param(
            "2025-12-29", "2026-01-09", "2025-12-29", "2025-12-31",
            ("2026-01-05 07:00Z", "2026-01-06 07:00Z"),
            id="ref-01e470c2-i2-new-year-holiday-boundary",
        ),
        pytest.param(
            "2026-01-05", "2026-01-16", "2026-01-10", "2026-01-11",
            (),
            id="ref-01e470c2-i2-empty-weekend-grid",
        ),
    ],
)
def test_slot_label_scheduled_exit_skips_non_trading_boundaries(
    cal_start, cal_end, start_date, end_date, expected_exits,
):
    """(I2): scheduled_exit_timestamp lands strictly on legal trading sessions with zero ghost bars."""
    with duckdb.connect() as conn:
        declare_market_db(conn, "cn_equity")
        conn.execute(
            "CREATE TABLE price_data_daily (stock_code VARCHAR, date TIMESTAMP, "
            "open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, money DOUBLE, "
            "factor DOUBLE, paused BOOLEAN, high_limit DOUBLE, low_limit DOUBLE)"
        )
        slot = build_jq_ashare_local(conn, start=cal_start, end=cal_end)
        if expected_exits:
            in_range_days = [day.strftime("%Y-%m-%d") for day in slot.calendar.sessions(start_date, end_date)]
            conn.executemany(
                "INSERT INTO price_data_daily VALUES (?, ?, 10.0, 11.0, 9.0, 10.5, 100.0, 1000.0, 1.0, false, 12.0, 8.0)",
                [("A", day) for day in in_range_days],
            )
        labels = UnifiedReturnLabeler.from_slot(slot).label(
            ["A"], "1d", start_date=start_date, end_date=end_date, horizons=(1, 2),
        )
        if not expected_exits:
            assert labels.empty
            assert "scheduled_exit_timestamp" in labels.columns
            return

        expected_signals = set(slot.calendar.bar_grid("1d", start_date, end_date)["timestamp_utc"])
        all_legal_bars = set(slot.calendar.bar_grid("1d")["timestamp_utc"])
        assert set(labels["signal_timestamp"]).issubset(expected_signals)
        scheduled_exits = labels["scheduled_exit_timestamp"].dropna()
        assert set(scheduled_exits).issubset(all_legal_bars)

        early = labels.loc[labels.signal_session_id.eq(start_date) & labels.horizon_bars.eq(1)].iloc[0]
        assert early["status"] == "valid"
        tail = labels.loc[labels.signal_session_id.eq(end_date)].sort_values("horizon_bars")
        assert tail["scheduled_exit_timestamp"].tolist() == [pd.Timestamp(ts) for ts in expected_exits]
        assert tail["exclusion_reason"].tolist() == ["insufficient_history", "insufficient_history"]


@pytest.mark.parametrize(
    ("calendar_id", "cal_start", "cal_end", "view", "daily_anchor", "subset_indices", "custom_sessions"),
    [
        pytest.param("XNYS", "2026-01-05", "2026-01-05", "ETH", "close", None, None, id="ref-20758ba1-c3-single-day"),
        pytest.param("XNYS", "2025-12-30", "2026-01-09", "ETH", "open", None, None, id="ref-20758ba1-c3-multiday-open-anchor"),
        pytest.param("XNYS", "2026-01-02", "2026-01-12", "ETH", "close", [0, 3, 5], None, id="ref-20758ba1-c3-noncontiguous-subset"),
        pytest.param(
            "CUSTOM_LABEL_RTH", "2026-01-05", "2026-01-07", "RTH", "close", None,
            {
                "timezone": "America/New_York",
                "segments": [{"open": "09:30", "close": "16:00"}],
                "dates": ["2026-01-05", "2026-01-06", "2026-01-07"],
                "overrides": {"2026-01-06": [{"open": "04:00", "close": "08:00"}]},
            },
            id="ref-20758ba1-c3-rth-empty-segment",
        ),
    ],
)
def test_label_axis_daily_session_calendar_parity_and_boundaries(
    calendar_id, cal_start, cal_end, view, daily_anchor, subset_indices, custom_sessions,
):
    """(I2, C2/C3): vectorized _LabelAxis.from_slot_grid() matches scalar for_session reference."""
    from utils.session_calendar import CalendarCoverageError, SessionCalendar

    kwargs = {"daily_anchor": daily_anchor}
    if custom_sessions is not None:
        kwargs.update(rth_reference_calendar="XNYS", custom_sessions=custom_sessions)
    cal = SessionCalendar(calendar_id, cal_start, cal_end, **kwargs)
    freq = Frequency.parse("1d")
    schedule = BarSchedule(cal, freq, view=view, bucket_strategy="session")
    grid = schedule.grid()
    if subset_indices is not None:
        grid = grid.iloc[subset_indices].reset_index(drop=True)

    axis = _LabelAxis.from_slot_grid(cal, grid, freq, view, "session")
    ref_slots = pd.concat([schedule.for_session(day) for day in grid.session_id.unique()], ignore_index=True)
    pd.testing.assert_index_equal(axis.keys, pd.DatetimeIndex(grid.timestamp_utc))
    pd.testing.assert_index_equal(axis.opens, pd.DatetimeIndex(ref_slots.start_utc))
    pd.testing.assert_index_equal(axis.ends, pd.DatetimeIndex(ref_slots.end_utc))
    assert np.array_equal(axis.owners, grid.session_id.to_numpy())

    bad_cov_grid = pd.DataFrame({
        "timestamp_utc": pd.DatetimeIndex(["2030-01-02T21:00Z"]),
        "session_id": ["2030-01-02"],
    })
    with pytest.raises(CalendarCoverageError):
        _LabelAxis.from_slot_grid(cal, bad_cov_grid, freq, view, "session")

    bad_date_grid = pd.DataFrame({
        "timestamp_utc": pd.DatetimeIndex(["2026-01-05T21:00Z"]),
        "session_id": ["not-a-date"],
    })
    with pytest.raises(ValueError):
        _LabelAxis.from_slot_grid(cal, bad_date_grid, freq, view, "session")


@pytest.fixture(scope="module")
def xnys_62y_label_calendar():
    from utils.session_calendar import SessionCalendar

    return SessionCalendar("XNYS", "1964-01-01", "2026-03-31")


def test_label_axis_daily_62_year_xnys_under_budget(xnys_62y_label_calendar):
    """(C5): 62-year XNYS daily _LabelAxis.from_slot_grid() completes well under 0.2s."""
    freq = Frequency.parse("1d")
    grid = BarSchedule(xnys_62y_label_calendar, freq, view="ETH", bucket_strategy="session").grid()
    t0 = time.perf_counter()
    axis = _LabelAxis.from_slot_grid(xnys_62y_label_calendar, grid, freq, "ETH", "session")
    elapsed = time.perf_counter() - t0
    assert len(axis.keys) == len(axis.opens) == len(axis.ends) == len(axis.owners) == len(grid) >= 15600
    assert str(axis.opens.dtype) == "datetime64[ns, UTC]"
    assert str(axis.ends.dtype) == "datetime64[ns, UTC]"
    assert elapsed < 0.2, f"62y _LabelAxis.from_slot_grid() took {elapsed:.4f}s (>= 0.2s)"

