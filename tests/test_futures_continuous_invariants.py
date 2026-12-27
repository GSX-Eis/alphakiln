"""Tier 1/2 invariant tests for ContinuousBarSource roll-gap zero pollution and causality."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from backtest_and_analysis.time_series.labels import BarReturnLabeler
from data_pipeline.loaders.market_bar_importer import import_market_bars
from market_db_samples import declare_futures_bars
from utils.bars.continuous import ContinuousBarSource, apply_roll_adjustments
from utils.bars.futures_roll import MissingSessionCloseError, build_roll_schedule, product_metadata
from utils.session_calendar import SessionCalendar
from utils.time_axis import BarSchedule

GAP_CASES = [
    (s, gap) for s, gap in enumerate([
        0.50, 0.10, -0.30, 0.25, -0.15, 0.40, -0.20, 0.05,
        -0.40, 0.18, -0.12, 0.33, -0.25, 0.08, -0.05, 0.60,
    ])
]
CONTRACTS = ("ES2602.CME", "ES2603.CME", "ES2604.CME")
OI_TABLE = [
    (400.0, 200.0, 100.0),  # Jan 5 (pre-window)
    (400.0, 200.0, 100.0),  # Jan 6 -> ES2602
    (100.0, 500.0, 200.0),  # Jan 7 decision -> ES2603 effective Jan 8
    (100.0, 500.0, 200.0),  # Jan 8 -> ES2603
    (100.0, 200.0, 600.0),  # Jan 9 decision -> ES2604 effective Jan 12
    (100.0, 200.0, 600.0),  # Jan 12 -> ES2604
]
SESSIONS = ("2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09", "2026-01-12")
EXPECTED_CHAIN = ["ES2602.CME", "ES2602.CME", "ES2603.CME", "ES2603.CME", "ES2604.CME"]
EXPECTED_ROLLS = [False, False, True, False, True]
# Asia/Shanghai overnight session: Jan 12 session opens Sunday 2026-01-11T13:00:00Z (< 2026-01-12T00:00Z).
OVERNIGHT_SPEC = {
    "timezone": "Asia/Shanghai",
    "weekdays": [0, 1, 2, 3, 4],
    "segments": [
        {"open": "21:00", "close": "02:30", "open_day_offset": -1, "close_day_offset": 0},
        {"open": "09:00", "close": "15:00", "open_day_offset": 0, "close_day_offset": 0},
    ],
}


@pytest.fixture(scope="module")
def roll_db_template(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, pd.DatetimeIndex]:
    """Build one lightweight custom_sessions overnight futures DuckDB template (zero PMC overhead)."""
    path = tmp_path_factory.mktemp("fast-roll-tmpl") / "roll.duckdb"
    start, end = "2026-01-05", "2026-01-12"
    cal = SessionCalendar("CME_NIGHT", start, end, rth_reference_calendar="CME_NIGHT", custom_sessions=OVERNIGHT_SPEC)
    sched = BarSchedule(cal, "1d", bucket_strategy="segment_anchored")
    starts = pd.DatetimeIndex([sched.for_session(d.strftime("%Y-%m-%d")).start_utc.iloc[0] for d in cal.sessions()])
    meta = pd.DataFrame([
        {"instrument_id": cid, "asset_class": "futures", "exchange": "CME", "timezone": "Asia/Shanghai",
         "contract_expiry": m, "contract_month": m, "price_adjustment": "none", "point_value": 5.0,
         "calendar_id": "CME_NIGHT", "product_root": "ES", "rth_reference_calendar": "CME_NIGHT",
         "custom_sessions": json.dumps(OVERNIGHT_SPEC)}
        for cid, m in zip(CONTRACTS, ("2026-02", "2026-03", "2026-04"))
    ])
    frames = [
        pd.DataFrame({"instrument_id": cid, "timestamp_utc": starts, "frequency": "1d",
                      "open": 100.0, "high": 102.0, "low": 98.0, "close": 100.0, "volume": 50.0,
                      "money": 5000.0, "factor": 1.0, "open_interest": [OI_TABLE[i][idx] for i in range(len(starts))],
                      "source": "synthetic", "data_version": "v1"})
        for idx, cid in enumerate(CONTRACTS)
    ]
    with duckdb.connect(str(path), config={"threads": 1}) as conn:
        declare_futures_bars(conn, "CME", calendar_source="custom_sessions", calendar_id="CME_NIGHT", timezone="Asia/Shanghai")
        import_market_bars(conn, pd.concat(frames, ignore_index=True), meta, bucket_strategy="segment_anchored", legacy_compatibility=False)
        build_roll_schedule(conn, product_roots=["ES"], start="2026-01-06", end=end)
    return path, starts


@pytest.fixture(scope="module")
def roll_work_ctx(roll_db_template: tuple[Path, pd.DatetimeIndex], tmp_path_factory: pytest.TempPathFactory) -> tuple[duckdb.DuckDBPyConnection, pd.DatetimeIndex, list[dict], dict[str, dict]]:
    tmpl, starts = roll_db_template
    work = shutil.copy2(tmpl, tmp_path_factory.mktemp("fast-roll-work") / tmpl.name)
    conn = duckdb.connect(str(work), config={"threads": 1})
    plans = conn.execute(
        "SELECT * FROM futures_roll_schedule WHERE product_root='ES' AND effective_session_id >= '2026-01-06' ORDER BY effective_session_id"
    ).fetchdf().to_dict("records")
    by_id = product_metadata(conn, "ES").set_index("instrument_id").to_dict("index")
    try:
        yield conn, starts, plans, by_id
    finally:
        conn.close()


def _apply_seeded_prices(conn: duckdb.DuckDBPyConnection, starts: pd.DatetimeIndex, seed: int, gap_pct: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_rets = rng.normal(0.002, 0.015, size=(3, len(starts)))
    rows = []
    for idx, cid in enumerate(CONTRACTS):
        closes = 100.0 * np.cumprod(1.0 + base_rets[idx])
        if idx == 1:
            closes *= (100.0 * (1.0 + gap_pct)) / closes[2]  # Jan 7 decision day = index 2
        elif idx == 2:
            closes *= (100.0 * (1.0 - 0.5 * gap_pct)) / closes[4]  # Jan 9 decision day = index 4
        if idx == 0:
            closes[2] = 100.0
        opens = closes * (1.0 + rng.normal(0.0, 0.003, size=len(starts)))
        for ts, o_px, c_px in zip(starts, opens, closes):
            rows.append((cid, ts, float(o_px), float(max(o_px, c_px) + 1.0), float(min(o_px, c_px) - 1.0), float(c_px)))
    upd_df = pd.DataFrame(rows, columns=["instrument_id", "timestamp_utc", "open", "high", "low", "close"])
    conn.register("_upd", upd_df)
    conn.execute(
        "UPDATE market_bars_1d AS t SET open=u.open, high=u.high, low=u.low, close=u.close "
        "FROM _upd AS u WHERE t.instrument_id=u.instrument_id AND t.timestamp_utc=u.timestamp_utc"
    )
    conn.unregister("_upd")
    return upd_df[["instrument_id", "timestamp_utc", "open", "close"]]


def _assert_gap_invariants(none_df: pd.DataFrame, ratio_df: pd.DataFrame, diff_df: pd.DataFrame, raw: pd.DataFrame, gap_pct: float) -> None:
    for df in (none_df, ratio_df, diff_df):
        assert len(df) == len(EXPECTED_CHAIN)
        assert df["contract_id"].tolist() == EXPECTED_CHAIN
        assert df["is_roll_session"].tolist() == EXPECTED_ROLLS

    raw_by_key = raw.set_index(["timestamp_utc", "instrument_id"])["close"]
    assert raw_by_key.loc[(ratio_df.loc[1, "timestamp_utc"], EXPECTED_CHAIN[2])] / raw_by_key.loc[(ratio_df.loc[1, "timestamp_utc"], EXPECTED_CHAIN[1])] - 1.0 == pytest.approx(gap_pct, rel=1e-9, abs=1e-9)

    for i in range(1, len(EXPECTED_CHAIN)):
        ts_prev, ts_curr, c_curr = ratio_df.loc[i - 1, "timestamp_utc"], ratio_df.loc[i, "timestamp_utc"], EXPECTED_CHAIN[i]
        exp_ret = raw_by_key.loc[(ts_curr, c_curr)] / raw_by_key.loc[(ts_prev, c_curr)]
        exp_diff = raw_by_key.loc[(ts_curr, c_curr)] - raw_by_key.loc[(ts_prev, c_curr)]
        act_ret = ratio_df.loc[i, "close"] / ratio_df.loc[i - 1, "close"]
        act_diff = diff_df.loc[i, "close"] - diff_df.loc[i - 1, "close"]
        assert act_ret == pytest.approx(exp_ret, rel=1e-12, abs=1e-12)
        assert act_diff == pytest.approx(exp_diff, rel=0, abs=1e-11)
        if EXPECTED_ROLLS[i]:
            assert abs((none_df.loc[i, "close"] / none_df.loc[i - 1, "close"] - 1.0) - (act_ret - 1.0)) > 0.03
            assert abs((none_df.loc[i, "close"] - none_df.loc[i - 1, "close"]) - act_diff) > 1.0


@pytest.mark.parametrize("chunk", list(range(8)))
def test_roll_adjustment_gap_zero_pollution_and_causality(
    roll_work_ctx: tuple[duckdb.DuckDBPyConnection, pd.DatetimeIndex, list[dict], dict[str, dict]], chunk: int,
) -> None:
    """Verify all 16 seeded roll gaps (8 chunks x 2) for zero gap pollution and overnight causality."""
    conn, starts, plans, by_id = roll_work_ctx
    fut_ts = starts[-1].to_pydatetime()
    for seed, gap_pct in GAP_CASES[chunk * 2 : (chunk + 1) * 2]:
        raw = _apply_seeded_prices(conn, starts, seed, gap_pct)
        raw_idx = raw.set_index(["timestamp_utc", "instrument_id"])
        rows = []
        for sess, ts, cid, is_roll in zip(SESSIONS, starts[1:], EXPECTED_CHAIN, EXPECTED_ROLLS):
            px = raw_idx.loc[(ts, cid)]
            rows.append({"timestamp_utc": ts, "session_id": sess, "contract_id": cid, "is_roll_session": is_roll,
                         "open": px["open"], "high": px["close"] + 1.0, "low": px["open"] - 1.0, "close": px["close"]})
        none_df = pd.DataFrame(rows)
        ratio_df, diff_df = none_df.copy(), none_df.copy()
        apply_roll_adjustments(conn, ratio_df, plans, by_id, "ratio_back_adjust")
        apply_roll_adjustments(conn, diff_df, plans, by_id, "diff_back_adjust")
        _assert_gap_invariants(none_df, ratio_df, diff_df, raw, gap_pct)

        hist_ratio_base, hist_diff_base = none_df.iloc[:4].copy(), none_df.iloc[:4].copy()
        apply_roll_adjustments(conn, hist_ratio_base, plans[:4], by_id, "ratio_back_adjust")
        apply_roll_adjustments(conn, hist_diff_base, plans[:4], by_id, "diff_back_adjust")
        before_fut = conn.execute("SELECT close FROM market_bars_1d WHERE timestamp_utc >= ? ORDER BY instrument_id", [fut_ts]).fetchall()
        conn.execute("UPDATE market_bars_1d SET open=open*100.0, close=close*100.0 WHERE timestamp_utc >= ?", [fut_ts])
        after_fut = conn.execute("SELECT close FROM market_bars_1d WHERE timestamp_utc >= ? ORDER BY instrument_id", [fut_ts]).fetchall()
        assert len(after_fut) == len(CONTRACTS) and after_fut != before_fut

        hist_ratio_mut, hist_diff_mut = none_df.iloc[:4].copy(), none_df.iloc[:4].copy()
        apply_roll_adjustments(conn, hist_ratio_mut, plans[:4], by_id, "ratio_back_adjust")
        apply_roll_adjustments(conn, hist_diff_mut, plans[:4], by_id, "diff_back_adjust")
        pd.testing.assert_frame_equal(hist_ratio_mut, hist_ratio_base)
        pd.testing.assert_frame_equal(hist_diff_mut, hist_diff_base)


@pytest.mark.parametrize("rule,source_key", [("max_oi", "oi_sources"), ("max_volume", "volume_sources")])
def test_cold_start_checks_entire_decision_window(roll_db_template, tmp_path, rule, source_key):
    template, starts = roll_db_template
    db = shutil.copy2(template, tmp_path / template.name)
    with duckdb.connect(str(db), config={"threads": 1}) as conn:
        conn.execute("DELETE FROM futures_roll_schedule")
        # Jan 6-9 leaders: front, middle, middle, middle. Friday's decision takes effect on Monday.
        front, middle, _ = CONTRACTS
        conn.execute("UPDATE market_bars_1d SET open_interest=900 WHERE instrument_id=? AND timestamp_utc=?",
                     [middle, starts[4]])
        conn.execute("UPDATE market_bars_1d SET volume=open_interest")
        args = dict(product_roots=["ES"], start="2026-01-09", end="2026-01-12", rule=rule, confirm_days=3)
        build_roll_schedule(conn, **args)
        rows = conn.execute("SELECT effective_session_id, decision_session_id, from_contract, to_contract, "
                            "rule_params FROM futures_roll_schedule ORDER BY 1").fetchall()
        assert [row[:4] for row in rows] == [
            ("2026-01-09", "2026-01-08", None, middle),
            ("2026-01-12", "2026-01-09", middle, middle),
        ]
        assert json.loads(rows[0][4])[source_key] == {
            f"{day}/{contract}": "market_bars_1d" for day in SESSIONS[:3] for contract in CONTRACTS
        }
        conn.execute("DELETE FROM market_bars_1d WHERE instrument_id=? AND timestamp_utc=?", [front, starts[1]])
        with pytest.raises(MissingSessionCloseError, match=r"Session=2026-01-06 contract=ES2602\.CME"):
            build_roll_schedule(conn, **args)


@pytest.mark.parametrize("gap", [0, 50, -30])
def test_cold_start_then_confirmed_roll_returns(roll_db_template, tmp_path, gap):
    """NERE-3417: compare the continuous return with closing and reopening across the weekend."""
    template, starts = roll_db_template
    _, old, new = CONTRACTS
    with duckdb.connect(str(shutil.copy2(template, tmp_path / template.name)), config={"threads": 1}) as conn:
        conn.execute("DELETE FROM futures_roll_schedule")
        # Jan 5-9 winners: front, old, old, new, new. Only Monday should roll.
        for i, contract in [(1, old), (3, new)]:
            conn.execute("UPDATE market_bars_1d SET open_interest=900 WHERE timestamp_utc=? AND instrument_id=?",
                         [starts[i], contract])
        entry = 100.0 + gap
        # Both contracts open at Friday's close. The new contract gains 2% after the roll.
        for i, contract, opening, closing in [
            (2, old, 98.0, 98.0), (3, old, 101.0, 101.0),
            (4, new, entry, entry), (5, new, entry, entry * 1.02),
        ]:
            conn.execute("UPDATE market_bars_1d SET open=?, high=?, low=?, close=? "
                         "WHERE timestamp_utc=? AND instrument_id=?",
                         [opening, closing + 1, opening - 1, closing, starts[i], contract])
        build_roll_schedule(conn, product_roots=["ES"], start="2026-01-07", end="2026-01-12", confirm_days=2)
        bars = ContinuousBarSource(conn).read("ES", "1d", "2026-01-07", "2026-01-12", adjust="ratio_back_adjust")
        assert bars["contract_id"].tolist() == [old, old, old, new]
        assert bars["is_roll_session"].tolist() == [False, False, False, True]
        raw = conn.execute("SELECT timestamp_utc, instrument_id, close FROM market_bars_1d").fetchdf()
        prices = raw.pivot(index="timestamp_utc", columns="instrument_id", values="close")
        assert prices.loc[starts[4], new] - prices.loc[starts[4], old] == gap
        opens = conn.execute(
            "SELECT instrument_id, open FROM market_bars_1d WHERE timestamp_utc=?",
            [starts[-1]],
        ).fetchdf().set_index("instrument_id")["open"]
        np.testing.assert_array_equal(opens[[old, new]], prices.loc[starts[-2], [old, new]])
        roll_return = (opens[old] / prices.loc[starts[-2], old]
                       * prices.loc[starts[-1], new] / opens[new] - 1)
        returns = bars["close"].pct_change().iloc[1:]
        old_leg = prices.loc[starts[2:5], old].pct_change().dropna()
        np.testing.assert_allclose(returns.iloc[:-1], old_leg, rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            [opens[new] - opens[old], roll_return],
            [gap, returns.iloc[-1]],
            rtol=0, atol=1e-12,
        )
        assert bars["close"].iloc[-1] / bars["close"].iloc[0] == pytest.approx(100 / 98 * 1.02)


def test_continuous_source_c3_gap_and_cross_roll_label(
    roll_work_ctx: tuple[duckdb.DuckDBPyConnection, pd.DatetimeIndex, list[dict], dict[str, dict]],
) -> None:
    """Full ContinuousBarSource + BarReturnLabeler verification on C3 +50% roll gap."""
    conn, starts, _, _ = roll_work_ctx
    raw = _apply_seeded_prices(conn, starts, seed=0, gap_pct=0.50)
    source = ContinuousBarSource(conn)
    none_df = source.read("ES", "1d", "2026-01-06", "2026-01-12", adjust="none")
    ratio_df = source.read("ES", "1d", "2026-01-06", "2026-01-12", adjust="ratio_back_adjust")
    diff_df = source.read("ES", "1d", "2026-01-06", "2026-01-12", adjust="diff_back_adjust")
    _assert_gap_invariants(none_df, ratio_df, diff_df, raw, 0.50)

    bars_for_label = ratio_df.assign(factor_value=1.0)
    labels = BarReturnLabeler(source.get_calendars(bars_for_label), horizons=[1], boundary_policy="cross_session",
                              bucket_strategy="session", continuous_source=source).label(bars_for_label, signal_timestamps=[ratio_df.loc[1, "timestamp_utc"]])
    assert len(labels) == 1 and labels.iloc[0]["status"] == "valid"
    raw_c0 = raw.loc[raw["instrument_id"] == EXPECTED_CHAIN[0]].set_index("timestamp_utc")
    t_roll = ratio_df.loc[2, "timestamp_utc"]
    assert labels.iloc[0]["entry_price"] == pytest.approx(raw_c0.loc[t_roll, "open"])
    assert labels.iloc[0]["exit_price"] == pytest.approx(raw_c0.loc[t_roll, "close"])


@pytest.mark.parametrize("adjust", ["none", "ratio_back_adjust", "diff_back_adjust"])
def test_continuous_source_overnight_causality(
    roll_db_template: tuple[Path, pd.DatetimeIndex], tmp_path: Path, adjust: str,
) -> None:
    """Full ContinuousBarSource overnight causality under starts[-1] mutation, schedule deletion, and bar truncation."""
    tmpl, starts = roll_db_template
    assert starts[-1] == pd.Timestamp("2026-01-11T13:00:00Z")
    db = shutil.copy2(tmpl, tmp_path / tmpl.name)
    with duckdb.connect(str(db), config={"threads": 1}) as conn:
        _apply_seeded_prices(conn, starts, seed=0, gap_pct=0.50)
        source = ContinuousBarSource(conn)
        hist_args = ("ES", "1d", "2026-01-06", "2026-01-09")
        baseline = source.read(*hist_args, adjust=adjust)
        before_fut = conn.execute("SELECT close FROM market_bars_1d WHERE timestamp_utc >= ? ORDER BY instrument_id", [starts[-1].to_pydatetime()]).fetchall()
        conn.execute("UPDATE market_bars_1d SET open=open*100.0, close=close*100.0 WHERE timestamp_utc >= ?", [starts[-1].to_pydatetime()])
        assert conn.execute("SELECT close FROM market_bars_1d WHERE timestamp_utc >= ? ORDER BY instrument_id", [starts[-1].to_pydatetime()]).fetchall() != before_fut
        pd.testing.assert_frame_equal(baseline, source.read(*hist_args, adjust=adjust))
        assert len(conn.execute("DELETE FROM futures_roll_schedule WHERE effective_session_id > '2026-01-09' RETURNING effective_session_id").fetchall()) == 1
        pd.testing.assert_frame_equal(baseline, source.read(*hist_args, adjust=adjust))
        conn.execute("DELETE FROM market_bars_1d WHERE timestamp_utc >= ?", [starts[-1].to_pydatetime()])
        pd.testing.assert_frame_equal(baseline, source.read(*hist_args, adjust=adjust))
