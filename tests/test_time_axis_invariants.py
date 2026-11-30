"""Tier 1/2 invariant tests for time_axis monotonicity, TZ round-trip, and causal alignment."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest_and_analysis.evaluation.split import align_released_features
from backtest_and_analysis.time_series.labels import BarReturnLabeler
from utils.session_calendar import SessionCalendar
from utils.time_axis import BarSchedule, Frequency

CALENDAR_GRID_CASES = [
    ("XSHG", "2026-01-05", "2026-01-07", "15min", "ETH", "segment_anchored"),
    ("XSHG", "2026-01-05", "2026-01-07", "60min", "RTH", "session_clock"),
    ("XSHG", "2026-09-28", "2026-10-12", "1d", "ETH", "session"),
    ("NYSE", "2026-03-04", "2026-03-13", "60min", "RTH", "segment_anchored"),
    ("NYSE", "2026-10-28", "2026-11-05", "60min", "RTH", "segment_anchored"),
    ("NYSE", "2026-03-27", "2026-04-06", "1w", "ETH", "segment_anchored"),
    ("CME Globex Equity", "2026-03-05", "2026-03-11", "60min", "ETH", "segment_anchored"),
    ("CME Globex Equity", "2026-03-05", "2026-03-11", "60min", "RTH", "session_clock"),
    ("SHFE_CU", "2026-01-06", "2026-01-08", "15min", "ETH", "segment_anchored"),
    ("SHFE_CU", "2026-01-06", "2026-01-08", "60min", "ETH", "session_clock"),
    ("SHFE_CU", "2025-12-31", "2026-01-06", "60min", "ETH", "segment_anchored"),
    ("SHFE_AU", "2026-01-09", "2026-01-13", "1d", "ETH", "session"),
    ("DCE_M", "2026-01-05", "2026-01-07", "60min", "RTH", "segment_anchored"),
    ("CFFEX_IF", "2026-01-05", "2026-01-07", "15min", "RTH", "session_clock"),
    ("24/7", "2026-03-01", "2026-03-03", "60min", "ETH", "segment_anchored"),
    ("24/7", "2026-03-01", "2026-03-15", "1w", "ETH", "segment_anchored"),
]


@pytest.mark.parametrize("cal_id,start,end,freq_str,view,strategy", CALENDAR_GRID_CASES)
def test_grid_monotonic_unique_and_tz_roundtrip_reversible(
    cal_id: str, start: str, end: str, freq_str: str, view: str, strategy: str,
) -> None:
    """Generated grids are strictly increasing, unique, causal in availability, and TZ-reversible."""
    freq = Frequency.parse(freq_str)
    assert freq.is_valid and Frequency.parse(freq.canonical).canonical == freq.canonical
    cal = SessionCalendar(cal_id, start, end)
    schedule = BarSchedule(cal, freq, view=view, bucket_strategy=strategy)
    grid = schedule.grid()
    assert not grid.empty

    ts = pd.DatetimeIndex(grid["timestamp_utc"])
    assert str(ts.tz) == "UTC" and ts.is_unique and ts.is_monotonic_increasing and (ts[1:] > ts[:-1]).all()
    assert ts.tz_convert(cal.timezone).tz_convert("UTC").equals(ts)
    for row in grid.itertuples(index=False):
        assert schedule.available_at(row.timestamp_utc) >= row.timestamp_utc
        owner = cal.session_at(row.timestamp_utc, view, frequency=freq)
        assert owner is not None and owner.session_date == row.session_id


@pytest.mark.parametrize("chunk", [0, 1, 2, 3])
def test_asof_release_alignment_oracle_and_prefix_causality(chunk: int) -> None:
    """align_released_features obeys max(bar_end, published), ignores late old-bar overwrites, and matches oracle (16 seeds)."""
    for seed in range(chunk * 4, (chunk + 1) * 4):
        rng = np.random.default_rng(seed)
        ends = pd.date_range("2026-01-05 02:00Z", periods=8, freq="2h")
        offsets_h = rng.integers(-2, 4, size=len(ends))
        offsets_h[0] = -2  # early publish: published=00:00Z < bar_end=02:00Z
        offsets_h[2] = 5   # older bar published after bar[3]
        offsets_h[3] = 0   # newer bar available at end[3]=08:00Z before bar[2] at 11:00Z
        published = ends + pd.to_timedelta(offsets_h, unit="h")
        features = pd.DataFrame({"high_tf_bar_end": ends, "signal_available_at": published, "val": np.arange(1.0, 9.0) + seed})
        eff = pd.DatetimeIndex(np.maximum(ends.asi8, published.asi8), tz="UTC")
        queries = pd.DatetimeIndex(sorted({
            pd.Timestamp("2026-01-05 00:30Z"),  # after early published[0] but before bar_end[0] -> must be NaN
            eff[0] - pd.Timedelta(nanoseconds=1),
            eff[0],
            *pd.date_range("2026-01-05 03:00Z", periods=10, freq="90min"),
            eff[3],
            eff[2],  # late release of bar[2] must not overwrite already-known newer bar[3]
        }), name="signal_available_at").sort_values()

        aligned = align_released_features(features, queries)
        for q_ts in queries:
            eligible = [i for i, rel in enumerate(eff) if rel <= q_ts]
            expected_val = float(features.iloc[max(eligible, key=lambda idx: ends[idx])]["val"]) if eligible else np.nan
            np.testing.assert_allclose(aligned.loc[q_ts, "val"], expected_val, atol=0, rtol=0, equal_nan=True)

        cutoff_ts = queries[len(queries) // 2]
        tampered = features.copy()
        future_mask = eff > cutoff_ts
        tampered.loc[future_mask, "val"] = 999_999.0
        tampered.loc[future_mask, "signal_available_at"] = tampered.loc[future_mask, "signal_available_at"] + pd.Timedelta(hours=12)
        truncated = features.loc[~future_mask].reset_index(drop=True)
        q_hist = queries[queries <= cutoff_ts]
        pd.testing.assert_frame_equal(aligned.loc[q_hist], align_released_features(tampered, queries).loc[q_hist])
        pd.testing.assert_frame_equal(aligned.loc[q_hist], align_released_features(truncated, q_hist))


def test_holiday_gaps_and_missing_bars_remain_traceably_missing() -> None:
    """Closed holidays return None and omit grid rows; missing interior bars yield missing_bar."""
    cal = SessionCalendar("XSHG", "2026-09-30", "2026-10-09")
    for holiday in ("2026-10-01", "2026-10-02", "2026-10-05", "2026-10-06", "2026-10-07"):
        assert cal.session_on(holiday) is None
    assert cal.session_at(pd.Timestamp("2026-10-01T02:00Z")) is None
    assert set(BarSchedule(cal, "1d").grid()["session_id"]).isdisjoint({"2026-10-01", "2026-10-02", "2026-10-07"})

    slots = BarSchedule(cal, "60min", bucket_strategy="segment_anchored").for_session("2026-09-30")
    bars = pd.DataFrame({
        "timestamp_utc": slots.start_utc, "instrument_id": "000001.XSHE", "frequency": "60min",
        "open": 10.0, "high": 10.5, "low": 9.8, "close": 10.2, "volume": 100.0,
        "source": "synthetic", "data_version": "v1", "factor_value": 1.0,
    })
    gapped = bars.drop(index=2).reset_index(drop=True)
    labels = BarReturnLabeler(cal, horizons=[2], bucket_strategy="segment_anchored").label(
        gapped, signal_timestamps=[slots.start_utc.iloc[0]]
    )
    assert len(labels) == 1 and labels.iloc[0]["exclusion_reason"] == "missing_bar" and pd.isna(labels.iloc[0]["return_pct"])
