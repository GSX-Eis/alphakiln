"""Spec-First tests for unified portfolio metrics kernel and execution_record metrics (S1b)."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import backtest_and_analysis.execution_record as exec_rec_pkg
from backtest_and_analysis.evaluation.cross_section import evaluate_cross_section
from backtest_and_analysis.evaluation.gates.generic import _extract_portfolio_stat
from backtest_and_analysis.evaluation.panel import EvaluationPanel
from backtest_and_analysis.evaluation.portfolio_metrics import (
    _build_portfolio_metrics_from_bars,
    compute_cross_section_portfolio_metrics,
)
from backtest_and_analysis.evaluation.time_series import evaluate_time_series
from backtest_and_analysis.execution_record.metrics import (
    _daily_turnover_from_fills,
    _group_session_dates,
    compute_equity_and_drawdown,
    compute_record_metrics,
    summarize_window,
    summarize_yearly,
)
from utils.contracts.execution_record import (
    SCHEMA_VERSION,
    TABLE_SCHEMAS,
    BackendId,
    ExecutionRecord,
    ExecutionRecordError,
    ExecutionRecordMetadata,
)
from utils.session_calendar import SessionCalendar

_SHA_A, _SHA_B, _SHA_C, _SHA_D = "a" * 64, "b" * 64, "c" * 64, "d" * 64
_DATES = ["2023-12-28", "2023-12-29", "2024-01-02", "2024-01-03", "2024-01-04"]
_F_CS = np.array([[1., 2., 3., 4.], [4., 3., 2., 1.], [1.5, .5, 3.5, 2.5], [2., 4., 1., 3.], [3., 1., 4., 2.]])
_R_CS = np.array([[.01, -.02, .03, .04], [-.01, .02, -.015, .005], [.02, .01, -.01, .03], [-.005, .015, .02, -.01], [.01, -.01, .025, .015]])

# Frozen dev baseline (f663952b / 5d74b1e0) full-field goldens for Spec-First #1.
_TS_ISO = [f"{d}T00:00:00" for d in _DATES]
_CS_COUNTS = {"long_mean": 2.0, "long_median": 2.0, "long_min": 2, "short_mean": 2.0, "short_median": 2.0, "short_min": 2, "n_periods": 5}
_CS_SERIES = {"timestamps": _TS_ISO, "long_count": [2] * 5, "short_count": [2] * 5, "granularity": "period"}
_DEV_GOLDEN_CS = {
    "scope": "cross_sectional", "instrument_id": None, "horizon_bars": 1, "book": 1.0, "capital_base": 0.5,
    "status": "ok", "n_days": 5, "n_periods": 5, "sharpe": 6.128749632053974, "returns": 2.0159999999999996,
    "drawdown": 0.020000000000000004, "turnover": 1.875, "margin_bps": 26.66666666666666, "fitness": 6.355013947328701,
    "yearly": [
        {"year": 2023, "n_days": 2, "sharpe": 9.728309205612247, "returns": 4.094999999999999, "turnover": 2.0, "drawdown": 0.0025000000000000022},
        {"year": 2024, "n_days": 3, "sharpe": 2.0000000000000004, "returns": 0.6300000000000002, "turnover": 1.8333333333333333, "drawdown": 0.0175},
    ],
    "long_short_count": _CS_COUNTS, "count_series": _CS_SERIES, "annual_trading_days": 252.0,
}
_DEV_GOLDEN_TS = {
    "instruments": {
        "X": {
            "scope": "per_instrument", "instrument_id": "X", "horizon_bars": 1, "book": 1.0, "capital_base": 1.0,
            "status": "ok", "n_days": 5, "n_periods": 5, "sharpe": 2.0110825152671374e-16, "returns": 4.3715031594615544e-17,
            "drawdown": 0.025, "turnover": 1.25, "margin_bps": 1.734723475976807e-15, "fitness": 1.1892968866438652e-24,
            "yearly": [
                {"year": 2023, "n_days": 2, "sharpe": 3.7416573867739413, "returns": 1.26, "turnover": 0.0, "drawdown": 0.01},
                {"year": 2024, "n_days": 3, "sharpe": -5.0839112744179396, "returns": -0.8399999999999999, "turnover": 1.6666666666666667, "drawdown": 0.015},
            ],
            "long_short_count": {"long_mean": 0.6, "long_median": 1.0, "long_min": 0, "short_mean": 0.2, "short_median": 0.0, "short_min": 0, "n_periods": 5},
            "count_series": {"timestamps": _TS_ISO, "long_count": [1, 1, 0, 1, 0], "short_count": [0, 0, 1, 0, 0], "granularity": "period"},
            "annual_trading_days": 252.0,
        },
        "Y": {
            "scope": "per_instrument", "instrument_id": "Y", "horizon_bars": 1, "book": 1.0, "capital_base": 1.0,
            "status": "ok", "n_days": 5, "n_periods": 5, "sharpe": 33.721654763667814, "returns": 4.787999999999999,
            "drawdown": 0.0, "turnover": 1.5, "margin_bps": 158.33333333333331, "fitness": 60.24767879346059,
            "yearly": [
                {"year": 2023, "n_days": 2, "sharpe": 22.449944320643656, "returns": 5.04, "turnover": 2.0, "drawdown": 0.0},
                {"year": 2024, "n_days": 3, "sharpe": 38.1051177665153, "returns": 4.62, "turnover": 1.3333333333333333, "drawdown": 0.0},
            ],
            "long_short_count": {"long_mean": 0.6, "long_median": 1.0, "long_min": 0, "short_mean": 0.4, "short_median": 0.0, "short_min": 0, "n_periods": 5},
            "count_series": {"timestamps": _TS_ISO, "long_count": [0, 1, 1, 0, 1], "short_count": [1, 0, 0, 1, 0], "granularity": "period"},
            "annual_trading_days": 252.0,
        },
    },
    "summary": {
        "scope": "multi_instrument_summary", "instrument_id": None, "horizon_bars": 1, "book": 1.0, "capital_base": 1.0,
        "status": "ok", "n_days": 5, "n_periods": 5, "sharpe": 16.860827381833907, "returns": 2.3939999999999997,
        "drawdown": 0.0125, "turnover": 1.375, "margin_bps": 79.16666666666666, "fitness": 30.123839396730293,
        "yearly": [
            {"year": 2023, "n_days": 2, "sharpe": 13.095800853708798, "returns": 3.15, "turnover": 1.0, "drawdown": 0.005},
            {"year": 2024, "n_days": 3, "sharpe": 16.51060324604868, "returns": 1.8900000000000001, "turnover": 1.5, "drawdown": 0.0075},
        ],
        "long_short_count": {"long_mean": 1.2, "long_median": 1.0, "long_min": 1, "short_mean": 0.6, "short_median": 1.0, "short_min": 0, "n_periods": 5},
        "count_series": {"timestamps": _TS_ISO, "long_count": [1, 2, 1, 1, 1], "short_count": [1, 0, 1, 1, 0], "granularity": "period"},
        "annual_trading_days": 252.0,
    },
}


def _utc(ymd: str, hour: int = 15, minute: int = 0, second: int = 0) -> datetime:
    y, m, d = (int(x) for x in ymd.split("-"))
    return datetime(y, m, d, hour, minute, second, tzinfo=timezone.utc)


def _empty(name: str) -> pa.Table:
    return pa.Table.from_arrays([pa.array([], type=f.type) for f in TABLE_SCHEMAS[name]], schema=TABLE_SCHEMAS[name])


def _sample_tables() -> dict[str, pa.Table]:
    pnls = [100.0, -50.0, 200.0, -80.0, 150.0]
    return {
        "fills": pa.table({
            "fill_id": ["f1", "f2"],
            "timestamp_utc": [_utc("2023-12-28", 10), _utc("2024-01-02", 10)],
            "instrument_id": ["rb2505", "rb2505"],
            "side": ["BUY", "SELL"],
            "qty": [2.0, 1.0],
            "price": [3500.0, 3550.0],
            "multiplier": [10.0, 10.0],
            "fee": [3.5, 1.8],
            "leg_id": ["near", None],
            "spread_group_id": ["rb_cal_1", None],
            "fill_kind": ["regular", "regular"],
        }, schema=TABLE_SCHEMAS["fills"]),
        "daily_positions": pa.table({
            "session_date": ["2023-12-28", "2023-12-29", "2024-01-02"],
            "instrument_id": ["rb2505"] * 3,
            "qty": [2.0, 2.0, 1.0],
        }, schema=TABLE_SCHEMAS["daily_positions"]),
        "equity": pa.table({
            "timestamp_utc": [_utc(d) for d in _DATES],
            "session_date": _DATES,
            "equity": [100_000.0 + s for s in np.cumsum(pnls)],
            "pnl": pnls,
        }, schema=TABLE_SCHEMAS["equity"]),
        "costs": pa.table({
            "session_date": ["2023-12-28", "2024-01-02"],
            "commission": [3.5, 1.8],
            "slippage": [0.5, 0.2],
            "other": [0.0, 0.0],
        }, schema=TABLE_SCHEMAS["costs"]),
    }


def _make_record(tables: dict[str, pa.Table]) -> ExecutionRecord:
    meta = ExecutionRecordMetadata(
        SCHEMA_VERSION, _SHA_A, _SHA_B, _SHA_C, BackendId.NAUTILUS, "1.231.0", _SHA_D,
        {k: {"file": f"{k}.parquet", "sha256": _SHA_A} for k in TABLE_SCHEMAS},
    )
    return ExecutionRecord(
        meta, tables["fills"], tables["daily_positions"], tables["equity"], tables["costs"],
        tables.get("cashflows", _empty("cashflows")),
    )


@pytest.fixture(scope="module")
def utc_day_cal() -> SessionCalendar:
    return SessionCalendar(
        "SYNTH_UTC_DAY", "2023-12-28", "2024-01-05",
        custom_sessions={
            "timezone": "UTC", "weekdays": [0, 1, 2, 3, 4],
            "segments": [{"open": "09:00", "close": "15:00", "open_day_offset": 0, "close_day_offset": 0}],
        },
    )


@pytest.fixture(scope="module")
def night_fut_cal() -> SessionCalendar:
    return SessionCalendar(
        "SYNTH_NIGHT_FUT", "2026-01-05", "2026-01-16",
        custom_sessions={
            "timezone": "Asia/Shanghai", "weekdays": [0, 1, 2, 3, 4],
            "segments": [
                {"open": "21:00", "close": "23:00", "open_day_offset": -1, "close_day_offset": -1},
                {"open": "09:00", "close": "15:00", "open_day_offset": 0, "close_day_offset": 0},
            ],
        },
    )


def test_spec1_dev_baseline_golden_parity() -> None:
    """Spec-First #1: Frozen dev baseline PortfolioMetrics match bit-for-bit across all fields, modes & gate stats."""
    assert not hasattr(exec_rec_pkg, "compute_record_metrics")
    assert not hasattr(exec_rec_pkg, "summarize_window")

    idx_cs = pd.MultiIndex.from_product([pd.DatetimeIndex(_DATES), list("ABCD")], names=["datetime", "asset"])
    p_cs = EvaluationPanel.from_long(pd.DataFrame({"factor": _F_CS.ravel(), 1: _R_CS.ravel()}, index=idx_cs))
    d_cs = evaluate_cross_section(p_cs, hac_lag=0, n_quantiles=2).portfolio_metrics.to_dict()  # type: ignore[union-attr]
    assert d_cs == _DEV_GOLDEN_CS
    assert _extract_portfolio_stat(d_cs, "sharpe") == _DEV_GOLDEN_CS["sharpe"]
    assert _extract_portfolio_stat(d_cs, "worst_year_sharpe") == _DEV_GOLDEN_CS["yearly"][1]["sharpe"]
    assert _extract_portfolio_stat(d_cs, "long_count_min") == 2.0 and _extract_portfolio_stat(d_cs, "short_count_min") == 2.0

    f_ts = np.array([[1., -1.], [2., 1.], [-1., 2.], [1., -2.], [0., 1.]])
    r_ts = np.array([[.02, -.01], [-.01, .03], [.015, .02], [.005, -.025], [.01, .01]])
    idx_ts = pd.MultiIndex.from_product([pd.DatetimeIndex(_DATES), ["X", "Y"]], names=["datetime", "asset"])
    d_ts = evaluate_time_series(
        EvaluationPanel.from_long(pd.DataFrame({"factor": f_ts.ravel(), 1: r_ts.ravel()}, index=idx_ts)),
        None, block_length=1,
    ).portfolio_metrics.to_dict()  # type: ignore[union-attr]
    assert d_ts == _DEV_GOLDEN_TS

    def _degenerate_golden(status: str, n_periods: int) -> dict[str, object]:
        empty_counts = {"long_mean": None, "long_median": None, "long_min": None, "short_mean": None, "short_median": None, "short_min": None, "n_periods": 0}
        return {
            "scope": "cross_sectional", "instrument_id": None, "horizon_bars": 1, "book": 1.0, "capital_base": 0.5,
            "status": status, "n_days": 0, "n_periods": n_periods, "sharpe": None, "returns": None,
            "drawdown": None, "turnover": None, "margin_bps": None, "fitness": None, "yearly": [],
            "long_short_count": empty_counts if n_periods == 0 else _CS_COUNTS,
            "count_series": None if n_periods == 0 else _CS_SERIES,
            "annual_trading_days": 252.0,
        }

    p_empty = EvaluationPanel.from_long(
        pd.DataFrame(
            {"factor": pd.Series(dtype=float), 1: pd.Series(dtype=float)},
            index=pd.MultiIndex.from_arrays([pd.DatetimeIndex([]), pd.Index([])], names=["datetime", "asset"]),
        )
    )
    assert evaluate_cross_section(p_empty, hac_lag=0, n_quantiles=2).portfolio_metrics.to_dict() == _degenerate_golden("empty_panel", 0)  # type: ignore[union-attr]
    assert evaluate_cross_section(
        EvaluationPanel.from_long(pd.DataFrame({"factor": _F_CS.ravel(), 2: _R_CS.ravel()}, index=idx_cs)),
        hac_lag=0, n_quantiles=2,
    ).portfolio_metrics.to_dict() == _degenerate_golden("horizon_1_not_present", 5)  # type: ignore[union-attr]
    assert compute_cross_section_portfolio_metrics(
        p_cs, eligible=np.isfinite(p_cs.factor), direction=1, session_calendar_conflict=True,
    ).to_dict() == _degenerate_golden("conflicting_session_calendars", 5)


def test_spec2_differential_parity_eval_vs_record_metrics(utc_day_cal: SessionCalendar) -> None:
    """Spec-First #2: Identical daily pnl/turnover via eval kernel vs compute_record_metrics match bit-for-bit."""
    tables = _sample_tables()
    daily_pnl = np.array([100.0, -50.0, 200.0, -80.0, 150.0], dtype=np.float64)
    daily_to = np.array([70_000.0, 0.0, 35_500.0, 0.0, 0.0], dtype=np.float64)
    dates_arr = np.array(_DATES, dtype=object)

    eval_pm = _build_portfolio_metrics_from_bars(
        scope="cross_sectional", instrument_id=None, book=100_000.0, capital_base=100_000.0,
        bar_pnl=daily_pnl, bar_turnover=daily_to,
        long_count=np.array([1, 1, 1, 0, 0], dtype=np.intp),
        short_count=np.zeros(5, dtype=np.intp),
        datetimes=pd.DatetimeIndex(_DATES), session_dates=dates_arr, has_horizon_1=True,
    )
    rec_pm = compute_record_metrics(
        _make_record(tables), book=100_000.0, capital_base=100_000.0, session_calendar=utc_day_cal,
    )
    for field in ("status", "n_days", "n_periods", "sharpe", "returns", "drawdown", "turnover", "margin_bps", "fitness", "yearly"):
        assert getattr(rec_pm, field) == getattr(eval_pm, field)
    assert (rec_pm.sharpe, rec_pm.returns, rec_pm.drawdown, rec_pm.turnover, rec_pm.margin_bps, rec_pm.fitness) == summarize_window(
        daily_pnl, daily_to, book=100_000.0, capital_base=100_000.0,
    )

    # Empty fills never fall back to daily_positions diffs and do not require session_calendar.
    no_fills = {**tables, "fills": _empty("fills")}
    pm_no_fills = compute_record_metrics(_make_record(no_fills), book=100_000.0, capital_base=100_000.0)
    assert pm_no_fills.turnover == 0.0 and pm_no_fills.margin_bps is None


@pytest.mark.parametrize("cutoff", [2, 3])
def test_spec3_i1_prefix_invariance_truncation_and_future_mutation(cutoff: int, utc_day_cal: SessionCalendar) -> None:
    """Spec-First #3 (I1): Truncating or mutating t > T1 (pnl & fills) leaves t <= T1 series and prefix metrics identical."""
    full = _sample_tables()
    pnl = full["equity"]["pnl"].to_numpy(zero_copy_only=False).astype(np.float64)
    c_full, d_full = compute_equity_and_drawdown(pnl, capital_base=100_000.0)
    mut_pnl = pnl.copy()
    mut_pnl[cutoff:] = [1e6, -9e5, 5e5][: len(mut_pnl) - cutoff]
    c_mut, d_mut = compute_equity_and_drawdown(mut_pnl, capital_base=100_000.0)
    c_pref, d_pref = compute_equity_and_drawdown(pnl[:cutoff], capital_base=100_000.0)
    np.testing.assert_array_equal(c_full[:cutoff], c_mut[:cutoff])
    np.testing.assert_array_equal(d_full[:cutoff], d_mut[:cutoff])
    np.testing.assert_array_equal(c_full[:cutoff], c_pref)
    np.testing.assert_array_equal(d_full[:cutoff], d_pref)

    cut_ts = full["equity"]["timestamp_utc"][cutoff - 1].as_py()
    cut_date = full["equity"]["session_date"][cutoff - 1].as_py()
    trunc = {
        "fills": full["fills"].filter(pa.array([t <= cut_ts for t in full["fills"]["timestamp_utc"].to_pylist()])),
        "daily_positions": full["daily_positions"].filter(pa.array([d <= cut_date for d in full["daily_positions"]["session_date"].to_pylist()])),
        "equity": full["equity"].slice(0, cutoff),
        "costs": full["costs"].filter(pa.array([d <= cut_date for d in full["costs"]["session_date"].to_pylist()])),
    }
    mut_fills_dict = full["fills"].to_pydict()
    mut_fills_dict["fill_id"].append("f_future")
    mut_fills_dict["timestamp_utc"].append(_utc(_DATES[-1], 11))
    mut_fills_dict["instrument_id"].append("rb2505")
    mut_fills_dict["side"].append("BUY")
    mut_fills_dict["qty"].append(999.0)
    mut_fills_dict["price"].append(9999.0)
    mut_fills_dict["multiplier"].append(10.0)
    mut_fills_dict["fee"].append(50.0)
    mut_fills_dict["leg_id"].append(None)
    mut_fills_dict["spread_group_id"].append(None)
    mut_fills_dict["fill_kind"].append("regular")
    mut_fills = pa.table(mut_fills_dict, schema=TABLE_SCHEMAS["fills"])
    mut_eq = pa.table({
        "timestamp_utc": full["equity"]["timestamp_utc"],
        "session_date": full["equity"]["session_date"],
        "equity": (100_000.0 + np.cumsum(mut_pnl)).tolist(),
        "pnl": mut_pnl.tolist(),
    }, schema=TABLE_SCHEMAS["equity"])
    mut_trunc = {
        **trunc,
        "fills": mut_fills.filter(pa.array([t <= cut_ts for t in mut_fills["timestamp_utc"].to_pylist()])),
        "equity": mut_eq.slice(0, cutoff),
    }
    pm_trunc = compute_record_metrics(_make_record(trunc), book=100_000.0, capital_base=100_000.0, session_calendar=utc_day_cal)
    pm_mut_trunc = compute_record_metrics(_make_record(mut_trunc), book=100_000.0, capital_base=100_000.0, session_calendar=utc_day_cal)
    assert pm_trunc == pm_mut_trunc
    assert pm_trunc.drawdown == float(np.max(d_pref))
    pref_dates = np.array(_DATES[:cutoff], dtype=object)
    pref_to = np.array([70_000.0, 0.0, 35_500.0][:cutoff], dtype=np.float64)
    assert (pm_trunc.sharpe, pm_trunc.returns, pm_trunc.drawdown, pm_trunc.turnover, pm_trunc.margin_bps, pm_trunc.fitness) == summarize_window(
        pnl[:cutoff], pref_to, book=100_000.0, capital_base=100_000.0,
    )
    assert pm_trunc.yearly == summarize_yearly(pnl[:cutoff], pref_dates, pref_to, pref_dates, book=100_000.0, capital_base=100_000.0)


def test_spec3_i1_future_fill_qty_cannot_change_turnover_prefix(utc_day_cal: SessionCalendar) -> None:
    """Gate 1 Blocker 3 (I1): Mutating future fill qty in full table leaves t <= T1 daily turnover unchanged."""
    tables = _sample_tables()
    fills = tables["fills"]
    col = fills.schema.get_field_index("qty")
    changed = fills.set_column(col, fills.schema.field(col), pa.array([2.0, 1e6]))
    dates = np.array(_DATES, dtype=object)
    day, _ = _group_session_dates(dates)
    eq_ts = tables["equity"]["timestamp_utc"].cast(pa.int64()).to_numpy()
    original, _ = _daily_turnover_from_fills(_make_record(tables), day, eq_ts, session_calendar=utc_day_cal)
    modified, _ = _daily_turnover_from_fills(_make_record({**tables, "fills": changed}), day, eq_ts, session_calendar=utc_day_cal)
    np.testing.assert_array_equal(original[:2], [70_000.0, 0.0])
    np.testing.assert_array_equal(modified[:2], original[:2])
    assert modified[2] == 35_500_000_000.0


@pytest.mark.parametrize("case", ["empty", "all_nan_pnl", "single_day"])
def test_spec4_degenerate_record_semantics(case: str) -> None:
    """Spec-First #4: Empty, all-NaN pnl, and 1-day records match eval kernel status and None semantics."""
    base = {k: _empty(k) for k in TABLE_SCHEMAS}
    if case == "all_nan_pnl":
        base["equity"] = pa.table({
            "timestamp_utc": [_utc("2024-01-02"), _utc("2024-01-03")],
            "session_date": ["2024-01-02", "2024-01-03"],
            "equity": [100.0, 100.0],
            "pnl": [np.nan, np.nan],
        }, schema=TABLE_SCHEMAS["equity"])
    elif case == "single_day":
        base["equity"] = pa.table({
            "timestamp_utc": [_utc("2024-01-02")],
            "session_date": ["2024-01-02"],
            "equity": [101.0],
            "pnl": [1.0],
        }, schema=TABLE_SCHEMAS["equity"])
    pm = compute_record_metrics(_make_record(base), book=100.0, capital_base=100.0)
    if case == "empty":
        assert pm.status == "empty_panel" and pm.n_days == 0 and pm.n_periods == 0
        assert (pm.sharpe, pm.returns, pm.drawdown, pm.turnover, pm.margin_bps, pm.fitness) == (None,) * 6
    elif case == "all_nan_pnl":
        assert pm.status == "no_valid_returns" and pm.n_days == 0 and pm.n_periods == 2
        assert (pm.sharpe, pm.returns, pm.drawdown, pm.margin_bps, pm.fitness) == (None,) * 5
        assert pm.turnover == 0.0
    else:
        assert pm.status == "ok" and pm.n_days == 1 and pm.n_periods == 1
        assert pm.sharpe is None and pm.returns == 2.52 and pm.drawdown == 0.0
        assert pm.turnover == 0.0 and pm.margin_bps is None and pm.fitness is None


def test_spec5_turnover_multiplier_and_zero_fill_day(utc_day_cal: SessionCalendar) -> None:
    """Spec-First #5a: Daily turnover = sum(|qty * price * multiplier|), 0.0 on no-fill days."""
    tables = {k: _empty(k) for k in TABLE_SCHEMAS}
    tables["fills"] = pa.table({
        "fill_id": ["f1"],
        "timestamp_utc": [_utc("2024-01-02", 10)],
        "instrument_id": ["rb2505"],
        "side": ["BUY"],
        "qty": [2.0],
        "price": [3500.0],
        "multiplier": [10.0],
        "fee": [3.5],
        "leg_id": [None],
        "spread_group_id": [None],
        "fill_kind": ["regular"],
    }, schema=TABLE_SCHEMAS["fills"])
    tables["equity"] = pa.table({
        "timestamp_utc": [_utc("2024-01-02", 15), _utc("2024-01-03", 15)],
        "session_date": ["2024-01-02", "2024-01-03"],
        "equity": [100_100.0, 100_050.0],
        "pnl": [100.0, -50.0],
    }, schema=TABLE_SCHEMAS["equity"])
    rec = _make_record(tables)
    unique_dates, _ = _group_session_dates(np.array(["2024-01-02", "2024-01-03"], dtype=object))
    eq_ts_ns = rec.equity["timestamp_utc"].cast(pa.timestamp("ns", tz="UTC")).cast(pa.int64()).to_numpy(zero_copy_only=False)
    daily_to, to_dates = _daily_turnover_from_fills(rec, unique_dates, eq_ts_ns, session_calendar=utc_day_cal)
    np.testing.assert_array_equal(daily_to, np.array([70_000.0, 0.0]))
    assert to_dates.tolist() == ["2024-01-02", "2024-01-03"]
    pm = compute_record_metrics(rec, book=100_000.0, capital_base=100_000.0, session_calendar=utc_day_cal)
    assert pm.turnover == pytest.approx(0.35)


@pytest.mark.parametrize("case", ["outside_calendar_coverage", "after_last_equity", "empty_equity_with_fill"])
def test_spec5_out_of_range_fill_fails_closed(case: str, utc_day_cal: SessionCalendar) -> None:
    """Spec-First #5b: Fills outside calendar coverage or equity time axis raise ExecutionRecordError naming fills.timestamp_utc."""
    tables = {k: _empty(k) for k in TABLE_SCHEMAS}
    if case != "empty_equity_with_fill":
        tables["equity"] = pa.table({
            "timestamp_utc": [_utc("2024-01-02", 15), _utc("2024-01-03", 15)],
            "session_date": ["2024-01-02", "2024-01-03"],
            "equity": [100_100.0, 100_050.0],
            "pnl": [100.0, -50.0],
        }, schema=TABLE_SCHEMAS["equity"])
    bad_ts = {
        "outside_calendar_coverage": _utc("2023-12-20", 10),
        "after_last_equity": _utc("2024-01-03", 15, 0, 1),
        "empty_equity_with_fill": _utc("2024-01-02", 10),
    }[case]
    tables["fills"] = pa.table({
        "fill_id": ["f_bad"],
        "timestamp_utc": [bad_ts],
        "instrument_id": ["rb2505"],
        "side": ["BUY"],
        "qty": [2.0],
        "price": [3500.0],
        "multiplier": [10.0],
        "fee": [3.5],
        "leg_id": [None],
        "spread_group_id": [None],
        "fill_kind": ["regular"],
    }, schema=TABLE_SCHEMAS["fills"])
    with pytest.raises(ExecutionRecordError, match=r"fills\.timestamp_utc"):
        compute_record_metrics(_make_record(tables), book=100_000.0, capital_base=100_000.0, session_calendar=utc_day_cal)


@pytest.mark.parametrize(("ts", "expected"), [
    (_utc("2026-01-05", 14), 0.35),
    (_utc("2026-01-06", 7), 0.35),
    (_utc("2026-01-06", 10), None),
    (_utc("2026-01-07", 14), None),
])
def test_first_session_turnover_with_overnight_calendar(
    ts: datetime, expected: float | None, night_fut_cal: SessionCalendar,
) -> None:
    """Gate 1 Blocker 1 (I2): Declarative overnight calendar attributes first-session night fill & rejects non-session gaps."""
    tables = {k: _empty(k) for k in TABLE_SCHEMAS}
    fills = _sample_tables()["fills"].slice(0, 1)
    col = fills.schema.get_field_index("timestamp_utc")
    tables["fills"] = fills.set_column(col, fills.schema.field(col), pa.array([ts], type=fills.schema.field(col).type))
    days = ["2026-01-06", "2026-01-07"]
    tables["equity"] = pa.table({
        "timestamp_utc": [_utc(d, 7) for d in days], "session_date": days,
        "equity": [100_100.0, 100_050.0], "pnl": [100.0, -50.0],
    }, schema=TABLE_SCHEMAS["equity"])
    record = _make_record(tables)
    if expected is None:
        with pytest.raises(ExecutionRecordError, match=r"fills\.timestamp_utc"):
            compute_record_metrics(record, book=100_000.0, capital_base=100_000.0, session_calendar=night_fut_cal)
    else:
        unique_dates, _ = _group_session_dates(np.array(days, dtype=object))
        eq_ts_ns = record.equity["timestamp_utc"].cast(pa.int64()).to_numpy(zero_copy_only=False)
        daily_to, _ = _daily_turnover_from_fills(record, unique_dates, eq_ts_ns, session_calendar=night_fut_cal)
        np.testing.assert_array_equal(daily_to, [70_000.0, 0.0])
        assert compute_record_metrics(record, book=100_000.0, capital_base=100_000.0, session_calendar=night_fut_cal).turnover == expected


@pytest.mark.parametrize(("ts", "use_calendar"), [
    (_utc("2026-01-06", 10), False),
    (_utc("2025-01-02", 10), True),
])
def test_reject_fill_without_verified_session(
    ts: datetime, use_calendar: bool, night_fut_cal: SessionCalendar,
) -> None:
    """Leader ruling / Gate 1 Round 2: Reject non-empty fills without session_calendar or outside calendar coverage."""
    tables = {k: _empty(k) for k in TABLE_SCHEMAS}
    fills = _sample_tables()["fills"].slice(0, 1)
    col = fills.schema.get_field_index("timestamp_utc")
    field = fills.schema.field(col)
    tables["fills"] = fills.set_column(col, field, pa.array([ts], type=field.type))
    days = ["2026-01-06", "2026-01-07"]
    tables["equity"] = pa.table({
        "timestamp_utc": [_utc(d, 7) for d in days], "session_date": days,
        "equity": [100_100.0, 100_050.0], "pnl": [100.0, -50.0],
    }, schema=TABLE_SCHEMAS["equity"])
    kwargs = {"session_calendar": night_fut_cal} if use_calendar else {}
    with pytest.raises(ExecutionRecordError, match=r"fills\.timestamp_utc"):
        compute_record_metrics(_make_record(tables), book=100_000.0, capital_base=100_000.0, **kwargs)


@pytest.mark.parametrize(
    ("n", "verified_session"),
    [(1, None), (2, None), (2, "2026-01-01")],
    ids=["last_close", "shared_close", "verified_next_open"],
)
def test_daily_anchor_turnover_at_year_end(n: int, verified_session: str | None) -> None:
    cal = SessionCalendar("24/7", "2025-12-31", "2026-01-02")
    grid = cal.bar_grid("1d").iloc[:n]
    tables = {k: _empty(k) for k in TABLE_SCHEMAS}
    tables["equity"] = pa.table({
        "timestamp_utc": grid.timestamp_utc.tolist(), "session_date": grid.session_id.tolist(),
        "equity": [1000.] * n, "pnl": [0.] * n,
    }, schema=TABLE_SCHEMAS["equity"])
    tables["fills"] = pa.Table.from_pylist([dict(
        fill_id="f", timestamp_utc=grid.timestamp_utc.iloc[0], instrument_id="X",
        side="BUY", qty=1., price=100., multiplier=1., fee=0.,
    )], schema=TABLE_SCHEMAS["fills"])
    tables["daily_positions"] = pa.Table.from_pylist([
        dict(session_date=d, instrument_id="X", qty=1.) for d in grid.session_id
        if verified_session is None or d >= verified_session
    ], schema=TABLE_SCHEMAS["daily_positions"])
    pm = compute_record_metrics(
        _make_record(tables), book=1000., capital_base=1000., session_calendar=cal, bar_frequency="1d",
        verified_fill_sessions={"f": verified_session} if verified_session else None,
    )
    expected = [(2025, 0.), (2026, 0.1)] if verified_session else [(2025, 0.1), (2026, 0.)][:n]
    assert [(y.year, y.turnover) for y in pm.yearly] == expected
    assert pm.annual_trading_days == 365.0


@pytest.mark.parametrize("calendar_id", ["UTC_24X7", "BINANCE_UTC"])
def test_nere3170_calendar_annualization_365_and_override(
    calendar_id: str, utc_day_cal: SessionCalendar,
) -> None:
    """NERE-3170 C1/C2 (I2): 5-day stays 252, 7-day UTC_24X7/BINANCE_UTC derives 365, explicit wins."""
    from backtest_and_analysis.evaluation.portfolio_metrics import compute_time_series_portfolio_metrics

    cal_247 = SessionCalendar(calendar_id, "2023-12-28", "2024-01-05")
    tables = _sample_tables()
    rec = _make_record(tables)

    pm_5d = compute_record_metrics(rec, book=100_000.0, capital_base=100_000.0, session_calendar=utc_day_cal)
    pm_7d = compute_record_metrics(rec, book=100_000.0, capital_base=100_000.0, session_calendar=cal_247)
    pm_explicit = compute_record_metrics(
        rec, book=100_000.0, capital_base=100_000.0, session_calendar=cal_247, annual_trading_days=260.0,
    )
    assert pm_5d.annual_trading_days == 252.0
    assert pm_7d.annual_trading_days == 365.0
    assert pm_explicit.annual_trading_days == 260.0
    assert pm_7d.sharpe == pytest.approx(pm_5d.sharpe * np.sqrt(365.0 / 252.0), abs=1e-12)  # type: ignore[operator]
    assert pm_7d.returns == pytest.approx(pm_5d.returns * (365.0 / 252.0), abs=1e-12)  # type: ignore[operator]
    assert pm_explicit.sharpe == pytest.approx(pm_5d.sharpe * np.sqrt(260.0 / 252.0), abs=1e-12)  # type: ignore[operator]
    assert pm_7d.yearly[0].sharpe == pytest.approx(pm_5d.yearly[0].sharpe * np.sqrt(365.0 / 252.0), abs=1e-12)  # type: ignore[operator]
    assert pm_7d.yearly[0].returns == pytest.approx(pm_5d.yearly[0].returns * (365.0 / 252.0), abs=1e-12)  # type: ignore[operator]
    assert pm_7d.to_dict()["annual_trading_days"] == 365.0

    # Evaluation portfolio_metrics accepts annual_trading_days and propagates to summary & instruments.
    idx_cs = pd.MultiIndex.from_product([pd.DatetimeIndex(_DATES), list("ABCD")], names=["datetime", "asset"])
    p_cs = EvaluationPanel.from_long(pd.DataFrame({"factor": _F_CS.ravel(), 1: _R_CS.ravel()}, index=idx_cs))
    cs_365 = compute_cross_section_portfolio_metrics(
        p_cs, eligible=np.isfinite(p_cs.factor), direction=1, annual_trading_days=365.0,
    )
    assert cs_365.annual_trading_days == 365.0
    assert cs_365.sharpe == pytest.approx(_DEV_GOLDEN_CS["sharpe"] * np.sqrt(365.0 / 252.0), abs=1e-12)
    assert cs_365.returns == pytest.approx(_DEV_GOLDEN_CS["returns"] * (365.0 / 252.0), abs=1e-12)

    f_ts = np.array([[1., -1.], [2., 1.], [-1., 2.], [1., -2.], [0., 1.]])
    r_ts = np.array([[.02, -.01], [-.01, .03], [.015, .02], [.005, -.025], [.01, .01]])
    idx_ts = pd.MultiIndex.from_product([pd.DatetimeIndex(_DATES), ["X", "Y"]], names=["datetime", "asset"])
    p_ts = EvaluationPanel.from_long(pd.DataFrame({"factor": f_ts.ravel(), 1: r_ts.ravel()}, index=idx_ts))
    ts_365 = compute_time_series_portfolio_metrics(
        p_ts, eligible=np.isfinite(p_ts.factor), directional_signal=p_ts.factor, direction=1, annual_trading_days=365.0,
    )
    assert ts_365.summary.annual_trading_days == 365.0
    assert ts_365.instruments["Y"].annual_trading_days == 365.0
    assert ts_365.summary.sharpe == pytest.approx(_DEV_GOLDEN_TS["summary"]["sharpe"] * np.sqrt(365.0 / 252.0), abs=1e-12)


@pytest.mark.parametrize("bad_days", [0, -252.0, float("nan"), float("inf"), True, "365"])
def test_nere3170_invalid_annual_trading_days_rejected(bad_days: object) -> None:
    """NERE-3170: Non-positive, non-finite, bool, or non-numeric annual_trading_days fails closed."""
    empty_rec = _make_record({k: _empty(k) for k in TABLE_SCHEMAS})
    with pytest.raises(ValueError, match="annual_trading_days"):
        summarize_window(np.array([1.0, 2.0]), np.array([0.0, 0.0]), book=100.0, capital_base=100.0, annual_trading_days=bad_days)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="annual_trading_days"):
        summarize_yearly(np.array([1.0]), np.array(["2024-01-02"], dtype=object), np.array([0.0]), np.array(["2024-01-02"], dtype=object), book=100.0, capital_base=100.0, annual_trading_days=bad_days)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="annual_trading_days"):
        compute_record_metrics(empty_rec, book=100.0, capital_base=100.0, annual_trading_days=bad_days)  # type: ignore[arg-type]


@pytest.mark.parametrize(("case_id", "pnl"), [
    ("c1_float_noise", np.array([0.1 + 0.2, 0.3, 0.3, 0.3], dtype=np.float64)),
    ("c2_large_offset_noise", np.array([100.0, 100.0 + 1e-12, 100.0, 100.0], dtype=np.float64)),
    ("negative_offset_noise", np.array([-100.0, -100.0 - 1e-12, -100.0, -100.0], dtype=np.float64)),
])
def test_nere3570_h2_summarize_window_and_yearly_near_constant(case_id: str, pnl: np.ndarray) -> None:
    """NERE-3570 C1/C2 (H2, I1): near-constant float-noise PnL returns None Sharpe & Fitness."""
    turnover = np.ones(len(pnl), dtype=np.float64)
    sharpe, returns, _, to, _, fitness = summarize_window(
        pnl, turnover, book=100.0, capital_base=100.0, annual_trading_days=252.0,
    )
    assert sharpe is None and fitness is None, case_id
    assert returns is not None and to is not None

    active_2024 = np.array([0.1, 0.3, 0.2, 0.4], dtype=np.float64)
    dates = np.array(
        [f"2023-12-{25 + i:02d}" for i in range(len(pnl))]
        + [f"2024-01-{2 + i:02d}" for i in range(len(active_2024))],
        dtype=object,
    )
    yearly = summarize_yearly(
        np.concatenate([pnl, active_2024]), dates, np.ones(len(dates), dtype=np.float64), dates,
        book=100.0, capital_base=100.0, annual_trading_days=252.0,
    )
    by_year = {item.year: item for item in yearly}
    assert by_year[2023].sharpe is None
    assert by_year[2024].sharpe is not None and np.isfinite(by_year[2024].sharpe)


@pytest.mark.parametrize("scale", [1e-4, 0.01, 1.0, 100.0])
def test_nere3570_h2_summarize_window_scale_invariance_and_low_vol(scale: float) -> None:
    """NERE-3570 C3/C4 (H2): positive scale invariance and genuine low-vol offset preservation."""
    base = np.array([0.0001, 0.0002, 0.0001, 0.0003], dtype=np.float64)
    turnover = np.ones(4, dtype=np.float64)
    ref_sharpe = summarize_window(base, turnover, book=100.0, capital_base=100.0, annual_trading_days=252.0)[0]
    scaled_sharpe = summarize_window(
        scale * base, turnover, book=100.0, capital_base=100.0, annual_trading_days=252.0,
    )[0]
    assert ref_sharpe is not None and scaled_sharpe is not None
    assert np.isfinite(scaled_sharpe) and np.isclose(scaled_sharpe, ref_sharpe, rtol=1e-9, atol=0.0)

    low_vol = 1.0 + 1e-6 * np.array([0.0, 1.0, -1.0, 2.0], dtype=np.float64)
    lv_sharpe, _, _, _, _, lv_fitness = summarize_window(
        low_vol, turnover, book=100.0, capital_base=100.0, annual_trading_days=252.0,
    )
    assert lv_sharpe is not None and np.isfinite(lv_sharpe)
    assert lv_fitness is not None and np.isfinite(lv_fitness)


@pytest.mark.parametrize("k", [1e-12, 1.0, 3.7, 100.0])
def test_nere3719_p0_2_sharpe_scale_noise_floor_and_i7(k: float) -> None:
    """NERE-3719 P0-2 (I7): scale-covariant noise floor eliminates near-zero residual Sharpe and preserves low-vol signal."""
    residual_pnl = k * np.array([-6.94e-18] * 9 + [0.0], dtype=np.float64)
    turnover = np.full(len(residual_pnl), k, dtype=np.float64)
    sharpe, returns, _, to, _, fitness = summarize_window(
        residual_pnl, turnover, book=k, capital_base=k, annual_trading_days=252.0,
    )
    assert sharpe is None and fitness is None
    assert returns is not None and to is not None

    active_2024 = k * np.array([0.01, -0.005, 0.02, 0.015], dtype=np.float64)
    dates = np.array(
        [f"2023-12-{10 + i:02d}" for i in range(len(residual_pnl))]
        + [f"2024-01-{2 + i:02d}" for i in range(len(active_2024))],
        dtype=object,
    )
    yearly = {
        item.year: item
        for item in summarize_yearly(
            np.concatenate([residual_pnl, active_2024]),
            dates,
            np.full(len(dates), k, dtype=np.float64),
            dates,
            book=k,
            capital_base=k,
            annual_trading_days=252.0,
        )
    }
    assert yearly[2023].sharpe is None
    assert yearly[2024].sharpe is not None and np.isfinite(yearly[2024].sharpe)

    low_vol_base = np.array([1e-9, 1.01e-9, 0.99e-9], dtype=np.float64)
    ref_sharpe = summarize_window(
        low_vol_base, np.ones(3, dtype=np.float64), book=1.0, capital_base=1.0, annual_trading_days=252.0,
    )[0]
    scaled_sharpe, _, _, _, _, scaled_fitness = summarize_window(
        k * low_vol_base, np.full(3, k, dtype=np.float64), book=k, capital_base=k, annual_trading_days=252.0,
    )
    assert ref_sharpe is not None and scaled_sharpe is not None and scaled_fitness is not None
    assert ref_sharpe == pytest.approx(1587.4507866387544, rel=1e-9)
    assert scaled_sharpe == pytest.approx(ref_sharpe, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("bad_ref", [0.0, -1.0, float("nan"), float("inf"), float("-inf"), False, True])
def test_nere3719_p0_2_compute_sharpe_ratio_backward_compat_and_fail_closed(bad_ref: object) -> None:
    """NERE-3719 P0-2: bare compute_sharpe_ratio keeps relative behavior; invalid scale_reference fails closed."""
    from backtest_and_analysis._sharpe import SHARPE_SCALE_NOISE_TOL, compute_sharpe_ratio

    assert SHARPE_SCALE_NOISE_TOL == 1e-12
    residual = np.array([-6.94e-18] * 9 + [0.0], dtype=np.float64)
    ann_sqrt = float(np.sqrt(252.0))
    bare = compute_sharpe_ratio(residual, ann_sqrt)
    assert bare is not None and bare == pytest.approx(-45.17964143284, rel=1e-6)
    assert compute_sharpe_ratio(residual, ann_sqrt, scale_reference=1.0) is None
    assert compute_sharpe_ratio(np.array([0.01, 0.02, 0.03]), ann_sqrt, scale_reference=bad_ref) is None  # type: ignore[arg-type]
    assert compute_sharpe_ratio(np.array([0.01, 0.02, 0.03]), ann_sqrt, scale_reference=1.0, scale_tol=-1e-12) is None
    assert compute_sharpe_ratio(np.array([0.01, 0.02, 0.03]), ann_sqrt, scale_reference=1.0, scale_tol=float("nan")) is None

    # IEEE-754 extreme exponent safety without overflow/underflow.
    base_sr = compute_sharpe_ratio(np.array([1.0, 2.0]), ann_sqrt, scale_reference=1.0)
    assert base_sr is not None and np.isfinite(base_sr)
    assert compute_sharpe_ratio(np.array([1e-300, 2e-300]), ann_sqrt, scale_reference=1e-280) is None
    assert compute_sharpe_ratio(np.array([1e-300, 2e-300]), ann_sqrt, scale_reference=1e300) is None
    extreme_hi = compute_sharpe_ratio(np.array([1e300, 2e300]), ann_sqrt, scale_reference=1e-300)
    assert extreme_hi == pytest.approx(base_sr, rel=1e-12, abs=0.0)


@pytest.mark.parametrize(("sample", "reference", "scale_tol", "expect_none"), [
    ([2.0**-600, 2.0**-599], 2.0**450, 2.0**-1070, False),
    ([2.0**-600, 2.0**-599], 2.0**450, 2.0**-1049, True),
    ([2.0**-600, 2.0**-599], 2.0**-500, 2.0**-600, False),
    ([2.0**600, 2.0**601], 2.0**600, 2.0**500, True),
])
def test_nere3719_p0_2_sharpe_scale_noise_floor_extreme_exponents(
    sample: list[float], reference: float, scale_tol: float, expect_none: bool,
) -> None:
    """NERE-3719 Gate 1 R1 P1-1: mantissa/exponent decomposition avoids intermediate overflow or underflow."""
    from backtest_and_analysis._sharpe import compute_sharpe_ratio

    annualizer = float(np.sqrt(252.0))
    expected = compute_sharpe_ratio(sample, annualizer)
    assert expected is not None and np.isfinite(expected)
    got = compute_sharpe_ratio(sample, annualizer, scale_reference=reference, scale_tol=scale_tol)
    if expect_none:
        assert got is None
    else:
        assert got == expected
