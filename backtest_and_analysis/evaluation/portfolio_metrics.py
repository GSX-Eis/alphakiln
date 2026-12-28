"""Vectorized descriptive portfolio metrics for cross-sectional and time-series evaluation."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from datetime import date, datetime
from math import isfinite
import re

import numpy as np
import numpy.typing as npt
import pandas as pd

from backtest_and_analysis.execution_record.metrics import (
    ANNUAL_TRADING_DAYS,
    _resolve_annual_trading_days,
    summarize_window as _summarize_window,
    summarize_yearly as _summarize_yearly,
)
from .kernels import _integer_moment_rows
from .panel import EvaluationPanel
from .types import (
    FloatArray, LongShortCountSeries, LongShortCountSummary, PortfolioMetrics,
    PortfolioScope, ReturnUnit, TimeSeriesPortfolioMetrics, YearlyPortfolioMetrics,
)

_COUNT_SERIES_THRESHOLD = 5000
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def validate_return_unit(return_unit: ReturnUnit) -> None:
    if return_unit not in ("decimal", "percent"):
        raise ValueError("return_unit must be 'decimal' or 'percent'")


def normalize_session_dates(
    session_dates: npt.ArrayLike | Sequence[str] | None, datetimes: pd.DatetimeIndex,
) -> np.ndarray:
    """Validate and normalize per-bar session dates to monotonic YYYY-MM-DD strings."""
    n = len(datetimes)
    if session_dates is None:
        return datetimes.strftime("%Y-%m-%d").to_numpy(dtype=object) if n else np.empty(0, dtype=object)
    arr = np.asarray(session_dates)
    if arr.ndim != 1 or len(arr) != n:
        raise ValueError("session_dates must be a 1D sequence matching panel.datetimes length")
    if n == 0:
        return np.empty(0, dtype=object)
    if arr.dtype.kind == "M":
        idx = pd.DatetimeIndex(arr)
        if idx.hasnans:
            raise ValueError("session_dates must not contain missing dates")
        normalized = idx.strftime("%Y-%m-%d").to_numpy(dtype=object)
    else:
        items: list[str] = []
        for raw in arr.tolist():
            if raw is None or (isinstance(raw, float) and np.isnan(raw)):
                raise ValueError("session_dates must not contain missing values")
            if isinstance(raw, (pd.Timestamp, datetime, date)):
                items.append(raw.strftime("%Y-%m-%d"))
            elif isinstance(raw, str):
                items.append(raw)
            else:
                raise ValueError("session_dates entries must be YYYY-MM-DD strings or dates")
        for text in set(items):
            if not _DATE_RE.fullmatch(text):
                raise ValueError(f"Invalid session_date format {text!r}; expected YYYY-MM-DD")
            date.fromisoformat(text)
        normalized = np.array(items, dtype=object)
    if n > 1 and np.any(normalized[:-1] > normalized[1:]):
        raise ValueError("session_dates must be monotonically non-decreasing")
    return normalized


def _resolve_horizon_1(returns: Mapping[Hashable, FloatArray]) -> Hashable | None:
    for key in returns:
        if isinstance(key, (int, np.integer)) and not isinstance(key, (bool, np.bool_)) and int(key) == 1:
            return key
    for key in returns:
        if isinstance(key, str) and re.fullmatch(r"1[dD]", key):
            return key
    return None


def _group_session_dates(session_dates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not len(session_dates):
        return np.empty(0, dtype=object), np.empty(0, dtype=np.intp)
    changes = np.r_[True, session_dates[1:] != session_dates[:-1]]
    return session_dates[changes], np.cumsum(changes) - 1


def _summarize_counts(
    long_count: npt.NDArray[np.intp], short_count: npt.NDArray[np.intp],
    datetimes: pd.DatetimeIndex, session_dates: np.ndarray,
) -> tuple[LongShortCountSummary, LongShortCountSeries | None]:
    n_periods = int(len(datetimes))
    if n_periods == 0:
        return LongShortCountSummary(None, None, None, None, None, None, 0), None
    summary = LongShortCountSummary(
        float(np.mean(long_count)), float(np.median(long_count)), int(np.min(long_count)),
        float(np.mean(short_count)), float(np.median(short_count)), int(np.min(short_count)), n_periods,
    )
    if n_periods <= _COUNT_SERIES_THRESHOLD:
        ts = tuple(t.isoformat().replace("+00:00", "Z") if t.tzinfo is not None else t.isoformat() for t in datetimes)
        return summary, LongShortCountSeries(ts, tuple(int(v) for v in long_count), tuple(int(v) for v in short_count), "period")
    unique_dates, group_id = _group_session_dates(session_dates)
    counts = np.bincount(group_id, minlength=len(unique_dates))
    series = LongShortCountSeries(
        tuple(str(d) for d in unique_dates),
        tuple(float(v) for v in np.bincount(group_id, weights=long_count, minlength=len(unique_dates)) / counts),
        tuple(float(v) for v in np.bincount(group_id, weights=short_count, minlength=len(unique_dates)) / counts),
        "daily_mean",
    )
    return summary, series


def _build_portfolio_metrics_from_bars(
    *, scope: PortfolioScope, instrument_id: Hashable | None, book: float, capital_base: float,
    bar_pnl: FloatArray, bar_turnover: FloatArray, long_count: npt.NDArray[np.intp],
    short_count: npt.NDArray[np.intp], datetimes: pd.DatetimeIndex, session_dates: np.ndarray,
    has_horizon_1: bool, session_calendar_conflict: bool = False,
    annual_trading_days: float | None = None,
) -> PortfolioMetrics:
    ann_days = _resolve_annual_trading_days(annual_trading_days)
    count_summary, count_series = _summarize_counts(long_count, short_count, datetimes, session_dates)
    n_periods = int(len(datetimes))
    if session_calendar_conflict:
        return PortfolioMetrics(
            scope, instrument_id, 1, book, capital_base, "conflicting_session_calendars", 0, n_periods,
            None, None, None, None, None, None, (), count_summary, count_series,
            annual_trading_days=ann_days,
        )
    if not has_horizon_1:
        return PortfolioMetrics(
            scope, instrument_id, 1, book, capital_base, "horizon_1_not_present", 0, n_periods,
            None, None, None, None, None, None, (), count_summary, count_series,
            annual_trading_days=ann_days,
        )
    unique_dates, group_id = _group_session_dates(session_dates)
    if len(unique_dates):
        def _sum_valid(vals: FloatArray) -> tuple[FloatArray, np.ndarray]:
            ok = np.isfinite(vals)
            has = np.bincount(group_id[ok], minlength=len(unique_dates)) > 0
            return np.bincount(group_id[ok], weights=vals[ok], minlength=len(unique_dates))[has], unique_dates[has]
        daily_pnl, pnl_dates = _sum_valid(bar_pnl)
        daily_to, to_dates = _sum_valid(bar_turnover)
    else:
        daily_pnl = daily_to = np.empty(0, dtype=np.float64)
        pnl_dates = to_dates = np.empty(0, dtype=object)

    n_days = int(len(daily_pnl))
    status = "empty_panel" if n_periods == 0 else ("no_valid_returns" if n_days == 0 else "ok")
    sharpe, returns, drawdown, turnover, margin_bps, fitness = _summarize_window(
        daily_pnl, daily_to, book=book, capital_base=capital_base, annual_trading_days=ann_days,
    )
    yearly_items = _summarize_yearly(
        daily_pnl, pnl_dates, daily_to, to_dates, book=book, capital_base=capital_base,
        annual_trading_days=ann_days,
    )
    return PortfolioMetrics(
        scope, instrument_id, 1, book, capital_base, status, n_days, n_periods,
        sharpe, returns, drawdown, turnover, margin_bps, fitness, yearly_items, count_summary, count_series,
        annual_trading_days=ann_days,
    )


def _bar_turnover(positions: FloatArray) -> FloatArray:
    out = np.full(len(positions), np.nan, dtype=np.float64)
    if len(positions) >= 2:
        diff = np.abs(positions[1:] - positions[:-1])
        out[1:] = diff.sum(axis=1) if positions.ndim == 2 else diff
    return out


def _exact_int_weights(sub_f: np.ndarray, sub_elig: npt.NDArray[np.bool_], direction: int) -> FloatArray:
    w_out = np.zeros(sub_f.shape, dtype=np.float64)
    for r in range(len(sub_f)):
        cols = np.flatnonzero(sub_elig[r])
        vals = [int(sub_f[r, c]) for c in cols]
        n = len(vals)
        row_sum = sum(vals)
        diffs = [(n * v - row_sum) * direction for v in vals]
        l1_int = sum(abs(d) for d in diffs)
        if l1_int > 0:
            for c, d in zip(cols, diffs):
                if d != 0:
                    w_out[r, c] = d / l1_int
    return w_out


def _cross_sectional_weights(factor: FloatArray, eligible: npt.NDArray[np.bool_], direction: int) -> FloatArray:
    t_len, n_assets = factor.shape
    w = np.zeros((t_len, n_assets), dtype=np.float64)
    if t_len == 0 or n_assets == 0:
        return w
    n_elig = eligible.sum(axis=1)
    has_elig = n_elig >= 2
    if not has_elig.any():
        return w

    is_int = factor.dtype.kind in "iu"
    if is_int:
        f_first = factor[np.arange(t_len), np.argmax(eligible, axis=1)][:, None]
        non_const = has_elig & ~np.all(~eligible | (factor == f_first), axis=1)
    else:
        x = np.where(eligible, factor.astype(np.float64) * direction, 0.0)
        x_first = x[np.arange(t_len), np.argmax(eligible, axis=1)][:, None]
        non_const = has_elig & ~np.all(~eligible | (x == x_first), axis=1)
    if not non_const.any():
        return w

    sub_elig, sub_n = eligible[non_const], n_elig[non_const][:, None]
    if is_int:
        sub_f = factor[non_const]
        if factor.dtype.itemsize >= 8:
            limit = 1 << 52
            overflow = (sub_f > limit) | (sub_f < -limit) if factor.dtype.kind == "i" else (sub_f > limit)
            wide_row = np.any(sub_elig & overflow, axis=1)
        else:
            wide_row = np.zeros(len(sub_f), dtype=bool)
        w_sub = np.zeros(sub_f.shape, dtype=np.float64)
        if wide_row.any():
            w_sub[wide_row] = _exact_int_weights(sub_f[wide_row], sub_elig[wide_row], direction)
        fast = ~wide_row
        if not fast.any():
            w[non_const] = w_sub
            return w
        sub_elig, sub_n = sub_elig[fast], sub_n[fast]
        sub_x = np.where(sub_elig, sub_f[fast].astype(np.float64) * direction, 0.0)
    else:
        fast = slice(None)
        sub_x = x[non_const]
        w_sub = np.zeros(sub_x.shape, dtype=np.float64)

    _, x_exp = np.frexp(np.max(np.abs(sub_x), axis=1, keepdims=True))
    u = np.where(sub_elig, np.ldexp(sub_x, -x_exp), 0.0)
    shifted = np.where(sub_elig, u - u[np.arange(len(u)), np.argmax(sub_elig, axis=1)][:, None], 0.0)
    _, s_exp = np.frexp(np.max(np.abs(shifted), axis=1, keepdims=True))
    base = np.where(sub_elig, np.ldexp(shifted, -s_exp), 0.0)
    centered = np.where(sub_elig, base - base.sum(axis=1, keepdims=True) / sub_n, 0.0)
    l1 = np.abs(centered).sum(axis=1, keepdims=True)
    w_fast = np.divide(centered, l1, out=np.zeros_like(centered), where=l1 > 0.0)

    eps = np.finfo(np.float64).eps
    bound = eps * (sub_n + 4.0) * np.ldexp(2.0, -np.maximum(s_exp, -50))
    near_zero_row = np.any(sub_elig & ((s_exp < -50) | (np.abs(centered) <= bound)), axis=1)
    if near_zero_row.any():
        nz_x, nz_elig, nz_n = sub_x[near_zero_row], sub_elig[near_zero_row], sub_n[near_zero_row].ravel()
        left, _ = _integer_moment_rows(nz_x, nz_elig, nz_n)
        diff = np.where(nz_elig, nz_n[:, None].astype(object) * left - left.sum(axis=1, keepdims=True), 0)
        l1_int = np.abs(diff).sum(axis=1)
        w_nz = np.zeros_like(nz_x)
        for r, denom in enumerate(l1_int):
            if denom > 0:
                for c in np.flatnonzero(nz_elig[r]):
                    if (d := diff[r, c]) != 0:
                        w_nz[r, c] = d / denom
        w_fast[near_zero_row] = w_nz

    w_sub[fast] = w_fast
    w[non_const] = w_sub
    return w


def _partial_leg_weight_tol(factor: FloatArray, eligible: npt.NDArray[np.bool_]) -> FloatArray:
    """Scale-invariant per-weight bound on float center-tie ULP dust for partial-return rows."""
    if factor.dtype.kind != "f" or factor.shape[0] == 0:
        return np.zeros((factor.shape[0], 1), dtype=np.float64)
    x = np.where(eligible, factor.astype(np.float64), 0.0)
    _, x_exp = np.frexp(np.max(np.abs(x), axis=1, keepdims=True))
    u = np.where(eligible, np.ldexp(x, -x_exp), 0.0)
    first = u[np.arange(len(u)), np.argmax(eligible, axis=1)][:, None]
    shifted = np.where(eligible, u - first, 0.0)
    u_mean = shifted.sum(axis=1, keepdims=True) / eligible.sum(axis=1, keepdims=True)
    u_l1 = np.where(eligible, np.abs(shifted - u_mean), 0.0).sum(axis=1, keepdims=True)
    u_max = np.max(np.abs(u), axis=1, keepdims=True)
    eps = float(np.finfo(factor.dtype).eps)
    cond = np.divide(u_max, u_l1, out=np.zeros_like(u_max), where=u_l1 > 0.0)
    return np.minimum(4.0 * eps * cond, 1e-6)


def compute_cross_section_portfolio_metrics(
    panel: EvaluationPanel, *, eligible: npt.NDArray[np.bool_], direction: int,
    return_unit: ReturnUnit = "decimal", session_dates: npt.ArrayLike | Sequence[str] | None = None,
    session_calendar_conflict: bool = False, annual_trading_days: float | None = None,
) -> PortfolioMetrics:
    """Compute descriptive long-short portfolio metrics for cross-sectional evaluation."""
    validate_return_unit(return_unit)
    if not isinstance(session_calendar_conflict, bool):
        raise ValueError("session_calendar_conflict must be a boolean")
    dates = normalize_session_dates(None if session_calendar_conflict else session_dates, panel.datetimes)
    w = _cross_sectional_weights(panel.factor, eligible, direction)
    h1 = _resolve_horizon_1(panel.returns)
    bar_pnl = np.full(len(panel.datetimes), np.nan, dtype=np.float64)
    if h1 is not None and not session_calendar_conflict:
        r1_dec = panel.returns[h1] / 100.0 if return_unit == "percent" else panel.returns[h1]
        paired = panel.valid[h1] & eligible & np.isfinite(r1_dec)
        nonzero_w = w != 0.0
        has_nz = nonzero_w.any(axis=1)
        full_row = has_nz & (~nonzero_w | paired).all(axis=1)
        if full_row.any():
            r_full = np.where(paired[full_row], r1_dec[full_row], 0.0)
            bar_pnl[full_row] = np.where(paired[full_row], w[full_row] * r_full, 0.0).sum(axis=1)
        partial_idx = np.flatnonzero(has_nz & ~full_row)
        if partial_idx.size:
            w_p, p_p = w[partial_idx], paired[partial_idx]
            r_p = np.where(p_p, r1_dec[partial_idx], 0.0)
            leg_tol = _partial_leg_weight_tol(panel.factor[partial_idx], eligible[partial_idx])
            pos_m, neg_m = (w_p > leg_tol) & p_p, (w_p < -leg_tol) & p_p
            long_sum = np.where(pos_m, w_p, 0.0).sum(axis=1)
            short_sum = np.where(neg_m, -w_p, 0.0).sum(axis=1)
            both_legs = (long_sum > 0.0) & (short_sum > 0.0)
            if both_legs.any():
                long_pnl = np.where(pos_m[both_legs], w_p[both_legs] * r_p[both_legs], 0.0).sum(axis=1)
                short_pnl = np.where(neg_m[both_legs], w_p[both_legs] * r_p[both_legs], 0.0).sum(axis=1)
                bar_pnl[partial_idx[both_legs]] = (
                    0.5 * long_pnl / long_sum[both_legs] + 0.5 * short_pnl / short_sum[both_legs]
                )
        bar_pnl[(~has_nz) & paired.any(axis=1)] = 0.0

    return _build_portfolio_metrics_from_bars(
        scope="cross_sectional", instrument_id=None, book=1.0, capital_base=0.5,
        bar_pnl=bar_pnl, bar_turnover=_bar_turnover(w),
        long_count=(w > 0.0).sum(axis=1), short_count=(w < 0.0).sum(axis=1),
        datetimes=panel.datetimes, session_dates=dates,
        has_horizon_1=h1 is not None, session_calendar_conflict=session_calendar_conflict,
        annual_trading_days=annual_trading_days,
    )


def _equal_mean(values: list[float | None]) -> float | None:
    finite = [float(v) for v in values if v is not None and isfinite(v)]
    return float(np.mean(finite)) if finite else None


def compute_time_series_portfolio_metrics(
    panel: EvaluationPanel, *, eligible: npt.NDArray[np.bool_], directional_signal: FloatArray,
    direction: int, expected_grid: npt.NDArray[np.bool_] | None = None,
    return_unit: ReturnUnit = "decimal", session_dates: npt.ArrayLike | Sequence[str] | None = None,
    annual_trading_days: float | None = None,
) -> TimeSeriesPortfolioMetrics:
    """Compute per-instrument and equal-weight summary descriptive metrics for time-series evaluation."""
    validate_return_unit(return_unit)
    ann_days = _resolve_annual_trading_days(annual_trading_days)
    dates = normalize_session_dates(session_dates, panel.datetimes)
    h1 = _resolve_horizon_1(panel.returns)
    has_h1 = h1 is not None
    r1_dec = (panel.returns[h1] / 100.0 if return_unit == "percent" else panel.returns[h1]) if h1 is not None else None
    valid_h1 = panel.valid[h1] if h1 is not None else None
    pos, neg = directional_signal > 0, directional_signal < 0
    long_sig, short_sig = (pos, neg) if direction == 1 else (neg, pos)
    p_panel = np.where(long_sig & eligible, 1.0, np.where(short_sig & eligible, -1.0, 0.0))

    instruments: dict[Hashable, PortfolioMetrics] = {}
    all_pnl_dates: set[str] = set()
    for col, asset in enumerate(panel.assets):
        rows = slice(None) if expected_grid is None or expected_grid[:, col].all() else expected_grid[:, col]
        p_col, col_dates, col_times = p_panel[rows, col], dates[rows], panel.datetimes[rows]
        bar_pnl = np.full(len(col_times), np.nan, dtype=np.float64)
        if has_h1:
            ret_col = r1_dec[rows, col]  # type: ignore[index]
            ret_valid = valid_h1[rows, col] & eligible[rows, col] & np.isfinite(ret_col)  # type: ignore[index]
            active = (p_col != 0.0) & ret_valid
            bar_pnl[active] = p_col[active] * ret_col[active]
            bar_pnl[(p_col == 0.0) & ret_valid] = 0.0
            all_pnl_dates.update(str(d) for d in col_dates[np.isfinite(bar_pnl)])
        instruments[asset] = _build_portfolio_metrics_from_bars(
            scope="per_instrument", instrument_id=asset, book=1.0, capital_base=1.0,
            bar_pnl=bar_pnl, bar_turnover=_bar_turnover(p_col),
            long_count=(p_col > 0.0).astype(np.intp), short_count=(p_col < 0.0).astype(np.intp),
            datetimes=col_times, session_dates=col_dates, has_horizon_1=has_h1,
            annual_trading_days=ann_days,
        )

    return aggregate_time_series_portfolio_metrics(
        instruments,
        all_pnl_dates=all_pnl_dates,
        long_count=(p_panel > 0.0).sum(axis=1),
        short_count=(p_panel < 0.0).sum(axis=1),
        datetimes=panel.datetimes,
        session_dates=dates,
        has_horizon_1=has_h1,
        annual_trading_days=ann_days,
    )


def aggregate_time_series_portfolio_metrics(
    instruments: Mapping[Hashable, PortfolioMetrics],
    *,
    all_pnl_dates: set[str],
    long_count: npt.NDArray[np.intp],
    short_count: npt.NDArray[np.intp],
    datetimes: pd.DatetimeIndex,
    session_dates: np.ndarray,
    has_horizon_1: bool,
    annual_trading_days: float | None = None,
) -> TimeSeriesPortfolioMetrics:
    """Aggregate per-instrument metrics and period counts into TimeSeriesPortfolioMetrics."""
    inst_list = list(instruments.values())
    if annual_trading_days is not None:
        ann_days = _resolve_annual_trading_days(annual_trading_days)
    else:
        inst_bases = {i.annual_trading_days for i in inst_list}
        ann_days = next(iter(inst_bases)) if len(inst_bases) == 1 else ANNUAL_TRADING_DAYS
    count_summary, count_series = _summarize_counts(long_count, short_count, datetimes, session_dates)
    t_len = len(datetimes)
    if not has_horizon_1:
        return TimeSeriesPortfolioMetrics(dict(instruments), PortfolioMetrics(
            "multi_instrument_summary", None, 1, 1.0, 1.0, "horizon_1_not_present", 0, t_len,
            None, None, None, None, None, None, (), count_summary, count_series,
            annual_trading_days=ann_days,
        ))
    n_days = len(all_pnl_dates)
    status = "no_instruments" if not inst_list else ("no_valid_returns" if n_days == 0 else "ok")
    yearly_summary = tuple(
        YearlyPortfolioMetrics(
            year, sum(1 for d in all_pnl_dates if d.startswith(f"{year:04d}-")),
            _equal_mean([x.sharpe for x in yr]), _equal_mean([x.returns for x in yr]),
            _equal_mean([x.turnover for x in yr]), _equal_mean([x.drawdown for x in yr]),
        )
        for year in sorted({item.year for inst in inst_list for item in inst.yearly})
        for yr in [[item for inst in inst_list for item in inst.yearly if item.year == year]]
    )
    return TimeSeriesPortfolioMetrics(dict(instruments), PortfolioMetrics(
        "multi_instrument_summary", None, 1, 1.0, 1.0, status, n_days, t_len,
        _equal_mean([i.sharpe for i in inst_list]), _equal_mean([i.returns for i in inst_list]),
        _equal_mean([i.drawdown for i in inst_list]), _equal_mean([i.turnover for i in inst_list]),
        _equal_mean([i.margin_bps for i in inst_list]), _equal_mean([i.fitness for i in inst_list]),
        yearly_summary, count_summary, count_series, annual_trading_days=ann_days,
    ))
