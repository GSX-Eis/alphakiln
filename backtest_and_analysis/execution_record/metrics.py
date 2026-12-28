"""Single-source-of-truth portfolio metrics kernel shared by evaluation and execution records."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite, sqrt
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pyarrow as pa

from utils.contracts.execution_record import ExecutionRecord, ExecutionRecordError
from utils.session_calendar import CalendarCoverageError, SessionCalendar, calendar_annual_periods

if TYPE_CHECKING:
    from backtest_and_analysis.evaluation.types import (
        LongShortCountSeries, LongShortCountSummary, PortfolioMetrics, YearlyPortfolioMetrics,
    )

FloatArray = npt.NDArray[np.float64]
ANNUAL_TRADING_DAYS = 252.0
FITNESS_TURNOVER_FLOOR = 0.125
_TS_UTC = pa.timestamp("ns", tz="UTC")


def _finite(value: float) -> float | None:
    return float(value) if isfinite(value) else None


def _resolve_annual_trading_days(
    annual_trading_days: float | None = None,
    *,
    session_calendar: SessionCalendar | None = None,
    bar_frequency: str | None = None,
) -> float:
    """Resolve positive finite annualization basis: explicit > calendar/frequency > 252.0."""
    if annual_trading_days is not None:
        if isinstance(annual_trading_days, (bool, np.bool_)) or not isinstance(
            annual_trading_days, (int, float, np.integer, np.floating)
        ):
            raise ValueError(f"annual_trading_days must be finite and > 0, got {annual_trading_days!r}")
        resolved = float(annual_trading_days)
        if not isfinite(resolved) or resolved <= 0.0:
            raise ValueError(f"annual_trading_days must be finite and > 0, got {annual_trading_days!r}")
        return resolved
    if session_calendar is not None or bar_frequency is not None:
        return float(calendar_annual_periods(session_calendar, bar_frequency or "1d"))
    return ANNUAL_TRADING_DAYS


def compute_equity_and_drawdown(daily_pnl: FloatArray, *, capital_base: float) -> tuple[FloatArray, FloatArray]:
    """Compute cumulative PnL and point-in-time drawdown series from daily PnL."""
    if not len(daily_pnl):
        empty = np.empty(0, dtype=np.float64)
        return empty, empty
    cum = np.cumsum(daily_pnl, dtype=np.float64)
    return cum, (np.maximum.accumulate(np.r_[0.0, cum])[1:] - cum) / capital_base


def summarize_window(
    daily_pnl: FloatArray, daily_turnover: FloatArray, *, book: float, capital_base: float,
    annual_trading_days: float | None = None,
) -> tuple[float | None, float | None, float | None, float | None, float | None, float | None]:
    """Compute (sharpe, returns, drawdown, turnover, margin_bps, fitness) for one window."""
    ann_days = _resolve_annual_trading_days(annual_trading_days)
    sharpe: float | None = None
    if len(daily_pnl) >= 2 and not np.all(daily_pnl == daily_pnl[0]):
        mean, std = float(np.mean(daily_pnl)), float((daily_pnl - daily_pnl[0]).std(ddof=1))
        if isfinite(mean) and isfinite(std) and std > 0.0:
            sharpe = _finite(mean / std * sqrt(ann_days))
    returns = _finite(float(np.mean(daily_pnl)) * ann_days / capital_base) if len(daily_pnl) else None
    _, dd_series = compute_equity_and_drawdown(daily_pnl, capital_base=capital_base)
    drawdown = _finite(float(np.max(dd_series))) if len(dd_series) else None
    turnover = _finite(float(np.mean(daily_turnover)) / book) if len(daily_turnover) else None
    margin_bps = None
    if len(daily_pnl) and len(daily_turnover) and isfinite(total_to := float(np.sum(daily_turnover))) and total_to > 0.0:
        margin_bps = _finite(float(np.sum(daily_pnl)) / total_to * 10_000.0)
    fitness = (
        _finite(sharpe * sqrt(abs(returns) / max(turnover, FITNESS_TURNOVER_FLOOR)))
        if sharpe is not None and returns is not None and turnover is not None else None
    )
    return sharpe, returns, drawdown, turnover, margin_bps, fitness


def summarize_yearly(
    daily_pnl: FloatArray, pnl_dates: np.ndarray, daily_turnover: FloatArray, to_dates: np.ndarray,
    *, book: float, capital_base: float, annual_trading_days: float | None = None,
) -> tuple[YearlyPortfolioMetrics, ...]:
    """Compute per-calendar-year portfolio metrics using ``summarize_window``."""
    from backtest_and_analysis.evaluation.types import YearlyPortfolioMetrics

    ann_days = _resolve_annual_trading_days(annual_trading_days)
    pnl_years = np.array([int(d[:4]) for d in pnl_dates], dtype=np.intp)
    to_years = np.array([int(d[:4]) for d in to_dates], dtype=np.intp)
    items: list[YearlyPortfolioMetrics] = []
    for year in sorted(set(pnl_years.tolist()) | set(to_years.tolist())):
        yr_pnl = daily_pnl[pnl_years == year]
        yr_s, yr_r, yr_dd, yr_to, _, _ = summarize_window(
            yr_pnl, daily_turnover[to_years == year], book=book, capital_base=capital_base,
            annual_trading_days=ann_days,
        )
        items.append(YearlyPortfolioMetrics(int(year), int(len(yr_pnl)), yr_s, yr_r, yr_to, yr_dd))
    return tuple(items)


def _group_session_dates(session_dates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not len(session_dates):
        return np.empty(0, dtype=object), np.empty(0, dtype=np.intp)
    changes = np.r_[True, session_dates[1:] != session_dates[:-1]]
    return session_dates[changes], np.cumsum(changes) - 1


def resolve_session_date(
    session_calendar: SessionCalendar,
    ts_utc: object,
    *,
    bar_frequency: str,
) -> str:
    """Resolve UTC timestamp to ``session_date`` strictly under ``bar_frequency`` (fail-closed)."""
    try:
        sess = session_calendar.session_at(ts_utc, frequency=bar_frequency)  # type: ignore[arg-type]
    except (CalendarCoverageError, ValueError) as exc:
        raise ExecutionRecordError(
            f"fills.timestamp_utc: timestamp {ts_utc!r} outside session_calendar {session_calendar.calendar_id!r} ({exc})"
        ) from exc
    if sess is None:
        raise ExecutionRecordError(
            f"fills.timestamp_utc: timestamp {ts_utc!r} has no session in {session_calendar.calendar_id!r} for frequency={bar_frequency!r}"
        )
    return str(sess.session_date)


def _resolve_fill_session_positions(
    record: ExecutionRecord,
    unique_dates: np.ndarray,
    eq_ts_ns: npt.NDArray[np.int64],
    *,
    session_calendar: SessionCalendar | None,
    bar_frequency: str | None = None,
    verified_fill_sessions: Mapping[str, str] | None = None,
) -> npt.NDArray[np.intp]:
    if session_calendar is None:
        raise ExecutionRecordError(
            "fills.timestamp_utc: non-empty fills require a declarative session_calendar"
        )
    fill_ts = record.fills["timestamp_utc"].cast(_TS_UTC).cast(pa.int64()).to_numpy(zero_copy_only=False)
    upper_ns = int(eq_ts_ns[-1])
    date_to_pos = {str(d): i for i, d in enumerate(unique_dates)}
    fill_ids = record.fills["fill_id"].to_pylist() if verified_fill_sessions is not None else []
    if verified_fill_sessions is not None and verified_fill_sessions.keys() != set(fill_ids):
        raise ExecutionRecordError("Verified fill sessions must cover exactly the record's fills")
    positions: list[int] = []
    for index, (raw_ts, ts_ns) in enumerate(zip(record.fills["timestamp_utc"].to_pylist(), fill_ts)):
        if int(ts_ns) > upper_ns:
            raise ExecutionRecordError(
                f"fills.timestamp_utc: fill timestamp {raw_ts!r} exceeds equity time axis end"
            )
        if verified_fill_sessions is not None:
            s_date = verified_fill_sessions[fill_ids[index]]
        elif bar_frequency is not None:
            s_date = resolve_session_date(session_calendar, raw_ts, bar_frequency=bar_frequency)
        else:
            try:
                sess = session_calendar.session_at(raw_ts)
                if sess is None:
                    sess = session_calendar.session_at(raw_ts, frequency="1d")
            except (CalendarCoverageError, ValueError) as exc:
                raise ExecutionRecordError(
                    f"fills.timestamp_utc: fill timestamp {raw_ts!r} outside session_calendar coverage ({exc})"
                ) from exc
            if sess is None:
                raise ExecutionRecordError(
                    f"fills.timestamp_utc: fill timestamp {raw_ts!r} has no covered trading session in equity"
                )
            s_date = str(sess.session_date)
        if (pos := date_to_pos.get(s_date)) is None:
            raise ExecutionRecordError(
                f"fills.timestamp_utc: fill timestamp {raw_ts!r} has no covered trading session in equity"
            )
        positions.append(pos)
    return np.array(positions, dtype=np.intp)


def _daily_turnover_from_fills(
    record: ExecutionRecord,
    unique_dates: np.ndarray,
    eq_ts_ns: npt.NDArray[np.int64],
    *,
    session_calendar: SessionCalendar | None = None,
    bar_frequency: str | None = None,
    verified_fill_sessions: Mapping[str, str] | None = None,
) -> tuple[FloatArray, np.ndarray]:
    """Aggregate notional turnover ``sum(|qty * price * multiplier|)`` per ``session_date``.

    Attribution rule: when ``record.fills`` is non-empty, a declarative ``session_calendar`` is
    required. Use the importer's verified session for each fill when supplied.
    Otherwise resolve timestamps through the calendar with the declared frequency.
    With no frequency, check interval ownership and then the exact daily anchor.
    The session must be present in ``equity.session_date`` and the timestamp must
    be at or before the last equity timestamp.
    Missing calendar, non-session gaps, uncovered dates, or out-of-range timestamps raise
    ``ExecutionRecordError`` naming ``fills.timestamp_utc`` (fail-closed, never clamped).
    Sessions with no fills receive ``0.0`` turnover; ``daily_positions`` is never used.
    """
    daily_to = np.zeros(len(unique_dates), dtype=np.float64)
    if record.fills.num_rows == 0:
        return daily_to, unique_dates
    if len(eq_ts_ns) == 0:
        raise ExecutionRecordError("fills.timestamp_utc: fills present with empty equity time axis")

    pos_idx = _resolve_fill_session_positions(
        record, unique_dates, eq_ts_ns, session_calendar=session_calendar, bar_frequency=bar_frequency,
        verified_fill_sessions=verified_fill_sessions,
    )
    qty = record.fills["qty"].to_numpy(zero_copy_only=False).astype(np.float64)
    price = record.fills["price"].to_numpy(zero_copy_only=False).astype(np.float64)
    mult = record.fills["multiplier"].to_numpy(zero_copy_only=False).astype(np.float64)
    notional = np.abs(qty * price * mult)
    if not bool(np.all(np.isfinite(notional))):
        raise ExecutionRecordError("fills: non-finite notional (qty * price * multiplier)")
    np.add.at(daily_to, pos_idx, notional)
    return daily_to, unique_dates


def _counts_from_positions(
    record: ExecutionRecord, unique_dates: np.ndarray,
) -> tuple[LongShortCountSummary, LongShortCountSeries | None]:
    from backtest_and_analysis.evaluation.types import LongShortCountSeries, LongShortCountSummary

    if not len(unique_dates):
        return LongShortCountSummary(None, None, None, None, None, None, 0), None
    date_idx = {str(d): i for i, d in enumerate(unique_dates)}
    long_c = np.zeros(len(unique_dates), dtype=np.intp)
    short_c = np.zeros(len(unique_dates), dtype=np.intp)
    if record.daily_positions.num_rows > 0:
        for d, q in zip(
            record.daily_positions["session_date"].to_pylist(),
            record.daily_positions["qty"].to_numpy(zero_copy_only=False),
        ):
            if (r := date_idx.get(str(d))) is not None and isfinite(float(q)):
                long_c[r] += int(q > 0.0)
                short_c[r] += int(q < 0.0)
    return (
        LongShortCountSummary(
            float(np.mean(long_c)), float(np.median(long_c)), int(np.min(long_c)),
            float(np.mean(short_c)), float(np.median(short_c)), int(np.min(short_c)), len(unique_dates),
        ),
        LongShortCountSeries(
            tuple(str(d) for d in unique_dates), tuple(int(v) for v in long_c), tuple(int(v) for v in short_c), "period",
        ),
    )


def compute_record_metrics(
    record: ExecutionRecord,
    *,
    book: float,
    capital_base: float,
    session_calendar: SessionCalendar | None = None,
    bar_frequency: str | None = None,
    verified_daily_pnl: Mapping[str, float] | None = None,
    verified_fill_sessions: Mapping[str, str] | None = None,
    annual_trading_days: float | None = None,
) -> PortfolioMetrics:
    """Compute unified ``PortfolioMetrics`` (including yearly) from an ``ExecutionRecord``.

    Use independently verified PnL when supplied for every equity session.
    Otherwise sum finite ``equity.pnl`` rows per ``session_date``.
    Daily turnover is computed exclusively from ``record.fills`` as
    ``sum(|qty * price * multiplier|)`` per attributed ``session_date``, using the
    importer's fill ID to session mapping when supplied (0.0 on days with no
    fills; ``daily_positions`` is never used as a turnover fallback). Non-empty ``record.fills``
    require a declarative ``session_calendar``; missing calendar, non-session gaps, uncovered
    dates, or timestamps exceeding ``equity.timestamp_utc[-1]`` raise ``ExecutionRecordError``
    naming ``fills.timestamp_utc``. Annualization uses explicit ``annual_trading_days``,
    otherwise derives periods/year from ``session_calendar`` and ``bar_frequency`` via
    ``calendar_annual_periods``, and defaults to ``252.0``.
    """
    from backtest_and_analysis.evaluation.types import LongShortCountSummary, PortfolioMetrics

    if not isfinite(book) or book <= 0.0:
        raise ValueError(f"book must be finite and > 0, got {book!r}")
    if not isfinite(capital_base) or capital_base <= 0.0:
        raise ValueError(f"capital_base must be finite and > 0, got {capital_base!r}")
    ann_days = _resolve_annual_trading_days(
        annual_trading_days, session_calendar=session_calendar, bar_frequency=bar_frequency,
    )

    eq = record.equity
    n_periods = int(eq.num_rows)
    if n_periods == 0:
        if record.fills.num_rows > 0:
            raise ExecutionRecordError("fills.timestamp_utc: fills present with empty equity time axis")
        return PortfolioMetrics(
            "cross_sectional", None, 1, book, capital_base, "empty_panel", 0, 0,
            None, None, None, None, None, None, (),
            LongShortCountSummary(None, None, None, None, None, None, 0), None,
            annual_trading_days=ann_days,
        )

    eq_dates = np.array(eq["session_date"].to_pylist(), dtype=object)
    eq_ts_ns = eq["timestamp_utc"].cast(_TS_UTC).cast(pa.int64()).to_numpy(zero_copy_only=False)
    unique_dates, group_id = _group_session_dates(eq_dates)

    if verified_daily_pnl is None:
        bar_pnl = eq["pnl"].to_numpy(zero_copy_only=False).astype(np.float64)
        ok = np.isfinite(bar_pnl)
        has_pnl = np.bincount(group_id[ok], minlength=len(unique_dates)) > 0
        daily_pnl = np.bincount(group_id[ok], weights=bar_pnl[ok], minlength=len(unique_dates))[has_pnl]
        pnl_dates = unique_dates[has_pnl]
    else:
        if verified_daily_pnl.keys() != set(unique_dates):
            raise ExecutionRecordError("Verified daily PnL must cover exactly the equity sessions")
        pnl_dates = unique_dates
        daily_pnl = np.array([verified_daily_pnl[d] for d in pnl_dates], dtype=np.float64)
        if not np.isfinite(daily_pnl).all():
            raise ExecutionRecordError("Verified daily PnL must be finite")
    daily_to, to_dates = _daily_turnover_from_fills(
        record, unique_dates, eq_ts_ns, session_calendar=session_calendar, bar_frequency=bar_frequency,
        verified_fill_sessions=verified_fill_sessions,
    )
    n_days = int(len(daily_pnl))
    sharpe, returns, drawdown, turnover, margin_bps, fitness = summarize_window(
        daily_pnl, daily_to, book=book, capital_base=capital_base, annual_trading_days=ann_days,
    )
    yearly = summarize_yearly(
        daily_pnl, pnl_dates, daily_to, to_dates, book=book, capital_base=capital_base,
        annual_trading_days=ann_days,
    )
    count_summary, count_series = _counts_from_positions(record, unique_dates)
    return PortfolioMetrics(
        "cross_sectional", None, 1, book, capital_base, "no_valid_returns" if n_days == 0 else "ok",
        n_days, n_periods, sharpe, returns, drawdown, turnover, margin_bps, fitness,
        yearly, count_summary, count_series, annual_trading_days=ann_days,
    )
