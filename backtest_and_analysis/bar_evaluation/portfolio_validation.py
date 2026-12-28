"""Validate optional `portfolio_metrics` payloads in published summary.json."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from .normalization import _array, _canonical_json, _count, _json_safe, _metric, _object, _require
from .schema import _PORTFOLIO_TABLE_COLUMNS, _SPLIT_NAMES

_REQUIRED = (
    "split", "frequency", "scope", "horizon_bars", "book", "capital_base", "status",
    "n_days", "n_periods", "sharpe", "returns", "drawdown", "turnover",
    "margin_bps", "fitness", "yearly", "long_short_count",
)


def _nonneg(value: Any, field: str) -> float | None:
    num = _metric(value, field)
    if num is not None:
        _require(num >= 0.0, field, "a non-negative finite number or null")
    return num


def _validate_yearly(yearly_raw: Any, field: str) -> str:
    items, seen = _array(yearly_raw, field), set()
    for idx, entry in enumerate(items):
        p = f"{field}[{idx}]"
        row = _object(entry, p, "year", "n_days", "sharpe", "returns", "turnover", "drawdown")
        year = _count(row["year"], f"{p}.year", minimum=1)
        _require(year not in seen, p, "unique calendar years")
        seen.add(year)
        _count(row["n_days"], f"{p}.n_days", minimum=0)
        _metric(row["sharpe"], f"{p}.sharpe")
        _metric(row["returns"], f"{p}.returns")
        _nonneg(row["turnover"], f"{p}.turnover")
        _nonneg(row["drawdown"], f"{p}.drawdown")
    return _canonical_json(_json_safe(items))


def _validate_count_series(raw: Any, field: str) -> str | None:
    if raw is None:
        return None
    s = _object(raw, field, "timestamps", "long_count", "short_count", "granularity")
    gran = s["granularity"]
    _require(gran in ("period", "daily_mean"), f"{field}.granularity", "'period' or 'daily_mean'")
    ts, lc, sc = _array(s["timestamps"], f"{field}.timestamps"), _array(s["long_count"], f"{field}.long_count"), _array(s["short_count"], f"{field}.short_count")
    _require(len(ts) == len(lc) == len(sc), field, "equal-length series arrays")
    for idx, val in enumerate(ts):
        _require(isinstance(val, str) and bool(val.strip()), f"{field}.timestamps[{idx}]", "a nonempty timestamp")
    for name, vals in (("long_count", lc), ("short_count", sc)):
        for idx, val in enumerate(vals):
            _count(val, f"{field}.{name}[{idx}]", minimum=0) if gran == "period" else _require(_nonneg(val, f"{field}.{name}[{idx}]") is not None, f"{field}.{name}[{idx}]", "finite >= 0")
    return _canonical_json(_json_safe(s))


def prepare_portfolio_metrics(
    summary: Mapping[str, Any],
    identity_hash: str,
    *,
    instruments: Iterable[str] | None = None,
    frequencies: Iterable[str] | None = None,
    ts_streams: Iterable[tuple[str, str]] | None = None,
) -> list[tuple[Any, ...]]:
    """Validate optional `portfolio_metrics` in summary.json and return DuckDB row tuples."""
    if "portfolio_metrics" not in summary:
        return []
    records = _array(summary["portfolio_metrics"], "portfolio_metrics")
    splits_obj = summary.get("splits")
    allowed_splits = set(splits_obj.keys()) & set(_SPLIT_NAMES) if isinstance(splits_obj, Mapping) and splits_obj else {"full"}
    expected_scopes = {"cross_sectional"} if summary.get("analysis_mode") == "cross_sectional" else {"per_instrument", "multi_instrument_summary"}
    valid_instruments = set(instruments) if instruments is not None else None
    valid_frequencies = set(frequencies) if frequencies is not None else None
    valid_ts_streams = set(ts_streams) if ts_streams is not None else None
    seen_keys: set[tuple[str, str, str, str | None]] = set()
    tuples: list[tuple[Any, ...]] = []
    for row_index, raw in enumerate(records):
        f = f"portfolio_metrics[{row_index}]"
        rec = _object(raw, f, *_REQUIRED)
        split, frequency, scope, inst = rec["split"], rec["frequency"], rec["scope"], rec.get("instrument_id")
        _require(isinstance(split, str) and split in allowed_splits, f"{f}.split", f"one of {sorted(allowed_splits)}")
        _require(isinstance(frequency, str) and bool(frequency.strip()), f"{f}.frequency", "a nonempty string")
        if valid_frequencies is not None:
            _require(frequency in valid_frequencies, f"{f}.frequency", f"one of verified frequencies {sorted(valid_frequencies)}")
        _require(isinstance(scope, str) and scope in expected_scopes, f"{f}.scope", f"one of {sorted(expected_scopes)}")
        _require(isinstance(inst, str) and bool(inst.strip()) if scope == "per_instrument" else inst is None, f"{f}.instrument_id", "valid instrument_id")
        if scope == "per_instrument" and valid_instruments is not None:
            _require(inst in valid_instruments, f"{f}.instrument_id", f"one of verified instruments {sorted(valid_instruments)}")
        if scope == "per_instrument" and valid_ts_streams is not None:
            _require((frequency, inst) in valid_ts_streams, f"{f}.instrument_id", "instrument_id verified at this frequency")
        horizon_bars = _count(rec["horizon_bars"], f"{f}.horizon_bars", minimum=1)
        _require(horizon_bars == 1, f"{f}.horizon_bars", "1")
        _require((split, frequency, scope, inst) not in seen_keys, f, "unique (split, frequency, scope, instrument_id)")
        seen_keys.add((split, frequency, scope, inst))
        book, cap = _metric(rec["book"], f"{f}.book"), _metric(rec["capital_base"], f"{f}.capital_base")
        _require(book is not None and book > 0.0 and cap is not None and cap > 0.0, f, "positive book and capital_base")
        _require(isinstance(rec["status"], str) and bool(rec["status"].strip()), f"{f}.status", "a nonempty string")
        n_days, n_periods = _count(rec["n_days"], f"{f}.n_days", minimum=0), _count(rec["n_periods"], f"{f}.n_periods", minimum=0)
        lsc = _object(rec["long_short_count"], f"{f}.long_short_count", "long_mean", "long_median", "long_min", "short_mean", "short_median", "short_min", "n_periods")
        _require(_count(lsc["n_periods"], f"{f}.long_short_count.n_periods", minimum=0) == n_periods, f"{f}.long_short_count.n_periods", "matching n_periods")
        ann_days = _metric(rec.get("annual_trading_days"), f"{f}.annual_trading_days")
        if ann_days is not None:
            _require(ann_days > 0.0, f"{f}.annual_trading_days", "a positive finite number or null")
        row_map = {
            "identity_hash": identity_hash, "row_index": row_index, "split": split, "frequency": frequency, "scope": scope, "instrument_id": inst,
            "horizon_bars": horizon_bars, "book": book, "capital_base": cap, "status": rec["status"],
            "n_days": n_days, "n_periods": n_periods, "sharpe": _metric(rec["sharpe"], f"{f}.sharpe"), "returns": _metric(rec["returns"], f"{f}.returns"),
            "drawdown": _nonneg(rec["drawdown"], f"{f}.drawdown"), "turnover": _nonneg(rec["turnover"], f"{f}.turnover"),
            "margin_bps": _metric(rec["margin_bps"], f"{f}.margin_bps"), "fitness": _metric(rec["fitness"], f"{f}.fitness"),
            "long_count_mean": _nonneg(lsc["long_mean"], f"{f}.long_short_count.long_mean"), "long_count_median": _nonneg(lsc["long_median"], f"{f}.long_short_count.long_median"),
            "long_count_min": None if lsc["long_min"] is None else _count(lsc["long_min"], f"{f}.long_short_count.long_min", minimum=0),
            "short_count_mean": _nonneg(lsc["short_mean"], f"{f}.long_short_count.short_mean"), "short_count_median": _nonneg(lsc["short_median"], f"{f}.long_short_count.short_median"),
            "short_count_min": None if lsc["short_min"] is None else _count(lsc["short_min"], f"{f}.long_short_count.short_min", minimum=0),
            "yearly_json": _validate_yearly(rec["yearly"], f"{f}.yearly"), "count_series_json": _validate_count_series(rec.get("count_series"), f"{f}.count_series"),
            "annual_trading_days": ann_days,
        }
        tuples.append(tuple(row_map[col] for col in _PORTFOLIO_TABLE_COLUMNS))
    return tuples
