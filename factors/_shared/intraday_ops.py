"""Pure intraday-to-daily panel normalization and feature aggregation helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .panel_ops import _as_datetime, _extract_valid_keys, coalesce_numeric, safe_div

_FIELD_AGG_MAP: dict[str, str] = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "factor": "last",
    "volume": "sum",
    "money": "sum",
}

_INTRADAY_ALIASES: dict[str, tuple[str, ...]] = {
    "open": ("open", "open_price", "price_open"),
    "high": ("high", "high_price", "price_high"),
    "low": ("low", "low_price", "price_low"),
    "close": ("close", "close_price", "price_close"),
    "volume": ("volume", "vol", "trade_volume", "turnover_volume"),
    "money": ("money", "amt", "amount", "trade_amount", "turnover_amount"),
    "turnover_ratio": ("turnover_ratio", "val_turnover_ratio", "turn_rate", "turnover_rate"),
}


def daily_agg_for_field(field: str) -> str:
    """Return canonical intraday-to-daily aggregation rule for a market field."""
    return _FIELD_AGG_MAP.get(field, "last")


def normalise_intraday_panel(data: pd.DataFrame | None, *, epsilon: float = 0.0) -> pd.DataFrame:
    """Validate intraday bars and retain one deterministic row per (code, timestamp)."""
    base_cols = ["date", "trade_date", "code"]
    if data is None or data.empty:
        return pd.DataFrame(columns=base_cols)
    work = data.reset_index(drop=True)
    keys = _extract_valid_keys(work, normalize_date=False)
    if keys is None or keys.empty:
        return pd.DataFrame(columns=base_cols)

    sliced = work.loc[keys.index]
    keys["trade_date"] = keys["date"].dt.normalize()
    for field, aliases in _INTRADAY_ALIASES.items():
        if not any(col in sliced.columns for col in aliases):
            continue
        series = coalesce_numeric(sliced, aliases)
        keys[field] = series.where(series > epsilon if field in {"open", "high", "low", "close", "turnover_ratio"} else series >= 0.0)

    ordered = ["date", "trade_date", "code"] + [c for c in keys.columns if c not in base_cols]
    return keys.loc[:, ordered].sort_values(["code", "date"], kind="mergesort").drop_duplicates(["code", "date"], keep="last").reset_index(drop=True)


def _require_cols(work: pd.DataFrame, cols: tuple[str, ...], context: str) -> None:
    missing = [c for c in cols if c not in work.columns]
    if missing:
        raise ValueError(f"Missing columns {missing} for aggregator '{context}'")


def _group_vwap(work: pd.DataFrame, keys: list[pd.Series], field: str, epsilon: float) -> pd.Series:
    """Compute per-(trade_date, code) VWAP using only finite price/volume bars."""
    if "volume" in work.columns:
        vol = pd.to_numeric(work["volume"], errors="coerce").astype(np.float64)
        if field == "money" and "money" in work.columns:
            money = pd.to_numeric(work["money"], errors="coerce").astype(np.float64)
            valid = np.isfinite(money) & np.isfinite(vol) & (vol >= 0.0)
            num_raw = money
        elif field != "money" and field in work.columns:
            price = pd.to_numeric(work[field], errors="coerce").astype(np.float64)
            valid = np.isfinite(price) & np.isfinite(vol) & (vol >= 0.0)
            num_raw = price * vol
        elif "money" in work.columns:
            money = pd.to_numeric(work["money"], errors="coerce").astype(np.float64)
            valid = np.isfinite(money) & np.isfinite(vol) & (vol >= 0.0)
            num_raw = money
        else:
            num_raw = None
        if num_raw is not None:
            return safe_div(
                num_raw.where(valid).groupby(keys, sort=False).sum(min_count=1),
                vol.where(valid).groupby(keys, sort=False).sum(min_count=1),
                epsilon=epsilon,
            )
    raise ValueError(f"vwap requires ('{field}', 'volume') or ('money', 'volume') columns")


def aggregate_intraday_feature(
    panel: pd.DataFrame | None,
    field: str,
    aggregator: str,
    *,
    feature_name: str | None = None,
    tail_bars: int = 6,
    epsilon: float = 0.0,
) -> pd.Series:
    """Aggregate an intraday bar panel into a daily (trade_date, code) feature Series."""
    if tail_bars < 1:
        raise ValueError("tail_bars must be >= 1")
    out_name = feature_name or f"{aggregator}_{field}"
    if panel is None or panel.empty:
        return pd.Series(dtype=np.float64, name=out_name)
    if "code" not in panel.columns or ("trade_date" not in panel.columns and "date" not in panel.columns):
        raise ValueError("panel must contain 'code' and 'trade_date' or 'date'")

    needed = {c for c in ("date", "trade_date", "code", field, "open", "high", "low", "close", "volume", "money") if c in panel.columns}
    work = panel.loc[:, sorted(needed)].reset_index(drop=True)
    raw_code = work["code"].where(work["code"].notna(), np.nan)
    codes = raw_code.astype(str).str.strip().where(raw_code.notna(), "")
    valid = codes.ne("") & codes.ne("nan") & codes.ne("None")
    work["code"] = codes

    if "date" in work.columns:
        parsed_date = _as_datetime(work["date"])
        valid = valid & parsed_date.notna()
        work["_parsed_date"] = parsed_date
    work["trade_date"] = (
        _as_datetime(work["trade_date"]).dt.normalize()
        if "trade_date" in work.columns
        else work["_parsed_date"].dt.normalize()
    )
    work = work.loc[valid & work["trade_date"].notna()]
    if work.empty:
        return pd.Series(dtype=np.float64, name=out_name)

    sort_cols = ["trade_date", "code", "_parsed_date"] if "_parsed_date" in work.columns else ["trade_date", "code"]
    work = work.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    for col in {field, "open", "high", "low", "close", "volume", "money"}:
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce").astype(np.float64)
    keys = [work["trade_date"], work["code"]]

    if aggregator == "sum":
        _require_cols(work, (field,), aggregator)
        series = work[field].groupby(keys, sort=False).sum(min_count=1)
    elif aggregator in {"first", "last", "max", "min", "median", "mean", "std"}:
        _require_cols(work, (field,), aggregator)
        series = getattr(work[field].groupby(keys, sort=False), aggregator)()
    elif aggregator == "range":
        _require_cols(work, (field,), aggregator)
        grp = work[field].groupby(keys, sort=False)
        series = grp.max() - grp.min()
    elif aggregator == "vwap":
        series = _group_vwap(work, keys, field, epsilon)
    elif aggregator == "realized_vol":
        _require_cols(work, ("close",), aggregator)
        series = work["close"].groupby(keys, sort=False).pct_change(fill_method=None).groupby(keys, sort=False).std()
    elif aggregator == "high_low_range":
        _require_cols(work, ("high", "low", "close"), aggregator)
        spread = work["high"].groupby(keys, sort=False).max() - work["low"].groupby(keys, sort=False).min()
        series = safe_div(spread, work["close"].groupby(keys, sort=False).last().abs(), epsilon=epsilon)
    elif aggregator == "close_open_gap":
        _require_cols(work, ("open", "close"), aggregator)
        open_first = work["open"].groupby(keys, sort=False).first()
        series = safe_div(work["close"].groupby(keys, sort=False).last() - open_first, open_first.abs(), epsilon=epsilon)
    elif aggregator == "close_vwap_gap":
        _require_cols(work, ("close",), aggregator)
        vwap = _group_vwap(work, keys, field, epsilon)
        series = safe_div(work["close"].groupby(keys, sort=False).last() - vwap, vwap.abs(), epsilon=epsilon)
    elif aggregator in {"morning_mean", "afternoon_mean", "last_n_mean", "volume_imbalance", "money_imbalance", "volume_concentration", "money_concentration"}:
        _require_cols(work, (field,), aggregator)
        gb_pos = work.groupby(keys, sort=False)
        pos_in_day = gb_pos.cumcount()
        day_len = gb_pos["code"].transform("size")
        if aggregator in {"morning_mean", "afternoon_mean", "last_n_mean"}:
            mask = pos_in_day < np.maximum(1, day_len // 2) if aggregator == "morning_mean" else pos_in_day >= (day_len // 2 if aggregator == "afternoon_mean" else day_len - tail_bars)
            series = work[field].where(mask).groupby(keys, sort=False).mean()
        elif aggregator in {"volume_imbalance", "money_imbalance"}:
            # A single bar has no first half. Preserve NaN to avoid a spurious +1 imbalance.
            morning = work[field].where(pos_in_day < (day_len // 2)).groupby(keys, sort=False).sum(min_count=1)
            afternoon = work[field].where(pos_in_day >= (day_len // 2)).groupby(keys, sort=False).sum(min_count=1)
            series = safe_div(afternoon - morning, work[field].abs().groupby(keys, sort=False).sum(min_count=1), epsilon=epsilon)
        else:
            tail_sum = work[field].where(pos_in_day >= (day_len - tail_bars)).groupby(keys, sort=False).sum(min_count=1)
            series = safe_div(tail_sum, work[field].abs().groupby(keys, sort=False).sum(min_count=1), epsilon=epsilon)
    else:
        raise ValueError(f"Unsupported intraday aggregator: {aggregator!r}")

    return series.astype(np.float64).replace([np.inf, -np.inf], np.nan).rename(out_name)
