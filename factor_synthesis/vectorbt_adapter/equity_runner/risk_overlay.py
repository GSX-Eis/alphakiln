"""Risk overlay, volatility estimation, and crisis-guard logic for equity backtests."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ...portfolio_plugins import get_position_plugin
from ..slot_provider import (
    SlotDataProvider,
    extract_risk_attrs,
    risk_breadth_returns,
    same_contract_returns_from_prices,
    slice_causal_history,
    strict_returns_from_prices,
    validate_max_weight,
)
from ..utils import parse_weighting_scheme
from .optimizer import parse_mvo_config


def parse_crisis_guard_config(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Parse the composite crisis-warning block under ``risk_overlay.crisis_guard``.

    Data-driven replacement for calendar skip_months: several independent
    crisis signals vote each day, and the book is de-risked only when at
    least ``min_triggers`` of them fire simultaneously (single-signal noise
    is ignored). All signals use prior-day data only (no look-ahead).
    """
    signals = raw.get("signals")
    signals = dict(signals) if isinstance(signals, dict) else {}

    def _sig(name: str) -> Dict[str, Any]:
        value = signals.get(name)
        return dict(value) if isinstance(value, dict) else {}

    limit_down = _sig("limit_down")
    turnover_collapse = _sig("turnover_collapse")
    breadth = _sig("breadth")
    spread = _sig("spread")
    return {
        "enabled": bool(raw.get("enabled", False)),
        # >=min_triggers simultaneous signals -> exposure *= derisk_exposure
        "min_triggers": max(1, int(raw.get("min_triggers", 2))),
        "derisk_exposure": float(raw.get("derisk_exposure", 0.3)),
        # >=hard_exit_triggers simultaneous signals -> full exit (exposure 0)
        "hard_exit_triggers": max(1, int(raw.get("hard_exit_triggers", 3))),
        # Stay de-risked for this many trading days after the last trigger
        # to avoid whipsawing back into a crashing market.
        "cooldown_days": max(0, int(raw.get("cooldown_days", 3))),
        "signals": {
            "limit_down": {
                "enabled": bool(limit_down.get("enabled", True)),
                # Fraction of the candidate pool closing at the limit-down
                # price the prior day.
                "fraction_threshold": float(
                    limit_down.get("fraction_threshold", 0.05)
                ),
            },
            "turnover_collapse": {
                "enabled": bool(turnover_collapse.get("enabled", True)),
                "short_window": max(
                    1, int(turnover_collapse.get("short_window", 5))
                ),
                "long_window": max(
                    5, int(turnover_collapse.get("long_window", 60))
                ),
                # Pool aggregate turnover (money) short MA / long MA below
                # this ratio = liquidity is evaporating.
                "ratio_threshold": float(
                    turnover_collapse.get("ratio_threshold", 0.6)
                ),
            },
            "breadth": {
                "enabled": bool(breadth.get("enabled", True)),
                "loss_threshold": float(breadth.get("loss_threshold", -0.05)),
                "breadth_threshold": float(breadth.get("breadth_threshold", 0.4)),
            },
            "spread": {
                "enabled": bool(spread.get("enabled", True)),
                "micro_index": (
                    str(spread["micro_index"])
                    if spread.get("micro_index")
                    else None
                ),
                "benchmark_index": (
                    str(spread["benchmark_index"])
                    if spread.get("benchmark_index")
                    else None
                ),
                "spread_window_days": max(
                    2, int(spread.get("spread_window_days", 20))
                ),
                "zscore_window_days": max(
                    20, int(spread.get("zscore_window_days", 250))
                ),
                "z_threshold": float(spread.get("z_threshold", -1.5)),
            },
        },
    }


def parse_overlay_config(top_k_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Parse the optional portfolio-overlay block from top_k_strategy config.

    Returns a fully-defaulted overlay spec so downstream code never has to
    re-check for missing keys. Every feature defaults to disabled.
    """

    def _section(name: str) -> Dict[str, Any]:
        raw = top_k_cfg.get(name)
        return dict(raw) if isinstance(raw, dict) else {}

    banding = _section("banding")
    tranches = _section("tranches")
    partial_rebalance = _section("partial_rebalance")
    weighting = _section("weighting")
    liquidity_cap = _section("liquidity_cap")
    risk_overlay = _section("risk_overlay")
    crisis_guard = risk_overlay.get("crisis_guard")
    crisis_guard = dict(crisis_guard) if isinstance(crisis_guard, dict) else {}
    vol_targeting = risk_overlay.get("vol_targeting")
    vol_targeting = dict(vol_targeting) if isinstance(vol_targeting, dict) else {}
    drawdown_control = risk_overlay.get("drawdown_control")
    drawdown_control = (
        dict(drawdown_control) if isinstance(drawdown_control, dict) else {}
    )
    breadth_filter = risk_overlay.get("breadth_filter")
    breadth_filter = (
        dict(breadth_filter) if isinstance(breadth_filter, dict) else {}
    )
    regime_filter = risk_overlay.get("regime_filter")
    regime_filter = dict(regime_filter) if isinstance(regime_filter, dict) else {}
    external_regime = risk_overlay.get("external_regime")
    external_regime = (
        dict(external_regime) if isinstance(external_regime, dict) else {}
    )

    return {
        "banding": {
            "enabled": bool(banding.get("enabled", False)),
            "buy_rank_pct": float(banding.get("buy_rank_pct", 0.04)),
            "sell_rank_pct": float(banding.get("sell_rank_pct", 0.10)),
        },
        "tranches": {
            "enabled": bool(tranches.get("enabled", False)),
            "n_tranches": max(1, int(tranches.get("n_tranches", 1))),
        },
        "partial_rebalance": {
            # Garleanu-Pedersen style partial adjustment: each rebalance
            # trades only `trade_rate` of the gap between current holdings
            # and the fresh target book.
            "enabled": bool(partial_rebalance.get("enabled", False)),
            "trade_rate": min(
                1.0, max(0.01, float(partial_rebalance.get("trade_rate", 0.3)))
            ),
            # Positions decayed below this weight are liquidated outright
            # so exiting names don't linger as dust forever.
            "min_weight": max(
                0.0, float(partial_rebalance.get("min_weight", 0.02))
            ),
        },
        "weighting": {
            "scheme": parse_weighting_scheme(weighting.get("scheme", "equal")),
            "max_weight": validate_max_weight(weighting.get("max_weight")),
            "vol_lookback_days": max(
                2, int(weighting.get("vol_lookback_days", 20))
            ),
            "mvo": parse_mvo_config(weighting.get("mvo")),
        },
        "liquidity_cap": {
            "enabled": bool(liquidity_cap.get("enabled", False)),
            "adv_lookback_days": max(
                1, int(liquidity_cap.get("adv_lookback_days", 20))
            ),
            "max_participation": float(liquidity_cap.get("max_participation", 0.1)),
            "capital_base": liquidity_cap.get("capital_base"),
        },
        "risk_overlay": {
            "vol_targeting": {
                "enabled": bool(vol_targeting.get("enabled", False)),
                "target_annual_vol": float(
                    vol_targeting.get("target_annual_vol", 0.20)
                ),
                "lookback_days": max(
                    5, int(vol_targeting.get("lookback_days", 20))
                ),
                "min_exposure": float(vol_targeting.get("min_exposure", 0.3)),
                "max_exposure": float(vol_targeting.get("max_exposure", 1.0)),
            },
            "drawdown_control": {
                "enabled": bool(drawdown_control.get("enabled", False)),
                "derisk_dd": float(drawdown_control.get("derisk_dd", -0.12)),
                "derisk_exposure": float(
                    drawdown_control.get("derisk_exposure", 0.5)
                ),
                "exit_dd": float(drawdown_control.get("exit_dd", -0.20)),
                "reentry_dd": float(drawdown_control.get("reentry_dd", -0.08)),
            },
            "breadth_filter": {
                "enabled": bool(breadth_filter.get("enabled", False)),
                "loss_threshold": float(
                    breadth_filter.get("loss_threshold", -0.05)
                ),
                "breadth_threshold": float(
                    breadth_filter.get("breadth_threshold", 0.5)
                ),
                "derisk_exposure": float(
                    breadth_filter.get("derisk_exposure", 0.5)
                ),
            },
            "regime_filter": {
                "enabled": bool(regime_filter.get("enabled", False)),
                "micro_index": (
                    str(regime_filter["micro_index"])
                    if regime_filter.get("micro_index")
                    else None
                ),
                "benchmark_index": (
                    str(regime_filter["benchmark_index"])
                    if regime_filter.get("benchmark_index")
                    else None
                ),
                "spread_window_days": max(
                    2, int(regime_filter.get("spread_window_days", 20))
                ),
                "zscore_window_days": max(
                    20, int(regime_filter.get("zscore_window_days", 250))
                ),
                "derisk_z": float(regime_filter.get("derisk_z", -1.5)),
                "derisk_exposure": float(regime_filter.get("derisk_exposure", 0.5)),
                "exit_z": float(regime_filter.get("exit_z", -2.5)),
            },
            "external_regime": {
                "enabled": bool(external_regime.get("enabled", False)),
                "position_plugin_id": str(
                    external_regime.get("position_plugin_id", "") or ""
                ),
                "signal_path": str(external_regime.get("signal_path", "") or ""),
                "signal_sha256": str(
                    external_regime.get("signal_sha256", "") or ""
                ),
                "date_column": str(
                    external_regime.get("date_column", "effective_date")
                ),
                "observed_through_column": str(
                    external_regime.get(
                        "observed_through_column", "observed_through"
                    )
                ),
                "score_column": str(
                    external_regime.get("score_column", "regime_score")
                ),
                "min_exposure": float(external_regime.get("min_exposure", 0.5)),
                "max_exposure": float(external_regime.get("max_exposure", 1.0)),
                "slope": float(external_regime.get("slope", 0.5)),
                "missing_exposure": float(
                    external_regime.get("missing_exposure", 1.0)
                ),
                "require_valid_until": bool(
                    external_regime.get("require_valid_until", False)
                ),
            },
            "crisis_guard": parse_crisis_guard_config(crisis_guard),
        },
    }


def risk_overlay_active(overlay: Dict[str, Any]) -> bool:
    """Return True if any risk-overlay sub-feature is enabled."""
    risk = overlay["risk_overlay"]
    return bool(
        risk["vol_targeting"]["enabled"]
        or risk["drawdown_control"]["enabled"]
        or risk["breadth_filter"]["enabled"]
        or risk["regime_filter"]["enabled"]
        or risk["external_regime"]["enabled"]
        or risk["crisis_guard"]["enabled"]
    )


def overlay_active(overlay: Dict[str, Any]) -> bool:
    """Return True if any overlay feature deviates from the baseline."""
    if overlay["banding"]["enabled"]:
        return True
    if overlay["tranches"]["enabled"] and overlay["tranches"]["n_tranches"] > 1:
        return True
    if overlay["partial_rebalance"]["enabled"]:
        return True
    weighting = overlay["weighting"]
    if weighting["scheme"] != "equal":
        return True
    if weighting["max_weight"] is not None:
        return True
    if overlay["liquidity_cap"]["enabled"]:
        return True
    if risk_overlay_active(overlay):
        return True
    return False


def overlay_summary(overlay: Dict[str, Any]) -> Dict[str, Any]:
    """Build a compact diagnostic summary dictionary for active overlay settings."""
    risk = overlay["risk_overlay"]
    return {
        "banding": overlay["banding"]["enabled"],
        "tranches": overlay["tranches"]["n_tranches"]
        if overlay["tranches"]["enabled"]
        else 1,
        "partial_rebalance": (
            overlay["partial_rebalance"]["trade_rate"]
            if overlay["partial_rebalance"]["enabled"]
            else None
        ),
        "weighting": overlay["weighting"]["scheme"],
        "max_weight": overlay["weighting"]["max_weight"],
        "liquidity_cap": overlay["liquidity_cap"]["enabled"],
        "vol_targeting": risk["vol_targeting"]["enabled"],
        "drawdown_control": risk["drawdown_control"]["enabled"],
        "breadth_filter": risk["breadth_filter"]["enabled"],
        "regime_filter": risk["regime_filter"]["enabled"],
        "external_regime": (
            risk["external_regime"]["position_plugin_id"]
            if risk["external_regime"]["enabled"]
            else None
        ),
        "strategy_plugin": overlay.get("strategy_plugin_id"),
        "crisis_guard": risk["crisis_guard"]["enabled"],
    }


def trailing_volatility(
    stocks: List[str],
    price_df: pd.DataFrame,
    as_of_date: Any,
    vol_lookback_days: int,
    *,
    returns_df: Optional[pd.DataFrame] = None,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, Optional[float]]:
    """Trailing daily-return volatility per stock using closes up to as_of_date."""
    if not stocks:
        return {}
    log = logger or logging.getLogger(__name__)
    lookback = int(vol_lookback_days)
    result: Dict[str, Optional[float]] = {stock: None for stock in stocks}
    if lookback <= 0:
        return result
    attr_rets, concrete_df = extract_risk_attrs(price_df, returns_df)
    if attr_rets is not None:
        sliced = slice_causal_history(attr_rets, as_of_date, logger=log)
        if sliced is None:
            return result
        window_rets = sliced.tail(lookback)
        for stock in stocks:
            if stock in window_rets.columns:
                rets = window_rets[stock].dropna()
                result[stock] = float(rets.std()) if len(rets) >= 2 else None
        return result

    sliced = slice_causal_history(price_df, as_of_date, logger=log)
    if sliced is None:
        return result
    window = sliced.tail(lookback + 1)
    present = [s for s in stocks if s in window.columns]
    if not present:
        return result
    rets_df = (
        same_contract_returns_from_prices(window[present], concrete_df).iloc[1:]
        if concrete_df is not None
        else strict_returns_from_prices(window[present]).iloc[1:]
    )
    for stock in present:
        rets = rets_df[stock].dropna()
        result[stock] = float(rets.std()) if len(rets) >= 2 else None
    return result


def _loss_breadth_series(
    daily_rets: pd.DataFrame,
    loss_threshold: float,
) -> pd.Series:
    """Compute per-bar fraction of finite returns strictly below ``loss_threshold``.

    Rows with zero valid finite observations return ``NaN`` while preserving index
    alignment so downstream ``breadth >= threshold`` evaluates to ``False`` without
    falling back to an earlier session.
    """
    if daily_rets.empty or len(daily_rets.columns) == 0:
        return pd.Series(np.nan, index=daily_rets.index, dtype=float)
    numeric = daily_rets.apply(pd.to_numeric, errors="coerce").astype(float)
    valid = numeric.notna() & np.isfinite(numeric)
    valid_count = valid.sum(axis=1).astype(float)
    loss_count = (valid & (numeric < loss_threshold)).sum(axis=1).astype(float)
    return loss_count.div(valid_count.where(valid_count > 0.0, np.nan))


def load_external_regime_signal(
    config: Dict[str, Any],
    *,
    repo_root: Optional[Path] = None,
) -> pd.DataFrame:
    """Load and validate one hash-bound PIT regime signal artifact."""
    path = Path(config["signal_path"]).expanduser()
    if not path.is_absolute():
        root = repo_root if repo_root is not None else Path(__file__).resolve().parents[3]
        path = root / path
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"external regime signal not found: {path}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != config["signal_sha256"]:
        raise ValueError(f"external regime signal hash mismatch: {path}")

    source_columns = [
        config["date_column"],
        config["observed_through_column"],
        config["score_column"],
    ]
    raw = pd.read_parquet(path)
    if config.get("require_valid_until", False) and "valid_until" not in raw:
        raise ValueError("external regime signal requires valid_until")
    if "valid_until" in raw:
        source_columns.append("valid_until")
    frame = raw[source_columns].rename(
        columns={
            config["date_column"]: "effective_date",
            config["observed_through_column"]: "observed_through",
            config["score_column"]: "score",
        }
    )
    frame["effective_date"] = pd.to_datetime(
        frame["effective_date"], errors="coerce"
    ).dt.normalize()
    frame["observed_through"] = pd.to_datetime(
        frame["observed_through"], errors="coerce"
    ).dt.normalize()
    frame["score"] = pd.to_numeric(frame["score"], errors="coerce")
    if "valid_until" in frame:
        frame["valid_until"] = pd.to_datetime(
            frame["valid_until"], errors="coerce"
        ).dt.normalize()
        if (frame["valid_until"] < frame["effective_date"]).any():
            raise ValueError("external regime signal expires before effective_date")
    if (
        frame.empty
        or frame.isna().any().any()
        or frame["effective_date"].duplicated().any()
        or not np.isfinite(frame["score"]).all()
        or (frame["observed_through"] >= frame["effective_date"]).any()
    ):
        raise ValueError("external regime signal violates uniqueness or PIT timing")
    return frame.sort_values("effective_date").reset_index(drop=True)


def _align_prices_to_sessions(
    price_df: pd.DataFrame,
    session_grid: Optional[pd.DatetimeIndex],
    *,
    cal: Any = None,
) -> pd.DataFrame:
    """Reindex sparse daily price frames onto the interior session grid so shift(1) never bridges gaps."""
    if price_df.empty or not isinstance(price_df.index, pd.DatetimeIndex):
        return price_df
    idx = price_df.index
    if idx.hasnans or idx.has_duplicates:
        return price_df
    grid = session_grid
    if (grid is None or len(grid) == 0) and cal is not None and hasattr(cal, "sessions"):
        raw = cal.sessions()
        if len(raw) > 0:
            grid = pd.DatetimeIndex(pd.to_datetime(raw)).normalize().unique().sort_values()
    if grid is None or len(grid) == 0:
        return price_df
    if idx.tz is None and idx.equals(idx.normalize()):
        in_range = grid[(grid >= idx.min()) & (grid <= idx.max())]
        if len(in_range) > len(idx) and idx.isin(in_range).all():
            aligned = price_df.reindex(in_range)
            aligned.attrs = dict(getattr(price_df, "attrs", {}))
            return aligned
    elif idx.tz is not None:
        utc_grid = None
        if idx.equals(idx.normalize()):
            utc_grid = grid.tz_localize("UTC")
        elif cal is not None and hasattr(cal, "bar_grid"):
            try:
                cal_grid = cal.bar_grid("1d")
                if not cal_grid.empty:
                    utc_grid = pd.DatetimeIndex(
                        pd.to_datetime(cal_grid["timestamp_utc"], utc=True)
                    ).unique().sort_values()
            except (ValueError, NotImplementedError, LookupError):
                utc_grid = None
        if utc_grid is not None and len(utc_grid) > 0:
            idx_utc = idx.tz_convert("UTC")
            in_range = utc_grid[(utc_grid >= idx_utc.min()) & (utc_grid <= idx_utc.max())]
            if len(in_range) > len(idx_utc) and idx_utc.isin(in_range).all():
                aligned = price_df.set_axis(idx_utc).reindex(in_range)
                aligned.attrs = dict(getattr(price_df, "attrs", {}))
                return aligned
    return price_df


def crisis_guard_vote_series(
    cg: Dict[str, Any],
    pool_stocks: List[str],
    price_df: pd.DataFrame,
    *,
    returns_df: Optional[pd.DataFrame] = None,
    slot_provider: Optional[SlotDataProvider] = None,
    price_db_conn: Optional[Any] = None,
    price_db_path: Optional[str] = None,
    regime_spread_fn: Optional[Callable[[Dict[str, Any]], Optional[pd.Series]]] = None,
    logger: Optional[logging.Logger] = None,
    session_grid: Optional[pd.DatetimeIndex] = None,
) -> List[pd.Series]:
    """Build the daily boolean vote series for each enabled crisis signal."""
    log = logger or logging.getLogger(__name__)
    attr_rets, concrete_df = extract_risk_attrs(price_df, returns_df)
    sigs = cg["signals"]
    votes: List[pd.Series] = []
    start_str: Optional[str] = None
    end_str: Optional[str] = None
    idx_source = (
        price_df
        if not price_df.empty
        else (attr_rets if attr_rets is not None else price_df)
    )
    if not idx_source.empty:
        long_win = int(sigs.get("turnover_collapse", {}).get("long_window", 60))
        buf_days = max(30, long_win * 2)
        min_ts = pd.Timestamp(idx_source.index.min())
        max_ts = pd.Timestamp(idx_source.index.max())
        if min_ts.tzinfo is not None:
            min_ts = min_ts.tz_convert("UTC").tz_localize(None)
            max_ts = max_ts.tz_convert("UTC").tz_localize(None)
        start_str = (min_ts.normalize() - pd.Timedelta(days=buf_days)).strftime("%Y-%m-%d")
        end_str = max_ts.normalize().strftime("%Y-%m-%d")
    if sigs["limit_down"]["enabled"] and slot_provider is not None:
        frac = slot_provider.pool_limit_down_fraction(
            pool_stocks,
            price_db_conn,
            price_db_path,
            start_date=start_str,
            end_date=end_str,
        )
        if frac is not None:
            votes.append((frac.notna() & np.isfinite(frac) & (frac >= sigs["limit_down"]["fraction_threshold"])).astype(bool))
    if sigs["turnover_collapse"]["enabled"] and slot_provider is not None:
        tc = sigs["turnover_collapse"]
        ratio = slot_provider.pool_turnover_ratio(
            pool_stocks,
            tc["short_window"],
            tc["long_window"],
            price_db_conn,
            price_db_path,
            start_date=start_str,
            end_date=end_str,
        )
        if ratio is not None:
            votes.append((ratio.notna() & np.isfinite(ratio) & (ratio <= tc["ratio_threshold"])).astype(bool))
    if sigs["breadth"]["enabled"]:
        br = sigs["breadth"]
        cal = getattr(slot_provider.slot, "calendar", None) if (slot_provider is not None and slot_provider.slot is not None) else None
        aligned_prices = _align_prices_to_sessions(price_df, session_grid, cal=cal) if attr_rets is None else price_df
        daily_rets = risk_breadth_returns(
            aligned_prices, pool_stocks, attr_rets=attr_rets, concrete_df=concrete_df
        )
        if daily_rets is not None:
            breadth = _loss_breadth_series(daily_rets, br["loss_threshold"])
            votes.append((breadth.notna() & np.isfinite(breadth) & (breadth >= br["breadth_threshold"])).astype(bool))
    if sigs["spread"]["enabled"]:
        sp = dict(sigs["spread"])
        z = (
            regime_spread_fn(sp)
            if regime_spread_fn is not None
            else (
                slot_provider.regime_spread_zscore(sp, price_db_conn, price_db_path)
                if slot_provider is not None
                else None
            )
        )
        if z is not None:
            votes.append((z.notna() & np.isfinite(z) & (z <= sp["z_threshold"])).astype(bool))
    log.info(
        f"[Overlay] crisis_guard active with {len(votes)} signal series "
        f"(min_triggers={cg['min_triggers']}, derisk={cg['derisk_exposure']}, "
        f"hard_exit={cg['hard_exit_triggers']}, cooldown={cg['cooldown_days']}d)"
    )
    return votes


def _previous_in_sorted_index(
    grid: pd.DatetimeIndex,
    target: pd.Timestamp,
) -> Optional[pd.Timestamp]:
    """Return the greatest timestamp strictly less than ``target`` in sorted ``grid``."""
    if len(grid) == 0:
        return None
    pos = int(grid.searchsorted(target, side="left"))
    return grid[pos - 1] if pos > 0 else None


def _build_session_lookup(
    series: pd.Series,
    *,
    provider: SlotDataProvider,
    cal: Any,
) -> Dict[pd.Timestamp, Tuple[Optional[pd.Timestamp], Any]]:
    """Map each session date to ``(utc_ts_or_none, last_value)`` at fixed session granularity."""
    lookup: Dict[pd.Timestamp, Tuple[Optional[pd.Timestamp], Any]] = {}
    if series.empty:
        return lookup
    ordered = series if series.index.is_monotonic_increasing else series.sort_index()
    idx = pd.DatetimeIndex(ordered.index)
    if idx.tz is None:
        for day, val in zip(idx.normalize(), ordered.to_numpy()):
            if not pd.isna(day):
                lookup[day] = (None, val)
    else:
        utc_idx = idx.tz_convert("UTC").as_unit("ns")
        for ts_utc, val in zip(utc_idx, ordered.to_numpy()):
            if pd.isna(ts_utc):
                continue
            day = provider.session_date_for_bar(ts_utc, daily_naive=False, cal=cal)
            prev = lookup.get(day)
            if prev is None or prev[0] is None or ts_utc >= prev[0]:
                lookup[day] = (ts_utc, val)
    return lookup


def _lookup_strict_prior(
    lookup: Dict[pd.Timestamp, Tuple[Optional[pd.Timestamp], Any]],
    key: Optional[pd.Timestamp],
    reb_cmp: pd.Timestamp,
) -> Any:
    """Return the signal value at ``key`` if present, causal (``< reb_cmp``), and non-NA."""
    if key is None:
        return None
    entry = lookup.get(key)
    if entry is None:
        return None
    ts_utc, raw_val = entry
    if (ts_utc is not None and ts_utc >= reb_cmp) or pd.isna(raw_val):
        return None
    return raw_val


def compute_exposure_by_date(
    returns: pd.Series,
    rebalance_dates: List[Any],
    price_df: pd.DataFrame,
    pool_stocks: List[str],
    risk_overlay: Dict[str, Any],
    *,
    returns_df: Optional[pd.DataFrame] = None,
    slot_provider: Optional[SlotDataProvider] = None,
    price_db_conn: Optional[Any] = None,
    price_db_path: Optional[str] = None,
    market_cal: Optional[Any] = None,
    trading_calendar_fn: Optional[Callable[[], Any]] = None,
    load_external_signal_fn: Optional[Callable[[Dict[str, Any]], pd.DataFrame]] = None,
    regime_spread_fn: Optional[Callable[[Dict[str, Any]], Optional[pd.Series]]] = None,
    crisis_votes_fn: Optional[Callable[..., List[pd.Series]]] = None,
) -> Dict[Any, float]:
    """Compute a per-rebalance-date exposure multiplier from endogenous signals.

    Uses only information available up to the prior day (no look-ahead):
    - vol_targeting: target_vol / realized_vol over a trailing window
    - drawdown_control: hysteretic de-risk / exit / re-entry on the equity curve
    - breadth_filter: fraction of pool names with a large prior-day loss
    - regime_filter: micro-cap vs large-cap index spread z-score de-risk
    """
    provider = slot_provider or SlotDataProvider(frequency="1d")
    attr_rets, concrete_df = extract_risk_attrs(price_df, returns_df)
    risk = risk_overlay
    ret_idx = pd.DatetimeIndex(returns.index)
    is_daily_naive = provider.is_daily_naive_index(ret_idx)
    ref_df = attr_rets if (price_df.empty and attr_rets is not None) else price_df
    if not is_daily_naive and ret_idx.empty and not ref_df.empty:
        is_daily_naive = provider.is_daily_naive_index(
            pd.DatetimeIndex(ref_df.index)
        )
    cal = market_cal
    if cal is None and trading_calendar_fn is not None:
        try:
            cal = trading_calendar_fn()
        except Exception:
            cal = None
    if cal is None and provider.slot is not None:
        cal = getattr(provider.slot, "calendar", None)

    norm_ret_idx = pd.DatetimeIndex(
        [provider.norm_bar_ts(ts, daily_naive=is_daily_naive) for ts in ret_idx]
    )
    returns = returns.set_axis(norm_ret_idx).fillna(0.0)
    equity = (1.0 + returns).cumprod()
    # Anchor running peak at initial equity 1.0 so day-0 drawdowns are detected.
    running_max = equity.cummax().clip(lower=1.0)
    drawdown = equity / running_max - 1.0

    cal_sessions: Optional[pd.DatetimeIndex] = None
    if cal is not None and hasattr(cal, "sessions"):
        raw_sessions = cal.sessions()
        if len(raw_sessions) > 0:
            cal_sessions = pd.DatetimeIndex(pd.to_datetime(raw_sessions)).normalize().unique().sort_values()
    ref_idx = (
        equity.index
        if not equity.empty
        else pd.DatetimeIndex(
            [provider.norm_bar_ts(ts, daily_naive=is_daily_naive) for ts in ref_df.index]
        )
    )
    if ref_idx.empty:
        ref_sessions = pd.DatetimeIndex([])
    else:
        ref_sessions = (
            ref_idx.normalize().unique().sort_values()
            if is_daily_naive
            else pd.DatetimeIndex(
                [provider.session_date_for_bar(ts, daily_naive=False, cal=cal) for ts in ref_idx]
            ).unique().sort_values()
        )
    breadth_grid = cal_sessions if cal_sessions is not None else ref_sessions
    aligned_price_df = _align_prices_to_sessions(price_df, breadth_grid, cal=cal) if attr_rets is None else price_df

    vt = risk["vol_targeting"]
    dd = risk["drawdown_control"]
    bf = risk["breadth_filter"]
    rf = risk["regime_filter"]
    external_regime = risk["external_regime"]
    cg = risk["crisis_guard"]

    external_signal: Optional[pd.DataFrame] = None
    position_plugin = None
    if external_regime["enabled"]:
        ext_loader = load_external_signal_fn or load_external_regime_signal
        external_signal = ext_loader(external_regime)
        position_plugin = get_position_plugin(external_regime["position_plugin_id"])

    # Prior-day breadth of large losses across the pool.
    breadth_series: Optional[pd.Series] = None
    if bf["enabled"]:
        daily_rets = risk_breadth_returns(
            aligned_price_df, pool_stocks, attr_rets=attr_rets, concrete_df=concrete_df
        )
        if daily_rets is not None:
            breadth_series = _loss_breadth_series(daily_rets, bf["loss_threshold"])
            breadth_idx = pd.DatetimeIndex(
                [
                    provider.norm_bar_ts(ts, daily_naive=is_daily_naive)
                    for ts in breadth_series.index
                ]
            )
            breadth_series = breadth_series.set_axis(breadth_idx)

    # Micro-cap vs large-cap regime spread z-score (data-driven replacement
    # for calendar-based skip-month heuristics).
    regime_z: Optional[pd.Series] = None
    if rf["enabled"]:
        regime_z = (
            regime_spread_fn(rf)
            if regime_spread_fn is not None
            else provider.regime_spread_zscore(rf, price_db_conn, price_db_path)
        )

    # Composite crisis-warning vote series (limit-downs + turnover collapse
    # + loss breadth + micro/large spread). Each is a daily boolean Series.
    crisis_votes: List[pd.Series] = []
    if cg["enabled"]:
        if crisis_votes_fn is not None:
            crisis_votes = (
                crisis_votes_fn(cg, pool_stocks, aligned_price_df, returns_df=attr_rets)
                if attr_rets is not None
                else crisis_votes_fn(cg, pool_stocks, aligned_price_df)
            )
        else:
            crisis_votes = crisis_guard_vote_series(
                cg,
                pool_stocks,
                aligned_price_df,
                returns_df=attr_rets,
                slot_provider=provider,
                price_db_conn=price_db_conn,
                price_db_path=price_db_path,
                regime_spread_fn=regime_spread_fn,
                session_grid=breadth_grid,
            )

    rebalance_norm = sorted(
        {provider.norm_bar_ts(d, daily_naive=is_daily_naive) for d in rebalance_dates}
    )
    breadth_lookup = (
        _build_session_lookup(breadth_series, provider=provider, cal=cal)
        if breadth_series is not None else None
    )
    regime_z_lookup = (
        _build_session_lookup(regime_z, provider=provider, cal=cal)
        if regime_z is not None else None
    )
    crisis_vote_lookups = [
        _build_session_lookup(sig, provider=provider, cal=cal)
        for sig in crisis_votes
    ]

    exposure_by_date: Dict[Any, float] = {}
    _, _, bars_per_year = provider.annualization_spec(price_db_conn, price_db_path)
    derisk_state = False  # drawdown_control latch
    crisis_cooldown = 0  # crisis_guard cooldown counter (rebalance steps)
    for reb_date in rebalance_norm:
        reb_session_day = provider.session_date_for_bar(reb_date, daily_naive=is_daily_naive, cal=cal)
        reb_cmp = reb_date if reb_date.tzinfo is not None else provider.norm_bar_ts(reb_date, daily_naive=False)
        session_grid = (
            cal_sessions
            if cal_sessions is not None and cal_sessions[0] <= reb_session_day <= cal_sessions[-1]
            else ref_sessions
        )
        prev_session = _previous_in_sorted_index(session_grid, reb_session_day)
        # Use data strictly before this rebalance bar.
        prior = equity.index[equity.index < reb_date]
        exposure = 1.0
        if vt["enabled"] and len(prior) > vt["lookback_days"]:
            recent = returns.loc[prior].tail(vt["lookback_days"])
            realized = float(recent.std()) * np.sqrt(bars_per_year)
            if realized > 1e-9:
                exposure *= float(
                    np.clip(
                        vt["target_annual_vol"] / realized,
                        vt["min_exposure"],
                        vt["max_exposure"],
                    )
                )
        if dd["enabled"] and len(prior) > 0:
            cur_dd = float(drawdown.loc[prior].iloc[-1])
            if derisk_state:
                if cur_dd >= dd["reentry_dd"]:
                    derisk_state = False
            else:
                if cur_dd <= dd["exit_dd"] or cur_dd <= dd["derisk_dd"]:
                    derisk_state = True
            if derisk_state:
                exposure *= 0.0 if cur_dd <= dd["exit_dd"] else dd["derisk_exposure"]
        if bf["enabled"] and breadth_lookup is not None:
            raw_b = _lookup_strict_prior(breadth_lookup, prev_session, reb_cmp)
            if raw_b is not None and np.isfinite(float(raw_b)) and float(raw_b) >= bf["breadth_threshold"]:
                exposure *= bf["derisk_exposure"]
        if rf["enabled"] and regime_z_lookup is not None:
            raw_z = _lookup_strict_prior(regime_z_lookup, prev_session, reb_cmp)
            if raw_z is not None and np.isfinite(float(raw_z)):
                cur_z = float(raw_z)
                if cur_z <= rf["exit_z"]:
                    exposure = 0.0
                elif cur_z <= rf["derisk_z"]:
                    exposure *= rf["derisk_exposure"]
        if external_signal is not None and position_plugin is not None:
            eligible = external_signal.loc[
                (external_signal["effective_date"] <= reb_session_day)
                & (external_signal["observed_through"] < reb_session_day)
            ]
            regime_exposure = external_regime["missing_exposure"]
            if not eligible.empty:
                latest = eligible.iloc[-1]
                # Do not fall back to an older vintage if the latest expired.
                if "valid_until" not in eligible or latest["valid_until"] >= reb_session_day:
                    regime_exposure = position_plugin(float(latest["score"]), external_regime)
            exposure *= regime_exposure
        if cg["enabled"] and crisis_vote_lookups:
            votes = sum(
                1
                for sig_lookup in crisis_vote_lookups
                if bool(_lookup_strict_prior(sig_lookup, prev_session, reb_cmp))
            )
            if votes >= cg["hard_exit_triggers"]:
                crisis_cooldown = cg["cooldown_days"]
                exposure = 0.0
            elif votes >= cg["min_triggers"]:
                crisis_cooldown = cg["cooldown_days"]
                exposure *= cg["derisk_exposure"]
            elif crisis_cooldown > 0:
                crisis_cooldown -= 1
                exposure *= cg["derisk_exposure"]
        exposure_by_date[reb_date] = max(0.0, exposure)
    return exposure_by_date
