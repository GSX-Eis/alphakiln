# -*- coding: utf-8 -*-
"""
Shared preprocessing utilities for synthesis methods.

Uses Qlib-style processors internally for consistent preprocessing logic.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Dict, Optional, Tuple, TypedDict
import logging

import numpy as np
import pandas as pd

from utils.market_db.guards import require_single_market_db
from utils.market_db.identity import slot_market_db_identity

from utils.market_factor import MarketFactorValueStore
from utils.slots import MarketSlot


class MarketInputOptions(TypedDict, total=False):
    slot: MarketSlot
    slot_id: str
    frequency: str
    factor_values_store: MarketFactorValueStore | str | Path
    factor_identities: Mapping[str, str]


def bind_synthesis_panel(synthesizer, panel, config, market_inputs, labels=None, *, method=None):
    """Consume a loaded panel or load the configured instruments and interval from Scheme B."""
    from ..core.factor_data_loader import load_factor_data, synthesis_neutralization_config
    from ..factor_reader import resolve_market_input

    raw_synth_cfg = getattr(synthesizer, "config", None)
    synth_cfg = raw_synth_cfg if isinstance(raw_synth_cfg, Mapping) else {}
    config = {} if config is None else config
    if not isinstance(config, Mapping):
        raise TypeError("synthesis config must be a mapping or None")
    source_keys = MarketInputOptions.__annotations__
    options = {key: synth_cfg[key] for key in source_keys if key in synth_cfg}
    options.update({key: config[key] for key in source_keys if key in config})
    if market_inputs:
        options.update(market_inputs)
    metadata = panel.attrs.get("market_factor_inputs", {}) if panel is not None else {}
    sources = metadata.get("factors", [])
    if sources:
        options.setdefault("slot_id", sources[0]["slot_id"])
        options.setdefault("frequency", sources[0]["frequency"])
    slot_id, frequency = resolve_market_input(
        options.get("slot"), options.get("slot_id"), options.get("frequency", "1d"),
    )
    if panel is None:
        required = ("factor_names", "start_date", "end_date")
        missing = [key for key in required if not config.get(key)]
        if missing:
            raise ValueError(f"Supply a synthesis panel or configure {', '.join(missing)}")
        panel = load_factor_data(
            None, "factor_values", config["factor_names"], config["start_date"], config["end_date"],
            stock_filter=set(config.get("instruments") or []),
            config=synth_cfg, neutralization_config=synthesis_neutralization_config(config, method=method), **options,
        )
        metadata = panel.attrs.get("market_factor_inputs", {})
    elif any((item["slot_id"], item["frequency"]) != (slot_id, frequency) for item in sources):
        raise ValueError("Scheme B panel sources do not match the requested slot and frequency")
    require_single_market_db(panel, labels, slot_market_db_identity(options.get("slot")))
    if metadata:
        pins = options.get("factor_identities") or {}
        for name, identity in metadata["identities"].items():
            if name in pins and pins[name] != identity:
                raise ValueError(f"Scheme B panel identity does not match factor_identities[{name!r}]")

    label_exits = labels.attrs.get("label_exit_dates") if labels is not None else None
    if label_exits is not None:
        def _norm_exit_time(value):
            ts = pd.Timestamp(value)
            if pd.isna(ts):
                raise ValueError("label_exit_dates contains NaT")
            return ts.normalize() if ts.tz is None else ts.tz_convert("UTC")

        def _normalize_exit_map(raw_map):
            if not isinstance(raw_map, (Mapping, pd.Series)):
                raise ValueError("_label_exit_dates must be a mapping or Series matching producer label_exit_dates")
            normalized = {}
            for k, v in raw_map.items():
                day = _norm_exit_time(k)
                exit_day = _norm_exit_time(v)
                if day in normalized:
                    raise ValueError("Duplicate normalized entry date in label_exit_dates")
                normalized[day] = exit_day
            return normalized

        producer_map = _normalize_exit_map(label_exits)
        configured = config.get("_label_exit_dates")
        if configured is not None:
            configured_map = _normalize_exit_map(configured)
            valid_labels = labels.dropna()
            if valid_labels.empty or panel.empty:
                active_dates = set()
            elif (
                isinstance(valid_labels.index, pd.MultiIndex)
                and isinstance(panel.index, pd.MultiIndex)
                and valid_labels.index.nlevels == panel.index.nlevels
            ):
                effective_index = valid_labels.index.intersection(panel.index)
                active_dates = {_norm_exit_time(day) for day in effective_index.get_level_values(0).unique()}
            else:
                panel_dates = {_norm_exit_time(day) for day in panel.index.get_level_values(0).unique()}
                label_dates = {_norm_exit_time(day) for day in valid_labels.index.get_level_values(0).unique()}
                active_dates = panel_dates & label_dates
            if any(
                day not in producer_map or day not in configured_map or configured_map[day] != producer_map[day]
                for day in active_dates
            ):
                raise ValueError("Configured _label_exit_dates conflicts with label producer label_exit_dates")
        config = dict(config, _label_exit_dates=label_exits)
    if frequency != "1d" and not panel.empty and not freq_uses_utc(panel):
        raise ValueError("Non-daily synthesis requires UTC timestamps")
    if panel is not None:
        alignment = panel.attrs.get("panel_date_alignment")
        if alignment not in (None, "trade_date_aligned", "raw_signal"):
            raise ValueError(f"Unsupported panel_date_alignment: {alignment!r}")
        _attach_ts_calendar_context(panel, *_resolve_ts_calendar_spec(synthesizer, panel, config, market_inputs, frequency=frequency))
    if (slot_id != "jq_ashare_local" and labels is not None and not panel.empty
            and panel.index.get_level_values("stock_code").nunique() == 1
            and "target_cs_demean" not in config):
        config = dict(config, target_cs_demean=False)
    return panel, config


def _session_day_for_ts(cal, value, *, view: str = "ETH", frequency: Optional[str] = None) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.normalize()
    if hasattr(cal, "session_at"):
        try:
            if (sess := cal.session_at(ts.to_pydatetime(), view=view, frequency=frequency)) is not None:
                return pd.Timestamp(sess.session_date)
        except Exception:
            pass
    return ts.tz_convert(getattr(cal, "timezone", None) or "UTC").tz_localize(None).normalize()


def extract_timestamp_session_map(calendar, timestamps, *, view: str = "ETH", frequency: str = "1d") -> Optional[Dict[str, str]]:
    """Map UTC intraday timestamps to declarative calendar session-date strings (JSON/Parquet safe)."""
    ts_idx = pd.DatetimeIndex(timestamps).dropna().unique() if (calendar is not None and timestamps is not None) else pd.DatetimeIndex([])
    if ts_idx.empty or ts_idx.tz is None:
        return None
    if view == "ETH" and hasattr(calendar, "session_dates_at"):
        return {ts.isoformat(): (str(lbl) if lbl is not None else ts.tz_convert("UTC").strftime("%Y-%m-%d")) for ts, lbl in zip(ts_idx, calendar.session_dates_at(ts_idx))}
    if not hasattr(calendar, "session_at"):
        return None
    return {ts.isoformat(): str(sess.session_date) for ts in ts_idx if (sess := calendar.session_at(ts.to_pydatetime(), view=view, frequency=frequency) or calendar.session_at(ts.to_pydatetime(), view=view)) is not None} or None


def _resolve_ts_calendar_spec(synthesizer, panel: Optional[pd.DataFrame], config=None, market_inputs=None, *, frequency=None):
    mi, cfg = market_inputs if isinstance(market_inputs, Mapping) else {}, config if isinstance(config, Mapping) else {}
    slot_obj = mi.get("slot") or cfg.get("_slot") or (synthesizer._get_slot() if callable(getattr(synthesizer, "_use_slot_feeds", None)) and synthesizer._use_slot_feeds() and callable(getattr(synthesizer, "_get_slot", None)) else None)
    view = getattr(getattr(slot_obj, "bar_feed", None), "view", None) or "ETH"
    freq = frequency or mi.get("frequency") or cfg.get("_frequency") or getattr(synthesizer, "frequency", None) or ("1h" if (panel is not None and not panel.empty and freq_uses_utc(panel)) else "1d")
    cal = getattr(slot_obj, "calendar", None) if slot_obj is not None else getattr(synthesizer, "trading_calendar", None)
    if cal is None and callable(getattr(synthesizer, "_get_price_conn", None)) and (conn := synthesizer._get_price_conn()) is not None:
        from utils.trading_calendar import load_trading_calendar
        cal = load_trading_calendar(conn)
    return cal, str(freq), str(view)


def _session_bounds_covered(
    td_raw, min_ts, max_ts, *, cal=None, sm=None, frequency: str = "1d", view: str = "ETH"
) -> bool:
    if td_raw is None:
        return False
    from utils.strategy_kernel import _to_session_dates

    td_sess = _to_session_dates(td_raw, session_map=sm).dropna()
    if td_sess.empty:
        return False
    if cal is not None:
        req_min = _session_day_for_ts(cal, min_ts, view=view, frequency=frequency)
        req_max = _session_day_for_ts(cal, max_ts, view=view, frequency=frequency)
    else:
        bounds = _to_session_dates(pd.Index([min_ts, max_ts]), session_map=sm)
        req_min, req_max = bounds[0], bounds[1]
    return bool(td_sess.min() <= req_min and td_sess.max() >= req_max)


def _session_map_covers(sm, timestamps) -> bool:
    if sm is None:
        return False
    from utils.strategy_kernel import _lookup_session_map

    return all(_lookup_session_map(sm, t) is not None for t in timestamps)


def _attach_ts_calendar_context(panel: Optional[pd.DataFrame], cal, frequency: str = "1d", view: str = "ETH"):
    dates = pd.Index(panel.index.get_level_values("date")).dropna() if (panel is not None and not panel.empty and cal is not None and isinstance(panel.index, pd.MultiIndex)) else pd.Index([])
    if not dates.empty:
        sm = panel.attrs.get("_ts_session_map")
        if freq_uses_utc(panel):
            uniq = dates.unique()
            if not _session_map_covers(sm, uniq):
                from utils.strategy_kernel import _lookup_session_map
                missing = uniq if sm is None else pd.Index([t for t in uniq if _lookup_session_map(sm, t) is None])
                if (extra_sm := extract_timestamp_session_map(cal, missing, view=view, frequency=frequency)) is not None:
                    sm = {**(sm or {}), **extra_sm}
                    panel.attrs["_ts_session_map"] = sm
        if not _session_bounds_covered(panel.attrs.get("_ts_trading_dates"), dates.min(), dates.max(), cal=cal, sm=sm, frequency=frequency, view=view):
            if (td := extract_slot_trading_dates(cal, dates.min(), dates.max(), frequency=frequency, view=view)) is not None:
                panel.attrs["_ts_trading_dates"] = tuple(pd.Timestamp(t).isoformat() for t in td)


def selected_market_inputs(panel: pd.DataFrame, features) -> list[dict]:
    return [
        item for item in panel.attrs.get("market_factor_inputs", {}).get("factors", [])
        if item["factor_id"] in features
    ]


def freq_uses_utc(panel: pd.DataFrame) -> bool:
    return (isinstance(panel.index, pd.MultiIndex)
            and isinstance(panel.index.get_level_values("date"), pd.DatetimeIndex)
            and panel.index.get_level_values("date").tz is not None)


def format_panel_time(timestamp: pd.Timestamp) -> str:
    return timestamp.isoformat() if timestamp.tz is not None else timestamp.strftime("%Y-%m-%d")


def training_bounds(panel: pd.DataFrame, start, end) -> tuple[pd.Timestamp, pd.Timestamp]:
    first, last = pd.Timestamp(start), pd.Timestamp(end)
    if not freq_uses_utc(panel):
        return first, last
    first = first.tz_localize("UTC") if first.tz is None else first.tz_convert("UTC")
    if last.tz is None:
        last = last.tz_localize("UTC")
        if last == last.normalize():
            last += pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    else:
        last = last.tz_convert("UTC")
    return first, last


def prediction_bounds(panel: pd.DataFrame, train_end, window_days: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    _, last = training_bounds(panel, train_end, train_end)
    first = last + (pd.Timedelta(nanoseconds=1) if freq_uses_utc(panel) else pd.Timedelta(days=1))
    return first, first + pd.Timedelta(days=window_days)


def resolve_ts_preprocess_config(
    preprocess_cfg: Optional[Mapping[str, object]],
    *,
    outer_cfg: Optional[Mapping[str, object]] = None,
    feature_names: Optional[list] = None,
    standardize: bool = True,
) -> Tuple[Dict[str, object], bool, Optional[int], Optional[int], object]:
    """Resolve and fail-closed validate time-series preprocessing parameters."""
    from utils.strategy_kernel import (
        DEFAULT_TS_MAX_STALENESS, TIME_SERIES_METHODS, _validate_time_series_params,
        resolve_preprocess_method, resolve_time_series_params, resolve_ts_max_staleness,
    )
    cfg: Dict[str, object] = dict(preprocess_cfg or {})
    staleness_keys = ("_ts_max_staleness", "ts_max_staleness", "max_staleness")
    if isinstance(outer_cfg, Mapping) and any(outer_cfg.get(k) is not None for k in staleness_keys):
        outer_val = resolve_ts_max_staleness(outer_cfg)
        if any(cfg.get(k) is not None for k in staleness_keys):
            if resolve_ts_max_staleness(cfg) != outer_val:
                raise ValueError("Conflicting time-series max_staleness between synthesis and preprocess config")
        else:
            cfg["_ts_max_staleness"] = outer_val
    default_mode = resolve_preprocess_method(cfg, "ALL", default="none")
    modes = (
        [default_mode, *(resolve_preprocess_method(cfg, n, default=default_mode) for n in feature_names)]
        if feature_names is not None
        else [v for k, v in cfg.items() if k not in ("_binning_n_bins", "_winsorize_percentile", "_ts_window", "_ts_min_periods", *staleness_keys) and isinstance(v, str)]
    )
    first_ts = next((m for m in modes if m in TIME_SERIES_METHODS), None) if standardize else None
    if first_ts is None:
        return cfg, False, None, None, DEFAULT_TS_MAX_STALENESS
    ts_window, ts_min_periods = resolve_time_series_params(cfg)
    ts_max_staleness = resolve_ts_max_staleness(cfg)
    _validate_time_series_params(first_ts, ts_window, ts_min_periods, max_staleness=ts_max_staleness)
    cfg.update({"_ts_window": ts_window, "_ts_min_periods": ts_min_periods, "_ts_max_staleness": ts_max_staleness})
    cfg.pop("max_staleness", None)
    cfg.pop("ts_max_staleness", None)
    return cfg, True, ts_window, ts_min_periods, ts_max_staleness


def extract_slot_trading_dates(slot: object, min_ts: object, max_ts: object, *, frequency: str = "1d", view: str = "ETH") -> Optional[pd.DatetimeIndex]:
    """Extract calendar trading session dates within [min_ts, max_ts] when available."""
    cal = getattr(slot, "calendar", slot)
    if cal is None or not hasattr(cal, "start"):
        return None
    eff_view = getattr(getattr(slot, "bar_feed", None), "view", None) or view
    try:
        s_day = max(pd.Timestamp(cal.start), _session_day_for_ts(cal, min_ts, view=eff_view, frequency=frequency))
        e_day = min(pd.Timestamp(cal.end), _session_day_for_ts(cal, max_ts, view=eff_view, frequency=frequency))
        return cal.sessions(s_day, e_day) if s_day <= e_day else None
    except Exception:
        return None


def _clip_ts_axis_attrs(td, sm, *, max_ts):
    """Clip exported TS calendar/session metadata at max_ts while keeping legal prior history."""
    from utils.strategy_kernel import _align_timestamp_to_index, _parse_session_scalar, _to_session_dates

    max_dt = pd.Timestamp(max_ts)
    max_cmp = _align_timestamp_to_index(max_dt, pd.DatetimeIndex([max_dt]))
    cutoff_sess = _to_session_dates(pd.Index([max_dt]), session_map=sm)[0]
    clipped_sm = None
    if sm is not None:
        clipped_sm = {
            k: v
            for k, v in sm.items()
            if _align_timestamp_to_index(pd.Timestamp(k), pd.DatetimeIndex([max_dt])) <= max_cmp
            and (v is None or pd.isna(cutoff_sess) or _parse_session_scalar(v) <= cutoff_sess)
        }
    clipped_td = None
    if td is not None:
        td_idx = pd.Index(td)
        td_sess = _to_session_dates(td_idx, session_map=sm)
        clipped_td = tuple(
            pd.Timestamp(t).isoformat() for t, s in zip(td_idx, td_sess) if pd.notna(s) and s <= cutoff_sess
        )
    return clipped_td, clipped_sm


def preprocess_synthesis_features(synthesizer, frame: pd.DataFrame, config, *, history: pd.DataFrame) -> pd.DataFrame:
    from utils.strategy_kernel import _lookup_session_map
    from ..core.factor_ops import apply_feature_preprocessing, residual_preprocess_config
    from ..core.feature_preprocessor import SIGNAL_CROSS_SECTION_ATTR, TIME_SERIES_METHODS

    if isinstance(history, pd.DataFrame):
        config = residual_preprocess_config(config, history)
    if not TIME_SERIES_METHODS.intersection(v for v in config.values() if isinstance(v, str)):
        if isinstance(history, pd.DataFrame) and SIGNAL_CROSS_SECTION_ATTR in history.attrs:
            frame = frame.copy(deep=False)
            frame.attrs[SIGNAL_CROSS_SECTION_ATTR] = history.attrs[SIGNAL_CROSS_SECTION_ATTR]
        return synthesizer._apply_feature_preprocessing(frame, config)
    ref_df = history if history is not None and not history.empty else frame
    hist_sm = history.attrs.get("_ts_session_map") if isinstance(history, pd.DataFrame) else None
    frame_sm = frame.attrs.get("_ts_session_map")
    sm = ({**(hist_sm or {}), **(frame_sm or {})} or None) if (hist_sm is not None or frame_sm is not None) else None
    hist_td = history.attrs.get("_ts_trading_dates") if isinstance(history, pd.DataFrame) else None
    frame_td = frame.attrs.get("_ts_trading_dates")
    td = hist_td if hist_td is not None else frame_td
    max_ts = None
    if not frame.empty:
        all_dates = pd.Index(frame.index.get_level_values("date")).dropna()
        max_ts = all_dates.max()
        raw_hist_dates = (
            pd.Index(history.index.get_level_values("date")).dropna()
            if history is not None and not history.empty
            else pd.Index([])
        )
        hist_dates = raw_hist_dates[raw_hist_dates <= max_ts]
        min_ts = min(all_dates.min(), hist_dates.min()) if not hist_dates.empty else all_dates.min()
        if frame_td is not None and _session_bounds_covered(frame_td, min_ts, max_ts, sm=sm) and not _session_bounds_covered(hist_td, min_ts, max_ts, sm=sm):
            td = frame_td
        is_utc = freq_uses_utc(frame) or (history is not None and freq_uses_utc(history))
        needed_ts = all_dates.unique().union(hist_dates.unique()) if is_utc else pd.Index([])
        need_sm = is_utc and not _session_map_covers(sm, needed_ts)
        need_td = not _session_bounds_covered(td, min_ts, max_ts, sm=sm)
        if need_sm or need_td:
            cal, freq, view = _resolve_ts_calendar_spec(synthesizer, ref_df, config)
            if cal is not None:
                if need_sm:
                    missing_ts = needed_ts if sm is None else pd.Index([t for t in needed_ts if _lookup_session_map(sm, t) is None])
                    if (extra_sm := extract_timestamp_session_map(cal, missing_ts, view=view, frequency=freq)) is not None:
                        sm = {**(sm or {}), **extra_sm}
                if not _session_bounds_covered(td, min_ts, max_ts, cal=cal, sm=sm, frequency=freq, view=view):
                    if (expanded_td := extract_slot_trading_dates(cal, min_ts, max_ts, frequency=freq, view=view)) is not None:
                        td = expanded_td
    if td is not None or sm is not None:
        out = apply_feature_preprocessing(
            frame,
            config,
            synthesizer.logger,
            history=history,
            trading_dates=td,
            session_map=sm,
        )
        out_td, out_sm = _clip_ts_axis_attrs(td, sm, max_ts=max_ts) if max_ts is not None else (td, sm)
        if out_td is not None:
            out.attrs["_ts_trading_dates"] = tuple(pd.Timestamp(t).isoformat() for t in out_td)
        if out_sm is not None:
            out.attrs["_ts_session_map"] = dict(out_sm)
        return out
    return apply_feature_preprocessing(frame, config, synthesizer.logger, history=history, trading_dates=td)


def residualize_target_by_factor(
    target: pd.Series,
    baseline: pd.Series,
    *,
    min_samples: int = 10,
) -> pd.Series:
    """Remove the same-date linear baseline exposure from a return target."""
    from ..core.feature_preprocessor import restore_pandas_attrs, strip_pandas_attrs

    orig_attrs = getattr(target, "attrs", None)
    plain_target = strip_pandas_attrs(target)
    plain_baseline = strip_pandas_attrs(baseline)
    aligned = pd.concat(
        [
            pd.to_numeric(plain_target, errors="coerce").rename("target"),
            pd.to_numeric(plain_baseline, errors="coerce").rename("baseline"),
        ],
        axis=1,
    )
    if aligned.empty:
        return restore_pandas_attrs(
            pd.Series(index=plain_target.index, dtype=float, name=plain_target.name),
            orig_attrs,
        )

    level: str | int = "date" if "date" in aligned.index.names else 0
    valid = aligned["target"].notna() & aligned["baseline"].notna()
    valid_df = aligned.loc[valid]
    if valid_df.empty:
        return restore_pandas_attrs(
            pd.Series(np.nan, index=plain_target.index, dtype=float, name=plain_target.name),
            orig_attrs,
        )

    g = valid_df.groupby(level=level, sort=False)
    cnt = g["target"].transform("count")
    cy = valid_df["target"] - g["target"].transform("mean")
    cx = valid_df["baseline"] - g["baseline"].transform("mean")
    work = pd.DataFrame({"cx2": cx * cx, "cxy": cx * cy}, index=valid_df.index)
    wg = work.groupby(level=level, sort=False)
    denom = wg["cx2"].transform("sum")
    cov_xy = wg["cxy"].transform("sum")
    active = (cnt >= min_samples) & (denom > 1e-12)
    res_valid = cy.where(~active, cy - (cov_xy / denom.where(active)) * cx)

    residual = pd.Series(np.nan, index=aligned.index, dtype=float, name=plain_target.name)
    residual.loc[valid] = res_valid.to_numpy(dtype=float)
    if not residual.index.equals(plain_target.index):
        residual = residual.reindex(plain_target.index)
    return restore_pandas_attrs(residual, orig_attrs)


def apply_target_cs_preprocessing(
    y: pd.Series,
    cs_demean: bool = True,
    cs_rank: bool = False,
    cs_standardize: bool = False,
    eps: float = 1e-8,
    logger: Optional[logging.Logger] = None,
) -> pd.Series:
    """
    Apply cross-sectional preprocessing to target variable.
    
    Uses Qlib TargetCSProcessor logic internally.
    
    Args:
        y: Target Series with MultiIndex (date, stock_code)
        cs_demean: Whether to demean cross-sectionally
        cs_rank: Whether to rank cross-sectionally before optional demeaning
        cs_standardize: Whether to standardize cross-sectionally
        eps: Small value to avoid division by zero
        logger: Optional logger
        
    Returns:
        Preprocessed target Series
    """
    from ..core.feature_preprocessor import restore_pandas_attrs, strip_pandas_attrs

    orig_attrs = getattr(y, "attrs", None)
    plain_y = strip_pandas_attrs(y)
    try:
        from factor_synthesis.qlib_adapter.processors import TargetCSProcessor
        
        if not (cs_demean or cs_rank or cs_standardize):
            return y
        
        # Convert to DataFrame for processor
        y_df = pd.DataFrame({'LABEL0': plain_y})
        
        # Rename index for Qlib compatibility
        original_names = y_df.index.names
        if 'date' in original_names:
            y_df.index = y_df.index.rename(['datetime' if n == 'date' else n for n in original_names])
        
        # Apply processor
        processor = TargetCSProcessor(
            cs_demean=cs_demean,
            cs_rank=cs_rank,
            cs_standardize=cs_standardize,
            eps=eps,
            fields_group="label"
        )
        
        y_processed = processor(y_df)['LABEL0'].rename(y.name)
        
        # Restore index names
        y_processed.index = y_processed.index.rename(original_names)
        
        if logger:
            logger.info(
                "[目标处理] 使用Qlib Processor: 去均值=%s, 标准化=%s, Rank化=%s",
                cs_demean, cs_standardize, cs_rank
            )
        
        return restore_pandas_attrs(y_processed, orig_attrs)
        
    except ImportError:
        # Fallback to manual implementation
        if logger:
            logger.warning("[目标处理] Qlib processor不可用，使用回退实现")
        return restore_pandas_attrs(
            _apply_target_cs_preprocessing_fallback(
                plain_y, cs_demean, cs_rank, cs_standardize, eps, logger
            ),
            orig_attrs,
        )


def _apply_target_cs_preprocessing_fallback(
    y: pd.Series,
    cs_demean: bool,
    cs_rank: bool,
    cs_standardize: bool,
    eps: float,
    logger: Optional[logging.Logger],
) -> pd.Series:
    """Fallback implementation without Qlib dependency."""
    level = "date" if "date" in y.index.names else "datetime"
    return _transform_target_cs(y, level, cs_rank, cs_demean, cs_standardize, eps)


def _transform_target_cs(values, level, rank, demean, standardize, eps):
    """Apply independent cross-sectional switches in training order."""
    result = values
    if rank:
        result = result.groupby(level=level, sort=False).rank(pct=True)
    if demean:
        result = result - result.groupby(level=level, sort=False).transform("mean")
    if standardize:
        std = result.groupby(level=level, sort=False).transform("std")
        result = result / std.replace(0, np.nan).fillna(eps)
    return result


def compute_sample_weights(
    df: pd.DataFrame,
    weight_decay: float = 1.0,
    half_life: float = 0.0,
    logger: Optional[logging.Logger] = None,
) -> Optional[np.ndarray]:
    """
    Compute time-decay sample weights.
    
    Uses Qlib SampleWeightProcessor logic internally.
    
    Args:
        df: DataFrame with MultiIndex (date, stock_code)
        weight_decay: Exponential decay factor (1.0 = no decay)
        half_life: Half-life for decay (0.0 = use weight_decay instead)
        logger: Optional logger
        
    Returns:
        Sample weights array, or None if no decay
    """
    if not np.isfinite(half_life):
        raise ValueError("half_life must be finite")
    if half_life <= 0:
        if weight_decay >= 1.0:
            return None
        if not np.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError("Active weight_decay must be nonnegative and finite")
    
    from ..core.feature_preprocessor import strip_pandas_attrs

    plain_df = strip_pandas_attrs(df)
    try:
        from factor_synthesis.qlib_adapter.processors import SampleWeightProcessor
        
        # Rename index for Qlib compatibility
        df_qlib = plain_df.copy()
        original_names = df_qlib.index.names
        if 'date' in original_names:
            df_qlib.index = df_qlib.index.rename(['datetime' if n == 'date' else n for n in original_names])
        
        processor = SampleWeightProcessor(
            weight_decay=weight_decay,
            half_life=half_life
        )
        processor(df_qlib)
        weights = processor.get_sample_weights()
        
        if logger:
            logger.info(
                "[样本权重] 使用Qlib Processor: decay=%.4f, half_life=%.1f",
                weight_decay, half_life
            )
        
        return weights
        
    except ImportError:
        # Fallback to manual implementation
        if logger:
            logger.warning("[样本权重] Qlib processor不可用，使用回退实现")
        return _compute_sample_weights_fallback(plain_df, weight_decay, half_life, logger)


def _compute_sample_weights_fallback(
    df: pd.DataFrame,
    weight_decay: float,
    half_life: float,
    logger: Optional[logging.Logger],
) -> np.ndarray:
    """Fallback implementation without Qlib dependency."""
    dates = df.index.get_level_values("date")
    dates = pd.to_datetime(dates)
    max_date = dates.max()
    days_diff = (max_date - dates).days.values.astype(float)
    
    if half_life > 0:
        weights = np.exp(-np.log(2) * days_diff / half_life)
    else:
        weights = np.power(weight_decay, days_diff)
    
    # Normalize
    weights = weights / weights.mean()
    
    if logger:
        logger.info("[样本权重] 时间衰减权重计算完成")
    
    return weights






