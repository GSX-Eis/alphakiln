"""
Factor Data Loader Module

Data loading utilities for factor synthesis, including:
- Factor data loading with Parquet cache support
- Price data retrieval for analysis
- Market cap data loading for neutralization
- PIT (Point-In-Time) dynamic adjustment support

Extracted from FactorSynthesizer for modularity and reuse.

Author: QuantationAI
Date: 2026-01-12
Updated: 2026-01-13 - Added PIT adjustment support
"""

import hashlib
import logging
import os
from tempfile import NamedTemporaryFile
import time
from pathlib import Path
from collections.abc import Mapping
from typing import Any, Dict, List, Optional, Set, Union

import numpy as np
import pandas as pd

from utils.data_revision import neutralization_revision as _neutralization_revision
from utils.market_db.identity import slot_market_db_identity
from utils.market_factor import MarketFactorValueStore
from utils.market_factor.schema import FactorReadPlan
from utils.slots import MarketSlot
from utils.strategy_kernel import SIGNAL_MIN_SAMPLES_ATTR
from ..factor_reader import (
    DEFAULT_SLOT_ID,
    PreloadedFactorPanelCache,
    _bounds_kind,
    _is_utc_index_frequency,
    _normalize_bound_ts,
    _store_stamp,
    market_factor_inputs,
    plan_market_factor_values,
    read_market_factor_values,
    resolve_market_input,
)
from .calendar_skip import SkipRules, skip_mask

logger = logging.getLogger(__name__)


def _sql_literal(value: Any) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _sql_in(values: List[str]) -> str:
    return ", ".join(_sql_literal(value) for value in values)


def _empty_factor_rows() -> pd.DataFrame:
    return pd.DataFrame(columns=["date", "stock_code", "factor_name", "factor_value"])


def _sample_days(values):
    days = pd.DatetimeIndex(values)
    if days.tz is not None:
        days = days.tz_convert("Asia/Shanghai").tz_localize(None)
    return days.normalize().as_unit("ns")


def _read_factor_rows(
    conn,
    select_clause: str,
    table_name: str,
    where_clause: str,
    stock_filter: Optional[Set[str]],
    log: logging.Logger,
) -> pd.DataFrame:
    if stock_filter and len(stock_filter) > 0:
        log.info(f"[内存优化] 使用SQL级别股票过滤，池内股票数: {len(stock_filter)}")
        chunk_size = 500
        # Dynamic pools originate as sets.  A canonical order keeps chunk SQL,
        # query plans, and failures reproducible across identical replays.
        stock_list = sorted(stock_filter)
        all_dfs = []

        for i in range(0, len(stock_list), chunk_size):
            chunk = stock_list[i:i + chunk_size]
            log.info(
                "[内存优化] 加载因子股票块 %d-%d/%d",
                i + 1,
                min(i + chunk_size, len(stock_list)),
                len(stock_list),
            )
            sql = f"""
            {select_clause}
            FROM {table_name}
            WHERE {where_clause}
            AND stock_code IN ({_sql_in(chunk)})
            ORDER BY date, stock_code, factor_name
            """
            chunk_df = conn.execute(sql).fetchdf()
            if not chunk_df.empty:
                all_dfs.append(chunk_df)

        if all_dfs:
            return pd.concat(all_dfs, ignore_index=True)
        return _empty_factor_rows()

    sql = f"""
    {select_clause}
    FROM {table_name}
    WHERE {where_clause}
    ORDER BY date, stock_code, factor_name
    """
    return conn.execute(sql).fetchdf()


# =============================================================================
# PIT Adjustment Helpers
# =============================================================================


class PITValidationError(ValueError):
    """Enabled PIT cannot produce a validated adjusted price panel."""


def _pit_dates(index, context):
    if not isinstance(index, pd.DatetimeIndex) or index.hasnans or str(index.tz) not in ("None", "UTC"):
        raise PITValidationError(f"PIT {context}: dates must be finite local dates or UTC timestamps")


def _pit_series_index(series, context):
    index = series.index
    if not isinstance(index, pd.MultiIndex) or index.nlevels != 2:
        raise PITValidationError(f"PIT {context}: expected (asset, date) or (stock_code, date) index")
    asset = 'asset' if 'asset' in index.names else 'stock_code'
    if set(index.names) != {asset, 'date'}:
        raise PITValidationError(f"PIT {context}: index must name the stock and date levels")
    dates, stocks = index.get_level_values('date'), index.get_level_values(asset)
    _pit_dates(dates, context)
    if stocks.isna().any():
        raise PITValidationError(f"PIT {context}: missing stock keys")
    canonical = pd.MultiIndex.from_arrays([stocks, dates], names=['asset', 'date'])
    if canonical.has_duplicates:
        raise PITValidationError(f"PIT {context}: duplicate stock/date keys")
    return canonical


def _pit_wide_axes(frame, context):
    _pit_dates(frame.index, context)
    if frame.index.has_duplicates or frame.columns.has_duplicates:
        raise PITValidationError(f"PIT {context}: duplicate dates or stock columns")
    if isinstance(frame.columns, pd.MultiIndex) or frame.columns.hasnans:
        raise PITValidationError(f"PIT {context}: expected non-null stock columns")


def _pit_bad_values(frame, bad, reason):
    count = np.count_nonzero(bad)
    if not count:
        return
    examples = []
    # Scan bounded slices: do not allocate coordinates for every invalid cell,
    # or flatten-copy a non-contiguous mask. Keep row-major sample order.
    for start in range(0, bad.size, 4096):
        offsets = np.flatnonzero(bad.flat[start:start + 4096])
        for offset in offsets[:5 - len(examples)]:
            position = start + int(offset)
            if isinstance(frame, pd.Series):
                key = str(frame.index[position])
                value = frame.iloc[position]
            else:
                row, column = divmod(position, bad.shape[1])
                key = f"{frame.columns[column]!r} / {frame.index[row]}"
                value = frame.iloc[row, column]
            examples.append(f"{key}: value={value!r}")
        if len(examples) == 5:
            break
    raise PITValidationError(f"PIT {reason}: {count} invalid observations; " + '; '.join(examples))


def _pit_numeric(frame, observed, role, *, positive=False):
    """Validate observed cells only; missing-price cells cannot supply anchors."""
    raw = frame.to_numpy()
    if raw.dtype.kind in 'iuf':
        numeric = raw.astype(float)
        type_ok = np.ones(raw.shape, dtype=bool)
    else:
        from numbers import Real
        type_ok = np.array([isinstance(v, Real) and not isinstance(v, (bool, np.bool_))
                            for v in raw.flat]).reshape(raw.shape)
        numeric = np.full(raw.shape, np.nan)
        valid = type_ok & observed
        if valid.any():
            numeric[valid] = raw[valid].astype(float)
    invalid = ~type_ok | ~np.isfinite(numeric)
    if positive:
        invalid |= numeric <= 0
    _pit_bad_values(frame, observed & invalid, f"invalid {role}")
    numeric = np.where(observed, numeric, np.nan)
    if isinstance(frame, pd.Series):
        return pd.Series(numeric, index=frame.index, name=frame.name)
    return pd.DataFrame(numeric, index=frame.index, columns=frame.columns)


def _validated_pit_factors(prices, aligned_factors):
    observed = prices.notna().to_numpy()
    _pit_numeric(prices, observed, 'price')
    return _pit_numeric(aligned_factors, observed, 'factor (finite positive number required)', positive=True)


def _pit_adjusted_prices(prices, factors, anchors):
    with np.errstate(over='ignore', under='ignore', divide='ignore', invalid='ignore'):
        ratios = factors / anchors if isinstance(prices, pd.Series) else factors.div(anchors, axis=1)
        result = prices * ratios
    observed = prices.notna().to_numpy()
    _pit_numeric(ratios, observed, 'factor ratio', positive=True)
    _pit_numeric(result, observed, 'adjusted price')
    return result


def validate_pit_price_rows(frame, price_column):
    """Validate before intraday aggregation can discard an invalid factor/key."""
    required = {'stock_code', 'date', price_column, 'factor'}
    missing = required - set(frame.columns)
    if missing:
        raise PITValidationError(f"PIT missing columns: {sorted(missing)}")
    if frame.empty:
        return
    try:
        dates = pd.to_datetime(frame.date)
    except (TypeError, ValueError) as exc:
        raise PITValidationError("PIT price rows: invalid dates") from exc
    index = pd.MultiIndex.from_arrays([frame.stock_code, dates],
                                     names=['asset', 'date'])
    prices = pd.Series(frame[price_column].to_numpy(), index=index)
    _pit_series_index(prices, 'price rows')
    factors = pd.Series(frame.factor.to_numpy(), index=index)
    _validated_pit_factors(prices, factors)


def apply_pit_adjustment_factor_end(
    price_series: pd.Series,
    factor_series: pd.Series,
    custom_logger: Optional[logging.Logger] = None,
) -> pd.Series:
    """Adjust by each stock's latest observed-date factor; preserve input order.

    Contract boundary: intended strictly for scale-invariant return-ratio
    computation (``P_{t+k} / P_t - 1`` cancels any per-stock constant end anchor).
    Do NOT feed these window-end-anchored prices into non-I7 factor value
    calculations, which require per-target-date ``BACKWARD_PIT`` slices.

    Requires unique named stock/date keys and finite positive numeric factors
    wherever prices exist. Missing prices stay missing and cannot supply an
    anchor. Invalid inputs raise PITValidationError; no unadjusted fallback.
    """
    if price_series.empty:
        return price_series
    index = _pit_series_index(price_series, 'prices')
    prices = price_series.copy()
    prices.index = index
    if factor_series.empty:
        aligned = pd.Series(np.nan, index=index)
    else:
        factors = factor_series.copy()
        factors.index = _pit_series_index(factors, 'factors')
        aligned = factors.reindex(index)
    factors = _validated_pit_factors(prices, aligned)
    chronological = factors.sort_index(level='date')
    anchors = chronological.groupby(level='asset').transform('last').reindex(index)
    result = _pit_adjusted_prices(prices, factors, anchors)
    result.index = price_series.index
    result.name = price_series.name
    result.attrs = price_series.attrs.copy()
    (custom_logger or logger).info(f"[PIT] 已应用 factor_end 复权，处理 {len(result)} 条价格记录")
    return result


def apply_pit_adjustment_factor_end_df(
    price_df: pd.DataFrame,
    factor_df: pd.DataFrame,
    custom_logger: Optional[logging.Logger] = None,
) -> pd.DataFrame:
    """Adjust a wide panel using each stock's latest observed-price anchor.

    Contract boundary: intended strictly for scale-invariant return-ratio
    computation (``P_{t+k} / P_t - 1``) and return backtests, never for non-I7
    factor calculation (which requires per-target-date ``BACKWARD_PIT``).

    Missing-price cells remain missing. Dates and stock columns must be unique;
    factors at observed prices must be finite positive numbers. Failures raise.
    """
    if price_df.empty:
        return price_df
    _pit_wide_axes(price_df, 'prices')
    if not factor_df.empty:
        _pit_wide_axes(factor_df, 'factors')
    factors = _validated_pit_factors(price_df, factor_df.reindex_like(price_df))
    anchors = factors.sort_index().ffill().iloc[-1]
    result = _pit_adjusted_prices(price_df, factors, anchors)
    result.attrs = price_df.attrs.copy()
    (custom_logger or logger).info(f"[PIT] 已应用 factor_end 复权，处理 {len(result)} 日期 × {len(result.columns)} 股票")
    return result


# =============================================================================
# Factor Data Loading
# =============================================================================

def _write_factor_cache(frame: pd.DataFrame, target: str, *, index: bool | None = None) -> None:
    path = Path(target)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as temporary:
        pending = Path(temporary.name)
    try:
        frame.to_parquet(pending, index=index)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _with_market_factor_inputs(
    frame: pd.DataFrame, identities: dict[str, str], plan: FactorReadPlan | None,
    slot_id: str, frequency: str,
) -> pd.DataFrame:
    if plan is not None:
        frame.attrs["market_factor_inputs"] = market_factor_inputs(
            identities, plan, slot_id, frequency,
        )
    return frame


PANEL_DATE_ALIGNMENT_ATTR = "panel_date_alignment"
PANEL_DATE_ALIGNMENT_TRADE_DATE = "trade_date_aligned"
PANEL_DATE_ALIGNMENT_RAW = "raw_signal"
PIT_NEUTRALIZATION_SAMPLE_ATTR = "pit_neutralization_sample"
PIT_DYNAMIC_POOL_ATTR = "pit_dynamic_pool_sample"


def synthesis_neutralization_config(method_config, *, method=None):
    """Resolve the percentile before loading or warming the regression sample."""
    neutralization = method_config.get("neutralization")
    if not (neutralization or {}).get("enabled"):
        return neutralization
    preprocess = method_config.get("preprocess", method_config.get("preprocessing"))
    percentile = preprocess.get("_winsorize_percentile", 0.025) if isinstance(preprocess, Mapping) else 0.025
    if (method or method_config.get("method")) in ("lasso", "lightgbm"):
        distribution = method_config.get("distribution_prefilter") or {}
        if distribution.get("enabled"):
            percentile = distribution.get("winsorize_percentile", percentile)
    return {"_winsorize_percentile": percentile, **neutralization}


def uses_frozen_factor_bindings(config, bindings):
    return bool(bindings) and not (
        bindings.get("input_backend") == "parquet_snapshot"
        and not bindings.get("inputs")
        and not bindings.get("outputs")
        and config.get("data_bindings") is None
    )


def uses_live_dynamic_pool(config, *, bound, slot_id):
    return (
        not bound and (slot_id == DEFAULT_SLOT_ID or config.get("missing_data_strategy") == "ffill")
        and bool((config.get("stock_pool") or {}).get("use_dynamic_pools", False))
    )


def _ffill_seed_start(calendar, start_date: str, limit: int | None, *, slot, frequency: str) -> str:
    start = pd.Timestamp(start_date).normalize()
    prior = calendar.sessions(end=start)
    prior = prior[prior < start]
    if prior.empty:
        return start_date
    if limit is None:
        return prior[0].strftime("%Y-%m-%d")
    # The first requested value uses the preceding grid row after filling.
    needed = limit + 1
    if frequency == "1d":
        return prior[max(0, len(prior) - needed)].strftime("%Y-%m-%d")

    from .pool_manager import market_bar_grid

    for day in reversed(prior):
        needed -= len(market_bar_grid(slot, frequency, day, day))
        if needed <= 0:
            return day.strftime("%Y-%m-%d")
    return prior[0].strftime("%Y-%m-%d")


def load_factor_data(
    factor_conn,
    factor_table: str,
    factor_names: List[str],
    start_date: str,
    end_date: str,
    stock_filter: Optional[Set[str]] = None,
    config: Optional[Dict[str, Any]] = None,
    price_conn=None,
    price_table: Optional[str] = None,
    neutralization_config: Optional[Dict[str, Any]] = None,
    custom_logger: Optional[logging.Logger] = None,
    *,
    factor_database_path: str | Path | None = None,
    slot: MarketSlot | None = None,
    slot_id: str | None = None,
    frequency: str | None = None,
    factor_values_store: MarketFactorValueStore | str | Path | None = None,
    factor_identities: Mapping[str, str] | None = None,
    panel_cache: Optional[PreloadedFactorPanelCache] = None,
) -> pd.DataFrame:
    """
    加载方案 B 因子面板并按插槽网格进行 T−1 对齐。

    Args:
        factor_conn: 冻结制品所用的只读 DuckDB 连接
        factor_table: 冻结制品的逻辑表名
        factor_names: 因子名称列表
        start_date: 开始日期 (YYYY-MM-DD)
        end_date: 结束日期 (YYYY-MM-DD)
        stock_filter: 可选的股票代码集合，用于SQL级别过滤以减少内存占用
        config: 配置字典，包含 cache_settings、missing_data_strategy 等
        price_conn: 价格数据库连接（用于获取交易日历）
        price_table: 价格表名
        neutralization_config: 插槽中性化配置。冻结绑定沿用已计算的制品。
        custom_logger: 可选的自定义 logger
        factor_database_path: 默认方案 B 目录所对应的 DuckDB 路径

    Returns:
        因子数据DataFrame，MultiIndex (date, stock_code)
    """
    from utils.local_outputs import cache_lease
    with cache_lease((config or {}).get("cache_settings", {}).get("cache_dir", "./cache/factor_data")):
        log = custom_logger or logger
        cfg = config or {}
        from .factor_ops import (
            NEUTRALIZATION_WINSORIZE_PERCENTILE_ATTR, WINSORIZED_BEFORE_NEUTRALIZATION_ATTR,
            neutralization_min_stocks,
        )
        from .feature_preprocessor import SIGNAL_CROSS_SECTION_ATTR

        neu_cfg = neutralization_config or {}
        winsorize_percentile = (
            neu_cfg.get("_winsorize_percentile", 0.025)
            if neu_cfg.get("winsorize_method", "quantile") == "quantile" else None
        )
        from utils.data_store import binding_contract, canonical, output_context
        bindings = binding_contract(cfg.get("data_bindings"))
        bound = uses_frozen_factor_bindings(cfg, bindings)
        if slot is None:
            slot = cfg.get("slot")
        slot_id, frequency = resolve_market_input(
            slot, slot_id if slot_id is not None else cfg.get("slot_id"),
            frequency if frequency is not None else cfg.get("frequency", "1d"),
        )
        configured_store = factor_values_store if factor_values_store is not None else cfg.get("factor_values_store")
        pinned = factor_identities if factor_identities is not None else cfg.get("factor_identities") or {}
        output_aliases = {alias.removeprefix("main.") for alias in bindings.get("outputs", {})}
        use_precomputed_neutralization = bound and bool(neu_cfg.get("enabled", False))
        live_neutralization = bool(neu_cfg.get("enabled", False)) and not bound
        min_stocks = neutralization_min_stocks(neu_cfg) if live_neutralization else None
        if bound:
            if configured_store is not None or pinned or slot_id != DEFAULT_SLOT_ID or frequency != "1d":
                raise ValueError("Frozen DuckDB factor bindings already select the daily synthesis inputs")
            if not use_precomputed_neutralization and factor_table.removeprefix("main.") not in output_aliases:
                raise ValueError(f"Frozen factor table binding is missing: {factor_table}")
        market_identities, market_plan, ambiguous_unpinned = {}, None, set()
        store: Optional[MarketFactorValueStore] = None
        plan_market_db: Dict[str, str] = {}
        pre_stamp: Optional[tuple] = None
        is_utc_axis = _is_utc_index_frequency(frequency)
        b_kind = _bounds_kind(start_date, end_date)
        requested_stocks = sorted(stock_filter) if stock_filter else None
        from .pool_manager import earliest_neutralization_pool_date, neutralization_sample_index, synthesis_calendar

        missing_strategy = cfg.get("missing_data_strategy", "drop")
        dynamic_pool = (cfg.get("stock_pool") or {}).get("use_dynamic_pools", False)
        live_dynamic_pool = uses_live_dynamic_pool(cfg, bound=bound, slot_id=slot_id)
        pit_neutralization = live_neutralization and slot_id == DEFAULT_SLOT_ID
        sample_index = tradable_index = None
        aux_conn = None
        pool_conn = None
        if pit_neutralization or live_dynamic_pool:
            from slots.jq_ashare_local.aux_features import AShareAuxFeatures
            from slots.jq_ashare_local.feed import PRICE_TABLES

            auxiliary = getattr(slot, "aux_features", None)
            if isinstance(auxiliary, AShareAuxFeatures):
                aux_conn = auxiliary.connection
            elif slot is None:
                aux_conn = price_conn
            pool_conn = price_conn if price_conn is not None else aux_conn
            if pool_conn is None:
                raise ValueError("PIT synthesis pool alignment requires a DuckDB source for daily stock data")
            sample_price_table = price_table or PRICE_TABLES["1d"]

        ffill_limit = cfg.get("ffill_limit", 30)
        requested_start = start_date
        calendar, requested_grid = None, None
        seed_ffill = missing_strategy == "ffill" and b_kind == "session"
        if seed_ffill:
            calendar, requested_grid = synthesis_calendar(slot, price_conn, frequency, start_date, end_date)
            start_date = _ffill_seed_start(calendar, start_date, ffill_limit, slot=slot, frequency=frequency)
        seed_version = "ffill-seed-v4" if pool_conn is not None else "ffill-seed-v2"
        seed_key = (seed_version, requested_start) if missing_strategy == "ffill" else ()

        if pool_conn is not None:
            start_day, end_day = _sample_days([start_date])[0], _sample_days([end_date])[0]
            sample_start = start_day.strftime("%Y-%m-%d")
            if seed_ffill and dynamic_pool:
                first_pool = earliest_neutralization_pool_date(
                    pool_conn, cfg, sample_price_table, end_day + pd.Timedelta(days=1),
                )
                sample_start = max(sample_start, first_pool) if first_pool is not None else None
                if sample_start is not None:
                    start_date = sample_start
            if sample_start is not None:
                separate_tradeability = live_dynamic_pool and slot_id == DEFAULT_SLOT_ID and seed_ffill and not pit_neutralization
                require_tradable = slot_id == DEFAULT_SLOT_ID and not separate_tradeability
                sample_index = neutralization_sample_index(
                    pool_conn, cfg, sample_price_table, sample_start, end_day.strftime("%Y-%m-%d"),
                    requested_stocks, carry_effective_pool=seed_ffill, require_tradable=require_tradable,
                )
            if sample_index is None or sample_index.empty:
                empty = pd.DataFrame()
                if pit_neutralization:
                    empty.attrs[PIT_NEUTRALIZATION_SAMPLE_ATTR] = True
                elif live_dynamic_pool:
                    empty.attrs[PIT_DYNAMIC_POOL_ATTR] = True
                return empty
            requested_stocks = sorted(sample_index.get_level_values("stock_code").unique())
            if separate_tradeability:
                tradable_index = neutralization_sample_index(
                    pool_conn, cfg, sample_price_table, sample_start, end_day.strftime("%Y-%m-%d"),
                    requested_stocks, carry_effective_pool=True,
                )
        if not bound:
            if isinstance(configured_store, MarketFactorValueStore):
                store = configured_store
            elif configured_store is not None:
                store = MarketFactorValueStore(configured_store)
            elif factor_database_path is not None:
                store = MarketFactorValueStore.beside_results_database(factor_database_path)
            else:
                raise ValueError("Supply factor_values_store or factor_database_path for Scheme B synthesis")
            pre_stamp = _store_stamp(store)
            market_identities, market_plan = plan_market_factor_values(
                store, factor_names, pinned, start_date, end_date,
                requested_stocks,
                slot_id=slot_id, frequency=frequency, slot=slot,
                ambiguous_out=ambiguous_unpinned,
            )
            if not market_identities:
                return pd.DataFrame()
            plan_market_db = (
                dict(next(iter(market_plan.market_databases.values()), {}))
                if market_plan is not None
                else slot_market_db_identity(slot)
            )
        if slot is None and slot_id != DEFAULT_SLOT_ID:
            raise ValueError("Pass a MarketSlot to align a non-default synthesis panel")
        if calendar is None or start_date != requested_start:
            calendar, grid = synthesis_calendar(slot, price_conn, frequency, start_date, end_date)
        else:
            grid = requested_grid

        # === Parquet 缓存逻辑 ===
        cache_dir = cfg.get('cache_settings', {}).get('cache_dir', './cache/factor_data')
        from utils.data_store import _is_remote_strict

        parquet_cache = cfg.get('cache_settings', {}).get('use_parquet_cache', True) and not _is_remote_strict()
        use_cache = parquet_cache and not neu_cfg.get("enabled", False)
        if use_precomputed_neutralization and cfg.get('cache_settings', {}).get('use_parquet_cache', True):
            log.info("[中性化输入] 已启用预计算中性化输入，绕过 Parquet 因子缓存以避免源映射陈旧")

        cache_path = None
        processed_cache_path = None
        df = None
        raw_cache_hit = False
        neutralization_key = None
        if pit_neutralization and aux_conn is not None and not _is_remote_strict() and (
            parquet_cache or panel_cache is not None
        ):
            from utils.data_revision import frame_digest

            options = {key: neu_cfg[key] for key in (
                "market_cap", "industry", "skip_factors", "on_missing_aux", "min_group", "industry_missing",
                "winsorize_method", "_winsorize_percentile", "mad_n",
            ) if key in neu_cfg}
            options["min_stocks"] = min_stocks
            neutralization_key = hashlib.sha256(canonical([
                "pit-neutralized-v5", str(store.root), pre_stamp, slot_id, frequency, plan_market_db,
                [str(path) for path in market_plan.shard_paths] if market_plan is not None else [],
                list(market_identities.items()), list(factor_names), start_date, end_date, requested_stocks,
                calendar.fingerprint if slot is None else calendar.calendar_hash,
                missing_strategy, ffill_limit,
                options, _neutralization_revision(aux_conn, neu_cfg),
                frame_digest(sample_index.to_frame(index=False)),
                *seed_key,
            ]).encode()).hexdigest()
            warm = panel_cache.get_neutralized(neutralization_key) if panel_cache is not None else None
            if warm is not None:
                return _with_market_factor_inputs(warm, market_identities, market_plan, slot_id, frequency)
            if parquet_cache:
                os.makedirs(cache_dir, exist_ok=True)
                processed_cache_path = os.path.join(cache_dir, f"pit_neutralized_{neutralization_key}.parquet")
                if os.path.exists(processed_cache_path):
                    try:
                        cached = pd.read_parquet(processed_cache_path)
                        cached, context = _unpack_signal_panel(cached)
                    except (OSError, ValueError, KeyError) as exc:
                        log.warning("Neutralized cache read failed: %s", exc)
                    else:
                        cached.attrs[SIGNAL_CROSS_SECTION_ATTR] = context
                        cached.attrs[PANEL_DATE_ALIGNMENT_ATTR] = PANEL_DATE_ALIGNMENT_TRADE_DATE
                        cached.attrs[PIT_NEUTRALIZATION_SAMPLE_ATTR] = True
                        cached.attrs[NEUTRALIZATION_WINSORIZE_PERCENTILE_ATTR] = winsorize_percentile
                        if panel_cache is not None:
                            panel_cache.put_neutralized(neutralization_key, cached)
                        return _with_market_factor_inputs(cached, market_identities, market_plan, slot_id, frequency)

        if use_cache:
            os.makedirs(cache_dir, exist_ok=True)

            # 生成缓存键（基于因子名、日期范围、股票过滤器）
            stock_filter_hash = hashlib.md5(
                str(requested_stocks if requested_stocks else 'ALL').encode()
            ).hexdigest()[:8]
            from utils.data_revision import connection_revision, frame_digest
            source_stamp = (
                canonical({
                    "outputs": bindings.get("outputs", {}), "relation": factor_table,
                    "revision": connection_revision(factor_conn),
                    "rows": factor_conn.execute(
                        f"SELECT COUNT(*), BIT_XOR(HASH(date, stock_code, factor_name, factor_value)) "
                        f"FROM {factor_table} WHERE factor_name = ANY(?) AND date BETWEEN ? AND ?",
                        [factor_names, start_date, end_date],
                    ).fetchone(),
                }) if bound else canonical([slot_id, frequency, sorted(market_identities.items()),
                                            [str(path) for path in market_plan.shard_paths]])
            )
            factor_hash = hashlib.md5(
                canonical([sorted(set(factor_names)), source_stamp]).encode()
            ).hexdigest()[:8]
            cache_key = f"factors_v4_{factor_hash}_{start_date}_{end_date}_{stock_filter_hash}"
            cache_path = os.path.join(cache_dir, f"{cache_key}.parquet")

            price_source_stamp = ""
            if bound:
                price_source_stamp = canonical(bindings.get("inputs", {}))
            elif price_conn is not None:
                try:
                    price_source_files = [
                        str(row[-1])
                        for row in price_conn.execute("PRAGMA database_list").fetchall()
                        if row[-1]
                    ]
                    price_source_stamp = "|".join(
                        f"{path}:{os.stat(path).st_mtime_ns}" for path in price_source_files
                    )
                except Exception:
                    pass
            if price_conn is not None:
                price_source_stamp += canonical(connection_revision(price_conn))
            calendar_hash = calendar.fingerprint if slot is None else calendar.calendar_hash
            sample_key = tuple(
                frame_digest(keys.to_frame(index=False)) for keys in (sample_index, tradable_index)
                if keys is not None
            )
            processing_hash = hashlib.md5(
                repr(
                    (
                        missing_strategy,
                        ffill_limit,
                        price_table,
                        price_source_stamp,
                        calendar_hash,
                        list(factor_names),
                        *seed_key,
                        *(("signal-sample-v1", *sample_key) if live_dynamic_pool else sample_key),
                    )
                ).encode()
            ).hexdigest()[:8]
            processed_cache_path = os.path.join(
                cache_dir, f"{cache_key}_processed_calendar_v3_{processing_hash}.parquet"
            )

            if os.path.exists(processed_cache_path):
                try:
                    log.info(f"[缓存] 从已处理因子缓存加载: {processed_cache_path}")
                    cached = pd.read_parquet(processed_cache_path)
                    try:
                        stamp = os.stat(processed_cache_path)
                        os.utime(processed_cache_path, ns=(time.time_ns(), stamp.st_mtime_ns))
                    except OSError as exc:
                        log.warning("Cache use timestamp could not be refreshed: %s", exc)
                    if live_dynamic_pool:
                        cached, context = _unpack_signal_panel(cached, min_samples=10)
                        cached.attrs[SIGNAL_CROSS_SECTION_ATTR] = context
                        cached.attrs[PIT_DYNAMIC_POOL_ATTR] = True
                    cached.attrs[PANEL_DATE_ALIGNMENT_ATTR] = PANEL_DATE_ALIGNMENT_TRADE_DATE
                    if (
                        panel_cache is not None and not bound and store is not None and market_plan is not None
                        and not (b_kind == "session" and is_utc_axis) and os.path.exists(cache_path)
                        and panel_cache.match(
                            store=store, slot_id=slot_id, frequency=frequency, session_view=None, market_db=plan_market_db,
                            pinned_identities=pinned, factor_names=factor_names, start_date=start_date, end_date=end_date,
                            is_utc_axis=is_utc_axis, bounds_kind=b_kind, instruments=requested_stocks,
                        ) is None
                    ):
                        try:
                            panel_cache.put_long_frame(
                                store=store, slot_id=slot_id, frequency=frequency, session_view=None, market_db=plan_market_db,
                                factor_identities=market_identities, ambiguous_if_unpinned=frozenset(ambiguous_unpinned),
                                covered_factors=factor_names, start_date=start_date, end_date=end_date, is_utc_axis=is_utc_axis,
                                bounds_kind=b_kind, expected_store_stamp=pre_stamp, instruments=requested_stocks,
                                frame=pd.read_parquet(cache_path), metadata=market_factor_inputs(market_identities, market_plan, slot_id, frequency),
                            )
                        except Exception as exc:
                            log.debug(f"[缓存] 原始因子缓存预热失败（不影响已处理面板）: {exc}")
                    return _with_market_factor_inputs(cached, market_identities, market_plan, slot_id, frequency)
                except Exception as e:
                    log.warning(f"[缓存] 已处理因子缓存读取失败，回退到原始缓存: {e}")

            # 尝试从缓存加载
            if os.path.exists(cache_path):
                try:
                    log.info(f"[缓存] 从 Parquet 缓存加载: {cache_path}")
                    df = pd.read_parquet(cache_path)
                    try:
                        stamp = os.stat(cache_path)
                        os.utime(cache_path, ns=(time.time_ns(), stamp.st_mtime_ns))
                    except OSError as exc:
                        log.warning("Cache use timestamp could not be refreshed: %s", exc)
                    raw_cache_hit = True
                    log.info(f"[缓存] 加载成功，{len(df)} 行数据")
                except Exception as e:
                    log.warning(f"[缓存] 读取失败，回退到SQL: {e}")
                    df = None

        raw_needed = list(factor_names)
        frames = []
        if df is None and use_precomputed_neutralization:
            skip_factors = set(neu_cfg.get("skip_factors") or [])
            candidates = [name for name in factor_names if name not in skip_factors]
            raw_needed = [name for name in factor_names if name in skip_factors]
            if candidates:
                from .result_persistence import check_table_exists
                if ("neutralized_factor_values" not in output_aliases
                        or not check_table_exists(factor_conn, "neutralized_factor_values")):
                    raise ValueError("Frozen neutralized_factor_values binding is missing")
                pool = neu_cfg.get("pool_id") or cfg.get("pool_id") or output_context().get("pool_id")
                where = (
                    f"raw_factor_name IN ({_sql_in(candidates)}) "
                    f"AND factor_name IN ({_sql_in([f'{name}__neu' for name in candidates])}) "
                    f"AND date BETWEEN {_sql_literal(start_date)} AND {_sql_literal(end_date)}"
                )
                if pool:
                    where += f" AND pool_id={_sql_literal(pool)}"
                pools = factor_conn.execute(
                    f"SELECT DISTINCT pool_id FROM neutralized_factor_values WHERE {where}"
                ).fetchall()
                if not pools:
                    raise ValueError(f"Frozen neutralized factors are unavailable: {candidates}")
                if len(pools) != 1 or not pools[0][0]:
                    raise ValueError("Frozen neutralization mixes pools or has no pool identity")
                rows = _read_factor_rows(
                    factor_conn, "SELECT date, stock_code, raw_factor_name AS factor_name, factor_value",
                    "neutralized_factor_values", where, stock_filter, log,
                )
                # Coverage is checked on the bound pool independently of an instrument subset.
                if stock_filter:
                    names = factor_conn.execute(
                        f"SELECT DISTINCT raw_factor_name FROM neutralized_factor_values WHERE {where}"
                    ).fetchnumpy()["raw_factor_name"]
                else:
                    names = rows.factor_name
                missing = set(candidates) - set(names)
                if missing:
                    raise ValueError(f"Frozen neutralized factors are unavailable: {sorted(missing)}")
                frames.append(rows)
        cached_entry = (
            panel_cache.match(
                store=store, slot_id=slot_id, frequency=frequency, session_view=None, market_db=plan_market_db,
                pinned_identities=pinned, factor_names=factor_names, start_date=start_date, end_date=end_date,
                is_utc_axis=is_utc_axis, bounds_kind=b_kind, instruments=requested_stocks,
            ) if (panel_cache is not None and not bound and store is not None) else None
        )
        wide_panel: Optional[pd.DataFrame] = None
        bar_sessions_map: Optional[Dict[pd.Timestamp, pd.Timestamp]] = None
        if cached_entry is not None:
            start_ts = _normalize_bound_ts(start_date, is_utc=(b_kind == "utc"))
            end_ts = _normalize_bound_ts(end_date, is_utc=(b_kind == "utc"))
            if neu_cfg.get("enabled", False):
                df = panel_cache.slice_long_frame(cached_entry, start_ts, end_ts, requested_stocks, factor_names)
            else:
                wide_panel = panel_cache.slice_wide_panel(cached_entry, start_ts, end_ts, requested_stocks, factor_names)
                df = pd.DataFrame()
        if cached_entry is None and df is None and market_plan is not None:
            if panel_cache is not None and not bound:
                mkt_frame, bar_sessions_map = read_market_factor_values(market_plan, frequency, return_sessions=True)
                frames.append(mkt_frame)
            else:
                frames.append(read_market_factor_values(market_plan, frequency))
        if cached_entry is None and df is None and bound and raw_needed:
            if factor_table.removeprefix("main.") not in output_aliases:
                raise ValueError(f"Frozen factor table binding is missing: {factor_table}")
            where = (
                f"factor_name IN ({_sql_in(raw_needed)}) "
                f"AND date BETWEEN {_sql_literal(start_date)} AND {_sql_literal(end_date)}"
            )
            frames.append(_read_factor_rows(
                factor_conn, "SELECT date, stock_code, factor_name, factor_value",
                factor_table, where, stock_filter, log,
            ))

        if cached_entry is None and df is None:
            non_empty_frames = [frame for frame in frames if not frame.empty]
            df = (
                pd.concat(non_empty_frames, ignore_index=True)
                if non_empty_frames
                else _empty_factor_rows()
            )

        # 保存到 Parquet 缓存
        if cached_entry is None and use_cache and not raw_cache_hit and not df.empty:
            try:
                _write_factor_cache(df, cache_path, index=False)
                log.info(f"[缓存] 已保存到 Parquet: {cache_path}")
            except Exception as e:
                log.warning(f"[缓存] 保存失败: {e}")

        if cached_entry is None and panel_cache is not None and not bound and store is not None and market_plan is not None:
            wide_multi = panel_cache.put_long_frame(
                store=store, slot_id=slot_id, frequency=frequency, session_view=None, market_db=plan_market_db,
                factor_identities=market_identities, ambiguous_if_unpinned=frozenset(ambiguous_unpinned),
                covered_factors=factor_names, start_date=start_date, end_date=end_date, is_utc_axis=is_utc_axis,
                bounds_kind=b_kind, bar_sessions=bar_sessions_map, expected_store_stamp=pre_stamp,
                instruments=requested_stocks, frame=df, metadata=market_factor_inputs(market_identities, market_plan, slot_id, frequency),
            )
            if not neu_cfg.get("enabled", False):
                if wide_multi is None or wide_multi.empty:
                    wide_panel = pd.DataFrame()
                else:
                    stocks = wide_multi.columns.get_level_values("stock_code").unique().sort_values()
                    target_cols = pd.MultiIndex.from_product([factor_names, stocks], names=[None, "stock_code"])
                    wide_panel = wide_multi.reindex(columns=target_cols)

        winsorized_columns = []
        if live_neutralization and not df.empty:
            from .factor_ops import neutralize_market_features, winsorize_neutralization_sample
            raw_panel = _pivot_raw_factor_df(df, factor_names, log)
            if not raw_panel.empty:
                sample_mask = None if not pit_neutralization else sample_index.get_indexer(
                    pd.MultiIndex.from_arrays([
                        _sample_days(raw_panel.index.get_level_values("date")),
                        raw_panel.index.get_level_values("stock_code"),
                    ]),
                ) >= 0
                if sample_mask is not None:
                    raw_panel = winsorize_neutralization_sample(raw_panel, sample_mask, neu_cfg)
                    winsorized_columns = raw_panel.attrs[WINSORIZED_BEFORE_NEUTRALIZATION_ATTR]
                df = neutralize_market_features(
                    raw_panel, neu_cfg, slot=slot, price_conn=price_conn, frequency=frequency,
                    start_date=start_date, end_date=end_date, lag_exposures=False, sample_mask=sample_mask,
                )
        winsorized_set = set(winsorized_columns)
        processed = process_raw_factor_df(
            df, factor_names, start_date, end_date,
            config=cfg, price_conn=price_conn, price_table=price_table,
            custom_logger=log, calendar=calendar, grid=grid, frequency=frequency,
            wide_panel=wide_panel, sample_index=sample_index, tradable_index=tradable_index,
            signal_min_samples=(
                {name: 0 if name in winsorized_set else 10 for name in factor_names}
                if pit_neutralization
                else 10
            ),
        )
        if start_date != requested_start and not processed.empty:
            dates = processed.index.get_level_values("date")
            keep = dates.isin(requested_grid) if requested_grid is not None else dates >= pd.Timestamp(requested_start)
            processed = processed.loc[keep]
            if context := processed.attrs.get(SIGNAL_CROSS_SECTION_ATTR):
                sample = context.frame
                dates = sample.index.get_level_values("date")
                keep = dates.isin(requested_grid) if requested_grid is not None else dates >= pd.Timestamp(requested_start)
                processed.attrs[SIGNAL_CROSS_SECTION_ATTR] = context.restrict(sample.loc[keep])
        if pit_neutralization:
            processed.attrs[PIT_NEUTRALIZATION_SAMPLE_ATTR] = True
            processed.attrs[WINSORIZED_BEFORE_NEUTRALIZATION_ATTR] = winsorized_columns
            processed.attrs[NEUTRALIZATION_WINSORIZE_PERCENTILE_ATTR] = winsorize_percentile
        elif live_dynamic_pool:
            processed.attrs[PIT_DYNAMIC_POOL_ATTR] = True
        if neutralization_key is not None and panel_cache is not None:
            panel_cache.put_neutralized(neutralization_key, processed)
        if processed_cache_path and not processed.empty:
            try:
                cached = _pack_signal_panel(processed) if sample_index is not None else processed
                _write_factor_cache(cached, processed_cache_path)
                log.info(f"[缓存] 已保存已处理因子面板: {processed_cache_path}")
            except Exception as e:
                log.warning(f"[缓存] 已处理因子面板保存失败: {e}")
        return _with_market_factor_inputs(processed, market_identities, market_plan, slot_id, frequency)


def _pack_signal_panel(panel):
    from .feature_preprocessor import SIGNAL_CROSS_SECTION_ATTR

    context = panel.attrs[SIGNAL_CROSS_SECTION_ATTR]
    sample = context.frame.copy(deep=False)
    sample.attrs = {k: v for k, v in panel.attrs.items() if k != SIGNAL_CROSS_SECTION_ATTR}
    trade_dates = sample.index.get_level_values("date")
    signal_dates = pd.Series(context.trade_dates.index, index=context.trade_dates.array)
    sample.index = pd.MultiIndex.from_arrays(
        [trade_dates, sample.index.get_level_values("stock_code"),
         signal_dates.reindex(trade_dates), sample.index.isin(panel.index)],
        names=["date", "stock_code", "signal_date", "eligible_on_trade_date"],
    )
    return sample


def _unpack_signal_panel(cached, *, min_samples=0):
    from .factor_ops import WINSORIZED_BEFORE_NEUTRALIZATION_ATTR
    from .feature_preprocessor import SignalCrossSection, strip_pandas_attrs

    keep = cached.index.get_level_values("eligible_on_trade_date").to_numpy(dtype=bool)
    trade_dates = cached.index.get_level_values("date")
    first = ~trade_dates.duplicated()
    signal_dates = cached.index.get_level_values("signal_date")[first]
    context_dates = pd.Series(trade_dates[first], index=signal_dates)
    cached.index = cached.index.droplevel(["signal_date", "eligible_on_trade_date"])
    sample = strip_pandas_attrs(cached).copy(deep=False)
    winsorized = cached.attrs.get(WINSORIZED_BEFORE_NEUTRALIZATION_ATTR)
    if min_samples == 0 and winsorized is not True:
        winsorized_set = set(winsorized or ())
        sample.attrs[SIGNAL_MIN_SAMPLES_ATTR] = {
            name: 0 if name in winsorized_set else 10 for name in sample.columns
        }
    else:
        sample.attrs[SIGNAL_MIN_SAMPLES_ATTR] = min_samples
    return cached.loc[keep], SignalCrossSection(sample, context_dates)


def _pivot_raw_factor_df(
    df: pd.DataFrame,
    factor_names: List[str],
    log: logging.Logger,
) -> pd.DataFrame:
    """Pivot long raw factor rows into a (date, stock_code) panel preserving original timestamps."""
    factor_df = df.pivot_table(
        index=['date', 'stock_code'],
        columns='factor_name',
        values='factor_value',
    ).reindex(columns=factor_names)
    raw_dates = factor_df.index.get_level_values('date')
    if not isinstance(raw_dates, pd.DatetimeIndex):
        try:
            factor_df.index = pd.MultiIndex.from_tuples(
                [(pd.to_datetime(str(date)), stock_code) for date, stock_code in factor_df.index],
                names=['date', 'stock_code'],
            )
        except Exception as e:
            log.error(f"日期索引转换失败: {e}")
            factor_df.index.names = ['date', 'stock_code']
    return factor_df


def process_raw_factor_df(
    df: pd.DataFrame,
    factor_names: List[str],
    start_date: str,
    end_date: str,
    config: Optional[Dict[str, Any]] = None,
    price_conn=None,
    price_table: Optional[str] = None,
    custom_logger: Optional[logging.Logger] = None,
    *,
    calendar=None,
    grid: pd.DatetimeIndex | None = None,
    frequency: str = "1d",
    wide_panel: Optional[pd.DataFrame] = None,
    sample_index: pd.MultiIndex | None = None,
    tradable_index: pd.MultiIndex | None = None,
    signal_min_samples: Union[int, Dict[str, int]] = 10,
) -> pd.DataFrame:
    """
    处理原始因子DataFrame：pivot、日期对齐、shift等

    Args:
        df: 原始长表格式的因子数据
        factor_names: 因子名称列表
        start_date: 开始日期
        end_date: 结束日期
        config: 配置字典，包含 missing_data_strategy、ffill_limit 等
        price_conn: 价格数据库连接（用于获取交易日历）
        price_table: 价格表名
        custom_logger: 可选的自定义 logger

    Returns:
        处理后的因子DataFrame，MultiIndex (date, stock_code)
    """
    log = custom_logger or logger
    cfg = config or {}

    try:
        if wide_panel is not None:
            if wide_panel.empty:
                log.warning(f"未找到因子数据: {factor_names}")
                return pd.DataFrame()
            factor_wide = wide_panel
            log.info(f"成功加载因子数据，形状: {factor_wide.shape}，因子数: {len(factor_names)}")
        else:
            if df.empty:
                log.warning(f"未找到因子数据: {factor_names}")
                return pd.DataFrame()

            if isinstance(df.index, pd.MultiIndex) and list(df.index.names) == ['date', 'stock_code']:
                factor_df = df.reindex(columns=factor_names)
            else:
                # Preserve the configured order and report missing columns at the pivot.
                factor_df = _pivot_raw_factor_df(df, factor_names, log)

            log.info(f"成功加载因子数据，形状: {factor_df.shape}，因子数: {len(factor_names)}")
            factor_wide = factor_df.reset_index().pivot(
                index='date', columns='stock_code', values=factor_names)

        # [ALIGNMENT] Robust Shift Logic (Dense Date Alignment)
        # 1. Ensure dense index (all trading days) to handle gaps in factor data
        # 2. Optional FFill based on missing_data_strategy config
        # 3. Shift(1) to align T with T-1 info

        # Read missing data strategy from config
        missing_strategy = cfg.get("missing_data_strategy", "drop")
        ffill_limit = cfg.get("ffill_limit", 30)

        if missing_strategy == "ffill":
            log.info(f"应用T-1数据对齐: Dense Reindex -> FFill({ffill_limit}) -> Shift(1)")
        else:
            log.info(f"应用T-1数据对齐: Dense Reindex -> Shift(1) (missing_data_strategy={missing_strategy})")

        from utils.trading_calendar import load_trading_calendar
        if grid is None:
            calendar = calendar if calendar is not None else load_trading_calendar(price_conn)
            factor_wide = calendar.align(factor_wide, start_date, end_date)
        else:
            if not factor_wide.index.isin(grid).all():
                raise ValueError("Scheme B factor timestamps must belong to the synthesis grid")
            factor_wide = factor_wide.reindex(grid.rename("date"))
        eligible = continuous = None
        if sample_index is not None:
            stocks = factor_wide.columns.get_level_values("stock_code").unique()
            bar_days = _sample_days(factor_wide.index)
            check_between_bars = missing_strategy == "ffill" and frequency == "1w" and len(bar_days) > 0
            sample_days = calendar.sessions(bar_days[0], bar_days[-1]) if check_between_bars else bar_days
            keys = pd.MultiIndex.from_product([sample_days, stocks])
            eligible = continuous = (sample_index.get_indexer(keys) >= 0).reshape(len(sample_days), len(stocks))
            if check_between_bars:
                bar_positions = sample_days.get_indexer(bar_days)
                # Each interval starts after the previous bar and includes the current bar day.
                interval_starts = np.r_[0, bar_positions[:-1] + 1]
                continuous = np.logical_and.reduceat(eligible, interval_starts, axis=0)
                eligible = eligible[bar_positions]
            stock_positions = stocks.get_indexer(factor_wide.columns.get_level_values("stock_code"))
        if missing_strategy == 'ffill' and eligible is not None:
            # A fresh observation on an eligible bar can restart filling after a break.
            row_numbers = np.arange(len(factor_wide))[:, None]
            last_break = np.maximum.accumulate(np.where(continuous, -1, row_numbers), axis=0)
            for name in factor_names:
                values = factor_wide[name]
                positions = stocks.get_indexer(values.columns)
                values = values.where(eligible[:, positions])
                last_observed = np.maximum.accumulate(np.where(values.notna(), row_numbers, -1), axis=0)
                factor_wide[name] = values.ffill(limit=ffill_limit).where(last_observed >= last_break[:, positions])
        elif missing_strategy == 'ffill':
            factor_wide = factor_wide.ffill(limit=ffill_limit)
        if eligible is not None:
            if tradable_index is not None:
                keys = pd.MultiIndex.from_product([bar_days, stocks])
                tradable = (tradable_index.get_indexer(keys) >= 0).reshape(eligible.shape)
                eligible = eligible & tradable
                continuous = continuous & tradable
            factor_wide = factor_wide.where(eligible[:, stock_positions])
        shifted = factor_wide.shift(1)
        factor_df = shifted.stack(level='stock_code', future_stack=True)
        factor_df.index.names = ['date', 'stock_code']

        # Remove rows with NaNs introduced by shift or gaps
        factor_df = factor_df.dropna(how='all')
        if continuous is not None:
            from .feature_preprocessor import SIGNAL_CROSS_SECTION_ATTR, SignalCrossSection

            dates = factor_wide.index
            context = SignalCrossSection(factor_df, pd.Series(dates[1:], index=dates[:-1]))
            row_dates = dates.get_indexer(factor_df.index.get_level_values("date"))
            row_stocks = stocks.get_indexer(factor_df.index.get_level_values("stock_code"))
            keep = continuous[row_dates, row_stocks]
            active = factor_df.loc[keep]
            factor_df.attrs[SIGNAL_MIN_SAMPLES_ATTR] = signal_min_samples
            active.attrs[SIGNAL_CROSS_SECTION_ATTR] = context
            factor_df = active
        factor_df.attrs[PANEL_DATE_ALIGNMENT_ATTR] = PANEL_DATE_ALIGNMENT_TRADE_DATE

        return factor_df

    except Exception as e:
        log.error(f"处理因子数据失败: {e}")
        raise


# =============================================================================
# Price Data Loading
# =============================================================================

def _price_rows(
    price_conn, price_table, stocks, start, end, field, *, slot, frequency,
    pit_enabled, for_label=False, fallback=None, batch_size=None,
) -> pd.DataFrame:
    from .pool_manager import read_synthesis_bars

    fields = {field: field}
    if pit_enabled:
        fields["factor"] = "factor"
    try:
        rows = read_synthesis_bars(
            slot, price_conn, price_table, stocks, start, end, frequency=frequency,
            fields=fields, daily_open_label=for_label, batch_size=batch_size,
        )
        if not rows.empty or fallback is None or slot is not None or pit_enabled:
            return rows
    except Exception as exc:
        if pit_enabled:
            raise PITValidationError(f"PIT price query failed for {price_table}: {exc}") from exc
        if fallback is None or slot is not None:
            raise
    table, column = fallback
    return read_synthesis_bars(
        slot, price_conn, table, stocks, start, end, frequency=frequency, fields={field: column},
    )


def _legacy_daily_roll_flags(
    raw: pd.DataFrame,
    selected: pd.DataFrame,
    field: str,
) -> tuple[pd.Series, pd.Series]:
    """Classify intraday contract rolls relative to each selected daily observation."""
    raw_concrete = raw["concrete_instrument_id"].astype(object).where(
        raw["concrete_instrument_id"].notna(), None
    )
    sel_concrete = selected["concrete_instrument_id"].astype(object).where(
        selected["concrete_instrument_id"].notna(), None
    )
    sel_keys = selected.assign(
        _day=selected["date"].dt.normalize(),
        _sel_ts=selected["_selected_ts"],
        _sel_concrete=sel_concrete,
        _sel_has_val=selected[field].notna(),
    )[["stock_code", "_day", "_sel_ts", "_sel_concrete", "_sel_has_val"]]

    joined = raw.assign(
        _day=raw["date"].dt.normalize(),
        _raw_concrete=raw_concrete,
        _raw_has_val=raw[field].notna(),
    ).merge(sel_keys, on=["stock_code", "_day"], how="inner")

    has_other_non_null = (
        joined["_raw_concrete"]
        .notna()
        .groupby([joined["stock_code"], joined["_day"]], sort=False, dropna=False)
        .transform("any")
    )
    endpoint_missing = joined["_sel_concrete"].isna() & (joined["_sel_has_val"] | has_other_non_null)
    conflict = joined["_sel_concrete"].notna() & (
        (joined["_raw_concrete"].notna() & (joined["_raw_concrete"] != joined["_sel_concrete"]))
        | (joined["_raw_concrete"].isna() & joined["_raw_has_val"])
    )
    same_ts_conflict = conflict & (joined["date"] == joined["_sel_ts"])
    earlier_conflict = conflict & (joined["date"] < joined["_sel_ts"])
    later_conflict = conflict & (joined["date"] > joined["_sel_ts"])

    flags = (
        pd.DataFrame(
            {
                "stock_code": joined["stock_code"],
                "_day": joined["_day"],
                "pre": endpoint_missing | same_ts_conflict | earlier_conflict,
                "post": endpoint_missing | same_ts_conflict | later_conflict,
            }
        )
        .groupby(["stock_code", "_day"], sort=False, dropna=False)[["pre", "post"]]
        .any()
    )
    row_keys = pd.MultiIndex.from_arrays([selected["stock_code"], selected["date"].dt.normalize()])
    pre_roll = pd.Series(
        flags["pre"].reindex(row_keys, fill_value=False).to_numpy(dtype=bool), index=selected.index
    )
    post_roll = pd.Series(
        flags["post"].reindex(row_keys, fill_value=False).to_numpy(dtype=bool), index=selected.index
    )
    return pre_roll, post_roll


def _prepare_price_rows(
    rows: pd.DataFrame, field: str, *, pit_enabled: bool, legacy_daily: bool, first: bool = False,
) -> pd.DataFrame:
    if rows.empty:
        return rows
    has_concrete = "concrete_instrument_id" in rows.columns
    raw_rows = rows if (legacy_daily and has_concrete) else None
    if first:
        rows = rows.sort_values(["stock_code", "date"], kind="mergesort")
        if legacy_daily:
            rows = rows.assign(_selected_ts=rows["date"], date=rows.date.dt.normalize()).drop_duplicates(
                ["date", "stock_code"]
            )
    if pit_enabled:
        validate_pit_price_rows(rows, field)
        rows = rows.assign(factor=rows.factor.where(rows[field].notna()))
    if legacy_daily and field == "close":
        days = rows.date.dt.normalize()
        if rows.assign(day=days).duplicated(["stock_code", "day"]).any():
            if has_concrete:
                # Keep price, factor, and concrete_instrument_id from the same observed row.
                ordered = rows.sort_values(["stock_code", "date"], kind="mergesort").assign(
                    _day=days,
                    _has_val=rows[field].notna(),
                    _selected_ts=rows["date"],
                )
                rows = (
                    ordered.sort_values(["stock_code", "_day", "_has_val", "date"], kind="mergesort")
                    .drop_duplicates(["stock_code", "_day"], keep="last")
                    .assign(date=lambda df: df["_day"])
                    .drop(columns=["_day", "_has_val"])
                )
            else:
                fields = [field, "factor"] if pit_enabled else [field]
                rows = rows.assign(date=days).groupby(["stock_code", "date"], as_index=False)[fields].last()
        elif has_concrete:
            rows = rows.assign(_selected_ts=rows["date"], date=days)
    if raw_rows is not None:
        if "_selected_ts" in rows.columns:
            pre_roll, post_roll = _legacy_daily_roll_flags(raw_rows, rows, field)
            rows = rows.drop(columns=["_selected_ts"])
        else:
            days = raw_rows.date.dt.normalize()
            contract_counts = (
                raw_rows.assign(_day=days)
                .groupby(["stock_code", "_day"], sort=False)["concrete_instrument_id"]
                .nunique(dropna=True)
            )
            ambiguous_days = contract_counts[contract_counts > 1].index
            row_keys = pd.MultiIndex.from_arrays([rows.stock_code, rows.date.dt.normalize()])
            pre_roll = pd.Series(row_keys.isin(ambiguous_days), index=rows.index)
            post_roll = pre_roll
        if pre_roll.any():
            rows = rows.assign(_roll_ambiguous=pre_roll)
        if post_roll.any():
            rows = rows.assign(_roll_entry_ambiguous=post_roll)
    return rows


def _pricing_window(slot, price_conn, frequency, dates, future_periods):
    from .pool_manager import market_bar_grid
    from utils.session_calendar import CalendarCoverageError
    from utils.trading_calendar import load_trading_calendar

    start, end = dates.min(), dates.max()
    calendar = slot.calendar if slot is not None else load_trading_calendar(price_conn)
    if frequency == "1d":
        calendar.sessions(start, end)
        if future_periods:
            future = calendar.sessions(end, None)
            future = future[future > end]
            if len(future) < future_periods:
                raise CalendarCoverageError(f"Calendar has fewer than {future_periods} sessions after {end}")
            end = future[future_periods - 1]
    elif slot is None:
        raise ValueError("A MarketSlot is required for non-daily synthesis prices")
    elif future_periods:
        grid = market_bar_grid(slot, frequency, end, None)
        future = grid.timestamp_utc[grid.timestamp_utc > end]
        if len(future) < future_periods:
            raise CalendarCoverageError(f"Calendar has fewer than {future_periods} bars after {end}")
        end = future.iloc[future_periods - 1]
    return calendar, start, end


def _adjust_equity_prices(slot: MarketSlot | None, pit_enabled: bool | None) -> bool:
    return (slot is None or slot.slot_id == DEFAULT_SLOT_ID) if pit_enabled is None else pit_enabled


def _extract_roll_attrs(rows: pd.DataFrame) -> tuple[pd.DataFrame | None, dict[str, pd.DataFrame]]:
    ambig_cols = [c for c in ("_roll_ambiguous", "_roll_entry_ambiguous") if c in rows.columns]
    concrete = (
        rows.pivot(index="date", columns="stock_code", values="concrete_instrument_id").sort_index()
        if "concrete_instrument_id" in rows.columns and not rows.duplicated(["date", "stock_code"]).any()
        else None
    )
    ambiguous = {
        c: rows.groupby(["date", "stock_code"])[c].any().unstack("stock_code").sort_index()
        for c in ambig_cols
    }
    return concrete, ambiguous


def _attach_roll_attrs(
    target: pd.DataFrame | pd.Series,
    concrete: pd.DataFrame | None,
    ambiguous_frames: dict[str, pd.DataFrame],
    columns: pd.Index,
) -> None:
    if concrete is not None:
        concrete = concrete.reindex(columns=columns)
        if concrete.notna().to_numpy().any():
            target.attrs["concrete_instrument_id"] = concrete
    for col, frame in ambiguous_frames.items():
        aligned = frame.reindex(columns=columns).astype("boolean").fillna(False).astype(bool)
        if aligned.to_numpy().any():
            target.attrs[col] = aligned


def get_pricing_data(
    price_conn,
    price_table: str,
    stocks: List[str],
    dates: pd.Index,
    skip_months: Optional[SkipRules] = None,
    skip_months_evaluation: bool = False,
    custom_logger: Optional[logging.Logger] = None,
    pit_enabled: bool | None = None,
    *,
    future_periods: int = 21,
    slot: MarketSlot | None = None,
    frequency: str = "1d",
) -> pd.Series:
    """Return close prices on the synthesis index, including the requested forward window."""
    if not len(dates) or not len(stocks):
        return pd.Series(dtype=float)
    _, frequency = resolve_market_input(slot, None, frequency)
    calendar, start, end = _pricing_window(slot, price_conn, frequency, dates, future_periods)
    pit_enabled = _adjust_equity_prices(slot, pit_enabled)
    rows = _price_rows(
        price_conn, price_table, stocks, start, end, "close", slot=slot, frequency=frequency,
        pit_enabled=pit_enabled, fallback=("factor_data", "close_price"),
    )
    rows = _prepare_price_rows(rows, "close", pit_enabled=pit_enabled, legacy_daily=slot is None)
    concrete, ambiguous_frames = _extract_roll_attrs(rows)
    positive_rows = rows.loc[rows.close.gt(0)]
    if concrete is None and not positive_rows.empty:
        concrete, _ = _extract_roll_attrs(positive_rows)
    indexed = positive_rows.set_index(["stock_code", "date"]).rename_axis(["asset", "date"])
    prices = indexed["close"]
    if pit_enabled and not prices.empty:
        prices = apply_pit_adjustment_factor_end(prices, indexed.factor, custom_logger)
    if skip_months_evaluation and skip_months:
        prices = prices[~skip_mask(prices.index.get_level_values("date"), skip_months)]
    prices.attrs["trading_calendar"] = calendar
    columns = prices.index.get_level_values("asset").unique() if not prices.empty else pd.Index([])
    _attach_roll_attrs(prices, concrete, ambiguous_frames, columns)
    return prices


def _wide_prices(
    price_conn, price_table, stocks, start, end, field, *, slot, frequency,
    pit_enabled, custom_logger, for_label=False,
) -> pd.DataFrame | None:
    if not len(stocks):
        return None
    pit_enabled = _adjust_equity_prices(slot, pit_enabled)
    try:
        rows = _price_rows(
            price_conn, price_table, stocks, start, end, field, slot=slot, frequency=frequency,
            pit_enabled=pit_enabled, for_label=for_label, batch_size=500 if field == "close" else None,
        )
    except Exception as exc:
        if pit_enabled or slot is not None:
            raise
        (custom_logger or logger).warning("Could not read %s prices: %s", field, exc)
        return None
    if rows.empty:
        return None
    rows = _prepare_price_rows(rows, field, pit_enabled=pit_enabled, legacy_daily=slot is None, first=for_label)
    concrete, ambiguous_frames = _extract_roll_attrs(rows)
    keep = rows[field].gt(0)
    if for_label:
        keep |= rows[field].isna()
    rows = rows.loc[keep]
    wide = rows.pivot(index="date", columns="stock_code", values=field).sort_index()
    if "concrete_instrument_id" in rows.columns and concrete is None:
        concrete = rows.pivot(index="date", columns="stock_code", values="concrete_instrument_id").sort_index()
    if pit_enabled:
        factors = rows.pivot(index="date", columns="stock_code", values="factor").sort_index()
        wide = apply_pit_adjustment_factor_end_df(wide, factors, custom_logger)
    _attach_roll_attrs(wide, concrete, ambiguous_frames, wide.columns)
    return wide


def get_open_price_data(
    price_conn,
    price_table: str,
    stocks: List[str],
    start_date: Union[str, pd.Timestamp],
    end_date: Union[str, pd.Timestamp],
    custom_logger: Optional[logging.Logger] = None,
    pit_enabled: bool | None = None,
    *,
    for_label: bool = False,
    slot: MarketSlot | None = None,
    frequency: str = "1d",
) -> pd.DataFrame | None:
    """Return wide open prices. Preserve the first observation for historical daily labels."""
    return _wide_prices(
        price_conn, price_table, stocks, start_date, end_date, "open", slot=slot, frequency=frequency,
        pit_enabled=pit_enabled, custom_logger=custom_logger, for_label=for_label,
    )


def get_complete_price_data(
    price_conn,
    price_table: str,
    stocks: List[str],
    start_date: str,
    end_date: str,
    custom_logger: Optional[logging.Logger] = None,
    pit_enabled: bool | None = None,
    *,
    slot: MarketSlot | None = None,
    frequency: str = "1d",
) -> pd.DataFrame | None:
    """Return wide close prices across the full requested window."""
    return _wide_prices(
        price_conn, price_table, stocks, start_date, end_date, "close", slot=slot, frequency=frequency,
        pit_enabled=pit_enabled, custom_logger=custom_logger,
    )


def get_factor_ratio_data(
    price_conn,
    price_table: str,
    stocks: List[str],
    start_date: str,
    end_date: str,
    custom_logger: Optional[logging.Logger] = None,
    *,
    slot: MarketSlot | None = None,
    frequency: str = "1d",
) -> pd.DataFrame | None:
    """Return consecutive corporate-action factor ratios where the feed provides factors."""
    from .pool_manager import read_synthesis_bars

    try:
        rows = read_synthesis_bars(
            slot, price_conn, price_table, stocks, start_date, end_date,
            frequency=frequency, fields={"factor": "factor"}, batch_size=500,
        )
    except Exception as exc:
        if slot is not None:
            raise
        (custom_logger or logger).warning("Could not read adjustment factors: %s", exc)
        return None
    if "factor" not in rows or not rows.factor.notna().any():
        return None
    observed = rows.factor.notna()
    if (observed & ((rows.factor <= 0) | ~np.isfinite(rows.factor))).any():
        raise ValueError("Observed adjustment factors must be positive and finite")
    if slot is None:
        days = rows.date.dt.normalize()
        if rows.assign(day=days).duplicated(["stock_code", "day"]).any():
            rows = rows.assign(date=days).groupby(["stock_code", "date"], as_index=False).factor.last()
    factors = rows.pivot(index="date", columns="stock_code", values="factor").sort_index()
    return (factors / factors.shift(1)).fillna(1.0)


def load_market_cap_data(
    price_conn,
    fundamental_table: str,
    start_date: str,
    end_date: str,
    stock_filter: Optional[Set[str]] = None,
    custom_logger: Optional[logging.Logger] = None,
    *,
    trading_calendar=None,
    slot: MarketSlot | None = None,
    frequency: str = "1d",
) -> pd.Series:
    """Read the slot's log market cap on the T−1 feature grid."""
    from .pool_manager import (
        MARKET_CAP_FEATURE, aligned_aux_feature, legacy_aux_slot, legacy_cap_instruments,
    )

    _, frequency = resolve_market_input(slot, None, frequency)
    sessions = None
    if slot is None:
        if trading_calendar is None:
            raise TypeError("Supply trading_calendar or a MarketSlot for log market cap")
        sessions = trading_calendar.sessions(start_date, end_date)
        slot = legacy_aux_slot(price_conn, fundamental_table)
        instruments = sorted(stock_filter) if stock_filter else legacy_cap_instruments(
            price_conn, fundamental_table, start_date, end_date,
        )
    elif stock_filter is None:
        raise ValueError("Supply the instruments for MarketSlot market-cap reads")
    else:
        instruments = sorted(stock_filter)
    return aligned_aux_feature(
        slot, MARKET_CAP_FEATURE, instruments, start_date, end_date, frequency=frequency, sessions=sessions,
    ).rename("log_market_cap")
