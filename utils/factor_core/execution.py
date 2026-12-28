"""Output normalization and calculation paths for FactorBase."""
from contextlib import nullcontext
import gc
import time
from typing import Any, Callable

import numpy as np
import pandas as pd

from utils.contracts.factor_contract import effective_pit_window
from utils.data_revision import capture_factor_inputs, frame_digest, window_factor_input_fingerprint
from utils.data_store import SideChannelDbReadError
from utils.local_outputs import managed_output
from utils import pit_replay


def _normalize_factor_dataframe(values: pd.DataFrame, raw_data: pd.DataFrame) -> pd.DataFrame:
    """Preserve keyed outputs; only legacy single-column outputs may use raw row order."""
    if not isinstance(values, pd.DataFrame): raise ValueError("因子输出必须是日期×股票 DataFrame")
    if values.empty:
        return values
    if not values.columns.is_unique: raise ValueError("因子输出列标签重复")

    if {'date', 'code', 'factor'}.issubset(values.columns):
        if len(values.columns) != 3:
            raise ValueError("因子长表只能包含 date、code、factor 三列")
        long = values.copy()
        if pd.api.types.is_numeric_dtype(long['date'].dtype):
            raise ValueError("因子长表日期不能是数值行号")
        long['date'] = pd.to_datetime(long['date'], errors='raise')
        if long[['date', 'code']].isna().any().any():
            raise ValueError("因子长表包含空日期或股票代码")
        values = long.pivot(index='date', columns='code', values='factor')
    elif values.index.inferred_type in {'integer', 'floating', 'mixed-integer', 'boolean', 'complex'}:
        # The old N×1 form is positional only when its row index is unchanged.
        if (values.index.name == 'date' or values.shape[1] != 1
                or not values.index.is_unique or not values.index.equals(raw_data.index)):
            raise ValueError("无法识别因子 DataFrame：需要日期索引，或与原始行索引一致的单列值")
        values = pd.DataFrame({
            'date': pd.to_datetime(raw_data['date'], errors='raise'),
            'code': raw_data['code'],
            'factor': values.iloc[:, 0].to_numpy(),
        }).pivot(index='date', columns='code', values='factor')

    if isinstance(values.index, pd.MultiIndex):
        raise ValueError("因子宽表需要单层日期索引")
    if not all(isinstance(code, str) and code for code in values.columns):
        raise ValueError("因子宽表的股票代码必须是非空字符串")
    dates = pd.to_datetime(values.index, errors='raise')
    if dates.hasnans or not dates.is_unique:
        raise ValueError("因子宽表日期必须非空且唯一")
    if not isinstance(values.index, pd.DatetimeIndex) or values.index.name != 'date':
        values = values.copy(deep=False)
        values.index = dates.rename('date')
    return values


def get_factor_values(self, factor_base_cls: type, force_recalculate: bool = False) -> pd.DataFrame:
    if callable(getattr(self, '_get_market_factor_values', None)):
        return self._get_market_factor_values(force_recalculate)
    return factor_base_cls._slot_execution_bindings()[5].run_prefetched_panel_slot(
        self, factor_base_cls, force_recalculate=force_recalculate, use_cache=True
    )


_REBALANCE_POOL_INT_MIN = {"window_bars": 1, "warmup_calendar_days": 0}
_REBALANCE_POOL_BOOL_KEYS = frozenset({"use_last_available", "combine_duplicate_dates", "rebalance_only"})
_REBALANCE_POOL_ALLOWED_KEYS = frozenset(_REBALANCE_POOL_INT_MIN) | _REBALANCE_POOL_BOOL_KEYS
REBALANCE_POOL_SPEC_HOOK_ERRORS = (
    TypeError, ValueError, AttributeError, LookupError, ArithmeticError, RuntimeError, ImportError, OSError, AssertionError,
)


def validate_rebalance_pool_spec(spec: Any) -> dict[str, Any]:
    """Validate declarative rebalance-pool replay spec and preserve only declared keys."""
    if not isinstance(spec, dict):
        raise ValueError(f"_get_rebalance_pool_spec must return dict or None, got {type(spec).__name__}")
    if any(not isinstance(k, str) for k in spec):
        raise ValueError("_get_rebalance_pool_spec keys must be strings")
    unknown = set(spec) - _REBALANCE_POOL_ALLOWED_KEYS
    if unknown:
        raise ValueError(f"_get_rebalance_pool_spec contains unsupported keys: {sorted(unknown)}")
    if "window_bars" not in spec:
        raise ValueError("_get_rebalance_pool_spec requires 'window_bars'")

    validated: dict[str, Any] = {}
    for key, value in spec.items():
        if callable(value):
            raise ValueError(f"_get_rebalance_pool_spec[{key!r}] must be a scalar, not callable")
        if key in _REBALANCE_POOL_INT_MIN:
            min_val = _REBALANCE_POOL_INT_MIN[key]
            if isinstance(value, (bool, np.bool_, np.timedelta64, np.datetime64)) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"_get_rebalance_pool_spec[{key!r}] must be an integer >= {min_val}, got {value!r}")
            try:
                int_val = int(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"_get_rebalance_pool_spec[{key!r}] must be an integer >= {min_val}, got {value!r}") from exc
            if int_val < min_val:
                raise ValueError(f"_get_rebalance_pool_spec[{key!r}] must be an integer >= {min_val}, got {value!r}")
            validated[key] = int_val
        else:
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError(f"_get_rebalance_pool_spec[{key!r}] must be a bool, got {value!r}")
            validated[key] = bool(value)
    return validated


def get_factor_values_unfiltered(self, factor_base_cls: type, force_recalculate: bool = False) -> pd.DataFrame:
    """Compute inside the current stock universe. Only the Bar route uses the disk cache."""
    started = time.perf_counter()
    self.last_performance_metrics = {}
    if getattr(self, 'use_dynamic_pool', False) and getattr(self, 'stock_pools_by_period', None):
        get_spec = getattr(self, '_get_rebalance_pool_spec', None)
        if hasattr(self, '_get_rebalance_pool_spec') and not callable(get_spec):
            raise ValueError("_get_rebalance_pool_spec must be callable")
        if callable(get_spec):
            try:
                spec = get_spec()
            except SideChannelDbReadError:
                raise
            except REBALANCE_POOL_SPEC_HOOK_ERRORS as exc:
                raise ValueError(f"Invalid rebalance pool spec: {exc}") from exc
            if spec is not None:
                if factor_base_cls._slot_execution_bindings()[4].supports_pit_replay_fallback(self):
                    raise ValueError("_get_rebalance_pool_spec is only supported on panel execution routes")
                return self._get_factor_values_by_rebalance_pool(**validate_rebalance_pool_spec(spec))
    original_all_stocks = getattr(self, 'all_stocks', None)
    has_all_stocks = hasattr(self, 'all_stocks')
    original_use_dynamic_pool = getattr(self, 'use_dynamic_pool', False)
    original_dynamic_pool_mode = getattr(self, 'dynamic_pool_mode', 'factor')
    had_cache_flag = hasattr(self, '_panel_cache_disabled')
    prev_cache_flag = getattr(self, '_panel_cache_disabled', False)
    preserve_factor_pool_scope = (
        bool(original_use_dynamic_pool) is True
        and original_dynamic_pool_mode == 'factor'
        and bool(getattr(self, 'stock_pools_by_period', None))
    )
    scope_ctx = (
        factor_base_cls._slot_execution_bindings()[4]._unfiltered_factor_mode_scope_context(self)
        if preserve_factor_pool_scope
        else nullcontext()
    )

    try:
        self.use_dynamic_pool = False
        self.dynamic_pool_mode = 'factor'  # 不在原始数据阶段过滤
        self._panel_cache_disabled = True
        with scope_ctx:
            if callable(getattr(self, '_get_market_factor_values', None)):
                return self._get_market_factor_values(force_recalculate)
            return factor_base_cls._slot_execution_bindings()[5].run_prefetched_panel_slot(
                self, factor_base_cls, force_recalculate=force_recalculate, use_cache=False,
                metrics=self.last_performance_metrics,
            )
    finally:
        if has_all_stocks:
            self.all_stocks = original_all_stocks
        self.use_dynamic_pool = original_use_dynamic_pool
        self.dynamic_pool_mode = original_dynamic_pool_mode
        if had_cache_flag:
            self._panel_cache_disabled = prev_cache_flag
        elif hasattr(self, '__dict__'):
            self.__dict__.pop('_panel_cache_disabled', None)
        self.last_performance_metrics['total_seconds'] = time.perf_counter() - started


def get_factor_values_unfiltered_chunked(self, factor_base_cls: type, chunk_size: int) -> pd.DataFrame:
    """Generic cross-sectional stock chunking wrapper over unified causal evaluation."""
    spec = self._get_prepared_stock_chunk_spec()
    stocks = sorted(set(self.all_stocks or []))
    if spec is not None:
        verified = getattr(self, '_verified_prepared_chunk_sizes', None)
        if chunk_size <= 0 or len(stocks) <= chunk_size:
            return self.get_factor_values_unfiltered()
        if verified is not None and chunk_size not in verified:
            self.last_performance_metrics = {}
            result = self.get_factor_values_unfiltered()
            self.last_performance_metrics['stock_chunk_mode'] = 'fallback_full'
            return result
        prepare_chunk, calculate_prepared, mode, min_total_rows = spec
        return self._get_factor_values_from_prepared_stock_chunks(
            chunk_size, prepare_chunk, lambda p: _normalize_factor_dataframe(calculate_prepared(p), p),
            mode=mode, min_total_rows=min_total_rows)
    if chunk_size <= 0 or len(stocks) <= chunk_size:
        return self.get_factor_values_unfiltered()
    if (self.__class__.__dict__.get('STOCK_CHUNK_INDEPENDENT') is not True
            or self.__class__.get_factor_values_unfiltered is not factor_base_cls.get_factor_values_unfiltered
            or (getattr(self, 'pit_enabled', False) and effective_pit_window(self) is not None)):
        self.last_performance_metrics = {}
        result = self.get_factor_values_unfiltered()
        self.last_performance_metrics['stock_chunk_mode'] = 'fallback_full'
        return result
    original_stocks, started = self.all_stocks, time.perf_counter()
    probe_count = min(len(stocks), chunk_size * 2)
    probe_stocks = stocks[:probe_count]
    try:
        try:
            self.all_stocks = probe_stocks
            probe_full = self.get_factor_values_unfiltered(force_recalculate=True)
            if probe_full.empty:
                raise ValueError("股票探针无有效截面，无法证明股票分块等价")
            probe_chunks = []
            for offset in range(0, probe_count, chunk_size):
                self.all_stocks = probe_stocks[offset:offset + chunk_size]
                probe_chunks.append(self.get_factor_values_unfiltered(force_recalculate=True))
            probe_chunked = pd.concat(probe_chunks, axis=1).sort_index().sort_index(axis=1)
            pd.testing.assert_frame_equal(
                probe_full.sort_index().sort_index(axis=1),
                probe_chunked,
                check_exact=True,
                check_dtype=False,
            )
        except (AssertionError, ValueError) as exc:
            self.logger.warning("股票分块等价检查失败，回退完整计算: %s", exc)
            self.all_stocks = original_stocks
            result = self.get_factor_values_unfiltered(force_recalculate=True)
            self.last_performance_metrics['stock_chunk_mode'] = 'fallback_full'
            return result
        results = [probe_full]
        for offset in range(probe_count, len(stocks), chunk_size):
            self.all_stocks = stocks[offset:offset + chunk_size]
            results.append(self.get_factor_values_unfiltered(force_recalculate=True))
        result = pd.concat(results, axis=1).sort_index().sort_index(axis=1)
        result.attrs['factor_input_fingerprint'] = {**window_factor_input_fingerprint(results), 'stock_chunks': [
            part.attrs.get('factor_input_fingerprint', {}).get('factor_input_sha256') for part in results]}
        self.last_performance_metrics.update({
            'stock_chunk_mode': 'verified',
            'stock_chunk_size': chunk_size,
            'stock_chunk_seconds': time.perf_counter() - started,
        })
        return result
    finally:
        self.all_stocks = original_stocks


def _get_factor_values_from_prepared_stock_chunks(
    self,
    chunk_size: int,
    prepare_chunk: Callable[[pd.DataFrame], pd.DataFrame],
    calculate_prepared: Callable[[pd.DataFrame], pd.DataFrame],
    *,
    mode: str = "two_stage_intraday",
    min_total_rows: int = 0,
) -> pd.DataFrame:
    """Reduce stock chunks, then calculate once if total input rows suffice.
    min_total_rows applies to all raw rows, never to an individual chunk.
    The full-calculation entry must enforce the same admission threshold.
    """
    stocks = sorted(set(self.all_stocks or []))
    if chunk_size <= 0 or len(stocks) <= chunk_size:
        return self.get_factor_values_unfiltered()
    if getattr(self, 'pit_enabled', False):
        return pit_replay.run_prepared_pit_stock_chunks(self, stocks, chunk_size, prepare_chunk, calculate_prepared, _normalize_factor_dataframe, capture_factor_inputs, frame_digest, managed_output, mode=mode, min_total_rows=min_total_rows)
    original_stocks = self.all_stocks
    original_use_dynamic_pool, original_dynamic_pool_mode = self.use_dynamic_pool, self.dynamic_pool_mode
    prepared_parts, input_hashes = [], []
    raw_rows = prepared_rows = 0
    peak_raw_memory_mb = fetch_seconds = prepare_seconds = pit_seconds = calculate_seconds = 0.0
    started = time.perf_counter()
    self.last_performance_metrics = {}
    try:
        self.use_dynamic_pool = False
        self.dynamic_pool_mode = "factor"
        for offset in range(0, len(stocks), chunk_size):
            self.all_stocks = stocks[offset:offset + chunk_size]
            fetch_started = time.perf_counter()
            try:
                raw_data = self._get_raw_data_for_factor()
            finally:
                fetch_seconds += time.perf_counter() - fetch_started
            if raw_data.empty:
                continue
            input_hashes.append(frame_digest(raw_data))
            raw_rows += len(raw_data)
            peak_raw_memory_mb = max(peak_raw_memory_mb, float(raw_data.memory_usage(deep=True).sum() / 1024**2))
            if self.pit_enabled:
                pit_started = time.perf_counter()
                try:
                    raw_data = self._apply_pit_adjustment(raw_data)
                finally:
                    pit_seconds += time.perf_counter() - pit_started
            prepare_started = time.perf_counter()
            try:
                prepared = prepare_chunk(raw_data)
            finally:
                prepare_seconds += time.perf_counter() - prepare_started
            if not prepared.empty:
                prepared_rows += len(prepared)
                prepared_parts.append(prepared)
            del raw_data, prepared
            gc.collect()
        if raw_rows < min_total_rows or not prepared_parts:
            return pd.DataFrame()
        prepared_all = pd.concat(prepared_parts, ignore_index=True)
        self.all_stocks = original_stocks
        calculate_started = time.perf_counter()
        try:
            provenance = {'factor_input_sha256_by_chunk': input_hashes, 'declared_params': capture_factor_inputs(self)}
            values = calculate_prepared(prepared_all)
            if pit_replay.resolve_warmup_sessions(self) > 0:
                values = pit_replay.clip_frame_to_window(values, self.start_date, self.end_date)
            values.attrs['factor_input_fingerprint'] = provenance
            return values
        finally:
            calculate_seconds = time.perf_counter() - calculate_started
    finally:
        self.all_stocks = original_stocks
        self.use_dynamic_pool = original_use_dynamic_pool
        self.dynamic_pool_mode = original_dynamic_pool_mode
        self.last_performance_metrics = {
            "stock_chunk_mode": mode,
            "stock_chunk_size": chunk_size,
            "raw_rows": raw_rows,
            "prepared_rows": prepared_rows,
            "peak_chunk_raw_memory_mb": peak_raw_memory_mb,
            "raw_fetch_seconds": fetch_seconds,
            "pit_seconds": pit_seconds,
            "prepare_seconds": prepare_seconds,
            "calculate_seconds": calculate_seconds,
            "total_seconds": time.perf_counter() - started}


def _get_factor_values_by_rebalance_pool(
    self,
    factor_base_cls: type,
    window_bars: int,
    warmup_calendar_days: int = 0,
    use_last_available: bool = False,
    combine_duplicate_dates: bool = False,
    rebalance_only: bool = True,
) -> pd.DataFrame:
    """Replay each PIT pool in its effective interval.

    Cloud alignment uses the T-1 row. Daily validation requires
    ``rebalance_only=False`` for every factor date in ``[key, next_key)``.
    """
    if not self.use_dynamic_pool or not self.stock_pools_by_period:
        return self.get_factor_values(force_recalculate=True)

    original_start_date, original_all_stocks = self.start_date, self.all_stocks
    original_use_dynamic_pool, original_dynamic_pool_mode = self.use_dynamic_pool, self.dynamic_pool_mode
    result_start = pd.to_datetime(getattr(self, "_factor_start_date", original_start_date)).normalize()
    result_end = pd.to_datetime(getattr(self, "_factor_end_date", self.end_date)).normalize()
    pool_key_end = pd.to_datetime(self.end_date).normalize()

    try:
        pool_periods, seed_stocks = [], set()
        if not rebalance_only and all(isinstance(k, str) for k in self.stock_pools_by_period):
            for start_dt, end_dt, raw_stocks in factor_base_cls._parse_stock_pool_intervals(self.stock_pools_by_period):
                rebalance_date = start_dt.normalize()
                if rebalance_date <= pool_key_end:
                    period_end = end_dt.normalize() if end_dt is not None else result_end + pd.Timedelta(days=1)
                    if rebalance_date <= result_end and period_end > result_start:
                        pool_periods.append((rebalance_date, period_end, [c for c in (raw_stocks or []) if c]))
        else:
            raw_periods = []
            for rebalance_key in sorted(self.stock_pools_by_period):
                rebalance_date = pd.to_datetime(rebalance_key, errors="coerce")
                if not pd.isna(rebalance_date) and rebalance_date.normalize() <= pool_key_end:
                    # Empty pools still terminate the preceding membership interval.
                    raw_periods.append((rebalance_date.normalize(), [c for c in (self.stock_pools_by_period.get(rebalance_key) or []) if c]))
            if rebalance_only:
                seed_stocks = {c for dt, stocks in raw_periods if dt <= result_start for c in stocks}
                pool_periods = [(dt, dt, stocks) for dt, stocks in raw_periods if dt > result_start]
            else:
                for idx, (rebalance_date, pool_stocks) in enumerate(raw_periods):
                    period_end = raw_periods[idx + 1][0] if idx + 1 < len(raw_periods) else result_end + pd.Timedelta(days=1)
                    if rebalance_date <= result_end and period_end > result_start:
                        pool_periods.append((rebalance_date, period_end, pool_stocks))

        active_stocks = {code for _, _, stocks in pool_periods for code in stocks}
        if not active_stocks:
            return pd.DataFrame()
        all_pool_stocks = sorted(active_stocks | seed_stocks)

        self.all_stocks, self.use_dynamic_pool, self.dynamic_pool_mode = all_pool_stocks, False, "factor"
        if warmup_calendar_days > 0:
            self.start_date = (pd.to_datetime(original_start_date) - pd.Timedelta(days=int(warmup_calendar_days))).strftime("%Y-%m-%d")

        raw_data = self._get_raw_data_for_factor()
        if raw_data.empty:
            return pd.DataFrame()
        pit_window = effective_pit_window(self) if self.pit_enabled else None

        raw_data = raw_data.copy()
        raw_data["date"] = pd.to_datetime(raw_data["date"], errors="coerce")
        if raw_data["date"].isna().any():
            raise ValueError("rebalance raw data contains missing or invalid date values")
        if raw_data["code"].isna().any():
            raise ValueError("rebalance raw data contains missing code values")
        raw_data["code"] = raw_data["code"].astype(str)
        if raw_data["code"].str.strip().eq("").any():
            raise ValueError("rebalance raw data contains blank code values")
        raw_data = raw_data.sort_values(["date", "code"], kind="mergesort")
        output_rows = []
        cumulative_pool_stocks = set()

        for rebalance_date, period_end, pool_stocks in pool_periods:
            if not pool_stocks:
                continue
            cumulative_pool_stocks.update(pool_stocks)
            self.all_stocks = sorted(cumulative_pool_stocks)

            period_start = rebalance_date if rebalance_only else max(rebalance_date, result_start)
            period_bars = pd.DatetimeIndex(sorted(raw_data.loc[raw_data["code"].isin(pool_stocks), "date"].unique()))
            prior_bars = period_bars[period_bars < period_start]
            if len(prior_bars) >= window_bars:
                if rebalance_only:
                    known_bars = pd.DatetimeIndex(sorted(raw_data.loc[raw_data["code"].isin(cumulative_pool_stocks | seed_stocks), "date"].unique()))
                    factor_date = known_bars[known_bars < period_start][-1].normalize()
                    if (not use_last_available and prior_bars[-1].normalize() < factor_date) or factor_date < result_start or factor_date > result_end:
                        continue
                start_bar, effective_output_start = prior_bars[-window_bars], period_start
            elif rebalance_only:
                continue
            else:
                eligible_bars = period_bars[period_bars < min(period_end, result_end + pd.Timedelta(days=1))]
                if len(eligible_bars) < window_bars:
                    continue
                start_bar, effective_output_start = eligible_bars[0], max(period_start, eligible_bars[window_bars - 1].normalize())
                if effective_output_start >= period_end or effective_output_start > result_end:
                    continue
            window_data = raw_data[(raw_data["date"] >= start_bar) & (raw_data["date"] < (rebalance_date if rebalance_only else period_end)) & raw_data["code"].isin(pool_stocks)].copy()
            if window_data.empty:
                continue
            if self.pit_enabled:
                if rebalance_only:
                    pit_replay.append_pit_rebalance_only(self, factor_base_cls, window_data, factor_date, pit_window, pool_stocks, use_last_available, output_rows)
                else:
                    pit_replay.append_pit_rebalance_daily(self, factor_base_cls, window_data, pool_stocks, pit_window, effective_output_start, period_end, result_end, output_rows)
                continue

            factor_window = factor_base_cls._normalize_factor_dataframe(self.calculate_factor(window_data), window_data)
            if factor_window.empty:
                continue
            output_dates = factor_window.index.normalize()
            if not output_dates.is_unique:
                raise ValueError("因子输出按日期归一化后必须唯一：同一天不能有多行")
            factor_window = factor_window.set_axis(output_dates, axis=0)
            if not rebalance_only:
                period_output = factor_window.loc[
                    (factor_window.index >= effective_output_start) & (factor_window.index < period_end) & (factor_window.index <= result_end),
                    factor_window.columns.intersection(pool_stocks),
                ]
                if not period_output.empty:
                    output_rows.append(period_output.reindex(columns=pool_stocks))
                continue

            if factor_date in factor_window.index:
                output_date = factor_date
            elif not use_last_available:
                continue
            else:
                available_outputs = factor_window.index[factor_window.index <= factor_date]
                if len(available_outputs) == 0:
                    continue
                output_date = available_outputs.max()
            row = factor_window.loc[output_date].reindex(pool_stocks)
            row.name = output_date
            output_rows.append(row)

        if not output_rows:
            return pd.DataFrame()

        result = pd.DataFrame(output_rows) if rebalance_only else pd.concat(output_rows, axis=0)
        if combine_duplicate_dates:
            result = result.groupby(level=0, sort=True).first()
        else:
            result = result[~result.index.duplicated(keep="last")].sort_index()
        result = result.replace([np.inf, -np.inf], np.nan).dropna(how="all")
        return result[(result.index >= result_start) & (result.index <= result_end)]
    finally:
        self.start_date, self.all_stocks = original_start_date, original_all_stocks
        self.use_dynamic_pool, self.dynamic_pool_mode = original_use_dynamic_pool, original_dynamic_pool_mode


def vectorized_rolling_window(data: np.ndarray, window_size: int, func: Callable):
    """Apply a scalar callback to read-only windows of a one-dimensional array.

    The window must be a positive integer. Incomplete leading windows
    produce NaN; callback exceptions propagate to the caller.
    """
    data = np.asarray(data)
    if data.ndim != 1:
        raise ValueError("data must be one-dimensional")
    if (isinstance(window_size, (bool, np.bool_))
            or not isinstance(window_size, (int, np.integer)) or window_size <= 0):
        raise ValueError("window_size must be a positive integer")
    if len(data) < window_size:
        return np.full(len(data), np.nan)

    # Keep the NumPy API supported by the existing JoinQuant bundle.
    shape = (len(data) - window_size + 1, window_size)
    strides = (data.strides[0], data.strides[0])
    rolled = np.lib.stride_tricks.as_strided(data, shape=shape, strides=strides, writeable=False)
    results = np.array([func(window) for window in rolled])
    full_results = np.full(len(data), np.nan)
    full_results[window_size - 1:] = results
    return full_results


def optimize_dataframe_operations(self, df: pd.DataFrame) -> pd.DataFrame:
    # Preserve input precision; pandas downcast rules differ across runtimes.
    # attrs can survive reordering; always establish the actual row order.
    if 'date' in df.columns and 'code' in df.columns:
        df = df.sort_values(['code', 'date'], kind='mergesort').reset_index(drop=True)
        df.attrs['_sorted_by_code_date'] = True

    return df
