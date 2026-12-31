"""56-factor JoinQuant precomputed factor_data spec, chunk planner, and standalone extractor."""

import argparse, hashlib, importlib, json, re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Type, Union

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

try:
    from data_pipeline.extractors.jq_window_orchestrator import ChunkSpec
    from data_pipeline.loaders.cn_equity_gapfill_specs import DatasetTableSpec, register_table_spec
except ImportError:  # Standalone JoinQuant Research execution under isolated PYTHONPATH
    ChunkSpec = DatasetTableSpec = register_table_spec = None  # type: ignore[assignment]

FACTOR_DATA_DATASET, FACTOR_DATA_SCHEMA, FACTOR_DATA_TABLE = "alt.equity_jq_factor_data_1d", "alt", "equity_jq_factor_data_1d"
HARD_MAX_CELLS, PRODUCTION_MAX_CELLS, DEFAULT_STOCK_BATCH_SIZE, MIN_STOCK_BATCH_SIZE, MIN_TRADE_DAYS = 200_000, 193_200, 150, 50, 1
DEFAULT_SOURCE, DEFAULT_DATA_VERSION = "joinquant_jqfactor", "v1"
_ISO_DATE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")

# Frozen 56 canonical JoinQuant jqfactor columns (docs/CN_EQUITY_20Y_GAPFILL_CONTRACT.md §5.1).
JQ_FACTOR_COLUMNS_56: Tuple[str, ...] = (
    "ACCA", "DEGM", "DSRI", "GMI", "LVGI", "MAC120", "OperatingCycle", "PEG", "SGI", "VOL10",
    "book_to_price_ratio", "cash_earnings_to_price_ratio", "cash_flow_to_price_ratio", "cash_rate_of_sales",
    "cfo_to_ev", "cube_of_size", "current_ratio", "debt_to_asset_ratio", "earnings_to_price_ratio",
    "earnings_yield", "eps_ttm", "equity_to_asset_ratio", "financing_cash_growth_rate", "fixed_asset_ratio",
    "goods_service_cash_to_operating_revenue_ttm", "gross_income_ratio", "margin_stability", "net_asset_per_share",
    "net_operate_cash_flow_per_share", "net_operate_cash_flow_to_asset", "net_operate_cash_flow_to_total_liability",
    "net_operate_cash_flow_ttm", "net_operate_cashflow_growth_rate", "net_operating_cash_flow_coverage",
    "net_profit_growth_rate", "net_profit_ratio", "net_profit_to_total_operate_revenue_ttm",
    "np_parent_company_owners_growth_rate", "operating_profit_growth_rate", "operating_profit_to_operating_revenue",
    "operating_revenue_growth_rate", "operating_revenue_per_share_ttm", "predicted_earnings_to_price_ratio",
    "quick_ratio", "roa_ttm", "roe_ttm", "roic_ttm", "sales_to_price_ratio", "sharpe_ratio_120", "sharpe_ratio_20",
    "sharpe_ratio_60", "total_asset_growth_rate", "total_asset_turnover_rate", "total_profit_growth_rate",
    "natural_log_of_market_cap", "net_asset_growth_rate",
)
_JQ_FACTOR_SET_56: FrozenSet[str] = frozenset(JQ_FACTOR_COLUMNS_56)
FACTOR_DATA_ALL_COLUMNS: Tuple[str, ...] = ("instrument_id", "trade_date", *JQ_FACTOR_COLUMNS_56, "source", "data_version")
STRICT_RATE_LIMIT_KEYWORDS: Tuple[str, ...] = (
    "429", "too many requests", "rate limit", "ratelimit", "quota",
    "频繁", "限流", "配额", "频率上限", "频率超限", "次数上限", "次数超限",
)
GENERIC_LIMIT_KEYWORDS: Tuple[str, ...] = ("上限", "超限")
RATE_LIMIT_KEYWORDS: Tuple[str, ...] = STRICT_RATE_LIMIT_KEYWORDS + GENERIC_LIMIT_KEYWORDS
BISECTABLE_ERROR_KEYWORDS: Tuple[str, ...] = (
    "请求的数据量过大", "数据量过大", "单次请求上限", "数据量上限", "数据量超限",
    "too large", "timeout", "timed out", "超时",
)
FACTOR_DATA_TABLE_SPEC: Optional["DatasetTableSpec"] = (
    DatasetTableSpec(
        dataset=FACTOR_DATA_DATASET, schema=FACTOR_DATA_SCHEMA, table=FACTOR_DATA_TABLE,
        columns=(("instrument_id", "VARCHAR"), ("trade_date", "DATE"), *((c, "DOUBLE") for c in JQ_FACTOR_COLUMNS_56), ("source", "VARCHAR"), ("data_version", "VARCHAR")),
        primary_key=("instrument_id", "trade_date"), sort_keys=("trade_date", "instrument_id"), not_null_columns=("source", "data_version"),
    ) if DatasetTableSpec is not None else None
)


class FactorAxisIntegrityError(ValueError):
    """Raised when get_factor_values returns missing/extra keys or mismatched axes."""


class FactorFetchResult(NamedTuple):
    dataframe: pd.DataFrame
    api_calls: int
    api_raw_rows: int
    bisections: int
    max_cells_observed: int


def register_factor_data_spec(*, overwrite: bool = False) -> "DatasetTableSpec":
    """Register ``alt.equity_jq_factor_data_1d`` in the shared gapfill table spec registry."""
    if register_table_spec is None or FACTOR_DATA_TABLE_SPEC is None:
        raise RuntimeError("cn_equity_gapfill_specs is unavailable in standalone remote mode")
    return register_table_spec(FACTOR_DATA_TABLE_SPEC, overwrite=overwrite)


def _retriable_error_types() -> Tuple[Type[BaseException], ...]:
    types: List[Type[BaseException]] = [FactorAxisIntegrityError, RuntimeError, ValueError, TimeoutError, OSError, LookupError]
    try:
        from jqdata.exceptions import ParamsError  # type: ignore[import-not-found]
        types.append(ParamsError)
    except ImportError:
        pass
    try:
        from requests.exceptions import RequestException  # type: ignore[import-not-found]
        types.append(RequestException)
    except ImportError:
        pass
    return tuple(t for t in types if isinstance(t, type) and issubclass(t, BaseException))


def is_rate_limit_error(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    if any(kw in text for kw in STRICT_RATE_LIMIT_KEYWORDS):
        return True
    if any(kw in text for kw in BISECTABLE_ERROR_KEYWORDS):
        return False
    return any(kw in text for kw in GENERIC_LIMIT_KEYWORDS)

def is_bisectable_error(exc: BaseException) -> bool:
    return isinstance(exc, (FactorAxisIntegrityError, TimeoutError)) or any(kw in str(exc).lower() for kw in BISECTABLE_ERROR_KEYWORDS)

def _require_pos_int(val: Any, name: str, *, upper: Optional[int] = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 1 or (upper is not None and val > upper):
        raise ValueError(f"Invalid {name}: {val!r}")
    return val

def _parse_iso_date(text: str) -> date:
    if _ISO_DATE_RE.fullmatch(text) is None:
        raise ValueError(f"Invalid ISO date string: {text!r}")
    return date(int(text[:4]), int(text[5:7]), int(text[8:10]))

def _parse_trade_date(val: Any) -> date:
    if isinstance(val, (tuple, list, dict, set, np.ndarray)):
        raise ValueError(f"Invalid scalar trade_date value: {val!r}")
    try:
        if val is None or pd.isna(val):
            raise ValueError(f"Invalid trade_date value: {val!r}")
        if isinstance(val, datetime):
            return val.date()
        if isinstance(val, date):
            return val
        return _parse_iso_date(val.strip()) if isinstance(val, str) and len(val.strip()) == 10 else pd.Timestamp(val).date()
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid trade_date value: {val!r}") from exc

def _inclusive_span_days(days: Tuple[date, ...]) -> int:
    """Upper-bound trading-day count across inclusive [days[0], days[-1]] range sent to get_factor_values."""
    if len(days) <= 1:
        return len(days)
    if all(d.weekday() < 5 for d in days):
        return max(len(days), int(np.busday_count(days[0].isoformat(), (days[-1] + timedelta(days=1)).isoformat())))
    return max(len(days), (days[-1] - days[0]).days + 1)

def _assert_targets_absent(*paths: Path) -> None:
    """Fail closed if any target output artifact already exists (never delete/overwrite pre-existing files)."""
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite existing output artifact: {path}")

def _normalize_listing_bounds(
    bounds: Mapping[str, Sequence[Any]],
) -> Dict[str, Tuple[date, Optional[date]]]:
    out: Dict[str, Tuple[date, Optional[date]]] = {}
    for code, pair in bounds.items():
        if len(pair) != 2:
            raise ValueError(f"Invalid listing bounds for {code!r}: {pair!r}")
        st = _parse_trade_date(pair[0])
        ed_raw = pair[1]
        ed = None if ed_raw is None or (not isinstance(ed_raw, (date, datetime)) and pd.isna(ed_raw)) else _parse_trade_date(ed_raw)
        if ed is not None and ed >= date(2100, 1, 1):
            ed = None
        out[str(code).strip()] = (st, ed)
    return out

def _validate_factors_56(factors: Sequence[str]) -> Tuple[str, ...]:
    if isinstance(factors, (str, bytes)):
        raise TypeError("factors must be a sequence of factor names, not str/bytes")
    out = tuple(str(f).strip() for f in factors)
    if len(out) != len(JQ_FACTOR_COLUMNS_56) or len(set(out)) != len(JQ_FACTOR_COLUMNS_56) or set(out) != _JQ_FACTOR_SET_56:
        raise ValueError(f"Factors must match JQ_FACTOR_COLUMNS_56 (missing={sorted(_JQ_FACTOR_SET_56 - set(out))}, extra={sorted(set(out) - _JQ_FACTOR_SET_56)})")
    return out

def _normalize_stocks(stocks: Sequence[str]) -> Tuple[str, ...]:
    if isinstance(stocks, (str, bytes)):
        raise TypeError("stocks must be a sequence of instrument_ids, not str/bytes")
    cleaned = [str(s).strip() for s in stocks]
    if not cleaned or any(not s for s in cleaned) or len(set(cleaned)) != len(cleaned):
        raise ValueError("stocks must be a non-empty sequence of unique non-empty instrument_ids")
    return tuple(cleaned)

def _normalize_trade_days(trade_days: Sequence[Union[date, str]]) -> Tuple[date, ...]:
    if isinstance(trade_days, (str, bytes)):
        raise TypeError("trade_days must be a sequence of dates, not str/bytes")
    parsed = [_parse_trade_date(d) for d in trade_days]
    if not parsed or len(set(parsed)) != len(parsed):
        raise ValueError("trade_days must be a non-empty sequence of unique dates")
    return tuple(sorted(parsed))

def _canonical_config_sha256(cfg: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def plan_factor_data_chunks(
    trade_days: Sequence[Union[date, str]],
    active_stocks_by_month: Union[Mapping[str, Sequence[str]], Callable[[str, date, date], Sequence[str]], Sequence[str]],
    *, stock_batch_size: int = DEFAULT_STOCK_BATCH_SIZE, max_cells: int = PRODUCTION_MAX_CELLS,
    factors: Sequence[str] = JQ_FACTOR_COLUMNS_56, source: str = DEFAULT_SOURCE, data_version: str = DEFAULT_DATA_VERSION,
    stock_listing_bounds: Optional[Mapping[str, Sequence[Any]]] = None,
) -> Tuple[Any, ...]:
    """Plan monthly x stock-batch chunks bounded by ``<= 193,200`` frozen production cells (hard cap ``200,000``)."""
    if isinstance(active_stocks_by_month, (str, bytes)):
        raise TypeError("active_stocks_by_month must not be str/bytes")
    factor_tuple, days = _validate_factors_56(factors), _normalize_trade_days(trade_days)
    stock_batch_size = _require_pos_int(stock_batch_size, "stock_batch_size")
    max_cells = _require_pos_int(max_cells, "max_cells", upper=HARD_MAX_CELLS)
    if max_cells < len(factor_tuple):
        raise ValueError(f"max_cells ({max_cells}) must be >= {len(factor_tuple)}")
    parsed_bounds = _normalize_listing_bounds(stock_listing_bounds) if stock_listing_bounds is not None else None
    by_month: Dict[str, List[date]] = {}
    for d in days:
        by_month.setdefault(f"{d.year:04d}-{d.month:02d}", []).append(d)
    chunks, max_days_win = [], max_cells // len(factor_tuple)
    for ym, mdays in by_month.items():
        if callable(active_stocks_by_month):
            raw_stocks = active_stocks_by_month(ym, mdays[0], mdays[-1])
        elif isinstance(active_stocks_by_month, Mapping):
            if ym not in active_stocks_by_month:
                raise ValueError(f"Missing active stock universe for month {ym!r}")
            raw_stocks = active_stocks_by_month[ym]
        else:
            raw_stocks = active_stocks_by_month
        uniq_stocks = sorted({str(s).strip() for s in raw_stocks if str(s).strip()})
        if not uniq_stocks:
            continue
        pending_windows: List[List[date]] = [mdays[i : i + max_days_win] for i in range(0, len(mdays), max_days_win)]
        day_windows: List[List[date]] = []
        while pending_windows:
            win = pending_windows.pop(0)
            if len(win) > 1 and _inclusive_span_days(tuple(win)) * len(factor_tuple) > max_cells:
                mid = len(win) // 2
                pending_windows[:0] = [win[:mid], win[mid:]]
            else:
                day_windows.append(win)
        for d_idx, sub_days in enumerate(day_windows):
            span_days = _inclusive_span_days(tuple(sub_days))
            eff_batch = min(stock_batch_size, max_cells // (span_days * len(factor_tuple)))
            for b_idx, s_start in enumerate(range(0, len(uniq_stocks), eff_batch)):
                cid = f"{ym}_b{b_idx:03d}" if len(day_windows) == 1 else f"{ym}_d{d_idx:02d}_b{b_idx:03d}"
                batch_stocks = uniq_stocks[s_start : s_start + eff_batch]
                cfg: Dict[str, Any] = {
                    "chunk_id": cid, "dataset": FACTOR_DATA_DATASET, "start_date": sub_days[0].isoformat(),
                    "end_date": sub_days[-1].isoformat(), "trade_days": [d.isoformat() for d in sub_days],
                    "stocks": batch_stocks, "factors": list(factor_tuple),
                    "max_cells": max_cells, "min_stock_batch": MIN_STOCK_BATCH_SIZE, "min_trade_days": MIN_TRADE_DAYS,
                    "source": source, "data_version": data_version,
                }
                if parsed_bounds is not None:
                    missing = [s for s in batch_stocks if s not in parsed_bounds]
                    if missing:
                        raise ValueError(f"Missing stock_listing_bounds for planned stocks: {missing[:5]!r}")
                    cfg["stock_listing_bounds"] = {
                        s: [parsed_bounds[s][0].isoformat(), parsed_bounds[s][1].isoformat() if parsed_bounds[s][1] is not None else None]
                        for s in batch_stocks
                    }
                chunks.append(ChunkSpec(chunk_id=cid, config=cfg, expected_columns=FACTOR_DATA_ALL_COLUMNS) if ChunkSpec is not None else cfg)
    return tuple(chunks)


def _validate_and_flatten_batch(raw: Any, req_stocks: Tuple[str, ...], req_days: Tuple[date, ...], factors: Tuple[str, ...]) -> pd.DataFrame:
    if not isinstance(raw, Mapping) or set(raw.keys()) != set(factors):
        raise FactorAxisIntegrityError(f"Invalid factor_values keys: expected 56 canonical factors, got {type(raw).__name__}")
    exp_stocks, exp_days = set(req_stocks), set(req_days)
    data: Dict[str, Any] = {
        "instrument_id": np.tile(np.asarray(req_stocks, dtype=object), len(req_days)),
        "trade_date": np.repeat(np.asarray(req_days, dtype=object), len(req_stocks)),
    }
    for fname in factors:
        df = raw[fname]
        if not isinstance(df, pd.DataFrame) or isinstance(df.index, pd.MultiIndex) or df.columns.has_duplicates:
            raise FactorAxisIntegrityError(f"Invalid DataFrame or stock axis mismatch for {fname!r}")
        col_strs = [str(c) for c in df.columns]
        if set(col_strs) != exp_stocks:
            raise FactorAxisIntegrityError(f"Invalid DataFrame or stock axis mismatch for {fname!r}")
        try:
            idx_dates = [_parse_trade_date(idx) for idx in df.index]
        except (TypeError, ValueError, OverflowError) as exc:
            raise FactorAxisIntegrityError(f"Invalid date index for {fname!r}: {exc}") from exc
        if len(set(idx_dates)) != len(idx_dates) or set(idx_dates) != exp_days:
            raise FactorAxisIntegrityError(f"Date axis mismatch for {fname!r}")
        aligned = df.copy()
        aligned.index, aligned.columns = idx_dates, col_strs
        aligned = aligned.loc[list(req_days), list(req_stocks)]
        if any(pd.api.types.is_bool_dtype(dt) for dt in aligned.dtypes):
            raise FactorAxisIntegrityError(f"Boolean dtype not allowed in factor {fname!r}")
        if any(not pd.api.types.is_numeric_dtype(dt) for dt in aligned.dtypes):
            for col_name, dt in zip(aligned.columns, aligned.dtypes):
                if not pd.api.types.is_numeric_dtype(dt) and any(isinstance(v, (bool, np.bool_)) for v in aligned[col_name]):
                    raise FactorAxisIntegrityError(f"Boolean values not allowed in factor {fname!r}")
            aligned = aligned.apply(pd.to_numeric, errors="raise")
            if any(pd.api.types.is_bool_dtype(dt) for dt in aligned.dtypes):
                raise FactorAxisIntegrityError(f"Boolean values not allowed in factor {fname!r}")
        data[fname] = np.asarray(aligned.astype(np.float64, copy=False).values, dtype=np.float64).reshape(-1)
    return pd.DataFrame(data)


def fetch_factor_values_guarded(
    get_factor_values_fn: Callable[..., Mapping[str, pd.DataFrame]], stocks: Sequence[str], trade_days: Sequence[Union[date, str]], *,
    factors: Sequence[str] = JQ_FACTOR_COLUMNS_56, max_cells: int = PRODUCTION_MAX_CELLS, max_stock_batch: int = DEFAULT_STOCK_BATCH_SIZE,
    min_stock_batch: int = MIN_STOCK_BATCH_SIZE, min_trade_days: int = MIN_TRADE_DAYS,
    source: str = DEFAULT_SOURCE, data_version: str = DEFAULT_DATA_VERSION,
    stock_listing_bounds: Optional[Mapping[str, Sequence[Any]]] = None,
) -> FactorFetchResult:
    """Fetch 56-factor panel with frozen production window (<=150 stocks, <=193,200 cells), recursive bisection, and 429 pass-through."""
    factor_tuple, stock_tuple, day_tuple = _validate_factors_56(factors), _normalize_stocks(stocks), _normalize_trade_days(trade_days)
    max_cells = _require_pos_int(max_cells, "max_cells", upper=HARD_MAX_CELLS)
    max_stock_batch = _require_pos_int(max_stock_batch, "max_stock_batch")
    min_stock_batch, min_trade_days = _require_pos_int(min_stock_batch, "min_stock_batch"), _require_pos_int(min_trade_days, "min_trade_days")
    if max_cells < len(factor_tuple):
        raise ValueError(f"max_cells ({max_cells}) must be >= {len(factor_tuple)}")
    parsed_bounds = _normalize_listing_bounds(stock_listing_bounds) if stock_listing_bounds is not None else None
    retriable_errors, frames = _retriable_error_types(), []
    api_calls = api_raw_rows = bisections = max_cells_observed = 0

    def _split(req_stocks: Tuple[str, ...], req_days: Tuple[date, ...], *, by_stocks: bool) -> None:
        mid = (len(req_stocks) if by_stocks else len(req_days)) // 2
        if by_stocks:
            _run(req_stocks[:mid], req_days)
            _run(req_stocks[mid:], req_days)
        else:
            _run(req_stocks, req_days[:mid])
            _run(req_stocks, req_days[mid:])

    def _run(req_stocks: Tuple[str, ...], req_days: Tuple[date, ...]) -> None:
        nonlocal api_calls, api_raw_rows, bisections, max_cells_observed
        est_days = _inclusive_span_days(req_days)
        est_cells = len(req_stocks) * est_days * len(factor_tuple)
        if est_cells > max_cells and len(req_days) > 1 and est_days > len(req_days):
            _split(req_stocks, req_days, by_stocks=False)
            return
        if len(req_stocks) > max_stock_batch:
            for start in range(0, len(req_stocks), max_stock_batch):
                _run(req_stocks[start : start + max_stock_batch], req_days)
            return
        if est_cells > max_cells:
            by_stocks = len(req_stocks) > 1 and (len(req_stocks) > min_stock_batch or len(req_days) == 1)
            _split(req_stocks, req_days, by_stocks=by_stocks)
            return
        api_calls += 1
        max_cells_observed = max(max_cells_observed, est_cells)
        try:
            raw = get_factor_values_fn(securities=list(req_stocks), factors=list(factor_tuple), start_date=req_days[0].isoformat(), end_date=req_days[-1].isoformat())
            leaf_df = _validate_and_flatten_batch(raw, req_stocks, req_days, factor_tuple)
        except retriable_errors as exc:
            if is_rate_limit_error(exc) or not is_bisectable_error(exc):
                raise
            if len(req_stocks) > min_stock_batch or len(req_days) > min_trade_days:
                bisections += 1
                date_axis_err = isinstance(exc, FactorAxisIntegrityError) and "date axis" in str(exc).lower()
                by_stocks = len(req_stocks) > min_stock_batch and not (date_axis_err and len(req_days) > min_trade_days)
                _split(req_stocks, req_days, by_stocks=by_stocks)
                return
            raise
        api_raw_rows += len(leaf_df)
        frames.append(leaf_df)

    _run(stock_tuple, day_tuple)
    combined = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    combined["source"], combined["data_version"] = source, data_version
    combined = combined.loc[:, list(FACTOR_DATA_ALL_COLUMNS)].sort_values(["trade_date", "instrument_id"], kind="mergesort").reset_index(drop=True)
    if len(combined) != len(stock_tuple) * len(day_tuple):
        raise FactorAxisIntegrityError(f"Row count mismatch after stitching: {len(combined)} != {len(stock_tuple) * len(day_tuple)}")
    if parsed_bounds is not None:
        keep: List[bool] = []
        for inst, td in zip(combined["instrument_id"], combined["trade_date"]):
            b = parsed_bounds.get(inst)
            keep.append(b is not None and b[0] <= td and (b[1] is None or td <= b[1]))
        combined = combined.loc[keep].reset_index(drop=True)
        if combined.empty:
            raise FactorAxisIntegrityError("No active stock-date rows remain after listing validity filter")
    return FactorFetchResult(combined, api_calls, api_raw_rows, bisections, max_cells_observed)


def write_factor_chunk_artifacts(
    df: pd.DataFrame, parquet_path: Union[Path, str], result_path: Union[Path, str], *,
    chunk_id: str, config_sha256: str, api_calls: int, api_raw_rows: int, bisections: int = 0, max_cells_observed: int = 0,
) -> Dict[str, Any]:
    """Write locked-schema Parquet (NaN->NULL) and sidecar JSON fail-closed within the 4-file remote budget."""
    if df.empty:
        raise ValueError("Cannot write empty factor_data chunk")
    parquet_path, result_path = Path(parquet_path), Path(result_path)
    _assert_targets_absent(parquet_path, result_path)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([
        pa.field("instrument_id", pa.string(), nullable=False), pa.field("trade_date", pa.date32(), nullable=False),
        *(pa.field(col, pa.float64(), nullable=True) for col in JQ_FACTOR_COLUMNS_56),
        pa.field("source", pa.string(), nullable=False), pa.field("data_version", pa.string(), nullable=False),
    ])
    arrays: List[pa.Array] = []
    for col, field in zip(FACTOR_DATA_ALL_COLUMNS, schema):
        arr = pa.array(df[col].tolist(), type=field.type, from_pandas=True)
        if not field.nullable and arr.null_count > 0:
            raise ValueError(f"NULL values not allowed in non-nullable column {col!r}")
        arrays.append(arr)
    table = pa.Table.from_arrays(arrays, schema=schema)
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink)
    pq_bytes = sink.getvalue().to_pybytes()
    sidecar: Dict[str, Any] = {
        "chunk_id": chunk_id, "dataset": FACTOR_DATA_DATASET, "config_sha256": config_sha256,
        "sha256": hashlib.sha256(pq_bytes).hexdigest(), "rows": int(table.num_rows), "api_calls": int(api_calls),
        "api_raw_rows": int(api_raw_rows), "bisections": int(bisections), "max_cells_observed": int(max_cells_observed),
    }
    sidecar_text = json.dumps(sidecar, sort_keys=True, ensure_ascii=False) + "\n"
    created: List[Path] = []
    committed = False
    try:
        with parquet_path.open("xb") as pq_handle:
            created.append(parquet_path)
            pq_handle.write(pq_bytes)
        with result_path.open("x", encoding="utf-8") as res_handle:
            created.append(result_path)
            res_handle.write(sidecar_text)
        committed = True
        return sidecar
    finally:
        if not committed:
            for partial in reversed(created):
                if partial.exists():
                    partial.unlink()


def _resolve_jq_attr(name: str, *, modules: Sequence[str] = ("jqdata", "jqdata.apis")) -> Any:
    loaded = False
    for mod_name in modules:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        loaded = True
        try:
            return getattr(mod, name)
        except AttributeError:
            pass
    if not loaded:
        raise ImportError(f"Unable to import any module from {tuple(modules)!r} for {name!r}")
    raise AttributeError(f"Modules {tuple(modules)!r} have no attribute {name!r}")


def _resolve_jq_defaults() -> Tuple[
    Callable[..., Mapping[str, pd.DataFrame]],
    Callable[[str, str], Sequence[date]],
    Callable[[str, str], Tuple[List[str], Dict[str, Tuple[date, Optional[date]]]]],
]:
    def _gfv(**kw: Any) -> Mapping[str, pd.DataFrame]:
        return _resolve_jq_attr("get_factor_values", modules=("jqfactor", "jqdata", "jqdata.apis"))(**kw)
    def _days(s: str, e: str) -> Sequence[date]:
        return list(_resolve_jq_attr("get_trade_days")(start_date=s, end_date=e))
    def _stocks_with_bounds(s: str, e: str) -> Tuple[List[str], Dict[str, Tuple[date, Optional[date]]]]:
        sec = _resolve_jq_attr("get_all_securities")(types=["stock"], date=None)
        s_d, e_d = _parse_trade_date(s), _parse_trade_date(e)
        starts, ends = pd.to_datetime(sec["start_date"]).dt.date, pd.to_datetime(sec["end_date"], errors="coerce").dt.date
        bounds: Dict[str, Tuple[date, Optional[date]]] = {}
        for code, st, ed in zip(sec.index, starts, ends):
            if pd.isna(st):
                continue
            ed_clean = None if pd.isna(ed) or ed >= date(2100, 1, 1) else ed
            if st <= e_d and (ed_clean is None or ed_clean >= s_d):
                bounds[str(code)] = (st, ed_clean)
        return sorted(bounds), bounds
    return _gfv, _days, _stocks_with_bounds


def run_remote_extraction(
    config_path: Union[Path, str], *, output_parquet: Optional[Union[Path, str]] = None, output_result: Optional[Union[Path, str]] = None,
    get_factor_values_fn: Optional[Callable[..., Mapping[str, pd.DataFrame]]] = None,
    trade_days_fn: Optional[Callable[[str, str], Sequence[Union[date, str]]]] = None,
    active_stocks_fn: Optional[Callable[[str, str], Sequence[str]]] = None,
) -> Dict[str, Any]:
    """Execute one standalone remote factor_data extraction chunk and write verified artifacts."""
    cfg_path = Path(config_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("Extractor config must be a JSON object")
    stem = cfg_path.name[: -len(".config.json")] if cfg_path.name.endswith(".config.json") else cfg_path.stem
    pq_path = Path(output_parquet) if output_parquet is not None else cfg_path.with_name(f"{stem}.parquet")
    res_path = Path(output_result) if output_result is not None else cfg_path.with_name(f"{stem}.result.json")
    _assert_targets_absent(pq_path, res_path)
    chunk_id = str(cfg.get("chunk_id") or "").strip() or stem
    def_gfv, def_days, def_stocks_bounds = _resolve_jq_defaults()
    factors = _validate_factors_56(cfg["factors"] if "factors" in cfg and cfg["factors"] is not None else JQ_FACTOR_COLUMNS_56)
    extra_api_calls = 0
    if "trade_days" in cfg and cfg["trade_days"] is not None:
        trade_days = cfg["trade_days"]
    elif trade_days_fn is not None:
        trade_days = trade_days_fn(str(cfg["start_date"]), str(cfg["end_date"]))
    else:
        trade_days = def_days(str(cfg["start_date"]), str(cfg["end_date"]))
        extra_api_calls += 1
    stock_bounds: Optional[Mapping[str, Sequence[Any]]] = cfg.get("stock_listing_bounds")
    skip_listing_bounds = bool(cfg.get("skip_listing_bounds", False))
    if "stocks" in cfg and cfg["stocks"] is not None:
        stocks = list(_normalize_stocks(cfg["stocks"]))
    elif active_stocks_fn is not None:
        stocks = list(_normalize_stocks(active_stocks_fn(str(cfg["start_date"]), str(cfg["end_date"]))))
    else:
        stocks, auto_bounds = def_stocks_bounds(str(cfg["start_date"]), str(cfg["end_date"]))
        extra_api_calls += 1
        if stock_bounds is None and not skip_listing_bounds:
            stock_bounds = auto_bounds
    if stock_bounds is None and not skip_listing_bounds:
        try:
            _resolve_jq_attr("get_all_securities")
            has_sec_api = True
        except (ImportError, AttributeError):
            has_sec_api = False
        if has_sec_api:
            norm_days = _normalize_trade_days(trade_days)
            bounds_start = str(cfg.get("start_date") or norm_days[0].isoformat())
            bounds_end = str(cfg.get("end_date") or norm_days[-1].isoformat())
            _, stock_bounds = def_stocks_bounds(bounds_start, bounds_end)
            extra_api_calls += 1
    effective_max_cells = min(
        _require_pos_int(cfg.get("max_cells", PRODUCTION_MAX_CELLS), "max_cells", upper=HARD_MAX_CELLS),
        PRODUCTION_MAX_CELLS,
    )
    effective_max_stock_batch = min(
        _require_pos_int(cfg.get("max_stock_batch", DEFAULT_STOCK_BATCH_SIZE), "max_stock_batch"),
        DEFAULT_STOCK_BATCH_SIZE,
    )
    fetched = fetch_factor_values_guarded(
        get_factor_values_fn or def_gfv, stocks=stocks, trade_days=trade_days, factors=factors,
        max_cells=effective_max_cells, max_stock_batch=effective_max_stock_batch,
        min_stock_batch=cfg.get("min_stock_batch", MIN_STOCK_BATCH_SIZE),
        min_trade_days=cfg.get("min_trade_days", MIN_TRADE_DAYS),
        source=str(cfg.get("source", DEFAULT_SOURCE)), data_version=str(cfg.get("data_version", DEFAULT_DATA_VERSION)),
        stock_listing_bounds=stock_bounds,
    )
    return write_factor_chunk_artifacts(
        fetched.dataframe, pq_path, res_path, chunk_id=chunk_id, config_sha256=_canonical_config_sha256(cfg),
        api_calls=fetched.api_calls + extra_api_calls, api_raw_rows=fetched.api_raw_rows, bisections=fetched.bisections, max_cells_observed=fetched.max_cells_observed,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Standalone CLI entry point for JoinQuant Research remote chunk execution."""
    parser = argparse.ArgumentParser(description="Standalone JoinQuant 56-factor gapfill extractor.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-parquet", default=None)
    parser.add_argument("--output-result", default=None)
    args = parser.parse_args(argv)
    print(json.dumps(run_remote_extraction(args.config, output_parquet=args.output_parquet, output_result=args.output_result), sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
