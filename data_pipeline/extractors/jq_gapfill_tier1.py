"""Standalone JoinQuant Tier-1 extractor and local window planner (main 4 reference/universe tables).

Importable locally by tests/orchestrator (``build_tier1_window_configs`` + pure normalizers)
and uploadable verbatim as a self-contained script to JoinQuant Research (stdlib + pandas/numpy/pyarrow/jqdata).
"""
import argparse
from bisect import bisect_left, bisect_right
from collections.abc import Mapping as _MappingABC
from datetime import date, datetime, timedelta
import hashlib
import importlib
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple, Type, Union

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

if TYPE_CHECKING:
    from data_pipeline.extractors.jq_window_orchestrator import WindowConfig

DEFAULT_SOURCE, DEFAULT_DATA_VERSION, DEFAULT_CALENDAR_ID = "jqdata", "v1", "XSHG"
DEFAULT_REMOTE_EXTRACTOR, DEFAULT_MIN_BISECT_DAYS = "jq_gapfill_tier1.py", 31
DELIST_SENTINEL_CUTOFF = date(2100, 1, 1)
SW_2008_LAST_DATE, SW_2021_FIRST_DATE = date(2014, 2, 20), date(2021, 12, 13)

_RATE_LIMIT_KEYWORDS = ("rate limit", "ratelimit", "too many requests", "quota", "429", "频繁", "上限", "限流", "超限")
_RETRIABLE_API_ERRORS = (RuntimeError, ValueError, TypeError, KeyError, LookupError, OSError, TimeoutError)
_INSTRUMENT_RE = re.compile(r"^(\d{6})\.(XSHG|XSHE|XBEJ|BJSE)$")
_ISO_DATE_RE = re.compile(r"^([0-9]{4})-([0-9]{2})-([0-9]{2})(?:[ T]00:00:00(?:\.0+)?)?$")

_PA_TYPES: Dict[str, pa.DataType] = {"s": pa.string(), "d": pa.date32(), "b": pa.bool_()}
_SCHEMA_SPEC: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "ref_security_master": (
        ("instrument_id", "s"), ("display_name", "s"), ("short_name", "s"), ("list_date", "d"), ("delist_date", "d"),
        ("exchange", "s"), ("board", "s"), ("security_type", "s"), ("source", "s"), ("data_version", "s"),
    ),
    "ref_trading_calendar": (
        ("calendar_id", "s"), ("trade_date", "d"), ("is_open", "b"),
        ("prev_trade_date", "d"), ("next_trade_date", "d"), ("source", "s"),
    ),
    "equity_st_status_1d": (
        ("instrument_id", "s"), ("trade_date", "d"), ("is_st", "b"), ("source", "s"), ("data_version", "s"),
    ),
    "equity_industry_membership_1d": (
        ("instrument_id", "s"), ("trade_date", "d"), ("sw_l1_code", "s"), ("sw_l1_name", "s"),
        ("sw_l2_code", "s"), ("sw_l2_name", "s"), ("zjw_code", "s"), ("zjw_name", "s"),
        ("sw_version", "s"), ("source", "s"), ("data_version", "s"),
    ),
}
_ARROW_SCHEMAS: Dict[str, pa.Schema] = {ds: pa.schema([(c, _PA_TYPES[t]) for c, t in cols]) for ds, cols in _SCHEMA_SPEC.items()}
TIER1_COLUMNS: Dict[str, Tuple[str, ...]] = {ds: tuple(c for c, _ in cols) for ds, cols in _SCHEMA_SPEC.items()}
_TASK_PREFIXES: Dict[str, str] = {
    "ref_security_master": "ak_t1_master_", "ref_trading_calendar": "ak_t1_cal_",
    "equity_st_status_1d": "ak_t1_st_", "equity_industry_membership_1d": "ak_t1_ind_",
}


def _parse_optional_date(value: Any) -> Optional[date]:
    if value is None or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return None if pd.isna(value) else value.date()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nat", "none", "null", "nan"}:
        return None
    iso = _ISO_DATE_RE.fullmatch(text)
    if iso is not None:
        return date(int(iso.group(1)), int(iso.group(2)), int(iso.group(3)))
    ts = pd.Timestamp(text)
    return None if pd.isna(ts) else ts.date()


def _parse_required_date(value: Any, *, field: str) -> date:
    parsed = _parse_optional_date(value)
    if parsed is None:
        raise ValueError(f"Missing or invalid {field}: {value!r}")
    return parsed


def _clean_str(value: Any) -> Optional[str]:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    return str(value).strip() or None


def _strict_bool(value: Any, *, field: str) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
        return bool(int(value))
    if isinstance(value, (float, np.floating)) and not np.isnan(value) and float(value) in (0.0, 1.0):
        return bool(int(value))
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"true", "1", "false", "0"}:
            return low in {"true", "1"}
    raise ValueError(f"Invalid boolean value for {field}: {value!r}")


def normalize_instrument_id(raw_code: Any) -> str:
    """Normalize a canonical A-share ``instrument_id`` (mapping ``.BJSE`` to ``.XBEJ``)."""
    text = _clean_str(raw_code)
    match = _INSTRUMENT_RE.fullmatch(text.upper()) if text else None
    if match is None:
        raise ValueError(f"Unsupported instrument_id format: {raw_code!r}")
    digits, suffix = match.group(1), match.group(2)
    return f"{digits}.{'XBEJ' if suffix == 'BJSE' else suffix}"


def infer_exchange(instrument_id: str) -> str:
    """Derive canonical exchange code (``XSHG`` / ``XSHE`` / ``XBEJ``) from ``instrument_id``."""
    return normalize_instrument_id(instrument_id).split(".", 1)[1]


def infer_board(instrument_id: str) -> str:
    """Deterministically map canonical A-share ``instrument_id`` to ``main`` / ``chinext`` / ``star`` / ``bse``."""
    digits, exchange = normalize_instrument_id(instrument_id).split(".", 1)
    if exchange == "XBEJ":
        return "bse"
    if exchange == "XSHG":
        if digits.startswith(("688", "689")):
            return "star"
        if digits.startswith(("600", "601", "603", "605", "900")):
            return "main"
    if exchange == "XSHE":
        if digits.startswith(("300", "301", "302")):
            return "chinext"
        if digits.startswith(("000", "001", "002", "003", "004", "200")):
            return "main"
    raise ValueError(f"Cannot infer A-share board for {instrument_id!r}")


def resolve_sw_version(trade_date: Union[date, str, datetime]) -> str:
    """Resolve Shenwan industry taxonomy version per contract §2.2."""
    td = _parse_required_date(trade_date, field="trade_date")
    return "sw_2008" if td <= SW_2008_LAST_DATE else ("sw_2014" if td < SW_2021_FIRST_DATE else "sw_2021")


def _extract_raw_codes(raw_df: pd.DataFrame) -> List[Any]:
    if "instrument_id" in raw_df.columns:
        return raw_df["instrument_id"].tolist()
    if "code" in raw_df.columns:
        return raw_df["code"].tolist()
    return raw_df.index.tolist()


def _retriable_st_errors() -> Tuple[Type[BaseException], ...]:
    errors: List[Type[BaseException]] = list(_RETRIABLE_API_ERRORS)
    try:
        import jqdata.exceptions as jq_exc  # type: ignore[import-not-found]
    except ImportError:
        jq_exc = None
    if jq_exc is not None:
        for name in ("ParamsError", "UserError", "JQDataError", "JQException"):
            cls = getattr(jq_exc, name, None)
            if isinstance(cls, type) and issubclass(cls, BaseException) and cls not in (Exception, BaseException):
                errors.append(cls)
    try:
        from requests.exceptions import RequestException  # type: ignore[import-untyped]
    except ImportError:
        RequestException = None
    if isinstance(RequestException, type) and issubclass(RequestException, BaseException):
        errors.append(RequestException)
    return tuple(dict.fromkeys(errors))


def normalize_security_master(
    raw_df: pd.DataFrame, *, source: str = DEFAULT_SOURCE, data_version: str = DEFAULT_DATA_VERSION
) -> pd.DataFrame:
    """Normalize ``get_all_securities(['stock'], date=None)`` into ``main.ref_security_master``."""
    if not isinstance(raw_df, pd.DataFrame):
        raise ValueError("raw_df must be a pandas DataFrame")
    if raw_df.empty:
        return pd.DataFrame(columns=list(TIER1_COLUMNS["ref_security_master"]))
    codes = _extract_raw_codes(raw_df)
    disp_col = "display_name" if "display_name" in raw_df.columns else None
    short_col = next((c for c in ("short_name", "name") if c in raw_df.columns), None)
    list_col = next((c for c in ("list_date", "start_date") if c in raw_df.columns), None)
    delist_col = next((c for c in ("delist_date", "end_date") if c in raw_df.columns), None)
    rows, seen = [], set()
    for idx, raw_code in enumerate(codes):
        inst_id = normalize_instrument_id(raw_code)
        if inst_id in seen:
            raise ValueError(f"Duplicate instrument_id in ref_security_master: {inst_id!r}")
        seen.add(inst_id)
        list_d = _parse_optional_date(raw_df.iloc[idx][list_col]) if list_col else None
        raw_delist = _parse_optional_date(raw_df.iloc[idx][delist_col]) if delist_col else None
        delist_d = None if (raw_delist is None or raw_delist >= DELIST_SENTINEL_CUTOFF) else raw_delist
        rows.append((
            inst_id, _clean_str(raw_df.iloc[idx][disp_col]) if disp_col else None,
            _clean_str(raw_df.iloc[idx][short_col]) if short_col else None,
            list_d, delist_d, infer_exchange(inst_id), infer_board(inst_id), "stock", source, data_version,
        ))
    rows.sort(key=lambda r: r[0])
    return pd.DataFrame(rows, columns=list(TIER1_COLUMNS["ref_security_master"]))


def normalize_trading_calendar(
    trade_days: Sequence[Any], *, start_date: Union[date, str] = date(2005, 1, 1),
    end_date: Optional[Union[date, str]] = None, calendar_id: str = DEFAULT_CALENDAR_ID, source: str = DEFAULT_SOURCE,
) -> pd.DataFrame:
    """Build contiguous natural-day ``main.ref_trading_calendar`` with exact open-day neighbors (I2)."""
    all_open = sorted({_parse_required_date(d, field="trade_day") for d in trade_days})
    if not all_open:
        raise ValueError("trade_days must not be empty")
    start_d = _parse_required_date(start_date, field="start_date")
    end_d = _parse_required_date(end_date, field="end_date") if end_date is not None else all_open[-1]
    if start_d > end_d:
        raise ValueError(f"calendar start_date {start_d} > end_date {end_d}")
    open_set, rows, has_open = set(all_open), [], False
    for offset in range((end_d - start_d).days + 1):
        cur = start_d + timedelta(days=offset)
        is_open = cur in open_set
        has_open = has_open or is_open
        prev_idx, next_idx = bisect_left(all_open, cur) - 1, bisect_right(all_open, cur)
        rows.append((
            calendar_id, cur, is_open,
            all_open[prev_idx] if prev_idx >= 0 else None,
            all_open[next_idx] if next_idx < len(all_open) else None, source,
        ))
    if not has_open:
        raise ValueError(f"I2 calendar violation: no open trading days in {start_d}..{end_d}")
    return pd.DataFrame(rows, columns=list(TIER1_COLUMNS["ref_trading_calendar"]))


def active_stocks_in_range(
    master_df: pd.DataFrame, start_date: date, end_date: date
) -> Tuple[List[str], Dict[str, Tuple[date, Optional[date]]]]:
    """Return sorted active stocks (incl. delisted) overlapping ``[start_date, end_date]`` and lifecycle map."""
    lifecycles: Dict[str, Tuple[date, Optional[date]]] = {}
    active: List[str] = []
    for row in master_df.itertuples(index=False):
        inst_id = normalize_instrument_id(row.instrument_id)
        list_d = _parse_required_date(row.list_date, field=f"list_date[{inst_id}]")
        delist_d = _parse_optional_date(row.delist_date)
        lifecycles[inst_id] = (list_d, delist_d)
        if list_d <= end_date and (delist_d is None or delist_d >= start_date):
            active.append(inst_id)
    return sorted(active), lifecycles


def _validate_and_normalize_st_frame(
    raw_df: pd.DataFrame, *, requested_stocks: Sequence[str], start_date: date, end_date: date,
    expected_trade_days: Optional[Sequence[date]], stock_lifecycles: Optional[Mapping[str, Tuple[date, Optional[date]]]],
    source: str, data_version: str,
) -> Tuple[pd.DataFrame, int]:
    if not isinstance(raw_df, pd.DataFrame) or raw_df.empty:
        raise ValueError(f"is_st returned empty or invalid frame for {start_date}..{end_date}")
    norm_cols = [normalize_instrument_id(c) for c in raw_df.columns]
    if len(set(norm_cols)) != len(norm_cols) or set(norm_cols) != set(requested_stocks):
        raise ValueError(f"is_st column axis mismatch for {start_date}..{end_date}")
    norm_dates = [_parse_required_date(d, field="trade_date") for d in raw_df.index]
    if len(set(norm_dates)) != len(norm_dates):
        raise ValueError(f"is_st duplicate dates in {start_date}..{end_date}")
    if expected_trade_days is not None:
        if set(norm_dates) != set(expected_trade_days):
            raise ValueError(f"is_st date axis mismatch for {start_date}..{end_date}")
    elif any(d < start_date or d > end_date for d in norm_dates):
        raise ValueError(f"is_st dates out of range {start_date}..{end_date}")
    rows, values = [], raw_df.values
    for r_idx, td in enumerate(norm_dates):
        for c_idx, inst_id in enumerate(norm_cols):
            if stock_lifecycles is not None:
                list_d, delist_d = stock_lifecycles[inst_id]
                if td < list_d or (delist_d is not None and td > delist_d):
                    continue
            rows.append((inst_id, td, _strict_bool(values[r_idx, c_idx], field=f"is_st[{inst_id},{td}]"), source, data_version))
    rows.sort(key=lambda r: (r[1], r[0]))
    return pd.DataFrame(rows, columns=list(TIER1_COLUMNS["equity_st_status_1d"])), int(raw_df.shape[0] * raw_df.shape[1])


def extract_st_status(
    jq_api: Any, *, stocks: Sequence[str], start_date: Union[date, str], end_date: Union[date, str],
    trade_days: Optional[Sequence[date]] = None, stock_lifecycles: Optional[Mapping[str, Tuple[date, Optional[date]]]] = None,
    source_codes: Optional[Mapping[str, str]] = None, min_bisect_days: int = DEFAULT_MIN_BISECT_DAYS,
    source: str = DEFAULT_SOURCE, data_version: str = DEFAULT_DATA_VERSION,
) -> Tuple[pd.DataFrame, int, int]:
    """Fetch ``equity_st_status_1d`` via ``get_extras('is_st', ...)`` with fail-closed recursive date bisection."""
    start_d, end_d = _parse_required_date(start_date, field="start_date"), _parse_required_date(end_date, field="end_date")
    if start_d > end_d:
        raise ValueError(f"start_date {start_d} > end_date {end_d}")
    if min_bisect_days < 1:
        raise ValueError(f"min_bisect_days must be >= 1: {min_bisect_days!r}")
    src_map = dict(source_codes) if source_codes is not None else {normalize_instrument_id(s): str(s).strip() for s in stocks}
    req_stocks = sorted({normalize_instrument_id(s) for s in stocks})
    if not req_stocks:
        raise ValueError("stocks must not be empty")
    api_stocks = [src_map.get(s, s) for s in req_stocks]
    span_days = sorted(d for d in trade_days if start_d <= d <= end_d) if trade_days is not None else None
    if span_days is not None and not span_days:
        raise ValueError(f"No trading days in {start_d}..{end_d}")
    retriable_errors = _retriable_st_errors()
    api_calls, api_raw_rows = 0, 0

    def _fetch(lo: date, hi: date, sub_days: Optional[List[date]]) -> List[pd.DataFrame]:
        nonlocal api_calls, api_raw_rows
        api_calls += 1
        try:
            raw_df = jq_api.get_extras("is_st", api_stocks, start_date=lo.isoformat(), end_date=hi.isoformat(), df=True)
            norm_df, raw_cells = _validate_and_normalize_st_frame(
                raw_df, requested_stocks=req_stocks, start_date=lo, end_date=hi, expected_trade_days=sub_days,
                stock_lifecycles=stock_lifecycles, source=source, data_version=data_version,
            )
            api_raw_rows += raw_cells
            return [norm_df]
        except retriable_errors as exc:
            if any(kw in str(exc).lower() for kw in _RATE_LIMIT_KEYWORDS) or hi <= lo:
                raise
            mid = lo + timedelta(days=(hi - lo).days // 2)
            if sub_days is None:
                left_days, right_days = None, None
            else:
                if len(sub_days) < 2:
                    raise
                left_days, right_days = [d for d in sub_days if d <= mid], [d for d in sub_days if d > mid]
                if not left_days or not right_days:
                    split = len(sub_days) // 2
                    left_days, right_days, mid = sub_days[:split], sub_days[split:], sub_days[split - 1]
            right_lo = mid + timedelta(days=1)
            if (mid - lo).days + 1 < min_bisect_days or (hi - right_lo).days + 1 < min_bisect_days:
                raise
            return _fetch(lo, mid, left_days) + _fetch(right_lo, hi, right_days)

    parts = [p for p in _fetch(start_d, end_d, span_days) if not p.empty]
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=list(TIER1_COLUMNS["equity_st_status_1d"]))
    if out.duplicated(subset=["instrument_id", "trade_date"]).any():
        raise ValueError("Duplicate (instrument_id, trade_date) after is_st bisection stitch")
    return out.sort_values(["trade_date", "instrument_id"], kind="mergesort").reset_index(drop=True), api_calls, api_raw_rows


def normalize_industry_day(
    raw_map: Mapping[str, Any], trade_date: Union[date, str], *, allowed_stocks: Optional[Set[str]] = None,
    source: str = DEFAULT_SOURCE, data_version: str = DEFAULT_DATA_VERSION,
) -> pd.DataFrame:
    """Normalize one trading day's ``get_industry(stocks, date=d)`` dict with exact ``sw_version``."""
    if not isinstance(raw_map, _MappingABC):
        raise ValueError(f"get_industry returned non-mapping on {trade_date!r}")
    td = _parse_required_date(trade_date, field="trade_date")
    sw_ver, rows, seen = resolve_sw_version(td), [], set()
    for raw_code, payload in raw_map.items():
        inst_id = normalize_instrument_id(raw_code)
        if (allowed_stocks is not None and inst_id not in allowed_stocks) or inst_id in seen:
            raise ValueError(f"Unexpected or duplicate stock {inst_id!r} in get_industry on {td}")
        seen.add(inst_id)
        entry = payload if isinstance(payload, _MappingABC) else {}
        sw1, sw2, zjw = (entry.get(k) if isinstance(entry.get(k), _MappingABC) else {} for k in ("sw_l1", "sw_l2", "zjw"))
        rows.append((
            inst_id, td, _clean_str(sw1.get("industry_code")), _clean_str(sw1.get("industry_name")),
            _clean_str(sw2.get("industry_code")), _clean_str(sw2.get("industry_name")),
            _clean_str(zjw.get("industry_code")), _clean_str(zjw.get("industry_name")), sw_ver, source, data_version,
        ))
    rows.sort(key=lambda r: (r[1], r[0]))
    return pd.DataFrame(rows, columns=list(TIER1_COLUMNS["equity_industry_membership_1d"]))


def extract_industry_membership(
    jq_api: Any, *, trade_days: Sequence[date], stock_lifecycles: Mapping[str, Tuple[date, Optional[date]]],
    source_codes: Optional[Mapping[str, str]] = None, source: str = DEFAULT_SOURCE, data_version: str = DEFAULT_DATA_VERSION,
) -> Tuple[pd.DataFrame, int, int]:
    """Fetch ``equity_industry_membership_1d`` day-by-day over active stocks for one quarter chunk."""
    days = sorted({_parse_required_date(d, field="trade_date") for d in trade_days})
    if not days:
        raise ValueError("trade_days must not be empty for industry extraction")
    api_calls, api_raw_rows, frames = 0, 0, []
    for td in days:
        active = sorted(i for i, (ld, dd) in stock_lifecycles.items() if ld <= td and (dd is None or dd >= td))
        if not active:
            continue
        api_calls += 1
        api_active = [source_codes.get(i, i) if source_codes else i for i in active]
        raw_map = jq_api.get_industry(api_active, date=td.isoformat())
        if not isinstance(raw_map, _MappingABC) or not raw_map:
            raise ValueError(f"get_industry returned empty or invalid payload on {td}")
        api_raw_rows += len(raw_map)
        frames.append(normalize_industry_day(raw_map, td, allowed_stocks=set(active), source=source, data_version=data_version))
    if not frames:
        raise ValueError(f"No industry rows extracted for {days[0]}..{days[-1]}")
    return pd.concat(frames, ignore_index=True).sort_values(["trade_date", "instrument_id"], kind="mergesort").reset_index(drop=True), api_calls, api_raw_rows


def _assert_targets_absent(*paths: Path) -> None:
    """Fail closed if any target output artifact already exists (never overwrite pre-existing files)."""
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite existing output artifact: {path}")


def _write_chunk_artifacts(
    dataset: str, df: pd.DataFrame, *, chunk_id: str, config_sha256: str, parquet_path: Path,
    result_path: Path, api_calls: int, api_raw_rows: int, quarantined_rows: int = 0,
) -> Dict[str, Any]:
    if df.empty:
        raise ValueError(f"Refusing to emit empty chunk {chunk_id!r} for {dataset!r}")
    _assert_targets_absent(parquet_path, result_path)
    table = pa.Table.from_arrays(
        [pa.array(df[col].tolist(), type=_PA_TYPES[typ], from_pandas=True) for col, typ in _SCHEMA_SPEC[dataset]],
        schema=_ARROW_SCHEMAS[dataset],
    )
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink)
    pq_bytes = sink.getvalue().to_pybytes()
    row_count = int(table.num_rows)
    sidecar: Dict[str, Any] = {
        "dataset": dataset, "chunk_id": chunk_id, "config_sha256": config_sha256,
        "sha256": hashlib.sha256(pq_bytes).hexdigest(), "rows": row_count,
        "row_count": row_count, "api_calls": int(api_calls), "api_raw_rows": int(api_raw_rows),
        "quarantined_rows": int(quarantined_rows),
    }
    sidecar_text = json.dumps(sidecar, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.parent.mkdir(parents=True, exist_ok=True)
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


class _JqApiProxy:
    """Resolve JoinQuant APIs across ``jqdata`` with fallback to ``jqdata.apis``."""

    def __init__(self, primary: Any, fallback: Any = None) -> None:
        self._primary, self._fallback = primary, fallback

    def __getattr__(self, name: str) -> Any:
        for mod in (self._primary, self._fallback):
            if mod is not None:
                try:
                    return getattr(mod, name)
                except AttributeError:
                    pass
        raise AttributeError(f"module 'jqdata' (and 'jqdata.apis') has no attribute {name!r}")


def _load_live_jq_api() -> Any:
    import jqdata  # type: ignore[import-not-found]
    try:
        jq_apis: Any = importlib.import_module("jqdata.apis")
    except ImportError:
        jq_apis = None
    return _JqApiProxy(jqdata, jq_apis)


def run_remote_chunk(config_path: Union[str, Path], *, jq_api: Any = None, output_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Execute one Tier-1 chunk config on JoinQuant Research and emit ``.parquet`` + ``.result.json``."""
    cfg_path = Path(config_path)
    cfg_bytes = cfg_path.read_bytes()
    config_sha256, cfg = hashlib.sha256(cfg_bytes).hexdigest(), json.loads(cfg_bytes.decode("utf-8"))
    dataset = str(cfg.get("dataset") or "").strip() if isinstance(cfg, dict) else ""
    if not isinstance(cfg, dict) or dataset not in TIER1_COLUMNS:
        raise ValueError(f"Invalid config or unsupported Tier-1 dataset: {cfg!r}")
    stem = cfg_path.name[:-len(".config.json")] if cfg_path.name.endswith(".config.json") else cfg_path.stem
    chunk_id = str(cfg.get("chunk_id") or stem).strip()
    out_dir = Path(output_dir) if output_dir is not None else cfg_path.parent
    pq_path, res_path = out_dir / f"{stem}.parquet", out_dir / f"{stem}.result.json"
    _assert_targets_absent(pq_path, res_path)
    source, data_version = str(cfg.get("source") or DEFAULT_SOURCE), str(cfg.get("data_version") or DEFAULT_DATA_VERSION)
    api: Any = _load_live_jq_api() if jq_api is None else jq_api

    if dataset == "ref_security_master":
        raw_df = api.get_all_securities(["stock"], date=None)
        df, api_calls, api_raw_rows = normalize_security_master(raw_df, source=source, data_version=data_version), 1, int(len(raw_df))
    elif dataset == "ref_trading_calendar":
        raw_days = api.get_all_trade_days()
        df = normalize_trading_calendar(
            raw_days, start_date=cfg.get("start_date", "2005-01-01"), end_date=cfg.get("end_date"),
            calendar_id=str(cfg.get("calendar_id") or DEFAULT_CALENDAR_ID), source=source,
        )
        api_calls, api_raw_rows = 1, int(len(raw_days))
    else:
        start_d, end_d = _parse_required_date(cfg.get("start_date"), field="start_date"), _parse_required_date(cfg.get("end_date"), field="end_date")
        raw_sec = api.get_all_securities(["stock"], date=None)
        master_df = normalize_security_master(raw_sec, source=source, data_version=data_version)
        source_codes = {normalize_instrument_id(c): str(c).strip() for c in _extract_raw_codes(raw_sec)}
        active, lifecycles = active_stocks_in_range(master_df, start_d, end_d)
        chunk_days = [d for d in sorted({_parse_required_date(x, field="trade_day") for x in api.get_all_trade_days()}) if start_d <= d <= end_d]
        if dataset == "equity_st_status_1d":
            df, calls, api_raw_rows = extract_st_status(
                api, stocks=active, start_date=start_d, end_date=end_d, trade_days=chunk_days,
                stock_lifecycles=lifecycles, source_codes=source_codes,
                min_bisect_days=int(cfg.get("min_bisect_days", DEFAULT_MIN_BISECT_DAYS)),
                source=source, data_version=data_version,
            )
        else:
            df, calls, api_raw_rows = extract_industry_membership(
                api, trade_days=chunk_days, stock_lifecycles=lifecycles, source_codes=source_codes,
                source=source, data_version=data_version,
            )
        api_calls = 2 + calls
    return _write_chunk_artifacts(
        dataset, df, chunk_id=chunk_id, config_sha256=config_sha256,
        parquet_path=pq_path, result_path=res_path,
        api_calls=api_calls, api_raw_rows=api_raw_rows, quarantined_rows=0,
    )


def build_tier1_window_configs(
    work_dir: Union[str, Path], *, start_date: Union[str, date] = "2007-01-04", end_date: Union[str, date] = "2026-12-14",
    calendar_start: Union[str, date] = "2005-01-01", calendar_end: Union[str, date] = "2026-12-31",
    remote_extractor: str = DEFAULT_REMOTE_EXTRACTOR, rolling_notebook: Optional[str] = None,
    protected_remote_names: FrozenSet[str] = frozenset(), source: str = DEFAULT_SOURCE, data_version: str = DEFAULT_DATA_VERSION,
) -> Dict[str, "WindowConfig"]:
    """Build local ``WindowConfig`` plans for all four Tier-1 ``main`` tables."""
    from data_pipeline.extractors.jq_window_orchestrator import ChunkSpec, WindowConfig

    start_d, end_d = _parse_required_date(start_date, field="start_date"), _parse_required_date(end_date, field="end_date")
    cal_s, cal_e = _parse_required_date(calendar_start, field="calendar_start"), _parse_required_date(calendar_end, field="calendar_end")
    if start_d > end_d or cal_s > cal_e:
        raise ValueError("Window start_date must not follow end_date")
    common: Dict[str, Any] = {
        "remote_extractor": remote_extractor, "work_dir": Path(work_dir),
        "rolling_notebook": rolling_notebook, "protected_remote_names": protected_remote_names,
    }
    q_bounds = ((1, 1, 3, 31), (4, 1, 6, 30), (7, 1, 9, 30), (10, 1, 12, 31))
    yearly = [(f"{yr}", max(start_d, date(yr, 1, 1)), min(end_d, date(yr, 12, 31))) for yr in range(start_d.year, end_d.year + 1)]
    quarterly: List[Tuple[str, date, date]] = []
    for yr in range(start_d.year, end_d.year + 1):
        for qi, (sm, sd, em, ed) in enumerate(q_bounds, start=1):
            lo, hi = max(start_d, date(yr, sm, sd)), min(end_d, date(yr, em, ed))
            if lo <= hi:
                quarterly.append((f"{yr}Q{qi}", lo, hi))

    def _mk(ds: str, specs: Sequence[Tuple[str, Dict[str, Any]]]) -> "WindowConfig":
        chunks = tuple(ChunkSpec(cid, {"dataset": ds, "chunk_id": cid, "source": source, **extra}) for cid, extra in specs)
        return WindowConfig(dataset=ds, task_prefix=_TASK_PREFIXES[ds], expected_columns=TIER1_COLUMNS[ds], chunks=chunks, **common)

    return {
        "ref_security_master": _mk("ref_security_master", [("full", {"data_version": data_version})]),
        "ref_trading_calendar": _mk("ref_trading_calendar", [(f"{cal_s.year}_{cal_e.year}", {"start_date": cal_s.isoformat(), "end_date": cal_e.isoformat(), "calendar_id": DEFAULT_CALENDAR_ID})]),
        "equity_st_status_1d": _mk("equity_st_status_1d", [
            (cid, {"start_date": lo.isoformat(), "end_date": hi.isoformat(), "min_bisect_days": DEFAULT_MIN_BISECT_DAYS, "data_version": data_version}) for cid, lo, hi in yearly
        ]),
        "equity_industry_membership_1d": _mk("equity_industry_membership_1d", [
            (cid, {"start_date": lo.isoformat(), "end_date": hi.isoformat(), "data_version": data_version}) for cid, lo, hi in quarterly
        ]),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Remote JoinQuant CLI entry point accepting ``--config <chunk.config.json>``."""
    parser = argparse.ArgumentParser(prog="jq_gapfill_tier1")
    parser.add_argument("config_pos", nargs="?", default=None, help="Path to chunk .config.json")
    parser.add_argument("--config", dest="config_opt", default=None, help="Path to chunk .config.json")
    parser.add_argument("--output-dir", default=None, help="Optional output directory override")
    args = parser.parse_args(argv)
    cfg_arg = args.config_opt or args.config_pos
    if not cfg_arg:
        parser.error("config path is required via --config or positional argument")
    print(json.dumps(run_remote_chunk(cfg_arg, output_dir=args.output_dir), sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
