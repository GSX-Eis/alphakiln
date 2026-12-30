"""Tier 4 macro (alt.macro_indicator_events) Option-A strict-I1 spec, planner, and standalone JoinQuant extractor."""

import argparse, errno, hashlib, importlib, json, os, re, shutil, tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple, Union

try:
    from typing import Protocol  # type: ignore[attr-defined]
except ImportError:  # Python < 3.8 standalone JoinQuant runtime
    Protocol = object  # type: ignore[assignment,misc]

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

try:
    from data_pipeline.extractors.jq_window_orchestrator import ChunkSpec, WindowConfig
    from data_pipeline.loaders.cn_equity_gapfill_specs import DatasetTableSpec, register_table_spec
except ImportError:  # Standalone JoinQuant Research runtime without repo package.
    ChunkSpec = WindowConfig = DatasetTableSpec = register_table_spec = None  # type: ignore[assignment]

MACRO_DATASET, REMOTE_EXTRACTOR_NAME, TASK_PREFIX = "alt.macro_indicator_events", "jq_gapfill_tier4_macro.py", "ak_t4_mac_"
DEFAULT_SOURCE, DEFAULT_DATA_VERSION = "jq_native", "cn_equity_20y_gapfill_v1"
SENTINEL_MIN_PUB_DATE, MAX_ORM_PAGE_SIZE, DEFAULT_PAGE_SIZE = date(1990, 1, 1), 5000, 5000
SHANGHAI_TZ = timezone(timedelta(hours=8))
ALLOWED_MACRO_SOURCE_TABLES: Tuple[str, ...] = ("macro.MAC_LEND_RATE", "macro.MAC_STATS_REPORT_CALENDAR")
QUARANTINED_UNVERSIONED_MONTHLY_TABLES: Tuple[str, ...] = (
    "macro.MAC_CPI_MONTH", "macro.MAC_MONEY_SUPPLY_MONTH", "macro.MAC_FIXED_INVESTMENT",
    "macro.MAC_INDUSTRY_ESTATE_INVEST_MONTH", "macro.MAC_SOCIAL_SCALE_FINANCE_MONTH",
)
_ALLOWED_SET: FrozenSet[str] = frozenset(ALLOWED_MACRO_SOURCE_TABLES)
_QUARANTINED_SET: FrozenSet[str] = frozenset(QUARANTINED_UNVERSIONED_MONTHLY_TABLES)
_TABLE_META: Dict[str, Tuple[date, str]] = {"macro.MAC_LEND_RATE": (date(2005, 1, 1), "lend_rate"), "macro.MAC_STATS_REPORT_CALENDAR": (date(2007, 1, 1), "report_calendar")}
_LEND_RATE_CORE_COLS: FrozenSet[str] = frozenset({"id", "day", "market_id", "term_id", "currency_id", "interest_rate"})
_ISO_DATE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_DATETIME_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d{1,6}))?)?(Z|[+-]\d{2}:?\d{2})?$")
_MACRO_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("indicator_id", "VARCHAR"), ("source_table", "VARCHAR"), ("source_record_id", "BIGINT"),
    ("event_date", "DATE"), ("pub_date", "DATE"), ("announced_at_utc", "TIMESTAMPTZ"),
    ("pub_date_source", "VARCHAR"), ("area_code", "VARCHAR"), ("term_id", "VARCHAR"),
    ("currency_id", "VARCHAR"), ("value", "DOUBLE"), ("yoy", "DOUBLE"), ("mom", "DOUBLE"),
    ("extra_json", "VARCHAR"), ("source", "VARCHAR"), ("data_version", "VARCHAR"),
)
_MACRO_PK: Tuple[str, ...] = ("source_table", "source_record_id", "indicator_id", "pub_date")
_MACRO_SORT: Tuple[str, ...] = ("pub_date", "indicator_id")
_MACRO_NOT_NULL: Tuple[str, ...] = ("event_date", "pub_date_source", "source", "data_version")
_MACRO_CHECKS: Tuple[str, ...] = (
    "pub_date >= DATE '1990-01-01'",
    "pub_date_source IN ('native_day', 'official_calendar')",
    "(pub_date_source != 'official_calendar' OR announced_at_utc IS NOT NULL)",
    "(pub_date_source != 'native_day' OR announced_at_utc IS NULL)",
    "source_table IN ('macro.MAC_LEND_RATE', 'macro.MAC_STATS_REPORT_CALENDAR')",
    "(source_table != 'macro.MAC_LEND_RATE' OR pub_date_source = 'native_day')",
    "(source_table != 'macro.MAC_STATS_REPORT_CALENDAR' OR pub_date_source = 'official_calendar')",
)
_ARROW_TYPES: Dict[str, pa.DataType] = {"VARCHAR": pa.string(), "BIGINT": pa.int64(), "DOUBLE": pa.float64(), "DATE": pa.date32(), "TIMESTAMPTZ": pa.timestamp("us", tz="UTC")}

if DatasetTableSpec is not None:
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _CheckedDatasetTableSpec(DatasetTableSpec):
        check_constraints: Tuple[str, ...] = ()

        def create_table_sql(self, *, table_override: Optional[str] = None) -> str:
            sql = super().create_table_sql(table_override=table_override)
            return sql if not self.check_constraints else f"{sql[:-1]}, {', '.join(f'CHECK ({e})' for e in self.check_constraints)})"

    TIER4_MACRO_TABLE_SPEC: Any = _CheckedDatasetTableSpec(
        dataset=MACRO_DATASET, schema="alt", table="macro_indicator_events", columns=_MACRO_COLUMNS,
        primary_key=_MACRO_PK, sort_keys=_MACRO_SORT, pit_clock_column="pub_date",
        not_null_columns=_MACRO_NOT_NULL, check_constraints=_MACRO_CHECKS,
    )
else:
    TIER4_MACRO_TABLE_SPEC = None


def register_tier4_macro_specs(*, overwrite: bool = False) -> Tuple[Any, ...]:
    """Register ``alt.macro_indicator_events`` into the shared gapfill table registry."""
    if register_table_spec is None or TIER4_MACRO_TABLE_SPEC is None:
        raise RuntimeError("cn_equity_gapfill_specs is unavailable in standalone mode")
    return (register_table_spec(TIER4_MACRO_TABLE_SPEC, overwrite=overwrite),)


class JqTier4MacroBackend(Protocol):
    def query_orm(self, table_name: str, *, date_col: str, start_bound: str, end_bound: str, end_exclusive: bool, last_id: int, page_size: int) -> pd.DataFrame: ...


def _resolve_jq_attr(name: str) -> Any:
    loaded = False
    for mod_name in ("jqdata", "jqdata.apis"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        loaded = True
        if hasattr(mod, name):
            return getattr(mod, name)
    if not loaded:
        raise ImportError(f"Unable to import 'jqdata' or 'jqdata.apis' for {name!r}")
    raise AttributeError(f"module 'jqdata' (and 'jqdata.apis') has no attribute {name!r}")


class _LiveJqMacroBackend:
    def query_orm(self, table_name: str, *, date_col: str, start_bound: str, end_bound: str, end_exclusive: bool, last_id: int, page_size: int) -> pd.DataFrame:
        macro_ns, query_fn = _resolve_jq_attr("macro"), _resolve_jq_attr("query")
        model = getattr(macro_ns, table_name)
        col = getattr(model, date_col)
        upper = (col < end_bound) if end_exclusive else (col <= end_bound)
        return macro_ns.run_query(query_fn(model).filter(col >= start_bound, upper, model.id > last_id).order_by(model.id.asc()).limit(page_size))


class _Stats:
    __slots__ = ("api_calls", "api_raw_rows", "quarantined_rows")

    def __init__(self) -> None:
        self.api_calls = self.api_raw_rows = self.quarantined_rows = 0


def _is_null(val: Any) -> bool:
    return val is None or (not isinstance(val, (list, dict, tuple)) and bool(pd.isna(val)))


def _effective_page_size(page_size: int) -> int:
    if isinstance(page_size, bool) or int(page_size) < 1:
        raise ValueError(f"page_size must be a positive integer: {page_size!r}")
    return min(int(page_size), MAX_ORM_PAGE_SIZE)


def _parse_iso_date(text: str) -> date:
    if _ISO_DATE_RE.fullmatch(text) is None:
        raise ValueError(f"Invalid ISO date string: {text!r}")
    return date(int(text[:4]), int(text[5:7]), int(text[8:10]))


def _parse_date(val: Any) -> Optional[date]:
    if _is_null(val): return None
    if isinstance(val, datetime): return val.date()
    if isinstance(val, date): return val
    text = str(val).strip()
    try: return pd.Timestamp(text).date() if text else None
    except (ValueError, TypeError): return None


def _parse_shanghai_datetime(val: Any) -> Optional[datetime]:
    """Parse explicit timestamp into ``UTC+8``; reject timeless dates fail-closed."""
    if _is_null(val): return None
    if isinstance(val, datetime):
        dt = val.to_pydatetime() if hasattr(val, "to_pydatetime") else val
        return dt.replace(tzinfo=SHANGHAI_TZ) if dt.tzinfo is None else dt.astimezone(SHANGHAI_TZ)
    if isinstance(val, date): return None
    m = _DATETIME_RE.match(str(val).strip())
    if m is None: return None
    yr, mo, dy, hr, mn = (int(m.group(i)) for i in range(1, 6))
    sec, usec, tz_raw = (int(m.group(6)) if m.group(6) else 0), (int(m.group(7).ljust(6, "0")) if m.group(7) else 0), m.group(8)
    if tz_raw is None: tzinfo = SHANGHAI_TZ
    elif tz_raw == "Z": tzinfo = timezone.utc
    else:
        digits = tz_raw[1:].replace(":", "")
        off_h, off_m = int(digits[:2]), int(digits[2:4])
        if off_h > 23 or off_m > 59: return None
        tzinfo = timezone((1 if tz_raw[0] == "+" else -1) * timedelta(hours=off_h, minutes=off_m))
    try: return datetime(yr, mo, dy, hr, mn, sec, usec, tzinfo=tzinfo).astimezone(SHANGHAI_TZ)
    except ValueError: return None


def _parse_str(val: Any) -> Optional[str]:
    return None if _is_null(val) else (str(int(val)) if isinstance(val, float) and val.is_integer() else (str(val).strip() or None))


def _parse_num(val: Any, *, as_int: bool) -> Any:
    if _is_null(val) or isinstance(val, bool): return None
    try:
        if as_int: return int(float(val)) if isinstance(val, str) else int(val)
        f = float(val)
        return None if pd.isna(f) else f
    except (ValueError, TypeError): return None


def _normalize_source_table(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Invalid macro source_table: {raw!r}")
    parts = [p.strip() for p in raw.strip().split(".")]
    if len(parts) == 1: canonical = "macro." + parts[0].upper()
    elif len(parts) == 2 and parts[0].lower() == "macro" and parts[1]: canonical = "macro." + parts[1].upper()
    else: raise ValueError(f"Unsupported macro source_table: {raw!r}")
    if canonical in _QUARANTINED_SET:
        raise ValueError(f"Unversioned monthly macro table {canonical!r} is quarantined fail-closed under Option A (I1)")
    if canonical not in _ALLOWED_SET:
        raise ValueError(f"Unsupported macro source_table: {raw!r}")
    return canonical


def _resolve_requested_tables(cfg: Mapping[str, Any]) -> Tuple[str, ...]:
    has_single, has_multi = cfg.get("source_table") is not None, cfg.get("source_tables") is not None
    if has_single and has_multi: raise ValueError("Specify only one of 'source_table' or 'source_tables'")
    if has_single: return (_normalize_source_table(cfg["source_table"]),)
    if has_multi:
        raw_seq = cfg["source_tables"]
        if isinstance(raw_seq, (str, bytes)) or not raw_seq:
            raise ValueError(f"source_tables must be a non-empty sequence of table names: {raw_seq!r}")
        return tuple(dict.fromkeys(_normalize_source_table(item) for item in raw_seq))
    return ALLOWED_MACRO_SOURCE_TABLES


def _paginate_macro(backend: JqTier4MacroBackend, stats: _Stats, table_name: str, *, date_col: str, start_bound: str, end_bound: str, end_exclusive: bool, page_size: int) -> pd.DataFrame:
    eff_size, pages, last_id = _effective_page_size(page_size), [], 0
    while True:
        page = backend.query_orm(table_name, date_col=date_col, start_bound=start_bound, end_bound=end_bound, end_exclusive=end_exclusive, last_id=last_id, page_size=eff_size)
        stats.api_calls += 1
        if page is None or page.empty: break
        stats.api_raw_rows += len(page)
        pages.append(page)
        if "id" not in page.columns: break
        max_id = _parse_num(page["id"].max(), as_int=True)
        if max_id is not None and max_id <= last_id:
            raise ValueError(f"Non-advancing ORM id cursor on macro.{table_name}: last_id={last_id}, max_id={max_id}")
        if len(page) < eff_size: break
        if max_id is None:
            raise ValueError(f"Non-advancing ORM id cursor on macro.{table_name}: last_id={last_id}, max_id=None")
        last_id = max_id
    return pd.concat(pages, ignore_index=True) if pages else pd.DataFrame()


def _extract_source_rows(tbl: str, backend: JqTier4MacroBackend, start_d: date, end_d: date, page_size: int, src: str, ver: str, stats: _Stats) -> List[Dict[str, Any]]:
    is_lend = tbl == "macro.MAC_LEND_RATE"
    raw = _paginate_macro(
        backend, stats, "MAC_LEND_RATE" if is_lend else "MAC_STATS_REPORT_CALENDAR",
        date_col="day" if is_lend else "report_date",
        start_bound=start_d.isoformat() if is_lend else f"{start_d.isoformat()} 00:00:00",
        end_bound=end_d.isoformat() if is_lend else f"{(end_d + timedelta(days=1)).isoformat()} 00:00:00",
        end_exclusive=not is_lend, page_size=page_size,
    )
    out: List[Dict[str, Any]] = []
    for row in raw.to_dict("records"):
        rid = _parse_num(row.get("id"), as_int=True)
        if is_lend:
            pub_d = _parse_date(row.get("day"))
            if rid is None or pub_d is None or pub_d < SENTINEL_MIN_PUB_DATE:
                stats.quarantined_rows += 1
                continue
            extras = {str(k): (v.strip() if isinstance(v, str) else (v.isoformat() if isinstance(v, (date, datetime)) else (v.item() if hasattr(v, "item") else v))) for k, v in row.items() if k not in _LEND_RATE_CORE_COLS and not _is_null(v) and not (isinstance(v, str) and not v.strip())}
            out.append({"indicator_id": "interest_rate", "source_table": tbl, "source_record_id": rid, "event_date": pub_d, "pub_date": pub_d, "announced_at_utc": None, "pub_date_source": "native_day", "area_code": _parse_str(row.get("market_id")), "term_id": _parse_str(row.get("term_id")), "currency_id": _parse_str(row.get("currency_id")), "value": _parse_num(row.get("interest_rate"), as_int=False), "yoy": None, "mom": None, "extra_json": json.dumps(extras, sort_keys=True, ensure_ascii=False) if extras else None, "source": src, "data_version": ver})
        else:
            shanghai_dt = _parse_shanghai_datetime(row.get("report_date"))
            if rid is None or shanghai_dt is None or shanghai_dt.date() < SENTINEL_MIN_PUB_DATE:
                stats.quarantined_rows += 1
                continue
            pub_d = shanghai_dt.date()
            out.append({"indicator_id": "report_calendar", "source_table": tbl, "source_record_id": rid, "event_date": pub_d, "pub_date": pub_d, "announced_at_utc": shanghai_dt.astimezone(timezone.utc), "pub_date_source": "official_calendar", "area_code": None, "term_id": None, "currency_id": None, "value": None, "yoy": None, "mom": None, "extra_json": json.dumps({"content": _parse_str(row.get("content")), "event_kind": "nbs_scheduled_release_calendar"}, ensure_ascii=False, sort_keys=True), "source": src, "data_version": ver})
    return out


def _rows_to_arrow_table(rows: List[Dict[str, Any]]) -> pa.Table:
    nn_cols, seen_pk = tuple(dict.fromkeys((*_MACRO_PK, *_MACRO_NOT_NULL))), set()
    for row in rows:
        bad = [c for c in nn_cols if row.get(c) is None]
        if bad: raise ValueError(f"NULL mandatory columns {bad} in {MACRO_DATASET}")
        st, pds, pub_d, utc_dt = row["source_table"], row["pub_date_source"], row["pub_date"], row.get("announced_at_utc")
        if st not in _ALLOWED_SET or pub_d < SENTINEL_MIN_PUB_DATE or pds not in ("native_day", "official_calendar"):
            raise ValueError(f"Invalid Option-A macro row invariant ({st!r}, {pds!r}, {pub_d!r}) in {MACRO_DATASET}")
        if (st == "macro.MAC_LEND_RATE" and pds != "native_day") or (st == "macro.MAC_STATS_REPORT_CALENDAR" and pds != "official_calendar"):
            raise ValueError(f"Mismatched source_table/pub_date_source ({st!r}, {pds!r}) in {MACRO_DATASET}")
        if (pds == "official_calendar" and (utc_dt is None or getattr(utc_dt, "tzinfo", None) is None)) or (pds == "native_day" and utc_dt is not None):
            raise ValueError(f"Invalid announced_at_utc for {pds!r} in {MACRO_DATASET}")
        pk = tuple(row[c] for c in _MACRO_PK)
        if pk in seen_pk: raise ValueError(f"Duplicate primary key in {MACRO_DATASET}: {pk!r}")
        seen_pk.add(pk)
    order_cols = tuple(dict.fromkeys((*_MACRO_SORT, *_MACRO_PK)))
    rows_sorted = sorted(rows, key=lambda r: tuple(r[c] for c in order_cols))
    schema = pa.schema([pa.field(col, _ARROW_TYPES[dtype]) for col, dtype in _MACRO_COLUMNS])
    return pa.Table.from_arrays([pa.array([r.get(col) for r in rows_sorted], type=_ARROW_TYPES[dtype]) for col, dtype in _MACRO_COLUMNS], schema=schema)


def extract_chunk(cfg: Mapping[str, Any], *, backend: Optional[JqTier4MacroBackend] = None) -> Tuple[pa.Table, Dict[str, Any]]:
    """Extract, normalize, and PIT-validate one Option-A macro chunk into a typed Arrow table + counters."""
    if str(cfg.get("dataset", MACRO_DATASET)) != MACRO_DATASET:
        raise ValueError(f"Unsupported macro dataset: {cfg.get('dataset')!r}")
    tables = _resolve_requested_tables(cfg)
    start_d, end_d = _parse_iso_date(str(cfg["start_date"])), _parse_iso_date(str(cfg["end_date"]))
    if start_d > end_d: raise ValueError(f"start_date {start_d} > end_date {end_d}")
    page_size = _effective_page_size(int(cfg.get("page_size", DEFAULT_PAGE_SIZE)))
    src, ver = str(cfg.get("source", DEFAULT_SOURCE)), str(cfg.get("data_version", DEFAULT_DATA_VERSION))
    client, stats, rows = backend or _LiveJqMacroBackend(), _Stats(), []
    for tbl in tables:
        rows.extend(_extract_source_rows(tbl, client, start_d, end_d, page_size, src, ver, stats))
    table = _rows_to_arrow_table(rows)
    return table, {"rows": int(table.num_rows), "api_calls": stats.api_calls, "api_raw_rows": stats.api_raw_rows, "quarantined_rows": stats.quarantined_rows}


def _assert_targets_absent(*paths: Path) -> None:
    """Fail closed if any target output artifact already exists (never overwrite pre-existing files)."""
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite existing output artifact: {path}")


def _publish_file_exclusive(src: Path, dst: Path, created: List[Path]) -> None:
    _assert_targets_absent(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(str(src), str(dst))
        created.append(dst)
        return
    except OSError as exc:
        if exc.errno == errno.EEXIST:
            raise FileExistsError(f"Refusing to overwrite existing output artifact: {dst}") from exc
        if exc.errno not in (errno.EXDEV, errno.EPERM, errno.EACCES, getattr(errno, "ENOTSUP", -1), getattr(errno, "EOPNOTSUPP", -1)):
            raise
    with src.open("rb") as src_h, dst.open("xb") as dst_h:
        created.append(dst)
        shutil.copyfileobj(src_h, dst_h, length=1024 * 1024)


def run_remote_chunk(config_path: Union[Path, str], *, backend: Optional[JqTier4MacroBackend] = None) -> Dict[str, Any]:
    """Self-contained JoinQuant remote entry point: write Parquet + ``.result.json`` sidecar fail-closed."""
    cfg_path = Path(config_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    chunk_id, task_prefix = str(cfg["chunk_id"]), str(cfg.get("task_prefix", ""))
    canonical_cfg = json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    out_dir = Path(cfg["output_dir"]) if cfg.get("output_dir") else cfg_path.parent
    pq_path, res_path = out_dir / f"{task_prefix}{chunk_id}.parquet", out_dir / f"{task_prefix}{chunk_id}.result.json"
    _assert_targets_absent(pq_path, res_path)
    table, meta = extract_chunk(cfg, backend=backend)
    _assert_targets_absent(pq_path, res_path)
    stage_dir = Path(tempfile.mkdtemp(prefix="ak_t4m_stage_"))
    stage_pq, stage_res = stage_dir / pq_path.name, stage_dir / res_path.name
    created: List[Path] = []
    committed = False
    try:
        pq.write_table(table, str(stage_pq))
        sidecar = {"dataset": str(cfg.get("dataset", MACRO_DATASET)), "chunk_id": chunk_id, "config_sha256": hashlib.sha256(canonical_cfg).hexdigest(), "sha256": hashlib.sha256(stage_pq.read_bytes()).hexdigest(), "parquet_file": pq_path.name, **meta}
        stage_res.write_text(json.dumps(sidecar, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        _publish_file_exclusive(stage_pq, pq_path, created)
        _publish_file_exclusive(stage_res, res_path, created)
        committed = True
        return sidecar
    finally:
        if not committed:
            for partial in reversed(created):
                if partial.exists():
                    partial.unlink()
        shutil.rmtree(str(stage_dir), ignore_errors=True)


def build_tier4_macro_window_configs(work_dir: Union[Path, str], *, end_date: date = date(2026, 12, 14), source_tables: Optional[Sequence[str]] = None, source: str = DEFAULT_SOURCE, data_version: str = DEFAULT_DATA_VERSION, page_size: int = DEFAULT_PAGE_SIZE) -> Dict[str, Any]:
    """Build yearly ``WindowConfig`` plans for Option-A allowed macro tables; reject quarantined monthly tables."""
    if WindowConfig is None or ChunkSpec is None:
        raise RuntimeError("jq_window_orchestrator is unavailable in standalone mode")
    eff_page_size = _effective_page_size(page_size)
    if source_tables is None: selected = ALLOWED_MACRO_SOURCE_TABLES
    else:
        if isinstance(source_tables, (str, bytes)) or not source_tables:
            raise ValueError(f"source_tables must be a non-empty sequence of table names: {source_tables!r}")
        selected = tuple(dict.fromkeys(_normalize_source_table(t) for t in source_tables))
    exp_cols, chunks = tuple(col for col, _ in _MACRO_COLUMNS), []
    for tbl in selected:
        start_d, slug = _TABLE_META[tbl]
        if start_d <= end_date:
            for yr in range(start_d.year, end_date.year + 1):
                cid, ws, we = f"{slug}_{yr}", max(start_d, date(yr, 1, 1)), min(end_date, date(yr, 12, 31))
                chunks.append(ChunkSpec(cid, {"dataset": MACRO_DATASET, "chunk_id": cid, "task_prefix": TASK_PREFIX, "source_table": tbl, "start_date": ws.isoformat(), "end_date": we.isoformat(), "source": source, "data_version": data_version, "page_size": eff_page_size}, exp_cols))
    return {MACRO_DATASET: WindowConfig(dataset=MACRO_DATASET, task_prefix=TASK_PREFIX, remote_extractor=REMOTE_EXTRACTOR_NAME, work_dir=Path(work_dir), chunks=tuple(chunks), expected_columns=exp_cols)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Standalone remote CLI: ``python3 jq_gapfill_tier4_macro.py --config <chunk.config.json>``."""
    parser = argparse.ArgumentParser(description="Standalone JoinQuant Tier 4 macro chunk extractor (Option A).")
    parser.add_argument("--config", type=Path, required=True)
    print(json.dumps(run_remote_chunk(parser.parse_args(argv).config), ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
