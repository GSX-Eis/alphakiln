"""Dual-mode date-windowed Parquet snapshot exporter for remote execution."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import csv
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
import hashlib
import io
import math
from numbers import Integral
from pathlib import Path
import re
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from tools.remote.backend import ensure_remote_enabled
from tools.remote.contracts import (
    ContractValidationError, SCHEMA_VERSION, SnapshotExporter, SnapshotFileEntry, SnapshotManifest, VALID_SNAPSHOT_MODES,
)
from tools.remote.manifest import (
    atomic_write_bytes, canonical_json_sha256, compute_manifest_content_sha256, sha256_file, write_snapshot_manifest,
)
from utils.price_adjustment import PriceScale, resolve_price_scale

_PRIMARY_DATE_COLS = ("date", "trade_date", "session_date", "session_id", "timestamp_utc", "datetime", "timestamp", "event_ts_utc", "settlement_ts_utc")
_PIT_AVAIL_COLS = (
    "available_at_utc", "pub_date", "ann_date", "available_at", "publish_date",
    "implementation_pub_date", "board_plan_pub_date", "shareholders_plan_pub_date", "report_date", "a_ex_dividend_date",
)
_ALL_DATE_COLS = _PRIMARY_DATE_COLS + _PIT_AVAIL_COLS
_ENTITY_CANDIDATES = ("instrument_id", "stock_code", "symbol", "ts_code", "factor_id")
_MARKET_DB_META_TABLES = frozenset({
    "market_db_profile", "market_db_profile_history", "bar_catalog", "bar_build_log", "bar_quality", "instrument_metadata",
})
_SAFE_TABLE_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_EXPLICIT_TZ_RE = re.compile(r"(?:[Zz]|[+-]\d{2}:?\d{2})$")
_TIMESTAMP_COLS = ("timestamp_utc", "datetime", "timestamp")
_SORT_TS_COLS = frozenset((*_TIMESTAMP_COLS, "event_ts_utc", "settlement_ts_utc", "available_at_utc"))
_UTC_NS_COLS = frozenset({"timestamp_utc", "end_utc", "event_ts_utc", "available_at_utc", "settlement_ts_utc"})
_AUX_NON_BAR_ROLES = frozenset({"funding_rates", "mark_and_index_bars", "orderbook_l2", "pit_events"})
_L2_WIDE_COLS = frozenset({"bid_prices", "bid_sizes", "ask_prices", "ask_sizes"})
_L2_SEQ_COLS = ("sequence", "seq", "update_id")
_CSV_STRING_COLS = (
    "instrument_id", "symbol", "stock_code", "ts_code", "factor_id",
    "source", "data_version", "frequency", "timestamp_utc", "timestamp",
    "session_id", "session_view", "view",
)
_CSV_STRING_DTYPES: dict[str, str] = {col: "string" for col in _CSV_STRING_COLS}


def _validate_window(date_window: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(date_window, Mapping) or [k for k in ("start", "feature_end", "label_end") if k not in date_window]:
        raise ContractValidationError("date_window must be a mapping with start, feature_end, label_end")
    out: dict[str, str] = {}
    parsed: dict[str, date] = {}
    for k in ("start", "feature_end", "label_end"):
        raw = date_window[k]
        if not isinstance(raw, str) or not raw.strip():
            raise ContractValidationError(f"date_window.{k} must be an ISO YYYY-MM-DD string")
        try:
            parsed[k] = date.fromisoformat(raw)
        except ValueError as exc:
            raise ContractValidationError(f"date_window.{k} invalid ISO date: {raw!r}") from exc
        out[k] = raw
    if not (parsed["start"] <= parsed["feature_end"] <= parsed["label_end"]):
        raise ContractValidationError(f"date_window ordering invalid: {out!r}")
    return out


def _parse_single_date(raw: Any, *, timezone_name: str | None = None) -> date:
    if isinstance(raw, date) and not isinstance(raw, datetime):
        return raw
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        raise ContractValidationError("Null date encountered in snapshot date column")
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ContractValidationError("Empty date string encountered in snapshot date column")
        if len(text) == 10 and text[4] == "-" and text[7] == "-":
            return date.fromisoformat(text)
        ts = pd.Timestamp(text)
    else:
        ts = pd.Timestamp(raw)
    if pd.isna(ts):
        raise ContractValidationError(f"Unparseable date value {raw!r}")
    if ts.tzinfo is not None and timezone_name:
        ts = ts.tz_convert(timezone_name)
    return ts.date()


def _series_to_dates(series: pd.Series, *, timezone_name: str | None = None) -> pd.Series:
    if series.empty:
        return pd.Series([], index=series.index, dtype="object")
    if isinstance(series.dtype, pd.DatetimeTZDtype):
        if series.isna().any():
            raise ContractValidationError("Null timestamp encountered in snapshot date column")
        return series.dt.tz_convert(timezone_name or "UTC").dt.date
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        if series.isna().any():
            raise ContractValidationError("Null datetime encountered in snapshot date column")
        return series.dt.date
    out: list[date] = []
    for raw in series:
        try:
            out.append(_parse_single_date(raw, timezone_name=timezone_name))
        except ContractValidationError:
            raise
        except Exception as exc:
            raise ContractValidationError(f"Unparseable date value {raw!r}") from exc
    return pd.Series(out, index=series.index, dtype="object")


def _resolve_table_date_columns(
    tbl: str, columns: Sequence[str], declared: str | Sequence[str] | None, *, is_static: bool,
) -> tuple[str | None, tuple[str, ...]]:
    if is_static:
        return None, ()
    col_set = set(columns)
    if declared is not None:
        decl_cols = (declared,) if isinstance(declared, str) else tuple(declared)
        if not decl_cols or any(c not in col_set for c in decl_cols):
            raise ContractValidationError(f"Declared date column(s) {decl_cols!r} missing from table {tbl!r}")
        extra = tuple(c for c in _PIT_AVAIL_COLS if c in col_set and c not in decl_cols)
        return decl_cols[0], (*decl_cols[1:], *extra)
    primary = next((c for c in _PRIMARY_DATE_COLS if c in col_set), None) or next((c for c in _PIT_AVAIL_COLS if c in col_set), None)
    if primary is None:
        raise ContractValidationError(
            f"Table {tbl!r} has no recognized temporal/PIT column; declare date_columns or static_tables explicitly"
        )
    extra = tuple(c for c in _PIT_AVAIL_COLS if c in col_set and c != primary)
    return primary, extra


def _parse_utc_timestamps(series: pd.Series, *, timezone_name: str | None = None) -> pd.DatetimeIndex:
    if series.empty:
        return pd.DatetimeIndex([], tz="UTC")
    if isinstance(series.dtype, pd.DatetimeTZDtype):
        if series.isna().any():
            raise ContractValidationError("Null timestamp encountered in snapshot date column")
        return pd.DatetimeIndex(series.dt.tz_convert("UTC"))
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        if series.isna().any():
            raise ContractValidationError("Null datetime encountered in snapshot date column")
        return pd.DatetimeIndex(series).tz_localize(timezone_name or "UTC").tz_convert("UTC")
    if series.isna().any():
        raise ContractValidationError("Null timestamp encountered in snapshot date column")
    vals = series.tolist()
    if all(isinstance(v, str) for v in vals):
        stripped = [v.strip() for v in vals]
        if any(not v for v in stripped):
            raise ContractValidationError("Empty timestamp encountered in snapshot date column")
        has_tz = [bool(_EXPLICIT_TZ_RE.search(v)) for v in stripped]
        try:
            if all(has_tz):
                return pd.DatetimeIndex(pd.to_datetime(stripped, format="ISO8601", utc=True, errors="raise"))
            if not any(has_tz):
                try:
                    parsed = pd.to_datetime(stripped, format="ISO8601", errors="raise")
                except ValueError:
                    parsed = pd.to_datetime(stripped, errors="raise")
                if pd.isna(parsed).any():
                    raise ContractValidationError("Null timestamp encountered in snapshot date column")
                idx = pd.DatetimeIndex(parsed)
                return idx.tz_localize(timezone_name or "UTC").tz_convert("UTC") if idx.tz is None else idx.tz_convert("UTC")
        except ContractValidationError:
            raise
        except Exception as exc:
            raise ContractValidationError(f"Unparseable timestamp value in snapshot column: {exc}") from exc
    out: list[pd.Timestamp] = []
    for raw in vals:
        try:
            if isinstance(raw, str) and not raw.strip():
                raise ContractValidationError("Empty timestamp encountered in snapshot date column")
            ts = pd.Timestamp(raw)
            if pd.isna(ts):
                raise ContractValidationError("Null timestamp encountered in snapshot date column")
            out.append(ts.tz_localize(timezone_name or "UTC").tz_convert("UTC") if ts.tzinfo is None else ts.tz_convert("UTC"))
        except ContractValidationError:
            raise
        except Exception as exc:
            raise ContractValidationError(f"Unparseable timestamp value in snapshot column: {exc}") from exc
    return pd.DatetimeIndex(out)


def _row_view_and_freq(
    df: pd.DataFrame, idx_pos: int, *, view_col: str | None, has_freq: bool, calendar_view: str, calendar_freq: Any,
) -> tuple[str, Any]:
    r_view = calendar_view
    if view_col is not None:
        raw_v = df[view_col].iat[idx_pos]
        if raw_v is not None and not pd.isna(raw_v) and str(raw_v).strip():
            r_view = str(raw_v).strip()
    r_freq = calendar_freq
    if has_freq:
        raw_f = df["frequency"].iat[idx_pos]
        if raw_f is not None and not pd.isna(raw_f) and str(raw_f).strip():
            r_freq = str(raw_f).strip()
    return r_view, r_freq


def _row_calendar(calendar: Any, inst: Any) -> Any:
    if not isinstance(calendar, Mapping):
        return calendar
    key = "" if inst is None or (isinstance(inst, float) and math.isnan(inst)) or bool(pd.isna(inst)) else str(inst).strip()
    if key not in calendar:
        raise ContractValidationError(f"Missing calendar for instrument {key!r}")
    return calendar[key]


def _valid_for_cal(valid_sessions: Any, r_cal: Any, d: date | None) -> bool:
    if valid_sessions is None:
        return True
    target = valid_sessions.get(id(r_cal)) if isinstance(valid_sessions, Mapping) else valid_sessions
    return d is not None and target is not None and d in target


def _resolve_session_owner_dates(
    df: pd.DataFrame, ts_series: pd.Series, *, calendar: Any, calendar_view: str, calendar_freq: Any, timezone_name: str | None,
) -> pd.Series:
    is_map = isinstance(calendar, Mapping)
    inst_col = next((c for c in _ENTITY_CANDIDATES if c in df.columns), None) if is_map else None
    if is_map and inst_col is None and not df.empty:
        raise ContractValidationError("Multi-calendar snapshot filtering requires an instrument identifier column")
    parsed_ts = _parse_utc_timestamps(ts_series, timezone_name=timezone_name)
    view_col = "session_view" if "session_view" in df.columns else ("view" if "view" in df.columns else None)
    has_freq = "frequency" in df.columns
    owners: list[date | None] = []
    for idx_pos, ts in enumerate(parsed_ts):
        r_cal = _row_calendar(calendar, df[inst_col].iat[idx_pos] if inst_col is not None else None)
        r_view, r_freq = _row_view_and_freq(df, idx_pos, view_col=view_col, has_freq=has_freq, calendar_view=calendar_view, calendar_freq=calendar_freq)
        try:
            owner = r_cal.session_at(ts, r_view, frequency=r_freq)
            owners.append(date.fromisoformat(owner.session_date) if owner is not None else None)
        except Exception:
            owners.append(None)
    return pd.Series(owners, index=df.index, dtype="object")


_BAR_TABLE_NAMES = frozenset({"bars", "market_bars", "price_data", "price_data_daily"})
_PRICE_BAR_COLS = frozenset({"open", "high", "low", "close"})


def _has_market_bars_coverage(
    source_frames: Mapping[str, pd.DataFrame], *, label_set: frozenset[str], static_set: frozenset[str],
) -> bool:
    for tbl, df in source_frames.items():
        if tbl in label_set or tbl in static_set:
            continue
        bare = tbl.split(".", 1)[-1]
        if tbl in _BAR_TABLE_NAMES or bare in _BAR_TABLE_NAMES:
            return True
        cols = set(df.columns)
        if "close" in cols or _PRICE_BAR_COLS.issubset(cols):
            return True
    return False


def _exact_int_value(v: Any) -> int | None:
    if isinstance(v, (int, np.integer)):
        return int(v)
    fv = float(v)
    return int(fv) if math.isfinite(fv) and fv.is_integer() else None


def _normalize_cropped_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize in-memory temporal DataFrame dtypes solely from logical in-window values."""
    out = df.copy(deep=False)
    out.attrs = dict(df.attrs)
    if out.empty:
        for col in out.columns:
            out[col] = pd.Series([], index=out.index, dtype="object")
        return out
    is_na = lambda v: v is None or (pd.api.types.is_scalar(v) and bool(pd.isna(v)))
    for col in out.columns:
        vals = out[col].tolist()
        if not all(v is None or pd.api.types.is_scalar(v) for v in vals):
            continue
        nn = [v for v in vals if not is_na(v)]
        if not nn:
            out[col] = pd.Series([None] * len(out), index=out.index, dtype="object")
            continue
        has_null = len(nn) < len(vals)
        if all(isinstance(v, (bool, np.bool_)) for v in nn):
            out[col] = pd.Series([pd.NA if is_na(v) else bool(v) for v in vals], index=out.index, dtype=("boolean" if has_null else "bool"))
        elif all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)) for v in nn):
            exact = [_exact_int_value(v) for v in nn]
            if all(x is not None and -(1 << 63) <= x <= (1 << 63) - 1 for x in exact):
                out[col] = pd.Series([pd.NA if is_na(v) else int(v) for v in vals], index=out.index, dtype=("Int64" if has_null else "int64"))
            elif all(x is not None and 0 <= x <= (1 << 64) - 1 for x in exact):
                out[col] = pd.Series([pd.NA if is_na(v) else int(v) for v in vals], index=out.index, dtype=("UInt64" if has_null else "uint64"))
            else:
                out[col] = pd.Series([np.nan if is_na(v) else float(v) for v in vals], index=out.index, dtype="float64")
        elif all(isinstance(v, str) for v in nn):
            out[col] = pd.Series([None if is_na(v) else str(v) for v in vals], index=out.index, dtype="object")
        elif all(isinstance(v, (datetime, pd.Timestamp)) for v in nn):
            tss = [pd.Timestamp(v) for v in nn]
            tzs = {None if t.tz is None else str(t.tz) for t in tss}
            if tzs == {None}:
                out[col] = pd.DatetimeIndex([pd.NaT if is_na(v) else pd.Timestamp(v) for v in vals]).as_unit("ns")
            elif len(tzs) == 1:
                tz_target = "UTC" if next(iter(tzs)) == "UTC" else tss[0].tz
                out[col] = pd.DatetimeIndex([pd.NaT if is_na(v) else pd.Timestamp(v).tz_convert(tz_target) for v in vals]).as_unit("ns")
            else:
                out[col] = pd.DatetimeIndex([pd.NaT if is_na(v) else (pd.Timestamp(v).tz_localize("UTC") if pd.Timestamp(v).tz is None else pd.Timestamp(v).tz_convert("UTC")) for v in vals]).as_unit("ns")
        else:
            out[col] = pd.Series([None if is_na(v) else v for v in vals], index=out.index, dtype="object")
    return out


def _filter_calendar_mask(
    df: pd.DataFrame, primary_dates: pd.Series, *, valid_sessions: Any,
    calendar: Any, calendar_view: str, calendar_freq: Any, timezone_name: str | None = None,
) -> pd.Series:
    mask = pd.Series(True, index=df.index, dtype=bool)
    is_map = isinstance(calendar, Mapping)
    inst_col = next((c for c in _ENTITY_CANDIDATES if c in df.columns), None) if is_map else None
    if valid_sessions is not None and not is_map:
        mask &= primary_dates.isin(valid_sessions)
        if "session_id" in df.columns:
            mask &= _series_to_dates(df["session_id"]).isin(valid_sessions)
    if calendar is not None and (is_map or hasattr(calendar, "session_at")):
        ts_col = next((c for c in _TIMESTAMP_COLS if c in df.columns), None)
        if ts_col is not None and not df.empty:
            parsed_ts = _parse_utc_timestamps(df[ts_col], timezone_name=timezone_name)
            view_col = "session_view" if "session_view" in df.columns else ("view" if "view" in df.columns else None)
            has_freq = "frequency" in df.columns
            sess_dates = _series_to_dates(df["session_id"]) if "session_id" in df.columns else None
            valid_list: list[bool] = []
            for idx_pos, ts in enumerate(parsed_ts):
                r_cal = _row_calendar(calendar, df[inst_col].iat[idx_pos] if inst_col is not None else None)
                r_view, r_freq = _row_view_and_freq(df, idx_pos, view_col=view_col, has_freq=has_freq, calendar_view=calendar_view, calendar_freq=calendar_freq)
                try:
                    owner = r_cal.session_at(ts, r_view, frequency=r_freq)
                    owner_d = date.fromisoformat(owner.session_date) if owner is not None else None
                    ok = owner_d is not None and _valid_for_cal(valid_sessions, r_cal, owner_d)
                    if ok and sess_dates is not None:
                        ok = owner_d == sess_dates.iat[idx_pos]
                except Exception:
                    ok = False
                valid_list.append(ok)
            mask &= pd.Series(valid_list, index=df.index, dtype=bool)
    return mask


def _parse_cutoff_utc(raw: Any, *, field_name: str = "cutoff_utc") -> pd.Timestamp:
    """Parse a timezone-aware timestamp into exact nanosecond UTC (fail-closed on naive/null)."""
    if raw is None or isinstance(raw, bool) or (isinstance(raw, float) and pd.isna(raw)):
        raise ContractValidationError(f"{field_name} must be a timezone-aware UTC timestamp, got {raw!r}")
    if isinstance(raw, str):
        if not (raw := raw.strip()) or not _EXPLICIT_TZ_RE.search(raw):
            raise ContractValidationError(f"{field_name} requires explicit timezone offset or 'Z': {raw!r}")
    elif not isinstance(raw, (datetime, pd.Timestamp)):
        raise ContractValidationError(f"{field_name} must be a timezone-aware timestamp, got {type(raw).__name__}")
    try:
        ts = pd.Timestamp(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ContractValidationError(f"Unparseable {field_name} value {raw!r}: {exc}") from exc
    if pd.isna(ts) or ts.tzinfo is None:
        raise ContractValidationError(f"{field_name} must be timezone-aware, got {raw!r}")
    return ts.tz_convert("UTC").as_unit("ns")


def _parse_strict_utc_ns(series: pd.Series, *, col_name: str = "available_at_utc") -> pd.DatetimeIndex:
    if series.empty:
        return pd.DatetimeIndex([], tz="UTC").as_unit("ns")
    if isinstance(series.dtype, pd.DatetimeTZDtype):
        if series.isna().any():
            raise ContractValidationError(f"Null timestamp in PIT column {col_name!r}")
        return pd.DatetimeIndex(series.dt.tz_convert("UTC")).as_unit("ns")
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        raise ContractValidationError(f"PIT column {col_name!r} must be timezone-aware UTC, got naive {series.dtype}")
    return pd.DatetimeIndex([_parse_cutoff_utc(v, field_name=col_name) for v in series.tolist()], tz="UTC").as_unit("ns")


def _last_session_end_utc(cutoff: date, *, start: date | None = None, calendar: Any = None, calendar_view: str = "ETH") -> tuple[str, pd.Timestamp] | None:
    if calendar is not None and not isinstance(calendar, Mapping) and hasattr(calendar, "sessions") and hasattr(calendar, "session_on"):
        try:
            sess_idx = calendar.sessions((min(start, cutoff) if start else cutoff - timedelta(days=14)).isoformat(), cutoff.isoformat())
        except (KeyError, LookupError, TypeError, ValueError):
            sess_idx = pd.DatetimeIndex([])
        if len(sess_idx) > 0 and (sess_obj := calendar.session_on(last_sid := pd.Timestamp(sess_idx[-1]).strftime("%Y-%m-%d"), calendar_view)) and sess_obj.segments:
            return last_sid, pd.Timestamp(sess_obj.segments[-1][1]).tz_convert("UTC").as_unit("ns")
    return None


def _default_cutoff_utc(cutoff: date, *, start: date | None = None, timezone_name: str | None = None, calendar: Any = None, calendar_view: str = "ETH") -> pd.Timestamp:
    if (hit := _last_session_end_utc(cutoff, start=start, calendar=calendar, calendar_view=calendar_view)) is not None:
        last_sid, seg_end = hit
        try:
            owner = calendar.session_at(seg_end, calendar_view) if hasattr(calendar, "session_at") else None
        except (KeyError, LookupError, TypeError, ValueError):
            owner = None
        return (seg_end - pd.Timedelta(1, unit="ns")) if (owner is not None and owner.session_date != last_sid) else seg_end
    return pd.Timestamp(f"{cutoff.isoformat()}T23:59:59.999999999", tz=timezone_name or "UTC").tz_convert("UTC").as_unit("ns")


def _default_bar_end_utc(cutoff: date, *, start: date | None = None, timezone_name: str | None = None, calendar: Any = None, calendar_view: str = "ETH") -> pd.Timestamp:
    """Upper bound for interval bar completion clocks (half-open session close endpoint)."""
    if (hit := _last_session_end_utc(cutoff, start=start, calendar=calendar, calendar_view=calendar_view)) is not None:
        return hit[1]
    return pd.Timestamp(f"{(cutoff + timedelta(days=1)).isoformat()}T00:00:00", tz=timezone_name or "UTC").tz_convert("UTC").as_unit("ns")


def _resolve_table_cutoffs(cutoff: date, *, start: date, timezone_name: str | None, calendar: Any, calendar_view: str, parsed_cutoff_utc: pd.Timestamp | None, use_explicit: bool) -> tuple[pd.Timestamp, pd.Timestamp]:
    win_pt = _default_cutoff_utc(cutoff, start=start, timezone_name=timezone_name, calendar=calendar, calendar_view=calendar_view)
    win_bar = _default_bar_end_utc(cutoff, start=start, timezone_name=timezone_name, calendar=calendar, calendar_view=calendar_view)
    return (min(parsed_cutoff_utc, win_pt), min(parsed_cutoff_utc, win_bar)) if (use_explicit and parsed_cutoff_utc is not None) else (win_pt, win_bar)


def _validate_l2_input_order(df: pd.DataFrame, ts_ns_arr: np.ndarray, *, wide: bool) -> None:
    """Validate per-instrument L2 timestamp monotonicity and contiguous sequence before export sorting."""
    seq_col = next((c for c in _L2_SEQ_COLS if c in df.columns), None)
    if seq_col is None:
        raise ContractValidationError("orderbook_l2 requires an integer sequence column ('sequence', 'seq', or 'update_id')")
    if df.empty:
        return
    prev_state: dict[str, tuple[int, int]] = {}
    for i in range(len(df)):
        inst, ts_ns, raw_seq = str(df["instrument_id"].iat[i]).strip(), int(ts_ns_arr[i]), df[seq_col].iat[i]
        if raw_seq is None or pd.isna(raw_seq) or isinstance(raw_seq, bool) or not isinstance(raw_seq, Integral):
            raise ContractValidationError(f"orderbook_l2 {inst}: invalid sequence {raw_seq!r}")
        seq = int(raw_seq)
        if (prev := prev_state.get(inst)) is not None:
            if wide or ts_ns != prev[0]:
                if ts_ns <= prev[0]:
                    raise ContractValidationError(f"orderbook_l2 out-of-order or duplicate timestamp for {inst}: {ts_ns} <= {prev[0]}")
                if seq != prev[1] + 1:
                    raise ContractValidationError(f"orderbook_l2 out-of-order or missing sequence for {inst}: {seq} != {prev[1] + 1}")
                prev_state[inst] = (ts_ns, seq)
            elif seq != prev[1]:
                raise ContractValidationError(f"orderbook_l2 conflicting sequence for {inst} at {ts_ns}: {seq} != {prev[1]}")
        else:
            prev_state[inst] = (ts_ns, seq)


def _localize_duckdb_utc_ns(df: pd.DataFrame, desc: Sequence[tuple[Any, ...]]) -> pd.DataFrame:
    """Attach UTC timezone to DuckDB TIMESTAMP_NS columns explicitly named *_utc (preserving 1ns precision)."""
    for row in desc:
        col, sql_type = str(row[0]), str(row[1]).upper()
        if col in _UTC_NS_COLS and sql_type == "TIMESTAMP_NS" and col in df.columns and pd.api.types.is_datetime64_any_dtype(df[col].dtype) and not isinstance(df[col].dtype, pd.DatetimeTZDtype):
            df[col] = pd.DatetimeIndex(df[col]).tz_localize("UTC").as_unit("ns")
    return df


def _pit_cutoff_mask(
    df: pd.DataFrame, pit_cols: Sequence[str], *, cutoff: date, cutoff_utc: pd.Timestamp,
    timezone_name: str | None, table_role: str | None = None,
    bar_end_cutoff_utc: pd.Timestamp | None = None,
) -> pd.Series:
    mask, cutoff_ns = pd.Series(True, index=df.index, dtype=bool), int(cutoff_utc.as_unit("ns").value)
    bar_end_ns = int((bar_end_cutoff_utc or cutoff_utc).as_unit("ns").value)
    avail_limit_ns = bar_end_ns if table_role == "mark_and_index_bars" else cutoff_ns
    for col in pit_cols:
        mask &= pd.Series(_parse_strict_utc_ns(df[col], col_name="available_at_utc").asi8 <= avail_limit_ns, index=df.index, dtype=bool) if col == "available_at_utc" else (_series_to_dates(df[col], timezone_name=timezone_name) <= cutoff)
    if table_role in ("orderbook_l2", "funding_rates", "mark_and_index_bars") and "timestamp_utc" in df.columns:
        mask &= pd.Series(_parse_strict_utc_ns(df["timestamp_utc"], col_name=f"{table_role}.timestamp_utc").asi8 <= cutoff_ns, index=df.index, dtype=bool)
    if table_role == "funding_rates" and "settlement_ts_utc" in df.columns:
        mask &= pd.Series(_parse_strict_utc_ns(df["settlement_ts_utc"], col_name="funding_rates.settlement_ts_utc").asi8 <= cutoff_ns, index=df.index, dtype=bool)
    if table_role == "mark_and_index_bars" and "end_utc" in df.columns:
        mask &= pd.Series(_parse_strict_utc_ns(df["end_utc"], col_name="mark_and_index_bars.end_utc").asi8 <= bar_end_ns, index=df.index, dtype=bool)
    return mask


def _filter_and_sort_frame(
    tbl: str, df: pd.DataFrame, *, start: date, cutoff: date, declared_cols: str | Sequence[str] | None = None,
    is_static: bool = False, valid_sessions: Any = None, timezone_name: str | None = None,
    calendar: Any = None, calendar_view: str = "ETH", calendar_freq: Any = None, normalize_dtypes: bool = False,
    instruments: Sequence[str] | None = None, skip_calendar_filter: bool = False,
    cutoff_utc: pd.Timestamp | None = None, table_role: str | None = None,
    bar_end_cutoff_utc: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, str | None, tuple[str, ...], str | None, str | None]:
    int_cols = tuple(df.attrs.get("_duckdb_int_cols", ())) if skip_calendar_filter else ()
    raw_pre_dates = df.attrs.get("_pre_filtered_session_dates") if skip_calendar_filter else None
    pre_owner_series: pd.Series | None = None
    if raw_pre_dates is not None:
        if len(raw_pre_dates) != len(df):
            raise ContractValidationError(
                f"Pre-filtered session dates length ({len(raw_pre_dates)}) != frame rows ({len(df)}) for table {tbl!r}"
            )
        pre_owner_series = pd.Series(list(raw_pre_dates), index=df.index, dtype="object")
    if instruments is not None and not is_static:
        inst_set = {str(i) for i in instruments}
        inst_col = next((c for c in _ENTITY_CANDIDATES if c in df.columns), None)
        if inst_col is not None:
            allow_null_inst = (table_role == "pit_events") or (tbl == "pit_events")
            keep_inst = (df[inst_col].isna() | df[inst_col].astype(str).isin(inst_set)) if allow_null_inst else df[inst_col].astype(str).isin(inst_set)
            df = df.loc[keep_inst].copy()
            if pre_owner_series is not None:
                pre_owner_series = pre_owner_series.loc[df.index]
    if table_role == "orderbook_l2":
        if "timestamp_utc" not in df.columns or "instrument_id" not in df.columns:
            raise ContractValidationError("orderbook_l2 requires instrument_id and timestamp_utc columns")
        _validate_l2_input_order(df, _parse_strict_utc_ns(df["timestamp_utc"], col_name="orderbook_l2.timestamp_utc").asi8, wide=_L2_WIDE_COLS.issubset(df.columns))
    primary, extra_pit = _resolve_table_date_columns(tbl, list(df.columns), declared_cols, is_static=is_static)
    if primary is None:
        return df.reset_index(drop=True), None, (), None, None

    eff_cutoff_utc = cutoff_utc if cutoff_utc is not None else _default_cutoff_utc(
        cutoff, start=start, timezone_name=timezone_name, calendar=calendar, calendar_view=calendar_view,
    )
    eff_bar_end_utc = bar_end_cutoff_utc if bar_end_cutoff_utc is not None else (
        min(cutoff_utc, _default_bar_end_utc(cutoff, start=start, timezone_name=timezone_name, calendar=calendar, calendar_view=calendar_view))
        if cutoff_utc is not None
        else _default_bar_end_utc(cutoff, start=start, timezone_name=timezone_name, calendar=calendar, calendar_view=calendar_view)
    )
    pit_check_cols = (primary, *extra_pit) if primary == "available_at_utc" else extra_pit
    is_map = isinstance(calendar, Mapping)
    use_session_owner = (
        not skip_calendar_filter
        and primary in _TIMESTAMP_COLS
        and "session_id" not in df.columns
        and calendar is not None
        and (is_map or hasattr(calendar, "session_at"))
    )
    if skip_calendar_filter:
        owner_dates = (
            pre_owner_series
            if pre_owner_series is not None
            else _series_to_dates(df[primary], timezone_name=timezone_name)
        )
        win_mask = owner_dates.notna() & (owner_dates >= start) & (owner_dates <= cutoff)
        in_win = df.loc[win_mask].copy()
        in_win_primary = owner_dates.loc[win_mask]
        mask = _pit_cutoff_mask(in_win, pit_check_cols, cutoff=cutoff, cutoff_utc=eff_cutoff_utc, timezone_name=timezone_name, table_role=table_role, bar_end_cutoff_utc=eff_bar_end_utc)
    elif use_session_owner:
        owner_dates = _resolve_session_owner_dates(
            df, df[primary], calendar=calendar, calendar_view=calendar_view,
            calendar_freq=calendar_freq, timezone_name=timezone_name,
        )
        win_mask = owner_dates.notna() & (owner_dates >= start) & (owner_dates <= cutoff)
        if valid_sessions is not None:
            if is_map:
                inst_col = next((c for c in _ENTITY_CANDIDATES if c in df.columns), None)
                win_mask &= pd.Series([_valid_for_cal(valid_sessions, _row_calendar(calendar, df[inst_col].iat[i] if inst_col else None), owner_dates.iat[i]) for i in range(len(df))], index=df.index, dtype=bool)
            else:
                win_mask &= owner_dates.isin(valid_sessions)
        in_win = df.loc[win_mask].copy()
        in_win_primary = owner_dates.loc[win_mask]
        mask = _pit_cutoff_mask(in_win, pit_check_cols, cutoff=cutoff, cutoff_utc=eff_cutoff_utc, timezone_name=timezone_name, table_role=table_role, bar_end_cutoff_utc=eff_bar_end_utc)
    else:
        primary_dates = _series_to_dates(df[primary], timezone_name=timezone_name)
        win_mask = (primary_dates >= start) & (primary_dates <= cutoff)
        in_win = df.loc[win_mask].copy()
        in_win_primary = primary_dates.loc[win_mask]
        mask = _pit_cutoff_mask(in_win, pit_check_cols, cutoff=cutoff, cutoff_utc=eff_cutoff_utc, timezone_name=timezone_name, table_role=table_role, bar_end_cutoff_utc=eff_bar_end_utc)
        mask &= _filter_calendar_mask(
            in_win, in_win_primary, valid_sessions=valid_sessions, calendar=calendar,
            calendar_view=calendar_view, calendar_freq=calendar_freq, timezone_name=timezone_name,
        )

    all_pit = (primary, *extra_pit)
    filtered = in_win.loc[mask].copy()
    filtered_dates = in_win_primary.loc[mask]
    sort_cols = [
        primary,
        *(c for c in _TIMESTAMP_COLS if c in filtered.columns and c != primary),
        *(c for c in _ENTITY_CANDIDATES if c in filtered.columns and c != primary),
    ]
    if not filtered.empty:
        filtered = filtered.sort_values(
            sort_cols,
            kind="mergesort",
            key=lambda col: (
                pd.Series(_parse_utc_timestamps(col, timezone_name=timezone_name), index=col.index)
                if col.name in _SORT_TS_COLS and not col.isna().any()
                else col
            ),
        )
    filtered = filtered.reset_index(drop=True)
    if normalize_dtypes:
        filtered = _normalize_cropped_frame(filtered)
    elif skip_calendar_filter:
        for col in int_cols:
            if col in filtered.columns and str(filtered[col].dtype) != "int64" and filtered[col].notna().all():
                filtered[col] = filtered[col].astype("int64")
    min_d = min(filtered_dates).isoformat() if not filtered_dates.empty else None
    max_d = max(filtered_dates).isoformat() if not filtered_dates.empty else None
    if max_d is not None and date.fromisoformat(max_d) > cutoff:
        raise ContractValidationError(f"Snapshot leakage guard triggered: {max_d} > {cutoff.isoformat()}")
    if "available_at_utc" in filtered.columns and not filtered.empty:
        avail_guard_utc = eff_bar_end_utc if table_role == "mark_and_index_bars" else eff_cutoff_utc
        max_avail_ns = int(_parse_strict_utc_ns(filtered["available_at_utc"], col_name="available_at_utc").asi8.max())
        if max_avail_ns > int(avail_guard_utc.as_unit("ns").value):
            raise ContractValidationError(
                f"Snapshot PIT leakage guard triggered: available_at_utc {pd.Timestamp(max_avail_ns, tz='UTC').isoformat()} > {avail_guard_utc.isoformat()}"
            )
    return filtered, primary, all_pit, min_d, max_d


def _write_parquet_partition(
    output_dir: Path, table_name: str, df: pd.DataFrame, *, role: str, date_col: str | None,
    pit_columns: tuple[str, ...], min_date: str | None, max_date: str | None,
    cutoff: str, price_scale_str: str, is_static: bool,
) -> tuple[SnapshotFileEntry, dict[str, Any]]:
    safe_dir = _SAFE_TABLE_RE.sub("_", table_name.strip()).strip("._")
    if not safe_dir:
        raise ContractValidationError(f"Invalid snapshot table name: {table_name!r}")
    sink = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), sink, compression="snappy")
    raw_bytes = sink.getvalue().to_pybytes()
    relpath = f"partitions/{safe_dir}/part-{hashlib.sha256(raw_bytes).hexdigest()[:16]}.parquet"
    dest = output_dir / relpath
    atomic_write_bytes(dest, raw_bytes)
    actual_sha = sha256_file(dest)
    entry = SnapshotFileEntry(relpath=relpath, sha256=actual_sha, size_bytes=dest.stat().st_size, role=role, table=table_name)
    meta = {
        "relpath": relpath, "sha256": actual_sha, "role": role, "row_count": int(len(df)),
        "date_column": date_col, "pit_columns": list(pit_columns), "is_static": is_static,
        "min_date": min_date, "max_date": max_date, "cutoff_date": cutoff, "price_scale": price_scale_str,
        "schema": [{"name": str(col), "dtype": str(df[col].dtype)} for col in df.columns],
    }
    return entry, meta


def _read_csv_window_frozen(
    tbl: str, path: Path, *, start: date, cutoff: date, declared_cols: str | Sequence[str] | None,
    is_static: bool, timezone_name: str | None, calendar: Any = None, calendar_view: str = "ETH", calendar_freq: Any = None,
    cutoff_utc: pd.Timestamp | None = None,
) -> pd.DataFrame:
    if is_static:
        return pd.read_csv(path, dtype=_CSV_STRING_DTYPES)
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        raise ContractValidationError(f"Empty CSV snapshot source: {path}")
    header, body = rows[0], rows[1:]
    primary, extra_pit = _resolve_table_date_columns(tbl, header, declared_cols, is_static=False)
    col_idx = {name: i for i, name in enumerate(header)}
    p_idx = col_idx[primary]  # type: ignore[index]
    extra_idxs = [col_idx[c] for c in extra_pit]
    eff_cutoff_ns = int((cutoff_utc or _default_cutoff_utc(cutoff, start=start, timezone_name=timezone_name, calendar=calendar, calendar_view=calendar_view)).as_unit("ns").value)
    is_map = isinstance(calendar, Mapping)
    use_session_owner = (
        calendar is not None
        and (is_map or hasattr(calendar, "session_at"))
        and primary in _TIMESTAMP_COLS
        and "session_id" not in col_idx
    )
    inst_idx = next((col_idx[c] for c in _ENTITY_CANDIDATES if c in col_idx), None) if is_map else None
    if use_session_owner and is_map and inst_idx is None and body:
        raise ContractValidationError("Multi-calendar CSV export requires an instrument identifier column")
    view_idx = col_idx.get("session_view") if "session_view" in col_idx else col_idx.get("view")
    freq_idx = col_idx.get("frequency")
    kept = [header]
    for row in body:
        if len(row) != len(header):
            raise ContractValidationError(f"Malformed CSV row width in {path}")
        if use_session_owner:
            raw_val = row[p_idx].strip()
            if not raw_val:
                raise ContractValidationError(f"Unparseable CSV date in {path}: {row[p_idx]!r}")
            r_cal = _row_calendar(calendar, row[inst_idx] if inst_idx is not None else None)
            r_tz = getattr(r_cal, "timezone", None) or timezone_name or "UTC"
            try:
                ts = pd.Timestamp(raw_val)
                if pd.isna(ts):
                    raise ValueError("NaT")
                ts_utc = ts.tz_localize(r_tz).tz_convert("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
            except Exception as exc:
                raise ContractValidationError(f"Unparseable CSV date in {path}: {row[p_idx]!r}") from exc
            r_view = row[view_idx].strip() if (view_idx is not None and row[view_idx].strip()) else calendar_view
            r_freq = row[freq_idx].strip() if (freq_idx is not None and row[freq_idx].strip()) else calendar_freq
            try:
                owner = r_cal.session_at(ts_utc, r_view, frequency=r_freq)
            except Exception:
                owner = None
            if owner is None:
                continue
            p_date = date.fromisoformat(owner.session_date)
        else:
            try:
                p_date = _parse_single_date(row[p_idx], timezone_name=timezone_name)
            except Exception as exc:
                raise ContractValidationError(f"Unparseable CSV date in {path}: {row[p_idx]!r}") from exc
        if not (start <= p_date <= cutoff) or (primary == "available_at_utc" and int(_parse_cutoff_utc(row[p_idx], field_name="available_at_utc").value) > eff_cutoff_ns):
            continue
        ok = True
        for e_idx in extra_idxs:
            if (int(_parse_cutoff_utc(row[e_idx], field_name="available_at_utc").value) > eff_cutoff_ns) if header[e_idx] == "available_at_utc" else (_parse_single_date(row[e_idx], timezone_name=timezone_name) > cutoff):
                ok = False
                break
        if ok:
            kept.append(row)
    buf = io.StringIO()
    csv.writer(buf).writerows(kept)
    buf.seek(0)
    return pd.read_csv(buf, dtype=_CSV_STRING_DTYPES)


def _load_csv_sources(
    csv_sources: str | Path | Mapping[str, str | Path], *, start: date, feat_d: date, label_d: date,
    label_set: frozenset[str], date_col_map: Mapping[str, str | Sequence[str]],
    static_set: frozenset[str], timezone_name: str | None,
    calendar: Any = None, calendar_view: str = "ETH", calendar_freq: Any = None,
    cutoff_utc: pd.Timestamp | None = None, role_map: Mapping[str, str] | None = None,
) -> dict[str, pd.DataFrame]:
    if isinstance(csv_sources, Mapping):
        items = [(str(name), Path(p)) for name, p in sorted(csv_sources.items())]
    else:
        src = Path(csv_sources)
        if src.is_file():
            items = [(src.stem or "bars", src)]
        elif src.is_dir():
            files = sorted(src.glob("*.csv"))
            if not files:
                raise ContractValidationError(f"No CSV files found in snapshot source directory: {src}")
            items = [(p.stem, p) for p in files]
        else:
            raise ContractValidationError(f"CSV source path does not exist: {src}")
    return {
        tbl: _read_csv_window_frozen(
            tbl, p, start=start, cutoff=(cutoff_d := label_d if tbl in label_set else feat_d),
            declared_cols=date_col_map.get(tbl), is_static=(is_static := tbl in static_set), timezone_name=timezone_name,
            calendar=(None if (tbl_role := (role_map or {}).get(tbl)) in _AUX_NON_BAR_ROLES else calendar),
            calendar_view=calendar_view, calendar_freq=calendar_freq,
            cutoff_utc=_resolve_table_cutoffs(cutoff_d, start=start, timezone_name=timezone_name, calendar=None if is_static else calendar, calendar_view=calendar_view, parsed_cutoff_utc=cutoff_utc, use_explicit=(tbl not in label_set or label_d == feat_d))[1 if tbl_role == "mark_and_index_bars" else 0],
        )
        for tbl, p in items
    }


def _extract_slot_metadata(
    market_slot: Any, *, start: str, bars_end: str, frequency: str | None,
) -> tuple[dict[str, Any], str | None, Any, str, Any]:
    from utils.slots import SlotConfig
    from utils.time_axis import Frequency

    slot = market_slot
    if isinstance(market_slot, (str, Path, SlotConfig)):
        from slots import build_slot_from_config
        slot = build_slot_from_config(market_slot)
    cal = slot.calendar
    bar_feed = getattr(slot, "bar_feed", None)
    view = str(getattr(bar_feed, "view", "ETH"))
    feed_freq = getattr(bar_feed, "frequency", None)
    req_freq = Frequency.parse(frequency) if frequency is not None else feed_freq
    if feed_freq is not None and req_freq is not None and feed_freq.canonical != req_freq.canonical:
        raise ContractValidationError(f"Requested frequency {req_freq.raw!r} conflicts with slot feed {feed_freq.canonical!r}")

    cal.sessions(start, bars_end)
    profile = getattr(slot, "market_db_profile", None)
    meta = {
        "slot_id": slot.slot_id, "slot_config_hash": slot.slot_config_hash, "adjustment_policy": slot.adjustment_policy,
        "calendar_id": getattr(cal, "calendar_id", None), "calendar_hash": cal.calendar_hash,
        "timezone": getattr(cal, "timezone", None), "view": view,
        "frequency": req_freq.canonical if req_freq is not None else None,
    }
    return meta, (profile.profile_hash if profile is not None else None), cal, view, req_freq


def _extract_slot_bars(
    market_slot: Any, *, start: str, bars_end: str, instruments: Sequence[str] | None,
    universe_id: str | None, frequency: str | None,
) -> dict[str, pd.DataFrame]:
    from utils.slots import SlotConfig
    from utils.time_axis import Frequency

    slot = market_slot
    if isinstance(market_slot, (str, Path, SlotConfig)):
        from slots import build_slot_from_config
        slot = build_slot_from_config(market_slot)
    cal = slot.calendar
    bar_feed, universe = getattr(slot, "bar_feed", None), getattr(slot, "universe", None)
    view = str(getattr(bar_feed, "view", "ETH"))
    feed_freq = getattr(bar_feed, "frequency", None)
    req_freq = Frequency.parse(frequency) if frequency is not None else feed_freq
    if feed_freq is not None and req_freq is not None and feed_freq.canonical != req_freq.canonical:
        raise ContractValidationError(f"Requested frequency {req_freq.raw!r} conflicts with slot feed {feed_freq.canonical!r}")

    sessions = cal.sessions(start, bars_end)
    slot_frames: dict[str, pd.DataFrame] = {}
    if bar_feed is not None:
        if not sessions.empty and hasattr(cal, "session_on"):
            first_s = cal.session_on(sessions[0].strftime("%Y-%m-%d"), view)
            last_s = cal.session_on(sessions[-1].strftime("%Y-%m-%d"), view)
            start_utc = first_s.segments[0][0].to_pydatetime() if (first_s and first_s.segments) else pd.Timestamp(start, tz="UTC").to_pydatetime()
            end_utc = last_s.segments[-1][1].to_pydatetime() if (last_s and last_s.segments) else pd.Timestamp(f"{bars_end}T23:59:59.999999Z").to_pydatetime()
        else:
            start_utc = pd.Timestamp(start, tz="UTC").to_pydatetime()
            end_utc = pd.Timestamp(f"{bars_end}T23:59:59.999999Z").to_pydatetime()
        if instruments is not None:
            inst_list = tuple(instruments)
        elif universe_id is not None:
            inst_list = tuple(universe.resolve_universe(universe_id, as_of_utc=end_utc))
        elif getattr(universe, "static", None):
            inst_list = tuple(next(iter(universe.static.values())))
        elif getattr(universe, "specs", None):
            inst_list = tuple(sorted(universe.specs))
        else:
            inst_list = tuple(universe.resolve_universe("default", as_of_utc=end_utc))

        freq_obj = req_freq or Frequency.parse("1d")
        if hasattr(bar_feed, "load"):
            raw_df = bar_feed.load(instruments=inst_list, as_of_utc=end_utc)
            start_ts, end_ts = pd.Timestamp(start_utc), pd.Timestamp(end_utc)
            if "timestamp_utc" in raw_df.columns:
                bars_df = raw_df.loc[raw_df["timestamp_utc"].between(start_ts, end_ts)].copy().reset_index(drop=True)
            else:
                bars_df = raw_df.copy().reset_index(drop=True)
            if not bars_df.empty and hasattr(cal, "session_at"):
                if "session_id" not in bars_df.columns:
                    schedule = getattr(bar_feed, "schedule", None)
                    if freq_obj.kind != "intraday" and schedule is not None and hasattr(schedule, "end_at"):
                        ends = {ts: schedule.end_at(ts) for ts in bars_df["timestamp_utc"].unique()}
                        end_times = pd.to_datetime(bars_df["timestamp_utc"].map(ends), utc=True)
                        days = end_times - pd.Timedelta(1, "ns")
                    else:
                        days = bars_df["timestamp_utc"]
                    owners = []
                    for ts in days:
                        owner = cal.session_at(ts, view)
                        if owner is None:
                            raise ContractValidationError(f"Bar timestamp {ts!r} outside slot calendar sessions")
                        owners.append(owner.session_date)
                    bars_df = bars_df.assign(session_id=pd.Series(owners, index=bars_df.index, dtype=object))
                if freq_obj.kind != "intraday" and hasattr(cal, "bar_grid"):
                    grid = cal.bar_grid(freq_obj, view=view)
                    keys = grid.set_index("session_id").timestamp_utc
                    bars_df = bars_df.assign(timestamp_utc=bars_df.session_id.map(keys))
        elif hasattr(bar_feed, "read_signal_bars"):
            if getattr(slot, "adjustment_policy", None) not in (None, "none") or getattr(bar_feed, "uses_factor_adjusted_pricing", False):
                raise ContractValidationError(
                    f"Slot bar_feed lacks raw load() for non-none adjustment_policy={getattr(slot, 'adjustment_policy', None)!r}"
                )
            bars_df = bar_feed.read_signal_bars(inst_list, freq_obj, start_utc=start_utc, end_utc=end_utc, as_of_utc=end_utc)
        else:
            raise ContractValidationError("Slot bar_feed provides neither load() nor read_signal_bars()")

        if resolve_price_scale(bars_df) is PriceScale.BACKWARD_PIT:
            raise ContractValidationError("Snapshot bar extraction received BACKWARD_PIT adjusted bars; raw unadjusted bars are required")
        slot_frames["bars"] = bars_df
    return slot_frames


def _load_market_db_tables(
    market_db: str | Path, *, tables: Sequence[str] | None, bindings: dict[str, Any] | None,
    expected_profile_yaml: str | Path | None, start: str, cutoff: str, calendar: Any = None,
    instruments: Sequence[str] | None = None, frequency: str | None = None,
    role_map: Mapping[str, str] | None = None,
) -> tuple[dict[str, pd.DataFrame], str, dict[str, Any], Any]:
    from utils.bars.metadata import calendar_name
    from utils.market_db.bindings import open_market_db, resolve_market_db_path
    from utils.market_db.storage import _read_sidecar, market_db_sidecar_path
    from utils.market_db.validation import (
        calendar_key, market_db_calendar_bounds, validate_market_db_calendar, validate_market_db_metadata,
    )
    from utils.session_calendar import SessionCalendar
    from utils.time_axis import Frequency

    with open_market_db(market_db, read_only=True, data_bindings=bindings, expected_profile_yaml=expected_profile_yaml) as (conn, profile, profile_source):
        market_db_calendar_bounds(profile, start, cutoff)
        all_tables = {
            r[0] for r in conn.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema='main' AND table_type='BASE TABLE'"
            ).fetchall()
        }
        inst_list = [str(i) for i in instruments] if instruments is not None else None
        target_tables = list(tables) if tables is not None else sorted(t for t in all_tables if t not in _MARKET_DB_META_TABLES)
        target_table_set = set(target_tables)
        target_freq = Frequency.parse(frequency).canonical if frequency is not None else None

        expected_cal: str | None = None
        if inst_list and "instrument_metadata" in all_tables:
            meta_df = conn.execute(
                f"SELECT * FROM main.instrument_metadata WHERE instrument_id IN ({', '.join('?' for _ in inst_list)})", inst_list
            ).df()
            if not meta_df.empty:
                validate_market_db_metadata(profile, meta_df, calendar_name=calendar_name)
                cals = {calendar_name(row) for row in meta_df.to_dict("records")}
                expected_cal = next(iter(cals)) if len(cals) == 1 else None

        catalog_rows: list[dict[str, Any]] = []
        if "bar_catalog" in all_tables:
            cat_cols = {r[0] for r in conn.execute("DESCRIBE main.bar_catalog").fetchall()}
            sel = "table_name, frequency, calendar_hash, timestamp_semantics, " + (
                "instrument_id" if "instrument_id" in cat_cols else "'*' AS instrument_id"
            )
            for tname, freq, chash, tsem, cinst in conn.execute(f"SELECT DISTINCT {sel} FROM bar_catalog ORDER BY table_name, frequency").fetchall():
                if tname not in target_table_set or (target_freq and freq and Frequency.parse(str(freq)).canonical != target_freq):
                    continue
                if inst_list is not None and cinst not in (None, "*") and str(cinst) not in inst_list:
                    continue
                catalog_rows.append({"table_name": tname, "frequency": freq, "calendar_hash": chash, "timestamp_semantics": tsem})

        resolved_cal = calendar
        if resolved_cal is None:
            key = calendar_key(expected_cal or profile.calendar_id, market_domain=profile.market_domain)
            cov_parts = str(profile.calendar_coverage).split("..")
            if len(cov_parts) != 2 or not cov_parts[0] or not cov_parts[1]:
                raise ContractValidationError(f"Invalid MarketDB profile calendar_coverage: {profile.calendar_coverage!r}")
            try:
                resolved_cal = SessionCalendar(key, cov_parts[0], cov_parts[1], rth_reference_calendar=key)
            except Exception as exc:
                raise ContractValidationError(
                    f"Failed to construct SessionCalendar for MarketDB profile ({key}, {profile.calendar_coverage}): {exc}"
                ) from exc

        cal_id = getattr(resolved_cal, "calendar_id", profile.calendar_id)
        cal_tz = getattr(resolved_cal, "timezone", profile.timezone)
        validate_market_db_calendar(profile, cal_id, cal_tz, expected_calendar=expected_cal)
        for crow in catalog_rows:
            if crow["calendar_hash"] and crow["calendar_hash"] != resolved_cal.calendar_hash:
                raise ContractValidationError(
                    f"bar_catalog calendar_hash mismatch for {crow['table_name']}: {crow['calendar_hash']} != {resolved_cal.calendar_hash}"
                )

        out: dict[str, pd.DataFrame] = {}
        for tbl in target_tables:
            qtbl = tbl.replace('"', '""')
            desc = conn.execute(f'DESCRIBE main."{qtbl}"').fetchall()
            if inst_list is not None:
                col_names = [r[0] for r in desc]
                inst_col = next((c for c in _ENTITY_CANDIDATES if c in col_names), None)
                if inst_col is not None:
                    qcol = inst_col.replace('"', '""')
                    allow_null = (tbl == "pit_events") or ((role_map or {}).get(tbl) == "pit_events")
                    if not inst_list:
                        where_sql = f'"{qcol}" IS NULL' if allow_null else "1 = 0"
                        out[tbl] = _localize_duckdb_utc_ns(conn.execute(f'SELECT * FROM main."{qtbl}" WHERE {where_sql}').df(), desc)
                    else:
                        placeholders = ", ".join("?" for _ in inst_list)
                        null_sql = f'"{qcol}" IS NULL OR ' if allow_null else ""
                        out[tbl] = _localize_duckdb_utc_ns(conn.execute(f'SELECT * FROM main."{qtbl}" WHERE {null_sql}"{qcol}" IN ({placeholders})', inst_list).df(), desc)
                    continue
            out[tbl] = _localize_duckdb_utc_ns(conn.execute(f'SELECT * FROM main."{qtbl}"').df(), desc)
        sidecar_fp: dict[str, int | str] | None = None
        if profile_source == "sidecar":
            sidecar = _read_sidecar(market_db_sidecar_path(resolve_market_db_path(market_db, bindings)))
            sidecar_fp = sidecar[1] if sidecar is not None else None
        cal_hash = getattr(resolved_cal, "calendar_hash", None) or next((c["calendar_hash"] for c in catalog_rows if c["calendar_hash"]), None)
        db_meta = {
            "db_id": profile.db_id, "profile_hash": profile.profile_hash, "profile_source": profile_source,
            "sidecar_fingerprint": sidecar_fp, "market_domain": profile.market_domain, "calendar_id": profile.calendar_id,
            "calendar_hash": cal_hash, "timezone": profile.timezone, "frequencies": list(profile.frequencies),
            "session_views": list(profile.session_views), "bar_catalog": catalog_rows,
            "requested_window": {"start": start, "cutoff": cutoff},
        }
        return out, profile.profile_hash, db_meta, resolved_cal


def _load_private_binding_tables(bindings: dict[str, Any] | None, *, tables: Sequence[str] | None) -> tuple[dict[str, pd.DataFrame], dict[str, Any], str]:
    from utils.data_store import binding_contract, connect_input, table_name as quote_table_name

    contract = binding_contract(bindings)
    if not contract or not contract.get("input_db"):
        raise ContractValidationError("private_bindings mode requires QUANT_DATA_BINDINGS with input_db")
    inputs = contract.get("inputs", {})
    selected = list(tables) if tables is not None else sorted(inputs)
    if not selected:
        raise ContractValidationError("No bound input tables specified in QUANT_DATA_BINDINGS.inputs")
    conn = connect_input(contract["input_db"], bindings=contract)
    try:
        for alias in selected:
            if alias not in inputs:
                raise ContractValidationError(f"Table {alias!r} is not present in QUANT_DATA_BINDINGS.inputs")
        frames = {alias: conn.execute(f"SELECT * FROM {quote_table_name(alias)}").df() for alias in selected}
    finally:
        conn.close()
    return frames, contract, canonical_json_sha256(contract)


def _pit_base_metadata() -> dict[str, Any]:
    from utils.factor_core import cache as factor_cache
    try:
        from backtest_and_analysis.time_series import RESULT_SCHEMA_VERSION
        eval_ver = str(RESULT_SCHEMA_VERSION)
    except Exception:
        eval_ver = "bar_evaluation.v2"
    return {
        "pit_adjustment_semantics": "backward_pit_as_of_t",
        "replay_adjustment_policy": PriceScale.BACKWARD_PIT.value,
        "factor_core_cache": {"schema": 5, "prefix": "factor-v5-", "cache_module_sha256": sha256_file(Path(factor_cache.__file__))},
        "bar_evaluation_schema": eval_ver,
    }


@dataclass
class ParquetSnapshotExporter(SnapshotExporter):
    """Exports general-mode or private-binding Parquet snapshots with strict date cutoffs."""

    def export_snapshot(
        self, output_dir: Path, *, date_window: Mapping[str, str], mode: Literal["general", "private_bindings"] = "general",
        frames: Mapping[str, pd.DataFrame] | None = None, csv_sources: str | Path | Mapping[str, str | Path] | None = None,
        market_db: str | Path | None = None, expected_profile_yaml: str | Path | None = None, market_slot: Any = None,
        market_factor_store: Any = None, bindings: dict[str, Any] | None = None, tables: Sequence[str] | None = None,
        label_tables: Sequence[str] = (), label_shadow_tables: Sequence[str] = (), static_tables: Sequence[str] = (),
        date_columns: Mapping[str, str | Sequence[str]] | None = None,
        instruments: Sequence[str] | None = None, universe_id: str | None = None, frequency: str | None = None,
        calendar: Any = None, calendar_id: str | None = None, calendar_hash: str | None = None,
        calendar_sessions: Iterable[date | str] | None = None, timezone_name: str | None = None,
        view: str | None = None,
        price_scale: PriceScale | str | None = None, snapshot_id: str | None = None, created_at: str | None = None,
        require_remote_enabled: bool = True, extra_pit_metadata: Mapping[str, Any] | None = None,
        allow_slot_bar_feed_fallback: bool = True, pre_filtered_calendar_tables: Sequence[str] = (),
        market_db_profile_hash: str | None = None,
        cutoff_utc: str | datetime | pd.Timestamp | None = None,
        table_roles: Mapping[str, str] | None = None,
    ) -> SnapshotManifest:
        if require_remote_enabled:
            ensure_remote_enabled()
        if mode not in VALID_SNAPSHOT_MODES:
            raise ContractValidationError(f"Invalid snapshot export mode: {mode!r}")
        window = _validate_window(date_window)
        start_d, feat_d, label_d = (date.fromisoformat(window[k]) for k in ("start", "feature_end", "label_end"))
        parsed_cutoff_utc = _parse_cutoff_utc(cutoff_utc, field_name="cutoff_utc") if cutoff_utc is not None else None
        role_map: dict[str, str] = {}
        if table_roles is not None:
            for k, v in table_roles.items():
                if not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip():
                    raise ContractValidationError(f"Invalid table_roles entry ({k!r}: {v!r})")
                role_map[k.strip()] = v.strip()
        label_set, static_set = frozenset(label_tables), frozenset(static_tables)
        date_col_map, out_dir = dict(date_columns or {}), Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        source_frames: dict[str, pd.DataFrame] = {}
        frame_tables: set[str] = set()
        profile_hash: str | None = market_db_profile_hash
        binding_hash: str | None = None
        pre_filtered_set = frozenset(pre_filtered_calendar_tables)
        pit_metadata = _pit_base_metadata()
        explicit_sessions = (
            frozenset(d if isinstance(d, date) and not isinstance(d, datetime) else date.fromisoformat(str(d)[:10]) for d in calendar_sessions)
            if calendar_sessions is not None else None
        )
        cal_obj, cal_view, cal_freq, tz = calendar, (str(view).strip() if view is not None else "ETH"), None, timezone_name
        explicit_scale = (
            (price_scale if isinstance(price_scale, PriceScale) else PriceScale(str(price_scale).strip().lower()))
            if price_scale is not None else None
        )
        mf_plan: Any = None

        if mode == "general":
            if frames:
                for k, v in sorted(frames.items()):
                    name = str(k)
                    source_frames[name] = v
                    frame_tables.add(name)
            bars_end = window["label_end"] if "bars" in label_set else window["feature_end"]
            if market_slot is not None:
                slot_meta, slot_prof, s_cal, s_view, s_freq = _extract_slot_metadata(
                    market_slot, start=window["start"], bars_end=bars_end, frequency=frequency,
                )
                pit_metadata["slot"] = slot_meta
                calendar_id, calendar_hash = calendar_id or slot_meta.get("calendar_id"), calendar_hash or slot_meta.get("calendar_hash")
                tz = tz or slot_meta.get("timezone")
                profile_hash = profile_hash or slot_prof
                cal_obj = cal_obj or s_cal
                if view is None:
                    cal_view = s_view
                cal_freq = cal_freq or s_freq
            db_frames: dict[str, pd.DataFrame] = {}
            if market_db is not None:
                db_frames, db_prof, db_meta, db_cal = _load_market_db_tables(
                    market_db, tables=tables, bindings=bindings, expected_profile_yaml=expected_profile_yaml,
                    start=window["start"], cutoff=window["label_end"], calendar=cal_obj, instruments=instruments,
                    frequency=frequency, role_map=role_map,
                )
                if profile_hash is not None and profile_hash != db_prof:
                    raise ContractValidationError("MarketSlot profile_hash disagrees with MarketDB profile_hash")
                profile_hash, pit_metadata["market_db"] = db_prof, db_meta
                calendar_id = calendar_id or db_meta.get("calendar_id")
                calendar_hash = calendar_hash or db_meta.get("calendar_hash")
                tz = tz or db_meta.get("timezone")
                cal_obj = cal_obj or db_cal
                if view is None and market_slot is None and len(db_meta.get("session_views") or ()) == 1:
                    cal_view = str(db_meta["session_views"][0])
            if cal_obj is not None:
                tz = tz or getattr(cal_obj, "timezone", None)
            if csv_sources is not None:
                source_frames.update(_load_csv_sources(
                    csv_sources, start=start_d, feat_d=feat_d, label_d=label_d, label_set=label_set,
                    date_col_map=date_col_map, static_set=static_set, timezone_name=tz,
                    calendar=cal_obj, calendar_view=cal_view, calendar_freq=cal_freq,
                    cutoff_utc=parsed_cutoff_utc, role_map=role_map,
                ))
            if db_frames:
                source_frames.update(db_frames)
            if allow_slot_bar_feed_fallback and market_slot is not None and not _has_market_bars_coverage(
                source_frames, label_set=label_set, static_set=static_set,
            ):
                slot_frames = _extract_slot_bars(
                    market_slot, start=window["start"], bars_end=bars_end,
                    instruments=instruments, universe_id=universe_id, frequency=frequency,
                )
                for k, v in slot_frames.items():
                    source_frames.setdefault(k, v)
            if market_factor_store is not None:
                from utils.market_factor.store import MarketFactorValueStore
                store = market_factor_store if isinstance(market_factor_store, MarketFactorValueStore) else MarketFactorValueStore(market_factor_store)
                source_frames["market_factor_values"] = store.read_factor_values(session_start=window["start"], session_end=window["feature_end"])
                mf_plan = store.last_read_plan
            if not source_frames:
                raise ContractValidationError("General mode export requires at least one source")
        else:
            source_frames, contract, binding_hash = _load_private_binding_tables(bindings, tables=tables)
            pit_metadata["bound_input_refs"] = contract.get("inputs", {})
            if frames:
                for k, v in sorted(frames.items()):
                    name = str(k)
                    source_frames[name] = v
                    frame_tables.add(name)

        added_shadows: list[str] = []
        for raw_tbl in dict.fromkeys(str(t) for t in label_shadow_tables):
            if raw_tbl not in source_frames:
                raise ContractValidationError(f"label_shadow_tables entry missing from snapshot source frames: {raw_tbl!r}")
            if raw_tbl in label_set or raw_tbl in static_set:
                raise ContractValidationError(f"label_shadow_tables entry cannot also be in label_tables or static_tables: {raw_tbl!r}")
            shadow_name = f"{raw_tbl}__label"
            if shadow_name in source_frames:
                raise ContractValidationError(f"label_shadow_tables conflicts with existing table: {shadow_name!r}")
            source_frames[shadow_name] = source_frames[raw_tbl]
            added_shadows.append(shadow_name)
            if raw_tbl in frame_tables:
                frame_tables.add(shadow_name)
            if raw_tbl in date_col_map and shadow_name not in date_col_map:
                date_col_map[shadow_name] = date_col_map[raw_tbl]
        if added_shadows:
            label_set = label_set | frozenset(added_shadows)

        feat_sessions: Any = explicit_sessions
        label_sessions: Any = explicit_sessions
        if cal_obj is not None:
            if isinstance(cal_obj, Mapping):
                cal_map_meta = {
                    str(inst): {"calendar_id": getattr(c, "calendar_id", None), "calendar_hash": getattr(c, "calendar_hash", None), "timezone": getattr(c, "timezone", None)}
                    for inst, c in sorted(cal_obj.items(), key=lambda kv: str(kv[0]))
                }
                pit_metadata["calendar_by_instrument"] = cal_map_meta
                calendar_id = calendar_id or "multi_calendar"
                calendar_hash = calendar_hash or canonical_json_sha256(cal_map_meta)
                if explicit_sessions is None:
                    feat_sessions = {id(c): frozenset(pd.Timestamp(ts).date() for ts in c.sessions(window["start"], window["feature_end"])) for c in cal_obj.values()}
                    label_sessions = {id(c): frozenset(pd.Timestamp(ts).date() for ts in c.sessions(window["start"], window["label_end"])) for c in cal_obj.values()}
            else:
                calendar_id = calendar_id or getattr(cal_obj, "calendar_id", None)
                calendar_hash = calendar_hash or getattr(cal_obj, "calendar_hash", None)
                tz = tz or getattr(cal_obj, "timezone", None)
                if explicit_sessions is None and hasattr(cal_obj, "sessions"):
                    feat_sessions = frozenset(pd.Timestamp(ts).date() for ts in cal_obj.sessions(window["start"], window["feature_end"]))
                    label_sessions = frozenset(pd.Timestamp(ts).date() for ts in cal_obj.sessions(window["start"], window["label_end"]))

        entries, table_metas, table_scales = [], {}, {}
        for tbl in sorted(source_frames):
            df = source_frames[tbl]
            tagged_scale = resolve_price_scale(df)
            if explicit_scale is not None and tagged_scale is not None and tagged_scale != explicit_scale:
                raise ContractValidationError(
                    f"PriceScale conflict for table {tbl!r}: tagged {tagged_scale.value!r} != explicit {explicit_scale.value!r}"
                )
            tbl_scale = (tagged_scale or explicit_scale or PriceScale.RAW).value
            table_scales[tbl] = tbl_scale
            is_label, is_static = tbl in label_set, tbl in static_set
            cutoff_d = label_d if is_label else feat_d
            tbl_sessions = None if is_static else (label_sessions if is_label else feat_sessions)
            tbl_role = role_map.get(tbl, "label" if is_label else ("static" if is_static else "data"))
            is_aux_role = tbl_role in _AUX_NON_BAR_ROLES
            skip_cal = tbl in pre_filtered_set or is_aux_role
            tbl_cutoff_utc, tbl_bar_end_utc = _resolve_table_cutoffs(
                cutoff_d, start=start_d, timezone_name=tz, calendar=None if is_static else cal_obj,
                calendar_view=cal_view, parsed_cutoff_utc=parsed_cutoff_utc, use_explicit=(not is_label or label_d == feat_d),
            )
            filtered, pcol, all_pit, min_d, max_d = _filter_and_sort_frame(
                tbl, df, start=start_d, cutoff=cutoff_d, declared_cols=date_col_map.get(tbl), is_static=is_static,
                valid_sessions=None if skip_cal else tbl_sessions, timezone_name=tz,
                calendar=None if (is_static or skip_cal) else cal_obj, calendar_view=cal_view, calendar_freq=cal_freq,
                normalize_dtypes=(tbl in frame_tables and (not skip_cal or is_aux_role)), instruments=instruments,
                skip_calendar_filter=skip_cal, cutoff_utc=tbl_cutoff_utc, table_role=tbl_role,
                bar_end_cutoff_utc=tbl_bar_end_utc,
            )
            if tbl == "market_factor_values" and market_factor_store is not None:
                id_cnt = (
                    int(filtered["factor_identity_hash"].nunique())
                    if (not filtered.empty and "factor_identity_hash" in filtered.columns) else 0
                )
                pit_metadata["market_factor_store"] = {
                    "identities_count": id_cnt,
                    "shard_count": (int(len(mf_plan.shard_paths)) if (mf_plan is not None and not filtered.empty) else 0),
                }
            entry, tmeta = _write_parquet_partition(
                out_dir, tbl, filtered, role=tbl_role,
                date_col=pcol, pit_columns=all_pit, min_date=min_d, max_date=max_d,
                cutoff=cutoff_d.isoformat(), price_scale_str=tbl_scale, is_static=is_static,
            )
            if parsed_cutoff_utc is not None and (not is_label or label_d == feat_d):
                tmeta["cutoff_utc"] = parsed_cutoff_utc.isoformat()
            entries.append(entry)
            table_metas[tbl] = tmeta

        distinct_scales = set(table_scales.values())
        pit_metadata["table_price_scales"] = table_scales
        pit_metadata["price_scale"] = next(iter(distinct_scales)) if len(distinct_scales) == 1 else "mixed"
        if parsed_cutoff_utc is not None:
            pit_metadata["cutoff_utc"] = parsed_cutoff_utc.isoformat()
        for k, v in (("calendar_id", calendar_id), ("calendar_hash", calendar_hash), ("timezone", tz)):
            if v is not None:
                pit_metadata[k] = v
        if extra_pit_metadata:
            pit_metadata.update(dict(extra_pit_metadata))

        seed = canonical_json_sha256({
            "mode": mode, "files": [e.to_dict() for e in entries], "tables": table_metas, "market_db_profile_hash": profile_hash,
            "binding_hash": binding_hash, "date_window": window, "pit_metadata": pit_metadata, "schema_version": SCHEMA_VERSION,
        })
        draft = SnapshotManifest(
            mode=mode, snapshot_id=snapshot_id or f"snap-{seed[:16]}", content_sha256="0" * 64, files=tuple(entries),
            tables=table_metas, market_db_profile_hash=profile_hash, binding_hash=binding_hash, date_window=window,
            pit_metadata=pit_metadata, schema_version=SCHEMA_VERSION, created_at=created_at,
        )
        manifest = replace(draft, content_sha256=compute_manifest_content_sha256(draft))
        write_snapshot_manifest(out_dir / "manifest.json", manifest)
        return manifest


def export_snapshot(output_dir: Path, *, date_window: Mapping[str, str], **kwargs: Any) -> SnapshotManifest:
    """Export a date-windowed Parquet snapshot and atomic manifest.json."""
    return ParquetSnapshotExporter().export_snapshot(output_dir, date_window=date_window, **kwargs)
