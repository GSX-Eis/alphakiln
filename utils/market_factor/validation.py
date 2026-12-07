"""Batch schema, value and calendar validation helpers for market factor writes."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype

from utils.contracts.bar_contracts import DuplicateKeyError
from utils.session_calendar import SessionCalendar, TradingCalendar
from utils.slots import CalendarSlot
from utils.slots.contracts import implements_slot_protocol
from utils.time_axis import Frequency

from .schema import (
    TABLE_COLUMNS,
    VALID_VIEWS,
    _validate_session_date_str,
    canonical_float_bits,
    validate_factor_id,
    validate_sha256_hex,
)


def _validate_utc_series(series: pd.Series, name: str) -> pd.Series:
    if not isinstance(series.dtype, pd.DatetimeTZDtype):
        raise ValueError(f"{name} must be timezone-aware UTC datetime64, got {series.dtype}")
    tz_str = str(series.dt.tz)
    if tz_str not in ("UTC", "Etc/UTC"):
        raise ValueError(f"{name} must have UTC timezone, got {tz_str!r}")
    if series.isna().any():
        raise ValueError(f"{name} must not contain NaT")
    if tz_str == "UTC" and series.dtype.unit == "ns":
        return series
    return pd.to_datetime(series, utc=True).dt.as_unit("ns")


def _validate_text_series(series: pd.Series, name: str) -> bool:
    """Validate non-empty string values; return True if all entries are identical."""
    if series.empty:
        return False
    if series.isna().any():
        raise ValueError(f"{name} must not contain null/NA values")
    if series.dtype == object:
        arr = series.to_numpy(copy=False)
        first = arr[0]
        if isinstance(first, str) and first.strip() and bool((arr == first).all()):
            return True
    uniq = series.unique()
    for val in uniq:
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{name} must contain non-empty strings, got {val!r}")
    return len(uniq) == 1


def _is_builtin_session_calendar(cal: object) -> bool:
    return (
        type(cal) in (SessionCalendar, TradingCalendar)
        and type(cal).session_at is SessionCalendar.session_at
        and type(cal).bar_grid is SessionCalendar.bar_grid
        and type(cal).calendar_hash is SessionCalendar.calendar_hash
    )


def _unwrap_session_calendar(cal: CalendarSlot) -> SessionCalendar | None:
    if _is_builtin_session_calendar(cal):
        return cal  # type: ignore[return-value]
    if (
        getattr(type(cal), "__module__", "") == "utils.factor_core.slot_binding"
        and type(cal).__name__ == "AShareFactorCalendar"
    ):
        default_cal = getattr(cal, "default", None)
        if _is_builtin_session_calendar(default_cal):
            return default_cal
    return None


def _raise_session_mismatch(
    cal: CalendarSlot, inst: Any, ts: pd.Timestamp, sid: str, session_view: str, frequency: Frequency | None,
) -> None:
    owner = cal.session_at(ts, session_view, frequency=frequency)
    if owner is None or owner.session_date != sid:
        raise ValueError(
            f"session_id mismatch for {inst!r} at {ts} ({session_view}): "
            f"calendar says {None if owner is None else owner.session_date!r}, got {sid!r}"
        )


def _interval_match(
    opens_ns: np.ndarray, closes_ns: np.ndarray, labels: np.ndarray, ts_ns: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not len(opens_ns):
        n = len(ts_ns)
        return np.full(n, -1, dtype=np.int64), np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    pos = np.searchsorted(opens_ns, ts_ns, side="right") - 1
    safe_pos = np.maximum(pos, 0)
    owned = (pos >= 0) & (ts_ns < closes_ns[safe_pos])
    return safe_pos, owned, labels[safe_pos]


def _validate_session_calendar_pairs(
    base_cal: SessionCalendar, pairs: pd.DataFrame, session_view: str, frequency: Frequency | None,
) -> pd.DataFrame | None:
    """Vectorized validation for SessionCalendar; returns failing pairs or None to fall back."""
    base_cal._view(session_view)
    parsed_freq = None if frequency is None else (
        frequency if isinstance(frequency, Frequency) else Frequency.parse(frequency)
    )
    if parsed_freq is not None and not parsed_freq.is_valid:
        raise ValueError(f"Invalid frequency: {parsed_freq.raw!r}")

    if parsed_freq is not None and parsed_freq.kind in ("session", "week"):
        try:
            grid = base_cal.bar_grid(parsed_freq, view=session_view)
        except ValueError:
            return None
        valid_map = dict(zip(
            pd.DatetimeIndex(grid["timestamp_utc"], tz="UTC").as_unit("ns").asi8.tolist(),
            grid["session_id"].astype(str).tolist(),
        ))
        pair_ts_ns = pd.DatetimeIndex(pairs["timestamp_utc"], tz="UTC").as_unit("ns").asi8.tolist()
        valid_mask = np.array(
            [valid_map.get(ts_val) == sid_val for ts_val, sid_val in zip(pair_ts_ns, pairs["session_id"].tolist())],
            dtype=bool,
        )
        return pairs.loc[~valid_mask]

    ts_index = pd.DatetimeIndex(pairs["timestamp_utc"], tz="UTC").as_unit("ns")
    ts_ns = ts_index.asi8
    sids_arr = pairs["session_id"].to_numpy(dtype=object)
    opens_eth, closes_eth, labels_eth, covered_eth = base_cal._eth_session_index
    safe_eth, owned_eth, matched_eth_labels = _interval_match(
        opens_eth.as_unit("ns").asi8, closes_eth.as_unit("ns").asi8, labels_eth, ts_ns,
    )
    outside = np.zeros(len(ts_ns), dtype=bool)
    if len(covered_eth):
        outside[owned_eth] = ~covered_eth[safe_eth[owned_eth]]
    if (~owned_eth).any():
        local_days = ts_index[~owned_eth].tz_convert(base_cal.timezone).tz_localize(None).normalize()
        outside[~owned_eth] = (local_days < base_cal.start) | (local_days > base_cal.end)

    if session_view == "ETH":
        matched = (~outside) & owned_eth & (matched_eth_labels == sids_arr)
    else:
        ivs = base_cal._intervals[session_view]
        opens_v = pd.DatetimeIndex(base_cal._opens[session_view], tz="UTC").as_unit("ns").asi8 if ivs else np.empty(0, dtype=np.int64)
        closes_v = pd.DatetimeIndex([c for _, c, _ in ivs], tz="UTC").as_unit("ns").asi8 if ivs else np.empty(0, dtype=np.int64)
        labels_v = np.array([s.session_date for _, _, s in ivs], dtype=object) if ivs else np.empty(0, dtype=object)
        _, owned_v, matched_v_labels = _interval_match(opens_v, closes_v, labels_v, ts_ns)
        matched = (~outside) & owned_v & (matched_v_labels == sids_arr)
    return pairs.loc[~matched]


def _replay_legacy_calendar_validation(
    df: pd.DataFrame, session_view: str, calendar: CalendarSlot | Mapping[str, CalendarSlot], frequency: Frequency | None,
) -> None:
    keys = ["timestamp_utc", "session_id", "calendar_hash"]
    if implements_slot_protocol(calendar, CalendarSlot):
        groups = (("all instruments", df),)
    elif isinstance(calendar, Mapping):
        groups = df.groupby("instrument_id", sort=False)
    else:
        raise TypeError("calendar must be a CalendarSlot or instrument_id -> CalendarSlot mapping")
    for inst, group in groups:
        cal = calendar.get(inst) if isinstance(calendar, Mapping) else calendar
        if not implements_slot_protocol(cal, CalendarSlot):
            raise ValueError(f"Missing CalendarSlot for instrument_id={inst!r}")
        for ts, sid, calendar_hash in group[keys].drop_duplicates().itertuples(index=False):
            _raise_session_mismatch(cal, inst, ts, sid, session_view, frequency)
            if calendar_hash != cal.calendar_hash:
                raise ValueError(f"calendar_hash does not match the supplied calendar for {inst!r}")


def _validate_calendar_group(
    group_df: pd.DataFrame, cal: CalendarSlot, session_view: str, frequency: Frequency | None,
) -> bool:
    if group_df.empty:
        return True
    pairs = group_df[["timestamp_utc", "session_id"]].drop_duplicates()
    base_cal = _unwrap_session_calendar(cal)
    if base_cal is not None:
        bad_pairs = _validate_session_calendar_pairs(base_cal, pairs, session_view, frequency)
        if bad_pairs is None or not bad_pairs.empty:
            return False
    else:
        for ts, sid in pairs.itertuples(index=False, name=None):
            try:
                owner = cal.session_at(ts, session_view, frequency=frequency)
            except Exception:
                return False
            if owner is None or owner.session_date != sid:
                return False
    return not bool((group_df["calendar_hash"] != cal.calendar_hash).any())


def _validate_calendars_for_batch(
    df: pd.DataFrame, session_view: str, calendar: CalendarSlot | Mapping[str, CalendarSlot], frequency: Frequency | None = None,
) -> None:
    """Verify intraday ownership and exact daily/weekly anchors."""
    if implements_slot_protocol(calendar, CalendarSlot):
        if not _validate_calendar_group(df, calendar, session_view, frequency):
            _replay_legacy_calendar_validation(df, session_view, calendar, frequency)
        return
    if not isinstance(calendar, Mapping):
        raise TypeError("calendar must be a CalendarSlot or instrument_id -> CalendarSlot mapping")

    inst_to_cal: dict[str, CalendarSlot] = {}
    cal_groups: dict[int, CalendarSlot] = {}
    for inst in df["instrument_id"].unique():
        cal = calendar.get(inst)
        if not implements_slot_protocol(cal, CalendarSlot):
            _replay_legacy_calendar_validation(df, session_view, calendar, frequency)
            raise ValueError(f"Missing CalendarSlot for instrument_id={inst!r}")
        inst_to_cal[inst] = cal
        cal_groups.setdefault(id(cal), cal)

    if len(cal_groups) == 1:
        if not _validate_calendar_group(df, next(iter(cal_groups.values())), session_view, frequency):
            _replay_legacy_calendar_validation(df, session_view, calendar, frequency)
        return
    group_codes = df["instrument_id"].map({inst: id(cal) for inst, cal in inst_to_cal.items()})
    for cal_id, group_df in df.groupby(group_codes, sort=False):
        if not _validate_calendar_group(group_df, cal_groups[cal_id], session_view, frequency):
            _replay_legacy_calendar_validation(df, session_view, calendar, frequency)
            return


def _is_strictly_sorted_inst_ts(df: pd.DataFrame) -> bool:
    """Return True when rows are sorted by (instrument_id, timestamp_utc) with unique keys."""
    if len(df) <= 1:
        return True
    inst_arr = df["instrument_id"].to_numpy(copy=False)
    if inst_arr.dtype != object:
        return False
    if not bool((inst_arr[1:] >= inst_arr[:-1]).all()):
        return False
    same_inst = inst_arr[1:] == inst_arr[:-1]
    ts_ns = df["timestamp_utc"].array.asi8
    return bool(((~same_inst) | (ts_ns[1:] > ts_ns[:-1])).all())


def _validate_and_prepare_batch(
    df: pd.DataFrame,
    *,
    calendar: CalendarSlot | Mapping[str, CalendarSlot] | None = None,
) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("batch input must be a pandas DataFrame")
    if not df.columns.is_unique:
        raise ValueError("batch columns must be unique")
    missing = set(TABLE_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    clean = df.loc[:, list(TABLE_COLUMNS)].copy()
    clean["timestamp_utc"] = _validate_utc_series(clean["timestamp_utc"], "timestamp_utc")
    clean["created_at"] = _validate_utc_series(clean["created_at"], "created_at")

    val_series = clean["factor_value"]
    if is_bool_dtype(val_series.dtype) or is_complex_dtype(val_series.dtype):
        raise ValueError("factor_value must be real numbers (NaN allowed), not bool or complex")
    if not is_numeric_dtype(val_series.dtype):
        # Allow object columns containing floats/ints/None/NaN, reject bools/strings.
        bits_check = canonical_float_bits(val_series.to_numpy(copy=False))
        del bits_check
        clean["factor_value"] = pd.to_numeric(val_series, errors="raise").astype(np.float64)
    else:
        clean["factor_value"] = val_series.to_numpy(dtype=np.float64, copy=True)

    vals = clean["factor_value"].to_numpy(dtype=np.float64, copy=False)
    if np.isinf(vals).any():
        raise ValueError("factor_value must not contain +-inf (NaN is allowed)")
    clean["factor_value"] = canonical_float_bits(vals).view(np.float64)

    if clean.empty:
        return clean

    if calendar is None:
        raise ValueError("calendar (CalendarSlot or instrument->CalendarSlot mapping) is required on every write")

    for col in ("factor_id", "factor_identity_hash", "frequency", "session_view"):
        if not _validate_text_series(clean[col], col):
            raise ValueError(f"Single batch must share exactly one {col}, got {clean[col].unique().tolist()}")

    fid = validate_factor_id(str(clean["factor_id"].iloc[0]))
    fhash = validate_sha256_hex(str(clean["factor_identity_hash"].iloc[0]), "factor_identity_hash")
    freq_raw = str(clean["frequency"].iloc[0])
    parsed_freq = Frequency.parse(freq_raw)
    if not parsed_freq.is_valid:
        raise ValueError(f"Invalid frequency: {freq_raw!r}")
    clean["frequency"] = parsed_freq.canonical
    clean["factor_id"] = fid
    clean["factor_identity_hash"] = fhash

    view = str(clean["session_view"].iloc[0])
    if view not in VALID_VIEWS:
        raise ValueError(f"Invalid session_view: {view!r}; expected one of {VALID_VIEWS}")

    const_cols: dict[str, bool] = {}
    for col in ("instrument_id", "session_id", "source_build_id", "calendar_hash", "code_version", "batch_id"):
        const_cols[col] = _validate_text_series(clean[col], col)

    if const_cols["calendar_hash"]:
        validate_sha256_hex(clean["calendar_hash"].iloc[0], "calendar_hash")
    else:
        for cal_hex in clean["calendar_hash"].unique():
            validate_sha256_hex(cal_hex, "calendar_hash")
    for sid in clean["session_id"].unique():
        _validate_session_date_str(sid, "session_id")

    if not _is_strictly_sorted_inst_ts(clean):
        dup_mask = clean.duplicated(subset=["instrument_id", "timestamp_utc"], keep=False)
        if dup_mask.any():
            examples = clean.loc[dup_mask, ["instrument_id", "timestamp_utc"]].drop_duplicates().head(5).to_dict("records")
            raise DuplicateKeyError(f"Duplicate primary keys in batch: {examples}")

    _validate_calendars_for_batch(clean, view, calendar, parsed_freq)

    return clean
