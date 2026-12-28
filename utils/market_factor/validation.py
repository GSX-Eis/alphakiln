"""Batch schema, value and calendar validation helpers for market factor writes."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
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
    NAN_CANONICAL_BITS,
    TABLE_COLUMNS,
    VALID_VIEWS,
    _require_nonempty_str,
    _validate_session_date_str,
    canonical_float_bits,
    validate_factor_id,
    validate_sha256_hex,
)

_COMPACT_VALUE_COLUMNS: tuple[str, ...] = ("instrument_id", "timestamp_utc", "session_id", "factor_value")


@dataclass(slots=True)
class _PreparedBatch:
    instrument_id: np.ndarray; timestamp_utc: pd.arrays.DatetimeArray; session_id: np.ndarray; factor_value: np.ndarray
    factor_id: str; factor_identity_hash: str; frequency: str; session_view: str
    code_version: str | np.ndarray; batch_id: str; created_at: pd.Timestamp | pd.arrays.DatetimeArray
    calendar_hash: str | dict[str, str] | np.ndarray; source_build_id: str | dict[Any, str] | np.ndarray
    strictly_sorted: bool; sid_codes: np.ndarray; sid_uniques: np.ndarray; inst_uniques: np.ndarray

    @property
    def empty(self) -> bool:
        return len(self.instrument_id) == 0

    def __len__(self) -> int:
        return len(self.instrument_id)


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


def _unique_ts_session_pairs(
    ts_arr: pd.arrays.DatetimeArray, sid_arr: np.ndarray,
    sid_codes: np.ndarray | None = None, sid_uniques: np.ndarray | None = None,
) -> pd.DataFrame:
    if len(ts_arr) == 0:
        return pd.DataFrame({"timestamp_utc": pd.DatetimeIndex([], tz="UTC").as_unit("ns"), "session_id": pd.Series([], dtype=object)})
    if sid_codes is None or sid_uniques is None:
        sid_codes, sid_uniques = pd.factorize(sid_arr, sort=False)
    ts_codes, ts_uniques = pd.factorize(ts_arr.asi8, sort=False)
    first_sid = np.full(len(ts_uniques), -1, dtype=np.int64)
    first_sid[ts_codes] = sid_codes
    if bool((first_sid[ts_codes] == sid_codes).all()):
        return pd.DataFrame({"timestamp_utc": pd.DatetimeIndex(ts_uniques, tz="UTC").as_unit("ns"), "session_id": sid_uniques[first_sid]})
    return pd.DataFrame({"timestamp_utc": ts_arr, "session_id": sid_arr}, copy=False).drop_duplicates()


def _validate_calendar_group(
    group_df: pd.DataFrame, cal: CalendarSlot, session_view: str, frequency: Frequency | None,
    *, calendar_hash: str | dict[str, str] | np.ndarray | None = None,
    sid_codes: np.ndarray | None = None, sid_uniques: np.ndarray | None = None,
    group_insts: list[str] | np.ndarray | None = None,
) -> bool:
    if group_df.empty:
        return True
    pairs = _unique_ts_session_pairs(
        group_df["timestamp_utc"].array, group_df["session_id"].to_numpy(dtype=object, copy=False),
        sid_codes, sid_uniques,
    )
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
    if calendar_hash is None:
        return not bool((group_df["calendar_hash"] != cal.calendar_hash).any())
    if isinstance(calendar_hash, str):
        return calendar_hash == cal.calendar_hash
    if isinstance(calendar_hash, dict):
        return all(calendar_hash.get(i) == cal.calendar_hash for i in (calendar_hash.keys() if group_insts is None else group_insts))
    return not bool((calendar_hash != cal.calendar_hash).any())


def _validate_calendars_for_batch(
    df: pd.DataFrame, session_view: str, calendar: CalendarSlot | Mapping[str, CalendarSlot],
    frequency: Frequency | None = None, *,
    calendar_hash: str | dict[str, str] | np.ndarray | None = None,
    sid_codes: np.ndarray | None = None, sid_uniques: np.ndarray | None = None,
    inst_uniques: np.ndarray | None = None,
) -> None:
    """Verify intraday ownership and exact daily/weekly anchors."""
    def _replay_df() -> pd.DataFrame:
        if "calendar_hash" in df.columns:
            return df
        inst_a = df["instrument_id"].to_numpy(dtype=object, copy=False)
        ch = (
            calendar_hash if isinstance(calendar_hash, np.ndarray)
            else np.full(len(df), calendar_hash, dtype=object) if isinstance(calendar_hash, str)
            else np.fromiter((calendar_hash[i] for i in inst_a), dtype=object, count=len(df))  # type: ignore[index]
        )
        return pd.DataFrame({
            "instrument_id": inst_a, "timestamp_utc": df["timestamp_utc"].array,
            "session_id": df["session_id"].to_numpy(dtype=object, copy=False), "calendar_hash": ch,
        }, copy=False)

    if implements_slot_protocol(calendar, CalendarSlot):
        if not _validate_calendar_group(df, calendar, session_view, frequency, calendar_hash=calendar_hash,
                                        sid_codes=sid_codes, sid_uniques=sid_uniques, group_insts=inst_uniques):
            _replay_legacy_calendar_validation(_replay_df(), session_view, calendar, frequency)
        return
    if not isinstance(calendar, Mapping):
        raise TypeError("calendar must be a CalendarSlot or instrument_id -> CalendarSlot mapping")

    cal_groups: dict[int, tuple[CalendarSlot, list[str]]] = {}
    for inst in (df["instrument_id"].unique() if inst_uniques is None else inst_uniques):
        cal = calendar.get(inst)
        if not implements_slot_protocol(cal, CalendarSlot):
            _replay_legacy_calendar_validation(_replay_df(), session_view, calendar, frequency)
            raise ValueError(f"Missing CalendarSlot for instrument_id={inst!r}")
        cal_groups.setdefault(id(cal), (cal, []))[1].append(inst)

    if len(cal_groups) == 1:
        cal, g_insts = next(iter(cal_groups.values()))
        if not _validate_calendar_group(df, cal, session_view, frequency, calendar_hash=calendar_hash,
                                        sid_codes=sid_codes, sid_uniques=sid_uniques, group_insts=g_insts):
            _replay_legacy_calendar_validation(_replay_df(), session_view, calendar, frequency)
        return
    inst_arr = df["instrument_id"].to_numpy(dtype=object, copy=False)
    for cal, g_insts in cal_groups.values():
        mask = np.isin(inst_arr, g_insts)
        ch_sub = calendar_hash[mask] if isinstance(calendar_hash, np.ndarray) else calendar_hash
        if not _validate_calendar_group(df.iloc[np.flatnonzero(mask)], cal, session_view, frequency,
                                        calendar_hash=ch_sub, group_insts=g_insts):
            _replay_legacy_calendar_validation(_replay_df(), session_view, calendar, frequency)
            return


def _is_strictly_sorted_inst_ts_arrays(inst_arr: np.ndarray, ts_ns: np.ndarray) -> bool:
    """Return True when parallel arrays are strictly sorted by (instrument_id, timestamp_utc)."""
    if len(inst_arr) <= 1:
        return True
    if inst_arr.dtype != object or not bool((inst_arr[1:] >= inst_arr[:-1]).all()):
        return False
    same_inst = inst_arr[1:] == inst_arr[:-1]
    return bool(((~same_inst) | (ts_ns[1:] > ts_ns[:-1])).all())


def _is_strictly_sorted_inst_ts(df: pd.DataFrame) -> bool:
    """Return True when rows are sorted by (instrument_id, timestamp_utc) with unique keys."""
    if len(df) <= 1:
        return True
    return _is_strictly_sorted_inst_ts_arrays(df["instrument_id"].to_numpy(copy=False), df["timestamp_utc"].array.asi8)


def _validate_factor_value_array(raw: Any, *, copy_float: bool = True) -> np.ndarray:
    series = raw if isinstance(raw, pd.Series) else pd.Series(raw, copy=False)
    if is_bool_dtype(series.dtype) or is_complex_dtype(series.dtype):
        raise ValueError("factor_value must be real numbers (NaN allowed), not bool or complex")
    if not is_numeric_dtype(series.dtype):
        canonical_float_bits(series.to_numpy(copy=False))
        vals = pd.to_numeric(series, errors="raise").to_numpy(dtype=np.float64, copy=True)
    elif not copy_float and isinstance(raw, np.ndarray) and raw.dtype == np.float64 and raw.flags.writeable:
        vals = raw
    else:
        vals = series.to_numpy(dtype=np.float64, copy=True)
    if np.isinf(vals).any():
        raise ValueError("factor_value must not contain +-inf (NaN is allowed)")
    nan_mask = np.isnan(vals)
    vals[vals == 0.0] = 0.0
    vals.view(np.uint64)[nan_mask] = NAN_CANONICAL_BITS
    return vals


def _factorize_validated_text(arr: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
    codes, uniques = pd.factorize(arr, sort=False)
    if (codes < 0).any():
        raise ValueError(f"{name} must not contain null/NA values")
    for val in uniques:
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{name} must contain non-empty strings, got {val!r}")
    return codes.astype(np.int32, copy=False), np.asarray(uniques, dtype=object)


def _prepare_batch(
    data: pd.DataFrame | dict[str, Any], *,
    calendar: CalendarSlot | Mapping[str, CalendarSlot] | None = None,
    compact_meta: Mapping[str, Any] | None = None, values_owned: bool = False,
) -> _PreparedBatch:
    """Validate 13-col DataFrame or 4-col compact payload without deep-copying unchanged columns."""
    if compact_meta is None:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("batch input must be a pandas DataFrame")
        if not data.columns.is_unique:
            raise ValueError("batch columns must be unique")
        if missing := set(TABLE_COLUMNS) - set(data.columns):
            raise ValueError(f"Missing required columns: {sorted(missing)}")
        ts_s, ca_s = _validate_utc_series(data["timestamp_utc"], "timestamp_utc"), _validate_utc_series(data["created_at"], "created_at")
        vals = _validate_factor_value_array(data["factor_value"], copy_float=True)
    else:
        if isinstance(data, pd.DataFrame):
            if not data.columns.is_unique:
                raise ValueError("batch columns must be unique")
            keys = set(data.columns)
        elif isinstance(data, dict):
            keys = set(data.keys())
        else:
            raise TypeError("compact batch values must be a pandas DataFrame or column dict")
        if missing := set(_COMPACT_VALUE_COLUMNS) - keys:
            raise ValueError(f"Missing required columns: {sorted(missing)}")
        raw_ts = data["timestamp_utc"]
        ts_s = _validate_utc_series(raw_ts if isinstance(raw_ts, pd.Series) else pd.Series(raw_ts, copy=False), "timestamp_utc")
        ca_ts = pd.Timestamp(compact_meta["created_at"])
        if pd.isna(ca_ts) or ca_ts.tzinfo is None or str(ca_ts.tz) not in ("UTC", "Etc/UTC"):
            raise ValueError("created_at must be a non-null timezone-aware UTC timestamp")
        ca_scalar = ca_ts.tz_convert("UTC").as_unit("ns")
        vals = _validate_factor_value_array(data["factor_value"], copy_float=not values_owned)

    if len(vals) == 0:
        empty_o = np.empty(0, dtype=object)
        return _PreparedBatch(empty_o, ts_s.array, empty_o, vals, "", "", "", "", "", "",
                              ca_scalar if compact_meta is not None else ca_s.array, "", "",
                              True, np.empty(0, dtype=np.int32), empty_o, empty_o)
    if calendar is None:
        raise ValueError("calendar (CalendarSlot or instrument->CalendarSlot mapping) is required on every write")

    raw_inst, raw_sid = data["instrument_id"], data["session_id"]
    inst_arr = raw_inst.to_numpy(dtype=object, copy=False) if isinstance(raw_inst, pd.Series) else np.asarray(raw_inst, dtype=object)
    sid_arr = raw_sid.to_numpy(dtype=object, copy=False) if isinstance(raw_sid, pd.Series) else np.asarray(raw_sid, dtype=object)
    if not (len(inst_arr) == len(ts_s) == len(sid_arr) == len(vals)):
        raise ValueError("compact batch columns must have equal length")
    _, inst_uniques = _factorize_validated_text(inst_arr, "instrument_id")
    sid_codes, sid_uniques = _factorize_validated_text(sid_arr, "session_id")
    for sid in sid_uniques:
        _validate_session_date_str(sid, "session_id")

    if compact_meta is None:
        assert isinstance(data, pd.DataFrame)
        for col in ("factor_id", "factor_identity_hash", "frequency", "session_view"):
            if not _validate_text_series(data[col], col):
                raise ValueError(f"Single batch must share exactly one {col}, got {data[col].unique().tolist()}")
        fid = validate_factor_id(str(data["factor_id"].iloc[0]))
        fhash = validate_sha256_hex(str(data["factor_identity_hash"].iloc[0]), "factor_identity_hash")
        freq_raw, view, bid = str(data["frequency"].iloc[0]), str(data["session_view"].iloc[0]), str(data["batch_id"].iloc[0])
        src_c, cal_c, cv_c = (_validate_text_series(data[c], c) for c in ("source_build_id", "calendar_hash", "code_version"))
        _validate_text_series(data["batch_id"], "batch_id")
        src_norm: str | dict[Any, str] | np.ndarray = str(data["source_build_id"].iloc[0]) if src_c else data["source_build_id"].to_numpy(dtype=object, copy=False)
        if cal_c:
            cal_norm: str | dict[str, str] | np.ndarray = validate_sha256_hex(str(data["calendar_hash"].iloc[0]), "calendar_hash")
        else:
            for ch in data["calendar_hash"].unique():
                validate_sha256_hex(ch, "calendar_hash")
            cal_norm = data["calendar_hash"].to_numpy(dtype=object, copy=False)
        cv_norm: str | np.ndarray = str(data["code_version"].iloc[0]) if cv_c else data["code_version"].to_numpy(dtype=object, copy=False)
        ca_ns = ca_s.array.asi8
        ca_norm: pd.Timestamp | pd.arrays.DatetimeArray = pd.Timestamp(int(ca_ns[0]), unit="ns", tz="UTC") if bool((ca_ns == ca_ns[0]).all()) else ca_s.array
    else:
        fid, fhash = validate_factor_id(compact_meta["factor_id"]), validate_sha256_hex(compact_meta["factor_identity_hash"], "factor_identity_hash")
        freq_raw, view = str(compact_meta["frequency"]), _require_nonempty_str(compact_meta["session_view"], "session_view")
        cv_norm, bid, ca_norm = _require_nonempty_str(compact_meta["code_version"], "code_version"), _require_nonempty_str(compact_meta["batch_id"], "batch_id"), ca_scalar
        raw_cal, raw_src = compact_meta["calendar_hash"], compact_meta["source_build_id"]
        if isinstance(raw_cal, str):
            cal_norm = validate_sha256_hex(raw_cal, "calendar_hash")
        elif isinstance(raw_cal, Mapping):
            cm = {str(i): validate_sha256_hex(raw_cal[i], "calendar_hash") if i in raw_cal else _require_nonempty_str(None, "calendar_hash") for i in inst_uniques}
            cal_norm = next(iter(set(cm.values()))) if len(set(cm.values())) == 1 else cm
        else:
            raise ValueError(f"calendar_hash must be a SHA256 string or mapping, got {type(raw_cal).__name__}")
        if isinstance(raw_src, str):
            src_norm = _require_nonempty_str(raw_src, "source_build_id")
        elif isinstance(raw_src, Mapping):
            if isinstance(next(iter(raw_src), None), tuple):
                m = {(str(k[0]), str(k[1])): _require_nonempty_str(v, "source_build_id") for k, v in raw_src.items()}
                req_pairs = set(zip(inst_arr.tolist(), sid_arr.tolist()))
                if not req_pairs.issubset(m):
                    raise ValueError("source_build_id must not contain null/NA values")
            else:
                m = {str(i): _require_nonempty_str(raw_src.get(i), "source_build_id") for i in inst_uniques}
            src_norm = next(iter(set(m.values()))) if len(set(m.values())) == 1 else m
        else:
            src_s = raw_src if isinstance(raw_src, pd.Series) else pd.Series(raw_src, copy=False)
            src_norm = str(src_s.iloc[0]) if _validate_text_series(src_s, "source_build_id") else src_s.to_numpy(dtype=object, copy=False)

    parsed_freq = Frequency.parse(freq_raw)
    if not parsed_freq.is_valid:
        raise ValueError(f"Invalid frequency: {freq_raw!r}")
    if view not in VALID_VIEWS:
        raise ValueError(f"Invalid session_view: {view!r}; expected one of {VALID_VIEWS}")

    ts_arr = ts_s.array
    strictly_sorted = _is_strictly_sorted_inst_ts_arrays(inst_arr, ts_arr.asi8)
    if not strictly_sorted:
        keys_df = pd.DataFrame({"instrument_id": inst_arr, "timestamp_utc": ts_arr}, copy=False)
        dup_mask = keys_df.duplicated(keep=False)
        if dup_mask.any():
            raise DuplicateKeyError(f"Duplicate primary keys in batch: {keys_df.loc[dup_mask].drop_duplicates().head(5).to_dict('records')}")

    _validate_calendars_for_batch(
        pd.DataFrame({"instrument_id": inst_arr, "timestamp_utc": ts_arr, "session_id": sid_arr}, copy=False),
        view, calendar, parsed_freq, calendar_hash=cal_norm, sid_codes=sid_codes, sid_uniques=sid_uniques, inst_uniques=inst_uniques,
    )
    return _PreparedBatch(inst_arr, ts_arr, sid_arr, vals, fid, fhash, parsed_freq.canonical, view,
                          cv_norm, bid, ca_norm, cal_norm, src_norm, strictly_sorted, sid_codes, sid_uniques, inst_uniques)


def _validate_and_prepare_batch(
    df: pd.DataFrame, *, calendar: CalendarSlot | Mapping[str, CalendarSlot] | None = None,
) -> pd.DataFrame:
    """Validate batch without deep-copying unchanged text columns or mutating caller's df."""
    batch = _prepare_batch(df, calendar=calendar)
    cols: dict[str, Any] = {col: df[col] for col in TABLE_COLUMNS}
    cols["timestamp_utc"], cols["factor_value"] = batch.timestamp_utc, batch.factor_value
    if not (isinstance(df["created_at"].dtype, pd.DatetimeTZDtype) and str(df["created_at"].dt.tz) == "UTC" and df["created_at"].dtype.unit == "ns"):
        cols["created_at"] = pd.to_datetime(df["created_at"], utc=True).dt.as_unit("ns")
    if not batch.empty and str(df["frequency"].iloc[0]) != batch.frequency:
        cols["frequency"] = np.full(len(batch), batch.frequency, dtype=object)
    return pd.DataFrame(cols, copy=False)
