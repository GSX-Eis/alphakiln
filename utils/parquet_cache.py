"""Atomic Parquet/Arrow + typed JSON metadata disk cache helpers (zero pickle)."""
from __future__ import annotations

import base64, datetime as dt, json, math, os, tempfile
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from utils.price_adjustment import PriceScale

_META_KEY = b"alphakiln.cache_meta"
_TYPE_TAG = "__ak_type__"


def _object_columns(df: pd.DataFrame) -> list[str]:
    if not df.columns.is_unique or not all(isinstance(col, str) for col in df.columns):
        return []
    return [col for col in df.columns if df[col].dtype == object]


def _range_index_meta(df: pd.DataFrame) -> dict[str, Any] | None:
    if not isinstance(df.index, pd.RangeIndex):
        return None
    return {"start": df.index.start, "stop": df.index.stop, "step": df.index.step, "name": df.index.name}


def _frame_to_ipc_b64(frame: pd.DataFrame) -> str:
    table = pa.Table.from_pandas(frame, preserve_index=True)
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return base64.b64encode(sink.getvalue().to_pybytes()).decode("ascii")


def encode_json_value(value: Any) -> Any:
    """Encode Python/pandas metadata into strict JSON (allow_nan=False, no pickle)."""
    if isinstance(value, PriceScale): return {_TYPE_TAG: "price_scale", "v": value.value}
    if isinstance(value, Enum): return encode_json_value(value.value)
    if value is None or isinstance(value, (bool, int, str)): return value
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        return fval if math.isfinite(fval) else {_TYPE_TAG: "float", "v": "nan" if math.isnan(fval) else ("inf" if fval > 0 else "-inf")}
    if isinstance(value, np.bool_): return bool(value)
    if isinstance(value, np.integer): return int(value)
    if value is pd.NaT: return {_TYPE_TAG: "nat"}
    if isinstance(value, pd.Timestamp):
        return {_TYPE_TAG: "ts", "iso": value.isoformat(), "tz": str(value.tz) if value.tz is not None else None}
    if isinstance(value, dt.datetime): return {_TYPE_TAG: "dt", "v": value.isoformat()}
    if isinstance(value, dt.date): return {_TYPE_TAG: "date", "v": value.isoformat()}
    if isinstance(value, (Decimal, Path)):
        return {_TYPE_TAG: "dec" if isinstance(value, Decimal) else "path", "v": str(value)}
    if isinstance(value, pd.DataFrame):
        return {
            _TYPE_TAG: "df", "ipc": _frame_to_ipc_b64(value),
            "attrs": encode_json_value(dict(value.attrs)) if value.attrs else {},
            "freq": value.index.freqstr if isinstance(value.index, pd.DatetimeIndex) else None,
            "range_index": _range_index_meta(value),
            "obj_cols": _object_columns(value),
        }
    if isinstance(value, (tuple, set, frozenset)):
        return {_TYPE_TAG: type(value).__name__, "v": [encode_json_value(v) for v in value]}
    if isinstance(value, list): return [encode_json_value(v) for v in value]
    if isinstance(value, dict):
        if all(type(k) is str for k in value) and _TYPE_TAG not in value:
            return {k: encode_json_value(v) for k, v in value.items()}
        return {_TYPE_TAG: "dict", "v": [[encode_json_value(k), encode_json_value(v)] for k, v in value.items()]}
    raise TypeError(f"Unsupported cache metadata type: {type(value).__qualname__}")


def decode_json_value(value: Any) -> Any:
    """Decode strict JSON back into typed Python/pandas metadata."""
    if isinstance(value, list): return [decode_json_value(v) for v in value]
    if not isinstance(value, dict): return value
    tag = value.get(_TYPE_TAG)
    if tag is None: return {k: decode_json_value(v) for k, v in value.items()}
    if tag == "float": return float(value["v"])
    if tag == "price_scale": return PriceScale(value["v"])
    if tag == "nat": return pd.NaT
    if tag == "ts":
        ts, tz = pd.Timestamp(value["iso"]), value.get("tz")
        return ts.tz_convert(tz) if tz and ts.tz is not None else (ts.tz_localize(tz) if tz else ts)
    if tag == "dt": return dt.datetime.fromisoformat(value["v"])
    if tag == "date": return dt.date.fromisoformat(value["v"])
    if tag == "dec": return Decimal(value["v"])
    if tag == "path": return Path(value["v"])
    if tag == "df":
        with pa.ipc.open_stream(pa.py_buffer(base64.b64decode(value["ipc"].encode("ascii")))) as reader:
            df = reader.read_all().to_pandas()
        _restore_frame_metadata(df, value)
        return df
    if tag == "tuple": return tuple(decode_json_value(v) for v in value["v"])
    if tag == "frozenset": return frozenset(decode_json_value(v) for v in value["v"])
    if tag == "set": return {decode_json_value(v) for v in value["v"]}
    if tag == "dict": return {decode_json_value(k): decode_json_value(v) for k, v in value["v"]}
    raise ValueError(f"Unknown cache metadata tag: {tag!r}")


def _restore_frame_metadata(df: pd.DataFrame, meta: dict[str, Any]) -> None:
    for col in meta.get("obj_cols") or ():
        if col in df.columns and df[col].dtype != object:
            df[col] = df[col].astype(object)
    if isinstance(ri := meta.get("range_index"), dict) and len(df) == len(range(ri["start"], ri["stop"], ri["step"])):
        df.index = pd.RangeIndex(ri["start"], ri["stop"], ri["step"], name=ri.get("name"))
    elif (freq := meta.get("freq")) and isinstance(df.index, pd.DatetimeIndex):
        try:
            df.index.freq = pd.tseries.frequencies.to_offset(freq)
        except ValueError:
            pass
    if isinstance(attrs := meta.get("attrs"), dict) and attrs:
        df.attrs = decode_json_value(attrs)


def write_json_atomic(path: str | Path, payload: Any) -> None:
    """Atomically write strict typed JSON to ``path``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(encode_json_value(payload), sort_keys=True, allow_nan=False).encode("utf-8")
    with tempfile.TemporaryDirectory(prefix=".json-cache-", dir=target.parent) as temp_dir:
        temp_path = Path(temp_dir) / "meta.json"
        temp_path.write_bytes(encoded)
        os.replace(temp_path, target)


def read_json_encoded(path: str | Path) -> Any:
    """Read strict typed JSON from ``path``."""
    return decode_json_value(json.loads(Path(path).read_text(encoding="utf-8")))


def write_parquet_frame(
    df: pd.DataFrame, path: str | Path, *,
    attrs_override: dict[str, Any] | None = None, extra_meta: dict[str, Any] | None = None,
) -> None:
    """Atomically write a DataFrame as Parquet with embedded JSON attrs/index metadata."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    attrs = dict(df.attrs) if attrs_override is None else dict(attrs_override)
    meta_payload = {
        "format": "parquet-cache-v1",
        "attrs": encode_json_value(attrs) if attrs else {},
        "freq": df.index.freqstr if isinstance(df.index, pd.DatetimeIndex) else None,
        "range_index": _range_index_meta(df),
        "obj_cols": _object_columns(df),
        "extra": encode_json_value(extra_meta) if extra_meta else {},
    }
    table = pa.Table.from_pandas(df, preserve_index=True)
    schema_meta = {**(table.schema.metadata or {}), _META_KEY: json.dumps(meta_payload, sort_keys=True, allow_nan=False).encode("utf-8")}
    table = table.replace_schema_metadata(schema_meta)
    with tempfile.TemporaryDirectory(prefix=".parquet-cache-", dir=target.parent) as temp_dir:
        temp_path = Path(temp_dir) / "data.parquet"
        pq.write_table(table, temp_path)
        os.replace(temp_path, target)


def read_parquet_frame(path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read a single Parquet DataFrame without Hive partition discovery and restore embedded metadata."""
    with pq.ParquetFile(path) as reader:
        table = reader.read()
    df = table.to_pandas()
    raw_meta = (table.schema.metadata or {}).get(_META_KEY)
    if not raw_meta:
        return df, {}
    meta = json.loads(raw_meta.decode("utf-8"))
    if not isinstance(meta, dict):
        raise ValueError("Invalid embedded Parquet cache metadata")
    _restore_frame_metadata(df, meta)
    extra = decode_json_value(meta.get("extra") or {})
    return df, extra if isinstance(extra, dict) else {}
