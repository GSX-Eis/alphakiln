"""Private streaming batch-shaping and conflict-dedup helpers for market_factor.writer."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .schema import (
    LEAF_ARROW_SCHEMA,
    _EPOCH_NS_COLUMNS,
    _shard_ownership_fields,
    _shard_ownership_mismatches,
    FactorValueConflictError,
    canonical_float_bits,
)
from .validation import _PreparedBatch


def _resolve_mapped(
    val: str | dict[Any, str] | np.ndarray, inst_s: np.ndarray, sid_s: np.ndarray, idx: np.ndarray,
) -> np.ndarray:
    if isinstance(val, str):
        return np.full(len(idx), val, dtype=object)
    if isinstance(val, dict):
        if isinstance(next(iter(val), None), tuple):
            return np.fromiter((val[(i, s)] for i, s in zip(inst_s, sid_s)), dtype=object, count=len(idx))
        return np.fromiter((val[i] for i in inst_s), dtype=object, count=len(idx))
    return val[idx]


def _reindex_batch(b: _PreparedBatch, idx: np.ndarray, *, strictly_sorted: bool) -> _PreparedBatch:
    return _PreparedBatch(
        b.instrument_id[idx], b.timestamp_utc[idx], b.session_id[idx], b.factor_value[idx],
        b.factor_id, b.factor_identity_hash, b.frequency, b.session_view,
        b.code_version[idx] if isinstance(b.code_version, np.ndarray) else b.code_version,
        b.batch_id, b.created_at if isinstance(b.created_at, pd.Timestamp) else b.created_at[idx],
        b.calendar_hash[idx] if isinstance(b.calendar_hash, np.ndarray) else b.calendar_hash,
        b.source_build_id[idx] if isinstance(b.source_build_id, np.ndarray) else b.source_build_id,
        strictly_sorted, b.sid_codes[idx], b.sid_uniques, b.inst_uniques,
    )


def _build_month_table(
    b: _PreparedBatch, row_idx: np.ndarray, *, use_arrow_repeat: bool, pa_mod: Any = pa,
) -> pa.Table:
    n, inst_s, sid_s = len(row_idx), b.instrument_id[row_idx], b.session_id[row_idx]
    if use_arrow_repeat:
        def _col(val: str | dict[Any, str] | np.ndarray) -> pa.Array:
            if isinstance(val, str):
                return pa_mod.repeat(pa_mod.scalar(val, type=pa_mod.string()), n)
            return pa_mod.array(_resolve_mapped(val, inst_s, sid_s, row_idx), type=pa_mod.string())
        ca_arr = (
            pa_mod.repeat(pa_mod.scalar(b.created_at.value, type=pa_mod.timestamp("ns", tz="UTC")), n)
            if isinstance(b.created_at, pd.Timestamp)
            else pa_mod.array(b.created_at.asi8[row_idx], type=pa_mod.timestamp("ns", tz="UTC"))
        )
        table = pa_mod.Table.from_pydict({
            "factor_identity_hash": pa_mod.repeat(pa_mod.scalar(b.factor_identity_hash, type=pa_mod.string()), n),
            "session_view": pa_mod.repeat(pa_mod.scalar(b.session_view, type=pa_mod.string()), n),
            "instrument_id": pa_mod.array(inst_s, type=pa_mod.string()),
            "timestamp_utc": pa_mod.array(b.timestamp_utc.asi8[row_idx], type=pa_mod.timestamp("ns", tz="UTC")),
            "session_id": pa_mod.array(sid_s, type=pa_mod.string()),
            "factor_value": pa_mod.array(b.factor_value[row_idx], type=pa_mod.float64(), from_pandas=True),
            "source_build_id": _col(b.source_build_id), "calendar_hash": _col(b.calendar_hash),
            "code_version": _col(b.code_version), "created_at": ca_arr,
            "batch_id": pa_mod.repeat(pa_mod.scalar(b.batch_id, type=pa_mod.string()), n),
        }, schema=LEAF_ARROW_SCHEMA)
    else:
        ca_col: Any = (
            pd.DatetimeIndex(np.full(n, b.created_at.value, dtype=np.int64), tz="UTC").as_unit("ns")
            if isinstance(b.created_at, pd.Timestamp) else b.created_at[row_idx]
        )
        month_df = pd.DataFrame({
            "factor_identity_hash": np.full(n, b.factor_identity_hash, dtype=object),
            "session_view": np.full(n, b.session_view, dtype=object),
            "instrument_id": inst_s, "timestamp_utc": b.timestamp_utc[row_idx],
            "session_id": sid_s, "factor_value": b.factor_value[row_idx],
            "source_build_id": _resolve_mapped(b.source_build_id, inst_s, sid_s, row_idx),
            "calendar_hash": _resolve_mapped(b.calendar_hash, inst_s, sid_s, row_idx),
            "code_version": _resolve_mapped(b.code_version, inst_s, sid_s, row_idx),
            "created_at": ca_col, "batch_id": np.full(n, b.batch_id, dtype=object),
        }, copy=False)
        table = pa_mod.Table.from_pandas(month_df, schema=LEAF_ARROW_SCHEMA, preserve_index=False)
        del month_df
    for name, epoch_col in _EPOCH_NS_COLUMNS.items():
        table = table.append_column(epoch_col, table[name].cast(pa_mod.int64()))
    return table


def _deduplicate_against_committed(
    clean: _PreparedBatch,
    *,
    parquet_root: Path,
    committed_batches: list[dict[str, Any]],
    registered: Mapping[str, Any],
    inc_min_ns: int,
    inc_max_ns: int,
    incoming_sessions: set[str],
    strict_source_build_id: bool,
) -> tuple[_PreparedBatch, int]:
    """Verify overlapping committed shards for conflicts and drop identical duplicate rows."""
    fid, fhash = clean.factor_id, clean.factor_identity_hash
    candidate_shards: list[tuple[Path, str | None]] = []
    for batch in committed_batches:
        if batch.get("factor_identity_hash") != fhash:
            continue
        for shard in batch.get("shards", []):
            has_ts_bounds = "min_timestamp_ns" in shard and "max_timestamp_ns" in shard
            ts_overlaps = (
                not has_ts_bounds
                or (int(shard["min_timestamp_ns"]) <= inc_max_ns and int(shard["max_timestamp_ns"]) >= inc_min_ns)
            )
            sess_overlaps = bool(set(shard.get("sessions", {}).keys()) & incoming_sessions)
            if ts_overlaps or (strict_source_build_id and sess_overlaps):
                candidate_shards.append((parquet_root / shard["part_path"], batch.get("batch_id")))

    if not candidate_shards:
        return clean, 0

    read_cols = ["instrument_id", "timestamp_utc", "factor_value", "session_id", "source_build_id"]
    pq_filters: list[tuple[str, str, Any]] = []
    if not strict_source_build_id:
        pq_filters.extend([
            ("timestamp_utc", ">=", pa.scalar(inc_min_ns, type=pa.timestamp("ns", tz="UTC"))),
            ("timestamp_utc", "<=", pa.scalar(inc_max_ns, type=pa.timestamp("ns", tz="UTC"))),
        ])
    tables = []
    for shard_path, committed_batch_id in candidate_shards:
        expected = _shard_ownership_fields(fhash, committed_batch_id, registered["source_schema_version"])
        with shard_path.open("rb") as source, pq.ParquetFile(source) as file:
            mismatches = _shard_ownership_mismatches(file, expected)
            if mismatches:
                raise ValueError(f"Committed shard {shard_path} ownership mismatch: {', '.join(mismatches)}")
            tables.append(pq.read_table(source, columns=read_cols, filters=pq_filters or None))
    existing_df = pa.concat_tables(tables).to_pandas()
    if existing_df.empty:
        return clean, 0

    existing_df["timestamp_utc"] = pd.to_datetime(existing_df["timestamp_utc"], utc=True).dt.as_unit("ns")
    if strict_source_build_id:
        src = clean.source_build_id
        inc_sess = (
            pd.DataFrame({"instrument_id": clean.instrument_id, "session_id": clean.session_id, "source_build_id": src}, copy=False).drop_duplicates()
            if isinstance(src, np.ndarray)
            else pd.DataFrame({"instrument_id": clean.instrument_id, "session_id": clean.session_id}, copy=False).drop_duplicates().assign(
                source_build_id=lambda f: _resolve_mapped(
                    src, f["instrument_id"].to_numpy(dtype=object, copy=False),
                    f["session_id"].to_numpy(dtype=object, copy=False), np.arange(len(f)),
                )
            )
        )
        sess_merge = inc_sess.merge(
            existing_df[["instrument_id", "session_id", "source_build_id"]].drop_duplicates(),
            on=["instrument_id", "session_id"], how="inner", suffixes=("_inc", "_ext"),
        )
        build_diff = sess_merge["source_build_id_inc"] != sess_merge["source_build_id_ext"]
        if build_diff.any():
            bad_sess = sess_merge.loc[build_diff].iloc[0]
            raise ValueError(
                f"Upstream source_build_id changed for existing session "
                f"({bad_sess.instrument_id!r}, {bad_sess.session_id!r}) under "
                f"factor_identity_hash={fhash}: {bad_sess.source_build_id_ext!r} -> "
                f"{bad_sess.source_build_id_inc!r}; mint a new factor_identity_hash"
            )

    inc_keys = pd.DataFrame(
        {"instrument_id": clean.instrument_id, "timestamp_utc": clean.timestamp_utc, "factor_value": clean.factor_value}, copy=False,
    )
    merged = inc_keys.merge(
        existing_df[["instrument_id", "timestamp_utc", "factor_value"]],
        on=["instrument_id", "timestamp_utc"], how="inner", suffixes=("_inc", "_ext"),
    )
    if merged.empty:
        return clean, 0

    inc_bits = canonical_float_bits(merged["factor_value_inc"].to_numpy())
    ext_bits = canonical_float_bits(merged["factor_value_ext"].to_numpy())
    diff_mask = inc_bits != ext_bits
    if diff_mask.any():
        bad = merged.loc[diff_mask]
        examples = [
            {
                "instrument_id": str(row.instrument_id),
                "timestamp_utc": pd.Timestamp(row.timestamp_utc).isoformat(),
                "existing": None if pd.isna(row.factor_value_ext) else float(row.factor_value_ext),
                "incoming": None if pd.isna(row.factor_value_inc) else float(row.factor_value_inc),
            }
            for row in bad.head(5).itertuples(index=False)
        ]
        raise FactorValueConflictError(fid, fhash, int(diff_mask.sum()), examples)

    dup_keys = merged[["instrument_id", "timestamp_utc"]].assign(_dup=True)
    tagged = inc_keys[["instrument_id", "timestamp_utc"]].merge(dup_keys, on=["instrument_id", "timestamp_utc"], how="left")
    keep_mask = tagged["_dup"].isna().to_numpy()
    skipped = int((~keep_mask).sum())
    return _reindex_batch(clean, np.flatnonzero(keep_mask), strictly_sorted=clean.strictly_sorted), skipped
