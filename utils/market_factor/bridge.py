"""Persist FactorBase output against its MarketSlot and trading clock."""
from __future__ import annotations

import datetime as dt
import hashlib
import inspect
import json
import re
import uuid
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from utils.market_db.identity import bind_market_db_fingerprint, slot_market_db_identity
from utils.code_version import resolve_code_version
from utils.data_revision import FactorFrameDigest
from utils.time_axis import Frequency

from ._streaming_bridge import (
    _build_ids as _build_ids,
    _index_panel_values as _index_panel_values,
    _resolve_and_fold_builds as _resolve_and_fold_builds,
    _resolve_instrument_calendars as _resolve_instrument_calendars,
    _wide_values as _wide_values,
)
from .identity import build_identity_record, compute_factor_identity_hash
from .schema import (
    TABLE_COLUMNS, FactorWriteReceipt, _canonical_json, _frame_digest, canonical_float_bits, validate_factor_id,
)
from .store import _DEFAULT_APPEND_FACTOR_VALUES, MarketFactorValueStore
from .validation import _is_strictly_sorted_inst_ts

if TYPE_CHECKING:
    from utils.factor_base import FactorBase


def _factor_source_hashes(factor: FactorBase) -> list[str]:
    from utils.contracts.factor_bridge import session_grid
    from utils.factor_base import FactorBase
    from utils.factor_core.cache import factor_core_source_hashes, reader_source_hashes

    implementations = [cls for cls in type(factor).__mro__ if cls is not object]
    implementations.append(session_grid)
    hashes: list[str] = []
    for impl in implementations:
        source_file = inspect.getsourcefile(impl)
        if not source_file:
            raise ValueError(f"Cannot identify source file for {impl.__qualname__}")
        path = Path(source_file)
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
        if impl is FactorBase:
            hashes.extend(factor_core_source_hashes(path))
            hashes.extend(reader_source_hashes(path))
    try:
        cls_source = inspect.getsource(type(factor))
        hashes.append(hashlib.sha256(cls_source.encode("utf-8")).hexdigest())
    except (OSError, TypeError):
        pass
    return hashes


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode()).hexdigest()


def factor_rows_on_grid(on_grid: pd.Series, populated: pd.Series) -> pd.Series:
    """Keep scheduled rows and reject any observation without a grid key."""
    if (~on_grid & populated).any():
        raise ValueError("Factor output contains values outside the Slot output grid")
    return on_grid


def _session_coverage_summary(values: pd.DataFrame) -> dict[str, Any]:
    inst_codes, inst_u = pd.factorize(values["instrument_id"].to_numpy(dtype=object, copy=False), sort=True)
    sid_codes, sid_u = pd.factorize(values["session_id"].to_numpy(dtype=object, copy=False), sort=True)
    insts, sids = inst_u.tolist(), sid_u.tolist()
    if len(insts) * len(sids) <= 50_000_000:
        seen = np.zeros((len(insts), len(sids)), dtype=bool)
        seen[inst_codes, sid_codes] = True
        pair_count = int(seen.sum())
        if pair_count == len(insts) * len(sids):
            return {"pair_count": pair_count, "sha256": _digest({"rectangular": True, "instruments": insts, "sessions": sids})}
        h = hashlib.sha256()
        for i, j in zip(*map(np.ndarray.tolist, np.nonzero(seen))):
            h.update(_canonical_json([insts[i], sids[j]]).encode("utf-8") + b"\n")
        return {"pair_count": pair_count, "sha256": h.hexdigest()}
    pairs = values[["instrument_id", "session_id"]].drop_duplicates()
    if len(pairs) == len(insts) * len(sids):
        cov_sha = _digest({"rectangular": True, "instruments": insts, "sessions": sids})
    else:
        ordered = pairs.sort_values(["instrument_id", "session_id"])
        h = hashlib.sha256()
        for inst, sid in zip(ordered["instrument_id"].tolist(), ordered["session_id"].tolist()):
            h.update(_canonical_json([inst, sid]).encode("utf-8") + b"\n")
        cov_sha = h.hexdigest()
    return {"pair_count": int(len(pairs)), "sha256": cov_sha}


def _realized_panel_digest(values: pd.DataFrame) -> str:
    if values["instrument_id"].dtype == object and values["session_id"].dtype == object:
        key_frame = pd.DataFrame({
            "instrument_id": values["instrument_id"].to_numpy(dtype=object, copy=False),
            "session_id": values["session_id"].to_numpy(dtype=object, copy=False),
        })
        key_frame.insert(1, "timestamp_utc", values["timestamp_utc"].array)
    else:
        key_frame = pd.DataFrame({
            "instrument_id": values["instrument_id"].array,
            "timestamp_utc": values["timestamp_utc"].array,
            "session_id": values["session_id"].array,
        }, copy=False)
    keys = _frame_digest(key_frame)
    del key_frame
    h = hashlib.sha256(keys.encode())
    h.update(memoryview(canonical_float_bits(values["factor_value"]).astype("<u8", copy=False)))
    return h.hexdigest()


def _match_legacy_nested_identity(
    store: MarketFactorValueStore, fhash: str, fid: str, out_freq: str, view: str, slot_id: str,
    hash_kwargs: dict[str, Any], source_identity: dict[str, Any], values: pd.DataFrame, row_build_ids: str | pd.Series | list[str],
) -> tuple[str, dict[str, Any]] | None:
    identities, _ = store._load_committed_state()
    if fhash in identities:
        return None
    actual_map: dict[tuple[str, str], str] | None = None
    legacy_src_id = {k: v for k, v in source_identity.items() if k != "session_coverage"}
    for cand in identities.values():
        if (cand.get("factor_id"), cand.get("output_frequency") or cand.get("frequency"), cand.get("session_view"), cand.get("slot_id")) != (fid, out_freq, view, slot_id):
            continue
        cand_payload = json.loads(cand["identity_payload_json"])
        cand_src_id = cand_payload.get("source_identity", {})
        cand_builds = cand_src_id.get("source_build_id")
        if "session_coverage" in cand_src_id or not isinstance(cand_builds, dict) or not cand_builds or not all(isinstance(v, dict) for v in cand_builds.values()):
            continue
        if actual_map is None:
            pairs_iter = zip(values["instrument_id"].tolist(), values["session_id"].tolist())
            if isinstance(row_build_ids, str):
                actual_map = {pair: row_build_ids for pair in pairs_iter}
            elif isinstance(row_build_ids, Mapping):
                actual_map = (dict(row_build_ids) if isinstance(next(iter(row_build_ids), None), tuple)
                              else {(i, s): row_build_ids[i] for i, s in pairs_iter})
            else:
                actual_map = dict(zip(pairs_iter, row_build_ids))
        if {(i, s): b for i, sm in cand_builds.items() for s, b in sm.items()} != actual_map:
            continue
        recomputed, _ = compute_factor_identity_hash(**(hash_kwargs | {"source_identity": legacy_src_id, "source_build_id": cand_builds}))
        if recomputed == cand["factor_identity_hash"]:
            return recomputed, cand_payload
    return None


_BAR_GRID_REQUIRED_COLUMNS: tuple[str, ...] = ("timestamp_utc", "instrument_id", "session_id")


def _validate_explicit_bar_grid(bar_grid: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(bar_grid, pd.DataFrame):
        raise TypeError("bar_grid must be a pandas DataFrame")
    if not bar_grid.columns.is_unique:
        raise ValueError("bar_grid columns must be unique")
    missing = [col for col in _BAR_GRID_REQUIRED_COLUMNS if col not in bar_grid.columns]
    if missing:
        raise ValueError(f"bar_grid is missing required columns: {missing}")
    if bar_grid.empty:
        raise ValueError("bar_grid must not be empty")
    ts = bar_grid["timestamp_utc"]
    if not isinstance(ts.dtype, pd.DatetimeTZDtype) or str(ts.dt.tz) not in ("UTC", "Etc/UTC"):
        raise ValueError("bar_grid timestamp_utc must be timezone-aware UTC datetime64")
    if ts.isna().any():
        raise ValueError("bar_grid timestamp_utc must not contain NaT")
    if bar_grid["instrument_id"].isna().any() or bar_grid["session_id"].isna().any():
        raise ValueError("bar_grid instrument_id and session_id must not contain nulls")
    if ts.dtype.unit != "ns":
        cols = {"timestamp_utc": pd.to_datetime(ts, utc=True).dt.as_unit("ns"),
                "instrument_id": bar_grid["instrument_id"], "session_id": bar_grid["session_id"]}
        if "is_complete" in bar_grid.columns:
            cols["is_complete"] = bar_grid["is_complete"]
        return pd.DataFrame(cols, copy=False)
    return bar_grid


def save_factor_values(
    factor: FactorBase,
    store: MarketFactorValueStore,
    *,
    factor_values: pd.DataFrame | None = None,
    factor_id: str | None = None,
    factor_params: Mapping[str, Any] | None = None,
    bucket_strategy: str | None = None,
    source_build_ids: str | Mapping | None = None,
    identity_scope: str = "exact",
    batch_id: str | None = None,
    bar_grid: pd.DataFrame | None = None,
) -> FactorWriteReceipt:
    """Append calculated or precomputed values, with per-Slot identity and provenance."""
    from utils.contracts.factor_bridge import incomplete_bar_keys, mask_incomplete_bars
    from utils.factor_core.bar_bridge import _bucket_strategy, _session_rollup

    if not isinstance(store, MarketFactorValueStore):
        raise TypeError("store must be a MarketFactorValueStore")
    if identity_scope not in ("exact", "incremental"):
        raise ValueError("identity_scope must be 'exact' or 'incremental'")
    validated_bar_grid = _validate_explicit_bar_grid(bar_grid) if bar_grid is not None else None

    slot = factor.slot
    feed = slot.bar_feed
    ensure_profile = getattr(feed, "ensure_profile", None)
    if callable(ensure_profile):
        ensure_profile(factor)
        slot = factor.slot
        feed = slot.bar_feed
    view = factor.session_view
    input_frequency = Frequency.parse(factor.data_frequency)
    output_frequency = Frequency.parse(factor.output_frequency)
    if not input_frequency.is_valid or not output_frequency.is_valid:
        raise ValueError("Factor persistence requires valid input and output frequencies")
    bar_output = factor._frequency_route.bar_grid and not _session_rollup(factor)
    panel = factor.get_factor_values() if factor_values is None else factor_values
    if panel.empty:
        raise ValueError("No factor values to persist")
    instruments = panel.columns.tolist()
    # Older 5m factors can emit one value per session through the wide API.
    if (not bar_output and output_frequency.kind == "intraday"
            and isinstance(panel.index, pd.DatetimeIndex) and panel.index.tz is None
            and panel.index.equals(panel.index.normalize())):
        output_frequency = Frequency.parse("1d")

    resolved_bar_grid: pd.DataFrame | None = None
    if bar_output:
        resolved_bar_grid = validated_bar_grid
        if resolved_bar_grid is None:
            resolved_bar_grid = getattr(factor, "market_bar_grid", None)
        if resolved_bar_grid is None:
            resolved_bar_grid = factor._fetch_market_bars()

    slot = factor.slot
    feed = slot.bar_feed
    provenance = (getattr(feed, "factor_write_provenance", None)
                  if factor._frequency_route.bar_grid or identity_scope == "incremental" else None)
    entries, builds = provenance(input_frequency, instruments) if provenance is not None else ({}, {})
    if callable(ensure_profile := getattr(feed, "ensure_profile", None)):
        ensure_profile(factor)
    slot = factor.slot
    feed = slot.bar_feed
    strategies = {
        bucket_strategy or getattr(entries.get(inst), "bucket_strategy", None)
        or _bucket_strategy(feed, input_frequency, inst) or "segment_anchored"
        for inst in instruments
    }
    if len(strategies) > 1:
        raise ValueError(f"Factor output spans multiple bucket strategies: {sorted(strategies)}")
    strategy = next(iter(strategies), "segment_anchored")
    if input_frequency.kind == "session":
        strategy = "session"
    mask_from_grid = (
        resolved_bar_grid is not None and "is_complete" in resolved_bar_grid
        and isinstance(panel.index, pd.DatetimeIndex) and panel.index.tz is not None
        and (validated_bar_grid is not None or panel.attrs.get("incomplete_bar_keys") is None)
    )
    values, calendars = _wide_values(
        factor, panel, output_frequency, "session" if output_frequency.kind == "session" else strategy,
        bar_grid=resolved_bar_grid, mask_incomplete_from_grid=mask_from_grid,
    )
    if resolved_bar_grid is not None and not mask_from_grid:
        if validated_bar_grid is not None and "is_complete" in resolved_bar_grid:
            incomplete = incomplete_bar_keys(resolved_bar_grid)
        else:
            incomplete = panel.attrs.get("incomplete_bar_keys")
            if incomplete is None:
                incomplete = incomplete_bar_keys(resolved_bar_grid)
        values = mask_incomplete_bars(values, incomplete)

    slots_hash = slot.slot_config_hash or factor.slot_config_hash
    if slots_hash is None:
        components = (slot.calendar, feed, slot.universe, slot.aux_features, slot.microstructure)
        slots_hash = _digest({
            "components": [f"{type(part).__module__}.{type(part).__qualname__}" for part in components],
            "execution_profile": asdict(slot.microstructure.execution_profile),
        })
    elif not re.fullmatch(r"[0-9a-f]{64}", slots_hash):
        slots_hash = _digest(slots_hash)
    adjustment = slot.adjustment_policy
    if adjustment is None:
        uses_adj = bool(getattr(feed, "uses_factor_adjusted_pricing", False))
        adjustment = "dynamic_pit" if uses_adj and factor.pit_enabled and not bar_output else "none"
    inputs = dict(panel.attrs.get("factor_input_fingerprint", {}))
    captured_params = inputs.pop("declared_params", None)
    declared_params = factor_params
    if declared_params is None and captured_params is not None:
        declared_params = {
            key: FactorFrameDigest(value) if kind == "dataframe" else value
            for key, (kind, value) in captured_params.items()
        }
    params = {
        "dynamic_pool_mode": factor.dynamic_pool_mode if factor.use_dynamic_pool else None,
        "universe_id": factor.universe_id,
        "pit_factor_column": factor.pit_factor_column if factor.pit_enabled else None,
        "pit_window": factor.pit_window if factor.pit_enabled else None,
    }
    # The identity API already supports top-level DataFrame-valued dependencies.
    if declared_params is not None:
        if not isinstance(declared_params, Mapping) or any(not isinstance(key, str) for key in declared_params):
            raise TypeError("factor_params must be a mapping with string keys")
        params.update({f"factor.{key}": value for key, value in declared_params.items()})

    if not _is_strictly_sorted_inst_ts(values):
        values = values.sort_values(["instrument_id", "timestamp_utc"], ignore_index=True)
    elif not isinstance(values.index, pd.RangeIndex) or values.index.start != 0 or values.index.step != 1:
        values = values.set_axis(pd.RangeIndex(len(values)), axis=0)
    market_db = slot_market_db_identity(slot)
    registered = slot.slot_data_fingerprint
    if registered == market_db:
        registered = None  # Profile-only bindings still need an input or output revision.
    revision = registered
    if revision is None:
        revision = factor.source_revision or factor.data_version
    source_identity: dict[str, Any] = {"identity_scope": identity_scope}
    if entries:
        source_identity["catalog"] = {
            instrument: {name: getattr(entry, name) for name in ("dataset", "table_name", "kind", "source_frequency")}
            for instrument, entry in entries.items()
        }
    inferred_fingerprint: dict[str, Any] = {}
    if revision is not None:
        inferred_fingerprint["revision"] = revision
    if identity_scope == "incremental" and declared_params is None:
        raise ValueError("Incremental writes require factor_params or _get_cache_inputs()")
    if identity_scope != "incremental":
        if inputs:
            if registered is None:
                inferred_fingerprint.update(inputs)
            else:
                source_identity["factor_input_fingerprint"] = inputs
        if registered is None or declared_params is None:
            digest = _realized_panel_digest(values)
            if registered is None:
                inferred_fingerprint["realized_panel_sha256"] = digest
            elif declared_params is None:
                source_identity["realized_panel_sha256"] = digest

    fingerprint = registered
    if fingerprint is None:
        fingerprint = inferred_fingerprint or {"kind": "per_session_build_ids"}
    fingerprint = bind_market_db_fingerprint(fingerprint, market_db)
    fallback_build = _digest(fingerprint)
    folded_build_id, row_build_ids = _resolve_and_fold_builds(
        values, entries, builds, source_build_ids,
        identity_scope=identity_scope, revision=revision, fallback_build=fallback_build,
    )
    cal_hashes = {inst: calendar.calendar_hash for inst, calendar in calendars.items()}
    rth_refs = {
        inst: ref for inst, calendar in calendars.items()
        if (ref := getattr(getattr(calendar, "default", calendar), "rth_reference_calendar", None))
    }
    fid = validate_factor_id(factor_id or factor.factor_name)
    code_version, code_source = resolve_code_version()
    if identity_scope == "exact" and not values.empty:
        source_identity["session_coverage"] = _session_coverage_summary(values)
    hash_kwargs: dict[str, Any] = dict(
        factor_id=fid,
        factor_class=f"{type(factor).__module__}.{type(factor).__qualname__}",
        source_sha256=_factor_source_hashes(factor),
        params=params,
        frequency=input_frequency.canonical,
        output_frequency=output_frequency.canonical,
        session_view=view,
        analysis_mode=factor.analysis_mode or "cross_sectional",
        bucket_strategy=strategy,
        calendar_hash=cal_hashes or slot.calendar.calendar_hash,
        source_identity=source_identity,
        source_build_id=folded_build_id if identity_scope == "exact" and not values.empty else None,
        data_version=factor.data_version,
        rth_reference_calendar=rth_refs or None,
        code_version=code_version,
        slot_id=slot.slot_id,
        slot_config_hash=slots_hash,
        adjustment_policy=adjustment,
        slot_data_fingerprint=fingerprint,
    )
    fhash, payload = compute_factor_identity_hash(**hash_kwargs)
    if identity_scope == "exact" and not values.empty:
        matched = _match_legacy_nested_identity(
            store, fhash, fid, output_frequency.canonical, view, slot.slot_id,
            hash_kwargs, source_identity, values, row_build_ids,
        )
        if matched is not None:
            fhash, payload = matched

    now = dt.datetime.now(dt.timezone.utc)
    resolved_batch_id = batch_id or uuid.uuid4().hex
    id_record = build_identity_record(factor_identity_hash=fhash, payload=payload,
                                      code_version_source=code_source, created_at=now.isoformat())
    if getattr(type(store), "append_factor_values", None) is _DEFAULT_APPEND_FACTOR_VALUES and "append_factor_values" not in vars(store):
        compact_cols = {
            "instrument_id": values["instrument_id"].to_numpy(dtype=object, copy=False),
            "timestamp_utc": values["timestamp_utc"].array,
            "session_id": values["session_id"].to_numpy(dtype=object, copy=False),
            "factor_value": values["factor_value"].to_numpy(copy=False),
        }
        del values
        return store._append_compact_factor_values(
            compact_cols,
            meta={
                "factor_id": fid, "factor_identity_hash": fhash, "frequency": output_frequency.canonical,
                "session_view": view, "source_build_id": row_build_ids, "calendar_hash": cal_hashes,
                "code_version": code_version, "created_at": pd.Timestamp(now), "batch_id": resolved_batch_id,
            },
            identity_record=id_record, calendar=calendars, strict_source_build_id=True, values_owned=True,
        )
    expanded_builds: Any = (
        [row_build_ids[p] for p in zip(values["instrument_id"].tolist(), values["session_id"].tolist())]
        if isinstance(row_build_ids, Mapping) and isinstance(next(iter(row_build_ids), None), tuple)
        else values["instrument_id"].map(row_build_ids) if isinstance(row_build_ids, Mapping) else row_build_ids
    )
    values = values.assign(
        factor_id=fid, factor_identity_hash=fhash, frequency=output_frequency.canonical, session_view=view,
        source_build_id=expanded_builds, calendar_hash=values.instrument_id.map(cal_hashes),
        code_version=code_version, created_at=pd.Timestamp(now), batch_id=resolved_batch_id,
    )
    return store.append_factor_values(
        values.loc[:, list(TABLE_COLUMNS)], identity_record=id_record, calendar=calendars, strict_source_build_id=True,
    )


# Existing callers use this name for the same Slot-aware persistence API.
save_bar_factor_values = save_factor_values
