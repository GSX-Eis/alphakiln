"""Private panel-alignment and build-ID folding helpers for market_factor.bridge."""
from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from utils.contracts.bar_contracts import _mask_unavailable_factor_values
from utils.slots import CalendarSlot
from utils.time_axis import BarSchedule, Frequency

from .schema import _canonical_json
from .validation import _is_strictly_sorted_inst_ts_arrays

if TYPE_CHECKING:
    from utils.factor_base import FactorBase


def _resolve_instrument_calendars(
    factor: FactorBase,
    instruments: list[str],
    *,
    bar_grid: pd.DataFrame | None,
) -> dict[str, CalendarSlot]:
    """Resolve per-instrument calendars, matching slot_replay when market_calendars is unpopulated."""
    existing = getattr(factor, "market_calendars", None) or {}
    calendars: dict[str, CalendarSlot] = {inst: existing[inst] for inst in instruments if inst in existing}
    missing = [inst for inst in instruments if inst not in calendars]
    if not missing:
        return calendars

    slot = factor.slot
    for_instrument = getattr(slot.calendar, "for_instrument", None) if bar_grid is not None else None
    if callable(for_instrument):
        override = getattr(slot.calendar, "override", None)
        records: dict[str, dict[str, Any]] = {}
        if override is None:
            provider_metadata = getattr(slot.universe, "instrument_metadata", None)
            if callable(provider_metadata):
                meta = provider_metadata(missing)
                if isinstance(meta, pd.DataFrame) and not meta.empty and "instrument_id" in meta.columns:
                    records = meta.set_index("instrument_id", drop=False).to_dict("index")
        for inst in missing:
            record = records.get(inst)
            if record is not None:
                calendars[inst] = for_instrument(record)
            elif override is not None:
                calendars[inst] = for_instrument({"instrument_id": inst})
            else:
                calendars[inst] = slot.calendar
    else:
        for inst in missing:
            calendars[inst] = slot.calendar
    return calendars


def _index_panel_values(panel: pd.DataFrame, row_idx: np.ndarray, col_idx: np.ndarray) -> np.ndarray:
    if len(row_idx) == 0:
        return np.empty(0, dtype=np.float64)
    first_dt = panel.dtypes.iloc[0]
    if isinstance(first_dt, np.dtype) and all(dt == first_dt for dt in panel.dtypes):
        return panel.to_numpy(copy=False)[row_idx, col_idx]
    out = np.empty(len(row_idx), dtype=object)
    for c in np.unique(col_idx):
        mask = col_idx == c
        out[mask] = list(panel.iloc[:, int(c)].array[row_idx[mask]])
    return pd.Series(out.tolist()).to_numpy()


def _wide_values(
    factor: FactorBase, panel: pd.DataFrame, frequency: Frequency, strategy: str | None,
    bar_grid: pd.DataFrame | None = None, *, mask_incomplete_from_grid: bool = False,
) -> tuple[pd.DataFrame, dict[str, CalendarSlot]]:
    """Map date labels or UTC bar openings onto authoritative Slot anchors."""
    if not panel.columns.is_unique or not all(isinstance(key, str) and key for key in panel.columns):
        raise ValueError("Factor values require unique, nonempty instrument columns")
    dates = pd.DatetimeIndex(panel.index)
    if dates.hasnans or not dates.is_unique:
        raise ValueError("Factor values require unique, non-null dates")

    if dates.tz is not None:
        dates = dates.tz_convert("UTC")
    dates_ns = dates.as_unit("ns")
    calendars = _resolve_instrument_calendars(factor, panel.columns.tolist(), bar_grid=bar_grid)
    if bar_grid is not None and dates.tz is not None:
        ts_col = bar_grid["timestamp_utc"]
        is_utc_tz = isinstance(ts_col.dtype, pd.DatetimeTZDtype) and str(ts_col.dt.tz) in ("UTC", "Etc/UTC")
        grid_ts = (ts_col.array if is_utc_tz and ts_col.dtype.unit == "ns"
                   else ts_col.dt.as_unit("ns").array if is_utc_tz
                   else pd.to_datetime(ts_col, utc=True).dt.as_unit("ns").array)
        grid_ts_ns = grid_ts.asi8
        grid_insts, grid_sids = bar_grid["instrument_id"].to_numpy(dtype=object, copy=False), bar_grid["session_id"].array
        row_idx, col_idx = pd.Index(dates_ns.asi8).get_indexer(grid_ts_ns), panel.columns.get_indexer(grid_insts)
        in_panel = (row_idx >= 0) & (col_idx >= 0)
        all_in, strictly_sorted = bool(in_panel.all()), _is_strictly_sorted_inst_ts_arrays(grid_insts, grid_ts_ns)

        on_grid_mask = np.zeros(panel.shape, dtype=bool)
        r_in, c_in = (row_idx, col_idx) if all_in else (row_idx[in_panel], col_idx[in_panel])
        on_grid_mask[r_in, c_in] = True
        if not strictly_sorted and (
            int(on_grid_mask.sum()) != len(r_in)
            or (not all_in and bar_grid.loc[~in_panel, ["instrument_id", "timestamp_utc"]].duplicated().any())
        ):
            raise ValueError("bar_grid contains duplicate (timestamp_utc, instrument_id) keys")
        populated = (~np.isnan(panel.to_numpy(copy=False))
                     if len(panel.dtypes) > 0 and panel.dtypes.iloc[0] == np.dtype(np.float64) and all(dt == np.dtype(np.float64) for dt in panel.dtypes)
                     else panel.notna().to_numpy(dtype=bool, copy=False))
        if (~on_grid_mask & populated).any():
            raise ValueError("Factor output contains values outside the Slot output grid")
        del on_grid_mask, populated

        panel_cols = panel.columns.to_numpy(dtype=object, copy=False)
        incomp = ~bar_grid["is_complete"].eq(True).fillna(False).to_numpy(dtype=bool, copy=False) if mask_incomplete_from_grid and "is_complete" in bar_grid else None
        if strictly_sorted and all_in:
            factor_vals: Any = _index_panel_values(panel, r_in, c_in)
            out_inst, out_ts, out_sid, incomp_in = panel_cols[c_in], grid_ts, grid_sids, incomp
        else:
            pos = np.arange(len(grid_insts)) if all_in else np.flatnonzero(in_panel)
            if not strictly_sorted and len(pos) > 1:
                pos = pos[np.lexsort((grid_ts_ns[pos], grid_insts[pos]))]
            factor_vals = _index_panel_values(panel, row_idx[pos], col_idx[pos])
            out_inst, out_ts, out_sid = panel_cols[col_idx[pos]], grid_ts[pos], grid_sids[pos]
            incomp_in = None if incomp is None else incomp[pos]
        if incomp_in is not None and incomp_in.any():
            if isinstance(factor_vals, np.ndarray) and factor_vals.dtype.kind == "f" and factor_vals.flags.writeable:
                factor_vals[incomp_in] = np.nan
            else:
                factor_vals = _mask_unavailable_factor_values(pd.Series(factor_vals, copy=False), incomp_in)
        del row_idx, col_idx, in_panel
        return pd.DataFrame({"instrument_id": out_inst, "factor_value": factor_vals, "timestamp_utc": out_ts, "session_id": out_sid}, copy=False), calendars

    cal_groups: dict[int, tuple[CalendarSlot, list[int]]] = {}
    for col_pos, inst in enumerate(panel.columns):
        cal_groups.setdefault(id(calendars[inst]), (calendars[inst], []))[1].append(col_pos)
    pieces: list[pd.DataFrame] = []
    for calendar, col_positions in cal_groups.values():
        if dates.tz is not None or frequency.kind == "intraday":
            cal_grid = calendar.bar_grid(frequency, factor.start_date, factor.end_date,
                                         view=factor.session_view, bucket_strategy=strategy)
            labels = cal_grid.timestamp_utc
            if dates.tz is None:
                clock = getattr(calendar, "default", calendar)
                schedule = BarSchedule(clock, frequency, view=factor.session_view, bucket_strategy=strategy)
                # Historical minute panels label the end of each intraday bar.
                ends = pd.DatetimeIndex([schedule.end_at(ts) for ts in labels], tz="UTC")
                labels = ends.tz_convert(clock.timezone).tz_localize(None)
        else:
            cal_grid = calendar.bar_grid(frequency, dates.min().date(), dates.max().date(),
                                         view=factor.session_view, bucket_strategy=strategy)
            labels = pd.to_datetime(cal_grid.session_id)
        cal_dates_idx = pd.Index(pd.DatetimeIndex(labels).as_unit("ns").asi8)
        if not cal_dates_idx.is_unique:
            raise ValueError("Calendar bar_grid contains duplicate date labels")
        grid_pos = cal_dates_idx.get_indexer(dates_ns.asi8)
        col_idx_arr = np.array(col_positions, dtype=np.intp)
        if (grid_pos < 0).any() and panel.iloc[grid_pos < 0, col_idx_arr].notna().to_numpy().any():
            raise ValueError("Factor output contains values outside the Slot output grid")
        kept_rows = np.flatnonzero(grid_pos >= 0)
        if len(kept_rows) == 0:
            continue
        kept_gpos = grid_pos[kept_rows]
        cal_ts_ns = pd.DatetimeIndex(cal_grid["timestamp_utc"], tz="UTC").as_unit("ns").asi8
        ts_ord = np.argsort(cal_ts_ns[kept_gpos], kind="stable")
        kept_rows, kept_gpos = kept_rows[ts_ord], kept_gpos[ts_ord]
        inst_names = np.array([panel.columns[c] for c in col_idx_arr], dtype=object)
        inst_ord = np.argsort(inst_names, kind="stable")
        inst_names, col_idx_arr = inst_names[inst_ord], col_idx_arr[inst_ord]
        t_k, n_g, dtypes = len(kept_rows), len(col_idx_arr), panel.dtypes.iloc[col_idx_arr]
        sub_vals = (
            panel.iloc[kept_rows, col_idx_arr].to_numpy(copy=False).T.flatten()
            if isinstance(dtypes.iloc[0], np.dtype) and all(dt == dtypes.iloc[0] for dt in dtypes)
            else pd.Series([item for c in col_idx_arr for item in panel.iloc[:, int(c)].array[kept_rows]]).to_numpy()
        )
        pieces.append(pd.DataFrame({
            "instrument_id": np.repeat(inst_names, t_k), "factor_value": sub_vals,
            "timestamp_utc": pd.DatetimeIndex(np.tile(cal_ts_ns[kept_gpos], n_g), tz="UTC").as_unit("ns"),
            "session_id": np.tile(cal_grid["session_id"].to_numpy(dtype=object, copy=False)[kept_gpos], n_g),
        }, copy=False))
    if not pieces:
        return pd.DataFrame({
            "instrument_id": pd.Series([], dtype=object), "factor_value": pd.Series([], dtype=np.float64),
            "timestamp_utc": pd.DatetimeIndex([], tz="UTC").as_unit("ns"), "session_id": pd.Series([], dtype=object),
        }), calendars
    return (pieces[0] if len(pieces) == 1 else pd.concat(pieces, ignore_index=True)), calendars


def _build_ids(
    required: set[tuple[str, str]],
    catalog_entries: dict,
    catalog_builds: dict,
    supplied: str | Mapping | None,
) -> dict[tuple[str, str], str]:
    builds = {}
    for inst, session in sorted(required):
        source = supplied if isinstance(supplied, str) else None
        if isinstance(supplied, Mapping):
            source = supplied.get((inst, session), supplied.get(inst))
            if isinstance(source, Mapping):
                source = source.get(session)
        if source is None:
            source = catalog_builds.get((inst, session)) or getattr(catalog_entries.get(inst), "build_id", None)
        if source is not None:
            if not isinstance(source, str) or not source.strip():
                raise ValueError("source_build_ids must contain nonempty strings")
            builds[inst, session] = source
    return builds


def _resolve_and_fold_builds(
    values: pd.DataFrame, entries: Mapping[str, Any], builds: Mapping[Any, Any],
    supplied: str | Mapping | None, *, identity_scope: str, revision: Any, fallback_build: str,
) -> tuple[str | dict[str, Any], str | pd.Series | list[str]]:
    """Resolve and compactly fold source_build_id without O(N*T) expansion on uniform writes."""
    if isinstance(supplied, str):
        if not supplied.strip():
            raise ValueError("source_build_ids must contain nonempty strings")
        return supplied, supplied
    if supplied is None and not entries and not builds:
        if identity_scope == "incremental" and revision is None and not values.empty:
            raise ValueError("Incremental writes require a slot_data_fingerprint or source_build_ids")
        return fallback_build, fallback_build
    has_per_session = bool(builds) or (
        isinstance(supplied, Mapping) and any(isinstance(k, tuple) or isinstance(v, Mapping) for k, v in supplied.items())
    )
    if not has_per_session:
        inst_map: dict[str, str] = {}
        for inst in sorted(values["instrument_id"].unique().tolist()):
            src = supplied.get(inst) if isinstance(supplied, Mapping) else None
            if src is None:
                src = getattr(entries.get(inst), "build_id", None)
            if src is not None:
                if not isinstance(src, str) or not src.strip():
                    raise ValueError("source_build_ids must contain nonempty strings")
                inst_map[inst] = src
            elif identity_scope == "incremental" and revision is None:
                raise ValueError("Incremental writes require a slot_data_fingerprint or source_build_ids")
            else:
                inst_map[inst] = fallback_build
        uniq = set(inst_map.values())
        return (next(iter(uniq)), next(iter(uniq))) if len(uniq) == 1 else (inst_map, inst_map)

    pairs = sorted(set(zip(values["instrument_id"].tolist(), values["session_id"].tolist())))
    build_map = _build_ids(set(pairs), dict(entries), dict(builds), supplied)
    if identity_scope == "incremental" and revision is None and set(pairs) - build_map.keys():
        raise ValueError("Incremental writes require a slot_data_fingerprint or source_build_ids")
    pair_map = {pair: str(build_map.get(pair, fallback_build)) for pair in pairs}
    uniq = set(pair_map.values())
    if len(uniq) == 1:
        single = next(iter(uniq))
        return single, single
    per_inst: dict[str, set[str]] = {}
    for (inst, _), bid in pair_map.items():
        per_inst.setdefault(inst, set()).add(bid)
    if all(len(bids) == 1 for bids in per_inst.values()):
        inst_map = {inst: next(iter(bids)) for inst, bids in sorted(per_inst.items())}
        return inst_map, inst_map
    digest = hashlib.sha256()
    for inst, session in pairs:
        digest.update(_canonical_json([inst, session, pair_map[(inst, session)]]).encode("utf-8") + b"\n")
    folded: dict[str, Any] = {"format": "per_session_sha256.v1", "pair_count": len(pairs), "sha256": digest.hexdigest()}
    return folded, pair_map
