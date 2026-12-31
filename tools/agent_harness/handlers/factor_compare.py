"""Read-only comparison of computed factor values across old and new source revisions."""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from datetime import datetime
from glob import glob
import hashlib
import importlib.util
import math
import numbers
from pathlib import Path
import sys
from typing import Any
import uuid

import numpy as np
import pandas as pd

from tools.agent_harness import _json_io, runner
from tools.agent_harness.handlers.causal_gate import _default_instruments_for_slot, _resolve_slot_and_defaults
from tools.agent_harness.handlers.gates import (
    _AuthorizedTarget, _GateHandlerError, _assert_authorized_write_target,
    _is_writable_output_dir, _paths_overlap, _protected_directories, _write_authorized_json,
)
from tools.agent_harness.run_result import SCHEMA_VERSION, config_sha256, validate_execution_result_payload
from utils.causal_gate_window import GateWindowError, resolve_gate_window
from utils.data_store import validate_binding_contract
from utils.protected_paths import (
    expand_db_sidecar_paths, extract_binding_protected_paths,
    raw_output_root as _resolve_raw_output_root, validate_output_path,
)

COMPARISON_SUMMARY_SCHEMA_VERSION = "factor_revision_comparison.v1"
DEFAULT_RTOL, DEFAULT_ATOL, DEFAULT_MAX_MISMATCH_SAMPLES = 1e-7, 1e-9, 20
_BAR_KEYS = ["timestamp_utc", "instrument_id"]
_SLOT_CONFIG_KEYS = frozenset({"bars_csv", "time_series_analysis", "continuous_futures", "slot", "slot_id", "slot_config", "slot_db", "factor_store_root", "market_db"})
_PRECONDITION_EXCEPTIONS = (OSError, RuntimeError, ValueError, TypeError, LookupError)


class _PreconditionError(ValueError):
    """Input validation or path safety failure mapped to EXIT_PRECONDITION."""


def _finite_float_or_none(value: float | None) -> float | None:
    return float(value) if value is not None and math.isfinite(float(value)) else None


def _resolve_config_input_path(raw_val: str, config_dir: Path | None) -> Path:
    cand = Path(raw_val.strip()).expanduser()
    return cand.resolve() if cand.is_absolute() else ((config_dir / cand).resolve() if (config_dir is not None and (config_dir / cand).exists()) else runner._resolve_repo_relative_path(raw_val.strip()))

def _validate_tolerance(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(float(value)) or float(value) < 0.0:
        raise _PreconditionError(f"--{name} must be a finite non-negative number")
    return float(value)

def _validate_window(raw_start: Any, raw_end: Any) -> tuple[str, str]:
    dates = []
    for label, raw in (("start_date", raw_start), ("end_date", raw_end)):
        if not isinstance(raw, str) or not (text := raw.strip()):
            raise _PreconditionError(f"{label} must use YYYY-MM-DD format: {raw!r}")
        try:
            datetime.strptime(text, "%Y-%m-%d")
        except ValueError as exc:
            raise _PreconditionError(f"{label} must use YYYY-MM-DD format: {raw!r}") from exc
        dates.append(text)
    if dates[0] > dates[1]:
        raise _PreconditionError(f"start_date {dates[0]} exceeds end_date {dates[1]}")
    return dates[0], dates[1]


def _parse_instruments(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    items = [part.strip() for part in raw.split(",") if part.strip()]
    if not items or len(set(items)) != len(items):
        raise _PreconditionError("--instruments must contain distinct non-empty instrument IDs")
    return items

def _resolve_factor_path(raw: str, flag_name: str, *, require_exists: bool) -> Path:
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        raise _PreconditionError(f"{flag_name} must be a non-empty valid path")
    resolved = runner._resolve_repo_relative_path(raw.strip())
    if resolved.suffix != ".py" or (require_exists and not resolved.is_file()):
        raise _PreconditionError(f"{flag_name} must point to an existing .py file: {resolved}")
    return resolved

def _load_isolated_factor_class(file_path: Path, class_name: str | None, *, revision_tag: str) -> tuple[type, str, str]:
    """Load a FactorBase subclass under a collision-proof module name."""
    from backtest_and_analysis.factor_loader import FactorLoader
    from utils.numba_compat import normalize_numba_imports

    raw_bytes = file_path.read_bytes()
    file_sha256, stem = hashlib.sha256(raw_bytes).hexdigest(), "".join(ch if ch.isalnum() else "_" for ch in file_path.stem)
    module_name = f"_factor_compare_{revision_tag}_{stem}_{file_sha256[:12]}_{uuid.uuid4().hex[:8]}"
    if (spec := importlib.util.spec_from_file_location(module_name, str(file_path))) is None or spec.loader is None:
        raise ImportError(f"Unable to create import spec for factor file: {file_path}")
    loaded = False
    sys.modules[module_name] = (module := importlib.util.module_from_spec(spec))
    try:
        module.__factor_source_sha256__ = file_sha256
        exec(compile(normalize_numba_imports(raw_bytes.decode("utf-8"), inline=False), str(file_path), "exec"), module.__dict__)
        classes = FactorLoader._get_factor_classes_from_module(module_name, module)
        if class_name is not None:
            classes = [cls for cls in classes if cls.__name__ == class_name]
        if len(classes) != 1:
            raise ValueError(f"Expected one matching factor in {file_path} (got {len(classes)})")
        loaded = True
        return classes[0], module_name, file_sha256
    finally:
        if not loaded:
            sys.modules.pop(module_name, None)


def _to_strict_float_array(values: Any) -> np.ndarray:
    if isinstance(values, pd.DataFrame):
        return np.empty(values.shape, dtype=float) if values.empty else np.column_stack([_to_strict_float_array(values.iloc[:, i]) for i in range(values.shape[1])])
    series = values if isinstance(values, pd.Series) else pd.Series(values)
    if pd.api.types.is_bool_dtype(series.dtype) or pd.api.types.is_complex_dtype(series.dtype):
        raise TypeError(f"Factor values must be real numbers, got dtype {series.dtype}")
    if pd.api.types.is_numeric_dtype(series.dtype):
        return series.to_numpy(dtype=float, na_value=np.nan, copy=True)
    out = np.empty(len(series), dtype=float)
    for idx, item in enumerate(series.tolist()):
        if isinstance(item, numbers.Real) and not isinstance(item, bool):
            out[idx] = float(item)
        elif item is None or item is pd.NA or (isinstance(checked := pd.isna(item), (bool, np.bool_)) and bool(checked)):
            out[idx] = np.nan
        else:
            raise TypeError(f"Non-numeric factor value {item!r} ({type(item).__name__})")
    return out


def _compare_aligned_vectors(
    timestamps: Sequence[Any], assets: Sequence[str], old_vals: np.ndarray, new_vals: np.ndarray,
    in_old: np.ndarray, in_new: np.ndarray, *, rtol: float, atol: float, max_samples: int, is_bar: bool,
) -> dict[str, Any]:
    old_cnt, new_cnt = int(in_old.sum()), int(in_new.sum())
    common_mask, only_old, only_new = in_old & in_new, in_old & ~in_new, ~in_old & in_new
    old_c, new_c = old_vals[common_mask], new_vals[common_mask]
    old_nan, new_nan, any_inf = np.isnan(old_c), np.isnan(new_c), np.isinf(old_c) | np.isinf(new_c)
    nan_mis_c = (old_nan != new_nan) & ~any_inf
    both_fin_c = (~old_nan) & (~new_nan) & (~any_inf)
    val_mis_c = np.zeros(int(common_mask.sum()), dtype=bool)
    max_abs_diff = max_rel_diff = None
    if both_fin_c.any():
        ov, nv = old_c[both_fin_c], new_c[both_fin_c]
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            abs_diffs = np.abs(nv - ov)
            max_abs_diff = _finite_float_or_none(float(np.max(abs_diffs)))
            denom = np.where(ov != 0.0, np.abs(ov), np.abs(nv))
            max_rel_diff = _finite_float_or_none(float(np.max(np.where(denom > 0.0, abs_diffs / denom, 0.0))))
            val_mis_c[both_fin_c] = ~np.isclose(ov, nv, rtol=rtol, atol=atol, equal_nan=False)

    reasons = np.full(len(timestamps), "", dtype=object)
    reasons[only_old], reasons[only_new] = "only_in_old", "only_in_new"
    c_idx = np.flatnonzero(common_mask)
    if c_idx.size:
        reasons[c_idx[any_inf]], reasons[c_idx[nan_mis_c]], reasons[c_idx[val_mis_c]] = "non_finite", "nan_mismatch", "value_mismatch"
    mis_idx, samples = np.flatnonzero(reasons != ""), []
    for i in map(int, mis_idx[:max_samples]):
        stamp = pd.Timestamp(timestamps[i])
        utc = stamp.tz_convert("UTC") if (is_bar and stamp.tzinfo is not None) else stamp
        ov_i, nv_i = (float(old_vals[i]) if in_old[i] else float("nan")), (float(new_vals[i]) if in_new[i] else float("nan"))
        samples.append({"timestamp": utc.isoformat() if is_bar else utc.strftime("%Y-%m-%d"), "date": utc.strftime("%Y-%m-%d"), "asset": str(assets[i]), "code": str(assets[i]), "reason": str(reasons[i]), "old_value": ov_i if (in_old[i] and math.isfinite(ov_i)) else None, "new_value": nv_i if (in_new[i] and math.isfinite(nv_i)) else None, "abs_diff": _finite_float_or_none(abs(nv_i - ov_i)) if (in_old[i] and in_new[i] and math.isfinite(ov_i) and math.isfinite(nv_i)) else None})
    mis_cnt = int(mis_idx.size)
    equivalent, reason = ((False, "empty_factor_output") if (old_cnt == 0 and new_cnt == 0) else (False, "mismatch") if mis_cnt else (False, "no_comparable_finite_values") if not both_fin_c.any() else (True, "equivalent"))
    summary = {"old_point_count": old_cnt, "new_point_count": new_cnt, "common_points": int(common_mask.sum()), "only_in_old_count": int(only_old.sum()), "only_in_new_count": int(only_new.sum()), "nan_mismatch_count": int(nan_mis_c.sum()), "non_finite_count": int(any_inf.sum()), "value_mismatch_count": int(val_mis_c.sum()), "mismatch_count": mis_cnt, "max_abs_diff": max_abs_diff, "max_rel_diff": max_rel_diff}
    return {"equivalent": equivalent, "reason": reason, "tolerances": {"rtol": rtol, "atol": atol}, "summary": summary, "mismatch_samples": samples, "mismatch_samples_truncated": mis_cnt > max_samples, "max_mismatch_samples": max_samples}


def _normalize_frame(df: pd.DataFrame, label: str, *, is_bar: bool) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{label} factor output must be a DataFrame")
    if is_bar:
        if df.empty:
            return pd.DataFrame({"timestamp_utc": pd.Series(dtype="datetime64[ns, UTC]"), "instrument_id": pd.Series(dtype=object), "factor_value": pd.Series(dtype=float)})
        if not {*_BAR_KEYS, "factor_value"}.issubset(df.columns):
            raise ValueError(f"{label} Bar factor output missing required columns")
        out = df[[*_BAR_KEYS, "factor_value"]].copy()
        out["timestamp_utc"], out["instrument_id"] = pd.to_datetime(out["timestamp_utc"], utc=True, errors="raise"), out["instrument_id"].astype(str)
        if out["timestamp_utc"].isna().any() or out["instrument_id"].eq("").any() or out.duplicated(_BAR_KEYS).any():
            raise ValueError(f"{label} Bar factor output contains missing or duplicate keys")
        out["factor_value"] = _to_strict_float_array(out["factor_value"])
        return out.sort_values(_BAR_KEYS, kind="mergesort").reset_index(drop=True)
    if df.empty:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="date"), columns=pd.Index([], dtype=object))
    if not df.index.is_unique or not df.columns.is_unique:
        raise ValueError(f"{label} factor output contains duplicate index or column keys")
    idx, cols = pd.to_datetime(df.index, errors="raise"), pd.Index([str(c) for c in df.columns], dtype=object)
    if idx.hasnans or not cols.is_unique or any(not c for c in cols):
        raise ValueError(f"{label} factor output has invalid dates or duplicate/empty asset labels")
    return df.set_axis(idx, axis=0).set_axis(cols, axis=1).sort_index().sort_index(axis=1)

def compare_factor_outputs(old_df: pd.DataFrame, new_df: pd.DataFrame, *, is_bar: bool, rtol: float = DEFAULT_RTOL, atol: float = DEFAULT_ATOL, max_samples: int = DEFAULT_MAX_MISMATCH_SAMPLES) -> dict[str, Any]:
    """Compare two factor outputs (wide date x code panels or long Bar frames)."""
    empty_f, empty_b = np.empty(0, dtype=float), np.empty(0, dtype=bool)
    if is_bar:
        m = _normalize_frame(old_df, "old", is_bar=True).rename(columns={"factor_value": "_old"}).merge(_normalize_frame(new_df, "new", is_bar=True).rename(columns={"factor_value": "_new"}), on=_BAR_KEYS, how="outer", indicator=True, validate="one_to_one")
        m = m.sort_values(_BAR_KEYS, kind="mergesort").reset_index(drop=True) if not m.empty else m
        return _compare_aligned_vectors(m["timestamp_utc"].tolist() if not m.empty else [], m["instrument_id"].tolist() if not m.empty else [], m["_old"].to_numpy(dtype=float, na_value=np.nan) if not m.empty else empty_f, m["_new"].to_numpy(dtype=float, na_value=np.nan) if not m.empty else empty_f, m["_merge"].isin(["both", "left_only"]).to_numpy(dtype=bool) if not m.empty else empty_b, m["_merge"].isin(["both", "right_only"]).to_numpy(dtype=bool) if not m.empty else empty_b, rtol=rtol, atol=atol, max_samples=max_samples, is_bar=True)
    old_w, new_w = _normalize_frame(old_df, "old", is_bar=False), _normalize_frame(new_df, "new", is_bar=False)
    old_tz, new_tz = getattr(old_w.index, "tz", None), getattr(new_w.index, "tz", None)
    if not old_w.empty and not new_w.empty and (old_tz is None) != (new_tz is None):
        (old_w if old_tz is None else new_w).index = (old_w if old_tz is None else new_w).index.tz_localize(new_tz if old_tz is None else old_tz)
    all_dates, all_cols = old_w.index.union(new_w.index).sort_values(), old_w.columns.union(new_w.columns).sort_values()
    if not len(all_dates) or not len(all_cols):
        return _compare_aligned_vectors([], [], empty_f, empty_f, empty_b, empty_b, rtol=rtol, atol=atol, max_samples=max_samples, is_bar=False)
    return _compare_aligned_vectors([d for d in all_dates for _ in range(len(all_cols))], list(all_cols) * len(all_dates), _to_strict_float_array(old_w.reindex(index=all_dates, columns=all_cols)).ravel(), _to_strict_float_array(new_w.reindex(index=all_dates, columns=all_cols)).ravel(), np.outer(all_dates.isin(old_w.index), all_cols.isin(old_w.columns)).ravel(), np.outer(all_dates.isin(new_w.index), all_cols.isin(new_w.columns)).ravel(), rtol=rtol, atol=atol, max_samples=max_samples, is_bar=False)


def _run_causal_gate_if_needed(factor: Any, *, causal_gate_window_years=None) -> None:
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.factor_base import FactorBase
    from utils.factor_core.slot_execution_mode import fast_path_request_status, supports_pit_replay_fallback
    bar_grid = bool(getattr(getattr(factor, "_frequency_route", None), "bar_grid", False))
    if not fast_path_request_status(factor, FactorBase, bar_grid=bar_grid)[0] and getattr(factor, "CAUSAL_VECTORIZED", None) is not True:
        return
    gate = verify_factor_causality(
        factor, on_failure="fallback" if supports_pit_replay_fallback(factor) else "reject",
        apply_to_factor=True, use_cache=False, causal_gate_window_years=causal_gate_window_years,
    )
    if not gate.ok:
        raise RuntimeError(f"Causal fast-path gate rejected {gate.factor_name}: {gate.failure_reason}")


def _extract_bar_values_with_non_finite(factor: Any) -> pd.DataFrame:
    """Replay causal Bar evaluation retaining non-finite floats so comparator reports C3/EXIT_QUALITY_GATE."""
    from utils.contracts.factor_bridge import incomplete_bar_keys
    from utils.factor_core.bar_bridge import _AVAILABLE, _pool_mask, _read_slot_bars_uncached, _remember_market_bars
    clock, replay_mod = factor._slot_clock(), factor._slot_replay_module()
    empty = clock.iloc[:0][_BAR_KEYS].assign(factor_value=pd.Series(dtype=float))
    if clock.empty:
        return empty
    clock_ns, incomplete, chunks = replay_mod.utc_ns(clock[_AVAILABLE]), set(incomplete_bar_keys(_read_slot_bars_uncached(factor, expected=clock)[1])), []
    for cutoff, target in clock.groupby(_AVAILABLE, sort=True):
        c_ns = int((cutoff.tz_convert("UTC") if cutoff.tzinfo is not None else cutoff.tz_localize("UTC")).value)
        factor._slot_input_window = (replay_mod.slice_clock_pit_window(factor, clock.iloc[np.flatnonzero(clock_ns <= c_ns)]), cutoff)
        try:
            bars, raw, cals = _read_slot_bars_uncached(factor); _remember_market_bars(factor, bars, raw, cals)
            pool_mask = _pool_mask(factor, raw) if factor.use_dynamic_pool else None
            calc = raw if pool_mask is None or factor.dynamic_pool_mode == "factor" else raw.loc[pool_mask]
            raw_out = None if calc.empty else factor.calculate_factor(calc)
            if isinstance(raw_out, pd.DataFrame) and {*_BAR_KEYS, "factor_value"}.issubset(raw_out.columns):
                long = raw_out[[*_BAR_KEYS, "factor_value"]].copy()
            elif isinstance(raw_out, pd.DataFrame) and isinstance(raw_out.index, pd.DatetimeIndex):
                long = raw_out.rename_axis(index="timestamp_utc", columns="instrument_id").reset_index().melt(id_vars="timestamp_utc", var_name="instrument_id", value_name="factor_value")
            else:
                long = empty.copy()
            long["timestamp_utc"], long["factor_value"] = pd.to_datetime(long["timestamp_utc"], utc=True, errors="raise"), _to_strict_float_array(long["factor_value"])
            merged = raw[_BAR_KEYS].merge(long, on=_BAR_KEYS, how="left", validate="one_to_one")
            fv = merged["factor_value"].to_numpy(dtype=float, na_value=np.nan, copy=True)
            fv[~raw["observed"].to_numpy() | (~pool_mask if pool_mask is not None and factor.dynamic_pool_mode in ("factor", "both") else False)] = np.nan
            chunks.append(target[_BAR_KEYS].reset_index(drop=True).merge(merged.assign(factor_value=fv), on=_BAR_KEYS, how="left", validate="one_to_one"))
        finally:
            factor.__dict__.pop("_slot_input_window", None)
    out = pd.concat(chunks, ignore_index=True) if chunks else empty
    if incomplete and not out.empty:
        out.loc[pd.MultiIndex.from_arrays([out["timestamp_utc"].dt.as_unit("ns").astype("int64"), out["instrument_id"]]).isin(incomplete), "factor_value"] = np.nan
    return out.sort_values(_BAR_KEYS).reset_index(drop=True)


def _resolve_slot_bindings(args: argparse.Namespace, raw_config: Mapping[str, Any] | None, config_path: Path | None) -> tuple[Any, str | None, Path | None, str | None, Path, Any, Path]:
    """Resolve Slot declaration and execution-aligned absolute slot_db path once."""
    from slots.research import resolve_research_slot

    cfg = raw_config or {}
    cli_slot, cli_slot_db = getattr(args, "slot", None), getattr(args, "slot_db", None)
    slot_arg = cli_slot if cli_slot is not None else (cfg["slot"] if cfg.get("slot") is not None else cfg.get("slot_config"))
    slot_id = getattr(args, "slot_id", None) or cfg.get("slot_id")
    raw_slot_db = cli_slot_db if cli_slot_db is not None else (cfg.get("slot_db") or cfg.get("duckdb_path"))
    market_db = getattr(args, "market_db", None) or cfg.get("market_db")
    for label, val in (("slot", slot_arg), ("slot-id", slot_id), ("slot-db", raw_slot_db), ("market-db", market_db)):
        if isinstance(val, str) and "\x00" in val:
            raise _PreconditionError(f"--{label} must not contain NUL bytes")
    base_dir = config_path.parent if (config_path is not None and cli_slot is None) else runner._workspace_root()
    try:
        frozen_slot, resolved_base = resolve_research_slot(slot_arg, slot_id, base_dir)
    except _PRECONDITION_EXCEPTIONS as exc:
        raise _PreconditionError(str(exc)) from exc
    resolved_slot_db: Path | None = None
    if raw_slot_db is not None:
        if not isinstance(raw_slot_db, str) or not raw_slot_db.strip():
            raise _PreconditionError("--slot-db must be a non-empty path")
        resolved_slot_db = ((resolved_base / Path(raw_slot_db).expanduser()).resolve() if (market_db is not None or cli_slot_db is None) else Path(raw_slot_db).expanduser().resolve())
        if not resolved_slot_db.is_file():
            raise _PreconditionError(f"Slot database file not found: {resolved_slot_db}")
    return slot_arg, slot_id, resolved_slot_db, market_db, base_dir, frozen_slot, resolved_base


def _run_slot_comparison(args: argparse.Namespace, raw_config: Mapping[str, Any] | None, config_path: Path | None, old_cls: type, new_cls: type) -> tuple[pd.DataFrame, pd.DataFrame, bool, dict[str, Any], dict[str, Any], str]:
    from utils.contracts.bar_contracts import ContractValidationError
    from utils.contracts.factor_bridge import bar_factor_frame
    from utils.factor_core.bar_bridge import _session_rollup

    cfg = raw_config or {}
    slot_arg, slot_id, resolved_slot_db, market_db, base_dir, _, _ = _resolve_slot_bindings(args, raw_config, config_path)
    if slot_arg is None and slot_id is None and market_db is None:
        raise _PreconditionError("Slot evaluation requires --slot, --slot-id, or --market-db")
    with ExitStack() as stack:
        try:
            slot, _ = _resolve_slot_and_defaults(slot_arg=slot_arg, slot_id=slot_id, slot_db=(str(resolved_slot_db) if resolved_slot_db is not None else None), market_db=market_db, base_dir=base_dir, stack=stack)
        except (OSError, ValueError, TypeError, LookupError) as exc:
            raise _PreconditionError(str(exc)) from exc
        if (sessions := slot.calendar.sessions()).empty:
            raise _PreconditionError("Slot calendar has no sessions")
        start_date, end_date = _validate_window(getattr(args, "start_date", None) or cfg.get("start_date") or sessions[0].strftime("%Y-%m-%d"), getattr(args, "end_date", None) or cfg.get("end_date") or sessions[-1].strftime("%Y-%m-%d"))
        feed_freq = getattr(slot.bar_feed, "frequency", None)
        frequency = getattr(args, "frequency", None) or cfg.get("frequency") or (feed_freq.canonical if feed_freq else "1d")
        analysis_mode = getattr(args, "analysis_mode", None) or cfg.get("analysis_mode") or "time_series"
        view, slot_exec_mode = getattr(args, "view", None) or cfg.get("view") or getattr(slot.bar_feed, "view", "ETH"), getattr(args, "slot_execution_mode", None) or cfg.get("slot_execution_mode")
        explicit_insts, req_pools = _parse_instruments(getattr(args, "instruments", None)), list(getattr(args, "pool", None) or ())
        if explicit_insts is not None:
            instruments, pool_mode, pool_name = explicit_insts, "instruments", None
        elif req_pools:
            static = getattr(slot.universe, "static", None)
            if len(req_pools) != 1 or not isinstance(static, Mapping) or not static.get(req_pools[0]):
                raise _PreconditionError(f"Unknown or ambiguous Slot static pool: {req_pools!r}")
            instruments, pool_mode, pool_name = list(static[req_pools[0]]), "slot_static_pool", req_pools[0]
        elif isinstance(cfg.get("instruments"), list) and cfg["instruments"]:
            instruments = [str(item).strip() for item in cfg["instruments"] if str(item).strip()]
            if len(set(instruments)) != len(instruments):
                raise _PreconditionError("config.instruments must contain distinct non-empty IDs")
            pool_mode, pool_name = "config_instruments", None
        else:
            try:
                instruments, pool_mode, pool_name = _default_instruments_for_slot(slot, None), "slot_default", None
            except ValueError as exc:
                raise _PreconditionError(str(exc)) from exc
        gate_years = resolve_gate_window(cfg)
        outputs: list[tuple[pd.DataFrame, bool]] = []
        for cls in (old_cls, new_cls):
            factor = cls(None, cls.__name__, start_date, end_date, stock_pool=instruments, cache_dir=None, use_duckdb_cache=False, slot=slot, data_frequency=frequency, analysis_mode=analysis_mode, session_view=view, slot_execution_mode=slot_exec_mode)
            is_bar = bool(factor._frequency_route.bar_grid and not _session_rollup(factor))
            try:
                try:
                    _run_causal_gate_if_needed(factor, causal_gate_window_years=gate_years)
                    frame = bar_factor_frame(factor.get_bar_factor_frame(force_recalculate=True)) if is_bar else factor.get_factor_values(force_recalculate=True)
                except ContractValidationError as exc:
                    if not (is_bar and "infinite" in str(exc).lower()):
                        raise
                    frame = _extract_bar_values_with_non_finite(factor)
                outputs.append((frame, is_bar))
            finally:
                factor.close()
        if outputs[0][1] != outputs[1][1]:
            raise ValueError("Old and new revisions disagree on Bar vs Panel output mode")
    is_bar = outputs[0][1]
    return outputs[0][0], outputs[1][0], is_bar, {"start_date": start_date, "end_date": end_date, "frequency": frequency, "analysis_mode": analysis_mode, "view": view, "slot_id": slot.slot_id}, {"mode": pool_mode, "pool_name": pool_name, "instruments": list(instruments), "period_count": None}, ("slot_bar" if is_bar else "slot_panel")


def _build_factor_meta(path: Path, sha: str | None, cls_name: str | None) -> dict[str, Any]:
    return {"path": str(path), "sha256": sha, "class_name": cls_name}


def _explicit_config_duckdb_paths(raw_config: Mapping[str, Any] | None) -> tuple[str, ...]:
    """Return non-empty duckdb_path strings explicitly declared by the caller config."""
    if not isinstance(raw_config, Mapping):
        return ()
    candidates = [
        section.get("duckdb_path")
        for section in (
            raw_config,
            *(raw_config[k] for k in ("database", "analysis_settings") if isinstance(raw_config.get(k), Mapping)),
        )
    ]
    return tuple(val.strip() for val in candidates if isinstance(val, str) and val.strip())


def _run_daily_comparison(args: argparse.Namespace, raw_config: Mapping[str, Any] | None, config_path: Path | None, old_cls: type, new_cls: type) -> tuple[pd.DataFrame, pd.DataFrame, bool, dict[str, Any], dict[str, Any], str]:
    from run_analysis_main import _extract_pool_stock_filters, _factor_data_start_date, _load_pool_snapshot
    from tools.agent_harness.result_content import resolve_effective_analysis_config
    from utils.config import load_pit_config
    from utils.data_store import connect_read_only
    from utils.dynamic_stock_pool import DynamicStockPoolManager

    req_pools = list(getattr(args, "pool", None) or ())
    effective = resolve_effective_analysis_config(raw_config, config_path=config_path, pools=req_pools, filter_pools=bool(req_pools), parse_pool_filters=False)
    for key in ("duckdb_path", "start_date", "end_date", "code_list"):
        if raw_config is not None and effective.get(key) is None and raw_config.get(key) is not None:
            effective[key] = raw_config[key]
    if getattr(args, "market_db", None):
        db_from_binding = _resolve_market_db_strict(args.market_db)
        cfg_dir = config_path.parent if config_path else None
        for declared_db in _explicit_config_duckdb_paths(raw_config):
            if _resolve_config_input_path(declared_db, cfg_dir) != db_from_binding:
                raise _PreconditionError("--market-db conflicts with config duckdb_path")
        effective["duckdb_path"] = str(db_from_binding)
    if not isinstance(raw_db := effective.get("duckdb_path"), str) or not raw_db.strip():
        raise _PreconditionError("duckdb_path is required for daily factor comparison")
    if not (duckdb_path := _resolve_config_input_path(raw_db, config_path.parent if config_path else None)).is_file():
        raise _PreconditionError(f"DuckDB database not found: {duckdb_path}")
    start_date, end_date = _validate_window(getattr(args, "start_date", None) or effective.get("start_date"), getattr(args, "end_date", None) or effective.get("end_date"))
    effective.update(start_date=start_date, end_date=end_date, duckdb_path=str(duckdb_path))
    explicit_insts = _parse_instruments(getattr(args, "instruments", None))
    pool_name = pool_cfg = code_list = None
    if (effective.get("use_dynamic_pools") or effective.get("dynamic_pools") or req_pools) and explicit_insts is None:
        enabled = {n: dict(c) for n, c in (effective.get("dynamic_pools") or {}).items() if isinstance(c, Mapping) and c.get("enabled", True)}
        if req_pools and (len(req_pools) != 1 or req_pools[0] not in enabled):
            raise _PreconditionError("Specify a single valid enabled --pool for compare-factor-revisions")
        if not req_pools and len(enabled) != 1:
            raise _PreconditionError("Config defines multiple enabled dynamic pools; pass --pool to select one")
        pool_name = req_pools[0] if req_pools else next(iter(enabled))
        pool_cfg = enabled[pool_name]
    else:
        if req_pools:
            raise _PreconditionError("--pool cannot be combined with --instruments")
        raw_codes = explicit_insts if explicit_insts is not None else effective.get("code_list")
        if not (isinstance(raw_codes, list) and raw_codes):
            raise _PreconditionError("Daily static comparison requires code_list or --instruments")
        code_list = [str(c).strip() for c in raw_codes if str(c).strip()]
        if len(code_list) != len(raw_codes) or len(set(code_list)) != len(code_list):
            raise _PreconditionError("code_list must contain distinct non-empty instrument IDs")

    pit_cfg = load_pit_config(effective)
    db_kw = dict(fundamental_table=effective.get("fundamental_table", "factor_data"), price_table=effective.get("price_table", "price_data"), db_backend="duckdb", duckdb_path=str(duckdb_path), parquet_dir=effective.get("parquet_dir"), data_config_path=effective.get("data_config_path"), source_policy=effective.get("source_policy"), use_duckdb_cache=False)
    with ExitStack() as stack:
        engine = connect_read_only(str(duckdb_path))
        stack.callback(engine.close)
        monthly_pools: dict[str, list[str]] | None = None
        if pool_cfg is not None:
            filters = _extract_pool_stock_filters(pool_cfg)
            sched_kw = dict(sort_by=pool_cfg.get("sort_by"), ascending=pool_cfg.get("ascending", False), rebalance_period_months=pool_cfg.get("rebalance_period_months", 1), rebalance_schedule=pool_cfg.get("rebalance_schedule", "quarterly"))
            precalc = _load_pool_snapshot(effective, [pool_cfg]) or {} if (effective.get("pool_snapshot_read_only") and effective.get("pool_snapshot_path")) else {}
            if isinstance(precalc.get(pool_name), dict):
                monthly_pools = precalc[pool_name]
            else:
                dsp = DynamicStockPoolManager(None, **db_kw)
                try:
                    monthly_pools = dsp.get_stock_pools_for_period(start_date, end_date, filters, pool_cfg.get("max_stocks"), **sched_kw)
                finally:
                    if (adapter := getattr(dsp, "_duckdb_adapter", None)) is not None:
                        adapter.close()
            if not isinstance(monthly_pools, dict):
                raise _PreconditionError(f"Dynamic pool {pool_name!r} returned invalid schedule")
            pool_meta = {"mode": "dynamic", "pool_name": pool_name, "instruments": sorted({c for cs in monthly_pools.values() for c in (cs or ())}), "period_count": len(monthly_pools)}
        else:
            pool_meta = {"mode": "static", "pool_name": None, "instruments": list(code_list), "period_count": None}
        gate_years = resolve_gate_window(effective)
        frames: list[pd.DataFrame] = []
        common_kw = dict(cache_dir=None, pit_enabled=bool(pit_cfg.get("enabled", True)), pit_factor_column=str(pit_cfg.get("factor_column", "factor")), **db_kw)
        for cls in (old_cls, new_cls):
            f_start = _factor_data_start_date(cls, effective) if effective.get("factor_history_start_date") else start_date
            extra_kw = dict(factor_name=f"{cls.__name__}_{pool_name}", use_dynamic_pool=True, stock_filters=filters, max_stocks_per_month=pool_cfg.get("max_stocks"), monthly_stock_pools=monthly_pools, **sched_kw) if pool_cfg is not None else dict(factor_name=cls.__name__, stock_pool=code_list)
            factor = cls(db_connection=engine, start_date=f_start, end_date=end_date, **extra_kw, **common_kw)
            try:
                _run_causal_gate_if_needed(factor, causal_gate_window_years=gate_years)
                df = factor.get_factor_values_unfiltered(force_recalculate=True) if pool_cfg is not None else factor.get_factor_values(force_recalculate=True)
                if not df.empty:
                    dates = pd.to_datetime(df.index)
                    df = df.loc[(dates >= pd.Timestamp(start_date)) & (dates <= pd.Timestamp(end_date))]
                    if pool_cfg is not None:
                        df = factor._apply_dynamic_pool_to_factor_df(df) if monthly_pools else df.where(False)
                frames.append(df)
            finally:
                factor.close()
    return frames[0], frames[1], False, {"start_date": start_date, "end_date": end_date, "frequency": getattr(args, "frequency", None) or effective.get("data_frequency", "daily"), "analysis_mode": getattr(args, "analysis_mode", None) or "cross_sectional", "view": getattr(args, "view", None) or "ETH", "slot_id": None}, pool_meta, ("daily_dynamic" if pool_cfg is not None else "daily_static")


def _is_slot_mode(args: argparse.Namespace, raw_config: Mapping[str, Any] | None) -> bool:
    if getattr(args, "slot", None) or getattr(args, "slot_id", None) or getattr(args, "slot_db", None):
        return True
    if raw_config is not None:
        if raw_config.keys() & _SLOT_CONFIG_KEYS or raw_config.get("analysis_mode") == "time_series":
            return True
        if any(k in raw_config for k in ("duckdb_path", "database", "dynamic_pools", "code_list")):
            return False
    return bool(getattr(args, "market_db", None))


def _resolve_market_db_strict(val: Any) -> Path:
    from utils.market_db.research import resolve_research_market_db
    if not isinstance(val, str) or not val.strip() or "\x00" in val:
        raise _PreconditionError("--market-db must be a non-empty db_id")
    try:
        resolved = resolve_research_market_db(val.strip())
    except _PRECONDITION_EXCEPTIONS as exc:
        raise _PreconditionError(str(exc)) from exc
    if not resolved.is_file():
        raise _PreconditionError(f"Market database file not found: {resolved}")
    return resolved


def _append_protected_path(path: Path, out: list[Path], *, include_sidecars: bool = True) -> None:
    if include_sidecars:
        out.extend(expand_db_sidecar_paths(path))
    else:
        out.append(path.resolve())


def _extract_config_binding_paths(contract: Any) -> tuple[Path, ...]:
    if not isinstance(contract, Mapping):
        raise _PreconditionError("config.data_bindings must be a JSON object")
    try:
        validated = validate_binding_contract(dict(contract))
        return extract_binding_protected_paths(validated, repo_root=runner.REPO_ROOT, include_outputs=True)
    except _PRECONDITION_EXCEPTIONS as exc:
        raise _PreconditionError(f"Invalid config.data_bindings contract: {exc}") from exc


def _collect_slot_protected_inputs(args: argparse.Namespace, raw_config: Mapping[str, Any] | None, config_path: Path | None, out: list[Path]) -> None:
    from slots import is_native_slot_provider
    from utils.slots.schema import _COMPONENTS

    slot_arg, _, resolved_slot_db, market_db, base_dir, frozen_slot, resolved_base = _resolve_slot_bindings(args, raw_config, config_path)
    if isinstance(slot_arg, str) and slot_arg.strip() and slot_arg != "jq_ashare_local":
        _append_protected_path((base_dir / Path(slot_arg).expanduser()).resolve(), out, include_sidecars=False)
    if market_db is not None:
        _append_protected_path(_resolve_market_db_strict(market_db), out)
    if resolved_slot_db is not None:
        _append_protected_path(resolved_slot_db, out)
    elif is_native_slot_provider(frozen_slot.bar_feed.provider) and market_db is None:
        raise _PreconditionError("Native Slot requires --slot-db or --market-db")

    def _protect(comp_name: str, val: Any, label: str, *, sidecars: bool, require_file: bool) -> None:
        if not isinstance(val, str) or not val.strip() or "\x00" in val:
            raise _PreconditionError(f"Slot {comp_name} {label} must be a non-empty valid path")
        resolved = (resolved_base / Path(val).expanduser()).resolve()
        if not (resolved.is_file() if require_file else resolved.exists()):
            raise _PreconditionError(f"Slot {comp_name} {label} source not found: {resolved}")
        _append_protected_path(resolved, out, include_sidecars=sidecars)

    def _protect_seq(comp_name: str, seq: Any, *, require_nonempty: bool, require_file: bool) -> None:
        if not isinstance(seq, (tuple, list)) or (require_nonempty and not seq):
            raise _PreconditionError(f"Slot {comp_name} options.paths must be a {'non-empty ' if require_nonempty else ''}sequence")
        for item in seq:
            _protect(comp_name, item, "options.paths", sidecars=False, require_file=require_file)

    for comp_name in _COMPONENTS:
        prov, opts = (comp := getattr(frozen_slot, comp_name)).provider, comp.options
        if prov == "csv_files":
            _protect_seq(comp_name, opts.get("paths"), require_nonempty=True, require_file=True)
        elif prov == "duckdb_table":
            if (raw_p := opts.get("path")) is not None:
                _protect(comp_name, raw_p, "options.path", sidecars=True, require_file=True)
            elif market_db is None:
                raise _PreconditionError(f"Slot {comp_name} duckdb_table requires options.path or --market-db")
        elif prov == "parquet_glob":
            if not isinstance(raw_pat := opts.get("path"), str) or not raw_pat.strip() or "\x00" in raw_pat:
                raise _PreconditionError(f"Slot {comp_name} parquet_glob requires a non-empty options.path pattern")
            try:
                matched = sorted(Path(m).resolve() for m in glob(str(resolved_base / Path(raw_pat).expanduser()), recursive=True))
            except (OSError, RuntimeError, ValueError, TypeError) as exc:
                raise _PreconditionError(f"Invalid Slot {comp_name} parquet_glob {raw_pat!r}: {exc}") from exc
            if not matched or any(not m.exists() for m in matched):
                raise _PreconditionError(f"Slot {comp_name} parquet_glob matched no existing files: {raw_pat!r}")
            for match in matched:
                _append_protected_path(match, out, include_sidecars=False)
        else:
            if (raw_p := opts.get("path")) is not None:
                _protect(comp_name, raw_p, "options.path", sidecars=True, require_file=False)
            if (raw_ps := opts.get("paths")) is not None:
                _protect_seq(comp_name, raw_ps, require_nonempty=False, require_file=False)


def _collect_protected_inputs(args: argparse.Namespace, raw_config: Mapping[str, Any] | None, config_path: Path | None, base_inputs: Sequence[Path]) -> list[Path]:
    out, cfg_dir = list(base_inputs), (config_path.parent if config_path is not None else None)
    if isinstance(raw_config, Mapping) and raw_config.get("data_bindings") is not None:
        out.extend(_extract_config_binding_paths(raw_config["data_bindings"]))
    if _is_slot_mode(args, raw_config) or any(getattr(args, k, None) is not None for k in ("slot", "slot_id", "slot_db")):
        _collect_slot_protected_inputs(args, raw_config, config_path, out)
    elif (cli_market_db := getattr(args, "market_db", None)) is not None:
        _append_protected_path(_resolve_market_db_strict(cli_market_db), out)
    if isinstance(raw_config, Mapping):
        for m in (raw_config, *(raw_config[k] for k in ("analysis_settings", "database") if isinstance(raw_config.get(k), Mapping))):
            for key in ("duckdb_path", "database", "parquet_dir", "data_config_path", "pool_config_path", "pool_snapshot_path", "factor_store_root", "market_db"):
                if isinstance(val := m.get(key), str) and (s := val.strip()):
                    if "\x00" in s:
                        raise _PreconditionError(f"config.{key} must not contain NUL bytes")
                    _append_protected_path(_resolve_market_db_strict(s) if key == "market_db" else _resolve_config_input_path(s, cfg_dir), out)
    return list(dict.fromkeys(out))


def handle_compare_factor_revisions(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    """Execute or dry-run `compare-factor-revisions` and return (execution_result.v1, exit_code)."""
    action, raw_run_id, raw_output_root = "compare-factor-revisions", str(getattr(args, "run_id", "") or ""), str(getattr(args, "output_root", "") or "")
    invalid_run_id = bool(raw_run_id and ("\x00" in raw_run_id or raw_run_id.strip() != raw_run_id or "/" in raw_run_id or "\\" in raw_run_id or raw_run_id in (".", "..")))
    output_err: _PreconditionError | None = None
    try:
        if "\x00" in raw_output_root:
            raise _PreconditionError("--output-root path must not contain NUL bytes")
        raw_root = _resolve_raw_output_root(raw_output_root, default_root=runner._default_output_root())
        resolved_root = validate_output_path(raw_root, label="--output-root", protected=_protected_directories(), expect_dir=True)
        output_dir = runner._output_dir(action, resolved_root, "" if invalid_run_id else raw_run_id)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        output_dir, output_err = runner._output_dir(action, runner._default_output_root(), ""), (exc if isinstance(exc, _PreconditionError) else _PreconditionError(str(exc)))
    run_id, execution_id = output_dir.parent.parent.name, output_dir.name
    protected_inputs, auth_exec, auth_json_out, request_sha, loaded_modules = [], None, None, None, []
    exec_path, req_path, sum_path = output_dir / "execution_result.json", output_dir / "request.json", output_dir / "comparison_summary.json"
    forbidden_all, payload, exit_code = (exec_path, req_path, sum_path), None, runner.EXIT_EXECUTION
    _build_payload = lambda *, ok, metrics, artifacts=(), errors=(), cfg_sha=None: {"schema_version": SCHEMA_VERSION, "command": action, "run_id": run_id, "execution_id": execution_id, "config_sha256": cfg_sha, "execution": {"expected": 1, "completed": int(ok), "failed": int(not ok), "errors": list(errors), "status": "succeeded" if ok else "failed"}, "metrics": metrics, "artifacts": list(artifacts)}
    _err_payload = lambda err, *, reason, cfg_sha=None: _build_payload(ok=False, cfg_sha=cfg_sha, errors=[{"item": action, "error": str(err)}], metrics={"dry_run": bool(getattr(args, "dry_run", False)), "equivalent": None, "reason": reason, "error_code": reason, "exception_type": type(err).__name__})

    phase = "factor_compare_execution_failed"
    try:
        if output_err is not None:
            raise output_err
        if invalid_run_id:
            raise _PreconditionError(f"Invalid --run-id: {raw_run_id!r}")
        rtol, atol = _validate_tolerance("rtol", getattr(args, "rtol", DEFAULT_RTOL)), _validate_tolerance("atol", getattr(args, "atol", DEFAULT_ATOL))
        raw_max = getattr(args, "max_mismatch_samples", DEFAULT_MAX_MISMATCH_SAMPLES)
        if isinstance(raw_max, bool) or not isinstance(raw_max, numbers.Integral) or int(raw_max) < 1:
            raise _PreconditionError("--max-mismatch-samples must be an integer >= 1")
        max_samples, dry_run = int(raw_max), bool(getattr(args, "dry_run", False))
        old_path, new_path = _resolve_factor_path(getattr(args, "old_factor", ""), "--old-factor", require_exists=not dry_run), _resolve_factor_path(getattr(args, "new_factor", ""), "--new-factor", require_exists=not dry_run)
        if (raw_cfg := getattr(args, "config", None)) and "\x00" in str(raw_cfg):
            raise _PreconditionError("--config must not contain NUL bytes")
        config_path, raw_config = (runner._resolve_repo_relative_path(str(raw_cfg)) if raw_cfg else None), None
        if config_path is not None:
            if config_path.is_file():
                try:
                    raw_config = _json_io._safe_read_json(config_path)
                except (OSError, RuntimeError, ValueError, TypeError) as exc:
                    raise _PreconditionError(f"Failed to read config JSON {config_path}: {exc}") from exc
                if not isinstance(raw_config, dict):
                    raise _PreconditionError(f"Config must be a JSON object: {config_path}")
            elif not dry_run:
                raise _PreconditionError(f"Config file not found: {config_path}")
        resolve_gate_window(raw_config or {})
        protected_inputs = _collect_protected_inputs(args, raw_config, config_path, [old_path, new_path, *([config_path] if config_path is not None else [])])
        if not _is_writable_output_dir(output_dir) or any(_paths_overlap(output_dir, p) for p in protected_inputs):
            raise _PreconditionError(f"Output directory overlaps protected path or is unavailable: {output_dir}")
        cands = {p: _assert_authorized_write_target(p, protected_inputs=protected_inputs, forbidden_targets=[q for q in forbidden_all if q != p]) for p in forbidden_all}
        cand_json_out = _assert_authorized_write_target(Path(raw_json_out), protected_inputs=protected_inputs, forbidden_targets=forbidden_all) if (raw_json_out := str(getattr(args, "json_out", "") or "").strip()) else None
        auth_exec, auth_json_out = cands[exec_path], cand_json_out
        req_doc = {k: (str(old_path) if k == "old_factor" else str(new_path) if k == "new_factor" else getattr(args, k, None)) for k in ("old_factor", "new_factor", "old_factor_class", "new_factor_class", "config", "market_db", "slot", "slot_id", "slot_db", "pool", "start_date", "end_date", "frequency", "analysis_mode", "view", "instruments", "slot_execution_mode")}
        req_doc.update(rtol=rtol, atol=atol, max_mismatch_samples=max_samples, dry_run=dry_run)
        _, request_sha = _write_authorized_json(req_path, req_doc, protected_inputs=protected_inputs, forbidden_targets=(exec_path, sum_path), expected_target=cands[req_path])
        if dry_run:
            payload, exit_code = _build_payload(ok=True, cfg_sha=request_sha, metrics={"dry_run": True, "equivalent": None, "reason": "dry_run", "tolerances": {"rtol": rtol, "atol": atol}, "old_factor": _build_factor_meta(old_path, config_sha256(old_path) if old_path.is_file() else None, getattr(args, "old_factor_class", None)), "new_factor": _build_factor_meta(new_path, config_sha256(new_path) if new_path.is_file() else None, getattr(args, "new_factor_class", None)), "window": {k: getattr(args, k, None) for k in ("start_date", "end_date", "frequency", "analysis_mode", "view")}, "pool": {"mode": "slot" if _is_slot_mode(args, raw_config) else "daily", "pool": list(getattr(args, "pool", None) or ()), "instruments": _parse_instruments(getattr(args, "instruments", None))}}), runner.EXIT_SUCCESS
        elif raw_config is None and not any(getattr(args, k, None) for k in ("slot", "slot_id", "market_db")):
            raise _PreconditionError("--config, --slot, --slot-id, or --market-db is required")
        else:
            phase = "factor_revision_load_failed"
            old_cls, old_mod, old_sha = _load_isolated_factor_class(old_path, getattr(args, "old_factor_class", None), revision_tag="old"); loaded_modules.append(old_mod)
            new_cls, new_mod, new_sha = _load_isolated_factor_class(new_path, getattr(args, "new_factor_class", None), revision_tag="new"); loaded_modules.append(new_mod)
            phase = "factor_revision_execution_failed"
            runner_fn = _run_slot_comparison if _is_slot_mode(args, raw_config) else _run_daily_comparison
            old_out, new_out, is_bar, window_meta, pool_meta, exec_mode_label = runner_fn(args, raw_config, config_path, old_cls, new_cls)
            comparison = compare_factor_outputs(old_out, new_out, is_bar=is_bar, rtol=rtol, atol=atol, max_samples=max_samples)
            phase = "factor_compare_execution_failed"
            shared_meta = {"old_factor": _build_factor_meta(old_path, old_sha, old_cls.__name__), "new_factor": _build_factor_meta(new_path, new_sha, new_cls.__name__), "window": window_meta, "pool": pool_meta, "execution_mode": exec_mode_label}
            _, summary_sha = _write_authorized_json(sum_path, {"schema_version": COMPARISON_SUMMARY_SCHEMA_VERSION, **comparison, **shared_meta}, protected_inputs=protected_inputs, forbidden_targets=(exec_path, req_path), expected_target=cands[sum_path])
            equivalent = bool(comparison["equivalent"])
            err_msg = {"empty_factor_output": "Factor revisions produced empty output", "no_comparable_finite_values": "Factor revisions produced no comparable finite values"}.get(comparison["reason"], f"Factor revisions differ (mismatch_count={comparison['summary']['mismatch_count']})")
            payload = _build_payload(ok=equivalent, cfg_sha=request_sha, errors=[] if equivalent else [{"item": action, "error": err_msg}], artifacts=[{"artifact_type": "comparison_summary", "path": str(sum_path.resolve()), "sha256": summary_sha}], metrics={"dry_run": False, **comparison, **shared_meta, "comparison_summary": {"path": str(sum_path.resolve()), "sha256": summary_sha}})
            exit_code = runner.EXIT_SUCCESS if equivalent else runner.EXIT_QUALITY_GATE
    except (_PreconditionError, _GateHandlerError, GateWindowError) as exc:
        payload, exit_code = _err_payload(exc, reason="factor_compare_precondition_failed", cfg_sha=request_sha), runner.EXIT_PRECONDITION
    except Exception as exc:
        payload, exit_code = _err_payload(exc, reason=phase, cfg_sha=request_sha), runner.EXIT_EXECUTION
    finally:
        for mod_name in loaded_modules:
            sys.modules.pop(mod_name, None)

    assert payload is not None
    validate_execution_result_payload(payload, require_succeeded=(exit_code == runner.EXIT_SUCCESS), require_identity=(payload.get("config_sha256") is not None))
    def _degrade_write_error(err: Exception, default_code: str) -> None:
        nonlocal exit_code
        exit_code = err.exit_code if isinstance(err, _GateHandlerError) else runner.EXIT_EXECUTION
        payload["execution"].update(status="failed", completed=0, failed=1)
        payload["execution"]["errors"].append({"item": action, "error": str(err)})
        payload["metrics"]["error_code"] = err.error_code if isinstance(err, _GateHandlerError) else default_code
        if payload["metrics"].get("reason") in (None, "equivalent", "dry_run"):
            payload["metrics"]["reason"] = default_code
    committed_exec: _AuthorizedTarget | None = None
    if auth_exec is not None:
        try:
            committed_exec, _ = _write_authorized_json(auth_exec.raw_path, payload, protected_inputs=protected_inputs, forbidden_targets=(req_path, sum_path), expected_target=auth_exec)
        except (OSError, _GateHandlerError) as exc:
            committed_exec = None; _degrade_write_error(exc, "EXECUTION_RESULT_WRITE_FAILED")
    if auth_json_out is not None:
        try:
            _write_authorized_json(auth_json_out.raw_path, payload, protected_inputs=protected_inputs, forbidden_targets=forbidden_all, expected_target=auth_json_out)
        except (OSError, _GateHandlerError) as exc:
            _degrade_write_error(exc, "JSON_OUT_WRITE_FAILED")
            if committed_exec is not None:
                try:
                    _write_authorized_json(committed_exec.raw_path, payload, protected_inputs=protected_inputs, forbidden_targets=(req_path, sum_path), expected_target=committed_exec)
                except (OSError, _GateHandlerError):
                    pass
    validate_execution_result_payload(payload, require_succeeded=(exit_code == runner.EXIT_SUCCESS), require_identity=(payload.get("config_sha256") is not None))
    return payload, exit_code
