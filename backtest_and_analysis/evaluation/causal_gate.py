"""Automatic causal verification gate for Slot and FactorBase fast paths."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import math
import time
from typing import Any, Mapping

import numpy as np
import pandas as pd

from utils import pit_replay
from utils.factor_base import FactorBase
from utils.factor_core import bar_bridge, slot_execution_mode, slot_fast_path, slot_replay

CAUSAL_GATE_SCHEMA_VERSION = "causal_fast_path_gate.v1"
_SEMANTIC_GATE_FIELDS: tuple[str, ...] = (
    "schema_version",
    "ok",
    "causal_passed",
    "status",
    "factor_name",
    "fast_path_requested",
    "fast_path_allowed",
    "requested_mode",
    "candidate_mode",
    "resolved_mode",
    "resolved_reason",
    "historical_revision",
    "historical_revision_reason",
    "failure_reason",
)
_BAR_KEYS = ["timestamp_utc", "instrument_id"]
_AVAILABLE = "signal_available_at"
_KEY_OR_META_COLS = {
    "timestamp_utc",
    "instrument_id",
    "session_id",
    "observed",
    "frequency",
    "signal_available_at",
    "date",
    "code",
    "stock_code",
}
_SNAPSHOT_ATTRS = (
    "last_raw_data",
    "last_slot_execution_mode",
    "last_performance_metrics",
    "market_bars",
    "market_bar_grid",
    "instrument_metadata",
    "market_calendars",
    "calendar_hash",
    "rth_reference_calendar",
)


class CausalFastPathGateError(RuntimeError):
    """Raised when a factor fails the automatic causal verification gate."""

    code = "causal_fast_path_gate_failed"
    exit_code = 4

    def __init__(self, message: str, *, gate_result: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.gate_result = dict(gate_result)
        self.details = {"causal_gate": self.gate_result}


@dataclass(frozen=True)
class CausalGateResult:
    """Structured outcome and diagnostic evidence from the causal verification gate."""

    schema_version: str
    ok: bool
    causal_passed: bool | None
    status: str
    factor_name: str
    factor_class: str
    fast_path_requested: bool
    fast_path_allowed: bool
    requested_mode: str
    candidate_mode: str
    resolved_mode: str
    resolved_reason: str
    historical_revision: bool
    historical_revision_reason: str
    checks_performed: tuple[str, ...]
    seed: int
    truncation_cutoffs: tuple[str, ...]
    pit_sample_cutoffs: tuple[str, ...]
    max_abs_diff: float | None
    nan_mismatch_count: int
    failure_reason: str | None
    mismatched_samples: tuple[dict[str, Any], ...]
    elapsed_sec: float

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["checks_performed"] = list(self.checks_performed)
        payload["truncation_cutoffs"] = list(self.truncation_cutoffs)
        payload["pit_sample_cutoffs"] = list(self.pit_sample_cutoffs)
        payload["mismatched_samples"] = list(self.mismatched_samples)
        return payload

    def semantic_summary(self) -> dict[str, Any]:
        """Return deterministic semantic gate metadata free of runtime diagnostics."""
        return causal_gate_semantic_summary(self)


def causal_gate_semantic_summary(gate_result: CausalGateResult | Mapping[str, Any]) -> dict[str, Any]:
    """Extract deterministic semantic fields from a gate result, stripping runtime diagnostics."""
    source = gate_result.to_dict() if isinstance(gate_result, CausalGateResult) else dict(gate_result)
    return {field: source[field] for field in _SEMANTIC_GATE_FIELDS if field in source}


def _snapshot_factor_state(factor: Any) -> dict[str, Any]:
    sentinel = object()
    return {name: getattr(factor, name, sentinel) for name in _SNAPSHOT_ATTRS}, sentinel


def _restore_factor_state(factor: Any, saved: tuple[dict[str, Any], object]) -> None:
    attrs, sentinel = saved
    for name, value in attrs.items():
        if value is sentinel:
            if hasattr(factor, name):
                delattr(factor, name)
        else:
            setattr(factor, name, value)


def _format_ts(ts: Any) -> str:
    stamp = pd.Timestamp(ts)
    if stamp.tzinfo is not None:
        return stamp.tz_convert("UTC").isoformat()
    return stamp.isoformat()


def _compare_long_values(
    actual_df: pd.DataFrame,
    expected_df: pd.DataFrame,
    *,
    keys: list[str],
    cutoff_label: str,
    check_type: str,
    rtol: float,
    atol: float,
    max_samples: int = 5,
) -> tuple[bool, float | None, int, list[dict[str, Any]]]:
    if actual_df.empty and expected_df.empty:
        return True, 0.0, 0, []
    actual = actual_df[[*keys, "factor_value"]].rename(columns={"factor_value": "_actual"})
    expected = expected_df[[*keys, "factor_value"]].rename(columns={"factor_value": "_expected"})
    if actual.empty:
        actual = expected.iloc[:0].rename(columns={"_expected": "_actual"})
    elif expected.empty:
        expected = actual.iloc[:0].rename(columns={"_actual": "_expected"})
    merged = expected.merge(actual, on=keys, how="outer", validate="one_to_one")
    if merged.empty:
        return True, 0.0, 0, []

    exp_vals = merged["_expected"].to_numpy(dtype=float)
    act_vals = merged["_actual"].to_numpy(dtype=float)
    exp_na = np.isnan(exp_vals)
    act_na = np.isnan(act_vals)
    nan_mismatch_mask = exp_na != act_na
    nan_mismatch_count = int(nan_mismatch_mask.sum())

    both_valid = (~exp_na) & (~act_na)
    inf_mismatch_mask = np.zeros(len(merged), dtype=bool)
    value_mismatch_mask = np.zeros(len(merged), dtype=bool)
    max_abs_diff: float | None = 0.0 if both_valid.any() else None

    if both_valid.any():
        exp_v = exp_vals[both_valid]
        act_v = act_vals[both_valid]
        exp_fin = np.isfinite(exp_v)
        act_fin = np.isfinite(act_v)
        fin_mismatch = exp_fin != act_fin
        both_fin = exp_fin & act_fin
        if fin_mismatch.any():
            valid_idx = np.flatnonzero(both_valid)
            inf_mismatch_mask[valid_idx[fin_mismatch]] = True
        if both_fin.any():
            diffs = np.abs(act_v[both_fin] - exp_v[both_fin])
            max_abs_diff = float(np.max(diffs))
            tol = atol + rtol * np.abs(exp_v[both_fin])
            bad = diffs > tol
            if bad.any():
                fin_idx = np.flatnonzero(both_valid)[both_fin]
                value_mismatch_mask[fin_idx[bad]] = True
        else:
            max_abs_diff = None

        # Non-finite values with matching inf sign are allowed; opposite signs fail.
        both_inf = (~exp_fin) & (~act_fin)
        if both_inf.any():
            sign_bad = exp_v[both_inf] != act_v[both_inf]
            if sign_bad.any():
                inf_idx = np.flatnonzero(both_valid)[both_inf]
                inf_mismatch_mask[inf_idx[sign_bad]] = True

    any_mismatch = nan_mismatch_mask | inf_mismatch_mask | value_mismatch_mask
    passed = not bool(any_mismatch.any())
    samples: list[dict[str, Any]] = []
    if not passed:
        for idx in np.flatnonzero(any_mismatch)[:max_samples]:
            row = merged.iloc[idx]
            act_num = float(row["_actual"]) if np.isfinite(row["_actual"]) else None
            exp_num = float(row["_expected"]) if np.isfinite(row["_expected"]) else None
            sample: dict[str, Any] = {
                "check_type": check_type,
                "cutoff": cutoff_label,
                "instrument_id": str(row[keys[1]]),
                "fast_value": act_num if not np.isnan(row["_actual"]) else None,
                "reference_value": exp_num if not np.isnan(row["_expected"]) else None,
            }
            sample[keys[0]] = _format_ts(row[keys[0]])
            samples.append(sample)
    return passed, max_abs_diff, nan_mismatch_count, samples


def _wide_panel_to_long(panel: pd.DataFrame, *, key_name: str = "date") -> pd.DataFrame:
    if panel.empty:
        return pd.DataFrame(
            {
                key_name: pd.Series(dtype="datetime64[ns]"),
                "instrument_id": pd.Series(dtype=object),
                "factor_value": pd.Series(dtype=float),
            }
        )
    melted = (
        panel.rename_axis(index=key_name, columns="instrument_id")
        .reset_index()
        .melt(id_vars=key_name, var_name="instrument_id", value_name="factor_value")
    )
    melted[key_name] = pd.to_datetime(melted[key_name])
    melted["factor_value"] = pd.to_numeric(melted["factor_value"], errors="coerce")
    return melted


def _active_probe_tau(
    long_df: pd.DataFrame, col: str, interior: list[pd.Timestamp],
) -> pd.Timestamp | None:
    """Pick the midpoint interior cutoff that actually holds >= 1 finite factor value."""
    if not interior or long_df.empty or col not in long_df.columns or "factor_value" not in long_df.columns:
        return None
    vals = pd.to_numeric(long_df["factor_value"], errors="coerce")
    valid = vals.notna() & np.isfinite(vals)
    if not valid.any():
        return None
    valid_ts = set(pd.to_datetime(long_df.loc[valid, col]).tolist())
    active = [ts for ts in interior if ts in valid_ts]
    return active[len(active) // 2] if active else None


def _numeric_feature_columns(df: pd.DataFrame) -> list[str]:
    return [
        col
        for col in df.columns
        if col not in _KEY_OR_META_COLS and pd.api.types.is_numeric_dtype(df[col])
    ]


def _find_boundary_cutoffs(
    grid: pd.DataFrame,
    clock: pd.DataFrame,
    interior: list[pd.Timestamp],
) -> list[pd.Timestamp]:
    if grid is None or grid.empty or not interior:
        return []
    interior_set = set(interior)
    num_cols = _numeric_feature_columns(grid)
    keyed = grid.merge(clock[[*_BAR_KEYS, _AVAILABLE]], on=_BAR_KEYS, how="inner")
    if keyed.empty:
        return []
    keyed = keyed.sort_values(["instrument_id", "timestamp_utc"])
    is_gap = ~keyed["observed"].astype(bool) if "observed" in keyed else pd.Series(False, index=keyed.index)
    if num_cols:
        is_nan = keyed[num_cols].isna().any(axis=1)
        is_missing = is_gap | is_nan
    else:
        is_missing = is_gap
    found: list[pd.Timestamp] = []
    for _, inst_df in keyed.groupby("instrument_id", sort=False):
        miss_flags = is_missing.loc[inst_df.index].to_numpy(dtype=bool)
        avail_vals = inst_df[_AVAILABLE].tolist()
        for pos, flag in enumerate(miss_flags[:-1]):
            if flag and not miss_flags[pos + 1]:
                ts = pd.Timestamp(avail_vals[pos])
                if ts in interior_set and ts not in found:
                    found.append(ts)
    return found


def _select_cutoffs(
    candidates: list[pd.Timestamp],
    count: int,
    rng: np.random.Generator,
    *,
    priority: list[pd.Timestamp] | None = None,
) -> list[pd.Timestamp]:
    if not candidates or count <= 0:
        return []
    chosen: list[pd.Timestamp] = []
    candidate_set = set(candidates)
    for ts in priority or []:
        if ts in candidate_set and ts not in chosen:
            chosen.append(ts)
            if len(chosen) >= count:
                return sorted(chosen)
    remaining = [ts for ts in candidates if ts not in chosen]
    need = min(count - len(chosen), len(remaining))
    if need > 0:
        indices = rng.choice(len(remaining), size=need, replace=False)
        for idx in indices:
            chosen.append(remaining[int(idx)])
    return sorted(chosen)


def _merge_max_diff(current: float | None, candidate: float | None) -> float | None:
    if candidate is None:
        return current
    if current is None:
        return candidate
    return max(current, candidate)


def _run_bar_bfill_nan_probe(
    factor: Any,
    full_grid: pd.DataFrame,
    clock: pd.DataFrame,
    probe_tau: pd.Timestamp,
    *,
    rtol: float,
    atol: float,
) -> tuple[bool, bool, float | None, int, list[dict[str, Any]], str | None]:
    """Mask an interior bar row with NaNs to catch bfill() even on dense inputs."""
    from utils.contracts.factor_bridge import bar_factor_frame

    num_cols = _numeric_feature_columns(full_grid)
    if not num_cols or full_grid.empty:
        return True, False, None, 0, [], None
    with_avail = full_grid.merge(clock[[*_BAR_KEYS, _AVAILABLE]], on=_BAR_KEYS, how="inner")
    target_mask = with_avail[_AVAILABLE].eq(probe_tau)
    if not target_mask.any():
        return True, False, None, 0, [], None

    probe_full = with_avail.copy()
    for col in num_cols:
        probe_full[col] = probe_full[col].astype(float)
        probe_full.loc[target_mask, col] = np.nan
    probe_trunc = probe_full.loc[probe_full[_AVAILABLE].le(probe_tau)].copy()
    grid_cols = list(full_grid.columns)

    try:
        full_raw = bar_factor_frame(factor.calculate_factor(probe_full[grid_cols]))
        trunc_raw = bar_factor_frame(factor.calculate_factor(probe_trunc[grid_cols]))
    except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
        return True, False, None, 0, [], f"bfill_nan_probe_skipped:{type(exc).__name__}"

    trunc_keys = probe_trunc[_BAR_KEYS]
    full_slice = trunc_keys.merge(full_raw, on=_BAR_KEYS, how="left", validate="one_to_one")
    trunc_slice = trunc_keys.merge(trunc_raw, on=_BAR_KEYS, how="left", validate="one_to_one")
    passed, diff, nan_cnt, samples = _compare_long_values(
        full_slice,
        trunc_slice,
        keys=_BAR_KEYS,
        cutoff_label=_format_ts(probe_tau),
        check_type="bfill_nan_probe",
        rtol=rtol,
        atol=atol,
    )
    return passed, True, diff, nan_cnt, samples, None


_PROBE_HIGH = 1e5
_PROBE_SPREAD_EXP = 1.5
_PROBE_PHI = 0.6180339887498949
_PROBE_PLASTIC = 0.7548776662466927


def _probe_multiplier(idx: int, n_syms: int, mode: str, *, bit: int = 0) -> float:
    if mode in ("bit_pos", "bit_neg"):
        u = ((idx * _PROBE_PHI) + (bit * _PROBE_PLASTIC)) % 1.0
        is_high = bool((idx >> bit) & 1)
    elif mode in ("parity_pos", "parity_neg"):
        u = (idx * _PROBE_PHI) % 1.0
        is_high = bool(idx & 1)
    elif mode in ("half_pos", "half_neg"):
        u = (idx * _PROBE_PLASTIC) % 1.0
        is_high = idx >= (n_syms // 2)
    else:
        raise ValueError(f"Unsupported future factor probe mode: {mode!r}")
    pos = mode.endswith("_pos")
    exp = u if pos else (1.0 - u)
    high = is_high if pos else (not is_high)
    return 2.0 * (10.0 ** (_PROBE_SPREAD_EXP * exp)) * (_PROBE_HIGH if high else 1.0)


_ORTHOGONAL_PROBE_MODES = ("parity_pos", "parity_neg", "half_pos", "half_neg")


def _perturb_future_factor(
    frame: pd.DataFrame,
    future_mask: pd.Series,
    factor_col: str,
    *,
    mode: str = "parity_pos",
    uniform_scale: float | None = None,
    scale_map: Mapping[Any, float] | None = None,
) -> bool:
    if factor_col not in frame.columns or not future_mask.any():
        return False
    numeric = pd.to_numeric(frame[factor_col], errors="coerce")
    valid = future_mask & numeric.notna() & np.isfinite(numeric) & numeric.gt(0)
    if not valid.any():
        return False
    frame[factor_col] = numeric.astype(float)
    if uniform_scale is not None:
        frame.loc[valid, factor_col] = frame.loc[valid, factor_col] * float(uniform_scale)
        return True
    sym_col = next((col for col in ("instrument_id", "code", "stock_code") if col in frame.columns), None)
    if scale_map is not None:
        if not scale_map or sym_col is None:
            frame.loc[valid, factor_col] = frame.loc[valid, factor_col] * 2.0
            return True
        resolved_map = scale_map
    else:
        unique_syms = (
            sorted(frame.loc[valid, sym_col].dropna().unique().tolist(), key=str)
            if sym_col is not None
            else []
        )
        n_syms = len(unique_syms)
        if n_syms <= 1 or sym_col is None:
            frame.loc[valid, factor_col] = frame.loc[valid, factor_col] * 2.0
            return True
        resolved_map = {sym: _probe_multiplier(idx, n_syms, mode) for idx, sym in enumerate(unique_syms)}
    row_scales = frame.loc[valid, sym_col].astype(object).map(resolved_map).fillna(2.0).astype(float)
    frame.loc[valid, factor_col] = frame.loc[valid, factor_col] * row_scales
    return True


def _ordered_active_future_syms(
    base_slice: pd.DataFrame,
    valid_raw_syms: list[Any],
    *,
    time_col: str,
) -> list[Any]:
    if base_slice.empty or not valid_raw_syms or "instrument_id" not in base_slice.columns:
        return []
    fv = pd.to_numeric(base_slice["factor_value"], errors="coerce")
    finite_mask = fv.notna() & np.isfinite(fv) & base_slice["instrument_id"].notna()
    if not finite_mask.any():
        return []
    valid_by_key = {str(sym): sym for sym in valid_raw_syms}
    cols = ["instrument_id", time_col] if time_col in base_slice.columns else ["instrument_id"]
    active_df = base_slice.loc[finite_mask, cols].copy()
    active_df["_fv"] = fv.loc[finite_mask].astype(float)
    active_df["_sym_key"] = active_df["instrument_id"].astype(str)
    active_df = active_df.loc[active_df["_sym_key"].isin(valid_by_key)]
    if active_df.empty:
        return []
    rep_by_key = active_df.groupby("_sym_key", sort=False)["_fv"].median().to_dict()
    first_cs_map: dict[str, float] = {}
    if time_col in active_df.columns:
        cs_counts = active_df.groupby(time_col, sort=True)["_sym_key"].nunique()
        multi_times = cs_counts.index[cs_counts >= 2]
        if len(multi_times) > 0:
            first_cs_map = (
                active_df.loc[active_df[time_col] == multi_times[0]]
                .groupby("_sym_key", sort=False)["_fv"]
                .median()
                .to_dict()
            )
    ordered_keys = sorted(
        rep_by_key,
        key=lambda k: (float(rep_by_key[k]), float(first_cs_map.get(k, rep_by_key[k])), k),
    )
    return [valid_by_key[k] for k in ordered_keys]


def _run_future_factor_probe(
    raw: pd.DataFrame,
    future_mask: pd.Series,
    pit_factor_col: str,
    probe_tau: pd.Timestamp,
    *,
    keys: list[str],
    eval_probe_fn: Any,
    base_slice_fn: Any,
    state: dict[str, Any],
    checks: list[str],
    rtol: float,
    atol: float,
) -> None:
    if pit_factor_col not in raw.columns or not future_mask.any():
        return
    numeric = pd.to_numeric(raw[pit_factor_col], errors="coerce")
    valid = future_mask & numeric.notna() & np.isfinite(numeric) & numeric.gt(0)
    if not valid.any():
        return
    checks.append("future_factor_probe")
    base_slice = base_slice_fn()

    sym_col = next((col for col in ("instrument_id", "code", "stock_code") if col in raw.columns), None)
    valid_syms = raw.loc[valid, sym_col].dropna().unique().tolist() if sym_col is not None else []
    all_syms = sorted(valid_syms, key=str)
    n_valid = len(all_syms)
    ordered_active = _ordered_active_future_syms(base_slice, valid_syms, time_col=keys[0])
    m = len(ordered_active)
    active_keys = {str(sym) for sym in ordered_active}
    inactive_syms = [sym for sym in all_syms if str(sym) not in active_keys]
    k = len(inactive_syms)

    def _run_round(
        *,
        mode: str = "parity_pos",
        uniform_scale: float | None = None,
        scale_map: Mapping[Any, float] | None = None,
    ) -> bool:
        mutated = raw.copy()
        _perturb_future_factor(
            mutated,
            future_mask,
            pit_factor_col,
            mode=mode,
            uniform_scale=uniform_scale,
            scale_map=scale_map,
        )
        _record_ashare_compare(
            state,
            eval_probe_fn(mutated),
            base_slice,
            keys=keys,
            cutoff=probe_tau,
            check_type="future_factor_probe",
            reason="lookahead_future_factor_probe_mismatch",
            rtol=rtol,
            atol=atol,
        )
        return state["reason"] is not None

    def _split_scale_map(
        active_mode: str, *, bit: int = 0, inactive_mode: str | None = None
    ) -> dict[Any, float]:
        # Merge inactive orthogonal scales first so ordered_active takes precedence.
        scales: dict[Any, float] = {}
        if inactive_syms and inactive_mode is not None:
            n_inact = max(k, 2)
            scales.update(
                {sym: _probe_multiplier(j, n_inact, inactive_mode) for j, sym in enumerate(inactive_syms)}
            )
        scales.update(
            {sym: _probe_multiplier(idx, m, active_mode, bit=bit) for idx, sym in enumerate(ordered_active)}
        )
        return scales

    def _run_all_syms_orthogonal() -> bool:
        modes = _ORTHOGONAL_PROBE_MODES[:2] if n_valid == 2 else _ORTHOGONAL_PROBE_MODES
        for mode in modes:
            scale_map = {sym: _probe_multiplier(idx, n_valid, mode) for idx, sym in enumerate(all_syms)}
            if _run_round(mode=mode, scale_map=scale_map):
                return True
        return False

    # 1. True single valid input: uniform x2.0 is complete (no cross-symbol dependence).
    if n_valid <= 1 or sym_col is None:
        _run_round(uniform_scale=2.0)
        return

    # 2. Multi-symbol valid input with <=1 active output: run bounded full-pool orthogonal probes
    #    so rank-then-mask / hidden cross-symbol leaks cannot hide behind uniform x2.0.
    if m <= 1:
        _run_all_syms_orthogonal()
        return

    # 3. 2 <= m <= 64: deterministic log2(m)-bit binary separation on ordered_active (with cycling
    #    orthogonal perturbation on any inactive_syms), plus full-pool fallback only when k > 0.
    if m <= 64:
        n_bits = (m - 1).bit_length()
        round_idx = 0
        for bit in range(n_bits):
            for mode in ("bit_pos", "bit_neg"):
                inact_mode = _ORTHOGONAL_PROBE_MODES[round_idx % 4] if k > 0 else None
                round_idx += 1
                if _run_round(
                    mode=mode,
                    scale_map=_split_scale_map(mode, bit=bit, inactive_mode=inact_mode),
                ):
                    return
        if k > 0:
            _run_all_syms_orthogonal()
        return

    # 4. m > 64: O(1) bounded 4-round orthogonal separation along output-sorted ordered_active,
    #    perturbing any inactive_syms within the same 4 rounds (never leaving them at 1.0).
    for mode in _ORTHOGONAL_PROBE_MODES:
        if _run_round(
            mode=mode,
            scale_map=_split_scale_map(mode, inactive_mode=mode if k > 0 else None),
        ):
            return


def _run_global_factor_scale_probe(
    raw: pd.DataFrame, pit_factor_col: str, base_full: pd.DataFrame, *,
    keys: list[str], cutoff: pd.Timestamp, eval_probe_fn: Any, rng: np.random.Generator,
    state: dict[str, Any], checks: list[str], rtol: float, atol: float,
) -> None:
    """Verify PIT outputs are invariant to per-stock positive scaling of the entire factor column."""
    if pit_factor_col not in raw.columns or raw.empty:
        return
    numeric = pd.to_numeric(raw[pit_factor_col], errors="coerce")
    valid = numeric.notna() & np.isfinite(numeric) & numeric.gt(0)
    if not valid.any():
        return
    checks.append("global_factor_scale_probe")
    sym_col = next((col for col in ("instrument_id", "code", "stock_code") if col in raw.columns), None)
    mutated = raw.copy()
    if sym_col is None:
        _perturb_future_factor(mutated, valid, pit_factor_col, uniform_scale=float(rng.uniform(2.2, 25.0)))
    else:
        valid_syms = sorted(raw.loc[valid, sym_col].dropna().unique().tolist(), key=str)
        scale_map = {
            sym: float(rng.uniform(0.05, 0.45) if idx % 2 == 0 else rng.uniform(2.2, 25.0))
            for idx, sym in enumerate(valid_syms)
        }
        _perturb_future_factor(mutated, valid, pit_factor_col, scale_map=scale_map)
    _record_ashare_compare(
        state, base_full, eval_probe_fn(mutated), keys=keys, cutoff=cutoff,
        check_type="global_factor_scale_probe", reason="lookahead_global_factor_scale_mismatch", rtol=rtol, atol=atol,
    )


def _nan_probe_columns(df: pd.DataFrame, pit_factor_col: str) -> list[str]:
    cols = _numeric_feature_columns(df)
    non_factor = [col for col in cols if col != pit_factor_col]
    return non_factor if non_factor else cols


def _set_panel_raw_data(factor: Any, window_raw: pd.DataFrame) -> None:
    try:
        factor.last_raw_data = window_raw
    except Exception:
        pass


def _is_target_only_omission(full_all: pd.DataFrame, full_slice: pd.DataFrame, trunc_df: pd.DataFrame, time_col: str, tau: pd.Timestamp) -> bool:
    if not full_slice.empty or full_all.empty or trunc_df.empty:
        return False
    return bool((pd.to_datetime(trunc_df[time_col]) == tau).all() and (pd.to_datetime(full_all[time_col]) > tau).all())


_RAW_COVERAGE_KEYS = (
    "raw_coverage_start_utc",
    "raw_coverage_end_utc",
    "raw_coverage_by_instrument",
    "raw_coverage_by_key",
)


def _strip_coverage_attrs(attrs: Mapping[str, Any] | None) -> dict[str, Any]:
    return {k: v for k, v in (attrs or {}).items() if k not in _RAW_COVERAGE_KEYS}


def _rebuild_raw_coverage(frame: pd.DataFrame) -> dict[str, Any]:
    from utils.contracts.csv_reader import _record_raw_coverage

    cov = frame.copy(deep=False)
    cov.attrs = {}
    _record_raw_coverage(cov)
    return {k: cov.attrs[k] for k in _RAW_COVERAGE_KEYS if k in cov.attrs}


def _slice_window_bars(bars: pd.DataFrame | None, window_raw: pd.DataFrame) -> pd.DataFrame | None:
    if bars is None:
        return None
    orig_attrs = getattr(bars, "attrs", None)
    bars_plain = bars.copy(deep=False)
    bars_plain.attrs = {}
    raw_plain = window_raw.copy(deep=False)
    raw_plain.attrs = {}
    keys = raw_plain.loc[raw_plain["observed"], _BAR_KEYS] if "observed" in raw_plain.columns else raw_plain[_BAR_KEYS]
    if keys.empty or bars_plain.empty:
        window_bars = bars_plain.iloc[:0].copy()
    else:
        key_idx = pd.MultiIndex.from_frame(keys.drop_duplicates())
        window_bars = bars_plain.loc[pd.MultiIndex.from_frame(bars_plain[_BAR_KEYS]).isin(key_idx)].copy()
        win_idx = pd.MultiIndex.from_frame(window_bars[_BAR_KEYS])
        sync_cols = [col for col in window_bars.columns if col not in _BAR_KEYS and col in raw_plain.columns]
        if sync_cols:
            raw_reindexed = raw_plain.set_index(_BAR_KEYS)[sync_cols].reindex(win_idx)
            for col in sync_cols:
                window_bars[col] = raw_reindexed[col].to_numpy()
    if orig_attrs is not None:
        window_bars.attrs = _strip_coverage_attrs(orig_attrs)
        if any(k in orig_attrs for k in _RAW_COVERAGE_KEYS):
            window_bars.attrs.update(_rebuild_raw_coverage(window_bars))
    return window_bars


def _prepare_bar_window_input(
    factor: Any, bars: pd.DataFrame | None, window_raw: pd.DataFrame, calendars: Any,
    *, pit_enabled: bool, pit_factor_col: str, pit_as_of: Any = None, pre_adjusted: pd.DataFrame | None = None,
) -> pd.DataFrame:
    from utils.price_adjustment import adjust_signal_grid_prices

    window_bars = _slice_window_bars(bars, window_raw)
    if pre_adjusted is not None:
        window_input = pre_adjusted.copy()
        if pit_as_of is not None and hasattr(window_input, "attrs"):
            window_input.attrs = {**dict(getattr(window_input, "attrs", {}) or {}), "pit_as_of": pit_as_of}
    elif pit_enabled:
        resolved_as_of = pit_as_of if pit_as_of is not None else (
            pd.to_datetime(window_raw["timestamp_utc"]).max() if not window_raw.empty and "timestamp_utc" in window_raw.columns else None
        )
        window_input = adjust_signal_grid_prices(window_raw, factor_column=pit_factor_col, pit_as_of=resolved_as_of)
    else:
        raw_plain = window_raw.copy(deep=False)
        raw_plain.attrs = _strip_coverage_attrs(getattr(window_raw, "attrs", None))
        window_input = raw_plain.copy()
    if hasattr(window_input, "attrs"):
        window_input.attrs = _strip_coverage_attrs(window_input.attrs)
        if window_bars is not None:
            window_input.attrs.update({k: window_bars.attrs[k] for k in _RAW_COVERAGE_KEYS if k in window_bars.attrs})
        elif any(k in getattr(window_raw, "attrs", {}) for k in _RAW_COVERAGE_KEYS):
            obs = window_raw.loc[window_raw["observed"]] if "observed" in window_raw.columns else window_raw
            window_input.attrs.update(_rebuild_raw_coverage(obs))
    if window_bars is not None and calendars is not None:
        bar_bridge._remember_market_bars(factor, window_bars, window_input, calendars)
    else:
        if window_bars is not None:
            factor.market_bars = window_bars
        factor.market_bar_grid = window_input
    factor.last_raw_data = window_input
    return window_input


def _run_panel_bfill_nan_probe(
    factor: Any,
    raw_data: pd.DataFrame,
    date_col: str,
    probe_tau: pd.Timestamp,
    *,
    rtol: float,
    atol: float,
    apply_pit: bool = False,
    mask_dates: pd.Series | None = None,
) -> tuple[bool, bool, float | None, int, list[dict[str, Any]], str | None]:
    pit_factor_col = str(getattr(factor, "pit_factor_column", "factor"))
    num_cols = _nan_probe_columns(raw_data, pit_factor_col)
    if not num_cols or raw_data.empty:
        return True, False, None, 0, [], None
    dates = mask_dates if mask_dates is not None else pd.to_datetime(raw_data[date_col])
    target_mask = dates.eq(probe_tau)
    if not target_mask.any():
        return True, False, None, 0, [], None

    probe_full = raw_data.copy()
    for col in num_cols:
        probe_full[col] = probe_full[col].astype(float)
        probe_full.loc[target_mask, col] = np.nan
    probe_trunc = probe_full.loc[dates.le(probe_tau)].copy()

    try:
        _set_panel_raw_data(factor, probe_full)
        full_in = pit_replay.apply_pit_with_as_of(factor._apply_pit_adjustment, probe_full, None) if apply_pit else probe_full
        _set_panel_raw_data(factor, full_in)
        full_panel = factor._normalize_factor_dataframe(factor.calculate_factor(full_in), full_in)
        if apply_pit:
            # Slice the single-anchor frame so legitimate non-I7 factors stay on one scale while bfill() still leaks.
            full_ts = pd.to_datetime(full_in[date_col])
            adj_dates = (
                full_ts.map(dict(zip(pd.to_datetime(probe_full[date_col]), dates)))
                if mask_dates is not None
                else full_ts
            )
            trunc_in = full_in.loc[adj_dates.le(probe_tau)].copy()
            trunc_in.attrs = pit_replay._clip_coverage_attrs(
                {**dict(getattr(full_in, "attrs", {}) or {}), "pit_as_of": probe_tau},
                trunc_in,
                probe_tau,
            )
            _set_panel_raw_data(factor, trunc_in)
        else:
            _set_panel_raw_data(factor, probe_trunc)
            trunc_in = probe_trunc
        trunc_panel = factor._normalize_factor_dataframe(factor.calculate_factor(trunc_in), trunc_in)
    except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
        return True, False, None, 0, [], f"bfill_nan_probe_skipped:{type(exc).__name__}"

    full_all = _wide_panel_to_long(full_panel, key_name="date")
    trunc_long = _wide_panel_to_long(trunc_panel, key_name="date")
    full_long = full_all.loc[full_all["date"].le(probe_tau)]
    if _is_target_only_omission(full_all, full_long, trunc_long, "date", probe_tau):
        return True, True, 0.0, 0, [], None
    passed, diff, nan_cnt, samples = _compare_long_values(
        full_long,
        trunc_long,
        keys=["date", "instrument_id"],
        cutoff_label=_format_ts(probe_tau),
        check_type="bfill_nan_probe",
        rtol=rtol,
        atol=atol,
    )
    return passed, True, diff, nan_cnt, samples, None


def _verify_non_ashare_slot_factor(
    factor: Any,
    *,
    candidate_mode: str,
    bar_grid: bool,
    n_truncations: int,
    n_pit_samples: int,
    seed: int,
    rtol: float,
    atol: float,
) -> tuple[bool, list[str], list[str], list[str], float | None, int, str | None, list[dict[str, Any]]]:
    clock = factor._slot_clock()
    if clock.empty:
        return True, ["empty_clock"], [], [], 0.0, 0, None, []

    cutoffs = list(pd.DatetimeIndex(clock[_AVAILABLE].drop_duplicates().sort_values()))
    interior = cutoffs[:-1] if len(cutoffs) >= 2 else cutoffs
    rng = np.random.default_rng(seed)

    has_rev, _ = slot_execution_mode.slot_has_historical_revision(factor)
    read_slot_bars = bar_bridge._read_slot_bars_uncached
    pit_read_slot_bars = None
    pristine_full_grid = None
    if slot_replay.supports_prefix_pit_slice(factor, has_revision=has_rev):
        max_cutoff = clock[_AVAILABLE].max()
        full_clock = clock.sort_values(["instrument_id", "timestamp_utc"])
        prefetched, cached_grid = slot_replay.build_prefetched_bar_reader(
            factor,
            full_clock,
            max_cutoff,
            read_uncached_fn=bar_bridge._read_slot_bars_uncached,
            metadata_for_fn=bar_bridge._metadata_for,
            raw_coverage_attrs_fn=bar_bridge._raw_coverage_attrs,
            eager=bar_grid,
        )
        pit_read_slot_bars = prefetched
        if prefetched is not None and bar_grid:
            read_slot_bars = prefetched
            if (
                not getattr(factor, "_ashare_panel", True)
                and getattr(factor, "use_dynamic_pool", False)
                and getattr(factor, "dynamic_pool_mode", "both") != "factor"
            ):
                pristine_full_grid = cached_grid.loc[bar_bridge._pool_mask(factor, cached_grid)].copy(deep=True)
            else:
                pristine_full_grid = cached_grid.copy(deep=True)

    if bar_grid:
        runner_fn = (
            (lambda c, t: slot_fast_path.run_vectorized_bar_slot(
                factor,
                c,
                t,
                read_slot_bars=read_slot_bars,
                remember_market_bars=bar_bridge._remember_market_bars,
                pool_mask_fn=bar_bridge._pool_mask,
                remember=False,
            ))
            if candidate_mode == "vectorized"
            else (lambda c, t: slot_fast_path.run_incremental_bar_slot(
                factor,
                c,
                t,
                read_slot_bars=read_slot_bars,
                remember_market_bars=bar_bridge._remember_market_bars,
                pool_mask_fn=bar_bridge._pool_mask,
                get_incremental_spec_fn=slot_execution_mode.get_incremental_spec,
                remember=False,
            ))
        )
    else:
        def runner_fn(c: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
            with bar_bridge._using_prefetched_bars(factor, pit_read_slot_bars):
                return slot_fast_path.run_vectorized_panel_slot(
                    factor,
                    c,
                    t,
                    panel_dates_fn=bar_bridge._panel_dates,
                )

    full_df = runner_fn(clock, clock)
    full_grid = pristine_full_grid if pristine_full_grid is not None else getattr(factor, "last_raw_data", None)

    boundary_cutoffs = _find_boundary_cutoffs(full_grid, clock, interior) if bar_grid else []
    trunc_cutoffs = _select_cutoffs(interior, n_truncations, rng, priority=boundary_cutoffs)
    pit_cutoffs = _select_cutoffs(cutoffs, n_pit_samples, rng, priority=boundary_cutoffs)

    checks: list[str] = ["random_time_truncation"]
    max_abs_diff: float | None = None
    nan_mismatch_total = 0
    failure_reason: str | None = None
    mismatched_samples: list[dict[str, Any]] = []

    # 1. Random interior time truncation consistency
    for tau in trunc_cutoffs:
        sub_clock = clock.loc[clock[_AVAILABLE].le(tau)].copy()
        trunc_df = runner_fn(sub_clock, sub_clock)
        full_slice = sub_clock[_BAR_KEYS].merge(full_df, on=_BAR_KEYS, how="left", validate="one_to_one")
        passed, diff, nan_cnt, samples = _compare_long_values(
            full_slice,
            trunc_df,
            keys=_BAR_KEYS,
            cutoff_label=_format_ts(tau),
            check_type="random_time_truncation",
            rtol=rtol,
            atol=atol,
        )
        max_abs_diff = _merge_max_diff(max_abs_diff, diff)
        nan_mismatch_total += nan_cnt
        if not passed:
            if failure_reason is None:
                failure_reason = "lookahead_truncation_mismatch"
            mismatched_samples.extend(samples[: max(0, 5 - len(mismatched_samples))])

    # 2. Sampled PIT replay reference comparison
    if pit_cutoffs:
        sampled_targets = clock.loc[clock[_AVAILABLE].isin(pit_cutoffs)].copy()
        try:
            pit_df = bar_bridge._pit_replay_slot_values(
                factor,
                clock,
                sampled_targets,
                force_recalculate=True,
                remember=False,
                calculate=True,
                read_slot_bars=pit_read_slot_bars,
            )
            checks.append("pit_replay_sample_comparison")
            full_slice = sampled_targets[_BAR_KEYS].merge(
                full_df, on=_BAR_KEYS, how="left", validate="one_to_one"
            )
            passed, diff, nan_cnt, samples = _compare_long_values(
                full_slice,
                pit_df,
                keys=_BAR_KEYS,
                cutoff_label=",".join(_format_ts(ts) for ts in pit_cutoffs[:3]),
                check_type="pit_replay_sample_comparison",
                rtol=rtol,
                atol=atol,
            )
            max_abs_diff = _merge_max_diff(max_abs_diff, diff)
            nan_mismatch_total += nan_cnt
            if not passed:
                if failure_reason is None:
                    failure_reason = "pit_replay_mismatch"
                mismatched_samples.extend(samples[: max(0, 5 - len(mismatched_samples))])
        except NotImplementedError:
            if candidate_mode != "incremental":
                raise
            checks.append("pit_replay_skipped_incremental_only")

    # 3. Synthetic NaN probe for bfill() on dense datasets
    if (
        failure_reason is None
        and candidate_mode == "vectorized"
        and len(cutoffs) >= 2
        and isinstance(full_grid, pd.DataFrame)
        and not full_grid.empty
    ):
        probe_tau = boundary_cutoffs[0] if boundary_cutoffs else interior[len(interior) // 2]
        if bar_grid:
            passed, ran, diff, nan_cnt, samples, skip_reason = _run_bar_bfill_nan_probe(
                factor, full_grid, clock, probe_tau, rtol=rtol, atol=atol
            )
        else:
            raw_date_col = "date" if "date" in full_grid.columns else "timestamp_utc"
            probe_date = (
                pd.Timestamp(bar_bridge._panel_dates(factor, clock.loc[clock[_AVAILABLE].eq(probe_tau)]).iloc[0])
                if raw_date_col == "date"
                else probe_tau
            )
            passed, ran, diff, nan_cnt, samples, skip_reason = _run_panel_bfill_nan_probe(
                factor, full_grid, raw_date_col, probe_date, rtol=rtol, atol=atol
            )
        if ran:
            checks.append("bfill_nan_probe")
            max_abs_diff = _merge_max_diff(max_abs_diff, diff)
            nan_mismatch_total += nan_cnt
            if not passed:
                failure_reason = "lookahead_bfill_nan_probe_mismatch"
                mismatched_samples.extend(samples[: max(0, 5 - len(mismatched_samples))])
        elif skip_reason:
            checks.append(skip_reason)

    return (
        failure_reason is None,
        checks,
        [_format_ts(ts) for ts in trunc_cutoffs],
        [_format_ts(ts) for ts in pit_cutoffs],
        max_abs_diff,
        nan_mismatch_total,
        failure_reason,
        mismatched_samples,
    )


def _record_ashare_compare(
    state: dict[str, Any], full_df: pd.DataFrame, trunc_df: pd.DataFrame, *,
    keys: list[str], cutoff: pd.Timestamp, check_type: str, reason: str, rtol: float, atol: float,
) -> None:
    passed, diff, nan_cnt, samples = _compare_long_values(
        full_df, trunc_df, keys=keys, cutoff_label=_format_ts(cutoff),
        check_type=check_type, rtol=rtol, atol=atol)
    state["diff"] = _merge_max_diff(state["diff"], diff)
    state["nan"] += nan_cnt
    if not passed:
        if state["reason"] is None:
            state["reason"] = reason
        state["samples"].extend(samples[: max(0, 5 - len(state["samples"]))])


_BLOCKED_ASHARE_EXEC_METHODS: tuple[str, ...] = (
    "get_factor_values",
    "get_factor_values_unfiltered",
    "get_factor_values_unfiltered_chunked",
    "_get_factor_values_from_prepared_stock_chunks",
    "_get_factor_values_by_rebalance_pool",
    "_get_market_factor_values",
    "get_bar_factor_frame",
    "_apply_pit_adjustment",
)


def _extract_prepared_stock_chunk_spec(factor: Any) -> tuple[bool, tuple[Any, Any, str, int] | None]:
    has_attr = hasattr(factor, "_get_prepared_stock_chunk_spec")
    if not isinstance(factor, FactorBase) and not has_attr:
        return True, None
    get_spec = getattr(factor, "_get_prepared_stock_chunk_spec", None)
    if not callable(get_spec):
        return False, None
    try:
        spec = get_spec()
    except Exception:
        return False, None
    if spec is None:
        return True, None
    if not isinstance(spec, tuple) or len(spec) != 4:
        return False, None
    prepare_chunk, calculate_prepared, mode, min_total_rows = spec
    if not callable(prepare_chunk) or not callable(calculate_prepared) or not isinstance(mode, str) or not mode.strip():
        return False, None
    if isinstance(min_total_rows, (bool, np.bool_)) or not isinstance(min_total_rows, (int, np.integer)) or int(min_total_rows) < 0:
        return False, None
    return True, (prepare_chunk, calculate_prepared, mode, int(min_total_rows))


def _resolve_panel_session_dates(factor: Any, raw_dates: pd.Series) -> tuple[bool, pd.Series, list[pd.Timestamp]]:
    from utils.time_axis.frequency import Frequency

    out_decl = getattr(factor, "OUTPUT_FREQUENCY", None) or getattr(factor, "output_frequency", None)
    parsed_out = Frequency.parse(str(out_decl)) if out_decl is not None else None
    if parsed_out is None or not parsed_out.is_valid or parsed_out.kind != "session":
        return False, raw_dates, list(pd.DatetimeIndex(raw_dates.drop_duplicates().sort_values()))

    cal = None
    resolver = getattr(factor, "_resolve_trading_calendar", None)
    if callable(resolver):
        try:
            cal = resolver()
        except Exception:
            cal = None
    if cal is None:
        cal = getattr(factor, "session_calendar", None)
    if cal is None:
        slot_cal = getattr(getattr(factor, "slot", None), "calendar", None)
        if slot_cal is not None and (not hasattr(slot_cal, "load_profile") or getattr(slot_cal, "override", None) is not None):
            cal = slot_cal

    if raw_dates.dt.tz is not None:
        row_sessions = raw_dates.dt.tz_convert(getattr(cal, "timezone", None) or "Asia/Shanghai").dt.normalize().dt.tz_localize(None)
    else:
        row_sessions = raw_dates.dt.normalize()

    unique_sessions = pd.DatetimeIndex(row_sessions.drop_duplicates().sort_values())
    if cal is not None and hasattr(cal, "sessions") and not unique_sessions.empty:
        cal_sessions = pd.DatetimeIndex(pd.to_datetime(cal.sessions(unique_sessions.min(), unique_sessions.max()), errors="coerce")).normalize()
        if cal_sessions.tz is not None:
            cal_sessions = cal_sessions.tz_localize(None)
        valid_set = set(cal_sessions.dropna())
        cutoffs = [ts for ts in unique_sessions if ts in valid_set]
    else:
        cutoffs = list(unique_sessions)
    return True, row_sessions, cutoffs


def _prepared_chunk_universe(factor: Any, raw: pd.DataFrame) -> tuple[str | None, list[Any]]:
    sym_col = "code" if "code" in raw.columns else ("stock_code" if "stock_code" in raw.columns else None)
    configured = sorted(set(getattr(factor, "all_stocks", None) or []), key=str)
    if configured:
        return sym_col, configured
    if sym_col is None or raw.empty:
        return sym_col, []
    return sym_col, sorted(raw[sym_col].dropna().unique().tolist(), key=str)


def _prepared_chunk_steps(factor: Any, raw: pd.DataFrame, *, requested_chunk_size: int | None) -> list[int]:
    _, stocks = _prepared_chunk_universe(factor, raw)
    n_stocks = len(stocks)
    if n_stocks <= 1:
        return [1]
    steps = {1}
    if n_stocks >= 3:
        steps.add(max(2, (n_stocks + 1) // 2))
    if requested_chunk_size is not None and 0 < requested_chunk_size < n_stocks:
        steps.add(int(requested_chunk_size))
    return sorted(steps)


@contextmanager
def _unfiltered_pool_state(factor: Any):
    has_dyn, has_mode = hasattr(factor, "use_dynamic_pool"), hasattr(factor, "dynamic_pool_mode")
    orig_dyn, orig_mode = getattr(factor, "use_dynamic_pool", False), getattr(factor, "dynamic_pool_mode", "factor")
    try:
        if has_dyn:
            factor.use_dynamic_pool = False
        if has_mode:
            factor.dynamic_pool_mode = "factor"
        yield
    finally:
        if has_dyn:
            factor.use_dynamic_pool = orig_dyn
        if has_mode:
            factor.dynamic_pool_mode = orig_mode


def _eval_prepared_chunk_panel(
    factor: Any, win_raw: pd.DataFrame, chunk_spec: tuple[Any, Any, str, int],
    *, step: int = 1, apply_pit: bool = False, initial_last_raw_data: Any = None,
) -> pd.DataFrame:
    prepare_chunk, calculate_prepared, _mode, min_total_rows = chunk_spec
    if win_raw.empty:
        return pd.DataFrame(columns=["date", "instrument_id", "factor_value"])
    sym_col, stocks = _prepared_chunk_universe(factor, win_raw)
    if not stocks or sym_col is None:
        chunk_stock_lists, grouped = [None], {0: win_raw}
    else:
        eff_step = len(stocks) if step <= 0 else step
        chunk_stock_lists = [stocks[offset : offset + eff_step] for offset in range(0, len(stocks), eff_step)]
        stock_to_cid = {s: idx // eff_step for idx, s in enumerate(stocks)}
        grouped = {int(cid): grp_df for cid, grp_df in win_raw.groupby(win_raw[sym_col].map(stock_to_cid), sort=True)}

    orig_stocks, has_all_stocks = getattr(factor, "all_stocks", None), hasattr(factor, "all_stocks")
    prev_last_raw = getattr(factor, "last_raw_data", None)
    raw_attrs = {k: v for k, v in (getattr(win_raw, "attrs", None) or {}).items() if k != "_sorted_by_code_date"}

    def _eval_once(entries, as_of: pd.Timestamp | None) -> pd.DataFrame | None:
        raw_cnt, parts_t, source_attrs_t = 0, [], []
        try:
            for grp, df in entries:
                if df.empty:
                    continue
                raw_cnt += len(df)
                if grp is not None and has_all_stocks:
                    factor.all_stocks = grp
                cin = pit_replay.apply_pit_with_as_of(factor._apply_pit_adjustment, df, as_of) if apply_pit else df
                cin_attrs = dict(getattr(cin, "attrs", None) or {})
                if apply_pit:
                    _set_panel_raw_data(factor, cin)
                part = prepare_chunk(cin)
                if not isinstance(part, pd.DataFrame):
                    raise TypeError(f"prepare_chunk must return DataFrame, got {type(part).__name__}")
                if not part.empty:
                    parts_t.append(part)
                    source_attrs_t.append(cin_attrs)
        finally:
            if has_all_stocks:
                factor.all_stocks = orig_stocks
        if raw_cnt < min_total_rows or not parts_t:
            return None
        if apply_pit:
            prep_t = pit_replay.concat_prepared_parts(
                parts_t, source_attrs_list=source_attrs_t, as_of=as_of,
            )
            _set_panel_raw_data(factor, prep_t)
        else:
            prep_t = pd.concat(parts_t, ignore_index=True)
        return factor._normalize_factor_dataframe(calculate_prepared(prep_t), prep_t)

    def _slice_df(src: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
        out = src.loc[mask].copy(deep=True)
        out.attrs = dict(raw_attrs)
        return out

    with _unfiltered_pool_state(factor):
        _set_panel_raw_data(factor, initial_last_raw_data)
        try:
            if apply_pit and "date" in win_raw.columns:
                pit_win = pit_replay.validate_pit_window(getattr(factor, "pit_window", None))
                all_days = list(pd.DatetimeIndex(sorted(pd.to_datetime(win_raw["date"], errors="raise").dt.normalize().unique())))
                c_entries = [(grp, src, pd.to_datetime(src["date"], errors="raise").dt.normalize()) for cid, grp in enumerate(chunk_stock_lists) if (src := grouped.get(cid)) is not None and not src.empty]
                day_outputs = []
                for idx, t_day in enumerate(all_days):
                    w0 = all_days[max(0, idx - pit_win + 1)] if pit_win is not None else None
                    ents = [(grp, _slice_df(src, (sd <= t_day) if w0 is None else ((sd >= w0) & (sd <= t_day)))) for grp, src, sd in c_entries]
                    if (out_t := _eval_once(ents, t_day)) is not None and not out_t.empty and not (slc := pit_replay.extract_day_slice(out_t, t_day)).empty:
                        day_outputs.append(slc)
                if not day_outputs:
                    return pd.DataFrame(columns=["date", "instrument_id", "factor_value"])
                norm_out = pd.concat(day_outputs, axis=0).sort_index()
                norm_out.index = norm_out.index.rename("date")
            else:
                ents = [(grp, _slice_df(src, slice(None))) for cid, grp in enumerate(chunk_stock_lists) if (src := grouped.get(cid)) is not None and not src.empty]
                if (norm_out := _eval_once(ents, None)) is None:
                    return pd.DataFrame(columns=["date", "instrument_id", "factor_value"])
        finally:
            _set_panel_raw_data(factor, prev_last_raw)
    return _wide_panel_to_long(norm_out, key_name="date")


def _check_prepared_chunk_parity(
    factor: Any, win_raw: pd.DataFrame, expected_long: pd.DataFrame, chunk_spec: tuple[Any, Any, str, int],
    *, steps: list[int], apply_pit: bool, state: dict[str, Any], cutoff: pd.Timestamp,
    check_type: str, rtol: float, atol: float, initial_last_raw_data: Any = None,
) -> None:
    for step in steps:
        try:
            prep_long = _eval_prepared_chunk_panel(
                factor, win_raw, chunk_spec, step=step, apply_pit=apply_pit,
                initial_last_raw_data=initial_last_raw_data,
            )
        except Exception:
            state["reason"] = state["reason"] or "unverifiable_prepared_chunk_spec"
            return
        if prep_long.empty != expected_long.empty and state["reason"] is None:
            state["reason"] = "lookahead_prepared_chunk_spec_mismatch"
        _record_ashare_compare(
            state, prep_long, expected_long, keys=["date", "instrument_id"], cutoff=cutoff,
            check_type=check_type, reason="lookahead_prepared_chunk_spec_mismatch", rtol=rtol, atol=atol,
        )
        if state["reason"] is not None:
            return


def _verify_ashare_factor(
    factor: Any, *, bar_grid: bool, n_truncations: int, seed: int, rtol: float, atol: float,
    requested_chunk_size: int | None = None,
    prepared_chunk_state_out: dict[str, Any] | None = None,
) -> tuple[bool, list[str], list[str], list[str], float | None, int, str | None, list[dict[str, Any]]]:
    """Random time-truncation consistency check for A-share factors."""
    from utils.contracts.factor_bridge import bar_factor_frame
    from utils.price_adjustment import PRICE_ADJUSTED_ATTR

    if isinstance(factor, FactorBase) and (
        type(factor).calculate_factor is FactorBase.calculate_factor
        or (not bar_grid and type(factor)._get_raw_data_for_factor is FactorBase._get_raw_data_for_factor)
    ):
        return False, ["unverifiable_missing_raw_data_hook"], [], [], None, 0, "unverifiable_missing_raw_data_hook", []

    if isinstance(factor, FactorBase):
        inst_dict = getattr(factor, "__dict__", {})
        if any(
            name in inst_dict or getattr(type(factor), name) is not getattr(FactorBase, name)
            for name in _BLOCKED_ASHARE_EXEC_METHODS
        ):
            return False, ["unverifiable_overridden_execution_path"], [], [], None, 0, "unverifiable_overridden_execution_path", []

    spec_ok, chunk_spec = _extract_prepared_stock_chunk_spec(factor)
    if not spec_ok or (bar_grid and chunk_spec is not None):
        return False, ["unverifiable_prepared_chunk_spec"], [], [], None, 0, "unverifiable_prepared_chunk_spec", []
    if chunk_spec is not None and prepared_chunk_state_out is not None:
        prepared_chunk_state_out["present"] = True

    rng = np.random.default_rng(seed)
    pit_enabled = bool(getattr(factor, "pit_enabled", False))
    pit_factor_col = str(getattr(factor, "pit_factor_column", "factor"))

    if bar_grid:
        from utils.price_adjustment import adjust_signal_grid_prices

        custom_fetch = type(factor)._fetch_market_bars is not FactorBase._fetch_market_bars
        if custom_fetch:
            raw = factor._fetch_market_bars()
            bars_pre = getattr(factor, "market_bars", None)
            if pit_enabled or getattr(raw, "attrs", {}).get(PRICE_ADJUSTED_ATTR) or getattr(bars_pre, "attrs", {}).get(PRICE_ADJUSTED_ATTR):
                return False, ["unverifiable_custom_fetch_market_bars"], [], [], None, 0, "lookahead_unverifiable_custom_fetch", []
            bars, calendars = (bars_pre.copy() if bars_pre is not None else None), getattr(factor, "market_calendars", None)
        else:
            bars, raw, calendars = bar_bridge._read_slot_bars(factor, execution=True)
            if getattr(bars, "attrs", {}).get(PRICE_ADJUSTED_ATTR) or getattr(raw, "attrs", {}).get(PRICE_ADJUSTED_ATTR):
                return False, ["unverifiable_adjusted_raw"], [], [], None, 0, "lookahead_unverifiable_custom_fetch", []
        if raw.empty:
            return True, ["empty_raw"], [], [], 0.0, 0, None, []

        def _eval_bar(win_raw: pd.DataFrame) -> pd.DataFrame:
            if pit_enabled:
                win_bars = _slice_window_bars(bars, win_raw) if bars is not None else win_raw.iloc[:0]
                return pit_replay.replay_ashare_pit_bar_grid(
                    factor, win_bars, win_raw, calendars,
                    bar_keys=tuple(_BAR_KEYS), adjust_grid_fn=adjust_signal_grid_prices,
                    raw_coverage_attrs_fn=bar_bridge._raw_coverage_attrs,
                    remember_fn=bar_bridge._remember_market_bars, bar_factor_frame_fn=bar_factor_frame,
                )
            win_in = _prepare_bar_window_input(
                factor, bars, win_raw, calendars, pit_enabled=False, pit_factor_col=pit_factor_col)
            return bar_factor_frame(factor.calculate_factor(win_in))

        raw_work = raw
        if bars is not None and hasattr(raw, "attrs") and any(k in raw.attrs for k in _RAW_COVERAGE_KEYS):
            raw_work = raw.copy(deep=False)
            raw_work.attrs = _strip_coverage_attrs(raw.attrs)
        raw_times = pd.to_datetime(raw_work["timestamp_utc"])
        cutoffs = list(pd.DatetimeIndex(raw_times.drop_duplicates().sort_values()))
        interior = cutoffs[:-1] if len(cutoffs) >= 2 else cutoffs
        trunc_cutoffs = _select_cutoffs(interior, n_truncations, rng)
        full_df = _eval_bar(raw_work.copy())
        checks = ["random_time_truncation"]
        state: dict[str, Any] = {"diff": None, "nan": 0, "reason": None, "samples": []}
        for tau in trunc_cutoffs:
            sub_raw = raw_work.loc[raw_times.le(tau)].copy()
            full_slice = sub_raw[_BAR_KEYS].merge(full_df, on=_BAR_KEYS, how="left", validate="one_to_one")
            _record_ashare_compare(state, full_slice, _eval_bar(sub_raw), keys=_BAR_KEYS, cutoff=tau,
                                   check_type="random_time_truncation", reason="lookahead_truncation_mismatch", rtol=rtol, atol=atol)
        if pit_enabled and state["reason"] is None and trunc_cutoffs:
            fixed_full_in = _prepare_bar_window_input(
                factor, bars, raw_work.copy(), calendars, pit_enabled=True, pit_factor_col=pit_factor_col,
            )
            fixed_full_df = bar_factor_frame(factor.calculate_factor(fixed_full_in))
            fixed_times = pd.to_datetime(fixed_full_in["timestamp_utc"])
            for tau in trunc_cutoffs:
                sub_raw = raw_work.loc[raw_times.le(tau)].copy()
                sub_in = _prepare_bar_window_input(
                    factor, bars, sub_raw, calendars, pit_enabled=True, pit_factor_col=pit_factor_col,
                    pit_as_of=tau, pre_adjusted=fixed_full_in.loc[fixed_times.le(tau)],
                )
                sub_df = bar_factor_frame(factor.calculate_factor(sub_in))
                full_inner = sub_raw[_BAR_KEYS].merge(fixed_full_df, on=_BAR_KEYS, how="inner")
                if _is_target_only_omission(fixed_full_df, full_inner, sub_df, "timestamp_utc", tau):
                    continue
                full_slice = sub_raw[_BAR_KEYS].merge(fixed_full_df, on=_BAR_KEYS, how="left", validate="one_to_one")
                _record_ashare_compare(state, full_slice, sub_df, keys=_BAR_KEYS, cutoff=tau,
                                       check_type="random_time_truncation", reason="lookahead_truncation_mismatch", rtol=rtol, atol=atol)
        active_bar_probe_tau = _active_probe_tau(full_df, "timestamp_utc", interior) if len(cutoffs) >= 2 else None
        if state["reason"] is None and len(cutoffs) >= 2 and active_bar_probe_tau is None:
            checks.append("future_factor_probe_skipped:no_active_interior")
        elif state["reason"] is None and len(cutoffs) >= 2:
            probe_tau = active_bar_probe_tau
            pkeys = raw_work.loc[raw_times.le(probe_tau), _BAR_KEYS]
            _run_future_factor_probe(
                raw_work,
                raw_times.gt(probe_tau),
                pit_factor_col,
                probe_tau,
                keys=_BAR_KEYS,
                eval_probe_fn=lambda mut: pkeys.merge(_eval_bar(mut), on=_BAR_KEYS, how="left", validate="one_to_one"),
                base_slice_fn=lambda: pkeys.merge(
                    _eval_bar(raw_work.loc[raw_times.le(probe_tau)].copy()), on=_BAR_KEYS, how="left", validate="one_to_one"
                ),
                state=state,
                checks=checks,
                rtol=rtol,
                atol=atol,
            )
        if pit_enabled and state["reason"] is None and cutoffs:
            _run_global_factor_scale_probe(
                raw_work,
                pit_factor_col,
                full_df,
                keys=_BAR_KEYS,
                cutoff=cutoffs[-1],
                eval_probe_fn=_eval_bar,
                rng=rng,
                state=state,
                checks=checks,
                rtol=rtol,
                atol=atol,
            )
        if state["reason"] is None and len(cutoffs) >= 2 and active_bar_probe_tau is None:
            checks.append("bfill_nan_probe_skipped:no_active_interior")
        elif state["reason"] is None and len(cutoffs) >= 2:
            probe_tau = active_bar_probe_tau
            num_cols = _nan_probe_columns(raw_work, pit_factor_col)
            target_mask = raw_times.eq(probe_tau)
            if num_cols and target_mask.any():
                probe_full = raw_work.copy()
                for col in num_cols:
                    probe_full[col] = probe_full[col].astype(float)
                    probe_full.loc[target_mask, col] = np.nan
                probe_trunc = probe_full.loc[raw_times.le(probe_tau)].copy()
                try:
                    full_in = _prepare_bar_window_input(
                        factor, bars, probe_full, calendars, pit_enabled=pit_enabled, pit_factor_col=pit_factor_col)
                    full_probe = bar_factor_frame(factor.calculate_factor(full_in))
                    trunc_in = _prepare_bar_window_input(
                        factor, bars, probe_trunc, calendars, pit_enabled=pit_enabled, pit_factor_col=pit_factor_col,
                        pit_as_of=probe_tau, pre_adjusted=(full_in.loc[pd.to_datetime(full_in["timestamp_utc"]).le(probe_tau)] if pit_enabled else None))
                    trunc_probe = bar_factor_frame(factor.calculate_factor(trunc_in))
                except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
                    checks.append(f"bfill_nan_probe_skipped:{type(exc).__name__}")
                else:
                    checks.append("bfill_nan_probe")
                    pkeys = probe_trunc[_BAR_KEYS]
                    if not (pit_enabled and _is_target_only_omission(full_probe, pkeys.merge(full_probe, on=_BAR_KEYS, how="inner"), pkeys.merge(trunc_probe, on=_BAR_KEYS, how="inner"), "timestamp_utc", probe_tau)):
                        _record_ashare_compare(
                            state, pkeys.merge(full_probe, on=_BAR_KEYS, how="left", validate="one_to_one"),
                            pkeys.merge(trunc_probe, on=_BAR_KEYS, how="left", validate="one_to_one"),
                            keys=_BAR_KEYS, cutoff=probe_tau, check_type="bfill_nan_probe",
                            reason="lookahead_bfill_nan_probe_mismatch", rtol=rtol, atol=atol)
        return (state["reason"] is None, checks, [_format_ts(ts) for ts in trunc_cutoffs], [],
                state["diff"], state["nan"], state["reason"], state["samples"])

    raw = factor._get_raw_data_for_factor()
    if (getattr(raw, "attrs", None) or {}).get(PRICE_ADJUSTED_ATTR):
        return False, ["unverifiable_adjusted_raw"], [], [], None, 0, "lookahead_unverifiable_custom_fetch", []
    if raw is None or raw.empty:
        return True, ["empty_raw"], [], [], 0.0, 0, None, []

    def _eval_panel_input(win_in: pd.DataFrame) -> pd.DataFrame:
        return _wide_panel_to_long(
            factor._normalize_factor_dataframe(factor.calculate_factor(win_in.copy()), win_in), key_name="date"
        )

    def _eval_panel(win_raw: pd.DataFrame) -> pd.DataFrame:
        _set_panel_raw_data(factor, win_raw)
        if pit_enabled:
            panel = pit_replay.replay_ashare_pit_panel(factor, FactorBase, win_raw)
            return _wide_panel_to_long(panel, key_name="date")
        return _eval_panel_input(win_raw)

    raw_dates = pd.to_datetime(raw["date"])
    is_daily_output, row_sessions, cutoffs = _resolve_panel_session_dates(factor, raw_dates)
    interior = cutoffs[:-1] if len(cutoffs) >= 2 else cutoffs
    trunc_cutoffs = _select_cutoffs(interior, n_truncations, rng)
    initial_last_raw_data = getattr(factor, "last_raw_data", None)
    full_long = _eval_panel(raw.copy())
    checks = ["random_time_truncation"]
    state: dict[str, Any] = {"diff": None, "nan": 0, "reason": None, "samples": []}
    if is_daily_output and not full_long.empty:
        out_dates = pd.to_datetime(full_long["date"])
        if not out_dates.equals(out_dates.dt.normalize()):
            return False, checks, [_format_ts(ts) for ts in trunc_cutoffs], [], None, 0, "lookahead_truncation_mismatch", []

    chunk_steps: list[int] = []
    unfiltered_raw = raw
    unfiltered_dates = row_sessions
    has_dyn_pool = bool(getattr(factor, "use_dynamic_pool", False))
    need_refetch = (
        chunk_spec is not None
        and has_dyn_pool
        and getattr(factor, "dynamic_pool_mode", "factor") in ("raw", "both")
    )
    if chunk_spec is not None:
        checks.append("prepared_chunk_spec")
        if need_refetch:
            with _unfiltered_pool_state(factor):
                unfiltered_raw = factor._get_raw_data_for_factor()
            _, unfiltered_dates, _ = _resolve_panel_session_dates(factor, pd.to_datetime(unfiltered_raw["date"]))
        chunk_steps = _prepared_chunk_steps(factor, unfiltered_raw, requested_chunk_size=requested_chunk_size)
        with _unfiltered_pool_state(factor):
            unf_full_long = _eval_panel(unfiltered_raw.copy()) if has_dyn_pool else full_long
            _check_prepared_chunk_parity(
                factor, unfiltered_raw.copy(), unf_full_long, chunk_spec, steps=chunk_steps,
                apply_pit=pit_enabled, state=state, cutoff=cutoffs[-1] if cutoffs else pd.Timestamp.utcnow(),
                check_type="prepared_chunk_spec", rtol=rtol, atol=atol,
                initial_last_raw_data=initial_last_raw_data,
            )

    for tau in trunc_cutoffs:
        sub_raw = raw.loc[row_sessions.le(tau)].copy()
        trunc_long = _eval_panel(sub_raw)
        _record_ashare_compare(
            state, full_long.loc[full_long["date"].le(tau)], trunc_long,
            keys=["date", "instrument_id"], cutoff=tau, check_type="random_time_truncation",
            reason="lookahead_truncation_mismatch", rtol=rtol, atol=atol,
        )
        if chunk_spec is not None and state["reason"] is None:
            with _unfiltered_pool_state(factor):
                unf_sub_raw = unfiltered_raw.loc[unfiltered_dates.le(tau)].copy() if need_refetch else sub_raw
                unf_trunc_long = _eval_panel(unf_sub_raw) if has_dyn_pool else trunc_long
                _check_prepared_chunk_parity(
                    factor, unf_sub_raw, unf_trunc_long, chunk_spec, steps=chunk_steps,
                    apply_pit=pit_enabled, state=state, cutoff=tau,
                    check_type="prepared_chunk_spec_truncation", rtol=rtol, atol=atol,
                    initial_last_raw_data=initial_last_raw_data,
                )
    if pit_enabled and state["reason"] is None and trunc_cutoffs:
        adj_full = pit_replay.apply_pit_with_as_of(factor._apply_pit_adjustment, raw.copy(), cutoffs[-1] if cutoffs else None)
        _set_panel_raw_data(factor, adj_full)
        full_fixed = _wide_panel_to_long(
            factor._normalize_factor_dataframe(factor.calculate_factor(adj_full), adj_full), key_name="date",
        )
        adj_dates = pd.to_datetime(adj_full["date"]).map(dict(zip(raw_dates, row_sessions))) if is_daily_output else pd.to_datetime(adj_full["date"])
        min_rows = int(getattr(type(factor), "MIN_REQUIRED_ROWS", 0) or 0)
        for tau in trunc_cutoffs:
            adj_sub = adj_full.loc[adj_dates.le(tau)].copy()
            if hasattr(adj_sub, "attrs"):
                adj_sub.attrs = pit_replay._clip_coverage_attrs(
                    {**(getattr(adj_full, "attrs", {}) or {}), "pit_as_of": tau}, adj_sub, tau,
                )
            _set_panel_raw_data(factor, adj_sub)
            sub_out = factor._normalize_factor_dataframe(factor.calculate_factor(adj_sub), adj_sub)
            if sub_out.empty and min_rows > 0 and len(adj_sub) < min_rows and len(adj_full) >= min_rows:
                continue
            full_slice = full_fixed.loc[full_fixed["date"].le(tau)]
            sub_long = _wide_panel_to_long(sub_out, key_name="date")
            if _is_target_only_omission(full_fixed, full_slice, sub_long, "date", tau):
                continue
            _record_ashare_compare(
                state, full_slice, sub_long,
                keys=["date", "instrument_id"], cutoff=tau, check_type="random_time_truncation",
                reason="lookahead_truncation_mismatch", rtol=rtol, atol=atol,
            )
    active_probe_tau = _active_probe_tau(full_long, "date", interior) if len(cutoffs) >= 2 else None
    if state["reason"] is None and len(cutoffs) >= 2 and active_probe_tau is None:
        checks.append("future_factor_probe_skipped:no_active_interior")
    elif state["reason"] is None and len(cutoffs) >= 2:
        probe_tau = active_probe_tau
        _run_future_factor_probe(
            raw, row_sessions.gt(probe_tau), pit_factor_col, probe_tau,
            keys=["date", "instrument_id"],
            eval_probe_fn=lambda mut: (m := _eval_panel(mut)).loc[m["date"].le(probe_tau)],
            base_slice_fn=lambda: _eval_panel(raw.loc[row_sessions.le(probe_tau)].copy()),
            state=state, checks=checks, rtol=rtol, atol=atol,
        )
        if state["reason"] is None and chunk_spec is not None:
            for step in chunk_steps:
                def _eval_prep_raw(win_raw: pd.DataFrame, *, _s: int = step) -> pd.DataFrame:
                    return _eval_prepared_chunk_panel(
                        factor, win_raw, chunk_spec, step=_s, apply_pit=pit_enabled,
                        initial_last_raw_data=initial_last_raw_data,
                    )

                try:
                    _run_future_factor_probe(
                        unfiltered_raw, unfiltered_dates.gt(probe_tau), pit_factor_col, probe_tau,
                        keys=["date", "instrument_id"],
                        eval_probe_fn=lambda mut: (m := _eval_prep_raw(mut)).loc[m["date"].le(probe_tau)],
                        base_slice_fn=lambda: _eval_prep_raw(unfiltered_raw.loc[unfiltered_dates.le(probe_tau)].copy()),
                        state=state, checks=[], rtol=rtol, atol=atol,
                    )
                except Exception:
                    state["reason"] = state["reason"] or "unverifiable_prepared_chunk_spec"
                if state["reason"] is not None:
                    break

    if pit_enabled and state["reason"] is None and cutoffs:
        _run_global_factor_scale_probe(
            raw,
            pit_factor_col,
            full_long,
            keys=["date", "instrument_id"],
            cutoff=cutoffs[-1],
            eval_probe_fn=_eval_panel,
            rng=rng,
            state=state,
            checks=checks,
            rtol=rtol,
            atol=atol,
        )
        if state["reason"] is None and chunk_spec is not None:
            for step in chunk_steps:
                try:
                    _run_global_factor_scale_probe(
                        unfiltered_raw,
                        pit_factor_col,
                        unf_full_long,
                        keys=["date", "instrument_id"],
                        cutoff=cutoffs[-1],
                        eval_probe_fn=lambda mut, _s=step: _eval_prepared_chunk_panel(
                            factor, mut, chunk_spec, step=_s, apply_pit=True,
                            initial_last_raw_data=initial_last_raw_data,
                        ),
                        rng=rng,
                        state=state,
                        checks=[],
                        rtol=rtol,
                        atol=atol,
                    )
                except Exception:
                    state["reason"] = state["reason"] or "unverifiable_prepared_chunk_spec"
                if state["reason"] is not None:
                    break

    if state["reason"] is None and len(cutoffs) >= 2 and active_probe_tau is None:
        checks.append("bfill_nan_probe_skipped:no_active_interior")
    elif state["reason"] is None and len(cutoffs) >= 2:
        probe_tau = active_probe_tau
        mask_arg = row_sessions if is_daily_output else None
        passed, ran, diff, nan_cnt, samples, skip_reason = _run_panel_bfill_nan_probe(
            factor, raw, "date", probe_tau, rtol=rtol, atol=atol, apply_pit=pit_enabled, mask_dates=mask_arg,
        )
        if ran:
            checks.append("bfill_nan_probe")
            state["diff"] = _merge_max_diff(state["diff"], diff)
            state["nan"] += nan_cnt
            if not passed:
                state["reason"] = "lookahead_bfill_nan_probe_mismatch"
                state["samples"].extend(samples[: max(0, 5 - len(state["samples"]))])
        elif skip_reason:
            checks.append(skip_reason)

        if state["reason"] is None and chunk_spec is not None:
            pit_col = str(getattr(factor, "pit_factor_column", "factor"))
            num_cols = _nan_probe_columns(unfiltered_raw, pit_col)
            target_mask = unfiltered_dates.eq(probe_tau)
            if num_cols and target_mask.any():
                probe_full = unfiltered_raw.copy()
                for col in num_cols:
                    probe_full[col] = probe_full[col].astype(float)
                    probe_full.loc[target_mask, col] = np.nan
                probe_trunc = probe_full.loc[unfiltered_dates.le(probe_tau)].copy()
                for step in chunk_steps:
                    try:
                        p_full = _eval_prepared_chunk_panel(
                            factor, probe_full, chunk_spec, step=step, apply_pit=pit_enabled,
                            initial_last_raw_data=initial_last_raw_data,
                        )
                        p_full = p_full.loc[p_full["date"].le(probe_tau)]
                        p_trunc = _eval_prepared_chunk_panel(
                            factor, probe_trunc, chunk_spec, step=step, apply_pit=pit_enabled,
                            initial_last_raw_data=initial_last_raw_data,
                        )
                    except Exception:
                        state["reason"] = "unverifiable_prepared_chunk_spec"
                        break
                    _record_ashare_compare(
                        state, p_full, p_trunc, keys=["date", "instrument_id"], cutoff=probe_tau,
                        check_type="bfill_nan_probe", reason="lookahead_prepared_chunk_spec_mismatch",
                        rtol=rtol, atol=atol,
                    )
                    if state["reason"] is not None:
                        break
            if state["reason"] is None and skip_reason is not None:
                state["reason"] = "unverifiable_prepared_chunk_spec"

    if state["reason"] is None and chunk_spec is not None and prepared_chunk_state_out is not None:
        prepared_chunk_state_out["sizes"].update(chunk_steps)

    return (state["reason"] is None, checks, [_format_ts(ts) for ts in trunc_cutoffs], [],
            state["diff"], state["nan"], state["reason"], state["samples"])


def verify_factor_causality(
    factor: Any,
    *,
    requested_mode: str | None = None,
    n_truncations: int = 3,
    n_pit_samples: int = 5,
    seed: int = 42,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    on_failure: str = "reject",
    apply_to_factor: bool = True,
    chunk_size: int | None = None,
) -> CausalGateResult:
    """Verify causality via random time truncation and sampled PIT replay before enabling fast paths."""
    if on_failure not in ("reject", "fallback"):
        raise ValueError(f"on_failure must be 'reject' or 'fallback', got {on_failure!r}")
    if n_truncations < 1 or n_pit_samples < 1:
        raise ValueError("n_truncations and n_pit_samples must be >= 1")
    if not math.isfinite(rtol) or rtol < 0 or not math.isfinite(atol) or atol < 0:
        raise ValueError("rtol and atol must be finite and >= 0")

    started = time.perf_counter()
    factor_name = str(getattr(factor, "factor_name", type(factor).__name__))
    factor_class = f"{type(factor).__module__}.{type(factor).__qualname__}"
    requested = slot_execution_mode.validate_slot_execution_mode(
        requested_mode if requested_mode is not None else getattr(factor, "slot_execution_mode", "auto")
    )
    ashare_panel = bool(getattr(factor, "_ashare_panel", True))
    bar_grid = bool(getattr(getattr(factor, "_frequency_route", None), "bar_grid", False))
    fp_requested, candidate_mode, req_reason = slot_execution_mode.fast_path_request_status(
        factor, FactorBase, requested_mode=requested, bar_grid=bar_grid
    )

    has_rev = False
    rev_reason = "not_applicable"
    if not ashare_panel:
        has_rev, rev_reason = slot_execution_mode.slot_has_historical_revision(factor)

    def _finish(result: CausalGateResult, *, gate_passed: bool | None) -> CausalGateResult:
        if apply_to_factor:
            if gate_passed is not None:
                factor._causal_gate_passed = gate_passed
            factor._causal_gate_report = result.to_dict()
            if gate_passed is False and on_failure == "fallback" and not ashare_panel:
                factor.slot_execution_mode = "pit_replay"
        return result

    def _ashare_rejected_result(failure_reason: str, *, mode_candidate: str) -> CausalGateResult:
        return _finish(
            CausalGateResult(
                schema_version=CAUSAL_GATE_SCHEMA_VERSION,
                ok=False,
                causal_passed=False,
                status="failed_rejected",
                factor_name=factor_name,
                factor_class=factor_class,
                fast_path_requested=False,
                fast_path_allowed=False,
                requested_mode=requested,
                candidate_mode=mode_candidate,
                resolved_mode="rejected",
                resolved_reason=f"rejected_no_pit_replay:{failure_reason}",
                historical_revision=False,
                historical_revision_reason=rev_reason,
                checks_performed=(),
                seed=seed,
                truncation_cutoffs=(),
                pit_sample_cutoffs=(),
                max_abs_diff=None,
                nan_mismatch_count=0,
                failure_reason=failure_reason,
                mismatched_samples=(),
                elapsed_sec=time.perf_counter() - started,
            ),
            gate_passed=False,
        )

    if ashare_panel:
        if requested == "pit_replay":
            return _ashare_rejected_result(
                "pit_replay_unsupported_on_ashare_panel", mode_candidate="pit_replay"
            )
        if getattr(factor, "CAUSAL_VECTORIZED", None) is False:
            return _ashare_rejected_result("non_causal_factor", mode_candidate="vectorized")
        # A-share panels have no pit_replay fallback; always verify vectorized execution.
        candidate_mode = "vectorized"
    elif requested == "pit_replay":
        return _finish(
            CausalGateResult(
                schema_version=CAUSAL_GATE_SCHEMA_VERSION,
                ok=True,
                causal_passed=None,
                status="skipped_pit_replay",
                factor_name=factor_name,
                factor_class=factor_class,
                fast_path_requested=False,
                fast_path_allowed=False,
                requested_mode=requested,
                candidate_mode="pit_replay",
                resolved_mode="pit_replay",
                resolved_reason="explicit_pit_replay",
                historical_revision=has_rev,
                historical_revision_reason=rev_reason,
                checks_performed=(),
                seed=seed,
                truncation_cutoffs=(),
                pit_sample_cutoffs=(),
                max_abs_diff=None,
                nan_mismatch_count=0,
                failure_reason=None,
                mismatched_samples=(),
                elapsed_sec=time.perf_counter() - started,
            ),
            gate_passed=None,
        )

    if not ashare_panel and has_rev:
        return _finish(
            CausalGateResult(
                schema_version=CAUSAL_GATE_SCHEMA_VERSION,
                ok=True,
                causal_passed=None,
                status="blocked_historical_revision",
                factor_name=factor_name,
                factor_class=factor_class,
                fast_path_requested=fp_requested,
                fast_path_allowed=False,
                requested_mode=requested,
                candidate_mode=candidate_mode,
                resolved_mode="pit_replay",
                resolved_reason=f"fallback_pit_replay:{rev_reason}",
                historical_revision=True,
                historical_revision_reason=rev_reason,
                checks_performed=("slot_historical_revision_check",),
                seed=seed,
                truncation_cutoffs=(),
                pit_sample_cutoffs=(),
                max_abs_diff=None,
                nan_mismatch_count=0,
                failure_reason=None,
                mismatched_samples=(),
                elapsed_sec=time.perf_counter() - started,
            ),
            gate_passed=None,
        )

    if not ashare_panel and not fp_requested:
        return _finish(
            CausalGateResult(
                schema_version=CAUSAL_GATE_SCHEMA_VERSION,
                ok=True,
                causal_passed=None,
                status="skipped_not_requested",
                factor_name=factor_name,
                factor_class=factor_class,
                fast_path_requested=False,
                fast_path_allowed=False,
                requested_mode=requested,
                candidate_mode="pit_replay",
                resolved_mode="pit_replay",
                resolved_reason=req_reason,
                historical_revision=False,
                historical_revision_reason=rev_reason,
                checks_performed=(),
                seed=seed,
                truncation_cutoffs=(),
                pit_sample_cutoffs=(),
                max_abs_diff=None,
                nan_mismatch_count=0,
                failure_reason=None,
                mismatched_samples=(),
                elapsed_sec=time.perf_counter() - started,
            ),
            gate_passed=None,
        )

    saved = _snapshot_factor_state(factor)
    prepared_chunk_state: dict[str, Any] = {"present": False, "sizes": set()}
    try:
        if not ashare_panel:
            (
                causal_passed,
                checks,
                trunc_strs,
                pit_strs,
                max_diff,
                nan_cnt,
                failure_reason,
                samples,
            ) = _verify_non_ashare_slot_factor(
                factor,
                candidate_mode=candidate_mode,
                bar_grid=bar_grid,
                n_truncations=n_truncations,
                n_pit_samples=n_pit_samples,
                seed=seed,
                rtol=rtol,
                atol=atol,
            )
        else:
            with slot_execution_mode._ashare_causal_probe_context(factor):
                (
                    causal_passed,
                    checks,
                    trunc_strs,
                    pit_strs,
                    max_diff,
                    nan_cnt,
                    failure_reason,
                    samples,
                ) = _verify_ashare_factor(
                    factor,
                    bar_grid=bar_grid,
                    n_truncations=n_truncations,
                    seed=seed,
                    rtol=rtol,
                    atol=atol,
                    requested_chunk_size=chunk_size,
                    prepared_chunk_state_out=prepared_chunk_state,
                )
    finally:
        _restore_factor_state(factor, saved)

    if apply_to_factor:
        if causal_passed and prepared_chunk_state["present"]:
            factor._verified_prepared_chunk_sizes = frozenset(prepared_chunk_state["sizes"])
        else:
            getattr(factor, "__dict__", {}).pop("_verified_prepared_chunk_sizes", None)

    if causal_passed:
        if not ashare_panel:
            resolved_mode, resolved_reason = slot_execution_mode.resolve_slot_execution_mode(
                factor,
                FactorBase,
                requested_mode=requested,
                bar_grid=bar_grid,
                causal_verified=True,
                require_causal_verification=True,
            )
        else:
            resolved_mode = candidate_mode
            resolved_reason = "causal_gate_passed"
        status = "passed"
        ok = True
        fast_allowed = True
    elif ashare_panel:
        # A-share panel/bar routes have no pit_replay execution path, so fallback cannot prevent leakage.
        resolved_mode = "rejected"
        resolved_reason = f"rejected_no_pit_replay:{failure_reason or 'causal_gate_failed'}"
        status = "failed_rejected"
        ok = False
        fast_allowed = False
    else:
        resolved_mode = "pit_replay"
        resolved_reason = f"fallback_pit_replay:{failure_reason or 'causal_gate_failed'}"
        status = "failed_fallback" if on_failure == "fallback" else "failed_rejected"
        ok = on_failure == "fallback"
        fast_allowed = False

    return _finish(
        CausalGateResult(
            schema_version=CAUSAL_GATE_SCHEMA_VERSION,
            ok=ok,
            causal_passed=causal_passed,
            status=status,
            factor_name=factor_name,
            factor_class=factor_class,
            fast_path_requested=True,
            fast_path_allowed=fast_allowed,
            requested_mode=requested,
            candidate_mode=candidate_mode,
            resolved_mode=resolved_mode,
            resolved_reason=resolved_reason,
            historical_revision=False,
            historical_revision_reason=rev_reason,
            checks_performed=tuple(checks),
            seed=seed,
            truncation_cutoffs=tuple(trunc_strs),
            pit_sample_cutoffs=tuple(pit_strs),
            max_abs_diff=max_diff,
            nan_mismatch_count=nan_cnt,
            failure_reason=failure_reason,
            mismatched_samples=tuple(samples),
            elapsed_sec=time.perf_counter() - started,
        ),
        gate_passed=causal_passed,
    )


def validate_causal_gate_evidence(evidence: Mapping[str, Any]) -> None:
    """Validate structured causal gate evidence embedded in Harness/run_result metadata."""
    if not isinstance(evidence, Mapping):
        raise ValueError("causal_gate evidence must be a mapping")
    required = {
        "schema_version",
        "ok",
        "causal_passed",
        "status",
        "fast_path_requested",
        "fast_path_allowed",
        "resolved_mode",
        "truncation_cutoffs",
        "pit_sample_cutoffs",
        "max_abs_diff",
        "nan_mismatch_count",
        "failure_reason",
    }
    missing = sorted(required - set(evidence.keys()))
    if missing:
        raise ValueError(f"causal_gate evidence missing required fields: {missing}")
    if evidence.get("schema_version") != CAUSAL_GATE_SCHEMA_VERSION:
        raise ValueError("causal_gate schema_version mismatch")
    if not isinstance(evidence.get("ok"), bool):
        raise ValueError("causal_gate ok must be a boolean")
    causal_passed_val = evidence.get("causal_passed")
    if causal_passed_val is not None and not isinstance(causal_passed_val, bool):
        raise ValueError("causal_gate causal_passed must be a boolean or None")
    if evidence.get("status") in ("passed", "failed_rejected", "failed_fallback") and not isinstance(
        causal_passed_val, bool
    ):
        raise ValueError("causal_gate causal_passed must be a boolean when verification ran")
    for list_key in ("truncation_cutoffs", "pit_sample_cutoffs"):
        if not isinstance(evidence.get(list_key), list):
            raise ValueError(f"causal_gate {list_key} must be a list")
    if type(evidence.get("nan_mismatch_count")) is not int or evidence["nan_mismatch_count"] < 0:
        raise ValueError("causal_gate nan_mismatch_count must be a non-negative integer")
