"""Tiered Slot execution mode resolution, causal gate contracts, and built-in incremental engines."""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
import logging
import math
from numbers import Integral, Real
from typing import Any, Protocol, runtime_checkable
import numpy as np
import pandas as pd

from utils.slots.causal_scope import (
    CAUSAL_GATE_SCOPE_KEYS, _ACTIVE_ASHARE_PROBE_IDS, _ACTIVE_CAUSAL_PROBE_IDS,
    _UNFILTERED_FACTOR_POOL_SCOPE_IDS, _UNSET, _ashare_causal_probe_context,
    _calendar_hash_repr, _canonical_json_sha256, _causal_gate_block_reason,
    _causal_probe_context, _dynamic_bar_grid_revision_only, _normalize_scope_date,
    _readonly_profile_catalog_token, _resolve_catalog_revisions, _resolve_dynamic_bar_grid_mode,
    _resolve_scope_calendar_hash, _resolve_verified_intraday_streaming_reason,
    _symlink_chain_has_wal, _unfiltered_factor_mode_scope_context, build_causal_gate_scope,
    causal_gate_scope_matches, resolve_reliable_data_revision, slot_has_historical_revision,
    uses_factor_adjusted_pricing,
)
from utils.slots.intraday_protocol import (
    factor_supports_two_stage_intraday,
    is_intraday_to_daily_bar_slot,
    is_protocol_only_two_stage_intraday,
)

SLOT_EXECUTION_MODES = ("auto", "vectorized", "incremental", "pit_replay")
RESOLVED_EXECUTION_MODES = ("vectorized", "incremental", "pit_replay")
_BAR_KEYS = ["timestamp_utc", "instrument_id"]
_SUPPORTED_ROLLING_AGGS = ("mean", "sum", "std", "min", "max", "median")


@runtime_checkable
class IncrementalFactorEngine(Protocol):
    """Stateful step-wise incremental causal engine for ordered Bar slices."""

    def step(self, bar_slice: pd.DataFrame) -> pd.DataFrame: ...


def _validate_non_bool_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


@dataclass(frozen=True)
class IncrementalRollingSpec:
    """Declarative causal rolling specification matching session_rolling semantics."""

    column: str
    window: int
    min_periods: int | None = None
    within_session: bool = True
    warmup_sessions: int = 0
    warmup_bars: int = 0
    aggregation: str = "mean"

    def __post_init__(self) -> None:
        if not isinstance(self.column, str) or not self.column:
            raise ValueError("column must be a nonempty string")
        object.__setattr__(self, "window", _validate_non_bool_int("window", self.window, 1))
        if self.min_periods is not None:
            mp = _validate_non_bool_int("min_periods", self.min_periods, 0)
            if mp > self.window:
                raise ValueError("min_periods must not exceed window")
            object.__setattr__(self, "min_periods", mp)
        object.__setattr__(self, "within_session", bool(self.within_session))
        object.__setattr__(self, "warmup_sessions", _validate_non_bool_int("warmup_sessions", self.warmup_sessions, 0))
        object.__setattr__(self, "warmup_bars", _validate_non_bool_int("warmup_bars", self.warmup_bars, 0))
        if self.aggregation not in _SUPPORTED_ROLLING_AGGS:
            raise ValueError(f"aggregation must be one of {_SUPPORTED_ROLLING_AGGS}")

    def create_engine(self) -> "IncrementalRollingEngine":
        return IncrementalRollingEngine(self)


class IncrementalRollingEngine:
    """Incremental O(T) rolling engine numerically aligned with session_rolling."""

    def __init__(self, spec: IncrementalRollingSpec) -> None:
        self.spec = spec
        self._min_periods = spec.window if spec.min_periods is None else spec.min_periods
        self._buffers: dict[tuple[str, ...], deque[float]] = {}
        self._slot_counts: dict[str, int] = {}
        self._session_orders: dict[str, dict[str, int]] = {}

    def _aggregate(self, finite_vals: list[float]) -> float:
        count = len(finite_vals)
        if count == 0:
            if self._min_periods == 0 and self.spec.aggregation == "sum":
                return 0.0
            return float("nan")
        if count < self._min_periods:
            return float("nan")
        agg = self.spec.aggregation
        if agg == "sum": return float(math.fsum(finite_vals))
        if agg == "mean": return float(math.fsum(finite_vals) / count)
        if agg == "std":
            if count < 2: return float("nan")
            mean = math.fsum(finite_vals) / count
            return float(math.sqrt(math.fsum((x - mean) ** 2 for x in finite_vals) / (count - 1)))
        if agg == "min": return float(min(finite_vals))
        if agg == "max": return float(max(finite_vals))
        return float(statistics_median(finite_vals))

    def step(self, bar_slice: pd.DataFrame) -> pd.DataFrame:
        if bar_slice.empty:
            return bar_slice.iloc[:0][_BAR_KEYS].assign(factor_value=pd.Series(dtype=float))
        ordered = bar_slice.sort_values(["instrument_id", "timestamp_utc"])
        col = self.spec.column
        if col not in ordered.columns:
            raise ValueError(f"bar_slice missing required column {col!r}")
        instruments = ordered["instrument_id"].tolist()
        sessions = ordered["session_id"].tolist()
        observed_flags = ordered["observed"].to_numpy(dtype=bool)
        raw_values = ordered[col].to_numpy(dtype=float, na_value=np.nan)

        out_values = np.full(len(ordered), np.nan, dtype=float)
        for idx, (inst, sess, obs, raw_val) in enumerate(zip(instruments, sessions, observed_flags, raw_values)):
            slot_idx = self._slot_counts.get(inst, 0)
            self._slot_counts[inst] = slot_idx + 1
            sess_map = self._session_orders.setdefault(inst, {})
            sess_key = str(sess)
            sess_idx = sess_map.get(sess_key)
            if sess_idx is None:
                sess_idx = len(sess_map)
                sess_map[sess_key] = sess_idx

            buf_key = (inst, sess_key) if self.spec.within_session else (inst,)
            buf = self._buffers.get(buf_key)
            if buf is None:
                buf = deque(maxlen=self.spec.window)
                self._buffers[buf_key] = buf
            buf.append(float(raw_val) if not np.isnan(raw_val) else float("nan"))
            if not obs or slot_idx < self.spec.warmup_bars or sess_idx < self.spec.warmup_sessions:
                continue
            out_values[idx] = self._aggregate([v for v in buf if not math.isnan(v)])

        return pd.DataFrame({"timestamp_utc": ordered["timestamp_utc"].to_numpy(), "instrument_id": ordered["instrument_id"].to_numpy(), "factor_value": out_values})


def statistics_median(values: list[float]) -> float:
    import statistics

    return statistics.median(values)


@dataclass(frozen=True)
class IncrementalEMASpec:
    """Declarative causal EMA specification matching pandas Series.ewm(...).mean()."""

    column: str
    span: float | None = None
    alpha: float | None = None
    min_periods: int = 1
    adjust: bool = True
    within_session: bool = False
    warmup_sessions: int = 0
    warmup_bars: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.column, str) or not self.column:
            raise ValueError("column must be a nonempty string")
        if (self.span is None) == (self.alpha is None):
            raise ValueError("Specify exactly one of span or alpha")
        if self.span is not None:
            if isinstance(self.span, bool) or not isinstance(self.span, Real) or not math.isfinite(self.span) or self.span < 1:
                raise ValueError("span must be finite and >= 1")
            object.__setattr__(self, "span", float(self.span))
        if self.alpha is not None:
            if isinstance(self.alpha, bool) or not isinstance(self.alpha, Real) or not math.isfinite(self.alpha) or not (0.0 < float(self.alpha) <= 1.0):
                raise ValueError("alpha must be finite and in (0, 1]")
            object.__setattr__(self, "alpha", float(self.alpha))
        object.__setattr__(self, "min_periods", _validate_non_bool_int("min_periods", self.min_periods, 0))
        object.__setattr__(self, "adjust", bool(self.adjust))
        object.__setattr__(self, "within_session", bool(self.within_session))
        object.__setattr__(self, "warmup_sessions", _validate_non_bool_int("warmup_sessions", self.warmup_sessions, 0))
        object.__setattr__(self, "warmup_bars", _validate_non_bool_int("warmup_bars", self.warmup_bars, 0))

    @property
    def effective_alpha(self) -> float:
        if self.alpha is not None:
            return self.alpha
        assert self.span is not None
        return 2.0 / (self.span + 1.0)

    def create_engine(self) -> "IncrementalEMAEngine":
        return IncrementalEMAEngine(self)


class IncrementalEMAEngine:
    """O(T) incremental EMA engine matching pandas ewm(ignore_na=False).mean()."""

    def __init__(self, spec: IncrementalEMASpec) -> None:
        self.spec = spec
        self._alpha = spec.effective_alpha
        self._decay = 1.0 - self._alpha
        # state per group:
        # - adjust=True:  [weighted_sum, weight_sum, valid_count]
        # - adjust=False: [ema_value, pending_decay_power, valid_count]
        self._state: dict[tuple[str, ...], list[float]] = {}
        self._slot_counts: dict[str, int] = {}
        self._session_orders: dict[str, dict[str, int]] = {}

    def step(self, bar_slice: pd.DataFrame) -> pd.DataFrame:
        if bar_slice.empty:
            return bar_slice.iloc[:0][_BAR_KEYS].assign(factor_value=pd.Series(dtype=float))
        ordered = bar_slice.sort_values(["instrument_id", "timestamp_utc"])
        col = self.spec.column
        if col not in ordered.columns:
            raise ValueError(f"bar_slice missing required column {col!r}")
        instruments = ordered["instrument_id"].tolist()
        sessions = ordered["session_id"].tolist()
        observed_flags = ordered["observed"].to_numpy(dtype=bool)
        raw_values = ordered[col].to_numpy(dtype=float, na_value=np.nan)

        out_values = np.full(len(ordered), np.nan, dtype=float)
        for idx, (inst, sess, obs, raw_val) in enumerate(zip(instruments, sessions, observed_flags, raw_values)):
            slot_idx = self._slot_counts.get(inst, 0)
            self._slot_counts[inst] = slot_idx + 1
            sess_map = self._session_orders.setdefault(inst, {})
            sess_key = str(sess)
            sess_idx = sess_map.get(sess_key)
            if sess_idx is None:
                sess_idx = len(sess_map)
                sess_map[sess_key] = sess_idx

            key = (inst, sess_key) if self.spec.within_session else (inst,)
            st = self._state.get(key)
            if st is None:
                st = [0.0, 0.0 if self.spec.adjust else 1.0, 0]
                self._state[key] = st

            is_valid = not math.isnan(raw_val)
            if self.spec.adjust:
                st[0] = st[0] * self._decay + (float(raw_val) if is_valid else 0.0)
                st[1] = st[1] * self._decay + (1.0 if is_valid else 0.0)
                if is_valid:
                    st[2] += 1
                ema = st[0] / st[1] if st[1] > 0.0 else float("nan")
            else:
                if is_valid:
                    if st[2] == 0:
                        st[0] = float(raw_val)
                    else:
                        w_old = st[1] * self._decay
                        st[0] = (self._alpha * float(raw_val) + w_old * st[0]) / (self._alpha + w_old)
                    st[1] = 1.0
                    st[2] += 1
                elif st[2] > 0:
                    st[1] *= self._decay
                ema = st[0] if st[2] > 0 else float("nan")

            if obs and slot_idx >= self.spec.warmup_bars and sess_idx >= self.spec.warmup_sessions and st[2] >= self.spec.min_periods:
                out_values[idx] = ema

        return pd.DataFrame({"timestamp_utc": ordered["timestamp_utc"].to_numpy(), "instrument_id": ordered["instrument_id"].to_numpy(), "factor_value": out_values})


def validate_slot_execution_mode(mode: str) -> str:
    if not isinstance(mode, str) or mode not in SLOT_EXECUTION_MODES:
        raise ValueError(f"slot_execution_mode must be one of {SLOT_EXECUTION_MODES}, got {mode!r}")
    return mode


def get_incremental_spec(factor) -> Any:
    getter = getattr(factor, "get_incremental_engine", None)
    if callable(getter):
        spec = getter()
        if spec is not None:
            return spec
    return getattr(factor, "INCREMENTAL_ENGINE", None)


def factor_supports_incremental(factor, factor_base_cls: type) -> bool:
    if get_incremental_spec(factor) is not None:
        return True
    cls = type(factor)
    init_fn = getattr(cls, "init_incremental_state", None)
    step_fn = getattr(cls, "step_incremental", None)
    has_init = callable(init_fn) and init_fn is not getattr(factor_base_cls, "init_incremental_state", None)
    has_step = callable(step_fn) and step_fn is not getattr(factor_base_cls, "step_incremental", None)
    return has_init and has_step


def fast_path_request_status(
    factor,
    factor_base_cls: type,
    *,
    requested_mode: str | None = None,
    bar_grid: bool = True,
) -> tuple[bool, str, str]:
    """Report whether the factor requests a fast path (declaration only, not causal proof)."""
    requested = validate_slot_execution_mode(
        requested_mode if requested_mode is not None else getattr(factor, "slot_execution_mode", "auto")
    )
    if requested == "pit_replay":
        return False, "pit_replay", "explicit_pit_replay"

    supports_inc = bar_grid and factor_supports_incremental(factor, factor_base_cls)
    causal_flag = getattr(factor, "CAUSAL_VECTORIZED", None)
    supports_two_stage = bar_grid and is_intraday_to_daily_bar_slot(factor) and factor_supports_two_stage_intraday(factor)

    if requested == "incremental":
        return (True, "incremental", "explicit_incremental_requested") if supports_inc else (False, "pit_replay", "fallback_pit_replay:incremental_not_implemented")
    if requested == "vectorized":
        if causal_flag is False: return False, "pit_replay", "fallback_pit_replay:non_causal_factor"
        if causal_flag is not True and not supports_two_stage: return False, "pit_replay", "fallback_pit_replay:unverified_factor_causality"
        return True, "vectorized", "explicit_vectorized_requested"
    if supports_inc: return True, "incremental", "auto_incremental_requested"
    if causal_flag is True or (supports_two_stage and causal_flag is not False): return True, "vectorized", "auto_vectorized_requested"
    return False, "pit_replay", "fallback_pit_replay:unverified_factor_causality"


def resolve_slot_execution_mode(
    factor,
    factor_base_cls: type,
    *,
    requested_mode: str | None = None,
    bar_grid: bool = True,
    causal_verified: bool | None = None,
    require_causal_verification: bool = False,
    price_scale_invariant: bool | None = None,
    causal_scope: Mapping[str, Any] | None = None,
    intraday_streaming_verified: Any = _UNSET,
) -> tuple[str, str]:
    """Resolve safe Slot execution mode and human-readable rationale.

    ``CAUSAL_VECTORIZED = True`` is treated as a fast-path request declaration,
    not proof of causality: any failed or missing (when required) gate check
    blocks fast paths and falls back to ``pit_replay``.
    """
    requested = validate_slot_execution_mode(
        requested_mode if requested_mode is not None else getattr(factor, "slot_execution_mode", "auto")
    )
    if requested == "pit_replay":
        return "pit_replay", "explicit_pit_replay"

    verified = causal_verified if causal_verified is not None else getattr(factor, "_causal_gate_passed", None)
    has_revision, revision_reason = slot_has_historical_revision(factor)
    if has_revision:
        if bar_grid:
            dyn_resolved = _resolve_dynamic_bar_grid_mode(
                factor,
                factor_base_cls,
                requested=requested,
                verified=verified,
                price_scale_invariant=price_scale_invariant,
                causal_scope=causal_scope,
                intraday_streaming_verified=intraday_streaming_verified,
            )
            if dyn_resolved is not None:
                return dyn_resolved
        if requested in ("vectorized", "incremental"):
            factor.logger.warning("Slot execution mode %s rejected due to %s; falling back to pit_replay", requested, revision_reason)
        return "pit_replay", f"fallback_pit_replay:{revision_reason}"

    supports_inc = bar_grid and factor_supports_incremental(factor, factor_base_cls)
    causal_flag = getattr(factor, "CAUSAL_VECTORIZED", None)
    require_verified = require_causal_verification or bool(getattr(factor, "_require_causal_verification", False))
    gate_block = _causal_gate_block_reason(verified, require_verified)

    if requested == "incremental":
        if not supports_inc:
            factor.logger.warning("Slot execution mode incremental unavailable for %s (bar_grid=%s); falling back to pit_replay", type(factor).__name__, bar_grid)
            return "pit_replay", "fallback_pit_replay:incremental_not_implemented"
        if gate_block is not None:
            factor.logger.warning("Slot execution mode incremental blocked (%s); falling back to pit_replay", gate_block)
            return "pit_replay", f"fallback_pit_replay:{gate_block}"
        return "incremental", "explicit_incremental"

    stream_reason = (
        _resolve_verified_intraday_streaming_reason(
            factor, verified=verified, causal_scope=causal_scope,
            intraday_streaming_verified=intraday_streaming_verified, dynamic_pit=False,
        )
        if bar_grid and gate_block is None and causal_flag is not False
        else None
    )
    proto_only = bar_grid and is_protocol_only_two_stage_intraday(factor, factor_base_cls)

    if requested == "vectorized":
        if causal_flag is False:
            factor.logger.warning("Slot execution mode vectorized blocked because CAUSAL_VECTORIZED is %r (requires True); falling back to pit_replay", causal_flag)
            return "pit_replay", "fallback_pit_replay:non_causal_factor"
        if stream_reason is not None:
            return "vectorized", stream_reason
        if proto_only:
            return "pit_replay", "fallback_pit_replay:two_stage_streaming_proof_required"
        if causal_flag is not True:
            _warn_unverified_pit_replay_once(factor, requested="vectorized")
            return "pit_replay", "fallback_pit_replay:unverified_factor_causality"
        if gate_block is not None:
            factor.logger.warning("Slot execution mode vectorized blocked (%s); falling back to pit_replay", gate_block)
            return "pit_replay", f"fallback_pit_replay:{gate_block}"
        return "vectorized", "explicit_vectorized"

    # requested == "auto"
    if supports_inc:
        if gate_block is not None:
            factor.logger.warning("Slot execution mode auto incremental blocked (%s); falling back to pit_replay", gate_block)
            return "pit_replay", f"fallback_pit_replay:{gate_block}"
        return "incremental", "auto_incremental"
    if stream_reason is not None:
        return "vectorized", stream_reason
    if proto_only:
        return "pit_replay", "fallback_pit_replay:two_stage_streaming_proof_required"
    if causal_flag is True:
        if gate_block is not None:
            factor.logger.warning("Slot execution mode auto vectorized blocked (%s); falling back to pit_replay", gate_block)
            return "pit_replay", f"fallback_pit_replay:{gate_block}"
        return "vectorized", "auto_causal_vectorized"
    _warn_unverified_pit_replay_once(factor, requested="auto")
    return "pit_replay", "fallback_pit_replay:unverified_factor_causality"


def _warn_unverified_pit_replay_once(factor: Any, *, requested: str = "auto") -> None:
    if getattr(factor, "_warned_unverified_pit_replay", False): return
    try: setattr(factor, "_warned_unverified_pit_replay", True)
    except AttributeError: pass
    detail = "vectorized blocked" if requested == "vectorized" else "auto fell back to pit_replay"
    (getattr(factor, "logger", None) or logging.getLogger(__name__)).warning("Slot execution mode %s for %s (unverified_factor_causality); falling back to pit_replay. Set CAUSAL_VECTORIZED = True and call verify_factor_causality(factor) to unlock vectorized.", detail, type(factor).__name__)


def supports_pit_replay_fallback(factor: Any, factor_base_cls: type | None = None) -> bool:
    """Return whether evaluation routes through clock-driven pit_replay fallback."""
    route = getattr(factor, "_frequency_route", None)
    bar_grid = bool(route.bar_grid) if route is not None else False
    if bar_grid:
        bindings_fn = getattr(type(factor), "_slot_execution_bindings", None)
        bindings = bindings_fn() if (factor_base_cls is None and callable(bindings_fn)) else ()
        base_cls = factor_base_cls or (bindings[0] if isinstance(bindings, tuple) and bindings and isinstance(bindings[0], type) else None)
        base_calc, base_vals = (getattr(base_cls, "calculate_factor", None), getattr(base_cls, "get_factor_values", None)) if base_cls is not None else (None, None)
        if base_cls is not None and base_calc is not None and base_vals is not None and isinstance(factor, base_cls):
            if getattr(type(factor), "calculate_factor", None) is base_calc and getattr(type(factor), "get_factor_values", None) is base_vals:
                return is_intraday_to_daily_bar_slot(factor) and factor_supports_two_stage_intraday(factor)
        return True
    feed = getattr(getattr(factor, "slot", None), "bar_feed", None)
    return feed is not None and not callable(getattr(feed, "read_factor_panel", None))


def require_causal_fast_path_gate(factor: Any) -> None:
    """Fail closed when causal verification fails/is required without safe pit_replay fallback."""
    if id(factor) in _ACTIVE_CAUSAL_PROBE_IDS.get():
        return
    gate_passed = getattr(factor, "_causal_gate_passed", None)
    causal_flag = getattr(factor, "CAUSAL_VECTORIZED", None)
    require_verified = bool(getattr(factor, "_require_causal_verification", False))
    requested = validate_slot_execution_mode(getattr(factor, "slot_execution_mode", "auto"))
    name = getattr(factor, "factor_name", type(factor).__name__)
    if supports_pit_replay_fallback(factor):
        if require_verified and gate_passed is False and requested != "pit_replay":
            raise RuntimeError(f"Causal fast-path gate rejected factor {name}; fallback to pit_replay was not authorized")
        return
    if gate_passed is False or causal_flag is False or ((causal_flag is True or require_verified) and gate_passed is not True):
        if gate_passed is False:
            detail = f"rejected factor {name}"
        elif causal_flag is False:
            detail = f"rejected non-causal (CAUSAL_VECTORIZED=False) factor {name}"
        else:
            detail = f"requires verify_factor_causality() before evaluating factor {name}"
        raise RuntimeError(f"Causal fast-path gate {detail}; no pit_replay fallback exists")


require_ashare_causal_gate = require_causal_fast_path_gate
