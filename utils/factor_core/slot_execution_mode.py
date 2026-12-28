"""Tiered Slot execution mode resolution, causal gate contracts, and built-in incremental engines."""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date, datetime
import hashlib
import json
import logging
import math
from numbers import Integral, Real
import os
from pathlib import Path
import stat
from typing import Any, Protocol, runtime_checkable
import numpy as np
import pandas as pd

SLOT_EXECUTION_MODES = ("auto", "vectorized", "incremental", "pit_replay")
RESOLVED_EXECUTION_MODES = ("vectorized", "incremental", "pit_replay")
CAUSAL_GATE_SCOPE_KEYS: tuple[str, ...] = (
    "start_date",
    "end_date",
    "calendar_hash",
    "data_revision",
    "dynamic_pool_mode",
    "stock_pools_hash",
)
_BAR_KEYS = ["timestamp_utc", "instrument_id"]
_SUPPORTED_ROLLING_AGGS = ("mean", "sum", "std", "min", "max", "median")
_ACTIVE_CAUSAL_PROBE_IDS: ContextVar[frozenset[int]] = ContextVar("_active_causal_probe_ids", default=frozenset())
_ACTIVE_ASHARE_PROBE_IDS = _ACTIVE_CAUSAL_PROBE_IDS
_UNFILTERED_FACTOR_POOL_SCOPE_IDS: ContextVar[frozenset[int]] = ContextVar(
    "_unfiltered_factor_pool_scope_ids", default=frozenset(),
)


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


def slot_has_historical_revision(factor) -> tuple[bool, str]:
    """Conservatively decide whether a Slot's BarFeed/Universe/AuxFeatures can revise history."""
    from utils.slots.contracts import component_revision_flag

    slot = getattr(factor, "slot", None)
    if slot is None:
        return True, "missing_slot"

    policy = getattr(slot, "adjustment_policy", None)
    if policy not in (None, "none"):
        return True, f"adjustment_policy={policy}"

    feed = slot.bar_feed
    universe = slot.universe
    aux = getattr(slot, "aux_features", None)
    if getattr(slot, "has_historical_revision", None) is True:
        return True, "slot_has_historical_revision"
    if component_revision_flag(feed) is True:
        return True, "feed_has_historical_revision"
    if component_revision_flag(universe) is True:
        return True, "universe_has_historical_revision"
    if component_revision_flag(aux) is True:
        return True, "aux_features_has_historical_revision"
    if component_revision_flag(slot) is True:
        return True, "slot_has_historical_revision"

    slot_static = component_revision_flag(slot) is False
    feed_static = slot_static or component_revision_flag(feed) is False
    if not feed_static:
        return True, "unverified_bar_feed"

    universe_static = (
        slot_static
        or component_revision_flag(universe) is False
        or hasattr(universe, "instrument_metadata")
    )
    if not universe_static:
        return True, "unverified_universe"

    aux_static = aux is None or slot_static or component_revision_flag(aux) is False
    if not aux_static:
        return True, "unverified_aux_features"

    return False, "immutable_no_revision"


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
    from utils.factor_core import intraday_streaming
    supports_two_stage = bar_grid and intraday_streaming.is_intraday_to_daily_bar_slot(factor) and intraday_streaming.factor_supports_two_stage_intraday(factor)

    if requested == "incremental":
        return (True, "incremental", "explicit_incremental_requested") if supports_inc else (False, "pit_replay", "fallback_pit_replay:incremental_not_implemented")
    if requested == "vectorized":
        if causal_flag is False: return False, "pit_replay", "fallback_pit_replay:non_causal_factor"
        if causal_flag is not True and not supports_two_stage: return False, "pit_replay", "fallback_pit_replay:unverified_factor_causality"
        return True, "vectorized", "explicit_vectorized_requested"
    if supports_inc: return True, "incremental", "auto_incremental_requested"
    if causal_flag is True or (supports_two_stage and causal_flag is not False): return True, "vectorized", "auto_vectorized_requested"
    return False, "pit_replay", "fallback_pit_replay:unverified_factor_causality"


def _canonical_json_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _normalize_scope_date(value: Any) -> str | None:
    if isinstance(value, str):
        return text if (text := value.strip()) else None
    return value.isoformat() if isinstance(value, (date, datetime, pd.Timestamp)) and not pd.isna(value) else None


def _calendar_hash_repr(cal: Any) -> Any:
    if cal is None: return None
    if isinstance(cal, str):
        return cal if cal.strip() else None
    if isinstance(cal, Mapping):
        out: dict[str, str] = {}
        for k, v in sorted(cal.items(), key=lambda kv: str(kv[0])):
            try: h = getattr(v, "calendar_hash", v)
            except ValueError: return None
            if not isinstance(h, str) or not h.strip(): return None
            out[str(k)] = h
        return out or None
    try:
        h = getattr(cal, "calendar_hash", None)
    except ValueError:
        return None
    return h if isinstance(h, str) and h.strip() else None


def _resolve_scope_calendar_hash(factor: Any, slot: Any) -> str | None:
    slot_ch = _calendar_hash_repr(getattr(slot, "calendar", None))
    sess_ch = _calendar_hash_repr(getattr(factor, "session_calendar", None))
    raw_attr = getattr(factor, "calendar_hash", None)
    attr_ch = _calendar_hash_repr(raw_attr)
    if raw_attr is not None and attr_ch is None: return None
    # Ignore the identical per-instrument dict cached by _remember_market_bars so repeat runs match.
    if isinstance(attr_ch, dict) and isinstance(slot_ch, str) and set(attr_ch.values()) == {slot_ch}:
        attr_ch = None
    if slot_ch is None and sess_ch is None and attr_ch is None: return None
    return slot_ch if (isinstance(slot_ch, str) and sess_ch is None and attr_ch is None) else _canonical_json_sha256({"slot": slot_ch, "session": sess_ch, "attr": attr_ch})


def _symlink_chain_has_wal(start_path: Path, *, max_hops: int = 40) -> bool:
    """Return True if any hop along start_path's symlink chain has a sibling .wal or cannot be traversed."""
    cur = start_path
    seen: set[Path] = set()
    for _ in range(max_hops):
        if os.path.lexists(f"{cur}.wal"):
            return True
        if cur in seen:
            return True
        seen.add(cur)
        try:
            if not cur.is_symlink():
                return False
            target = Path(os.readlink(cur))
        except OSError:
            return True
        cur = target if target.is_absolute() else (cur.parent / target)
    return True


def _readonly_profile_catalog_token(
    conn_obj: Any,
    catalog_name: str,
    db_path: Any,
    readonly: Any,
) -> str | None:
    """Derive a fail-closed revision token for a controlled read-only catalog with embedded market_db_profile."""
    import duckdb
    from utils.data_store import _ro_pin_tag, get_opened_duckdb_pin, trusted_framework_db_read
    from utils.file_lock import fetcher_lock
    from utils.market_db.errors import MarketDbProfileError
    from utils.market_db.storage import _profile_table

    pin = get_opened_duckdb_pin(conn_obj)
    if pin is None:
        return None
    pin_raw_path, pin_resolved_path, pin_sig = pin

    if readonly is not True or not isinstance(db_path, str):
        return None
    raw_path_str = db_path.strip()
    if not raw_path_str or raw_path_str == ":memory:":
        return None
    orig_path = Path(raw_path_str)
    try:
        resolved_path = orig_path.resolve(strict=True)
        if resolved_path != pin_resolved_path or pin_raw_path.resolve(strict=True) != resolved_path:
            return None
    except OSError:
        return None

    def _has_wal() -> bool:
        if os.path.lexists(f"{resolved_path}.wal"):
            return True
        if str(orig_path) != str(resolved_path) and os.path.lexists(f"{orig_path}.wal"):
            return True
        return _symlink_chain_has_wal(pin_raw_path)

    if _has_wal():
        return None
    try:
        with trusted_framework_db_read(), fetcher_lock(conn_obj):
            user_row = conn_obj.execute("SELECT current_setting('user')").fetchone()
            if not user_row or user_row[0] != _ro_pin_tag(pin_sig):
                return None
            profile = _profile_table(conn_obj, catalog_name)
    except (duckdb.Error, MarketDbProfileError, TypeError, ValueError, RuntimeError, OSError):
        return None
    if profile is None:
        return None
    if not all(
        isinstance(v, str) and v.strip()
        for v in (profile.db_id, profile.profile_hash, profile.market_domain)
    ):
        return None

    def _stat_sig(st: os.stat_result) -> tuple[int, int, int, int, int]:
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)

    try:
        with resolved_path.open("rb") as handle:
            fd = handle.fileno()
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode) or before.st_size <= 0 or _stat_sig(before) != pin_sig:
                return None
            head_sha256 = hashlib.sha256(handle.read(65536)).hexdigest()
            handle.seek(max(0, before.st_size - 65536))
            tail_sha256 = hashlib.sha256(handle.read(65536)).hexdigest()
            if _stat_sig(os.fstat(fd)) != pin_sig or _stat_sig(resolved_path.stat()) != pin_sig:
                return None
            if (
                pin_raw_path.resolve(strict=True) != resolved_path
                or orig_path.resolve(strict=True) != resolved_path
                or _has_wal()
            ):
                return None
    except OSError:
        return None

    payload = {
        "db_id": profile.db_id,
        "profile_hash": profile.profile_hash,
        "market_domain": profile.market_domain,
        "st_dev": before.st_dev,
        "st_ino": before.st_ino,
        "st_size": before.st_size,
        "st_mtime_ns": before.st_mtime_ns,
        "st_ctime_ns": before.st_ctime_ns,
        "head_sha256": head_sha256,
        "tail_sha256": tail_sha256,
    }
    return f"readonly_profile_v1:{_canonical_json_sha256(payload)}"


def _resolve_catalog_revisions(
    rev: Any, *, pq: bool = False, conn_obj: Any = None,
) -> tuple[tuple[Any, ...], ...] | None:
    """Validate connection_revision entries; fall back to readonly_profile_v1 only when all checks pass."""
    if pq and rev == (("memory", None, None),):
        return rev
    if not isinstance(rev, tuple) or not rev:
        return None
    if not all(isinstance(e, (tuple, list)) and len(e) == 3 for e in rev):
        return None
    if all(isinstance(e[2], str) and e[2].strip() for e in rev):
        return tuple(tuple(e) for e in rev)
    if conn_obj is None:
        return None

    import duckdb
    from utils.data_store import trusted_framework_db_read
    from utils.file_lock import fetcher_lock

    try:
        with trusted_framework_db_read(), fetcher_lock(conn_obj):
            db_rows = conn_obj.execute(
                "SELECT database_name, path, readonly FROM duckdb_databases() WHERE NOT internal"
            ).fetchall()
    except (duckdb.Error, TypeError, ValueError, RuntimeError, OSError):
        return None
    db_info: dict[str, tuple[Any, Any]] = {}
    for row in db_rows:
        if len(row) != 3 or not isinstance(row[0], str) or row[0] in db_info:
            return None
        db_info[row[0]] = (row[1], row[2])

    resolved: list[tuple[Any, Any, str]] = []
    for name, entry_path, gen in rev:
        if isinstance(gen, str) and gen.strip():
            resolved.append((name, entry_path, gen))
            continue
        if not isinstance(name, str) or name not in db_info:
            return None
        if isinstance(entry_path, str) and entry_path.strip() == ":memory:":
            return None
        db_path, readonly = db_info[name]
        token = _readonly_profile_catalog_token(conn_obj, name, db_path, readonly)
        if token is None:
            return None
        resolved.append((name, entry_path, token))
    return tuple(resolved)


def resolve_reliable_data_revision(
    factor: Any, slot: Any, *, on_missing_revision: Any = None,
) -> tuple[Any, Any, Any] | None:
    """Resolve deterministic data revision components; return None (fail-closed) when unreliable."""
    from utils.data_revision import connection_revision
    from utils.data_store import trusted_framework_db_read
    from utils.market_db.identity import slot_market_db_identity

    def _adapter_rev(adp: Any, conn_hint: Any) -> Any:
        raw = adp.cache_revision()
        if raw is None: return None
        adp_conn = conn_hint if conn_hint is not None else getattr(adp, "_conn", None)
        if getattr(adp, "parquet_dir", None):
            vc = (
                _resolve_catalog_revisions(raw[0], pq=not getattr(adp, "duckdb_path", None), conn_obj=adp_conn)
                if isinstance(raw, tuple) and len(raw) == 2
                else None
            )
            if vc is None and callable(on_missing_revision) and isinstance(raw, tuple) and len(raw) == 2:
                on_missing_revision(raw[0], adapter=adp, conn=adp_conn)
            return (vc, raw[1]) if (vc is not None and raw[1] is not None) else None
        vc = _resolve_catalog_revisions(raw, conn_obj=adp_conn)
        if vc is None and callable(on_missing_revision):
            on_missing_revision(raw, adapter=adp, conn=adp_conn)
        return vc

    def _conn_rev_of(conn_obj: Any, adp_hint: Any) -> Any:
        try:
            with trusted_framework_db_read(): raw_conn_rev = connection_revision(conn_obj)
        except (TypeError, ValueError, RuntimeError, OSError): return None
        vc = _resolve_catalog_revisions(raw_conn_rev, conn_obj=conn_obj)
        if vc is None and callable(on_missing_revision):
            on_missing_revision(raw_conn_rev, adapter=adp_hint, conn=conn_obj)
        return vc

    bf = getattr(slot, "bar_feed", None)
    feed_adapter, factor_adapter = getattr(bf, "adapter", None), getattr(factor, "_duckdb_adapter", None)
    feed_conn, factor_conn = getattr(bf, "connection", None), getattr(factor, "db_connection", None)
    source_revs: list[Any] = []
    # Bind the actual BarFeed source first, then any distinct factor-level adapter/connection.
    if feed_adapter is not None:
        if (r := _adapter_rev(feed_adapter, feed_conn)) is None: return None
        source_revs.append(r)
    elif getattr(bf, "parquet_dir", None):
        return None
    elif feed_conn is not None:
        if (r := _conn_rev_of(feed_conn, None)) is None: return None
        source_revs.append(r)

    if factor_adapter is not None and factor_adapter is not feed_adapter:
        if (r := _adapter_rev(factor_adapter, factor_conn)) is None: return None
        source_revs.append(r)
    elif factor_adapter is None and getattr(factor, "parquet_dir", None):
        return None
    elif factor_adapter is None and factor_conn is not None and factor_conn is not feed_conn:
        if (r := _conn_rev_of(factor_conn, None)) is None: return None
        source_revs.append(r)

    conn_rev: Any = None if not source_revs else (source_revs[0] if len(source_revs) == 1 else tuple(source_revs))
    exp = getattr(factor, "source_revision", None)
    has_exp = isinstance(exp, str) and bool(exp.strip())
    raw_fp = getattr(slot, "slot_data_fingerprint", None) if slot is not None else None
    try:
        sfp = json.loads(json.dumps(dict(raw_fp), sort_keys=True, separators=(",", ":"), allow_nan=False)) if isinstance(raw_fp, Mapping) else raw_fp
    except (TypeError, ValueError): return None
    sid = slot_market_db_identity(slot) if slot is not None else {}
    has_fp = sfp is not None and (not isinstance(sfp, str) or bool(sfp.strip())) and sfp not in (sid, {})
    return None if (conn_rev is None and not has_exp and not has_fp) else (conn_rev, (exp if has_exp else None), (sfp if has_fp else None))


def build_causal_gate_scope(factor: Any) -> dict[str, str] | None:
    """Build the authoritative 6-key causal gate scope for fail-closed fast-path admission."""
    slot = getattr(factor, "slot", None)
    start_date, end_date = _normalize_scope_date(getattr(factor, "start_date", None)), _normalize_scope_date(getattr(factor, "end_date", None))
    calendar_hash, rev_parts = _resolve_scope_calendar_hash(factor, slot), resolve_reliable_data_revision(factor, slot)
    dyn_mode = getattr(factor, "dynamic_pool_mode", "factor")
    if None in (start_date, end_date, calendar_hash, rev_parts) or not isinstance(dyn_mode, str) or not dyn_mode.strip():
        return None
    all_s, pools = getattr(factor, "all_stocks", None), getattr(factor, "stock_pools_by_period", None)
    dyn, sp_pool = bool(getattr(factor, "use_dynamic_pool", False)), getattr(factor, "stock_pool", None)
    effective_dyn = (
        True
        if (
            not dyn
            and id(factor) in _UNFILTERED_FACTOR_POOL_SCOPE_IDS.get()
            and dyn_mode == "factor"
            and pools is not None
        )
        else dyn
    )
    try:
        all_norm = None if all_s is None else (sorted(all_s) if (effective_dyn or pools is not None) else list(all_s))
        pools_norm = ({str(k): (sorted(v) if isinstance(v, (set, frozenset)) else list(v)) for k, v in sorted(pools.items(), key=lambda kv: str(kv[0]))}
                      if isinstance(pools, Mapping) else pools)
        stock_pools_hash = _canonical_json_sha256({"use_dynamic_pool": effective_dyn, "stock_pool": list(sp_pool) if sp_pool is not None else None, "all_stocks": all_norm, "stock_pools_by_period": pools_norm})
        data_revision = _canonical_json_sha256(list(rev_parts))
    except (TypeError, ValueError):
        return None
    return {"start_date": start_date, "end_date": end_date, "calendar_hash": calendar_hash, "data_revision": data_revision, "dynamic_pool_mode": dyn_mode, "stock_pools_hash": stock_pools_hash}


def causal_gate_scope_matches(factor: Any, *, stored_scope: Mapping[str, Any] | None = None) -> tuple[bool, str]:
    """Verify exact 6-key equality between the stored gate scope and current factor scope."""
    scope = stored_scope if stored_scope is not None else getattr(factor, "_causal_gate_scope", None)
    if not isinstance(scope, Mapping) or set(scope.keys()) != set(CAUSAL_GATE_SCOPE_KEYS):
        return False, "missing_causal_gate_scope"
    if any(not isinstance(scope.get(k), str) or not str(scope.get(k)).strip() for k in CAUSAL_GATE_SCOPE_KEYS):
        return False, "invalid_causal_gate_scope"
    current = build_causal_gate_scope(factor)
    if current is None:
        return False, "unverifiable_causal_gate_scope"
    for key in CAUSAL_GATE_SCOPE_KEYS:
        if scope[key] != current[key]:
            return False, f"causal_gate_scope_mismatch:{key}"
    return True, "scope_matched"


def _dynamic_bar_grid_revision_only(factor: Any, *, allow_contract_lookback: bool = False) -> tuple[bool, str]:
    """Return True iff historical revision comes exclusively from dynamic_pit price adjustment."""
    from utils.contracts.factor_contract import effective_pit_window, explicit_pit_window
    from utils.slots.contracts import bar_feed_supports_raw_plus_dynamic_pit, component_revision_flag

    slot = getattr(factor, "slot", None)
    if slot is None: return False, "missing_slot"
    if getattr(slot, "adjustment_policy", None) != "dynamic_pit": return False, f"adjustment_policy={getattr(slot, 'adjustment_policy', None)}"
    if getattr(slot, "has_historical_revision", None) is True: return False, "slot_has_historical_revision"
    feed = getattr(slot, "bar_feed", None)
    route_freq, feed_freq = getattr(getattr(factor, "_frequency_route", None), "frequency", None), getattr(feed, "frequency", None)
    if any(getattr(f, "kind", None) == "week" or getattr(f, "canonical", None) == "1w" for f in (route_freq, feed_freq)):
        return False, "weekly_intraweek_split_revision"
    if not bar_feed_supports_raw_plus_dynamic_pit(feed): return False, "feed_not_dynamic_pit_only"
    universe, aux = getattr(slot, "universe", None), getattr(slot, "aux_features", None)
    if component_revision_flag(universe) is True: return False, "universe_has_historical_revision"
    if not (component_revision_flag(universe) is False or hasattr(universe, "instrument_metadata")): return False, "unverified_universe"
    if component_revision_flag(aux) is True: return False, "aux_features_has_historical_revision"
    if aux is not None and component_revision_flag(aux) is not False: return False, "unverified_aux_features"
    if getattr(factor, "AUX_FEATURES", None) or getattr(factor, "PIT_FINANCIAL_TABLES", None): return False, "aux_or_pit_financial_revision"
    if explicit_pit_window(factor) is not None: return False, "explicit_pit_window"
    if not allow_contract_lookback and effective_pit_window(factor) is not None: return False, "effective_pit_window"
    return True, "dynamic_pit_only"


_UNSET: Any = object()


def _resolve_verified_intraday_streaming_reason(
    factor: Any, *, verified: bool | None, causal_scope: Mapping[str, Any] | None, intraday_streaming_verified: Any = _UNSET, dynamic_pit: bool,
) -> str | None:
    from utils.factor_core import intraday_streaming
    proof = getattr(factor, "_causal_gate_intraday_streaming", None) if intraday_streaming_verified is _UNSET else intraday_streaming_verified
    matched = intraday_streaming.intraday_streaming_proof_matches(factor, proof) if verified is True else None
    if matched is None or not causal_gate_scope_matches(factor, stored_scope=causal_scope)[0]:
        return None
    if matched == "two_stage": return "dynamic_pit_intraday_two_stage" if dynamic_pit else "intraday_two_stage"
    return "dynamic_pit_intraday_overlap" if dynamic_pit else "intraday_overlap"


def _resolve_dynamic_bar_grid_mode(
    factor: Any, factor_base_cls: type, *, requested: str, verified: bool | None, price_scale_invariant: bool | None,
    causal_scope: Mapping[str, Any] | None, intraday_streaming_verified: Any = _UNSET,
) -> tuple[str, str] | None:
    """Resolve Scope-Bound one_pass, intraday streaming, or same_anchor_pit_replay for dynamic_pit bar_grid."""
    from utils.contracts.factor_contract import effective_factor_contract, effective_pit_window
    from utils.factor_core import intraday_streaming

    if getattr(getattr(factor, "slot", None), "adjustment_policy", None) != "dynamic_pit": return None
    if requested == "incremental": return "pit_replay", "fallback_pit_replay:adjustment_policy=dynamic_pit"
    if getattr(factor, "CAUSAL_VECTORIZED", None) is False: return "pit_replay", "fallback_pit_replay:non_causal_factor"
    proof = getattr(factor, "_causal_gate_intraday_streaming", None) if intraday_streaming_verified is _UNSET else intraday_streaming_verified
    matched_sv = intraday_streaming.intraday_streaming_proof_matches(factor, proof)
    dyn_only, dyn_reason = _dynamic_bar_grid_revision_only(factor, allow_contract_lookback=matched_sv in intraday_streaming.INTRADAY_STREAMING_MODES)
    if not dyn_only: return "pit_replay", f"fallback_pit_replay:{dyn_reason}"
    if verified is False: return "pit_replay", "fallback_pit_replay:causal_gate_failed"
    if verified is not True: return "pit_replay", "fallback_pit_replay:causal_verification_required"
    scope_ok, scope_reason = causal_gate_scope_matches(factor, stored_scope=causal_scope)
    if not scope_ok: return "pit_replay", f"fallback_pit_replay:{scope_reason}"
    if id(factor) in _UNFILTERED_FACTOR_POOL_SCOPE_IDS.get() and getattr(factor, "_causal_gate_unfiltered_union_verified", None) is not True:
        return "pit_replay", "fallback_pit_replay:unfiltered_union_pit_i7_unverified"
    psi = price_scale_invariant if price_scale_invariant is not None else getattr(factor, "_causal_gate_price_scale_invariant", None)
    if psi is True and effective_factor_contract(factor).price_scale_invariant is not False:
        if (sr := _resolve_verified_intraday_streaming_reason(factor, verified=verified, causal_scope=causal_scope, intraday_streaming_verified=proof, dynamic_pit=True)) is not None:
            return "vectorized", sr
        if intraday_streaming.is_protocol_only_two_stage_intraday(factor, factor_base_cls):
            return "pit_replay", "fallback_pit_replay:two_stage_streaming_proof_required"
        return ("pit_replay", "fallback_pit_replay:effective_pit_window") if effective_pit_window(factor) is not None else ("vectorized", "dynamic_pit_one_pass")
    return ("pit_replay", "fallback_pit_replay:effective_pit_window") if effective_pit_window(factor) is not None else ("pit_replay", "dynamic_pit_same_anchor_pit_replay")


def _causal_gate_block_reason(verified: bool | None, require_verified: bool) -> str | None:
    if verified is False:
        return "causal_gate_failed"
    if require_verified and verified is not True:
        return "causal_verification_required"
    return None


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

    from utils.factor_core import intraday_streaming

    stream_reason = (
        _resolve_verified_intraday_streaming_reason(
            factor, verified=verified, causal_scope=causal_scope,
            intraday_streaming_verified=intraday_streaming_verified, dynamic_pit=False,
        )
        if bar_grid and gate_block is None and causal_flag is not False
        else None
    )
    proto_only = bar_grid and intraday_streaming.is_protocol_only_two_stage_intraday(factor, factor_base_cls)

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


def uses_factor_adjusted_pricing(factor: Any) -> bool:
    """Return whether the factor's Slot/BarFeed uses dynamic PIT factor-adjusted pricing."""
    slot = getattr(factor, "slot", None)
    feed = getattr(slot, "bar_feed", None)
    return bool(
        getattr(slot, "adjustment_policy", None) == "dynamic_pit"
        or getattr(slot, "uses_factor_adjusted_pricing", False)
        or getattr(feed, "uses_factor_adjusted_pricing", False)
    )


def supports_pit_replay_fallback(factor: Any) -> bool:
    """Return whether evaluation routes through clock-driven pit_replay fallback."""
    route = getattr(factor, "_frequency_route", None)
    bar_grid = bool(route.bar_grid) if route is not None else False
    if bar_grid:
        from utils.factor_base import FactorBase
        from utils.factor_core import intraday_streaming
        if (
            isinstance(factor, FactorBase)
            and type(factor).calculate_factor is FactorBase.calculate_factor
            and type(factor).get_factor_values is FactorBase.get_factor_values
        ):
            return intraday_streaming.is_intraday_to_daily_bar_slot(factor) and intraday_streaming.factor_supports_two_stage_intraday(factor)
        return True
    feed = getattr(getattr(factor, "slot", None), "bar_feed", None)
    return feed is not None and not callable(getattr(feed, "read_factor_panel", None))


@contextmanager
def _causal_probe_context(factor: Any):
    """Allow verify_factor_causality internal probes without exposing a public bypass."""
    token = _ACTIVE_CAUSAL_PROBE_IDS.set(_ACTIVE_CAUSAL_PROBE_IDS.get() | {id(factor)})
    try:
        yield
    finally:
        _ACTIVE_CAUSAL_PROBE_IDS.reset(token)


@contextmanager
def _unfiltered_factor_mode_scope_context(factor: Any):
    """Preserve verified dynamic_pool_mode='factor' scope during get_factor_values_unfiltered."""
    token = _UNFILTERED_FACTOR_POOL_SCOPE_IDS.set(_UNFILTERED_FACTOR_POOL_SCOPE_IDS.get() | {id(factor)})
    try:
        yield
    finally:
        _UNFILTERED_FACTOR_POOL_SCOPE_IDS.reset(token)


_ashare_causal_probe_context = _causal_probe_context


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
