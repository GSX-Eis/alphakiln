"""Causal gate scope, revision resolution, and dynamic-PIT admission primitives."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date, datetime
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any

import pandas as pd

from utils.slots.intraday_protocol import (
    INTRADAY_STREAMING_MODES,
    intraday_streaming_proof_matches,
    is_protocol_only_two_stage_intraday,
)

CAUSAL_GATE_SCOPE_KEYS: tuple[str, ...] = (
    "start_date", "end_date", "calendar_hash", "data_revision", "dynamic_pool_mode", "stock_pools_hash",
)
_ACTIVE_CAUSAL_PROBE_IDS: ContextVar[frozenset[int]] = ContextVar("_active_causal_probe_ids", default=frozenset())
_ACTIVE_ASHARE_PROBE_IDS = _ACTIVE_CAUSAL_PROBE_IDS
_UNFILTERED_FACTOR_POOL_SCOPE_IDS: ContextVar[frozenset[int]] = ContextVar("_unfiltered_factor_pool_scope_ids", default=frozenset())
_UNSET: Any = object()


def slot_has_historical_revision(factor) -> tuple[bool, str]:
    """Conservatively decide whether a Slot's BarFeed/Universe/AuxFeatures can revise history."""
    from utils.slots.contracts import component_revision_flag

    slot = getattr(factor, "slot", None)
    if slot is None: return True, "missing_slot"
    policy = getattr(slot, "adjustment_policy", None)
    if policy not in (None, "none"): return True, f"adjustment_policy={policy}"
    feed, universe, aux = slot.bar_feed, slot.universe, getattr(slot, "aux_features", None)
    if getattr(slot, "has_historical_revision", None) is True: return True, "slot_has_historical_revision"
    if component_revision_flag(feed) is True: return True, "feed_has_historical_revision"
    if component_revision_flag(universe) is True: return True, "universe_has_historical_revision"
    if component_revision_flag(aux) is True: return True, "aux_features_has_historical_revision"
    if component_revision_flag(slot) is True: return True, "slot_has_historical_revision"
    slot_static = component_revision_flag(slot) is False
    if not (slot_static or component_revision_flag(feed) is False): return True, "unverified_bar_feed"
    if not (slot_static or component_revision_flag(universe) is False or hasattr(universe, "instrument_metadata")):
        return True, "unverified_universe"
    if not (aux is None or slot_static or component_revision_flag(aux) is False): return True, "unverified_aux_features"
    return False, "immutable_no_revision"


def _canonical_json_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _normalize_scope_date(value: Any) -> str | None:
    if isinstance(value, str): return text if (text := value.strip()) else None
    return value.isoformat() if isinstance(value, (date, datetime, pd.Timestamp)) and not pd.isna(value) else None


def _calendar_hash_repr(cal: Any) -> Any:
    if cal is None: return None
    if isinstance(cal, str): return cal if cal.strip() else None
    if isinstance(cal, Mapping):
        out: dict[str, str] = {}
        for k, v in sorted(cal.items(), key=lambda kv: str(kv[0])):
            try: h = getattr(v, "calendar_hash", v)
            except ValueError: return None
            if not isinstance(h, str) or not h.strip(): return None
            out[str(k)] = h
        return out or None
    try: h = getattr(cal, "calendar_hash", None)
    except ValueError: return None
    return h if isinstance(h, str) and h.strip() else None


def _resolve_scope_calendar_hash(factor: Any, slot: Any) -> str | None:
    slot_ch = _calendar_hash_repr(getattr(slot, "calendar", None))
    sess_ch = _calendar_hash_repr(getattr(factor, "session_calendar", None))
    raw_attr = getattr(factor, "calendar_hash", None)
    attr_ch = _calendar_hash_repr(raw_attr)
    if raw_attr is not None and attr_ch is None: return None
    # Ignore the identical per-instrument dict cached by _remember_market_bars so repeat runs match.
    if isinstance(attr_ch, dict) and isinstance(slot_ch, str) and set(attr_ch.values()) == {slot_ch}: attr_ch = None
    if slot_ch is None and sess_ch is None and attr_ch is None: return None
    return slot_ch if (isinstance(slot_ch, str) and sess_ch is None and attr_ch is None) else _canonical_json_sha256({"slot": slot_ch, "session": sess_ch, "attr": attr_ch})


def _symlink_chain_has_wal(start_path: Path, *, max_hops: int = 40) -> bool:
    """Return True if any hop along start_path's symlink chain has a sibling .wal or cannot be traversed."""
    cur, seen = start_path, set()
    for _ in range(max_hops):
        if os.path.lexists(f"{cur}.wal") or cur in seen: return True
        seen.add(cur)
        try:
            if not cur.is_symlink(): return False
            target = Path(os.readlink(cur))
        except OSError:
            return True
        cur = target if target.is_absolute() else (cur.parent / target)
    return True


def _readonly_profile_catalog_token(conn_obj: Any, catalog_name: str, db_path: Any, readonly: Any) -> str | None:
    """Derive a fail-closed revision token for a controlled read-only catalog with embedded market_db_profile."""
    import duckdb
    from utils.data_store import _ro_pin_tag, get_opened_duckdb_pin, trusted_framework_db_read
    from utils.file_lock import fetcher_lock
    from utils.market_db.errors import MarketDbProfileError
    from utils.market_db.storage import _profile_table

    pin = get_opened_duckdb_pin(conn_obj)
    if pin is None: return None
    pin_raw_path, pin_resolved_path, pin_sig = pin
    if readonly is not True or not isinstance(db_path, str): return None
    raw_path_str = db_path.strip()
    if not raw_path_str or raw_path_str == ":memory:": return None
    orig_path = Path(raw_path_str)
    try:
        resolved_path = orig_path.resolve(strict=True)
        if resolved_path != pin_resolved_path or pin_raw_path.resolve(strict=True) != resolved_path: return None
    except OSError:
        return None

    def _has_wal() -> bool:
        if os.path.lexists(f"{resolved_path}.wal"): return True
        if str(orig_path) != str(resolved_path) and os.path.lexists(f"{orig_path}.wal"): return True
        return _symlink_chain_has_wal(pin_raw_path)

    if _has_wal(): return None
    try:
        with trusted_framework_db_read(), fetcher_lock(conn_obj):
            user_row = conn_obj.execute("SELECT current_setting('user')").fetchone()
            if not user_row or user_row[0] != _ro_pin_tag(pin_sig): return None
            profile = _profile_table(conn_obj, catalog_name)
    except (duckdb.Error, MarketDbProfileError, TypeError, ValueError, RuntimeError, OSError):
        return None
    if profile is None or not all(isinstance(v, str) and v.strip() for v in (profile.db_id, profile.profile_hash, profile.market_domain)):
        return None

    def _stat_sig(st: os.stat_result) -> tuple[int, int, int, int, int]:
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)

    try:
        with resolved_path.open("rb") as handle:
            fd = handle.fileno()
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode) or before.st_size <= 0 or _stat_sig(before) != pin_sig: return None
            head_sha256 = hashlib.sha256(handle.read(65536)).hexdigest()
            handle.seek(max(0, before.st_size - 65536))
            tail_sha256 = hashlib.sha256(handle.read(65536)).hexdigest()
            if _stat_sig(os.fstat(fd)) != pin_sig or _stat_sig(resolved_path.stat()) != pin_sig: return None
            if pin_raw_path.resolve(strict=True) != resolved_path or orig_path.resolve(strict=True) != resolved_path or _has_wal():
                return None
    except OSError:
        return None

    payload = {
        "db_id": profile.db_id, "profile_hash": profile.profile_hash, "market_domain": profile.market_domain,
        "st_dev": before.st_dev, "st_ino": before.st_ino, "st_size": before.st_size,
        "st_mtime_ns": before.st_mtime_ns, "st_ctime_ns": before.st_ctime_ns,
        "head_sha256": head_sha256, "tail_sha256": tail_sha256,
    }
    return f"readonly_profile_v1:{_canonical_json_sha256(payload)}"


def _resolve_catalog_revisions(
    rev: Any, *, pq: bool = False, conn_obj: Any = None,
) -> tuple[tuple[Any, ...], ...] | None:
    """Validate connection_revision entries; fall back to readonly_profile_v1 only when all checks pass."""
    if pq and rev == (("memory", None, None),): return rev
    if not isinstance(rev, tuple) or not rev: return None
    if not all(isinstance(e, (tuple, list)) and len(e) == 3 for e in rev): return None
    if all(isinstance(e[2], str) and e[2].strip() for e in rev): return tuple(tuple(e) for e in rev)
    if conn_obj is None: return None

    import duckdb
    from utils.data_store import trusted_framework_db_read
    from utils.file_lock import fetcher_lock

    try:
        with trusted_framework_db_read(), fetcher_lock(conn_obj):
            db_rows = conn_obj.execute("SELECT database_name, path, readonly FROM duckdb_databases() WHERE NOT internal").fetchall()
    except (duckdb.Error, TypeError, ValueError, RuntimeError, OSError):
        return None
    db_info: dict[str, tuple[Any, Any]] = {}
    for row in db_rows:
        if len(row) != 3 or not isinstance(row[0], str) or row[0] in db_info: return None
        db_info[row[0]] = (row[1], row[2])

    resolved: list[tuple[Any, Any, str]] = []
    for name, entry_path, gen in rev:
        if isinstance(gen, str) and gen.strip():
            resolved.append((name, entry_path, gen)); continue
        if not isinstance(name, str) or name not in db_info: return None
        if isinstance(entry_path, str) and entry_path.strip() == ":memory:": return None
        db_path, readonly = db_info[name]
        token = _readonly_profile_catalog_token(conn_obj, name, db_path, readonly)
        if token is None: return None
        resolved.append((name, entry_path, token))
    return tuple(resolved)


def resolve_reliable_data_revision(
    factor: Any, slot: Any, *, on_missing_revision: Any = None,
) -> tuple[Any, Any, Any] | None:
    """Resolve deterministic data revision components; return None (fail-closed) when unreliable."""
    from utils.data_revision import connection_revision
    from utils.data_store import trusted_framework_db_read, unwrap_guarded_connection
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
        if vc is None and callable(on_missing_revision): on_missing_revision(raw, adapter=adp, conn=adp_conn)
        return vc

    def _conn_rev_of(conn_obj: Any, adp_hint: Any) -> Any:
        try:
            with trusted_framework_db_read(): raw_conn_rev = connection_revision(conn_obj)
        except (TypeError, ValueError, RuntimeError, OSError): return None
        vc = _resolve_catalog_revisions(raw_conn_rev, conn_obj=conn_obj)
        if vc is None and callable(on_missing_revision): on_missing_revision(raw_conn_rev, adapter=adp_hint, conn=conn_obj)
        return vc

    bf = getattr(slot, "bar_feed", None)
    feed_adapter, factor_adapter = getattr(bf, "adapter", None), getattr(factor, "_duckdb_adapter", None)
    feed_conn, factor_conn = getattr(bf, "connection", None), getattr(factor, "db_connection", None)
    source_revs: list[Any] = []
    # Bind the actual BarFeed source first, then any distinct factor-level adapter/connection.
    if feed_adapter is not None:
        if (r := _adapter_rev(feed_adapter, feed_conn)) is None: return None
        source_revs.append(r)
    elif getattr(bf, "parquet_dir", None): return None
    elif feed_conn is not None:
        if (r := _conn_rev_of(feed_conn, None)) is None: return None
        source_revs.append(r)

    if factor_adapter is not None and factor_adapter is not feed_adapter:
        if (r := _adapter_rev(factor_adapter, factor_conn)) is None: return None
        source_revs.append(r)
    elif factor_adapter is None and getattr(factor, "parquet_dir", None): return None
    elif factor_adapter is None and factor_conn is not None and unwrap_guarded_connection(factor_conn) is not unwrap_guarded_connection(feed_conn):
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
    effective_dyn = True if (not dyn and id(factor) in _UNFILTERED_FACTOR_POOL_SCOPE_IDS.get() and dyn_mode == "factor" and pools is not None) else dyn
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
    if current is None: return False, "unverifiable_causal_gate_scope"
    for key in CAUSAL_GATE_SCOPE_KEYS:
        if scope[key] != current[key]: return False, f"causal_gate_scope_mismatch:{key}"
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


def _resolve_verified_intraday_streaming_reason(
    factor: Any, *, verified: bool | None, causal_scope: Mapping[str, Any] | None, intraday_streaming_verified: Any = _UNSET, dynamic_pit: bool,
) -> str | None:
    proof = getattr(factor, "_causal_gate_intraday_streaming", None) if intraday_streaming_verified is _UNSET else intraday_streaming_verified
    matched = intraday_streaming_proof_matches(factor, proof) if verified is True else None
    if matched is None or not causal_gate_scope_matches(factor, stored_scope=causal_scope)[0]: return None
    if matched == "two_stage": return "dynamic_pit_intraday_two_stage" if dynamic_pit else "intraday_two_stage"
    return "dynamic_pit_intraday_overlap" if dynamic_pit else "intraday_overlap"


def _resolve_dynamic_bar_grid_mode(
    factor: Any, factor_base_cls: type, *, requested: str, verified: bool | None, price_scale_invariant: bool | None,
    causal_scope: Mapping[str, Any] | None, intraday_streaming_verified: Any = _UNSET,
) -> tuple[str, str] | None:
    """Resolve Scope-Bound one_pass, intraday streaming, or same_anchor_pit_replay for dynamic_pit bar_grid."""
    from utils.contracts.factor_contract import effective_factor_contract, effective_pit_window

    if getattr(getattr(factor, "slot", None), "adjustment_policy", None) != "dynamic_pit": return None
    if requested == "incremental": return "pit_replay", "fallback_pit_replay:adjustment_policy=dynamic_pit"
    if getattr(factor, "CAUSAL_VECTORIZED", None) is False: return "pit_replay", "fallback_pit_replay:non_causal_factor"
    proof = getattr(factor, "_causal_gate_intraday_streaming", None) if intraday_streaming_verified is _UNSET else intraday_streaming_verified
    matched_sv = intraday_streaming_proof_matches(factor, proof)
    dyn_only, dyn_reason = _dynamic_bar_grid_revision_only(factor, allow_contract_lookback=matched_sv in INTRADAY_STREAMING_MODES)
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
        if is_protocol_only_two_stage_intraday(factor, factor_base_cls):
            return "pit_replay", "fallback_pit_replay:two_stage_streaming_proof_required"
        return ("pit_replay", "fallback_pit_replay:effective_pit_window") if effective_pit_window(factor) is not None else ("vectorized", "dynamic_pit_one_pass")
    return ("pit_replay", "fallback_pit_replay:effective_pit_window") if effective_pit_window(factor) is not None else ("pit_replay", "dynamic_pit_same_anchor_pit_replay")


def _causal_gate_block_reason(verified: bool | None, require_verified: bool) -> str | None:
    if verified is False: return "causal_gate_failed"
    if require_verified and verified is not True: return "causal_verification_required"
    return None


def uses_factor_adjusted_pricing(factor: Any) -> bool:
    """Return whether the factor's Slot/BarFeed uses dynamic PIT factor-adjusted pricing."""
    slot = getattr(factor, "slot", None)
    feed = getattr(slot, "bar_feed", None)
    return bool(
        getattr(slot, "adjustment_policy", None) == "dynamic_pit"
        or getattr(slot, "uses_factor_adjusted_pricing", False)
        or getattr(feed, "uses_factor_adjusted_pricing", False)
    )


@contextmanager
def _causal_probe_context(factor: Any):
    """Allow verify_factor_causality internal probes without exposing a public bypass."""
    token = _ACTIVE_CAUSAL_PROBE_IDS.set(_ACTIVE_CAUSAL_PROBE_IDS.get() | {id(factor)})
    try: yield
    finally: _ACTIVE_CAUSAL_PROBE_IDS.reset(token)


@contextmanager
def _unfiltered_factor_mode_scope_context(factor: Any):
    """Preserve verified dynamic_pool_mode='factor' scope during get_factor_values_unfiltered."""
    token = _UNFILTERED_FACTOR_POOL_SCOPE_IDS.set(_UNFILTERED_FACTOR_POOL_SCOPE_IDS.get() | {id(factor)})
    try: yield
    finally: _UNFILTERED_FACTOR_POOL_SCOPE_IDS.reset(token)


_ashare_causal_probe_context = _causal_probe_context
