"""Low-level protocol helpers and streaming proof checks for intraday-to-daily bar slots."""
from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral
from typing import Any

import numpy as np

from utils.contracts.factor_contract import effective_factor_contract, explicit_pit_window, validate_positive_sessions
from utils.pit_replay import resolve_warmup_sessions

DEFAULT_INTRADAY_CHUNK_SESSIONS = 20
INTRADAY_STREAMING_MODES: tuple[str, ...] = ("two_stage", "overlap_window")
_PROOF_KEYS = frozenset({"mode", "chunk_sessions", "overlap_sessions"})


def is_intraday_to_daily_bar_slot(factor: Any) -> bool:
    route = getattr(factor, "_frequency_route", None)
    return bool(route is not None and route.bar_grid and getattr(route.frequency, "kind", None) == "intraday" and getattr(factor, "output_frequency", None) in ("1d", "daily"))


def factor_supports_two_stage_intraday(factor: Any) -> bool:
    return callable(getattr(factor, "reduce_intraday_session", None)) and callable(getattr(factor, "calculate_daily_from_reduced", None))


def is_protocol_only_two_stage_intraday(factor: Any, factor_base_cls: type) -> bool:
    return is_intraday_to_daily_bar_slot(factor) and factor_supports_two_stage_intraday(factor) and isinstance(factor, factor_base_cls) and type(factor).calculate_factor is factor_base_cls.calculate_factor


def resolve_intraday_chunk_sessions(factor: Any) -> int:
    raw = next((v for a in ("intraday_chunk_sessions", "chunk_sessions", "CHUNK_SESSIONS") if (v := getattr(factor, a, None)) is not None), None)
    if raw is None: return DEFAULT_INTRADAY_CHUNK_SESSIONS
    if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, Integral) or int(raw) <= 0:
        raise ValueError(f"chunk_sessions must be an integer >= 1, got {raw!r}")
    return int(raw)


def resolve_overlap_sessions(factor: Any) -> int | None:
    if explicit_pit_window(factor) is not None: return None
    cands = [w] if (w := resolve_warmup_sessions(factor)) > 0 else []
    if (lb := effective_factor_contract(factor).lookback_sessions) is not None: cands.append(lb)
    for attr in ("lookback_sessions", "LOOKBACK_SESSIONS"):
        if (val := getattr(factor, attr, None)) is not None and (p := validate_positive_sessions(val, field_name=attr)) is not None: cands.append(p)
    return max(cands) if cands else None


def build_intraday_streaming_proof(factor: Any, mode: str) -> dict[str, Any]:
    if mode not in INTRADAY_STREAMING_MODES: raise ValueError(f"Unsupported intraday streaming mode: {mode!r}")
    cs, ov = resolve_intraday_chunk_sessions(factor), (resolve_overlap_sessions(factor) if mode == "overlap_window" else None)
    if mode == "overlap_window" and ov is None: raise ValueError("overlap_window proof requires finite overlap_sessions")
    return {"mode": mode, "chunk_sessions": cs, "overlap_sessions": ov}


def validate_intraday_streaming_proof(proof: Any) -> dict[str, Any] | None:
    if not isinstance(proof, Mapping) or set(proof.keys()) != _PROOF_KEYS: return None
    mode, cs, ov = proof["mode"], proof["chunk_sessions"], proof["overlap_sessions"]
    if mode not in INTRADAY_STREAMING_MODES or type(cs) is not int or cs < 1: return None
    if (mode == "two_stage" and ov is not None) or (mode == "overlap_window" and (type(ov) is not int or ov < 1)): return None
    return {"mode": mode, "chunk_sessions": cs, "overlap_sessions": ov}


def intraday_streaming_proof_matches(factor: Any, proof: Any) -> str | None:
    p = validate_intraday_streaming_proof(proof)
    if p is None or not is_intraday_to_daily_bar_slot(factor): return None
    try:
        if resolve_intraday_chunk_sessions(factor) != p["chunk_sessions"]: return None
        if p["mode"] == "two_stage": return "two_stage" if factor_supports_two_stage_intraday(factor) else None
        return "overlap_window" if (not factor_supports_two_stage_intraday(factor) and resolve_overlap_sessions(factor) == p["overlap_sessions"]) else None
    except (TypeError, ValueError): return None
