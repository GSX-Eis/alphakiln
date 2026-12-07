"""Minimal declarative contract for FactorBase lookback, I7 scale, and data needs."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

_ALLOWED_CONTRACT_KEYS = frozenset(
    ("lookback_sessions", "price_scale_invariant", "required_fields", "required_tables")
)


def validate_positive_sessions(value: object, *, field_name: str = "lookback_sessions") -> int | None:
    """Validate an optional positive integer trading-session count."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or int(value) <= 0:
        raise ValueError(f"{field_name} must be a positive integer, got {value!r}")
    return int(value)


def _normalize_optional_names(value: object, *, field_name: str) -> tuple[str, ...] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise TypeError(f"{field_name} must be an iterable of nonempty strings or None")
    items = []
    for elem in value:
        if not isinstance(elem, str) or not elem.strip():
            raise ValueError(f"{field_name} entries must be nonempty strings, got {elem!r}")
        items.append(elem)
    return tuple(dict.fromkeys(items))


@dataclass(frozen=True)
class FactorContract:
    """Declarative factor metadata shared across Gate v2, PIT replay, and batch readers.

    Contract boundaries:
    - ``lookback_sessions`` declares the factor's own lookback window (used for
      data preloading and ``windowed_pit_replay`` when ``one_pass`` is not active);
      it does NOT promise day-by-day input truncation for I7 ``one_pass`` factors.
    - ``pit_window`` is an explicit framework truncation directive: whenever set on
      the factor, execution deterministically routes to ``windowed_pit_replay(W)``
      and never upgrades to ``one_pass``.
    """

    lookback_sessions: int | None = None
    price_scale_invariant: bool | None = None
    required_fields: tuple[str, ...] | None = None
    required_tables: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "lookback_sessions", validate_positive_sessions(self.lookback_sessions))
        psi = self.price_scale_invariant
        if psi is not None:
            if not isinstance(psi, (bool, np.bool_)):
                raise ValueError(f"price_scale_invariant must be a bool or None, got {psi!r}")
            object.__setattr__(self, "price_scale_invariant", bool(psi))
        object.__setattr__(self, "required_fields", _normalize_optional_names(self.required_fields, field_name="required_fields"))
        object.__setattr__(self, "required_tables", _normalize_optional_names(self.required_tables, field_name="required_tables"))

    def as_cache_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation for cache keys and provenance."""
        return {
            "lookback_sessions": self.lookback_sessions,
            "price_scale_invariant": self.price_scale_invariant,
            "required_fields": list(self.required_fields) if self.required_fields is not None else None,
            "required_tables": list(self.required_tables) if self.required_tables is not None else None,
        }


def _coerce_factor_contract(raw: Any, *, source_name: str = "FACTOR_CONTRACT") -> FactorContract:
    if raw is None:
        return FactorContract()
    if isinstance(raw, FactorContract):
        return raw
    if isinstance(raw, Mapping):
        if unknown := set(raw.keys()) - _ALLOWED_CONTRACT_KEYS:
            raise ValueError(f"Unknown FactorContract keys: {sorted(unknown)}")
        return FactorContract(**{k: raw[k] for k in _ALLOWED_CONTRACT_KEYS if k in raw})
    raise TypeError(f"{source_name} must be FactorContract, mapping, or None, got {type(raw).__name__}")


def explicit_pit_window(factor: Any) -> int | None:
    """Validate and return the explicit ``pit_window`` truncation directive on ``factor``."""
    return validate_positive_sessions(getattr(factor, "pit_window", None), field_name="pit_window")


def _merge_pit_window(base: FactorContract, factor: Any) -> FactorContract:
    pit_window = explicit_pit_window(factor)
    if base.lookback_sessions is not None and pit_window is not None and base.lookback_sessions != pit_window:
        raise ValueError(f"Conflicting lookback_sessions ({base.lookback_sessions}) and pit_window ({pit_window})")
    if base.lookback_sessions is None and pit_window is not None:
        return FactorContract(
            lookback_sessions=pit_window,
            price_scale_invariant=base.price_scale_invariant,
            required_fields=base.required_fields,
            required_tables=base.required_tables,
        )
    return base


def resolve_factor_contract(factor: Any) -> FactorContract:
    """Resolve and validate ``FACTOR_CONTRACT`` merged with instance ``pit_window``."""
    base = _coerce_factor_contract(getattr(factor, "FACTOR_CONTRACT", None), source_name="FACTOR_CONTRACT")
    return _merge_pit_window(base, factor)


def effective_factor_contract(factor: Any) -> FactorContract:
    """Resolve the effective FactorContract, honoring instance ``get_factor_contract()`` overrides."""
    if not isinstance(factor, type) and callable(getter := getattr(factor, "get_factor_contract", None)):
        base = _coerce_factor_contract(getter(), source_name="get_factor_contract()")
        return _merge_pit_window(base, factor)
    return resolve_factor_contract(factor)


def effective_pit_window(factor: Any) -> int | None:
    """Return the validated effective PIT lookback window in trading sessions."""
    return effective_factor_contract(factor).lookback_sessions
