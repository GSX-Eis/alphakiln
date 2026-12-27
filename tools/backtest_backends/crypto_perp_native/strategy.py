"""Minimal synchronous event-driven strategy protocol for crypto_perp_native."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any


def freeze_value(value: Any) -> Any:
    """Recursively freeze nested containers (including NumPy arrays) into immutable views."""
    if hasattr(value, "tolist") and hasattr(value, "ndim"):
        return freeze_value(value.tolist())
    if isinstance(value, Mapping):
        return MappingProxyType({k: freeze_value(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze_value(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(freeze_value(v) for v in value)
    return value


@dataclass(frozen=True)
class InstrumentView:
    instrument_id: str; venue: str; multiplier: float
    qty_step: float; min_qty: float; min_notional: float; imr: float; mmr: float


@dataclass(frozen=True)
class PositionView:
    instrument_id: str; qty: float; avg_entry: float; iso_margin: float; opened_ns: int
    group_qtys: Mapping[str, float]


@dataclass(frozen=True)
class PitEvent:
    event_ts_ns: int; available_at_ns: int; eff_ns: int
    instrument_id: str | None; event_id: str | None; payload: Mapping[str, Any]


@dataclass(frozen=True)
class LiquidationEvent:
    ts_ns: int; session_date: str; instrument_id: str; venue: str; side: str
    qty: float; price: float; fee: float; liquidation_fee: float; fill_id: str
    cleared_groups: tuple[str, ...]


@dataclass(frozen=True)
class OrderResult:
    filled_qty: float; avg_price: float; fee: float
    fill_id: str | None; reject_reason: str | None


class PerpContext:
    """Read-only causal context exposed to ``CryptoPerpStrategy`` callbacks."""

    __slots__ = (
        "_ts_ns", "_session_date", "_initial_capital", "_venue_capitals", "_events",
        "_wallet_fn", "_free_margin_fn", "_position_fn", "_spec_fn", "_tob_fn", "_tob_ts_fn",
        "_mark_fn", "_timer_fn", "_submit_fn",
    )

    def __init__(
        self, *, ts_ns: int, session_date: str, initial_capital: float, venue_capitals: Mapping[str, float],
        events: tuple[PitEvent, ...], wallet_fn: Callable[[str | None], float], free_margin_fn: Callable[[str | None], float],
        position_fn: Callable[[str], PositionView], spec_fn: Callable[[str], InstrumentView],
        tob_fn: Callable[[str], tuple[float | None, float | None]], mark_fn: Callable[[str], float | None],
        timer_fn: Callable[[int], None], submit_fn: Callable[..., OrderResult],
        tob_ts_fn: Callable[[str], tuple[float | None, float | None, int | None]] | None = None,
    ) -> None:
        for k, v in (
            ("_ts_ns", int(ts_ns)), ("_session_date", str(session_date)), ("_initial_capital", float(initial_capital)),
            ("_venue_capitals", MappingProxyType({str(vk): float(vv) for vk, vv in venue_capitals.items()})),
            ("_events", tuple(events)), ("_wallet_fn", wallet_fn), ("_free_margin_fn", free_margin_fn),
            ("_position_fn", position_fn), ("_spec_fn", spec_fn), ("_tob_fn", tob_fn), ("_mark_fn", mark_fn),
            ("_tob_ts_fn", tob_ts_fn if tob_ts_fn is not None else lambda cid: (*tob_fn(cid), None)),
            ("_timer_fn", timer_fn), ("_submit_fn", submit_fn),
        ):
            object.__setattr__(self, k, v)

    def __setattr__(self, name: str, value: Any) -> None: raise AttributeError(f"PerpContext is read-only (cannot set {name!r})")
    def __delattr__(self, name: str) -> None: raise AttributeError(f"PerpContext is read-only (cannot delete {name!r})")

    @property
    def ts_ns(self) -> int: return self._ts_ns
    @property
    def session_date(self) -> str: return self._session_date
    @property
    def initial_capital(self) -> float: return self._initial_capital
    @property
    def venue_capitals(self) -> Mapping[str, float]: return self._venue_capitals
    @property
    def events(self) -> tuple[PitEvent, ...]: return self._events

    def wallet_balance(self, venue: str | None = None) -> float: return float(self._wallet_fn(venue))
    def free_margin(self, venue: str | None = None) -> float: return float(self._free_margin_fn(venue))
    def position(self, cid: str) -> PositionView: return self._position_fn(cid)
    def instrument_spec(self, cid: str) -> InstrumentView: return self._spec_fn(cid)
    def top_of_book(self, cid: str) -> tuple[float | None, float | None]: return self._tob_fn(cid)
    def mark_price(self, cid: str) -> float | None: return self._mark_fn(cid)
    def schedule_timer(self, ts_ns: int) -> None: self._timer_fn(ts_ns)

    def top_of_book_with_ts(self, cid: str) -> tuple[float | None, float | None, int | None]:
        """Return remaining best bid, best ask and snapshot observation time in UTC ns, if known."""
        return self._tob_ts_fn(cid)

    def submit_order(
        self, cid: str, side: str, qty: float, *, leg_id: str | None = None,
        spread_group_id: str | None = None, reduce_only: bool = False, limit_price: float | None = None,
    ) -> OrderResult:
        return self._submit_fn(cid, side, qty, leg_id=leg_id, spread_group_id=spread_group_id, reduce_only=reduce_only, limit_price=limit_price)


class CryptoPerpStrategy:
    """Base class for synchronous event-driven ``crypto_perp_native`` strategies."""

    def __init__(self, params: Mapping[str, Any] | None = None) -> None:
        self.params: Mapping[str, Any] = freeze_value(dict(params or {}))

    def on_step(self, ctx: PerpContext) -> None:
        raise NotImplementedError("CryptoPerpStrategy subclasses must implement on_step(ctx)")

    def on_liquidation(self, ctx: PerpContext, event: LiquidationEvent) -> None:
        return None


__all__ = [
    "CryptoPerpStrategy", "InstrumentView", "LiquidationEvent", "OrderResult",
    "PerpContext", "PitEvent", "PositionView", "freeze_value",
]
