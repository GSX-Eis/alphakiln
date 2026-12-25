"""Registry of explicitly supplied market adapters and slot provider runtimes."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .contracts import MarketSlot


class SlotRegistry:
    def __init__(self) -> None:
        self._slots: dict[str, MarketSlot] = {}

    def register(self, slot: MarketSlot) -> None:
        if not isinstance(slot, MarketSlot):
            raise TypeError('register expects a MarketSlot')
        if slot.slot_id in self._slots:
            raise ValueError(f'MarketSlot already registered: {slot.slot_id!r}')
        self._slots[slot.slot_id] = slot

    def get(self, slot_id: str) -> MarketSlot:
        try:
            return self._slots[slot_id]
        except KeyError:
            raise KeyError(f'Unknown MarketSlot: {slot_id!r}') from None


@dataclass(frozen=True)
class SlotProviderRuntime:
    """Runtime hooks registered by concrete market slot providers."""

    provider_kind: str
    market_domain: str | None = None
    panel_reader_cls: type[Any] | None = None
    aux_cls: type[Any] | None = None
    universe_cls: type[Any] | None = None
    microstructure_cls: type[Any] | None = None
    require_panel_profile: Callable[..., Any] | None = None
    resolve_slot_profile: Callable[..., Any] | None = None
    legacy_calendar_id: str | None = None


_RUNTIMES: dict[str, SlotProviderRuntime] = {}
_DOMAIN_PROVIDERS: dict[str, str] = {}
_PANEL_READER_FACTORIES: dict[str, Callable[..., Any]] = {}


def _ensure_builtin_jq_ashare_runtime() -> None:
    if 'jq_ashare_local' not in _RUNTIMES:
        from utils.jq_ashare_local import builtin_jq_ashare_runtime

        register_slot_runtime(builtin_jq_ashare_runtime())


def register_slot_runtime(runtime: SlotProviderRuntime) -> None:
    _RUNTIMES[runtime.provider_kind] = runtime
    if runtime.market_domain is not None:
        _DOMAIN_PROVIDERS[runtime.market_domain] = runtime.provider_kind
        if runtime.panel_reader_cls is not None and runtime.market_domain not in _PANEL_READER_FACTORIES:
            _PANEL_READER_FACTORIES[runtime.market_domain] = runtime.panel_reader_cls


def register_panel_reader_factory(market_domain: str, factory: Callable[..., Any]) -> None:
    _PANEL_READER_FACTORIES[market_domain] = factory


def resolve_slot_runtime(provider_kind: str) -> SlotProviderRuntime:
    runtime = _RUNTIMES.get(provider_kind)
    if runtime is None and provider_kind == 'jq_ashare_local':
        _ensure_builtin_jq_ashare_runtime()
        runtime = _RUNTIMES.get(provider_kind)
    if runtime is None:
        raise KeyError(
            f'Unknown SlotProviderRuntime: {provider_kind!r}; '
            'register the slot provider before resolving'
        )
    return runtime


def resolve_panel_reader_class(market_domain: str = 'cn_equity') -> type[Any]:
    provider_kind = _DOMAIN_PROVIDERS.get(market_domain)
    if provider_kind is None and market_domain == 'cn_equity':
        _ensure_builtin_jq_ashare_runtime()
        provider_kind = _DOMAIN_PROVIDERS.get(market_domain)
    if provider_kind is not None:
        reader_cls = _RUNTIMES[provider_kind].panel_reader_cls
        if reader_cls is not None:
            return reader_cls
    raise KeyError(
        f'No panel reader class registered for market_domain={market_domain!r}; '
        'register the slot provider before resolving'
    )


def resolve_panel_reader(connection: Any, *, market_domain: str = 'cn_equity', **kwargs: Any) -> Any:
    factory = _PANEL_READER_FACTORIES.get(market_domain)
    if factory is None and market_domain == 'cn_equity':
        _ensure_builtin_jq_ashare_runtime()
        factory = _PANEL_READER_FACTORIES.get(market_domain)
    if factory is None:
        raise KeyError(
            f'No panel reader factory registered for market_domain={market_domain!r}; '
            'register the slot provider before resolving'
        )
    return factory(connection, **kwargs)
