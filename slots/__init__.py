"""Construct and register explicitly configured built-in market slots."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from functools import lru_cache
import importlib
from pathlib import Path
from types import MappingProxyType
from typing import Any

import duckdb

from utils.market_db.errors import MARKET_DB_DOMAIN_MISMATCH, MarketDbProfileError
from utils.slots import MarketSlot, SlotConfig, SlotRegistry, load_slot_config

_INFRA_SUBPACKAGES = frozenset({'declarative', 'futures', '__pycache__'})


@lru_cache(maxsize=1)
def _native_specs() -> Mapping[str, tuple[str, str, str, str, str]]:
    """Map native provider -> (market_domain, asset_class, default_currency, module_name, builder_attr)."""
    specs: dict[str, tuple[str, str, str, str, str]] = {}
    for entry in sorted(Path(__file__).resolve().parent.iterdir()):
        if not entry.is_dir() or entry.name in _INFRA_SUBPACKAGES or not (entry / '__init__.py').is_file():
            continue
        mod_name = f'{__name__}.{entry.name}'
        meta = getattr(importlib.import_module(mod_name), 'NATIVE_SLOT_PROVIDER', None)
        if isinstance(meta, tuple) and len(meta) == 5:
            prov, domain, asset_cls, ccy, attr = meta
            specs[prov] = (domain, asset_cls, ccy, mod_name, attr)
    return MappingProxyType(specs)


def native_slot_domains() -> Mapping[str, str]:
    """Return mapping of built-in native slot provider name to market domain."""
    return MappingProxyType({prov: spec[0] for prov, spec in _native_specs().items()})


def approved_public_remote_configs() -> tuple[str, ...]:
    """Return validated, deduplicated, sorted repo-relative public remote config paths."""
    paths: set[str] = set()
    for spec in _native_specs().values():
        mod = importlib.import_module(spec[3])
        declared = getattr(mod, 'PUBLIC_REMOTE_CONFIGS', ())
        if not isinstance(declared, tuple):
            raise ValueError(f'{spec[3]}.PUBLIC_REMOTE_CONFIGS must be a tuple of config/markets/*.yaml paths')
        for item in declared:
            if (
                not isinstance(item, str)
                or not item.startswith('config/markets/')
                or not item.endswith('.yaml')
                or '\x00' in item
                or '\\' in item
                or '//' in item
                or any(part in ('', '.', '..') for part in item.split('/'))
            ):
                raise ValueError(f'Invalid PUBLIC_REMOTE_CONFIGS entry in {spec[3]}: {item!r}')
            paths.add(item)
    return tuple(sorted(paths))


def is_native_slot_provider(provider: str | None) -> bool:
    return isinstance(provider, str) and provider in _native_specs()


def is_native_futures_provider(provider: str | None) -> bool:
    return isinstance(provider, str) and (spec := _native_specs().get(provider)) is not None and spec[1] == 'futures'


def build_native_futures_slot(
    connection: duckdb.DuckDBPyConnection, profile: Any, *, product_root: str, slot_id: str, view: str,
) -> MarketSlot | None:
    """Build a native futures slot matching ``profile`` via registered providers, or return None."""
    specs = _native_specs()
    domain = getattr(profile, 'market_domain', None)
    selected = next(
        (specs[p] for p in (getattr(profile, 'allowed_slot_providers', ()) or ()) if p in specs and specs[p][1] == 'futures'),
        next((s for s in specs.values() if s[1] == 'futures' and s[0] == domain), None),
    )
    if selected is None:
        return None
    builder = getattr(importlib.import_module(selected[3]), selected[4])
    return builder(connection, product_root=product_root, slot_id=slot_id, currency=getattr(profile, 'currency', None) or selected[2], view=view)


def build_slot_from_config(config: SlotConfig | str | Path, *,
                           connection: duckdb.DuckDBPyConnection | None = None,
                           base_dir: str | Path | None = None) -> MarketSlot:
    """Build a slot from a config or a YAML/JSON path. Native providers borrow connection."""
    if not isinstance(config, SlotConfig):
        path = Path(config).expanduser().resolve()
        config = load_slot_config(path)
        if base_dir is None:
            base_dir = path.parent
    provider = config.bar_feed.provider
    spec = _native_specs().get(provider)
    if spec is None:
        from .declarative import build_declarative_slot

        return build_declarative_slot(config, base_dir=Path(base_dir or '.').expanduser().resolve())

    if connection is None:
        raise ValueError(f'{provider} requires a caller-owned DuckDB connection')
    if config.market_domain is not None and config.market_domain != spec[0]:
        raise MarketDbProfileError(MARKET_DB_DOMAIN_MISMATCH,
                                   f'{provider!r} cannot represent {config.market_domain!r}')
    for name in ('calendar', 'universe', 'aux_features', 'microstructure'):
        component = getattr(config, name)
        if component.provider != provider or (name != 'calendar' and component.options):
            raise ValueError(f'{name} must select the native {provider} component')
    if config.calendar.options.keys() - {'start', 'end', 'calendar_id', 'timezone'}:
        raise ValueError('Native calendar options may only declare start, end, calendar_id and timezone')
    options = dict(config.bar_feed.options)
    if options.keys() & {'start', 'end', 'slot_id', 'commission_bps', 'slippage_bps', 'sell_tax_bps',
                         'calendar', 'calendar_id', 'timezone'}:
        raise ValueError('Declare calendar coverage, slot ID and execution fees in their own sections')
    options.update(config.calendar.options)
    profile = config.execution_profile
    options.update(commission_bps=profile.commission_bps, slippage_bps=profile.slippage_bps)
    builder = getattr(importlib.import_module(spec[3]), spec[4])
    if spec[1] == 'equity':
        slot = replace(builder(connection, sell_tax_bps=profile.sell_tax_bps, **options), slot_id=config.slot_id)
    else:
        slot = builder(connection, slot_id=config.slot_id, **options)
    if slot.microstructure.execution_profile != profile:
        raise ValueError(f'execution_profile must match the {provider} native convention')
    return replace(slot, slot_config_hash=config.slot_config_hash)


def register_builtin_slots(registry: SlotRegistry, configs: Iterable[SlotConfig | str | Path], *,
                           connection: duckdb.DuckDBPyConnection | None = None,
                           base_dir: str | Path | None = None) -> None:
    """Register explicitly supplied instances of any built-in provider."""
    for config in configs:
        registry.register(build_slot_from_config(config, connection=connection, base_dir=base_dir))


from . import jq_ashare_local as _jq_ashare_local  # Register built-in jq_ashare_local runtime.
from .research import open_research_slot, resolve_research_slot

__all__ = [
    'approved_public_remote_configs', 'build_native_futures_slot', 'build_slot_from_config',
    'is_native_futures_provider', 'is_native_slot_provider', 'native_slot_domains',
    'open_research_slot', 'register_builtin_slots', 'resolve_research_slot',
]
