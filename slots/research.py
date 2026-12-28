"""Resolve and open research MarketSlots bound to read-only local MarketDBs."""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path

import duckdb

from utils.market_db.bindings import open_market_db
from utils.market_db.identity import bind_market_db_fingerprint, market_db_identity
from utils.market_db.research import resolve_research_market_db, same_database
from utils.market_db.storage import read_market_db_profile
from utils.slots import MarketSlot, SlotConfig, load_slot_config


def resolve_research_slot(
    declaration: object, slot_id: str | None, base_dir: Path,
) -> tuple[SlotConfig, Path]:
    if isinstance(declaration, str) and declaration != "jq_ashare_local":
        path = (base_dir / Path(declaration).expanduser()).resolve()
        config, base_dir = load_slot_config(path), path.parent
    elif isinstance(declaration, Mapping):
        config = SlotConfig.from_mapping(declaration)
    elif declaration in (None, "jq_ashare_local"):
        from slots.jq_ashare_local import daily_slot_config

        config = daily_slot_config()
    else:
        raise ValueError("Supply a SlotConfig YAML/JSON or a SlotConfig object")
    if slot_id and slot_id != config.slot_id:
        raise ValueError("slot_id disagrees with the SlotConfig")
    return config, base_dir


@contextmanager
def open_research_slot(
    db_id: str, config: SlotConfig, base_dir: Path, *, declared_db: str | None = None,
    connection: duckdb.DuckDBPyConnection | None = None,
) -> Iterator[tuple[MarketSlot, Path]]:
    from slots import build_slot_from_config, native_slot_domains

    path = resolve_research_market_db(db_id)
    if declared_db is not None and not same_database(path, (base_dir / Path(declared_db).expanduser()).resolve()):
        raise ValueError(f"Declared database conflicts with --market-db {db_id!r}")

    with ExitStack() as stack:
        if connection is None:
            connection, profile, _ = stack.enter_context(open_market_db(db_id))
        else:
            catalog_path = connection.execute(
                "SELECT path FROM duckdb_databases() WHERE database_name = current_database()"
            ).fetchone()[0]
            if catalog_path is None or not same_database(path, Path(catalog_path).resolve()):
                raise ValueError(f"Connection conflicts with --market-db {db_id!r}")
            profile, _ = read_market_db_profile(connection)
        if profile.db_id != db_id:
            raise ValueError(f"Binding {db_id!r} points to database {profile.db_id!r}")
        provider = config.bar_feed.provider
        native_domain = native_slot_domains().get(provider)
        if provider not in profile.allowed_slot_providers or (native_domain and native_domain != profile.market_domain):
            raise ValueError(f"Slot provider {provider!r} conflicts with --market-db {db_id!r}")
        domain = getattr(config, "market_domain", None)
        if domain is not None and domain != profile.market_domain:
            raise ValueError(f"Slot market_domain {domain!r} conflicts with --market-db {db_id!r}")

        runtime = config
        if not native_domain:
            if provider != "duckdb_table":
                raise ValueError("--market-db requires DuckDB as the Slot bar source")
            for name in ("bar_feed", "universe", "aux_features", "microstructure"):
                component = getattr(config, name)
                if component.provider != "duckdb_table":
                    continue
                raw_path = component.options.get("path")
                if raw_path is not None and (
                    not isinstance(raw_path, str) or not raw_path.strip()
                    or not same_database(path, (base_dir / Path(raw_path).expanduser()).resolve())
                ):
                    raise ValueError(f"Slot {name} path conflicts with --market-db {db_id!r}")
                options = {**component.options, "path": str(path)}
                runtime = replace(runtime, **{name: replace(component, options=options)})
        slot = build_slot_from_config(runtime, connection=connection if native_domain else None, base_dir=base_dir)
        if not native_domain:
            if slot.calendar.calendar_id != profile.calendar_id or slot.calendar.timezone != profile.timezone:
                raise ValueError(f"Slot calendar or timezone conflicts with --market-db {db_id!r}")
            stack.close()
        identity = market_db_identity(profile)
        yield replace(slot, slot_config_hash=config.slot_config_hash, slot_data_fingerprint=bind_market_db_fingerprint(
            slot.slot_data_fingerprint, identity
        )), path


__all__ = ["open_research_slot", "resolve_research_slot"]
