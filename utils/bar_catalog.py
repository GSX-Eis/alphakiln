"""Deprecated compatibility shim for ``utils.bars.catalog``; import from ``utils.bars.catalog`` or ``utils.bars``."""
from .bars.catalog import (
    BarCatalog,
    CatalogEntry,
    create_bar_table,
    identifier,
    register_entry,
    table_exists,
)

__all__ = [
    "BarCatalog",
    "CatalogEntry",
    "create_bar_table",
    "identifier",
    "register_entry",
    "table_exists",
]
