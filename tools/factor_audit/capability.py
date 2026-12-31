"""Versioned capability manifest loader and canonical SHA-256 identity."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any

import yaml

DEFAULT_CAPABILITY_PATH = Path(__file__).with_name("native_capability.yaml")
CAPABILITY_SCHEMA_VERSION = "cn_equity_bars_capability.v1"
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_QUAL_TABLE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*$")
_FREQ_ALIASES: Mapping[str, str] = MappingProxyType({
    "1d": "1d", "daily": "1d", "day": "1d", "5m": "5min", "5min": "5min",
    "15m": "15min", "15min": "15min", "30m": "30min", "30min": "30min",
    "60m": "60min", "60min": "60min", "1h": "60min", "1w": "1w", "weekly": "1w", "week": "1w",
})


def normalize_frequency(value: str) -> str:
    return _FREQ_ALIASES.get(key := value.strip().lower(), key)


_QUOTE_CHARS = "\"'"


def qualify_table_name(table: str) -> str:
    cleaned = table.strip().strip(_QUOTE_CHARS)
    if "." not in cleaned:
        return f"main.{cleaned}"
    schema, rel = cleaned.split(".", 1)
    s_clean, r_clean = schema.strip().strip(_QUOTE_CHARS), rel.strip().strip(_QUOTE_CHARS)
    return f"{s_clean}.{r_clean}"


def _str_list(raw: Any, field: str) -> list[str]:
    if not isinstance(raw, list) or not all(isinstance(v, str) and v.strip() for v in raw):
        raise ValueError(f"capability.{field} must be a list of non-empty strings")
    return sorted({v.strip() for v in raw})


@dataclass(frozen=True)
class CapabilityManifest:
    schema_version: str
    provider: str
    reserved_namespaces: frozenset[str]
    supported_data_frequencies: frozenset[str]
    supported_output_frequencies: frozenset[str]
    bar_columns: frozenset[str]
    pool_fields: frozenset[str]
    aux_datasets: frozenset[str]
    tables: Mapping[str, frozenset[str]]
    capability_hash: str
    managed_connections: frozenset[str] = frozenset()

    def has_table(self, table: str) -> bool:
        return qualify_table_name(table) in self.tables

    def has_field(self, table: str, field: str) -> bool:
        return field in self.tables.get(qualify_table_name(table), frozenset())


def load_capability(path: str | Path | None = None) -> CapabilityManifest:
    target = Path(path) if path is not None else DEFAULT_CAPABILITY_PATH
    try:
        raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ValueError(f"Failed to load capability YAML {target}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("Capability manifest root must be a YAML mapping")
    schema_version, provider = str(raw.get("schema_version") or "").strip(), str(raw.get("provider") or "").strip()
    if schema_version != CAPABILITY_SCHEMA_VERSION or not _IDENT_RE.fullmatch(provider):
        raise ValueError(f"Invalid capability header: schema_version={schema_version!r}, provider={provider!r}")
    raw_tables = raw.get("tables")
    if not isinstance(raw_tables, dict) or not raw_tables:
        raise ValueError("capability.tables must be a non-empty mapping")
    canonical_tables: dict[str, list[str]] = {}
    for tbl_name, cols_raw in sorted(raw_tables.items()):
        if not isinstance(tbl_name, str) or not _QUAL_TABLE_RE.fullmatch(tbl_name.strip()):
            raise ValueError(f"Table name must be schema-qualified (<schema>.<table>): {tbl_name!r}")
        canonical_tables[tbl_name.strip()] = _str_list(cols_raw, f"tables.{tbl_name.strip()}")
    payload = {
        "schema_version": schema_version, "provider": provider, "tables": canonical_tables,
        "reserved_namespaces": _str_list(raw.get("reserved_namespaces", []), "reserved_namespaces"),
        "supported_data_frequencies": sorted({normalize_frequency(f) for f in _str_list(raw.get("supported_data_frequencies"), "supported_data_frequencies")}),
        "supported_output_frequencies": sorted({normalize_frequency(f) for f in _str_list(raw.get("supported_output_frequencies"), "supported_output_frequencies")}),
        "bar_columns": _str_list(raw.get("bar_columns"), "bar_columns"), "pool_fields": _str_list(raw.get("pool_fields"), "pool_fields"),
        "aux_datasets": _str_list(raw.get("aux_datasets", []), "aux_datasets"),
        "managed_connections": _str_list(raw.get("managed_connections", []), "managed_connections"),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
    return CapabilityManifest(
        schema_version=schema_version, provider=provider, reserved_namespaces=frozenset(payload["reserved_namespaces"]),
        supported_data_frequencies=frozenset(payload["supported_data_frequencies"]), supported_output_frequencies=frozenset(payload["supported_output_frequencies"]),
        bar_columns=frozenset(payload["bar_columns"]), pool_fields=frozenset(payload["pool_fields"]), aux_datasets=frozenset(payload["aux_datasets"]),
        tables=MappingProxyType({k: frozenset(v) for k, v in canonical_tables.items()}), capability_hash=digest,
        managed_connections=frozenset(payload["managed_connections"]),
    )
