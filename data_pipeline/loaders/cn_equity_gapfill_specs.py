"""Option-A multi-schema table specs and core-table write protection for CN equity gapfill."""
from __future__ import annotations

from dataclasses import dataclass
import re

from slots.cn_equity_bars.native_schema import CORE_TABLES
from utils.bars.catalog import identifier

ALLOWED_SCHEMAS: frozenset[str] = frozenset({"main", "flow", "corp", "alt"})
PROTECTED_CORE_TABLES: frozenset[str] = frozenset(name.lower() for name in CORE_TABLES)
_DTYPE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_(), ]*$")


def normalize_table_ref(target: str) -> tuple[str, str]:
    """Parse ``[schema.]table`` into lowercase ``(schema, table)`` and validate identifiers."""
    if not isinstance(target, str) or not target.strip():
        raise ValueError(f"Invalid table reference: {target!r}")
    parts = [p.strip() for p in target.strip().split(".")]
    if len(parts) not in (1, 2):
        raise ValueError(f"Table reference must be 'table' or 'schema.table': {target!r}")
    schema_l, table_l = ("main", parts[0].lower()) if len(parts) == 1 else (parts[0].lower(), parts[1].lower())
    identifier(schema_l)
    identifier(table_l)
    return schema_l, table_l


def assert_writable_target(schema: str, table: str) -> tuple[str, str]:
    """Enforce Option-A schema allowlist and fail-closed lock on the 15 finalized core tables."""
    schema_l, table_l = normalize_table_ref(f"{schema}.{table}")
    if schema_l not in ALLOWED_SCHEMAS:
        raise ValueError(f"Target schema {schema!r} is not allowed; expected {sorted(ALLOWED_SCHEMAS)}")
    if schema_l == "main" and table_l in PROTECTED_CORE_TABLES:
        raise ValueError(f"Refusing write to protected core table 'main.{table_l}'")
    return schema_l, table_l


def assert_not_protected_target(target: str) -> tuple[str, str]:
    """Parse ``[schema.]table`` and reject non-whitelisted schemas or protected core tables."""
    return assert_writable_target(*normalize_table_ref(target))


@dataclass(frozen=True)
class DatasetTableSpec:
    """Declarative DDL, PK, Zone-Map sort, and PIT contract for one gapfill table."""

    dataset: str
    schema: str
    table: str
    columns: tuple[tuple[str, str], ...]
    primary_key: tuple[str, ...]
    sort_keys: tuple[str, ...]
    required_columns: tuple[str, ...] = ()
    pit_clock_column: str | None = None
    not_null_columns: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.dataset, str) or not self.dataset.strip():
            raise ValueError(f"dataset must be a non-empty string: {self.dataset!r}")
        schema_l, table_l = assert_writable_target(self.schema, self.table)
        object.__setattr__(self, "dataset", self.dataset.strip())
        object.__setattr__(self, "schema", schema_l)
        object.__setattr__(self, "table", table_l)
        if not self.columns or not self.primary_key or not self.sort_keys:
            raise ValueError(f"Spec {self.dataset!r} requires non-empty columns, primary_key, and sort_keys")
        seen: set[str] = set()
        for col, dtype in self.columns:
            identifier(col)
            if col in seen or not isinstance(dtype, str) or not _DTYPE_RE.fullmatch(dtype.strip()):
                raise ValueError(f"Invalid or duplicate column ({col!r}, {dtype!r}) in {self.dataset!r}")
            seen.add(col)
        for label, group in (("primary_key", self.primary_key), ("sort_keys", self.sort_keys), ("not_null_columns", self.not_null_columns)):
            if bad := [c for c in group if c not in seen]:
                raise ValueError(f"Spec {self.dataset!r} {label} unknown columns: {bad}")
        if self.pit_clock_column is not None and self.pit_clock_column not in seen:
            raise ValueError(f"Spec {self.dataset!r} pit_clock_column {self.pit_clock_column!r} not in columns")
        req = tuple(self.required_columns) if self.required_columns else tuple(c for c, _ in self.columns)
        if bad_req := [c for c in req if c not in seen]:
            raise ValueError(f"Spec {self.dataset!r} required_columns unknown: {bad_req}")
        if missing := sorted((set(self.effective_not_null_columns) | set(self.sort_keys)) - set(req)):
            raise ValueError(f"Spec {self.dataset!r} required_columns missing mandatory columns: {missing}")
        object.__setattr__(self, "required_columns", req)

    @property
    def qualified_name(self) -> str:
        return f"{self.schema}.{self.table}"

    @property
    def sql_table(self) -> str:
        return f"{identifier(self.schema)}.{identifier(self.table)}"

    @property
    def effective_not_null_columns(self) -> tuple[str, ...]:
        pit = (self.pit_clock_column,) if self.pit_clock_column else ()
        return tuple(dict.fromkeys((*self.primary_key, *pit, *self.not_null_columns)))

    def create_table_sql(self, *, table_override: str | None = None) -> str:
        not_null = set(self.effective_not_null_columns)
        cols = [f"{identifier(c)} {t.strip()}{' NOT NULL' if c in not_null else ''}" for c, t in self.columns]
        pk = ", ".join(identifier(c) for c in self.primary_key)
        target = f"{identifier(self.schema)}.{identifier(table_override)}" if table_override else self.sql_table
        return f"CREATE TABLE IF NOT EXISTS {target} ({', '.join(cols)}, PRIMARY KEY ({pk}))"


TIER1_TABLE_SPECS: tuple[DatasetTableSpec, ...] = (
    DatasetTableSpec("ref_security_master", "main", "ref_security_master",
        (("instrument_id", "VARCHAR"), ("display_name", "VARCHAR"), ("short_name", "VARCHAR"), ("list_date", "DATE"), ("delist_date", "DATE"), ("exchange", "VARCHAR"), ("board", "VARCHAR"), ("security_type", "VARCHAR"), ("source", "VARCHAR"), ("data_version", "VARCHAR")),
        ("instrument_id",), ("instrument_id",), not_null_columns=("list_date", "exchange", "board", "security_type", "source", "data_version")),
    DatasetTableSpec("ref_trading_calendar", "main", "ref_trading_calendar",
        (("calendar_id", "VARCHAR"), ("trade_date", "DATE"), ("is_open", "BOOLEAN"), ("prev_trade_date", "DATE"), ("next_trade_date", "DATE"), ("source", "VARCHAR")),
        ("calendar_id", "trade_date"), ("calendar_id", "trade_date"), not_null_columns=("is_open", "source")),
    DatasetTableSpec("equity_st_status_1d", "main", "equity_st_status_1d",
        (("instrument_id", "VARCHAR"), ("trade_date", "DATE"), ("is_st", "BOOLEAN"), ("source", "VARCHAR"), ("data_version", "VARCHAR")),
        ("instrument_id", "trade_date"), ("trade_date", "instrument_id"), not_null_columns=("is_st", "source", "data_version")),
    DatasetTableSpec("equity_industry_membership_1d", "main", "equity_industry_membership_1d",
        (("instrument_id", "VARCHAR"), ("trade_date", "DATE"), ("sw_l1_code", "VARCHAR"), ("sw_l1_name", "VARCHAR"), ("sw_l2_code", "VARCHAR"), ("sw_l2_name", "VARCHAR"), ("zjw_code", "VARCHAR"), ("zjw_name", "VARCHAR"), ("sw_version", "VARCHAR"), ("source", "VARCHAR"), ("data_version", "VARCHAR")),
        ("instrument_id", "trade_date"), ("trade_date", "instrument_id"), not_null_columns=("sw_version", "source", "data_version")),
)
_REGISTRY: dict[str, DatasetTableSpec] = {spec.dataset: spec for spec in TIER1_TABLE_SPECS}
_BUILTIN_SPECS_CACHE: tuple[DatasetTableSpec, ...] | None = None


def _load_builtin_specs() -> tuple[DatasetTableSpec, ...]:
    global _BUILTIN_SPECS_CACHE
    if _BUILTIN_SPECS_CACHE is None:
        from data_pipeline.extractors.jq_gapfill_factors import FACTOR_DATA_TABLE_SPEC
        from data_pipeline.extractors.jq_gapfill_tier2 import TIER2_TABLE_SPECS
        from data_pipeline.extractors.jq_gapfill_tier3_corp import TIER3_CORP_TABLE_SPECS
        from data_pipeline.extractors.jq_gapfill_tier3_holders import TIER3_HOLDERS_TABLE_SPECS
        from data_pipeline.extractors.jq_gapfill_tier4 import TIER4_TABLE_SPECS
        from data_pipeline.extractors.jq_gapfill_tier4_macro import TIER4_MACRO_TABLE_SPEC

        extras = (
            *TIER2_TABLE_SPECS,
            *TIER3_CORP_TABLE_SPECS,
            *TIER3_HOLDERS_TABLE_SPECS,
            *TIER4_TABLE_SPECS,
            *(spec for spec in (TIER4_MACRO_TABLE_SPEC, FACTOR_DATA_TABLE_SPEC) if spec is not None),
        )
        _BUILTIN_SPECS_CACHE = (*TIER1_TABLE_SPECS, *extras)
    return _BUILTIN_SPECS_CACHE


def ensure_all_table_specs_registered() -> dict[str, DatasetTableSpec]:
    """Idempotently load and register all built-in Tier 1-5 gapfill table specs."""
    existing_qualified = {spec.qualified_name for spec in _REGISTRY.values()}
    for spec in _load_builtin_specs():
        if spec.dataset not in _REGISTRY and spec.qualified_name not in existing_qualified:
            register_table_spec(spec)
            existing_qualified.add(spec.qualified_name)
    return dict(_REGISTRY)


def register_table_spec(spec: DatasetTableSpec, *, overwrite: bool = False) -> DatasetTableSpec:
    """Register a validated ``DatasetTableSpec`` for Stage 2+ gapfill tables."""
    assert_writable_target(spec.schema, spec.table)
    if (existing := _REGISTRY.get(spec.dataset)) is not None:
        if existing == spec:
            return existing
        if not overwrite:
            raise ValueError(f"Conflicting registration for dataset {spec.dataset!r}")
    for name, other in _REGISTRY.items():
        if name != spec.dataset and other.qualified_name == spec.qualified_name and not overwrite:
            raise ValueError(f"Target table {spec.qualified_name!r} is already registered to {name!r}")
    _REGISTRY[spec.dataset] = spec
    return spec


def _lookup_registered_spec(key: str, qualified: str) -> DatasetTableSpec | None:
    if key in _REGISTRY:
        assert_writable_target(_REGISTRY[key].schema, _REGISTRY[key].table)
        return _REGISTRY[key]
    for spec in _REGISTRY.values():
        if spec.qualified_name == qualified:
            return spec
    return None


def get_table_spec(dataset_or_table: str) -> DatasetTableSpec:
    """Resolve a registered spec by dataset key or ``schema.table``; fail closed on core tables."""
    if not isinstance(dataset_or_table, str) or not dataset_or_table.strip():
        raise ValueError(f"Invalid dataset or table name: {dataset_or_table!r}")
    key = dataset_or_table.strip()
    if key in _REGISTRY:
        assert_writable_target(_REGISTRY[key].schema, _REGISTRY[key].table)
        return _REGISTRY[key]
    qualified = ".".join(assert_not_protected_target(key))
    if (spec := _lookup_registered_spec(key, qualified)) is not None:
        return spec
    ensure_all_table_specs_registered()
    if (spec := _lookup_registered_spec(key, qualified)) is not None:
        return spec
    raise KeyError(f"Unregistered gapfill dataset/table: {dataset_or_table!r}")


def list_table_specs() -> dict[str, DatasetTableSpec]:
    """Return a shallow snapshot of all registered gapfill table specs."""
    return ensure_all_table_specs_registered()
