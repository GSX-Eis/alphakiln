"""Write-side dataset manifest contract for MarketSlots."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from .contracts import _name
from .schema import _DEFAULT_PACKAGE_ROOT, _load_yaml, _unique_keys, _workspace_root

VALID_CLOCK_KINDS: frozenset[str] = frozenset({'session_close', 'published', 'effective', 'snapshot_close', 'utc', 'local'})
VALID_DATASET_ROLES: frozenset[str] = frozenset({'input', 'feature', 'output'})
VALID_IMPORT_MODES: frozenset[str] = frozenset({'upsert', 'snapshot'})
VALID_ACCESS_CLASSES: frozenset[str] = frozenset({'input', 'feature', 'label', 'evaluation', 'document', 'attachment'})
VALID_DATASET_STATUSES: frozenset[str] = frozenset({'active', 'offline_archive'})
_MANIFEST_FILENAMES = ('datasets.yaml', 'datasets.yml', 'datasets.json')


def _str_tuple(value: object, field_name: str, *, allow_empty: bool = False, unique: bool = True, allow_ws: bool = False) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f'{field_name} must be a sequence of strings')
    items: list[str] = []
    for item in value:
        if allow_ws:
            if not isinstance(item, str) or '\x00' in item:
                raise ValueError(f'{field_name} items must be strings without NUL bytes')
        else:
            _name(item, field_name)
        items.append(item)
    if not allow_empty and not items:
        raise ValueError(f'{field_name} must not be empty')
    if unique and len(set(items)) != len(items):
        raise ValueError(f'{field_name} must not contain duplicate entries')
    return tuple(items)


def _optional_timeout(value: object, field_name: str = 'timeout_sec') -> float | int | None:
    if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0):
        raise ValueError(f'{field_name} must be a finite non-negative number or None')
    return value


def _freeze_clock_map(raw: object, field_name: str) -> MappingProxyType[str, DatasetClock]:
    if not isinstance(raw, Mapping):
        raise ValueError(f'{field_name} must be a mapping')
    frozen: dict[str, DatasetClock] = {}
    for key, val in raw.items():
        _name(key, field_name)
        clock = val if isinstance(val, DatasetClock) else (DatasetClock.from_mapping(val) if isinstance(val, Mapping) else None)
        if clock is None:
            raise ValueError(f'{field_name}[{key!r}] must be a DatasetClock')
        if clock.field_clocks or clock.prefix_rules:
            raise ValueError(f'{field_name}[{key!r}] cannot define nested field_clocks or prefix_rules')
        frozen[key] = clock
    return MappingProxyType(frozen)


def _check_keys(raw: Mapping[str, object], *, required: set[str], allowed: set[str], context: str) -> None:
    if not isinstance(raw, Mapping):
        raise ValueError(f'{context} must be a mapping')
    if missing := required - raw.keys():
        raise ValueError(f'{context} missing required fields: {", ".join(sorted(missing))}')
    if extra := raw.keys() - allowed:
        raise ValueError(f'{context} has unknown fields: {", ".join(sorted(extra))}')


@dataclass(frozen=True)
class DatasetClock:
    """Point-in-time availability clock for a dataset or table field."""

    kind: Literal['session_close', 'published', 'effective', 'snapshot_close', 'utc', 'local']
    columns: tuple[str, ...]
    instrument: tuple[str, ...] = ('stock_code',)
    field_clocks: Mapping[str, DatasetClock] = field(default_factory=lambda: MappingProxyType({}))
    prefix_rules: Mapping[str, DatasetClock] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or self.kind not in VALID_CLOCK_KINDS:
            raise ValueError(f'clock.kind must be one of {sorted(VALID_CLOCK_KINDS)}')
        object.__setattr__(self, 'columns', _str_tuple(self.columns, 'clock.columns'))
        object.__setattr__(self, 'instrument', _str_tuple(self.instrument, 'clock.instrument', allow_empty=True))
        object.__setattr__(self, 'field_clocks', _freeze_clock_map(self.field_clocks, 'clock.field_clocks'))
        object.__setattr__(self, 'prefix_rules', _freeze_clock_map(self.prefix_rules, 'clock.prefix_rules'))

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> DatasetClock:
        _check_keys(raw, required={'kind', 'columns'}, allowed={'kind', 'columns', 'instrument', 'field_clocks', 'prefix_rules'}, context='clock')
        return cls(
            kind=raw['kind'], columns=raw['columns'],  # type: ignore[arg-type]
            instrument=raw['instrument'] if 'instrument' in raw else ('stock_code',),  # type: ignore[arg-type]
            field_clocks=raw['field_clocks'] if 'field_clocks' in raw else {},  # type: ignore[arg-type]
            prefix_rules=raw['prefix_rules'] if 'prefix_rules' in raw else {},  # type: ignore[arg-type]
        )

    def resolve_field(self, field_name: str) -> DatasetClock:
        """Return field-level override clock if configured, otherwise this clock."""
        return self.field_clocks.get(field_name, self)

    def as_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {'kind': self.kind, 'columns': list(self.columns), 'instrument': list(self.instrument)}
        for attr in ('field_clocks', 'prefix_rules'):
            if val := getattr(self, attr):
                doc[attr] = {k: v.as_dict() for k, v in val.items()}
        return doc


@dataclass(frozen=True)
class _ScriptEntrySpec:
    """Shared validation and serialization for script-based dataset stages."""

    script: str
    args: tuple[str, ...] = ()
    timeout_sec: float | int | None = None

    def _validate_script_fields(self, prefix: str) -> None:
        _name(self.script, f'{prefix}.script')
        object.__setattr__(self, 'args', _str_tuple(self.args, f'{prefix}.args', allow_empty=True, unique=False, allow_ws=True))
        object.__setattr__(self, 'timeout_sec', _optional_timeout(self.timeout_sec, f'{prefix}.timeout_sec'))

    def as_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {'script': self.script, 'args': list(self.args)}
        return doc if self.timeout_sec is None else {**doc, 'timeout_sec': self.timeout_sec}


@dataclass(frozen=True)
class DatasetAcquireSpec(_ScriptEntrySpec):
    """Download or remote extraction entrypoint for a dataset."""

    def __post_init__(self) -> None:
        self._validate_script_fields('acquire')

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> DatasetAcquireSpec:
        _check_keys(raw, required={'script'}, allowed={'script', 'args', 'timeout_sec'}, context='acquire')
        return cls(**{k: raw[k] for k in raw})  # type: ignore[arg-type]


@dataclass(frozen=True)
class DatasetLoadSpec(_ScriptEntrySpec):
    """Staging loader entrypoint and publication policy for a dataset."""

    append_only: bool = False
    import_mode: Literal['upsert', 'snapshot'] = 'upsert'

    def __post_init__(self) -> None:
        self._validate_script_fields('load')
        if not isinstance(self.append_only, bool):
            raise ValueError('load.append_only must be a boolean')
        if not isinstance(self.import_mode, str) or self.import_mode not in VALID_IMPORT_MODES:
            raise ValueError(f'load.import_mode must be one of {sorted(VALID_IMPORT_MODES)}')

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> DatasetLoadSpec:
        _check_keys(raw, required={'script'}, allowed={'script', 'args', 'append_only', 'import_mode', 'timeout_sec'}, context='load')
        return cls(**{k: raw[k] for k in raw})  # type: ignore[arg-type]

    def as_dict(self) -> dict[str, Any]:
        return {**super().as_dict(), 'append_only': self.append_only, 'import_mode': self.import_mode}


@dataclass(frozen=True)
class DatasetBuildSpec(_ScriptEntrySpec):
    """Derived feature/output builder entrypoint for a dataset."""

    depends_on: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self._validate_script_fields('build')
        object.__setattr__(self, 'depends_on', _str_tuple(self.depends_on, 'build.depends_on', allow_empty=True))

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> DatasetBuildSpec:
        _check_keys(raw, required={'script'}, allowed={'script', 'args', 'depends_on', 'timeout_sec'}, context='build')
        return cls(**{k: raw[k] for k in raw})  # type: ignore[arg-type]

    def as_dict(self) -> dict[str, Any]:
        doc = super().as_dict()
        return {**doc, 'depends_on': list(self.depends_on)} if self.depends_on else doc


@dataclass(frozen=True)
class DatasetSpec:
    """Write-side dataset specification attached to a MarketSlot."""

    dataset_id: str
    slot_id: str
    table: str = ''
    tables: tuple[str, ...] = ()
    role: Literal['input', 'feature', 'output'] = 'input'
    clock: DatasetClock | None = None
    natural_key: tuple[str, ...] = ()
    source: str = ''
    source_path: str = ''
    acquire: DatasetAcquireSpec | None = None
    load: DatasetLoadSpec | None = None
    build: DatasetBuildSpec | None = None
    access_class: str = 'input'
    status: Literal['active', 'offline_archive'] = 'active'
    notes: str = ''
    aux_read: bool = False
    aux_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _name(self.dataset_id, 'dataset_id')
        _name(self.slot_id, 'slot_id')
        if not isinstance(self.table, str) or (not self.table and not self.tables):
            raise ValueError('table or tables must be non-empty')
        if self.table:
            _name(self.table, 'table')
        normalized = _str_tuple(self.tables, 'tables') if self.tables else (self.table,)
        primary = self.table or normalized[0]
        if primary not in normalized:
            raise ValueError('table must be included in tables')
        object.__setattr__(self, 'table', primary)
        object.__setattr__(self, 'tables', normalized)
        if not isinstance(self.role, str) or self.role not in VALID_DATASET_ROLES:
            raise ValueError(f'role must be one of {sorted(VALID_DATASET_ROLES)}')
        if not isinstance(self.clock, DatasetClock):
            raise ValueError('clock is required and must be a DatasetClock')
        object.__setattr__(self, 'natural_key', _str_tuple(self.natural_key, 'natural_key', allow_empty=True))
        _name(self.source, 'source')
        if not isinstance(self.source_path, str) or (self.source_path and self.source_path != self.source_path.strip()):
            raise ValueError('source_path must be a string without surrounding whitespace')
        for attr, spec_cls in (('acquire', DatasetAcquireSpec), ('load', DatasetLoadSpec), ('build', DatasetBuildSpec)):
            if (val := getattr(self, attr)) is not None and not isinstance(val, spec_cls):
                raise ValueError(f'{attr} must be a {spec_cls.__name__} or None')
        if not isinstance(self.access_class, str) or self.access_class not in VALID_ACCESS_CLASSES:
            raise ValueError(f'access_class must be one of {sorted(VALID_ACCESS_CLASSES)}')
        if not isinstance(self.status, str) or self.status not in VALID_DATASET_STATUSES:
            raise ValueError(f'status must be one of {sorted(VALID_DATASET_STATUSES)}')
        if not isinstance(self.notes, str):
            raise ValueError('notes must be a string')
        if not isinstance(self.aux_read, bool):
            raise ValueError('aux_read must be a boolean')
        object.__setattr__(self, 'aux_fields', _str_tuple(self.aux_fields, 'aux_fields', allow_empty=True))
        if self.aux_fields and not self.aux_read:
            raise ValueError('aux_fields requires aux_read=True')

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object], *, dataset_id: str | None = None, slot_id: str | None = None) -> DatasetSpec:
        allowed = {
            'dataset_id', 'slot_id', 'table', 'tables', 'role', 'clock', 'natural_key',
            'source', 'source_path', 'acquire', 'load', 'build', 'access_class', 'status',
            'notes', 'aux_read', 'aux_fields',
        }
        _check_keys(raw, required={'role', 'clock', 'source'}, allowed=allowed, context='dataset')
        resolved_id = dataset_id if dataset_id is not None else raw.get('dataset_id')
        resolved_slot = slot_id if slot_id is not None else raw.get('slot_id')
        if (dataset_id is not None and 'dataset_id' in raw and raw['dataset_id'] != dataset_id) or (slot_id is not None and 'slot_id' in raw and raw['slot_id'] != slot_id):
            raise ValueError('dataset_id or slot_id mismatch with parent manifest key')
        if not isinstance(resolved_id, str) or not isinstance(resolved_slot, str):
            raise ValueError('dataset_id and slot_id must be nonempty strings')
        if not isinstance(raw_clock := raw['clock'], Mapping):
            raise ValueError('clock must be a mapping')
        role = raw['role']
        access_class = raw['access_class'] if 'access_class' in raw else ('input' if role == 'input' else 'feature')
        nested: dict[str, Any] = {}
        for key, spec_cls in (('acquire', DatasetAcquireSpec), ('load', DatasetLoadSpec), ('build', DatasetBuildSpec)):
            if key in raw:
                if not isinstance(raw[key], Mapping):
                    raise ValueError(f'{key} must be a mapping')
                nested[key] = spec_cls.from_mapping(raw[key])  # type: ignore[arg-type]
        tables = _str_tuple(raw['tables'], 'tables') if 'tables' in raw else ()
        return cls(
            dataset_id=resolved_id, slot_id=resolved_slot,
            table=raw['table'] if 'table' in raw else '', tables=tables,  # type: ignore[arg-type]
            role=role, clock=DatasetClock.from_mapping(raw_clock),  # type: ignore[arg-type]
            natural_key=raw['natural_key'] if 'natural_key' in raw else (),  # type: ignore[arg-type]
            source=raw['source'], source_path=raw['source_path'] if 'source_path' in raw else '',  # type: ignore[arg-type]
            access_class=access_class, status=raw['status'] if 'status' in raw else 'active',  # type: ignore[arg-type]
            notes=raw['notes'] if 'notes' in raw else '',
            aux_read=raw['aux_read'] if 'aux_read' in raw else False,  # type: ignore[arg-type]
            aux_fields=raw['aux_fields'] if 'aux_fields' in raw else (),  # type: ignore[arg-type]
            **nested,  # type: ignore[arg-type]
        )

    def as_dict(self) -> dict[str, Any]:
        assert self.clock is not None
        doc: dict[str, Any] = {
            'dataset_id': self.dataset_id, 'slot_id': self.slot_id, 'table': self.table, 'tables': list(self.tables),
            'role': self.role, 'clock': self.clock.as_dict(), 'natural_key': list(self.natural_key),
            'source': self.source, 'access_class': self.access_class, 'status': self.status,
        }
        for key in ('source_path', 'notes'):
            if val := getattr(self, key):
                doc[key] = val
        if self.aux_read:
            doc['aux_read'] = True
        if self.aux_fields:
            doc['aux_fields'] = list(self.aux_fields)
        for key in ('acquire', 'load', 'build'):
            if (spec := getattr(self, key)) is not None:
                doc[key] = spec.as_dict()
        return doc


@dataclass(frozen=True)
class DatasetManifest:
    """Versioned write-side dataset manifest bound to a MarketSlot."""

    schema_version: int
    slot_id: str
    datasets: tuple[DatasetSpec, ...]
    prefix_rules: Mapping[str, DatasetClock] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError('DatasetManifest requires schema_version 1')
        _name(self.slot_id, 'slot_id')
        if isinstance(self.datasets, (str, bytes)) or not isinstance(self.datasets, Sequence) or not (frozen := tuple(self.datasets)):
            raise ValueError('datasets must be a non-empty sequence of DatasetSpec')
        seen: set[str] = set()
        primary_clocks: dict[str, DatasetClock] = {}
        primary_aux: dict[str, tuple[bool, tuple[str, ...]]] = {}
        secondary_clocks: dict[str, DatasetClock] = {}
        conflicting_secondary: set[str] = set()
        for spec in frozen:
            if not isinstance(spec, DatasetSpec):
                raise ValueError('datasets items must be DatasetSpec instances')
            if spec.slot_id != self.slot_id:
                raise ValueError(f'Dataset {spec.dataset_id!r} slot_id {spec.slot_id!r} does not match {self.slot_id!r}')
            if spec.dataset_id in seen:
                raise ValueError(f'Duplicate dataset_id: {spec.dataset_id!r}')
            seen.add(spec.dataset_id)
            assert spec.clock is not None
            if (prev := primary_clocks.get(spec.table)) is not None and prev != spec.clock:
                raise ValueError(f'Conflicting clocks for table {spec.table!r}')
            primary_clocks[spec.table] = spec.clock
            aux_contract = (spec.aux_read, spec.aux_fields)
            if (prev_aux := primary_aux.get(spec.table)) is not None and prev_aux != aux_contract:
                raise ValueError(f'Conflicting aux read contract for table {spec.table!r}')
            primary_aux[spec.table] = aux_contract
            for tbl in spec.tables:
                if tbl != spec.table:
                    if (prev_sec := secondary_clocks.get(tbl)) is not None and prev_sec != spec.clock:
                        conflicting_secondary.add(tbl)
                    secondary_clocks.setdefault(tbl, spec.clock)
        if unresolved := conflicting_secondary - primary_clocks.keys():
            raise ValueError(f'Conflicting clocks for table {min(unresolved)!r}')
        object.__setattr__(self, 'datasets', frozen)
        object.__setattr__(self, 'prefix_rules', _freeze_clock_map(self.prefix_rules, 'prefix_rules'))

    @classmethod
    def from_mapping(cls, document: Mapping[str, object]) -> DatasetManifest:
        _check_keys(document, required={'schema_version', 'slot_id', 'datasets'}, allowed={'schema_version', 'slot_id', 'datasets', 'prefix_rules'}, context='DatasetManifest')
        _name(slot_id := document['slot_id'], 'slot_id')  # type: ignore[arg-type]
        raw_datasets, parsed = document['datasets'], []
        if isinstance(raw_datasets, Mapping):
            for key, entry in raw_datasets.items():
                if not isinstance(entry, Mapping):
                    raise ValueError(f'dataset {key!r} must be a mapping')
                parsed.append(DatasetSpec.from_mapping(entry, dataset_id=str(key), slot_id=slot_id))  # type: ignore[arg-type]
        elif isinstance(raw_datasets, Sequence) and not isinstance(raw_datasets, (str, bytes)):
            for entry in raw_datasets:
                if not isinstance(entry, Mapping):
                    raise ValueError('datasets entries must be mappings')
                parsed.append(DatasetSpec.from_mapping(entry, slot_id=slot_id))  # type: ignore[arg-type]
        else:
            raise ValueError('datasets must be a mapping or sequence')
        return cls(
            schema_version=document['schema_version'], slot_id=slot_id, datasets=tuple(parsed),  # type: ignore[arg-type]
            prefix_rules=document['prefix_rules'] if 'prefix_rules' in document else {},  # type: ignore[arg-type]
        )

    def get(self, dataset_id: str) -> DatasetSpec:
        for spec in self.datasets:
            if spec.dataset_id == dataset_id:
                return spec
        raise KeyError(f'Unknown dataset_id: {dataset_id!r}')

    def by_table(self, table: str) -> tuple[DatasetSpec, ...]:
        return tuple(spec for spec in self.datasets if table in spec.tables)

    def resolve_clock(self, table: str, field_name: str | None = None) -> DatasetClock:
        """Resolve availability clock by exact primary table, write-set match, or prefix rule."""
        if matches := [spec for spec in self.datasets if spec.table == table] or list(self.by_table(table)):
            clock = matches[0].clock
            assert clock is not None
            return clock.resolve_field(field_name) if field_name is not None else clock
        for prefix in sorted(self.prefix_rules, key=len, reverse=True):
            if table.startswith(prefix):
                return self.prefix_rules[prefix].resolve_field(field_name) if field_name is not None else self.prefix_rules[prefix]
        raise ValueError(f'Unsupported table {table!r} in dataset manifest {self.slot_id!r}')

    def as_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {'schema_version': self.schema_version, 'slot_id': self.slot_id, 'datasets': {s.dataset_id: s.as_dict() for s in sorted(self.datasets, key=lambda s: s.dataset_id)}}
        return {**doc, 'prefix_rules': {k: v.as_dict() for k, v in sorted(self.prefix_rules.items())}} if self.prefix_rules else doc

    @property
    def manifest_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.as_dict(), sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def dataset_manifest_hash(manifest: DatasetManifest | Mapping[str, object]) -> str:
    """Compute the canonical SHA-256 digest of a dataset manifest."""
    return (manifest if isinstance(manifest, DatasetManifest) else DatasetManifest.from_mapping(manifest)).manifest_hash


def load_dataset_manifest(path: str | Path) -> DatasetManifest:
    """Load and strictly validate a YAML or JSON dataset manifest."""
    resolved = Path(path)
    if (suffix := resolved.suffix.lower()) not in ('.json', '.yaml', '.yml'):
        raise ValueError('Dataset manifest must be a .json, .yaml or .yml file')
    document = json.loads(resolved.read_text(encoding='utf-8'), object_pairs_hook=_unique_keys) if suffix == '.json' else _load_yaml(resolved)
    return DatasetManifest.from_mapping(document)


def _manifest_market_and_slot_id(slot_id: str) -> tuple[str, str]:
    """Map concrete slot instances to their owning market config directory and manifest slot_id."""
    if slot_id == 'jq_ashare_local':
        return 'cn_equity', 'jq_ashare_local'
    if slot_id == 'cn_equity_bars' or slot_id.startswith('cn_equity_bars_'):
        return 'cn_equity_bars_v1', 'cn_equity_bars'
    return slot_id, slot_id


def resolve_slot_dataset_manifest(slot_id: str, *, repo_root: Path | None = None, package_root: Path | None = None) -> DatasetManifest:
    """Resolve and load the dataset manifest for ``slot_id`` without importing ``slots/``."""
    _name(slot_id, 'slot_id')
    if '/' in slot_id or '\\' in slot_id or '..' in Path(slot_id).parts:
        raise ValueError(f'Invalid slot_id for manifest resolution: {slot_id!r}')
    resolved_pkg = Path(package_root or _DEFAULT_PACKAGE_ROOT).resolve()
    primary_root = _workspace_root(repo_root=repo_root, package_root=resolved_pkg)
    market_id, expected_manifest_slot_id = _manifest_market_and_slot_id(slot_id)
    for root in ((primary_root,) if primary_root == resolved_pkg else (primary_root, resolved_pkg)):
        for base in (root / 'config' / 'markets' / market_id / 'slots', root / 'slots' / expected_manifest_slot_id):
            for fname in _MANIFEST_FILENAMES:
                if (candidate := base / fname).is_file():
                    manifest = load_dataset_manifest(candidate)
                    if manifest.slot_id not in (slot_id, expected_manifest_slot_id):
                        raise ValueError(f'Manifest slot_id {manifest.slot_id!r} does not match requested {slot_id!r}')
                    return manifest
    raise FileNotFoundError(f'No dataset manifest found for slot {slot_id!r}')


__all__ = [
    'DatasetAcquireSpec', 'DatasetBuildSpec', 'DatasetClock', 'DatasetLoadSpec', 'DatasetManifest', 'DatasetSpec',
    'VALID_ACCESS_CLASSES', 'VALID_CLOCK_KINDS', 'VALID_DATASET_ROLES', 'VALID_DATASET_STATUSES', 'VALID_IMPORT_MODES',
    'dataset_manifest_hash', 'load_dataset_manifest', 'resolve_slot_dataset_manifest',
]
