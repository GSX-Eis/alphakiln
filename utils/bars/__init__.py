"""Bar storage, quality, reading, construction and continuous futures views."""
from importlib import import_module

_SUBMODULE_EXPORTS = {
    '.catalog': (
        'BarCatalog', 'CatalogEntry', 'create_bar_table', 'identifier',
        'register_entry', 'table_exists',
    ),
    '.quality': (
        'BarDataQualityWarning', 'scan_quality', 'warn_quality', 'write_quality',
    ),
    '.source': (
        'BarSource', 'MarketBarReader', 'MissingBarDataError', 'read_market_bars',
    ),
    '.builder': (
        'audit_bars', 'build_bars', 'code_version', 'instrument_calendar', 'slot_mapping',
    ),
    '.futures_roll': (
        'build_roll_schedule', 'product_metadata', 'session_close',
    ),
    '.continuous': (
        'ADJUSTMENTS', 'ContinuousBarSource',
    ),
    '.external_adapter': (
        'CONVERSION_MARKER', 'ExternalBarSourceSpec', 'adapt_external_bars',
    ),
}
_EXPORT_TO_SUBMODULE = {
    name: submodule
    for submodule, names in _SUBMODULE_EXPORTS.items()
    for name in names
}
_SUBMODULES = {submodule.lstrip('.') for submodule in _SUBMODULE_EXPORTS} | {'metadata'}

__all__ = sorted(_EXPORT_TO_SUBMODULE)


def __getattr__(name: str):
    if name in _EXPORT_TO_SUBMODULE:
        module = import_module(_EXPORT_TO_SUBMODULE[name], __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    if name in _SUBMODULES:
        return import_module(f'.{name}', __name__)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | _SUBMODULES)
