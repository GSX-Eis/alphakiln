"""MarketSlot component contracts, registry and declaration loader."""
from .contracts import (
    AuxFeatureSlot,
    BarFeedCapabilities,
    BarFeedSlot,
    CalendarSlot,
    ExecutionProfile,
    InstrumentSpec,
    LabelExecutionProfile,
    MarketSlot,
    MicrostructureSlot,
    PanelReaderProtocol,
    PortfolioExecutionProfile,
    ReplayPrefetchMode,
    UniverseSlot,
    resolve_replay_prefetch_mode,
    resolve_slot_calendar_hash,
)
from .registry import (
    SlotProviderRuntime,
    SlotRegistry,
    register_panel_reader_factory,
    register_slot_runtime,
    resolve_panel_reader,
    resolve_panel_reader_class,
    resolve_slot_runtime,
)
from .schema import (
    ProviderConfig,
    SlotConfig,
    load_slot_config,
    resolve_slot_declaration_path,
    slot_config_hash,
)

__all__ = [
    'AuxFeatureSlot', 'BarFeedCapabilities', 'BarFeedSlot', 'CalendarSlot', 'ExecutionProfile',
    'InstrumentSpec', 'LabelExecutionProfile', 'MarketSlot', 'MicrostructureSlot',
    'PanelReaderProtocol', 'PortfolioExecutionProfile', 'ReplayPrefetchMode', 'UniverseSlot',
    'resolve_replay_prefetch_mode', 'resolve_slot_calendar_hash', 'SlotProviderRuntime',
    'SlotRegistry', 'ProviderConfig', 'SlotConfig', 'load_slot_config',
    'register_panel_reader_factory', 'register_slot_runtime', 'resolve_panel_reader',
    'resolve_panel_reader_class', 'resolve_slot_declaration_path', 'resolve_slot_runtime',
    'slot_config_hash',
]
