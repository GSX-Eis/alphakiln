"""MarketSlot component contracts, registry and declaration loader."""
from .contracts import (
    AuxFeatureSlot, BarFeedCapabilities, BarFeedSlot, CalendarSlot, ExecutionProfile,
    InstrumentKind, InstrumentSpec, LabelExecutionProfile, MarketSlot, MicrostructureSlot,
    PanelReaderProtocol, PnlModel, PortfolioExecutionProfile, QtyRoundingMode,
    REJECT_BELOW_MIN_NOTIONAL, REJECT_BELOW_MIN_QTY, REJECT_INVALID_INPUT, REJECT_STEP_ROUNDED_TO_ZERO,
    ReplayPrefetchMode, StepQuantizeResult, UNSUPPORTED_INSTRUMENT_KINDS, UNSUPPORTED_PNL_MODELS,
    UniverseSlot, qty_step_precision, quantize_order_qty, quantize_qty_to_step,
    resolve_replay_prefetch_mode, resolve_slot_calendar_hash, to_decimal,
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
    'InstrumentKind', 'InstrumentSpec', 'LabelExecutionProfile', 'MarketSlot', 'MicrostructureSlot',
    'PanelReaderProtocol', 'PnlModel', 'PortfolioExecutionProfile', 'QtyRoundingMode',
    'REJECT_BELOW_MIN_NOTIONAL', 'REJECT_BELOW_MIN_QTY', 'REJECT_INVALID_INPUT',
    'REJECT_STEP_ROUNDED_TO_ZERO', 'ReplayPrefetchMode', 'StepQuantizeResult',
    'UNSUPPORTED_INSTRUMENT_KINDS', 'UNSUPPORTED_PNL_MODELS', 'UniverseSlot',
    'qty_step_precision', 'quantize_order_qty', 'quantize_qty_to_step',
    'resolve_replay_prefetch_mode', 'resolve_slot_calendar_hash', 'to_decimal', 'SlotProviderRuntime',
    'SlotRegistry', 'ProviderConfig', 'SlotConfig', 'load_slot_config',
    'register_panel_reader_factory', 'register_slot_runtime', 'resolve_panel_reader',
    'resolve_panel_reader_class', 'resolve_slot_declaration_path', 'resolve_slot_runtime',
    'slot_config_hash',
]
