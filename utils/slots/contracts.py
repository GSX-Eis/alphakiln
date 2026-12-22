"""Market input contracts shared by computation, evaluation and portfolio execution."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from functools import partialmethod
import inspect
from math import isfinite
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, Generic, Literal, Protocol, runtime_checkable

import pandas as pd

from utils.session_calendar import Session, View
from utils.time_axis import Frequency


def _name(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f'{field} must be a nonempty string without surrounding whitespace')


@dataclass(frozen=True)
class InstrumentSpec:
    """Static instrument metadata with optional market-local lifecycle dates."""

    instrument_id: str
    asset_class: str
    currency: str
    lot_size: int = 1
    contract_multiplier: float = 1.0
    listing_date: date | None = None
    expiry_date: date | None = None

    def __post_init__(self) -> None:
        for field in ('instrument_id', 'asset_class', 'currency'):
            _name(getattr(self, field), field)
        if isinstance(self.lot_size, bool) or not isinstance(self.lot_size, Integral) or self.lot_size < 1:
            raise ValueError('lot_size must be a positive integer')
        multiplier = self.contract_multiplier
        if (isinstance(multiplier, bool) or not isinstance(multiplier, Real)
                or not isfinite(multiplier) or multiplier <= 0):
            raise ValueError('contract_multiplier must be finite and positive')
        for field in ('listing_date', 'expiry_date'):
            value = getattr(self, field)
            if value is not None and (not isinstance(value, date) or isinstance(value, datetime)):
                raise ValueError(f'{field} must be a date or None')
        if self.listing_date is not None and self.expiry_date is not None and self.expiry_date < self.listing_date:
            raise ValueError('expiry_date must be on or after listing_date')


@dataclass(frozen=True)
class ExecutionProfile:
    """Entry is signal slot + entry offset, exit is entry slot + horizon + adjustment."""

    entry_price_field: Literal['open', 'close']
    exit_price_field: Literal['open', 'close']
    min_entry_offset_bars: int
    exit_adjustment: int
    return_unit: Literal['decimal', 'percent']
    gap_rule: Literal['endpoints_only', 'require_complete_bars']
    boundary_policy: Literal['same_session', 'cross_session']
    allow_short: bool = False
    commission_bps: float = 0.0
    sell_tax_bps: float = 0.0
    slippage_bps: float = 0.0
    benchmark_instrument: str | None = None

    def __post_init__(self) -> None:
        for field, allowed in (
            ('entry_price_field', ('open', 'close')),
            ('exit_price_field', ('open', 'close')),
            ('return_unit', ('decimal', 'percent')),
            ('gap_rule', ('endpoints_only', 'require_complete_bars')),
            ('boundary_policy', ('same_session', 'cross_session')),
        ):
            value = getattr(self, field)
            if not isinstance(value, str) or value not in allowed:
                raise ValueError(f'{field} must be one of {allowed}')
        for field, minimum in (('min_entry_offset_bars', 0), ('exit_adjustment', -1)):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f'{field} must be an integer >= {minimum}')
            object.__setattr__(self, field, int(value))
        if not isinstance(self.allow_short, bool):
            raise ValueError('allow_short must be a boolean')
        for field in ('commission_bps', 'sell_tax_bps', 'slippage_bps'):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
                raise ValueError(f'{field} must be finite and nonnegative')
            object.__setattr__(self, field, float(value) if value else 0.0)
        if self.benchmark_instrument is not None:
            _name(self.benchmark_instrument, 'benchmark_instrument')


LabelExecutionProfile = ExecutionProfile


@dataclass(frozen=True)
class PortfolioExecutionProfile(ExecutionProfile):
    """Continuous portfolio rebalancing execution contract.

    Unlike label evaluation profiles (``LabelExecutionProfile``), continuous
    portfolio backtest engines execute both entries and exits at a single bar
    price field (``open -> open`` or ``close -> close``) on rebalance bars
    (``exit_adjustment == 0``, ``min_entry_offset_bars >= 1``,
    ``boundary_policy == 'cross_session'``).
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.exit_price_field != self.entry_price_field:
            raise ValueError(
                'PortfolioExecutionProfile requires exit_price_field == entry_price_field '
                f'(got entry_price_field={self.entry_price_field!r}, '
                f'exit_price_field={self.exit_price_field!r})'
            )
        if self.exit_adjustment != 0:
            raise ValueError(
                f'PortfolioExecutionProfile requires exit_adjustment == 0 (got {self.exit_adjustment})'
            )
        if self.min_entry_offset_bars < 1:
            raise ValueError(
                'PortfolioExecutionProfile requires min_entry_offset_bars >= 1 '
                f'(got {self.min_entry_offset_bars})'
            )
        if self.boundary_policy != 'cross_session':
            raise ValueError(
                'PortfolioExecutionProfile requires boundary_policy == \'cross_session\' '
                f'(got {self.boundary_policy!r})'
            )


@runtime_checkable
class CalendarSlot(Protocol):
    @property
    def calendar_hash(self) -> str: ...

    def sessions(self, start: str | pd.Timestamp | None = None,
                 end: str | pd.Timestamp | None = None) -> pd.DatetimeIndex: ...

    def session_at(self, ts_utc: datetime, view: View = 'ETH', *,
                   frequency: str | Frequency | None = None) -> Session | None: ...

    def bar_grid(self, frequency: str | Frequency, start: str | pd.Timestamp | None = None,
                 end: str | pd.Timestamp | None = None, *, view: View = 'ETH',
                 bucket_strategy: str | None = None) -> pd.DataFrame: ...


_SHA256_HEX_CHARS = frozenset('0123456789abcdef')


def resolve_slot_calendar_hash(slot: Any) -> str:
    """Return the validated 64-char lowercase SHA-256 calendar_hash from a slot or calendar."""
    calendar = getattr(slot, 'calendar', slot)
    cal_hash = getattr(calendar, 'calendar_hash', None)
    if (
        not isinstance(cal_hash, str)
        or len(cal_hash) != 64
        or any(ch not in _SHA256_HEX_CHARS for ch in cal_hash)
    ):
        raise ValueError(
            f'Slot calendar must provide a 64-character lowercase SHA-256 calendar_hash, got {cal_hash!r}'
        )
    return cal_hash


@runtime_checkable
class BarFeedSlot(Protocol):
    def read_signal_bars(self, instruments: Sequence[str], frequency: Frequency, *,
                         start_utc: datetime, end_utc: datetime, as_of_utc: datetime) -> pd.DataFrame:
        """Use data available as of the UTC anchor, including adjustment inputs."""
        ...

    def read_execution_bars(self, instruments: Sequence[str], frequency: Frequency, *,
                            start_utc: datetime, end_utc: datetime) -> pd.DataFrame:
        """Return actual execution prices and quantities on the requested UTC interval."""
        ...


@runtime_checkable
class UniverseSlot(Protocol):
    def instrument_spec(self, instrument_id: str) -> InstrumentSpec: ...

    def resolve_universe(self, universe_id: str, *, as_of_utc: datetime) -> Sequence[str]: ...

    def resolve_active_contract(self, instrument_id: str, *, as_of_utc: datetime) -> str:
        """Resolve the executable contract or return the instrument itself if it has no roll."""
        ...


@runtime_checkable
class AuxFeatureSlot(Protocol):
    def read_aux_features(self, grid: pd.DataFrame, *, features: Sequence[str]) -> pd.DataFrame:
        """Align (instrument_id, timestamp_utc, session_id) rows with available_at_utc <= timestamp_utc."""
        ...


@runtime_checkable
class MicrostructureSlot(Protocol):
    @property
    def execution_profile(self) -> ExecutionProfile: ...

    def tradability_mask(self, grid: pd.DataFrame, *, instrument_id: str) -> pd.Series:
        """Return a boolean mask indexed like the input grid for the requested instrument."""
        ...


@runtime_checkable
class BarFeedCapabilities(BarFeedSlot, Protocol):
    @property
    def provider_kind(self) -> str: ...
    @property
    def supports_historical_revision(self) -> bool: ...
    @property
    def uses_factor_adjusted_pricing(self) -> bool: ...
    @property
    def supports_panel_fast_path(self) -> bool: ...
    @property
    def supports_prefix_pit_slice(self) -> bool: ...


@runtime_checkable
class PanelReaderProtocol(Protocol):
    connection: Any
    catalog: Any

    def catalog_instruments(self, entry: Any) -> list[str]: ...
    def catalog_metadata(self, instrument: str, frequency: str, *, entry: Any = None) -> pd.DataFrame: ...
    def read_catalog_bars(self, entry: Any, instrument: str, *, start_utc: Any = None, end_utc: Any = None, calendar: Any = None) -> pd.DataFrame: ...
    def audit_catalog_bars(self, entry: Any, instrument: str, metadata: dict[str, Any], start: str | None, end: str | None) -> tuple[pd.DataFrame, Any] | None: ...


def component_revision_flag(component: object) -> bool | None:
    """Return an explicit historical-revision capability flag if declared by a component."""
    if component is None:
        return None
    for attr in ('has_historical_revision', 'supports_historical_revision'):
        value = getattr(component, attr, None)
        if isinstance(value, bool):
            return value
    return None


class ReplayPrefetchMode(str, Enum):
    """Prefetch and PIT replay strategy resolved from Slot/BarFeed capabilities."""

    IMMUTABLE_SLICE = 'immutable_slice'
    RAW_PLUS_DYNAMIC_PIT = 'raw_plus_dynamic_pit'
    PER_CUTOFF_QUERY = 'per_cutoff_query'


def _has_own_true_declaration(obj: object, attr: str) -> bool:
    has_own_decl = (
        attr in getattr(obj, '__dict__', {})
        or attr in type(obj).__dict__
    )
    if not has_own_decl:
        return False
    return getattr(obj, attr, None) is True


def bar_feed_supports_prefix_pit_slice(feed: object) -> bool:
    """Return whether a BarFeed explicitly declares immutable single-read prefix slicing."""
    if feed is None:
        return False
    opt_in = getattr(feed, 'pit_prefix_immutable', None)
    if opt_in is False:
        return False
    if opt_in is True:
        return _has_own_true_declaration(feed, 'pit_prefix_immutable')
    return _has_own_true_declaration(feed, 'supports_prefix_pit_slice')


def bar_feed_supports_raw_plus_dynamic_pit(feed: object) -> bool:
    """Return whether a BarFeed declares single-read raw prefetch + in-memory dynamic PIT."""
    if feed is None:
        return False
    if getattr(feed, 'pit_prefix_immutable', None) is False:
        return False
    if getattr(feed, 'uses_factor_adjusted_pricing', None) is not True:
        return False
    return _has_own_true_declaration(feed, 'supports_raw_plus_dynamic_pit')


def resolve_replay_prefetch_mode(factor: object, *, has_revision: bool) -> ReplayPrefetchMode:
    """Resolve the single-read vs per-cutoff PIT replay mode from Slot capabilities."""
    slot = getattr(factor, 'slot', None)
    feed = getattr(slot, 'bar_feed', None)
    if not has_revision:
        if bar_feed_supports_prefix_pit_slice(feed):
            return ReplayPrefetchMode.IMMUTABLE_SLICE
        return ReplayPrefetchMode.PER_CUTOFF_QUERY

    if slot is None or feed is None:
        return ReplayPrefetchMode.PER_CUTOFF_QUERY
    if (component_revision_flag(getattr(slot, 'universe', None)) is True
            or component_revision_flag(getattr(slot, 'aux_features', None)) is True):
        return ReplayPrefetchMode.PER_CUTOFF_QUERY
    if (getattr(slot, 'uses_factor_adjusted_pricing', True) is True
            and bar_feed_supports_raw_plus_dynamic_pit(feed)):
        return ReplayPrefetchMode.RAW_PLUS_DYNAMIC_PIT
    return ReplayPrefetchMode.PER_CUTOFF_QUERY


_GRID_KEYS = ['instrument_id', 'timestamp_utc', 'session_id']


def _require_utc_column(frame: pd.DataFrame, column: str) -> None:
    if column not in frame:
        raise ValueError(f'Auxiliary feature data requires {column}')
    values = frame[column]
    if (not isinstance(values.dtype, pd.DatetimeTZDtype)
            or str(values.dtype.tz) not in ('UTC', 'Etc/UTC') or values.isna().any()):
        raise ValueError(f'{column} must contain non-null UTC timestamps')


def _grid_keys(frame: pd.DataFrame) -> pd.MultiIndex:
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError('Auxiliary feature data must be a DataFrame with unique column names')
    _require_utc_column(frame, 'timestamp_utc')
    if 'session_id' not in frame or frame.session_id.isna().any():
        raise ValueError('Auxiliary feature data requires non-null session_id')
    instruments = frame.get('instrument_id')
    if instruments is None or any(
            not isinstance(value, str) or not value or value != value.strip() for value in instruments):
        raise ValueError('Auxiliary feature data requires nonempty instrument_id strings without surrounding whitespace')
    return pd.MultiIndex.from_frame(frame[_GRID_KEYS])


if TYPE_CHECKING:
    from utils.market_db import MarketDbProfile


def _is_static_callable(member: object) -> bool:
    if callable(member):
        return True
    if isinstance(member, classmethod):
        return callable(member.__func__)
    if isinstance(member, partialmethod):
        return callable(member.func)
    return False


def implements_slot_protocol(component: object, protocol: type[Any]) -> bool:
    """Check runtime Protocol conformance statically without evaluating descriptors."""
    for cls in protocol.__mro__:
        if cls in (Protocol, Generic, object) or not getattr(cls, '_is_protocol', False):
            continue
        for name, expected in vars(cls).items():
            if name.startswith('_'):
                continue
            try:
                actual = inspect.getattr_static(component, name)
            except AttributeError:
                return False
            if _is_static_callable(expected) and not _is_static_callable(actual):
                return False
        for name in getattr(cls, '__annotations__', ()):
            if name.startswith('_'):
                continue
            try:
                inspect.getattr_static(component, name)
            except AttributeError:
                return False
    return True


@dataclass(frozen=True)
class MarketSlot:
    slot_id: str
    calendar: CalendarSlot
    bar_feed: BarFeedSlot
    universe: UniverseSlot
    aux_features: AuxFeatureSlot
    microstructure: MicrostructureSlot
    slot_config_hash: str | None = None
    adjustment_policy: str | None = None
    slot_data_fingerprint: str | Mapping[str, object] | None = None
    market_db_profile: MarketDbProfile | None = None

    def __post_init__(self) -> None:
        _name(self.slot_id, 'slot_id')
        for field, protocol in (
            ('calendar', CalendarSlot), ('bar_feed', BarFeedSlot), ('universe', UniverseSlot),
            ('aux_features', AuxFeatureSlot), ('microstructure', MicrostructureSlot),
        ):
            component = getattr(self, field)
            if not implements_slot_protocol(component, protocol):
                raise TypeError(f'{field} must implement {protocol.__name__}')
        if not isinstance(self.microstructure.execution_profile, ExecutionProfile):
            raise TypeError('microstructure.execution_profile must be an ExecutionProfile')

        from utils.market_db.identity import bind_market_db_fingerprint, slot_market_db_identity

        identity = slot_market_db_identity(self)
        if identity:
            object.__setattr__(self, 'slot_data_fingerprint',
                               bind_market_db_fingerprint(self.slot_data_fingerprint, identity))

    def read_aux_features(self, grid: pd.DataFrame, *, features: Sequence[str]) -> pd.DataFrame:
        """Enforce instrument, grid and PIT membership before exposing adapter output."""
        keys = _grid_keys(grid)
        if not keys.is_unique:
            raise ValueError('Auxiliary feature grid keys must be distinct')
        result = self.aux_features.read_aux_features(grid, features=features)
        result_keys = _grid_keys(result)
        _require_utc_column(result, 'available_at_utc')
        if not result_keys.isin(keys).all():
            raise ValueError('Auxiliary feature rows must belong to the requested grid')
        if (result.available_at_utc > result.timestamp_utc).any():
            raise ValueError('Auxiliary features must satisfy available_at_utc <= timestamp_utc')
        return result

    @property
    def provider_kind(self) -> str | None:
        return getattr(self.bar_feed, 'provider_kind', None)

    @property
    def supports_historical_revision(self) -> bool | None:
        if self.adjustment_policy not in (None, 'none'):
            return True
        flags = tuple(
            component_revision_flag(component)
            for component in (self.bar_feed, self.universe, self.aux_features)
        )
        if any(flag is True for flag in flags):
            return True
        if flags[0] is False and flags[1] is False and (self.aux_features is None or flags[2] is False):
            return False
        return None

    @property
    def uses_factor_adjusted_pricing(self) -> bool:
        return bool(
            self.adjustment_policy == 'dynamic_pit'
            or getattr(self.bar_feed, 'uses_factor_adjusted_pricing', False)
        )

    @property
    def supports_panel_fast_path(self) -> bool:
        return bool(getattr(self.bar_feed, 'supports_panel_fast_path', False))

    @property
    def supports_prefix_pit_slice(self) -> bool:
        return (
            self.supports_historical_revision is False
            and bar_feed_supports_prefix_pit_slice(self.bar_feed)
        )
