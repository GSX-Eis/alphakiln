"""Market input contracts shared by computation, evaluation and portfolio execution."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation, ROUND_FLOOR, ROUND_HALF_EVEN
from enum import Enum
from functools import partialmethod
import inspect
from math import isfinite
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, Generic, Literal, Protocol, runtime_checkable

import pandas as pd

from utils.session_calendar import Session, View
from utils.time_axis import Frequency

InstrumentKind = Literal['spot', 'dated_futures', 'linear_perp', 'inverse_perp', 'option']
PnlModel = Literal['linear', 'inverse']
QtyRoundingMode = Literal['floor', 'nearest']
DecimalLike = Decimal | int | float | str

_INSTRUMENT_KINDS = ('spot', 'dated_futures', 'linear_perp', 'inverse_perp', 'option')
_PNL_MODELS = ('linear', 'inverse')
UNSUPPORTED_PNL_MODELS = frozenset({'inverse'})
UNSUPPORTED_INSTRUMENT_KINDS = frozenset({'inverse_perp', 'option'})
REJECT_BELOW_MIN_QTY, REJECT_BELOW_MIN_NOTIONAL = 'below_min_qty', 'below_min_notional'
REJECT_STEP_ROUNDED_TO_ZERO, REJECT_INVALID_INPUT = 'step_rounded_to_zero', 'invalid_input'
_UNSET: Any = object()


def _name(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f'{field} must be a nonempty string without surrounding whitespace')


def to_decimal(value: DecimalLike, *, field: str = 'value') -> Decimal:
    """Convert a finite numeric or decimal-string input to exact ``Decimal``."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f'{field} must be a finite decimal value, got {value!r}')
    if isinstance(value, Integral):
        return Decimal(int(value))
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, Real):
        if not isfinite(float(value)):
            raise ValueError(f'{field} must be finite, got {value!r}')
        return Decimal(str(float(value)))
    elif isinstance(value, str) and value.strip():
        try:
            dec = Decimal(value.strip())
        except InvalidOperation as exc:
            raise ValueError(f'{field} must be a valid decimal value, got {value!r}') from exc
    else:
        raise ValueError(f'{field} must be a finite decimal value, got {value!r}')
    if not dec.is_finite():
        raise ValueError(f'{field} must be finite, got {value!r}')
    return dec


def qty_step_precision(qty_step: DecimalLike) -> int:
    """Return canonical fractional decimal digits required to represent ``qty_step``."""
    step = to_decimal(qty_step, field='qty_step').normalize()
    if step <= 0:
        raise ValueError(f'qty_step must be finite and positive, got {qty_step!r}')
    exp = step.as_tuple().exponent
    return max(0, -int(exp)) if isinstance(exp, int) else 0


def quantize_qty_to_step(raw_qty: DecimalLike, qty_step: DecimalLike, *, rounding: QtyRoundingMode = 'floor') -> Decimal:
    """Quantize signed ``raw_qty`` onto ``qty_step`` grid using exact ``Decimal`` arithmetic."""
    qty, step = to_decimal(raw_qty, field='raw_qty'), to_decimal(qty_step, field='qty_step')
    if step <= 0:
        raise ValueError(f'qty_step must be finite and positive, got {qty_step!r}')
    if rounding not in ('floor', 'nearest'):
        raise ValueError(f'Unsupported qty rounding mode: {rounding!r}')
    if qty == 0:
        return Decimal('0')
    n_steps = int((abs(qty) / step).to_integral_value(rounding=ROUND_FLOOR if rounding == 'floor' else ROUND_HALF_EVEN))
    return Decimal('0') if n_steps == 0 else (Decimal(1) if qty > 0 else Decimal(-1)) * (Decimal(n_steps) * step)


@dataclass(frozen=True)
class StepQuantizeResult:
    """Outcome of fixed-point step quantization and min_qty / min_notional validation."""

    qty: Decimal; steps: int; rejected: bool = False; reject_reason: str | None = None; notional: Decimal = Decimal('0')

    @property
    def qty_float(self) -> float:
        return float(self.qty)


def quantize_order_qty(
    target_qty: DecimalLike, *, current_qty: DecimalLike = 0, qty_step: DecimalLike = 1,
    min_qty: DecimalLike | None = None, min_notional: DecimalLike = 0, exec_price: DecimalLike | None = None,
    contract_multiplier: DecimalLike = 1, rounding: QtyRoundingMode = 'floor',
) -> StepQuantizeResult:
    """Quantize target qty and enforce ``min_qty``/``min_notional`` on execution price basis.

    Full close to 0 is never blocked; sub-threshold partial remnants snap to 0 (no stranded dust).
    ``min_notional > 0`` is an explicit nominal-currency (price-scale-sensitive) threshold.
    """
    step, cur, raw_tgt = to_decimal(qty_step, field='qty_step'), to_decimal(current_qty, field='current_qty'), to_decimal(target_qty, field='target_qty')
    eff_min_qty = step if min_qty is None else to_decimal(min_qty, field='min_qty')
    eff_min_notional, mult = to_decimal(min_notional, field='min_notional'), to_decimal(contract_multiplier, field='contract_multiplier')
    px = None if exec_price is None else to_decimal(exec_price, field='exec_price')
    if step <= 0 or eff_min_qty <= 0 or mult <= 0 or eff_min_notional < 0 or (px is not None and px <= 0):
        raise ValueError('qty_step, min_qty, contract_multiplier, exec_price must be positive; min_notional >= 0')
    if eff_min_notional > 0 and px is None:
        raise ValueError('exec_price is required when min_notional > 0')
    _steps = lambda q: int((q / step).to_integral_value(rounding=ROUND_HALF_EVEN))
    _notional = lambda q: Decimal('0') if px is None else abs(q) * px * mult

    def _gate(order_q: Decimal, fallback_q: Decimal) -> StepQuantizeResult | None:
        n = _notional(order_q)
        if abs(order_q) < eff_min_qty:
            return StepQuantizeResult(fallback_q, _steps(fallback_q), True, REJECT_BELOW_MIN_QTY, n)
        if eff_min_notional > 0 and n < eff_min_notional:
            return StepQuantizeResult(fallback_q, _steps(fallback_q), True, REJECT_BELOW_MIN_NOTIONAL, n)
        return None

    if raw_tgt == 0:
        return StepQuantizeResult(Decimal('0'), 0)
    q_tgt = quantize_qty_to_step(raw_tgt, step, rounding=rounding)
    if q_tgt == 0:
        return StepQuantizeResult(Decimal('0'), 0, cur == 0, REJECT_STEP_ROUNDED_TO_ZERO if cur == 0 else None)
    delta = q_tgt - cur
    if delta == 0:
        return StepQuantizeResult(q_tgt, _steps(q_tgt), False, None, _notional(q_tgt))
    if cur != 0 and q_tgt * cur > 0:
        if abs(q_tgt) < abs(cur) and (abs(q_tgt) < eff_min_qty or (eff_min_notional > 0 and _notional(q_tgt) < eff_min_notional)):
            return StepQuantizeResult(Decimal('0'), 0)
        if (rej := _gate(delta, cur)) is not None:
            return rej
    elif (rej := _gate(q_tgt, Decimal('0'))) is not None:
        return rej
    return StepQuantizeResult(q_tgt, _steps(q_tgt), False, None, _notional(q_tgt))


def _pos_float(value: Any, field: str, *, allow_zero: bool = False) -> float:
    kind = 'nonnegative' if allow_zero else 'positive'
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(float(value)) or (float(value) < 0.0 if allow_zero else float(value) <= 0.0):
        raise ValueError(f'{field} must be finite and {kind}')
    return 0.0 if float(value) == 0.0 else float(value)


@dataclass(frozen=True, init=False)
class InstrumentSpec:
    """Static instrument metadata with market-local lifecycle dates and sizing contract."""

    instrument_id: str; asset_class: str; currency: str; qty_step: float = 1.0; contract_multiplier: float = 1.0
    listing_date: date | None = None; expiry_date: date | None = None; min_qty: float | None = None
    min_notional: float = 0.0; instrument_kind: InstrumentKind = 'spot'; venue: str | None = None
    settlement_currency: str | None = None; pnl_model: PnlModel = 'linear'
    delisting_date: date | None = None; product_root: str | None = None

    def __init__(
        self, instrument_id: str, asset_class: str, currency: str, qty_step: float = _UNSET,
        contract_multiplier: float = 1.0, listing_date: date | None = None, expiry_date: date | None = None, *,
        min_qty: float | None = None, min_notional: float = 0.0, instrument_kind: InstrumentKind = 'spot',
        venue: str | None = None, settlement_currency: str | None = None, pnl_model: PnlModel = 'linear',
        delisting_date: date | None = None, product_root: str | None = None, lot_size: int | None = None,
    ) -> None:
        for f, v in (('instrument_id', instrument_id), ('asset_class', asset_class), ('currency', currency)):
            _name(v, f)
        if lot_size is not None and (isinstance(lot_size, bool) or not isinstance(lot_size, Integral) or int(lot_size) < 1):
            raise ValueError('lot_size must be a positive integer')
        if qty_step is not _UNSET:
            step_val = _pos_float(qty_step, 'qty_step')
            if lot_size is not None and to_decimal(step_val) != Decimal(int(lot_size)):
                raise ValueError(f'qty_step ({step_val}) conflicts with lot_size ({int(lot_size)})')
        else:
            step_val = float(int(lot_size)) if lot_size is not None else 1.0
        eff_min_qty = step_val if min_qty is None else _pos_float(min_qty, 'min_qty')
        eff_min_notional, eff_mult = _pos_float(min_notional, 'min_notional', allow_zero=True), _pos_float(contract_multiplier, 'contract_multiplier')
        if not isinstance(instrument_kind, str) or instrument_kind not in _INSTRUMENT_KINDS:
            raise ValueError(f'instrument_kind must be one of {_INSTRUMENT_KINDS}')
        if not isinstance(pnl_model, str) or pnl_model not in _PNL_MODELS:
            raise ValueError(f'pnl_model must be one of {_PNL_MODELS}')
        eff_settle = currency if settlement_currency is None else settlement_currency
        for f, v in (('venue', venue), ('product_root', product_root), ('settlement_currency', eff_settle)):
            if v is not None:
                _name(v, f)
        for f, v in (('listing_date', listing_date), ('expiry_date', expiry_date), ('delisting_date', delisting_date)):
            if v is not None and (not isinstance(v, date) or isinstance(v, datetime)):
                raise ValueError(f'{f} must be a date or None')
        if listing_date is not None and expiry_date is not None and expiry_date < listing_date:
            raise ValueError('expiry_date must be on or after listing_date')
        if listing_date is not None and delisting_date is not None and delisting_date < listing_date:
            raise ValueError('delisting_date must be on or after listing_date')
        for k, v in dict(
            instrument_id=instrument_id, asset_class=asset_class, currency=currency, qty_step=step_val,
            contract_multiplier=eff_mult, listing_date=listing_date, expiry_date=expiry_date, min_qty=eff_min_qty,
            min_notional=eff_min_notional, instrument_kind=instrument_kind, venue=venue,
            settlement_currency=eff_settle, pnl_model=pnl_model, delisting_date=delisting_date, product_root=product_root,
        ).items():
            object.__setattr__(self, k, v)

    @property
    def lot_size(self) -> int:
        if self.qty_step >= 1.0 and float(self.qty_step).is_integer():
            return int(self.qty_step)
        raise ValueError(f'lot_size is undefined for fractional qty_step={self.qty_step!r} on {self.instrument_id!r}; use qty_step')

    @property
    def size_precision(self) -> int:
        return qty_step_precision(self.qty_step)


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
