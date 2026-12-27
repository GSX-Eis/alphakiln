"""Trading grid frequencies; invalid inputs remain data until rejected."""
from dataclasses import dataclass
import re
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from utils.slots import MarketSlot

_INTRADAY = re.compile(r'([1-9][0-9]{0,8})(min|m|h)')
_MAX_MINUTES = pd.Timedelta.max // pd.Timedelta(minutes=1)
_LEGACY_MINUTES = (1, 5, 15, 30, 60)


@dataclass(frozen=True)
class Frequency:
    raw: Any
    kind: str | None = None
    minutes: int | None = None
    spelling: str | None = None

    @classmethod
    def parse(cls, value: Any) -> 'Frequency':
        if isinstance(value, str):
            if value in ('daily', '1d'):
                return cls(value, 'session', None, 'legacy' if value == 'daily' else 'canonical')
            if value == '1w':
                return cls(value, 'week', None, 'canonical')
            match = _INTRADAY.fullmatch(value)
            if match:
                count, suffix = match.groups()
                minutes = int(count) * (60 if suffix == 'h' else 1)
                if minutes <= _MAX_MINUTES:
                    return cls(value, 'intraday', minutes, 'canonical' if suffix == 'min' else 'legacy')
        return cls(value)

    @property
    def is_valid(self) -> bool:
        return self.kind is not None

    @property
    def canonical(self) -> str | None:
        if self.kind == 'intraday':
            return f'{self.minutes}min'
        return {'session': '1d', 'week': '1w'}.get(self.kind)

    @property
    def joinquant(self) -> str | None:
        return f'{self.minutes}m' if self.kind == 'intraday' else self.canonical

    @property
    def table_name(self) -> str:
        if not self.is_valid:
            raise ValueError(f'Invalid frequency: {self.raw!r}')
        return f'market_bars_{self.canonical}'

    @property
    def duration(self) -> pd.Timedelta:
        """Nominal width only; actual availability comes from BarSchedule."""
        if not self.is_valid:
            raise ValueError(f'Invalid frequency: {self.raw!r}')
        if self.kind == 'intraday':
            return pd.Timedelta(minutes=self.minutes)
        return pd.Timedelta(days=7 if self.kind == 'week' else 1)

    def aggregation_ratio(self, source: 'Frequency | str') -> int:
        """Check nominal widths; scheduled sessions determine actual bucket membership."""
        base = source if isinstance(source, Frequency) else self.parse(source)
        ratio, remainder = divmod(self.duration, base.duration)
        if ratio < 1 or remainder:
            raise ValueError(f'{self.raw!r} must be an integer multiple of {base.raw!r}')
        return ratio

    @classmethod
    def contract_duration(cls, value: Any) -> pd.Timedelta:
        """Preserve the stage-2 structural Bar contract, including nanoseconds.

        These arbitrary positive widths do not imply a supported trading grid.
        """
        parsed = cls.parse(value)
        if parsed.is_valid:
            return parsed.duration
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'Invalid frequency: {value!r}')
        duration = pd.Timedelta(value)
        if pd.isna(duration) or duration <= pd.Timedelta(0):
            raise ValueError(f'Invalid frequency: {value!r}')
        return duration


@dataclass(frozen=True)
class FactorFrequencyRoute:
    frequency: Frequency
    explicit_interface: bool
    bar_grid: bool

    @classmethod
    def resolve(cls, raw: Any, analysis_mode: str | None, *, slot: 'MarketSlot | None' = None,
                bar_grid: bool = False) -> 'FactorFrequencyRoute':
        frequency = Frequency.parse(raw)
        if slot is not None or bar_grid:
            if not frequency.is_valid:
                raise ValueError(f'Invalid frequency: {raw!r}')
            return cls(frequency, True, True)
        # Legacy callers rely on the original parser's invalid result for other granularities.
        if frequency.kind == 'week' or (frequency.kind == 'intraday' and
                (frequency.minutes not in _LEGACY_MINUTES or (raw.endswith('h') and raw != '1h'))):
            frequency = Frequency(raw)
        explicit = frequency.spelling == 'canonical' or (raw == '5m' and analysis_mode is not None)
        # Session panels retain the stage-5 daily/PIT calculation contract.
        return cls(frequency, explicit, explicit and frequency.kind == 'intraday')


class SlotFrequencyMismatchError(ValueError):
    """Fail-closed error when Slot, factor declaration, or factor instance frequencies conflict."""


def _canonical_frequency(raw: Any, label: str) -> str | None:
    if raw is None:
        return None
    parsed = raw if isinstance(raw, Frequency) else Frequency.parse(raw)
    if not parsed.is_valid or parsed.canonical is None:
        raise SlotFrequencyMismatchError(f'Invalid {label}: {raw!r}')
    return parsed.canonical


def _slot_feed_frequency(slot: Any, slot_declared_frequency: Any = None) -> str | None:
    feed = getattr(slot, 'bar_feed', None) if slot is not None else None
    return _canonical_frequency(getattr(feed, 'frequency', None), 'slot.bar_feed.frequency') or _canonical_frequency(
        slot_declared_frequency, 'slot bar_feed.options.frequency',
    )


def resolve_slot_factor_frequencies(
    slot: Any,
    factor_class: type | None = None,
    *,
    requested_frequency: Any = None,
    configured_frequency: Any = None,
    configured_output_frequency: Any = None,
    slot_declared_frequency: Any = None,
    analysis_mode: str | None = None,
) -> tuple[str, str]:
    """Validate and resolve canonical ``(input_frequency, output_frequency)`` for a Slot + Factor."""
    slot_freq = _slot_feed_frequency(slot, slot_declared_frequency)
    factor_name = getattr(factor_class, '__name__', 'factor') if factor_class is not None else 'factor'
    factor_freq = _canonical_frequency(
        getattr(factor_class, 'DATA_FREQUENCY', None) if factor_class is not None else None,
        f'{factor_name}.DATA_FREQUENCY',
    )
    req_freq = _canonical_frequency(requested_frequency, 'requested frequency')
    cfg_freq = _canonical_frequency(configured_frequency, 'configured data_frequency')

    sources = [
        (name, val)
        for name, val in (
            ('slot.bar_feed.frequency', slot_freq),
            ('factor DATA_FREQUENCY', factor_freq),
            ('requested frequency', req_freq),
        )
        if val is not None
    ]
    distinct = {val for _, val in sources}
    if len(distinct) > 1:
        detail = ', '.join(f'{name}={val!r}' for name, val in sources)
        raise SlotFrequencyMismatchError(f'Slot/factor frequency mismatch: {detail}')

    input_freq = next(iter(distinct), None) or cfg_freq or '1d'
    factor_out = _canonical_frequency(
        getattr(factor_class, 'OUTPUT_FREQUENCY', None) if factor_class is not None else None,
        f'{factor_name}.OUTPUT_FREQUENCY',
    )
    cfg_out = _canonical_frequency(configured_output_frequency, 'configured output_frequency')
    if factor_out is not None and cfg_out is not None and factor_out != cfg_out:
        raise SlotFrequencyMismatchError(
            f'Output frequency mismatch: factor OUTPUT_FREQUENCY={factor_out!r}, '
            f'configured output_frequency={cfg_out!r}'
        )
    feed = getattr(slot, 'bar_feed', None) if slot is not None else None
    is_native_cs = (
        analysis_mode == 'cross_sectional'
        and slot is not None
        and getattr(feed, 'provider_kind', None) != 'jq_ashare_local'
    )
    default_out = (
        '1d' if (is_native_cs and Frequency.parse(input_freq).kind == 'intraday') else input_freq
    )
    if is_native_cs and factor_out is None and cfg_out is not None and cfg_out != default_out:
        raise SlotFrequencyMismatchError(
            f'Output frequency mismatch: {factor_name} does not declare OUTPUT_FREQUENCY, '
            f'so configured output_frequency={cfg_out!r} cannot override default {default_out!r} '
            f'for native cross-sectional Slot; declare OUTPUT_FREQUENCY={cfg_out!r} on {factor_name}'
        )
    return input_freq, factor_out or cfg_out or default_out


def validate_slot_factor_instance_frequencies(
    slot: Any,
    factor: Any,
    *,
    expected_input_frequency: Any = None,
    expected_output_frequency: Any = None,
    slot_declared_frequency: Any = None,
) -> tuple[str, str]:
    """Verify instantiated factor frequencies still match the bound Slot and resolved contract."""
    actual_in = _canonical_frequency(getattr(factor, 'data_frequency', None), 'factor.data_frequency')
    actual_out = _canonical_frequency(getattr(factor, 'output_frequency', None), 'factor.output_frequency')
    if actual_in is None or actual_out is None:
        raise SlotFrequencyMismatchError(
            f'Factor instance missing canonical frequency: data_frequency={actual_in!r}, output_frequency={actual_out!r}'
        )
    slot_freq = _slot_feed_frequency(slot, slot_declared_frequency)
    exp_in = _canonical_frequency(expected_input_frequency, 'expected input frequency')
    exp_out = _canonical_frequency(expected_output_frequency, 'expected output frequency')
    if slot_freq is not None and actual_in != slot_freq:
        raise SlotFrequencyMismatchError(
            f'Slot/factor instance frequency mismatch: slot.bar_feed.frequency={slot_freq!r}, '
            f'factor.data_frequency={actual_in!r}'
        )
    if exp_in is not None and actual_in != exp_in:
        raise SlotFrequencyMismatchError(
            f'Factor instance frequency mismatch: expected={exp_in!r}, factor.data_frequency={actual_in!r}'
        )
    if exp_out is not None and actual_out != exp_out:
        raise SlotFrequencyMismatchError(
            f'Factor instance output_frequency mismatch: expected={exp_out!r}, factor.output_frequency={actual_out!r}'
        )
    return actual_in, actual_out
