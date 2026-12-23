"""Contract validation for Stage 1, using synthetic adapters and clocks."""
from dataclasses import asdict, replace
from datetime import date, datetime
from functools import cached_property
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from backtest_and_analysis.evaluation.labels import ExecutionConvention
from utils.config import load_yaml_raw
from utils.session_calendar import SessionCalendar
from utils.slots import (
    ExecutionProfile, InstrumentSpec, MarketSlot, SlotConfig, SlotRegistry, load_slot_config,
    slot_config_hash,
)
from utils.time_axis import FactorFrequencyRoute


@pytest.fixture
def daily_profile():
    return ExecutionProfile('close', 'close', 0, 0, 'decimal', 'endpoints_only', 'cross_session')


@pytest.fixture
def config(daily_profile):
    return dict(schema_version=1, slot_id='sample', calendar=dict(provider='pmc', options={'id': 'XSHG'}),
                bar_feed=dict(provider='inputs'), universe=dict(provider='stocks'),
                aux_features=dict(provider='features'), microstructure=dict(provider='exchange'),
                execution_profile=asdict(daily_profile))


@pytest.fixture
def slot(daily_profile):
    return MarketSlot(
        slot_id='sample',
        calendar=SessionCalendar('XSHG', '2026-01-05', '2026-01-05'),
        bar_feed=SimpleNamespace(read_signal_bars=lambda *a, **kw: pd.DataFrame(),
                                 read_execution_bars=lambda *a, **kw: pd.DataFrame()),
        universe=SimpleNamespace(instrument_spec=lambda i: InstrumentSpec(i, 'equity', 'CNY', 100),
                                 resolve_universe=lambda i, **kw: ['A'],
                                 resolve_active_contract=lambda i, **kw: i),
        aux_features=SimpleNamespace(read_aux_features=lambda grid, **kw: grid.assign(
            available_at_utc=grid.timestamp_utc, value=1.0)),
        microstructure=SimpleNamespace(execution_profile=daily_profile, tradability_mask=lambda *a, **kw: None),
    )


@pytest.mark.parametrize('convention,profile,boundary', [
    (ExecutionConvention.CLOSE_TO_CLOSE,
     ExecutionProfile('close', 'close', 0, 0, 'decimal', 'endpoints_only', 'cross_session'),
     'cross_session'),
    (ExecutionConvention.OPEN_TO_CLOSE,
     ExecutionProfile('open', 'close', 1, -1, 'percent', 'require_complete_bars', 'same_session'),
     'same_session'),
])
def test_execution_profile_preserves_both_label_conventions(convention, profile, boundary):
    rules = convention.value
    assert (profile.entry_price_field, profile.exit_price_field, profile.min_entry_offset_bars,
            profile.exit_adjustment, profile.return_unit, profile.gap_rule, profile.boundary_policy) == (
                rules.entry_price_field, rules.exit_price_field, rules.min_entry_offset,
                rules.exit_adjustment, rules.unit, rules.gap_rule, boundary)
    assert profile.exit_adjustment + 1 == rules.exit_offset(1)
    assert (profile.allow_short, profile.commission_bps, profile.sell_tax_bps,
            profile.slippage_bps, profile.benchmark_instrument) == (False, 0, 0, 0, None)


@pytest.mark.parametrize('field,value', [
    ('entry_price_field', 'vwap'), ('exit_price_field', 'high'), ('return_unit', 'bps'),
    ('gap_rule', None), ('boundary_policy', 'auto'), ('min_entry_offset_bars', True),
    ('exit_adjustment', -2), ('allow_short', 1), ('commission_bps', -1),
    ('sell_tax_bps', float('nan')), ('slippage_bps', float('inf')), ('benchmark_instrument', []),
])
def test_execution_profile_rejects_invalid_fields(daily_profile, field, value):
    with pytest.raises(ValueError, match=field):
        replace(daily_profile, **{field: value})


@pytest.mark.parametrize('field', ['calendar', 'bar_feed', 'universe', 'aux_features', 'microstructure'])
def test_market_slot_requires_all_five_protocols(slot, field):
    with pytest.raises(TypeError, match=field):
        replace(slot, **{field: object()})


def test_market_slot_registry_and_grid_routing(slot):
    registry = SlotRegistry()
    registry.register(slot)
    assert registry.get('sample') is slot
    assert FactorFrequencyRoute.resolve('1d', 'time_series', slot=slot).bar_grid
    assert slot.universe.instrument_spec('A').lot_size == 100
    with pytest.raises(ValueError, match='already registered'):
        registry.register(slot)
    with pytest.raises(KeyError, match='Unknown MarketSlot'):
        registry.get('missing')
    with pytest.raises(TypeError, match='BarFeedSlot'):
        replace(slot, bar_feed=SimpleNamespace(read_signal_bars=1, read_execution_bars=lambda: None))


def test_market_slot_enforces_pit_and_grid_membership(slot):
    grid = slot.calendar.bar_grid('1d').assign(instrument_id='A')
    expected = grid.assign(available_at_utc=grid.timestamp_utc, value=1.0)
    pd.testing.assert_frame_equal(slot.read_aux_features(grid, features=['value']), expected, check_exact=True)
    for malformed, message in [
        (expected.assign(available_at_utc=grid.timestamp_utc + pd.Timedelta(1, 'ns')), '<='),
        (expected.assign(available_at_utc=grid.timestamp_utc.dt.tz_localize(None)), 'non-null UTC'),
        (expected.assign(session_id='wrong-session'), 'requested grid'),
        (expected.assign(timestamp_utc=grid.timestamp_utc - pd.Timedelta(1, 'min')), 'requested grid'),
        (expected.assign(instrument_id='B'), 'requested grid'),
        (expected.drop(columns='instrument_id'), 'instrument_id'),
        (expected.drop(columns='available_at_utc'), 'requires available_at_utc'),
    ]:
        adapter = SimpleNamespace(read_aux_features=lambda *a, **kw: malformed)
        with pytest.raises(ValueError, match=message):
            replace(slot, aux_features=adapter).read_aux_features(grid, features=['value'])


@pytest.mark.parametrize('categorical_side', ['request', 'result'])
def test_aux_features_accept_single_instrument_categorical(slot, categorical_side):
    calendar = SessionCalendar('XSHG', '2026-03-02', '2026-03-03')
    grid = calendar.bar_grid('1d').assign(instrument_id='A')
    expected = grid.assign(available_at_utc=grid.timestamp_utc, value=1.0)
    if categorical_side == 'request':
        grid = grid.astype({'instrument_id': 'category'})
    else:
        expected = expected.astype({'instrument_id': 'category'})
    adapter = SimpleNamespace(read_aux_features=lambda *a, **kw: expected)
    slot = replace(slot, calendar=calendar, aux_features=adapter)
    pd.testing.assert_frame_equal(slot.read_aux_features(grid, features=['value']), expected, check_exact=True)


def test_slot_config_hash_normalizes_order_defaults_and_file_format(config, tmp_path):
    config['calendar']['options']['templates'] = [{'end_date': '2026-01-06', 'start_date': '2026-01-05'}]
    parsed = SlotConfig.from_mapping(config)
    expected = slot_config_hash(parsed)
    assert len(expected) == 64
    path = tmp_path / 'slot.json'
    path.write_text(json.dumps(dict(reversed(list(config.items()))), sort_keys=True))
    assert load_slot_config(path) == parsed
    assert load_slot_config(path).slot_config_hash == expected
    config['execution_profile'].pop('allow_short')
    config['execution_profile']['commission_bps'] = 0
    config['universe']['options'] = {}
    yaml_path = tmp_path / 'slot.yaml'
    yaml_path.write_text(json.dumps(config, indent=4))
    assert load_slot_config(yaml_path).slot_config_hash == expected
    config['calendar']['options']['templates'][0]['end_date'] = '2026-01-07'
    assert slot_config_hash(config) != expected
    assert parsed.slot_config_hash == expected


def test_slot_config_reads_safe_yaml_and_rejects_duplicate_keys(config, tmp_path):
    yaml = pytest.importorskip('yaml')
    path = tmp_path / 'slot.yaml'
    path.write_text(yaml.safe_dump(config))
    assert load_slot_config(path).slot_config_hash == slot_config_hash(config)
    path.write_text(path.read_text() + 'slot_id: replacement\n')
    with pytest.raises(ValueError, match='Duplicate'):
        load_slot_config(path)
    path.write_text('!!python/object/apply:builtins.str [10]')
    with pytest.raises(ValueError, match='Invalid slot YAML'):
        load_slot_config(path)


@pytest.mark.parametrize('field,value', [
    ('schema_version', True), ('slot_id', ''), ('calendar', {'options': {}}),
    ('bar_feed', {'provider': 'fixture', 'options': {'bad': float('nan')}}),
    ('universe', {'provider': 'fixture', 'unknown': True}), ('aux_features', None),
    ('microstructure', {'provider': 'fixture', 'options': []}), ('execution_profile', {}),
])
def test_slot_config_rejects_invalid_contract(config, field, value):
    config[field] = value
    with pytest.raises(ValueError, match=field):
        SlotConfig.from_mapping(config)


def test_aux_features_accept_same_timestamp_for_distinct_instruments(slot):
    clock_grid = slot.calendar.bar_grid('1d')
    grid = pd.concat([clock_grid.assign(instrument_id='A'), clock_grid.assign(instrument_id='B')],
                     ignore_index=True)
    expected = grid.assign(available_at_utc=grid.timestamp_utc, value=1.0)
    pd.testing.assert_frame_equal(slot.read_aux_features(grid, features=['value']), expected, check_exact=True)
    with pytest.raises(ValueError, match='distinct'):
        slot.read_aux_features(grid.assign(instrument_id='A'), features=['value'])
    late = expected.copy()
    late.loc[1, 'available_at_utc'] += pd.Timedelta(1, 'ns')
    adapter = SimpleNamespace(read_aux_features=lambda *a, **kw: late)
    with pytest.raises(ValueError, match='<='):
        replace(slot, aux_features=adapter).read_aux_features(grid, features=['value'])


@pytest.mark.parametrize('instrument', [
    None, pd.NA, '', ' A ', 1,
    pytest.param(pd.Categorical([None], categories=['A']), id='categorical-null'),
    pytest.param(pd.Categorical(['']), id='categorical-empty'),
    pytest.param(pd.Categorical([' A ']), id='categorical-whitespace'),
    pytest.param(pd.Categorical([1]), id='categorical-number'),
])
def test_aux_features_require_instrument_ids_in_request(slot, instrument):
    grid = slot.calendar.bar_grid('1d')
    if instrument is not None:
        grid = grid.assign(instrument_id=instrument)
    with pytest.raises(ValueError, match='instrument_id'):
        slot.read_aux_features(grid, features=['value'])


def test_instrument_spec_supports_dated_and_perpetual_instruments():
    listing = date(2025, 9, 22)
    expiry = date(2026, 3, 20)
    contract = InstrumentSpec('ES.H26', 'future', 'USD', contract_multiplier=50,
                              listing_date=listing, expiry_date=expiry)
    equity = InstrumentSpec('A', 'equity', 'CNY', listing_date=listing)
    assert (contract.listing_date, contract.expiry_date) == (listing, expiry)
    assert equity.listing_date == listing and equity.expiry_date is None


@pytest.mark.parametrize('listing,expiry,field', [
    ('2026-03-19', date(2026, 3, 20), 'listing_date'),
    (date(2026, 3, 19), datetime(2026, 3, 20), 'expiry_date'),
    (date(2026, 3, 21), date(2026, 3, 20), 'expiry_date'),
])
def test_instrument_spec_rejects_invalid_lifecycle_dates(listing, expiry, field):
    with pytest.raises(ValueError, match=field):
        InstrumentSpec('ES.H26', 'future', 'USD', listing_date=listing, expiry_date=expiry)


@pytest.mark.parametrize('descriptor', ['property', 'cached_property'])
def test_market_slot_and_writer_protocol_checks_do_not_evaluate_calendar_hash(slot, descriptor):
    from utils.market_factor.writer import _validate_calendars_for_batch
    from utils.slots.contracts import CalendarSlot, implements_slot_protocol

    evaluations = 0

    class _PropertyCalendar:
        @property
        def calendar_hash(self) -> str:
            nonlocal evaluations
            evaluations += 1
            raise AssertionError('calendar_hash must not be evaluated during protocol checks')

        @staticmethod
        def sessions(start=None, end=None):
            return pd.DatetimeIndex([])

        @classmethod
        def session_at(cls, ts_utc, view='ETH', *, frequency=None):
            return None

        def bar_grid(self, frequency, start=None, end=None, *, view='ETH', bucket_strategy=None):
            return pd.DataFrame()

    class _CachedPropertyCalendar(_PropertyCalendar):
        @cached_property
        def calendar_hash(self) -> str:
            nonlocal evaluations
            evaluations += 1
            raise AssertionError('calendar_hash must not be evaluated during protocol checks')

    calendar = _PropertyCalendar() if descriptor == 'property' else _CachedPropertyCalendar()
    assert implements_slot_protocol(calendar, CalendarSlot)
    bound = replace(slot, calendar=calendar)
    assert bound.calendar is calendar

    empty = pd.DataFrame(columns=['instrument_id', 'timestamp_utc', 'session_id', 'calendar_hash'])
    _validate_calendars_for_batch(empty, 'ETH', calendar)
    _validate_calendars_for_batch(empty, 'ETH', {'A': calendar})
    assert evaluations == 0


def test_market_slot_protocol_check_rejects_missing_or_non_callable_members_without_eval(slot):
    evaluations = 0

    class _MissingCalendarHash:
        def sessions(self, start=None, end=None):
            return pd.DatetimeIndex([])

        def session_at(self, ts_utc, view='ETH', *, frequency=None):
            return None

        def bar_grid(self, frequency, start=None, end=None, *, view='ETH', bucket_strategy=None):
            return pd.DataFrame()

    class _PropertyMethodCalendar:
        calendar_hash = 'static'

        @property
        def sessions(self):
            nonlocal evaluations
            evaluations += 1
            raise AssertionError('non-callable method property must not be evaluated')

        def session_at(self, ts_utc, view='ETH', *, frequency=None):
            return None

        def bar_grid(self, frequency, start=None, end=None, *, view='ETH', bucket_strategy=None):
            return pd.DataFrame()

    for bad_calendar in (
        _MissingCalendarHash(),
        _PropertyMethodCalendar(),
        SimpleNamespace(calendar_hash='static', sessions=1, session_at=lambda *a, **kw: None,
                        bar_grid=lambda *a, **kw: pd.DataFrame()),
    ):
        with pytest.raises(TypeError, match='CalendarSlot'):
            replace(slot, calendar=bad_calendar)
    assert evaluations == 0


def test_utils_has_zero_static_imports_from_slots_c1():
    import ast
    from pathlib import Path

    utils_root = Path(__file__).resolve().parents[1] / 'utils'
    offenders = []
    for path in sorted(utils_root.rglob('*.py')):
        if 'market_db' in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'), filename=str(path))):
            mods = ([a.name for a in node.names] if isinstance(node, ast.Import)
                    else [node.module or ''] if isinstance(node, ast.ImportFrom) else [])
            offenders.extend(
                f'{path.relative_to(utils_root)}:{node.lineno}:{m}'
                for m in mods if m == 'slots' or m.startswith('slots.')
            )
    assert offenders == []


def test_market_slot_capability_properties_and_injectable_audit_reader(slot):
    from utils.bars.builder import audit_bars

    assert (slot.provider_kind, slot.supports_historical_revision,
            slot.uses_factor_adjusted_pricing, slot.supports_panel_fast_path) == (None, None, False, False)
    static_slot = replace(
        slot,
        bar_feed=SimpleNamespace(
            read_signal_bars=slot.bar_feed.read_signal_bars,
            read_execution_bars=slot.bar_feed.read_execution_bars,
            provider_kind='synthetic', supports_historical_revision=False,
            uses_factor_adjusted_pricing=True, supports_panel_fast_path=False,
        ),
        universe=SimpleNamespace(
            instrument_spec=slot.universe.instrument_spec, resolve_universe=slot.universe.resolve_universe,
            resolve_active_contract=slot.universe.resolve_active_contract, supports_historical_revision=False,
        ),
        aux_features=SimpleNamespace(read_aux_features=slot.aux_features.read_aux_features,
                                     supports_historical_revision=False),
    )
    assert (static_slot.provider_kind, static_slot.supports_historical_revision,
            static_slot.uses_factor_adjusted_pricing, static_slot.supports_panel_fast_path) == (
        'synthetic', False, True, False,
    )
    assert audit_bars(None, reader=SimpleNamespace(catalog=SimpleNamespace(entries=[]))) == {'audited_sessions': 0}


def test_custom_panel_capability_does_not_require_ashare_connection(slot):
    from utils.factor_base import FactorBase
    from utils.factor_core.slot_binding import uses_ashare_panel

    custom_panel_slot = replace(
        slot,
        bar_feed=SimpleNamespace(
            read_signal_bars=slot.bar_feed.read_signal_bars, read_execution_bars=slot.bar_feed.read_execution_bars,
            provider_kind='custom', supports_historical_revision=False,
            uses_factor_adjusted_pricing=False, supports_panel_fast_path=True,
        ),
        universe=SimpleNamespace(instrument_spec=slot.universe.instrument_spec, resolve_universe=slot.universe.resolve_universe,
                                 resolve_active_contract=slot.universe.resolve_active_contract, supports_historical_revision=False),
        aux_features=SimpleNamespace(read_aux_features=slot.aux_features.read_aux_features, supports_historical_revision=False),
    )
    assert uses_ashare_panel(custom_panel_slot) is False

    class _CustomPanelFactor(FactorBase):
        def _get_raw_data_for_factor(self): return pd.DataFrame()
        def calculate_factor(self, data): return pd.DataFrame()
        def _get_cache_inputs(self): return {}

    factor = _CustomPanelFactor(None, 'custom_panel_probe', '2026-01-05', '2026-01-05',
                                stock_pool=['A'], data_bindings={}, slot=custom_panel_slot, pit_enabled=False)
    assert factor._ashare_panel is False and factor.slot is custom_panel_slot


def test_ashare_calendar_cache_invalidates_on_override_changes_and_slot_binding_ast(tmp_path, monkeypatch):
    import ast
    from pathlib import Path
    from utils import session_calendar
    from utils.factor_core.slot_binding import AShareFactorCalendar, _ashare_calendar

    source_path = Path(__file__).resolve().parents[1] / 'utils' / 'factor_core' / 'slot_binding.py'
    tree = ast.parse(source_path.read_text())
    imported = [
        *(n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module),
        *(a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names),
    ]
    assert not [m for m in imported if m.startswith(('data_pipeline', 'slots'))]

    spec = load_yaml_raw(session_calendar.DEFAULT_OVERRIDES)
    ovr = tmp_path / 'calendar_overrides.json'
    spec['calendars']['XSHG']['remove_sessions'] = [{'session_date': '2024-09-30', 'source': 'version A'}]
    ovr.write_text(json.dumps(spec))
    monkeypatch.setattr(session_calendar, 'DEFAULT_OVERRIDES', ovr)

    cal_a = _ashare_calendar('XSHG', '2024-09-25', '2024-10-10')
    assert pd.Timestamp('2024-09-30') not in cal_a.sessions()
    assert pd.Timestamp('2024-10-08') in cal_a.sessions()

    spec['calendars']['XSHG']['remove_sessions'] = [{'session_date': '2024-10-08', 'source': 'version B'}]
    ovr.write_text(json.dumps(spec))
    cal_b = _ashare_calendar('XSHG', '2024-09-25', '2024-10-10')
    assert pd.Timestamp('2024-09-30') in cal_b.sessions()
    assert pd.Timestamp('2024-10-08') not in cal_b.sessions()
    assert cal_a.calendar_hash != cal_b.calendar_hash

    inst_cal = AShareFactorCalendar('2024-09-25', '2024-10-10', load_profile=lambda: None).for_instrument(
        {'instrument_id': '000001.XSHE', 'exchange': 'XSHE', 'rth_reference_calendar': 'XSHG'}
    )
    assert pd.Timestamp('2024-10-08') not in inst_cal.sessions()
    assert inst_cal.calendar_hash == cal_b.calendar_hash


@pytest.mark.parametrize('with_profile', [False, True])
def test_ashare_factor_calendar_instance_invalidates_default_on_override_changes(
    tmp_path, monkeypatch, with_profile,
):
    from market_db_samples import market_profile
    from utils import session_calendar
    from utils.factor_core.slot_binding import AShareFactorCalendar
    from utils.session_calendar import SessionCalendar

    spec = load_yaml_raw(session_calendar.DEFAULT_OVERRIDES)
    ovr = tmp_path / 'calendar_overrides.json'
    spec['calendars']['XSHG']['remove_sessions'] = [{'session_date': '2024-09-30', 'source': 'ref-6f24edfc C3 v1'}]
    ovr.write_text(json.dumps(spec))
    monkeypatch.setattr(session_calendar, 'DEFAULT_OVERRIDES', ovr)

    profile = market_profile('cn_equity') if with_profile else None
    cal = AShareFactorCalendar('2024-09-25', '2024-10-10', load_profile=lambda: profile)
    pinned_cal = SessionCalendar('XSHG', '2024-09-25', '2024-10-10', overrides_path=ovr)
    explicit = AShareFactorCalendar('2024-09-25', '2024-10-10', override=pinned_cal, load_profile=lambda: profile)

    hash_v1 = cal.calendar_hash
    sessions_v1 = cal.sessions()
    assert pd.Timestamp('2024-09-30') not in sessions_v1
    assert pd.Timestamp('2024-10-08') in sessions_v1

    spec['calendars']['XSHG']['remove_sessions'] = [{'session_date': '2024-10-08', 'source': 'ref-6f24edfc C3 v2'}]
    ovr.write_text(json.dumps(spec))

    hash_v2 = cal.calendar_hash
    sessions_v2 = cal.sessions()
    assert hash_v2 != hash_v1
    assert pd.Timestamp('2024-09-30') in sessions_v2
    assert pd.Timestamp('2024-10-08') not in sessions_v2
    assert explicit.calendar_hash == pinned_cal.calendar_hash
    assert explicit.default is pinned_cal


def test_pin_overrides_cache_reduces_disk_reads_and_invalidates_on_exit(tmp_path, monkeypatch):
    """CE-1 & CE-2 (I2): pin_overrides_cache pins disk lookups inside context and restores immediately on exit."""
    import os
    from pathlib import Path
    from utils import session_calendar
    from utils.factor_core.slot_binding import AShareFactorCalendar
    from utils.session_calendar import overrides_cache_key, pin_overrides_cache

    spec = load_yaml_raw(session_calendar.DEFAULT_OVERRIDES)
    ovr = tmp_path / 'calendar_overrides.json'
    spec['calendars']['XSHG']['remove_sessions'] = [{'session_date': '2024-09-30', 'source': 'ref-ad6209b4 CE v1'}]
    payload_a = json.dumps(spec)
    ovr.write_text(payload_a)
    monkeypatch.setattr(session_calendar, 'DEFAULT_OVERRIDES', ovr)

    cal = AShareFactorCalendar('2024-09-25', '2024-10-10', load_profile=lambda: None)
    resolve_calls, read_calls = 0, 0
    orig_resolve, orig_read_bytes = Path.resolve, Path.read_bytes

    def counted_resolve(self, *args, **kwargs):
        nonlocal resolve_calls
        if self == ovr:
            resolve_calls += 1
        return orig_resolve(self, *args, **kwargs)

    ovr_resolved = ovr.resolve()
    def counted_read_bytes(self, *args, **kwargs):
        nonlocal read_calls
        if self == ovr_resolved:
            read_calls += 1
        return orig_read_bytes(self, *args, **kwargs)

    monkeypatch.setattr(Path, 'resolve', counted_resolve)
    monkeypatch.setattr(Path, 'read_bytes', counted_read_bytes)

    with pin_overrides_cache():
        with pin_overrides_cache():
            for _ in range(100):
                overrides_cache_key()
                _ = cal.default
        assert resolve_calls == 1
        assert read_calls == 1
        snap_resolve, snap_read = resolve_calls, read_calls
        for _ in range(100):
            overrides_cache_key()
            _ = cal.default
        assert (resolve_calls, read_calls) == (snap_resolve, snap_read)
    hash_v1 = cal.calendar_hash
    sessions_v1 = cal.sessions()
    assert pd.Timestamp('2024-09-30') not in sessions_v1
    assert pd.Timestamp('2024-10-08') in sessions_v1

    # Equal-length byte rewrite with identical nanosecond mtime after exiting context (CE-2).
    spec['calendars']['XSHG']['remove_sessions'] = [{'session_date': '2024-10-08', 'source': 'ref-ad6209b4 CE v2'}]
    payload_b = json.dumps(spec)
    before = ovr.stat()
    ovr.write_text(payload_b)
    os.utime(ovr, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = ovr.stat()
    assert (after.st_mtime_ns, after.st_size) == (before.st_mtime_ns, before.st_size)

    hash_v2 = cal.calendar_hash
    sessions_v2 = cal.sessions()
    assert hash_v2 != hash_v1
    assert pd.Timestamp('2024-09-30') in sessions_v2
    assert pd.Timestamp('2024-10-08') not in sessions_v2

    # Exceptions inside pin_overrides_cache() must still reset the ContextVar.
    with pytest.raises(RuntimeError, match='boom'):
        with pin_overrides_cache():
            overrides_cache_key()
            raise RuntimeError('boom')
    assert session_calendar._OVERRIDES_CACHE.get() is None


def test_pinned_override_key_binds_same_bytes(tmp_path, monkeypatch):
    """Gate 1 B1 (I2 / CE-1): pinned key and SessionCalendar construction read the same bytes."""
    import os
    from utils import session_calendar as sc
    from utils.factor_core.slot_binding import AShareFactorCalendar

    p = tmp_path / 'calendar_overrides.json'
    spec = load_yaml_raw(sc.DEFAULT_OVERRIDES)

    def payload(day):
        spec['calendars']['XSHG']['remove_sessions'] = [{'session_date': day, 'source': 'review'}]
        return json.dumps(spec).encode()

    a, b = payload('2024-09-30'), payload('2024-10-08')
    p.write_bytes(a)
    stamp = p.stat()
    monkeypatch.setattr(sc, 'DEFAULT_OVERRIDES', p)
    cal = AShareFactorCalendar('2024-09-26', '2024-10-10', load_profile=lambda: None)
    with sc.pin_overrides_cache():
        key = sc.overrides_cache_key()
        p.write_bytes(b)
        assert sc.overrides_cache_key() == key
        pinned = cal.sessions()
    p.write_bytes(a)
    os.utime(p, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert pd.Timestamp('2024-09-30') not in pinned
    assert pd.Timestamp('2024-09-30') not in cal.sessions()


def test_pin_aliases_bind_same_snapshot(tmp_path, monkeypatch):
    """Gate 1 R2 B1 (I2 / CE-1): symlink aliases resolving to a pinned canonical file share its snapshot."""
    import os
    from utils import session_calendar as sc
    from utils.factor_core.slot_binding import AShareFactorCalendar

    p = tmp_path / 'overrides.json'
    a, b = tmp_path / 'a.json', tmp_path / 'b.json'
    a.symlink_to(p)
    b.symlink_to(p)
    spec = load_yaml_raw(sc.DEFAULT_OVERRIDES)

    def payload(day):
        spec['calendars']['XSHG']['remove_sessions'] = [{'session_date': day, 'source': 'review'}]
        return json.dumps(spec).encode()

    old, new = payload('2024-09-30'), payload('2024-10-08')
    p.write_bytes(old)
    stamp = p.stat()
    monkeypatch.setattr(sc, 'DEFAULT_OVERRIDES', a)
    cal = AShareFactorCalendar('2024-09-26', '2024-10-10', load_profile=lambda: None)
    with sc.pin_overrides_cache():
        key = sc.overrides_cache_key()
        p.write_bytes(new)
        alt_key = sc.overrides_cache_key(b)
        pinned = cal.sessions()
    p.write_bytes(old)
    os.utime(p, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert pd.Timestamp('2024-09-30') not in pinned
    assert pd.Timestamp('2024-09-30') not in cal.sessions()
    assert alt_key == key == sc.overrides_cache_key()


def test_slot_clock_and_read_slot_bars_batched_preserve_heterogeneous_calendars():
    """CE-3 (I2): loop hoisting keeps exact per-instrument calendars while pinning shared calendar lookups."""
    from types import SimpleNamespace
    from utils.factor_core import slot_replay
    from utils.factor_core.bar_bridge import _bucket_strategy, _metadata_for, _raw_coverage_attrs
    from utils.factor_core.slot_binding import AShareFactorCalendar
    from utils.session_calendar import SessionCalendar
    from utils.time_axis.frequency import FactorFrequencyRoute

    cal_a = SessionCalendar(
        'CUSTOM_A', '2026-01-05', '2026-01-05',
        custom_sessions={'timezone': 'UTC', 'dates': ['2026-01-05'], 'segments': [{'open': '09:00', 'close': '11:00'}]},
    )
    cal_b = SessionCalendar(
        'CUSTOM_B', '2026-01-05', '2026-01-05',
        custom_sessions={'timezone': 'UTC', 'dates': ['2026-01-05'], 'segments': [{'open': '13:00', 'close': '15:00'}]},
    )
    assert cal_a.calendar_hash != cal_b.calendar_hash

    cal_wrapper = AShareFactorCalendar('2026-01-05', '2026-01-05', override={'INST_A': cal_a, 'INST_B': cal_b}, load_profile=lambda: None)
    meta_df = pd.DataFrame([
        {'instrument_id': 'INST_A', 'asset_class': 'equity', 'exchange': 'XNAS', 'timezone': 'UTC',
         'contract_expiry': None, 'price_adjustment': 'none', 'point_value': 1.0, 'rth_reference_calendar': 'CUSTOM_A'},
        {'instrument_id': 'INST_B', 'asset_class': 'equity', 'exchange': 'XNAS', 'timezone': 'UTC',
         'contract_expiry': None, 'price_adjustment': 'none', 'point_value': 1.0, 'rth_reference_calendar': 'CUSTOM_B'},
    ])
    grid_a = cal_a.bar_grid('60min', '2026-01-05', '2026-01-05')
    grid_b = cal_b.bar_grid('60min', '2026-01-05', '2026-01-05')
    raw_bars = pd.concat([
        grid_a.assign(instrument_id='INST_A', open=10.0, high=11.0, low=9.0, close=10.5, volume=100.0),
        grid_b.assign(instrument_id='INST_B', open=20.0, high=21.0, low=19.0, close=20.5, volume=200.0),
    ], ignore_index=True)

    seen_as_of: dict[str, pd.Timestamp] = {}

    def _read_signal(insts, freq, start_utc, end_utc, as_of_utc=None):
        for inst in insts:
            seen_as_of[inst] = pd.Timestamp(as_of_utc)
        return raw_bars.loc[
            raw_bars['instrument_id'].isin(insts) & raw_bars['timestamp_utc'].between(start_utc, end_utc)
        ].copy()

    bar_feed = SimpleNamespace(
        read_signal_bars=_read_signal,
        read_execution_bars=lambda insts, freq, start_utc, end_utc: raw_bars.loc[
            raw_bars['instrument_id'].isin(insts) & raw_bars['timestamp_utc'].between(start_utc, end_utc)
        ].copy(),
    )
    slot = SimpleNamespace(
        slot_id='hetero_test',
        calendar=cal_wrapper,
        universe=SimpleNamespace(instrument_metadata=lambda _insts: meta_df),
        bar_feed=bar_feed,
    )
    fake_factor = SimpleNamespace(
        slot=slot,
        _frequency_route=FactorFrequencyRoute.resolve('60min', 'time_series'),
        session_view='ETH',
        all_stocks=['INST_A', 'INST_B'],
        start_date='2026-01-05',
        end_date='2026-01-05',
        data_version='v1',
        pit_enabled=False,
    )

    clock = slot_replay.slot_clock(fake_factor, _bucket_strategy)
    clk_a = clock.loc[clock['instrument_id'] == 'INST_A']
    clk_b = clock.loc[clock['instrument_id'] == 'INST_B']
    assert list(clk_a['timestamp_utc']) == list(grid_a['timestamp_utc'])
    assert list(clk_b['timestamp_utc']) == list(grid_b['timestamp_utc'])
    assert clk_a['signal_available_at'].max() < clk_b['signal_available_at'].min()

    bars, aligned, cals = slot_replay.read_slot_bars_batched(
        fake_factor, execution=False, expected=None, as_of=None,
        bucket_strategy_fn=_bucket_strategy, metadata_for_fn=_metadata_for,
        raw_coverage_attrs_fn=_raw_coverage_attrs,
    )
    assert cals == {'INST_A': cal_a, 'INST_B': cal_b}
    assert bars.attrs['calendar_hash'] == {'INST_A': cal_a.calendar_hash, 'INST_B': cal_b.calendar_hash}
    assert set(aligned['instrument_id']) == {'INST_A', 'INST_B'}
    assert aligned['observed'].all()
    assert seen_as_of == {
        'INST_A': pd.Timestamp('2026-01-05 11:00Z'),
        'INST_B': pd.Timestamp('2026-01-05 15:00Z'),
    }

    # Shared-calendar path resolves AShareFactorCalendar.default O(1) times across N instruments.
    default_calls = 0

    class _CountingAShareCalendar(AShareFactorCalendar):
        @property
        def default(self):
            nonlocal default_calls
            default_calls += 1
            return super().default

    shared_cal = _CountingAShareCalendar('2026-01-05', '2026-01-05', load_profile=lambda: None)
    shared_factor = SimpleNamespace(
        slot=SimpleNamespace(calendar=shared_cal, universe=SimpleNamespace(), bar_feed=SimpleNamespace()),
        _frequency_route=FactorFrequencyRoute.resolve('1d', 'time_series'),
        session_view='ETH',
        all_stocks=[f'600{i:03d}.XSHG' for i in range(50)],
        start_date='2026-01-05',
        end_date='2026-01-05',
    )
    slot_replay.slot_clock(shared_factor, _bucket_strategy)
    assert default_calls <= 3


def test_pinned_yaml_reuses_snapshot(tmp_path, monkeypatch):
    import os
    import yaml
    from utils import session_calendar as sc
    from utils.factor_core.slot_binding import AShareFactorCalendar

    path = tmp_path / "overrides.yaml"
    def write(day):
        path.write_text(yaml.safe_dump({"schema_version": 1, "calendars": {
            "XSHG": {"remove_sessions": [{"session_date": day, "source": "review"}]}
        }}))
    write("2024-09-30")
    original = path.stat()
    monkeypatch.setattr(sc, "DEFAULT_OVERRIDES", path)
    cal = AShareFactorCalendar("2024-09-26", "2024-10-10", load_profile=lambda: None)
    with sc.pin_overrides_cache():
        key = sc.overrides_cache_key()
        write("2024-10-08")
        assert sc.overrides_cache_key() == key
        pinned = cal.sessions()
    write("2024-09-30")
    os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
    assert pd.Timestamp("2024-09-30") not in pinned
    assert pd.Timestamp("2024-09-30") not in cal.sessions()


def test_instrument_spec_fractional_qty_step_and_compat_fields():
    """NERE-3169: InstrumentSpec supports float qty_step, new metadata fields, and lot_size compatibility."""
    from decimal import Decimal
    from utils.slots.contracts import qty_step_precision

    legacy = InstrumentSpec('RB2605.SHFE', 'futures', 'CNY', lot_size=5, contract_multiplier=10.0)
    assert (legacy.qty_step, legacy.min_qty, legacy.min_notional, legacy.lot_size, legacy.size_precision) == (5.0, 5.0, 0.0, 5, 0)
    assert (legacy.instrument_kind, legacy.pnl_model, legacy.settlement_currency) == ('spot', 'linear', 'CNY')
    assert InstrumentSpec('RB2605.SHFE', 'futures', 'CNY', qty_step=5.0, lot_size=5).lot_size == 5

    perp = InstrumentSpec(
        'BTCUSDT.BINANCE', 'crypto', 'USDT', qty_step=0.001, min_qty=0.002, min_notional=10.0,
        instrument_kind='linear_perp', venue='BINANCE', settlement_currency='USDT',
        pnl_model='linear', delisting_date=date(2030, 1, 1), product_root='BTC',
    )
    assert (perp.qty_step, perp.min_qty, perp.min_notional, perp.size_precision) == (0.001, 0.002, 10.0, 3)
    assert (perp.instrument_kind, perp.venue, perp.settlement_currency, perp.pnl_model, perp.product_root) == (
        'linear_perp', 'BINANCE', 'USDT', 'linear', 'BTC'
    )
    assert replace(perp, min_notional=25.0).min_notional == 25.0
    assert qty_step_precision(Decimal('0.0025')) == 4
    with pytest.raises(ValueError, match='fractional qty_step'):
        _ = perp.lot_size

    with pytest.raises(ValueError, match='conflicts'):
        InstrumentSpec('BTCUSDT.BINANCE', 'crypto', 'USDT', qty_step=0.001, lot_size=1)
    with pytest.raises(ValueError, match='conflicts'):
        InstrumentSpec('RB2605.SHFE', 'futures', 'CNY', qty_step=1.0, lot_size=5)
    for bad_kw, match in (
        ({'qty_step': 0.0}, 'qty_step'),
        ({'qty_step': float('nan')}, 'qty_step'),
        ({'min_qty': -0.1}, 'min_qty'),
        ({'min_notional': -1.0}, 'min_notional'),
        ({'instrument_kind': 'swap'}, 'instrument_kind'),
        ({'pnl_model': 'quanto'}, 'pnl_model'),
        ({'listing_date': date(2026, 5, 1), 'delisting_date': date(2026, 4, 1)}, 'delisting_date'),
    ):
        with pytest.raises(ValueError, match=match):
            InstrumentSpec('X', 'crypto', 'USDT', **bad_kw)


def test_decimal_quantize_counterexample_c1_and_reduce_to_zero():
    """NERE-3169 C1: Decimal upstream subtraction avoids IEEE-754 truncation; min_notional never traps full close."""
    from decimal import Decimal
    from utils.slots.contracts import (
        REJECT_BELOW_MIN_NOTIONAL, REJECT_BELOW_MIN_QTY, REJECT_STEP_ROUNDED_TO_ZERO,
        quantize_order_qty, quantize_qty_to_step,
    )

    assert quantize_qty_to_step(Decimal('0.3') - Decimal('0.2'), Decimal('0.1'), rounding='floor') == Decimal('0.1')
    assert quantize_qty_to_step(0.3 - 0.2, 0.1, rounding='floor') == Decimal('0')
    assert quantize_qty_to_step(Decimal('1.5'), Decimal('1'), rounding='nearest') == Decimal('2')
    assert quantize_qty_to_step(Decimal('2.5'), Decimal('1'), rounding='nearest') == Decimal('2')

    # $1k / $2k capital with 0.001 BTC step at $8,000 -> 1 step notional $8 < $10 min_notional -> rejected.
    rej = quantize_order_qty(Decimal('0.001'), qty_step='0.001', min_notional='10', exec_price='8000')
    assert (rej.qty, rej.steps, rej.rejected, rej.reject_reason) == (Decimal('0'), 0, True, REJECT_BELOW_MIN_NOTIONAL)

    # Full close from dust position (notional $5 < $10 min_notional) is never blocked.
    close_ok = quantize_order_qty(0, current_qty=Decimal('0.001'), qty_step='0.001', min_notional='10', exec_price='5000')
    assert (close_ok.qty, close_ok.rejected, close_ok.reject_reason) == (Decimal('0'), False, None)

    # Partial reduction leaving sub-min_notional remnant snaps cleanly to 0 (no stranded dust).
    snap = quantize_order_qty(Decimal('0.001'), current_qty=Decimal('0.005'), qty_step='0.001', min_notional='10', exec_price='5000')
    assert (snap.qty, snap.rejected) == (Decimal('0'), False)

    # Opening below min_qty or step-rounded to 0 returns explicit frozen reason codes.
    assert quantize_order_qty(Decimal('0.001'), qty_step='0.001', min_qty='0.002', exec_price='50000').reject_reason == REJECT_BELOW_MIN_QTY
    assert quantize_order_qty(Decimal('0.0004'), qty_step='0.001', exec_price='50000').reject_reason == REJECT_STEP_ROUNDED_TO_ZERO
