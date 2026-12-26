"""Spec-First invariant, isolation, and end-to-end tests for ``slots/cn_equity_bars`` (NERE-3301)."""
from __future__ import annotations

import argparse
import ast
from datetime import date, datetime, timezone
from pathlib import Path
import shutil

import duckdb
import numpy as np
import pandas as pd
import pytest

from fixtures.native_cn_equity_mini import (
    CLOSED_DAYS,
    OPEN_DAYS,
    build_native_cn_equity_mini_db,
    make_cn_equity_bars_profile,
)
from slots import build_slot_from_config, is_native_slot_provider, native_slot_domains, open_research_slot
from slots.cn_equity_bars import (
    ADJ_REF_DATE_NOT_UNIQUE,
    CnEquityPanelReader,
    MissingNativeFieldError,
    NativeSchemaError,
    UniverseDefinition,
    UniverseFilter,
    build_cn_equity_bars,
    daily_slot_config,
)
from slots.cn_equity_bars.native_schema import NATIVE_FACTOR_INVALID, NATIVE_JOIN_KEY_DUPLICATE, probe_boolean_field_status
from slots.jq_ashare_local import build_jq_ashare_local
from tools.agent_harness.handlers.storage import _factor_value_calendar
from utils.config import lint_config_tree
from utils.config.schemas.markets import MARKET_SCHEMA_RULES, check_market_links
from utils.factor_core.cache import READER_SOURCE_DEPENDENCIES, reader_source_hashes
from utils.market_db.errors import MARKET_DB_PROVIDER_MISMATCH, MarketDbProfileError
from utils.market_db.storage import embed_market_db_profile
from utils.price_adjustment import PriceScale, resolve_price_scale
from utils.slots import load_slot_config, register_slot_runtime, resolve_panel_reader_class, resolve_slot_runtime
from utils.slots import registry as slot_registry

ROOT = Path(__file__).resolve().parents[1]
SLOT_DIR = ROOT / 'slots' / 'cn_equity_bars'
CFG_DIR = ROOT / 'config' / 'markets' / 'cn_equity_bars_v1'


def _utc_dt(d: date, hour: int, minute: int = 0) -> datetime:
    return datetime(d.year, d.month, d.day, hour, minute, tzinfo=timezone.utc)


def _open_ro(path: Path) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(path), read_only=True)


@pytest.fixture(scope='module')
def base_mini_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_native_cn_equity_mini_db(tmp_path_factory.mktemp('cn_eq_base') / 'mini.duckdb', include_5m=True)


@pytest.fixture(scope='module')
def base_calendar(base_mini_db: Path):
    with _open_ro(base_mini_db) as conn:
        return build_cn_equity_bars(conn).calendar


def _clone_db(src: Path, dst: Path, *sqls: tuple[str, list[object]]) -> Path:
    shutil.copy2(src, dst)
    with duckdb.connect(str(dst)) as conn:
        for query, params in sqls:
            conn.execute(query, params)
    return dst


# ---------------------------------------------------------------------------
# Auto-discovery, build_slot_from_config, open_research_slot, config lint
# ---------------------------------------------------------------------------
def test_autodiscovery_config_and_open_research_slot(base_mini_db: Path, base_calendar, monkeypatch: pytest.MonkeyPatch) -> None:
    assert is_native_slot_provider('cn_equity_bars')
    assert native_slot_domains()['cn_equity_bars'] == 'cn_equity'
    assert resolve_slot_runtime('cn_equity_bars').market_domain is None

    from utils.config.schemas.markets import MarketDataAccessConfig, MarketSlotConfig, MarketUniversesConfig, load_market_yaml

    MarketDataAccessConfig.model_validate(load_market_yaml(CFG_DIR / 'data_access.yaml'))
    MarketUniversesConfig.model_validate(load_market_yaml(CFG_DIR / 'universes.yaml'))
    for slot_yaml in sorted((CFG_DIR / 'slots').glob('[0-9]*.yaml')):
        MarketSlotConfig.model_validate(load_market_yaml(slot_yaml))
    assert not [i for i in check_market_links(ROOT / 'config') if 'cn_equity_bars_v1' in i.path]

    cfg_1d = load_slot_config(CFG_DIR / 'slots' / '01_daily.yaml')
    cfg_5m = load_slot_config(CFG_DIR / 'slots' / '02_5min.yaml')

    with _open_ro(base_mini_db) as conn:
        slot_1d = build_slot_from_config(cfg_1d, connection=conn)
        slot_5m = build_slot_from_config(cfg_5m, connection=conn)
        slot_default = build_slot_from_config(daily_slot_config(), connection=conn)
        assert slot_1d.slot_id == 'cn_equity_bars_1d'
        assert slot_5m.slot_id == 'cn_equity_bars_5min'
        assert slot_default.provider_kind == 'cn_equity_bars'
        assert slot_1d.adjustment_policy == 'dynamic_pit'
        assert slot_1d.calendar.calendar_id == 'XSHG'
        assert len(slot_1d.calendar.calendar_hash) == 64

        grid = slot_1d.calendar.bar_grid('1d').assign(instrument_id='000002.XSHE')
        assert len(slot_1d.read_aux_features(grid, features=())) == len(grid)
        with pytest.raises(MissingNativeFieldError, match='aux_manifest_engine_not_registered_yet'):
            slot_1d.read_aux_features(grid, features=('pe_ratio',))
        mask = slot_1d.microstructure.tradability_mask(grid, instrument_id='000002.XSHE')
        assert bool(mask.loc[grid['session_id'] == '2026-01-14'].iloc[0]) is False
        assert bool(mask.loc[grid['session_id'] == '2026-01-16'].iloc[0]) is True

    monkeypatch.setenv('QUANT_DATA_BINDINGS', f'{{"market_dbs": {{"cn_equity_jq_20y_v1": "{base_mini_db}"}}}}')
    with open_research_slot('cn_equity_jq_20y_v1', cfg_1d, CFG_DIR / 'slots') as (slot, resolved):
        assert resolved == base_mini_db.resolve()
        assert slot.provider_kind == 'cn_equity_bars'
        bars = slot.bar_feed.read_signal_bars(
            ['000001.XSHE'], '1d',
            start_utc=_utc_dt(date(2026, 1, 5), 0), end_utc=_utc_dt(date(2026, 1, 16), 7),
            as_of_utc=_utc_dt(date(2026, 1, 16), 7),
        )
        assert len(bars) == len(OPEN_DAYS)
        assert resolve_price_scale(bars) is PriceScale.BACKWARD_PIT


@pytest.mark.parametrize('scale_k', [0.05, 3.7, 50.0])
def test_i7_adjustment_scale_invariance_and_ref_date_shift(base_mini_db: Path, base_calendar, tmp_path: Path, scale_k: float) -> None:
    scaled_db = _clone_db(
        base_mini_db, tmp_path / f'scaled_{scale_k}.duckdb',
        ('UPDATE main.market_bars_1d SET open=open*?, high=high*?, low=low*?, close=close*?, volume=volume/?', [scale_k, scale_k, scale_k, scale_k, scale_k]),
        ('UPDATE main.equity_adjustment_factors_1d SET factor=factor*4.25', []),
    )
    start, end = _utc_dt(date(2026, 1, 5), 0), _utc_dt(date(2026, 1, 16), 7)
    with _open_ro(base_mini_db) as c_base, _open_ro(scaled_db) as c_scaled:
        s_base = build_cn_equity_bars(c_base, calendar=base_calendar)
        s_scaled = build_cn_equity_bars(c_scaled, calendar=base_calendar)
        b_base = s_base.bar_feed.read_signal_bars(['000001.XSHE'], '1d', start_utc=start, end_utc=end, as_of_utc=end)
        b_scaled = s_scaled.bar_feed.read_signal_bars(['000001.XSHE'], '1d', start_utc=start, end_utc=end, as_of_utc=end)

        np.testing.assert_allclose(b_base['close'].pct_change().dropna().to_numpy(), b_scaled['close'].pct_change().dropna().to_numpy(), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(b_base['money'].to_numpy(), b_scaled['money'].to_numpy(), rtol=1e-12, atol=1e-12)

        panel_base = CnEquityPanelReader(c_base, base_calendar).read_wide_panel(['000001.XSHE'], start_utc=start, end_utc=end, as_of_utc=end, adjusted=True)
        panel_raw = CnEquityPanelReader(c_base, base_calendar).read_wide_panel(['000001.XSHE'], start_utc=start, end_utc=end, adjusted=False)
        assert resolve_price_scale(panel_base) is PriceScale.BACKWARD_PIT
        assert resolve_price_scale(panel_raw) is PriceScale.RAW
        assert panel_raw['000001.XSHE'].pct_change().dropna().min() < -0.4
        assert panel_base['000001.XSHE'].pct_change().dropna().min() > 0.0


def test_i7_multiple_ref_date_rejected(tmp_path: Path) -> None:
    db = build_native_cn_equity_mini_db(tmp_path / 'multi_ref.duckdb', include_5m=False, extra_ref_date=date(2026, 1, 15))
    with _open_ro(db) as conn, pytest.raises(NativeSchemaError, match=ADJ_REF_DATE_NOT_UNIQUE):
        build_cn_equity_bars(conn)


@pytest.mark.parametrize('kind', ['dup_adj', 'dup_halt'])
def test_i7_duplicate_join_keys_rejected(tmp_path: Path, kind: str) -> None:
    kw = {'duplicate_adj_key': ('000001.XSHE', date(2026, 1, 8))} if kind == 'dup_adj' else {'duplicate_halt_key': ('000001.XSHE', date(2026, 1, 8))}
    db = build_native_cn_equity_mini_db(tmp_path / f'{kind}.duckdb', include_5m=False, **kw)
    with _open_ro(db) as conn:
        slot = build_cn_equity_bars(conn)
        with pytest.raises(NativeSchemaError, match=NATIVE_JOIN_KEY_DUPLICATE):
            slot.bar_feed.read_execution_bars(['000001.XSHE'], '1d', start_utc=_utc_dt(date(2026, 1, 5), 0), end_utc=_utc_dt(date(2026, 1, 16), 7))


@pytest.mark.parametrize('bad_val', [None, 0.0, -1.5, float('nan')])
def test_i7_invalid_observed_factor_rejected(tmp_path: Path, bad_val: object) -> None:
    db = build_native_cn_equity_mini_db(tmp_path / f'bad_f_{bad_val}.duckdb', include_5m=False, bad_factor_override=('000001.XSHE', date(2026, 1, 8), bad_val))
    with _open_ro(db) as conn:
        slot = build_cn_equity_bars(conn)
        with pytest.raises(NativeSchemaError, match=NATIVE_FACTOR_INVALID):
            slot.bar_feed.read_signal_bars(
                ['000001.XSHE'], '1d',
                start_utc=_utc_dt(date(2026, 1, 5), 0), end_utc=_utc_dt(date(2026, 1, 16), 7),
                as_of_utc=_utc_dt(date(2026, 1, 16), 7),
            )


# ---------------------------------------------------------------------------
# I1: Prefix invariance & T-open zero-lookahead visibility
# ---------------------------------------------------------------------------
def test_i1_prefix_invariance_and_t_open_visibility(base_mini_db: Path, tmp_path: Path) -> None:
    t1 = date(2026, 1, 9)
    db_future = tmp_path / 'future_shock.duckdb'
    db_same_day = tmp_path / 'same_day_shock.duckdb'
    shutil.copy2(base_mini_db, db_future)
    shutil.copy2(base_mini_db, db_same_day)
    with duckdb.connect(str(db_future)) as cf:
        cf.execute("UPDATE main.market_bars_1d SET close = close * 50.0 WHERE CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE) > ?", [t1])
        cf.execute('UPDATE main.equity_valuation_1d SET market_cap = market_cap * 100.0 WHERE trade_date > ?', [t1])
        cf.execute("UPDATE main.equity_st_status_1d SET is_st = TRUE WHERE instrument_id = '000001.XSHE' AND trade_date > ?", [t1])
    with duckdb.connect(str(db_same_day)) as cs:
        cs.execute("UPDATE main.market_bars_1d SET close = close * 999.0 WHERE instrument_id = '600000.XSHG' AND CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE) = ?", [t1])
        cs.execute("UPDATE main.equity_valuation_1d SET market_cap = 1.0 WHERE instrument_id = '600000.XSHG' AND trade_date = ?", [t1])

    start, t1_close, t1_open = _utc_dt(date(2026, 1, 5), 0), _utc_dt(t1, 7, 0), _utc_dt(t1, 1, 30)
    val_univ = UniverseDefinition(
        (UniverseFilter('paused', '==', 0), UniverseFilter('is_st', '==', 0), UniverseFilter('market_cap', '>', 120.0), UniverseFilter('close', '<', 500.0)),
        sort_by='market_cap',
    )
    with _open_ro(base_mini_db) as c0, _open_ro(db_future) as c1, _open_ro(db_same_day) as c2:
        s0 = build_cn_equity_bars(c0, universes={'val_open': val_univ})
        s1 = build_cn_equity_bars(c1, universes={'val_open': val_univ}, calendar=s0.calendar)
        s2 = build_cn_equity_bars(c2, universes={'val_open': val_univ}, calendar=s0.calendar)

        # 1. Future shock after T1 does not alter t <= T1 bars or universe selection.
        b0 = s0.bar_feed.read_signal_bars(['000001.XSHE', '600000.XSHG'], '1d', start_utc=start, end_utc=t1_close, as_of_utc=t1_close)
        b1 = s1.bar_feed.read_signal_bars(['000001.XSHE', '600000.XSHG'], '1d', start_utc=start, end_utc=t1_close, as_of_utc=t1_close)
        pd.testing.assert_frame_equal(b0, b1)
        assert s0.universe.resolve_universe('val_open', as_of_utc=t1_close) == s1.universe.resolve_universe('val_open', as_of_utc=t1_close)

        # 2. Same-day T1 close=999x & market_cap=1.0 shock does NOT perturb T1-open selection (reads T-1 EOD).
        pool_open_clean = s0.universe.resolve_universe('val_open', as_of_utc=t1_open)
        pool_open_shocked = s2.universe.resolve_universe('val_open', as_of_utc=t1_open)
        assert '600000.XSHG' in pool_open_clean
        assert pool_open_clean == pool_open_shocked
        assert '600000.XSHG' not in s2.universe.resolve_universe('val_open', as_of_utc=t1_close)


# ---------------------------------------------------------------------------
# I2: Trading calendar consistency (holidays, lunch break 5m=48, 1w anchor)
# ---------------------------------------------------------------------------
def test_i2_calendar_consistency_1d_5m_1w_and_ghost_bar_rejection(base_mini_db: Path, tmp_path: Path) -> None:
    start, end = _utc_dt(date(2026, 1, 5), 0), _utc_dt(date(2026, 1, 16), 7)
    open_set = {d.isoformat() for d in OPEN_DAYS}
    closed_set = {d.isoformat() for d in CLOSED_DAYS}

    with _open_ro(base_mini_db) as conn:
        slot = build_cn_equity_bars(conn)
        assert {d.strftime('%Y-%m-%d') for d in slot.calendar.sessions()} == open_set
        assert len(slot.universe.rebalance_dates('2026-01-05', '2026-01-16', legacy='weekly')) == 2

        b1d = slot.bar_feed.read_execution_bars(['000001.XSHE'], '1d', start_utc=start, end_utc=end)
        assert set(b1d['session_id']).issubset(open_set)
        assert set(b1d['session_id']).isdisjoint(closed_set)
        assert b1d.attrs['calendar_id'] == slot.calendar.calendar_id == 'XSHG'
        assert b1d.attrs['calendar_hash'] == slot.calendar.calendar_hash

        # 5min: 48 bars/day (lunch break excluded) -> 9 open sessions * 48 = 432 bars.
        b5m = slot.bar_feed.read_execution_bars(['000001.XSHE'], '5min', start_utc=start, end_utc=end)
        assert len(b5m) == len(OPEN_DAYS) * 48
        assert set(b5m['session_id']) == open_set
        assert b5m.attrs['calendar_hash'] == slot.calendar.calendar_hash

        # 1w: 2 trading weeks anchored at each week's last open session (2026-01-09 and 2026-01-16).
        b1w = slot.bar_feed.read_execution_bars(['000001.XSHE'], '1w', start_utc=start, end_utc=end)
        assert list(b1w['session_id']) == ['2026-01-09', '2026-01-16']
        assert b1w.attrs['calendar_hash'] == slot.calendar.calendar_hash

        cal = slot.calendar

    ghost_db = build_native_cn_equity_mini_db(tmp_path / 'ghost.duckdb', include_5m=False, ghost_bar_1d=date(2026, 1, 7))
    with _open_ro(ghost_db) as conn:
        slot_g = build_cn_equity_bars(conn, calendar=cal)
        with pytest.raises(ValueError, match='off-grid|non-calendar'):
            slot_g.bar_feed.read_execution_bars(['000001.XSHE'], '1d', start_utc=start, end_utc=end)


# ---------------------------------------------------------------------------
# I4: Universe re-entry lifecycle & missing_row / NULL / out_of_coverage / false
# ---------------------------------------------------------------------------
def test_i4_universe_lifecycle_reentry_and_differential_reference(base_mini_db: Path) -> None:
    expected_000002 = {
        date(2026, 1, 5): False, date(2026, 1, 6): False, date(2026, 1, 8): False,
        date(2026, 1, 9): True, date(2026, 1, 12): True,
        date(2026, 1, 13): False, date(2026, 1, 14): False, date(2026, 1, 15): False,
        date(2026, 1, 16): True,
    }
    with _open_ro(base_mini_db) as conn:
        slot = build_cn_equity_bars(conn)
        for d, should_be_in in expected_000002.items():
            members = slot.universe.resolve_universe('all_a', as_of_utc=_utc_dt(d, 1, 30))
            assert ('000002.XSHE' in members) is should_be_in, f'Mismatch on {d}: {members}'
            assert '000001.XSHE' in members and '600000.XSHG' in members
        spec = slot.universe.instrument_spec('000002.XSHE')
        assert spec.listing_date == date(2025, 11, 10) and spec.lot_size == 100 and spec.venue == 'XSHE'


def test_i4_null_missing_row_out_of_coverage_and_missing_table(base_mini_db: Path, base_calendar, tmp_path: Path) -> None:
    db_gap = _clone_db(
        base_mini_db, tmp_path / 'st_gap.duckdb',
        ("UPDATE main.equity_st_status_1d SET is_st = NULL WHERE instrument_id='600001.XSHG' AND trade_date=?", [date(2026, 1, 13)]),
        ("DELETE FROM main.equity_st_status_1d WHERE instrument_id='600000.XSHG' AND trade_date=?", [date(2026, 1, 13)]),
    )
    with _open_ro(db_gap) as conn:
        status = probe_boolean_field_status(conn, 'equity_st_status_1d', 'is_st', date(2026, 1, 13), ['000001.XSHE', '000002.XSHE', '600000.XSHG', '600001.XSHG'])
        assert status == {'000001.XSHE': 'false', '000002.XSHE': 'true', '600000.XSHG': 'missing_row', '600001.XSHG': 'null'}
        slot = build_cn_equity_bars(conn, calendar=base_calendar)
        assert slot.universe.resolve_universe('all_a', as_of_utc=_utc_dt(date(2026, 1, 13), 1, 30)) == ['000001.XSHE']

    db_short = _clone_db(
        base_mini_db, tmp_path / 'short_cov.duckdb',
        ('DELETE FROM main.equity_st_status_1d WHERE trade_date > ?', [date(2026, 1, 12)]),
        ('DELETE FROM main.equity_industry_membership_1d WHERE trade_date > ?', [date(2026, 1, 12)]),
    )
    with _open_ro(db_short) as conn:
        slot = build_cn_equity_bars(conn, calendar=base_calendar, universes={'ind_bank': UniverseDefinition((UniverseFilter('sw_l1_code', '==', '801780'),))})
        assert '000001.XSHE' in slot.universe.resolve_universe('all_a', as_of_utc=_utc_dt(date(2026, 1, 12), 1, 30))
        with pytest.raises(MissingNativeFieldError, match='out_of_coverage'):
            slot.universe.resolve_universe('all_a', as_of_utc=_utc_dt(date(2026, 1, 16), 1, 30))
        with pytest.raises(MissingNativeFieldError, match='out_of_coverage'):
            slot.universe.resolve_universe('ind_bank', as_of_utc=_utc_dt(date(2026, 1, 16), 1, 30))

    db_no_st = _clone_db(base_mini_db, tmp_path / 'no_st.duckdb', ('DROP TABLE main.equity_st_status_1d', []))
    with _open_ro(db_no_st) as conn:
        slot = build_cn_equity_bars(conn, calendar=base_calendar)
        with pytest.raises(MissingNativeFieldError, match='table_missing'):
            slot.universe.resolve_universe('all_a', as_of_utc=_utc_dt(date(2026, 1, 12), 1, 30))


# ---------------------------------------------------------------------------
# Isolation, domain-reader preservation, cache source hashing, storage default
# ---------------------------------------------------------------------------
def test_bidirectional_isolation_and_domain_reader_not_hijacked(base_mini_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    legacy_db = tmp_path / 'legacy.duckdb'
    duckdb.connect(str(legacy_db)).close()
    embed_market_db_profile(legacy_db, make_cn_equity_bars_profile(db_id='cn_equity_legacy_v1', allowed_slot_providers=('jq_ashare_local',)))

    with _open_ro(base_mini_db) as c_new, pytest.raises(MarketDbProfileError) as exc_jq:
        build_jq_ashare_local(c_new)
    assert exc_jq.value.code == MARKET_DB_PROVIDER_MISMATCH

    with _open_ro(legacy_db) as c_leg, pytest.raises(MarketDbProfileError) as exc_new:
        build_cn_equity_bars(c_leg)
    assert exc_new.value.code == MARKET_DB_PROVIDER_MISMATCH

    # Registering cn_equity_bars BEFORE jq_ashare_local must NOT hijack resolve_panel_reader_class('cn_equity').
    rt_new = resolve_slot_runtime('cn_equity_bars')
    monkeypatch.setattr(slot_registry, '_RUNTIMES', {})
    monkeypatch.setattr(slot_registry, '_DOMAIN_PROVIDERS', {})
    monkeypatch.setattr(slot_registry, '_PANEL_READER_FACTORIES', {})
    register_slot_runtime(rt_new)
    assert 'cn_equity' not in slot_registry._DOMAIN_PROVIDERS
    assert resolve_panel_reader_class('cn_equity').__name__ == 'ASharePanelReader'

    # Zero imports of slots.jq_ashare_local or utils.jq_ashare_local inside slots/cn_equity_bars/.
    for py_file in sorted(SLOT_DIR.glob('*.py')):
        tree = ast.parse(py_file.read_text(encoding='utf-8'), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                assert not name.startswith(('slots.jq_ashare_local', 'utils.jq_ashare_local')), f'Forbidden import {name} in {py_file}'


def test_cache_source_hashes_track_cn_equity_bars_and_storage_default_adjustment(base_mini_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    expected_entries = {
        '../slots/cn_equity_bars/__init__.py',
        '../slots/cn_equity_bars/calendar.py',
        '../slots/cn_equity_bars/feed.py',
        '../slots/cn_equity_bars/native_schema.py',
        '../slots/cn_equity_bars/panel.py',
        '../slots/cn_equity_bars/universe.py',
    }
    assert expected_entries.issubset(READER_SOURCE_DEPENDENCIES)

    utils_src = ROOT / 'utils'
    copy_utils = tmp_path / 'utils'
    copy_utils.mkdir()
    facade = copy_utils / 'factor_base.py'
    facade.write_bytes((utils_src / 'factor_base.py').read_bytes())
    for rel in READER_SOURCE_DEPENDENCIES:
        dst = copy_utils / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((utils_src / rel).read_bytes())
    before = reader_source_hashes(facade)
    feed_copy = copy_utils / '../slots/cn_equity_bars/feed.py'
    feed_copy.write_bytes(feed_copy.read_bytes() + b'\n# probe\n')
    assert reader_source_hashes(facade) != before

    monkeypatch.setenv('QUANT_DATA_BINDINGS', f'{{"market_dbs": {{"cn_equity_jq_20y_v1": "{base_mini_db}"}}}}')
    args = argparse.Namespace(
        slot_config=str(CFG_DIR / 'slots' / '01_daily.yaml'),
        slot_id=None, slot_config_hash=None, slot_db=None, slot_data_fingerprint=None,
        market_db='cn_equity_jq_20y_v1',
        calendar=None, calendar_start=None, calendar_end=None, rth_reference_calendar=None,
        adjustment_policy=None, adjust=None,
    )
    cal, slot_meta = _factor_value_calendar(args)
    assert cal.calendar_id == 'XSHG' and len(cal.calendar_hash) == 64
    assert slot_meta['adjustment_policy'] == 'dynamic_pit'
