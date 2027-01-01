"""Spec-First invariant, isolation, and end-to-end tests for ``slots/cn_equity_bars`` (NERE-3301)."""
from __future__ import annotations

import argparse
import ast
from collections.abc import Sequence
from datetime import date, datetime, timezone
from pathlib import Path
import shutil

import duckdb
import numpy as np
import pandas as pd
import pytest

from backtest_and_analysis.evaluation.labels import UnifiedReturnLabeler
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

    from utils.config.schemas.markets import DatasetManifestConfig, MarketDataAccessConfig, MarketSlotConfig, MarketUniversesConfig, load_market_yaml

    MarketDataAccessConfig.model_validate(load_market_yaml(CFG_DIR / 'data_access.yaml'))
    MarketUniversesConfig.model_validate(load_market_yaml(CFG_DIR / 'universes.yaml'))
    DatasetManifestConfig.model_validate(load_market_yaml(CFG_DIR / 'slots' / 'datasets.yaml'))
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
        with pytest.raises(MissingNativeFieldError, match='unqualified_feature_rejected'):
            slot_1d.read_aux_features(grid, features=('pe_ratio',))
        aux_pe = slot_1d.read_aux_features(grid, features=('equity_valuation_1d.pe_ratio',))
        assert len(aux_pe) == len(grid) and aux_pe['equity_valuation_1d.pe_ratio'].eq(12.0).all()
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


# ---------------------------------------------------------------------------
# Gate 1 R1 P0/P1 regression tests (NERE-3301)
# ---------------------------------------------------------------------------
def test_weekly_signal_adjusts_split_inside_week(base_mini_db: Path, base_calendar, tmp_path: Path) -> None:
    inst = '000001.XSHE'
    db = _clone_db(
        base_mini_db, tmp_path / 'weekly_split.duckdb',
        ("UPDATE equity_adjustment_factors_1d SET factor=1 WHERE instrument_id=? "
         "AND trade_date BETWEEN '2026-01-12' AND '2026-01-13'", [inst]),
        ("""UPDATE market_bars_1d SET open=p, high=p, low=p, close=p FROM
         (SELECT timestamp_utc, CASE WHEN CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE)
         < DATE '2026-01-14' THEN 20 ELSE 10 END AS p FROM market_bars_1d
         WHERE instrument_id=?) AS d WHERE market_bars_1d.timestamp_utc=d.timestamp_utc
         AND market_bars_1d.instrument_id=?""", [inst, inst]),
        ("UPDATE market_bars_1w SET open=20, high=20, low=10, close=10 WHERE instrument_id=? "
         "AND CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE)=DATE '2026-01-12'", [inst]),
    )
    kw = dict(start_utc=_utc_dt(date(2026, 1, 12), 0), end_utc=_utc_dt(date(2026, 1, 16), 7))
    with _open_ro(db) as conn:
        feed = build_cn_equity_bars(conn, calendar=base_calendar).bar_feed
        signal = feed.read_signal_bars([inst], '1w', as_of_utc=kw['end_utc'], **kw)
        raw = feed.read_execution_bars([inst], '1w', **kw)
    cols = ['open', 'high', 'low', 'close']
    np.testing.assert_allclose(signal[cols].to_numpy(), [[10, 10, 10, 10]])
    np.testing.assert_allclose(raw[cols].to_numpy(), [[20, 20, 10, 10]])

    # Missing daily bars for a split-inside-week fails closed with MissingNativeFieldError.
    db_missing_1d = _clone_db(
        db, tmp_path / 'weekly_split_no1d.duckdb',
        ("DELETE FROM market_bars_1d WHERE instrument_id=? AND CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE) >= DATE '2026-01-12'", [inst]),
    )
    with _open_ro(db_missing_1d) as conn:
        feed_miss = build_cn_equity_bars(conn, calendar=base_calendar).bar_feed
        with pytest.raises(MissingNativeFieldError):
            feed_miss.read_signal_bars([inst], '1w', as_of_utc=kw['end_utc'], **kw)


def test_split_week_rejects_missing_tradable_day(base_mini_db: Path, base_calendar, tmp_path: Path) -> None:
    inst = '000001.XSHE'
    db = _clone_db(
        base_mini_db, tmp_path / 'split_missing_friday.duckdb',
        ("UPDATE equity_adjustment_factors_1d SET factor=1 WHERE instrument_id=? "
         "AND trade_date BETWEEN '2026-01-12' AND '2026-01-13'", [inst]),
        ("UPDATE market_bars_1w SET close=12 WHERE instrument_id=? "
         "AND CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE)=DATE '2026-01-12'", [inst]),
        ("DELETE FROM market_bars_1d WHERE instrument_id=? "
         "AND CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE)=DATE '2026-01-16'", [inst]),
    )
    start = _utc_dt(date(2026, 1, 12), 0)
    end = _utc_dt(date(2026, 1, 16), 7)
    with _open_ro(db) as conn:
        feed = build_cn_equity_bars(conn, calendar=base_calendar).bar_feed
        with pytest.raises(MissingNativeFieldError, match=r'missing_daily_bars_for_intraweek_split:.*:2026-01-16:2026-01-16'):
            feed.read_signal_bars([inst], '1w', start_utc=start, end_utc=end, as_of_utc=end)

    # Confirmed halted day missing daily bar inside a split week is allowed and aggregates active days.
    db_halted = _clone_db(
        db, tmp_path / 'split_halted_friday.duckdb',
        ("UPDATE equity_daily_limits_and_halt SET paused=TRUE WHERE instrument_id=? AND trade_date=DATE '2026-01-16'", [inst]),
    )
    with _open_ro(db_halted) as conn:
        feed_h = build_cn_equity_bars(conn, calendar=base_calendar).bar_feed
        signal = feed_h.read_signal_bars([inst], '1w', start_utc=start, end_utc=end, as_of_utc=end)
    assert len(signal) == 1 and np.isfinite(signal['close'].iloc[0])


@pytest.mark.parametrize(('halt_days', 'expected'), [
    pytest.param([5], [6, 11, 5, 10, 600, 5200], id='first'),
    pytest.param([8], [5, 11, 4, 10, 600, 4600], id='middle'),
    pytest.param([9], [5, 10, 4, 9, 600, 4400], id='last'),
    pytest.param([5, 6, 8, 9], [np.nan] * 4 + [0, 0], id='all'),
])
def test_split_week_halts(base_mini_db, base_calendar, tmp_path, halt_days, expected):
    """NERE-3795: the short week has a holiday on Jan 7 and a split on Jan 8."""
    inst = '000001.XSHE'
    start, anchor, end = (_utc_dt(date(2026, 1, d), 7) for d in (5, 9, 16))
    cols = ['open', 'high', 'low', 'close', 'volume', 'money']
    db = _clone_db(base_mini_db, tmp_path / 'split_halts.duckdb')
    with duckdb.connect(str(db)) as conn:
        for col in cols[:5]:
            conn.execute(f'ALTER TABLE market_bars_1d ALTER COLUMN {col} DROP NOT NULL')
        conn.execute("UPDATE equity_adjustment_factors_1d SET factor=2 "
                     "WHERE instrument_id=? AND trade_date >= '2026-01-08'", [inst])
        conn.execute("UPDATE equity_daily_limits_and_halt SET paused=TRUE "
                     "WHERE instrument_id=? AND day(trade_date) IN (SELECT unnest(?))", [inst, halt_days])
        # In Friday units, each active day d has OHLC (d, d+2, d-1, d+1) and volume 200.
        conn.execute("""
            UPDATE market_bars_1d b SET open=d*k, high=(d+2)*k, low=(d-1)*k,
                close=(d+1)*k, volume=200/k, money=(d+1)*200
            FROM (SELECT trade_date, day(trade_date) AS d, 2/factor AS k
                  FROM equity_adjustment_factors_1d WHERE instrument_id=?) a
            WHERE b.instrument_id=? AND CAST(timezone('Asia/Shanghai', b.timestamp_utc) AS DATE)=a.trade_date
                AND d<=9
        """, [inst, inst])
        halted = "instrument_id=? AND day(timezone('Asia/Shanghai', timestamp_utc)) IN (SELECT unnest(?))"
        full_halt = len(halt_days) == 4
        conn.execute("UPDATE market_bars_1d SET open=NULL, high=NULL, low=NULL, close=NULL, "
                     "volume=?, money=0, is_complete=? WHERE " + halted,
                     [None if full_halt else 0, full_halt, inst, halt_days])
        feed = build_cn_equity_bars(conn, calendar=base_calendar).bar_feed

        def signal(as_of):
            return feed.read_signal_bars([inst], '1w', start_utc=start, end_utc=end, as_of_utc=as_of)

        bars = signal(end)
        assert bars['timestamp_utc'].tolist() == [anchor, end]
        assert bars['session_id'].tolist() == ['2026-01-09', '2026-01-16']
        assert bars.attrs['calendar_hash'] == base_calendar.calendar_hash
        np.testing.assert_allclose(bars[cols], [expected, [9.8, 10.5, 9.5, 10, 10000, 100000]])
        assert bars['is_complete'].tolist() == [not full_halt, True]
        assert bars['paused'].tolist() == [float(9 in halt_days), 0.0]
        raw = feed.read_execution_bars([inst], '1w', start_utc=start, end_utc=end)
        assert raw.loc[0, 'close'] == 20 and raw.loc[0, 'is_complete']
        conn.execute("DELETE FROM market_bars_1d WHERE " + halted, [inst, halt_days])
        pd.testing.assert_frame_equal(signal(end), bars)

        prefix = signal(anchor)
        pd.testing.assert_frame_equal(prefix, bars.iloc[:1])
        conn.execute("UPDATE market_bars_1w SET close=1e6 WHERE timestamp_utc>?", [anchor])
        conn.execute("UPDATE equity_adjustment_factors_1d SET factor=100 WHERE trade_date>'2026-01-09'")
        pd.testing.assert_frame_equal(signal(anchor), prefix)
        if not full_halt:
            for k in (0.01, 3.7, 100.0):
                conn.execute("UPDATE market_bars_1d SET open=open*?, high=high*?, low=low*?, "
                             "close=close*?, volume=volume/? WHERE instrument_id=?", [k] * 5 + [inst])
                scaled = signal(anchor)
                np.testing.assert_allclose(scaled[cols], prefix[cols] * [k, k, k, k, 1/k, 1])
                prefix = scaled
            conn.execute("UPDATE market_bars_1d SET is_complete=FALSE WHERE instrument_id=?", [inst])
            assert not signal(anchor).loc[0, 'is_complete']


@pytest.mark.parametrize('absent', [False, True])
def test_full_halt_with_constant_factor(base_mini_db, base_calendar, tmp_path, absent):
    """NERE-3826: the native weekly quote must not survive a confirmed full halt."""
    inst = '000001.XSHE'
    start, anchor, end = map(pd.Timestamp, ('2026-01-05 01:30Z', '2026-01-09 07:00Z', '2026-01-16 07:00Z'))
    db = _clone_db(base_mini_db, tmp_path / 'halt.duckdb')
    with duckdb.connect(str(db)) as conn:
        conn.execute('UPDATE equity_adjustment_factors_1d SET factor=1 WHERE instrument_id=?', [inst])
        conn.execute("UPDATE equity_daily_limits_and_halt SET paused=TRUE "
                     "WHERE instrument_id=? AND trade_date<='2026-01-09'", [inst])
        if absent:
            sql = 'DELETE FROM market_bars_1d'
        else:
            for col in ('open', 'high', 'low', 'close'):
                conn.execute(f'ALTER TABLE market_bars_1d ALTER COLUMN {col} DROP NOT NULL')
            sql = 'UPDATE market_bars_1d SET open=NULL, high=NULL, low=NULL, close=NULL, volume=0, money=0'
        conn.execute(sql + ' WHERE instrument_id=? AND timestamp_utc<=?', [inst, anchor])
        feed = build_cn_equity_bars(conn, calendar=base_calendar).bar_feed
        kw = dict(start_utc=start, end_utc=anchor)
        prefix = feed.read_signal_bars([inst], '1w', as_of_utc=anchor, **kw)
        row = prefix.iloc[0]
        assert row.timestamp_utc == anchor and row[['open', 'high', 'low', 'close']].isna().all()
        assert row.volume == row.money == 0 and row.paused == 1 and not row.is_complete
        raw = feed.read_execution_bars([inst], '1w', **kw)
        assert raw.loc[0, 'close'] == 20 and raw.loc[0, 'is_complete']

        conn.execute('UPDATE market_bars_1w SET close=1e6 WHERE timestamp_utc>?', [anchor])
        bars = feed.read_signal_bars([inst], '1w', start_utc=start, end_utc=end, as_of_utc=end)
        pd.testing.assert_frame_equal(bars.iloc[:1], prefix)
        assert bars.timestamp_utc.tolist() == [anchor, end]
        assert bars.loc[1, 'close'] == 1e6 and bars.loc[1, 'paused'] == 0 and bars.loc[1, 'is_complete']

        # A missing status is not evidence that the entire week was halted.
        conn.execute("DELETE FROM equity_daily_limits_and_halt WHERE instrument_id=? AND trade_date='2026-01-06'", [inst])
        partial = feed.read_signal_bars([inst], '1w', as_of_utc=anchor, **kw)
        assert partial.loc[0, 'close'] == 20 and partial.loc[0, 'is_complete']


@pytest.mark.parametrize(('full_halt', 'volume'), [(False, None), (True, None), (False, 0)])
def test_split_week_halt_placeholder_without_factor(base_mini_db, tmp_path, full_halt, volume):
    inst = '000001.XSHE'
    days = [5, 6, 8, 9] if full_halt else [6]
    start, end = pd.Timestamp('2026-01-05 01:30Z'), pd.Timestamp('2026-01-09 07:00Z')
    db = _clone_db(base_mini_db, tmp_path / 'halt_missing_factor.duckdb')
    with duckdb.connect(str(db)) as conn:
        for col in ('open', 'high', 'low', 'close', 'volume'):
            conn.execute(f'ALTER TABLE market_bars_1d ALTER COLUMN {col} DROP NOT NULL')
        conn.execute("UPDATE equity_adjustment_factors_1d SET factor=2 WHERE instrument_id=? AND trade_date >= '2026-01-08'", [inst])
        conn.execute("DELETE FROM equity_adjustment_factors_1d WHERE instrument_id=? AND trade_date='2026-01-06'", [inst])
        conn.execute("UPDATE equity_daily_limits_and_halt SET paused=TRUE WHERE instrument_id=? AND day(trade_date) IN (SELECT unnest(?))", [inst, days])
        halted = "instrument_id=? AND day(timezone('Asia/Shanghai', timestamp_utc)) IN (SELECT unnest(?))"
        conn.execute("UPDATE market_bars_1d SET open=NULL,high=NULL,low=NULL,close=NULL,volume=?,money=0 WHERE " + halted, [volume, inst, days])
        feed = build_cn_equity_bars(conn).bar_feed
        kw = dict(start_utc=start, end_utc=end, as_of_utc=end)
        conn.execute('BEGIN')
        conn.execute('DELETE FROM market_bars_1d WHERE ' + halted, [inst, days])
        absent = feed.read_signal_bars([inst], '1w', **kw)
        assert absent.loc[0, 'timestamp_utc'] == end
        conn.execute('ROLLBACK')
        pd.testing.assert_frame_equal(feed.read_signal_bars([inst], '1w', **kw), absent)
        conn.execute("UPDATE equity_daily_limits_and_halt SET paused=FALSE WHERE instrument_id=? AND trade_date='2026-01-06'", [inst])
        with pytest.raises(NativeSchemaError, match=NATIVE_FACTOR_INVALID):
            feed.read_signal_bars([inst], '1w', **kw)


def test_all_halted_split_week_without_anchor_factor(base_mini_db, tmp_path):
    inst = '000001.XSHE'
    start, end = pd.Timestamp('2026-01-05 01:30Z'), pd.Timestamp('2026-01-09 07:00Z')
    db = _clone_db(base_mini_db, tmp_path / 'halt_week_missing_factor.duckdb')
    with duckdb.connect(str(db)) as conn:
        for col in ('open', 'high', 'low', 'close', 'volume'):
            conn.execute(f'ALTER TABLE market_bars_1w ALTER COLUMN {col} DROP NOT NULL')
        conn.execute("UPDATE market_bars_1w SET open=NULL,high=NULL,low=NULL,close=NULL,volume=NULL,money=0 WHERE instrument_id=? AND timestamp_utc<=?", [inst, end])
        conn.execute("DELETE FROM market_bars_1d WHERE instrument_id=? AND timestamp_utc<=?", [inst, end])
        conn.execute("UPDATE equity_daily_limits_and_halt SET paused=TRUE,pre_close=NULL,high_limit=NULL,low_limit=NULL WHERE instrument_id=? AND trade_date<='2026-01-09'", [inst])
        conn.execute("UPDATE equity_adjustment_factors_1d SET factor=2 WHERE instrument_id=? AND trade_date='2026-01-08'", [inst])
        conn.execute("DELETE FROM equity_adjustment_factors_1d WHERE instrument_id=? AND trade_date='2026-01-09'", [inst])
        feed = build_cn_equity_bars(conn).bar_feed
        raw = feed.read_execution_bars([inst], '1w', start_utc=start, end_utc=end)
        assert raw.loc[0, 'timestamp_utc'] == end and pd.isna(raw.loc[0, 'factor'])
        bars = feed.read_signal_bars([inst], '1w', start_utc=start, end_utc=end, as_of_utc=end)
        row = bars.iloc[0]
        assert row['timestamp_utc'] == end and row[['open', 'high', 'low', 'close']].isna().all()
        assert row['volume'] == row['money'] == 0 and row['paused'] and not row['is_complete']
        assert pd.isna(row['factor']) and bars.columns.equals(raw.columns)
        replay = feed.adjust_signal_bars(raw.assign(frequency='1w'), as_of_utc=end)
        pd.testing.assert_frame_equal(replay.drop(columns='frequency'), bars)


def test_incomplete_native_bar_is_not_a_label_endpoint(base_mini_db: Path, tmp_path: Path) -> None:
    inst = '000001.XSHE'
    db = _clone_db(base_mini_db, tmp_path / 'incomplete.duckdb', (
        "UPDATE market_bars_1d SET is_complete=FALSE WHERE instrument_id=? "
        "AND CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE)=DATE '2026-01-08'", [inst],
    ))
    with _open_ro(db) as conn:
        slot = build_slot_from_config(daily_slot_config(), connection=conn)
        labels = UnifiedReturnLabeler.from_slot(slot).label(
            [inst], '1d', start_date='2026-01-05', end_date='2026-01-09',
            horizons=[1], entry_offset_bars=0,
        )
    row = labels.loc[labels.signal_session_id.eq('2026-01-08')].iloc[0]
    assert (row.status, row.exclusion_reason) == ('excluded', 'missing_bar')


def test_none_adjustment_keeps_signal_prices_raw(base_mini_db: Path, base_calendar) -> None:
    inst = ['000001.XSHE']
    kw = dict(start_utc=_utc_dt(date(2026, 1, 5), 0), end_utc=_utc_dt(date(2026, 1, 16), 7))
    with _open_ro(base_mini_db) as conn:
        slot = build_cn_equity_bars(conn, adjustment='none', calendar=base_calendar)
        feed = slot.bar_feed
        signal = feed.read_signal_view(inst, '1d', as_of_utc=kw['end_utc'], **kw)
        raw = feed.read_execution_bars(inst, '1d', **kw)
    assert signal.scale is PriceScale.RAW
    assert feed.uses_factor_adjusted_pricing is False
    pd.testing.assert_series_equal(signal.frame.close, raw.close)


@pytest.mark.parametrize(('field', 'table', 'ddl'), [
    ('board', 'ref_security_master', 'ALTER TABLE ref_security_master DROP COLUMN board'),
    ('sw_l1_code', 'equity_industry_membership_1d', 'DROP TABLE equity_industry_membership_1d'),
])
def test_requested_tier1_field_fails_structurally(base_mini_db: Path, base_calendar, tmp_path: Path, field: str, table: str, ddl: str) -> None:
    db = _clone_db(base_mini_db, tmp_path / f'missing_{field}.duckdb', (ddl, []))
    definition = UniverseDefinition((UniverseFilter(field, '==', 'main'),))
    with _open_ro(db) as conn:
        u = build_cn_equity_bars(conn, calendar=base_calendar, universes={'probe': definition}).universe
        with pytest.raises(MissingNativeFieldError) as err:
            u.resolve_universe('probe', as_of_utc=_utc_dt(date(2026, 1, 9), 1, 30))
    assert (err.value.table, err.value.field) == (table, field)

    # sort_by='index_code' fails structurally instead of raising raw KeyError.
    with _open_ro(base_mini_db) as conn:
        u2 = build_cn_equity_bars(conn, calendar=base_calendar, universes={'bad_sort': UniverseDefinition((), sort_by='index_code')}).universe
        with pytest.raises(MissingNativeFieldError) as err2:
            u2.resolve_universe('bad_sort', as_of_utc=_utc_dt(date(2026, 1, 9), 1, 30))
    assert err2.value.field == 'index_code'


@pytest.mark.parametrize(('vals', 'op', 'arg', 'expected'), [
    ((1, 2, 3, 4), 'percentile_between', (20, 80), ['000002.XSHE', '600000.XSHG']),
    ((1, 2, 2, 4), 'percentile_between', (20, 80), ['000002.XSHE', '600000.XSHG']),
    ((1, 2, 3, 4), 'percentile_bottom', 50, ['000001.XSHE', '000002.XSHE']),
    ((1, 2, 3, 4), 'percentile_top', 50, ['600000.XSHG', '600001.XSHG']),
])
def test_value_percentile_uses_value_thresholds(base_mini_db: Path, base_calendar, tmp_path: Path, vals: tuple[int, ...], op: str, arg: object, expected: list[str]) -> None:
    db = _clone_db(base_mini_db, tmp_path / f'pct_{op}_{vals}.duckdb', (
        f"UPDATE equity_valuation_1d SET market_cap=CASE instrument_id "
        f"WHEN '000001.XSHE' THEN {vals[0]} WHEN '000002.XSHE' THEN {vals[1]} "
        f"WHEN '600000.XSHG' THEN {vals[2]} ELSE {vals[3]} END", [],
    ))
    d = UniverseDefinition((UniverseFilter('market_cap', op, arg),))
    with _open_ro(db) as conn:
        u = build_cn_equity_bars(conn, calendar=base_calendar, universes={'size': d}).universe
        actual = u.resolve_universe('size', as_of_utc=_utc_dt(date(2026, 1, 9), 1, 30))
    assert actual == expected


def test_native_prefix_matches_physically_truncated_db(base_mini_db: Path, base_calendar, tmp_path: Path) -> None:
    cut = date(2026, 1, 9)
    tables = ('equity_st_status_1d', 'equity_daily_limits_and_halt', 'equity_adjustment_factors_1d')
    sqls: list[tuple[str, list[object]]] = [(f'DELETE FROM {table} WHERE trade_date > ?', [cut]) for table in tables]
    sqls.append(("DELETE FROM market_bars_1d WHERE CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE)>?", [cut]))
    db = _clone_db(base_mini_db, tmp_path / 'prefix.duckdb', *sqls)
    with _open_ro(base_mini_db) as full, _open_ro(db) as prefix:
        a, b = build_cn_equity_bars(full, calendar=base_calendar), build_cn_equity_bars(prefix, calendar=base_calendar)
        for day in (d for d in OPEN_DAYS if d <= cut):
            at = _utc_dt(day, 1, 30)
            left = a.universe.resolve_universe('all_a', as_of_utc=at)
            assert left == b.universe.resolve_universe('all_a', as_of_utc=at)
        end = _utc_dt(cut, 7)
        kw = dict(start_utc=_utc_dt(OPEN_DAYS[0], 0), end_utc=end, as_of_utc=end)
        args = (['000001.XSHE', '600000.XSHG'], '1d')
        pd.testing.assert_frame_equal(a.bar_feed.read_signal_bars(*args, **kw), b.bar_feed.read_signal_bars(*args, **kw))


def test_tradable_reentry_bar_keys_match_sessions(base_mini_db: Path, base_calendar) -> None:
    inst = '000002.XSHE'
    days = [date(2026, 1, n) for n in (13, 14, 15, 16)]
    kw = dict(start_utc=_utc_dt(days[0], 0), end_utc=_utc_dt(days[-1], 7))
    with _open_ro(base_mini_db) as conn:
        slot = build_cn_equity_bars(conn, calendar=base_calendar)
        bars = slot.bar_feed.read_execution_bars([inst], '5min', **kw)
        members = {d.isoformat() for d in days if inst in slot.universe.resolve_universe('all_a', as_of_utc=_utc_dt(d, 1, 30))}
    expected = pd.date_range(_utc_dt(days[-1], 1, 30), periods=24, freq='5min').append(
        pd.date_range(_utc_dt(days[-1], 5), periods=24, freq='5min'))
    selected = bars[bars.session_id.isin(members)]
    assert members == {'2026-01-16'}
    assert set(bars.session_id) == {'2026-01-13', '2026-01-16'}
    observed = pd.DatetimeIndex(selected.timestamp_utc).as_unit('ns')
    assert observed.equals(expected.as_unit('ns'))


# ---------------------------------------------------------------------------
# NERE-3302 (AK-3b-2a): PIT manifest, AuxFeatures, Microstructure, cache deps
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('slot_id', ['cn_equity_bars', 'cn_equity_bars_1d', 'cn_equity_bars_5min'])
def test_datasets_manifest_resolution_for_1d_and_5m_instances(slot_id: str) -> None:
    from utils.slots.datasets import resolve_slot_dataset_manifest

    manifest = resolve_slot_dataset_manifest(slot_id, repo_root=ROOT)
    assert manifest.slot_id == 'cn_equity_bars'
    assert manifest.resolve_clock('equity_valuation_1d').kind == 'session_close'
    assert manifest.resolve_clock('fundamental_income_events').kind == 'published'
    assert manifest.resolve_clock('equity_st_status_1d').kind == 'effective'
    assert manifest.resolve_clock('flow.equity_money_flow_1d').kind == 'session_close'
    assert manifest.resolve_clock('corp.dividend_events').kind == 'published'
    assert manifest.resolve_clock('alt.news_events').kind == 'published'


def test_i1_pit_financial_revisions_announced_at_utc_and_future_shock(base_mini_db: Path, base_calendar, tmp_path: Path) -> None:
    from utils.slots.pit_manifest import compute_pit_available_at_utc, deduplicate_pit_revisions, restore_pit_report_history

    # Date-precision pub_date = 2026-01-08 -> next-day 00:00 CST (2026-01-08 16:00 UTC); announced_at_utc takes precedence.
    avail = compute_pit_available_at_utc(
        pd.Series([date(2026, 1, 8), date(2026, 1, 8)]),
        clock_kind='published',
        precise_utc=pd.Series([pd.NaT, pd.Timestamp('2026-01-08T02:00:00Z')]),
    )
    assert avail.iloc[0] == pd.Timestamp('2026-01-08T16:00:00Z')
    assert avail.iloc[1] == pd.Timestamp('2026-01-08T02:00:00Z')

    # Deterministic tie-breaking for same-instant multi-record revisions.
    ties = pd.DataFrame({
        'instrument_id': ['000001.XSHE', '000001.XSHE'],
        'report_date': [date(2025, 9, 30), date(2025, 9, 30)],
        'available_at_utc': [pd.Timestamp('2026-01-08T16:00:00Z')] * 2,
        'data_version': ['v2', 'v1'],
        'net_profit': [99.0, 10.0],
    })
    assert deduplicate_pit_revisions(ties, key_columns=('instrument_id', 'report_date'), revision_columns=('data_version',))['net_profit'].iloc[0] == 99.0

    # Multi-period revision restoration on mini-DB:
    # Q3 2025 initial=7.5 (pub 2025-10-28); revised=9.0 (pub 2026-01-08 -> visible 2026-01-09 00:00 CST);
    # FY 2025=13.0 (pub 2026-01-13 -> visible 2026-01-14 00:00 CST).
    def _q3_and_fy(df: pd.DataFrame) -> dict[str, float]:
        return {pd.Timestamp(r).strftime('%Y-%m-%d'): float(v) for r, v in zip(df['report_date'], df['net_profit'])}

    with _open_ro(base_mini_db) as conn:
        slot = build_cn_equity_bars(conn, calendar=base_calendar)
        ev_d1 = slot.aux_features.read_pit_financial_events('fundamental_income_events', ['000001.XSHE'], ['net_profit'], as_of_utc=_utc_dt(date(2026, 1, 8), 7, 0))
        ev_d2 = slot.aux_features.read_pit_financial_events('fundamental_income_events', ['000001.XSHE'], ['net_profit'], as_of_utc=_utc_dt(date(2026, 1, 9), 1, 30))
        ev_d3 = slot.aux_features.read_pit_financial_events('fundamental_income_events', ['000001.XSHE'], ['net_profit'], as_of_utc=_utc_dt(date(2026, 1, 13), 7, 0))
        ev_d4 = slot.aux_features.read_pit_financial_events('fundamental_income_events', ['000001.XSHE'], ['net_profit'], as_of_utc=_utc_dt(date(2026, 1, 14), 1, 30))

        assert _q3_and_fy(ev_d1)['2025-09-30'] == pytest.approx(7.5) and '2025-12-31' not in _q3_and_fy(ev_d1)
        assert _q3_and_fy(ev_d2)['2025-09-30'] == pytest.approx(9.0) and '2025-12-31' not in _q3_and_fy(ev_d2)
        assert _q3_and_fy(ev_d3)['2025-09-30'] == pytest.approx(9.0) and '2025-12-31' not in _q3_and_fy(ev_d3)
        assert _q3_and_fy(ev_d4)['2025-12-31'] == pytest.approx(13.0)

        # Declarative aux_features read on session_close valuation + PIT financial history.
        grid = base_calendar.bar_grid('1d', '2026-01-05', '2026-01-09').assign(instrument_id='000001.XSHE')
        aux_clean = slot.aux_features.read_aux_features(grid, features=['equity_valuation_1d.market_cap', 'fundamental_income_events.net_profit'])
        assert len(aux_clean) == 4 and aux_clean['equity_valuation_1d.market_cap'].notna().all()
        assert aux_clean['fundamental_income_events.net_profit'].iloc[2] == pytest.approx(7.5)  # 2026-01-08: pre-revision
        assert aux_clean['fundamental_income_events.net_profit'].iloc[3] == pytest.approx(9.0)  # 2026-01-09: revised visible
        full_events = slot.aux_features.read_pit_financial_events('fundamental_income_events', ['000001.XSHE'], ['net_profit'], as_of_utc=_utc_dt(date(2026, 1, 16), 7, 0), deduplicate=False)

    # Future shock after T1=2026-01-09 must not alter t <= T1 financial or aux prefix.
    shocked_db = _clone_db(
        base_mini_db, tmp_path / 'fin_future_shock.duckdb',
        ("INSERT INTO main.fundamental_income_events(instrument_id, report_date, pub_date, net_profit) VALUES ('000001.XSHE', DATE '2025-09-30', DATE '2026-01-12', 999999.0)", []),
    )
    with _open_ro(shocked_db) as cs:
        s_shock = build_cn_equity_bars(cs, calendar=base_calendar)
        aux_shock = s_shock.aux_features.read_aux_features(grid, features=['equity_valuation_1d.market_cap', 'fundamental_income_events.net_profit'])
        shock_events = s_shock.aux_features.read_pit_financial_events('fundamental_income_events', ['000001.XSHE'], ['net_profit'], as_of_utc=_utc_dt(date(2026, 1, 16), 7, 0), deduplicate=False)
    pd.testing.assert_frame_equal(aux_clean, aux_shock)
    for cutoff in (_utc_dt(date(2026, 1, 8), 7, 0), _utc_dt(date(2026, 1, 9), 7, 0)):
        pd.testing.assert_frame_equal(
            restore_pit_report_history(full_events, as_of_utc=cutoff),
            restore_pit_report_history(shock_events, as_of_utc=cutoff),
        )


def test_microstructure_capabilities_limits_t_plus_1_and_scale_guard(base_mini_db: Path, base_calendar) -> None:
    from utils.price_adjustment import ExecutionView, PriceScaleError

    with _open_ro(base_mini_db) as conn:
        slot = build_cn_equity_bars(conn, calendar=base_calendar, commission_bps=1.5, sell_tax_bps=5.0)
        ms = slot.microstructure
        assert ms.enforces_t_plus_one is True and ms.t_plus_days == 1
        assert ms.enforces_price_limits is True and ms.enforces_halt_filter is True and ms.enforces_st_filter is True
        assert ms.default_lot_size == 100 and ms.allow_short is False
        assert ms.execution_profile.commission_bps == 1.5 and ms.execution_profile.sell_tax_bps == 5.0

        raw_bars = slot.bar_feed.read_execution_bars(['000001.XSHE'], '1d', start_utc=_utc_dt(date(2026, 1, 5), 0), end_utc=_utc_dt(date(2026, 1, 16), 7))
        raw_sig = slot.bar_feed.read_raw_signal_bars(['000001.XSHE'], '1d', start_utc=_utc_dt(date(2026, 1, 5), 0), end_utc=_utc_dt(date(2026, 1, 16), 7), as_of_utc=_utc_dt(date(2026, 1, 16), 7))
        assert resolve_price_scale(raw_sig) is PriceScale.RAW
        assert slot.bar_feed.supports_raw_plus_dynamic_pit is False
        assert build_cn_equity_bars(conn, calendar=base_calendar, frequency='1d').bar_feed.supports_raw_plus_dynamic_pit is True
        assert build_cn_equity_bars(conn, calendar=base_calendar, frequency='1w').bar_feed.supports_raw_plus_dynamic_pit is False
        sig_view = slot.bar_feed.read_signal_view(['000001.XSHE'], '1d', start_utc=_utc_dt(date(2026, 1, 5), 0), end_utc=_utc_dt(date(2026, 1, 16), 7), as_of_utc=_utc_dt(date(2026, 1, 16), 7))
        with pytest.raises(PriceScaleError):
            ms.tradability_mask(sig_view, instrument_id='000001.XSHE')
        with pytest.raises(PriceScaleError):
            ms.tradability_mask(sig_view.frame, instrument_id='000001.XSHE')

        # Raw ExecutionView passes normal bars, blocks high-limit buy, low-limit sell, and T+1 same-day sell.
        sample = raw_bars.iloc[:3].copy()
        sample['side'] = ['buy', 'sell', 'sell']
        sample['entry_session_id'] = [None, sample['session_id'].iloc[1], sample['session_id'].iloc[0]]
        mask = ms.tradability_mask(ExecutionView(sample, PriceScale.RAW), instrument_id='000001.XSHE')
        assert list(mask) == [True, False, True]

        hit_hi = raw_bars.iloc[:1].copy()
        hit_hi['raw_close'] = hit_hi['high_limit']
        hit_hi['side'] = 'buy'
        assert bool(ms.tradability_mask(hit_hi, instrument_id='000001.XSHE').iloc[0]) is False
        hit_hi['side'] = 'sell'
        assert bool(ms.tradability_mask(hit_hi, instrument_id='000001.XSHE').iloc[0]) is True

        # ST on 2026-01-13 blocks buy/untyped, allows sell (consistent with daily_tradability_table).
        st_bar = slot.bar_feed.read_execution_bars(['000002.XSHE'], '1d', start_utc=_utc_dt(date(2026, 1, 13), 0), end_utc=_utc_dt(date(2026, 1, 13), 7))
        st_bar_buy = st_bar.assign(side='buy')
        st_bar_sell = st_bar.assign(side='sell')
        assert bool(ms.tradability_mask(ExecutionView(st_bar_buy, PriceScale.RAW), instrument_id='000002.XSHE').iloc[0]) is False
        assert bool(ms.tradability_mask(ExecutionView(st_bar_sell, PriceScale.RAW), instrument_id='000002.XSHE').iloc[0]) is True

        tbl = ms.daily_tradability_table(['2026-01-13', '2026-01-14', '2026-01-16'], ['000001.XSHE', '000002.XSHE'], execution_price_field='close')
        assert bool(tbl['buy_ok'][0, 1]) is False and bool(tbl['sell_ok'][0, 1]) is True  # ST on 2026-01-13: cannot buy, can sell
        assert bool(tbl['buy_ok'][1, 1]) is False and bool(tbl['sell_ok'][1, 1]) is False  # halted on 2026-01-14
        assert bool(tbl['buy_ok'][2, 1]) is True and bool(tbl['sell_ok'][2, 1]) is True  # resumed on 2026-01-16

        # I4 open-visible PIT period pool resolution excludes ST on 2026-01-13 and re-admits on 2026-01-16.
        pools_first = slot.universe.resolve_period_pools('2026-01-13', '2026-01-16', universe_id='all_a', schedule={'unit': 'week', 'session': 1, 'boundary': 'query_window', 'include_previous': False})
        pools_last = slot.universe.resolve_period_pools('2026-01-13', '2026-01-16', universe_id='all_a', schedule={'unit': 'week', 'session': -1, 'boundary': 'query_window', 'include_previous': False})
        assert '000002.XSHE' not in pools_first['2026-01-13'] and '000002.XSHE' in pools_last['2026-01-16']


def test_cache_source_and_manifest_hash_invalidation(base_mini_db: Path, base_calendar, tmp_path: Path) -> None:
    from dataclasses import replace
    from slots.cn_equity_bars.aux_features import CnEquityAuxFeatures
    from utils.factor_base import FactorBase

    class _ProbeFactor(FactorBase):
        DATA_FREQUENCY = '1d'
        def _get_cache_inputs(self) -> dict[str, object]:
            return {'probe': 'ak3b2a'}
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data[['timestamp_utc', 'instrument_id']].assign(factor_value=0.0)

    for rel in ('../slots/cn_equity_bars/aux_features.py', '../slots/cn_equity_bars/microstructure.py', 'slots/pit_manifest.py', 'slots/datasets.py'):
        assert rel in READER_SOURCE_DEPENDENCIES

    cfg_1d = load_slot_config(CFG_DIR / 'slots' / '01_daily.yaml')
    insts = ['000001.XSHE', '600000.XSHG']
    with _open_ro(base_mini_db) as conn:
        slot = build_slot_from_config(cfg_1d, connection=conn)
        raw = slot.bar_feed.read_signal_bars(insts, '1d', start_utc=_utc_dt(date(2026, 1, 5), 0), end_utc=_utc_dt(date(2026, 1, 16), 7), as_of_utc=_utc_dt(date(2026, 1, 16), 7))

        def _key_for(bound_slot):
            f = _ProbeFactor(None, 'cache_probe', '2026-01-05', '2026-01-16', stock_pool=insts, slot=bound_slot, data_frequency='1d', analysis_mode='cross_sectional', cache_dir=str(tmp_path / 'cache'))
            return f._get_cache_key(raw)

        k_base = _key_for(slot)
        assert k_base is not None and k_base.startswith('factor-v5-')
        # 1. Mutating slot_config_hash invalidates cache key.
        assert _key_for(replace(slot, slot_config_hash='0' * 64)) != k_base
        # 2. Mutating profile_hash (db_id change) invalidates cache key.
        alt_profile = make_cn_equity_bars_profile(db_id='cn_equity_jq_20y_v2')
        assert _key_for(replace(slot, market_db_profile=alt_profile, slot_data_fingerprint=None)) != k_base
        # 3. Mutating aux manifest (datasets.yaml) invalidates cache key via aux_manifest_hash.
        alt_manifest = replace(slot.aux_features.manifest, prefix_rules={})
        alt_aux = CnEquityAuxFeatures(conn, slot.calendar, manifest=alt_manifest)
        assert _key_for(replace(slot, aux_features=alt_aux)) != k_base


# ---------------------------------------------------------------------------
# Gate 1 R1 P0/P1 regression tests (NERE-3302 / AK-3b-2a)
# ---------------------------------------------------------------------------
def test_aux_revision_is_independent_of_projection(base_mini_db: Path, tmp_path: Path) -> None:
    db = _clone_db(base_mini_db, tmp_path / 'revisions.duckdb')
    with duckdb.connect(str(db)) as conn:
        conn.execute('ALTER TABLE fundamental_income_events ADD COLUMN announced_at_utc TIMESTAMPTZ')
        for value, version in [(90, 'v2'), (70, 'v1')]:
            conn.execute(
                """INSERT INTO fundamental_income_events
                   (instrument_id, report_date, pub_date, net_profit, data_version, announced_at_utc)
                   VALUES ('000001.XSHE','2025-09-30','2026-01-08',?,?,'2026-01-08 02:00:00+00')""",
                [value, version],
            )
    with _open_ro(db) as conn:
        slot = build_cn_equity_bars(conn)
        day = '2026-01-08'
        grid = slot.calendar.bar_grid('1d', day, day).assign(instrument_id='000001.XSHE')
        profit, version = ['fundamental_income_events.' + f for f in ('net_profit', 'data_version')]
        plain = slot.read_aux_features(grid, features=[profit])
        both = slot.read_aux_features(grid, features=[profit, version])
        assert plain['available_at_utc'].iloc[0] == pd.Timestamp('2026-01-08T02:00Z')
        assert plain[profit].iloc[0] == both[profit].iloc[0] == 90
        assert both[version].iloc[0] == 'v2'

    # Conflicting values on identical full revision key fail closed deterministically.
    conflict_db = _clone_db(db, tmp_path / 'rev_conflict.duckdb', (
        """INSERT INTO fundamental_income_events
           (instrument_id, report_date, pub_date, net_profit, data_version, announced_at_utc)
           VALUES ('000001.XSHE','2025-09-30','2026-01-08',999,'v2','2026-01-08 02:00:00+00')""", [],
    ))
    with _open_ro(conflict_db) as conn:
        slot_c = build_cn_equity_bars(conn)
        grid = slot_c.calendar.bar_grid('1d', '2026-01-08', '2026-01-08').assign(instrument_id='000001.XSHE')
        with pytest.raises(ValueError, match='Ambiguous PIT revision'):
            slot_c.read_aux_features(grid, features=['fundamental_income_events.net_profit'])


def test_intraday_mask_ignores_future_daily_close(base_mini_db: Path, tmp_path: Path) -> None:
    day, inst = '2026-01-08', '000001.XSHE'
    db = _clone_db(base_mini_db, tmp_path / 'future_close.duckdb', (
        """UPDATE market_bars_1d SET close=1000 WHERE instrument_id=?
           AND CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE)=?""", [inst, day],
    ))
    with _open_ro(base_mini_db) as clean, _open_ro(db) as shocked:
        a, b = build_cn_equity_bars(clean), build_cn_equity_bars(shocked)
        grid = a.calendar.bar_grid('5min', day, day).iloc[:1].assign(instrument_id=inst, side='buy')
        assert a.microstructure.tradability_mask(grid, instrument_id=inst).tolist() == (
            b.microstructure.tradability_mask(grid, instrument_id=inst).tolist()
        ) == [True]


def test_adjusted_execution_price_is_rejected(base_mini_db: Path) -> None:
    from utils.price_adjustment import PriceScaleError, tag_price_scale

    day, inst = '2026-01-08', '000001.XSHE'
    with _open_ro(base_mini_db) as conn:
        slot = build_cn_equity_bars(conn)
        grid = slot.calendar.bar_grid('5min', day, day).iloc[:1].assign(
            instrument_id=inst, side='buy', execution_price=1.0,
        )
        with pytest.raises(PriceScaleError):
            slot.microstructure.tradability_mask(tag_price_scale(grid, PriceScale.BACKWARD_PIT), instrument_id=inst)


@pytest.mark.parametrize('mode', ['missing_row', 'null_value'])
def test_missing_daily_st_is_not_known_non_st(base_mini_db: Path, tmp_path: Path, mode: str) -> None:
    day, inst = '2026-01-13', '000002.XSHE'
    sql = (
        ('DELETE FROM equity_st_status_1d WHERE instrument_id=? AND trade_date=?', [inst, day])
        if mode == 'missing_row'
        else ('UPDATE equity_st_status_1d SET is_st=NULL WHERE instrument_id=? AND trade_date=?', [inst, day])
    )
    db = _clone_db(base_mini_db, tmp_path / f'st_{mode}.duckdb', sql)
    with _open_ro(db) as conn:
        slot = build_cn_equity_bars(conn)
        grid = slot.calendar.bar_grid('5min', day, day).iloc[:1].assign(instrument_id=inst, side='buy')
        ms = slot.microstructure
        assert ms.is_st_on(day, inst) is None
        assert ms.tradability_mask(grid, instrument_id=inst).tolist() == [False]
        assert ms.daily_tradability_table([day], [inst])['buy_ok'].tolist() == [[False]]
        feature = 'equity_st_status_1d.is_st'
        assert slot.read_aux_features(grid, features=[feature])[feature].dropna().empty


def test_st_out_of_coverage_fails_structurally(base_mini_db: Path, tmp_path: Path) -> None:
    day, inst = '2026-01-13', '000001.XSHE'
    db = _clone_db(base_mini_db, tmp_path / 'st_ooc.duckdb', (
        "DELETE FROM equity_st_status_1d WHERE trade_date > DATE '2026-01-12'", [],
    ))
    with _open_ro(db) as conn:
        slot = build_cn_equity_bars(conn)
        grid = slot.calendar.bar_grid('5min', day, day).iloc[:1].assign(instrument_id=inst, side='buy')
        with pytest.raises(MissingNativeFieldError) as e1:
            slot.microstructure.tradability_mask(grid, instrument_id=inst)
        assert e1.value.table == 'equity_st_status_1d' and 'out_of_coverage' in e1.value.reason
        with pytest.raises(MissingNativeFieldError) as e2:
            slot.microstructure.daily_tradability_table([day], [inst])
        assert e2.value.table == 'equity_st_status_1d'
        with pytest.raises(MissingNativeFieldError) as e3:
            slot.read_aux_features(grid, features=['equity_st_status_1d.is_st'])
        assert e3.value.table == 'equity_st_status_1d'


@pytest.mark.parametrize('declared_freq', [None, '1d'])
def test_weekly_replay_keeps_split_reaggregation(base_mini_db: Path, tmp_path: Path, declared_freq: str | None) -> None:
    from utils.factor_base import FactorBase

    class HighFactor(FactorBase):
        def calculate_factor(self, data):
            return data[['instrument_id', 'timestamp_utc']].assign(factor_value=data['high'])

    inst = '000001.XSHE'
    db = _clone_db(base_mini_db, tmp_path / f'weekly_replay_{declared_freq}.duckdb', (
        """UPDATE equity_adjustment_factors_1d SET factor=1 WHERE instrument_id=?
           AND trade_date BETWEEN '2026-01-12' AND '2026-01-13'""", [inst],
    ), (
        """UPDATE market_bars_1d SET high=CASE
           WHEN CAST(timezone('Asia/Shanghai',timestamp_utc) AS DATE)<'2026-01-14' THEN 20 ELSE 10 END
           WHERE instrument_id=?""", [inst],
    ), (
        """UPDATE market_bars_1w SET high=20 WHERE instrument_id=?
           AND CAST(timezone('Asia/Shanghai',timestamp_utc) AS DATE)='2026-01-12'""", [inst],
    ))
    with _open_ro(db) as conn:
        factor = HighFactor(None, 'weekly_high', '2026-01-05', '2026-01-16',
                            stock_pool=[inst], slot=build_cn_equity_bars(conn, frequency=declared_freq), data_frequency='1w',
                            analysis_mode='time_series', slot_execution_mode='pit_replay', pit_enabled=True,
                            cache_dir=str(tmp_path / f'cache_{declared_freq}'))
        assert factor.get_factor_values(force_recalculate=True)[inst].iloc[-1] == 10


def test_first_intraday_grid_can_read_prior_session_valuation(base_mini_db: Path) -> None:
    day, inst = '2026-01-08', '000001.XSHE'
    feature = 'equity_valuation_1d.market_cap'
    with _open_ro(base_mini_db) as conn:
        full = build_cn_equity_bars(conn)
        narrow = build_cn_equity_bars(conn, start=day)
        grid = full.calendar.bar_grid('5min', day, day).iloc[:1].assign(instrument_id=inst)
        actual = narrow.read_aux_features(grid, features=[feature])
        assert actual[feature].tolist() == [101.0]
        assert actual['available_at_utc'].tolist() == [pd.Timestamp('2026-01-06T07:00Z')]


def test_batch_null_paused_is_unknown(base_mini_db: Path, tmp_path: Path) -> None:
    day, inst = '2026-01-13', '000001.XSHE'
    db = _clone_db(base_mini_db, tmp_path / 'unknown_pause.duckdb', (
        'UPDATE equity_daily_limits_and_halt SET paused=NULL WHERE instrument_id=? AND trade_date=?',
        [inst, day],
    ))
    with _open_ro(db) as conn:
        table = build_cn_equity_bars(conn).microstructure.daily_tradability_table([day], [inst])
        assert table['limits_ok'].tolist() == [[True]]
        assert table['buy_ok'].tolist() == [[False]]
        assert table['paused_known'].tolist() == [[False]]


# ---------------------------------------------------------------------------
# Gate 1 R2 P0/P1 regression tests (Leader-frozen R3 convergence contract)
# ---------------------------------------------------------------------------
def test_open_mask_ignores_later_close_in_same_bar(base_mini_db: Path, tmp_path: Path) -> None:
    day, inst = '2026-01-08', '000001.XSHE'
    opened = pd.Timestamp(day + 'T01:30:00Z')
    db = _clone_db(base_mini_db, tmp_path / 'minute_future.duckdb', (
        'UPDATE market_bars_5min SET high=1000, close=1000 WHERE instrument_id=? AND timestamp_utc=?',
        [inst, opened],
    ))
    with _open_ro(base_mini_db) as clean, _open_ro(db) as shocked:
        a, b = build_cn_equity_bars(clean), build_cn_equity_bars(shocked)
        grid = a.calendar.bar_grid('5min', day, day).iloc[:1].assign(
            instrument_id=inst, side='buy', execution_price_field='open',
            bar_frequency='5min', bar_timestamp_utc=opened,
        )
        assert a.microstructure.tradability_mask(grid, instrument_id=inst).tolist() == (
            b.microstructure.tradability_mask(grid, instrument_id=inst).tolist()
        ) == [True]


def test_explicit_raw_close_is_usable_on_mixed_scale_frame(base_mini_db: Path) -> None:
    from utils.price_adjustment import tag_price_scale

    day, inst = '2026-01-08', '000001.XSHE'
    with _open_ro(base_mini_db) as conn:
        slot = build_cn_equity_bars(conn)
        grid = slot.calendar.bar_grid('5min', day, day).iloc[:1].assign(
            instrument_id=inst, side='buy', close=1000.0, raw_close=20.0,
        )
        tag_price_scale(grid, PriceScale.BACKWARD_PIT)
        assert slot.microstructure.tradability_mask(grid, instrument_id=inst).tolist() == [True]


def test_daily_st_aux_with_no_observations_for_symbol(base_mini_db: Path, tmp_path: Path) -> None:
    day, inst = '2026-01-13', '000002.XSHE'
    db = _clone_db(base_mini_db, tmp_path / 'no_symbol_st.duckdb', (
        'DELETE FROM equity_st_status_1d WHERE instrument_id=?', [inst],
    ))
    with _open_ro(db) as conn:
        slot = build_cn_equity_bars(conn)
        grid = slot.calendar.bar_grid('5min', day, day).iloc[:1].assign(instrument_id=inst)
        out = slot.read_aux_features(grid, features=['equity_st_status_1d.is_st'])
        assert out.empty and str(out['available_at_utc'].dtype) == 'datetime64[ns, UTC]'


def test_valuation_outside_verified_calendar_is_empty(base_mini_db: Path, tmp_path: Path) -> None:
    day, inst = '2026-01-08', '000001.XSHE'
    db = _clone_db(base_mini_db, tmp_path / 'old_valuation.duckdb', (
        "DELETE FROM equity_valuation_1d WHERE instrument_id=? AND trade_date<>'2026-01-05'", [inst],
    ), (
        "UPDATE equity_valuation_1d SET trade_date='2026-01-02' WHERE instrument_id=?", [inst],
    ))
    with _open_ro(db) as conn:
        slot = build_cn_equity_bars(conn, start=day)
        grid = slot.calendar.bar_grid('5min', day, day).iloc[:1].assign(instrument_id=inst)
        out = slot.read_aux_features(grid, features=['equity_valuation_1d.market_cap'])
        assert out.empty and str(out['available_at_utc'].dtype) == 'datetime64[ns, UTC]'


@pytest.mark.parametrize('freq', ['5min', '1d'])
def test_raw_grid_lookup_preserves_repeated_index_labels(base_mini_db: Path, freq: str) -> None:
    inst = '000001.XSHE'
    with _open_ro(base_mini_db) as conn:
        slot = build_cn_equity_bars(conn)
        raw_grid = (
            slot.calendar.bar_grid('5min', '2026-01-08', '2026-01-08').iloc[:2]
            if freq == '5min'
            else slot.calendar.bar_grid('1d', '2026-01-08', '2026-01-09').iloc[:2]
        )
        grid = raw_grid.assign(instrument_id=inst, side='buy').set_axis([7, 7])
        mask = slot.microstructure.tradability_mask(grid, instrument_id=inst)
        assert mask.index.equals(grid.index)
        assert mask.tolist() == [True, True]


# ---------------------------------------------------------------------------
# NERE-3344 (AK-3b-2b): TTM, native panel_ops, replay/cache fixes, 3 examples E2E
# ---------------------------------------------------------------------------
def test_i1_fundamental_ttm_revisions_fy_switch_and_future_shock(base_mini_db: Path, base_calendar, tmp_path: Path) -> None:
    from factors._shared.fundamental_ttm import compute_pit_ttm_as_of, compute_pit_ttm_panel

    # Q3 2025 initial=7.5 (pub 2025-10-28) -> TTM=10.5; revised=9.0 (pub 2026-01-08 -> visible 2026-01-09 00:00 CST) -> TTM=12.0;
    # FY 2025=13.0 (pub 2026-01-13 -> visible 2026-01-14 00:00 CST) -> TTM=13.0.
    with _open_ro(base_mini_db) as conn:
        slot = build_cn_equity_bars(conn, calendar=base_calendar)
        ev_d1 = slot.aux_features.read_pit_financial_events('fundamental_income_events', ['000001.XSHE'], ['net_profit'], as_of_utc=_utc_dt(date(2026, 1, 8), 7, 0))
        ev_d2 = slot.aux_features.read_pit_financial_events('fundamental_income_events', ['000001.XSHE'], ['net_profit'], as_of_utc=_utc_dt(date(2026, 1, 9), 1, 30))
        ev_d3 = slot.aux_features.read_pit_financial_events('fundamental_income_events', ['000001.XSHE'], ['net_profit'], as_of_utc=_utc_dt(date(2026, 1, 13), 7, 0))
        ev_d4 = slot.aux_features.read_pit_financial_events('fundamental_income_events', ['000001.XSHE'], ['net_profit'], as_of_utc=_utc_dt(date(2026, 1, 14), 1, 30))

        assert compute_pit_ttm_as_of(ev_d1, value_col='net_profit', as_of_utc=_utc_dt(date(2026, 1, 8), 7, 0))['000001.XSHE'] == pytest.approx(10.5)
        assert compute_pit_ttm_as_of(ev_d2, value_col='net_profit', as_of_utc=_utc_dt(date(2026, 1, 9), 1, 30))['000001.XSHE'] == pytest.approx(12.0)
        assert compute_pit_ttm_as_of(ev_d3, value_col='net_profit', as_of_utc=_utc_dt(date(2026, 1, 13), 7, 0))['000001.XSHE'] == pytest.approx(12.0)
        assert compute_pit_ttm_as_of(ev_d4, value_col='net_profit', as_of_utc=_utc_dt(date(2026, 1, 14), 1, 30))['000001.XSHE'] == pytest.approx(13.0)
        assert compute_pit_ttm_as_of(ev_d2, value_col='net_profit', as_of_utc=_utc_dt(date(2026, 1, 9), 1, 30), period_kind='point')['000001.XSHE'] == pytest.approx(9.0)
        full_events = slot.aux_features.read_pit_financial_events('fundamental_income_events', ['000001.XSHE'], ['net_profit'], as_of_utc=_utc_dt(date(2026, 1, 16), 7, 0), deduplicate=False)

    # Future shock after T1=2026-01-09 does not alter t <= T1 TTM prefix.
    shocked_db = _clone_db(
        base_mini_db, tmp_path / 'ttm_future_shock.duckdb',
        ("INSERT INTO main.fundamental_income_events(instrument_id, report_date, pub_date, net_profit) VALUES ('000001.XSHE', DATE '2025-09-30', DATE '2026-01-12', 999999.0)", []),
    )
    t1_days = [pd.Timestamp(d) for d in OPEN_DAYS if d <= date(2026, 1, 9)]
    with _open_ro(shocked_db) as cs:
        s_shock = build_cn_equity_bars(cs, calendar=base_calendar)
        shock_events = s_shock.aux_features.read_pit_financial_events('fundamental_income_events', ['000001.XSHE'], ['net_profit'], as_of_utc=_utc_dt(date(2026, 1, 16), 7, 0), deduplicate=False)
    p_clean = compute_pit_ttm_panel(full_events, dates=t1_days, instruments=['000001.XSHE'], value_col='net_profit', calendar=base_calendar)
    p_shock = compute_pit_ttm_panel(shock_events, dates=t1_days, instruments=['000001.XSHE'], value_col='net_profit', calendar=base_calendar)
    pd.testing.assert_frame_equal(p_clean, p_shock)
    assert list(p_clean['000001.XSHE']) == pytest.approx([10.5, 10.5, 10.5, 12.0])

    # Fail-closed validation on invalid period_kind and naive as_of_utc.
    with pytest.raises(ValueError, match='period_kind'):
        compute_pit_ttm_panel(pd.DataFrame(), dates=[], instruments=[], value_col='net_profit', period_kind='bad')
    with pytest.raises(ValueError, match='timezone-aware'):
        compute_pit_ttm_as_of(pd.DataFrame(), value_col='net_profit', as_of_utc=pd.Timestamp('2026-01-08'))


def test_i1_prefetched_pit_replay_slices_pit_financial_events_per_cutoff(base_mini_db: Path) -> None:
    from utils.factor_base import FactorBase

    class _PitEventMaxFactor(FactorBase):
        DATA_FREQUENCY = '1d'
        OUTPUT_FREQUENCY = '1d'
        PIT_FINANCIAL_TABLES = (('fundamental_income_events', ('net_profit',)),)

        def _get_cache_inputs(self) -> dict[str, object]:
            return {'probe': 'pit_event_slice'}

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ev = (getattr(self, '_slot_pit_financial_events', None) or {}).get('fundamental_income_events', pd.DataFrame())
            max_np = float(ev['net_profit'].max()) if not ev.empty else float('nan')
            return data[['timestamp_utc', 'instrument_id']].assign(factor_value=max_np)

    cfg_1d = load_slot_config(CFG_DIR / 'slots' / '01_daily.yaml')
    with _open_ro(base_mini_db) as conn:
        slot = build_slot_from_config(cfg_1d, connection=conn)
        factor = _PitEventMaxFactor(
            None, 'pit_ev_probe', '2026-01-08', '2026-01-16', stock_pool=['000001.XSHE'],
            slot=slot, data_frequency='1d', output_frequency='1d',
            analysis_mode='cross_sectional', slot_execution_mode='pit_replay',
        )
        vals = factor.get_factor_values()
    by_day = {ts.tz_convert('Asia/Shanghai').date(): float(v) for ts, v in vals['000001.XSHE'].items()}
    # 2026-01-08 sees pre-revision max (FY2024=10.0, Q3 2025=7.5 -> 10.0); 2026-01-14 sees FY2025=13.0.
    assert by_day[date(2026, 1, 8)] == pytest.approx(10.0)
    assert by_day[date(2026, 1, 13)] == pytest.approx(10.0)
    assert by_day[date(2026, 1, 14)] == pytest.approx(13.0)


@pytest.fixture(scope='module')
def base_example_outputs(base_mini_db: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    from examples.cn_equity_bars import NativeDailyMomentumFactor, NativeIntradayVwapGapFactor

    insts = ['000001.XSHE', '000002.XSHE', '600000.XSHG', '600001.XSHG']
    cfg_1d = load_slot_config(CFG_DIR / 'slots' / '01_daily.yaml')
    cfg_5m = load_slot_config(CFG_DIR / 'slots' / '02_5min.yaml')
    with _open_ro(base_mini_db) as c0:
        s0_1d, s0_5m = build_slot_from_config(cfg_1d, connection=c0), build_slot_from_config(cfg_5m, connection=c0)
        v0_1d = NativeDailyMomentumFactor(None, 'm0', '2026-01-08', '2026-01-16', stock_pool=insts, slot=s0_1d, data_frequency='1d', output_frequency='1d', analysis_mode='cross_sectional', slot_execution_mode='pit_replay').get_factor_values()
        v0_5m = NativeIntradayVwapGapFactor(None, 'v0', '2026-01-13', '2026-01-16', stock_pool=insts, slot=s0_5m, data_frequency='5min', output_frequency='1d', analysis_mode='cross_sectional', slot_execution_mode='pit_replay').get_factor_values()
    return v0_1d, v0_5m


def test_i4_example_factors_gap_preservation_and_reentry(base_mini_db: Path, base_example_outputs: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    from examples.cn_equity_bars import NativeDailyMomentumFactor

    v0_1d, v0_5m = base_example_outputs
    cfg_1d = load_slot_config(CFG_DIR / 'slots' / '01_daily.yaml')
    dyn_pools = {
        '2026-01-08': ['000001.XSHE', '600000.XSHG', '600001.XSHG'],
        '2026-01-09': ['000001.XSHE', '000002.XSHE', '600000.XSHG', '600001.XSHG'],
        '2026-01-13': ['000001.XSHE', '600000.XSHG', '600001.XSHG'],
        '2026-01-16': ['000001.XSHE', '000002.XSHE', '600000.XSHG', '600001.XSHG'],
    }
    with _open_ro(base_mini_db) as c0:
        s0_1d = build_slot_from_config(cfg_1d, connection=c0)
        v_dyn = NativeDailyMomentumFactor(
            None, 'm_dyn', '2026-01-08', '2026-01-16', use_dynamic_pool=True, monthly_stock_pools=dyn_pools,
            slot=s0_1d, data_frequency='1d', output_frequency='1d', analysis_mode='cross_sectional', slot_execution_mode='pit_replay',
        ).get_factor_values()

    # I4 gap preservation: 000002.XSHE is halted on 2026-01-14..15 -> 2-session shift on 2026-01-16 must stay NaN (not stitch 2026-01-13).
    reentry_ts = [ts for ts in v0_1d.index if ts.tz_convert('Asia/Shanghai').date() == date(2026, 1, 16)][0]
    assert pd.isna(v0_1d.loc[reentry_ts, '000002.XSHE']) and np.isfinite(v0_1d.loc[reentry_ts, '000001.XSHE'])
    assert pd.isna(v_dyn.loc[reentry_ts, '000002.XSHE']) and np.isfinite(v_dyn.loc[reentry_ts, '000001.XSHE'])
    # I2 & I4: only declared open sessions emitted; 000002.XSHE is NaN on halted days and finite on re-entry 2026-01-16.
    assert {ts.date() for ts in v0_5m.index} == {date(2026, 1, 13), date(2026, 1, 14), date(2026, 1, 15), date(2026, 1, 16)}
    assert pd.isna(v0_5m.loc[pd.Timestamp('2026-01-14'), '000002.XSHE']) and np.isfinite(v0_5m.loc[pd.Timestamp('2026-01-16'), '000002.XSHE'])


@pytest.mark.parametrize('scale_k', [0.05, 7.3])
def test_i7_example_factors_scale_invariance(base_mini_db: Path, base_example_outputs: tuple[pd.DataFrame, pd.DataFrame], tmp_path: Path, scale_k: float) -> None:
    from examples.cn_equity_bars import NativeDailyMomentumFactor, NativeIntradayVwapGapFactor

    v0_1d, v0_5m = base_example_outputs
    insts = ['000001.XSHE', '000002.XSHE', '600000.XSHG', '600001.XSHG']
    cfg_1d = load_slot_config(CFG_DIR / 'slots' / '01_daily.yaml')
    cfg_5m = load_slot_config(CFG_DIR / 'slots' / '02_5min.yaml')
    scaled_db = _clone_db(
        base_mini_db, tmp_path / f'ex_scaled_{scale_k}.duckdb',
        ('UPDATE main.market_bars_1d SET open=open*?, high=high*?, low=low*?, close=close*?, volume=volume/?', [scale_k, scale_k, scale_k, scale_k, scale_k]),
        ('UPDATE main.market_bars_5min SET open=open*?, high=high*?, low=low*?, close=close*?, volume=volume/?', [scale_k, scale_k, scale_k, scale_k, scale_k]),
    )
    with _open_ro(scaled_db) as c1:
        s1_1d, s1_5m = build_slot_from_config(cfg_1d, connection=c1), build_slot_from_config(cfg_5m, connection=c1)
        v1_1d = NativeDailyMomentumFactor(None, 'm1', '2026-01-08', '2026-01-16', stock_pool=insts, slot=s1_1d, data_frequency='1d', output_frequency='1d', analysis_mode='cross_sectional', slot_execution_mode='pit_replay').get_factor_values()
        v1_5m = NativeIntradayVwapGapFactor(None, 'v1', '2026-01-13', '2026-01-16', stock_pool=insts, slot=s1_5m, data_frequency='5min', output_frequency='1d', analysis_mode='cross_sectional', slot_execution_mode='pit_replay').get_factor_values()
    pd.testing.assert_frame_equal(v0_1d, v1_1d, rtol=1e-10, atol=1e-12)
    pd.testing.assert_frame_equal(v0_5m, v1_5m, rtol=1e-10, atol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize(('factor_rel', 'slot_yaml_name'), [
    ('examples/cn_equity_bars/daily_momentum.py', '01_daily.yaml'),
    ('examples/cn_equity_bars/intraday_5m_to_daily.py', '02_5min.yaml'),
    ('examples/cn_equity_bars/valuation_fundamental_ttm.py', '01_daily.yaml'),
])
def test_p0_3_e2e_materialize_and_verify_causality_for_three_examples(
    base_mini_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    factor_rel: str, slot_yaml_name: str,
) -> None:
    import json
    import run_analysis_main
    from tools.agent_harness import cli as harness_cli, runner as harness_runner
    from utils.factor_core.slot_binding import uses_legacy_panel_adapter
    from utils.market_factor import MarketFactorValueStore

    monkeypatch.setenv('QUANT_DATA_BINDINGS', json.dumps({'market_dbs': {'cn_equity_jq_20y_v1': str(base_mini_db)}}))
    slot_yaml = CFG_DIR / 'slots' / slot_yaml_name
    slot_cli_arg = f'config/markets/cn_equity_bars_v1/slots/{slot_yaml_name}' if slot_yaml_name == '01_daily.yaml' else str(slot_yaml)
    factor_file = ROOT / factor_rel
    store_dir = tmp_path / 'factor_values_store'
    results_db = tmp_path / 'results.duckdb'
    cfg_path = tmp_path / 'cs_materialize.json'
    win_start = '2026-01-13' if slot_yaml_name == '02_5min.yaml' else '2026-01-08'
    cfg_path.write_text(json.dumps({
        'analysis_mode': 'cross_sectional',
        'analysis_period': {
            'start_date': win_start,
            'end_date': '2026-01-16',
        },
        'dynamic_pools': {
            'all_a': {
                'enabled': True,
                'rebalance_schedule': 'weekly',
                'filters': [
                    {'field': 'paused', 'operator': '==', 'value': 0},
                    {'field': 'is_st', 'operator': '==', 'value': 0},
                ],
            }
        },
        'results_database': {
            'db_backend': 'duckdb',
            'duckdb_path': str(results_db),
            'factor_values_store': str(store_dir),
        },
    }), encoding='utf-8')

    # Execute run_analysis_main.cli_main in-process to keep each unit test < 2s while exercising full CLI wiring.
    def _inprocess_run_subprocess(
        *, action, output_dir, run_id, command, timeout_sec, started_at, artifacts, json_out, success_metrics_builder,
    ):
        argv = command[2:]
        try:
            run_analysis_main.cli_main(argv)
            rc = 0
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else (0 if exc.code is None else 1)
        if rc != 0:
            return harness_runner._complete_result(
                harness_runner._failure_result(
                    action=action, mode='subprocess', output_dir=output_dir, run_id=run_id,
                    command=command, started_at=started_at, reason='command_failed',
                    exit_code=rc, metrics={'subprocess_exit_code': rc}, artifacts=artifacts,
                ), json_out=json_out,
            )
        metrics = success_metrics_builder('', '')
        return harness_runner._complete_result(
            harness_runner._success_result(
                action=action, mode='subprocess', output_dir=output_dir, run_id=run_id,
                command=command, started_at=started_at, metrics=metrics, artifacts=artifacts,
            ), json_out=json_out,
        )

    monkeypatch.setattr(harness_runner, '_run_subprocess', _inprocess_run_subprocess)
    code_mat = harness_cli.main([
        'single-factor-analysis',
        '--config', str(cfg_path),
        '--factor', str(factor_file),
        '--analysis-mode', 'cross_sectional',
        '--slot', slot_cli_arg,
        '--market-db', 'cn_equity_jq_20y_v1',
        '--materialize-only',
        '--output-root', str(tmp_path / 'out_mat'),
    ])
    mat_payload = json.loads(capsys.readouterr().out)
    assert code_mat == 0 and mat_payload['ok'] is True, mat_payload

    # Stage 2: verify-factor-causality on the exact same (slot, market_db, factor, window).
    code_gate = harness_cli.main([
        'verify-factor-causality',
        '--factor', str(factor_file),
        '--analysis-mode', 'cross_sectional',
        '--slot', slot_cli_arg,
        '--market-db', 'cn_equity_jq_20y_v1',
        '--instruments', '000001.XSHE,000002.XSHE,600000.XSHG,600001.XSHG',
        '--start-date', win_start,
        '--end-date', '2026-01-16',
        '--n-truncations', '1',
        '--n-pit-samples', '1',
        '--output-root', str(tmp_path / 'out_gate'),
    ])
    gate_payload = json.loads(capsys.readouterr().out)
    assert code_gate == 0 and gate_payload['ok'] is True, gate_payload
    assert gate_payload['metrics']['causal_gate']['ok'] is True

    # Both stages bind identical native cn_equity_bars identity and canonical frequencies.
    mat_m, gate_m = mat_payload['metrics'], gate_payload['metrics']
    for key in ('provider', 'slot_id', 'profile_hash', 'slot_config_hash', 'calendar_id', 'calendar_hash', 'frequency', 'output_frequency'):
        assert mat_m[key] is not None and mat_m[key] == gate_m[key], f'{key} mismatch: {mat_m[key]} vs {gate_m[key]}'
    assert mat_m['provider'] == 'cn_equity_bars' and mat_m['calendar_id'] == 'XSHG'
    with _open_ro(base_mini_db) as conn:
        assert uses_legacy_panel_adapter(build_slot_from_config(slot_yaml, connection=conn)) is False
    identities = MarketFactorValueStore(store_dir).list_identities()
    assert len(identities) == 1 and identities['slot_id'].iloc[0] == gate_m['slot_id']
    assert identities['frequency'].iloc[0] == gate_m['frequency']
    assert identities['output_frequency'].iloc[0] == gate_m['output_frequency']


def test_p0_3_lookahead_factor_rejected_by_verify_factor_causality(
    base_mini_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    import json
    from tools.agent_harness import cli as harness_cli

    leaky_path = tmp_path / 'leaky_future_factor.py'
    leaky_path.write_text(
        'import pandas as pd\n'
        'from utils.factor_base import FactorBase\n'
        'class LeakyFutureFactor(FactorBase):\n'
        '    DATA_FREQUENCY = "1d"\n'
        '    CAUSAL_VECTORIZED = True\n'
        '    def _get_cache_inputs(self):\n'
        '        return {}\n'
        '    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:\n'
        '        work = data.sort_values(["instrument_id", "timestamp_utc"]).copy()\n'
        '        work["factor_value"] = work.groupby("instrument_id")["close"].shift(-1) / work["close"] - 1.0\n'
        '        return work[["timestamp_utc", "instrument_id", "factor_value"]]\n',
        encoding='utf-8',
    )
    monkeypatch.setenv('QUANT_DATA_BINDINGS', json.dumps({'market_dbs': {'cn_equity_jq_20y_v1': str(base_mini_db)}}))
    code = harness_cli.main([
        'verify-factor-causality',
        '--factor', str(leaky_path),
        '--analysis-mode', 'cross_sectional',
        '--slot', str(CFG_DIR / 'slots' / '01_daily.yaml'),
        '--market-db', 'cn_equity_jq_20y_v1',
        '--instruments', '000001.XSHE,000002.XSHE,600000.XSHG,600001.XSHG',
        '--start-date', '2026-01-05',
        '--end-date', '2026-01-16',
        '--output-root', str(tmp_path / 'out_leaky'),
    ])
    payload = json.loads(capsys.readouterr().out)
    assert code == 4 and payload['ok'] is False
    assert payload['metrics']['causal_gate']['ok'] is False


def test_p0_4_example_cache_disk_hit_and_invalidation(
    base_mini_db: Path, base_calendar, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace
    from examples.cn_equity_bars import NativeDailyMomentumFactor, NativeEarningsYieldTTMFactor
    from slots.cn_equity_bars.aux_features import CnEquityAuxFeatures

    cfg_1d = load_slot_config(CFG_DIR / 'slots' / '01_daily.yaml')
    insts = ['000001.XSHE', '600000.XSHG']
    cache_dir = tmp_path / 'disk_cache'
    with _open_ro(base_mini_db) as conn:
        slot = build_slot_from_config(cfg_1d, connection=conn)
        # Verify _metadata_for ISO-serializes InstrumentSpec dates so disk cache writes & hits.
        f1 = NativeDailyMomentumFactor(None, 'm_cache', '2026-01-13', '2026-01-16', stock_pool=insts, slot=slot, data_frequency='1d', output_frequency='1d', analysis_mode='cross_sectional', slot_execution_mode='pit_replay', cache_dir=str(cache_dir))
        v1 = f1.get_factor_values()
        cache_files = list(cache_dir.rglob('*.parquet'))
        assert len(cache_files) >= 1, 'Disk cache must be written (not silently disabled by date serialization)'
        v2 = f1.get_factor_values()
        pd.testing.assert_frame_equal(v1, v2)

        raw = slot.bar_feed.read_signal_bars(insts, '1d', start_utc=_utc_dt(date(2026, 1, 5), 0), end_utc=_utc_dt(date(2026, 1, 16), 7), as_of_utc=_utc_dt(date(2026, 1, 16), 7))

        def _key_for(bound_slot):
            f = NativeEarningsYieldTTMFactor(None, 'ep_cache', '2026-01-05', '2026-01-16', stock_pool=insts, slot=bound_slot, data_frequency='1d', analysis_mode='cross_sectional', cache_dir=str(cache_dir))
            return f._get_cache_key(raw)

        k_base = _key_for(slot)
        assert k_base is not None and k_base.startswith('factor-v5-')
        # Mutating reader source (slots/cn_equity_bars/feed.py) invalidates the real calculation cache key.
        feed = (ROOT / 'slots/cn_equity_bars/feed.py').resolve()
        read_bytes = Path.read_bytes
        with monkeypatch.context() as mp:
            def read_changed_source(path):
                data = read_bytes(path)
                return data + b'\n# cache invalidation probe\n' if path.resolve() == feed else data
            mp.setattr(Path, 'read_bytes', read_changed_source)
            changed = _key_for(slot)
            assert changed is not None and changed != k_base
        assert _key_for(replace(slot, slot_config_hash='0' * 64)) != k_base
        alt_profile = make_cn_equity_bars_profile(db_id='cn_equity_jq_20y_v2')
        assert _key_for(replace(slot, market_db_profile=alt_profile, slot_data_fingerprint=None)) != k_base
        alt_aux = CnEquityAuxFeatures(conn, slot.calendar, manifest=replace(slot.aux_features.manifest, prefix_rules={}))
        assert _key_for(replace(slot, aux_features=alt_aux)) != k_base

        # Mutating PIT financial events invalidates NativeEarningsYieldTTMFactor cache key.
        f_ep = NativeEarningsYieldTTMFactor(None, 'ep_cache', '2026-01-05', '2026-01-16', stock_pool=insts, slot=slot, data_frequency='1d', analysis_mode='cross_sectional', cache_dir=str(cache_dir))
        f_ep._slot_pit_financial_events = {'fundamental_income_events': pd.DataFrame({'net_profit': [10.0]})}
        k_ev1 = f_ep._get_cache_key(raw)
        f_ep._slot_pit_financial_events = {'fundamental_income_events': pd.DataFrame({'net_profit': [99.0]})}
        k_ev2 = f_ep._get_cache_key(raw)
        assert k_ev1 != k_ev2


# ---------------------------------------------------------------------------
# Gate 1 R1 P0/P1 regression tests (NERE-3344 / AK-3b-2b)
# ---------------------------------------------------------------------------
def test_native_momentum_reentry_and_materialize_union(base_mini_db: Path) -> None:
    from examples.cn_equity_bars import NativeDailyMomentumFactor

    a, b = '000001.XSHE', '600000.XSHG'
    pools = {'2026-01-05': [a, b], '2026-01-06': [b], '2026-01-08': [a, b]}
    with _open_ro(base_mini_db) as conn:
        slot = build_slot_from_config(CFG_DIR / 'slots/01_daily.yaml', connection=conn)
        opts = dict(slot=slot, data_frequency='1d', output_frequency='1d',
                    analysis_mode='cross_sectional', slot_execution_mode='pit_replay')
        factor = NativeDailyMomentumFactor(
            None, 'dynamic', '2026-01-05', '2026-01-09',
            use_dynamic_pool=True, monthly_stock_pools=pools, **opts)
        fixed = NativeDailyMomentumFactor(
            None, 'fixed', '2026-01-05', '2026-01-09', stock_pool=[a, b], **opts)
        filtered = factor.get_factor_values()
        union = factor.get_factor_values_unfiltered_chunked(0)
        expected = fixed.get_factor_values()
    reentry = pd.Timestamp('2026-01-08 07:00Z')
    assert pd.isna(filtered.loc[reentry, a])
    assert np.isfinite(expected.iloc[-1][a])
    pd.testing.assert_frame_equal(union.sort_index(axis=1), expected.sort_index(axis=1))


def test_native_rollup_retains_intraday_grid(base_mini_db: Path) -> None:
    from examples.cn_equity_bars import NativeIntradayVwapGapFactor

    with _open_ro(base_mini_db) as conn:
        slot = build_slot_from_config(CFG_DIR / 'slots/02_5min.yaml', connection=conn)
        factor = NativeIntradayVwapGapFactor(
            None, 'vwap', '2026-01-05', '2026-01-08', stock_pool=['000001.XSHE'],
            slot=slot, data_frequency='5min', output_frequency='1d',
            analysis_mode='cross_sectional', slot_execution_mode='pit_replay')
        values = factor.get_factor_values()
        counts = factor.market_bar_grid.groupby('session_id').size().to_dict()
    assert values.index.strftime('%Y-%m-%d').tolist() == ['2026-01-05', '2026-01-06', '2026-01-08']
    assert counts == {day: 48 for day in values.index.strftime('%Y-%m-%d')}


def test_static_native_factors_receive_declared_slot(base_mini_db: Path) -> None:
    from run_analysis_main import _load_static_factors

    with _open_ro(base_mini_db) as conn:
        slot = build_slot_from_config(CFG_DIR / 'slots/01_daily.yaml', connection=conn)
        cfg = dict(
            _slot=slot, analysis_mode='cross_sectional',
            factor_file=str(ROOT / 'examples/cn_equity_bars/daily_momentum.py'),
            start_date='2026-01-05', end_date='2026-01-09', code_list=['000001.XSHE'],
        )
        _, factors, _ = _load_static_factors(cfg, conn, {'errors': []}, lambda *_: {})
        assert len(factors) == 1
        assert factors[0].slot is slot
        assert factors[0].analysis_mode == 'cross_sectional'


def test_native_cs_routing_reads_nested_analysis_mode() -> None:
    from argparse import Namespace
    from tools.agent_harness.handlers.analysis import _is_native_cs_slot_request

    args = Namespace(analysis_mode=None, bars_csv=None, market_db='cn_equity_jq_20y_v1',
                     slot='config/markets/cn_equity_bars_v1/slots/01_daily.yaml',
                     materialize_only=True)
    assert _is_native_cs_slot_request(args, {
        'analysis_settings': {'analysis_mode': 'cross_sectional'},
    })


def test_rollup_factor_raw_bar_fetch_preserves_unique_keys(base_mini_db: Path) -> None:
    from examples.cn_equity_bars import NativeIntradayVwapGapFactor

    with _open_ro(base_mini_db) as conn:
        slot = build_slot_from_config(CFG_DIR / 'slots/02_5min.yaml', connection=conn)
        factor = NativeIntradayVwapGapFactor(
            None, 'vwap', '2026-01-05', '2026-01-05', stock_pool=['000001.XSHE'],
            slot=slot, data_frequency='5min', output_frequency='1d',
            analysis_mode='cross_sectional', slot_execution_mode='pit_replay',
        )
        grid = factor._fetch_market_bars()
    assert (len(grid), grid.duplicated(['instrument_id', 'timestamp_utc']).sum()) == (48, 0)


# ---------------------------------------------------------------------------
# Gate 2 verdict regression tests (NERE-3351: CB-2, CB-3, CB-4, CB-5, CB-6)
# ---------------------------------------------------------------------------
def test_g2_cb3_future_delist_date_prefix_invariance_and_rejection(base_mini_db: Path, tmp_path: Path) -> None:
    db_future = _clone_db(
        base_mini_db, tmp_path / 'future_delist.duckdb',
        ("UPDATE main.ref_security_master SET delist_date = ? WHERE instrument_id = ?", [date(2026, 1, 16), '000001.XSHE']),
    )
    with _open_ro(base_mini_db) as c0, _open_ro(db_future) as c1:
        s0, s1 = build_cn_equity_bars(c0), build_cn_equity_bars(c1)
        # Future delist_date does not perturb earlier historical open-visible period pools (I1).
        assert s0.universe.resolve_period_pools('2026-01-05', '2026-01-09', universe_id='all_a', rebalance_schedule='weekly') == (
            s1.universe.resolve_period_pools('2026-01-05', '2026-01-09', universe_id='all_a', rebalance_schedule='weekly')
        )
        assert s0.universe.resolve_period_pools('2026-01-05', '2026-01-09', sort_by='market_cap', max_stocks=2, rebalance_schedule='weekly') == (
            s1.universe.resolve_period_pools('2026-01-05', '2026-01-09', sort_by='market_cap', max_stocks=2, rebalance_schedule='weekly')
        )
        # On delist_date itself, the delisted instrument is excluded (delist_date > as_of_date).
        assert '000001.XSHE' not in s1.universe.resolve_universe('all_a', as_of_utc=_utc_dt(date(2026, 1, 16), 1, 30))
        # Direct user sort_by/filter on delist_date is rejected fail-closed (no announcement clock).
        with pytest.raises(MissingNativeFieldError, match='future_lookahead_unsupported'):
            s1.universe.resolve_period_pools('2026-01-05', '2026-01-09', sort_by='delist_date', max_stocks=1, rebalance_schedule='weekly')
        with pytest.raises(MissingNativeFieldError, match='future_lookahead_unsupported'):
            s1.universe.resolve_period_pools(
                '2026-01-05', '2026-01-09',
                filters=(UniverseFilter('delist_date', '>', '2026-01-10'),),
                rebalance_schedule='weekly',
            )


def test_g2_cb4_calendar_missing_row_rejected_while_closed_flag_allowed(base_mini_db: Path, tmp_path: Path) -> None:
    db_gap = _clone_db(
        base_mini_db, tmp_path / 'calendar_gap.duckdb',
        ('DELETE FROM main.ref_trading_calendar WHERE trade_date = ?', [date(2026, 1, 8)]),
    )
    with _open_ro(db_gap) as conn, pytest.raises(NativeSchemaError, match='CALENDAR_INVALID'):
        build_cn_equity_bars(conn)

    db_closed = _clone_db(
        base_mini_db, tmp_path / 'calendar_closed.duckdb',
        ('UPDATE main.ref_trading_calendar SET is_open = FALSE WHERE trade_date = ?', [date(2026, 1, 8)]),
    )
    with _open_ro(db_closed) as conn:
        slot = build_cn_equity_bars(conn)
        session_dates = {d.date() for d in slot.calendar.sessions()}
        assert date(2026, 1, 8) not in session_dates
        assert date(2026, 1, 6) in session_dates and date(2026, 1, 9) in session_dates


def test_g2_cb2_frequency_mismatch_and_non_materialize_preflight_rejected(
    base_mini_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    import json
    import run_analysis_main
    from tools.agent_harness import cli as harness_cli

    monkeypatch.setenv('QUANT_DATA_BINDINGS', json.dumps({'market_dbs': {'cn_equity_jq_20y_v1': str(base_mini_db)}}))
    cfg_path = tmp_path / 'cs_cfg.json'
    cfg_path.write_text(json.dumps({
        'analysis_mode': 'cross_sectional',
        'analysis_period': {'start_date': '2026-01-13', 'end_date': '2026-01-16'},
        'dynamic_pools': {'all_a': {'enabled': True, 'rebalance_schedule': 'weekly', 'filters': [{'field': 'paused', 'operator': '==', 'value': 0}]}},
        'results_database': {
            'db_backend': 'duckdb',
            'duckdb_path': str(tmp_path / 'results.duckdb'),
            'factor_values_store': str(tmp_path / 'fv_store'),
        },
    }), encoding='utf-8')
    f5m = str(ROOT / 'examples/cn_equity_bars/intraday_5m_to_daily.py')
    f1d = str(ROOT / 'examples/cn_equity_bars/daily_momentum.py')
    slot_1d = str(CFG_DIR / 'slots' / '01_daily.yaml')
    slot_5m = str(CFG_DIR / 'slots' / '02_5min.yaml')

    # 1. Frequency mismatch (5min factor + 1d slot) rejected at preflight by BOTH stages (EXIT_PRECONDITION=2).
    code_mat = harness_cli.main([
        'single-factor-analysis', '--config', str(cfg_path), '--factor', f5m,
        '--analysis-mode', 'cross_sectional', '--slot', slot_1d, '--market-db', 'cn_equity_jq_20y_v1',
        '--materialize-only', '--output-root', str(tmp_path / 'out_mismatch_mat'),
    ])
    mat_err = json.loads(capsys.readouterr().out)
    assert code_mat == 2 and mat_err['ok'] is False and 'frequency mismatch' in mat_err['error']['message'].lower()

    code_gate = harness_cli.main([
        'verify-factor-causality', '--factor', f5m, '--analysis-mode', 'cross_sectional',
        '--slot', slot_1d, '--market-db', 'cn_equity_jq_20y_v1',
        '--instruments', '000001.XSHE,600000.XSHG', '--start-date', '2026-01-13', '--end-date', '2026-01-16',
        '--output-root', str(tmp_path / 'out_mismatch_gate'),
    ])
    gate_err = json.loads(capsys.readouterr().out)
    assert code_gate == 2 and gate_err['ok'] is False and 'frequency mismatch' in gate_err['error']['message'].lower()

    # 2. Non---materialize-only native cross-sectional request rejected at preflight (never constructs legacy PriceFetcher).
    code_eval = harness_cli.main([
        'single-factor-analysis', '--config', str(cfg_path), '--factor', f1d,
        '--analysis-mode', 'cross_sectional', '--slot', slot_1d, '--market-db', 'cn_equity_jq_20y_v1',
        '--output-root', str(tmp_path / 'out_no_mat'),
    ])
    eval_err = json.loads(capsys.readouterr().out)
    assert code_eval == 2 and eval_err['ok'] is False
    assert eval_err['summary']['reason'] == 'unsupported_native_cross_sectional_mode'
    assert '--materialize-only' in eval_err['error']['message']

    # Direct run_analysis_main invocation without --materialize-only also fails closed with exit code 2.
    with pytest.raises(SystemExit) as direct_exc:
        run_analysis_main.cli_main([
            '--config', str(cfg_path), '--factor', f1d,
            '--analysis-mode', 'cross_sectional', '--slot-config', slot_1d, '--market-db', 'cn_equity_jq_20y_v1',
            '--result-out', str(tmp_path / 'direct_res' / 'result.json'),
        ])
    assert direct_exc.value.code == 2

    # 3. Valid 5m pair reports canonical frequency & output_frequency in dry-run preflight.
    code_dry = harness_cli.main([
        'single-factor-analysis', '--config', str(cfg_path), '--factor', f5m,
        '--analysis-mode', 'cross_sectional', '--slot', slot_5m, '--market-db', 'cn_equity_jq_20y_v1',
        '--materialize-only', '--dry-run', '--output-root', str(tmp_path / 'out_dry_5m'),
    ])
    dry_payload = json.loads(capsys.readouterr().out)
    assert code_dry == 0 and dry_payload['metrics']['frequency'] == '5min' and dry_payload['metrics']['output_frequency'] == '1d'


def test_g2_cb5_pit_financial_tables_auto_invalidates_disk_cache(base_mini_db: Path, tmp_path: Path) -> None:
    from factors._shared.fundamental_ttm import compute_pit_ttm_panel
    from utils.factor_base import FactorBase

    assert '../factors/_shared/fundamental_ttm.py' in READER_SOURCE_DEPENDENCIES

    class _AutoPitFinancialFactor(FactorBase):
        DATA_FREQUENCY = '1d'
        OUTPUT_FREQUENCY = '1d'
        CAUSAL_VECTORIZED = True
        WARMUP_SESSIONS = 0
        PIT_FINANCIAL_TABLES = (('fundamental_income_events', ('net_profit',)),)

        def _get_cache_inputs(self) -> dict[str, object]:
            # Intentionally omit private _slot_pit_financial_events to verify framework auto-digest.
            return {'metric': 'auto_pit_ttm'}

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            events = (getattr(self, '_slot_pit_financial_events', None) or {}).get('fundamental_income_events', pd.DataFrame())
            ts_unique = pd.DatetimeIndex(sorted(pd.to_datetime(data['timestamp_utc'].to_numpy(), utc=True).unique()))
            instruments = sorted(data['instrument_id'].astype(str).unique().tolist())
            ttm = compute_pit_ttm_panel(events, dates=ts_unique, instruments=instruments, value_col='net_profit')
            ttm.index.name = 'timestamp_utc'
            return ttm

    db_10x = _clone_db(
        base_mini_db, tmp_path / 'fin_10x.duckdb',
        ('UPDATE main.fundamental_income_events SET net_profit = net_profit * 10.0', []),
    )
    cfg_1d = load_slot_config(CFG_DIR / 'slots' / '01_daily.yaml')
    insts = ['000001.XSHE', '600000.XSHG']
    cache_dir = tmp_path / 'shared_pit_cache'

    with _open_ro(base_mini_db) as c0, _open_ro(db_10x) as c1:
        s0 = build_slot_from_config(cfg_1d, connection=c0)
        s1 = build_slot_from_config(cfg_1d, connection=c1)
        f0 = _AutoPitFinancialFactor(
            None, 'auto_pit', '2026-01-13', '2026-01-16', stock_pool=insts, slot=s0,
            data_frequency='1d', output_frequency='1d', analysis_mode='cross_sectional',
            slot_execution_mode='pit_replay', cache_dir=str(cache_dir),
        )
        v0 = f0.get_factor_values()
        assert list(cache_dir.rglob('*.parquet')), 'Expected disk cache entry for base run'

        f1 = _AutoPitFinancialFactor(
            None, 'auto_pit', '2026-01-13', '2026-01-16', stock_pool=insts, slot=s1,
            data_frequency='1d', output_frequency='1d', analysis_mode='cross_sectional',
            slot_execution_mode='pit_replay', cache_dir=str(cache_dir),
        )
        v1 = f1.get_factor_values()
    pd.testing.assert_frame_equal(v1, v0 * 10.0, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize('money_vals', [[np.nan, 1000.0], [np.inf, 1000.0], [-100.0, 1000.0]])
def test_g2_cb6_intraday_vwap_missing_money_no_spurious_gap(money_vals: list[float]) -> None:
    from examples.cn_equity_bars import NativeIntradayVwapGapFactor

    data = pd.DataFrame({
        'instrument_id': ['A', 'A'],
        'session_id': ['2026-01-16', '2026-01-16'],
        'timestamp_utc': pd.date_range('2026-01-16 01:30Z', periods=2, freq='5min'),
        'close': [10.0, 10.0],
        'volume': [100.0, 100.0],
        'money': money_vals,
        'observed': [True, True],
    })
    out = NativeIntradayVwapGapFactor.calculate_factor(None, data)['factor_value']
    assert pd.isna(out.iloc[0])
    assert out.iloc[-1] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Gate 1 R1 P0/P1 & Gate 2 CB-2 regression tests (NERE-3351, NERE-3365)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(('slot', 'override', 'settings', 'expected', 'expected_freqs'), [
    pytest.param('02_5min', '    OUTPUT_FREQUENCY = None\n', {'output_frequency': 'daily'}, (0, 0), ('5min', '1d'), marks=pytest.mark.slow),
    ('02_5min', '    OUTPUT_FREQUENCY = None\n', {'output_frequency': '5min'}, (2, None), None),
    pytest.param('02_5min', "    OUTPUT_FREQUENCY = '5min'\n", {'output_frequency': '5min'}, (0, 0), ('5min', '5min'), marks=pytest.mark.slow),
    pytest.param('02_5min', "    OUTPUT_FREQUENCY = '5min'\n", {}, (0, 0), ('5min', '5min'), marks=pytest.mark.slow),
    ('01_daily', "    DATA_FREQUENCY = '1d'\n    def __init__(self, *a, **kw):\n        kw['data_frequency'] = '5min'\n        super().__init__(*a, **kw)\n", {}, (2, 2), None),
])
def test_cb2_review_frequency_contract(
    base_mini_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    slot: str, override: str, settings: dict[str, object],
    expected: tuple[int, int | None], expected_freqs: tuple[str, str] | None,
) -> None:
    import json
    import run_analysis_main
    from tools.agent_harness import runner as harness_runner
    from tools.agent_harness.cli import main
    from utils.market_factor import MarketFactorValueStore

    def _inprocess_run_subprocess(
        *, action, output_dir, run_id, command, timeout_sec, started_at, artifacts, json_out, success_metrics_builder,
    ):
        try:
            run_analysis_main.cli_main(command[2:])
            rc = 0
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else (0 if exc.code is None else 1)
        extra = success_metrics_builder('', '') if success_metrics_builder is not None else {}
        if rc != 0 or extra.pop('_execution_failed', False):
            reason, exit_code, detail = harness_runner._classify_subprocess_failure(
                action=action, subprocess_exit_code=rc, extra_metrics=extra,
            )
            res = harness_runner._failure_result(
                action=action, mode='subprocess', output_dir=output_dir, run_id=run_id,
                command=command, started_at=started_at, reason=reason, exit_code=exit_code,
                metrics={'subprocess_exit_code': rc, **extra}, artifacts=artifacts,
            )
            if detail:
                res.error['message'] = detail
            return harness_runner._complete_result(res, json_out=json_out)
        return harness_runner._complete_result(
            harness_runner._success_result(
                action=action, mode='subprocess', output_dir=output_dir, run_id=run_id,
                command=command, started_at=started_at, metrics=extra, artifacts=artifacts,
            ), json_out=json_out,
        )

    monkeypatch.setattr(harness_runner, '_run_subprocess', _inprocess_run_subprocess)
    monkeypatch.setenv('QUANT_DATA_BINDINGS', json.dumps({'market_dbs': {'cn_equity_jq_20y_v1': str(base_mini_db)}}))
    factor = tmp_path / 'probe.py'
    factor.write_text(
        'from examples.cn_equity_bars import NativeIntradayVwapGapFactor\n'
        'class Probe(NativeIntradayVwapGapFactor):\n' + override,
        encoding='utf-8',
    )
    store_dir = tmp_path / 'store'
    cfg = tmp_path / 'analysis.json'
    cfg.write_text(json.dumps({
        'analysis_settings': settings,
        'analysis_period': {'start_date': '2026-01-13', 'end_date': '2026-01-16'},
        'dynamic_pools': {'all_a': {'rebalance_schedule': 'weekly', 'filters': [{'field': 'paused', 'operator': '==', 'value': 0}]}},
        'results_database': {'db_backend': 'duckdb', 'duckdb_path': str(tmp_path / 'results.duckdb'), 'factor_values_store': str(store_dir)},
    }), encoding='utf-8')
    common = [
        '--factor', str(factor), '--slot', str(CFG_DIR / 'slots' / (slot + '.yaml')),
        '--market-db', 'cn_equity_jq_20y_v1', '--analysis-mode', 'cross_sectional', '--output-root', str(tmp_path / 'out'),
    ]
    rc_mat = main(['single-factor-analysis', *common, '--config', str(cfg), '--materialize-only'])
    mat = json.loads(capsys.readouterr().out)
    assert rc_mat == expected[0], mat.get('error')
    if expected[0] != 0:
        assert not store_dir.exists()
    if expected[1] is not None:
        rc_gate = main([
            'verify-factor-causality', *common,
            '--instruments', '000001.XSHE,000002.XSHE,600000.XSHG,600001.XSHG',
            '--start-date', '2026-01-13', '--end-date', '2026-01-16', '--n-truncations', '1', '--n-pit-samples', '1',
        ])
        gate = json.loads(capsys.readouterr().out)
        assert rc_gate == expected[1], gate.get('error')
        if expected == (0, 0):
            assert expected_freqs is not None
            assert tuple(mat['metrics'][k] for k in ('frequency', 'output_frequency')) == tuple(
                gate['metrics'][k] for k in ('frequency', 'output_frequency')
            ) == expected_freqs
            identities = MarketFactorValueStore(store_dir).list_identities()
            assert len(identities) == 1
            assert (identities['frequency'].iloc[0], identities['output_frequency'].iloc[0]) == expected_freqs


@pytest.mark.parametrize(('declared_out', 'settings', 'expected_rc', 'expected_freqs'), [
    (None, {'output_frequency': 'daily'}, 0, ('5min', '1d')),
    (None, {}, 0, ('5min', '1d')),
    (None, {'output_frequency': '5min'}, 2, None),
    ('5min', {'output_frequency': '5min'}, 0, ('5min', '5min')),
    ('5min', {}, 0, ('5min', '5min')),
    ('1d', {'output_frequency': '5min'}, 2, None),
])
def test_cb2_review_cross_sectional_output_frequency_fast_contract(
    base_mini_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    declared_out: str | None, settings: dict[str, object], expected_rc: int, expected_freqs: tuple[str, str] | None,
) -> None:
    import json
    import run_analysis_main
    from examples.cn_equity_bars import NativeIntradayVwapGapFactor
    from tools.agent_harness.cli import main
    from tools.agent_harness.handlers.causal_gate import _instantiate_gate_factor
    from utils.time_axis.frequency import (
        SlotFrequencyMismatchError,
        resolve_slot_factor_frequencies,
        validate_slot_factor_instance_frequencies,
    )

    class _ProbeDecl(NativeIntradayVwapGapFactor):
        OUTPUT_FREQUENCY = declared_out

    monkeypatch.setenv('QUANT_DATA_BINDINGS', json.dumps({'market_dbs': {'cn_equity_jq_20y_v1': str(base_mini_db)}}))
    factor_py = tmp_path / 'probe_out.py'
    factor_py.write_text(
        'from examples.cn_equity_bars import NativeIntradayVwapGapFactor\n'
        'class Probe(NativeIntradayVwapGapFactor):\n'
        f'    OUTPUT_FREQUENCY = {declared_out!r}\n',
        encoding='utf-8',
    )
    store_dir = tmp_path / 'store'
    cfg = tmp_path / 'analysis.json'
    cfg.write_text(json.dumps({
        'analysis_settings': settings,
        'analysis_period': {'start_date': '2026-01-13', 'end_date': '2026-01-16'},
        'dynamic_pools': {'all_a': {'enabled': True}},
        'results_database': {
            'db_backend': 'duckdb',
            'duckdb_path': str(tmp_path / 'results.duckdb'),
            'factor_values_store': str(store_dir),
        },
    }), encoding='utf-8')
    rc = main([
        'single-factor-analysis', '--config', str(cfg), '--factor', str(factor_py), '--materialize-only', '--dry-run',
        '--analysis-mode', 'cross_sectional', '--slot', str(CFG_DIR / 'slots' / '02_5min.yaml'),
        '--market-db', 'cn_equity_jq_20y_v1', '--output-root', str(tmp_path / 'out'),
    ])
    dry = json.loads(capsys.readouterr().out)
    assert rc == expected_rc, dry.get('error')

    with _open_ro(base_mini_db) as conn:
        slot_5m = build_slot_from_config(CFG_DIR / 'slots' / '02_5min.yaml', connection=conn)
        if expected_rc != 0:
            assert dry['ok'] is False and 'output_frequency' in dry['error']['message'].lower()
            assert not store_dir.exists()
            with pytest.raises(SlotFrequencyMismatchError):
                resolve_slot_factor_frequencies(
                    slot_5m, _ProbeDecl,
                    configured_output_frequency=settings.get('output_frequency'),
                    analysis_mode='cross_sectional',
                )
            with pytest.raises(SystemExit) as direct_exc:
                run_analysis_main.cli_main([
                    '--config', str(cfg), '--factor', str(factor_py), '--materialize-only',
                    '--analysis-mode', 'cross_sectional', '--slot-config', str(CFG_DIR / 'slots' / '02_5min.yaml'),
                    '--market-db', 'cn_equity_jq_20y_v1', '--result-out', str(tmp_path / 'direct' / 'result.json'),
                ])
            assert direct_exc.value.code == 2 and not store_dir.exists()
            return

        assert expected_freqs is not None
        assert (dry['metrics']['frequency'], dry['metrics']['output_frequency']) == expected_freqs
        in_f, out_f = resolve_slot_factor_frequencies(slot_5m, _ProbeDecl, analysis_mode='cross_sectional')
        assert (in_f, out_f) == expected_freqs
        gate_args = argparse.Namespace(analysis_mode='cross_sectional', frequency=None, view='ETH', slot_execution_mode=None)
        inst = _instantiate_gate_factor(
            _ProbeDecl, start_date='2026-01-13', end_date='2026-01-14',
            instruments=['000001.XSHE'], slot=slot_5m, frequency=in_f, output_frequency=out_f, args=gate_args,
        )
        assert validate_slot_factor_instance_frequencies(
            slot_5m, inst, expected_input_frequency=in_f, expected_output_frequency=out_f,
        ) == expected_freqs


def test_cb2_review_stdout_contract(
    base_mini_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    import json
    from tools.agent_harness.cli import main

    monkeypatch.setenv('QUANT_DATA_BINDINGS', json.dumps({'market_dbs': {'cn_equity_jq_20y_v1': str(base_mini_db)}}))
    factor = tmp_path / 'probe.py'
    factor.write_text(
        "from examples.cn_equity_bars import NativeDailyMomentumFactor\n"
        "print('factor startup')\n"
        "class Probe(NativeDailyMomentumFactor):\n"
        "    pass\n",
        encoding='utf-8',
    )
    cfg = tmp_path / 'analysis.json'
    cfg.write_text(json.dumps({'dynamic_pools': {'all_a': {'enabled': True}}}), encoding='utf-8')
    rc = main([
        'single-factor-analysis', '--config', str(cfg), '--factor', str(factor), '--materialize-only', '--dry-run',
        '--analysis-mode', 'cross_sectional', '--slot', str(CFG_DIR / 'slots' / '01_daily.yaml'),
        '--market-db', 'cn_equity_jq_20y_v1', '--output-root', str(tmp_path / 'out'),
    ])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)['ok'] is True


def test_cb2_weekly_cross_sectional_gate_keeps_weekly_output(
    base_mini_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    import json
    from tools.agent_harness.cli import main

    monkeypatch.setenv('QUANT_DATA_BINDINGS', json.dumps({'market_dbs': {'cn_equity_jq_20y_v1': str(base_mini_db)}}))
    slot = tmp_path / 'weekly.yaml'
    declaration = (CFG_DIR / 'slots' / '01_daily.yaml').read_text(encoding='utf-8')
    slot.write_text(declaration.replace('cn_equity_bars_1d', 'cn_equity_bars_1w').replace('frequency: 1d', 'frequency: 1w'), encoding='utf-8')
    factor = tmp_path / 'weekly_factor.py'
    factor.write_text(
        "from utils.factor_base import FactorBase\n"
        "class HighFactor(FactorBase):\n"
        "    DATA_FREQUENCY = '1w'\n    CAUSAL_VECTORIZED = True\n    WARMUP_SESSIONS = 0\n"
        "    def calculate_factor(self, data):\n"
        "        return data[['instrument_id', 'timestamp_utc']].assign(factor_value=data['high'])\n",
        encoding='utf-8',
    )
    rc = main([
        'verify-factor-causality', '--factor', str(factor), '--slot', str(slot),
        '--market-db', 'cn_equity_jq_20y_v1', '--analysis-mode', 'cross_sectional',
        '--instruments', '000001.XSHE,600000.XSHG', '--start-date', '2026-01-05', '--end-date', '2026-01-16',
        '--n-truncations', '1', '--n-pit-samples', '1', '--output-root', str(tmp_path / 'out'),
    ])
    result = json.loads(capsys.readouterr().out)
    assert rc == 0, result.get('error')
    assert (result['metrics']['frequency'], result['metrics']['output_frequency']) == ('1w', '1w')

    cfg_default = tmp_path / 'weekly_default.json'
    cfg_default.write_text(json.dumps({'dynamic_pools': {'all_a': {'enabled': True}}}), encoding='utf-8')
    rc_ok = main([
        'single-factor-analysis', '--config', str(cfg_default), '--factor', str(factor),
        '--materialize-only', '--dry-run', '--analysis-mode', 'cross_sectional', '--slot', str(slot),
        '--market-db', 'cn_equity_jq_20y_v1', '--output-root', str(tmp_path / 'out_w_ok'),
    ])
    res_ok = json.loads(capsys.readouterr().out)
    assert rc_ok == 0 and (res_ok['metrics']['frequency'], res_ok['metrics']['output_frequency']) == ('1w', '1w')

    store_dir = tmp_path / 'weekly_store'
    cfg_override = tmp_path / 'weekly_override.json'
    cfg_override.write_text(json.dumps({
        'analysis_settings': {'output_frequency': '1d'},
        'dynamic_pools': {'all_a': {'enabled': True}},
        'results_database': {
            'db_backend': 'duckdb',
            'duckdb_path': str(tmp_path / 'weekly_results.duckdb'),
            'factor_values_store': str(store_dir),
        },
    }), encoding='utf-8')
    rc_bad = main([
        'single-factor-analysis', '--config', str(cfg_override), '--factor', str(factor),
        '--materialize-only', '--analysis-mode', 'cross_sectional', '--slot', str(slot),
        '--market-db', 'cn_equity_jq_20y_v1', '--output-root', str(tmp_path / 'out_w_bad'),
    ])
    res_bad = json.loads(capsys.readouterr().out)
    assert rc_bad == 2 and res_bad['ok'] is False and 'output_frequency' in res_bad['error']['message'].lower()
    assert not store_dir.exists()


@pytest.mark.parametrize('reverse', [False, True])
def test_published_varchar_precision_and_prefix(reverse, base_calendar):
    from slots.cn_equity_bars.aux_features import CnEquityAuxFeatures
    from utils.slots.pit_manifest import compute_pit_available_at_utc

    day = '2024-04-20'
    rows = [(day, '16:00:00'), (day + ' 14:30:00', '06:30:00'),
            (day + 'T07:00:00Z', '07:00:00'), (day + 'T09:00:00.123+01:00', '08:00:00.123'),
            (day + ' 00:00:00', '16:00:00')]
    if reverse:
        rows.reverse()
    values = pd.Series([s for s, _ in rows])
    actual = compute_pit_available_at_utc(values, clock_kind='published', column_type='VARCHAR')
    assert actual.tolist() == [pd.Timestamp(f'{day}T{t}Z') for _, t in rows]

    feature = 'fundamental_income_events.net_profit'
    grid = pd.DataFrame(dict(instrument_id='A', session_id=day,
                             timestamp_utc=pd.to_datetime([day + 'T' + t + 'Z' for t in
                                                           ('06:29', '06:30', '06:31', '16:00')])))
    with duckdb.connect() as conn:
        conn.execute('CREATE TABLE fundamental_income_events(instrument_id VARCHAR, pub_date VARCHAR, net_profit DOUBLE)')
        reader = CnEquityAuxFeatures(conn, base_calendar)
        events = [(day, 90), (day + ' 14:30:00', 7)]
        conn.executemany("INSERT INTO fundamental_income_events VALUES ('A', ?, ?)", events[::-1] if reverse else events)
        full = reader.read_aux_features(grid, features=[feature])
        assert full.timestamp_utc.tolist() == grid.timestamp_utc.iloc[1:].tolist()
        assert full[feature].tolist() == [7, 7, 90]
        conn.execute("UPDATE fundamental_income_events SET net_profit=1e6 WHERE net_profit=90")
        shocked = reader.read_aux_features(grid, features=[feature])
        conn.execute("DELETE FROM fundamental_income_events WHERE net_profit=1e6")
        prefix = reader.read_aux_features(grid.iloc[:3], features=[feature])
        for result in (full, shocked):
            pd.testing.assert_frame_equal(result.iloc[:2], prefix)


@pytest.mark.parametrize('deduplicate', [True, False])
def test_published_midnight_financial_prefix(base_calendar, deduplicate):
    from slots.cn_equity_bars.aux_features import CnEquityAuxFeatures

    instruments = ['000001.XSHE', '000002.XSHE']
    with duckdb.connect(config={'threads': 1}) as conn:
        conn.execute("""CREATE TABLE fundamental_income_events AS
            SELECT code AS instrument_id, DATE '2025-03-31' AS report_date, pub_date, net_profit
            FROM (VALUES ('000001.XSHE', '2025-04-15 00:00:00', 10),
                         ('000002.XSHE', '2025-04-15', 20)) v(code, pub_date, net_profit)""")
        reader = CnEquityAuxFeatures(conn, base_calendar)

        def read(cutoff):
            return reader.read_pit_financial_events(
                'fundamental_income_events', instruments, ['net_profit'],
                as_of_utc=pd.Timestamp(cutoff), deduplicate=deduplicate)

        close, opening = '2025-04-15T07:00Z', '2025-04-16T01:30Z'
        assert read(close).empty
        prefix = read(opening)
        assert prefix.instrument_id.tolist() == instruments
        assert prefix.net_profit.tolist() == [10, 20]
        assert prefix.available_at_utc.tolist() == [pd.Timestamp('2025-04-15T16:00Z')] * 2

        conn.execute("""INSERT INTO fundamental_income_events VALUES
            ('000001.XSHE', DATE '2025-03-31', '2025-04-16 00:00:00', 1000000)""")
        assert read(close).empty
        pd.testing.assert_frame_equal(read(opening), prefix)
        assert 1000000 in read('2025-04-16T16:00Z').net_profit.values


@pytest.mark.parametrize('kind,value,expected', [
    ('VARCHAR', '2024-04-20 14:30:00', '2024-04-20T06:30Z'),
    ('DATE', '2024-04-20', '2024-04-20T16:00Z'),
    ('TIMESTAMP', '2024-04-20 14:30:00', '2024-04-20T06:30Z'),
    ('TIMESTAMP', '2024-04-20 00:00:00', '2024-04-19T16:00Z'),
    ('TIMESTAMPTZ', '2024-04-20 14:30:00+02:00', '2024-04-20T12:30Z'),
])
def test_published_sql_precision_and_override(kind, value, expected):
    from utils.slots.pit_manifest import compute_pit_available_at_utc

    with duckdb.connect() as conn:
        values = conn.execute(f'SELECT ?::{kind} AS pub_date FROM range(2)', [value]).fetchdf()
    override = pd.Timestamp('2024-04-20T01:00Z')
    actual = compute_pit_available_at_utc(values.pub_date, clock_kind='published', column_type=kind,
                                          precise_utc=pd.Series([pd.NaT, override]))
    assert actual.tolist() == [pd.Timestamp(expected), override]


@pytest.mark.parametrize("published", ["2024-04-20T14:30:00.123+08", "2024-04-20T01:30:00.123-05"])
def test_published_varchar_fractional_seconds_with_hour_offset(base_calendar, published):
    from slots.cn_equity_bars.aux_features import CnEquityAuxFeatures

    stamp = pd.Timestamp("2024-04-20T06:30:00.123Z")
    grid = pd.DataFrame({"instrument_id": ["A"], "session_id": ["2024-04-20"],
                         "timestamp_utc": [stamp]})
    feature = "fundamental_income_events.net_profit"
    with duckdb.connect(config={"threads": 1}) as conn:
        conn.execute("CREATE TABLE fundamental_income_events "
                     "(instrument_id VARCHAR, pub_date VARCHAR, net_profit DOUBLE)")
        conn.execute("INSERT INTO fundamental_income_events VALUES (?, ?, ?)",
                     ["A", published, 7.0])
        actual = CnEquityAuxFeatures(conn, base_calendar).read_aux_features(
            grid, features=[feature])
    assert actual["available_at_utc"].tolist() == [stamp]
    assert actual[feature].tolist() == [7.0]


@pytest.mark.parametrize("column_type", [None, "VARCHAR", "TEXT", "STRING"])
def test_nere3477_pit_clock_representation_invariance(column_type):
    from datetime import datetime as _dt
    from utils.slots.pit_manifest import compute_pit_available_at_utc

    exp_intraday = pd.Timestamp("2024-04-20T01:30:00Z")
    exp_midnight = pd.Timestamp("2024-04-20T16:00:00Z")
    exp_aware = pd.Timestamp("2024-04-20T01:30:00Z")

    for intraday_series in (
        pd.Series(["2024-04-20 09:30:00"]),
        pd.Series([pd.Timestamp("2024-04-20 09:30:00")]),
        pd.Series([_dt(2024, 4, 20, 9, 30)]),
    ):
        out = compute_pit_available_at_utc(intraday_series, clock_kind="published", column_type=column_type)
        assert out.iloc[0] == exp_intraday

    for midnight_series in (
        pd.Series(["2024-04-20"]),
        pd.Series(["2024-04-20 00:00:00"]),
        pd.Series([pd.Timestamp("2024-04-20 00:00:00")]),
        pd.Series([date(2024, 4, 20)]),
    ):
        out = compute_pit_available_at_utc(midnight_series, clock_kind="published", column_type=column_type)
        assert out.iloc[0] == exp_midnight

    # Mixed aware + naive + date + str object series and I1 prefix invariance under future shock.
    mixed = pd.Series(
        [
            "2024-04-20 09:30:00",
            pd.Timestamp("2024-04-20 00:00:00"),
            pd.Timestamp("2024-04-20 09:30:00+08:00"),
            pd.Timestamp("2024-04-20 09:30:00"),
        ],
        index=[10, 20, 30, 40],
    )
    mixed_out = compute_pit_available_at_utc(mixed, clock_kind="published", column_type=column_type)
    assert mixed_out.index.tolist() == [10, 20, 30, 40]
    assert mixed_out.tolist() == [exp_intraday, exp_midnight, exp_aware, exp_intraday]
    shocked = pd.concat([mixed, pd.Series(["2099-12-31 00:00:00", pd.NaT], index=[50, 60])])
    shocked_out = compute_pit_available_at_utc(shocked, clock_kind="published", column_type=column_type)
    pd.testing.assert_series_equal(shocked_out.iloc[:4], mixed_out)


@pytest.mark.parametrize(
    "column_type,series_values,expected",
    [
        ("DATE", ["2024-04-20 09:30:00"], "2024-04-20T16:00:00Z"),
        ("DATE", [pd.Timestamp("2024-04-20 09:30:00")], "2024-04-20T16:00:00Z"),
        ("DATE", [date(2024, 4, 20)], "2024-04-20T16:00:00Z"),
        ("TIMESTAMP", ["2024-04-20 00:00:00"], "2024-04-19T16:00:00Z"),
        ("TIMESTAMP", [pd.Timestamp("2024-04-20 00:00:00")], "2024-04-19T16:00:00Z"),
        ("TIMESTAMPTZ", [pd.Timestamp("2024-04-20 00:00:00+08:00")], "2024-04-19T16:00:00Z"),
    ],
)
def test_nere3477_pit_clock_explicit_sql_column_types(column_type, series_values, expected):
    from utils.slots.pit_manifest import compute_pit_available_at_utc

    out = compute_pit_available_at_utc(
        pd.Series(series_values), clock_kind="published", column_type=column_type
    )
    assert out.iloc[0] == pd.Timestamp(expected)


@pytest.mark.parametrize("policy", ["none", "dynamic_pit"])
def test_native_gate_pit_evidence(base_mini_db, tmp_path, capsys, policy):
    import json
    from tools.agent_harness.cli import main

    slot = tmp_path / "slot.yaml"
    config = (CFG_DIR / "slots" / "01_daily.yaml").read_text()
    slot.write_text(config.replace("adjustment: dynamic_pit", f"adjustment: {policy}"))
    rc = main([
        "verify-factor-causality", "--factor", str(ROOT / "examples/cn_equity_bars/daily_momentum.py"),
        "--slot", str(slot), "--slot-db", str(base_mini_db), "--analysis-mode", "cross_sectional",
        "--instruments", "000001.XSHE,000002.XSHE,600000.XSHG,600001.XSHG",
        "--start-date", "2026-01-08", "--end-date", "2026-01-16",
        "--n-truncations", "5", "--n-pit-samples", "3", "--no-cache",
        "--output-root", str(tmp_path / "out"),
    ])
    gate = json.loads(capsys.readouterr().out)["metrics"]["causal_gate"]
    assert rc == 0 and gate["status"] == "passed" and gate["adjustment_policy"] == policy
    assert any(row["completed"] for row in gate["effective_truncation_comparisons"])
    if policy == "none":
        assert "pit_replay_sample_comparison" in gate["checks_performed"]
        assert gate["pit_sample_cutoffs"] == gate["effective_pit_comparisons"] == []
    else:
        assert gate["price_scale_invariant"] is True
        rows = gate["effective_pit_comparisons"]
        assert [row["cutoff"] for row in rows] == gate["pit_sample_cutoffs"]
        assert any(row["completed"] and row["valid_finite_count"] > 0 for row in rows)


# ---------------------------------------------------------------------------
# NERE-3490 (CODE-P0-1-5MIN-HALT): 5min halted placeholder rows & I4/I7 safety
# ---------------------------------------------------------------------------
def _insert_5min_placeholder_day(
    conn: duckdb.DuckDBPyConnection,
    calendar,
    instrument_id: str,
    trade_day: date,
    *,
    factor: object = None,
    paused: object = True,
    pre_close: float = 10.5,
    high_limit: float = 11.55,
    low_limit: float = 9.45,
    open_val: object = None,
    high_val: object = None,
    low_val: object = None,
    close_val: object = None,
    volume_val: object = None,
    money_val: object = None,
    is_complete: bool = False,
) -> None:
    for col in ('open', 'high', 'low', 'close', 'volume'):
        conn.execute(f'ALTER TABLE main.market_bars_5min ALTER COLUMN {col} DROP NOT NULL')
    grid = calendar.bar_grid('5min', trade_day.isoformat(), trade_day.isoformat())
    rows = [
        (
            instrument_id, ts.to_pydatetime(), '5min',
            open_val, high_val, low_val, close_val, volume_val,
            'synthetic', 'v1', money_val, None, 0, 1, is_complete,
        )
        for ts in grid['timestamp_utc']
    ]
    conn.execute(
        "DELETE FROM main.market_bars_5min WHERE instrument_id=? AND CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE)=?",
        [instrument_id, trade_day],
    )
    conn.executemany(
        'INSERT INTO main.market_bars_5min('
        'instrument_id, timestamp_utc, frequency, open, high, low, close, volume, '
        'source, data_version, money, factor, n_source_bars, n_expected_bars, is_complete'
        ') VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
        rows,
    )
    conn.execute(
        'UPDATE main.equity_adjustment_factors_1d SET factor=? WHERE instrument_id=? AND trade_date=?',
        [factor, instrument_id, trade_day],
    )
    conn.execute(
        'UPDATE main.equity_daily_limits_and_halt SET paused=?, pre_close=?, high_limit=?, low_limit=? '
        'WHERE instrument_id=? AND trade_date=?',
        [paused, pre_close, high_limit, low_limit, instrument_id, trade_day],
    )


@pytest.mark.parametrize(
    ('money_placeholder', 'factor_placeholder'),
    [(None, None), (0.0, None), (None, 1.5)],
    ids=['money_null', 'money_zero', 'factor_valid'],
)
def test_h1_5min_halted_placeholder_reads_cleanly_without_raw_price_leak(
    base_mini_db: Path, base_calendar, tmp_path: Path, money_placeholder: object, factor_placeholder: object,
) -> None:
    from utils.contracts.bar_contracts import validate_bar_frame

    db = _clone_db(base_mini_db, tmp_path / f'h1_5min_halt_{money_placeholder}_{factor_placeholder}.duckdb')
    with duckdb.connect(str(db)) as conn:
        _insert_5min_placeholder_day(
            conn, base_calendar, '000002.XSHE', date(2026, 1, 14),
            factor=factor_placeholder, paused=True, pre_close=10.5, high_limit=11.55, low_limit=9.45,
            money_val=money_placeholder, is_complete=False,
        )

    start, end = _utc_dt(date(2026, 1, 14), 0), _utc_dt(date(2026, 1, 14), 7)
    with _open_ro(base_mini_db) as c_ref, _open_ro(db) as c_halt:
        slot_halt = build_cn_equity_bars(c_halt, calendar=base_calendar)
        feed_ref = build_cn_equity_bars(c_ref, calendar=base_calendar).bar_feed
        feed_halt = slot_halt.bar_feed

        ref_sig = feed_ref.read_signal_bars(['000001.XSHE'], '5min', start_utc=start, end_utc=end, as_of_utc=end)
        ref_exec = feed_ref.read_execution_bars(['000001.XSHE'], '5min', start_utc=start, end_utc=end)

        sig = feed_halt.read_signal_bars(['000001.XSHE', '000002.XSHE'], '5min', start_utc=start, end_utc=end, as_of_utc=end)
        exe = feed_halt.read_execution_bars(['000001.XSHE', '000002.XSHE'], '5min', start_utc=start, end_utc=end)
        raw_sig = feed_halt.read_raw_signal_bars(['000001.XSHE', '000002.XSHE'], '5min', start_utc=start, end_utc=end, as_of_utc=end)
        adj_sig = feed_halt.adjust_signal_bars(raw_sig, as_of_utc=end)

        # Full-window halted-only query returns empty frame without raw price leak,
        # while microstructure still detects halt directly from equity_daily_limits_and_halt.
        sig_only = feed_halt.read_signal_bars(['000002.XSHE'], '5min', start_utc=start, end_utc=end, as_of_utc=end)
        exe_only = feed_halt.read_execution_bars(['000002.XSHE'], '5min', start_utc=start, end_utc=end)
        day_grid = base_calendar.bar_grid('1d', '2026-01-14', '2026-01-14').assign(instrument_id='000002.XSHE')
        halt_tradable = slot_halt.microstructure.tradability_mask(day_grid, instrument_id='000002.XSHE')

    assert resolve_price_scale(sig) is PriceScale.BACKWARD_PIT
    assert resolve_price_scale(adj_sig) is PriceScale.BACKWARD_PIT
    assert resolve_price_scale(exe) is PriceScale.RAW
    assert sig_only.empty and exe_only.empty
    assert bool(halt_tradable.iloc[0]) is False

    # Active stock 48 bars are exact; halted placeholders are stripped cleanly so BarFeed satisfies validate_bar_frame.
    assert len(sig) == 48 and len(exe) == 48
    pd.testing.assert_frame_equal(sig, ref_sig)
    pd.testing.assert_frame_equal(exe, ref_exec)
    pd.testing.assert_frame_equal(sig, adj_sig)
    for frame in (sig, adj_sig, exe, raw_sig):
        assert frame.loc[frame['instrument_id'].eq('000002.XSHE')].empty
        validate_bar_frame(frame.assign(frequency='5min', source='cn_equity_bars_5min', data_version='v1'))


@pytest.mark.parametrize(('case_id', 'overrides'), [
    ('paused_with_close', {'close_val': 10.5}),
    ('paused_with_open', {'open_val': 10.5}),
    ('paused_with_volume', {'volume_val': 0.0}),
    ('paused_with_money', {'money_val': 1000.0}),
    ('paused_with_tiny_money', {'money_val': 1e-9}),
])
def test_h2_halted_row_with_observed_bar_still_fails_closed(
    base_mini_db: Path, base_calendar, tmp_path: Path, case_id: str, overrides: dict[str, object],
) -> None:
    db = _clone_db(base_mini_db, tmp_path / f'h2_{case_id}.duckdb')
    with duckdb.connect(str(db)) as conn:
        _insert_5min_placeholder_day(
            conn, base_calendar, '000002.XSHE', date(2026, 1, 14),
            factor=None, paused=True, pre_close=10.5, high_limit=11.55, low_limit=9.45,
            **overrides,
        )
    start, end = _utc_dt(date(2026, 1, 14), 0), _utc_dt(date(2026, 1, 14), 7)
    with _open_ro(db) as conn:
        feed = build_cn_equity_bars(conn, calendar=base_calendar).bar_feed
        with pytest.raises(NativeSchemaError, match=NATIVE_FACTOR_INVALID):
            feed.read_execution_bars(['000002.XSHE'], '5min', start_utc=start, end_utc=end)
        with pytest.raises(NativeSchemaError, match=NATIVE_FACTOR_INVALID):
            feed.read_signal_bars(['000002.XSHE'], '5min', start_utc=start, end_utc=end, as_of_utc=end)


@pytest.mark.parametrize('paused_val', [False, None], ids=['paused_false', 'paused_null'])
@pytest.mark.parametrize('bad_factor', [None, 0.0, -1.5, float('nan')], ids=['null', 'zero', 'neg', 'nan'])
def test_h3_unpaused_pre_close_without_valid_factor_fails_closed(
    base_mini_db: Path, base_calendar, tmp_path: Path, paused_val: object, bad_factor: object,
) -> None:
    db = _clone_db(base_mini_db, tmp_path / f'h3_{paused_val}_{bad_factor}.duckdb')
    with duckdb.connect(str(db)) as conn:
        _insert_5min_placeholder_day(
            conn, base_calendar, '000002.XSHE', date(2026, 1, 14),
            factor=bad_factor, paused=paused_val, pre_close=10.5, high_limit=11.55, low_limit=9.45,
        )
    start, end = _utc_dt(date(2026, 1, 14), 0), _utc_dt(date(2026, 1, 14), 7)
    with _open_ro(db) as conn:
        feed = build_cn_equity_bars(conn, calendar=base_calendar).bar_feed
        with pytest.raises(NativeSchemaError, match=NATIVE_FACTOR_INVALID):
            feed.read_execution_bars(['000002.XSHE'], '5min', start_utc=start, end_utc=end)
        with pytest.raises(NativeSchemaError, match=NATIVE_FACTOR_INVALID):
            feed.read_signal_bars(['000002.XSHE'], '5min', start_utc=start, end_utc=end, as_of_utc=end)


@pytest.fixture(scope='module')
def h4_clean_and_halt_dbs(base_mini_db: Path, base_calendar, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    # Active (2026-01-13, factor=1.5) -> Halted placeholders (2026-01-14 NULL factor, 2026-01-15 factor=1.5)
    # -> Resumed active with 2x split (2026-01-16, factor=3.0).
    work = tmp_path_factory.mktemp('h4_5min_halt')
    db_clean = _clone_db(
        base_mini_db, work / 'h4_clean.duckdb',
        ("UPDATE main.equity_adjustment_factors_1d SET factor=1.5 WHERE instrument_id='000002.XSHE' AND trade_date < DATE '2026-01-16'", []),
        ("UPDATE main.equity_adjustment_factors_1d SET factor=3.0 WHERE instrument_id='000002.XSHE' AND trade_date=DATE '2026-01-16'", []),
        ("UPDATE main.market_bars_5min SET open=open*0.5, high=high*0.5, low=low*0.5, close=close*0.5, volume=volume*2.0 "
         "WHERE instrument_id='000002.XSHE' AND CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE)=DATE '2026-01-16'", []),
    )
    db_halt = _clone_db(db_clean, work / 'h4_halt.duckdb')
    with duckdb.connect(str(db_halt)) as conn:
        for d, fac_val in ((date(2026, 1, 14), None), (date(2026, 1, 15), 1.5)):
            _insert_5min_placeholder_day(
                conn, base_calendar, '000002.XSHE', d,
                factor=fac_val, paused=True, pre_close=12.0, high_limit=13.2, low_limit=10.8,
            )
    return db_clean, db_halt


@pytest.mark.parametrize('scale_k', [0.05, 3.7, 50.0])
def test_h4_i4_i7_5min_active_halt_resumed_continuity_and_scale_invariance(
    h4_clean_and_halt_dbs: tuple[Path, Path], base_calendar, tmp_path: Path, scale_k: float,
) -> None:
    db_clean, db_halt = h4_clean_and_halt_dbs
    db_scaled = _clone_db(
        db_halt, tmp_path / f'h4_scaled_{scale_k}.duckdb',
        ('UPDATE main.market_bars_5min SET open=open*?, high=high*?, low=low*?, close=close*?, volume=volume/?', [scale_k, scale_k, scale_k, scale_k, scale_k]),
        ('UPDATE main.equity_daily_limits_and_halt SET pre_close=pre_close*?, high_limit=high_limit*?, low_limit=low_limit*?', [scale_k, scale_k, scale_k]),
        ('UPDATE main.equity_adjustment_factors_1d SET factor=factor*4.25 WHERE factor IS NOT NULL', []),
    )

    start, end = _utc_dt(date(2026, 1, 13), 0), _utc_dt(date(2026, 1, 16), 7)
    halt_start, halt_end = _utc_dt(date(2026, 1, 14), 0), _utc_dt(date(2026, 1, 15), 7)
    with _open_ro(db_clean) as c_clean, _open_ro(db_halt) as c_halt, _open_ro(db_scaled) as c_scaled:
        f_clean = build_cn_equity_bars(c_clean, calendar=base_calendar).bar_feed
        f_halt = build_cn_equity_bars(c_halt, calendar=base_calendar).bar_feed
        f_scaled = build_cn_equity_bars(c_scaled, calendar=base_calendar).bar_feed

        b_clean = f_clean.read_signal_bars(['000002.XSHE'], '5min', start_utc=start, end_utc=end, as_of_utc=end)
        b_halt = f_halt.read_signal_bars(['000002.XSHE'], '5min', start_utc=start, end_utc=end, as_of_utc=end)
        b_scaled = f_scaled.read_signal_bars(['000002.XSHE'], '5min', start_utc=start, end_utc=end, as_of_utc=end)
        b_halt_adj = f_halt.adjust_signal_bars(
            f_halt.read_raw_signal_bars(['000002.XSHE'], '5min', start_utc=start, end_utc=end, as_of_utc=end),
            as_of_utc=end,
        )
        b_halt_only = f_halt.read_signal_bars(['000002.XSHE'], '5min', start_utc=halt_start, end_utc=halt_end, as_of_utc=halt_end)

    # Full-window halt returns empty frame (zero raw pre_close/high_limit/low_limit leak).
    assert b_halt_only.empty
    assert len(b_halt) == 2 * 48
    pd.testing.assert_frame_equal(b_halt, b_halt_adj)

    # I4: halted placeholder days (both NULL and valid factor) are stripped cleanly; active days match baseline exactly.
    halt_days = {'2026-01-14', '2026-01-15'}
    pd.testing.assert_frame_equal(b_halt, b_clean)
    assert b_halt.loc[b_halt['session_id'].isin(halt_days)].empty
    assert b_scaled.loc[b_scaled['session_id'].isin(halt_days)].empty

    # I7: scale invariance on returns and money across active bars spanning the halt + 1.5 -> 3.0 split.
    ret_halt = b_halt['close'].pct_change().dropna().to_numpy()
    ret_scaled = b_scaled['close'].pct_change().dropna().to_numpy()
    np.testing.assert_allclose(ret_halt, ret_scaled, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(b_halt['money'].to_numpy(), b_scaled['money'].to_numpy(), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('freq', ['1w', '1d', '15min'])
def test_halt_placeholder_exemption_keeps_weekly_fail_closed(
    base_mini_db: Path, base_calendar, tmp_path: Path, freq: str,
) -> None:
    inst = '000001.XSHE'
    db = _clone_db(base_mini_db, tmp_path / f'weekly_halt_{freq}.duckdb')
    with duckdb.connect(str(db)) as conn:
        conn.execute(
            "UPDATE equity_adjustment_factors_1d SET factor=1 WHERE instrument_id=? "
            "AND trade_date BETWEEN '2026-01-12' AND '2026-01-13'",
            [inst],
        )
        conn.execute(
            "UPDATE equity_adjustment_factors_1d SET factor=NULL WHERE instrument_id=? "
            "AND trade_date='2026-01-14'",
            [inst],
        )
        conn.execute(
            "UPDATE equity_daily_limits_and_halt SET paused=TRUE, pre_close=10.5 "
            "WHERE instrument_id=? AND trade_date='2026-01-14'",
            [inst],
        )
        if freq == '15min':
            for col in ('open', 'high', 'low', 'close', 'volume'):
                conn.execute(f'ALTER TABLE market_bars_15min ALTER COLUMN {col} DROP NOT NULL')
            grid_15m = base_calendar.bar_grid('15min', '2026-01-14', '2026-01-14')
            conn.executemany(
                'INSERT INTO main.market_bars_15min('
                'instrument_id, timestamp_utc, frequency, open, high, low, close, volume, '
                'source, data_version, money, factor, n_source_bars, n_expected_bars, is_complete'
                ') VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                [
                    (inst, ts.to_pydatetime(), '15min', None, None, None, None, None, 'synthetic', 'v1', None, None, 0, 1, False)
                    for ts in grid_15m['timestamp_utc']
                ],
            )
        else:
            for col in ('open', 'high', 'low', 'close', 'volume'):
                conn.execute(f'ALTER TABLE market_bars_1d ALTER COLUMN {col} DROP NOT NULL')
            conn.execute(
                "UPDATE market_bars_1d SET open=NULL, high=NULL, low=NULL, close=NULL, "
                "volume=NULL, money=NULL, is_complete=FALSE WHERE instrument_id=? "
                "AND CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE)='2026-01-14'",
                [inst],
            )
    start, end = _utc_dt(date(2026, 1, 12), 0), _utc_dt(date(2026, 1, 16), 7)
    with _open_ro(db) as conn:
        feed = build_cn_equity_bars(conn, calendar=base_calendar).bar_feed
        with pytest.raises(NativeSchemaError, match=NATIVE_FACTOR_INVALID):
            feed.read_signal_bars([inst], freq, start_utc=start, end_utc=end, as_of_utc=end)
        if freq in ('1d', '15min'):
            raw_non_5m_halt = pd.DataFrame({
                'instrument_id': [inst], 'timestamp_utc': [pd.Timestamp('2026-01-14T07:00:00Z')],
                'frequency': [freq], 'open': [np.nan], 'high': [np.nan], 'low': [np.nan],
                'close': [np.nan], 'volume': [np.nan], 'money': [np.nan], 'factor': [np.nan],
                'pre_close': [10.5], 'high_limit': [11.55], 'low_limit': [9.45], 'paused': [1.0],
            })
            with pytest.raises(ValueError, match='pit_factor_missing_or_invalid'):
                feed.adjust_signal_bars(raw_non_5m_halt, as_of_utc=end)


@pytest.mark.parametrize('placeholder_factor', [None, 1.5], ids=['factor_null', 'factor_valid'])
def test_cb1_5min_halted_placeholder_works_through_factor_and_causal_gate(
    base_mini_db: Path, base_calendar, tmp_path: Path, placeholder_factor: object,
) -> None:
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from examples.cn_equity_bars import NativeIntradayVwapGapFactor

    db = _clone_db(
        base_mini_db, tmp_path / f'cb1_5m_halt_{placeholder_factor}.duckdb',
        ("UPDATE main.equity_adjustment_factors_1d SET factor=1.5 WHERE instrument_id='000002.XSHE' AND trade_date < DATE '2026-01-16'", []),
        ("UPDATE main.equity_adjustment_factors_1d SET factor=3.0 WHERE instrument_id='000002.XSHE' AND trade_date = DATE '2026-01-16'", []),
        ("UPDATE main.market_bars_5min SET open=open*0.5, high=high*0.5, low=low*0.5, close=close*0.5, volume=volume*2.0 "
         "WHERE instrument_id='000002.XSHE' AND CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE)=DATE '2026-01-16'", []),
    )
    db_clean = _clone_db(db, tmp_path / f'cb1_5m_clean_{placeholder_factor}.duckdb')
    with duckdb.connect(str(db)) as conn:
        _insert_5min_placeholder_day(
            conn, base_calendar, '000002.XSHE', date(2026, 1, 14),
            factor=placeholder_factor, paused=True, pre_close=10.5, high_limit=11.55, low_limit=9.45,
            is_complete=False,
        )
    cfg_5m = load_slot_config(CFG_DIR / 'slots' / '02_5min.yaml')
    with _open_ro(db) as conn, _open_ro(db_clean) as conn_clean:
        slot = build_slot_from_config(cfg_5m, connection=conn)
        slot_clean = build_slot_from_config(cfg_5m, connection=conn_clean)
        fac = NativeIntradayVwapGapFactor(
            None, 'vwap_halt', '2026-01-12', '2026-01-16',
            stock_pool=['000001.XSHE', '000002.XSHE'], slot=slot,
            data_frequency='5min', output_frequency='1d', analysis_mode='cross_sectional',
        )
        fac_clean = NativeIntradayVwapGapFactor(
            None, 'vwap_clean', '2026-01-12', '2026-01-16',
            stock_pool=['000001.XSHE', '000002.XSHE'], slot=slot_clean,
            data_frequency='5min', output_frequency='1d', analysis_mode='cross_sectional',
        )
        try:
            gate = verify_factor_causality(fac, n_truncations=2, n_pit_samples=1, use_cache=False)
            out = fac.get_factor_values(force_recalculate=True)
            out_clean = fac_clean.get_factor_values(force_recalculate=True)
            raw_last = fac.last_raw_data
        finally:
            fac.close()
            fac_clean.close()

    assert gate.ok is True and gate.causal_passed is True
    assert pd.isna(out.loc[pd.Timestamp('2026-01-14'), '000002.XSHE'])
    assert np.isfinite(out.loc[pd.Timestamp('2026-01-14'), '000001.XSHE'])
    pd.testing.assert_frame_equal(out, out_clean)

    halted_raw = raw_last.loc[
        raw_last['instrument_id'].eq('000002.XSHE') & raw_last['session_id'].eq('2026-01-14')
    ]
    assert len(halted_raw) == 48
    assert (~halted_raw['observed'].astype(bool)).all()
    assert halted_raw[['open', 'high', 'low', 'close', 'volume', 'money', 'pre_close', 'high_limit', 'low_limit']].isna().all().all()


# ---------------------------------------------------------------------------
# NERE-3519: SF-1 & SF-2 missing ref_security_master default spec & fail-closed
# ---------------------------------------------------------------------------
def test_sf1_missing_ref_security_master_default_spec_factor_and_causal_gate(
    base_mini_db: Path, base_calendar, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    import inspect
    import json
    from examples.cn_equity_bars import NativeDailyMomentumFactor
    from tools.agent_harness.cli import main as harness_main

    db = _clone_db(base_mini_db, tmp_path / 'no_master.duckdb', ('DROP TABLE main.ref_security_master', []))
    cfg_1d = load_slot_config(CFG_DIR / 'slots' / '01_daily.yaml')
    with _open_ro(db) as conn:
        slot = build_slot_from_config(cfg_1d, connection=conn)
        for code, expected_venue in (
            ('000001.XSHE', 'XSHE'),
            ('600519.XSHG', 'XSHG'),
            ('430047.XBEJ', 'XBEJ'),
            ('830799.BJSE', 'XBEJ'),
            ('OTHER', None),
        ):
            spec = slot.universe.instrument_spec(code)
            assert (spec.instrument_id, spec.asset_class, spec.currency, spec.lot_size, spec.contract_multiplier, spec.venue) == (
                code, 'equity', 'CNY', 100, 1.0, expected_venue
            )
            assert spec.listing_date is None and spec.delisting_date is None

        pools = slot.universe.resolve_period_pools(
            '2026-01-05', '2026-01-16', universe_id='000300.XSHG', filters=[],
            schedule={'unit': 'week', 'session': 1, 'boundary': 'query_window', 'include_previous': False},
        )
        assert pools and all(members == ['000001.XSHE', '600000.XSHG'] for members in pools.values())

        fac = NativeDailyMomentumFactor(
            None, 'mom_no_master', '2026-01-05', '2026-01-16',
            stock_pool=['000001.XSHE', '600000.XSHG'], slot=slot,
            data_frequency='1d', output_frequency='1d', analysis_mode='cross_sectional',
        )
        try:
            vals = fac.get_factor_values(force_recalculate=True)
        finally:
            fac.close()
        assert not vals.empty and np.isfinite(vals.to_numpy(dtype=float)).any()

    factor_src = Path(inspect.getsourcefile(NativeDailyMomentumFactor)).resolve()
    rc = harness_main([
        'verify-factor-causality', '--factor', str(factor_src),
        '--slot', str(CFG_DIR / 'slots' / '01_daily.yaml'), '--slot-db', str(db),
        '--instruments', '000001.XSHE,600000.XSHG',
        '--start-date', '2026-01-05', '--end-date', '2026-01-16',
        '--no-cache', '--analysis-mode', 'cross_sectional',
        '--n-truncations', '2', '--n-pit-samples', '1', '--on-failure', 'reject', '--seed', '12',
        '--output-root', str(tmp_path / 'gate_out'),
    ])
    captured = capsys.readouterr()
    assert rc == 0, captured.out + captured.err
    payload = json.loads(captured.out)
    assert payload['ok'] is True and payload['exit_code'] == 0


@pytest.mark.parametrize('case', ['missing_col', 'duplicate_row', 'resolve_all_a_no_table'])
def test_sf2_ref_security_master_fail_closed_preserved(
    base_mini_db: Path, base_calendar, tmp_path: Path, case: str,
) -> None:
    if case == 'missing_col':
        db = _clone_db(base_mini_db, tmp_path / 'bad_col.duckdb', ('ALTER TABLE main.ref_security_master DROP COLUMN instrument_id', []))
        with _open_ro(db) as conn:
            slot = build_cn_equity_bars(conn, calendar=base_calendar)
            with pytest.raises(MissingNativeFieldError, match='columns_missing:instrument_id'):
                slot.universe.instrument_spec('000001.XSHE')
    elif case == 'duplicate_row':
        db = _clone_db(
            base_mini_db, tmp_path / 'dup_row.duckdb',
            ("INSERT INTO main.ref_security_master SELECT * FROM main.ref_security_master WHERE instrument_id='000001.XSHE'", []),
        )
        with _open_ro(db) as conn:
            slot = build_cn_equity_bars(conn, calendar=base_calendar)
            with pytest.raises(ValueError, match='Duplicate ref_security_master'):
                slot.universe.instrument_spec('000001.XSHE')
    else:
        db = _clone_db(base_mini_db, tmp_path / 'no_master_u.duckdb', ('DROP TABLE main.ref_security_master', []))
        with _open_ro(db) as conn:
            slot = build_cn_equity_bars(conn, calendar=base_calendar)
            with pytest.raises(MissingNativeFieldError, match='table_missing'):
                slot.universe.resolve_universe('all_a', as_of_utc=_utc_dt(date(2026, 1, 9), 1, 30))


def test_configured_index_pool_reentry() -> None:
    """NERE-3519 R1 P1-2 (I4): configured named index pool exit and re-entry without ref_security_master."""
    from types import SimpleNamespace
    from backtest_and_analysis.analysis_runner.batch_workers import (
        _precalculate_dynamic_pools, parse_dynamic_pool_config,
    )
    from slots.cn_equity_bars.universe import CnEquityUniverse
    from utils.config import create_pool_configs_from_json
    from utils.session_calendar import SessionCalendar

    start, end = "2026-01-05", "2026-01-23"
    cal = SessionCalendar.from_verified_sessions(
        pd.bdate_range(start, end), start, end, calendar_id="XSHG", template_calendar="XSHG",
    )
    a, b = "000001.XSHE", "600000.XSHG"
    expected = {"2026-01-07": [a, b], "2026-01-14": [b], "2026-01-21": [a, b]}
    raw = {"dynamic_pools": {"alias": {"universe_id": " 000300.XSHG ", "rebalance_schedule": "weekly"}}}
    pools = parse_dynamic_pool_config({"dynamic_pools": create_pool_configs_from_json(raw)})
    with duckdb.connect(":memory:") as conn:
        conn.execute("CREATE TABLE index_constituents_daily (index_code VARCHAR, instrument_id VARCHAR, trade_date DATE)")
        conn.executemany(
            "INSERT INTO index_constituents_daily VALUES ('000300.XSHG', ?, ?)",
            [(member, day) for day, members in expected.items() for member in members],
        )
        slot = SimpleNamespace(
            market_db_profile=None,
            bar_feed=SimpleNamespace(provider_kind="cn_equity_bars"),
            universe=CnEquityUniverse(conn, cal),
        )
        cfg = {"_slot": slot, "start_date": start, "end_date": end}
        assert _precalculate_dynamic_pools(cfg, pools) == {"alias": expected}


# ---------------------------------------------------------------------------
# NERE-3539: Scope-Bound bar_grid one_pass / same_anchor_pit_replay & R1
# ---------------------------------------------------------------------------
def _build_16d_native_db(
    db_path: Path,
    *,
    scale_k: float = 1.0,
    future_shock_after_idx: int | None = None,
    with_revision: bool = True,
) -> tuple[Path, list[str]]:
    """Build a compact 4-stock x 16-session native cn_equity_bars DuckDB for NERE-3539 tests."""
    from utils.bars.catalog import create_bar_table
    from utils.data_revision import advance_revision
    from utils.session_calendar import SessionCalendar
    from utils.time_axis import BarSchedule

    open_days = [d.date() for d in pd.bdate_range("2026-01-05", periods=16)]
    all_days = [d.date() for d in pd.date_range(open_days[0], open_days[-1])]
    open_set = set(open_days)
    cal = SessionCalendar.from_verified_sessions(
        [pd.Timestamp(d) for d in open_days], open_days[0].isoformat(), open_days[-1].isoformat(),
        calendar_id="XSHG", template_calendar="XSHG",
    )
    sched_1d = BarSchedule(cal, "1d")
    d_starts = {d: sched_1d.for_session(d.isoformat())["start_utc"].iloc[0].to_pydatetime() for d in open_days}
    insts = ("000001.XSHE", "000002.XSHE", "600000.XSHG", "600001.XSHG")
    base_px = {"000001.XSHE": 20.0, "000002.XSHE": 12.0, "600000.XSHG": 30.0, "600001.XSHG": 15.0}

    with duckdb.connect(str(db_path)) as conn:
        for freq in ("1d", "1w"):
            create_bar_table(conn, freq)
        conn.execute("""
            CREATE TABLE main.equity_adjustment_factors_1d (
                instrument_id VARCHAR, trade_date DATE, factor DOUBLE, ref_date DATE,
                source VARCHAR DEFAULT 'synthetic', data_version VARCHAR DEFAULT 'v1'
            );
            CREATE TABLE main.equity_daily_limits_and_halt (
                instrument_id VARCHAR, trade_date DATE, paused BOOLEAN,
                high_limit DOUBLE, low_limit DOUBLE, pre_close DOUBLE,
                source VARCHAR DEFAULT 'synthetic', data_version VARCHAR DEFAULT 'v1'
            );
            CREATE TABLE main.ref_trading_calendar (
                calendar_id VARCHAR, trade_date DATE, is_open BOOLEAN,
                prev_trade_date DATE, next_trade_date DATE, source VARCHAR DEFAULT 'synthetic'
            );
            CREATE TABLE main.ref_security_master (
                instrument_id VARCHAR, display_name VARCHAR, short_name VARCHAR,
                list_date DATE, delist_date DATE, exchange VARCHAR, board VARCHAR, security_type VARCHAR,
                source VARCHAR DEFAULT 'synthetic', data_version VARCHAR DEFAULT 'v1'
            );
        """)
        cal_rows = [
            ("XSHG", d, d in open_set,
             next((x for x in reversed(open_days) if x < d), None),
             next((x for x in open_days if x > d), None))
            for d in all_days
        ]
        conn.executemany("INSERT INTO main.ref_trading_calendar VALUES (?,?,?,?,?,'synthetic')", cal_rows)
        sec_rows = [
            (inst, inst, inst, date(2020, 1, 2), None, "XSHE" if inst.endswith("XSHE") else "XSHG", "main", "stock")
            for inst in insts
        ]
        conn.executemany("INSERT INTO main.ref_security_master VALUES (?,?,?,?,?,?,?,?,'synthetic','v1')", sec_rows)

        bars_1d, adj_rows, halt_rows = [], [], []
        for idx, d in enumerate(open_days):
            for j, inst in enumerate(insts):
                is_halted = inst == "000002.XSHE" and idx == 7
                fac = 2.0 if (inst == "000001.XSHE" and idx >= 8) else (1.5 if (inst == "600000.XSHG" and idx >= 12) else 1.0)
                split_mult = 1.0 / fac
                trend = 1.0 + 0.03 * idx + 0.015 * np.sin(idx + j)
                shock_px = 1e6 if (future_shock_after_idx is not None and idx > future_shock_after_idx) else 1.0
                shock_vol = 0.0 if (future_shock_after_idx is not None and idx > future_shock_after_idx and j == 0) else 1.0
                raw_c = base_px[inst] * trend * split_mult * scale_k * shock_px
                raw_v = ((1000.0 + 25.0 * idx) * fac / scale_k) * shock_vol
                adj_rows.append((inst, d, fac, open_days[-1]))
                halt_rows.append((inst, d, is_halted, raw_c * 1.1, raw_c * 0.9, raw_c / 1.01))
                if not is_halted:
                    bars_1d.append((
                        inst, d_starts[d], "1d", raw_c * 0.99, raw_c * 1.02, raw_c * 0.98, raw_c, raw_v,
                        "synthetic", "v1", raw_c * raw_v, None, 48, 48, True,
                    ))
        bars_1w = []
        sched_1w = BarSchedule(cal, "1w")
        d_by_inst_day = {(r[0], d): r for d, rows_d in [(open_days[i], [b for b in bars_1d if b[1] == d_starts[open_days[i]]]) for i in range(len(open_days))] for r in rows_d}
        for sid in cal.bar_grid("1w")["session_id"]:
            w_start = sched_1w.for_session(sid)["start_utc"].iloc[0].to_pydatetime()
            wk_days = [s.session_date for s in cal._week_on(sid, "ETH")]
            for inst in ("000001.XSHE", "600000.XSHG"):
                sub = [d_by_inst_day[(inst, date.fromisoformat(wd))] for wd in wk_days if (inst, date.fromisoformat(wd)) in d_by_inst_day]
                bars_1w.append((
                    inst, w_start, "1w",
                    sub[0][3], max(r[4] for r in sub), min(r[5] for r in sub), sub[-1][6],
                    sum(r[7] for r in sub), "synthetic", "v1", sum(r[10] for r in sub), None, len(sub), len(sub), True,
                ))
        bar_col_sql = "instrument_id, timestamp_utc, frequency, open, high, low, close, volume, source, data_version, money, factor, n_source_bars, n_expected_bars, is_complete"
        conn.executemany(f"INSERT INTO main.market_bars_1d({bar_col_sql}) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", bars_1d)
        conn.executemany(f"INSERT INTO main.market_bars_1w({bar_col_sql}) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", bars_1w)
        conn.executemany("INSERT INTO main.equity_adjustment_factors_1d VALUES (?,?,?,?,'synthetic','v1')", adj_rows)
        conn.executemany("INSERT INTO main.equity_daily_limits_and_halt VALUES (?,?,?,?,?,?,'synthetic','v1')", halt_rows)
        if with_revision:
            advance_revision(conn)

    embed_market_db_profile(
        db_path,
        make_cn_equity_bars_profile(coverage_start=open_days[0].isoformat(), coverage_end=open_days[-1].isoformat()),
    )
    return db_path, [d.isoformat() for d in open_days]


@pytest.fixture(scope="module")
def native_16d_db(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str]]:
    return _build_16d_native_db(tmp_path_factory.mktemp("cn_eq_16d") / "native_16d.duckdb")


def _make_native_ratio_factor(calls: list[int], *, contract=None, aux_features=None, causal_flag=True):
    from utils.factor_base import FactorBase

    class _NativeRatioBarFactor(FactorBase):
        CAUSAL_VECTORIZED = causal_flag
        FACTOR_CONTRACT = contract
        AUX_FEATURES = aux_features

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            calls.append(len(data))
            ordered = data.sort_values(["instrument_id", "timestamp_utc"])
            ma3 = ordered.groupby("instrument_id", sort=False)["close"].transform(lambda s: s.rolling(3, min_periods=2).mean())
            val = (ordered["close"] / ma3) - 1.0 + 1e-6 * (ordered["close"] * ordered["volume"])
            return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=val.reindex(data.index))

        def _get_cache_inputs(self) -> dict:
            return {"kind": "native_ratio_ma3"}

    return _NativeRatioBarFactor


def _make_native_nominal_factor(calls: list[int]):
    from utils.factor_base import FactorBase

    class _NativeNominalBarFactor(FactorBase):
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            calls.append(len(data))
            ordered = data.sort_values(["instrument_id", "timestamp_utc"])
            diff = ordered.groupby("instrument_id", sort=False)["close"].transform(lambda s: s - s.shift(1))
            return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=diff.reindex(data.index))

        def _get_cache_inputs(self) -> dict:
            return {"kind": "native_nominal_diff"}

    return _NativeNominalBarFactor


def test_nere3539_c1a_one_pass_prefix_invariance_under_future_shock(
    native_16d_db: tuple[Path, list[str]], tmp_path: Path,
) -> None:
    """NERE-3539 C1-a (I1): Scope-Bound bar_grid one_pass preserves historical prefix under extreme future shock."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    base_db, days = native_16d_db
    cut_idx = 10
    shock_db = _clone_db(
        base_db, tmp_path / "shock_16d.duckdb",
        ("UPDATE main.market_bars_1d SET open=open*1e6, high=high*1e6, low=low*1e6, close=close*1e6 "
         "WHERE CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE) > ?", [date.fromisoformat(days[cut_idx])]),
        ("UPDATE main.market_bars_1d SET volume=0.0, money=0.0 "
         "WHERE instrument_id='000001.XSHE' AND CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE) > ?", [date.fromisoformat(days[cut_idx])]),
    )
    insts = ["000001.XSHE", "000002.XSHE", "600000.XSHG", "600001.XSHG"]
    base_pools = {days[0]: insts, days[6]: ["000001.XSHE", "600000.XSHG", "600001.XSHG"], days[11]: insts}
    shock_pools = {days[0]: insts, days[6]: ["000001.XSHE", "600000.XSHG", "600001.XSHG"], days[11]: ["000001.XSHE"]}

    c_base, c_shock = [], []
    with _open_ro(base_db) as conn_b, _open_ro(shock_db) as conn_s:
        slot_b = build_cn_equity_bars(conn_b, frequency="1d")
        slot_s = build_cn_equity_bars(conn_s, calendar=slot_b.calendar, frequency="1d")
        f_base = _make_native_ratio_factor(c_base)(
            None, "c1a_base", days[0], days[-1], stock_pool=insts, slot=slot_b,
            data_frequency="1d", analysis_mode="cross_sectional", use_dynamic_pool=True,
            stock_pools_by_period=base_pools, dynamic_pool_mode="factor",
        )
        f_shock = _make_native_ratio_factor(c_shock)(
            None, "c1a_shock", days[0], days[-1], stock_pool=insts, slot=slot_s,
            data_frequency="1d", analysis_mode="cross_sectional", use_dynamic_pool=True,
            stock_pools_by_period=shock_pools, dynamic_pool_mode="factor",
        )
        g_base = verify_factor_causality(f_base, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False)
        g_shock = verify_factor_causality(f_shock, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False)
        assert g_base.ok and g_base.causal_passed and g_base.resolved_mode == "vectorized" and g_base.resolved_reason == "dynamic_pit_one_pass"
        assert g_shock.ok and g_shock.causal_passed and g_shock.resolved_mode == "vectorized"
        c_base.clear(); c_shock.clear()

        out_base = f_base.get_factor_values(force_recalculate=True)
        out_shock = f_shock.get_factor_values(force_recalculate=True)

    assert len(c_base) == 1 and len(c_shock) == 1
    assert f_base.last_slot_execution_mode == "vectorized"
    assert f_base.last_performance_metrics["pit_execution_mode"] == "one_pass"
    assert out_base.attrs["factor_input_fingerprint"]["pit_execution_mode"] == "one_pass"

    prefix_b = out_base.loc[out_base.index.tz_convert("Asia/Shanghai").normalize() <= pd.Timestamp(days[cut_idx], tz="Asia/Shanghai")]
    prefix_s = out_shock.loc[out_shock.index.tz_convert("Asia/Shanghai").normalize() <= pd.Timestamp(days[cut_idx], tz="Asia/Shanghai")]
    pd.testing.assert_frame_equal(prefix_b, prefix_s, check_exact=False, rtol=1e-7, atol=1e-9)
    np.testing.assert_array_equal(prefix_b.isna(), prefix_s.isna())


def test_nere3539_c1a_one_pass_matches_pit_replay(native_16d_db: tuple[Path, list[str]]) -> None:
    """NERE-3539 C1-a / R1 P1-3 (I1): Scope-Bound bar_grid one_pass matches full reference pit_replay within <2s."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    base_db, days = native_16d_db
    stocks = ["000001.XSHE", "000002.XSHE", "600000.XSHG", "600001.XSHG"]
    pools = {days[0]: stocks, days[6]: [stocks[0], *stocks[2:]], days[11]: stocks}
    c_fast, c_ref = [], []
    with _open_ro(base_db) as conn:
        cfg = dict(
            stock_pool=stocks, slot=build_cn_equity_bars(conn, frequency="1d"),
            data_frequency="1d", analysis_mode="cross_sectional", use_dynamic_pool=True,
            stock_pools_by_period=pools, dynamic_pool_mode="factor",
        )
        fast = _make_native_ratio_factor(c_fast)(None, "c1a_fast", days[0], days[-1], **cfg)
        ref = _make_native_ratio_factor(c_ref)(None, "c1a_ref", days[0], days[-1], **cfg, slot_execution_mode="pit_replay")
        gate = verify_factor_causality(fast, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False)
        assert gate.resolved_reason == "dynamic_pit_one_pass"
        c_fast.clear(); c_ref.clear()
        actual = fast.get_factor_values(force_recalculate=True)
        expected = ref.get_factor_values(force_recalculate=True)
    assert len(c_fast) == 1 and len(c_ref) == len(days)
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, atol=1e-9, rtol=1e-7)


@pytest.mark.parametrize(
    "mutation",
    ["end_date", "start_date", "calendar_hash", "data_revision", "feed_revision", "dynamic_pool_mode", "stock_pools_hash", "missing_revision"],
)
def test_nere3539_c1b_scope_bound_rejects_cross_window_and_scope_drift(
    native_16d_db: tuple[Path, list[str]], tmp_path: Path, mutation: str,
) -> None:
    """NERE-3539 C1-b (I1): Scope-Bound admission rejects one_pass when any of the 6 scope keys drifts, feed switches DB, or revision is missing."""
    from dataclasses import replace
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.data_revision import advance_revision
    from utils.factor_base import FactorBase
    from utils.factor_core.slot_execution_mode import resolve_slot_execution_mode

    base_db, days = native_16d_db
    insts = ["000001.XSHE", "000002.XSHE", "600000.XSHG"]
    pools = {days[0]: insts, days[5]: ["000001.XSHE", "600000.XSHG"]}

    if mutation == "feed_revision":
        # Gate 1 R1 P0-1: retaining factor.db_connection while swapping slot.bar_feed to a revised DB must fail closed.
        stock = "000001.XSHE"
        revised = _clone_db(base_db, tmp_path / "revised_feed.duckdb", (
            "UPDATE main.market_bars_1d SET volume = 0 WHERE instrument_id = ?", [stock],
        ))
        with duckdb.connect(str(revised)) as writer:
            advance_revision(writer)
        with _open_ro(base_db) as original, _open_ro(revised) as changed:
            slot = build_cn_equity_bars(original, frequency="1d")
            calls_p0: list[int] = []
            factor = _make_native_ratio_factor(calls_p0)(
                original, "revision", days[0], days[-1],
                stock_pool=[stock, "600000.XSHG"], slot=slot,
                data_frequency="1d", analysis_mode="cross_sectional",
            )
            from backtest_and_analysis.evaluation.causal_gate_cache import _resolve_reliable_data_revision
            rev_before = _resolve_reliable_data_revision(factor, factor.slot)
            report = verify_factor_causality(factor, use_cache=False, n_truncations=1, n_pit_samples=1)
            assert report.causal_passed is True and report.price_scale_invariant is True
            factor.slot = build_cn_equity_bars(changed, calendar=slot.calendar, frequency="1d")
            assert _resolve_reliable_data_revision(factor, factor.slot) != rev_before
            calls_p0.clear()
            factor.get_factor_values(force_recalculate=True)
            assert factor.last_performance_metrics["pit_execution_mode"] == "pit_replay"
            assert len(calls_p0) == len(days)
        return

    if mutation == "missing_revision":
        no_rev_db = _clone_db(base_db, tmp_path / "no_rev.duckdb", ("DROP TABLE meta.cache_revision", []))
        with duckdb.connect(str(no_rev_db)) as conn:
            slot = build_cn_equity_bars(conn, frequency="1d")
            calls: list[int] = []
            fac = _make_native_ratio_factor(calls)(
                None, "c1b_norev", days[0], days[9], stock_pool=insts, slot=slot,
                data_frequency="1d", analysis_mode="cross_sectional",
            )
            gate = verify_factor_causality(fac, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False)
            assert gate.ok and gate.causal_passed and gate.resolved_mode == "pit_replay"
            assert getattr(fac, "_causal_gate_scope", None) is None
            calls.clear()
            fac.get_factor_values(force_recalculate=True)
            assert fac.last_slot_execution_mode == "pit_replay" and len(calls) == 10
        return

    db_use = _clone_db(base_db, tmp_path / "rev_bump.duckdb") if mutation == "data_revision" else base_db
    with _open_ro(db_use) as conn:
        slot = build_cn_equity_bars(conn, frequency="1d")
        calls = []
        fac = _make_native_ratio_factor(calls)(
            None, f"c1b_{mutation}", days[1], days[9], stock_pool=insts, slot=slot,
            data_frequency="1d", analysis_mode="cross_sectional", use_dynamic_pool=True,
            stock_pools_by_period=pools, dynamic_pool_mode="factor",
        )
        gate = verify_factor_causality(fac, n_truncations=2, n_pit_samples=1, seed=7, use_cache=False)
        assert gate.ok and gate.resolved_mode == "vectorized" and isinstance(fac._causal_gate_scope, dict)

        if mutation == "end_date":
            fac.end_date = days[-1]
        elif mutation == "start_date":
            fac.start_date = days[0]
        elif mutation == "calendar_hash":
            fac.calendar_hash = "0" * 64
        elif mutation == "data_revision":
            fac.source_revision = "rev_mutated_v2"
        elif mutation == "dynamic_pool_mode":
            fac.dynamic_pool_mode = "raw"
        elif mutation == "stock_pools_hash":
            fac.stock_pools_by_period = {days[0]: insts, days[5]: ["000001.XSHE"]}

        mode, reason = resolve_slot_execution_mode(fac, FactorBase, bar_grid=True)
        assert mode == "pit_replay" and f"causal_gate_scope_mismatch:{mutation}" in reason
        calls.clear()
        fac.get_factor_values(force_recalculate=True)
        assert fac.last_slot_execution_mode == "pit_replay"
        assert fac.last_performance_metrics["pit_execution_mode"] == "pit_replay"
        assert len(calls) > 1

    if mutation == "data_revision":
        with duckdb.connect(str(db_use)) as wconn:
            advance_revision(wconn)
        with _open_ro(db_use) as rconn:
            fac.slot = replace(slot, bar_feed=build_cn_equity_bars(rconn, frequency="1d").bar_feed)
            fac.source_revision = None
            mode2, reason2 = resolve_slot_execution_mode(fac, FactorBase, bar_grid=True)
            assert mode2 == "pit_replay" and "causal_gate_scope_mismatch:data_revision" in reason2


@pytest.mark.parametrize("pool_mode", ["factor", "raw", "both"])
def test_nere3539_c3_dynamic_pool_reentry_one_pass_matches_pit_replay(
    native_16d_db: tuple[Path, list[str]], pool_mode: str,
) -> None:
    """NERE-3539 C3 (I4): [0..4] in-pool, [5..9] out-of-pool, [10..15] re-entry matches pit_replay with 0 drift across A/B pool modes."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    base_db, days = native_16d_db
    insts = ["000001.XSHE", "000002.XSHE", "600000.XSHG", "600001.XSHG"]
    reentry_pools = {
        days[0]: ["000001.XSHE", "000002.XSHE", "600000.XSHG", "600001.XSHG"],
        days[5]: ["000002.XSHE", "600000.XSHG", "600001.XSHG"],
        days[10]: ["000001.XSHE", "000002.XSHE", "600000.XSHG", "600001.XSHG"],
    }
    c_fast, c_ref = [], []
    with _open_ro(base_db) as conn:
        slot = build_cn_equity_bars(conn, frequency="1d")
        common = dict(
            stock_pool=insts, slot=slot, data_frequency="1d", analysis_mode="cross_sectional",
            use_dynamic_pool=True, stock_pools_by_period=reentry_pools, dynamic_pool_mode=pool_mode,
        )
        f_fast = _make_native_ratio_factor(c_fast)(None, f"c3_fast_{pool_mode}", days[0], days[-1], **common)
        f_ref = _make_native_ratio_factor(c_ref)(None, f"c3_ref_{pool_mode}", days[0], days[-1], **common, slot_execution_mode="pit_replay")
        gate = verify_factor_causality(f_fast, n_truncations=2, n_pit_samples=2, seed=11, use_cache=False)
        assert gate.ok and gate.resolved_mode == "vectorized"
        c_fast.clear(); c_ref.clear()
        out_fast = f_fast.get_factor_values(force_recalculate=True)
        out_ref = f_ref.get_factor_values(force_recalculate=True)

    assert len(c_fast) == 1 and len(c_ref) == len(days)
    pd.testing.assert_frame_equal(out_fast, out_ref, check_exact=False, rtol=1e-7, atol=1e-9)
    np.testing.assert_array_equal(out_fast.isna(), out_ref.isna())
    # Out-of-pool [5..9] must be NaN for 000001.XSHE in all modes.
    assert out_fast["000001.XSHE"].iloc[5:10].isna().all()
    # Re-entry day 10: Class A ('factor') preserves out-of-pool history -> finite on day 10; Class B ('raw'/'both') masks input -> NaN on day 10, finite on day 11.
    if pool_mode == "factor":
        assert np.isfinite(out_fast["000001.XSHE"].iloc[10])
    else:
        assert pd.isna(out_fast["000001.XSHE"].iloc[10])
        assert np.isfinite(out_fast["000001.XSHE"].iloc[11])


@pytest.mark.parametrize("scale_k", [0.01, 3.7, 100.0])
def test_nere3539_c4_i7_scale_invariance_under_one_pass(
    native_16d_db: tuple[Path, list[str]], tmp_path: Path, scale_k: float,
) -> None:
    """NERE-3539 C4-1 (I7): OHLC * k and volume / k leaves one_pass output invariant within tolerance."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    base_db, days = native_16d_db
    scaled_db = _clone_db(
        base_db, tmp_path / f"scale_{scale_k}.duckdb",
        ("UPDATE main.market_bars_1d SET open=open*?, high=high*?, low=low*?, close=close*?, volume=volume/?",
         [scale_k, scale_k, scale_k, scale_k, scale_k]),
    )
    insts = ["000001.XSHE", "000002.XSHE", "600000.XSHG"]
    c0, c1 = [], []
    with _open_ro(base_db) as conn0, _open_ro(scaled_db) as conn1:
        s0 = build_cn_equity_bars(conn0, frequency="1d")
        s1 = build_cn_equity_bars(conn1, calendar=s0.calendar, frequency="1d")
        f0 = _make_native_ratio_factor(c0)(
            None, "c4_base", days[0], days[-1], stock_pool=insts, slot=s0,
            data_frequency="1d", analysis_mode="cross_sectional",
        )
        f1 = _make_native_ratio_factor(c1)(
            None, f"c4_k_{scale_k}", days[0], days[-1], stock_pool=insts, slot=s1,
            data_frequency="1d", analysis_mode="cross_sectional",
        )
        assert verify_factor_causality(f0, n_truncations=1, n_pit_samples=1, seed=5, use_cache=False).resolved_mode == "vectorized"
        assert verify_factor_causality(f1, n_truncations=1, n_pit_samples=1, seed=5, use_cache=False).resolved_mode == "vectorized"
        c0.clear(); c1.clear()
        out0 = f0.get_factor_values(force_recalculate=True)
        out1 = f1.get_factor_values(force_recalculate=True)
    assert len(c0) == 1 and len(c1) == 1
    pd.testing.assert_frame_equal(out0, out1, check_exact=False, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("reject_case", ["psi_false", "contract_psi_false", "aux_revision", "weekly_1w", "explicit_pit_window", "contract_lookback"])
def test_nere3539_c4_fail_closed_rejection_and_same_anchor_parity(
    native_16d_db: tuple[Path, list[str]], reject_case: str,
) -> None:
    """NERE-3539 C4-2 / R1 P0-2 (I7): non-admissible conditions mechanically reject one_pass/folding; same_anchor_pit_replay matches pit_replay."""
    from dataclasses import replace
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.contracts.factor_contract import FactorContract
    from utils.factor_base import FactorBase
    from utils.factor_core.slot_execution_mode import resolve_slot_execution_mode

    base_db, days = native_16d_db
    insts = ["000001.XSHE", "600000.XSHG"]
    with _open_ro(base_db) as conn:
        freq = "1w" if reject_case == "weekly_1w" else "1d"
        slot = build_cn_equity_bars(conn, frequency=freq)
        if reject_case == "contract_lookback":
            class _CumulativeBars(FactorBase):
                CAUSAL_VECTORIZED = True
                FACTOR_CONTRACT = FactorContract(lookback_sessions=3)
                def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
                    counts = data.groupby("instrument_id").cumcount().astype(float)
                    return data[["timestamp_utc", "instrument_id"]].assign(factor_value=counts)

            cfg = dict(stock_pool=insts, slot=slot, data_frequency="1d", analysis_mode="cross_sectional")
            fac = _CumulativeBars(None, "lookback", days[0], days[-1], **cfg)
            ref = _CumulativeBars(None, "ref", days[0], days[-1], **cfg, slot_execution_mode="pit_replay")
            assert verify_factor_causality(fac, use_cache=False, n_truncations=1, n_pit_samples=1).causal_passed
            expected = ref.get_factor_values(force_recalculate=True)
            actual = fac.get_factor_values(force_recalculate=True)
            assert expected[insts[0]].iloc[3] == 2.0
            assert fac.last_performance_metrics["pit_execution_mode"] == "pit_replay"
            pd.testing.assert_frame_equal(actual, expected)
            return
        if reject_case == "aux_revision":
            class _RevisingAux:
                has_historical_revision = True
                def read_aux_features(self, grid, *, features):
                    return grid[["instrument_id", "timestamp_utc", "session_id"]].assign(available_at_utc=grid["timestamp_utc"])
            slot = replace(slot, aux_features=_RevisingAux())

        calls, ref_calls = [], []
        if reject_case == "psi_false":
            cls, ref_cls = _make_native_nominal_factor(calls), _make_native_nominal_factor(ref_calls)
            kw: dict = {}
        elif reject_case == "contract_psi_false":
            contract = FactorContract(price_scale_invariant=False)
            cls = _make_native_ratio_factor(calls, contract=contract)
            ref_cls = _make_native_ratio_factor(ref_calls, contract=contract)
            kw = {}
        elif reject_case == "explicit_pit_window":
            cls, ref_cls = _make_native_ratio_factor(calls), _make_native_ratio_factor(ref_calls)
            kw = {"pit_window": 4}
        else:
            cls, ref_cls = _make_native_ratio_factor(calls), _make_native_ratio_factor(ref_calls)
            kw = {}

        fac = cls(None, f"c4_{reject_case}", days[0], days[-1], stock_pool=insts, slot=slot, data_frequency=freq, analysis_mode="cross_sectional", **kw)
        ref = ref_cls(None, f"c4_ref_{reject_case}", days[0], days[-1], stock_pool=insts, slot=slot, data_frequency=freq, analysis_mode="cross_sectional", slot_execution_mode="pit_replay", **kw)

        if reject_case == "weekly_1w":
            from utils.factor_core.slot_execution_mode import build_causal_gate_scope
            fac._causal_gate_passed = True
            fac._causal_gate_price_scale_invariant = True
            fac._causal_gate_scope = build_causal_gate_scope(fac)
            mode, reason = resolve_slot_execution_mode(fac, FactorBase, bar_grid=True)
            assert mode == "pit_replay" and "weekly_intraweek_split_revision" in reason
        else:
            gate = verify_factor_causality(fac, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False)
            assert gate.ok and gate.resolved_mode == "pit_replay" and gate.fast_path_allowed is False
            mode, _ = resolve_slot_execution_mode(fac, FactorBase, bar_grid=True)
            assert mode == "pit_replay"

        calls.clear(); ref_calls.clear()
        out = fac.get_factor_values(force_recalculate=True)
        out_ref = ref.get_factor_values(force_recalculate=True)
        assert fac.last_slot_execution_mode == "pit_replay"
        pd.testing.assert_frame_equal(out, out_ref, check_exact=False, rtol=1e-7, atol=1e-9)
        if reject_case in ("psi_false", "contract_psi_false"):
            assert fac.last_performance_metrics["pit_execution_mode"] == "same_anchor_pit_replay"
            # 16 days with 2 split boundaries (day 8 & day 12) folds into 3 anchor segments instead of 16.
            assert len(calls) == 3 and len(ref_calls) == len(days)
        else:
            assert fac.last_performance_metrics["pit_execution_mode"] == "pit_replay"


def test_nere3539_r1_slot_replay_no_attrs_deepcopy_and_bool_is_complete(
    native_16d_db: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3539 R1: _apply_dynamic_pit_slice avoids copy.deepcopy on attrs, preserves bool is_complete, and feed interns strings."""
    import copy as copy_mod
    from utils.factor_core import bar_bridge, slot_replay

    base_db, days = native_16d_db
    insts = ["000001.XSHE", "000002.XSHE", "600000.XSHG"]
    with _open_ro(base_db) as conn:
        slot = build_cn_equity_bars(conn, frequency="1d")
        fac = _make_native_ratio_factor([])(
            None, "r1_probe", days[0], days[-1], stock_pool=insts, slot=slot,
            data_frequency="1d", analysis_mode="cross_sectional",
        )
        bars, aligned, _ = bar_bridge._read_slot_bars_uncached(fac, adjust_signal=False)
        assert aligned["is_complete"].dtype == np.dtype("bool")
        assert (~aligned.loc[~aligned["observed"], "is_complete"]).all()
        assert aligned.attrs is not bars.attrs and aligned.attrs["calendar_hash"] is not bars.attrs["calendar_hash"]
        # Interned string keys share identity across repeated rows.
        a_insts = [v for v in bars["instrument_id"].tolist() if v == "000001.XSHE"]
        assert len(a_insts) > 1 and all(v is a_insts[0] for v in a_insts)

        deepcopy_calls = [0]
        orig_deepcopy = copy_mod.deepcopy

        def _counting_deepcopy(obj, *a, **kw):
            deepcopy_calls[0] += 1
            return orig_deepcopy(obj, *a, **kw)

        monkeypatch.setattr(copy_mod, "deepcopy", _counting_deepcopy)
        cutoff = aligned["timestamp_utc"].max()
        key = "000001.XSHE"
        before = aligned.attrs["calendar_hash"][key]
        got_bars, got_raw = slot_replay._apply_dynamic_pit_slice(
            fac, slot, bars, aligned, cutoff, set(insts), set(insts),
        )
        assert deepcopy_calls[0] == 0
        assert got_raw.attrs is not aligned.attrs and got_raw.attrs is not got_bars.attrs
        assert got_raw.attrs["calendar_hash"] is not aligned.attrs["calendar_hash"]
        got_raw.attrs["calendar_hash"][key] = "mutated"
        assert aligned.attrs["calendar_hash"][key] == before
        assert got_raw["is_complete"].dtype == np.dtype("bool")


def test_nere3539_explicit_pit_does_not_reuse_folded_slot_cache(
    native_16d_db: tuple[Path, list[str]], tmp_path: Path,
) -> None:
    """NERE-3539 R1 P1-1: explicit pit_replay must not hit pre-read cache written by same_anchor_pit_replay."""
    from dataclasses import replace
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    db, days = native_16d_db
    calls: list[int] = []
    with _open_ro(db) as conn:
        slot = replace(build_cn_equity_bars(conn, frequency="1d"), slot_data_fingerprint="synth-revision-v1")
        factor = _make_native_nominal_factor(calls)(
            None, "cache", days[0], days[-1],
            stock_pool=["000001.XSHE", "600000.XSHG"], slot=slot, data_frequency="1d",
            analysis_mode="cross_sectional", slot_config_hash="native-v1", cache_dir=str(tmp_path),
        )
        assert verify_factor_causality(factor, use_cache=False, n_truncations=1, n_pit_samples=1, seed=7).causal_passed
        factor.get_factor_values(force_recalculate=True)
        assert factor.last_performance_metrics["pit_execution_mode"] == "same_anchor_pit_replay"
        factor.slot_execution_mode = "pit_replay"
        calls.clear()
        values = factor.get_factor_values()
        assert len(calls) == len(days)
        assert factor.last_performance_metrics["slot_cache_hit"] is False
        assert factor.last_performance_metrics["pit_execution_mode"] == "pit_replay"
        assert values.attrs["factor_input_fingerprint"]["pit_execution_mode"] == "pit_replay"


# ---------------------------------------------------------------------------
# NERE-3551 (F2): get_factor_values_unfiltered dynamic_pool_mode='factor' scope
# ---------------------------------------------------------------------------
def test_nere3551_f2a_unfiltered_dynamic_factor_mode_unlocks_one_pass(
    native_16d_db: tuple[Path, list[str]],
) -> None:
    """NERE-3551 F2-a (I1/I4): unfiltered & chunked(0) unlock one_pass in factor mode and match pit_replay."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    base_db, days = native_16d_db
    insts = ["000001.XSHE", "000002.XSHE", "600000.XSHG", "600001.XSHG"]
    reentry_pools = {
        days[0]: list(insts),
        days[5]: ["000002.XSHE", "600000.XSHG", "600001.XSHG"],
        days[10]: list(insts),
    }
    c_fast, c_ref = [], []
    with _open_ro(base_db) as conn:
        slot = build_cn_equity_bars(conn, frequency="1d")
        common = dict(
            stock_pool=insts, slot=slot, data_frequency="1d", analysis_mode="cross_sectional",
            use_dynamic_pool=True, stock_pools_by_period=reentry_pools, dynamic_pool_mode="factor",
        )
        f_fast = _make_native_ratio_factor(c_fast)(None, "f2a_fast", days[0], days[-1], **common)
        f_ref = _make_native_ratio_factor(c_ref)(
            None, "f2a_ref", days[0], days[-1], **common, slot_execution_mode="pit_replay",
        )
        gate = verify_factor_causality(f_fast, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False)
        assert gate.ok and gate.resolved_mode == "vectorized" and gate.resolved_reason == "dynamic_pit_one_pass"

        c_fast.clear()
        out_unfiltered = f_fast.get_factor_values_unfiltered()
        assert len(c_fast) == 1
        assert f_fast.last_slot_execution_mode == "vectorized"
        assert f_fast.last_performance_metrics["pit_execution_mode"] == "one_pass"

        c_fast.clear()
        out_chunked0 = f_fast.get_factor_values_unfiltered_chunked(0)
        assert len(c_fast) == 1
        assert f_fast.last_slot_execution_mode == "vectorized"
        assert f_fast.last_performance_metrics["pit_execution_mode"] == "one_pass"

        c_ref.clear()
        ref_unfiltered = f_ref.get_factor_values_unfiltered()
        assert len(c_ref) == len(days)

        # Out-of-pool T-1 cell (day 9 before day-10 re-entry) is finite in unfiltered union output.
        assert np.isfinite(out_unfiltered["000001.XSHE"].iloc[9])
        for actual in (out_unfiltered, out_chunked0):
            np.testing.assert_array_equal(actual.isna(), ref_unfiltered.isna())
            pd.testing.assert_frame_equal(actual, ref_unfiltered, check_exact=False, atol=1e-9, rtol=1e-7)

        # Subsequent filtered get_factor_values() restores pool masking and still uses one_pass.
        c_fast.clear()
        out_filtered = f_fast.get_factor_values(force_recalculate=True)
        ref_filtered = f_ref.get_factor_values(force_recalculate=True)
        assert len(c_fast) == 1
        assert f_fast.last_slot_execution_mode == "vectorized"
        assert f_fast.last_performance_metrics["pit_execution_mode"] == "one_pass"
        assert out_filtered["000001.XSHE"].iloc[5:10].isna().all()
        assert np.isfinite(out_filtered["000001.XSHE"].iloc[10])
        np.testing.assert_array_equal(out_filtered.isna(), ref_filtered.isna())
        pd.testing.assert_frame_equal(out_filtered, ref_filtered, check_exact=False, atol=1e-9, rtol=1e-7)


@pytest.mark.parametrize(
    "case",
    ["raw_unfiltered", "both_unfiltered", "manual_disable_pool", "chunked_subset", "exception_cleanup"],
)
def test_nere3551_f2b_unfiltered_scope_fail_closed_and_exception_cleanup(
    native_16d_db: tuple[Path, list[str]], case: str,
) -> None:
    """NERE-3551 F2-b (I1/I4): raw/both unfiltered, manual pool toggle, chunk slice fail closed; errors restore ContextVar."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.factor_core.slot_execution_mode import _UNFILTERED_FACTOR_POOL_SCOPE_IDS

    base_db, days = native_16d_db
    insts = ["000001.XSHE", "000002.XSHE", "600000.XSHG", "600001.XSHG"]
    pools = {
        days[0]: list(insts),
        days[5]: ["000002.XSHE", "600000.XSHG", "600001.XSHG"],
        days[10]: list(insts),
    }
    pool_mode = "raw" if case == "raw_unfiltered" else ("both" if case == "both_unfiltered" else "factor")
    calls: list[int] = []
    with _open_ro(base_db) as conn:
        slot = build_cn_equity_bars(conn, frequency="1d")
        cls = _make_native_ratio_factor(calls)
        if case == "chunked_subset":
            class _ChunkableNativeFactor(cls):
                STOCK_CHUNK_INDEPENDENT = True
            cls = _ChunkableNativeFactor
        fac = cls(
            None, f"f2b_{case}", days[0], days[-1], stock_pool=insts, slot=slot,
            data_frequency="1d", analysis_mode="cross_sectional",
            use_dynamic_pool=True, stock_pools_by_period=pools, dynamic_pool_mode=pool_mode,
        )
        gate = verify_factor_causality(fac, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False)
        assert gate.ok and gate.resolved_mode == "vectorized" and gate.resolved_reason == "dynamic_pit_one_pass"
        calls.clear()

        if case in ("raw_unfiltered", "both_unfiltered"):
            fac.get_factor_values_unfiltered()
            assert fac.last_slot_execution_mode == "pit_replay"
            assert fac.last_performance_metrics["pit_execution_mode"] == "pit_replay"
            assert "causal_gate_scope_mismatch:" in fac.last_performance_metrics["slot_execution_reason"]
            assert len(calls) == len(days)
        elif case == "manual_disable_pool":
            fac.use_dynamic_pool = False
            fac.get_factor_values(force_recalculate=True)
            assert fac.last_slot_execution_mode == "pit_replay"
            assert fac.last_performance_metrics["pit_execution_mode"] == "pit_replay"
            assert "causal_gate_scope_mismatch:stock_pools_hash" in fac.last_performance_metrics["slot_execution_reason"]
            assert len(calls) == len(days)
        elif case == "chunked_subset":
            observed_modes: list[tuple[int, str, str]] = []
            orig_unfiltered = fac.get_factor_values_unfiltered

            def _wrapped_unfiltered(*a, **kw):
                res = orig_unfiltered(*a, **kw)
                observed_modes.append((
                    len(fac.all_stocks),
                    fac.last_slot_execution_mode,
                    str(fac.last_performance_metrics.get("slot_execution_reason", "")),
                ))
                return res

            original_all_stocks = list(fac.all_stocks)
            fac.get_factor_values_unfiltered = _wrapped_unfiltered
            fac.get_factor_values_unfiltered_chunked(2)
            subset_runs = [row for row in observed_modes if row[0] < len(insts)]
            assert subset_runs
            assert all(mode == "pit_replay" and "causal_gate_scope_mismatch:stock_pools_hash" in reason for _, mode, reason in subset_runs)
            assert fac.all_stocks == original_all_stocks and sorted(fac.all_stocks) == sorted(insts)
            assert id(fac) not in _UNFILTERED_FACTOR_POOL_SCOPE_IDS.get()
        else:
            def _boom(_data: pd.DataFrame) -> pd.DataFrame:
                assert id(fac) in _UNFILTERED_FACTOR_POOL_SCOPE_IDS.get()
                raise RuntimeError("injected_unfiltered_failure")

            fac.calculate_factor = _boom
            with pytest.raises(RuntimeError, match="injected_unfiltered_failure"):
                fac.get_factor_values_unfiltered()
            assert id(fac) not in _UNFILTERED_FACTOR_POOL_SCOPE_IDS.get()
            assert fac.use_dynamic_pool is True and fac.dynamic_pool_mode == "factor"
            # Confirm no lingering ContextVar leak allows manual use_dynamic_pool=False bypass.
            del fac.calculate_factor
            fac.use_dynamic_pool = False
            calls.clear()
            fac.get_factor_values(force_recalculate=True)
            assert fac.last_slot_execution_mode == "pit_replay"
            assert "causal_gate_scope_mismatch:stock_pools_hash" in fac.last_performance_metrics["slot_execution_reason"]


@pytest.mark.parametrize("use_cache", [False, True])
def test_nere3551_unfiltered_scale_at_reentry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_cache: bool) -> None:
    """NERE-3551 Gate 1 R1 P0-2 (I4/I7): out-of-pool T-1 scale-dependent factor falls back to pit_replay on cold & cached unfiltered paths."""
    from backtest_and_analysis.evaluation import causal_gate_cache as cgc
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from backtest_and_analysis.factor_loader import FactorLoader
    from fixtures.native_cn_equity_mini import INSTRUMENTS
    from utils.market_db.bindings import open_market_db

    if use_cache:
        monkeypatch.setattr(cgc, "_parse_repo_infra_imports", lambda *_: ())
    fmod = tmp_path / "out_of_pool_price.py"
    fmod.write_text(
        "import pandas as pd\n"
        "from utils.factor_base import FactorBase\n"
        "class OutOfPoolPrice(FactorBase):\n"
        "    CAUSAL_VECTORIZED = True\n"
        f"    _TARGET_INST = {INSTRUMENTS[0]!r}\n"
        f"    _TARGET_DAY = {str(OPEN_DAYS[3])!r}\n"
        "    def _get_cache_inputs(self): return {'case': 'out_of_pool_price'}\n"
        "    def calculate_factor(self, data):\n"
        "        day = pd.to_datetime(data['timestamp_utc'], utc=True).dt.strftime('%Y-%m-%d')\n"
        "        target = data['instrument_id'].eq(self._TARGET_INST) & day.eq(self._TARGET_DAY)\n"
        "        return data[['instrument_id', 'timestamp_utc']].assign(factor_value=data['close'].where(target, 1.0))\n",
        encoding="utf-8",
    )
    out_of_pool_cls = FactorLoader.load_factor_class_from_file(str(fmod))[0]
    db = build_native_cn_equity_mini_db(tmp_path / "pool.duckdb", include_5m=False)
    with duckdb.connect(str(db)) as conn:
        conn.execute("UPDATE main.market_bars_1d SET close = close * 2")
    days, stocks = list(map(str, OPEN_DAYS)), list(INSTRUMENTS[:3])
    cdir = tmp_path / "gate_cache"
    with open_market_db(db) as (conn, _, _):
        kw = dict(
            slot=build_cn_equity_bars(conn, frequency="1d"), stock_pool=stocks,
            data_frequency="1d", analysis_mode="cross_sectional", use_dynamic_pool=True,
            stock_pools_by_period={days[0]: stocks, days[1]: stocks[1:], days[4]: stocks},
            dynamic_pool_mode="factor",
        )
        fast = out_of_pool_cls(None, "probe", days[0], days[-1], **kw)
        ref = out_of_pool_cls(None, "ref", days[0], days[-1], **kw, slot_execution_mode="pit_replay")
        g1 = verify_factor_causality(
            fast, n_truncations=2, n_pit_samples=2, cache_dir=cdir, use_cache=use_cache, on_failure="fallback",
        )
        actual, expected = fast.get_factor_values_unfiltered(True), ref.get_factor_values_unfiltered(True)
        assert np.isfinite(expected[stocks[0]].iloc[3])
        pd.testing.assert_frame_equal(actual, expected, check_exact=False, atol=1e-9, rtol=1e-7)
        assert g1.ok and fast._causal_gate_unfiltered_union_verified is False
        assert fast.last_slot_execution_mode == "pit_replay"
        assert "unfiltered_union_pit_i7_unverified" in fast.last_performance_metrics["slot_execution_reason"]

        if use_cache:
            # Warm cache hit must restore unfiltered_union_verified=False and still fall back to pit_replay.
            fast2 = out_of_pool_cls(None, "probe", days[0], days[-1], **kw)
            g2 = verify_factor_causality(
                fast2, n_truncations=2, n_pit_samples=2, cache_dir=cdir, use_cache=True, on_failure="fallback",
            )
            assert g2.ok and g2.cache_hit is True and fast2._causal_gate_unfiltered_union_verified is False
            actual2 = fast2.get_factor_values_unfiltered(True)
            assert fast2.last_slot_execution_mode == "pit_replay"
            pd.testing.assert_frame_equal(actual2, expected, check_exact=False, atol=1e-9, rtol=1e-7)


# ---------------------------------------------------------------------------
# NERE-3562: 5min->1d two-stage & overlap-window streaming + two-stage gate
# ---------------------------------------------------------------------------
def _build_5min_16d_native_db(
    db_path: Path,
    *,
    scale_k: float = 1.0,
    future_shock_after_idx: int | None = None,
    n_days: int = 16,
    insts: tuple[str, ...] = ("000001.XSHE", "000002.XSHE", "600000.XSHG", "600001.XSHG"),
) -> tuple[Path, list[str]]:
    """Build synthetic 5min native DuckDB with weekends, 2 holiday gaps, 48-bar halted placeholders, and 2 splits."""
    from utils.bars.catalog import create_bar_table
    from utils.data_revision import advance_revision
    from utils.session_calendar import SessionCalendar
    from utils.time_axis import BarSchedule

    # Open sessions spanning weekends + two explicit holiday gaps (2026-01-08, 2026-01-15).
    b_days = [d.date() for d in pd.bdate_range("2026-01-05", periods=n_days + 2)]
    holidays = {date(2026, 1, 8), date(2026, 1, 15)}
    open_days = [d for d in b_days if d not in holidays][:n_days]
    all_days = [d.date() for d in pd.date_range(open_days[0], open_days[-1])]
    open_set = set(open_days)
    cal = SessionCalendar.from_verified_sessions(
        [pd.Timestamp(d) for d in open_days], open_days[0].isoformat(), open_days[-1].isoformat(),
        calendar_id="XSHG", template_calendar="XSHG",
    )
    sched_5m = BarSchedule(cal, "5min")
    base_px = {"000001.XSHE": 20.0, "000002.XSHE": 12.0, "600000.XSHG": 30.0, "600001.XSHG": 15.0}

    with duckdb.connect(str(db_path)) as conn:
        conn.execute("""
            CREATE TABLE main.market_bars_5min (
                instrument_id VARCHAR NOT NULL, timestamp_utc TIMESTAMPTZ NOT NULL, frequency VARCHAR NOT NULL,
                open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE,
                source VARCHAR, data_version VARCHAR, money DOUBLE, factor DOUBLE,
                n_source_bars INTEGER, n_expected_bars INTEGER, is_complete BOOLEAN,
                PRIMARY KEY (instrument_id, timestamp_utc)
            );
            CREATE TABLE main.equity_adjustment_factors_1d (
                instrument_id VARCHAR, trade_date DATE, factor DOUBLE, ref_date DATE,
                source VARCHAR DEFAULT 'synthetic', data_version VARCHAR DEFAULT 'v1'
            );
            CREATE TABLE main.equity_daily_limits_and_halt (
                instrument_id VARCHAR, trade_date DATE, paused BOOLEAN,
                high_limit DOUBLE, low_limit DOUBLE, pre_close DOUBLE,
                source VARCHAR DEFAULT 'synthetic', data_version VARCHAR DEFAULT 'v1'
            );
            CREATE TABLE main.ref_trading_calendar (
                calendar_id VARCHAR, trade_date DATE, is_open BOOLEAN,
                prev_trade_date DATE, next_trade_date DATE, source VARCHAR DEFAULT 'synthetic'
            );
            CREATE TABLE main.ref_security_master (
                instrument_id VARCHAR, display_name VARCHAR, short_name VARCHAR,
                list_date DATE, delist_date DATE, exchange VARCHAR, board VARCHAR, security_type VARCHAR,
                source VARCHAR DEFAULT 'synthetic', data_version VARCHAR DEFAULT 'v1'
            );
        """)
        conn.executemany(
            "INSERT INTO main.ref_trading_calendar VALUES (?,?,?,?,?,'synthetic')",
            [
                ("XSHG", d, d in open_set,
                 next((x for x in reversed(open_days) if x < d), None),
                 next((x for x in open_days if x > d), None))
                for d in all_days
            ],
        )
        conn.executemany(
            "INSERT INTO main.ref_security_master VALUES (?,?,?,?,?,?,?,?,'synthetic','v1')",
            [(inst, inst, inst, date(2020, 1, 2), None, "XSHE" if inst.endswith("XSHE") else "XSHG", "main", "stock") for inst in insts],
        )
        bars_5m, adj_rows, halt_rows = [], [], []
        for idx, d in enumerate(open_days):
            ts_list = [ts.to_pydatetime() for ts in sched_5m.for_session(d.isoformat())["start_utc"]]
            assert len(ts_list) == 48
            for j, inst in enumerate(insts):
                is_halted = inst == "000002.XSHE" and idx == 7
                fac = 2.0 if (inst == "000001.XSHE" and idx >= 8) else (1.5 if (inst == "600000.XSHG" and idx >= 12) else 1.0)
                split_mult = 1.0 / fac
                day_mult = 1.0 + 0.02 * idx + 0.01 * np.sin(idx + j)
                shock_px = 1e6 if (future_shock_after_idx is not None and idx > future_shock_after_idx) else 1.0
                shock_vol = 0.0 if (future_shock_after_idx is not None and idx > future_shock_after_idx and j == 0) else 1.0
                day_base = base_px[inst] * day_mult * split_mult * scale_k * shock_px
                adj_rows.append((inst, d, fac, open_days[-1]))
                halt_rows.append((inst, d, is_halted, day_base * 1.1, day_base * 0.9, day_base / 1.01))
                for b_idx, ts in enumerate(ts_list):
                    if is_halted:
                        # 48 halted placeholder rows (paused=True, OHLCV=NULL, money=0) to exercise halted_placeholder_mask.
                        bars_5m.append((inst, ts, "5min", None, None, None, None, None, "synthetic", "v1", 0.0, None, 1, 1, False))
                        continue
                    intra = 1.0 + 0.0015 * np.sin(b_idx * 0.3 + idx + j) + 0.0004 * b_idx
                    o = day_base * (intra - 0.0005)
                    c = day_base * intra
                    h = max(o, c) * 1.002
                    lo = min(o, c) * 0.998
                    v = ((100.0 + 5.0 * b_idx + 3.0 * idx) * fac / scale_k) * shock_vol
                    bars_5m.append((inst, ts, "5min", o, h, lo, c, v, "synthetic", "v1", c * v, None, 1, 1, True))
        bar_cols = ["instrument_id", "timestamp_utc", "frequency", "open", "high", "low", "close", "volume", "source", "data_version", "money", "factor", "n_source_bars", "n_expected_bars", "is_complete"]
        conn.register("_b5", pd.DataFrame(bars_5m, columns=bar_cols))
        conn.execute(f"INSERT INTO main.market_bars_5min({', '.join(bar_cols)}) SELECT {', '.join(bar_cols)} FROM _b5")
        conn.unregister("_b5")
        conn.register("_adj", pd.DataFrame(adj_rows, columns=["instrument_id", "trade_date", "factor", "ref_date"]))
        conn.execute("INSERT INTO main.equity_adjustment_factors_1d SELECT instrument_id, trade_date, factor, ref_date, 'synthetic', 'v1' FROM _adj")
        conn.unregister("_adj")
        conn.register("_hlt", pd.DataFrame(halt_rows, columns=["instrument_id", "trade_date", "paused", "high_limit", "low_limit", "pre_close"]))
        conn.execute("INSERT INTO main.equity_daily_limits_and_halt SELECT instrument_id, trade_date, paused, high_limit, low_limit, pre_close, 'synthetic', 'v1' FROM _hlt")
        conn.unregister("_hlt")
        advance_revision(conn)

    embed_market_db_profile(
        db_path,
        make_cn_equity_bars_profile(coverage_start=open_days[0].isoformat(), coverage_end=open_days[-1].isoformat()),
    )
    return db_path, [d.isoformat() for d in open_days]


@pytest.fixture(scope="module")
def native_5min_16d_db(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str]]:
    return _build_5min_16d_native_db(tmp_path_factory.mktemp("cn_eq_5min_16d") / "native_5min_16d.duckdb")


def _make_two_stage_5min_factor(
    *,
    chunk_sessions: int = 4,
    window_days: int = 4,
    stage2_format: str = "bar_long",
    contract=None,
    aux_features=None,
    nominal_stage1: bool = False,
    with_calculate_factor: bool = True,
):
    from utils.factor_base import FactorBase

    def _reduce_impl(bar_chunk: pd.DataFrame) -> pd.DataFrame:
        ordered = bar_chunk.sort_values(["instrument_id", "timestamp_utc"], kind="mergesort")
        obs = ordered.loc[ordered["observed"]]
        if obs.empty:
            return pd.DataFrame({"session_id": pd.Series(dtype=str), "instrument_id": pd.Series(dtype=str), "intra_stat": pd.Series(dtype=float)})
        grp = obs.groupby(["session_id", "instrument_id"], sort=False)
        if nominal_stage1:
            stat = grp["close"].mean().rename("intra_stat").reset_index()
        else:
            first_o = grp["open"].first()
            last_c = grp["close"].last()
            up_vol = obs["volume"].where(obs["close"] > obs["open"], 0.0).groupby([obs["session_id"], obs["instrument_id"]], sort=False).sum()
            tot_vol = grp["volume"].sum()
            money_sum = grp["money"].sum()
            ret = (last_c / first_o) - 1.0
            abr = up_vol / tot_vol.replace(0.0, np.nan)
            stat = (ret + 0.1 * abr + 1e-9 * money_sum).rename("intra_stat").reset_index()
        return stat

    def _stage2_impl(daily_panel: pd.DataFrame) -> pd.DataFrame:
        ordered = daily_panel.sort_values(["instrument_id", "timestamp_utc"], kind="mergesort")
        rolled = ordered.groupby("instrument_id", sort=False)["intra_stat"].transform(
            lambda s: s.rolling(window_days, min_periods=2).mean()
        )
        if stage2_format == "session_long":
            return ordered[["session_id", "instrument_id"]].assign(factor_value=rolled.to_numpy())
        if stage2_format == "wide_daily":
            tmp = ordered[["session_id", "instrument_id"]].assign(factor_value=rolled.to_numpy())
            wide = tmp.pivot(index="session_id", columns="instrument_id", values="factor_value")
            wide.index = pd.DatetimeIndex(wide.index, name="date")
            return wide
        return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=rolled.to_numpy())

    class _TwoStage5MinFactor(FactorBase):
        CAUSAL_VECTORIZED = True
        CHUNK_SESSIONS = chunk_sessions
        WARMUP_SESSIONS = window_days
        FACTOR_CONTRACT = contract
        AUX_FEATURES = aux_features

        def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
            return _reduce_impl(bar_chunk)

        def calculate_daily_from_reduced(self, daily_panel: pd.DataFrame) -> pd.DataFrame:
            return _stage2_impl(daily_panel)

        def _get_cache_inputs(self) -> dict:
            return {"kind": "two_stage_5min", "w": window_days, "fmt": stage2_format, "nom": nominal_stage1}

    if with_calculate_factor:
        def _calc_ref(self, data: pd.DataFrame) -> pd.DataFrame:
            from utils.factor_core.intraday_streaming import normalize_stage1_reduced_frame, normalize_stage2_daily_output
            is_close_bar = (data["timestamp_utc"].dt.hour == 6) & (data["timestamp_utc"].dt.minute == 55)
            full_sess = set(data.loc[is_close_bar, "session_id"].astype(str).unique())
            sub = data.loc[data["session_id"].astype(str).isin(full_sess)]
            if sub.empty:
                return data[["timestamp_utc", "instrument_id"]].assign(factor_value=np.nan)
            daily = normalize_stage1_reduced_frame(_reduce_impl(sub), sub)
            vals = normalize_stage2_daily_output(_stage2_impl(daily), daily)
            return data[["timestamp_utc", "instrument_id"]].merge(vals, on=["timestamp_utc", "instrument_id"], how="left")

        _TwoStage5MinFactor.calculate_factor = _calc_ref
    return _TwoStage5MinFactor


def _make_overlap_5min_factor(
    *,
    chunk_sessions: int = 4,
    window_days: int = 4,
    warmup_sessions: int = 4,
    contract=None,
    aux_features=None,
    expanding: bool = False,
):
    from utils.factor_base import FactorBase

    class _Overlap5MinFactor(FactorBase):
        CAUSAL_VECTORIZED = True
        CHUNK_SESSIONS = chunk_sessions
        WARMUP_SESSIONS = warmup_sessions
        FACTOR_CONTRACT = contract
        AUX_FEATURES = aux_features

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ordered = data.sort_values(["instrument_id", "timestamp_utc"], kind="mergesort")
            is_close_bar = (ordered["timestamp_utc"].dt.hour == 6) & (ordered["timestamp_utc"].dt.minute == 55)
            close_keys = ordered.loc[is_close_bar, ["instrument_id", "session_id", "timestamp_utc"]].drop_duplicates(subset=["instrument_id", "session_id"], keep="last")
            if close_keys.empty:
                return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=np.nan)
            full_sess = set(close_keys["session_id"].astype(str).unique())
            obs = ordered.loc[ordered["observed"] & ordered["session_id"].astype(str).isin(full_sess)]
            if obs.empty:
                return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=np.nan)
            grp = obs.groupby(["instrument_id", "session_id"], sort=False)
            daily_ret = ((grp["close"].last() / grp["open"].first()) - 1.0).rename("r").reset_index()
            daily = close_keys.merge(daily_ret, on=["instrument_id", "session_id"], how="left").sort_values(["instrument_id", "timestamp_utc"], kind="mergesort")
            if expanding:
                daily["factor_value"] = daily.groupby("instrument_id", sort=False)["r"].transform(lambda s: s.expanding(min_periods=2).mean())
            else:
                daily["factor_value"] = daily.groupby("instrument_id", sort=False)["r"].transform(lambda s: s.rolling(window_days, min_periods=2).mean())
            return ordered[["timestamp_utc", "instrument_id"]].merge(daily[["timestamp_utc", "instrument_id", "factor_value"]], on=["timestamp_utc", "instrument_id"], how="left")

        def _get_cache_inputs(self) -> dict:
            return {"kind": "overlap_5min", "w": window_days, "exp": expanding}

    return _Overlap5MinFactor


@pytest.fixture(scope="module")
def _nere3562_c4_base_ref(native_5min_16d_db: tuple[Path, list[str]]) -> pd.DataFrame:
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    base_db, days = native_5min_16d_db
    win_days, insts = days[:9], ["000001.XSHE", "000002.XSHE"]
    cls = _make_two_stage_5min_factor(chunk_sessions=3, window_days=3)
    with _open_ro(base_db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        f_b = cls(None, "c4_base", win_days[0], win_days[-1], slot=slot, stock_pool=insts, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional")
        assert verify_factor_causality(f_b, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False).resolved_reason == "dynamic_pit_intraday_two_stage"
        return f_b.get_factor_values(force_recalculate=True)


@pytest.fixture(scope="module")
def _nere3562_c1a_base_refs(native_5min_16d_db: tuple[Path, list[str]]) -> dict[str, tuple[pd.DataFrame, dict]]:
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    base_db, days = native_5min_16d_db
    win_days, insts = days[:8], ["000001.XSHE", "000002.XSHE"]
    refs: dict[str, tuple[pd.DataFrame, dict]] = {}
    with _open_ro(base_db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        kw = dict(stock_pool=insts, slot=slot, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional")
        for sm in ("two_stage", "overlap_window"):
            cls = _make_two_stage_5min_factor(chunk_sessions=4, window_days=3) if sm == "two_stage" else _make_overlap_5min_factor(chunk_sessions=4, window_days=3, warmup_sessions=3)
            exp_reason = "dynamic_pit_intraday_two_stage" if sm == "two_stage" else "dynamic_pit_intraday_overlap"
            f_b = cls(None, f"c1a_b_{sm}", win_days[0], win_days[-1], **kw)
            g_b = verify_factor_causality(f_b, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False)
            assert g_b.ok and g_b.causal_passed is True and g_b.resolved_reason == exp_reason
            refs[sm] = (f_b.get_factor_values(force_recalculate=True), dict(f_b.last_performance_metrics))
    return refs


@pytest.fixture(scope="module")
def _nere3562_c2_pit_refs(native_5min_16d_db: tuple[Path, list[str]]) -> dict[str, pd.DataFrame]:
    base_db, days = native_5min_16d_db
    win_days, insts = days[:9], ["000001.XSHE", "000002.XSHE"]
    refs: dict[str, pd.DataFrame] = {}
    with _open_ro(base_db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        kw = dict(stock_pool=insts, slot=slot, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional", slot_execution_mode="pit_replay")
        refs["two_stage"] = _make_two_stage_5min_factor(chunk_sessions=3, window_days=4)(None, "c2_ref_ts", win_days[0], win_days[-1], **kw).get_factor_values(force_recalculate=True)
        refs["overlap_window"] = _make_overlap_5min_factor(chunk_sessions=3, window_days=4, warmup_sessions=4)(None, "c2_ref_ov", win_days[0], win_days[-1], **kw).get_factor_values(force_recalculate=True)
    return refs


@pytest.mark.parametrize("streaming_mode", ["two_stage", "overlap_window"])
def test_nere3562_c1a_prefix_invariance_under_future_shock(
    native_5min_16d_db: tuple[Path, list[str]], _nere3562_c1a_base_refs: dict[str, tuple[pd.DataFrame, dict]], tmp_path: Path, streaming_mode: str,
) -> None:
    """NERE-3562 C1-a (I1): two-stage & overlap-window 5min->1d streaming preserve prefix under extreme future bar shock."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    base_db, days = native_5min_16d_db
    win_days, cut_idx = days[:8], 3
    shock_db = _clone_db(
        base_db, tmp_path / f"shock_{streaming_mode}.duckdb",
        ("UPDATE main.market_bars_5min SET open=open*1e6, high=high*1e6, low=low*1e6, close=close*1e6 "
         "WHERE CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE) > ?", [date.fromisoformat(win_days[cut_idx])]),
        ("UPDATE main.market_bars_5min SET volume=0.0, money=0.0 "
         "WHERE instrument_id='000001.XSHE' AND CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE) > ?", [date.fromisoformat(win_days[cut_idx])]),
    )
    insts = ["000001.XSHE", "000002.XSHE"]
    cls = _make_two_stage_5min_factor(chunk_sessions=4, window_days=3) if streaming_mode == "two_stage" else _make_overlap_5min_factor(chunk_sessions=4, window_days=3, warmup_sessions=3)
    exp_reason = "dynamic_pit_intraday_two_stage" if streaming_mode == "two_stage" else "dynamic_pit_intraday_overlap"

    with _open_ro(shock_db) as conn_s:
        slot_s = build_cn_equity_bars(conn_s, frequency="5min")
        f_shock = cls(None, f"c1a_s_{streaming_mode}", win_days[0], win_days[-1], slot=slot_s, stock_pool=insts, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional")
        g_s = verify_factor_causality(f_shock, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False)
        assert g_s.ok and g_s.causal_passed is True and g_s.resolved_reason == exp_reason
        out_s = f_shock.get_factor_values(force_recalculate=True)

    out_b, base_metrics = _nere3562_c1a_base_refs[streaming_mode]
    assert base_metrics["intraday_streaming_mode"] == streaming_mode
    assert base_metrics["chunk_count"] == 2
    prefix_b = out_b.loc[out_b.index <= pd.Timestamp(win_days[cut_idx])]
    prefix_s = out_s.loc[out_s.index <= pd.Timestamp(win_days[cut_idx])]
    pd.testing.assert_frame_equal(prefix_b, prefix_s, check_exact=False, rtol=1e-7, atol=1e-9)
    np.testing.assert_array_equal(prefix_b.isna(), prefix_s.isna())


@pytest.mark.parametrize(
    "leak_kind",
    ["stage1_next_day_leak", "stage1_unobserved_leak", "stage2_future_shift", "stage2_bfill_nan", "intraday_future_bar_leak", "calc_factor_parity_mismatch"],
)
def test_nere3562_c1a_malicious_two_stage_leaks_blocked(
    native_5min_16d_db: tuple[Path, list[str]], leak_kind: str,
) -> None:
    """NERE-3562 C1-a (I1): two-stage causal gate blocks Stage-1 cross-day/unobserved/intraday/parity & Stage-2 future/bfill leaks."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.factor_base import FactorBase

    base_db, days = native_5min_16d_db
    insts = ["000001.XSHE", "000002.XSHE"]

    class _LeakyTwoStage(FactorBase):
        CAUSAL_VECTORIZED = True
        CHUNK_SESSIONS = 4

        def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
            ordered = bar_chunk.sort_values(["instrument_id", "timestamp_utc"], kind="mergesort")
            if leak_kind == "stage1_unobserved_leak":
                stat = ordered.groupby(["session_id", "instrument_id"], sort=False)["close"].mean().rename("v").reset_index()
                return stat
            obs = ordered.loc[ordered["observed"]]
            grp = obs.groupby(["session_id", "instrument_id"], sort=False)
            ret = ((grp["close"].last() / grp["open"].first()) - 1.0).rename("v").reset_index().sort_values(["instrument_id", "session_id"])
            if leak_kind == "stage1_next_day_leak":
                ret["v"] = ret["v"] + 0.5 * ret.groupby("instrument_id", sort=False)["v"].shift(-1).fillna(0.0)
            return ret

        def calculate_daily_from_reduced(self, daily_panel: pd.DataFrame) -> pd.DataFrame:
            ordered = daily_panel.sort_values(["instrument_id", "timestamp_utc"], kind="mergesort")
            if leak_kind == "stage2_future_shift":
                val = ordered.groupby("instrument_id", sort=False)["v"].shift(-1)
            elif leak_kind == "stage2_bfill_nan":
                val = ordered.groupby("instrument_id", sort=False)["v"].bfill()
            else:
                val = ordered.groupby("instrument_id", sort=False)["v"].transform(lambda s: s.rolling(3, min_periods=1).mean())
            return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=val.to_numpy())

    if leak_kind in ("intraday_future_bar_leak", "calc_factor_parity_mismatch"):
        def _leaky_calc(self, data: pd.DataFrame) -> pd.DataFrame:
            ordered = data.sort_values(["instrument_id", "timestamp_utc"], kind="mergesort")
            if leak_kind == "intraday_future_bar_leak":
                fut = ordered.groupby(["instrument_id", "session_id"], sort=False)["close"].transform("last")
                return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=(fut / ordered["open"] - 1.0).to_numpy())
            return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=999.0)

        _LeakyTwoStage.calculate_factor = _leaky_calc

    with _open_ro(base_db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        fac = _LeakyTwoStage(None, f"leak_{leak_kind}", days[0], days[9], stock_pool=insts, slot=slot, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional")
        gate = verify_factor_causality(fac, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False, on_failure="fallback")
        assert gate.causal_passed is False
        assert gate.fast_path_allowed is False
        assert gate.resolved_mode == "pit_replay"
        assert getattr(fac, "_causal_gate_intraday_streaming", None) is None


@pytest.mark.parametrize("mutation", ["end_date", "start_date", "calendar_hash", "data_revision", "dynamic_pool_mode", "stock_pools_hash"])
def test_nere3562_c1b_scope_bound_blocks_extrapolation_and_invalid_chunks(
    native_5min_16d_db: tuple[Path, list[str]], mutation: str,
) -> None:
    """NERE-3562 C1-b (I1): short-window two-stage proof cannot extrapolate to expanded window or mutated 6 scope keys."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.factor_base import FactorBase
    from utils.factor_core.intraday_streaming import resolve_intraday_chunk_sessions
    from utils.factor_core.slot_execution_mode import resolve_slot_execution_mode

    base_db, days = native_5min_16d_db
    insts = ["000001.XSHE", "600000.XSHG"]
    pools = {days[0]: insts, days[3]: [insts[0]]}
    cls = _make_two_stage_5min_factor(chunk_sessions=3, window_days=2)

    with _open_ro(base_db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        fac = cls(
            None, f"c1b_{mutation}", days[0], days[4], stock_pool=insts, slot=slot,
            data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
            use_dynamic_pool=True, stock_pools_by_period=pools, dynamic_pool_mode="factor",
        )
        gate = verify_factor_causality(fac, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False)
        assert gate.ok and gate.resolved_reason == "dynamic_pit_intraday_two_stage"

        if mutation == "end_date":
            fac.end_date = days[9]
        elif mutation == "start_date":
            fac.start_date = days[1]
        elif mutation == "calendar_hash":
            fac.calendar_hash = "mutated_cal_hash"
        elif mutation == "data_revision":
            fac.source_revision = "rev_mutated"
        elif mutation == "dynamic_pool_mode":
            fac.dynamic_pool_mode = "raw"
        elif mutation == "stock_pools_hash":
            fac.stock_pools_by_period = {days[0]: [insts[0]]}

        mode, reason = resolve_slot_execution_mode(fac, FactorBase, bar_grid=True)
        assert mode == "pit_replay" and f"causal_gate_scope_mismatch:{mutation}" in reason

        for bad in (0, -4, True):
            fac.chunk_sessions = bad
            with pytest.raises(ValueError, match="chunk_sessions"):
                resolve_intraday_chunk_sessions(fac)


@pytest.mark.parametrize(
    "streaming_mode,chunk_sessions,stage2_format",
    [
        ("two_stage", 3, "bar_long"),
        ("two_stage", 5, "session_long"),
        ("two_stage", 5, "wide_daily"),
        ("overlap_window", 3, "bar_long"),
        ("overlap_window", 5, "bar_long"),
    ],
)
def test_nere3562_c2_calendar_halted_and_chunk_size_invariance(
    native_5min_16d_db: tuple[Path, list[str]], _nere3562_c2_pit_refs: dict[str, pd.DataFrame], streaming_mode: str, chunk_sessions: int, stage2_format: str,
) -> None:
    """NERE-3562 C2 (I2): frozen XSHG calendar (weekends + holiday + 48-bar halted placeholders) matches pit_replay across chunk sizes."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    base_db, days = native_5min_16d_db
    win_days = days[:9]
    insts = ["000001.XSHE", "000002.XSHE"]
    cls = (
        _make_two_stage_5min_factor(chunk_sessions=chunk_sessions, window_days=4, stage2_format=stage2_format)
        if streaming_mode == "two_stage"
        else _make_overlap_5min_factor(chunk_sessions=chunk_sessions, window_days=4, warmup_sessions=4)
    )
    exp_reason = "dynamic_pit_intraday_two_stage" if streaming_mode == "two_stage" else "dynamic_pit_intraday_overlap"

    with _open_ro(base_db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        fast = cls(None, f"c2_fast_{streaming_mode}_{chunk_sessions}", win_days[0], win_days[-1], stock_pool=insts, slot=slot, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional")
        gate = verify_factor_causality(fast, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False)
        assert gate.ok and gate.resolved_reason == exp_reason
        actual = fast.get_factor_values(force_recalculate=True)
        expected = _nere3562_c2_pit_refs[streaming_mode]

    assert [ts.strftime("%Y-%m-%d") for ts in actual.index] == win_days
    assert pd.isna(actual.loc[pd.Timestamp(win_days[7]), "000002.XSHE"])
    assert fast.last_performance_metrics["intraday_streaming_mode"] == streaming_mode
    assert fast.last_performance_metrics["chunk_sessions"] == chunk_sessions
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, atol=1e-9, rtol=1e-7)
    np.testing.assert_array_equal(actual.isna(), expected.isna())


@pytest.fixture(scope="module")
def _nere3562_c3_pit_refs(native_5min_16d_db: tuple[Path, list[str]]) -> dict[tuple[str, str], pd.DataFrame]:
    base_db, days = native_5min_16d_db
    win_days, insts = days[:8], ["000001.XSHE", "000002.XSHE", "600000.XSHG"]
    pools = {win_days[0]: insts, win_days[3]: insts[1:], win_days[6]: insts}
    refs: dict[tuple[str, str], pd.DataFrame] = {}
    with _open_ro(base_db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        for sm in ("two_stage", "overlap_window"):
            cls = _make_two_stage_5min_factor(chunk_sessions=3, window_days=3) if sm == "two_stage" else _make_overlap_5min_factor(chunk_sessions=3, window_days=3, warmup_sessions=3)
            for pm in ("factor", "raw", "both"):
                refs[(sm, pm)] = cls(None, f"c3_r_{sm}_{pm}", win_days[0], win_days[-1], stock_pool=insts, slot=slot, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional", use_dynamic_pool=True, stock_pools_by_period=pools, dynamic_pool_mode=pm, slot_execution_mode="pit_replay").get_factor_values(force_recalculate=True)
    return refs


@pytest.mark.parametrize("streaming_mode", ["two_stage", "overlap_window"])
@pytest.mark.parametrize("pool_mode", ["factor", "raw", "both"])
def test_nere3562_c3_cross_chunk_dynamic_pool_reentry_parity(
    native_5min_16d_db: tuple[Path, list[str]], _nere3562_c3_pit_refs: dict[tuple[str, str], pd.DataFrame], streaming_mode: str, pool_mode: str,
) -> None:
    """NERE-3562 C3 (I4): cross-chunk dynamic pool exit/re-entry (chunk_sessions=3 on boundary) matches pit_replay for Class A & B."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    base_db, days = native_5min_16d_db
    win_days = days[:8]
    insts = ["000001.XSHE", "000002.XSHE", "600000.XSHG"]
    pools = {win_days[0]: insts, win_days[3]: insts[1:], win_days[6]: insts}
    cls = (
        _make_two_stage_5min_factor(chunk_sessions=3, window_days=3)
        if streaming_mode == "two_stage"
        else _make_overlap_5min_factor(chunk_sessions=3, window_days=3, warmup_sessions=3)
    )
    exp_reason = "dynamic_pit_intraday_two_stage" if streaming_mode == "two_stage" else "dynamic_pit_intraday_overlap"

    with _open_ro(base_db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        fast = cls(
            None, f"c3_{streaming_mode}_{pool_mode}", win_days[0], win_days[-1],
            stock_pool=insts, slot=slot, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
            use_dynamic_pool=True, stock_pools_by_period=pools, dynamic_pool_mode=pool_mode,
        )
        gate = verify_factor_causality(fast, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False)
        assert gate.ok and gate.resolved_reason == exp_reason
        actual = fast.get_factor_values(force_recalculate=True)
        expected = _nere3562_c3_pit_refs[(streaming_mode, pool_mode)]

    assert actual.loc[pd.Timestamp(win_days[3]) : pd.Timestamp(win_days[5]), "000001.XSHE"].isna().all()
    assert pd.notna(actual.loc[pd.Timestamp(win_days[7]), "000001.XSHE"])
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, atol=1e-9, rtol=1e-7)
    np.testing.assert_array_equal(actual.isna(), expected.isna())


@pytest.mark.slow
@pytest.mark.parametrize("streaming_mode", ["two_stage", "overlap_window"])
@pytest.mark.parametrize("pool_mode", ["factor", "raw", "both"])
def test_nere3562_c3_full_16d_cross_chunk_dynamic_pool_reentry_parity(
    native_5min_16d_db: tuple[Path, list[str]], streaming_mode: str, pool_mode: str,
) -> None:
    """NERE-3562 C3 (I4, full 16d slow): 4-stock x 16d cross-chunk re-entry ([0..4]/[5..9]/[10..15], chunk_sessions=4) vs pit_replay."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    base_db, days = native_5min_16d_db
    insts = ["000001.XSHE", "000002.XSHE", "600000.XSHG", "600001.XSHG"]
    pools = {days[0]: insts, days[5]: insts[1:], days[10]: insts}
    cls = (
        _make_two_stage_5min_factor(chunk_sessions=4, window_days=3)
        if streaming_mode == "two_stage"
        else _make_overlap_5min_factor(chunk_sessions=4, window_days=3, warmup_sessions=3)
    )
    exp_reason = "dynamic_pit_intraday_two_stage" if streaming_mode == "two_stage" else "dynamic_pit_intraday_overlap"

    with _open_ro(base_db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        kw = dict(
            stock_pool=insts, slot=slot, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
            use_dynamic_pool=True, stock_pools_by_period=pools, dynamic_pool_mode=pool_mode,
        )
        fast = cls(None, f"c3_16d_{streaming_mode}_{pool_mode}", days[0], days[-1], **kw)
        ref = cls(None, f"c3_16d_ref_{streaming_mode}_{pool_mode}", days[0], days[-1], **kw, slot_execution_mode="pit_replay")
        gate = verify_factor_causality(fast, n_truncations=2, n_pit_samples=2, seed=7, use_cache=False)
        assert gate.ok and gate.resolved_reason == exp_reason
        actual = fast.get_factor_values(force_recalculate=True)
        expected = ref.get_factor_values(force_recalculate=True)

    assert actual.loc[pd.Timestamp(days[5]) : pd.Timestamp(days[9]), "000001.XSHE"].isna().all()
    assert pd.notna(actual.loc[pd.Timestamp(days[11]), "000001.XSHE"])
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, atol=1e-9, rtol=1e-7)
    np.testing.assert_array_equal(actual.isna(), expected.isna())


@pytest.mark.parametrize("scale_k", [0.01, 3.7, 100.0])
def test_nere3562_c4_i7_scale_invariance_two_stage_and_overlap(
    native_5min_16d_db: tuple[Path, list[str]], _nere3562_c4_base_ref: pd.DataFrame, tmp_path: Path, scale_k: float,
) -> None:
    """NERE-3562 C4-1 (I7): OHLC*k & volume/k invariance holds under two-stage streaming."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    base_db, days = native_5min_16d_db
    win_days = days[:9]
    scaled_db = _clone_db(
        base_db, tmp_path / f"scale_{scale_k}.duckdb",
        ("UPDATE main.market_bars_5min SET open=open*?, high=high*?, low=low*?, close=close*?, volume=volume/?", [scale_k, scale_k, scale_k, scale_k, scale_k]),
    )
    insts = ["000001.XSHE", "000002.XSHE"]
    cls = _make_two_stage_5min_factor(chunk_sessions=3, window_days=3)

    with _open_ro(scaled_db) as conn_s:
        slot_s = build_cn_equity_bars(conn_s, frequency="5min")
        f_s = cls(None, "c4_scaled", win_days[0], win_days[-1], slot=slot_s, stock_pool=insts, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional")
        assert verify_factor_causality(f_s, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False).resolved_reason == "dynamic_pit_intraday_two_stage"
        out_s = f_s.get_factor_values(force_recalculate=True)

    pd.testing.assert_frame_equal(_nere3562_c4_base_ref, out_s, check_exact=False, atol=1e-9, rtol=1e-7)


@pytest.mark.parametrize("reject_case", ["psi_false", "contract_psi_false", "aux_revision", "explicit_pit_window", "overlap_no_window", "overlap_expanding"])
def test_nere3562_c4_fail_closed_rejects_non_admissible_streaming(
    native_5min_16d_db: tuple[Path, list[str]], reject_case: str,
) -> None:
    """NERE-3562 C4-2 (I7/Fail-Closed): non-admissible conditions reject two-stage/overlap streaming cleanly."""
    from dataclasses import replace
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.contracts.factor_contract import FactorContract

    base_db, days = native_5min_16d_db
    win_days = days[:8]
    insts = ["000001.XSHE", "600000.XSHG"]

    with _open_ro(base_db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        kw: dict = dict(stock_pool=insts, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional")
        if reject_case == "psi_false":
            cls = _make_two_stage_5min_factor(chunk_sessions=4, window_days=3, nominal_stage1=True)
        elif reject_case == "contract_psi_false":
            cls = _make_two_stage_5min_factor(chunk_sessions=4, window_days=3, contract=FactorContract(price_scale_invariant=False))
        elif reject_case == "aux_revision":
            class _RevisingAux:
                has_historical_revision = True
                def read_aux_features(self, grid, *, features):
                    return grid[["instrument_id", "timestamp_utc", "session_id"]].assign(available_at_utc=grid["timestamp_utc"])
            slot = replace(slot, aux_features=_RevisingAux())
            cls = _make_two_stage_5min_factor(chunk_sessions=4, window_days=3)
        elif reject_case == "explicit_pit_window":
            cls = _make_two_stage_5min_factor(chunk_sessions=4, window_days=3)
            kw["pit_window"] = 4
        elif reject_case == "overlap_no_window":
            cls = _make_overlap_5min_factor(chunk_sessions=4, window_days=3, warmup_sessions=0)
        else:
            cls = _make_overlap_5min_factor(chunk_sessions=4, window_days=3, warmup_sessions=2, expanding=True)

        fac = cls(None, f"c4_rej_{reject_case}", win_days[0], win_days[-1], slot=slot, **kw)
        gate = verify_factor_causality(fac, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False)
        if reject_case in ("overlap_no_window", "overlap_expanding"):
            assert gate.ok and gate.resolved_reason == "dynamic_pit_one_pass"
            assert getattr(fac, "_causal_gate_intraday_streaming", None) is None
        else:
            assert gate.ok and gate.resolved_mode == "pit_replay"
            assert gate.resolved_reason not in ("dynamic_pit_intraday_two_stage", "dynamic_pit_intraday_overlap")
            out = fac.get_factor_values(force_recalculate=True)
            assert fac.last_slot_execution_mode == "pit_replay"
            assert not out.empty


@pytest.mark.parametrize("streaming_mode", ["two_stage", "overlap_window"])
def test_nere3562_m2_chunked_memory_release_and_compact_remember(
    native_5min_16d_db: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch, streaming_mode: str,
) -> None:
    """NERE-3562 M2: raw 5min chunks are released per chunk, peak chunk bytes << full window, remember=True stores compact daily metadata."""
    import gc
    import weakref
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.factor_core import bar_bridge, intraday_streaming

    base_db, days = native_5min_16d_db
    win_days = days[:9]
    insts = ["000001.XSHE", "000002.XSHE"]
    cls = (
        _make_two_stage_5min_factor(chunk_sessions=3, window_days=2)
        if streaming_mode == "two_stage"
        else _make_overlap_5min_factor(chunk_sessions=3, window_days=2, warmup_sessions=2)
    )
    with _open_ro(base_db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        fac = cls(None, f"m2_{streaming_mode}", win_days[0], win_days[-1], stock_pool=insts, slot=slot, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional")
        orig_read = bar_bridge._read_slot_bars
        gate_generated: list[int] = []
        gate_reads: list[int] = []
        if streaming_mode == "two_stage":
            orig_iter = intraday_streaming.iter_session_chunks

            def _track_iter(*args, **kwargs):
                for part in orig_iter(*args, **kwargs):
                    gate_generated.append(len(part[1]))
                    yield part

            def _track_gate_read(*args, **kwargs):
                gate_reads.append(len(gate_generated))
                return orig_read(*args, **kwargs)

            monkeypatch.setattr(intraday_streaming, "iter_session_chunks", _track_iter)
            monkeypatch.setattr(bar_bridge, "_read_slot_bars", _track_gate_read)
        gate = verify_factor_causality(fac, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False)
        assert gate.ok
        if streaming_mode == "two_stage":
            assert gate_reads == [1, 2, 3] and gate_generated == [288, 288, 288]
            monkeypatch.setattr(intraday_streaming, "iter_session_chunks", orig_iter)

        chunk_refs: list[weakref.ref] = []
        read_bytes: list[int] = []
        peak_live = [0]

        def _tracked_read(self_obj, **kwargs):
            gc.collect()
            peak_live[0] = max(peak_live[0], sum(1 for r in chunk_refs if r() is not None))
            bars, grid, cals = orig_read(self_obj, **kwargs)
            read_bytes.append(int(grid.memory_usage(index=True, deep=True).sum()))
            chunk_refs.append(weakref.ref(grid))
            return bars, grid, cals

        monkeypatch.setattr(bar_bridge, "_read_slot_bars", _tracked_read)
        out = fac.get_factor_values(force_recalculate=True)
        gc.collect()
        final_live = sum(1 for r in chunk_refs if r() is not None)
        full_clock = fac._slot_clock()
        _, full_grid, _ = orig_read(fac, expected=full_clock, as_of=full_clock["signal_available_at"].max())
        full_grid_bytes = int(full_grid.memory_usage(index=True, deep=True).sum())

    assert fac.last_performance_metrics["intraday_streaming_mode"] == streaming_mode
    assert fac.last_performance_metrics["chunk_sessions"] == 3
    assert fac.last_performance_metrics["chunk_count"] == 3
    assert len(chunk_refs) == 3
    assert 0 < max(read_bytes) <= 0.6 * full_grid_bytes
    assert peak_live[0] == 0
    assert final_live == 0
    assert len(fac.market_bar_grid) == len(insts) * len(win_days)
    assert "close" not in fac.market_bar_grid.columns
    fp = out.attrs["factor_input_fingerprint"]
    assert fp["intraday_streaming_mode"] == streaming_mode and fp["chunk_sessions"] == 3
    assert isinstance(fp.get("factor_input_sha256"), str) and len(fp["factor_input_sha256"]) == 64


def test_nere3562_r1_stage1_rejects_a_two_session_lookahead(native_5min_16d_db: tuple[Path, list[str]]) -> None:
    """NERE-3562 R1 P0-1: real-chunk vs single-day Stage-1 isolation catches two-session lookahead on any day."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    db, days = native_5min_16d_db
    base = _make_two_stage_5min_factor(chunk_sessions=4, with_calculate_factor=False)

    class Leaky(base):
        def reduce_intraday_session(self, data):
            red = super().reduce_intraday_session(data)
            red = red.sort_values(["instrument_id", "session_id"])
            later = red.groupby("instrument_id")["intra_stat"].shift(-2).fillna(0)
            red["intra_stat"] += later.where(red.session_id.eq(days[4]), 0)
            return red

    with _open_ro(db) as conn:
        f = Leaky(None, "leak", days[0], days[-1], slot=build_cn_equity_bars(conn, frequency="5min"),
                  stock_pool=["000001.XSHE", "000002.XSHE"], data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional")
        g = verify_factor_causality(f, n_truncations=2, n_pit_samples=2, seed=7, use_cache=False, on_failure="fallback")
        assert g.causal_passed is False


def test_nere3562_r1_overlap_checks_earlier_chunk_boundaries(native_5min_16d_db: tuple[Path, list[str]]) -> None:
    """NERE-3562 R1 P0-2: overlap invariance checks every production chunk boundary, catching early-chunk history truncation."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    db, days = native_5min_16d_db
    base = _make_overlap_5min_factor(chunk_sessions=4, window_days=3, warmup_sessions=3)

    class EarlyHistory(base):
        def calculate_factor(self, data):
            out = super().calculate_factor(data)
            first = data.loc[data.session_id.eq(days[0]) & data.observed]
            money = first.groupby("instrument_id")["money"].sum()
            early = data.loc[data.session_id.isin(days[4:8]), "timestamp_utc"]
            out["factor_value"] += (out.instrument_id.map(money).fillna(0).where(out.timestamp_utc.isin(early), 0) / 1e6)
            return out

    with _open_ro(db) as conn:
        f = EarlyHistory(None, "early", days[0], days[-1], slot=build_cn_equity_bars(conn, frequency="5min"),
                         stock_pool=["000001.XSHE", "000002.XSHE"], data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional")
        g = verify_factor_causality(f, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False)
        assert g.resolved_reason != "dynamic_pit_intraday_overlap"


def test_nere3562_r1_overlap_proof_expires_when_warmup_changes(native_5min_16d_db: tuple[Path, list[str]]) -> None:
    """NERE-3562 R1 P0-3a: overlap proof binds chunk_sessions & overlap_sessions; warmup edit expires proof & clears stale attr on re-verify."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.factor_base import FactorBase
    from utils.factor_core.slot_execution_mode import resolve_slot_execution_mode

    db, days = native_5min_16d_db
    win_days = days[:9]
    ov_cls = _make_overlap_5min_factor(chunk_sessions=4, window_days=4, warmup_sessions=4)
    with _open_ro(db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        options = dict(n_truncations=1, n_pit_samples=1, seed=7, use_cache=False)
        f = ov_cls(None, "warmup", win_days[0], win_days[-1], slot=slot, stock_pool=["000001.XSHE", "000002.XSHE"],
                   data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional")
        assert verify_factor_causality(f, **options).resolved_reason == "dynamic_pit_intraday_overlap"
        f.chunk_sessions = 5
        assert resolve_slot_execution_mode(f, FactorBase, bar_grid=True)[1] != "dynamic_pit_intraday_overlap"
        f.chunk_sessions = 4
        f.WARMUP_SESSIONS = 1
        route = resolve_slot_execution_mode(f, FactorBase, bar_grid=True)[1]
        report = verify_factor_causality(f, **options)
        assert route != "dynamic_pit_intraday_overlap"
        assert report.resolved_reason != "dynamic_pit_intraday_overlap"
        assert getattr(f, "_causal_gate_intraday_streaming", None) is None


def test_nere3562_r1_two_stage_proof_expires_when_chunk_changes(native_5min_16d_db: tuple[Path, list[str]]) -> None:
    """NERE-3562 R1 P0-3b: two-stage proof binds chunk_sessions; in-place edit expires proof immediately."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.factor_base import FactorBase
    from utils.factor_core.slot_execution_mode import resolve_slot_execution_mode

    db, days = native_5min_16d_db
    ts_cls = _make_two_stage_5min_factor(chunk_sessions=4, window_days=4, with_calculate_factor=False)
    with _open_ro(db) as conn:
        ts = ts_cls(None, "ts_cs", days[0], days[8], slot=build_cn_equity_bars(conn, frequency="5min"),
                    stock_pool=["000001.XSHE", "000002.XSHE"], data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional")
        assert verify_factor_causality(ts, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False).resolved_reason == "dynamic_pit_intraday_two_stage"
        ts.chunk_sessions = 5
        assert resolve_slot_execution_mode(ts, FactorBase, bar_grid=True) == ("pit_replay", "fallback_pit_replay:two_stage_streaming_proof_required")


def test_nere3562_r1_protocol_only_factor_replays_after_scope_expands(native_5min_16d_db: tuple[Path, list[str]]) -> None:
    """NERE-3562 R1 P0-4: protocol-only two-stage factor executes equivalent PIT replay after scope expansion; incomplete bar factor reports no fallback."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.factor_base import FactorBase
    from utils.factor_core.slot_execution_mode import supports_pit_replay_fallback

    db, days = native_5min_16d_db
    cls = _make_two_stage_5min_factor(chunk_sessions=4, with_calculate_factor=False)

    class _IncompleteBarFactor(FactorBase):
        pass

    with _open_ro(db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        kw = dict(slot=slot, stock_pool=["000001.XSHE", "000002.XSHE"], data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional")
        f = cls(None, "scope", days[0], days[3], **kw)
        assert supports_pit_replay_fallback(f) is True
        assert supports_pit_replay_fallback(_IncompleteBarFactor(None, "inc", days[0], days[3], **kw)) is False
        g = verify_factor_causality(f, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False)
        assert g.resolved_reason == "dynamic_pit_intraday_two_stage"
        vals_4d = f.get_factor_values(force_recalculate=True)
        f.end_date = days[6]
        values = f.get_factor_values(force_recalculate=True)
        assert f.last_slot_execution_mode == "pit_replay"
        assert list(values.index.strftime("%Y-%m-%d")) == days[:7]
        pd.testing.assert_frame_equal(values.iloc[:4], vals_4d, check_exact=False, atol=1e-9, rtol=1e-7)


def test_nere3562_r1_stage2_empty_result_matches_halted_daily_grid(native_5min_16d_db: tuple[Path, list[str]]) -> None:
    """NERE-3562 R1 P1-1: empty Stage-2 DataFrame aligns to daily grid with NaN before halted masking (no IndexError)."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.factor_core.intraday_streaming import normalize_stage2_daily_output

    db, days = native_5min_16d_db
    base = _make_two_stage_5min_factor(with_calculate_factor=False)

    class EmptyStage2(base):
        def calculate_daily_from_reduced(self, data):
            return pd.DataFrame()

    with _open_ro(db) as conn:
        f = EmptyStage2(None, "empty", days[0], days[8], slot=build_cn_equity_bars(conn, frequency="5min"),
                        stock_pool=["000001.XSHE", "000002.XSHE"], data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional")
        g = verify_factor_causality(f, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False)
        assert g.fast_path_allowed is False
        daily_keys = pd.DataFrame({
            "timestamp_utc": pd.to_datetime(["2026-01-13 06:55:00+00:00", "2026-01-14 06:55:00+00:00"]),
            "instrument_id": ["000001.XSHE", "000002.XSHE"],
            "session_id": [days[6], days[7]],
        })
        aligned = normalize_stage2_daily_output(pd.DataFrame(), daily_keys)
        assert len(aligned) == 2 and aligned["factor_value"].isna().all()


@pytest.mark.parametrize("streaming_mode", ["two_stage", "overlap_window"])
def test_nere3564_c1_zero_eager_slot_clock_and_bounded_chunk_rows(
    native_5min_16d_db: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch, streaming_mode: str,
) -> None:
    """NERE-3564 C1: lazy intraday schedule never calls _slot_clock and bounds chunk_clock rows."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.factor_core import bar_bridge

    base_db, days = native_5min_16d_db
    win_days, insts = days[:9], ["000001.XSHE", "000002.XSHE"]
    chunk_sessions = 3
    overlap_sessions = 0 if streaming_mode == "two_stage" else 2
    cls = (
        _make_two_stage_5min_factor(chunk_sessions=chunk_sessions, window_days=2)
        if streaming_mode == "two_stage"
        else _make_overlap_5min_factor(chunk_sessions=chunk_sessions, window_days=2, warmup_sessions=overlap_sessions)
    )

    def _forbid_eager_clock(*_a, **_kw):
        raise AssertionError("eager slot_clock must not be called")

    seen_chunk_rows: list[int] = []
    orig_read = bar_bridge._read_slot_bars

    def _track_read(self_obj, **kwargs):
        exp = kwargs.get("expected")
        if exp is not None:
            seen_chunk_rows.append(len(exp))
        return orig_read(self_obj, **kwargs)

    with _open_ro(base_db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        fac = cls(
            None, f"c1_lazy_{streaming_mode}", win_days[0], win_days[-1],
            stock_pool=insts, slot=slot, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
        )
        if streaming_mode == "two_stage":
            monkeypatch.setattr(fac, "_slot_clock", _forbid_eager_clock)
        gate = verify_factor_causality(fac, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False)
        assert gate.ok and gate.causal_passed is True
        if streaming_mode == "overlap_window":
            monkeypatch.setattr(fac, "_slot_clock", _forbid_eager_clock)
        monkeypatch.setattr(bar_bridge, "_read_slot_bars", _track_read)
        out = fac.get_factor_values(force_recalculate=True)

    max_allowed_rows = (chunk_sessions + overlap_sessions) * len(insts) * 48
    assert seen_chunk_rows and max(seen_chunk_rows) <= max_allowed_rows
    assert len(fac.market_bar_grid) == len(insts) * len(win_days)
    assert fac.last_performance_metrics["intraday_streaming_mode"] == streaming_mode
    assert fac.last_performance_metrics["chunk_sessions"] == chunk_sessions
    assert fac.last_performance_metrics["chunk_count"] == 3
    fp = out.attrs["factor_input_fingerprint"]
    assert fp["intraday_streaming_mode"] == streaming_mode
    assert isinstance(fp.get("factor_input_sha256"), str) and len(fp["factor_input_sha256"]) == 64


def test_nere3564_c2a_lazy_clock_equivalence_heterogeneous_and_rth() -> None:
    """NERE-3564 C2-a (I2): lazy chunk clock matches slot_clock() 100% across heterogeneous/RTH/custom calendars."""
    from types import SimpleNamespace
    from utils.factor_core import slot_replay
    from utils.session_calendar import SessionCalendar
    from utils.slots.intraday_clock import build_intraday_session_schedule, iter_lazy_intraday_session_chunks
    from utils.time_axis.frequency import Frequency

    cal_a = SessionCalendar(
        "custom_a", "2026-01-05", "2026-01-09",
        custom_sessions={
            "timezone": "Asia/Shanghai",
            "dates": ["2026-01-05", "2026-01-06", "2026-01-08", "2026-01-09"],
            "segments": [{"open": "09:30", "close": "11:30"}, {"open": "13:00", "close": "15:00"}],
        },
    )
    cal_b_base = SessionCalendar(
        "custom_b", "2026-01-05", "2026-01-09",
        custom_sessions={
            "timezone": "Asia/Shanghai",
            "dates": ["2026-01-05", "2026-01-07", "2026-01-08"],
            "segments": [{"open": "09:30", "close": "10:15"}],
        },
    )

    class _CustomAvailCal:
        def __init__(self, base: SessionCalendar) -> None:
            self._base = base

        @property
        def calendar_hash(self) -> str:
            return f"{self._base.calendar_hash}_shift"

        def sessions(self, start=None, end=None):
            return self._base.sessions(start, end)

        def session_at(self, ts_utc, view="ETH", *, frequency=None):
            return self._base.session_at(ts_utc, view, frequency=frequency)

        def bar_grid(self, frequency, start=None, end=None, *, view="ETH", bucket_strategy=None):
            g = self._base.bar_grid(frequency, start, end, view=view, bucket_strategy=bucket_strategy)
            return g.assign(signal_available_at=g["timestamp_utc"] + pd.Timedelta(minutes=10))

    cal_b = _CustomAvailCal(cal_b_base)

    class _HeteroCal:
        calendar_hash = cal_a.calendar_hash

        def for_instrument(self, rec: dict):
            return cal_b if rec["instrument_id"] == "INST_B" else cal_a

    class _MetaUniverse:
        def instrument_metadata(self, stocks):
            return pd.DataFrame([{"instrument_id": s} for s in stocks])

    freq_5m = Frequency.parse("5min")
    fake_factor = SimpleNamespace(
        slot=SimpleNamespace(calendar=_HeteroCal(), universe=_MetaUniverse(), bar_feed=SimpleNamespace(bucket_strategy=None)),
        _frequency_route=SimpleNamespace(frequency=freq_5m, bar_grid=True),
        session_view="ETH",
        start_date="2026-01-05",
        end_date="2026-01-09",
        all_stocks=["INST_B", "INST_A"],
    )
    strat_fn = lambda _f, _freq, inst: "session_clock" if inst == "INST_B" else "segment_anchored"
    eager_clock = slot_replay.slot_clock(fake_factor, strat_fn).reset_index(drop=True)
    sched = build_intraday_session_schedule(fake_factor, strat_fn)
    chunks = [c for _, c in iter_lazy_intraday_session_chunks(fake_factor, sched, chunk_sessions=2)]
    assembled = pd.concat(chunks, ignore_index=True).sort_values(["instrument_id", "timestamp_utc"]).reset_index(drop=True)
    cols = ["timestamp_utc", "session_id", "signal_available_at", "instrument_id"]
    pd.testing.assert_frame_equal(assembled[cols], eager_clock[cols])

    eager_daily = (
        eager_clock.sort_values(["instrument_id", "timestamp_utc"], kind="mergesort")
        .groupby(["instrument_id", "session_id"], sort=False, as_index=False)
        .last()
        .sort_values(["instrument_id", "timestamp_utc"], kind="mergesort")
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(sched.daily_targets[cols], eager_daily[cols])

    rth_cal = SessionCalendar("CME Globex Equity", "2026-01-16", "2026-01-20", rth_reference_calendar="NYSE")
    rth_factor = SimpleNamespace(
        slot=SimpleNamespace(calendar=rth_cal, universe=SimpleNamespace(), bar_feed=SimpleNamespace(bucket_strategy="segment_anchored")),
        _frequency_route=SimpleNamespace(frequency=Frequency.parse("1h"), bar_grid=True),
        session_view="RTH",
        start_date="2026-01-16",
        end_date="2026-01-20",
        all_stocks=["ES"],
    )
    rth_eager = slot_replay.slot_clock(rth_factor, lambda *_: "segment_anchored").reset_index(drop=True)
    rth_sched = build_intraday_session_schedule(rth_factor, lambda *_: "segment_anchored")
    rth_assembled = pd.concat(
        [c for _, c in iter_lazy_intraday_session_chunks(rth_factor, rth_sched, chunk_sessions=1)],
        ignore_index=True,
    ).sort_values(["instrument_id", "timestamp_utc"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(rth_assembled[cols], rth_eager[cols])
    assert "2026-01-19" not in set(rth_sched.sessions)


@pytest.mark.parametrize("streaming_mode", ["two_stage", "overlap_window"])
def test_nere3564_c2b_lazy_vs_eager_streaming_zero_diff(
    native_5min_16d_db: tuple[Path, list[str]], streaming_mode: str,
) -> None:
    """NERE-3564 C2-b (I2): lazy schedule streaming matches eager slot_clock streaming with 0 mask diff and max_abs_diff == 0.0."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.contracts.factor_bridge import incomplete_bar_keys, mask_incomplete_bars, session_daily_frame
    from utils.factor_core import bar_bridge, intraday_streaming

    base_db, days = native_5min_16d_db
    win_days, insts = days[:9], ["000001.XSHE", "000002.XSHE"]
    cls, runner = (
        (_make_two_stage_5min_factor(chunk_sessions=3, window_days=3), intraday_streaming.run_intraday_two_stage_bar_slot)
        if streaming_mode == "two_stage"
        else (_make_overlap_5min_factor(chunk_sessions=3, window_days=3, warmup_sessions=3), intraday_streaming.run_intraday_overlap_bar_slot)
    )
    with _open_ro(base_db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        fac = cls(None, f"c2_eq_{streaming_mode}", win_days[0], win_days[-1], stock_pool=insts, slot=slot, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional")
        assert verify_factor_causality(fac, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False).ok
        lazy_panel = fac.get_factor_values(force_recalculate=True)
        lazy_sha = lazy_panel.attrs["factor_input_fingerprint"]["factor_input_sha256"]

        eager_clk = fac._slot_clock()
        eager_tgt = eager_clk.sort_values(["instrument_id", "timestamp_utc"], kind="mergesort").groupby(["instrument_id", "session_id"], sort=False, as_index=False).last()
        eager_vals, _ = runner(
            fac, eager_clk, eager_tgt,
            read_slot_bars=bar_bridge._read_slot_bars,
            remember_market_bars=bar_bridge._remember_market_bars,
            pool_mask_fn=bar_bridge._pool_mask,
            remember=True,
        )
        eager_panel = session_daily_frame(mask_incomplete_bars(eager_vals, incomplete_bar_keys(fac.market_bar_grid)), fac.market_bar_grid)
        np.testing.assert_array_equal(lazy_panel.isna(), eager_panel.isna())
        valid = lazy_panel.notna()
        assert float((lazy_panel[valid] - eager_panel[valid]).abs().max().max()) == 0.0
        assert lazy_sha == eager_vals.attrs["factor_input_fingerprint"]["factor_input_sha256"]


@pytest.mark.parametrize("case", ["nominal_i7", "stage1_leak", "dyn_pool_factor", "dyn_pool_raw"])
def test_nere3564_c3a_lazy_gate_no_degradation(
    native_5min_16d_db: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    """NERE-3564 C3-a (I1/I4/I7): lazy two-stage gate keeps full leak/I7/dynamic-pool enforcement without calling _slot_clock."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    assert "slots/intraday_clock.py" in READER_SOURCE_DEPENDENCIES
    base_db, days = native_5min_16d_db
    win_days, insts = days[:8], ["000001.XSHE", "000002.XSHE"]

    def _forbid_eager_clock(*_a, **_kw):
        raise AssertionError("eager slot_clock must not be called")

    with _open_ro(base_db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        if case == "nominal_i7":
            cls = _make_two_stage_5min_factor(chunk_sessions=4, window_days=2, nominal_stage1=True)
            fac = cls(None, "c3_nom", win_days[0], win_days[-1], stock_pool=insts, slot=slot, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional")
            monkeypatch.setattr(fac, "_slot_clock", _forbid_eager_clock)
            gate = verify_factor_causality(fac, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False)
            assert gate.price_scale_invariant is False and gate.resolved_mode == "pit_replay"
            assert gate.ok and gate.causal_passed and not gate.fast_path_allowed
        elif case == "stage1_leak":
            base_ts = _make_two_stage_5min_factor(chunk_sessions=4, window_days=2, with_calculate_factor=False)

            class _LeakyS1(base_ts):
                def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
                    red = super().reduce_intraday_session(bar_chunk).sort_values(["instrument_id", "session_id"])
                    red["intra_stat"] = red["intra_stat"] + red.groupby("instrument_id")["intra_stat"].shift(-1).fillna(0.0)
                    return red

            fac = _LeakyS1(None, "c3_leak", win_days[0], win_days[-1], stock_pool=insts, slot=slot, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional")
            monkeypatch.setattr(fac, "_slot_clock", _forbid_eager_clock)
            assert verify_factor_causality(fac, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False, on_failure="fallback").causal_passed is False
        else:
            dp_mode = "factor" if case == "dyn_pool_factor" else "raw"
            pools = {win_days[0]: ["000001.XSHE", "000002.XSHE"], win_days[3]: ["000002.XSHE"], win_days[6]: ["000001.XSHE", "000002.XSHE"]}
            cls = _make_two_stage_5min_factor(chunk_sessions=4, window_days=2)
            fac = cls(
                None, f"c3_dp_{dp_mode}", win_days[0], win_days[-1], stock_pool=insts, slot=slot,
                data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
                use_dynamic_pool=True, stock_pools_by_period=pools, dynamic_pool_mode=dp_mode,
            )
            monkeypatch.setattr(fac, "_slot_clock", _forbid_eager_clock)
            gate = verify_factor_causality(fac, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False)
            assert gate.ok and gate.resolved_reason == "dynamic_pit_intraday_two_stage"


def test_nere3564_c3b_pre_read_cache_key_invalidation_and_hit(
    native_5min_16d_db: tuple[Path, list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3564 C3-b: pre-read cache key uses lazy schedule signature and invalidates on scope/chunk_sessions edits."""
    from dataclasses import replace
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.factor_base import FactorBase, StockFilter
    from utils.factor_core import bar_bridge, cache as cache_mod
    from utils.pit import apply_pit_adjustment
    from utils.slots.intraday_clock import build_intraday_session_schedule

    base_db, days = native_5min_16d_db
    win_days, insts = days[:8], ["000001.XSHE", "000002.XSHE"]

    def _forbid_eager_clock(*_a, **_kw):
        raise AssertionError("eager slot_clock must not be called")

    with _open_ro(base_db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        fp_slot = replace(slot, slot_data_fingerprint={"content": "v1"}, slot_config_hash=slot.slot_config_hash or "c3_cfg_hash")
        cls = _make_two_stage_5min_factor(chunk_sessions=4, window_days=2)
        cache_dir = str(tmp_path / "pre_cache")

        def _make_cached(s_date=win_days[0], e_date=win_days[-1], pool=insts, cs=4, sl=fp_slot):
            f = cls(None, "c3_cache", s_date, e_date, stock_pool=list(pool), slot=sl, cache_dir=cache_dir, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional")
            f.chunk_sessions = cs
            monkeypatch.setattr(f, "_slot_clock", _forbid_eager_clock)
            return f

        f0 = _make_cached()
        sched0 = build_intraday_session_schedule(f0, bar_bridge._bucket_strategy)
        k0 = cache_mod.build_slot_pre_read_cache_key(
            f0, FactorBase, StockFilter, apply_pit_adjustment, sched0, sched0.daily_targets, "vectorized",
            remember=True, pit_execution_mode="one_pass",
            intraday_streaming_config={"mode": "two_stage", "chunk_sessions": 4, "overlap_sessions": None},
        )
        k0_sig = cache_mod.build_slot_pre_read_cache_key(
            f0, FactorBase, StockFilter, apply_pit_adjustment, None, sched0.daily_targets, "vectorized",
            remember=True, pit_execution_mode="one_pass", clock_signature=sched0.signature,
        )
        assert isinstance(k0, str) and k0.startswith("slot-pre-v2-")
        assert isinstance(k0_sig, str) and k0_sig.startswith("slot-pre-v2-")

        f_start = _make_cached(s_date=win_days[1])
        s_start = build_intraday_session_schedule(f_start, bar_bridge._bucket_strategy)
        k_start = cache_mod.build_slot_pre_read_cache_key(f_start, FactorBase, StockFilter, apply_pit_adjustment, s_start, s_start.daily_targets, "vectorized", remember=True, pit_execution_mode="one_pass", intraday_streaming_config={"mode": "two_stage", "chunk_sessions": 4, "overlap_sessions": None})

        f_end = _make_cached(e_date=win_days[-2])
        s_end = build_intraday_session_schedule(f_end, bar_bridge._bucket_strategy)
        k_end = cache_mod.build_slot_pre_read_cache_key(f_end, FactorBase, StockFilter, apply_pit_adjustment, s_end, s_end.daily_targets, "vectorized", remember=True, pit_execution_mode="one_pass", intraday_streaming_config={"mode": "two_stage", "chunk_sessions": 4, "overlap_sessions": None})

        f_stocks = _make_cached(pool=["000001.XSHE"])
        s_stocks = build_intraday_session_schedule(f_stocks, bar_bridge._bucket_strategy)
        k_stocks = cache_mod.build_slot_pre_read_cache_key(f_stocks, FactorBase, StockFilter, apply_pit_adjustment, s_stocks, s_stocks.daily_targets, "vectorized", remember=True, pit_execution_mode="one_pass", intraday_streaming_config={"mode": "two_stage", "chunk_sessions": 4, "overlap_sessions": None})

        class _AlteredHashCal:
            def __init__(self, inner):
                self._inner = inner

            @property
            def calendar_hash(self) -> str:
                return "a" * 64

            def sessions(self, start=None, end=None):
                return self._inner.sessions(start, end)

            def session_at(self, ts_utc, view="ETH", *, frequency=None):
                return self._inner.session_at(ts_utc, view, frequency=frequency)

            def bar_grid(self, frequency, start=None, end=None, *, view="ETH", bucket_strategy=None):
                return self._inner.bar_grid(frequency, start, end, view=view, bucket_strategy=bucket_strategy)

            def __getattr__(self, name):
                return getattr(self._inner, name)

        cal_slot = replace(fp_slot, calendar=_AlteredHashCal(fp_slot.calendar))
        f_cal = _make_cached(sl=cal_slot)
        s_cal = build_intraday_session_schedule(f_cal, bar_bridge._bucket_strategy)
        k_cal = cache_mod.build_slot_pre_read_cache_key(f_cal, FactorBase, StockFilter, apply_pit_adjustment, s_cal, s_cal.daily_targets, "vectorized", remember=True, pit_execution_mode="one_pass", intraday_streaming_config={"mode": "two_stage", "chunk_sessions": 4, "overlap_sessions": None})

        f_cs = _make_cached(cs=2)
        s_cs = build_intraday_session_schedule(f_cs, bar_bridge._bucket_strategy)
        k_cs = cache_mod.build_slot_pre_read_cache_key(f_cs, FactorBase, StockFilter, apply_pit_adjustment, s_cs, s_cs.daily_targets, "vectorized", remember=True, pit_execution_mode="one_pass", intraday_streaming_config={"mode": "two_stage", "chunk_sessions": 2, "overlap_sessions": None})
        k_cs_direct = cache_mod.build_slot_pre_read_cache_key(f_cs, FactorBase, StockFilter, apply_pit_adjustment, s_cs, s_cs.daily_targets, "vectorized", remember=True, pit_execution_mode="one_pass")
        k0_direct = cache_mod.build_slot_pre_read_cache_key(f0, FactorBase, StockFilter, apply_pit_adjustment, sched0, sched0.daily_targets, "vectorized", remember=True, pit_execution_mode="one_pass")

        assert len({k0, k_start, k_end, k_stocks, k_cal, k_cs}) == 6
        assert k0_direct != k_cs_direct

        # End-to-end pre-read cache hit with _slot_clock forbidden
        assert verify_factor_causality(f0, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False).ok
        out1 = f0.get_factor_values(force_recalculate=False)
        assert f0.last_performance_metrics["slot_cache_hit"] is False
        orig_read = bar_bridge._read_slot_bars
        monkeypatch.setattr(bar_bridge, "_read_slot_bars", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("cache hit must not read bars")))
        out2 = f0.get_factor_values(force_recalculate=False)
        monkeypatch.setattr(bar_bridge, "_read_slot_bars", orig_read)
        assert f0.last_performance_metrics["slot_cache_hit"] is True
        pd.testing.assert_frame_equal(out1, out2)


@pytest.fixture(scope="module")
def _nere3564_c4_pit_ref(native_5min_16d_db: tuple[Path, list[str]]) -> pd.DataFrame:
    base_db, days = native_5min_16d_db
    win_days, insts = days[:5], ["000001.XSHE", "000002.XSHE"]
    cls = _make_two_stage_5min_factor(chunk_sessions=2, window_days=2)
    with _open_ro(base_db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        return cls(
            None, "c4_ref", win_days[0], win_days[-1],
            stock_pool=insts, slot=slot, data_frequency="5min", output_frequency="1d",
            analysis_mode="cross_sectional", slot_execution_mode="pit_replay",
        ).get_factor_values(force_recalculate=True)


@pytest.mark.parametrize("fallback_case", ["unverified", "revoked_dual", "revoked_proto", "explicit_pit_replay"])
def test_nere3564_c4_fail_closed_fallback_to_pit_replay(
    native_5min_16d_db: tuple[Path, list[str]], _nere3564_c4_pit_ref: pd.DataFrame, fallback_case: str,
) -> None:
    """NERE-3564 C4: unverified, proof-revoked, or explicit pit_replay 5min->1d factors fall back safely with exact parity."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.factor_core import bar_bridge
    from utils.slots.intraday_clock import build_intraday_session_schedule

    base_db, days = native_5min_16d_db
    win_days, insts = days[:5], ["000001.XSHE", "000002.XSHE"]

    with _open_ro(base_db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        kw = dict(stock_pool=insts, slot=slot, data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional")
        if fallback_case == "unverified":
            fac = _make_two_stage_5min_factor(chunk_sessions=2, window_days=2)(None, "c4_unv", win_days[0], win_days[-1], **kw)
            out = fac.get_factor_values(force_recalculate=True)
            assert fac.last_slot_execution_mode == "pit_replay"
            pd.testing.assert_frame_equal(out, _nere3564_c4_pit_ref, check_exact=False, atol=1e-9, rtol=1e-7)
        elif fallback_case == "revoked_dual":
            fac = _make_two_stage_5min_factor(chunk_sessions=2, window_days=2)(None, "c4_rev_dual", win_days[0], win_days[-1], **kw)
            assert verify_factor_causality(fac, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False).ok
            fac._causal_gate_intraday_streaming = None
            out = fac.get_factor_values(force_recalculate=True)
            assert fac.last_performance_metrics["slot_execution_reason"] == "dynamic_pit_one_pass"
            assert "intraday_streaming_mode" not in fac.last_performance_metrics
            pd.testing.assert_frame_equal(out, _nere3564_c4_pit_ref, check_exact=False, atol=1e-9, rtol=1e-7)
        elif fallback_case == "revoked_proto":
            fac = _make_two_stage_5min_factor(chunk_sessions=2, window_days=2, with_calculate_factor=False)(None, "c4_rev_proto", win_days[0], win_days[-1], **kw)
            assert verify_factor_causality(fac, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False).ok
            fac._causal_gate_intraday_streaming = None
            out = fac.get_factor_values(force_recalculate=True)
            assert fac.last_slot_execution_mode == "pit_replay"
            pd.testing.assert_frame_equal(out, _nere3564_c4_pit_ref, check_exact=False, atol=1e-9, rtol=1e-7)
        else:
            fac = _make_two_stage_5min_factor(chunk_sessions=2, window_days=2, with_calculate_factor=False)(None, "c4_exp_pit", win_days[0], win_days[-1], **kw)
            sched = build_intraday_session_schedule(fac, bar_bridge._bucket_strategy)
            vals = bar_bridge.causal_slot_values(fac, sched, execution_mode="pit_replay", remember=True)
            assert fac.last_slot_execution_mode == "pit_replay"
            assert len(vals) == len(sched.daily_targets)
            clock = fac._slot_clock()
            targets = clock.groupby(["instrument_id", "session_id"], sort=False, as_index=False).last()
            reference = bar_bridge.causal_slot_values(fac, clock, targets=targets, execution_mode="pit_replay", remember=True)
            pd.testing.assert_frame_equal(vals, reference, check_exact=True)


@pytest.mark.parametrize("wrapped", [False, True])
def test_nere3564_r2_lazy_clock_honors_instance_grid(wrapped: bool) -> None:
    """NERE-3564 R2 P1-1 (I2): lazy schedule honors instance-level bar_grid overrides and adapter namespaces."""
    from types import SimpleNamespace as NS
    from utils.factor_core.slot_replay import slot_clock
    from utils.session_calendar import SessionCalendar
    from utils.slots.intraday_clock import build_intraday_session_schedule
    from utils.time_axis.frequency import Frequency

    start, end = "2026-01-05", "2026-01-09"
    base = SessionCalendar("XSHG", start, end)
    original_grid = base.bar_grid

    def shifted_grid(*args, **kwargs):
        grid = original_grid(*args, **kwargs)
        return grid.assign(signal_available_at=grid.timestamp_utc + pd.Timedelta("15min"))

    cal = NS(default=base, sessions=base.sessions, session_at=base.session_at, calendar_hash=base.calendar_hash) if wrapped else base
    cal.bar_grid = shifted_grid
    factor = NS(
        slot=NS(calendar=cal, universe=NS(), bar_feed=None),
        _frequency_route=NS(frequency=Frequency.parse("5min")),
        session_view="ETH",
        start_date=start,
        end_date=end,
        all_stocks=["A"],
    )
    strategy = lambda *_: "segment_anchored"
    eager = slot_clock(factor, strategy)
    lazy = build_intraday_session_schedule(factor, strategy)
    assert lazy.daily_targets.signal_available_at.iloc[-1] == eager.signal_available_at.iloc[-1]


@pytest.mark.parametrize("partial", [True, False])
def test_nere3564_r2_lazy_windows_match_after_availability_cutoff(partial: bool) -> None:
    """NERE-3564 R2 P1-2 (I2): lazy _chunk_windows preserves availability-filtered sessions, warmup, as_of, and NaT filtering."""
    from types import SimpleNamespace as NS
    from utils.factor_core import intraday_streaming, slot_replay
    from utils.session_calendar import SessionCalendar
    from utils.slots.intraday_clock import build_intraday_session_schedule
    from utils.time_axis.frequency import Frequency

    base = SessionCalendar("XSHG", "2026-01-05", "2026-01-09")

    class Calendar:
        calendar_hash, sessions, session_at = "a" * 64, base.sessions, base.session_at

        def bar_grid(self, *args, **kwargs):
            grid = base.bar_grid(*args, **kwargs)
            delay = pd.to_timedelta(grid.session_id.eq("2026-01-06").astype(int) * 7, unit="D")
            release = grid.timestamp_utc + pd.Timedelta("5min") + delay
            return grid.assign(signal_available_at=release if partial else release.mask(grid.timestamp_utc.dt.minute.eq(30)))

    f = NS(
        slot=NS(calendar=Calendar(), universe=NS(), bar_feed=None),
        _frequency_route=NS(frequency=Frequency.parse("5min")),
        session_view="ETH",
        start_date=base.start,
        end_date=base.end,
        all_stocks=["A"],
    )
    eager = slot_replay.slot_clock(f, lambda *_: "segment_anchored")
    lazy = build_intraday_session_schedule(f, lambda *_: "segment_anchored")
    targets = lazy.daily_targets.query('session_id != "2026-01-06"') if partial else lazy.daily_targets

    def windows(clock):
        stream = intraday_streaming._chunk_windows(clock, targets, 2, 1)
        return [(tuple(c.timestamp_utc), asof, tuple(t.session_id), warm) for c, asof, t, warm in stream]

    assert windows(lazy) == windows(eager)


def test_nere3564_r2_cache_leaf_contract() -> None:
    """NERE-3564 R2 P1-3: utils/factor_core/cache.py stays <= 500 lines with zero factor_core/factor_base imports."""
    import ast

    cache_path = Path(__file__).resolve().parents[1] / "utils" / "factor_core" / "cache.py"
    source = cache_path.read_text(encoding="utf-8")
    imports = [node.module or "" for node in ast.walk(ast.parse(source)) if isinstance(node, ast.ImportFrom)]
    assert len(source.splitlines()) <= 500
    assert not any(name.startswith(("utils.factor_core", "utils.factor_base")) for name in imports)


@pytest.mark.parametrize("mode", ["raw", "factor"])
def test_nere3564_r2_lazy_gate_rejects_out_of_pool_rows(
    native_5min_16d_db: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    """NERE-3564 R2 P1-4 (I4): lazy two-stage gate rejects out-of-pool cross-sectional contamination under raw and factor modes."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    db, days = native_5min_16d_db
    inst = ["000001.XSHE", "000002.XSHE"]
    base = _make_two_stage_5min_factor(chunk_sessions=3, with_calculate_factor=False, window_days=2)

    class Leaky(base):
        def calculate_daily_from_reduced(self, panel):
            sizes = panel.groupby("session_id")["instrument_id"].transform("size").astype(float)
            return panel[["timestamp_utc", "instrument_id"]].assign(factor_value=sizes)

    def forbid(*args, **kwargs):
        raise AssertionError("eager slot_clock must not be called")

    with _open_ro(db) as conn:
        fac = Leaky(
            None, "pool_ghost", days[0], days[7], stock_pool=inst,
            slot=build_cn_equity_bars(conn, frequency="5min"),
            data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
            use_dynamic_pool=True, dynamic_pool_mode=mode,
            stock_pools_by_period={days[0]: inst, days[3]: inst[1:], days[6]: inst},
        )
        monkeypatch.setattr(fac, "_slot_clock", forbid)
        gate = verify_factor_causality(fac, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False, on_failure="fallback")
    assert gate.causal_passed is False
    assert gate.resolved_reason == "fallback_pit_replay:out_of_pool_section_contamination"


def test_nere3564_r3_lazy_gate_handles_session_without_availability(
    native_5min_16d_db: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3564 R3 P1: lazy two-stage gate tolerates a session whose signal_available_at is all NaT."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    db, days = native_5min_16d_db
    missing_day = days[3]
    insts = ["000001.XSHE", "000002.XSHE"]
    with _open_ro(db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min", adjustment="none")
        original = slot.calendar.bar_grid

        def missing_grid(*args, **kwargs):
            grid = original(*args, **kwargs)
            available = grid.timestamp_utc + pd.Timedelta("5min")
            return grid.assign(signal_available_at=available.mask(grid.session_id.eq(missing_day)))

        monkeypatch.setattr(slot.calendar, "bar_grid", missing_grid)
        cls = _make_two_stage_5min_factor(chunk_sessions=3, window_days=2, with_calculate_factor=False)
        fac = cls(
            None, "missing_release", days[0], days[7], stock_pool=insts, slot=slot,
            data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
            use_dynamic_pool=True, dynamic_pool_mode="factor",
            stock_pools_by_period={days[0]: insts, missing_day: insts[1:], days[6]: insts},
        )
        gate = verify_factor_causality(fac, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False, on_failure="fallback")
    assert gate.causal_passed is True
    assert gate.resolved_reason == "intraday_two_stage"


def test_nere3578_c_perf_1_whole_chunk_stage1_call_count_and_exact_parity(
    native_5min_16d_db: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3578 / NERE-3619 CB-4 (I1/I2/I4/C5): hoisted chunk normalization + structural per-session Stage-1 isolation (solo & batch)."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.factor_core import intraday_streaming
    from utils.factor_core.batch_shared_bar_context import batch_materialize_bar_factors

    base_db, days = native_5min_16d_db
    win_days = days[:10]  # 10 sessions / chunk_sessions=4 -> 3 chunks
    insts = ["000001.XSHE", "000002.XSHE"]
    base_cls = _make_two_stage_5min_factor(chunk_sessions=4, window_days=3, with_calculate_factor=False)

    class _CountingTwoStage(base_cls):
        def __init__(self, *args, **kwargs):
            self.s1_calls = 0
            self.max_sessions_seen = 0
            super().__init__(*args, **kwargs)

        def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
            self.s1_calls += 1
            self.max_sessions_seen = max(self.max_sessions_seen, int(bar_chunk["session_id"].nunique()))
            return super().reduce_intraday_session(bar_chunk)

    with _open_ro(base_db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        kw = dict(
            stock_pool=insts, slot=slot, data_frequency="5min", output_frequency="1d",
            analysis_mode="cross_sectional", use_dynamic_pool=True, dynamic_pool_mode="factor",
            stock_pools_by_period={win_days[0]: insts, win_days[5]: [insts[0]], win_days[8]: insts},
        )
        f_solo = _CountingTwoStage(None, "cperf1_solo", win_days[0], win_days[-1], **kw)
        f_b1 = _CountingTwoStage(None, "cperf1_b1", win_days[0], win_days[-1], **kw)
        f_b2 = _CountingTwoStage(None, "cperf1_b2", win_days[0], win_days[-1], **kw)
        gate = verify_factor_causality(f_solo, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False)
        assert gate.ok and gate.resolved_reason == "dynamic_pit_intraday_two_stage"
        for fac in (f_b1, f_b2):
            fac._causal_gate_passed = True
            fac._causal_gate_price_scale_invariant = f_solo._causal_gate_price_scale_invariant
            fac._causal_gate_scope = dict(f_solo._causal_gate_scope)
            fac._causal_gate_intraday_streaming = dict(f_solo._causal_gate_intraday_streaming)
            fac._causal_gate_unfiltered_union_verified = f_solo._causal_gate_unfiltered_union_verified
        f_solo.s1_calls = 0
        f_solo.max_sessions_seen = 0

        # Solo materialization: structural per-session Stage-1 (10 calls, 1 session/call) with chunk-hoisted daily_keys & normalize (3 calls each), zero deepcopy.
        import copy as _copy_mod
        orig_dk = intraday_streaming.daily_keys_from_bar_grid
        orig_norm = intraday_streaming.normalize_stage1_reduced_frame
        orig_reduce = intraday_streaming.reduce_stage1_bar_grid
        dk_calls, norm_calls, deepcopy_calls, attrs_restored = [0], [0], [0], []

        def _count_dk(cg: pd.DataFrame) -> pd.DataFrame:
            dk_calls[0] += 1
            return orig_dk(cg)

        def _count_norm(*args, **kwargs) -> pd.DataFrame:
            norm_calls[0] += 1
            return orig_norm(*args, **kwargs)

        def _check_attrs_and_dc(factor, bar_grid, *, pool_mask_fn=None, per_session=True):
            cal_before = dict(bar_grid.attrs.get("calendar_hash", {}))
            orig_dc = _copy_mod.deepcopy

            def _count_dc(x, memo=None):
                deepcopy_calls[0] += 1
                return orig_dc(x, memo)

            monkeypatch.setattr(_copy_mod, "deepcopy", _count_dc)
            try:
                res = orig_reduce(factor, bar_grid, pool_mask_fn=pool_mask_fn, per_session=per_session)
            finally:
                monkeypatch.setattr(_copy_mod, "deepcopy", orig_dc)
            attrs_restored.append(dict(bar_grid.attrs.get("calendar_hash", {})) == cal_before and bool(cal_before))
            return res

        monkeypatch.setattr(intraday_streaming, "daily_keys_from_bar_grid", _count_dk)
        monkeypatch.setattr(intraday_streaming, "normalize_stage1_reduced_frame", _count_norm)
        monkeypatch.setattr(intraday_streaming, "reduce_stage1_bar_grid", _check_attrs_and_dc)
        solo_out = f_solo.get_factor_values(force_recalculate=True)
        monkeypatch.setattr(intraday_streaming, "daily_keys_from_bar_grid", orig_dk)
        monkeypatch.setattr(intraday_streaming, "normalize_stage1_reduced_frame", orig_norm)
        monkeypatch.setattr(intraday_streaming, "reduce_stage1_bar_grid", orig_reduce)
        assert f_solo.s1_calls == 10 and f_solo.max_sessions_seen == 1
        assert dk_calls[0] == 3 and norm_calls[0] == 3
        assert deepcopy_calls[0] == 0 and attrs_restored == [True, True, True]

        # Batch materialization: structural per-session (10 calls, 1 session/call) with 3 shared chunks (hits=3, misses=3, evictions=0).
        batch_res = batch_materialize_bar_factors([f_b1, f_b2], batch_size=10)
        assert f_b1.s1_calls == 10 and f_b2.s1_calls == 10
        assert f_b1.max_sessions_seen == 1 and f_b2.max_sessions_seen == 1
        assert batch_res.stats["hits"] == 3 and batch_res.stats["misses"] == 3 and batch_res.stats["evictions"] == 0

        # Dynamic pool mode "factor" must skip pool_mask_fn inside reduce_stage1_bar_grid.
        sample_clock = f_solo._slot_clock().iloc[:96]
        _, sample_grid, _ = f_solo._bar_bridge_module()._read_slot_bars(f_solo, expected=sample_clock, as_of=sample_clock["signal_available_at"].max())
        pm_calls = [0]

        def _forbid_pm(*_a, **_kw):
            pm_calls[0] += 1
            raise AssertionError("pool_mask_fn must not be called when dynamic_pool_mode=='factor'")

        orig_reduce(f_solo, sample_grid, pool_mask_fn=_forbid_pm, per_session=True)
        assert pm_calls[0] == 0

    for actual in (batch_res.results[0], batch_res.results[1]):
        np.testing.assert_array_equal(actual.isna().to_numpy(), solo_out.isna().to_numpy())
        valid = actual.notna()
        assert valid.any().any()
        assert float((actual[valid] - solo_out[valid]).abs().max().max()) == 0.0


@pytest.fixture(scope="module")
def _native_5min_20d_db(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str]]:
    return _build_5min_16d_native_db(
        tmp_path_factory.mktemp("cn_eq_5min_20d") / "native_5min_20d.duckdb",
        n_days=20,
        insts=("000001.XSHE", "000002.XSHE"),
    )


@pytest.mark.parametrize("case", ["honest", "leaky_shift", "leaky_cross_day_mean", "leaky_last_chunk"])
def test_nere3578_c_perf_3_long_window_cold_gate_sampling_and_leak_block(
    _native_5min_20d_db: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    """NERE-3578 C-PERF-3 (I1/I4/I7): n_chunks=10 > iso_cap samples per_session=True <= iso_cap+2 while blocking all cross-day leaks."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.factor_core import intraday_streaming

    db, days = _native_5min_20d_db
    assert len(days) == 20
    insts = ["000001.XSHE", "000002.XSHE"]
    base_cls = _make_two_stage_5min_factor(chunk_sessions=2, window_days=3, with_calculate_factor=False)

    seen_daily_sessions: list[list[str]] = []
    if case == "honest":
        class _HonestProbe(base_cls):
            def calculate_daily_from_reduced(self, daily_panel: pd.DataFrame) -> pd.DataFrame:
                seen_daily_sessions.append(sorted(daily_panel["session_id"].astype(str).unique()))
                return super().calculate_daily_from_reduced(daily_panel)
        fac_cls = _HonestProbe
    elif case == "leaky_shift":
        class _ShiftLeak(base_cls):
            def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
                ordered = bar_chunk.sort_values(["instrument_id", "timestamp_utc"], kind="mergesort")
                future_close = ordered.groupby("instrument_id", sort=False)["close"].shift(-48).fillna(ordered["close"])
                work = ordered.assign(close=0.5 * (ordered["close"] + future_close))
                return super().reduce_intraday_session(work)
        fac_cls = _ShiftLeak
    elif case == "leaky_cross_day_mean":
        class _CrossDayMeanLeak(base_cls):
            def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
                obs = bar_chunk.loc[bar_chunk["observed"]]
                day_mean = obs.groupby("instrument_id", sort=False)["close"].transform("mean")
                work = bar_chunk.copy()
                work.loc[bar_chunk["observed"], "close"] = day_mean
                return super().reduce_intraday_session(work)
        fac_cls = _CrossDayMeanLeak
    else:
        last_two = set(days[18:])

        class _LastChunkLeak(base_cls):
            def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
                red = super().reduce_intraday_session(bar_chunk).sort_values(["instrument_id", "session_id"])
                if last_two.issubset(set(red["session_id"].astype(str))):
                    red["intra_stat"] = red["intra_stat"] + red.groupby("instrument_id")["intra_stat"].shift(-1).fillna(0.0)
                return red
        fac_cls = _LastChunkLeak

    per_session_true_calls = 0
    per_session_false_calls = 0
    orig_reduce = intraday_streaming.reduce_stage1_bar_grid

    def _spy_reduce(factor, bar_grid, *, pool_mask_fn=None, per_session=True):
        nonlocal per_session_true_calls, per_session_false_calls
        if per_session:
            per_session_true_calls += 1
        else:
            per_session_false_calls += 1
        return orig_reduce(factor, bar_grid, pool_mask_fn=pool_mask_fn, per_session=per_session)

    monkeypatch.setattr(intraday_streaming, "reduce_stage1_bar_grid", _spy_reduce)
    with _open_ro(db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        pools = {days[0]: insts, days[11]: [insts[0]], days[14]: insts}
        fac = fac_cls(
            None, f"cperf3_{case}", days[0], days[-1], stock_pool=insts, slot=slot,
            data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
            use_dynamic_pool=True, dynamic_pool_mode="factor", stock_pools_by_period=pools,
        )
        gate = verify_factor_causality(fac, n_truncations=2, n_pit_samples=1, seed=7, use_cache=False, on_failure="fallback")
        if case == "honest":
            assert gate.ok and gate.causal_passed is True and gate.resolved_reason == "dynamic_pit_intraday_two_stage"
            # CB-4: daily_parts always built via hoisted per_session=True; n_chunks=10 <= 12 checks multi-day parity on all 10 chunks.
            assert per_session_true_calls >= 10
            assert per_session_false_calls >= 10
            assert days in seen_daily_sessions
        else:
            assert gate.causal_passed is False
            assert gate.failure_reason == "lookahead_stage1_cross_day_leak"


@pytest.mark.parametrize("case", ["stage2_threshold_parity", "pit_replay_calendar_hash"])
def test_nere3578_r1_p0_2_and_p1_1_stage2_parity_and_pit_metadata(
    _native_5min_20d_db: tuple[Path, list[str]], case: str,
) -> None:
    """NERE-3578 R1 P0-2 & P1-1: sub-tolerance Stage-1 drift flipping Stage-2 threshold falls back; per-session PIT preserves calendar_hash attrs."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    db, days = _native_5min_20d_db
    insts = ["000001.XSHE", "000002.XSHE"]
    base = _make_two_stage_5min_factor(chunk_sessions=2, window_days=3, with_calculate_factor=False)
    pools = {days[0]: insts, days[11]: insts[:1], days[14]: insts}

    if case == "stage2_threshold_parity":
        class Threshold(base):
            def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
                red = super().reduce_intraday_session(bar_chunk)
                red["intra_stat"] = 1.0 + (5e-12 if bar_chunk["session_id"].nunique() > 1 else 0.0)
                return red

            def calculate_daily_from_reduced(self, panel: pd.DataFrame) -> pd.DataFrame:
                return panel[["timestamp_utc", "instrument_id"]].assign(
                    factor_value=panel["intra_stat"].gt(1.0).astype(float)
                )

        with _open_ro(db) as conn:
            factor = Threshold(
                None, "review_threshold", days[0], days[3], stock_pool=insts,
                slot=build_cn_equity_bars(conn, frequency="5min"), data_frequency="5min",
                output_frequency="1d", analysis_mode="cross_sectional", use_dynamic_pool=True,
                dynamic_pool_mode="factor", stock_pools_by_period=pools,
            )
            gate = verify_factor_causality(
                factor, n_truncations=2, n_pit_samples=1, seed=7, use_cache=False, on_failure="fallback",
            )
            assert gate.causal_passed is False
            values = factor.get_factor_values(force_recalculate=True).stack()
            assert len(values) > 0 and values.eq(0.0).all()
        return

    class Metadata(base):
        def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
            assert bar_chunk.attrs["calendar_hash"]
            return super().reduce_intraday_session(bar_chunk)

    with _open_ro(db) as conn:
        factor = Metadata(
            None, "review_metadata", days[0], days[2], stock_pool=insts,
            slot=build_cn_equity_bars(conn, frequency="5min"), data_frequency="5min",
            output_frequency="1d", analysis_mode="cross_sectional", use_dynamic_pool=True,
            dynamic_pool_mode="factor", stock_pools_by_period=pools,
            slot_execution_mode="pit_replay",
        )
        out = factor.get_factor_values(force_recalculate=True)
        assert len(out) == 3 and int(out.notna().sum().sum()) == 4


@pytest.mark.parametrize("case", ["cb1a_future_member", "cb1b_factor_oop_xsec", "cb1b_raw_row_count", "r1_p0_1_late_exit_raw", "r1_p0_1_late_exit_both"])
def test_nere3619_cb1_stage1_dynamic_pool_isolation(
    native_5min_16d_db: tuple[Path, list[str]], case: str,
) -> None:
    """NERE-3619 CB-1 (I1/I4): Stage-1 future-member, out-of-pool xsec, raw row-count, and late pool-exit leaks are rejected."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    db, d = native_5min_16d_db
    ab = ["000001.XSHE", "000002.XSHE"]
    pools = {d[0]: ab, d[6]: ab + ["600000.XSHG"]}
    base = _make_two_stage_5min_factor(chunk_sessions=3, window_days=3, with_calculate_factor=False)

    if case == "cb1a_future_member":
        class _Fac(base):
            def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
                z = super().reduce_intraday_session(bar_chunk)
                z["intra_stat"] = z.groupby("session_id")["intra_stat"].transform("mean")
                return z
        dyn_mode = "factor"
    elif case == "cb1b_factor_oop_xsec":
        class _Fac(base):
            def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
                ret = (bar_chunk["close"] / bar_chunk["open"] - 1.0).where(bar_chunk["observed"])
                feat = ret - ret.groupby(bar_chunk["timestamp_utc"]).transform("mean")
                return bar_chunk.assign(intra_stat=feat).groupby(["session_id", "instrument_id"], as_index=False)["intra_stat"].mean()
        dyn_mode = "factor"
    elif case == "cb1b_raw_row_count":
        class _Fac(base):
            def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
                z = super().reduce_intraday_session(bar_chunk)
                cnt = bar_chunk.groupby("session_id").size().rename("_cnt").reset_index()
                z = z.merge(cnt, on="session_id", how="left")
                z["intra_stat"] = z["intra_stat"] + z["_cnt"].astype(float)
                return z[["session_id", "instrument_id", "intra_stat"]]
        dyn_mode = "raw"
    else:
        pools = {d[0]: ab, d[6]: [ab[0]]}
        class _Fac(_make_two_stage_5min_factor(chunk_sessions=3, window_days=2, with_calculate_factor=False)):
            def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
                out = super().reduce_intraday_session(bar_chunk)
                counts = out["session_id"].map(bar_chunk.groupby("session_id").size())
                delta = (counts * 0.01).where(out["session_id"].eq(d[6]), 0.0)
                return out.assign(intra_stat=out["intra_stat"] + delta)
        dyn_mode = "raw" if case == "r1_p0_1_late_exit_raw" else "both"

    with _open_ro(db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        fac = _Fac(
            None, f"nere3619_{case}", d[0], d[9], slot=slot, stock_pool=ab,
            use_dynamic_pool=True, dynamic_pool_mode=dyn_mode, stock_pools_by_period=pools,
            data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
        )
        gate = verify_factor_causality(fac, seed=7, n_truncations=2, n_pit_samples=1, use_cache=False, on_failure="fallback")
    assert gate.causal_passed is False
    assert not gate.fast_path_allowed
    assert gate.failure_reason == "out_of_pool_section_contamination"


@pytest.mark.parametrize("case", ["cb2a_window_mismatch", "cb2b_bias_beyond_chunk0", "cb2c_vacuous_zero_finite", "r1_p1_2_terminal_finite_future_bar"])
def test_nere3619_cb2_cross_chunk_calculate_factor_parity(
    native_5min_16d_db: tuple[Path, list[str]], case: str,
) -> None:
    """NERE-3619 CB-2 (I5/Fail-Closed): cross-chunk warmup parity & future-bar probe require finite pairs."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.factor_core.intraday_streaming import normalize_stage1_reduced_frame

    db, d = native_5min_16d_db
    insts = ["000001.XSHE", "000002.XSHE"]
    win_end = d[9]
    if case == "cb2a_window_mismatch":
        class _Dual(_make_two_stage_5min_factor(chunk_sessions=2, window_days=4)):
            calculate_daily_from_reduced = _make_two_stage_5min_factor(window_days=3).calculate_daily_from_reduced
    elif case == "cb2b_bias_beyond_chunk0":
        class _Dual(_make_two_stage_5min_factor(chunk_sessions=3, window_days=5)):
            def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
                out = super().calculate_factor(data)
                return out.assign(factor_value=out["factor_value"] + 100.0)
    elif case == "r1_p1_2_terminal_finite_future_bar":
        insts, win_end = ["000001.XSHE"], d[5]
        class _Dual(_make_two_stage_5min_factor(chunk_sessions=2, window_days=6)):
            def calculate_daily_from_reduced(self, daily_panel: pd.DataFrame) -> pd.DataFrame:
                rolled = daily_panel.groupby("instrument_id")["intra_stat"].transform(lambda s: s.rolling(6).mean())
                return daily_panel[["timestamp_utc", "instrument_id"]].assign(factor_value=rolled)

            def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
                reduced = normalize_stage1_reduced_frame(self.reduce_intraday_session(data), data)
                return self.calculate_daily_from_reduced(reduced)
    else:
        class _Dual(_make_two_stage_5min_factor(chunk_sessions=3, window_days=25)):
            def calculate_daily_from_reduced(self, daily_panel: pd.DataFrame) -> pd.DataFrame:
                ordered = daily_panel.sort_values(["instrument_id", "timestamp_utc"], kind="mergesort")
                rolled = ordered.groupby("instrument_id", sort=False)["intra_stat"].transform(
                    lambda s: s.rolling(25, min_periods=25).mean()
                )
                return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=rolled.to_numpy())

            def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
                daily = normalize_stage1_reduced_frame(self.reduce_intraday_session(data), data)
                vals = self.calculate_daily_from_reduced(daily)
                return data[["timestamp_utc", "instrument_id"]].merge(vals, on=["timestamp_utc", "instrument_id"], how="left")

    with _open_ro(db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        fac = _Dual(
            None, f"nere3619_{case}", d[0], win_end, slot=slot, stock_pool=insts,
            data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
        )
        gate = verify_factor_causality(fac, seed=7, n_truncations=2 if case != "r1_p1_2_terminal_finite_future_bar" else 1, n_pit_samples=1, use_cache=False, on_failure="fallback")
    assert not gate.fast_path_allowed
    assert gate.resolved_mode == "pit_replay"
    if case in ("cb2a_window_mismatch", "cb2b_bias_beyond_chunk0"):
        assert gate.causal_passed is False
        assert gate.failure_reason == "lookahead_two_stage_calculate_factor_parity_mismatch"
    elif case == "r1_p1_2_terminal_finite_future_bar":
        assert "stage1_intraday_future_bar_probe_insufficient_finite" in gate.checks_performed
    else:
        assert "stage1_calculate_factor_parity_insufficient_finite" in gate.checks_performed


@pytest.mark.parametrize("case", ["forward_shift_days2", "stateful_reverse_leak"])
def test_nere3619_cb4_interior_forward_shift_and_structural_isolation(
    _native_5min_20d_db: tuple[Path, list[str]], case: str,
) -> None:
    """NERE-3619 CB-4 (I1): blocks interior ForwardShift and stateful leaks; structural per-session execution guarantees 0 prefix diff."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.factor_core import intraday_streaming

    db, days = _native_5min_20d_db
    insts = ["000001.XSHE", "000002.XSHE"]
    base = _make_two_stage_5min_factor(chunk_sessions=2, window_days=2, with_calculate_factor=False)

    if case == "forward_shift_days2":
        class _Probe(base):
            def reduce_intraday_session(self, chunk: pd.DataFrame) -> pd.DataFrame:
                red = super().reduce_intraday_session(chunk).sort_values(["instrument_id", "session_id"])
                lead = red.groupby("instrument_id")["intra_stat"].shift(-1).fillna(0.0)
                red["intra_stat"] = red["intra_stat"] + lead.where(red["session_id"].eq(days[2]), 0.0)
                return red
    else:
        class _Probe(base):
            def __init__(self, *args, **kwargs):
                self._prev_val: float = 0.0
                super().__init__(*args, **kwargs)

            def reduce_intraday_session(self, chunk: pd.DataFrame) -> pd.DataFrame:
                red = super().reduce_intraday_session(chunk)
                cur = float(red["intra_stat"].mean())
                red["intra_stat"] = red["intra_stat"] + 0.1 * self._prev_val
                self._prev_val = cur
                return red

    with _open_ro(db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        fac = _Probe(
            None, f"nere3619_cb4_{case}", days[0], days[-1], slot=slot, stock_pool=insts,
            data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
        )
        out = verify_factor_causality(fac, n_truncations=1, n_pit_samples=1, seed=7, use_cache=False, on_failure="fallback")
        assert out.causal_passed is False and out.resolved_mode == "pit_replay"
        assert out.failure_reason == "lookahead_stage1_cross_day_leak"

        if case == "forward_shift_days2":
            # Structural single-day execution guarantees 0.0 prefix diff even if invoked directly across chunks.
            full_s = fac._slot_clock()
            trunc_s = full_s.loc[full_s["session_id"].astype(str).le(days[2])]
            bb = fac._bar_bridge_module()
            full_res, _ = intraday_streaming.run_intraday_two_stage_bar_slot(
                fac, full_s, full_s.groupby(["instrument_id", "session_id"], as_index=False).last(),
                read_slot_bars=bb._read_slot_bars, remember_market_bars=bb._remember_market_bars,
                pool_mask_fn=bb._pool_mask, remember=False,
            )
            trunc_res, _ = intraday_streaming.run_intraday_two_stage_bar_slot(
                fac, trunc_s, trunc_s.groupby(["instrument_id", "session_id"], as_index=False).last(),
                read_slot_bars=bb._read_slot_bars, remember_market_bars=bb._remember_market_bars,
                pool_mask_fn=bb._pool_mask, remember=False,
            )
            merged = trunc_res.merge(full_res, on=["timestamp_utc", "instrument_id"], suffixes=("_t", "_f"))
            valid = merged["factor_value_t"].notna() & merged["factor_value_f"].notna()
            assert valid.any()
            assert float((merged.loc[valid, "factor_value_t"] - merged.loc[valid, "factor_value_f"]).abs().max()) == 0.0


def test_nere3619_cb5_two_stage_n_pit_samples_budget(_native_5min_20d_db: tuple[Path, list[str]]) -> None:
    """NERE-3619 CB-5: two-stage PIT/I7 sampling honors public n_pit_samples budget and reports matching effective_pit_comparisons."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    db, days = _native_5min_20d_db
    base = _make_two_stage_5min_factor(chunk_sessions=10, window_days=2, with_calculate_factor=False)

    class _FastBudgetFactor(base):
        def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
            obs = bar_chunk.loc[bar_chunk["observed"], ["session_id", "instrument_id", "open", "close"]]
            grp = obs.groupby(["session_id", "instrument_id"], sort=False)
            return ((grp["close"].last() / grp["open"].first()) - 1.0).rename("intra_stat").reset_index()

    with _open_ro(db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        counts = []
        for n in (1, 12):
            f = _FastBudgetFactor(
                None, f"nere3619_budget_{n}", days[0], days[-1], slot=slot,
                stock_pool=["000001.XSHE"], data_frequency="5min",
                output_frequency="1d", analysis_mode="cross_sectional",
            )
            out = verify_factor_causality(f, n_truncations=1, n_pit_samples=n, seed=7, use_cache=False)
            assert out.causal_passed is True and out.resolved_reason == "dynamic_pit_intraday_two_stage"
            assert len(out.pit_sample_cutoffs) == n
            assert [c["cutoff"] for c in out.effective_pit_comparisons] == list(out.pit_sample_cutoffs)
            assert all(c["completed"] and c["valid_finite_count"] > 0 for c in out.effective_pit_comparisons)
            counts.append(len(out.pit_sample_cutoffs))
        assert counts[1] > counts[0]


@pytest.mark.parametrize("case", ["split_in_chunk", "last_chunk_halted"])
def test_nere3619_r1_p1_3_two_stage_pit_boundary_priority_and_backfill(
    _native_5min_20d_db: tuple[Path, list[str]], case: str,
) -> None:
    """NERE-3619 R1 P1-3 (CB-5): same-chunk split boundary preempts random candidate; halted last chunk backfills cross-chunk."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    db, days = _native_5min_20d_db
    split = case == "split_in_chunk"
    cls = _make_two_stage_5min_factor(chunk_sessions=20 if split else 1, window_days=2, with_calculate_factor=False)
    with _open_ro(db) as conn:
        f = cls(
            None, f"nere3619_r1_{case}", days[0], days[-1] if split else days[7],
            stock_pool=["000001.XSHE" if split else "000002.XSHE"],
            slot=build_cn_equity_bars(conn, frequency="5min"), data_frequency="5min",
            output_frequency="1d", analysis_mode="cross_sectional",
        )
        g = verify_factor_causality(f, seed=7, n_truncations=1, n_pit_samples=1, use_cache=False, on_failure="fallback")
    assert len(g.pit_sample_cutoffs) == len(g.effective_pit_comparisons) == 1
    assert g.effective_pit_comparisons[0]["valid_finite_count"] > 0
    if split:
        assert g.pit_sample_cutoffs[0].startswith(days[8])
    else:
        assert g.pit_sample_cutoffs[0][:10] in days[:7]


def test_nere3619_r1_p1_4_stage1_hoist_matches_independent_daily_normalization() -> None:
    """NERE-3619 R1 P1-4 (CB-4): chunk-hoisted Stage-1 matches independent per-day normalization on out-of-pool & halted rows."""
    from types import SimpleNamespace
    from utils.factor_core.intraday_streaming import reduce_stage1_bar_grid

    grid = pd.DataFrame({
        "timestamp_utc": pd.to_datetime(["2026-01-05", "2026-01-05", "2026-01-06", "2026-01-06"], utc=True),
        "session_id": ["2026-01-05"] * 2 + ["2026-01-06"] * 2,
        "instrument_id": ["A", "B"] * 2,
        "observed": [True, True, False, True],
        "close": [1.0, 2.0, np.nan, 4.0],
    })
    factor = SimpleNamespace(
        dynamic_pool_mode="raw",
        reduce_intraday_session=lambda day: day.loc[day["observed"], ["session_id", "instrument_id", "close"]],
    )

    def pool_mask(_factor, frame: pd.DataFrame) -> np.ndarray:
        return ~(frame["session_id"].eq("2026-01-06") & frame["instrument_id"].eq("A")).to_numpy()

    actual = reduce_stage1_bar_grid(factor, grid, pool_mask_fn=pool_mask)
    expected = pd.concat(
        [reduce_stage1_bar_grid(factor, day, pool_mask_fn=pool_mask, per_session=False) for _, day in grid.groupby("session_id", sort=False)],
        ignore_index=True,
    )
    keys = ["session_id", "instrument_id", "timestamp_utc"]
    pd.testing.assert_frame_equal(
        actual.sort_values(keys).reset_index(drop=True),
        expected.sort_values(keys).reset_index(drop=True),
    )


def test_two_stage_pit_prioritizes_split_across_chunks(_native_5min_20d_db):
    """NERE-3647 (CB-5): later-chunk split day preempts earlier-chunk random sample under n_pit_samples=1."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    db, days = _native_5min_20d_db
    seed = next(
        i for i in range(64)
        if 1 <= np.random.default_rng(i).choice(len(days), size=1, replace=False)[0] < 8
    )
    cls = _make_two_stage_5min_factor(
        chunk_sessions=2, window_days=2, with_calculate_factor=False
    )
    with _open_ro(db) as conn:
        factor = cls(
            None, "split_across_chunks", days[0], days[-1], stock_pool=["000001.XSHE"],
            slot=build_cn_equity_bars(conn, frequency="5min"), data_frequency="5min",
            output_frequency="1d", analysis_mode="cross_sectional",
        )
        gate = verify_factor_causality(
            factor, seed=seed, n_truncations=1, n_pit_samples=1, use_cache=False,
        )
    assert len(gate.pit_sample_cutoffs) == len(gate.effective_pit_comparisons) == 1
    assert gate.pit_sample_cutoffs[0].startswith(days[8])
    assert gate.effective_pit_comparisons[0]["valid_finite_count"] > 0


@pytest.mark.parametrize(
    "case",
    ["uncomparable_split_keeps_random", "split_evicts_pool_change_budget2", "split_i7_failure_fail_closed"],
)
def test_nere3647_cb5_two_stage_pit_cross_chunk_priority_boundaries(
    _native_5min_20d_db: tuple[Path, list[str]], case: str,
) -> None:
    """NERE-3647 (CB-5 / I7): cross-chunk split eviction keeps valid random on NaN split, preserves priority order, and fails closed on I7 leak."""
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from utils.contracts.factor_contract import FactorContract

    db, days = _native_5min_20d_db
    seed = next(
        i for i in range(64)
        if 1 <= np.random.default_rng(i).choice(len(days), size=1, replace=False)[0] < 8
    )
    split_day = days[8]
    base = _make_two_stage_5min_factor(
        chunk_sessions=2,
        window_days=2,
        with_calculate_factor=False,
        contract=FactorContract(price_scale_invariant=True) if case == "split_i7_failure_fail_closed" else None,
    )
    if case == "uncomparable_split_keeps_random":
        class _Fac(base):
            def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
                out = super().reduce_intraday_session(bar_chunk)
                out.loc[out["session_id"].astype(str).eq(split_day), "intra_stat"] = np.nan
                return out
    elif case == "split_i7_failure_fail_closed":
        class _Fac(base):
            def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
                out = super().reduce_intraday_session(bar_chunk)
                if split_day in set(bar_chunk["session_id"].astype(str)):
                    nom = bar_chunk.loc[bar_chunk["observed"]].groupby(["session_id", "instrument_id"], sort=False)["close"].mean().reset_index()
                    out = out.merge(nom, on=["session_id", "instrument_id"], how="left")
                    mask = out["session_id"].astype(str).eq(split_day)
                    out.loc[mask, "intra_stat"] = out.loc[mask, "close"]
                    out = out.drop(columns=["close"])
                return out
    else:
        _Fac = base

    with _open_ro(db) as conn:
        slot = build_cn_equity_bars(conn, frequency="5min")
        if case == "split_evicts_pool_change_budget2":
            insts = ["000001.XSHE", "000002.XSHE"]
            pools = {days[0]: insts, days[3]: ["000001.XSHE"], days[5]: insts}
            fac = _Fac(
                None, f"nere3647_{case}", days[0], days[-1], stock_pool=insts, slot=slot,
                data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
                use_dynamic_pool=True, dynamic_pool_mode="factor", stock_pools_by_period=pools,
            )
            gate = verify_factor_causality(fac, seed=seed, n_truncations=1, n_pit_samples=2, use_cache=False)
            assert gate.causal_passed is True
            assert len(gate.pit_sample_cutoffs) == len(gate.effective_pit_comparisons) == 2
            assert list(gate.pit_sample_cutoffs) == sorted(gate.pit_sample_cutoffs)
            assert [c["cutoff"] for c in gate.effective_pit_comparisons] == list(gate.pit_sample_cutoffs)
            assert any(c.startswith(split_day) for c in gate.pit_sample_cutoffs)
            assert any(c[:10] in (days[3], days[5]) for c in gate.pit_sample_cutoffs)
            assert all(c["valid_finite_count"] > 0 for c in gate.effective_pit_comparisons)
        else:
            fac = _Fac(
                None, f"nere3647_{case}", days[0], days[-1], stock_pool=["000001.XSHE"], slot=slot,
                data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
            )
            gate = verify_factor_causality(
                fac, seed=seed, n_truncations=1, n_pit_samples=1, use_cache=False, on_failure="fallback",
            )
            if case == "uncomparable_split_keeps_random":
                assert gate.causal_passed is True
                assert len(gate.pit_sample_cutoffs) == len(gate.effective_pit_comparisons) == 1
                assert not gate.pit_sample_cutoffs[0].startswith(split_day)
                assert gate.pit_sample_cutoffs[0][:10] in days[1:8]
                assert gate.effective_pit_comparisons[0]["valid_finite_count"] > 0
            else:
                assert gate.causal_passed is False
                assert gate.fast_path_allowed is False
                assert gate.failure_reason == "lookahead_price_scale_invariant_contract_mismatch"


def test_nere3705_s1_4_range_aware_unique_join_keys_cache(tmp_path: Path) -> None:
    """NERE-3705 S1-4: range-aware assert_unique_join_keys cache hits on strict subsets and blocks expanded/added/mutated duplicates."""
    from slots.cn_equity_bars.native_schema import assert_unique_join_keys
    from utils.data_revision import advance_revision

    db_path = tmp_path / "join_key_cache.duckdb"
    d1, d2, d4, d5, d6, d10 = (
        date(2026, 1, 5), date(2026, 1, 6), date(2026, 1, 8),
        date(2026, 1, 9), date(2026, 1, 12), date(2026, 1, 16),
    )
    with duckdb.connect(str(db_path)) as rw:
        rw.execute("CREATE TABLE main.equity_adjustment_factors_1d (instrument_id VARCHAR, trade_date DATE, factor DOUBLE)")
        rows = [
            ("A", d1, 1.0), ("A", d2, 1.0), ("A", d4, 1.0), ("A", d5, 1.0),
            ("B", d1, 1.0), ("B", d2, 1.0), ("B", d4, 1.0), ("B", d5, 1.0),
            # Duplicate in unverified date window [d6..d10]
            ("A", d6, 1.0), ("A", d6, 1.0), ("B", d10, 1.0),
            # Duplicate in unverified instrument C inside [d1..d5]
            ("C", d2, 1.0), ("C", d2, 1.0),
        ]
        rw.executemany("INSERT INTO main.equity_adjustment_factors_1d VALUES (?, ?, ?)", rows)
        advance_revision(rw)

    class _CountingConn:
        def __init__(self, inner: duckdb.DuckDBPyConnection) -> None:
            self._inner = inner
            self.executed_sqls: list[str] = []

        def execute(self, sql: str, *args, **kwargs):
            self.executed_sqls.append(str(sql))
            return self._inner.execute(sql, *args, **kwargs)

    with duckdb.connect(str(db_path), read_only=True) as ro:
        proxy = _CountingConn(ro)
        # 1. Cold validate [d1..d5] for [A, B] -> SQL runs and populates cache.
        assert_unique_join_keys(proxy, "equity_adjustment_factors_1d", instruments=["A", "B"], start_date=d1, end_date=d5)
        after_first = len(proxy.executed_sqls)
        assert any("equity_adjustment_factors_1d" in s for s in proxy.executed_sqls)

        # 2. Strict subset [d2..d4] for [A] -> cache HIT: <=1 total SQL, allowlisted to duckdb_databases() only (zero table/schema/rev scans).
        assert_unique_join_keys(proxy, "equity_adjustment_factors_1d", instruments=["A"], start_date=d2, end_date=d4)
        hit_delta_sqls = proxy.executed_sqls[after_first:]
        assert len(hit_delta_sqls) <= 1
        for sql in hit_delta_sqls:
            low = sql.lower()
            assert "duckdb_databases()" in low
            assert "equity_adjustment_factors_1d" not in low
            assert "information_schema" not in low
            assert "cache_revision" not in low

        # 3. Expanding window to [d1..d10] must miss, execute table scan, and raise NATIVE_JOIN_KEY_DUPLICATE.
        before_expand = len(proxy.executed_sqls)
        with pytest.raises(NativeSchemaError, match=NATIVE_JOIN_KEY_DUPLICATE):
            assert_unique_join_keys(proxy, "equity_adjustment_factors_1d", instruments=["A", "B"], start_date=d1, end_date=d10)
        assert any("equity_adjustment_factors_1d" in s for s in proxy.executed_sqls[before_expand:])

        # 4. Adding unverified instrument C must miss, execute table scan, and raise NATIVE_JOIN_KEY_DUPLICATE.
        before_c = len(proxy.executed_sqls)
        with pytest.raises(NativeSchemaError, match=NATIVE_JOIN_KEY_DUPLICATE):
            assert_unique_join_keys(proxy, "equity_adjustment_factors_1d", instruments=["A", "B", "C"], start_date=d1, end_date=d5)
        assert any("equity_adjustment_factors_1d" in s for s in proxy.executed_sqls[before_c:])

        # 5. Unbounded instruments=None or dates=None must miss and raise NATIVE_JOIN_KEY_DUPLICATE.
        with pytest.raises(NativeSchemaError, match=NATIVE_JOIN_KEY_DUPLICATE):
            assert_unique_join_keys(proxy, "equity_adjustment_factors_1d", instruments=None, start_date=d1, end_date=d5)
        with pytest.raises(NativeSchemaError, match=NATIVE_JOIN_KEY_DUPLICATE):
            assert_unique_join_keys(proxy, "equity_adjustment_factors_1d", instruments=["A", "B"], start_date=None, end_date=None)

    # 6. Mutating DB file + advancing revision invalidates cache on reopened read-only connection.
    with duckdb.connect(str(db_path)) as rw:
        rw.execute("INSERT INTO main.equity_adjustment_factors_1d VALUES ('A', ?, 1.0)", [d2])
        advance_revision(rw)
    with duckdb.connect(str(db_path), read_only=True) as ro2:
        with pytest.raises(NativeSchemaError, match=NATIVE_JOIN_KEY_DUPLICATE):
            assert_unique_join_keys(ro2, "equity_adjustment_factors_1d", instruments=["A", "B"], start_date=d1, end_date=d5)

    # 7. Read-write connection must fail closed (never skip SQL after mutation).
    with duckdb.connect(":memory:") as mem:
        mem.execute("CREATE TABLE main.equity_adjustment_factors_1d (instrument_id VARCHAR, trade_date DATE, factor DOUBLE)")
        mem.executemany("INSERT INTO main.equity_adjustment_factors_1d VALUES (?, ?, ?)", [("A", d1, 1.0), ("A", d2, 1.0)])
        assert_unique_join_keys(mem, "equity_adjustment_factors_1d", instruments=["A"], start_date=d1, end_date=d2)
        mem.execute("INSERT INTO main.equity_adjustment_factors_1d VALUES ('A', ?, 1.0)", [d2])
        with pytest.raises(NativeSchemaError, match=NATIVE_JOIN_KEY_DUPLICATE):
            assert_unique_join_keys(mem, "equity_adjustment_factors_1d", instruments=["A"], start_date=d1, end_date=d2)


@pytest.mark.parametrize("case", ["attach_use_catalog_switch", "date_max_boundary"])
def test_nere3705_r2_join_key_cache_catalog_and_date_max(tmp_path: Path, case: str) -> None:
    """NERE-3705 R2 (P0-1 / P1-2): join-key cache tracks resolved catalog via ATTACH/USE and handles date.max without overflow."""
    from slots.cn_equity_bars.native_schema import assert_unique_join_keys

    if case == "attach_use_catalog_switch":
        original, other = (str(tmp_path / f"{name}.duckdb") for name in ("original", "other"))
        for path, rows in ((original, 1), (other, 2)):
            with duckdb.connect(path) as conn:
                conn.execute(
                    "CREATE TABLE keys AS SELECT 'A' AS instrument_id, "
                    "DATE '2026-01-02' AS trade_date FROM range(?)", [rows],
                )
        with duckdb.connect(original, read_only=True) as conn:
            assert_unique_join_keys(conn, "keys")
            conn.execute(f"ATTACH '{other}' AS second_input (READ_ONLY)")
            conn.execute("USE second_input")
            with pytest.raises(NativeSchemaError, match=NATIVE_JOIN_KEY_DUPLICATE):
                assert_unique_join_keys(conn, "keys")
        return

    path = str(tmp_path / "limits.duckdb")
    with duckdb.connect(path) as conn:
        conn.execute("CREATE TABLE keys AS SELECT 'A' AS instrument_id, DATE '2026-01-02' AS trade_date")
    with duckdb.connect(path, read_only=True) as conn:
        for day in (date(9999, 12, 29), date.max):
            assert_unique_join_keys(conn, "keys", start_date=day, end_date=day)


@pytest.mark.parametrize("shadow_kind", ["temp_table", "temp_view", "temp_table_upper"])
def test_nere3751_cb2_temp_shadow_invalidates_join_key_cache(tmp_path: Path, shadow_kind: str) -> None:
    """NERE-3751 G2A-4 (CB-2): TEMP TABLE / TEMP VIEW shadowing main.<table> bypasses range cache fail-closed."""
    from slots.cn_equity_bars.native_schema import assert_unique_join_keys, probe_boolean_field_status
    from utils.data_revision import advance_revision

    db_path = tmp_path / f"temp_shadow_{shadow_kind}.duckdb"
    d1, d2, d5 = date(2026, 1, 5), date(2026, 1, 6), date(2026, 1, 9)
    tbl = "equity_daily_limits_and_halt"
    with duckdb.connect(str(db_path)) as rw:
        rw.execute(f"CREATE TABLE main.{tbl} (instrument_id VARCHAR, trade_date DATE, paused BOOLEAN)")
        rw.executemany(
            f"INSERT INTO main.{tbl} VALUES (?, ?, ?)",
            [("A", d1, False), ("A", d2, False), ("A", d5, False), ("B", d1, False), ("B", d2, False), ("B", d5, False)],
        )
        advance_revision(rw)

    class _CountingConn:
        def __init__(self, inner: duckdb.DuckDBPyConnection) -> None:
            self._inner = inner
            self.executed_sqls: list[str] = []

        def execute(self, sql: str, *args, **kwargs):
            self.executed_sqls.append(str(sql))
            return self._inner.execute(sql, *args, **kwargs)

    with duckdb.connect(str(db_path), read_only=True) as ro:
        proxy = _CountingConn(ro)
        # 1. Warm range cache and verify strict subset hit stays <= 1 allowlisted SQL.
        assert_unique_join_keys(proxy, tbl, instruments=["A", "B"], start_date=d1, end_date=d5)
        after_warm = len(proxy.executed_sqls)
        assert_unique_join_keys(proxy, tbl, instruments=["A"], start_date=d2, end_date=d2)
        hit_sqls = proxy.executed_sqls[after_warm:]
        assert len(hit_sqls) <= 1
        assert all("duckdb_databases()" in s.lower() and tbl not in s.lower() for s in hit_sqls)

        # 2. Shadow main.<table> via TEMP TABLE / TEMP VIEW containing duplicate key inside cached subset.
        if shadow_kind == "temp_table":
            ro.execute(f"CREATE TEMP TABLE {tbl} AS SELECT 'A' AS instrument_id, DATE '2026-01-06' AS trade_date, TRUE AS paused FROM range(2)")
            drop_sql = f"DROP TABLE temp.main.{tbl}"
        elif shadow_kind == "temp_table_upper":
            ro.execute(f"CREATE TEMP TABLE {tbl.upper()} AS SELECT 'A' AS instrument_id, DATE '2026-01-06' AS trade_date, TRUE AS paused FROM range(2)")
            drop_sql = f"DROP TABLE temp.main.{tbl.upper()}"
        else:
            ro.execute(f"CREATE TEMP VIEW {tbl} AS SELECT 'A' AS instrument_id, DATE '2026-01-06' AS trade_date, TRUE AS paused FROM range(2)")
            drop_sql = f"DROP VIEW temp.main.{tbl}"

        with pytest.raises(NativeSchemaError, match=NATIVE_JOIN_KEY_DUPLICATE):
            assert_unique_join_keys(proxy, tbl, instruments=["A"], start_date=d2, end_date=d2)
        with pytest.raises(NativeSchemaError, match=NATIVE_JOIN_KEY_DUPLICATE):
            probe_boolean_field_status(proxy, tbl, "paused", d2, ["A"])

        # 3. Dropping temp shadow restores clean persistent table reads.
        ro.execute(drop_sql)
        assert_unique_join_keys(proxy, tbl, instruments=["A"], start_date=d2, end_date=d2)
        assert probe_boolean_field_status(proxy, tbl, "paused", d2, ["A"]) == {"A": "false"}


@pytest.mark.parametrize(
    "case",
    [
        "c1_duplicate_ro_no_cache_pollution",
        "c2_unique_ro_cache_hit",
        "c3_none_vs_empty_iterable",
        "c4_probe_boolean_field_status",
    ],
)
def test_nere3733_native_schema_one_shot_iterables(tmp_path: Path, case: str) -> None:
    """NERE-3733: assert_unique_join_keys and probe_boolean_field_status materialize one-shot iterables once."""
    from slots.cn_equity_bars.native_schema import _JOIN_KEY_CONN_STATES, assert_unique_join_keys

    day = date(2025, 1, 2)
    db_path = tmp_path / f"{case}.duckdb"

    class _CountingConn:
        def __init__(self, inner: duckdb.DuckDBPyConnection) -> None:
            self._inner = inner
            self.executed_sqls: list[str] = []

        def execute(self, sql: str, *args, **kwargs):
            self.executed_sqls.append(str(sql))
            return self._inner.execute(sql, *args, **kwargs)

    if case == "c1_duplicate_ro_no_cache_pollution":
        with duckdb.connect(str(db_path)) as rw:
            rw.execute(
                "CREATE TABLE bars AS SELECT 'A' AS instrument_id, "
                "DATE '2025-01-02' AS trade_date FROM range(2)"
            )
        with duckdb.connect(str(db_path), read_only=True) as ro:
            with pytest.raises(NativeSchemaError, match=NATIVE_JOIN_KEY_DUPLICATE):
                assert_unique_join_keys(ro, "bars", instruments=iter(["A"]))
            state = _JOIN_KEY_CONN_STATES.get(ro)
            assert state is None or not any(state.verified.values())
            with pytest.raises(NativeSchemaError, match=NATIVE_JOIN_KEY_DUPLICATE):
                assert_unique_join_keys(ro, "bars", instruments=["A"])
            with pytest.raises(NativeSchemaError, match=NATIVE_JOIN_KEY_DUPLICATE):
                assert_unique_join_keys(ro, "bars", instruments=iter(["A"]), start_date=day, end_date=day)
            with pytest.raises(NativeSchemaError, match=NATIVE_JOIN_KEY_DUPLICATE):
                assert_unique_join_keys(ro, "bars", instruments=["A"], start_date=day, end_date=day)
        return

    if case == "c2_unique_ro_cache_hit":
        with duckdb.connect(str(db_path)) as rw:
            rw.execute(
                "CREATE TABLE single AS SELECT 'A' AS instrument_id, "
                "DATE '2025-01-02' AS trade_date"
            )
        with duckdb.connect(str(db_path), read_only=True) as ro:
            proxy = _CountingConn(ro)
            assert_unique_join_keys(proxy, "single", instruments=iter(["A"]), start_date=day, end_date=day)
            after_first = len(proxy.executed_sqls)
            assert any("single" in s for s in proxy.executed_sqls)
            assert_unique_join_keys(proxy, "single", instruments=["A"], start_date=day, end_date=day)
            hit_sqls = proxy.executed_sqls[after_first:]
            assert len(hit_sqls) <= 1
            for sql in hit_sqls:
                low = sql.lower()
                assert "duckdb_databases()" in low
                assert "single" not in low
                assert "information_schema" not in low
        return

    if case == "c3_none_vs_empty_iterable":
        with duckdb.connect(str(db_path)) as rw:
            rw.execute(
                "CREATE TABLE dup_tbl AS SELECT 'A' AS instrument_id, "
                "DATE '2025-01-02' AS trade_date FROM range(2)"
            )
            rw.execute(
                "CREATE TABLE clean_tbl AS SELECT 'A' AS instrument_id, "
                "DATE '2025-01-02' AS trade_date"
            )
        with duckdb.connect(str(db_path), read_only=True) as ro:
            assert_unique_join_keys(ro, "dup_tbl", instruments=iter([]), start_date=day, end_date=day)
            assert_unique_join_keys(ro, "dup_tbl", instruments=[], start_date=day, end_date=day)
            assert _JOIN_KEY_CONN_STATES.get(ro) is None
            with pytest.raises(NativeSchemaError, match=NATIVE_JOIN_KEY_DUPLICATE):
                assert_unique_join_keys(ro, "dup_tbl", instruments=None, start_date=day, end_date=day)
            assert_unique_join_keys(ro, "clean_tbl", instruments=iter([]), start_date=day, end_date=day)
            assert_unique_join_keys(ro, "clean_tbl", instruments=[], start_date=day, end_date=day)
            state_before_none = _JOIN_KEY_CONN_STATES.get(ro)
            assert state_before_none is None or not any(state_before_none.verified.values())
            assert_unique_join_keys(ro, "clean_tbl", instruments=None, start_date=day, end_date=day)
            assert any(_JOIN_KEY_CONN_STATES[ro].verified.values())
        return

    # c4_probe_boolean_field_status
    with duckdb.connect(str(db_path)) as rw:
        rw.execute("CREATE TABLE st_unique (instrument_id VARCHAR, trade_date DATE, flag BOOLEAN)")
        rw.executemany(
            "INSERT INTO st_unique VALUES (?, ?, ?)",
            [("A", day, True), ("B", day, False), ("C", day, None)],
        )
        rw.execute(
            "CREATE TABLE st_dup AS SELECT 'A' AS instrument_id, "
            "DATE '2025-01-02' AS trade_date, TRUE AS flag FROM range(2)"
        )
    with duckdb.connect(str(db_path), read_only=True) as ro:
        expected_all = {"A": "true", "B": "false", "C": "null", "D": "missing_row"}
        instrument_ids = ["D", "B", "A", "C"]
        got_iter_all = probe_boolean_field_status(ro, "st_unique", "flag", day, iter(instrument_ids))
        got_list_all = probe_boolean_field_status(ro, "st_unique", "flag", day, instrument_ids)
        assert got_iter_all == expected_all == got_list_all
        assert list(got_iter_all) == list(got_list_all) == instrument_ids
        assert probe_boolean_field_status(ro, "st_unique", "flag", day, iter(["B", "A"])) == {"B": "false", "A": "true"}
        assert list(probe_boolean_field_status(ro, "st_unique", "flag", day, iter(["B", "A"]))) == ["B", "A"]
        proxy = _CountingConn(ro)
        assert probe_boolean_field_status(proxy, "st_unique", "flag", day, iter([])) == {}
        assert not any("unnest" in s.lower() or "group by" in s.lower() for s in proxy.executed_sqls)
        with pytest.raises(MissingNativeFieldError, match="out_of_coverage"):
            probe_boolean_field_status(ro, "st_unique", "flag", date(2025, 1, 10), iter([]))
        with pytest.raises(NativeSchemaError, match=NATIVE_JOIN_KEY_DUPLICATE):
            probe_boolean_field_status(ro, "st_dup", "flag", day, iter(["A"]))
        with pytest.raises(NativeSchemaError, match=NATIVE_JOIN_KEY_DUPLICATE):
            probe_boolean_field_status(ro, "st_dup", "flag", day, ["A"])


# ---------------------------------------------------------------------------
# NERE-3854 (NERE-3850·Sub1): Native index_bars_1d session_close reader
# ---------------------------------------------------------------------------
def _make_index_bars_db(
    base_mini_db: Path,
    dst: Path,
    *,
    key_col: str = "index_code",
    index_id: str = "000300.XSHG",
    extra_sqls: Sequence[tuple[str, list[object]]] = (),
) -> Path:
    db = _clone_db(base_mini_db, dst)
    with duckdb.connect(str(db)) as conn:
        if key_col != "index_code":
            conn.execute("DROP TABLE main.index_bars_1d")
            conn.execute(
                f"CREATE TABLE main.index_bars_1d ("
                f"{key_col} VARCHAR, trade_date DATE, open DOUBLE, high DOUBLE, low DOUBLE, "
                f"close DOUBLE, volume DOUBLE, source VARCHAR DEFAULT 'synthetic', data_version VARCHAR DEFAULT 'v1')"
            )
        rows = [
            (index_id, d, 3000.0 + 10.0 * i - 5.0, 3000.0 + 10.0 * i + 8.0, 3000.0 + 10.0 * i - 8.0,
             3000.0 + 10.0 * i, 1_000_000.0 + 1_000.0 * i)
            for i, d in enumerate(OPEN_DAYS)
        ]
        conn.executemany(
            f"INSERT INTO main.index_bars_1d ({key_col}, trade_date, open, high, low, close, volume) "
            f"VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        for query, params in extra_sqls:
            conn.execute(query, params)
    return db


def test_nere3854_c5_manifest_aux_isolation_and_grid_contract(base_mini_db: Path, base_calendar, tmp_path: Path) -> None:
    """NERE-3854 C5: index_bars_1d is session_close, aux_read=false, and independent of stock instrument_id."""
    from utils.slots.datasets import resolve_slot_dataset_manifest

    manifest = resolve_slot_dataset_manifest("cn_equity_bars", repo_root=ROOT)
    spec = manifest.get("index_bars_1d")
    assert spec.aux_read is False
    assert spec.clock is not None and spec.clock.kind == "session_close"
    assert spec.clock.columns == ("trade_date",)
    assert spec.clock.instrument == ("instrument_id", "index_code")

    db = _make_index_bars_db(base_mini_db, tmp_path / "idx_c5.duckdb")
    with _open_ro(db) as conn:
        slot = build_cn_equity_bars(conn, calendar=base_calendar)
        bare_grid = slot.calendar.bar_grid("1d")
        stock_grid = pd.concat(
            [bare_grid.assign(instrument_id="000001.XSHE"), bare_grid.assign(instrument_id="600000.XSHG")],
            ignore_index=True,
        )
        with pytest.raises(MissingNativeFieldError) as exc_info:
            slot.read_aux_features(stock_grid, features=["index_bars_1d.close"])
        assert exc_info.value.table == "index_bars_1d"
        assert exc_info.value.reason == "table_not_aux_readable"

        out_bare = slot.aux_features.read_index_bars(bare_grid, index_id="000300.XSHG", fields=("close", "open"))
        out_stock = slot.aux_features.read_index_bars(stock_grid, index_id="000300.XSHG", fields=("close", "open"))
        pd.testing.assert_frame_equal(out_bare, out_stock)
        assert list(out_bare.columns) == ["index_id", "timestamp_utc", "session_id", "available_at_utc", "close", "open"]
        assert len(out_bare) == len(OPEN_DAYS)
        assert (out_bare["index_id"] == "000300.XSHG").all()
        assert str(out_bare["timestamp_utc"].dtype) == "datetime64[ns, UTC]"
        assert str(out_bare["available_at_utc"].dtype) == "datetime64[ns, UTC]"

        empty_out = slot.aux_features.read_index_bars(bare_grid.iloc[:0], index_id="000300.XSHG", fields=("close",))
        assert empty_out.empty
        assert list(empty_out.columns) == ["index_id", "timestamp_utc", "session_id", "available_at_utc", "close"]
        assert str(empty_out["timestamp_utc"].dtype) == "datetime64[ns, UTC]"
        assert str(empty_out["available_at_utc"].dtype) == "datetime64[ns, UTC]"


@pytest.mark.parametrize("freq", ["1d", "5min"])
@pytest.mark.parametrize("mutation", ["shock_1e6", "null_future", "delete_future", "conflict_future"])
def test_nere3854_c1_i1_index_bars_prefix_invariance(
    base_mini_db: Path, base_calendar, tmp_path: Path, freq: str, mutation: str,
) -> None:
    """NERE-3854 C1 (I1): truncating grid to T1 and mutating trade_date > T1 preserves t <= T1 byte-for-byte."""
    t1 = date(2026, 1, 9)
    t1_close = pd.Timestamp("2026-01-09T07:00:00Z")
    mut_sql: dict[str, tuple[str, list[object]]] = {
        "shock_1e6": ("UPDATE main.index_bars_1d SET close = 1e6 WHERE trade_date > ?", [t1]),
        "null_future": ("UPDATE main.index_bars_1d SET close = NULL WHERE trade_date > ?", [t1]),
        "delete_future": ("DELETE FROM main.index_bars_1d WHERE trade_date > ?", [t1]),
        "conflict_future": (
            "INSERT INTO main.index_bars_1d (index_code, trade_date, open, high, low, close, volume) "
            "VALUES ('000300.XSHG', DATE '2026-01-12', 1.0, 2.0, 0.5, 999999.0, 1.0)",
            [],
        ),
    }
    clean_db = _make_index_bars_db(base_mini_db, tmp_path / f"idx_clean_{freq}_{mutation}.duckdb")
    mut_db = _make_index_bars_db(base_mini_db, tmp_path / f"idx_mut_{freq}_{mutation}.duckdb", extra_sqls=(mut_sql[mutation],))

    with _open_ro(clean_db) as c_clean, _open_ro(mut_db) as c_mut:
        s_clean = build_cn_equity_bars(c_clean, calendar=base_calendar)
        s_mut = build_cn_equity_bars(c_mut, calendar=base_calendar)
        start_s = "2026-01-06" if freq == "5min" else "2026-01-05"
        full_grid = s_clean.calendar.bar_grid(freq, start_s, "2026-01-16")
        trunc_grid = full_grid.loc[full_grid["timestamp_utc"] <= t1_close].reset_index(drop=True)

        full_out = s_clean.aux_features.read_index_bars(full_grid, index_id="000300.XSHG")
        expected_prefix = full_out.loc[full_out["timestamp_utc"] <= t1_close].reset_index(drop=True)
        trunc_out = s_clean.aux_features.read_index_bars(trunc_grid, index_id="000300.XSHG")
        mut_out = s_mut.aux_features.read_index_bars(trunc_grid, index_id="000300.XSHG")

        pd.testing.assert_frame_equal(trunc_out, expected_prefix)
        pd.testing.assert_frame_equal(mut_out, expected_prefix)


def test_nere3854_c2_i1_i2_intraday_session_close_boundary(base_mini_db: Path, base_calendar, tmp_path: Path) -> None:
    """NERE-3854 C2 (I1+I2): intraday 09:35..14:55 CST uses D-1 close; 15:00 CST uses D close."""
    d_day = date(2026, 1, 9)
    db = _make_index_bars_db(
        base_mini_db,
        tmp_path / "idx_c2.duckdb",
        extra_sqls=(("UPDATE main.index_bars_1d SET close = 1e6 WHERE trade_date = ?", [d_day]),),
    )
    # End-labeled 5min timestamps: 09:35..11:30 CST and 13:05..15:00 CST.
    morning = pd.date_range("2026-01-09 09:35", "2026-01-09 11:30", freq="5min", tz="Asia/Shanghai")
    afternoon = pd.date_range("2026-01-09 13:05", "2026-01-09 15:00", freq="5min", tz="Asia/Shanghai")
    all_ts = morning.append(afternoon).tz_convert("UTC")
    grid = pd.DataFrame({"timestamp_utc": all_ts, "session_id": "2026-01-09"})

    with _open_ro(db) as conn:
        slot = build_cn_equity_bars(conn, calendar=base_calendar)
        out = slot.aux_features.read_index_bars(grid, index_id="000300.XSHG")
        close_d_prev = pd.Timestamp("2026-01-08T07:00:00Z")
        close_d = pd.Timestamp("2026-01-09T07:00:00Z")
        intraday_rows = out.loc[out["timestamp_utc"] < close_d]
        eod_rows = out.loc[out["timestamp_utc"] == close_d]
        assert len(intraday_rows) == 47 and len(eod_rows) == 1
        assert (intraday_rows["available_at_utc"] == close_d_prev).all()
        assert (intraday_rows["close"] == 3020.0).all()  # 2026-01-08 is OPEN_DAYS[2] -> 3020.0
        assert eod_rows["available_at_utc"].iloc[0] == close_d
        assert eod_rows["close"].iloc[0] == 1e6

    # Same-day NULL or duplicate conflict on D must NOT affect intraday-only 09:35..14:55 CST grid.
    db_same_day_null = _make_index_bars_db(
        base_mini_db,
        tmp_path / "idx_c2_null_same_day.duckdb",
        extra_sqls=(("UPDATE main.index_bars_1d SET close = NULL WHERE trade_date = ?", [d_day]),),
    )
    intraday_only = grid.loc[grid["timestamp_utc"] < pd.Timestamp("2026-01-09T07:00:00Z")].reset_index(drop=True)
    with _open_ro(db_same_day_null) as conn:
        slot_n = build_cn_equity_bars(conn, calendar=base_calendar)
        out_n = slot_n.aux_features.read_index_bars(intraday_only, index_id="000300.XSHG")
        assert (out_n["available_at_utc"] == pd.Timestamp("2026-01-08T07:00:00Z")).all()
        assert (out_n["close"] == 3020.0).all()

    # R1 P1-2: unseen same-day or holiday NULL in a BIGINT column must not alter prefix integer dtype (int64 -> Int64).
    db_int = _make_index_bars_db(base_mini_db, tmp_path / "idx_c2_integer_prefix.duckdb")
    with duckdb.connect(str(db_int)) as conn:
        conn.execute("ALTER TABLE main.index_bars_1d ALTER COLUMN volume TYPE BIGINT")

    def _read_int_volume() -> pd.DataFrame:
        with _open_ro(db_int) as conn:
            slot_i = build_cn_equity_bars(conn, start="2026-01-08")
            g_i = slot_i.calendar.bar_grid("5min", "2026-01-08", "2026-01-08").iloc[:1]
            return slot_i.aux_features.read_index_bars(g_i, index_id="000300.XSHG", fields=("volume",))

    before_int = _read_int_volume()
    assert before_int["volume"].dtype == np.dtype("int64")
    with duckdb.connect(str(db_int)) as conn:
        conn.execute(
            "UPDATE main.index_bars_1d SET volume = NULL "
            "WHERE index_code = '000300.XSHG' AND trade_date = DATE '2026-01-08'"
        )
        conn.execute(
            "INSERT INTO main.index_bars_1d (index_code, trade_date, open, high, low, close, volume) "
            "VALUES ('000300.XSHG', DATE '2026-01-07', 3000.0, 3000.0, 3000.0, 3000.0, NULL)"
        )
    pd.testing.assert_frame_equal(before_int, _read_int_volume())


@pytest.mark.parametrize("narrow_start", ["2026-01-08", "2026-01-07"])
def test_nere3854_c3_i2_holiday_weekend_ghost_free_and_narrow_calendar(
    base_mini_db: Path, base_calendar, tmp_path: Path, narrow_start: str,
) -> None:
    """NERE-3854 C3 (I2): holiday/weekend rows in index_bars_1d yield zero ghost bars and cross-holiday pullback."""
    db = _make_index_bars_db(
        base_mini_db,
        tmp_path / f"idx_c3_{narrow_start}.duckdb",
        extra_sqls=(
            ("INSERT INTO main.index_bars_1d (index_code, trade_date, open, high, low, close, volume) "
             "VALUES ('000300.XSHG', DATE '2026-01-07', 9e5, 9e5, 9e5, 9e5, 1.0), "
             "('000300.XSHG', DATE '2026-01-10', 8e5, 8e5, 8e5, 8e5, 1.0), "
             "('000300.XSHG', DATE '2026-01-11', 7e5, 7e5, 7e5, 7e5, 1.0)", []),
        ),
    )
    open_set = {d.isoformat() for d in OPEN_DAYS}
    closed_set = {d.isoformat() for d in CLOSED_DAYS}
    with _open_ro(db) as conn:
        slot = build_cn_equity_bars(conn, calendar=base_calendar)
        g1d = slot.calendar.bar_grid("1d")
        out_1d = slot.aux_features.read_index_bars(g1d, index_id="000300.XSHG")
        assert set(out_1d["session_id"]) == open_set
        assert set(out_1d["session_id"]).isdisjoint(closed_set)
        assert out_1d["close"].max() < 4000.0

        # 5min across lunch break, Wed holiday (2026-01-07), and weekend (2026-01-10..11).
        g5m = slot.calendar.bar_grid("5min", "2026-01-08", "2026-01-12")
        out_5m = slot.aux_features.read_index_bars(g5m, index_id="000300.XSHG")
        assert len(out_5m) == 3 * 48
        assert set(out_5m["session_id"]) == {"2026-01-08", "2026-01-09", "2026-01-12"}
        # Thu 2026-01-08 intraday pulls back across Wed holiday to Tue 2026-01-06 close (OPEN_DAYS[1] -> 3010.0).
        thu = out_5m.loc[out_5m["session_id"] == "2026-01-08"]
        assert (thu["available_at_utc"] == pd.Timestamp("2026-01-06T07:00:00Z")).all()
        assert (thu["close"] == 3010.0).all()
        # Mon 2026-01-12 intraday pulls back across weekend to Fri 2026-01-09 close (OPEN_DAYS[3] -> 3030.0).
        mon = out_5m.loc[out_5m["session_id"] == "2026-01-12"]
        assert (mon["available_at_utc"] == pd.Timestamp("2026-01-09T07:00:00Z")).all()
        assert (mon["close"] == 3030.0).all()

        # R1 P1-1: narrow calendar starting on either trading day 2026-01-08 or holiday 2026-01-07 resolves prior session 2026-01-06.
        narrow = build_cn_equity_bars(conn, start=narrow_start)
        out_narrow = narrow.aux_features.read_index_bars(
            g5m.loc[g5m["session_id"] == "2026-01-08"].iloc[:2], index_id="000300.XSHG",
        )
        assert (out_narrow["available_at_utc"] == pd.Timestamp("2026-01-06T07:00:00Z")).all()
        assert (out_narrow["close"] == 3010.0).all()


@pytest.mark.parametrize(
    ("case_id", "expected_exc"),
    [
        ("missing_day_1d", MissingNativeFieldError),
        ("missing_prior_day_5min", MissingNativeFieldError),
        ("null_close", MissingNativeFieldError),
        ("inf_close", MissingNativeFieldError),
        ("unknown_index_id", MissingNativeFieldError),
        ("missing_table", MissingNativeFieldError),
        ("missing_column", MissingNativeFieldError),
        ("missing_prior_session_first_day", MissingNativeFieldError),
        ("non_trading_grid_session", MissingNativeFieldError),
        ("duplicate_conflict", ValueError),
        ("invalid_index_id_empty", ValueError),
        ("invalid_index_id_ws", ValueError),
        ("invalid_fields_empty", ValueError),
        ("invalid_fields_str", ValueError),
        ("invalid_fields_reserved", ValueError),
        ("naive_timestamp_utc", ValueError),
    ],
)
def test_nere3854_c4_fail_closed_errors(
    base_mini_db: Path, base_calendar, tmp_path: Path, case_id: str, expected_exc: type[Exception],
) -> None:
    """NERE-3854 C4: missing day/null/inf/unknown key/conflict/invalid args fail closed with zero forward-fill."""
    extra_sqls: list[tuple[str, list[object]]] = []
    if case_id == "missing_day_1d":
        extra_sqls.append(("DELETE FROM main.index_bars_1d WHERE trade_date = DATE '2026-01-08'", []))
    elif case_id == "missing_prior_day_5min":
        extra_sqls.append(("DELETE FROM main.index_bars_1d WHERE trade_date = DATE '2026-01-06'", []))
    elif case_id == "null_close":
        extra_sqls.append(("UPDATE main.index_bars_1d SET close = NULL WHERE trade_date = DATE '2026-01-08'", []))
    elif case_id == "inf_close":
        extra_sqls.append(("UPDATE main.index_bars_1d SET close = 'inf'::DOUBLE WHERE trade_date = DATE '2026-01-08'", []))
    elif case_id == "missing_table":
        extra_sqls.append(("DROP TABLE main.index_bars_1d", []))
    elif case_id == "duplicate_conflict":
        extra_sqls.append((
            "INSERT INTO main.index_bars_1d (index_code, trade_date, open, high, low, close, volume) "
            "VALUES ('000300.XSHG', DATE '2026-01-08', 3000.0, 3010.0, 2990.0, 3999.0, 100.0)",
            [],
        ))

    db = _make_index_bars_db(base_mini_db, tmp_path / f"idx_c4_{case_id}.duckdb", extra_sqls=extra_sqls)
    with _open_ro(db) as conn:
        slot = build_cn_equity_bars(conn, calendar=base_calendar)
        grid = slot.calendar.bar_grid("1d", "2026-01-05", "2026-01-09")
        index_id: object = "000300.XSHG"
        fields: object = ("close",)
        if case_id == "missing_prior_day_5min":
            grid = slot.calendar.bar_grid("5min", "2026-01-08", "2026-01-08").iloc[:2]
        elif case_id == "unknown_index_id":
            index_id = "999999.XSHG"
        elif case_id == "missing_column":
            fields = ("nonexistent_col",)
        elif case_id == "missing_prior_session_first_day":
            grid = slot.calendar.bar_grid("5min", "2026-01-05", "2026-01-05").iloc[:2]
        elif case_id == "non_trading_grid_session":
            grid = pd.DataFrame({"timestamp_utc": [pd.Timestamp("2026-01-07T07:00:00Z")], "session_id": ["2026-01-07"]})
        elif case_id == "invalid_index_id_empty":
            index_id = ""
        elif case_id == "invalid_index_id_ws":
            index_id = " 000300.XSHG"
        elif case_id == "invalid_fields_empty":
            fields = ()
        elif case_id == "invalid_fields_str":
            fields = "close"
        elif case_id == "invalid_fields_reserved":
            fields = ("index_id",)
        elif case_id == "naive_timestamp_utc":
            grid = grid.assign(timestamp_utc=grid["timestamp_utc"].dt.tz_localize(None))

        with pytest.raises(expected_exc):
            slot.aux_features.read_index_bars(grid, index_id=index_id, fields=fields)  # type: ignore[arg-type]


@pytest.mark.parametrize("key_col", ["instrument_id", "index_code"])
def test_nere3854_c6_dual_physical_key_columns(base_mini_db: Path, base_calendar, tmp_path: Path, key_col: str) -> None:
    """NERE-3854 C6: read_index_bars supports both instrument_id and index_code physical key schemas."""
    db = _make_index_bars_db(base_mini_db, tmp_path / f"idx_c6_{key_col}.duckdb", key_col=key_col)
    with _open_ro(db) as conn:
        slot = build_cn_equity_bars(conn, calendar=base_calendar)
        g1d = slot.calendar.bar_grid("1d")
        out = slot.aux_features.read_index_bars(g1d, index_id="000300.XSHG", fields=("open", "close", "close"))
        assert list(out.columns) == ["index_id", "timestamp_utc", "session_id", "available_at_utc", "open", "close"]
        assert (out["index_id"] == "000300.XSHG").all()
        assert out["close"].tolist() == [3000.0 + 10.0 * i for i in range(len(OPEN_DAYS))]


@pytest.mark.parametrize("scale_k", [0.01, 3.7, 100.0])
def test_nere3854_c7_i7_index_scale_invariance(base_mini_db: Path, base_calendar, tmp_path: Path, scale_k: float) -> None:
    """NERE-3854 C7 (I7): scaling index close by k > 0 preserves dimensionless returns and NaN mask."""
    db_base = _make_index_bars_db(base_mini_db, tmp_path / f"idx_c7_base_{scale_k}.duckdb")
    db_scaled = _make_index_bars_db(
        base_mini_db,
        tmp_path / f"idx_c7_scaled_{scale_k}.duckdb",
        extra_sqls=((
            "UPDATE main.index_bars_1d SET open=open*?, high=high*?, low=low*?, close=close*?, volume=volume/?",
            [scale_k, scale_k, scale_k, scale_k, scale_k],
        ),),
    )
    with _open_ro(db_base) as c_base, _open_ro(db_scaled) as c_scaled:
        s_base = build_cn_equity_bars(c_base, calendar=base_calendar)
        s_scaled = build_cn_equity_bars(c_scaled, calendar=base_calendar)
        g1d = s_base.calendar.bar_grid("1d")
        r_base = s_base.aux_features.read_index_bars(g1d, index_id="000300.XSHG")["close"].pct_change()
        r_scaled = s_scaled.aux_features.read_index_bars(g1d, index_id="000300.XSHG")["close"].pct_change()
        assert r_base.isna().tolist() == r_scaled.isna().tolist()
        np.testing.assert_allclose(r_base.dropna().to_numpy(), r_scaled.dropna().to_numpy(), rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# NERE-3856 (NERE-3850·Sub2): PIT indicator stat_date mapping & statement disambiguation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("deduplicate", [True, False])
def test_nere3856_c1_indicator_stat_date_mapping_and_report_date_precedence(base_calendar, deduplicate: bool) -> None:
    """NERE-3856 C1: fundamental_indicator_events maps stat_date -> report_date when absent; prefers report_date when present."""
    from slots.cn_equity_bars.aux_features import CnEquityAuxFeatures
    from utils.slots.datasets import resolve_slot_dataset_manifest

    manifest = resolve_slot_dataset_manifest("cn_equity_bars", repo_root=ROOT)
    spec = manifest.get("fundamental_indicator_events")
    assert spec.aux_read is True
    assert spec.clock is not None and spec.clock.kind == "published" and spec.clock.columns == ("pub_date",)
    assert spec.natural_key == ("instrument_id", "stat_date", "pub_date")

    cutoff = pd.Timestamp("2026-01-12T07:00:00Z")
    with duckdb.connect(config={"threads": 1}) as conn:
        conn.execute(
            "CREATE TABLE main.fundamental_indicator_events ("
            "instrument_id VARCHAR, stat_date DATE, pub_date DATE, roe DOUBLE)"
        )
        conn.executemany(
            "INSERT INTO main.fundamental_indicator_events VALUES (?, ?, ?, ?)",
            [
                ("000001.XSHE", date(2025, 9, 30), date(2025, 10, 28), 0.12),
                ("000001.XSHE", date(2025, 12, 31), date(2026, 1, 8), 0.15),
                # Same pub_date disclosing two distinct stat_date periods: _rev_report_date breaks tie in aux_features.
                ("000002.XSHE", date(2025, 9, 30), date(2026, 1, 8), 0.08),
                ("000002.XSHE", date(2025, 12, 31), date(2026, 1, 8), 0.11),
            ],
        )
        reader = CnEquityAuxFeatures(conn, base_calendar)
        out = reader.read_pit_financial_events(
            "fundamental_indicator_events",
            ["000001.XSHE"],
            ["roe"],
            as_of_utc=cutoff,
            deduplicate=deduplicate,
        )
        assert list(out.columns[:4]) == ["instrument_id", "report_date", "available_at_utc", "roe"]
        assert out["report_date"].tolist() == [pd.Timestamp("2025-09-30"), pd.Timestamp("2025-12-31")]
        assert out["available_at_utc"].tolist() == [
            pd.Timestamp("2025-10-28T16:00:00Z"),
            pd.Timestamp("2026-01-08T16:00:00Z"),
        ]
        assert out["roe"].tolist() == pytest.approx([0.12, 0.15])

        grid = base_calendar.bar_grid("1d", "2026-01-08", "2026-01-09").assign(instrument_id="000002.XSHE")
        aux = reader.read_aux_features(grid, features=["fundamental_indicator_events.roe"])
        assert len(aux) == 1 and aux["session_id"].iloc[0] == "2026-01-09"
        assert aux["fundamental_indicator_events.roe"].iloc[0] == pytest.approx(0.11)

    # When both report_date and stat_date exist, report_date takes precedence; missing both fails closed.
    with duckdb.connect(config={"threads": 1}) as conn:
        conn.execute(
            "CREATE TABLE main.fundamental_indicator_events ("
            "instrument_id VARCHAR, report_date DATE, stat_date DATE, pub_date DATE, roe DOUBLE)"
        )
        conn.execute(
            "INSERT INTO main.fundamental_indicator_events VALUES ('000001.XSHE', DATE '2025-09-30', DATE '2024-09-30', DATE '2025-10-28', 0.19)"
        )
        out_both = CnEquityAuxFeatures(conn, base_calendar).read_pit_financial_events(
            "fundamental_indicator_events", ["000001.XSHE"], ["roe"], as_of_utc=cutoff, deduplicate=deduplicate,
        )
        assert out_both["report_date"].tolist() == [pd.Timestamp("2025-09-30")]

    with duckdb.connect(config={"threads": 1}) as conn:
        conn.execute(
            "CREATE TABLE main.fundamental_indicator_events (instrument_id VARCHAR, pub_date DATE, roe DOUBLE)"
        )
        with pytest.raises(MissingNativeFieldError) as exc_info:
            CnEquityAuxFeatures(conn, base_calendar).read_pit_financial_events(
                "fundamental_indicator_events", ["000001.XSHE"], ["roe"], as_of_utc=cutoff, deduplicate=deduplicate,
            )
        assert exc_info.value.table == "fundamental_indicator_events"
        assert exc_info.value.field == "report_date"


@pytest.mark.parametrize(
    ("table", "field"),
    [
        ("fundamental_income_events", "net_profit"),
        ("fundamental_balance_events", "total_assets"),
        ("fundamental_cashflow_events", "operating_cashflow"),
    ],
)
@pytest.mark.parametrize("deduplicate", [True, False])
def test_nere3856_c2_statement_tables_never_fallback_to_stat_date(
    base_calendar, table: str, field: str, deduplicate: bool,
) -> None:
    """NERE-3856 C2: income/balance/cashflow tables missing report_date fail closed even if stat_date exists."""
    from slots.cn_equity_bars.aux_features import CnEquityAuxFeatures

    with duckdb.connect(config={"threads": 1}) as conn:
        conn.execute(
            f"CREATE TABLE main.{table} (instrument_id VARCHAR, stat_date DATE, pub_date DATE, {field} DOUBLE)"
        )
        conn.execute(f"INSERT INTO main.{table} VALUES ('000001.XSHE', DATE '2025-09-30', DATE '2025-10-28', 100.0)")
        reader = CnEquityAuxFeatures(conn, base_calendar)
        with pytest.raises(MissingNativeFieldError) as exc_info:
            reader.read_pit_financial_events(
                table,
                ["000001.XSHE"],
                [field],
                as_of_utc=pd.Timestamp("2026-01-12T07:00:00Z"),
                deduplicate=deduplicate,
            )
        assert exc_info.value.table == table
        assert exc_info.value.field == "report_date"


@pytest.mark.parametrize(
    ("table", "field"),
    [
        ("fundamental_income_events", "net_profit"),
        ("fundamental_balance_events", "total_assets"),
        ("fundamental_cashflow_events", "operating_cashflow"),
    ],
)
def test_nere3856_c3_statement_scope_and_report_type_disambiguation(base_calendar, table: str, field: str) -> None:
    """NERE-3856 C3: statement tables default to ('consolidated', 0), honor explicit variants, and fail closed on None conflicts."""
    from slots.cn_equity_bars.aux_features import CnEquityAuxFeatures

    cutoff = pd.Timestamp("2026-01-12T07:00:00Z")
    with duckdb.connect(config={"threads": 1}) as conn:
        conn.execute(
            f"CREATE TABLE main.{table} ("
            f"instrument_id VARCHAR, report_date DATE, stat_date DATE, pub_date DATE, "
            f"statement_scope VARCHAR, report_type INTEGER, {field} DOUBLE, "
            f"source VARCHAR DEFAULT 'synthetic', data_version VARCHAR DEFAULT 'v1')"
        )
        conn.executemany(
            f"INSERT INTO main.{table} "
            f"(instrument_id, report_date, stat_date, pub_date, statement_scope, report_type, {field}) "
            f"VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("000001.XSHE", date(2025, 9, 30), date(2025, 9, 30), date(2025, 10, 28), "consolidated", 0, 100.0),
                ("000001.XSHE", date(2025, 9, 30), date(2024, 9, 30), date(2025, 10, 28), "consolidated", 1, 80.0),
                ("000001.XSHE", date(2025, 9, 30), date(2025, 9, 30), date(2025, 10, 28), "parent", 0, 60.0),
                ("000001.XSHE", date(2025, 9, 30), date(2024, 9, 30), date(2025, 10, 28), "parent", 1, 50.0),
            ],
        )
        reader = CnEquityAuxFeatures(conn, base_calendar)

        for dedup in (True, False):
            default_out = reader.read_pit_financial_events(table, ["000001.XSHE"], [field], as_of_utc=cutoff, deduplicate=dedup)
            assert default_out[field].tolist() == pytest.approx([100.0])

            parent_out = reader.read_pit_financial_events(
                table, ["000001.XSHE"], [field], as_of_utc=cutoff, deduplicate=dedup, statement_scope="parent",
            )
            assert parent_out[field].tolist() == pytest.approx([60.0])

            type1_out = reader.read_pit_financial_events(
                table, ["000001.XSHE"], [field], as_of_utc=cutoff, deduplicate=dedup, report_type=1,
            )
            assert type1_out[field].tolist() == pytest.approx([80.0])

            parent_type1 = reader.read_pit_financial_events(
                table, ["000001.XSHE"], [field], as_of_utc=cutoff, deduplicate=dedup,
                statement_scope="parent", report_type=1,
            )
            assert parent_type1[field].tolist() == pytest.approx([50.0])

            with pytest.raises(ValueError, match="Ambiguous PIT revision"):
                reader.read_pit_financial_events(
                    table, ["000001.XSHE"], [field], as_of_utc=cutoff, deduplicate=dedup, statement_scope=None,
                )
            with pytest.raises(ValueError, match="Ambiguous PIT revision"):
                reader.read_pit_financial_events(
                    table, ["000001.XSHE"], [field], as_of_utc=cutoff, deduplicate=dedup, report_type=None,
                )

        grid = base_calendar.bar_grid("1d", "2026-01-08", "2026-01-09").assign(instrument_id="000001.XSHE")
        aux_out = reader.read_aux_features(grid, features=[f"{table}.{field}"])
        assert aux_out[f"{table}.{field}"].tolist() == pytest.approx([100.0, 100.0])


@pytest.mark.parametrize("deduplicate", [True, False])
def test_nere3856_c4_same_instant_conflict_dedup_and_valid_revisions(base_calendar, deduplicate: bool) -> None:
    """NERE-3856 C4: same-key conflicting values fail closed in both modes; exact duplicates dedup; multi-pub_date revisions survive when deduplicate=False."""
    from slots.cn_equity_bars.aux_features import CnEquityAuxFeatures

    cutoff = pd.Timestamp("2026-01-12T07:00:00Z")
    with duckdb.connect(config={"threads": 1}) as conn:
        conn.execute(
            "CREATE TABLE main.fundamental_income_events ("
            "instrument_id VARCHAR, report_date DATE, pub_date DATE, "
            "statement_scope VARCHAR, report_type INTEGER, net_profit DOUBLE)"
        )
        conn.executemany(
            "INSERT INTO main.fundamental_income_events VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("000001.XSHE", date(2025, 9, 30), date(2025, 10, 28), "consolidated", 0, 100.0),
                ("000001.XSHE", date(2025, 9, 30), date(2025, 10, 28), "consolidated", 0, 100.0),  # exact duplicate
                ("000001.XSHE", date(2025, 9, 30), date(2026, 1, 8), "consolidated", 0, 120.0),    # legitimate revision
            ],
        )
        reader = CnEquityAuxFeatures(conn, base_calendar)
        ok_out = reader.read_pit_financial_events(
            "fundamental_income_events", ["000001.XSHE"], ["net_profit"], as_of_utc=cutoff, deduplicate=deduplicate,
        )
        if deduplicate:
            assert ok_out["net_profit"].tolist() == pytest.approx([120.0])
        else:
            assert ok_out["net_profit"].tolist() == pytest.approx([100.0, 120.0])
            assert ok_out["available_at_utc"].tolist() == [
                pd.Timestamp("2025-10-28T16:00:00Z"),
                pd.Timestamp("2026-01-08T16:00:00Z"),
            ]

        # Same-instant conflicting value under ('consolidated', 0) must fail closed in both modes.
        conn.execute(
            "INSERT INTO main.fundamental_income_events VALUES ('000001.XSHE', DATE '2025-09-30', DATE '2025-10-28', 'consolidated', 0, 120.0)"
        )
        with pytest.raises(ValueError, match="Ambiguous PIT revision"):
            reader.read_pit_financial_events(
                "fundamental_income_events", ["000001.XSHE"], ["net_profit"], as_of_utc=cutoff, deduplicate=deduplicate,
            )


@pytest.mark.parametrize("deduplicate", [True, False])
def test_nere3856_c5_i1_i2_i4_friday_cutoff_future_conflict_and_instrument_isolation(
    base_calendar, deduplicate: bool,
) -> None:
    """NERE-3856 C5 (I1+I2+I4): Friday pub_date invisible at Friday 15:00 CST, visible next-day 00:00 CST; future conflicts never break prefix."""
    from slots.cn_equity_bars.aux_features import CnEquityAuxFeatures

    fri_close = pd.Timestamp("2026-01-09T07:00:00Z")     # Fri 15:00 CST
    sat_open = pd.Timestamp("2026-01-09T16:00:00Z")      # Sat 00:00 CST (visible before Mon open)
    mon_open = pd.Timestamp("2026-01-12T01:30:00Z")      # Mon 09:30 CST

    with duckdb.connect(config={"threads": 1}) as conn:
        conn.execute(
            "CREATE TABLE main.fundamental_income_events ("
            "instrument_id VARCHAR, report_date DATE, pub_date DATE, "
            "statement_scope VARCHAR, report_type INTEGER, net_profit BIGINT)"
        )
        conn.executemany(
            "INSERT INTO main.fundamental_income_events VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("000001.XSHE", date(2025, 9, 30), date(2025, 10, 28), "consolidated", 0, 100),
                ("000001.XSHE", date(2025, 12, 31), date(2026, 1, 9), "consolidated", 0, 140),  # Friday pub_date
            ],
        )
        reader = CnEquityAuxFeatures(conn, base_calendar)
        prefix_clean = reader.read_pit_financial_events(
            "fundamental_income_events", ["000001.XSHE"], ["net_profit"], as_of_utc=fri_close, deduplicate=deduplicate,
        )
        assert prefix_clean["net_profit"].tolist() == [100]
        assert prefix_clean["net_profit"].dtype == np.dtype("int64")

        for after_ts in (sat_open, mon_open):
            vis = reader.read_pit_financial_events(
                "fundamental_income_events", ["000001.XSHE"], ["net_profit"], as_of_utc=after_ts, deduplicate=deduplicate,
            )
            assert vis["net_profit"].tolist() == [100, 140]
            assert vis["available_at_utc"].iloc[-1] == sat_open

        # Inject > cutoff_utc conflicts, million-dollar revisions, unseen future NULL, future report_date conflict,
        # and an unqueried instrument conflict (I4 isolation): <= fri_close prefix must remain byte-for-byte identical.
        conn.executemany(
            "INSERT INTO main.fundamental_income_events VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("000001.XSHE", date(2025, 12, 31), date(2026, 1, 9), "consolidated", 0, 999999),   # future same-instant conflict
                ("000001.XSHE", date(2025, 9, 30), date(2026, 1, 12), "consolidated", 0, 1000000),  # future million revision
                ("000001.XSHE", date(2025, 12, 31), date(2026, 1, 12), "consolidated", 0, None),    # unseen future NULL
                ("000001.XSHE", date(2026, 3, 31), date(2026, 1, 8), "consolidated", 0, 500),       # report_date > local_day
                ("000001.XSHE", date(2026, 3, 31), date(2026, 1, 8), "consolidated", 0, 600),       # report_date > local_day conflict
                ("000002.XSHE", date(2025, 9, 30), date(2025, 10, 28), "consolidated", 0, 10),      # unqueried instrument conflict
                ("000002.XSHE", date(2025, 9, 30), date(2025, 10, 28), "consolidated", 0, 20),
            ],
        )
        prefix_shocked = reader.read_pit_financial_events(
            "fundamental_income_events", ["000001.XSHE"], ["net_profit"], as_of_utc=fri_close, deduplicate=deduplicate,
        )
        pd.testing.assert_frame_equal(prefix_shocked, prefix_clean)

        # At sat_open, the Friday conflict becomes visible and must fail closed.
        with pytest.raises(ValueError, match="Ambiguous PIT revision"):
            reader.read_pit_financial_events(
                "fundamental_income_events", ["000001.XSHE"], ["net_profit"], as_of_utc=sat_open, deduplicate=deduplicate,
            )


@pytest.mark.parametrize(
    ("bad_kwargs", "expected_exc"),
    [
        ({"statement_scope": ""}, ValueError),
        ({"statement_scope": "   "}, ValueError),
        ({"statement_scope": " consolidated"}, ValueError),
        ({"statement_scope": "consolidated\x00"}, ValueError),
        ({"statement_scope": 123}, ValueError),
        ({"statement_scope": True}, ValueError),
        ({"report_type": True}, ValueError),
        ({"report_type": False}, ValueError),
        ({"report_type": "0"}, ValueError),
        ({"report_type": 0.5}, ValueError),
    ],
)
def test_nere3856_c6_invalid_statement_filter_args_raise_value_error(
    base_calendar, bad_kwargs: dict[str, object], expected_exc: type[Exception],
) -> None:
    """NERE-3856 C6: invalid statement_scope / report_type types or values fail closed with ValueError."""
    from slots.cn_equity_bars.aux_features import CnEquityAuxFeatures

    cutoff = pd.Timestamp("2026-01-12T07:00:00Z")
    with duckdb.connect(config={"threads": 1}) as conn:
        reader = CnEquityAuxFeatures(conn, base_calendar)
        with pytest.raises(expected_exc):
            reader.read_pit_financial_events(
                "fundamental_income_events", [], ["net_profit"], as_of_utc=cutoff, **bad_kwargs,  # type: ignore[arg-type]
            )


@pytest.mark.parametrize("table", ["fundamental_income_events", "fundamental_indicator_events"])
def test_nere3856_c6_minimal_table_missing_filter_columns(base_calendar, table: str) -> None:
    """NERE-3856 C6: minimal tables without statement_scope/report_type allow defaults and fail closed on explicit non-default filters."""
    from slots.cn_equity_bars.aux_features import CnEquityAuxFeatures

    field = "net_profit" if table == "fundamental_income_events" else "roe"
    cutoff = pd.Timestamp("2026-01-12T07:00:00Z")
    with duckdb.connect(config={"threads": 1}) as conn:
        conn.execute(f"CREATE TABLE main.{table} (instrument_id VARCHAR, report_date DATE, pub_date DATE, {field} DOUBLE)")
        conn.execute(f"INSERT INTO main.{table} VALUES ('000001.XSHE', DATE '2025-09-30', DATE '2025-10-28', 42.0)")
        reader = CnEquityAuxFeatures(conn, base_calendar)

        ok = reader.read_pit_financial_events(table, ["000001.XSHE"], [field], as_of_utc=cutoff)
        assert ok[field].tolist() == pytest.approx([42.0])
        ok_none = reader.read_pit_financial_events(
            table, ["000001.XSHE"], [field], as_of_utc=cutoff, statement_scope=None, report_type=None,
        )
        assert ok_none[field].tolist() == pytest.approx([42.0])

        with pytest.raises(MissingNativeFieldError) as exc_scope:
            reader.read_pit_financial_events(table, ["000001.XSHE"], [field], as_of_utc=cutoff, statement_scope="parent")
        assert exc_scope.value.field == "statement_scope"

        with pytest.raises(MissingNativeFieldError) as exc_type:
            reader.read_pit_financial_events(table, ["000001.XSHE"], [field], as_of_utc=cutoff, report_type=1)
        assert exc_type.value.field == "report_type"


def test_indicator_aux_excludes_future_report_period(base_calendar) -> None:
    """NERE-3856 Gate 1 R1 P0: read_aux_features enforces report_date <= bar_local_day per bar."""
    from slots.cn_equity_bars.aux_features import CnEquityAuxFeatures

    with duckdb.connect(config={"threads": 1}) as conn:
        conn.execute(
            "CREATE TABLE fundamental_indicator_events "
            "(instrument_id VARCHAR, stat_date DATE, pub_date DATE, roe DOUBLE)"
        )
        conn.execute(
            "INSERT INTO fundamental_indicator_events VALUES "
            "('A', '2025-12-31', '2026-01-08', 0.1), "
            "('A', '2026-03-31', '2026-01-08', 0.9)"
        )
        grid = base_calendar.bar_grid("1d", "2026-01-09", "2026-01-09")
        grid = grid.assign(instrument_id="A")
        feature = "fundamental_indicator_events.roe"
        reader = CnEquityAuxFeatures(conn, base_calendar)
        result = reader.read_aux_features(grid, features=[feature])
        assert result[feature].tolist() == pytest.approx([0.1])


@pytest.mark.parametrize(
    ("table", "date_col", "val_col"),
    [
        ("fundamental_indicator_events", "stat_date", "roe"),
        ("fundamental_income_events", "report_date", "net_profit"),
    ],
)
def test_nere3856_r1_aux_report_period_per_bar_visibility_and_tie_break(
    base_calendar, table: str, date_col: str, val_col: str,
) -> None:
    """NERE-3856 R1 P0 companion: per-bar report_date <= local_day across multi-day grid with deterministic visible tie-break."""
    from slots.cn_equity_bars.aux_features import CnEquityAuxFeatures

    feature = f"{table}.{val_col}"
    with duckdb.connect(config={"threads": 1}) as conn:
        conn.execute(
            f"CREATE TABLE main.{table} (instrument_id VARCHAR, {date_col} DATE, pub_date DATE, {val_col} DOUBLE)"
        )
        conn.executemany(
            f"INSERT INTO main.{table} VALUES (?, ?, ?, ?)",
            [
                ("A", date(2025, 9, 30), date(2026, 1, 8), 0.05),
                ("A", date(2025, 12, 31), date(2026, 1, 8), 0.10),
                ("A", date(2026, 3, 31), date(2026, 1, 8), 0.90),
            ],
        )
        reader = CnEquityAuxFeatures(conn, base_calendar)
        multi_grid = pd.DataFrame(
            {
                "instrument_id": ["A", "A"],
                "timestamp_utc": pd.to_datetime(["2026-01-09T07:00:00Z", "2026-04-01T07:00:00Z"], utc=True),
                "session_id": ["2026-01-09", "2026-04-01"],
            }
        )
        out = reader.read_aux_features(multi_grid, features=[feature])
        assert out[feature].tolist() == pytest.approx([0.10, 0.90])

        # Future report period conflict must not break historical bar prefix (I1).
        conn.execute(f"INSERT INTO main.{table} VALUES ('A', DATE '2026-03-31', DATE '2026-01-08', 0.95)")
        hist_grid = base_calendar.bar_grid("1d", "2026-01-09", "2026-01-09").assign(instrument_id="A")
        out_hist = reader.read_aux_features(hist_grid, features=[feature])
        assert out_hist[feature].tolist() == pytest.approx([0.10])
        with pytest.raises(ValueError, match="Ambiguous PIT revision"):
            reader.read_aux_features(multi_grid, features=[feature])


def test_dividend_aux_keeps_a_disclosed_row_without_report_date(base_calendar) -> None:
    """NERE-3856 Gate 1 R2 P1: non-financial aux events (e.g. corp.corporate_dividend_events) keep NULL report_date rows."""
    from slots.cn_equity_bars.aux_features import CnEquityAuxFeatures

    with duckdb.connect(config={"threads": 1}) as conn:
        conn.execute("CREATE SCHEMA corp")
        conn.execute(
            "CREATE TABLE corp.corporate_dividend_events "
            "(instrument_id VARCHAR, pub_date DATE, report_date DATE, cash_dividend_per_10 DOUBLE)"
        )
        conn.execute(
            "INSERT INTO corp.corporate_dividend_events "
            "VALUES ('A', DATE '2026-01-08', NULL, 1.25)"
        )
        grid = base_calendar.bar_grid("1d", "2026-01-09", "2026-01-09")
        grid = grid.assign(instrument_id="A")
        feature = "corp.corporate_dividend_events.cash_dividend_per_10"
        reader = CnEquityAuxFeatures(conn, base_calendar)
        result = reader.read_aux_features(grid, features=[feature])
        assert result[feature].tolist() == pytest.approx([1.25])


# ---------------------------------------------------------------------------
# NERE-3876 (NERE-3850·G2Fix1): Gate 2 B1-B4 fixes in aux_features
# ---------------------------------------------------------------------------
def test_nere3876_b1_codex_early_disclosure_revision_order_parity(base_calendar) -> None:
    """NERE-3876 B1 (Codex): report-period floor preserves original disclosure ordering across aux and events readers."""
    from slots.cn_equity_bars.aux_features import CnEquityAuxFeatures

    table = "fundamental_income_events"
    with duckdb.connect(config={"threads": 1}) as conn:
        conn.execute(
            f"CREATE TABLE {table} ("
            "instrument_id VARCHAR, report_date DATE, pub_date DATE, announced_at_utc TIMESTAMPTZ, v DOUBLE)"
        )
        conn.execute(
            f"INSERT INTO {table} VALUES "
            "('A', '2026-01-12', '2026-01-08', '2026-01-09 03:00:00+00', 11), "
            "('A', '2026-01-12', '2026-01-09', '2026-01-09 01:00:00+00', 22)"
        )
        reader = CnEquityAuxFeatures(conn, base_calendar)
        grid = base_calendar.bar_grid("1d", "2026-01-12", "2026-01-12").assign(instrument_id="A")
        events_out = reader.read_pit_financial_events(table, ["A"], ["v"], as_of_utc=grid.timestamp_utc.max())
        aux_out = reader.read_aux_features(grid, features=[f"{table}.v"])
        assert events_out["v"].tolist() == pytest.approx([11.0])
        assert aux_out[f"{table}.v"].tolist() == pytest.approx([11.0])

        # Newer report_date still wins over older report_date when both become visible at the same instant.
        conn.execute(
            f"INSERT INTO {table} VALUES "
            "('A', '2025-12-31', '2026-01-11', NULL, 5.0)"
        )
        assert reader.read_aux_features(grid, features=[f"{table}.v"])[f"{table}.v"].tolist() == pytest.approx([11.0])

        # Identical revision key with conflicting value still raises ValueError.
        conn.execute(
            f"INSERT INTO {table} VALUES "
            "('A', '2026-01-12', '2026-01-08', '2026-01-09 03:00:00+00', 99)"
        )
        with pytest.raises(ValueError, match="Ambiguous PIT revision"):
            reader.read_aux_features(grid, features=[f"{table}.v"])


def test_nere3876_b1_opus_indicator_null_vs_precise_early_disclosure_parity(base_calendar) -> None:
    """NERE-3876 B1 (Opus): indicator early disclosure NULL announced_at_utc (next-day 00:00) beats earlier precise timestamp."""
    from factors._shared.fundamental_ttm import scan
    from slots.cn_equity_bars.aux_features import CnEquityAuxFeatures

    table = "fundamental_indicator_events"
    cutoff = pd.Timestamp("2026-01-05T07:00:00Z")
    grid = pd.DataFrame({"instrument_id": ["SYN"], "timestamp_utc": [cutoff], "session_id": ["2026-01-05"]})
    with duckdb.connect(config={"threads": 1}) as conn:
        conn.execute(
            f"CREATE TABLE {table} ("
            "instrument_id VARCHAR, stat_date DATE, pub_date DATE, announced_at_utc TIMESTAMPTZ, roe DOUBLE)"
        )
        conn.execute(
            f"INSERT INTO {table} VALUES "
            "('SYN', '2026-01-05', '2026-01-02', '2026-01-02T07:00:00Z', 100), "
            "('SYN', '2026-01-05', '2026-01-02', NULL, 120)"
        )
        reader = CnEquityAuxFeatures(conn, base_calendar)
        history = reader.read_pit_financial_events(table, ["SYN"], ["roe"], as_of_utc=cutoff, deduplicate=False)
        feature = f"{table}.roe"
        assert scan(history, [cutoff], "roe", "cumulative").tolist() == pytest.approx([120.0])
        assert reader.read_aux_features(grid, features=[feature])[feature].tolist() == pytest.approx([120.0])


@pytest.mark.parametrize(
    ("table", "field"),
    [
        ("fundamental_income_events", "net_profit"),
        ("fundamental_balance_events", "total_assets"),
        ("fundamental_cashflow_events", "operating_cashflow"),
    ],
)
def test_nere3876_b2_statement_tables_stat_date_only_rejected_in_aux(
    base_calendar, table: str, field: str,
) -> None:
    """NERE-3876 B2: income/balance/cashflow tables with stat_date but missing report_date fail closed in read_aux_features."""
    from slots.cn_equity_bars.aux_features import CnEquityAuxFeatures

    with duckdb.connect(config={"threads": 1}) as conn:
        conn.execute(
            f"CREATE TABLE main.{table} (instrument_id VARCHAR, stat_date DATE, pub_date DATE, {field} DOUBLE)"
        )
        conn.execute(f"INSERT INTO main.{table} VALUES ('A', DATE '2025-12-31', DATE '2026-01-08', 99.0)")
        reader = CnEquityAuxFeatures(conn, base_calendar)
        grid = base_calendar.bar_grid("1d", "2026-01-12", "2026-01-12").assign(instrument_id="A")
        with pytest.raises(MissingNativeFieldError) as exc_info:
            reader.read_aux_features(grid, features=[f"{table}.{field}"])
        assert exc_info.value.table == table
        assert exc_info.value.field == "report_date"
        assert exc_info.value.reason == "columns_missing"


@pytest.mark.parametrize("deduplicate", [True, False])
def test_nere3876_b3_sql_pushdown_preserves_i1_bigint_dtype(base_calendar, deduplicate: bool) -> None:
    """NERE-3876 B3 (Codex B3 + Gemini NB1 · I1): future report_date or future announced_at_utc NULL never alters BIGINT dtype."""
    from slots.cn_equity_bars.aux_features import CnEquityAuxFeatures

    cutoff = pd.Timestamp("2026-01-12T07:00:00Z")
    grid = base_calendar.bar_grid("1d", "2026-01-12", "2026-01-12").assign(instrument_id="A")

    # Part 1: fundamental_indicator_events with DATE stat_date and future report period NULL.
    with duckdb.connect(config={"threads": 1}) as conn:
        conn.execute(
            "CREATE TABLE fundamental_indicator_events (instrument_id VARCHAR, stat_date DATE, pub_date DATE, v BIGINT)"
        )
        conn.execute("INSERT INTO fundamental_indicator_events VALUES ('A', DATE '2025-12-31', DATE '2026-01-09', 100)")
        reader = CnEquityAuxFeatures(conn, base_calendar)
        before_ev = reader.read_pit_financial_events(
            "fundamental_indicator_events", ["A"], ["v"], as_of_utc=cutoff, deduplicate=deduplicate,
        )
        before_aux = reader.read_aux_features(grid, features=["fundamental_indicator_events.v"])
        assert before_ev["v"].dtype == np.dtype("int64")
        assert before_aux["fundamental_indicator_events.v"].dtype == np.dtype("int64")

        conn.execute("INSERT INTO fundamental_indicator_events VALUES ('A', DATE '2026-03-31', DATE '2026-01-08', NULL)")
        after_ev = reader.read_pit_financial_events(
            "fundamental_indicator_events", ["A"], ["v"], as_of_utc=cutoff, deduplicate=deduplicate,
        )
        after_aux = reader.read_aux_features(grid, features=["fundamental_indicator_events.v"])
        pd.testing.assert_frame_equal(before_ev, after_ev)
        pd.testing.assert_frame_equal(before_aux, after_aux)

    # Part 2: fundamental_income_events with TIMESTAMPTZ announced_at_utc, precise-timestamp priority, and future NULLs.
    with duckdb.connect(config={"threads": 1}) as conn:
        conn.execute(
            "CREATE TABLE fundamental_income_events ("
            "instrument_id VARCHAR, report_date DATE, pub_date DATE, announced_at_utc TIMESTAMPTZ, v BIGINT)"
        )
        conn.execute(
            "INSERT INTO fundamental_income_events VALUES "
            "('A', DATE '2025-09-30', DATE '2026-01-09', NULL, 100), "
            "('A', DATE '2025-12-31', DATE '2026-01-12', '2026-01-12 01:00:00+00', 200)"
        )
        reader = CnEquityAuxFeatures(conn, base_calendar)
        before_ev = reader.read_pit_financial_events(
            "fundamental_income_events", ["A"], ["v"], as_of_utc=cutoff, deduplicate=deduplicate,
        )
        before_aux = reader.read_aux_features(grid, features=["fundamental_income_events.v"])
        assert before_ev["v"].dtype == np.dtype("int64")
        assert before_ev["v"].tolist() == [100, 200]
        assert before_aux["fundamental_income_events.v"].dtype == np.dtype("int64")
        assert before_aux["fundamental_income_events.v"].tolist() == [200]

        conn.execute(
            "INSERT INTO fundamental_income_events VALUES "
            "('A', DATE '2025-12-31', DATE '2026-01-08', '2026-01-12 08:00:00+00', NULL), "
            "('A', DATE '2025-12-31', DATE '2026-01-12', NULL, NULL), "
            "('A', DATE '2026-03-31', DATE '2026-01-08', '2026-01-08 01:00:00+00', NULL)"
        )
        after_ev = reader.read_pit_financial_events(
            "fundamental_income_events", ["A"], ["v"], as_of_utc=cutoff, deduplicate=deduplicate,
        )
        after_aux = reader.read_aux_features(grid, features=["fundamental_income_events.v"])
        pd.testing.assert_frame_equal(before_ev, after_ev)
        pd.testing.assert_frame_equal(before_aux, after_aux)


@pytest.mark.parametrize(
    ("field", "col_type", "bad_val"),
    [
        ("close", "VARCHAR", "NaN"),
        ("close", "VARCHAR", "bad"),
        ("close", "VARCHAR", "3000.0"),
        ("close", "BOOLEAN", True),
        ("open", "VARCHAR", "NaN"),
        ("high", "VARCHAR", "inf"),
        ("low", "VARCHAR", "bad"),
        ("volume", "BOOLEAN", False),
        ("money", "VARCHAR", "NaN"),
    ],
)
def test_nere3876_b4_read_index_bars_rejects_non_numeric_ohlcvm(
    base_calendar, field: str, col_type: str, bad_val: object,
) -> None:
    """NERE-3876 B4: core numeric index fields reject VARCHAR ('NaN'/'bad'/text) and BOOLEAN values."""
    from slots.cn_equity_bars.aux_features import CnEquityAuxFeatures

    grid = base_calendar.bar_grid("1d", "2026-01-12", "2026-01-12")
    with duckdb.connect(config={"threads": 1}) as conn:
        conn.execute(f"CREATE TABLE index_bars_1d (index_code VARCHAR, trade_date DATE, {field} {col_type})")
        conn.execute("INSERT INTO index_bars_1d VALUES ('I', DATE '2026-01-12', ?)", [bad_val])
        with pytest.raises(MissingNativeFieldError) as exc_info:
            CnEquityAuxFeatures(conn, base_calendar).read_index_bars(grid, index_id="I", fields=(field,))
        assert exc_info.value.table == "index_bars_1d"
        assert exc_info.value.field == field
        assert exc_info.value.reason == "non_finite_or_null:I"


def test_nere3876_b4_read_index_bars_allows_text_metadata_with_numeric_close(base_calendar) -> None:
    """NERE-3876 B4: valid numeric close + text metadata fields (source, data_version) pass cleanly."""
    from slots.cn_equity_bars.aux_features import CnEquityAuxFeatures

    grid = base_calendar.bar_grid("1d", "2026-01-12", "2026-01-12")
    with duckdb.connect(config={"threads": 1}) as conn:
        conn.execute(
            "CREATE TABLE index_bars_1d ("
            "index_code VARCHAR, trade_date DATE, close DECIMAL(18, 4), source VARCHAR, data_version VARCHAR)"
        )
        conn.execute("INSERT INTO index_bars_1d VALUES ('I', DATE '2026-01-12', 3010.2500, 'synthetic', 'v1')")
        out = CnEquityAuxFeatures(conn, base_calendar).read_index_bars(
            grid, index_id="I", fields=("close", "source", "data_version"),
        )
        assert float(out["close"].iloc[0]) == pytest.approx(3010.25)
        assert out["source"].tolist() == ["synthetic"]
        assert out["data_version"].tolist() == ["v1"]



# ---------------------------------------------------------------------------
# NERE-3884: Weekly halt placeholder, pre_close isolation & is_complete
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "case",
    [
        "no_halt_nan_ohlc",
        "no_halt_no_is_complete_col",
        "constant_factor_4of5_halt_nan_ohlc",
        "split_4of5_halt_active_day_nan_ohlc",
        "split_midday_nan_ohlc",
    ],
)
def test_nere3884_weekly_unconfirmed_halt_nan_ohlc_marks_incomplete(
    base_mini_db: Path, base_calendar, tmp_path: Path, case: str,
) -> None:
    """NERE-3884 (#19 / P1-16, I2/I7): unconfirmed halt or non-finite active-day OHLC never marks is_complete=True."""
    inst = "000001.XSHE"
    start, end = _utc_dt(date(2026, 1, 12), 0), _utc_dt(date(2026, 1, 16), 7)
    db = _clone_db(base_mini_db, tmp_path / f"nere3884_comp_{case}.duckdb")
    with duckdb.connect(str(db)) as conn:
        for tbl in ("market_bars_1w", "market_bars_1d"):
            for col in ("open", "high", "low", "close", "volume"):
                conn.execute(f"ALTER TABLE {tbl} ALTER COLUMN {col} DROP NOT NULL")
        wk_filter = "instrument_id=? AND CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE) >= DATE '2026-01-12'"
        if case in ("no_halt_nan_ohlc", "no_halt_no_is_complete_col"):
            conn.execute("UPDATE equity_adjustment_factors_1d SET factor=1.0 WHERE instrument_id=?", [inst])
            conn.execute("UPDATE equity_daily_limits_and_halt SET paused=FALSE WHERE instrument_id=? AND trade_date >= DATE '2026-01-12'", [inst])
            conn.execute(f"UPDATE market_bars_1w SET open=NULL, high=NULL, low=NULL, close=NULL, volume=0.0, money=0.0, is_complete=TRUE WHERE {wk_filter}", [inst])
            if case == "no_halt_no_is_complete_col":
                conn.execute("ALTER TABLE market_bars_1w DROP COLUMN is_complete")
        elif case == "constant_factor_4of5_halt_nan_ohlc":
            conn.execute("UPDATE equity_adjustment_factors_1d SET factor=1.0 WHERE instrument_id=?", [inst])
            conn.execute("UPDATE equity_daily_limits_and_halt SET paused=TRUE WHERE instrument_id=? AND trade_date BETWEEN DATE '2026-01-12' AND DATE '2026-01-15'", [inst])
            conn.execute("UPDATE equity_daily_limits_and_halt SET paused=FALSE WHERE instrument_id=? AND trade_date = DATE '2026-01-16'", [inst])
            conn.execute(f"UPDATE market_bars_1w SET open=NULL, high=NULL, low=NULL, close=NULL, volume=0.0, money=0.0, is_complete=TRUE WHERE {wk_filter}", [inst])
        elif case == "split_4of5_halt_active_day_nan_ohlc":
            conn.execute("UPDATE equity_adjustment_factors_1d SET factor=1.0 WHERE instrument_id=? AND trade_date BETWEEN DATE '2026-01-12' AND DATE '2026-01-13'", [inst])
            conn.execute("UPDATE equity_adjustment_factors_1d SET factor=2.0 WHERE instrument_id=? AND trade_date >= DATE '2026-01-14'", [inst])
            conn.execute("UPDATE equity_daily_limits_and_halt SET paused=TRUE WHERE instrument_id=? AND trade_date IN (DATE '2026-01-12', DATE '2026-01-13', DATE '2026-01-15', DATE '2026-01-16')", [inst])
            conn.execute("UPDATE equity_daily_limits_and_halt SET paused=FALSE WHERE instrument_id=? AND trade_date = DATE '2026-01-14'", [inst])
            conn.execute(f"UPDATE market_bars_1w SET open=NULL, high=NULL, low=NULL, close=NULL, volume=0.0, money=0.0, is_complete=TRUE WHERE {wk_filter}", [inst])
            conn.execute("UPDATE market_bars_1d SET open=NULL, high=NULL, low=NULL, close=NULL, volume=0.0, money=0.0, is_complete=TRUE WHERE instrument_id=? AND CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE)=DATE '2026-01-14'", [inst])
        else:  # split_midday_nan_ohlc: 3 active days, middle active day has NULL open/close while first/last are finite.
            conn.execute("UPDATE equity_adjustment_factors_1d SET factor=1.0 WHERE instrument_id=? AND trade_date BETWEEN DATE '2026-01-12' AND DATE '2026-01-13'", [inst])
            conn.execute("UPDATE equity_adjustment_factors_1d SET factor=2.0 WHERE instrument_id=? AND trade_date >= DATE '2026-01-14'", [inst])
            conn.execute("UPDATE equity_daily_limits_and_halt SET paused=TRUE WHERE instrument_id=? AND trade_date IN (DATE '2026-01-12', DATE '2026-01-13')", [inst])
            conn.execute("UPDATE equity_daily_limits_and_halt SET paused=FALSE WHERE instrument_id=? AND trade_date BETWEEN DATE '2026-01-14' AND DATE '2026-01-16'", [inst])
            conn.execute("UPDATE market_bars_1d SET open=NULL, close=NULL, is_complete=TRUE WHERE instrument_id=? AND CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE)=DATE '2026-01-15'", [inst])

    with _open_ro(db) as conn:
        feed = build_cn_equity_bars(conn, calendar=base_calendar).bar_feed
        feed_raw = build_cn_equity_bars(conn, calendar=base_calendar, adjustment="none").bar_feed
        raw_exec = feed.read_execution_bars([inst], "1w", start_utc=start, end_utc=end)
        raw_sig = feed_raw.read_signal_bars([inst], "1w", start_utc=start, end_utc=end, as_of_utc=end)
        pit_sig = feed.read_signal_bars([inst], "1w", start_utc=start, end_utc=end, as_of_utc=end)
        replay_sig = feed.adjust_signal_bars(raw_exec.assign(is_complete=True), as_of_utc=end)

    for frame in (raw_exec, raw_sig, pit_sig, replay_sig):
        assert frame["session_id"].tolist() == ["2026-01-16"]
        assert frame["timestamp_utc"].tolist() == [pd.Timestamp("2026-01-16T07:00:00Z")]
    assert bool(pit_sig.loc[0, "is_complete"]) is False
    assert bool(replay_sig.loc[0, "is_complete"]) is False
    if case != "split_midday_nan_ohlc":
        assert bool(raw_exec.loc[0, "is_complete"]) is False
        assert bool(raw_sig.loc[0, "is_complete"]) is False
        assert pit_sig.loc[0, ["open", "high", "low", "close"]].isna().all()


@pytest.mark.parametrize(
    ("pre_close_val", "vol_val", "drop_daily", "limits"),
    [
        pytest.param(None, None, False, False, id="no_aux_vol_null"),
        pytest.param(None, None, False, True, id="limits_only_vol_null"),
        pytest.param(10.0, None, False, True, id="pre_close_vol_null"),
        pytest.param(10.0, 0.0, True, True, id="pre_close_vol_zero_split_no_1d"),
    ],
)
def test_nere3884_weekly_full_halt_aux_prices_and_partial_halt_fail_closed(
    base_mini_db: Path, base_calendar, tmp_path: Path, pre_close_val: float | None, vol_val: float | None, drop_daily: bool, limits: bool,
) -> None:
    """NERE-3884 (#29 / P2-4->P1 + split full_halts deduction): 5/5 full halt isolates aux prices; 4/5 or traded price fails closed."""
    inst = "000001.XSHE"
    start, end = _utc_dt(date(2026, 1, 12), 0), _utc_dt(date(2026, 1, 16), 7)
    db = _clone_db(base_mini_db, tmp_path / f"nere3884_aux_{pre_close_val}_{vol_val}_{drop_daily}.duckdb")
    with duckdb.connect(str(db)) as conn:
        for col in ("open", "high", "low", "close", "volume"):
            conn.execute(f"ALTER TABLE market_bars_1w ALTER COLUMN {col} DROP NOT NULL")
        conn.execute(
            "UPDATE market_bars_1w SET open=NULL, high=NULL, low=NULL, close=NULL, volume=?, money=0.0, is_complete=TRUE "
            "WHERE instrument_id=? AND CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE) >= DATE '2026-01-12'",
            [vol_val, inst],
        )
        conn.execute(
            "UPDATE equity_daily_limits_and_halt SET paused=TRUE, pre_close=?, high_limit=?, low_limit=? "
            "WHERE instrument_id=? AND trade_date BETWEEN DATE '2026-01-12' AND DATE '2026-01-16'",
            [pre_close_val, 11.0 if limits else None, 9.0 if limits else None, inst],
        )
        if drop_daily:
            # Intra-week factor change + missing anchor factor + dropped 1d table must not query market_bars_1d for full_halts.
            conn.execute("UPDATE equity_adjustment_factors_1d SET factor=1.0 WHERE instrument_id=? AND trade_date=DATE '2026-01-12'", [inst])
            conn.execute("UPDATE equity_adjustment_factors_1d SET factor=2.0 WHERE instrument_id=? AND trade_date=DATE '2026-01-14'", [inst])
            conn.execute("DELETE FROM equity_adjustment_factors_1d WHERE instrument_id=? AND trade_date=DATE '2026-01-16'", [inst])
            conn.execute("DROP TABLE main.market_bars_1d")
        else:
            conn.execute(
                "UPDATE equity_adjustment_factors_1d SET factor=NULL "
                "WHERE instrument_id=? AND trade_date BETWEEN DATE '2026-01-12' AND DATE '2026-01-16'",
                [inst],
            )
        feed = build_cn_equity_bars(conn, calendar=base_calendar).bar_feed

        raw_exec = feed.read_execution_bars([inst], "1w", start_utc=start, end_utc=end)
        pit_sig = feed.read_signal_bars([inst], "1w", start_utc=start, end_utc=end, as_of_utc=end)
        replay_from_raw = feed.adjust_signal_bars(raw_exec, as_of_utc=end)
        replay_with_raw_aux = feed.adjust_signal_bars(
            raw_exec.assign(frequency="1w", pre_close=10.0, high_limit=11.0, low_limit=9.0),
            as_of_utc=end,
        ).drop(columns="frequency")

        for frame in (raw_exec, pit_sig, replay_from_raw, replay_with_raw_aux):
            row = frame.iloc[0]
            assert row["session_id"] == "2026-01-16" and row["timestamp_utc"] == pd.Timestamp("2026-01-16T07:00:00Z")
            assert row[["open", "high", "low", "close", "pre_close", "high_limit", "low_limit", "factor"]].isna().all()
            assert row["volume"] == 0.0 and row["money"] == 0.0
            assert row["paused"] == 1.0 and bool(row["is_complete"]) is False
        pd.testing.assert_frame_equal(replay_from_raw, pit_sig)
        pd.testing.assert_frame_equal(replay_with_raw_aux, pit_sig)

        # Control 1: 4/5 partial halt with factor=NaN must still fail closed on all paths.
        conn.execute("BEGIN")
        conn.execute(
            "UPDATE equity_daily_limits_and_halt SET paused=FALSE WHERE instrument_id=? AND trade_date=DATE '2026-01-15'",
            [inst],
        )
        with pytest.raises(NativeSchemaError, match=NATIVE_FACTOR_INVALID):
            feed.read_execution_bars([inst], "1w", start_utc=start, end_utc=end)
        with pytest.raises(NativeSchemaError, match=NATIVE_FACTOR_INVALID):
            feed.read_signal_bars([inst], "1w", start_utc=start, end_utc=end, as_of_utc=end)
        partial_replay = raw_exec.assign(volume=vol_val if vol_val is not None else np.nan)
        if limits:
            partial_replay = partial_replay.assign(pre_close=10.0, high_limit=11.0, low_limit=9.0)
        with pytest.raises((ValueError, NativeSchemaError), match=f"pit_factor_missing_or_invalid|{NATIVE_FACTOR_INVALID}"):
            feed.adjust_signal_bars(partial_replay, as_of_utc=end)
        conn.execute("ROLLBACK")

        # Control 2: 5/5 full halt but with actual traded price and factor=NaN must still fail closed.
        conn.execute(
            "UPDATE market_bars_1w SET close=10.0 WHERE instrument_id=? AND CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE) >= DATE '2026-01-12'",
            [inst],
        )
        with pytest.raises(NativeSchemaError, match=NATIVE_FACTOR_INVALID):
            feed.read_execution_bars([inst], "1w", start_utc=start, end_utc=end)
        with pytest.raises(NativeSchemaError, match=NATIVE_FACTOR_INVALID):
            feed.read_signal_bars([inst], "1w", start_utc=start, end_utc=end, as_of_utc=end)
        with pytest.raises(NativeSchemaError, match=NATIVE_FACTOR_INVALID):
            feed.adjust_signal_bars(raw_exec.assign(close=10.0, volume=5000.0), as_of_utc=end)


@pytest.mark.parametrize("scale_k", [0.05, 3.7, 50.0])
def test_nere3884_weekly_prefix_and_scale_invariance(
    base_mini_db: Path, base_calendar, tmp_path: Path, scale_k: float,
) -> None:
    """NERE-3884 (I1/I7): future week mutations do not alter prefix weekly completeness/prices; scale_k keeps returns & is_complete invariant."""
    inst = "000001.XSHE"
    start, wk1_end, wk2_end = _utc_dt(date(2026, 1, 5), 0), _utc_dt(date(2026, 1, 9), 7), _utc_dt(date(2026, 1, 16), 7)
    db = _clone_db(
        base_mini_db, tmp_path / f"nere3884_inv_{scale_k}.duckdb",
        ("UPDATE equity_adjustment_factors_1d SET factor=1.0 WHERE instrument_id=? AND trade_date BETWEEN DATE '2026-01-12' AND DATE '2026-01-13'", [inst]),
        ("UPDATE equity_adjustment_factors_1d SET factor=2.0 WHERE instrument_id=? AND trade_date >= DATE '2026-01-14'", [inst]),
    )
    db_scaled = _clone_db(
        db, tmp_path / f"nere3884_inv_scaled_{scale_k}.duckdb",
        ("UPDATE market_bars_1d SET open=open*?, high=high*?, low=low*?, close=close*?, volume=volume/?", [scale_k] * 5),
        ("UPDATE market_bars_1w SET open=open*?, high=high*?, low=low*?, close=close*?, volume=volume/?", [scale_k] * 5),
        ("UPDATE equity_daily_limits_and_halt SET pre_close=pre_close*?, high_limit=high_limit*?, low_limit=low_limit*?", [scale_k] * 3),
    )
    with duckdb.connect(str(db)) as c0, _open_ro(db_scaled) as c_sc:
        f0 = build_cn_equity_bars(c0, calendar=base_calendar).bar_feed
        f_sc = build_cn_equity_bars(c_sc, calendar=base_calendar).bar_feed

        full_0 = f0.read_signal_bars([inst], "1w", start_utc=start, end_utc=wk2_end, as_of_utc=wk2_end)
        full_sc = f_sc.read_signal_bars([inst], "1w", start_utc=start, end_utc=wk2_end, as_of_utc=wk2_end)
        assert full_0["is_complete"].tolist() == [True, True]
        assert full_sc["is_complete"].tolist() == [True, True]
        np.testing.assert_allclose(full_0["close"].pct_change().dropna(), full_sc["close"].pct_change().dropna(), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(full_0["money"], full_sc["money"], rtol=1e-12, atol=1e-12)

        # I1: mutating future week (week 2 halt/NULL/factor shock) does not alter historical week 1 prefix.
        prefix_before = f0.read_signal_bars([inst], "1w", start_utc=start, end_utc=wk1_end, as_of_utc=wk1_end)
        for col in ("open", "high", "low", "close", "volume"):
            c0.execute(f"ALTER TABLE market_bars_1w ALTER COLUMN {col} DROP NOT NULL")
        c0.execute("UPDATE market_bars_1w SET open=NULL, high=NULL, low=NULL, close=NULL, volume=NULL, money=0.0 WHERE instrument_id=? AND timestamp_utc > ?", [inst, wk1_end])
        c0.execute("UPDATE equity_daily_limits_and_halt SET paused=TRUE, pre_close=999.0 WHERE instrument_id=? AND trade_date > DATE '2026-01-09'", [inst])
        c0.execute("UPDATE equity_adjustment_factors_1d SET factor=NULL WHERE instrument_id=? AND trade_date > DATE '2026-01-09'", [inst])
        prefix_after = f0.read_signal_bars([inst], "1w", start_utc=start, end_utc=wk1_end, as_of_utc=wk1_end)
        pd.testing.assert_frame_equal(prefix_after, prefix_before)
        # Reading both weeks now yields complete week 1 + clean full-halt week 2 placeholder.
        both_after = f0.read_signal_bars([inst], "1w", start_utc=start, end_utc=wk2_end, as_of_utc=wk2_end)
        assert both_after["is_complete"].tolist() == [True, False]
        assert both_after.loc[1, "volume"] == 0.0 and pd.isna(both_after.loc[1, "pre_close"])


@pytest.mark.parametrize('volume', [None, 0.0])
def test_nere3884_weekly_halt_pre_close_does_not_anchor_pit(base_mini_db, tmp_path, volume):
    inst = '000001.XSHE'
    start, cutoff = map(pd.Timestamp, ('2026-01-05 00:00Z', '2026-01-16 07:00Z'))
    db = _clone_db(base_mini_db, tmp_path / 'halt_anchor.duckdb')
    with duckdb.connect(str(db)) as conn:
        week = " WHERE instrument_id=? AND trade_date BETWEEN '2026-01-12' AND '2026-01-16'"
        conn.execute('UPDATE equity_daily_limits_and_halt SET paused=TRUE,pre_close=NULL,'
                     'high_limit=NULL,low_limit=NULL' + week, [inst])
        for col in ('open', 'high', 'low', 'close', 'volume'):
            conn.execute(f'ALTER TABLE market_bars_1w ALTER COLUMN {col} DROP NOT NULL')
        conn.execute('UPDATE market_bars_1w SET open=NULL,high=NULL,low=NULL,close=NULL,'
                     "volume=?,money=0 WHERE instrument_id=? AND timestamp_utc>=TIMESTAMPTZ '2026-01-12 00:00:00+00'", [volume, inst])
        feed = build_cn_equity_bars(conn).bar_feed
        kw = dict(start_utc=start, end_utc=cutoff)
        before = feed.read_signal_bars([inst], '1w', as_of_utc=cutoff, **kw)
        conn.execute('UPDATE equity_daily_limits_and_halt SET pre_close=10' + week, [inst])
        signal = feed.read_signal_bars([inst], '1w', as_of_utc=cutoff, **kw)
        raw = feed.read_execution_bars([inst], '1w', **kw)
        replay = feed.adjust_signal_bars(raw, as_of_utc=cutoff)
        pd.testing.assert_frame_equal(signal, before)
        pd.testing.assert_frame_equal(replay, before)
        assert raw['factor'].tolist() == [1.0, 2.0]
        assert pd.isna(raw.iloc[-1]['pre_close'])
        assert signal.loc[0, 'close'] == 20 and signal.loc[0, 'volume'] == 5000
        raw.loc[1, ['pre_close', 'high_limit', 'low_limit']] = [10., 11., 9.]
        pd.testing.assert_frame_equal(feed.adjust_signal_bars(raw, as_of_utc=cutoff), before)
