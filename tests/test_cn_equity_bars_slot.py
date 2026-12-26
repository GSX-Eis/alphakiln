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
        with pytest.raises(MissingNativeFieldError):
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
