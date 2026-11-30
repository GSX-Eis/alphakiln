"""PIT-derived cache identities and mixed cache hits use the same money values."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from factor_mining.symbolic import data_loader as loader
from factor_mining.symbolic.feature_space import FeatureSpec


def context(cache_dir):
    return SimpleNamespace(
        runtime_config={'cache_dir': str(cache_dir), 'start_date': '2024-01-02',
                        'end_date': '2024-01-02', 'data_snapshot_hash': 'synthetic'},
        raw_config={'pit_adjustment': {'enabled': True}}, config_path='synthetic.json')


@pytest.mark.parametrize('kind', ['intraday', 'panel'])
def test_pit_semantic_version_changes_derived_cache_identity(tmp_path, monkeypatch, kind):
    monkeypatch.setattr(loader, 'binding_contract', lambda: {})
    ctx = context(tmp_path)
    spec = FeatureSpec('intraday_mean_money', 'price_5m', 'money', '5m', 'mean')
    def path():
        if kind == 'intraday':
            return loader._intraday_feature_cache_path(ctx, spec, ['A'])
        return loader._panel_cache_path({}, ctx, ['A'], [])

    monkeypatch.setattr(loader, '_PIT_CACHE_SEMANTICS', 'legacy', raising=False)
    old = path()
    old.parent.mkdir(parents=True, exist_ok=True)
    old.write_bytes(b'historical-cache-must-survive')
    monkeypatch.setattr(loader, '_PIT_CACHE_SEMANTICS', 'pit-money-v2')
    assert path() != old
    assert old.read_bytes() == b'historical-cache-must-survive'
    assert not path().exists()


def test_symbolic_money_cold_warm_and_mixed_requests_agree(tmp_path, monkeypatch):
    monkeypatch.setattr(loader, 'binding_contract', lambda: {})
    raw = pd.DataFrame({'date': pd.to_datetime(['2024-01-02 09:35', '2024-01-02 09:40']),
                        'code': ['A', 'A'], 'factor': [1., 0.],
                        'money': [10., 0.], 'close': [10., np.nan]})
    queries = []
    def query(ctx, table, fields, stocks):
        queries.append(list(fields))
        return raw[['date', 'code'] + fields].copy()

    monkeypatch.setattr(loader, '_query_table', query)
    money = FeatureSpec('intraday_mean_money', 'price_5m', 'money', '5m', 'mean')
    close = FeatureSpec('intraday_mean_close', 'price_5m', 'close', '5m', 'mean')
    both = {money.name: money, close.name: close}
    ctx = context(tmp_path / 'mixed')
    # Cache close first, so the next request fetches only money.
    loader._load_cached_intraday_feature_panel(ctx, {close.name: close}, ['A'])
    mixed = loader._load_cached_intraday_feature_panel(ctx, both, ['A'])
    assert queries[-1] == ['money', 'factor']
    count = len(queries)
    warm = loader._load_cached_intraday_feature_panel(ctx, both, ['A'])
    assert len(queries) == count
    cold = loader._load_cached_intraday_feature_panel(context(tmp_path / 'cold'), both, ['A'])
    pd.testing.assert_frame_equal(mixed.sort_index(axis=1), warm.sort_index(axis=1), check_exact=True)
    pd.testing.assert_frame_equal(mixed.sort_index(axis=1), cold.sort_index(axis=1), check_exact=True)
    assert cold[money.name].iloc[0] == 10.


def test_symbolic_daily_reads_same_paused_evidence(tmp_path, monkeypatch):
    import duckdb
    path = tmp_path / 'prices.duckdb'
    with duckdb.connect(str(path)) as conn:
        conn.execute("""CREATE TABLE price_data_daily AS SELECT 'A' AS stock_code,
            DATE '2022-03-08' AS date, 1. AS factor, 0. AS money, 1 AS paused""")
    ctx = SimpleNamespace(runtime_config={
        'start_date': '2022-03-08', 'end_date': '2022-03-08', 'duckdb_path': str(path)},
        raw_config={'pit_adjustment': {'enabled': True}})
    monkeypatch.setattr(loader, '_input_duckdb_path', lambda _: str(path))
    result = loader.load_daily_price_panel(ctx, ['money'], ['A'])
    assert pd.isna(result.daily_money.iloc[0])
    assert pd.isna(result.factor.iloc[0])
    assert 'paused' not in result


def test_pit_cache_semantics_bumped_past_legacy_money_version():
    assert loader._PIT_CACHE_SEMANTICS != loader.MONEY_NORMALIZATION_VERSION


def _write_daily_db(path, daily_df, *, intraday_df=None, cal_bounds=None):
    import duckdb
    from calendar_test_support import seed_calendar
    with duckdb.connect(str(path)) as conn:
        if cal_bounds is not None:
            seed_calendar(conn, *cal_bounds)
        conn.register('_d', daily_df)
        conn.execute('CREATE TABLE price_data_daily AS SELECT * FROM _d')
        if intraday_df is not None:
            conn.register('_i', intraday_df)
            conn.execute('CREATE TABLE price_data_5m AS SELECT * FROM _i')


def test_symbolic_daily_and_5m_pit_prefix_invariance(tmp_path, monkeypatch):
    monkeypatch.setattr(loader, 'binding_contract', lambda: {})
    dates = pd.bdate_range('2024-12-26', '2025-01-06')
    def make_db(name, tamper):
        daily, intraday = [], []
        for day in dates:
            f, c, v = ((1.0, 20.0, 1000.0) if day <= pd.Timestamp('2024-12-27')
                       else (2.0, 10.5, 2000.0) if day <= pd.Timestamp('2024-12-31')
                       else (20.0 if tamper else 4.0, 5.5, 4000.0))
            daily.append(('000001.XSHE', day, c, c, c, c, v, c * v, f, 0))
            for hhmm, mult in (('09:35', 0.99), ('14:55', 1.01)):
                intraday.append(('000001.XSHE', pd.Timestamp(f"{day.strftime('%Y-%m-%d')} {hhmm}"), c * mult, v / 2.0, c * mult * v / 2.0, f))
        db = tmp_path / f'{name}.duckdb'
        _write_daily_db(
            db,
            pd.DataFrame(daily, columns=['stock_code', 'date', 'open', 'high', 'low', 'close', 'volume', 'money', 'factor', 'paused']),
            intraday_df=pd.DataFrame(intraday, columns=['stock_code', 'date', 'close', 'volume', 'money', 'factor']),
            cal_bounds=('2024-12-01', '2025-01-31'),
        )
        return db

    db_clean, db_tampered = make_db('clean', False), make_db('tampered', True)
    def make_ctx(db_path, end_date, cache_name):
        return SimpleNamespace(
            runtime_config={'duckdb_path': str(db_path), 'start_date': '2024-12-26', 'end_date': end_date, 'cache_dir': str(tmp_path / cache_name)},
            raw_config={'pit_adjustment': {'enabled': True}}, config_path='synthetic.json')

    cutoff = pd.Timestamp('2024-12-31')
    daily_prefix = loader.load_daily_price_panel(make_ctx(db_clean, '2024-12-31', 'c1'), ['close', 'volume'], ['000001.XSHE'])
    for db, cname in ((db_clean, 'c2'), (db_tampered, 'c3')):
        full = loader.load_daily_price_panel(make_ctx(db, '2025-01-06', cname), ['close', 'volume'], ['000001.XSHE'])
        pd.testing.assert_frame_equal(
            full.loc[full['date'] <= cutoff].reset_index(drop=True)[['date', 'code', 'daily_close', 'daily_volume']],
            daily_prefix[['date', 'code', 'daily_close', 'daily_volume']], check_exact=True)

    specs = {'intraday_mean_close': FeatureSpec('intraday_mean_close', 'price_5m', 'close', '5m', 'mean'),
             'intraday_sum_volume': FeatureSpec('intraday_sum_volume', 'price_5m', 'volume', '5m', 'sum')}
    i5_prefix = loader._load_cached_intraday_feature_panel(make_ctx(db_clean, '2024-12-31', 'i1'), specs, ['000001.XSHE'])
    assert len(i5_prefix) == 4
    cutoff_5m = i5_prefix['date'].max()
    assert cutoff_5m == cutoff
    for db, cname in ((db_clean, 'i2'), (db_tampered, 'i3')):
        full_i5 = loader._load_cached_intraday_feature_panel(make_ctx(db, '2025-01-06', cname), specs, ['000001.XSHE'])
        pd.testing.assert_frame_equal(full_i5.loc[full_i5['date'] <= cutoff_5m].reset_index(drop=True), i5_prefix, check_exact=True)


@pytest.mark.parametrize('scale', [0.05, 3.7, 50.0])
def test_symbolic_adjustment_scale_invariance(tmp_path, monkeypatch, scale):
    from factor_mining.symbolic.config import AnalysisContext
    monkeypatch.setattr(loader, 'binding_contract', lambda: {})
    dates = pd.bdate_range('2024-01-02', periods=5)
    def build_panel_for(s, name):
        rows = [(code, day, p * s, p * s, p * s, p * s, (1000.0 + 50.0 * i) / s, p * (1000.0 + 50.0 * i), 1.0)
                for i, day in enumerate(dates) for code, p in (('A', 10.0 + i), ('B', 20.0 + 2 * i))]
        db = tmp_path / f'{name}.duckdb'
        _write_daily_db(db, pd.DataFrame(rows, columns=['stock_code', 'date', 'open', 'high', 'low', 'close', 'volume', 'money', 'factor']), cal_bounds=('2024-01-01', '2024-01-31'))
        ctx = AnalysisContext('synthetic.json', {'pit_adjustment': {'enabled': True}}, {}, {}, {},
                              {'duckdb_path': str(db), 'start_date': '2024-01-02', 'end_date': '2024-01-08', 'code_list': ['A', 'B']})
        return loader.build_training_panel({'features': {'daily_price_fields': ['close', 'volume']}, 'label': {'target_period': 1}}, ctx)

    base, scaled = build_panel_for(1.0, 'base'), build_panel_for(scale, f'scaled_{scale}')
    np.testing.assert_allclose(scaled['label'].to_numpy(), base['label'].to_numpy(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(scaled['label__ret_2_2'].to_numpy(), base['label__ret_2_2'].to_numpy(), rtol=1e-12, atol=1e-12)


def test_build_training_panel_cache_isolates_distinct_calendars(tmp_path, monkeypatch):
    from factor_mining.symbolic.config import AnalysisContext
    from utils.trading_calendar import TradingCalendar
    monkeypatch.setattr(loader, 'binding_contract', lambda: {})
    obs_dates = pd.to_datetime(['2024-01-02', '2024-01-04', '2024-01-05', '2024-01-08'])
    closes = [100.0, 110.0, 120.0, 130.0]
    db = tmp_path / 'cal_cache.duckdb'
    _write_daily_db(db, pd.DataFrame({'stock_code': ['A'] * 4, 'date': obs_dates, 'open': closes, 'high': closes, 'low': closes,
                                      'close': closes, 'volume': [1000.0] * 4, 'money': [c * 1000.0 for c in closes], 'factor': [1.0] * 4}))
    cal_a = TradingCalendar(pd.to_datetime(['2024-01-02', '2024-01-03', '2024-01-04', '2024-01-05', '2024-01-08']), '2024-01-02', '2024-01-08', 'CAL_A')
    cal_b = TradingCalendar(obs_dates, '2024-01-02', '2024-01-08', 'CAL_B')
    cache_dir = tmp_path / 'panel_cache'
    cfg = {'features': {'daily_price_fields': ['close']}, 'label': {'target_period': 1}}
    def make_ctx(cal, use_cache=True):
        rt = {'duckdb_path': str(db), 'start_date': '2024-01-02', 'end_date': '2024-01-08', 'code_list': ['A'], 'trading_calendar': cal}
        if use_cache:
            rt['cache_dir'] = str(cache_dir)
        return AnalysisContext('synthetic.json', {'pit_adjustment': {'enabled': True}}, {}, {}, {}, rt)

    panel_a = loader.build_training_panel(cfg, make_ctx(cal_a), drop_missing_labels=False)
    panel_b = loader.build_training_panel(cfg, make_ctx(cal_b), drop_missing_labels=False)
    panel_b_cold = loader.build_training_panel(cfg, make_ctx(cal_b, use_cache=False), drop_missing_labels=False)
    d0 = pd.Timestamp('2024-01-02')
    assert pd.isna(panel_a.loc[panel_a['date'] == d0, 'label'].item())
    assert panel_a.attrs['trading_calendar'].fingerprint == cal_a.fingerprint
    assert panel_b.loc[panel_b['date'] == d0, 'label'].item() == pytest.approx(120.0 / 110.0 - 1.0)
    assert panel_b.attrs['trading_calendar'].fingerprint == cal_b.fingerprint
    pd.testing.assert_frame_equal(panel_b, panel_b_cold, check_exact=True)
    assert len(list(cache_dir.glob('symbolic_panel_*.pkl'))) == 2
    monkeypatch.setattr(loader, 'load_daily_price_panel', lambda *_a: pytest.fail('expected cache hit'))
    panel_a_warm = loader.build_training_panel(cfg, make_ctx(cal_a), drop_missing_labels=False)
    pd.testing.assert_frame_equal(panel_a_warm, panel_a, check_exact=True)
    assert panel_a_warm.attrs['trading_calendar'].fingerprint == cal_a.fingerprint


def test_build_training_panel_cache_isolates_post_rerank_periods(tmp_path, monkeypatch):
    from factor_mining.symbolic.config import AnalysisContext
    from utils.trading_calendar import TradingCalendar

    monkeypatch.setattr(loader, 'binding_contract', lambda: {})
    dates = pd.bdate_range('2024-01-02', periods=8)
    db = tmp_path / 'rerank_cache.duckdb'
    _write_daily_db(
        db,
        pd.DataFrame({
            'stock_code': ['A'] * len(dates),
            'date': dates,
            'open': [10.0 + i for i in range(len(dates))],
            'high': [10.0 + i for i in range(len(dates))],
            'low': [10.0 + i for i in range(len(dates))],
            'close': [10.0 + i for i in range(len(dates))],
            'volume': [1000.0] * len(dates),
            'money': [(10.0 + i) * 1000.0 for i in range(len(dates))],
            'factor': [1.0] * len(dates),
        }),
    )
    cal = TradingCalendar(dates, dates[0], dates[-1], 'RERANK_CACHE_CAL')
    ctx = AnalysisContext(
        'synthetic.json',
        {'pit_adjustment': {'enabled': True}},
        {},
        {},
        {},
        {
            'duckdb_path': str(db),
            'start_date': '2024-01-02',
            'end_date': '2024-01-11',
            'code_list': ['A'],
            'trading_calendar': cal,
            'cache_dir': str(tmp_path / 'cache'),
        },
    )
    base_cfg = {'features': {'daily_price_fields': ['close']}, 'label': {'target_period': 1}}
    p1_cfg = {**base_cfg, 'post_rerank': {'enabled': True, 'periods': [1, 2]}}
    p2_cfg = {**base_cfg, 'post_rerank': {'enabled': True, 'periods': [1, 2, 5]}}

    p_base = loader.build_training_panel(base_cfg, ctx, drop_missing_labels=False)
    p1 = loader.build_training_panel(p1_cfg, ctx, drop_missing_labels=False)
    p2 = loader.build_training_panel(p2_cfg, ctx, drop_missing_labels=False)
    assert 'rerank_label__ret_2_6' not in p_base.columns
    assert 'rerank_label__ret_2_3' in p1.columns and 'rerank_label__ret_2_6' not in p1.columns
    assert {'rerank_label__ret_2_2', 'rerank_label__ret_2_3', 'rerank_label__ret_2_6'} <= set(p2.columns)
    assert not any(c.startswith('label__') and c != 'label__ret_2_2' for c in p2.columns)
    assert p2.attrs['label_max_horizon'] == 6


def test_build_training_panel_cache_rejects_legacy_without_masks_and_isolates_pool_snapshots(tmp_path, monkeypatch):
    import json
    from factor_mining.symbolic.config import AnalysisContext
    from utils.trading_calendar import TradingCalendar

    monkeypatch.setattr(loader, 'binding_contract', lambda: {})
    assert loader._PIT_CACHE_SEMANTICS.endswith('-causal-pit-v4')
    dates = pd.bdate_range('2024-02-01', periods=5)
    rows = [(c, d, 10.0 + i, 10.0 + i, 10.0 + i, 10.0 + i, 1000.0, (10.0 + i) * 1000.0, 1.0)
            for i, d in enumerate(dates) for c in ('A', 'B')]
    db = tmp_path / 'mask_cache.duckdb'
    _write_daily_db(db, pd.DataFrame(rows, columns=['stock_code', 'date', 'open', 'high', 'low', 'close', 'volume', 'money', 'factor']))
    cal = TradingCalendar(dates, dates[0], dates[-1], 'MASK_CACHE_CAL')
    cache_dir, pool_a, pool_b = tmp_path / 'cache', tmp_path / 'pool_a.json', tmp_path / 'pool_b.json'
    pool_a.write_text(json.dumps({'pools': {'p': {'2024-02-01': ['A', 'B']}}}), encoding='utf-8')
    pool_b.write_text(json.dumps({'pools': {'p': {'2024-02-01': ['A'], '2024-02-05': ['A', 'B']}}}), encoding='utf-8')
    def make_ctx(p):
        return AnalysisContext('synthetic.json', {'pit_adjustment': {'enabled': True}}, {}, {}, {'p': {}}, {
            'duckdb_path': str(db), 'start_date': '2024-02-01', 'end_date': '2024-02-07',
            'trading_calendar': cal, 'cache_dir': str(cache_dir), 'pool_snapshot_path': str(p),
        })
    cfg = {'features': {'daily_price_fields': ['close']}, 'label': {'target_period': 1}}
    ctx_a, ctx_b = make_ctx(pool_a), make_ctx(pool_b)
    path_a = loader._panel_cache_path(cfg, ctx_a, ['A', 'B'], [], calendar_fingerprint=cal.fingerprint)
    assert path_a != loader._panel_cache_path(cfg, ctx_b, ['A', 'B'], [], calendar_fingerprint=cal.fingerprint)

    # Stale Stage-1 cache missing in_pool/label_valid must miss and rebuild.
    path_a.parent.mkdir(parents=True, exist_ok=True)
    stale = pd.DataFrame({'date': [dates[0], dates[0]], 'code': ['A', 'B'], 'label': [0.1, 0.1],
                          'label__ret_1_1': [0.1, 0.1], 'daily_close': [10.0, 10.0]})
    stale.attrs['trading_calendar'] = cal
    stale.to_pickle(path_a)

    rebuilt_a = loader.build_training_panel(cfg, ctx_a)
    assert {'in_pool', 'label_valid'} <= set(rebuilt_a.columns) and len(rebuilt_a) == len(dates) * 2
    assert rebuilt_a['in_pool'].all()
    rebuilt_b = loader.build_training_panel(cfg, ctx_b)
    assert (~rebuilt_b.loc[(rebuilt_b['date'] < pd.Timestamp('2024-02-05')) & (rebuilt_b['code'] == 'B'), 'in_pool']).all()
    assert rebuilt_b.loc[(rebuilt_b['date'] >= pd.Timestamp('2024-02-05')) & (rebuilt_b['code'] == 'B'), 'in_pool'].all()


@pytest.mark.parametrize('bad_kind', ['missing', 'invalid_json', 'missing_pool_name'])
def test_resolve_dynamic_pools_without_snapshot_and_fail_closed_invalid_snapshot(
    bad_kind: str, tmp_path: Path, monkeypatch
) -> None:
    """R4 (CB-4): dynamic pool configs resolve in_pool & cache keys; invalid snapshots fail closed."""
    import json
    from factor_mining.symbolic.config import AnalysisContext
    from utils.dynamic_stock_pool import DynamicStockPoolManager
    from utils.trading_calendar import TradingCalendar

    monkeypatch.setattr(loader, 'binding_contract', lambda: {})
    dates = pd.bdate_range('2024-02-01', periods=6)
    rows = [
        (c, d, 10.0 + i + j, 10.0 + i + j, 10.0 + i + j, 10.0 + i + j, 1000.0, (10.0 + i + j) * 1000.0, 1.0)
        for i, d in enumerate(dates) for j, c in enumerate(('A', 'B'))
    ]
    db = tmp_path / f'dyn_pool_{bad_kind}.duckdb'
    _write_daily_db(db, pd.DataFrame(rows, columns=['stock_code', 'date', 'open', 'high', 'low', 'close', 'volume', 'money', 'factor']))
    cal = TradingCalendar(dates, dates[0], dates[-1], 'R4_CAL')
    cfg = {'features': {'daily_price_fields': ['close']}, 'label': {'target_period': 1}}

    bad_path = tmp_path / f'bad_{bad_kind}.json'
    if bad_kind == 'invalid_json':
        bad_path.write_text('{bad json', encoding='utf-8')
    elif bad_kind == 'missing_pool_name':
        bad_path.write_text(json.dumps({'pools': {'other_pool': {'2024-02-01': ['A']}}}), encoding='utf-8')
    bad_ctx = AnalysisContext(
        'synthetic.json', {'pit_adjustment': {'enabled': True}}, {}, {}, {'p': {}},
        {'duckdb_path': str(db), 'start_date': str(dates[0].date()), 'end_date': str(dates[-1].date()), 'trading_calendar': cal, 'pool_snapshot_path': str(bad_path)},
    )
    exc_type = FileNotFoundError if bad_kind == 'missing' else ValueError
    with pytest.raises(exc_type):
        loader.resolve_universe(bad_ctx)
    with pytest.raises(exc_type):
        loader.build_training_panel(cfg, bad_ctx)

    if bad_kind != 'missing':
        return
    calls = {'n': 0}
    active_pools = {str(dates[0].date()): ['A', 'B'], str(dates[2].date()): ['B'], str(dates[4].date()): ['A', 'B']}
    monkeypatch.setattr(DynamicStockPoolManager, 'get_stock_pools_for_period', lambda *_a, **_kw: (calls.update({'n': calls['n'] + 1}), active_pools)[1])
    dyn_ctx = AnalysisContext(
        'synthetic.json', {'pit_adjustment': {'enabled': True}}, {}, {}, {'p': {'filters': []}},
        {'duckdb_path': str(db), 'start_date': str(dates[0].date()), 'end_date': str(dates[-1].date()), 'trading_calendar': cal, 'cache_dir': str(tmp_path / 'cache')},
    )
    panel = loader.build_training_panel(cfg, dyn_ctx)
    assert calls['n'] == 1
    assert list(panel.loc[panel['code'] == 'A', 'in_pool']) == [True, True, False, False, True, True]
    key_first = loader._panel_cache_path(cfg, dyn_ctx, ['A', 'B'], [], calendar_fingerprint=cal.fingerprint)
    active_pools = {str(dates[0].date()): ['A', 'B'], str(dates[2].date()): ['A'], str(dates[4].date()): ['A', 'B']}
    key_second = loader._panel_cache_path(cfg, dyn_ctx, ['A', 'B'], [], calendar_fingerprint=cal.fingerprint)
    assert key_first != key_second


def test_build_training_panel_cache_misses_legacy_v3_and_rebuilds_v4(tmp_path, monkeypatch):
    """C3: legacy v3 (label__ret_1_1) cache misses and rebuilds under v4 (label__ret_2_2)."""
    from factor_mining.symbolic.config import AnalysisContext
    from utils.trading_calendar import TradingCalendar

    monkeypatch.setattr(loader, 'binding_contract', lambda: {})
    dates = pd.bdate_range('2024-03-01', periods=4)
    closes = [10.0, 20.0, 30.0, 45.0]
    db = tmp_path / 'v3_to_v4.duckdb'
    _write_daily_db(
        db,
        pd.DataFrame({
            'stock_code': ['A'] * 4, 'date': dates,
            'open': closes, 'high': closes, 'low': closes, 'close': closes,
            'volume': [1000.0] * 4, 'money': [c * 1000.0 for c in closes], 'factor': [1.0] * 4,
        }),
    )
    cal = TradingCalendar(dates, dates[0], dates[-1], 'V3_TO_V4_CAL')
    cache_dir = tmp_path / 'cache'
    ctx = AnalysisContext(
        'synthetic.json', {'pit_adjustment': {'enabled': True}}, {}, {}, {},
        {'duckdb_path': str(db), 'start_date': str(dates[0].date()), 'end_date': str(dates[-1].date()),
         'code_list': ['A'], 'trading_calendar': cal, 'cache_dir': str(cache_dir)},
    )
    cfg = {'features': {'daily_price_fields': ['close']}, 'label': {'target_period': 1}}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(loader, '_PIT_CACHE_SEMANTICS', f'{loader.MONEY_NORMALIZATION_VERSION}-causal-pit-v3')
        v3_path = loader._panel_cache_path(cfg, ctx, ['A'], [], calendar_fingerprint=cal.fingerprint)
    v4_path = loader._panel_cache_path(cfg, ctx, ['A'], [], calendar_fingerprint=cal.fingerprint)
    assert v4_path != v3_path
    v3_path.parent.mkdir(parents=True, exist_ok=True)
    stale_v3 = pd.DataFrame({
        'date': dates, 'code': ['A'] * 4, 'label': [1.0, 0.5, 0.5, np.nan],
        'in_pool': [True] * 4, 'label_valid': [True, True, True, False],
        'label__ret_1_1': [1.0, 0.5, 0.5, np.nan], 'daily_close': closes,
    })
    stale_v3.attrs['trading_calendar'] = cal
    stale_v3.to_pickle(v3_path)
    stale_bytes = v3_path.read_bytes()

    rebuilt = loader.build_training_panel(cfg, ctx)
    assert 'label__ret_2_2' in rebuilt.columns and 'label__ret_1_1' not in rebuilt.columns
    assert rebuilt.attrs['label_targets'] == [{'name': 'ret_2_2', 'start': 2, 'end': 2}]
    assert rebuilt.loc[rebuilt['date'] == dates[0], 'label__ret_2_2'].item() == pytest.approx(30.0 / 20.0 - 1.0)
    assert rebuilt.loc[rebuilt['date'] == dates[1], 'label__ret_2_2'].item() == pytest.approx(45.0 / 30.0 - 1.0)
    assert pd.isna(rebuilt.loc[rebuilt['date'] == dates[2], 'label__ret_2_2'].item())
    assert v4_path.exists() and v3_path.read_bytes() == stale_bytes
