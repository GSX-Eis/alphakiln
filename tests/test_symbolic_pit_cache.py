"""PIT-derived cache identities and mixed cache hits use the same money values."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from factor_mining.symbolic import data_loader as loader
from factor_mining.symbolic.expression import ExpressionNode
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
    assert loader._PIT_CACHE_SEMANTICS.endswith('-causal-pit-v5')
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


@pytest.mark.parametrize(
    ('kind', 'expr_builder', 'should_pass'),
    [
        (
            'i7_ratio',
            lambda: ExpressionNode(
                kind='operator',
                value='div',
                children=(
                    ExpressionNode(
                        kind='operator',
                        value='ts_mean',
                        children=(
                            ExpressionNode(kind='feature', value='daily_close'),
                            ExpressionNode(kind='window', value=3),
                        ),
                    ),
                    ExpressionNode(kind='feature', value='daily_close'),
                ),
            ),
            True,
        ),
        (
            'i7_money_ratio',
            lambda: ExpressionNode(
                kind='operator',
                value='div',
                children=(
                    ExpressionNode(kind='feature', value='daily_money'),
                    ExpressionNode(
                        kind='operator',
                        value='ts_mean',
                        children=(
                            ExpressionNode(kind='feature', value='daily_money'),
                            ExpressionNode(kind='window', value=3),
                        ),
                    ),
                ),
            ),
            True,
        ),
        (
            'non_i7_level_diff',
            lambda: ExpressionNode(
                kind='operator',
                value='sub',
                children=(
                    ExpressionNode(kind='feature', value='daily_close'),
                    ExpressionNode(
                        kind='operator',
                        value='ts_mean',
                        children=(
                            ExpressionNode(kind='feature', value='daily_close'),
                            ExpressionNode(kind='window', value=3),
                        ),
                    ),
                ),
            ),
            False,
        ),
        (
            'non_i7_cs_rank_price',
            lambda: ExpressionNode(
                kind='operator',
                value='cs_rank',
                children=(ExpressionNode(kind='feature', value='daily_close'),),
            ),
            False,
        ),
    ],
)
def test_symbolic_pit_guardrail_distinguishes_i7_from_non_i7(kind, expr_builder, should_pass):
    """CE-1 (I7 + I5): guardrail passes I7 and rejects non-I7 drift vs per-day true PIT."""
    expr = expr_builder()
    dates = pd.bdate_range('2024-06-03', periods=8)
    rows = []
    for i, day in enumerate(dates):
        # Stock A splits 2-for-1 on day 4 (factor 1.0 -> 2.0); Stock B has steady factor 1.5.
        f_a = 1.0 if i < 4 else 2.0
        p_a = (20.0 + 0.7 * i) if i < 4 else (10.0 + 0.35 * i)
        v_a = (1000.0 + 20.0 * i) * f_a
        rows.append(('A', day, p_a, p_a, p_a, p_a, v_a, p_a * v_a, f_a))
        p_b = 15.0 + 0.4 * ((-1) ** i) + 0.2 * i
        v_b = 1500.0 + 30.0 * i
        rows.append(('B', day, p_b, p_b, p_b, p_b, v_b, p_b * v_b, 1.5))

    raw_panel = pd.DataFrame(
        rows,
        columns=['code', 'date', 'open', 'high', 'low', 'close', 'volume', 'money', 'factor'],
    )
    scales = {'A': 0.37, 'B': 4.15}
    report = loader.verify_symbolic_pit_scale_invariance(
        expr, raw_panel, stock_scales=scales, raise_on_failure=False
    )
    if should_pass:
        assert report['passed'] is True
        assert report['scale_invariant'] is True
        assert report['true_pit_parity'] is True
        assert loader.verify_symbolic_pit_scale_invariance(expr, raw_panel, stock_scales=scales)['passed'] is True
    else:
        assert report['passed'] is False
        assert (not report['scale_invariant']) or (not report['true_pit_parity'])
        with pytest.raises(loader.SymbolicPITDriftError, match='not I7-invariant'):
            loader.verify_symbolic_pit_scale_invariance(expr, raw_panel, stock_scales=scales)


@pytest.mark.parametrize(
    ('pit_cfg', 'expected_scale'),
    [
        ({'enabled': True}, 'forward_factor'),
        ({'enabled': True, 'mode': 'forward_factor'}, 'forward_factor'),
        ({'enabled': False}, 'raw'),
        ({'enabled': False, 'mode': 'raw'}, 'raw'),
        ({'enabled': True, 'mode': 'backward_pit'}, None),
        ({'enabled': True, 'mode': 'pit_factor_end'}, None),
        ({'enabled': True, 'mode': 'unknown_mode'}, None),
        ({'enabled': False, 'mode': 'forward_factor'}, None),
        ({'enabled': True, 'mode': 123}, None),
    ],
)
def test_symbolic_loader_explicit_pit_mode_validation_and_price_scale(
    tmp_path, monkeypatch, pit_cfg, expected_scale
):
    """CE-2: reject backward_pit/invalid modes fail-closed; tag valid PriceScale."""
    from factor_mining.symbolic.config import AnalysisContext
    from utils.price_adjustment import PriceScale, resolve_price_scale

    monkeypatch.setattr(loader, 'binding_contract', lambda: {})
    dates = pd.bdate_range('2024-04-01', periods=4)
    daily_df = pd.DataFrame(
        [
            ('A', day, 10.0 + i, 10.0 + i, 10.0 + i, 10.0 + i, 1000.0, (10.0 + i) * 1000.0, 1.0)
            for i, day in enumerate(dates)
        ],
        columns=['stock_code', 'date', 'open', 'high', 'low', 'close', 'volume', 'money', 'factor'],
    )
    intraday_df = pd.DataFrame(
        [
            ('A', pd.Timestamp(f"{day.strftime('%Y-%m-%d')} 14:55"), 10.0 + i, 500.0, (10.0 + i) * 500.0, 1.0)
            for i, day in enumerate(dates)
        ],
        columns=['stock_code', 'date', 'close', 'volume', 'money', 'factor'],
    )
    db = tmp_path / 'pit_mode.duckdb'
    _write_daily_db(db, daily_df, intraday_df=intraday_df, cal_bounds=('2024-04-01', '2024-04-30'))
    ctx = AnalysisContext(
        'synthetic.json',
        {'pit_adjustment': pit_cfg},
        {},
        {},
        {},
        {
            'duckdb_path': str(db),
            'start_date': str(dates[0].date()),
            'end_date': str(dates[-1].date()),
            'code_list': ['A'],
        },
    )
    if expected_scale is None:
        with pytest.raises(ValueError, match='pit_adjustment'):
            loader.load_daily_price_panel(ctx, ['close'], ['A'])
        with pytest.raises(ValueError, match='pit_adjustment'):
            loader.load_intraday_5m_panel(ctx, ['close'], ['A'])
        with pytest.raises(ValueError, match='pit_adjustment'):
            loader.build_training_panel(
                {'features': {'daily_price_fields': ['close']}, 'label': {'target_period': 1}},
                ctx,
            )
        return

    scale_enum = PriceScale(expected_scale)
    daily_panel = loader.load_daily_price_panel(ctx, ['close'], ['A'])
    intraday_panel = loader.load_intraday_5m_panel(ctx, ['close'], ['A'])
    train_panel = loader.build_training_panel(
        {'features': {'daily_price_fields': ['close']}, 'label': {'target_period': 1}},
        ctx,
    )
    assert resolve_price_scale(daily_panel) is scale_enum
    assert resolve_price_scale(intraday_panel) is scale_enum
    assert resolve_price_scale(train_panel) is scale_enum


def test_symbolic_panel_cache_isolates_v4_semantics_and_pit_toggle(tmp_path, monkeypatch):
    """CE-3: v5 cache key isolates legacy v4 caches and pit_adjustment toggles."""
    from factor_mining.symbolic.config import AnalysisContext
    from utils.trading_calendar import TradingCalendar

    monkeypatch.setattr(loader, 'binding_contract', lambda: {})
    dates = pd.bdate_range('2024-05-06', periods=3)
    cal = TradingCalendar(dates, dates[0], dates[-1], 'V5_CACHE_CAL')
    cfg = {'features': {'daily_price_fields': ['close']}, 'label': {'target_period': 1}}
    ctx_on = AnalysisContext(
        'synthetic.json',
        {'pit_adjustment': {'enabled': True}},
        {},
        {},
        {},
        {'start_date': str(dates[0].date()), 'end_date': str(dates[-1].date()), 'cache_dir': str(tmp_path)},
    )
    ctx_off = AnalysisContext(
        'synthetic.json',
        {'pit_adjustment': {'enabled': False}},
        {},
        {},
        {},
        {'start_date': str(dates[0].date()), 'end_date': str(dates[-1].date()), 'cache_dir': str(tmp_path)},
    )
    v5_on = loader._panel_cache_path(cfg, ctx_on, ['A'], [], calendar_fingerprint=cal.fingerprint)
    v5_off = loader._panel_cache_path(cfg, ctx_off, ['A'], [], calendar_fingerprint=cal.fingerprint)
    assert v5_on != v5_off
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(loader, '_PIT_CACHE_SEMANTICS', f'{loader.MONEY_NORMALIZATION_VERSION}-causal-pit-v4')
        v4_on = loader._panel_cache_path(cfg, ctx_on, ['A'], [], calendar_fingerprint=cal.fingerprint)
    assert v5_on != v4_on


def test_symbolic_guardrail_rejects_unverified_intraday_price():
    """B2: pre-aggregated intraday_mean_close without raw_5m_panel must fail closed."""
    dates = pd.bdate_range('2024-06-03', periods=4)
    raw_panel = pd.DataFrame(
        [
            {
                'code': c,
                'date': d,
                'daily_close': 10.0,
                'volume': 100.0,
                'money': 1000.0,
                'factor': 1.0,
                'intraday_mean_close': 10.0,
            }
            for d in dates
            for c in ('A', 'B')
        ]
    )
    expr = ExpressionNode(
        kind='operator',
        value='cs_rank',
        children=(ExpressionNode(kind='feature', value='intraday_mean_close'),),
    )
    with pytest.raises(ValueError, match='unverified or unsupported'):
        loader.verify_symbolic_pit_scale_invariance(
            expr, raw_panel, stock_scales={'A': 0.5, 'B': 2.0}
        )


@pytest.mark.parametrize(
    ('kind', 'expr_builder', 'should_pass'),
    [
        (
            'non_i7_intraday_cs_rank',
            lambda: ExpressionNode(
                kind='operator',
                value='cs_rank',
                children=(ExpressionNode(kind='feature', value='intraday_mean_close'),),
            ),
            False,
        ),
        (
            'i7_intraday_daily_ratio',
            lambda: ExpressionNode(
                kind='operator',
                value='div',
                children=(
                    ExpressionNode(kind='feature', value='intraday_mean_close'),
                    ExpressionNode(kind='feature', value='daily_close'),
                ),
            ),
            True,
        ),
    ],
)
def test_symbolic_pit_guardrail_reaggregates_raw_5m_intraday_features(
    kind, expr_builder, should_pass
):
    """B2: raw_5m_panel + intraday_specs re-aggregates intraday_* across PIT paths."""
    from factor_mining.symbolic.feature_space import build_intraday_aggregator_specs

    dates = pd.bdate_range('2024-06-03', periods=4)
    daily_rows, bars_5m = [], []
    for i, day in enumerate(dates):
        for code, f_val, base in (('A', 1.0 if i < 2 else 2.0, 20.0), ('B', 1.5, 10.0)):
            c = (base + i) / f_val
            v = 1000.0 * f_val
            daily_rows.append(
                {'code': code, 'date': day, 'close': c, 'volume': v, 'money': c * v, 'factor': f_val}
            )
            for hhmm, mult in (('09:35', 0.99), ('14:55', 1.01)):
                p = c * mult
                bars_5m.append(
                    {
                        'code': code,
                        'date': pd.Timestamp(f"{day.strftime('%Y-%m-%d')} {hhmm}"),
                        'close': p,
                        'volume': v * 0.5,
                        'money': p * v * 0.5,
                        'factor': f_val,
                    }
                )
    raw_daily = pd.DataFrame(daily_rows)
    raw_5m = pd.DataFrame(bars_5m)
    specs = {s.name: s for s in build_intraday_aggregator_specs(['close'], ('mean',))}
    expr = expr_builder()
    if should_pass:
        report = loader.verify_symbolic_pit_scale_invariance(
            expr,
            raw_daily,
            stock_scales={'A': 1.0, 'B': 3.0},
            raw_5m_panel=raw_5m,
            intraday_specs=specs,
        )
        assert report['passed'] is True
        assert report['scale_invariant'] is True
        assert report['true_pit_parity'] is True
    else:
        with pytest.raises(loader.SymbolicPITDriftError, match='not I7-invariant'):
            loader.verify_symbolic_pit_scale_invariance(
                expr,
                raw_daily,
                stock_scales={'A': 1.0, 'B': 3.0},
                raw_5m_panel=raw_5m,
                intraday_specs=specs,
            )


def test_symbolic_promotion_entry_points_enforce_i7_guardrail(tmp_path, monkeypatch):
    """B1: real pipeline, materialize_rerank_candidate, rerank, and realize block non-I7."""
    import hashlib
    import json
    from types import SimpleNamespace

    from factor_mining.symbolic import pipeline as sym_pipe
    from factor_mining.symbolic import quanta_alpha as qa
    from factor_mining.symbolic.search_base import SearchCandidate, SearchResult
    from factor_mining.symbolic.config import AnalysisContext
    from factor_mining.symbolic.expression import serialize_expression
    from factor_mining.symbolic.feature_space import build_feature_space
    from factor_mining.symbolic.reranker.pipeline import run_post_rerank
    from utils.trading_calendar import TradingCalendar

    non_i7 = ExpressionNode(
        kind='operator',
        value='sub',
        children=(
            ExpressionNode(kind='feature', value='daily_close'),
            ExpressionNode(
                kind='operator',
                value='ts_mean',
                children=(
                    ExpressionNode(kind='feature', value='daily_close'),
                    ExpressionNode(kind='window', value=2),
                ),
            ),
        ),
    )
    i7_expr = ExpressionNode(
        kind='operator',
        value='div',
        children=(
            ExpressionNode(kind='feature', value='daily_close'),
            ExpressionNode(
                kind='operator',
                value='ts_mean',
                children=(
                    ExpressionNode(kind='feature', value='daily_close'),
                    ExpressionNode(kind='window', value=2),
                ),
            ),
        ),
    )
    dates = pd.bdate_range('2023-01-03', periods=20)
    stocks = ('a', 'b', 'c', 'd', 'e', 'f')
    panel = pd.DataFrame(
        [
            {
                'date': d,
                'code': c,
                'daily_close': 10.0 + (di + 1) * (0.2 + 0.5 * ci) + 0.3 * ((di + ci) % 3),
                'daily_volume': 100.0 + (di + 1) * (2.0 + 0.4 * ci) + 3.0 * ((di + 2 * ci) % 3),
                'label': 0.01 * (ci - 2.5),
                'label__ret_1_1': 0.01 * (ci - 2.5),
                'label__ret_2_2': 0.01 * (ci - 2.5),
                'rerank_label__ret_2_2': 0.01 * (ci - 2.5),
                'in_pool': True,
                'label_valid': True,
            }
            for di, d in enumerate(dates)
            for ci, c in enumerate(stocks)
        ]
    )
    panel.attrs['trading_calendar'] = TradingCalendar(dates, dates[0], dates[-1], 'NERE1842_B1')
    analysis_p = tmp_path / 'analysis.json'
    analysis_p.write_text(
        json.dumps(
            {
                'start_date': str(dates[0].date()),
                'end_date': str(dates[-1].date()),
                'duckdb_path': str(tmp_path / 'missing.duckdb'),
            }
        ),
        encoding='utf-8',
    )
    novelty_p = tmp_path / 'novelty.json'
    novelty_p.write_text(json.dumps({'existing_expression_hashes': []}), encoding='utf-8')
    base_cfg = {
        'analysis_config': str(analysis_p),
        'search': {
            'backend': 'random_v0',
            'n_candidates': 2,
            'max_depth': 2,
            'seed': 1,
            'train_ratio': 0.5,
            'embargo_days': 2,
            'holdout_embargo_days': 2,
            'holdout_start_date': str(dates[-3].date()),
        },
        'features': {'daily_price_fields': ['close', 'volume'], 'operators': ['div', 'sub', 'ts_mean'], 'windows': [2]},
        'label': {'targets': [{'name': 'ret_1_1', 'start': 1, 'end': 1}]},
        'objective': {'primary': 'rank_ic_stability'},
        'post_rerank': {'enabled': False},
        'output': {'run_dir': str(tmp_path / 'runs'), 'factor_dir': str(tmp_path / 'factors')},
    }
    monkeypatch.setattr(sym_pipe, 'run_data_preflight', lambda *a, **k: {'checks': []})
    monkeypatch.setattr(sym_pipe, 'build_training_panel', lambda *a, **k: panel.copy())

    for tag, cand_expr, expect_ok in (('non_i7', non_i7, False), ('i7', i7_expr, True)):
        cfg_p = tmp_path / f'mining_{tag}.json'
        cfg_p.write_text(json.dumps(base_cfg), encoding='utf-8')
        cand = SearchCandidate(cand_expr, {'rank_ic': 0.2}, {'rank_ic': 0.2}, 0.2, 3)
        monkeypatch.setattr(
            sym_pipe,
            '_build_search_backend',
            lambda *a, _c=cand, **k: SimpleNamespace(
                search=lambda *sa, **sk: SearchResult(best=_c, hall_of_fame=[_c], metadata={})
            ),
        )
        run_id = f'run_{tag}'
        summary = sym_pipe.run_symbolic_mining_pipeline(
            str(cfg_p), run_id=run_id, skip_validation=True, novelty_context_path=str(novelty_p)
        )
        assert summary['ok'] is expect_ok
        assert summary['pit_guardrail']['passed'] is expect_ok
        assert Path(tmp_path / 'factors' / f'symbolic_mined_factor_{run_id}.py').exists() is expect_ok
        if not expect_ok:
            assert summary['failure_reason'] == 'pit_scale_invariance_failed'

    # Exercise materialize_rerank_candidate directly on a persisted non-I7 rerank artifact.
    rerank_run = tmp_path / 'runs' / 'rerank_direct'
    rerank_run.mkdir(parents=True)
    (rerank_run / 'rerank_summary.json').write_text(
        json.dumps(
            {
                'candidates': [
                    {
                        'rank': 1,
                        'candidate': {
                            'expression_ast': serialize_expression(non_i7),
                            'train_metrics': {'rank_ic': 0.2},
                            'valid_metrics': {'rank_ic': 0.2},
                            'score': 0.2,
                            'complexity': 3,
                        },
                    }
                ]
            }
        ),
        encoding='utf-8',
    )
    with pytest.raises(loader.SymbolicPITDriftError, match='not I7-invariant'):
        sym_pipe.materialize_rerank_candidate(
            str(tmp_path / 'mining_non_i7.json'), run_id='rerank_direct', rank=1
        )

    # Exercise run_post_rerank: non-I7 rejected, I7 accepted under dual gate.
    fs = build_feature_space(base_cfg)
    rerank_ctx = AnalysisContext(
        config_path=str(analysis_p),
        raw_config={},
        database_config={},
        analysis_config={},
        pool_configs={},
        runtime_config={'start_date': str(dates[0].date()), 'end_date': str(dates[-1].date())},
    )
    rerank_cfg = {
        **base_cfg,
        'post_rerank': {
            'enabled': True,
            'top_k': 2,
            'periods': [1],
            'min_rank_ic_mean': -1.0,
            'min_long_short_return_mean': -1.0,
            'min_long_short_return_win_rate': 0.0,
            'required': True,
        },
    }
    monkeypatch.setattr(
        'factor_mining.symbolic.reranker.pipeline.import_smoke_check',
        lambda fp: {'ok': True, 'classes': ['CandidateFactor']},
    )
    monkeypatch.setattr(
        'factor_mining.symbolic.reranker.pipeline.run_analysis_smoke',
        lambda fp, cfg, timeout_sec=None: {'ok': True},
    )
    tr_panel = panel[panel['date'] <= dates[7]].copy()
    va_panel = panel[panel['date'] > dates[7]].copy()
    sr_non = SearchResult(best=SearchCandidate(non_i7, {'rank_ic': 0.2}, {'rank_ic': 0.2}, 0.2, 3), hall_of_fame=[SearchCandidate(non_i7, {'rank_ic': 0.2}, {'rank_ic': 0.2}, 0.2, 3)], metadata={})
    res_non = run_post_rerank(
        sr_non, tr_panel, va_panel, fs, rerank_cfg, rerank_ctx, str(analysis_p), tmp_path / 'rr_non', tmp_path / 'rr_f_non', 'rr_non', str(novelty_p)
    )
    assert res_non.dual_gate_passed is False
    assert 'pit_scale_invariance_failed' in res_non.summary['candidates'][0]['warnings']
    sr_i7 = SearchResult(best=SearchCandidate(i7_expr, {'rank_ic': 0.2}, {'rank_ic': 0.2}, 0.2, 3), hall_of_fame=[SearchCandidate(i7_expr, {'rank_ic': 0.2}, {'rank_ic': 0.2}, 0.2, 3)], metadata={})
    res_i7 = run_post_rerank(
        sr_i7, tr_panel, va_panel, fs, rerank_cfg, rerank_ctx, str(analysis_p), tmp_path / 'rr_i7', tmp_path / 'rr_f_i7', 'rr_i7', str(novelty_p)
    )
    assert res_i7.dual_gate_passed is True
    assert res_i7.selected_factor_path is not None and res_i7.selected_factor_path.exists()

    # Exercise quanta_alpha.realize_proposals: non-I7 excluded from eligible & selected_proposal_ids, I7 selected.
    i7_vol_expr = ExpressionNode(
        kind='operator',
        value='div',
        children=(
            ExpressionNode(kind='feature', value='daily_volume'),
            ExpressionNode(
                kind='operator',
                value='ts_mean',
                children=(
                    ExpressionNode(kind='feature', value='daily_volume'),
                    ExpressionNode(kind='window', value=2),
                ),
            ),
        ),
    )
    qa_panel = panel.assign(daily_close=panel['daily_close'] + panel['label'] * 100.0)
    qa_panel.attrs = {}
    qa_panel_p = tmp_path / 'qa_panel.pkl'
    qa_panel.to_pickle(qa_panel_p)
    monkeypatch.setattr(
        qa,
        '_resolve_split_calendar_for_realize',
        lambda *a, **k: TradingCalendar(dates, dates[0], dates[-1], 'NERE1842_QA'),
    )
    qa_snap = tmp_path / 'qa_snap.json'
    qa_snap.write_text(json.dumps({'pools': {'wind_micro': {str(dates[0].date()): list(stocks)}}}), encoding='utf-8')
    qa_analysis = tmp_path / 'qa_analysis.json'
    qa_analysis.write_text(
        json.dumps(
            {
                'dynamic_pools': {'wind_micro': {'enabled': True}},
                'analysis_period': {'start_date': str(dates[0].date()), 'end_date': str(dates[-1].date())},
                'analysis_settings': {
                    'factor_history_start_date': str(dates[0].date()),
                    'pool_snapshot_path': str(qa_snap),
                    'pool_snapshot_read_only': True,
                    'pool_snapshot_sha256': hashlib.sha256(qa_snap.read_bytes()).hexdigest(),
                },
            }
        ),
        encoding='utf-8',
    )

    def _qa_prop(pid: str, expr: ExpressionNode) -> dict:
        ast = serialize_expression(expr)
        h = lambda v: hashlib.sha256(json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()
        return {
            'proposal_id': pid,
            'trajectory_id': 't1',
            'hypothesis': f'h {pid}',
            'semantic_description': f's {pid}',
            'expression': ast,
            'expression_hash': h(ast),
            'consistency_report': {
                'reviewer': 'test',
                'severity': 'pass',
                'hypothesis_hash': h(f'h {pid}'),
                'semantic_hash': h(f's {pid}'),
                'expression_hash': h(ast),
                'rewrite_count': 0,
            },
        }

    qa_in = tmp_path / 'qa_in.json'
    qa_out = tmp_path / 'qa_out.json'
    qa_in.write_text(
        json.dumps(
            {
                'profile': 'paper_v3_parity',
                'top_k': 3,
                'analysis_config': str(qa_analysis),
                'production_analysis_config': str(qa_analysis),
                'data_snapshot_hash': 'd' * 64,
                'research_start': str(dates[0].date()),
                'symbolic_config': {
                    'search': {'dsl': 'full_alpha', 'windows': [2, 5], 'embargo_days': 2, 'constants': {'enabled': True, 'values': [-1, 0.5, 1, 2]}},
                    'features': {'daily_price_fields': ['close', 'volume'], 'intraday_5m_fields': [], 'factor_data_fields': []},
                    'label': {'targets': [{'name': 'ret_2_2', 'start': 2, 'end': 2}]},
                    'objective': {'primary': 'rank_ic_stability'},
                    'output': {},
                },
                'panel_path': str(qa_panel_p),
                'windows': {
                    'train': {'start': str(dates[0].date()), 'end': str(dates[9].date()), 'sample_dates': 2},
                    'validation': {'start': str(dates[13].date()), 'end': str(dates[-1].date()), 'sample_dates': 2},
                },
                'proposals': [
                    _qa_prop('bad_non_i7', non_i7),
                    _qa_prop('good_i7_price', i7_expr),
                    _qa_prop('good_i7_vol', i7_vol_expr),
                ],
                'output_dir': str(tmp_path / 'qa_compiled'),
            }
        ),
        encoding='utf-8',
    )
    qa_res = qa.realize_proposals(qa_in, qa_out)
    rows_by_id = {r['proposal_id']: r for r in qa_res['proposals']}
    assert rows_by_id['bad_non_i7']['eligible'] is False
    assert rows_by_id['bad_non_i7']['pit_guardrail']['passed'] is False
    assert 'pit_scale_invariance_failed' in rows_by_id['bad_non_i7']['fast_gate']['reasons']
    assert 'bad_non_i7' not in qa_res['selected_proposal_ids']
    assert rows_by_id['good_i7_price']['eligible'] is True
    assert 'good_i7_price' in qa_res['selected_proposal_ids']


def test_promotion_rejects_saturated_synthetic_false_positive():
    """B1-a: static dimensional proof blocks saturated/threshold false positives."""
    op = lambda name, *ch: ExpressionNode(kind='operator', value=name, children=ch)
    close, open_f = ExpressionNode('feature', 'daily_close'), ExpressionNode('feature', 'daily_open')
    const2, w1, w3, w5 = ExpressionNode('constant', 2.0), ExpressionNode('window', 1), ExpressionNode('window', 3), ExpressionNode('window', 5)
    raw = pd.DataFrame({'date': pd.to_datetime(['2024-01-02', '2024-01-03']), 'code': ['A', 'A'], 'close': [1.5, 0.9], 'factor': [1.0, 2.0]})
    clip_close = op('clip', close, const2)
    assert loader.verify_symbolic_pit_scale_invariance(clip_close, raw, stock_scales={'A': 0.37}, raise_on_failure=False)['passed'] is False
    panel = loader.adjust_prices_by_factor(raw, require_factor=True).assign(daily_close=lambda d: d.close)
    res_clip = loader.verify_symbolic_candidate_pit_guardrail(clip_close, panel=panel, raise_on_failure=False)
    assert res_clip['passed'] is False and res_clip['static_proof']['proven'] is False
    res_gt = loader.verify_symbolic_candidate_pit_guardrail(op('gt', close, const2), panel=panel, raise_on_failure=False)
    assert res_gt['passed'] is False and res_gt['static_proof']['proven'] is False
    for i7_node in (
        op('clip', op('ts_zscore', close, w5), const2),
        op('log', op('div', close, op('delay', close, w5))),
        op('div', op('ts_beta', close, op('pct_change', open_f, w1), w3), close),
    ):
        res_ok = loader.verify_symbolic_candidate_pit_guardrail(i7_node, panel=panel, raise_on_failure=True)
        assert res_ok['passed'] is True and res_ok['static_proof']['proven'] is True


def test_promotion_rejects_nonhomogeneous_log_floor():
    """B1-a: narrowed whitelist rejects log_shift, nonzero-dim beta, vwap/vol_imb, and ts_skew."""
    op = lambda name, *ch: ExpressionNode('operator', name, children=ch)
    c, o = ExpressionNode('feature', 'daily_close'), ExpressionNode('feature', 'daily_open')
    e = op('sub', op('log', op('sub', c, o)), op('log', c))
    raw = pd.DataFrame({'date': pd.bdate_range('2024-01-02', periods=2), 'code': 'A', 'open': [10.0, 10.0], 'close': [10.0, 11.0], 'factor': 2.0})
    actual = loader.verify_symbolic_pit_scale_invariance(e, raw, stock_scales={'A': 0.37}, raise_on_failure=False)
    assert not actual['scale_invariant'] and not actual['true_pit_parity']
    panel = loader.adjust_prices_by_factor(raw, require_factor=True)
    for bad_node in (
        e,
        op('ts_beta', c, o, ExpressionNode('window', 2)),
        op('ts_residual', c, o, ExpressionNode('window', 2)),
        ExpressionNode('feature', 'intraday_vwap_close'),
        ExpressionNode('feature', 'intraday_volume_imbalance_volume'),
        op('ts_skew', c, ExpressionNode('window', 5)),
    ):
        report = loader.verify_symbolic_candidate_pit_guardrail(bad_node, panel=panel, raise_on_failure=False)
        assert report['passed'] is False and report['static_proof']['proven'] is False


def test_promotion_raw_tag_is_not_explicit_pit_disable():
    """B1-b: panel PriceScale tags cannot silently waive or mask config conflicts."""
    e = ExpressionNode(kind='feature', value='daily_close')
    for bad_scale in (loader.PriceScale.RAW, loader.PriceScale.BACKWARD_PIT):
        panel = pd.DataFrame({'date': [pd.Timestamp('2024-01-02')], 'code': ['A'], 'daily_close': [10.0]})
        loader.tag_price_scale(panel, bad_scale)
        with pytest.raises(ValueError):
            loader.verify_symbolic_candidate_pit_guardrail(e, panel=panel)
    panel_raw = pd.DataFrame({'date': [pd.Timestamp('2024-01-02')], 'code': ['A'], 'daily_close': [10.0]})
    loader.tag_price_scale(panel_raw, loader.PriceScale.RAW)
    ok = loader.verify_symbolic_candidate_pit_guardrail(e, config={'pit_adjustment': {'enabled': False}}, panel=panel_raw)
    assert ok['passed'] is True and ok['reason'] == 'pit_disabled_raw'


def test_promotion_rejects_incomplete_raw_5m():
    """B2: raw_5m_panel missing spec.field or spec.dependencies must fail closed."""
    from factor_mining.symbolic.feature_space import build_intraday_aggregator_specs

    dates = pd.to_datetime(['2024-01-02', '2024-01-03'])
    ts = pd.to_datetime(['2024-01-02 09:35', '2024-01-03 09:35'])
    mean_raw = pd.DataFrame({'date': dates, 'code': ['A', 'A'], 'close': [10.0, 5.0], 'factor': [1.0, 2.0], 'intraday_mean_close': [10.0, 5.0]})
    mean_bars = pd.DataFrame({'date': ts, 'code': ['A', 'A'], 'volume': [100.0, 200.0], 'factor': [1.0, 2.0]})
    mean_specs = {'intraday_mean_close': FeatureSpec('intraday_mean_close', 'price_5m', 'close', '5m', 'mean')}
    with pytest.raises(ValueError, match='missing required columns'):
        loader.verify_symbolic_pit_scale_invariance(
            ExpressionNode(kind='feature', value='intraday_mean_close'), mean_raw, raw_5m_panel=mean_bars, intraday_specs=mean_specs, stock_scales={'A': 3.0}
        )
    vwap_specs = {s.name: s for s in build_intraday_aggregator_specs(['close'], ('vwap',))}
    vwap_raw = mean_raw.drop(columns=['intraday_mean_close']).assign(intraday_vwap_close=[10.0, 5.0])
    vwap_bars = pd.DataFrame({'date': ts, 'code': ['A', 'A'], 'close': [10.0, 5.0], 'factor': [1.0, 2.0]})
    with pytest.raises(ValueError, match='missing required columns'):
        loader.verify_symbolic_pit_scale_invariance(
            ExpressionNode(kind='feature', value='intraday_vwap_close'), vwap_raw, raw_5m_panel=vwap_bars, intraday_specs=vwap_specs, stock_scales={'A': 3.0}
        )


