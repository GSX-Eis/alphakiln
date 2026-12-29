"""hand-computable timing, scheduling and purged validation contracts."""
import logging
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from factor_synthesis.factor_composer import FactorComposer, SynthesisConfig
from factor_synthesis.composite_factor_base import CompositeFactorBase


def fixture(method='ridge', **changes):
    dates = changes.pop('dates', None)
    cfg = dict(method=method, training_window=4, min_observations=2,
               update_frequency=1, outlier_threshold=0, scaler_type='none',
               ridge_cv_folds=2, ridge_n_alphas=1, lasso_cv_folds=2,
               lasso_n_alphas=1, lgb_n_jobs=1, lgb_min_child_samples=1)
    cfg.update(changes)
    if dates is None:
        dates = pd.DatetimeIndex(['2024-01-04','2024-01-05','2024-01-08',
                                  '2024-01-10','2024-01-11','2024-01-15','2024-01-16'])
    x = pd.DataFrame(np.arange(float(len(dates)*2)).reshape(len(dates),2), index=dates, columns=['A','B'])
    y = x / 2 + 1
    available = pd.DataFrame({c:dates for c in x.columns}, index=dates)
    reader = SimpleNamespace(get_factor_values=lambda **kw:x)
    return FactorComposer(SynthesisConfig(**cfg),reader), x, y, available


def run(c,x,y,a,name='result'):
    return c.synthesize_factors(['x'], y, str(x.index[0].date()), str(x.index[-1].date()),
        composite_factor_name=name, target_available_at=a, trading_calendar=x.index)


def _composite_obj(tmp_path, dates, prices=None, **cfg_kw):
    from calendar_test_support import seed_calendar
    from market_db_samples import declare_market_db
    from slots.jq_ashare_local import build_jq_ashare_local
    db_path = tmp_path / 'timing.duckdb'
    with duckdb.connect(str(db_path), config={'threads': 1}) as wconn:
        declare_market_db(wconn, 'cn_equity'); seed_calendar(wconn, '2024-01-01', '2024-01-31')
        if prices is not None:
            rows = prices.stack(future_stack=True).rename('close').reset_index(); rows.columns = ['date', 'stock_code', 'close']
            rows['open'] = rows['high'] = rows['low'] = rows['close']; rows['volume'], rows['factor'] = 100.0, 1.0
            wconn.execute('CREATE TABLE price_data_daily AS SELECT CAST(date AS DATE) AS date, stock_code, open, high, low, close, volume, factor FROM rows')
        else: wconn.execute('CREATE TABLE price_data_daily (date DATE, stock_code VARCHAR, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, factor DOUBLE)')
    conn = duckdb.connect(str(db_path), read_only=True)
    slot = build_jq_ashare_local(conn, start=str(dates[0].date()), end=str(dates[-1].date()))
    obj = CompositeFactorBase(conn, 'result', ['x'], SynthesisConfig(**cfg_kw), str(dates[0].date()), str(dates[-1].date()), stock_pool=['A', 'B'], auto_synthesize=False, factor_values_store=tmp_path / 'store', slot=slot)
    obj.price_table = 'price_data_daily'
    return obj, conn


def test_required_timing_inputs_before_read():
    c,x,y,a=fixture(); reads=[]
    def fail_read(**kw): reads.append(kw); raise AssertionError('read')
    c.factor_reader=SimpleNamespace(get_factor_values=fail_read)
    with pytest.raises(TypeError): c.synthesize_factors(['x'],y,'2024-01-04','2024-01-16')
    with pytest.raises(ValueError,match='calendar'):
        c.synthesize_factors(['x'],y,'2024-01-04','2024-01-16',target_available_at=a,trading_calendar=[])
    assert reads==[]


def test_maturity_boundary_future_labels_and_missing_prediction_targets():
    dates=pd.bdate_range('2024-01-04',periods=8)
    c,x,y,a=fixture(dates=dates,training_window=5,min_observations=3,min_training_dates=3)
    a.iloc[1,1]=x.index[4]; a.iloc[2]=x.index[3]; y.iloc[3:]=np.nan
    out=run(c,x,y,a); assert out.index[0]==x.index[3]
    other,_,_,_=fixture(dates=dates,training_window=5,min_observations=3,min_training_dates=3)
    changed=y.copy(); changed.iloc[1,1]=9999; changed.iloc[4:]=-9999
    alt_x=x.copy(); alt_x.iloc[5:]=888.0; alt_c,_,_,_=fixture(dates=dates,training_window=5,min_observations=3,min_training_dates=3)
    alt_c.factor_reader=SimpleNamespace(get_factor_values=lambda **kw:alt_x)
    out_changed,out_alt=run(other,x,changed,a),run(alt_c,alt_x,changed,a)
    assert_frame_equal(out_changed.loc[[x.index[3]]],out.loc[[x.index[3]]],check_exact=True)
    assert_frame_equal(out_alt.loc[x.index[3]:x.index[4]],out_changed.loc[x.index[3]:x.index[4]],check_exact=True)
    assert not np.allclose(out_alt.loc[x.index[5:]],out_changed.loc[x.index[5:]])
    for k in (4,5):
        p_c,_,_,_=fixture(dates=dates,training_window=5,min_observations=3,min_training_dates=3)
        p_c.factor_reader=SimpleNamespace(get_factor_values=lambda k=k,**kw:x.iloc[:k])
        assert_frame_equal(out.loc[:x.index[k-1]],run(p_c,x.iloc[:k],y.iloc[:k],a.iloc[:k]),check_exact=True)
    assert out_changed.loc[x.index[4],'A']!=out.loc[x.index[4],'A']


def test_pca_ignores_labels_and_maturity_and_predicts_tail():
    c,x,y,a=fixture('pca'); before=run(c,x,y,a)
    other,_,_,_=fixture('pca')
    after=run(other,x,y*float('nan'),a.mask(a.notna()),'other')
    assert_frame_equal(before,after,check_exact=True)
    assert before.index[-1]==x.index[-1]


def test_composite_tracks_actual_exit_observation_without_changing_labels(tmp_path):
    _,x,_,_=fixture();x=x+1;x.iloc[3,1]=np.nan
    obj,conn=_composite_obj(tmp_path,x.index,prices=x,prediction_window=2)
    try:
        actual=obj._get_target_returns()
        expected=(x.shift(-2)/x-1).iloc[:-2]
        expected.index=expected.index.as_unit(actual.index.unit).rename(actual.index.name)
        expected.columns=expected.columns.rename(actual.columns.name)
        assert_frame_equal(actual,expected,check_exact=True)
        assert pd.Timestamp(obj._target_available_at.iloc[0,0])==x.index[2]
        assert pd.isna(obj._target_available_at.iloc[1,1])
        assert pd.DatetimeIndex(obj._trading_calendar).as_unit(x.index.unit).rename(None).equals(x.index)
    finally:
        conn.close()


def test_days_and_rows_are_separate_and_window_is_not_divided_by_five():
    c,x,y,a=fixture(dates=pd.bdate_range('2024-01-04',periods=8),training_window=4,min_observations=6,min_training_dates=3)
    out=run(c,x,y,a)
    assert out.index[0]==x.index[3]
    assert [h['date'] for h in c.synthesis_results['result']['training_history'] if h['retrained']]==list(x.index[3:])
    c_ext,_,_,_=fixture(dates=x.index,training_window=4,min_observations=6,min_training_dates=3)
    y_ext=y.copy(); y_ext.iloc[:3]=1e6
    c_tail,_,_,_=fixture(dates=x.index,training_window=4,min_observations=6,min_training_dates=3)
    c_tail.factor_reader=SimpleNamespace(get_factor_values=lambda **kw:x.iloc[3:])
    tail_out=run(c_tail,x.iloc[3:],y.iloc[3:],a.iloc[3:])
    assert_frame_equal(out.loc[[x.index[-1]]],run(c_ext,x,y_ext,a).loc[[x.index[-1]]],check_exact=True)
    assert_frame_equal(out.loc[[x.index[-1]]],tail_out.loc[[x.index[-1]]],check_exact=True)


@pytest.mark.parametrize('frequency,expected',[(1,5),(2,3),(20,1)])
def test_update_frequency_uses_calendar(frequency,expected):
    c,x,y,a=fixture(dates=pd.bdate_range('2024-01-04',periods=8),training_window=4,min_observations=6,min_training_dates=3,update_frequency=frequency)
    run(c,x,y,a); assert sum(1 for h in c.synthesis_results['result']['training_history'] if h['retrained'])==expected


def test_missing_feature_day_does_not_compress_clock():
    c,x,y,a=fixture(dates=pd.bdate_range('2024-01-04',periods=8),training_window=4,min_observations=4,min_training_dates=3,update_frequency=2)
    x.iloc[4]=np.nan; out=run(c,x,y,a)
    assert x.index[4] not in out.index
    assert [h['date'] for h in c.synthesis_results['result']['training_history'] if h['retrained']]==list(x.index[[3,5,7]])


def test_failed_refits_keep_successful_model_until_next_success(caplog):
    c,x,y,a=fixture(dates=pd.bdate_range('2024-01-04',periods=10),training_window=4,min_observations=4,min_training_dates=3,update_frequency=2)
    x.iloc[4:9]=x.iloc[3].to_numpy(); y.iloc[3:5]=np.nan
    with caplog.at_level(logging.WARNING): out=run(c,x,y,a)
    for d in x.index[4:9]:
        assert out.loc[d,'A']==out.loc[x.index[3],'A']
    assert out.loc[x.index[9],'A']!=out.loc[x.index[3],'A']
    assert [r['carried_days'] for r in c.synthesis_results['result']['training_history'] if r['predicted']]==[0,1,2,3,4,5,0]
    assert '拟合失败，沿用' in caplog.text


def test_initial_failure_has_no_prediction_or_unscheduled_retry():
    c,x,y,a=fixture(dates=pd.bdate_range('2024-01-04',periods=8),training_window=4,min_observations=2,min_training_dates=2,update_frequency=2)
    a.iloc[2]=x.index[4]; out=run(c,x,y,a)
    assert out.index[0]==x.index[4]
    assert [(r['attempted'],r['retrained'],r['predicted']) for r in c.synthesis_results['result']['training_history'][2:5]]==[(True,False,False),(False,False,False),(True,True,True)]


@pytest.mark.parametrize('value',[0,-1,1.5,True])
def test_invalid_frequency_rejected(value):
    with pytest.raises(ValueError,match='update_frequency'): fixture(update_frequency=value)


def test_purged_folds_use_complete_dates_and_shared_equality_rule():
    from factor_synthesis.factor_composer import _labels_available
    c,x,y,a=fixture()
    dates=x.index.repeat(2); available=dates.to_numpy().copy()
    available[0]=x.index[3];available[1]=x.index[3]+pd.Timedelta(seconds=1)
    folds=c._validation_splits(dates,pd.DatetimeIndex(available))
    for train,val in folds:
        cutoff=dates[val].min()
        assert dates[train].max()<cutoff
        assert _labels_available(pd.DatetimeIndex(available)[train],cutoff).all()
        assert set(dates[train]).isdisjoint(set(dates[val]))
    train,val=folds[0]
    assert 0 in train and 1 not in train


def test_no_available_validation_fold_fails_without_mutating_pair():
    c,x,y,a=fixture(); old_model=c.model;old_scaler=c.scaler
    result=c._train_model_window(x.iloc[:3].values,y.iloc[:3,0].values,
        dates=x.index[:3],available_at=pd.DatetimeIndex([x.index[-1]]*3))
    assert result is None and c.model is old_model and c.scaler is old_scaler


def test_alpha_tie_uses_first_grid_item_and_refits_all_rows():
    c,x,y,a=fixture(ridge_n_alphas=3,ridge_alpha_range=(.3,30))
    X=np.zeros((8,1)); Y=np.arange(8.)*0
    dates=pd.date_range('2024-01-01',periods=4).repeat(2)
    model=c._train_model_window(X,Y,dates=dates,available_at=dates)
    assert model.alpha==np.logspace(np.log10(.3),np.log10(30),3)[0]
    assert model.n_features_in_==1 and model.intercept_==0


def test_lgb_validation_scaler_is_train_only_and_full_refit_uses_best_iteration(monkeypatch):
    import lightgbm as lgb
    from sklearn.preprocessing import StandardScaler
    c,_,_,_=fixture('lightgbm',scaler_type='standard',lgb_validation_fraction=.25,lgb_n_estimators=20,lgb_early_stopping_rounds=1)
    X=np.array([[0.],[2.],[0.],[2.],[0.],[2.],[100.],[102.]]); y=np.array([0.,1.,0.,1.,0.,1.,0.6,0.6])
    dates=pd.date_range('2024-01-01',periods=4).repeat(2); calls,best_iters=[],[]
    orig_fit=lgb.LGBMRegressor.fit; init_params=c.model.get_params()
    def spy_fit(self,Xf,yf,*args,**kw):
        val_x = kw.get('eval_X') if kw.get('eval_X') is not None else (kw['eval_set'][0][0] if kw.get('eval_set') else None)
        calls.append((Xf.copy(), None if val_x is None else val_x.copy()))
        res=orig_fit(self,Xf,yf,*args,**kw)
        best_iters.append(getattr(res,'best_iteration_',None))
        return res
    monkeypatch.setattr(lgb.LGBMRegressor,'fit',spy_fit)
    model=c._train_model_window(X,y,dates=dates,available_at=dates)
    oracle_X=StandardScaler().fit_transform(X)
    assert len(calls)==2 and np.allclose(calls[0][0],[[-1.],[1.]]*3) and np.allclose(calls[0][1],[[99.],[101.]])
    assert calls[1][0].shape==(8,1) and np.allclose(calls[1][0],oracle_X)
    assert isinstance(model,lgb.LGBMRegressor) and 1<=best_iters[0]<20 and model.get_params()['n_estimators']==best_iters[0]
    refit=lgb.LGBMRegressor(**{**init_params,'n_estimators':best_iters[0]}).fit(oracle_X,y)
    assert np.allclose(model.predict(oracle_X),refit.predict(oracle_X))


def test_auto_pca_dimension_can_expand_and_failed_fit_keeps_scaler_pair():
    c,_,_,_=fixture('pca',scaler_type='standard')
    dates=pd.date_range('2024-01-01',periods=4)
    c._train_model_window(np.array([[-3,-3],[-1,-1],[1,1],[3,3.]]),np.zeros(4),dates=dates,available_at=dates)
    assert c.model.n_components_==1
    c._train_model_window(np.array([[-1,-1],[-1,1],[1,-1],[1,1.]]),np.zeros(4),dates=dates,available_at=dates)
    assert c.model.n_components_==2
    pair=(c.model,c.scaler)
    assert c._train_model_window(np.array([[np.nan,1.]]),np.zeros(1),dates=dates[:1],available_at=dates[:1]) is None
    assert (c.model,c.scaler)==pair


@pytest.mark.parametrize('method',['ridge','lasso','pca','lightgbm'])
def test_real_models_produce_tail_predictions_without_observing_future_y(method):
    c,x,y,a=fixture(method,update_frequency=1,lgb_n_estimators=5)
    a.iloc[2:]=x.index[-1]+pd.Timedelta(days=1)
    # Three full historical dates are needed for the two-fold linear validation.
    a.iloc[2]=x.index[3]
    first=run(c,x,y,a)
    other,_,_,_=fixture(method,update_frequency=1,lgb_n_estimators=5)
    changed=y.copy();changed.iloc[3:]=-9999
    second=run(other,x,changed,a)
    assert not first.empty
    assert_frame_equal(first,second,check_exact=True)


def test_pca_empty_label_frame_and_legal_metadata_like_factor_name():
    c,x,_,_=fixture('pca')
    out=c.synthesize_factors(['available_at'],pd.DataFrame(),str(x.index[0].date()),
        str(x.index[-1].date()),target_available_at=pd.DataFrame(),trading_calendar=x.index)
    assert not out.empty


def test_base_exception_in_fit_does_not_install_candidate(monkeypatch):
    from sklearn.decomposition import PCA
    c,x,y,a=fixture('pca',scaler_type='standard');pair=(c.model,c.scaler)
    def interrupted(*args,**kwargs): raise KeyboardInterrupt('stop')
    monkeypatch.setattr(PCA,'fit',interrupted)
    with pytest.raises(KeyboardInterrupt):
        c._train_model_window(x.values,y.iloc[:,0].values,dates=x.index,available_at=x.index)
    assert (c.model,c.scaler)==pair


def test_auto_pca_expands_inside_calendar_windows():
    c,x,y,a=fixture('pca',training_window=2)
    second=x.copy(); second.iloc[2:]=np.tile([1.,-1.],(5,1))
    c.factor_reader=SimpleNamespace(get_factor_values=lambda factor_name,**kw: {'a':x,'b':second}[factor_name])
    early=c.synthesize_factors(['a','b'],y.iloc[:3],str(x.index[0].date()),str(x.index[2].date()),composite_factor_name='early',target_available_at=a.iloc[:3],trading_calendar=x.index)
    assert c.get_explained_variance('early')['n_components']==1 and early.index[0]==x.index[2]
    full=c.synthesize_factors(['a','b'],y,str(x.index[0].date()),str(x.index[-1].date()),composite_factor_name='full',target_available_at=a,trading_calendar=x.index)
    assert c.get_explained_variance('full')['n_components']==2 and full.index[0]==x.index[2]


def test_validation_targets_cannot_affect_training_fold_outlier_filter():
    c,_,_,_=fixture(outlier_threshold=1,ridge_alpha_range=(0.001,1000.0),ridge_n_alphas=2)
    c_nofilt,_,_,_=fixture(outlier_threshold=0,ridge_alpha_range=(0.001,1000.0),ridge_n_alphas=2)
    X=np.array([[0.],[1.],[2.],[10.],[1.],[1.],[10.],[10.]]); y=np.array([0.,1.,2.,-100.,1.,1.,1000.,1000.])
    dates=pd.date_range('2024-01-01',periods=4).repeat(2)
    # Per-fold outlier filter drops row 3 in CV and picks 0.001; un-filtered or full-window leakage picks 1000.0.
    assert c._train_model_window(X,y,dates=dates,available_at=dates).alpha==pytest.approx(0.001)
    assert c_nofilt._train_model_window(X,y,dates=dates,available_at=dates).alpha==pytest.approx(1000.0)


def test_composite_diagnostics_expose_the_results_training_history(tmp_path):
    c,x,y,a=fixture(dates=pd.bdate_range('2024-01-04',periods=8),training_window=4,min_observations=4,min_training_dates=3,update_frequency=2)
    y.iloc[3:5]=np.nan; out=run(c,x,y,a)
    obj,conn=_composite_obj(tmp_path,x.index,method=c.config.method,training_window=c.config.training_window,update_frequency=c.config.update_frequency)
    try:
        obj._synthesis_completed=True; obj._synthesized_factor_df=out; obj.factor_composer=c
        diagnostic=obj.get_synthesis_diagnostics()
        assert diagnostic['training_history'][6]['carried_days']==3
        assert diagnostic['training_history'][6]['training_date']==x.index[3]
    finally:
        conn.close()


def test_rolling_pca_aligns_component_signs_causally_across_windows():
    """(I1/I4): rolling PCA aligns PC signs causally vs previous window and keeps predictions consistent."""
    from sklearn.decomposition import PCA

    from factor_synthesis.pipeline.pca_method import align_pca_components

    dates = pd.bdate_range("2024-01-02", periods=11)
    stocks = ["S1", "S2", "S3"]
    # Window 1: f1 slightly dominates (-f2); Window 2: f2 slightly dominates (-f1), triggering raw PC1 sign flip.
    t_vals = np.array([-2.0, -0.3, 2.3] * 5) + np.repeat(np.linspace(-0.2, 0.2, 5), 3)
    noise = np.tile([0.1, -0.2, 0.1], 5) + np.repeat([0.05, -0.1, 0.15, -0.05, 0.02], 3)
    w1_grid = np.column_stack([1.05 * t_vals, -0.95 * t_vals + 0.1 * noise, 0.3 * noise])
    w2_grid = np.column_stack([0.95 * t_vals, -1.05 * t_vals + 0.1 * noise, 0.3 * noise])
    raw_p1 = PCA(n_components=3, random_state=42).fit(w1_grid).components_[0]
    raw_p2 = PCA(n_components=3, random_state=42).fit(w2_grid).components_[0]
    assert float(np.dot(raw_p1, raw_p2)) < 0.0

    data = np.vstack([w1_grid, w2_grid, w2_grid[:3]])
    idx = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock_code"])
    panel = pd.DataFrame(data, index=idx, columns=["f1", "f2", "f3"])
    panels = {col: panel[col].unstack("stock_code") for col in panel.columns}

    # Exact magnitude tie in window 0 breaks deterministically by feature order; partial overlap aligns on shared cols.
    tied = align_pca_components(np.array([[-0.5, 0.5, 0.0]]), ["f1", "f2", "f3"])
    assert tied[0].tolist() == [0.5, -0.5, 0.0]
    partial = align_pca_components(
        np.array([[-0.8, 0.6, 0.0]]), ["f2", "f3", "f4"],
        prev_components=np.array([[0.1, 0.8, -0.6]]), prev_feature_names=["f1", "f2", "f3"],
    )
    assert float(np.dot(partial[0, :2], np.array([0.8, -0.6]))) >= 0.0

    # FactorComposer drives two fitted windows [dates[5], dates[10]] and keeps causal prefix invariance (I1).
    y = pd.DataFrame(0.0, index=dates, columns=stocks)
    avail = pd.DataFrame({s: dates for s in stocks}, index=dates)
    cfg = SynthesisConfig(
        method="pca", training_window=5, update_frequency=5,
        min_observations=6, min_training_dates=5, scaler_type="none", pca_n_components=3,
    )

    def _fit_composer(src_panels, n_days=len(dates)):
        comp = FactorComposer(cfg, SimpleNamespace(get_factor_values=lambda factor_name, **kw: src_panels[factor_name].iloc[:n_days]))
        out = comp.synthesize_factors(
            ["f1", "f2", "f3"], y.iloc[:n_days], str(dates[0].date()), str(dates[n_days - 1].date()),
            target_available_at=avail.iloc[:n_days], trading_calendar=dates[:n_days],
        )
        return comp, out

    composer_full, out_full = _fit_composer(panels)
    composer_prefix, out_prefix = _fit_composer(panels, n_days=7)
    assert_frame_equal(out_full.loc[: dates[6]], out_prefix, check_exact=True)
    tampered_panels = {k: df.copy() for k, df in panels.items()}
    for df in tampered_panels.values():
        df.loc[dates[10]] = -9999.0
    _, out_tampered = _fit_composer(tampered_panels)
    assert_frame_equal(out_full.loc[: dates[9]], out_tampered.loc[: dates[9]], check_exact=True)

    w1_loadings, w2_loadings = composer_prefix.model.components_.copy(), composer_full.model.components_.copy()
    assert [r["date"] for r in composer_full.training_history if r["retrained"]] == [dates[5], dates[10]]
    assert not np.array_equal(w1_loadings, w2_loadings)
    assert np.all(np.sum(w1_loadings * w2_loadings, axis=1) >= 0.0)
    assert out_full.loc[dates[5:], "S3"].gt(0).all() and out_full.loc[dates[5:], "S1"].lt(0).all()

    # Dynamic missingness + re-entry (I4): S2 drops out on dates[5..8] (masked) and re-enters on dates[9..10].
    reentry_panels = {k: df.copy() for k, df in panels.items()}
    for df in reentry_panels.values():
        df.loc[dates[5:9], "S2"] = np.nan
    _, out_reentry = _fit_composer(reentry_panels)
    assert out_reentry.loc[dates[5:9], "S2"].isna().all()
    assert out_reentry.loc[dates[5:9], ["S1", "S3"]].notna().all().all()
    assert out_reentry.loc[dates[9:11], "S2"].notna().all()


def _make_stub_synthesizer(panel_input, config, analyzed, *, fwd_returns=None, drop_suffix=None):
    import run_factor_synthesis

    synth = object.__new__(run_factor_synthesis.FactorSynthesizer)
    synth.logger = logging.getLogger("test_pca_synth_rolling")
    synth.frequency, synth._slot_id = "1d", "jq_ashare_local"
    synth._use_slot_feeds, synth._get_slot, synth._get_price_conn = lambda: False, lambda: None, lambda: None
    synth._run_local_reranker_profile = synth._emit_strategy_bundle = lambda **kwargs: None
    synth.calculate_forward_returns = lambda df, period=5: (pd.Series(dtype=float) if fwd_returns is None else fwd_returns)
    synth.load_factor_data = lambda *a, **kw: panel_input.copy()
    synth._apply_dynamic_stock_pool_filter = lambda df, **kw: df
    synth._record_bundle_synthesis = lambda **kw: None

    def _capture(series, name, **kwargs):
        if drop_suffix and name.endswith(drop_suffix):
            return
        analyzed[name] = series.copy()
        synth._execution_metrics["ic_summaries"].append(
            {"synthesis_name": "pca_m", "factor_name": name, "status": "succeeded", "overall_ic": 0.1}
        )

    synth.direct_analyze_composite_factor = _capture
    synth.config = config
    return synth


@pytest.mark.parametrize("n_features,expected_pcs", [(3, 3), (2, 2)], ids=["default-3pc", "fewer-features-2pc"])
def test_run_pca_synthesis_and_synthesizer_default_components_and_sign_alignment(n_features, expected_pcs):
    """(I1/I4/I5): rolling run_pca_synthesis & synthesizer align signs, unify default=3, and match per-PC values."""
    from sklearn.decomposition import PCA
    from factor_synthesis.pipeline.pca_method import DEFAULT_PCA_COMPONENTS, run_pca_synthesis

    assert DEFAULT_PCA_COMPONENTS == 3
    dates = pd.bdate_range("2024-01-02", periods=12)
    stocks, cols = ["S1", "S2", "S3"], [f"f{i + 1}" for i in range(n_features)]
    t_vals = np.array([-2.0, -0.3, 2.3] * 5) + np.repeat(np.linspace(-0.2, 0.2, 5), 3)
    noise = np.tile([0.1, -0.2, 0.1], 5) + np.repeat([0.05, -0.1, 0.15, -0.05, 0.02], 3)
    w1_mat = np.column_stack([1.05 * t_vals, -0.95 * t_vals + 0.1 * noise, 0.3 * noise][:n_features])
    w2_mat = np.column_stack([0.95 * t_vals, -1.05 * t_vals + 0.1 * noise, 0.3 * noise][:n_features])
    assert float(np.dot(PCA(expected_pcs, random_state=42).fit(w1_mat).components_[0],
                        PCA(expected_pcs, random_state=42).fit(w2_mat).components_[0])) < 0.0

    idx = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock_code"])
    panel = pd.DataFrame(np.vstack([w1_mat, w2_mat, w2_mat[:6]]), index=idx, columns=cols)
    panel.attrs["panel_date_alignment"] = "trade_date_aligned"
    exit_dates = {dates[i].strftime("%Y-%m-%d"): dates[i + 1].strftime("%Y-%m-%d") for i in range(len(dates) - 1)}
    stub = SimpleNamespace(logger=logging.getLogger("test_pca_pipeline"), config={"rolling_window": {"predict_window_days": 6}})
    cfg = {"method": "pca", "standardize": False, "_label_exit_dates": exit_dates}
    w1_series, w1_info = run_pca_synthesis(stub, panel, pd.Series(dtype=float), str(dates[0].date()), str(dates[5].date()), cfg)
    w2_series, w2_info = run_pca_synthesis(
        stub, panel, pd.Series(dtype=float), str(dates[5].date()), str(dates[10].date()), cfg,
        prev_components={"components": w1_info["components"], "feature_names": w1_info["feature_names"]},
    )
    assert len(w1_series) == len(w2_series) == expected_pcs
    for k in range(expected_pcs):
        assert float(np.dot(w1_info["components"][k], w2_info["components"][k])) >= 0.0

    synth_cfg = {
        "analysis_period": {"start_date": str(dates[5].date()), "end_date": str(dates[11].date())},
        "rolling_window": {"train_window_days": 7, "predict_window_days": 6, "step_size_days": 7},
        "factor_groups": {"fg": {"factors": cols}},
        "synthesis_methods": {"pca_m": {"method": "pca", "factor_group": "fg", "standardize": False, "_label_exit_dates": exit_dates}},
        "output_settings": {"composite_factor_prefix": "SYN"},
    }
    analyzed, execution, metrics = {}, {}, {}
    _make_stub_synthesizer(panel, synth_cfg, analyzed).run_synthesis(execution=execution, metrics=metrics)
    expected_names = [f"SYN_pca_m_PC{k}" for k in range(1, expected_pcs + 1)]
    assert sorted(analyzed) == sorted(expected_names)
    assert (execution["expected"], execution["completed"], execution["failed"]) == (expected_pcs, expected_pcs, 0)
    # I5: concatenate per-window run_pca_synthesis on exact model_evidence windows & match SYN_pca_m_PC1..PCk numerically.
    prev_state, win_series = None, {k: [] for k in range(expected_pcs)}
    for win in metrics["model_evidence"]["pca_m"]["windows"]:
        ws, wi = run_pca_synthesis(stub, panel, pd.Series(dtype=float), win["dates"]["train_start"],
                                   win["dates"]["train_end"], cfg, prev_components=prev_state)
        prev_state = {"components": wi["components"], "feature_names": wi["feature_names"]}
        for k in range(expected_pcs):
            win_series[k].append(ws[k])
    for k, pc_name in enumerate(expected_names):
        merged = pd.concat(win_series[k]).sort_index()
        merged = merged[~merged.index.duplicated(keep="last")]
        pd.testing.assert_series_equal(analyzed[pc_name], merged, check_names=False)
    assert analyzed["SYN_pca_m_PC1"].loc[(dates[11], "S3")] > 0.0 and analyzed["SYN_pca_m_PC1"].loc[(dates[11], "S1")] < 0.0

    tampered = panel.copy()
    tampered.loc[dates[11]] = -9999.0
    t_analyzed = {}
    _make_stub_synthesizer(tampered, synth_cfg, t_analyzed).run_synthesis(execution={}, metrics={})
    for pc_name in expected_names:
        pd.testing.assert_series_equal(analyzed[pc_name].loc[: dates[10]], t_analyzed[pc_name].loc[: dates[10]], check_exact=True)


@pytest.mark.parametrize(
    "surviving_mode,explicit_n,expected_pcs",
    [("corr_1", None, 1), ("corr_2", None, 2), ("corr_2", 3, 2), ("all_3", None, 3)],
    ids=["presel-3-to-1", "presel-3-to-2", "presel-explicit3-to-2", "normal-3"],
)
def test_pca_preselection_converges_runtime_count_and_rejects_missing_pc(surviving_mode, explicit_n, expected_pcs):
    """(I5): real pre_selection converges PCA expected/completed count to window evidence and rejects dropped PCs."""
    from tools.agent_harness.run_result import expected_synthesis_items

    dates = pd.bdate_range("2024-01-02", periods=12)
    idx = pd.MultiIndex.from_product([dates, ["A", "B", "C", "D"]], names=["date", "stock_code"])
    x1 = np.tile([-2.0, -1.0, 1.0, 2.0], len(dates))
    x2 = np.tile([-1.0, 2.0, -2.0, 1.0], len(dates))
    x3 = np.tile([1.5, -2.0, -0.5, 1.0], len(dates))
    cols = {"corr_1": {"f1": x1, "f2": x1 * 2.0, "f3": -x1},
            "corr_2": {"f1": x1, "f2": x1 * 2.0, "f3": x2},
            "all_3": {"f1": x1, "f2": x2, "f3": x3}}[surviving_mode]
    panel = pd.DataFrame(cols, index=idx)
    panel.attrs["panel_date_alignment"] = "trade_date_aligned"
    fwd = pd.Series(x1 + 0.5 * x2, index=idx)
    exit_dates = {dates[i].strftime("%Y-%m-%d"): dates[i + 1].strftime("%Y-%m-%d") for i in range(len(dates) - 1)}
    pca_cfg = {"method": "pca", "factor_group": "fg", "standardize": False, "_label_exit_dates": exit_dates,
               "pre_selection": {"enabled": True, "strategy": "ic_ir", "metrics": {"max_correlation": 0.9}}}
    if explicit_n is not None:
        pca_cfg["n_components"] = explicit_n
    cfg = {
        "analysis_period": {"start_date": str(dates[5].date()), "end_date": str(dates[11].date())},
        "rolling_window": {"train_window_days": 8, "predict_window_days": 4, "step_size_days": 8},
        "factor_groups": {"fg": {"factors": ["f1", "f2", "f3"]}},
        "synthesis_methods": {"pca_m": pca_cfg},
        "output_settings": {"composite_factor_prefix": "SYN"},
    }
    from tools.agent_harness.result_content import validate_bound_content

    analyzed, execution, metrics = {}, {}, {}
    _make_stub_synthesizer(panel, cfg, analyzed, fwd_returns=fwd).run_synthesis(execution=execution, metrics=metrics)
    exp_names = [f"SYN_pca_m_PC{k}" for k in range(1, expected_pcs + 1)]
    assert sorted(analyzed) == sorted(exp_names)
    assert (execution["expected"], execution["completed"], execution["failed"]) == (expected_pcs, expected_pcs, 0)
    assert list(expected_synthesis_items(cfg, metrics=metrics)) == [("pca_m", n) for n in exp_names]
    validate_bound_content("factor-synthesis", metrics, execution["completed"], config=cfg)
    if expected_pcs >= 2:
        with pytest.raises(RuntimeError, match="PCA output count mismatch"):
            _make_stub_synthesizer(panel, cfg, {}, fwd_returns=fwd, drop_suffix="_PC2").run_synthesis(execution={}, metrics={})


def test_lgb_composer_no_deprecation_warning_and_deterministic_parity(monkeypatch):
    """(I1/I5): FactorComposer LightGBM emits zero deprecation warnings and matches same-order legacy API."""
    import inspect
    import warnings
    import lightgbm as lgb
    import factor_synthesis.factor_composer as fc_mod

    dates = pd.bdate_range("2024-02-01", periods=13)
    stocks = ["Z", "Q", "A", "L", "Y"]
    rng = np.random.default_rng(25)
    x = pd.DataFrame(rng.normal(size=(len(dates), len(stocks))), index=dates, columns=stocks)
    y = 0.7 * x + 0.03 * rng.normal(size=x.shape)
    avail = pd.DataFrame({col: dates for col in stocks}, index=dates)

    def make_composer(reader_df=None):
        df_src = x if reader_df is None else reader_df
        return FactorComposer(
            SynthesisConfig(
                method="lightgbm",
                training_window=7,
                min_observations=8,
                min_training_dates=4,
                update_frequency=1,
                outlier_threshold=0.0,
                scaler_type="standard",
                lgb_n_estimators=18,
                lgb_early_stopping_rounds=2,
                lgb_min_child_samples=2,
                lgb_n_jobs=1,
                lgb_random_state=23,
            ),
            SimpleNamespace(get_factor_values=lambda **kw: df_src),
        )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        composer = make_composer()
        out = run(composer, x, y, avail)

    lgb_deprecations = [
        w for w in caught
        if issubclass(w.category, lgb.basic.LGBMDeprecationWarning)
        or (
            issubclass(w.category, (DeprecationWarning, FutureWarning, UserWarning))
            and any(tok in str(w.message) for tok in ("eval_set", "early_stopping_rounds", "verbose"))
        )
    ]
    assert lgb_deprecations == []
    assert not out.empty
    assert np.isfinite(out.to_numpy()).all()
    assert 1 <= composer.model.get_params()["n_estimators"] <= 18

    # I1: truncating at T1 and perturbing future X/y (t > T1) leaves t <= T1 predictions bit-identical.
    cutoff = dates[8]
    out_trunc = run(make_composer(x.loc[:cutoff]), x.loc[:cutoff], y.loc[:cutoff], avail.loc[:cutoff])
    perturbed_x = x.copy()
    perturbed_x.loc[dates[9]:] = 1e6
    perturbed_y = y.copy()
    perturbed_y.loc[dates[9]:] = -1e6
    out_perturbed = run(make_composer(perturbed_x), perturbed_x, perturbed_y, avail)
    assert_frame_equal(out.loc[:cutoff], out_trunc, check_exact=True)
    assert_frame_equal(out.loc[:cutoff], out_perturbed.loc[:cutoff], check_exact=True)

    # I5: full synthesize_factors path matches forced same-order legacy eval_set within atol=1e-10.
    expects_eval_xy = "eval_X" in inspect.signature(lgb.LGBMModel.fit).parameters
    monkeypatch.setattr(fc_mod, "lgb_eval_kwargs", lambda _est, eval_X, eval_y: {"eval_set": [(eval_X, eval_y)]})
    with warnings.catch_warnings(record=True) as legacy_caught:
        warnings.simplefilter("always")
        legacy_composer = make_composer()
        legacy_out = run(legacy_composer, x, y, avail)
    legacy_dep = [w for w in legacy_caught if issubclass(w.category, lgb.basic.LGBMDeprecationWarning)]
    assert bool(legacy_dep) is expects_eval_xy
    assert_frame_equal(out, legacy_out, rtol=0, atol=1e-10)
    assert composer.model.get_params()["n_estimators"] == legacy_composer.model.get_params()["n_estimators"]

    # Single-window reference oracle parity (capturing expected legacy eval_set warning).
    from sklearn.preprocessing import StandardScaler

    win_dates = dates[:7]
    X_win = x.loc[win_dates].to_numpy().reshape(-1, 1)
    y_win = y.loc[win_dates].to_numpy().reshape(-1)
    d_win = win_dates.repeat(len(stocks))
    win_composer = make_composer()
    fitted = win_composer._train_model_window(X_win, y_win, dates=d_win, available_at=d_win)
    assert fitted is not None
    train_idx, val_idx = win_composer._validation_splits(d_win, d_win)[0]
    fold_scaler = StandardScaler()
    X_tr = fold_scaler.fit_transform(X_win[train_idx])
    X_va = fold_scaler.transform(X_win[val_idx])
    ref_val = lgb.LGBMRegressor(**{**make_composer().model.get_params(), "n_estimators": 18})
    with warnings.catch_warnings(record=True) as ref_caught:
        warnings.simplefilter("always")
        ref_val.fit(
            X_tr,
            y_win[train_idx],
            eval_set=[(X_va, y_win[val_idx])],
            eval_metric="rmse",
            callbacks=[lgb.early_stopping(2), lgb.log_evaluation(0)],
        )
    ref_dep = [w for w in ref_caught if issubclass(w.category, lgb.basic.LGBMDeprecationWarning)]
    assert bool(ref_dep) is expects_eval_xy
    full_scaler = StandardScaler()
    X_full = full_scaler.fit_transform(X_win)
    ref_final = lgb.LGBMRegressor(**{**make_composer().model.get_params(), "n_estimators": ref_val.best_iteration_}).fit(X_full, y_win)
    assert fitted.get_params()["n_estimators"] == ref_val.best_iteration_
    np.testing.assert_allclose(fitted.predict(X_full), ref_final.predict(X_full), atol=1e-10)


_PCA_FLOAT_TRAP_MATRIX = np.array(
    [[2.0, -2.0, -3.0], [5.0, -4.0, -2.0], [2.0, 3.0, 2.0], [4.0, -5.0, -1.0], [1.0, -1.0, -1.0]],
    dtype=float,
)
_PCA_IEEE754_SUM_UNDER_ONE_MATRIX = np.vstack([np.diag([3.0, 2.0, 1.0]), -np.diag([3.0, 2.0, 1.0])])
_PCA_WEAK_VARIANCE_MATRIX = np.array(
    [[-1.0, 1e-9], [-1.0, -1e-9], [1.0, 1e-9], [1.0, -1e-9]],
    dtype=float,
)


@pytest.mark.parametrize(
    "threshold,explicit_n,scaler_type,matrix,expected_n",
    [
        (0.5, None, "robust", _PCA_FLOAT_TRAP_MATRIX, 1),
        (0.95, None, "robust", _PCA_FLOAT_TRAP_MATRIX, 2),
        (1.0, None, "robust", _PCA_FLOAT_TRAP_MATRIX, 3),
        (1.0, None, "none", _PCA_IEEE754_SUM_UNDER_ONE_MATRIX, 3),
        (1.0, None, "none", _PCA_WEAK_VARIANCE_MATRIX, 2),
        (0.95, None, "none", _PCA_WEAK_VARIANCE_MATRIX, 1),
        (1.0, 1, "none", _PCA_WEAK_VARIANCE_MATRIX, 1),
        (0.5, 2, "robust", _PCA_FLOAT_TRAP_MATRIX, 2),
        (1.0, 2, "robust", _PCA_FLOAT_TRAP_MATRIX, 2),
    ],
    ids=[
        "NERE-3609-C2-thresh-0.5",
        "NERE-3609-C2-thresh-0.95",
        "NERE-3609-C1-full-thresh-1.0-robust",
        "NERE-3609-C1-full-thresh-1.0-ieee754",
        "NERE-3646-C1-full-thresh-1.0-weak-variance",
        "NERE-3646-C2-thresh-0.95-weak-variance",
        "NERE-3646-C2-explicit-n1-weak-variance",
        "NERE-3609-C2-explicit-n2-over-0.5",
        "NERE-3609-C2-explicit-n2-over-1.0",
    ],
)
def test_pca_variance_threshold_selection_and_explicit_precedence(
    threshold, explicit_n, scaler_type, matrix, expected_n
):
    """(NERE-3609 C1/C2, NERE-3646 C1/C2): full threshold keeps full spectrum despite float rounding and preserves explicit n."""
    from sklearn.decomposition import PCA

    if matrix is _PCA_IEEE754_SUM_UNDER_ONE_MATRIX:
        # Exact orthogonal variance ratios [9/14, 4/14, 1/14] sum to 0.9999999999999999 < 1.0 in IEEE-754.
        assert float(np.cumsum(PCA(random_state=42).fit(matrix).explained_variance_ratio_)[-1]) < 1.0
    elif matrix is _PCA_WEAK_VARIANCE_MATRIX:
        # Dominant variance ratio rounds cumvar[0] to 1.0 in float64 while PC2 still has strictly positive variance.
        full_pca = PCA(random_state=42).fit(matrix)
        assert float(np.cumsum(full_pca.explained_variance_ratio_)[0]) >= 1.0
        assert float(full_pca.explained_variance_[-1]) > 0.0

    dates = pd.bdate_range("2024-03-01", periods=len(matrix))
    composer = FactorComposer(
        SynthesisConfig(
            method="pca",
            scaler_type=scaler_type,
            pca_n_components=explicit_n,
            pca_variance_threshold=threshold,
        ),
        factor_reader=None,
    )
    fitted = composer._train_model_window(
        matrix, np.zeros(len(matrix)), dates=dates, available_at=dates
    )
    assert fitted is not None
    assert fitted.n_components_ == expected_n
    if explicit_n is None:
        cumvar = np.cumsum(fitted.explained_variance_ratio_)
        if threshold < 1.0:
            if expected_n > 1:
                assert cumvar[expected_n - 2] < threshold
            assert cumvar[expected_n - 1] >= threshold
        else:
            assert np.isclose(cumvar[-1], 1.0)
            assert float(fitted.explained_variance_[-1]) > 0.0


@pytest.mark.parametrize(
    "bad_threshold",
    [0.0, -0.1, 1.01, 10**309, -(10**309), float("nan"), float("inf"), float("-inf"), True, False],
    ids=[
        "zero",
        "negative",
        "above-one",
        "huge-pos-int",
        "huge-neg-int",
        "nan",
        "pos-inf",
        "neg-inf",
        "bool-true",
        "bool-false",
    ],
)
def test_pca_invalid_variance_threshold_rejected(bad_threshold):
    """(NERE-3609 C3): invalid pca_variance_threshold raises ValueError at config and entry points."""
    with pytest.raises(ValueError, match="pca_variance_threshold"):
        SynthesisConfig(method="pca", pca_variance_threshold=bad_threshold)

    dates = pd.bdate_range("2024-03-01", periods=len(_PCA_FLOAT_TRAP_MATRIX))
    reads = []
    composer = FactorComposer(
        SynthesisConfig(method="pca", scaler_type="robust", pca_variance_threshold=0.95),
        SimpleNamespace(get_factor_values=lambda **kw: reads.append(kw)),
    )
    prior_pair = (composer.model, composer.scaler)
    composer.config.pca_variance_threshold = bad_threshold
    with pytest.raises(ValueError, match="pca_variance_threshold"):
        composer._train_model_window(
            _PCA_FLOAT_TRAP_MATRIX, np.zeros(len(_PCA_FLOAT_TRAP_MATRIX)), dates=dates, available_at=dates
        )
    assert (composer.model, composer.scaler) == prior_pair
    y = pd.DataFrame({"A": np.zeros(len(dates))}, index=dates)
    avail = pd.DataFrame({"A": dates}, index=dates)
    with pytest.raises(ValueError, match="pca_variance_threshold"):
        composer.synthesize_factors(
            ["f1"], y, str(dates[0].date()), str(dates[-1].date()),
            target_available_at=avail, trading_calendar=dates,
        )
    assert reads == []


@pytest.mark.parametrize(
    "explicit_n,scaler_type,const_row",
    [
        (None, "robust", [4.0, 4.0, 4.0]),
        (2, "robust", [4.0, 4.0, 4.0]),
        (None, "none", [0.1, 0.2, 0.3]),
        (2, "none", [0.1, 0.2, 0.3]),
        (None, "standard", [0.1, 0.2, 0.3]),
    ],
    ids=[
        "NERE-3609-C3-auto-zero-var-robust",
        "NERE-3609-C3-explicit-zero-var-robust",
        "NERE-3609-C3-auto-const-decimal-none",
        "NERE-3609-C3-explicit-const-decimal-none",
        "NERE-3609-C3-auto-const-decimal-standard",
    ],
)
def test_pca_zero_variance_window_fails_atomically_and_keeps_prior_pair(explicit_n, scaler_type, const_row):
    """(NERE-3609 C3): constant/zero-variance PCA window fails without mutating prior model or scaler."""
    axes = np.diag([3.0, 2.0, 1.0])
    valid_x = _PCA_FLOAT_TRAP_MATRIX if scaler_type == "robust" else np.vstack([axes, -axes])
    dates = pd.bdate_range("2024-03-01", periods=len(valid_x))
    composer = FactorComposer(
        SynthesisConfig(
            method="pca",
            scaler_type=scaler_type,
            pca_n_components=explicit_n,
            pca_variance_threshold=1.0,
        ),
        factor_reader=None,
    )
    first = composer._train_model_window(
        valid_x, np.zeros(len(valid_x)), dates=dates, available_at=dates
    )
    assert first is not None
    prior_model, prior_scaler = composer.model, composer.scaler
    prior_components = prior_model.components_.copy()
    prior_center = None if prior_scaler is None else getattr(prior_scaler, "center_", getattr(prior_scaler, "mean_", None)).copy()

    constant_x = np.tile(np.asarray(const_row, dtype=float), (len(valid_x), 1))
    assert composer._train_model_window(constant_x, np.zeros(len(dates)), dates=dates, available_at=dates) is None
    assert composer.model is prior_model and composer.scaler is prior_scaler
    assert np.array_equal(composer.model.components_, prior_components)
    if prior_scaler is not None:
        curr_center = getattr(composer.scaler, "center_", getattr(composer.scaler, "mean_", None))
        assert np.array_equal(curr_center, prior_center)

    if explicit_n is None and scaler_type in ("robust", "none"):
        roll_dates = pd.bdate_range("2024-03-01", periods=10)
        stocks = ["S1", "S2", "S3"]
        rows = np.vstack([
            np.tile(valid_x, (2, 1))[:9],                       # days 0..2 valid (9 rows)
            np.tile(np.asarray(const_row, dtype=float), (12, 1)),  # days 3..6 constant (12 rows)
            np.tile(valid_x * 1.5, (2, 1))[:9],                 # days 7..9 valid (9 rows)
        ])
        idx = pd.MultiIndex.from_product([roll_dates, stocks], names=["date", "stock_code"])
        panel = pd.DataFrame(rows, index=idx, columns=["f1", "f2", "f3"])
        panels = {col: panel[col].unstack("stock_code") for col in panel.columns}
        y = pd.DataFrame(0.0, index=roll_dates, columns=stocks)
        avail = pd.DataFrame({s: roll_dates for s in stocks}, index=roll_dates)
        roll_composer = FactorComposer(
            SynthesisConfig(
                method="pca",
                training_window=3,
                update_frequency=3,
                min_observations=6,
                min_training_dates=3,
                scaler_type=scaler_type,
                pca_n_components=None,
                pca_variance_threshold=1.0,
            ),
            SimpleNamespace(get_factor_values=lambda factor_name, **kw: panels[factor_name]),
        )
        out = roll_composer.synthesize_factors(
            ["f1", "f2", "f3"], y, str(roll_dates[0].date()), str(roll_dates[-1].date()),
            composite_factor_name="roll_zero_var", target_available_at=avail, trading_calendar=roll_dates,
        )
        history = roll_composer.synthesis_results["roll_zero_var"]["training_history"]
        assert history[3]["attempted"] and history[3]["retrained"]
        assert history[6]["attempted"] and not history[6]["retrained"] and history[6]["carried_days"] == 3
        assert history[9]["attempted"] and history[9]["retrained"]
        assert not out.empty and np.isfinite(out.to_numpy()).all()


@pytest.mark.parametrize(
    "cutoff_idx,scaler_type,base_matrix,expected_n",
    [
        (5, "robust", _PCA_FLOAT_TRAP_MATRIX, 3),
        (7, "robust", _PCA_FLOAT_TRAP_MATRIX, 3),
        (5, "none", _PCA_WEAK_VARIANCE_MATRIX, 2),
    ],
    ids=[
        "NERE-3609-C4-I1-cutoff-5",
        "NERE-3609-C4-I1-cutoff-7",
        "NERE-3646-C1-I1-weak-var-cutoff-5",
    ],
)
def test_pca_full_threshold_rolling_prefix_invariance(cutoff_idx, scaler_type, base_matrix, expected_n):
    """(NERE-3609 C4 / NERE-3646 C1 / I1): full-threshold rolling PCA preserves bit-identical prefix under truncation and +1e6 future perturbation."""
    dates = pd.bdate_range("2024-04-01", periods=11)
    stocks = ["S1", "S2", "S3"]
    cols = [f"f{k + 1}" for k in range(base_matrix.shape[1])]
    n_rows = len(dates) * len(stocks)
    if scaler_type == "none":
        base = np.tile(base_matrix, (int(np.ceil(n_rows / len(base_matrix))), 1))[:n_rows]
    else:
        base = np.vstack([base_matrix + 0.15 * k for k in range(7)])[:n_rows]
    idx = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock_code"])
    panel = pd.DataFrame(base, index=idx, columns=cols)
    panels = {col: panel[col].unstack("stock_code") for col in panel.columns}
    y = pd.DataFrame(0.0, index=dates, columns=stocks)
    avail = pd.DataFrame({s: dates for s in stocks}, index=dates)
    cfg = SynthesisConfig(
        method="pca",
        training_window=4,
        update_frequency=2,
        min_observations=6,
        min_training_dates=4,
        scaler_type=scaler_type,
        pca_n_components=None,
        pca_variance_threshold=1.0,
    )

    def _run_panel(src_panels, n_days):
        comp = FactorComposer(
            cfg,
            SimpleNamespace(get_factor_values=lambda factor_name, **kw: src_panels[factor_name].iloc[:n_days]),
        )
        out = comp.synthesize_factors(
            cols, y.iloc[:n_days], str(dates[0].date()), str(dates[n_days - 1].date()),
            composite_factor_name="pca_full", target_available_at=avail.iloc[:n_days], trading_calendar=dates[:n_days],
        )
        return comp, out

    comp_full, out_full = _run_panel(panels, len(dates))
    assert comp_full.get_explained_variance("pca_full")["n_components"] == expected_n

    cutoff = dates[cutoff_idx]
    comp_trunc, out_trunc = _run_panel(panels, cutoff_idx + 1)
    assert comp_trunc.get_explained_variance("pca_full")["n_components"] == expected_n
    assert_frame_equal(out_full.loc[:cutoff], out_trunc, check_exact=True)

    perturbed = {k: df.copy() for k, df in panels.items()}
    for col_i, col in enumerate(cols):
        perturbed[col].loc[dates[cutoff_idx + 1 :], "S1"] = 1e6 * (col_i + 1)
        perturbed[col].loc[dates[cutoff_idx + 1 :], "S2"] = -1e6 * (col_i + 1)
        perturbed[col].loc[dates[cutoff_idx + 1 :], "S3"] = 0.5e6 * (col_i + 1)
    _, out_perturbed = _run_panel(perturbed, len(dates))
    assert_frame_equal(out_full.loc[:cutoff], out_perturbed.loc[:cutoff], check_exact=True)
    assert not np.allclose(out_full.loc[dates[cutoff_idx + 1 :]], out_perturbed.loc[dates[cutoff_idx + 1 :]])
