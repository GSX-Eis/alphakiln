from utils.trading_calendar import TradingCalendar
import numpy as np
import pandas as pd
import threading
import time
import pytest

from backtest_and_analysis.alphalens_runner import AlphalensRunner
from backtest_and_analysis.forward_returns_calculator import ForwardReturnsCalculator


@pytest.mark.parametrize('precomputed', [False, True])
def test_runner_uses_real_sessions_and_requires_full_lagged_horizon(precomputed) -> None:
    dates = pd.bdate_range("2025-01-02", periods=60).delete(10)
    assets = [f"S{i:02d}" for i in range(10)]
    rng = np.random.default_rng(7)
    prices = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.02, (len(dates), len(assets))), axis=0)),
        index=dates,
        columns=assets,
    )
    factors = pd.DataFrame(
        rng.normal(size=(len(dates), len(assets))),
        index=dates,
        columns=assets,
    )
    pricing = prices.stack().reorder_levels([1, 0]).sort_index()
    pricing.index.names = ["asset", "date"]
    # Explicit fixture marks the omitted weekday as closed, independent of observations.
    pricing.attrs["trading_calendar"] = TradingCalendar(dates, dates.min(), dates.max())

    forward_returns = ForwardReturnsCalculator().calculate_forward_returns(pricing, (20,)) if precomputed else None
    results = AlphalensRunner(periods=(20,)).run(factors, pricing, forward_returns, max_loss=21 / len(dates))

    assert results["ic"].index.max() == dates[-22]
    assert len(results["ic"].dropna()) == len(dates) - 21
    assert results['ic'].attrs['trading_calendar'].fingerprint == pricing.attrs['trading_calendar'].fingerprint
    from utils.duckdb_results_writer import DuckDBResultsWriter
    monthly = object.__new__(DuckDBResultsWriter)._calculate_monthly_metrics(results['ic'])
    assert monthly.ic_t_stat.notna().all()


def test_alignment_keeps_future_prices_without_inventing_weekdays() -> None:
    price_dates = pd.bdate_range("2025-01-02", periods=30).delete(10)
    factor_dates = price_dates[::5]
    runner = AlphalensRunner(periods=(20,))

    factors, prices = runner._fix_business_day_alignment(
        pd.DataFrame({"S": range(len(factor_dates))}, index=factor_dates),
        pd.DataFrame({"S": range(len(price_dates))}, index=price_dates),
    )

    assert factors.index.equals(factor_dates)
    assert prices.index.equals(price_dates)
    assert prices.index.max() > factors.index.max()


def test_forward_return_cache_is_single_writer_and_source_versioned(tmp_path, monkeypatch) -> None:
    calculator = ForwardReturnsCalculator(cache_dir=str(tmp_path))
    dates = pd.bdate_range("2025-01-02", periods=8)
    pricing = pd.DataFrame({"A": range(10, 18)}, index=dates).stack()
    pricing.index.names = ["date", "asset"]
    pricing.attrs["trading_calendar"] = TradingCalendar(dates, dates.min(), dates.max())
    calls = 0

    original = calculator.calculate_forward_returns

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        time.sleep(0.03)
        return original(*args, **kwargs)

    monkeypatch.setattr(calculator, "calculate_forward_returns", counted)
    outputs = []

    def load(signature):
        outputs.append(
            calculator.calculate_or_load_forward_returns(
                pricing,
                ["A"],
                "2025-01-02",
                "2025-01-13",
                (1,),
                source_signature=signature,
            )
        )

    threads = [threading.Thread(target=load, args=("source-v1",)) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert calls == 1
    pd.testing.assert_frame_equal(outputs[0], outputs[1])

    load("source-v2")
    assert calls == 2


@pytest.mark.parametrize('cached', [False, True])
@pytest.mark.parametrize('bad', [0., -1., np.inf, -np.inf, 'bad', True, 1+2j])
def test_invalid_prices_raise_with_keys(tmp_path, cached, bad):
    dates = pd.bdate_range('2024-01-02', periods=4)
    pricing = pd.Series([100., bad, 110., 121.], dtype=object,
        index=pd.MultiIndex.from_product([['A'], dates], names=['asset', 'date']))
    calculator = ForwardReturnsCalculator(str(tmp_path), trading_calendar=TradingCalendar(dates, dates.min(), dates.max()))
    with pytest.raises(ValueError, match='Invalid price.*2024-01-03.*A'):
        if cached:
            calculator.calculate_or_load_forward_returns(pricing, ['A'], str(dates.min()), str(dates.max()), (1,), 0)
        else:
            calculator.calculate_forward_returns(pricing, (1,), 0)
    assert not list(tmp_path.glob('forward_returns_*.pkl'))


@pytest.mark.parametrize('kind', ['empty', 'missing', 'too_short', 'disjoint'])
def test_no_valid_labels_raises(kind):
    dates = pd.bdate_range('2024-01-02', periods=4)
    values = {'empty': [], 'missing': [np.nan]*4, 'too_short': [100.], 'disjoint': [100., np.nan, 110., np.nan]}[kind]
    pricing = pd.Series(values, dtype=float, index=pd.MultiIndex.from_product([['A'], dates[:len(values)]], names=['asset','date']))
    calc = ForwardReturnsCalculator(trading_calendar=TradingCalendar(dates, dates.min(), dates.max()))
    with pytest.raises(ValueError, match='未能计算出任何前瞻收益率'):
        calc.calculate_forward_returns(pricing, (1,), 0)


def test_missing_prices_and_unavailable_long_horizon_remain_missing():
    dates = pd.bdate_range('2024-01-02', periods=4)
    pricing = pd.Series([100., pd.NA, 110., 121.], dtype='Float64',
        index=pd.MultiIndex.from_product([['A'], dates], names=['asset', 'date']))
    calc = ForwardReturnsCalculator(trading_calendar=TradingCalendar(dates, dates.min(), dates.max()))
    result = calc.calculate_forward_returns(pricing, (1, 20), 0)
    assert result.index.tolist() == [(dates[2], 'A')]
    assert result.iloc[0]['1D'] == pytest.approx(.1)
    assert result['20D'].isna().all()


def test_old_price_contract_cache_cannot_bypass_validation(tmp_path):
    import hashlib
    import pickle
    dates = pd.bdate_range('2024-01-02', periods=4)
    pricing = pd.Series([100., 0., 110., 121.], index=pd.MultiIndex.from_product([['A'], dates], names=['asset','date']))
    calendar = TradingCalendar(dates, dates.min(), dates.max())
    signature = hashlib.sha256(calendar.fingerprint.encode() + pd.util.hash_pandas_object(pricing, index=True).values.tobytes()).hexdigest()
    old_data = dict(code_list=['A'], start_date='2024-01-02', end_date='2024-01-05', periods=[1], source_signature=signature)
    key = hashlib.md5(str(old_data).encode()).hexdigest() + '_lag0'
    stale = tmp_path / f'forward_returns_{key}.pkl'
    stale.write_bytes(pickle.dumps(pd.DataFrame({'1D': [-1.]})))
    original = stale.read_bytes()
    calc = ForwardReturnsCalculator(str(tmp_path), trading_calendar=calendar)
    with pytest.raises(ValueError, match='Invalid price'):
        calc.calculate_or_load_forward_returns(pricing, ['A'], '2024-01-02', '2024-01-05', (1,), 0)
    assert stale.read_bytes() == original


def test_alphalens_does_not_hide_invalid_price_failure():
    dates = pd.bdate_range('2024-01-02', periods=30)
    assets = list('ABCDE')
    wide = pd.DataFrame(100.+np.arange(150).reshape(30,5), index=dates, columns=assets)
    wide.iloc[10,0] = 0.
    pricing = wide.stack().swaplevel()
    pricing.index.names = ['asset','date']
    pricing.attrs['trading_calendar'] = TradingCalendar(dates, dates.min(), dates.max())
    factors = pd.DataFrame(np.tile(np.arange(5), (30,1)), index=dates, columns=assets)
    with pytest.raises(ValueError, match='Invalid price'):
        AlphalensRunner(periods=(1,)).run(factors, pricing)


@pytest.fixture
def cached_returns_case(tmp_path):
    dates = pd.bdate_range('2024-01-02', periods=8)
    pricing = pd.Series(np.arange(8)+100., index=pd.MultiIndex.from_product(
        [['A'], dates], names=['asset', 'date']))
    calc = ForwardReturnsCalculator(str(tmp_path), trading_calendar=TradingCalendar(dates, dates.min(), dates.max()))
    def load(data=pricing, periods=(1, 3)):
        return calc.calculate_or_load_forward_returns(data, ['A'], '2024-01-02', '2024-01-11', periods, 0)
    return calc, pricing, load, tmp_path


def test_cache_does_not_hide_changed_index_semantics(cached_returns_case):
    calc, pricing, load, _ = cached_returns_case
    load()
    renamed = pricing.rename_axis(['date', 'asset'])
    with pytest.raises(ValueError, match='无法解析的日期'):
        load(renamed)
    # A real level swap, including its values, remains valid.
    reordered = pricing.swaplevel().sort_index()
    pd.testing.assert_frame_equal(load(reordered), calc.calculate_forward_returns(reordered, (1, 3), 0))


def test_cached_period_order_matches_direct_calculation(cached_returns_case, monkeypatch):
    calc, pricing, load, _ = cached_returns_case
    load()
    expected = calc.calculate_forward_returns(pricing, (3, 1), 0)
    pd.testing.assert_frame_equal(load(periods=(3, 1)), expected)
    pd.testing.assert_frame_equal(load(periods=(3, 1, 3)), expected)
    monkeypatch.setattr(calc, 'calculate_forward_returns', lambda *a: pytest.fail('valid cache should hit'))
    pd.testing.assert_frame_equal(load(periods=(3, 1, 3)), expected)


def test_object_price_types_cannot_bypass_validation(cached_returns_case):
    _, pricing, load, _ = cached_returns_case
    numeric = pricing.astype(object)
    load(numeric)
    text = numeric.astype(str).astype(object)
    # pandas' object hashing alone treats these different inputs identically.
    assert pd.util.hash_pandas_object(numeric).equals(pd.util.hash_pandas_object(text))
    with pytest.raises(ValueError, match='Invalid price'):
        load(text)


@pytest.mark.parametrize('kind', [
    'object', 'empty', 'flat_index', 'index_names', 'duplicate_index',
    'null_asset', 'string_dates', 'wrong_columns', 'column_order',
    'infinite', 'text', 'boolean', 'complex', 'empty_row', 'truncated_pickle',
])
def test_malformed_return_cache_is_recomputed(cached_returns_case, monkeypatch, kind):
    import pickle
    calc, pricing, load, folder = cached_returns_case
    expected = load()
    bad = expected.copy()
    if kind == 'object': bad = 'not a DataFrame'
    elif kind == 'empty': bad = bad.iloc[:0]
    elif kind == 'flat_index': bad = bad.reset_index(drop=True)
    elif kind == 'index_names': bad = bad.rename_axis(['asset', 'date'])
    elif kind == 'duplicate_index': bad = pd.concat([bad, bad.iloc[:1]])
    elif kind == 'null_asset':
        bad.index = pd.MultiIndex.from_arrays([bad.index.get_level_values(0), [None]*len(bad)], names=['date','asset'])
    elif kind == 'string_dates':
        bad.index = pd.MultiIndex.from_arrays([bad.index.get_level_values(0).astype(str), bad.index.get_level_values(1)], names=['date','asset'])
    elif kind == 'wrong_columns': bad = bad.rename(columns={'1D':'2D'})
    elif kind == 'column_order': bad = bad[['3D','1D']]
    elif kind == 'infinite': bad.iloc[0,0] = np.inf
    elif kind == 'text': bad = bad.astype(str)
    elif kind == 'boolean': bad = bad.notna()
    elif kind == 'complex': bad = bad.astype(complex)
    elif kind == 'empty_row': bad.iloc[0,:] = np.nan
    path = next(folder.glob('forward_returns_*.pkl'))
    path.write_bytes(b'broken pickle' if kind == 'truncated_pickle' else pickle.dumps(bad))
    calls = []
    original = calc.calculate_forward_returns
    def calculate(*args):
        calls.append(1)
        return original(*args)
    monkeypatch.setattr(calc, 'calculate_forward_returns', calculate)
    pd.testing.assert_frame_equal(load(), expected)
    assert calls == [1]
    pd.testing.assert_frame_equal(load(), expected)
    assert calls == [1]


def test_direct_cache_reader_rejects_wrong_object(cached_returns_case):
    calc, _, _, _ = cached_returns_case
    calc.save_to_cache('wrong', 'not a DataFrame')
    assert calc.load_from_cache('wrong') is None


def test_forward_returns_labels_with_runner_keep_1d_stats_invariant_across_periods() -> None:
    """Sparse forward_returns from _label_daily must not change 1D quantiles or 1D stats when 5D is added."""
    dates = pd.bdate_range("2024-01-02", periods=16, name="date")
    assets = list("ABCDEFG")
    prices = pd.DataFrame(
        {
            asset: 100.0 * (1.0 + 0.003 * (idx + 1)) ** np.arange(len(dates))
            for idx, asset in enumerate(assets)
        },
        index=dates,
    )
    # At t0=dates[0] (lag=1 -> entry dates[1]): A misses 1D exit (dates[2]) only;
    # G misses entry (dates[1]) so both 1D and 5D are absent for G at t0.
    prices.loc[dates[2], "A"] = np.nan
    prices.loc[dates[1], "G"] = np.nan

    pricing = prices.stack().reorder_levels([1, 0]).sort_index()
    pricing.index.names = ["asset", "date"]
    calendar = TradingCalendar(dates, dates.min(), dates.max())
    pricing.attrs["trading_calendar"] = calendar

    calc = ForwardReturnsCalculator(trading_calendar=calendar)
    ret_1d = calc.calculate_forward_returns(pricing, (1,), execution_lag=1)
    ret_15d = calc.calculate_forward_returns(pricing, (1, 5), execution_lag=1)

    t0 = dates[0]
    assert (t0, "A") not in ret_1d.index
    assert (t0, "A") in ret_15d.index and pd.isna(ret_15d.loc[(t0, "A"), "1D"]) and pd.notna(ret_15d.loc[(t0, "A"), "5D"])
    assert (t0, "G") not in ret_1d.index and (t0, "G") not in ret_15d.index

    factors = pd.DataFrame(np.tile([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0], (len(dates), 1)), index=dates, columns=assets)
    factor_series = factors.stack()
    factor_series.index.names = ["date", "asset"]

    r_1d = AlphalensRunner(n_quantiles=3, periods=(1,), execution_lag=1)
    r_15d = AlphalensRunner(n_quantiles=3, periods=(1, 5), execution_lag=1)

    clean_1d = r_1d._prepare_factor_data_with_precomputed_returns(factor_series, ret_1d)
    clean_15d = r_15d._prepare_factor_data_with_precomputed_returns(factor_series, ret_15d)
    pd.testing.assert_series_equal(
        clean_1d.loc[t0, "factor_quantile"],
        clean_15d.loc[t0].loc[clean_1d.loc[t0].index, "factor_quantile"],
        check_exact=True,
    )
    assert clean_1d.loc[t0, "factor_quantile"].tolist() == [2, 2, 3, 3, 3]

    res_1d = r_1d.run(factors, pricing, ret_1d, max_loss=1.0)
    res_15d = r_15d.run(factors, pricing, ret_15d, max_loss=1.0)
    np.testing.assert_allclose(res_1d["ic"].loc[t0, "1D"], res_15d["ic"].loc[t0, "1D"], rtol=0, atol=1e-12)
    q_1d = res_1d["quantile_returns"]["1D"].xs(t0, level="date").dropna().sort_index()
    q_15d = res_15d["quantile_returns"]["1D"].xs(t0, level="date").dropna().sort_index()
    pd.testing.assert_series_equal(q_1d, q_15d, rtol=0, atol=1e-12, check_names=False)


def _make_multi_futures_roll_slot(base_slot, dates: pd.DatetimeIndex, roll_gap: float, *, profile=None):
    """Build a 2-instrument (RB, HC) continuous futures slot with an injected roll gap on roll_idx."""
    from dataclasses import replace
    from types import SimpleNamespace
    from utils.slots.contracts import ExecutionProfile

    roll_idx = 12
    grid = base_slot.calendar.bar_grid("1d", dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d"))
    ts_by_session = dict(zip(grid.session_id, grid.timestamp_utc))

    # Construct daily bars per instrument; RB and HC stay mild inside contracts,
    # while RB jumps by +roll_gap (e.g. +50%) on roll_idx when rolling RB2605 -> RB2610.
    rows = []
    for pos, day in enumerate(dates):
        sid, ts = day.strftime("%Y-%m-%d"), ts_by_session[day.strftime("%Y-%m-%d")]
        rb_base, hc_base = 100.0 * (1.01 ** pos), 200.0 * (1.005 ** pos)
        specs = (
            ("RB", rb_base if pos < roll_idx else rb_base * (1.0 + roll_gap), "RB2605.SHFE" if pos < roll_idx else "RB2610.SHFE"),
            ("HC", hc_base if pos < roll_idx + 5 else hc_base * (1.0 + roll_gap), "HC2605.SHFE" if pos < roll_idx + 5 else "HC2610.SHFE"),
        )
        for inst, px, concrete in specs:
            rows.append({
                "timestamp_utc": ts, "session_id": sid, "instrument_id": inst,
                "open": px, "high": px, "low": px, "close": px, "volume": 100.0,
                "concrete_instrument_id": concrete,
            })
    bars_df = pd.DataFrame(rows)

    class _MultiRollFeed:
        view = "ETH"

        def read_signal_bars(self, instruments, freq, *, start_utc, end_utc, as_of_utc):
            return self.read_execution_bars(
                instruments, freq, start_utc=start_utc, end_utc=min(end_utc, as_of_utc),
            )

        def read_execution_bars(self, instruments, freq, *, start_utc, end_utc):
            mask = (
                bars_df["instrument_id"].isin(list(instruments))
                & bars_df["timestamp_utc"].between(pd.Timestamp(start_utc), pd.Timestamp(end_utc))
            )
            return bars_df.loc[mask].reset_index(drop=True)

    if profile is None:
        profile = ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session", allow_short=True)
    micro = SimpleNamespace(execution_profile=profile, tradability_mask=base_slot.microstructure.tradability_mask)
    return replace(base_slot, slot_id="synthetic_cn_futures", bar_feed=_MultiRollFeed(), microstructure=micro)


@pytest.mark.parametrize("use_precomputed", [False, True], ids=["direct-runner", "precomputed-calc"])
@pytest.mark.parametrize(
    "profile_spec,expected_excess",
    [
        (("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session"), (1.01**2 - 1.005**2) / 2.0),
        (("open", "close", 1, -1, "percent", "require_complete_bars", "cross_session"), (1.01 - 1.005) / 2.0),
    ],
    ids=["close-decimal", "open-percent"],
)
def test_alphalens_and_synthesizer_exclude_futures_roll_gaps_for_multi_instrument_ic(
    tmp_path, use_precomputed, profile_spec, expected_excess
) -> None:
    """(I3): slot normalization handles percent/decimal once and excludes contract_roll jumps."""
    import logging
    import duckdb
    from calendar_test_support import seed_calendar
    from market_db_samples import declare_market_db
    from slots.jq_ashare_local import build_jq_ashare_local
    from utils.slots.contracts import ExecutionProfile
    from factor_synthesis.core.factor_data_loader import get_pricing_data
    import run_factor_synthesis

    dates_end = "2026-03-05"
    db_path = tmp_path / "futures_ic.duckdb"
    with duckdb.connect(str(db_path), config={"threads": 1}) as wconn:
        declare_market_db(wconn, "cn_equity")
        seed_calendar(wconn, "2026-01-05", dates_end)
    with duckdb.connect(str(db_path), read_only=True) as rconn:
        base_slot = build_jq_ashare_local(rconn, start="2026-01-05", end=dates_end)
    dates = base_slot.calendar.sessions()[:30]

    profile = ExecutionProfile(*profile_spec, allow_short=True)
    slot_zero = _make_multi_futures_roll_slot(base_slot, dates, roll_gap=0.0, profile=profile)
    slot_jump = _make_multi_futures_roll_slot(base_slot, dates, roll_gap=0.50, profile=profile)

    signal_dates = dates[:26]
    factors = pd.DataFrame({"RB": np.full(len(signal_dates), 2.0), "HC": np.full(len(signal_dates), 1.0)}, index=signal_dates)

    px_zero = get_pricing_data(None, "", ["RB", "HC"], signal_dates, slot=slot_zero, future_periods=3, pit_enabled=False)
    px_jump = get_pricing_data(None, "", ["RB", "HC"], signal_dates, slot=slot_jump, future_periods=3, pit_enabled=False)
    assert px_jump.attrs["concrete_instrument_id"].loc[dates[11], "RB"] == "RB2605.SHFE"
    assert px_jump.attrs["concrete_instrument_id"].loc[dates[12], "RB"] == "RB2610.SHFE"

    unprotected = AlphalensRunner(n_quantiles=2, periods=(2,), execution_lag=1).run(factors, px_jump, max_loss=0.99)
    assert unprotected["quantile_returns"]["2D"].xs(dates[10], level="date").max() > 0.20

    def _run_synth(slot, pricing):
        synth = object.__new__(run_factor_synthesis.FactorSynthesizer)
        synth.logger = logging.getLogger("test_futures_alphalens")
        synth.market_slot = slot
        synth.config = {
            "use_precomputed_returns": use_precomputed,
            "performance_evaluation": {
                "quantiles": 2,
                "ic_periods": [2],
                "forward_returns_cache_dir": str(tmp_path / f"cache_{id(slot)}"),
            },
        }
        return synth._run_alphalens_analysis(factors, pricing, "FUT_COMP", max_loss=0.99)

    res_zero = _run_synth(slot_zero, px_zero)
    res_jump = _run_synth(slot_jump, px_jump)
    assert res_zero is not None and res_jump is not None
    pd.testing.assert_frame_equal(res_zero["ic"], res_jump["ic"], rtol=0, atol=1e-12)
    pd.testing.assert_frame_equal(res_zero["ir"], res_jump["ir"], rtol=0, atol=1e-12)
    pd.testing.assert_frame_equal(res_zero["quantile_returns"], res_jump["quantile_returns"], rtol=0, atol=1e-12)
    # Hand-calculated non-roll cross-sectional excess quantile return on d[0] checks 100x scaling parity.
    q0 = res_jump["quantile_returns"]["2D"].xs(dates[0], level="date")
    np.testing.assert_allclose(q0.sort_index().to_numpy(), [-expected_excess, expected_excess], rtol=0, atol=1e-12)
    # Roll boundary dates[10] (RB2605 -> RB2610) is excluded by contract_roll labeling (Q2 absent, IC NaN).
    assert pd.isna(res_jump["ic"].loc[dates[10], "2D"])
    assert (2, dates[10]) not in res_jump["quantile_returns"].index


@pytest.mark.parametrize(
    "case_id,override,expect_error",
    [
        ("c1-return-unit-percent", {"return_unit": "percent"}, None),
        ("c2-exit-adjustment-1", {"exit_adjustment": 1}, None),
        ("c2-min-entry-offset-2", {"min_entry_offset_bars": 2}, "contract"),
        ("c2-commission-100bps", {"commission_bps": 100.0}, None),
        ("c2-slippage-100bps", {"slippage_bps": 100.0}, None),
        ("c2-none-vs-default", None, None),
    ],
)
def test_forward_return_cache_isolates_execution_profile_variants(
    tmp_path, monkeypatch, case_id, override, expect_error
) -> None:
    """NERE-3774 C1/C2 (I1, I2): cache key includes execution_profile fields and never cross-serves profiles."""
    from dataclasses import replace
    from utils.contracts.bar_contracts import ContractValidationError
    from utils.slots.contracts import ExecutionProfile

    dates = pd.bdate_range("2025-01-02", periods=5).delete(2)
    cal = TradingCalendar(dates, dates.min(), dates.max())
    idx = pd.MultiIndex.from_product([["A"], dates], names=["asset", "date"])
    base_profile = ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session")

    p_base = pd.Series([10.0, 10.5, 11.0, 12.5], index=idx)
    p_base.attrs["execution_profile"] = base_profile

    p_alt = pd.Series([10.0, 10.5, 11.0, 12.5], index=idx)
    if override is not None:
        p_alt.attrs["execution_profile"] = replace(base_profile, **override)

    calc = ForwardReturnsCalculator(cache_dir=str(tmp_path), trading_calendar=cal)
    calls = 0
    original = calc.calculate_forward_returns

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(calc, "calculate_forward_returns", counted)
    start_s, end_s = str(dates.min().date()), str(dates.max().date())

    res_base = calc.calculate_or_load_forward_returns(p_base, ["A"], start_s, end_s, (1,), execution_lag=1)
    assert calls == 1
    assert res_base.loc[(dates[0], "A"), "1D"] == pytest.approx((11.0 / 10.5) - 1.0, abs=1e-12)
    assert len(list(tmp_path.glob("forward_returns_*.pkl"))) == 1

    if expect_error == "contract":
        with pytest.raises(ContractValidationError):
            calc.calculate_or_load_forward_returns(p_alt, ["A"], start_s, end_s, (1,), execution_lag=1)
        assert calls == 2
        assert len(list(tmp_path.glob("forward_returns_*.pkl"))) == 1
        return

    res_alt = calc.calculate_or_load_forward_returns(p_alt, ["A"], start_s, end_s, (1,), execution_lag=1)
    assert calls == 2
    assert len(list(tmp_path.glob("forward_returns_*.pkl"))) == 2
    direct_alt = original(p_alt, (1,), execution_lag=1)
    pd.testing.assert_frame_equal(res_alt, direct_alt, rtol=0, atol=1e-12)
    if case_id == "c1-return-unit-percent":
        assert res_alt.loc[(dates[0], "A"), "1D"] == pytest.approx(((11.0 / 10.5) - 1.0) * 100.0, abs=1e-12)
        assert res_base.loc[(dates[0], "A"), "1D"] == pytest.approx((11.0 / 10.5) - 1.0, abs=1e-12)
    elif case_id == "c2-exit-adjustment-1":
        assert res_alt.loc[(dates[0], "A"), "1D"] == pytest.approx((12.5 / 10.5) - 1.0, abs=1e-12)

    # Re-reading p_base hits its own cache without recomputing or seeing p_alt values.
    res_base_again = calc.calculate_or_load_forward_returns(p_base, ["A"], start_s, end_s, (1,), execution_lag=1)
    assert calls == 2
    pd.testing.assert_frame_equal(res_base_again, res_base, rtol=0, atol=1e-12)


@pytest.mark.parametrize("bad_kind", ["dict", "str", "class_obj", "plain_object", "unserializable_dataclass"])
def test_forward_return_cache_bypasses_non_dataclass_profiles(tmp_path, bad_kind) -> None:
    """NERE-3774 C2: non-dataclass or unserializable execution_profile bypasses cache and never pollutes it."""
    from dataclasses import dataclass
    from utils.slots.contracts import ExecutionProfile

    @dataclass
    class _UnserializableProfile:
        payload: object

    dates = pd.bdate_range("2025-01-02", periods=4)
    cal = TradingCalendar(dates, dates.min(), dates.max())
    idx = pd.MultiIndex.from_product([["A"], dates], names=["asset", "date"])
    valid = pd.Series([10.0, 10.5, 11.0, 12.5], index=idx)
    valid.attrs["execution_profile"] = ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session")

    calc = ForwardReturnsCalculator(cache_dir=str(tmp_path), trading_calendar=cal)
    start_s, end_s = str(dates.min().date()), str(dates.max().date())
    calc.calculate_or_load_forward_returns(valid, ["A"], start_s, end_s, (1,), execution_lag=1)
    assert len(list(tmp_path.glob("forward_returns_*.pkl"))) == 1

    bad_profiles = {
        "dict": {"return_unit": "percent"},
        "str": "percent",
        "class_obj": ExecutionProfile,
        "plain_object": object(),
        "unserializable_dataclass": _UnserializableProfile(payload=object()),
    }
    dirty = pd.Series([10.0, 10.5, 11.0, 12.5], index=idx)
    dirty.attrs["execution_profile"] = bad_profiles[bad_kind]
    with pytest.raises(ValueError, match="Supply an ExecutionProfile"):
        calc.calculate_or_load_forward_returns(dirty, ["A"], start_s, end_s, (1,), execution_lag=1)
    assert len(list(tmp_path.glob("forward_returns_*.pkl"))) == 1


@pytest.mark.parametrize("meta_kind", ["recursive_dict", "unserializable_object"])
def test_cache_bypasses_unhashable_execution_profile_subclass_metadata(tmp_path, meta_kind) -> None:
    """NERE-3774 Gate 1 P1: valid ExecutionProfile subclass with cyclic/unserializable metadata bypasses cache."""
    from dataclasses import dataclass, field
    from utils.slots.contracts import ExecutionProfile

    @dataclass(frozen=True)
    class AnnotatedProfile(ExecutionProfile):
        metadata: dict = field(default_factory=dict)

    dates = pd.DatetimeIndex(["2025-01-02", "2025-01-03", "2025-01-07", "2025-01-08"])
    index = pd.MultiIndex.from_product([["A"], dates], names=["asset", "date"])
    prices = pd.Series([10.0, 10.5, 11.0, 12.5], index=index)
    profile = AnnotatedProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session")
    if meta_kind == "recursive_dict":
        profile.metadata["self"] = profile.metadata
    else:
        profile.metadata["obj"] = object()
    prices.attrs["execution_profile"] = profile
    cal = TradingCalendar(dates, dates[0], dates[-1])
    calc = ForwardReturnsCalculator(str(tmp_path), trading_calendar=cal)
    expected = calc.calculate_forward_returns(prices, (1,), 1)
    actual = calc.calculate_or_load_forward_returns(prices, ["A"], "2025-01-02", "2025-01-08", (1,), 1)
    pd.testing.assert_frame_equal(actual, expected)
    assert not list(tmp_path.glob("forward_returns_*.pkl"))


@pytest.mark.parametrize("return_unit", ["decimal", "percent"])
def test_forward_return_cache_prefix_invariance_with_execution_profile(tmp_path, return_unit) -> None:
    """NERE-3774 C3 (I1): truncation and extreme future mutations leave t <= T_1 labels strictly invariant."""
    from utils.slots.contracts import ExecutionProfile

    dates = pd.bdate_range("2025-01-02", periods=7).delete(2)
    cal = TradingCalendar(dates, dates.min(), dates.max())
    profile = ExecutionProfile("close", "close", 0, 0, return_unit, "endpoints_only", "cross_session")

    full_vals = [10.0, 10.5, 11.0, 12.5, 13.0, 14.0]
    perturbed_vals = [10.0, 10.5, 11.0, 12.5, 1e6, 1e6]
    cutoff_idx = 4  # T_1 = dates[3]; signal dates[0..1] exit on dates[2..3] <= T_1

    def _series(d_slice, vals):
        s = pd.Series(vals, index=pd.MultiIndex.from_product([["A"], d_slice], names=["asset", "date"]))
        s.attrs["execution_profile"] = profile
        return s

    s_full = _series(dates, full_vals)
    s_pert = _series(dates, perturbed_vals)
    s_trunc = _series(dates[:cutoff_idx], full_vals[:cutoff_idx])

    calc = ForwardReturnsCalculator(cache_dir=str(tmp_path), trading_calendar=cal)
    start_s, end_s, trunc_end_s = str(dates[0].date()), str(dates[-1].date()), str(dates[cutoff_idx - 1].date())

    res_full = calc.calculate_or_load_forward_returns(s_full, ["A"], start_s, end_s, (1,), execution_lag=1)
    res_pert = calc.calculate_or_load_forward_returns(s_pert, ["A"], start_s, end_s, (1,), execution_lag=1)
    res_trunc = calc.calculate_or_load_forward_returns(s_trunc, ["A"], start_s, trunc_end_s, (1,), execution_lag=1)
    direct_trunc = calc.calculate_forward_returns(s_trunc, (1,), execution_lag=1)

    prefix_keys = [(dates[0], "A"), (dates[1], "A")]
    pd.testing.assert_frame_equal(res_trunc, direct_trunc, rtol=0, atol=1e-12)
    pd.testing.assert_frame_equal(res_full.loc[prefix_keys], res_trunc.loc[prefix_keys], rtol=0, atol=1e-12)
    pd.testing.assert_frame_equal(res_pert.loc[prefix_keys], res_trunc.loc[prefix_keys], rtol=0, atol=1e-12)

