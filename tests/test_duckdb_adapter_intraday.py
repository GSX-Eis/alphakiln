from __future__ import annotations

from pathlib import Path
import logging
import sys
from types import MethodType

import duckdb
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from market_db_samples import declare_market_db
from utils.duckdb_adapter import DataCache, DuckDBAdapter
import slots.jq_ashare_local  # noqa: F401
from utils.factor_base import FactorBase


def test_5m_end_date_is_inclusive_without_reading_next_day(tmp_path: Path) -> None:
    db_path = tmp_path / "prices.duckdb"
    conn = duckdb.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE price_data_5m (
            date TIMESTAMP, stock_code VARCHAR, close DOUBLE, factor DOUBLE
        )
        """
    )
    conn.execute(
        """
        INSERT INTO price_data_5m VALUES
          ('2025-12-31 14:55:00', 'B', 2, 1),
          ('2025-12-31 09:35:00', 'A', 1, 1),
          ('2026-01-01 09:35:00', 'A', 3, 1)
        """
    )
    conn.close()

    adapter = DuckDBAdapter(str(db_path), use_cache=False)
    result = adapter.fetch_price_data(
        ["B", "A"], "2025-12-31", "2025-12-31", ["close", "factor"], "5m"
    )
    adapter.close()

    assert result[["code", "date"]].to_records(index=False).tolist() == [
        ("A", pd.Timestamp("2025-12-31 09:35:00")),
        ("B", pd.Timestamp("2025-12-31 14:55:00")),
    ]
    assert result.attrs["_sorted_by_code_date"] is True


def test_factor_base_5m_read_keeps_full_end_day(tmp_path) -> None:
    db = tmp_path / 'prices.duckdb'
    with duckdb.connect(str(db)) as conn:
        declare_market_db(conn, 'cn_equity')
        conn.execute("CREATE TABLE price_data_5m(date TIMESTAMP, stock_code VARCHAR, close DOUBLE)")
        conn.execute("INSERT INTO price_data_5m VALUES ('2025-12-30 14:55', 'A', 0), "
                     "('2025-12-31 14:55', 'A', 1), ('2026-01-01 09:35', 'A', 2)")
    factor = FactorBase(None, 'IntradayBoundary', '2025-12-31', '2025-12-31',
                        stock_pool=['A'], data_frequency='5m', pit_enabled=False,
                        duckdb_path=str(db), data_bindings={})
    try:
        result = factor._fetch_raw_data_duckdb(['close'], 'price_data')
        assert result['date'].tolist() == [pd.Timestamp('2025-12-31 14:55')]
        assert result['close'].tolist() == [1.0]
    finally:
        factor._duckdb_adapter.close()


def test_factor_base_honors_non_factor_duckdb_table() -> None:
    class Adapter:
        duckdb_path = None

        def fetch_table_data(self, **kwargs):
            assert kwargs["table_name"] == "valuation_daily"
            return pd.DataFrame(
                {"date": pd.to_datetime(["2025-12-31"]), "code": ["A"], "capitalization": [1.0]}
            )

    factor = FactorBase(None, "table-probe", "2025-12-31", "2025-12-31", stock_pool=["A"],
                        pit_enabled=False, data_bindings={})
    factor._duckdb_adapter = Adapter()

    result = factor._fetch_raw_data_duckdb(["capitalization"], "valuation_daily")

    assert result["capitalization"].tolist() == [1.0]


def test_oversize_dataframe_is_not_copied_into_cache() -> None:
    cache = DataCache(max_size_mb=0.0001)
    key = ("binding", "table", (), "2020-01-01", "2020-01-02", ("value",))
    cache.put(key, pd.DataFrame({"value": range(100)}))
    assert cache.get(key) is None


def test_declared_stock_chunks_are_enabled_only_after_exact_equivalence() -> None:
    class Independent(FactorBase):
        STOCK_CHUNK_INDEPENDENT = True

    factor = Independent.__new__(Independent)
    factor.data_frequency = "5m"
    factor.all_stocks = ["E", "D", "C", "B", "A"]
    factor.logger = logging.getLogger("chunk-test")

    def independent(self, force_recalculate=False):
        del force_recalculate
        self.last_performance_metrics = {}
        return pd.DataFrame(
            {code: [float(ord(code))] for code in self.all_stocks},
            index=pd.to_datetime(["2024-01-02"]),
        )

    factor.get_factor_values_unfiltered = MethodType(independent, factor)
    result = factor.get_factor_values_unfiltered_chunked(2)

    assert result.columns.tolist() == ["A", "B", "C", "D", "E"]
    assert factor.last_performance_metrics["stock_chunk_mode"] == "verified"
    assert factor.all_stocks == ["E", "D", "C", "B", "A"]


def test_cross_sectional_factor_falls_back_to_full_universe() -> None:
    factor = FactorBase.__new__(FactorBase)
    factor.data_frequency = "5m"
    factor.all_stocks = ["A", "B", "C", "D", "E"]
    factor.logger = logging.getLogger("chunk-fallback-test")

    def cross_sectional(self, force_recalculate=False):
        del force_recalculate
        self.last_performance_metrics = {}
        return pd.DataFrame(
            {code: [float(len(self.all_stocks))] for code in self.all_stocks},
            index=pd.to_datetime(["2024-01-02"]),
        )

    factor.get_factor_values_unfiltered = MethodType(cross_sectional, factor)
    result = factor.get_factor_values_unfiltered_chunked(2)

    assert result.iloc[0].tolist() == [5.0] * 5
    assert factor.last_performance_metrics["stock_chunk_mode"] == "fallback_full"
    assert factor.all_stocks == ["A", "B", "C", "D", "E"]


class _StockChunkProbe(FactorBase):
    def _get_raw_data_for_factor(self):
        self.fetch_universes.append(tuple(self.all_stocks))
        return pd.DataFrame({'date': pd.to_datetime(['2024-01-02'] * len(self.all_stocks)),
                             'code': self.all_stocks,
                             'close': [20. if code == 'E' else 10. for code in self.all_stocks]})

    def calculate_factor(self, data):
        return data.pivot(index='date', columns='code', values='close')


class _IndependentStockChunkProbe(_StockChunkProbe):
    STOCK_CHUNK_INDEPENDENT = True


@pytest.mark.parametrize('parent', [_StockChunkProbe, _IndependentStockChunkProbe])
def test_equal_probe_stocks_cannot_authorize_cross_section_chunks(parent):
    class CrossSection(parent):
        # An inherited declaration must not authorize this changed formula.
        def calculate_factor(self, data):
            wide = super().calculate_factor(data)
            return wide.sub(wide.mean(axis=1), axis=0)

    factor = CrossSection(None, 'review', '2024-01-02', '2024-01-02',
                          stock_pool=list('ABCDE'), data_frequency='5m', pit_enabled=False, data_bindings={})
    factor.fetch_universes = []
    expected = factor.get_factor_values_unfiltered()
    factor.fetch_universes.clear()
    actual = factor.get_factor_values_unfiltered_chunked(2)
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert actual.iloc[0].tolist() == [-2., -2., -2., -2., 8.]
    assert factor.fetch_universes == [tuple('ABCDE')]
    assert factor.last_performance_metrics['stock_chunk_mode'] == 'fallback_full'
    assert factor.all_stocks == list('ABCDE')


@pytest.mark.parametrize('declaration', [False, 1, 'true', None])
def test_stock_chunk_opt_in_requires_explicit_true(declaration):
    class Probe(_StockChunkProbe):
        STOCK_CHUNK_INDEPENDENT = declaration
    factor = Probe(None, 'review', '2024-01-02', '2024-01-02',
                   stock_pool=list('ABCDE'), data_frequency='5m', pit_enabled=False, data_bindings={})
    factor.fetch_universes = []
    factor.get_factor_values_unfiltered_chunked(2)
    assert factor.fetch_universes == [tuple('ABCDE')]
    assert factor.last_performance_metrics['stock_chunk_mode'] == 'fallback_full'


def test_explicit_independent_factor_keeps_exact_stock_chunks():
    factor = _IndependentStockChunkProbe(None, 'review', '2024-01-02', '2024-01-02',
                stock_pool=list('ABCDE'), data_frequency='5m', pit_enabled=False, data_bindings={})
    factor.fetch_universes = []
    expected = factor.get_factor_values_unfiltered()
    factor.fetch_universes.clear()
    actual = factor.get_factor_values_unfiltered_chunked(2)
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert [len(stocks) for stocks in factor.fetch_universes] == [4, 2, 2, 1]
    assert factor.last_performance_metrics['stock_chunk_mode'] == 'verified'
    assert factor.all_stocks == list('ABCDE')


@pytest.mark.parametrize('records_metrics', [True, False])
def test_overridden_unfiltered_entry_is_not_implicitly_time_chunked(records_metrics):
    class Override(_StockChunkProbe):
        STOCK_CHUNK_INDEPENDENT = True
        def get_factor_values_unfiltered(self, force_recalculate=False):
            if records_metrics:
                return super().get_factor_values_unfiltered(force_recalculate)
            return self.calculate_factor(self._get_raw_data_for_factor())
    factor = Override(None, 'review', '2024-01-02', '2024-01-02',
                      stock_pool=list('ABCDE'), data_frequency='5m', pit_enabled=False, data_bindings={})
    factor.fetch_universes = []
    factor.get_factor_values_unfiltered_chunked(2)
    assert factor.fetch_universes == [tuple('ABCDE')]
    assert factor.last_performance_metrics['stock_chunk_mode'] == 'fallback_full'


@pytest.mark.parametrize('stage', ['probe_full', 'probe_chunk', 'comparison', 'remaining'])
@pytest.mark.parametrize('failure_type', [RuntimeError, KeyboardInterrupt, SystemExit])
def test_stock_chunk_failure_restores_original_universe(stage, failure_type, monkeypatch):
    factor = _IndependentStockChunkProbe(None, 'review', '2024-01-02', '2024-01-02',
                 stock_pool=list('ABCDE'), data_frequency='5m', pit_enabled=False, data_bindings={})
    factor.fetch_universes = []
    original_stocks = factor.all_stocks
    failure = failure_type('simulated interruption')
    fetch = factor._get_raw_data_for_factor
    target = {'probe_full': tuple('ABCD'), 'probe_chunk': tuple('AB'), 'remaining': ('E',)}
    def interrupted_fetch():
        if tuple(factor.all_stocks) == target.get(stage):
            raise failure
        return fetch()
    monkeypatch.setattr(factor, '_get_raw_data_for_factor', interrupted_fetch)
    if stage == 'comparison':
        def interrupted_comparison(*args, **kwargs):
            raise failure
        monkeypatch.setattr(pd.testing, 'assert_frame_equal', interrupted_comparison)
    with pytest.raises(failure_type) as caught:
        factor.get_factor_values_unfiltered_chunked(2)
    assert caught.value is failure
    assert factor.all_stocks is original_stocks
    assert factor.all_stocks == list('ABCDE')


@pytest.mark.parametrize('failure_type', [None, RuntimeError, KeyboardInterrupt])
def test_stock_probe_fallback_receives_full_universe_and_preserves_errors(failure_type, monkeypatch):
    factor = _IndependentStockChunkProbe(None, 'review', '2024-01-02', '2024-01-02',
                 stock_pool=list('ABCDE'), data_frequency='5m', pit_enabled=False, data_bindings={})
    factor.fetch_universes = []
    original_stocks = factor.all_stocks
    expected = factor.get_factor_values_unfiltered()
    def mismatch(*args, **kwargs):
        raise AssertionError('simulated mismatch')
    monkeypatch.setattr(pd.testing, 'assert_frame_equal', mismatch)
    failure = failure_type('fallback failed') if failure_type else None
    original_compute = factor.get_factor_values_unfiltered
    def compute(force_recalculate=False):
        if factor.all_stocks is original_stocks:
            assert force_recalculate is True
            if failure is not None: raise failure
            return expected
        return original_compute(force_recalculate=force_recalculate)
    monkeypatch.setattr(factor, 'get_factor_values_unfiltered', compute)
    if failure_type:
        with pytest.raises(failure_type) as caught:
            factor.get_factor_values_unfiltered_chunked(2)
        assert caught.value is failure
    else:
        assert factor.get_factor_values_unfiltered_chunked(2) is expected
        assert factor.last_performance_metrics['stock_chunk_mode'] == 'fallback_full'
    assert factor.all_stocks is original_stocks


@pytest.mark.parametrize("minimum", [0, 4, 5, 6])
def test_prepared_chunks_apply_minimum_to_total_input(minimum):
    factor = _StockChunkProbe(None, 'minimum', '2024-01-02', '2024-01-02',
        stock_pool=list('ABCDE'), data_frequency='5m', pit_enabled=False, data_bindings={})
    factor.fetch_universes = []
    expected = factor.get_factor_values_unfiltered()
    original_stocks = factor.all_stocks
    calls = []
    def calculate(data):
        calls.append(len(data))
        return factor.calculate_factor(data)
    actual = factor._get_factor_values_from_prepared_stock_chunks(
        2, lambda data: data, calculate, min_total_rows=minimum)
    if minimum <= 5:
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)
        assert calls == [5]
    else:
        assert actual.empty and calls == []
    assert factor.all_stocks is original_stocks


def test_prepared_calculation_sees_complete_original_universe():
    factor = _StockChunkProbe(None, 'universe', '2024-01-02', '2024-01-02',
        stock_pool=list('EDCBA'), data_frequency='5m', pit_enabled=False, data_bindings={})
    factor.fetch_universes = []
    original_stocks = factor.all_stocks
    def calculate(data):
        assert factor.all_stocks is original_stocks
        assert not factor.use_dynamic_pool
        return factor.calculate_factor(data).reindex(columns=factor.all_stocks)
    actual = factor._get_factor_values_from_prepared_stock_chunks(2, lambda data: data, calculate)
    assert actual.columns.tolist() == original_stocks
    assert actual.notna().all().all()
    assert factor.all_stocks is original_stocks


@pytest.mark.parametrize('empty_mode', ['raw', 'prepared', 'minimum'])
def test_prepared_empty_run_replaces_previous_metrics(empty_mode):
    factor = _StockChunkProbe(None, 'metrics', '2024-01-02', '2024-01-02',
        stock_pool=list('ABCDE'), data_frequency='5m', pit_enabled=False, data_bindings={})
    factor.fetch_universes = []
    factor._get_factor_values_from_prepared_stock_chunks(2, lambda data: data, factor.calculate_factor)
    factor.last_performance_metrics['previous_run_only'] = True
    prepare = lambda data: data
    if empty_mode == 'raw': factor._get_raw_data_for_factor = lambda: pd.DataFrame()
    if empty_mode == 'prepared': prepare = lambda data: pd.DataFrame()
    def unexpected(data): raise AssertionError('empty run must not calculate')
    actual = factor._get_factor_values_from_prepared_stock_chunks(2, prepare, unexpected,
        min_total_rows=6 if empty_mode == 'minimum' else 0)
    metrics = factor.last_performance_metrics
    assert actual.empty
    assert 'previous_run_only' not in metrics
    assert metrics['raw_rows'] == (0 if empty_mode == 'raw' else 5)
    assert metrics['prepared_rows'] == (5 if empty_mode == 'minimum' else 0)
    assert metrics['calculate_seconds'] == 0
    assert metrics['total_seconds'] > 0


@pytest.mark.parametrize('stage', ['raw_fetch', 'pit', 'prepare', 'calculate'])
@pytest.mark.parametrize('failure_type', [RuntimeError, KeyboardInterrupt])
def test_prepared_failure_keeps_current_metrics_and_restores_state(stage, failure_type):
    factor = _StockChunkProbe(None, 'failure', '2024-01-02', '2024-01-02',
        stock_pool=list('ABCDE'), data_frequency='5m', pit_enabled=True, data_bindings={})
    factor.fetch_universes = []
    factor.use_dynamic_pool = True
    factor.dynamic_pool_mode = 'both'
    original_stocks = factor.all_stocks
    factor.last_performance_metrics = {'previous_run_only': True, 'raw_rows': 999}
    failure = failure_type('stage failed')
    fetch = factor._get_raw_data_for_factor
    def fail(*args): raise failure
    if stage == 'raw_fetch': factor._get_raw_data_for_factor = fail
    factor._apply_pit_adjustment = fail if stage == 'pit' else lambda data: data
    prepare = fail if stage == 'prepare' else lambda data: data
    calculate = fail if stage == 'calculate' else factor.calculate_factor
    with pytest.raises(failure_type) as caught:
        factor._get_factor_values_from_prepared_stock_chunks(2, prepare, calculate)
    assert caught.value is failure
    assert factor.all_stocks is original_stocks
    assert factor.use_dynamic_pool is True and factor.dynamic_pool_mode == 'both'
    metrics = factor.last_performance_metrics
    assert 'previous_run_only' not in metrics
    assert metrics['raw_rows'] == (0 if stage == 'raw_fetch' else 5 if stage == 'calculate' else 2)
    assert metrics['prepared_rows'] == (5 if stage == 'calculate' else 0)
    assert metrics[f'{stage}_seconds'] > 0
    assert metrics['total_seconds'] >= metrics[f'{stage}_seconds']


def test_prepared_stock_chunks_and_chunked_5m_enforce_true_pit_without_f_end_or_split_jump(tmp_path: Path) -> None:
    """Spec-First CE-6: chunked & prepared-chunk 5m entries match full true PIT across splits."""
    dates, stocks = pd.bdate_range('2024-01-02', periods=4), ['A', 'B', 'C']
    rows = [
        (code, day + hm, (100.0 + s_idx * 10.0 + d_idx + 0.1 * b_idx) / (fv := (2.0 if (code == 'A' and d_idx >= 2) else 1.0)), 1000.0 * fv, fv)
        for d_idx, day in enumerate(dates)
        for s_idx, code in enumerate(stocks)
        for b_idx, hm in enumerate((pd.Timedelta(hours=9, minutes=35), pd.Timedelta(hours=14, minutes=55)))
    ]
    db = tmp_path / 'chunk_pit.duckdb'
    with duckdb.connect(str(db)) as conn:
        declare_market_db(conn, 'cn_equity')
        conn.from_df(pd.DataFrame(rows, columns=['stock_code', 'date', 'close', 'volume', 'factor'])).create('price_data_5m')

    class _ChunkedNonI7Factor(FactorBase):
        STOCK_CHUNK_INDEPENDENT = True
        def __init__(self, *args, **kwargs):
            self.fetch_batches: list[tuple[str, ...]] = []
            super().__init__(*args, **kwargs)
        def _get_raw_data_for_factor(self):
            self.fetch_batches.append(tuple(self.all_stocks))
            return self._fetch_raw_data(['close', 'volume'], table_name='price_data')
        def _prepare(self, data: pd.DataFrame) -> pd.DataFrame:
            if data.empty:
                return pd.DataFrame()
            w = data.assign(date=pd.to_datetime(data['date']).dt.normalize())
            return w.groupby(['date', 'code'], as_index=False)['close'].mean()
        def _calc_prepared(self, daily: pd.DataFrame) -> pd.DataFrame:
            wide = daily.pivot(index='date', columns='code', values='close').sort_index()
            return wide.rolling(2, min_periods=2).mean() - wide
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return self._calc_prepared(self._prepare(data))

    with duckdb.connect(str(db), read_only=True) as conn:
        full_f = _ChunkedNonI7Factor(conn, 'chunk_full', '2024-01-02', '2024-01-05', stock_pool=stocks, data_frequency='5m', pit_enabled=True)
        full_out = full_f.get_factor_values()
        pd.testing.assert_frame_equal(full_f.get_factor_values_unfiltered_chunked(2), full_out, check_exact=True)
        full_f.fetch_batches.clear()
        prep_out = full_f._get_factor_values_from_prepared_stock_chunks(2, full_f._prepare, full_f._calc_prepared)
        pd.testing.assert_frame_equal(prep_out, full_out, check_exact=True)
        assert full_f.fetch_batches == [('A', 'B'), ('C',)]
        trunc_prep = _ChunkedNonI7Factor(conn, 'chunk_tr', '2024-01-02', '2024-01-03', stock_pool=stocks, data_frequency='5m', pit_enabled=True)._get_factor_values_from_prepared_stock_chunks(2, full_f._prepare, full_f._calc_prepared)
        pd.testing.assert_frame_equal(prep_out.loc[prep_out.index <= pd.Timestamp('2024-01-03')], trunc_prep, check_exact=True)


def test_pit_chunk_window_uses_shared_dates_and_bounded_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """B1, B2, B6: shared dates, causal min_total_rows, and O(S*D) managed staging in chunked PIT."""
    monkeypatch.setenv('TASK_MANAGER_ROOT', str(tmp_path))
    d = pd.bdate_range('2024-01-02', periods=3)
    raw = pd.DataFrame({'date': [*d, *d, d[0], d[2]], 'code': ['A'] * 3 + ['B'] * 3 + ['C'] * 2, 'close': [100., 101., 102., 200., 201., 202., 10., 20.], 'factor': 1.})
    class F(FactorBase):
        STOCK_CHUNK_INDEPENDENT = True
        def _get_raw_data_for_factor(self): return raw.loc[raw.code.isin(self.all_stocks)].copy()
        def prepare(self, x):
            x = x.sort_values(['code', 'date']).copy(); x['v'] = x.groupby('code').close.transform(lambda s: s.rolling(2).mean())
            return x[['date', 'code', 'v']]
        def calc(self, x): return x.pivot(index='date', columns='code', values='v')
        def calculate_factor(self, x): return self.calc(self.prepare(x))
    f = F(None, 'gap', '2024-01-02', '2024-01-04', stock_pool=['A', 'B', 'C'], data_bindings={}, data_frequency='5m', pit_enabled=True, pit_window=2)
    full = f.get_factor_values()
    chunk = f.get_factor_values_unfiltered_chunked(1)
    assert f.last_performance_metrics['stock_chunk_mode'] == 'fallback_full'
    prep = f._get_factor_values_from_prepared_stock_chunks(1, f.prepare, f.calc)
    assert pd.isna(full.loc[d[2], 'C'])
    pd.testing.assert_frame_equal(chunk, full, check_exact=True)
    pd.testing.assert_frame_equal(prep, full, check_exact=True)

    # B6: 6 days x 3 chunks => linear raw_c*.pkl count == 3, .managed-output.json present during run, auto-cleaned on exit
    d6 = pd.bdate_range('2024-01-02', periods=6)
    raw6 = pd.DataFrame([(c, dt, 10. + i, 1.) for c in ('A', 'B', 'C') for i, dt in enumerate(d6)], columns=['code', 'date', 'close', 'factor'])
    f6 = F(None, 'mem', '2024-01-02', '2024-01-09', stock_pool=['A', 'B', 'C'], data_bindings={}, data_frequency='5m', pit_enabled=True)
    f6._get_raw_data_for_factor = lambda: raw6.loc[raw6.code.isin(f6.all_stocks)].copy()
    peak_rows, staged_files, seen_markers, orig_to_pickle = [], [], [], pd.DataFrame.to_pickle
    def _spy_pickle(self_df, path, *args, **kwargs):
        p = Path(path)
        if p.name.startswith(('raw_c', 'prep_c')):
            staged_files.append(p.name)
            seen_markers.append((p.parent / '.managed-output.json').is_file())
        return orig_to_pickle(self_df, path, *args, **kwargs)
    monkeypatch.setattr(pd.DataFrame, 'to_pickle', _spy_pickle)
    pd.testing.assert_frame_equal(
        f6._get_factor_values_from_prepared_stock_chunks(1, f6.prepare, lambda x: (peak_rows.append(len(x)), f6.calc(x))[1]),
        f6.get_factor_values(), check_exact=True,
    )
    assert max(peak_rows) <= len(raw6) and len(staged_files) == 3 and all(seen_markers)
    assert not list((tmp_path / 'tmp').glob('pit-prepared-chunks-*'))

    # B2: causal prefix min_total_rows
    raw2 = pd.DataFrame({'date': list(d) * 2, 'code': ['A'] * 3 + ['B'] * 3, 'close': [10., 20., 30., 100., 110., 120.], 'factor': 1.})
    class FMin(FactorBase):
        MIN_REQUIRED_ROWS = 5
        def _get_raw_data_for_factor(self): return raw2.loc[raw2.code.isin(self.all_stocks)].copy()
        def calc(self, x): return x.pivot(index='date', columns='code', values='close')
        def calculate_factor(self, x): return self.calc(x) if len(x) >= self.MIN_REQUIRED_ROWS else pd.DataFrame()
    fm = FMin(None, 'min', '2024-01-02', '2024-01-04', stock_pool=['A', 'B'], data_bindings={}, pit_enabled=True)
    full2 = fm.get_factor_values()
    assert full2.index.tolist() == [d[2]]
    pd.testing.assert_frame_equal(fm._get_factor_values_from_prepared_stock_chunks(1, lambda x: x, fm.calc, min_total_rows=5), full2)


def test_windowed_pit_stock_chunk_rejects_false_independence() -> None:
    d = pd.bdate_range('2024-01-02', periods=3)
    raw = pd.DataFrame({'date': list(d) * 3, 'code': ['A'] * 3 + ['B'] * 3 + ['C'] * 3,
        'close': [10., 11., 12., 100., 101., 102., 1000., 1001., 1002.], 'factor': 1.})
    class F(FactorBase):
        STOCK_CHUNK_INDEPENDENT = True
        def _get_raw_data_for_factor(self):
            return raw.loc[raw.code.isin(self.all_stocks)].copy()
        def calculate_factor(self, x):
            w = x.pivot(index='date', columns='code', values='close')
            return w.sub(w.mean(axis=1), axis=0)
    f = F(None, 'xs', '2024-01-02', '2024-01-04', stock_pool=['A', 'B', 'C'],
        data_bindings={}, data_frequency='5m', pit_enabled=True, pit_window=2)
    expected = f.get_factor_values_unfiltered()
    actual = f.get_factor_values_unfiltered_chunked(1)
    pd.testing.assert_frame_equal(actual, expected)
    assert f.last_performance_metrics['stock_chunk_mode'] == 'fallback_full'


def test_prepared_pit_single_day_chunk_is_prefix_invariant(tmp_path, monkeypatch):
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    monkeypatch.setenv("TASK_MANAGER_ROOT", str(tmp_path))
    d = pd.bdate_range("2024-01-02", periods=4)
    raw = pd.DataFrame({"date": [d[0], d[3], *d], "code": ["A", "A"] + ["B"] * 4,
        "close": [10., 11., 20., 21., 22., 23.], "factor": 1.})
    class F(FactorBase):
        def _get_raw_data_for_factor(self): return self.raw.loc[self.raw.code.isin(self.all_stocks)].copy()
        def prepare(self, x): return x.assign(v=x.close * (1 + (x.attrs.get("pit_as_of", x.date.max()) - x.date).dt.days))
        def calc(self, x):
            w = x.pivot(index="date", columns="code", values="v")
            return (w * 0 + w.sum().sum()).tail(1)
        def calculate_factor(self, x): return self.calc(self.prepare(x))
        def _get_prepared_stock_chunk_spec(self): return self.prepare, self.calc, "two_stage", 0
    f = F(None, "age", "2024-01-02", "2024-01-05", stock_pool=["A", "B"],
        data_bindings={}, pit_enabled=True, pit_window=3)
    f.raw = raw
    assert verify_factor_causality(f, n_truncations=2, seed=42, chunk_size=1).ok
    all_out = f.get_factor_values_unfiltered_chunked(1)
    f.raw = raw.loc[raw.date <= d[2]]
    assert verify_factor_causality(f, n_truncations=2, seed=42, chunk_size=1).ok
    got = f.get_factor_values_unfiltered_chunked(1)
    assert got.B.tolist() == all_out.loc[:d[2], "B"].tolist() == [30., 81., 154.]


def test_ashare_cross_entry_daily_parity_with_splits_and_suspensions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC5 (I4/I5/I7): daily cross-entry parity under splits, suspensions, and c_i scaling."""
    from calendar_test_support import seed_calendar
    from market_db_samples import declare_market_db

    monkeypatch.setenv("TASK_MANAGER_ROOT", str(tmp_path))
    dates, stocks = pd.bdate_range("2024-01-02", periods=8), ["000001.XSHE", "000002.XSHE", "600000.XSHG", "600519.XSHG"]
    rows = []
    for s_idx, code in enumerate(stocks):
        for d_idx, d in enumerate(dates):
            if s_idx == 0 and d_idx in (3, 4):
                continue
            f = 1.0 if d_idx < 4 else (2.0 if s_idx == 0 else (3.0 if s_idx == 1 and d_idx >= 6 else 1.5))
            px = (20.0 + s_idx * 5.0 + d_idx * (0.5 + 0.1 * s_idx)) / f
            vol = (1000.0 + s_idx * 200.0) * f
            rows.append((code, d, px, px * 1.01, px * 0.99, px, vol, px * vol, f))
    raw_daily = pd.DataFrame(rows, columns=["stock_code", "date", "open", "high", "low", "close", "volume", "money", "factor"])

    class _NonI7CrossEntryFactor(FactorBase):
        STOCK_CHUNK_INDEPENDENT = True
        def _get_raw_data_for_factor(self): return self._fetch_raw_data(["close", "volume"], table_name="price_data")
        def prepare(self, x):
            x = x.sort_values(["code", "date"]).copy()
            x["v"] = x.groupby("code")["close"].transform(lambda s: s.rolling(2, min_periods=2).mean() - s)
            return x[["date", "code", "v"]]
        def calc(self, x): return x.pivot(index="date", columns="code", values="v").sort_index()
        def calculate_factor(self, x): return self.calc(self.prepare(x))
        def _get_prepared_stock_chunk_spec(self): return (self.prepare, self.calc, "two_stage", 0)

    db_path = tmp_path / "cross_entry_daily.duckdb"
    scale_map = {"000001.XSHE": 0.13, "000002.XSHE": 4.2, "600000.XSHG": 11.5, "600519.XSHG": 0.37}
    scaled_daily = raw_daily.assign(factor=raw_daily["factor"] * raw_daily["stock_code"].map(scale_map))
    with duckdb.connect(str(db_path)) as conn:
        declare_market_db(conn, "cn_equity"); seed_calendar(conn, "2023-12-01", "2024-02-01")
        conn.from_df(raw_daily).create("price_data_daily"); conn.from_df(scaled_daily).create("price_data_scaled")

    s_str, e_str = dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d")
    with duckdb.connect(str(db_path), read_only=True) as conn:
        f = _NonI7CrossEntryFactor(conn, "cross", s_str, e_str, stock_pool=stocks, data_bindings={}, pit_enabled=True)
        out_gfv = f.get_factor_values(force_recalculate=True).sort_index().sort_index(axis=1)
        for other in (
            f.get_factor_values_unfiltered(force_recalculate=True),
            f.get_factor_values_unfiltered_chunked(2),
            f._get_factor_values_from_prepared_stock_chunks(2, f.prepare, f.calc),
        ):
            pd.testing.assert_frame_equal(out_gfv, other.sort_index().sort_index(axis=1), check_exact=False, rtol=1e-12, atol=1e-12)
        out_sc = _NonI7CrossEntryFactor(conn, "cross_sc", s_str, e_str, stock_pool=stocks, price_table="price_data_scaled", data_bindings={}, pit_enabled=True).get_factor_values(force_recalculate=True).sort_index().sort_index(axis=1)
        pd.testing.assert_frame_equal(out_gfv, out_sc, check_exact=False, rtol=1e-10, atol=1e-10)


@pytest.fixture
def _ashare_5m_bar_route_db():
    from data_pipeline.loaders.market_bar_importer import import_market_bars
    from market_db_samples import declare_equity_bars
    from utils.session_calendar import SessionCalendar

    cal = SessionCalendar("XSHG", "2024-01-02", "2024-01-02")
    bar_times = cal.bar_grid("5min", "2024-01-02", "2024-01-02")["timestamp_utc"].iloc[:3]
    bar_rows = []
    for sym, f_list, susp in (("000001.XSHE", [1.0, 2.0, 2.0], {1}), ("000002.XSHE", [1.0, 1.5, 3.0], set())):
        for idx, ts in enumerate(bar_times):
            if idx in susp:
                continue
            fv, px = f_list[idx], (30.0 + idx * 1.5) / f_list[idx]
            bar_rows.append(dict(timestamp_utc=ts, instrument_id=sym, frequency="5min", open=px, high=px, low=px, close=px, volume=1000.0 * fv, source="SYNTHETIC", data_version="v1", factor=fv))
    meta = pd.DataFrame([dict(instrument_id=sym, asset_class="equity", exchange="XSHE" if sym.endswith(".XSHE") else "XSHG", timezone="Asia/Shanghai", contract_expiry=None, price_adjustment="split_dividend_factor", point_value=1.0, calendar_id="XSHG", rth_reference_calendar="XSHG") for sym in ("000001.XSHE", "000002.XSHE")])
    with duckdb.connect(":memory:") as conn:
        declare_equity_bars(conn); import_market_bars(conn, pd.DataFrame(bar_rows), meta, legacy_compatibility=False)
        yield conn, cal, bar_times


def test_ashare_bar_route_parity_with_splits_suspensions_and_scale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _ashare_5m_bar_route_db,
) -> None:
    """AC5 (I4/I5/I7): 5m Bar route parity under splits, suspensions, and c_i scaling."""
    import numpy as np

    monkeypatch.setenv("TASK_MANAGER_ROOT", str(tmp_path))
    conn, cal, bar_times = _ashare_5m_bar_route_db

    class _BarNonI7Factor(FactorBase):
        def calculate_factor(self, data):
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data.groupby("instrument_id")["close"].transform(lambda x: x.ffill().rolling(2, min_periods=1).mean()) - data["close"])

    run = lambda tag: _BarNonI7Factor(conn, tag, "2024-01-02", "2024-01-02", stock_pool=["000001.XSHE", "000002.XSHE"], data_frequency="5m", analysis_mode="time_series", data_version="v1", session_calendar=cal, pit_enabled=True).get_factor_values(force_recalculate=True).reindex(index=bar_times)
    bar_base = run("bar_base")
    for sym, c_i in (("000001.XSHE", 0.25), ("000002.XSHE", 6.5)):
        conn.execute("UPDATE market_bars_5min SET factor = factor * ? WHERE instrument_id = ?", [c_i, sym])
    bar_scaled = run("bar_scaled")
    pd.testing.assert_frame_equal(bar_base, bar_scaled, check_exact=False, rtol=1e-10, atol=1e-10)
    assert np.isnan(bar_base.loc[bar_times[1], "000001.XSHE"])
    assert bar_base.loc[bar_times[2], "000001.XSHE"] == pytest.approx(((30.0 / 2.0 + 33.0 / 2.0) / 2.0) - 33.0 / 2.0, abs=1e-10)


@pytest.mark.parametrize("suspension_mode", ["omitted_row", "paused_unobserved_row"])
def test_ashare_suspension_across_split_and_pool_reentry_ce4_i4(suspension_mode: str) -> None:
    """Spec-First CE-4 (, I4): suspension across split + dynamic pool exit/re-entry parity."""
    import numpy as np

    dates = pd.bdate_range("2024-01-02", periods=16)
    rows = []
    for idx, d in enumerate(dates):
        if idx in (4, 5, 6):
            if suspension_mode == "paused_unobserved_row":
                rows.append({"date": d, "code": "A", "close": np.nan, "volume": np.nan, "money": 0.0, "factor": 1.0})
        else:
            f_a = 1.0 if idx < 5 else 2.0
            px_a = (20.0 + idx) / f_a
            rows.append({"date": d, "code": "A", "close": px_a, "volume": 1000.0 * f_a, "money": px_a * 1000.0 * f_a, "factor": f_a})
        rows.extend([
            {"date": d, "code": "B", "close": 30.0 + idx, "volume": 500.0, "money": (30.0 + idx) * 500.0, "factor": 1.0},
            {"date": d, "code": "C", "close": 40.0 + idx, "volume": 800.0, "money": (40.0 + idx) * 800.0, "factor": 1.0},
        ])
    panel = pd.DataFrame(rows)
    pools = {dates[0].strftime("%Y-%m-%d"): ["A", "B", "C"], dates[4].strftime("%Y-%m-%d"): ["B", "C"], dates[8].strftime("%Y-%m-%d"): ["A", "B", "C"]}

    class _PoolNonI7Factor(FactorBase):
        def __init__(self, *args, src_df: pd.DataFrame, **kwargs):
            self._src_df = src_df; super().__init__(*args, **kwargs)
        def _get_raw_data_for_factor(self): return self._src_df.loc[self._src_df["code"].isin(self.all_stocks)].copy()
        def calculate_factor(self, data):
            w = data.pivot(index="date", columns="code", values="close").sort_index()
            return w.rolling(3, min_periods=3).mean() - w

    kw = dict(use_dynamic_pool=True, stock_pools_by_period=pools, dynamic_pool_mode="factor", data_bindings={}, pit_enabled=True)
    eval_dates = pd.DatetimeIndex(dates[3:])
    f = _PoolNonI7Factor(None, "ce4_pool", dates[3].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d"), src_df=panel, **kw)
    gfv = f.get_factor_values(force_recalculate=True)
    reb = f._get_factor_values_by_rebalance_pool(3, rebalance_only=False)
    assert list(reb.index) == list(eval_dates) and set(reb.columns) == {"A", "B", "C"}
    assert eval_dates.isin(gfv.index).all() and set(gfv.columns) == {"A", "B", "C"}
    pd.testing.assert_frame_equal(gfv.loc[eval_dates, ["A", "B", "C"]], reb.loc[eval_dates, ["A", "B", "C"]], check_exact=True)
    assert reb.loc[dates[3], "A"] == pytest.approx(-1.0, abs=1e-12)
    assert reb.loc[dates[4]:dates[7], "A"].isna().all() and reb.loc[dates[4]:dates[7], ["B", "C"]].notna().all().all()
    assert reb.loc[dates[9], "A"] == pytest.approx(-0.5, abs=1e-12) and reb.loc[dates[10], "A"] == pytest.approx(-0.5, abs=1e-12)

    f_trunc = _PoolNonI7Factor(None, "ce4_trunc", dates[3].strftime("%Y-%m-%d"), dates[6].strftime("%Y-%m-%d"), src_df=panel.loc[panel["date"] <= dates[6]].copy(), **kw)
    reb_trunc = f_trunc._get_factor_values_by_rebalance_pool(3, rebalance_only=False)
    assert list(reb_trunc.index) == list(dates[3:7]) and set(reb_trunc.columns) == {"A", "B", "C"}
    pd.testing.assert_frame_equal(reb.loc[dates[3:7], ["A", "B", "C"]], reb_trunc[["A", "B", "C"]], check_exact=True, check_names=False)

    reb_only = f._get_factor_values_by_rebalance_pool(3, rebalance_only=True)
    assert list(reb_only.index) == [dates[3], dates[7]]
    assert pd.isna(reb_only.loc[dates[3], "A"])
    pd.testing.assert_series_equal(gfv.loc[dates[3], ["B", "C"]], reb_only.loc[dates[3], ["B", "C"]], check_exact=True)
    pd.testing.assert_series_equal(gfv.loc[dates[7], ["A", "B", "C"]], reb_only.loc[dates[7], ["A", "B", "C"]], check_exact=True)


def test_ce2_holiday_5m_cache_key_and_calendar_subset_with_end_of_day_bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Spec-First CE-2 (, I2): 2021-01-01 holiday + weekend 5m cache key parity and zero ghost bars."""
    from utils.data_revision import advance_revision
    from utils.session_calendar import SessionCalendar

    cal = SessionCalendar("XSHG", "2020-12-31", "2021-01-06")
    valid_grid = cal.bar_grid("5min", "2020-12-31", "2021-01-05")
    # Legacy A-share 5m panels anchor timestamps at bar end (09:35..15:00) while bar_grid yields bar start.
    valid_ts = pd.to_datetime(valid_grid["timestamp_utc"]).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None) + pd.Timedelta(minutes=5)
    valid_sessions = cal.sessions("2020-12-31", "2021-01-05")
    # Include 2020-12-31, skip 2021-01-01..03 (holiday/weekend), include 2021-01-04..05, plus 2021-01-06 bar to guard cutoff.
    sample_ts = [
        pd.Timestamp("2020-12-31 14:55:00"),
        pd.Timestamp("2021-01-04 09:35:00"),
        pd.Timestamp("2021-01-04 15:00:00"),
        pd.Timestamp("2021-01-05 09:35:00"),
        pd.Timestamp("2021-01-05 15:00:00"),
        pd.Timestamp("2021-01-06 09:35:00"),
    ]
    rows = pd.DataFrame({
        "date": sample_ts,
        "stock_code": ["A"] * len(sample_ts),
        "close": [10.0, 11.0, 11.5, 12.0, 12.5, 99.0],
        "volume": [100.0] * len(sample_ts),
        "money": [1000.0] * len(sample_ts),
        "factor": [1.0] * len(sample_ts),
    })
    db_path = tmp_path / "holiday_5m.duckdb"
    with duckdb.connect(str(db_path)) as conn:
        declare_market_db(conn, "cn_equity")
        conn.from_df(rows).create("price_data_5m")
        advance_revision(conn)

    adapter = DuckDBAdapter(str(db_path), use_cache=True, data_bindings={})
    try:
        assert (
            adapter._build_cache_key("price_data_5m", ["A"], "2020-12-31", "2021-01-05", ["close"])
            == adapter._build_cache_key("price_data_5m", ["A"], "2020-12-31", "2021-01-05 23:59:59", ["close"])
            == adapter._build_cache_key("price_data_5m", ["A"], "2020-12-31 00:00:00", "2021-01-05 23:59:59.999999", ["close"])
        )
        base = adapter.fetch_price_data(["A"], "2020-12-31", "2021-01-05", ["close"], frequency="5m")
        assert base["date"].isin(valid_ts).all()
        assert base["date"].dt.normalize().isin(valid_sessions).all()
        assert (base["date"] < pd.Timestamp("2021-01-06 00:00:00")).all()

        monkeypatch.setattr(adapter, "_query_from_duckdb", lambda *a, **kw: pytest.fail("expected cache hit for 23:59:59 bound"))
        cached = adapter.fetch_price_data(["A"], "2020-12-31 00:00:00", "2021-01-05 23:59:59.999999", ["close"], frequency="5m")
        pd.testing.assert_frame_equal(cached, base, check_exact=True)
    finally:
        adapter.close()

    class _Eod5mFactor(FactorBase):
        def _get_raw_data_for_factor(self):
            orig_end = self.end_date
            self.end_date = f"{orig_end} 23:59:59.999999"
            try:
                return self._fetch_raw_data(["close"], table_name="price_data")
            finally:
                self.end_date = orig_end

        def calculate_factor(self, data):
            return data.pivot(index="date", columns="code", values="close").sort_index()

    fac = _Eod5mFactor(
        None, "eod_5m", "2020-12-31", "2021-01-05",
        stock_pool=["A"], data_frequency="5m", pit_enabled=False,
        duckdb_path=str(db_path), data_bindings={},
    )
    try:
        out = fac.get_factor_values(force_recalculate=True)
        assert out.index.isin(valid_ts).all()
        assert (out.index < pd.Timestamp("2021-01-06 00:00:00")).all()
        assert out["A"].tolist() == [10.0, 11.0, 11.5, 12.0, 12.5]
    finally:
        fac._duckdb_adapter.close()
