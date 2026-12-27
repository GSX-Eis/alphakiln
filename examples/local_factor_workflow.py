"""Synthetic CSV -> DuckDB -> factors -> composite -> labels -> JoinQuant bundle."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import importlib.util
import json
import logging
from pathlib import Path
import sys
from types import SimpleNamespace

FACTOR_SOURCE = '''from utils.factor_base import FactorBase

def _session_prices(data, calendar):
    prices = data.pivot(index="date", columns="code", values="close").sort_index()
    if calendar is not None and not prices.empty:
        sessions = calendar.sessions(prices.index.min(), prices.index.max())
        prices = prices.reindex(sessions.rename("date"))
    return prices

class TutorialFast(FactorBase):
    def _get_raw_data_for_factor(self):
        return self._fetch_raw_data(["close", "factor"], table_name="price_data_daily")

    def calculate_factor(self, data):
        prices = _session_prices(data, self.session_calendar)
        return prices.pct_change(5, fill_method=None)

class TutorialSlow(FactorBase):
    def _get_raw_data_for_factor(self):
        return self._fetch_raw_data(["close", "factor"], table_name="price_data_daily")

    def calculate_factor(self, data):
        prices = _session_prices(data, self.session_calendar)
        return prices.pct_change(10, fill_method=None)

class TutorialComposite(FactorBase):
    def _get_raw_data_for_factor(self):
        return self._fetch_raw_data(["close", "factor"], table_name="price_data_daily")

    def calculate_factor(self, data):
        prices = _session_prices(data, self.session_calendar)
        # The generated strategy computes at context.previous_date.  Keep this
        # formula contemporaneous so that strategy execution on t uses the
        # same t-1 inputs as the offline synthesis signal on t.
        return (0.5 * prices.pct_change(5, fill_method=None)
                + 0.5 * prices.pct_change(10, fill_method=None))
'''


def run_workflow(output_dir: Path | None = None) -> dict:
    import duckdb
    import numpy as np
    import pandas as pd
    from backtest_and_analysis.factor_loader import FactorLoader
    from backtest_and_analysis.forward_returns_calculator import ForwardReturnsCalculator
    from data_pipeline.loaders.price_data_to_duckdb import DuckDBPriceImporter
    from factor_synthesis.pipeline.weighted_sum_method import run_weighted_sum_synthesis
    from targets.jq_cloud._build.compiler_pipeline import build_jq_strategy_main
    from utils.market_db import MarketDbProfile, init_market_db
    from utils.market_factor import MarketFactorValueStore
    from utils.session_calendar import SessionCalendar
    from utils.local_outputs import new_run_directory

    if output_dir is None:
        root = new_run_directory(Path("outputs/local-workflow"))
    else:
        root = Path(output_dir).resolve()
        root.mkdir(parents=True, exist_ok=False)
    daily = root / 'csv' / 'daily'
    daily.mkdir(parents=True)
    dates = pd.bdate_range('2024-01-02', periods=80)
    rng = np.random.default_rng(42)
    codes = [f'DEMO{i:03d}' for i in range(12)]
    # Full importer schema; no external data or private configuration.
    for code in codes:
        close = 100 * np.exp(rng.normal(0, .01, len(dates)).cumsum())
        pd.DataFrame(dict(date=dates, open=close, high=close, low=close, close=close,
                          volume=1000., money=1000*close, factor=1., paused=0,
                          high_limit=close*1.1, low_limit=close*.9, pre_close=close)).to_csv(daily/f'{code}.csv', index=False)
    market = root/'market.duckdb'
    # Declare the synthetic DuckDB with the public cn_equity/jq_ashare_local profile
    # contract before importing price tables so FactorBase reads work standalone.
    profile = MarketDbProfile(
        schema_version=1,
        db_id='cn_equity_tutorial_v1',
        market_domain='cn_equity',
        allowed_slot_providers=('jq_ashare_local',),
        asset_classes=('equity',),
        timezone='Asia/Shanghai',
        calendar_id='XSHG',
        calendar_source='local_crosschecked',
        calendar_coverage=f'{dates[0].date()}..{dates[-1].date()}',
        exchanges=('XSHG', 'XSHE'),
        exchange_aliases={'SSE': 'XSHG', 'SZSE': 'XSHE'},
        instrument_id_pattern=r'^DEMO\d{3}$',
        currency='CNY',
        frequencies=('1d',),
        session_views=('ETH',),
        market_rules={'st_filter': True, 'price_limit': True, 't_plus': 1},
        default_execution_profile='close_to_close',
        created_at_utc=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
    )
    init_market_db(market, profile)
    importer = DuckDBPriceImporter(str(market), export_parquet=False)
    importer.connect()
    try:
        importer.init_tables()
        files, successes, rows = importer.import_directory('daily', str(daily), 'price_data_daily')
        if files != len(codes) or successes != files or rows != len(dates)*len(codes):
            raise RuntimeError('Synthetic price import was incomplete')
    finally:
        importer.close()

    source = root/'user_factors.py'
    source.write_text(FACTOR_SOURCE)
    classes = {cls.__name__: cls for cls in FactorLoader.load_factor_class_from_file(str(source))}
    requirements = root/'requirements.json'
    requirements.write_text(json.dumps({'factors': {name: {'requirements': {'daily': {
        'min_days': 12, 'fields': ['close', 'factor']}}} for name in classes}}, indent=2))
    names = ['TutorialFast', 'TutorialSlow']
    store = MarketFactorValueStore(root/'market_factor_values')
    calendar = SessionCalendar(
        'TUTORIAL_SYNTHETIC', dates[0], dates[-1],
        custom_sessions={'timezone': 'UTC', 'weekdays': [0, 1, 2, 3, 4],
                         'segments': [{'open': '09:00', 'close': '16:00'}]},
    )
    local, loaded = {}, {}
    for name, cls in classes.items():
        factor = cls(None, name, str(dates[0].date()), str(dates[-1].date()),
                     stock_pool=codes, duckdb_path=str(market), pit_enabled=True, session_calendar=calendar)
        try:
            local[name] = factor.get_factor_values(force_recalculate=True)
            local[name].index = local[name].index.as_unit("ns")
            if name in names:
                receipt = factor.save_factor_values(store, factor_values=local[name])
                stored_rows = store.read_factor_values(factor_identity_hash=receipt.factor_identity_hash)
                loaded[name] = stored_rows.assign(date=pd.to_datetime(stored_rows.session_id)).pivot(
                    index='date', columns='instrument_id', values='factor_value',
                )
            else:
                composite = factor
        finally:
            factor.close()
    features = pd.DataFrame({name: values.rename_axis(index='date', columns='stock_code').stack()
                             for name, values in loaded.items()}).dropna().sort_index()
    features.to_csv(root/'features.csv')

    # Keep missing sessions in the panel until weighted_sum has applied its lag.
    sessions = calendar.sessions()
    grid = pd.MultiIndex.from_product([sessions, codes], names=['date', 'stock_code'])
    captured = []
    context = SimpleNamespace(logger=logging.getLogger(__name__), config={
        'factor_groups': {'tutorial': {'factors': names}},
        'output_settings': {'composite_factor_prefix': 'tutorial', 'weights_output_dir': str(root/'weights')},
        'performance_evaluation': {'skip_alphalens_analysis': True}},
        direct_analyze_composite_factor=lambda values, *_a, **_kw: captured.append(values))
    run_weighted_sum_synthesis(context, 'equal', {'factor_group': 'tutorial',
        'weights': dict.fromkeys(names, .5), 'preprocess': dict.fromkeys(names, 'none')}, features.reindex(grid))
    scores = captured[0].sort_index()
    # weighted_sum shifts the feature panel once.  A deployed strategy is
    # called on t with context.previous_date=t-1, which applies that same
    # delay without shifting the factor formula itself.
    deploy_values = (local['TutorialComposite'].reindex(sessions).shift(1)
                     .rename_axis(index='date', columns='stock_code').stack().sort_index())
    pd.testing.assert_series_equal(scores, deploy_values, check_names=False)
    scores.rename('score').to_csv(root/'scores.csv')
    composite.save_factor_values(store, factor_values=scores.unstack('stock_code'))

    with duckdb.connect(str(market), read_only=True) as connection:
        prices = connection.execute('SELECT date, stock_code, close, factor FROM price_data_daily').fetchdf()
    prices['adjusted_close'] = prices.close * prices.factor
    price_series = prices.set_index(['date','stock_code']).adjusted_close
    price_series.index.names = ['date','asset']
    # Explicit synthetic market for this generated tutorial, not a real A-share calendar.
    from utils.trading_calendar import TradingCalendar
    calendar = TradingCalendar(dates, dates.min(), dates.max(), 'TUTORIAL_SYNTHETIC')
    labels = ForwardReturnsCalculator(trading_calendar=calendar).calculate_forward_returns(price_series, (1,5), execution_lag=0)
    labels.index.names = ['date','stock_code']
    labels.to_csv(root/'labels.csv')
    paired = scores.rename('score').to_frame().join(labels).dropna()
    if paired.empty:
        raise RuntimeError('Composite and price-derived labels have no common observations')
    paired.to_csv(root/'evaluation_rows.csv')

    bundle = root/'joinquant_strategy.py'
    status = build_jq_strategy_main(['--public', '--factor-files', str(source), '--factors', 'TutorialComposite',
        '--requirements', str(requirements), '--single-file', '--out', str(bundle)])
    if status != 0 or not bundle.is_file():
        raise RuntimeError('JoinQuant bundle generation failed')
    compile(bundle.read_text(), str(bundle), 'exec')

    # Execute the emitted bundle with a local get_price implementation, rather
    # than only compiling it.  This asserts the strategy's previous_date
    # convention against the offline synthesis date convention.
    market_prices = prices.rename(columns={'stock_code': 'code'}).copy()

    def mock_get_price(security, end_date, count=None, start_date=None, fields=None, **_kwargs):
        securities = list(security) if isinstance(security, (list, tuple)) else [security]
        frame = market_prices[market_prices.code.isin(securities)].copy()
        frame = frame[frame.date <= pd.Timestamp(end_date).normalize()]
        if start_date is not None:
            frame = frame[frame.date >= pd.Timestamp(start_date).normalize()]
        elif count is not None:
            frame = (frame.sort_values(['code', 'date'])
                     .groupby('code', group_keys=False).tail(int(count)))
        price_fields = [field for field in (fields or ['close', 'factor']) if field in frame]
        return frame[['date', 'code', *price_fields]].reset_index(drop=True)

    # Compatibility aliases are process-global; restore them after local replay.
    aliases = ('factor_base', 'utils.factor_base', 'jq_adapter', 'utils.jq_adapter')
    missing = object()
    saved_modules = {name: sys.modules.get(name, missing) for name in aliases}
    try:
        spec = importlib.util.spec_from_file_location('tutorial_joinquant_strategy', bundle)
        bundle_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bundle_module)
        bundle_module.set_external_get_price(mock_get_price)

        class TutorialAdapter(bundle_module.JQFactorAdapter):
            def fetch_price(self, securities, end_date, fields):
                frame = super().fetch_price(securities, end_date, fields)
                # Restore missing sessions after PIT adjustment, before the bundle slices its window.
                days = sessions[(sessions >= frame.date.min()) & (sessions <= pd.Timestamp(end_date))]
                index = pd.MultiIndex.from_product([days, securities], names=['date', 'code'])
                return frame.set_index(['date', 'code']).reindex(index).reset_index()

        execution_date = pd.Timestamp(dates[-1])
        previous_date = pd.Timestamp(dates[-2])
        deployed = bundle_module.compute_factor_batch(
            {'TutorialComposite': bundle_module.TutorialComposite},
            bundle_module.FACTOR_REQUIREMENTS, bundle_module.FACTOR_DEPENDENCIES,
            codes, str(previous_date.date()), TutorialAdapter,
            windows=bundle_module.FACTOR_REQUIRED_WINDOWS,
        )['TutorialComposite'].sort_index()
        offline = scores.reindex(grid).xs(execution_date, level='date').sort_index()
        pd.testing.assert_series_equal(deployed, offline, check_names=False)
    finally:
        for name, original in saved_modules.items():
            if original is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original

    summary = {'data': 'synthetic', 'imported_rows': rows, 'factor_rows': len(features),
               'score_rows': len(scores), 'evaluation_rows': len(paired),
               'label_definition': 'adjusted_close[t + period] / adjusted_close[t] - 1',
               'signal_delay_sessions': 1, 'execution_lag': 0,
               'bundle_previous_date': str(previous_date.date()),
               'bundle_execution_date': str(execution_date.date()),
               'synthesis': 'equal weights; no model training', 'bundle': str(bundle)}
    (root/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, help='New directory (default: an isolated run under outputs/local-workflow)')
    args = parser.parse_args(argv)
    try:
        with redirect_stdout(sys.stderr):
            result = run_workflow(args.output_dir)
    except ModuleNotFoundError as exc:
        if exc.name not in {"sklearn", "dcor", "joblib", "threadpoolctl"}:
            raise
        parser.exit(
            1,
            "Install synthesis dependencies with python3 -m pip install '.[synthesis]' "
            "(from a local checkout) or python3 -m pip install 'alphakiln[synthesis]'\n",
        )
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f'Workflow failed: {exc}; use a new writable output directory and inspect the named input\n')
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
