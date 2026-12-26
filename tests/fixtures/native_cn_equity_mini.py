"""Deterministic synthetic mini-DB builder for ``cn_equity_bars`` unit and invariant tests."""
from __future__ import annotations

from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from utils.bars.catalog import create_bar_table
from utils.market_db.profile import MarketDbProfile
from utils.market_db.storage import embed_market_db_profile
from utils.session_calendar import SessionCalendar
from utils.time_axis import BarSchedule

# 2026-01-05 (Mon) .. 2026-01-16 (Fri), with 2026-01-07 (Wed) closed as synthetic holiday
# and 2026-01-10..2026-01-11 closed as weekend (9 trading sessions across 2 trading weeks).
ALL_CALENDAR_DAYS: tuple[date, ...] = tuple(pd.date_range('2026-01-05', '2026-01-16').date)
CLOSED_DAYS: frozenset[date] = frozenset({date(2026, 1, 7), date(2026, 1, 10), date(2026, 1, 11)})
OPEN_DAYS: tuple[date, ...] = tuple(d for d in ALL_CALENDAR_DAYS if d not in CLOSED_DAYS)
INSTRUMENTS: tuple[str, ...] = ('000001.XSHE', '000002.XSHE', '600000.XSHG', '600001.XSHG')
SPLIT_DATE = date(2026, 1, 12)
DEFAULT_REF_DATE = date(2026, 1, 16)

_BAR_COLS = [
    'instrument_id', 'timestamp_utc', 'frequency', 'open', 'high', 'low', 'close', 'volume',
    'source', 'data_version', 'money', 'factor', 'n_source_bars', 'n_expected_bars', 'is_complete',
]


@lru_cache(maxsize=1)
def _cached_slot_timestamps() -> tuple[dict[date, datetime], dict[date, list[datetime]], list[tuple[str, datetime]]]:
    cal = SessionCalendar.from_verified_sessions(
        [pd.Timestamp(d) for d in OPEN_DAYS], '2026-01-05', '2026-01-16', calendar_id='XSHG', template_calendar='XSHG',
    )
    sched_1d, sched_5m, sched_1w = BarSchedule(cal, '1d'), BarSchedule(cal, '5min'), BarSchedule(cal, '1w')
    d_starts = {d: sched_1d.for_session(d.isoformat())['start_utc'].iloc[0].to_pydatetime() for d in OPEN_DAYS}
    m5_starts = {d: [ts.to_pydatetime() for ts in sched_5m.for_session(d.isoformat())['start_utc']] for d in OPEN_DAYS}
    wk_grid = cal.bar_grid('1w')
    w_starts = [(sid, sched_1w.for_session(sid)['start_utc'].iloc[0].to_pydatetime()) for sid in wk_grid['session_id']]
    return d_starts, m5_starts, w_starts


def make_cn_equity_bars_profile(
    *,
    db_id: str = 'cn_equity_jq_20y_v1',
    coverage_start: str = '2026-01-05',
    coverage_end: str = '2026-01-16',
    allowed_slot_providers: tuple[str, ...] = ('cn_equity_bars',),
) -> MarketDbProfile:
    return MarketDbProfile(
        schema_version=1,
        db_id=db_id,
        market_domain='cn_equity',
        allowed_slot_providers=allowed_slot_providers,
        asset_classes=('equity',),
        timezone='Asia/Shanghai',
        calendar_id='XSHG',
        calendar_source='local_crosschecked',
        calendar_coverage=f'{coverage_start}..{coverage_end}',
        exchanges=('XSHG', 'XSHE'),
        exchange_aliases={'SSE': 'XSHG', 'SZSE': 'XSHE'},
        instrument_id_pattern=r'^\d{6}\.(XSHG|XSHE)$',
        currency='CNY',
        frequencies=('1d', '5m', '15m', '30m', '60m', '1w'),
        session_views=('ETH',),
        market_rules={'st_filter': True, 'price_limit': True, 't_plus': 1, 'bars_per_session': {'5m': 48, '15m': 16, '30m': 8, '60m': 4}},
        default_execution_profile='close_to_close',
        created_at_utc='2026-12-26T00:00:00Z',
    )


def _bulk_insert(conn: duckdb.DuckDBPyConnection, table: str, cols: list[str], rows: list[tuple[Any, ...]]) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows, columns=cols)
    conn.register('_tmp_ins', df)
    try:
        col_list = ', '.join(cols)
        conn.execute(f'INSERT INTO main.{table}({col_list}) SELECT {col_list} FROM _tmp_ins')
    finally:
        conn.unregister('_tmp_ins')


def _create_all_tables(conn: duckdb.DuckDBPyConnection) -> None:
    for freq in ('1d', '5min', '15min', '30min', '60min', '1w'):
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
        CREATE TABLE main.equity_valuation_1d (
            instrument_id VARCHAR, trade_date DATE, capitalization DOUBLE, circulating_cap DOUBLE,
            market_cap DOUBLE, circulating_market_cap DOUBLE, turnover_ratio DOUBLE,
            pe_ratio DOUBLE, pb_ratio DOUBLE, ps_ratio DOUBLE, pcf_ratio DOUBLE,
            source VARCHAR DEFAULT 'synthetic', data_version VARCHAR DEFAULT 'v1'
        );
        CREATE TABLE main.fundamental_balance_events (
            instrument_id VARCHAR, report_date DATE, pub_date DATE, total_assets DOUBLE,
            source VARCHAR DEFAULT 'synthetic', data_version VARCHAR DEFAULT 'v1'
        );
        CREATE TABLE main.fundamental_income_events (
            instrument_id VARCHAR, report_date DATE, pub_date DATE, net_profit DOUBLE,
            source VARCHAR DEFAULT 'synthetic', data_version VARCHAR DEFAULT 'v1'
        );
        CREATE TABLE main.fundamental_cashflow_events (
            instrument_id VARCHAR, report_date DATE, pub_date DATE, operating_cashflow DOUBLE,
            source VARCHAR DEFAULT 'synthetic', data_version VARCHAR DEFAULT 'v1'
        );
        CREATE TABLE main.fundamental_indicator_events (
            instrument_id VARCHAR, report_date DATE, pub_date DATE, roe DOUBLE,
            source VARCHAR DEFAULT 'synthetic', data_version VARCHAR DEFAULT 'v1'
        );
        CREATE TABLE main.index_bars_1d (
            index_code VARCHAR, trade_date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE,
            source VARCHAR DEFAULT 'synthetic', data_version VARCHAR DEFAULT 'v1'
        );
        CREATE TABLE main.index_constituents_daily (
            index_code VARCHAR, instrument_id VARCHAR, trade_date DATE, weight DOUBLE,
            source VARCHAR DEFAULT 'synthetic', data_version VARCHAR DEFAULT 'v1'
        );
        CREATE TABLE main.ref_security_master (
            instrument_id VARCHAR, display_name VARCHAR, short_name VARCHAR,
            list_date DATE, delist_date DATE, exchange VARCHAR, board VARCHAR, security_type VARCHAR,
            source VARCHAR DEFAULT 'synthetic', data_version VARCHAR DEFAULT 'v1'
        );
        CREATE TABLE main.ref_trading_calendar (
            calendar_id VARCHAR, trade_date DATE, is_open BOOLEAN,
            prev_trade_date DATE, next_trade_date DATE, source VARCHAR DEFAULT 'synthetic'
        );
        CREATE TABLE main.equity_st_status_1d (
            instrument_id VARCHAR, trade_date DATE, is_st BOOLEAN,
            source VARCHAR DEFAULT 'synthetic', data_version VARCHAR DEFAULT 'v1'
        );
        CREATE TABLE main.equity_industry_membership_1d (
            instrument_id VARCHAR, trade_date DATE, sw_l1_code VARCHAR, sw_l1_name VARCHAR,
            sw_l2_code VARCHAR, sw_l2_name VARCHAR, zjw_code VARCHAR, zjw_name VARCHAR,
            sw_version VARCHAR DEFAULT 'sw_2021', source VARCHAR DEFAULT 'synthetic', data_version VARCHAR DEFAULT 'v1'
        );
    """)


def build_native_cn_equity_mini_db(
    db_path: Path,
    *,
    include_5m: bool = True,
    price_scale_k: float = 1.0,
    factor_ref_scale: float = 1.0,
    extra_ref_date: date | None = None,
    duplicate_adj_key: tuple[str, date] | None = None,
    duplicate_halt_key: tuple[str, date] | None = None,
    bad_factor_override: tuple[str, date, Any] | None = None,
    drop_tables: tuple[str, ...] = (),
    st_coverage_end: date | None = None,
    industry_coverage_end: date | None = None,
    st_null_keys: tuple[tuple[str, date], ...] = (),
    st_missing_keys: tuple[tuple[str, date], ...] = (),
    future_shock_after: date | None = None,
    same_day_eod_shock_on: date | None = None,
    ghost_bar_1d: date | None = None,
    profile: MarketDbProfile | None = None,
) -> Path:
    """Create a complete synthetic 15+4 table DuckDB with embedded ``market_db_profile``."""
    d_starts, m5_starts, w_starts = _cached_slot_timestamps()
    conn = duckdb.connect(str(db_path))
    try:
        _create_all_tables(conn)

        cal_rows = [
            ('XSHG', d, d not in CLOSED_DAYS, next((x for x in reversed(OPEN_DAYS) if x < d), None), next((x for x in OPEN_DAYS if x > d), None))
            for d in ALL_CALENDAR_DAYS
        ]
        _bulk_insert(conn, 'ref_trading_calendar', ['calendar_id', 'trade_date', 'is_open', 'prev_trade_date', 'next_trade_date'], cal_rows)

        sec_rows = [
            ('000001.XSHE', 'StockA', 'SA', date(2020, 1, 2), None, 'XSHE', 'main', 'stock'),
            ('000002.XSHE', 'StockB', 'SB', date(2025, 11, 10), None, 'XSHE', 'main', 'stock'),
            ('600000.XSHG', 'StockC', 'SC', date(2019, 6, 1), None, 'XSHG', 'main', 'stock'),
            ('600001.XSHG', 'StockD', 'SD', date(2021, 3, 15), None, 'XSHG', 'main', 'stock'),
        ]
        _bulk_insert(conn, 'ref_security_master', ['instrument_id', 'display_name', 'short_name', 'list_date', 'delist_date', 'exchange', 'board', 'security_type'], sec_rows)

        base_prices = {'000001.XSHE': 20.0, '000002.XSHE': 12.0, '600000.XSHG': 30.0, '600001.XSHG': 15.0}
        base_mcap = {'000001.XSHE': 100.0, '000002.XSHE': 60.0, '600000.XSHG': 250.0, '600001.XSHG': 140.0}
        industries = {'000001.XSHE': ('801780', 'Bank'), '000002.XSHE': ('801750', 'Tech'), '600000.XSHG': ('801780', 'Bank'), '600001.XSHG': ('801150', 'Pharma')}

        bars_1d, bars_5m, adj_rows, halt_rows, val_rows, st_rows, ind_rows, idx_rows = [], [], [], [], [], [], [], []
        st_null_set, st_miss_set = set(st_null_keys), set(st_missing_keys)

        for day_i, d in enumerate(OPEN_DAYS):
            d_start = d_starts[d]
            slots_5m = m5_starts[d]
            for inst in INSTRUMENTS:
                is_halted = inst == '000002.XSHE' and d in (date(2026, 1, 14), date(2026, 1, 15))
                is_st = inst == '000002.XSHE' and d == date(2026, 1, 13)
                if future_shock_after is not None and d > future_shock_after and inst == '000001.XSHE':
                    is_st = True

                split_mult = 0.5 if (inst == '000001.XSHE' and d >= SPLIT_DATE) else 1.0
                factor_val = (2.0 if (inst == '000001.XSHE' and d >= SPLIT_DATE) else 1.0) * factor_ref_scale
                trend = 1.0 + 0.02 * day_i
                shock_px = 50.0 if (future_shock_after is not None and d > future_shock_after) else 1.0
                same_day_px = 999.0 if (same_day_eod_shock_on is not None and d == same_day_eod_shock_on and inst == '600000.XSHG') else 1.0

                raw_close = base_prices[inst] * trend * split_mult * price_scale_k * shock_px * same_day_px
                raw_open, raw_high, raw_low = raw_close * 0.99, raw_close * 1.02, raw_close * 0.98
                raw_vol = (1000.0 / split_mult) / price_scale_k
                money = raw_close * raw_vol

                adj_rows.append((inst, d, factor_val, DEFAULT_REF_DATE))
                halt_rows.append((inst, d, is_halted, raw_close * 1.1, raw_close * 0.9, raw_close / 1.02))

                mcap = base_mcap[inst] * (1.0 + 0.01 * day_i)
                if future_shock_after is not None and d > future_shock_after:
                    mcap *= 100.0
                if same_day_eod_shock_on is not None and d == same_day_eod_shock_on and inst == '600000.XSHG':
                    mcap = 1.0
                val_rows.append((inst, d, 10.0, 8.0, mcap, mcap * 0.8, 1.5, 12.0, 1.5, 2.0, 8.0))

                if (st_coverage_end is None or d <= st_coverage_end) and (inst, d) not in st_miss_set:
                    st_rows.append((inst, d, None if (inst, d) in st_null_set else is_st))
                if industry_coverage_end is None or d <= industry_coverage_end:
                    code, name = industries[inst]
                    ind_rows.append((inst, d, code, name, f'{code}1', f'{name}Sub', 'C', 'Mfg'))

                if inst in ('000001.XSHE', '600000.XSHG'):
                    idx_rows.append(('000300.XSHG', inst, d, 0.5))
                if inst in ('000001.XSHE', '000002.XSHE', '600001.XSHG'):
                    idx_rows.append(('000905.XSHG', inst, d, 0.33))

                if not is_halted:
                    bars_1d.append((inst, d_start, '1d', raw_open, raw_high, raw_low, raw_close, raw_vol, 'synthetic', 'v1', money, None, 48, 48, True))
                    if include_5m:
                        v5 = raw_vol / len(slots_5m)
                        for bar_i, ts_5m in enumerate(slots_5m):
                            c5 = raw_open * (1.0 + 0.0002 * bar_i)
                            bars_5m.append((inst, ts_5m, '5min', c5 * 0.999, c5 * 1.001, c5 * 0.998, c5, v5, 'synthetic', 'v1', c5 * v5, None, 1, 1, True))

        if ghost_bar_1d is not None:
            ghost_ts = datetime(ghost_bar_1d.year, ghost_bar_1d.month, ghost_bar_1d.day, 1, 30, tzinfo=timezone.utc)
            bars_1d.append(('000001.XSHE', ghost_ts, '1d', 20.0, 21.0, 19.0, 20.0, 100.0, 'synthetic', 'v1', 2000.0, None, 48, 48, True))

        bars_1w = []
        for sid, wk_start in w_starts:
            for inst in ('000001.XSHE', '600000.XSHG'):
                split_mult = 0.5 if (inst == '000001.XSHE' and date.fromisoformat(sid) >= SPLIT_DATE) else 1.0
                px = base_prices[inst] * split_mult * price_scale_k
                vol = (5000.0 / split_mult) / price_scale_k
                bars_1w.append((inst, wk_start, '1w', px * 0.98, px * 1.05, px * 0.95, px, vol, 'synthetic', 'v1', px * vol, None, 5, 5, True))

        if extra_ref_date is not None:
            adj_rows.append(('000001.XSHE', OPEN_DAYS[-1], 1.0, extra_ref_date))
        if duplicate_adj_key is not None:
            adj_rows.append((duplicate_adj_key[0], duplicate_adj_key[1], 1.0, DEFAULT_REF_DATE))
        if duplicate_halt_key is not None:
            halt_rows.append((duplicate_halt_key[0], duplicate_halt_key[1], False, 22.0, 18.0, 20.0))

        _bulk_insert(conn, 'market_bars_1d', _BAR_COLS, bars_1d)
        _bulk_insert(conn, 'market_bars_5min', _BAR_COLS, bars_5m)
        _bulk_insert(conn, 'market_bars_1w', _BAR_COLS, bars_1w)
        _bulk_insert(conn, 'equity_adjustment_factors_1d', ['instrument_id', 'trade_date', 'factor', 'ref_date'], adj_rows)
        if bad_factor_override is not None:
            inst_b, date_b, val_b = bad_factor_override
            conn.execute('UPDATE main.equity_adjustment_factors_1d SET factor = ? WHERE instrument_id = ? AND trade_date = ?', [val_b, inst_b, date_b])
        _bulk_insert(conn, 'equity_daily_limits_and_halt', ['instrument_id', 'trade_date', 'paused', 'high_limit', 'low_limit', 'pre_close'], halt_rows)
        _bulk_insert(conn, 'equity_valuation_1d', ['instrument_id', 'trade_date', 'capitalization', 'circulating_cap', 'market_cap', 'circulating_market_cap', 'turnover_ratio', 'pe_ratio', 'pb_ratio', 'ps_ratio', 'pcf_ratio'], val_rows)
        _bulk_insert(conn, 'equity_st_status_1d', ['instrument_id', 'trade_date', 'is_st'], st_rows)
        _bulk_insert(conn, 'equity_industry_membership_1d', ['instrument_id', 'trade_date', 'sw_l1_code', 'sw_l1_name', 'sw_l2_code', 'sw_l2_name', 'zjw_code', 'zjw_name'], ind_rows)
        _bulk_insert(conn, 'index_constituents_daily', ['index_code', 'instrument_id', 'trade_date', 'weight'], idx_rows)

        # Synthetic multi-period + revision PIT financial events (visible next-day 00:00 CST).
        base_profit = {'000001.XSHE': 10.0, '000002.XSHE': 6.0, '600000.XSHG': 25.0, '600001.XSHG': 14.0}
        inc_rows, bal_rows, cf_rows, indc_rows = [], [], [], []
        for inst in INSTRUMENTS:
            bp = base_profit[inst]
            inc_rows.extend([
                (inst, date(2024, 9, 30), date(2024, 10, 25), bp * 0.70),
                (inst, date(2024, 12, 31), date(2025, 4, 20), bp * 1.00),
                (inst, date(2025, 9, 30), date(2025, 10, 28), bp * 0.75),  # initial Q3 2025 -> TTM = 1.05 * bp
                (inst, date(2025, 9, 30), date(2026, 1, 8), bp * 0.90),    # revised Q3 2025 -> visible 2026-01-09+ -> TTM = 1.20 * bp
                (inst, date(2025, 12, 31), date(2026, 1, 13), bp * 1.30),  # FY 2025 -> visible 2026-01-14+ -> TTM = 1.30 * bp
            ])
            bal_rows.extend([
                (inst, date(2025, 9, 30), date(2025, 10, 28), bp * 10.0),
                (inst, date(2025, 12, 31), date(2026, 1, 13), bp * 11.0),
            ])
            cf_rows.extend([
                (inst, date(2024, 9, 30), date(2024, 10, 25), bp * 0.65),
                (inst, date(2024, 12, 31), date(2025, 4, 20), bp * 0.95),
                (inst, date(2025, 9, 30), date(2025, 10, 28), bp * 0.72),
            ])
            indc_rows.extend([
                (inst, date(2025, 9, 30), date(2025, 10, 28), 0.12),
                (inst, date(2025, 12, 31), date(2026, 1, 13), 0.14),
            ])
        _bulk_insert(conn, 'fundamental_income_events', ['instrument_id', 'report_date', 'pub_date', 'net_profit'], inc_rows)
        _bulk_insert(conn, 'fundamental_balance_events', ['instrument_id', 'report_date', 'pub_date', 'total_assets'], bal_rows)
        _bulk_insert(conn, 'fundamental_cashflow_events', ['instrument_id', 'report_date', 'pub_date', 'operating_cashflow'], cf_rows)
        _bulk_insert(conn, 'fundamental_indicator_events', ['instrument_id', 'report_date', 'pub_date', 'roe'], indc_rows)

        for tbl in drop_tables:
            conn.execute(f'DROP TABLE IF EXISTS main.{tbl}')
    finally:
        conn.close()

    embed_market_db_profile(db_path, profile or make_cn_equity_bars_profile())
    return db_path
