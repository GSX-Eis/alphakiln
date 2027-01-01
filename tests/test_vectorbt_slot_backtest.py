"""Stage 5-2 tests: MarketSlot VectorBT backtest, Scheme B FactorLoader, parity, and anti-regression."""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import duckdb

from market_db_samples import declare_futures_bars, declare_market_db
import numpy as np
import pandas as pd
import pandas_market_calendars as pmc
import pytest

from data_pipeline.loaders.market_bar_importer import import_market_bars
from utils.config import load_yaml_raw
from factor_synthesis.vectorbt_adapter.backtest_runner import VectorBTBacktestRunner
from factor_synthesis.vectorbt_adapter.factor_loader import FactorLoader
from factor_synthesis.vectorbt_adapter.quality_filter import (
    QualityFilterError,
    apply_pit_quality_filter,
)
from factor_synthesis.vectorbt_adapter.universe_filter import (
    UniverseFilterError,
    apply_universe_filter,
)
from slots.cn_futures import build_cn_futures_slot
from slots.declarative import build_declarative_slot
from slots.jq_ashare_local import build_jq_ashare_local, daily_slot_config
from utils import session_calendar
from utils.market_db import read_market_db_profile
from utils.market_db.identity import bind_market_db_fingerprint, market_db_identity, slot_market_db_identity
from utils.market_factor.identity import build_identity_record, compute_factor_identity_hash
from utils.market_factor import MarketFactorValueStore
from utils.session_calendar import SessionCalendar
from utils.slots import SlotConfig


ROOT = Path(__file__).resolve().parents[1]
BASELINE_MASTER = "680e50b5f79c37fd65f52ac40777488a76dbcce4"
_HOURLY_SLOT_CACHE_DIR: Path | None = None
_HOURLY_SLOT_CACHE: dict[tuple[Any, ...], tuple[Any, pd.DataFrame, pd.DataFrame]] = {}


@pytest.fixture(scope="module", autouse=True)
def _warm_backtest_calendars(tmp_path_factory: pytest.TempPathFactory):
    global _HOURLY_SLOT_CACHE_DIR
    get_cal, build_sched = pmc.get_calendar, session_calendar._schedule
    names = {"XSHG", "SHFE_RB", "SHFE_Day"}
    holidays = cache(lambda n: (lambda o: (o.weekmask, o.holidays, o.calendar))(get_cal(n).holidays()))
    scheds = cache(lambda n, s, e, o: (lambda r: (tuple(r[0].items()), r[1]))(build_sched(n, s, e, json.loads(o))))

    def fresh_cal(n, *a, **kw):
        c = get_cal(n, *a, **kw)
        if n in names and not (a or kw):
            wm, hol, bd = holidays(n)
            c._holidays = pd.offsets.CustomBusinessDay(weekmask=wm, holidays=hol, calendar=bd)
        return c

    def fresh_sched(n, s, e, o):
        if n not in names:
            return build_sched(n, s, e, o)
        sess, tz = scheds(n, s, e, json.dumps(o, sort_keys=True))
        return dict(sess), tz

    _HOURLY_SLOT_CACHE_DIR = tmp_path_factory.mktemp("vectorbt_hourly_slots")
    _HOURLY_SLOT_CACHE.clear()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pmc, "get_calendar", fresh_cal)
        mp.setattr(session_calendar, "_schedule", fresh_sched)
        yield
    _HOURLY_SLOT_CACHE.clear()
    _HOURLY_SLOT_CACHE_DIR = None


@pytest.fixture(scope="module")
def _ashare_parity_bundle(tmp_path_factory: pytest.TempPathFactory, _warm_backtest_calendars):
    db_path = tmp_path_factory.mktemp("ashare_parity_bundle") / "ashare_parity.duckdb"
    stocks, sessions, close_df, open_df, dynamic_pools, bundle_path = _create_ashare_parity_db(db_path)
    return db_path, stocks, sessions, close_df, open_df, dynamic_pools, bundle_path


def _save_scheme_b_factor(
    store_root: Path,
    *,
    slot_id: str,
    slot_config_hash: str | None,
    calendar: SessionCalendar,
    factor_id: str,
    frequency: str,
    frame: pd.DataFrame,
    source_seed: int = 1,
    market_db: Mapping[str, str] | None = None,
) -> str:
    digest, payload = compute_factor_identity_hash(
        factor_id=factor_id,
        factor_class="SyntheticFactor",
        source_sha256="b" * 64,
        params={"seed": source_seed},
        frequency=frequency,
        session_view="ETH",
        analysis_mode="cross_sectional",
        bucket_strategy="session" if frequency == "1d" else "segment_anchored",
        calendar_hash=calendar.calendar_hash,
        slot_id=slot_id,
        slot_config_hash=slot_config_hash,
        adjustment_policy="none",
        slot_data_fingerprint=bind_market_db_fingerprint({"seed": source_seed}, market_db or {}),
        code_version="test-v1",
    )
    record = build_identity_record(
        factor_identity_hash=digest,
        payload=payload,
        code_version_source="test",
    )
    MarketFactorValueStore(store_root).append_factor_values(
        frame.assign(
            factor_id=factor_id,
            factor_identity_hash=digest,
            frequency=frequency,
            session_view="ETH",
            source_build_id="test-build",
            calendar_hash=calendar.calendar_hash,
            code_version="test-v1",
            created_at=pd.Timestamp("2026-02-01T00:00:00Z"),
            batch_id=f"batch-{factor_id}-{source_seed}",
        ),
        identity_record=record,
        calendar=calendar,
    )
    return digest


def _create_ashare_parity_db(db_path: Path) -> tuple[list[str], pd.DatetimeIndex, pd.DataFrame, pd.DataFrame, dict[str, list[str]], str]:
    start, end = "2023-01-03", "2023-03-31"
    calendar = SessionCalendar.from_pmc(start, end)
    sessions = calendar.sessions()
    stocks = [f"00000{i}.XSHE" for i in range(1, 7)]
    rng = np.random.default_rng(20261122)

    close_mat = 20.0 * np.exp(rng.normal(0.0005, 0.015, (len(sessions), len(stocks))).cumsum(axis=0))
    open_mat = close_mat * (1.0 + rng.normal(0.0, 0.003, close_mat.shape))
    close_df = pd.DataFrame(close_mat, index=sessions, columns=stocks)
    open_df = pd.DataFrame(open_mat, index=sessions, columns=stocks)

    conn = duckdb.connect(str(db_path))
    declare_market_db(conn, 'cn_equity')
    try:
        cal_cfg = load_yaml_raw(ROOT / "config/markets/cn_equity/calendar.yaml")
        all_days = pd.date_range(start, end)
        conn.execute("CREATE TABLE trading_calendar (calendar_id VARCHAR, date DATE, is_open BOOLEAN)")
        conn.executemany(
            "INSERT INTO trading_calendar VALUES (?, ?, ?)",
            [(cal_cfg["calendar_id"], d.date(), d in sessions) for d in all_days],
        )

        conn.execute(
            "CREATE TABLE price_data_daily ("
            "stock_code VARCHAR, date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, "
            "volume DOUBLE, money DOUBLE, factor DOUBLE, high_limit DOUBLE, low_limit DOUBLE, paused INTEGER)"
        )
        price_rows = []
        for i, day in enumerate(sessions):
            for j, stock in enumerate(stocks):
                o_px = float(open_mat[i, j])
                c_px = float(close_mat[i, j])
                # Deterministic pause & limit events to verify identical directional handling.
                paused = 1 if (i == 12 and j == 0) else 0
                hi_lim = o_px * 0.99 if (i == 18 and j == 1) else max(o_px, c_px) * 1.15
                lo_lim = min(o_px, c_px) * 0.85
                price_rows.append(
                    (stock, day.date(), o_px, max(o_px, c_px) * 1.01, min(o_px, c_px) * 0.99, c_px,
                     1_000_000.0, o_px * 1_000_000.0, 1.0, hi_lim, lo_lim, paused)
                )
        conn.executemany(
            "INSERT INTO price_data_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            price_rows,
        )

        conn.execute("CREATE TABLE factor_data (stock_code VARCHAR, date DATE, is_st VARCHAR)")
        st_rows = [
            (stock, day.date(), "true" if (j == 5 and i >= 20) else "false")
            for i, day in enumerate(sessions)
            for j, stock in enumerate(stocks)
        ]
        conn.executemany("INSERT INTO factor_data VALUES (?, ?, ?)", st_rows)

        conn.execute("CREATE TABLE factor_values (date DATE, stock_code VARCHAR, factor_name VARCHAR, factor_value DOUBLE)")
        f_rows = []
        for day in sessions:
            for stock in stocks:
                f_rows.append((day.date(), stock, "fac_a", float(rng.normal())))
                f_rows.append((day.date(), stock, "fac_b", float(rng.normal())))
        conn.executemany("INSERT INTO factor_values VALUES (?, ?, ?, ?)", f_rows)

        # Multi-year PIT dividend quality history for quality_filter parity.
        conn.execute(
            "CREATE TABLE dividend_quality_financial_events ("
            "statement_type VARCHAR, stock_code VARCHAR, pub_date DATE, start_date DATE, end_date DATE, "
            "net_profit DOUBLE, net_operate_cash_flow DOUBLE, total_liability DOUBLE, total_assets DOUBLE)"
        )
        fin_rows = []
        for j, stock in enumerate(stocks):
            profit_scale = 100.0 + 15.0 * j
            for period in pd.period_range("2018Q1", "2022Q4", freq="Q"):
                pend = period.end_time.date()
                pub = (period.end_time + pd.Timedelta(days=30)).date()
                fin_rows.append(("income", stock, pub, period.start_time.date(), pend, profit_scale * period.quarter, 40.0 * period.quarter, None, None))
                fin_rows.append(("balance", stock, pub, period.start_time.date(), pend, None, None, 500.0, 1000.0 + 50.0 * j))
        conn.executemany(
            "INSERT INTO dividend_quality_financial_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            fin_rows,
        )

        conn.execute(
            "CREATE TABLE dividend_events ("
            "stock_code VARCHAR, report_date DATE, implementation_pub_date DATE, "
            "bonus_type VARCHAR, bonus_amount_rmb DOUBLE, bonus_ratio_rmb DOUBLE)"
        )
        div_rows = []
        for j, stock in enumerate(stocks):
            # Stock index 4 has zero dividends so quality_filter rejects it.
            if j == 4:
                continue
            for year in (2019, 2020, 2021):
                div_rows.append((stock, f"{year}-12-31", f"{year + 1}-06-30", "年度分红", 0.02 + 0.005 * j, 1.0 + 0.1 * j))
        conn.executemany("INSERT INTO dividend_events VALUES (?, ?, ?, ?, ?, ?)", div_rows)

        conn.execute("CREATE TABLE valuation_daily (stock_code VARCHAR, date DATE, market_cap DOUBLE)")
        val_rows = [(stock, day.date(), 1000.0 + 100.0 * j) for day in sessions for j, stock in enumerate(stocks)]
        conn.executemany("INSERT INTO valuation_daily VALUES (?, ?, ?)", val_rows)

        conn.execute("CREATE TABLE industry_membership (stock_code VARCHAR, date DATE, sw_l1_name VARCHAR, sw_l1_code VARCHAR)")
        ind_rows = [(stock, day.date(), "公用事业I", "801160") for day in sessions for stock in stocks]
        conn.executemany("INSERT INTO industry_membership VALUES (?, ?, ?, ?)", ind_rows)
    finally:
        conn.close()

    bundle_path = db_path.parent / "bundle.json"
    bundle_path.write_text(
        json.dumps(
            {
                "index": {
                    "models": [
                        {
                            "train_end": "2023-01-03",
                            "weights": {"fac_a": 0.6, "fac_b": 0.4},
                            "feature_names": ["fac_a", "fac_b"],
                            "standardization_method": {"ALL": "zscore"},
                            "blend_only": False,
                            "blend_with_original_ratio": 0.0,
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    dynamic_pools = {
        sessions[d].strftime("%Y-%m-%d"): list(stocks)
        for d in range(2, len(sessions), 5)
    }
    return stocks, sessions, close_df, open_df, dynamic_pools, str(bundle_path)




@pytest.mark.slow
def test_scheme_b_market_factor_store_feeds_factor_loader_and_runner(
    tmp_path: Path, _ashare_parity_bundle,
) -> None:
    src_db, stocks, sessions, close_df, open_df, dynamic_pools, bundle_path = _ashare_parity_bundle
    close_df = close_df.copy()
    open_df = open_df.copy()
    db_path = tmp_path / "ashare_scheme_b.duckdb"
    shutil.copy2(src_db, db_path)

    # Drop legacy factor_values table so only Scheme B MarketFactorValueStore exists.
    conn_w = duckdb.connect(str(db_path))
    market_db = market_db_identity(read_market_db_profile(conn_w)[0])
    raw_df = conn_w.execute("SELECT date, stock_code, factor_name, factor_value FROM factor_values").fetchdf()
    conn_w.execute("DROP TABLE factor_values")
    conn_w.close()

    store_root = tmp_path / "factor_store"
    calendar = SessionCalendar.from_pmc("2023-01-03", "2023-03-31")
    grid = calendar.bar_grid("1d")
    hashes: dict[str, str] = {}
    for fname in ("fac_a", "fac_b"):
        sub = raw_df.loc[raw_df["factor_name"].eq(fname)].copy()
        sub["session_id"] = pd.to_datetime(sub["date"]).dt.strftime("%Y-%m-%d")
        merged = sub.rename(columns={"stock_code": "instrument_id"}).merge(
            grid, on="session_id", how="inner"
        )[["instrument_id", "timestamp_utc", "session_id", "factor_value"]]
        hashes[fname] = _save_scheme_b_factor(
            store_root,
            slot_id="jq_ashare_local",
            slot_config_hash=daily_slot_config(start="2023-01-03", end="2023-03-31").slot_config_hash,
            calendar=calendar,
            factor_id=fname,
            frequency="1d",
            frame=merged,
            market_db=market_db,
        )

    loader = FactorLoader(
        factor_values_store=store_root,
        slot_id="jq_ashare_local",
        frequency="1d",
        factor_identities=hashes,
    )
    sample_day = sessions[2].strftime("%Y-%m-%d")
    loaded = loader.load_factors(sample_day, stocks, ["fac_a", "fac_b"])
    assert loaded.shape == (len(stocks), 2)
    assert loaded.notna().all().all()
    by_hash = loader.load_factors(sample_day, stocks, [hashes["fac_a"], hashes["fac_b"]])
    np.testing.assert_allclose(loaded.to_numpy(), by_hash.to_numpy(), rtol=0, atol=1e-12)

    panel = loader.load_factor_panel(sessions[0].strftime("%Y-%m-%d"), sessions[-1].strftime("%Y-%m-%d"), stocks, ["fac_a"])
    assert panel["fac_a"].shape == (len(sessions), len(stocks))

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        slot = build_jq_ashare_local(conn, start="2023-01-03", end="2023-03-31")
        runner = VectorBTBacktestRunner(
            {"top_k_strategy": {"top_k": 2, "cost_rate": 0.001, "holding_period": 1}},
            slot=slot,
            bundle_path=bundle_path,
            factor_values_store=store_root,
            factor_identities=hashes,
        )
        dummy_factor = pd.DataFrame(1.0, index=sessions, columns=stocks)
        res = runner.run_backtest(dummy_factor, close_df, open_df=open_df, dynamic_pools=dynamic_pools)
        runner.close()
    finally:
        conn.close()
    assert "error" not in res, res
    assert np.isfinite(res["annual_return"])
    assert res["trade_count"] > 0


@pytest.mark.slow
def test_cn_futures_slot_end_to_end_and_optional_filter_semantics(tmp_path: Path) -> None:
    from utils.bars.futures_roll import build_roll_schedule
    from utils.time_axis import BarSchedule, Frequency
    from utils.time_axis.futures import futures_calendar

    db_path = tmp_path / "futures.duckdb"
    start, end = "2026-01-05", "2026-01-16"
    fcal = futures_calendar("RB")
    cal = SessionCalendar(
        fcal["calendar_id"],
        start,
        end,
        rth_reference_calendar=fcal["rth_reference_calendar"],
    )
    sessions = cal.sessions()
    schedule = BarSchedule(cal, "1d", bucket_strategy="segment_anchored")
    slot_times = pd.concat([schedule.for_session(day) for day in sessions], ignore_index=True)["start_utc"]
    contracts = ["RB2605.SHFE", "RB2610.SHFE"]
    rng = np.random.default_rng(7)

    conn = duckdb.connect(str(db_path))
    meta = pd.DataFrame(
        [
            dict(
                instrument_id=c,
                product_root="RB",
                asset_class="futures",
                exchange="SHFE",
                timezone=cal.timezone,
                contract_expiry="2026-05-15" if c == "RB2605.SHFE" else "2026-10-15",
                contract_month="2026-05" if c == "RB2605.SHFE" else "2026-10",
                price_adjustment="none",
                point_value=10.0,
                rth_reference_calendar=fcal["rth_reference_calendar"],
            )
            for c in contracts
        ]
    )
    bars_list = []
    for j, c in enumerate(contracts):
        close_vals = 3500.0 + j * 100.0 + np.cumsum(rng.normal(0.0, 20.0, len(slot_times)))
        open_vals = close_vals - 5.0
        bars_list.append(
            pd.DataFrame(
                dict(
                    timestamp_utc=slot_times,
                    instrument_id=c,
                    frequency="1d",
                    open=open_vals,
                    high=close_vals + 15.0,
                    low=open_vals - 15.0,
                    close=close_vals,
                    open_interest=300.0 if j == 0 else 100.0,
                    volume=500.0,
                    source="SYNTH",
                    data_version="v1",
                )
            )
        )
    declare_futures_bars(conn, "SHFE")
    import_market_bars(
        conn,
        pd.concat(bars_list, ignore_index=True),
        meta,
        bucket_strategy="segment_anchored",
        legacy_compatibility=False,
    )
    roll_start = sessions[1].strftime("%Y-%m-%d")
    build_roll_schedule(conn, product_roots=["RB"], start=roll_start, end=end)

    slot = build_cn_futures_slot(
        conn, product_root="RB", start=roll_start, end=end, commission_bps=2.0, slippage_bps=1.0
    )
    assert slot.microstructure.execution_profile.allow_short is True
    assert slot.microstructure.execution_profile.benchmark_instrument is None

    pools = {d.strftime("%Y-%m-%d"): list(contracts) for d in slot.calendar.sessions()[::2]}
    # Non-A-share slot without UniverseFilterPlugin passes through by default.
    passed, diag = apply_universe_filter(pools, config={"enabled": True}, slot=slot)
    assert passed == pools and diag["skipped_no_plugin"] is True
    # Explicit required=True fails closed with clear code.
    with pytest.raises(UniverseFilterError, match="UNIVERSE_FILTER_PLUGIN_MISSING"):
        apply_universe_filter(pools, config={"enabled": True, "required": True}, slot=slot)
    with pytest.raises(QualityFilterError, match="UNIVERSE_FILTER_PLUGIN_MISSING"):
        apply_pit_quality_filter(pools, slot=slot, config={"enabled": True, "required": True})

    grid = slot.calendar.bar_grid("1d")
    exec_bars = slot.bar_feed.read_execution_bars(
        contracts,
        Frequency.parse("1d"),
        start_utc=grid["timestamp_utc"].min(),
        end_utc=grid["timestamp_utc"].max(),
    )
    close_wide = exec_bars.pivot(index="timestamp_utc", columns="instrument_id", values="close").sort_index()
    open_wide = exec_bars.pivot(index="timestamp_utc", columns="instrument_id", values="open").sort_index()
    score_wide = pd.DataFrame(
        [[1.0, -1.0] if i % 2 == 0 else [-1.0, 1.0] for i in range(len(close_wide))],
        index=close_wide.index,
        columns=contracts,
    )

    runner = VectorBTBacktestRunner(
        {
            "top_k_strategy": {
                "top_k": 1,
                "score_source": "input_factor",
                "holding_period": 1,
                "quality_filter": {"enabled": True},
                "risk_overlay": {"regime_filter": {"enabled": True}},
            }
        },
        slot=slot,
        frequency="1d",
    )
    assert runner.allow_short is True
    assert runner.cost_rate == pytest.approx(0.0002)
    assert runner.slippage == pytest.approx(0.0001)
    res = runner.run_backtest(score_wide, close_wide, open_df=open_wide, dynamic_pools=pools)
    runner.close()
    conn.close()

    assert "error" not in res, res
    assets = res["portfolio"].asset_value(group_by=False)
    assert (assets > 0).any().any() and (assets < 0).any().any()
    assert np.isfinite(res["annual_return"])


def test_declarative_24x7_long_short_end_to_end_with_scheme_b(tmp_path: Path) -> None:
    bars_csv = tmp_path / "crypto_bars.csv"
    hours = pd.date_range("2026-01-03 00:00:00Z", "2026-01-05 23:00:00Z", freq="1h")
    symbols = ["BTC-USD", "ETH-USD", "SOL-USD", "ADA-USD"]
    rng = np.random.default_rng(19)
    bar_rows = []
    for j, sym in enumerate(symbols):
        px = 100.0 * (j + 1) * np.exp(rng.normal(0.0, 0.004, len(hours)).cumsum())
        for ts, p in zip(hours, px):
            bar_rows.append(
                {
                    "symbol": sym,
                    "time": (ts + pd.Timedelta(hours=1)).isoformat(),
                    "open": float(p),
                    "high": float(p * 1.005),
                    "low": float(p * 0.995),
                    "close": float(p * (1.0 + 0.001 * (1 if j % 2 == 0 else -1))),
                    "volume": 1000.0,
                }
            )
    pd.DataFrame(bar_rows).to_csv(bars_csv, index=False)

    cfg_dict = {
        "schema_version": 1,
        "slot_id": "crypto_24x7",
        "calendar": {
            "provider": "custom_sessions",
            "options": {
                "calendar_id": "crypto_utc",
                "start": "2026-01-03",
                "end": "2026-01-05",
                "custom_sessions": {
                    "timezone": "UTC",
                    "weekdays": [0, 1, 2, 3, 4, 5, 6],
                    "segments": [
                        {"open": "00:00", "close": "00:00", "open_day_offset": 0, "close_day_offset": 1}
                    ],
                },
            },
        },
        "bar_feed": {
            "provider": "csv_files",
            "options": {
                "paths": ["crypto_bars.csv"],
                "frequency": "1h",
                "timestamp_anchor": "bar_end",
                "source_timezone": "UTC",
                "volume_mode": "interval",
                "data_version": "v1",
                "column_mapping": {
                    "symbol": "instrument_id",
                    "time": "timestamp",
                    "open": "open",
                    "high": "high",
                    "low": "low",
                    "close": "close",
                    "volume": "volume",
                },
            },
        },
        "universe": {
            "provider": "static",
            "options": {
                "instruments": {sym: {"asset_class": "crypto", "currency": "USD"} for sym in symbols},
                "universes": {"spot": symbols},
            },
        },
        "aux_features": {"provider": "none"},
        "microstructure": {"provider": "open"},
        "execution_profile": {
            "entry_price_field": "open",
            "exit_price_field": "open",
            "min_entry_offset_bars": 1,
            "exit_adjustment": 0,
            "return_unit": "decimal",
            "gap_rule": "endpoints_only",
            "boundary_policy": "cross_session",
            "allow_short": True,
            "commission_bps": 5.0,
            "sell_tax_bps": 0.0,
            "slippage_bps": 2.0,
            "benchmark_instrument": None,
        },
    }
    slot = build_declarative_slot(SlotConfig.from_mapping(cfg_dict), base_dir=tmp_path)
    from utils.time_axis import Frequency

    exec_bars = slot.bar_feed.read_execution_bars(
        symbols, Frequency.parse("1h"), start_utc=hours[0], end_utc=hours[-1]
    )
    close_df = exec_bars.pivot(index="timestamp_utc", columns="instrument_id", values="close").sort_index()
    open_df = exec_bars.pivot(index="timestamp_utc", columns="instrument_id", values="open").sort_index()

    # Store 1h momentum factor in Scheme B MarketFactorValueStore.
    store_root = tmp_path / "crypto_factors"
    grid = slot.calendar.bar_grid("1h")
    factor_rows = grid.merge(pd.DataFrame({"instrument_id": symbols}), how="cross")
    score_vals = np.tile([3.0, 1.0, -1.0, -3.0], len(grid))
    fhash = _save_scheme_b_factor(
        store_root,
        slot_id="crypto_24x7",
        slot_config_hash=slot.slot_config_hash,
        calendar=slot.calendar,
        factor_id="crypto_mom",
        frequency="1h",
        frame=factor_rows.assign(factor_value=score_vals),
        market_db=slot_market_db_identity(slot),
    )

    bundle_path = tmp_path / "crypto_bundle.json"
    bundle_path.write_text(
        json.dumps(
            {
                "index": {
                    "models": [
                        {
                            "train_end": "2026-01-03",
                            "weights": {"crypto_mom": 1.0},
                            "feature_names": ["crypto_mom"],
                            "standardization_method": {"ALL": "raw_zscore"},
                            "blend_only": False,
                            "blend_with_original_ratio": 0.0,
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    runner = VectorBTBacktestRunner(
        {"top_k_strategy": {"top_k": 1, "holding_period": 6}},
        slot=slot,
        frequency="1h",
        bundle_path=str(bundle_path),
        factor_values_store=store_root,
        factor_identities={"crypto_mom": fhash},
        return_series_output_dir=str(tmp_path / "returns"),
        return_series_trial_id="crypto_24x7",
    )
    assert runner.allow_short is True
    assert runner.benchmark_instrument is None
    assert runner.cost_rate == pytest.approx(0.0005)
    assert runner.slippage == pytest.approx(0.0002)

    dummy = pd.DataFrame(1.0, index=close_df.index, columns=symbols)
    res = runner.run_backtest(
        dummy,
        close_df,
        open_df=open_df,
        rebalance_freq="bar",
    )
    runner.close()

    assert "error" not in res, res
    assets = res["portfolio"].asset_value(group_by=False)
    btc_vals = np.asarray(
        assets.xs("BTC-USD", axis=1, level=-1)
        if isinstance(assets.columns, pd.MultiIndex)
        else assets["BTC-USD"]
    )
    ada_vals = np.asarray(
        assets.xs("ADA-USD", axis=1, level=-1)
        if isinstance(assets.columns, pd.MultiIndex)
        else assets["ADA-USD"]
    )
    assert bool((btc_vals > 0).any()) and bool((ada_vals < 0).any())
    assert res["return_series_artifact"] is not None
    assert np.isfinite(res["annual_return"])


def test_static_anti_regression_no_ashare_hardcodes_in_vectorbt_core() -> None:
    forbidden = (
        "price_data_daily",
        "all_a_paused_daily",
        "historical_st_daily",
        "dividend_events",
        "dividend_quality_financial_events",
        "valuation_daily",
        "index_price_daily",
        "style_factor_exposure",
        "industry_membership",
        "000300.XSHG",
        "399101.XSHE",
        "load_trading_calendar",
    )
    adapter_dir = ROOT / "factor_synthesis" / "vectorbt_adapter"
    for filename in ("backtest_runner.py", "quality_filter.py", "universe_filter.py"):
        text = (adapter_dir / filename).read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"Forbidden hardcoded token {token!r} found in {filename}"
    assert len((adapter_dir / "backtest_runner.py").read_text(encoding="utf-8").splitlines()) < 4577


def _make_24x7_hourly_slot(
    tmp_path: Path,
    *,
    start: str = "2026-01-03",
    end: str = "2026-01-09",
    entry_price_field: str = "open",
    commission_bps: float = 0.0,
    sell_tax_bps: float = 0.0,
    allow_short: bool = True,
    symbols: tuple[str, ...] = ("A", "B"),
    open_price: float = 100.0,
    close_price: float = 100.0,
) -> tuple[Any, pd.DataFrame, pd.DataFrame]:
    cache_key = (
        start,
        end,
        entry_price_field,
        float(commission_bps),
        float(sell_tax_bps),
        bool(allow_short),
        tuple(symbols),
        float(open_price),
        float(close_price),
    )
    if _HOURLY_SLOT_CACHE_DIR is not None and cache_key in _HOURLY_SLOT_CACHE:
        cached_slot, cached_close, cached_open = _HOURLY_SLOT_CACHE[cache_key]
        return cached_slot, cached_close.copy(), cached_open.copy()

    slot_dir = tmp_path
    if _HOURLY_SLOT_CACHE_DIR is not None:
        slot_dir = _HOURLY_SLOT_CACHE_DIR / f"slot_{len(_HOURLY_SLOT_CACHE)}"
        slot_dir.mkdir(parents=True, exist_ok=True)
    bars_csv = slot_dir / f"bars_{start}_{end}.csv"
    hours = pd.date_range(f"{start} 00:00:00Z", f"{end} 23:00:00Z", freq="1h")
    rows = []
    for sym in symbols:
        for ts in hours:
            rows.append(
                {
                    "symbol": sym,
                    "time": (ts + pd.Timedelta(hours=1)).isoformat(),
                    "open": float(open_price),
                    "high": float(max(open_price, close_price) * 1.01),
                    "low": float(min(open_price, close_price) * 0.99),
                    "close": float(close_price),
                    "volume": 1000.0,
                }
            )
    pd.DataFrame(rows).to_csv(bars_csv, index=False)
    cfg = {
        "schema_version": 1,
        "slot_id": "crypto_24x7_probe",
        "calendar": {
            "provider": "custom_sessions",
            "options": {
                "calendar_id": "crypto_utc",
                "start": start,
                "end": end,
                "custom_sessions": {
                    "timezone": "UTC",
                    "weekdays": [0, 1, 2, 3, 4, 5, 6],
                    "segments": [
                        {"open": "00:00", "close": "00:00", "open_day_offset": 0, "close_day_offset": 1}
                    ],
                },
            },
        },
        "bar_feed": {
            "provider": "csv_files",
            "options": {
                "paths": [bars_csv.name],
                "frequency": "1h",
                "timestamp_anchor": "bar_end",
                "source_timezone": "UTC",
                "volume_mode": "interval",
                "data_version": "v1",
                "column_mapping": {
                    "symbol": "instrument_id",
                    "time": "timestamp",
                    "open": "open",
                    "high": "high",
                    "low": "low",
                    "close": "close",
                    "volume": "volume",
                },
            },
        },
        "universe": {
            "provider": "static",
            "options": {
                "instruments": {sym: {"asset_class": "crypto", "currency": "USD"} for sym in symbols},
                "universes": {"spot": list(symbols)},
            },
        },
        "aux_features": {"provider": "none"},
        "microstructure": {"provider": "open"},
        "execution_profile": {
            "entry_price_field": entry_price_field,
            "exit_price_field": entry_price_field,
            "min_entry_offset_bars": 1,
            "exit_adjustment": 0,
            "return_unit": "decimal",
            "gap_rule": "endpoints_only",
            "boundary_policy": "cross_session",
            "allow_short": allow_short,
            "commission_bps": commission_bps,
            "sell_tax_bps": sell_tax_bps,
            "slippage_bps": 0.0,
            "benchmark_instrument": None,
        },
    }
    slot = build_declarative_slot(SlotConfig.from_mapping(cfg), base_dir=slot_dir)
    from utils.time_axis import Frequency

    bars = slot.bar_feed.read_execution_bars(
        list(symbols), Frequency.parse("1h"), start_utc=hours[0], end_utc=hours[-1]
    )
    close_df = bars.pivot(index="timestamp_utc", columns="instrument_id", values="close").sort_index()
    open_df = bars.pivot(index="timestamp_utc", columns="instrument_id", values="open").sort_index()
    if _HOURLY_SLOT_CACHE_DIR is not None:
        _HOURLY_SLOT_CACHE[cache_key] = (slot, close_df, open_df)
        return slot, close_df.copy(), open_df.copy()
    return slot, close_df, open_df


def test_intraday_dynamic_pool_respects_bar_timestamps_and_session_dates(tmp_path: Path) -> None:
    slot, close_df, open_df = _make_24x7_hourly_slot(
        tmp_path, start="2026-01-05", end="2026-01-06", allow_short=False
    )
    scores = pd.DataFrame(1.0, index=close_df.index, columns=["A", "B"])
    dynamic_pools = {
        "2026-01-05 09:00:00Z": ["A"],
        "2026-01-05 15:00:00Z": ["B"],
    }
    runner = VectorBTBacktestRunner(
        {"top_k_strategy": {"top_k": 1, "holding_period": 1, "score_source": "input_factor", "cost_rate": 0.0}},
        slot=slot,
        frequency="1h",
    )
    res = runner.run_backtest(scores, close_df, open_df=open_df, dynamic_pools=dynamic_pools)
    runner.close()
    assert "error" not in res, res
    tw = runner._last_target_weights
    t_09 = pd.Timestamp("2026-01-05 09:00:00Z")
    t_15 = pd.Timestamp("2026-01-05 15:00:00Z")
    assert tw.loc[t_09, "A"] == pytest.approx(100_000.0)
    assert pd.isna(tw.loc[t_09, "B"])
    assert tw.loc[t_15, "A"] == pytest.approx(0.0)
    assert tw.loc[t_15, "B"] == pytest.approx(100_000.0)

    # Date-only pool key resolves to the Slot session's opening bar even when
    # the session opens on the prior UTC calendar day (e.g. Asia/Shanghai night/morning).
    from dataclasses import replace
    sh_cal = SessionCalendar("XSHG", "2026-01-05", "2026-01-06")
    sh_grid = sh_cal.bar_grid("5min")
    sh_bars_csv = tmp_path / "sh_bars.csv"
    sh_rows = []
    for sym in ("A", "B"):
        for ts in sh_grid["timestamp_utc"]:
            sh_rows.append(
                {
                    "symbol": sym,
                    "time": (ts + pd.Timedelta(minutes=5)).isoformat(),
                    "open": 100.0,
                    "high": 101.0,
                    "low": 99.0,
                    "close": 100.0,
                    "volume": 1000.0,
                }
            )
    pd.DataFrame(sh_rows).to_csv(sh_bars_csv, index=False)
    sh_cfg = {
        "schema_version": 1,
        "slot_id": "xshg_5m_probe",
        "calendar": {"provider": "pmc", "options": {"calendar_id": "XSHG", "start": "2026-01-05", "end": "2026-01-06"}},
        "bar_feed": {
            "provider": "csv_files",
            "options": {
                "paths": [sh_bars_csv.name],
                "frequency": "5min",
                "timestamp_anchor": "bar_end",
                "source_timezone": "UTC",
                "volume_mode": "interval",
                "data_version": "v1",
                "column_mapping": {"symbol": "instrument_id", "time": "timestamp", "open": "open", "high": "high", "low": "low", "close": "close", "volume": "volume"},
            },
        },
        "universe": {"provider": "static", "options": {"instruments": {s: {"asset_class": "equity", "currency": "CNY"} for s in ("A", "B")}, "universes": {"all": ["A", "B"]}}},
        "aux_features": {"provider": "none"},
        "microstructure": {"provider": "open"},
        "execution_profile": {"entry_price_field": "open", "exit_price_field": "open", "min_entry_offset_bars": 1, "exit_adjustment": 0, "return_unit": "decimal", "gap_rule": "endpoints_only", "boundary_policy": "cross_session", "allow_short": False, "commission_bps": 0.0, "sell_tax_bps": 0.0, "slippage_bps": 0.0, "benchmark_instrument": None},
    }
    sh_slot = build_declarative_slot(SlotConfig.from_mapping(sh_cfg), base_dir=tmp_path)
    from utils.time_axis import Frequency
    sh_exec = sh_slot.bar_feed.read_execution_bars(["A", "B"], Frequency.parse("5min"), start_utc=sh_grid["timestamp_utc"].min(), end_utc=sh_grid["timestamp_utc"].max())
    sh_close = sh_exec.pivot(index="timestamp_utc", columns="instrument_id", values="close").sort_index()
    sh_scores = pd.DataFrame(1.0, index=sh_close.index, columns=["A", "B"])
    sh_runner = VectorBTBacktestRunner({"top_k_strategy": {"top_k": 1, "holding_period": 1, "score_source": "input_factor", "cost_rate": 0.0}}, slot=sh_slot, frequency="5min")
    sh_res = sh_runner.run_backtest(sh_scores, sh_close, dynamic_pools={"2026-01-05": ["A"], "2026-01-06": ["B"]})
    sh_runner.close()
    assert "error" not in sh_res, sh_res
    jan6_open = sh_grid.loc[sh_grid["session_id"].eq("2026-01-06"), "timestamp_utc"].iloc[0]
    assert jan6_open.strftime("%H:%M") == "01:30"
    assert sh_runner._last_target_weights.loc[jan6_open, "B"] == pytest.approx(100_000.0)


def test_misaligned_factor_index_never_overwritten_onto_earlier_bars(tmp_path: Path) -> None:
    slot, close_df, open_df = _make_24x7_hourly_slot(
        tmp_path, start="2026-01-05", end="2026-01-05", allow_short=False
    )
    jan5_close = close_df.loc["2026-01-05 00:00:00Z":"2026-01-05 23:00:00Z"]
    jan5_open = open_df.loc[jan5_close.index]

    naive_jan6 = pd.DataFrame(
        1.0,
        index=pd.date_range("2026-01-06 00:00:00", periods=len(jan5_close), freq="1h"),
        columns=["A", "B"],
    )
    runner = VectorBTBacktestRunner(
        {"top_k_strategy": {"top_k": 1, "holding_period": 1, "score_source": "input_factor", "cost_rate": 0.0}},
        slot=slot,
        frequency="1h",
    )
    with pytest.raises(ValueError, match="timezone-aware"):
        runner.run_backtest(naive_jan6, jan5_close, open_df=jan5_open)

    utc_jan6 = naive_jan6.set_axis(naive_jan6.index.tz_localize("UTC"), axis=0)
    res = runner.run_backtest(
        utc_jan6,
        jan5_close,
        open_df=jan5_open,
        rebalance_dates=[pd.Timestamp("2026-01-05 01:00:00Z").to_pydatetime()],
    )
    runner.close()
    assert res.get("error") == "All weights NaN" or res.get("trade_count", 0) == 0


def test_short_orders_and_exits_enforce_directional_tradability_masks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slot, close_df, open_df = _make_24x7_hourly_slot(
        tmp_path, start="2026-01-05", end="2026-01-05", allow_short=True
    )
    sub_close = close_df.iloc[:4]
    sub_open = open_df.iloc[:4]
    scores = pd.DataFrame({"A": [2.0, 2.0, 2.0, 2.0], "B": [1.0, 1.0, 1.0, 1.0]}, index=sub_close.index)
    runner = VectorBTBacktestRunner(
        {"top_k_strategy": {"top_k": 1, "holding_period": 1, "score_source": "input_factor", "cost_rate": 0.0}},
        slot=slot,
        frequency="1h",
    )
    t1 = sub_close.index[1]
    t2 = sub_close.index[2]
    t3 = sub_close.index[3]
    seen_calls: list[tuple[str, str, bool]] = []

    def mask(date_str: str, stocks: list[str], side: str = "both", require_non_st: bool = True) -> list[str]:
        ts = pd.Timestamp(date_str).tz_convert("UTC") if pd.Timestamp(date_str).tzinfo else pd.Timestamp(date_str, tz="UTC")
        for s in stocks:
            seen_calls.append((s, side, require_non_st))
        if ts == t1 and side == "sell":
            # B allows buy but forbids sell -> cannot short B at t1
            return [s for s in stocks if s != "B"]
        if ts == t2 and side == "buy":
            # Later short cover on B at t2 is blocked when buy is forbidden
            return [s for s in stocks if s != "B"]
        return list(stocks)

    monkeypatch.setattr(runner, "_filter_tradeable_stocks", mask)
    weights = runner._compute_target_weights(
        scores,
        sub_close,
        {t1.isoformat(): ["A", "B"]},
        [t1.to_pydatetime()],
        open_df=sub_open,
    )
    assert weights.loc[t1, "A"] == pytest.approx(50_000.0)
    assert pd.isna(weights.loc[t1, "B"])

    # Now verify closing an existing short uses side='buy' (not 'sell') on liquidation & retry
    seen_calls.clear()
    def mask_short_exit(date_str: str, stocks: list[str], side: str = "both", require_non_st: bool = True) -> list[str]:
        ts = pd.Timestamp(date_str).tz_convert("UTC") if pd.Timestamp(date_str).tzinfo else pd.Timestamp(date_str, tz="UTC")
        for s in stocks:
            seen_calls.append((s, side, require_non_st))
        if ts == t2 and side == "buy":
            return [s for s in stocks if s != "B"]
        return list(stocks)

    monkeypatch.setattr(runner, "_filter_tradeable_stocks", mask_short_exit)
    weights2 = runner._compute_target_weights(
        scores,
        sub_close,
        {t1.isoformat(): ["A", "B"], t2.isoformat(): []},
        [t1.to_pydatetime(), t2.to_pydatetime()],
        open_df=sub_open,
    )
    assert weights2.loc[t1, "B"] == pytest.approx(-50_000.0)
    assert weights2.loc[t2, "A"] == pytest.approx(0.0)
    assert pd.isna(weights2.loc[t2, "B"])  # short cover blocked at t2 (buy forbidden)
    assert weights2.loc[t3, "B"] == pytest.approx(0.0)  # retried and covered at t3
    assert ("B", "buy", False) in seen_calls


@pytest.mark.slow
def test_ashare_default_cost_rate_and_asymmetric_sell_tax_parity(_ashare_parity_bundle) -> None:
    db_path, _, sessions, close_df, open_df, dynamic_pools, bundle_path = _ashare_parity_bundle
    close_df = close_df.copy()
    open_df = open_df.copy()
    dummy_factor = pd.DataFrame(1.0, index=sessions, columns=close_df.columns)
    cfg = {
        "top_k_strategy": {
            "top_k": 2,
            "holding_period": 1,
            "enable_tday_filter": True,
        },
        "calendar_filters": {"skip_months": []},
    }
    legacy = VectorBTBacktestRunner(
        cfg, bundle_path=bundle_path, factor_db_path=str(db_path), price_db_path=str(db_path)
    )
    legacy_res = legacy.run_backtest(dummy_factor, close_df, open_df=open_df, dynamic_pools=dynamic_pools)
    legacy.close()
    assert legacy.cost_rate == pytest.approx(0.003)

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        default_slot = build_jq_ashare_local(conn, start="2023-01-03", end="2023-03-31")
        slot_runner = VectorBTBacktestRunner(
            cfg, slot=default_slot, bundle_path=bundle_path, factor_db_path=str(db_path)
        )
        slot_res = slot_runner.run_backtest(dummy_factor, close_df, open_df=open_df, dynamic_pools=dynamic_pools)
        slot_runner.close()
        assert slot_runner.cost_rate == pytest.approx(0.003)
        np.testing.assert_allclose(
            slot_res["portfolio"].value().to_numpy(dtype=float),
            legacy_res["portfolio"].value().to_numpy(dtype=float),
            rtol=0,
            atol=1e-12,
        )

        zero_slot = build_jq_ashare_local(
            conn, start="2023-01-03", end="2023-03-31", commission_bps=0.0, sell_tax_bps=0.0
        )
        zero_runner = VectorBTBacktestRunner(
            cfg, slot=zero_slot, bundle_path=bundle_path, factor_db_path=str(db_path)
        )
        zero_res = zero_runner.run_backtest(dummy_factor, close_df, open_df=open_df, dynamic_pools=dynamic_pools)
        zero_runner.close()
        assert zero_runner.cost_rate == pytest.approx(0.0)
        assert zero_res["portfolio"].value().iloc[2] > slot_res["portfolio"].value().iloc[2]

        asym_slot = build_jq_ashare_local(
            conn, start="2023-01-03", end="2023-03-31", commission_bps=5.0, sell_tax_bps=10.0
        )
        asym_runner = VectorBTBacktestRunner(
            cfg, slot=asym_slot, bundle_path=bundle_path, factor_db_path=str(db_path)
        )
        asym_res = asym_runner.run_backtest(dummy_factor, close_df, open_df=open_df, dynamic_pools=dynamic_pools)
        asym_runner.close()
        orders = asym_res["portfolio"].orders.records_readable
        buys = orders[orders["Side"] == "Buy"]
        sells = orders[orders["Side"] == "Sell"]
        assert not buys.empty and not sells.empty
        np.testing.assert_allclose(
            buys["Fees"].to_numpy(dtype=float),
            (buys["Size"] * buys["Price"]).to_numpy(dtype=float) * 0.0005,
            rtol=0,
            atol=1e-9,
        )
        np.testing.assert_allclose(
            sells["Fees"].to_numpy(dtype=float),
            (sells["Size"] * sells["Price"]).to_numpy(dtype=float) * 0.0015,
            rtol=0,
            atol=1e-9,
        )
    finally:
        conn.close()


def test_ashare_held_st_stock_cannot_be_bought_but_can_exit(tmp_path: Path) -> None:
    db_path = tmp_path / "ashare_st.duckdb"
    dates = pd.DatetimeIndex(["2023-01-04", "2023-01-05", "2023-01-06"])
    stocks = ["000001.XSHE", "000002.XSHE"]
    conn = duckdb.connect(str(db_path))
    declare_market_db(conn, 'cn_equity')
    try:
        conn.execute(
            "CREATE TABLE price_data_daily ("
            "stock_code VARCHAR, date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, "
            "volume DOUBLE, money DOUBLE, factor DOUBLE, high_limit DOUBLE, low_limit DOUBLE, paused INTEGER)"
        )
        for d in dates:
            for s in stocks:
                conn.execute(
                    "INSERT INTO price_data_daily VALUES (?, ?, 10.0, 11.0, 9.0, 10.0, 1000.0, 10000.0, 1.0, 11.0, 9.0, 0)",
                    [s, d.date()],
                )
        conn.execute("CREATE TABLE historical_st_daily (stock_code VARCHAR, date DATE, is_st BOOLEAN)")
        conn.execute(
            "INSERT INTO historical_st_daily VALUES ('000001.XSHE', DATE '2023-01-05', true), ('000001.XSHE', DATE '2023-01-06', true)"
        )
    finally:
        conn.close()

    conn_ro = duckdb.connect(str(db_path), read_only=True)
    try:
        slot = build_jq_ashare_local(conn_ro, start="2023-01-04", end="2023-01-06")
        # S2/S4 default tradability_mask still excludes ST
        grid = slot.calendar.bar_grid("1d", "2023-01-05", "2023-01-05")
        assert not bool(slot.microstructure.tradability_mask(grid.assign(side="sell"), instrument_id="000001.XSHE").iloc[0])

        scores = pd.DataFrame(
            [[2.0, 1.0], [3.0, 1.0], [3.0, 1.0]],
            index=dates,
            columns=stocks,
        )
        prices = pd.DataFrame(10.0, index=dates, columns=stocks)
        runner = VectorBTBacktestRunner(
            {"top_k_strategy": {"top_k": 1, "score_source": "input_factor", "cost_rate": 0.0}},
            slot=slot,
        )
        assert runner._filter_tradeable_stocks("2023-01-05", ["000001.XSHE"], side="buy", require_non_st=True) == []
        assert runner._filter_tradeable_stocks("2023-01-05", ["000001.XSHE"], side="sell", require_non_st=False) == ["000001.XSHE"]

        weights = runner._compute_target_weights(
            scores, prices, {}, [dates[1], dates[2]], open_df=prices
        )
        assert pd.isna(weights.loc[dates[1], "000001.XSHE"])
        assert weights.loc[dates[1], "000002.XSHE"] > 0
        runner.close()
    finally:
        conn_ro.close()

    # Transition from non-ST on 2023-01-05 to ST on 2023-01-06
    conn_w = duckdb.connect(str(db_path))
    conn_w.execute("DELETE FROM historical_st_daily WHERE date = DATE '2023-01-05'")
    conn_w.close()
    conn_ro2 = duckdb.connect(str(db_path), read_only=True)
    try:
        slot2 = build_jq_ashare_local(conn_ro2, start="2023-01-04", end="2023-01-06")
        runner2 = VectorBTBacktestRunner(
            {"top_k_strategy": {"top_k": 1, "score_source": "input_factor", "cost_rate": 0.0}},
            slot=slot2,
        )
        weights2 = runner2._compute_target_weights(
            scores, prices, {}, [dates[1], dates[2]], open_df=prices
        )
        assert weights2.loc[dates[1], "000001.XSHE"] > 0
        assert weights2.loc[dates[2], "000001.XSHE"] == pytest.approx(0.0)
        assert weights2.loc[dates[2], "000002.XSHE"] > 0
        runner2.close()
    finally:
        conn_ro2.close()


def test_slot_entry_price_field_open_executes_without_explicit_open_df(tmp_path: Path) -> None:
    slot, close_df, _ = _make_24x7_hourly_slot(
        tmp_path,
        start="2026-01-05",
        end="2026-01-05",
        entry_price_field="open",
        allow_short=False,
        open_price=110.0,
        close_price=100.0,
    )
    sub_close = close_df.iloc[:3]
    scores = pd.DataFrame({"A": [2.0, 2.0, 2.0], "B": [1.0, 1.0, 1.0]}, index=sub_close.index)
    runner = VectorBTBacktestRunner(
        {"top_k_strategy": {"top_k": 1, "holding_period": 1, "score_source": "input_factor", "cost_rate": 0.0}},
        slot=slot,
        frequency="1h",
    )
    res = runner.run_backtest(
        scores,
        sub_close,
        rebalance_dates=[sub_close.index[1].to_pydatetime()],
    )
    runner.close()
    assert "error" not in res, res
    orders = res["portfolio"].orders.records_readable
    assert len(orders) == 1
    assert float(orders["Price"].iloc[0]) == pytest.approx(110.0)


def test_legacy_ashare_scheme_b_factor_loader_isolates_by_jq_ashare_local_slot(
    tmp_path: Path, _ashare_parity_bundle,
) -> None:
    db_path, _, sessions, close_df, open_df, dynamic_pools, _ = _ashare_parity_bundle
    store_root = tmp_path / "factor_store"
    ext_cal = SessionCalendar("XSHG", "2023-01-03", "2023-03-31")
    ext_grid = ext_cal.bar_grid("1d")
    ext_rows = ext_grid.assign(instrument_id="000001.XSHE", factor_value=42.0)[
        ["instrument_id", "timestamp_utc", "session_id", "factor_value"]
    ]
    ext_hash = _save_scheme_b_factor(
        store_root,
        slot_id="external_other_slot",
        slot_config_hash="c" * 64,
        calendar=ext_cal,
        factor_id="momentum",
        frequency="1d",
        frame=ext_rows,
    )

    runner = VectorBTBacktestRunner(
        {"top_k_strategy": {"top_k": 1}},
        price_db_path=str(db_path),
        factor_values_store=store_root,
    )
    loader = runner._slot_provider.create_factor_loader(
        factor_db_path=None,
        factor_db_conn=None,
        shared_cache=None,
        price_db_path=str(db_path),
        price_db_conn=None,
    )
    assert loader is not None
    assert loader.slot_id == "jq_ashare_local"
    day_str = sessions[2].strftime("%Y-%m-%d")
    by_name = loader.load_factors(day_str, ["000001.XSHE"], ["momentum"])
    by_hash = loader.load_factors(day_str, ["000001.XSHE"], [ext_hash])
    assert pd.isna(by_name.loc["000001.XSHE", "momentum"])
    assert pd.isna(by_hash.loc["000001.XSHE", ext_hash])

    pinned_loader = FactorLoader(
        factor_values_store=store_root,
        slot_id="jq_ashare_local",
        frequency="1d",
        factor_identities={"momentum": ext_hash},
    )
    with pytest.raises(ValueError, match="slot_id='jq_ashare_local'"):
        pinned_loader.load_factors(day_str, ["000001.XSHE"], ["momentum"])
    runner.close()


def test_annualization_invariant_across_weekday_and_weekend_subwindows_of_24x7_slot(tmp_path: Path) -> None:
    slot, close_df, open_df = _make_24x7_hourly_slot(
        tmp_path, start="2026-01-03", end="2026-01-09", allow_short=True
    )
    # Mon-Wed (weekdays only) vs Sat-Sun (weekend only) from the exact same 24/7 slot
    weekday_close = close_df.loc["2026-01-05 00:00:00Z":"2026-01-06 23:00:00Z"]
    weekend_close = close_df.loc["2026-01-03 00:00:00Z":"2026-01-04 23:00:00Z"]
    runner = VectorBTBacktestRunner(
        {"top_k_strategy": {"top_k": 1, "holding_period": 1, "score_source": "input_factor", "cost_rate": 0.0}},
        slot=slot,
        frequency="1h",
    )
    wf, wy, wbars = runner._slot_provider.annualization_spec()
    assert pd.Timedelta(wf) == pd.Timedelta("1h")
    assert wbars == pytest.approx(8760.0)
    assert runner._vbt_freq_and_year_freq(pd.DatetimeIndex(weekday_close.index)) == (
        wf,
        pd.Timedelta(days=365),
    )
    assert runner._vbt_freq_and_year_freq(pd.DatetimeIndex(weekend_close.index)) == (
        wf,
        pd.Timedelta(days=365),
    )

    # Also verify A-share daily preserves 252 convention and delegates to calendar_annual_sessions
    ashare_runner = VectorBTBacktestRunner({"top_k_strategy": {"top_k": 1}})
    from utils.session_calendar import SessionCalendar, TradingCalendar
    b_dates = pd.bdate_range("2026-01-05", periods=5)
    b_cal = TradingCalendar(b_dates, b_dates[0], b_dates[-1])
    assert ashare_runner._slot_provider.annualization_spec(calendar=b_cal) == ("1D", "252D", 252.0)
    for cal_id in ("UTC_24X7", "BINANCE_UTC"):
        cal_247 = SessionCalendar(cal_id, "2026-01-01", "2026-01-10")
        assert ashare_runner._slot_provider.annualization_spec(calendar=cal_247) == ("1D", "365D", 365.0)
    cal_6d = SessionCalendar(
        "SYNTH_6D", "2026-01-01", "2026-01-14",
        custom_sessions={"timezone": "UTC", "weekdays": [0, 1, 2, 3, 4, 5],
                         "segments": [{"open": "09:00", "close": "15:00", "open_day_offset": 0, "close_day_offset": 0}]},
    )
    f_6d, y_6d, b_6d = ashare_runner._slot_provider.annualization_spec(calendar=cal_6d)
    assert f_6d == "1D" and b_6d == pytest.approx(365.0 * 6.0 / 7.0)
    assert pd.Timedelta(y_6d) / pd.Timedelta(f_6d) == pytest.approx(365.0 * 6.0 / 7.0)

    scores_wd = pd.DataFrame({"A": 2.0, "B": 1.0}, index=weekday_close.index)
    res_wd = runner.run_backtest(
        scores_wd,
        weekday_close,
        open_df=open_df.loc[weekday_close.index],
        rebalance_dates=[weekday_close.index[1].to_pydatetime()],
    )
    orders_val = float((res_wd["portfolio"].orders.records_readable["Size"] * res_wd["portfolio"].orders.records_readable["Price"]).abs().sum())
    avg_val = float(res_wd["portfolio"].value().mean())
    expected_turnover = orders_val / avg_val / (len(weekday_close) / 8760.0) / 2.0
    assert res_wd["annual_turnover"] == pytest.approx(expected_turnover, rel=0, abs=1e-9)
    runner.close()


def test_top_k_benchmark_instrument_propagates_to_regime_and_crisis_spread(tmp_path: Path) -> None:
    slot, _, _ = _make_24x7_hourly_slot(
        tmp_path, start="2026-01-05", end="2026-01-06", allow_short=False
    )
    cal_grid = slot.calendar.bar_grid("1d")
    n_days = len(cal_grid)
    aux_calls: list[list[str]] = []

    class SpreadAux:
        def read_aux_features(self, grid: pd.DataFrame, *, features: list[str]) -> pd.DataFrame:
            aux_calls.append(sorted(set(grid["instrument_id"])))
            out = grid[["instrument_id", "timestamp_utc", "session_id"]].copy()
            out["available_at_utc"] = out["timestamp_utc"]
            out["index_price_daily.close"] = np.where(
                out["instrument_id"].eq("MICRO"), 100.0 + np.arange(len(out)) * 0.5, 100.0
            )
            return out

    from dataclasses import replace

    # Build a longer 60-day calendar so rolling spread has enough observations
    long_cal = SessionCalendar("XSHG", "2026-01-05", "2026-04-30")
    slot_with_aux = replace(slot, calendar=long_cal, aux_features=SpreadAux())
    runner = VectorBTBacktestRunner(
        {
            "top_k_strategy": {
                "top_k": 1,
                "benchmark_instrument": "REF",
            }
        },
        slot=slot_with_aux,
    )
    assert runner.benchmark_instrument == "REF"
    rf = {"micro_index": "MICRO", "spread_window_days": 2, "zscore_window_days": 20}
    spread = runner._regime_spread_zscore(rf)
    assert spread is not None and not spread.empty
    assert aux_calls[-1] == ["MICRO", "REF"]

    # Explicit sub-strategy benchmark_index retains priority over top_k_strategy.benchmark_instrument
    rf_sub = {
        "micro_index": "MICRO",
        "benchmark_index": "SUB_BENCH",
        "spread_window_days": 2,
        "zscore_window_days": 20,
    }
    spread_sub = runner._regime_spread_zscore(rf_sub)
    assert spread_sub is not None and not spread_sub.empty
    assert aux_calls[-1] == ["MICRO", "SUB_BENCH"]

    # Crisis guard spread path also receives REF
    cg = {
        "signals": {
            "limit_down": {"enabled": False},
            "turnover_collapse": {"enabled": False},
            "breadth": {"enabled": False},
            "spread": {
                "enabled": True,
                "micro_index": "MICRO",
                "benchmark_index": None,
                "spread_window_days": 2,
                "zscore_window_days": 20,
                "z_threshold": -1.5,
            },
        },
        "min_triggers": 1,
        "derisk_exposure": 0.5,
        "hard_exit_triggers": 2,
        "cooldown_days": 1,
    }
    votes = runner._crisis_guard_vote_series(cg, ["A"], pd.DataFrame())
    assert len(votes) == 1
    assert aux_calls[-1] == ["MICRO", "REF"]
    runner.close()


def test_truncated_window_date_pool_does_not_override_same_day_update(tmp_path: Path) -> None:
    slot, close_df, open_df = _make_24x7_hourly_slot(
        tmp_path, start="2026-01-05", end="2026-01-05", allow_short=False
    )
    trunc_close = close_df.loc["2026-01-05 13:00:00Z":]
    trunc_open = open_df.loc[trunc_close.index]
    scores = pd.DataFrame({"A": 1.0, "B": 2.0}, index=trunc_close.index)
    dynamic_pools = {
        "2026-01-05": ["A"],
        "2026-01-05 12:00:00Z": ["B"],
    }
    runner = VectorBTBacktestRunner(
        {"top_k_strategy": {"top_k": 1, "holding_period": 1, "score_source": "input_factor", "cost_rate": 0.0}},
        slot=slot,
        frequency="1h",
    )
    t_14 = pd.Timestamp("2026-01-05 14:00:00Z")
    res = runner.run_backtest(
        scores,
        trunc_close,
        open_df=trunc_open,
        dynamic_pools=dynamic_pools,
        rebalance_dates=[t_14.to_pydatetime()],
    )
    assert "error" not in res, res
    tw = runner._last_target_weights
    assert tw.loc[t_14, "B"] == pytest.approx(100_000.0)
    assert pd.isna(tw.loc[t_14, "A"])

    # Pre-window updates determine membership but cannot schedule a catch-up trade.
    reb = runner._slot_provider.resolve_pool_rebalance_dates(trunc_close.index, dynamic_pools.keys())
    assert reb == []
    res_auto = runner.run_backtest(scores, trunc_close, open_df=trunc_open, dynamic_pools=dynamic_pools)
    runner.close()
    assert res_auto["portfolio"].orders.records_readable.empty


def test_overlay_reallocation_rechecks_directional_masks_for_restricted_short(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    symbols = ("A", "B", "C", "D")
    slot, close_df, open_df = _make_24x7_hourly_slot(
        tmp_path, start="2026-01-05", end="2026-01-05", allow_short=True, symbols=symbols
    )
    sub_close = close_df.iloc[:4]
    sub_open = open_df.iloc[:4]
    t1 = sub_close.index[1]
    t2 = sub_close.index[2]
    scores = pd.DataFrame(
        {
            "A": [4.0, 4.0, 4.0, 4.0],
            "D": [3.0, 3.0, 3.0, 3.0],
            "B": [-3.0, -3.0, -3.0, -3.0],
            "C": [-4.0, -4.0, -4.0, -4.0],
        },
        index=sub_close.index,
    )
    runner = VectorBTBacktestRunner(
        {
            "top_k_strategy": {
                "top_k": 2,
                "holding_period": 1,
                "score_source": "input_factor",
                "cost_rate": 0.0,
                "banding": {"enabled": True},
            }
        },
        slot=slot,
        frequency="1h",
    )

    def mask(date_str: str, stocks: list[str], side: str = "both", require_non_st: bool = True) -> list[str]:
        ts = pd.Timestamp(date_str).tz_convert("UTC") if pd.Timestamp(date_str).tzinfo else pd.Timestamp(date_str, tz="UTC")
        if ts == t2:
            if side == "buy":
                return [s for s in stocks if s != "B"]
            if side == "sell":
                return [s for s in stocks if s != "C"]
        return list(stocks)

    monkeypatch.setattr(runner, "_filter_tradeable_stocks", mask)
    weights = runner._compute_target_weights(
        scores,
        sub_close,
        {},
        [t1.to_pydatetime(), t2.to_pydatetime()],
        open_df=sub_open,
        exposure_by_date={t1: 1.0, t2: 0.8},
    )
    # t1 opens equal-weight long/short: A=+25k, D=+25k, B=-25k, C=-25k
    assert weights.loc[t1, "B"] == pytest.approx(-25_000.0)
    assert weights.loc[t1, "C"] == pytest.approx(-25_000.0)
    # t2: B cannot buy (stays NaN); C cannot sell, so C must NEVER receive a target < -25,000
    assert pd.isna(weights.loc[t2, "B"])
    c_t2 = weights.loc[t2, "C"]
    assert pd.isna(c_t2) or c_t2 >= -25_000.0 - 1e-9

    pf = runner._simulate_portfolio(weights, sub_close, sub_open, True)
    orders = pf.orders.records_readable
    c_sells_at_t2 = orders[
        orders["Column"].astype(str).eq("C")
        & orders["Side"].eq("Sell")
        & (pd.to_datetime(orders["Timestamp"], utc=True) == t2)
    ]
    assert c_sells_at_t2.empty
    runner.close()


def test_utc_bar_skip_month_liquidates_long_and_short_at_first_bar_of_skip_interval(
    tmp_path: Path,
) -> None:
    slot, close_df, open_df = _make_24x7_hourly_slot(
        tmp_path, start="2026-01-31", end="2026-02-01", allow_short=True, symbols=("A", "B")
    )
    sub_close = close_df.loc["2026-01-31 21:00:00Z":"2026-02-01 03:00:00Z"]
    sub_open = open_df.loc[sub_close.index]
    scores = pd.DataFrame({"A": 2.0, "B": -2.0}, index=sub_close.index)
    t_open = pd.Timestamp("2026-01-31 23:00:00Z")
    t_feb_first = pd.Timestamp("2026-02-01 00:00:00Z")

    runner = VectorBTBacktestRunner(
        {
            "top_k_strategy": {
                "top_k": 1,
                "holding_period": 1,
                "score_source": "input_factor",
                "cost_rate": 0.0,
            },
            "calendar_filters": {"skip_months": [2]},
        },
        slot=slot,
        frequency="1h",
    )
    res = runner.run_backtest(
        scores,
        sub_close,
        open_df=sub_open,
        rebalance_dates=[t_open.to_pydatetime()],
    )
    runner.close()
    assert "error" not in res, res
    tw = runner._last_target_weights
    assert tw.loc[t_open, "A"] == pytest.approx(50_000.0)
    assert tw.loc[t_open, "B"] == pytest.approx(-50_000.0)
    assert tw.loc[t_feb_first, "A"] == pytest.approx(0.0)
    assert tw.loc[t_feb_first, "B"] == pytest.approx(0.0)

    orders = res["portfolio"].orders.records_readable
    feb_orders = orders[pd.to_datetime(orders["Timestamp"], utc=True) == t_feb_first]
    assert len(feb_orders) == 2
    assert set(feb_orders["Side"]) == {"Buy", "Sell"}
    assets = res["portfolio"].asset_value(group_by=False)
    assert np.allclose(assets.loc[t_feb_first:].to_numpy(dtype=float), 0.0)


def test_explicit_open_entry_field_rejects_missing_open_and_marks_nan_untradeable(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    slot, close_df, _ = _make_24x7_hourly_slot(
        tmp_path,
        start="2026-01-05",
        end="2026-01-05",
        entry_price_field="open",
        allow_short=False,
        open_price=110.0,
        close_price=100.0,
    )
    sub_close = close_df.iloc[:3]
    scores = pd.DataFrame({"A": [2.0, 2.0, 2.0], "B": [1.0, 1.0, 1.0]}, index=sub_close.index)
    orig_feed = slot.bar_feed

    class _WrappedFeed:
        def __init__(self, transform):
            self._transform = transform

        def read_signal_bars(self, instruments, frequency, *, start_utc, end_utc, as_of_utc):
            return orig_feed.read_signal_bars(
                instruments, frequency, start_utc=start_utc, end_utc=end_utc, as_of_utc=as_of_utc
            )

        def read_execution_bars(self, instruments, frequency, *, start_utc, end_utc):
            df = orig_feed.read_execution_bars(instruments, frequency, start_utc=start_utc, end_utc=end_utc)
            return self._transform(df)

    no_open_slot = replace(slot, bar_feed=_WrappedFeed(lambda df: df.drop(columns=["open"])))
    runner = VectorBTBacktestRunner(
        {"top_k_strategy": {"top_k": 1, "holding_period": 1, "score_source": "input_factor", "cost_rate": 0.0}},
        slot=no_open_slot,
        frequency="1h",
    )
    with pytest.raises(ValueError, match="entry_price_field='open'"):
        runner.run_backtest(scores, sub_close, rebalance_dates=[sub_close.index[1].to_pydatetime()])
    runner.close()

    def _raise_feed(_df):
        raise RuntimeError("feed unavailable")

    fail_slot = replace(slot, bar_feed=_WrappedFeed(_raise_feed))
    runner_fail = VectorBTBacktestRunner(
        {"top_k_strategy": {"top_k": 1, "holding_period": 1, "score_source": "input_factor", "cost_rate": 0.0}},
        slot=fail_slot,
        frequency="1h",
    )
    with pytest.raises(ValueError, match="entry_price_field='open'"):
        runner_fail.run_backtest(scores, sub_close, rebalance_dates=[sub_close.index[1].to_pydatetime()])
    runner_fail.close()

    # Partial NaN in open column marks only the missing bar untradeable (no close fallback)
    t1 = sub_close.index[1]

    def _mask_t1_open(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        mask = out["instrument_id"].eq("A") & (pd.to_datetime(out["timestamp_utc"], utc=True) == t1)
        out.loc[mask, "open"] = np.nan
        return out

    partial_slot = replace(slot, bar_feed=_WrappedFeed(_mask_t1_open))
    runner_partial = VectorBTBacktestRunner(
        {"top_k_strategy": {"top_k": 1, "holding_period": 1, "score_source": "input_factor", "cost_rate": 0.0}},
        slot=partial_slot,
        frequency="1h",
    )
    res_partial = runner_partial.run_backtest(scores, sub_close, rebalance_dates=[t1.to_pydatetime()])
    runner_partial.close()
    assert res_partial.get("error") == "All weights NaN" or res_partial.get("trade_count", 0) == 0


def test_hourly_vol_targeting_uses_bar_timestamp_key_and_strictly_prior_returns(
    tmp_path: Path,
) -> None:
    slot, close_df, open_df = _make_24x7_hourly_slot(
        tmp_path, start="2026-01-05", end="2026-01-05", allow_short=False, symbols=("A", "B")
    )
    sub_close = close_df.iloc[:10].copy()
    # Non-constant hourly prices for A so 02:00..06:00 returns have positive std
    a_px = np.array([100.0, 100.0, 102.0, 99.0, 103.0, 98.0, 104.0, 104.0, 104.0, 104.0])
    sub_close["A"] = a_px
    sub_open = sub_close.copy()
    scores = pd.DataFrame({"A": 2.0, "B": 1.0}, index=sub_close.index)
    t_01 = sub_close.index[1]
    t_07 = sub_close.index[7]
    assert t_07 == pd.Timestamp("2026-01-05 07:00:00Z")

    runner = VectorBTBacktestRunner(
        {
            "top_k_strategy": {
                "top_k": 1,
                "holding_period": 1,
                "score_source": "input_factor",
                "cost_rate": 0.0,
                "risk_overlay": {
                    "vol_targeting": {
                        "enabled": True,
                        "target_annual_vol": 0.10,
                        "lookback_days": 5,
                        "min_exposure": 0.01,
                        "max_exposure": 1.0,
                    }
                },
            }
        },
        slot=slot,
        frequency="1h",
    )
    res = runner.run_backtest(
        scores,
        sub_close,
        open_df=sub_open,
        rebalance_dates=[t_01.to_pydatetime(), t_07.to_pydatetime()],
    )
    runner.close()
    assert "error" not in res, res
    prior_5_rets = sub_close["A"].pct_change().iloc[2:7]
    expected_exp = float(np.clip(0.10 / (float(prior_5_rets.std()) * np.sqrt(8760.0)), 0.01, 1.0))
    assert expected_exp < 1.0
    assert runner._last_exposure_by_date[t_07] == pytest.approx(expected_exp, rel=0, abs=1e-12)
    assert pd.Timestamp("2026-01-05 00:00:00Z") not in runner._last_exposure_by_date
    tw = runner._last_target_weights
    nav_at_07 = float(res["portfolio"].value().iloc[6])
    # Pass-2 orders at 07:00 UTC reflect the scaled exposure rather than falling back to 1.0
    assert tw.loc[t_07, "A"] == pytest.approx(nav_at_07 * expected_exp, rel=1e-6)


def test_explicit_open_entry_field_resolves_slot_open_when_supplied_open_df_unaligned(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    slot, close_df, _ = _make_24x7_hourly_slot(
        tmp_path,
        start="2026-01-05",
        end="2026-01-05",
        entry_price_field="open",
        allow_short=False,
        open_price=110.0,
        close_price=100.0,
    )
    sub_close = close_df.iloc[:3]
    scores = pd.DataFrame({"A": [2.0, 2.0, 2.0], "B": [1.0, 1.0, 1.0]}, index=sub_close.index)

    # Disjoint columns in caller-supplied open_df must re-resolve from Slot BarFeed (110.0), never fall back to close (100.0)
    disjoint_open = pd.DataFrame(
        {"X": 99.0, "Y": 99.0},
        index=sub_close.index,
    )
    runner = VectorBTBacktestRunner(
        {"top_k_strategy": {"top_k": 1, "holding_period": 1, "score_source": "input_factor", "cost_rate": 0.0}},
        slot=slot,
        frequency="1h",
    )
    res = runner.run_backtest(
        scores,
        sub_close,
        open_df=disjoint_open,
        rebalance_dates=[sub_close.index[1].to_pydatetime()],
    )
    runner.close()
    assert "error" not in res, res
    orders = res["portfolio"].orders.records_readable
    assert len(orders) == 1
    assert float(orders["Price"].iloc[0]) == pytest.approx(110.0)

    # Disjoint dates in caller-supplied open_df also re-resolve from Slot BarFeed (110.0)
    wrong_date_open = pd.DataFrame(
        {"A": 99.0, "B": 99.0},
        index=close_df.index[-3:],
    )
    runner_dates = VectorBTBacktestRunner(
        {"top_k_strategy": {"top_k": 1, "holding_period": 1, "score_source": "input_factor", "cost_rate": 0.0}},
        slot=slot,
        frequency="1h",
    )
    res_dates = runner_dates.run_backtest(
        scores,
        sub_close,
        open_df=wrong_date_open,
        rebalance_dates=[sub_close.index[1].to_pydatetime()],
    )
    runner_dates.close()
    assert "error" not in res_dates, res_dates
    orders_dates = res_dates["portfolio"].orders.records_readable
    assert len(orders_dates) == 1
    assert float(orders_dates["Price"].iloc[0]) == pytest.approx(110.0)

    # If BarFeed also lacks usable open prices when open_df is unaligned, fail closed with ValueError
    orig_feed = slot.bar_feed

    class _NoOpenFeed:
        def read_signal_bars(self, instruments, frequency, *, start_utc, end_utc, as_of_utc):
            return orig_feed.read_signal_bars(
                instruments, frequency, start_utc=start_utc, end_utc=end_utc, as_of_utc=as_of_utc
            )

        def read_execution_bars(self, instruments, frequency, *, start_utc, end_utc):
            return orig_feed.read_execution_bars(
                instruments, frequency, start_utc=start_utc, end_utc=end_utc
            ).drop(columns=["open"])

    no_open_slot = replace(slot, bar_feed=_NoOpenFeed())
    runner_fail = VectorBTBacktestRunner(
        {"top_k_strategy": {"top_k": 1, "holding_period": 1, "score_source": "input_factor", "cost_rate": 0.0}},
        slot=no_open_slot,
        frequency="1h",
    )
    with pytest.raises(ValueError, match="entry_price_field='open'"):
        runner_fail.run_backtest(
            scores,
            sub_close,
            open_df=disjoint_open,
            rebalance_dates=[sub_close.index[1].to_pydatetime()],
        )
    runner_fail.close()


def test_overlay_liquidity_cap_preserves_capped_weights_and_enforces_caps_on_reallocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from utils.slots import SlotConfig
    from slots.declarative.slot import build_declarative_slot
    from utils.time_axis import Frequency

    def _build_hourly_slot_with_volumes(
        sub_dir: Path,
        *,
        symbols: tuple[str, ...],
        volumes: dict[str, float],
        allow_short: bool,
        start: str = "2026-01-03",
        end: str = "2026-01-05",
    ) -> tuple[Any, pd.DataFrame, pd.DataFrame]:
        sub_dir.mkdir(parents=True, exist_ok=True)
        bars_csv = sub_dir / "bars.csv"
        hours = pd.date_range(f"{start} 00:00:00Z", f"{end} 23:00:00Z", freq="1h")
        rows = [
            {
                "symbol": sym,
                "time": (ts + pd.Timedelta(hours=1)).isoformat(),
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.0,
                "volume": float(volumes[sym]),
            }
            for sym in symbols
            for ts in hours
        ]
        pd.DataFrame(rows).to_csv(bars_csv, index=False)
        cfg = {
            "schema_version": 1,
            "slot_id": "crypto_24x7_probe",
            "calendar": {
                "provider": "custom_sessions",
                "options": {
                    "calendar_id": "crypto_utc",
                    "start": start,
                    "end": end,
                    "custom_sessions": {
                        "timezone": "UTC",
                        "weekdays": [0, 1, 2, 3, 4, 5, 6],
                        "segments": [
                            {"open": "00:00", "close": "00:00", "open_day_offset": 0, "close_day_offset": 1}
                        ],
                    },
                },
            },
            "bar_feed": {
                "provider": "csv_files",
                "options": {
                    "paths": [bars_csv.name],
                    "frequency": "1h",
                    "timestamp_anchor": "bar_end",
                    "source_timezone": "UTC",
                    "volume_mode": "interval",
                    "data_version": "v1",
                    "column_mapping": {
                        "symbol": "instrument_id",
                        "time": "timestamp",
                        "open": "open",
                        "high": "high",
                        "low": "low",
                        "close": "close",
                        "volume": "volume",
                    },
                },
            },
            "universe": {
                "provider": "static",
                "options": {
                    "instruments": {sym: {"asset_class": "crypto", "currency": "USD"} for sym in symbols},
                    "universes": {"spot": list(symbols)},
                },
            },
            "aux_features": {"provider": "none"},
            "microstructure": {"provider": "open"},
            "execution_profile": {
                "entry_price_field": "open",
                "exit_price_field": "open",
                "min_entry_offset_bars": 1,
                "exit_adjustment": 0,
                "return_unit": "decimal",
                "gap_rule": "endpoints_only",
                "boundary_policy": "cross_session",
                "allow_short": allow_short,
                "commission_bps": 0.0,
                "sell_tax_bps": 0.0,
                "slippage_bps": 0.0,
                "benchmark_instrument": None,
            },
        }
        built = build_declarative_slot(SlotConfig.from_mapping(cfg), base_dir=sub_dir)
        bars = built.bar_feed.read_execution_bars(
            list(symbols), Frequency.parse("1h"), start_utc=hours[0], end_utc=hours[-1]
        )
        c_df = bars.pivot(index="timestamp_utc", columns="instrument_id", values="close").sort_index()
        o_df = bars.pivot(index="timestamp_utc", columns="instrument_id", values="open").sort_index()
        return built, c_df, o_df

    symbols = ("A", "B", "C")
    # Real multi-day hourly bars: A=100k/h (ADV=2.4M/day), B=200k/h (ADV=4.8M/day).
    # With holding_period=1 bar (1/24 day) and max_participation=0.25: cap(A)=25k, cap(B)=50k.
    slot, close_df, open_df = _build_hourly_slot_with_volumes(
        tmp_path / "asym_ls",
        symbols=symbols,
        volumes={"A": 1000.0, "B": 2000.0, "C": 1000.0},
        allow_short=True,
    )
    sub_close = close_df.loc["2026-01-05":].iloc[:4, :2]
    sub_open = open_df.loc["2026-01-05":].iloc[:4, :2]
    t1 = sub_close.index[1]
    scores_ls = pd.DataFrame({"A": 2.0, "B": -2.0}, index=sub_close.index)

    # 1. No blocked orders: real ADV caps (+25k / -50k) must NOT be scaled up to 100k gross
    runner_ls = VectorBTBacktestRunner(
        {
            "top_k_strategy": {
                "top_k": 1,
                "holding_period": 1,
                "score_source": "input_factor",
                "cost_rate": 0.0,
                "init_cash": 100_000.0,
                "liquidity_cap": {
                    "enabled": True,
                    "max_participation": 0.25,
                    "adv_lookback_days": 2,
                },
            }
        },
        slot=slot,
        frequency="1h",
    )
    res_ls = runner_ls.run_backtest(
        scores_ls,
        sub_close,
        open_df=sub_open,
        rebalance_dates=[t1.to_pydatetime()],
    )
    runner_ls.close()
    assert "error" not in res_ls, res_ls
    tw_ls = runner_ls._last_target_weights
    assert tw_ls.loc[t1, "A"] == pytest.approx(25_000.0)
    assert tw_ls.loc[t1, "B"] == pytest.approx(-50_000.0)
    orders_ls = res_ls["portfolio"].orders.records_readable
    a_ord = orders_ls[orders_ls["Column"].map(lambda c: (c[-1] if isinstance(c, tuple) else c) == "A")]
    b_ord = orders_ls[orders_ls["Column"].map(lambda c: (c[-1] if isinstance(c, tuple) else c) == "B")]
    assert float((a_ord["Size"] * a_ord["Price"]).abs().sum()) == pytest.approx(25_000.0)
    assert float((b_ord["Size"] * b_ord["Price"]).abs().sum()) == pytest.approx(50_000.0)

    # 2. Signed caps also enforce real ADV participation on short legs
    slot_sym, close_sym, open_sym = _build_hourly_slot_with_volumes(
        tmp_path / "sym_ls",
        symbols=symbols,
        volumes={"A": 1000.0, "B": 1000.0, "C": 1000.0},
        allow_short=True,
    )
    sub_close_sym = close_sym.loc["2026-01-05":].iloc[:4, :2]
    sub_open_sym = open_sym.loc["2026-01-05":].iloc[:4, :2]
    runner_ls_sym = VectorBTBacktestRunner(
        {
            "top_k_strategy": {
                "top_k": 1,
                "holding_period": 1,
                "score_source": "input_factor",
                "cost_rate": 0.0,
                "init_cash": 100_000.0,
                "liquidity_cap": {
                    "enabled": True,
                    "max_participation": 0.25,
                    "adv_lookback_days": 2,
                },
            }
        },
        slot=slot_sym,
        frequency="1h",
    )
    tw_sym = runner_ls_sym._compute_target_weights(
        scores_ls, sub_close_sym, {}, [t1.to_pydatetime()], open_df=sub_open_sym
    )
    runner_ls_sym.close()
    assert tw_sym.loc[t1, "A"] == pytest.approx(25_000.0)
    assert tw_sym.loc[t1, "B"] == pytest.approx(-25_000.0)

    # 3. Blocked order reallocation must re-enforce BOTH real ADV caps and directional masks
    symbols_4 = ("A", "B", "C", "D")
    # A/C/D=100k/h (2.4M/day -> cap 25k), B=240k/h (5.76M/day -> cap 60k)
    slot_long, close_long, open_long = _build_hourly_slot_with_volumes(
        tmp_path / "long_sub",
        symbols=symbols_4,
        volumes={"A": 1000.0, "B": 2400.0, "C": 1000.0, "D": 1000.0},
        allow_short=False,
    )
    sub_c3 = close_long.loc["2026-01-05":].iloc[:4]
    sub_o3 = open_long.loc["2026-01-05":].iloc[:4]
    t1_3 = sub_c3.index[1]
    t2_3 = sub_c3.index[2]
    scores_3 = pd.DataFrame(
        {
            "A": [1.0, 1.0, 1.0, 1.0],
            "B": [2.0, 2.0, 2.0, 2.0],
            "C": [3.0, 3.0, 3.0, 3.0],
            "D": [1.5, 1.5, 1.5, 1.5],
        },
        index=sub_c3.index,
    )
    runner_3 = VectorBTBacktestRunner(
        {
            "top_k_strategy": {
                "top_k": 3,
                "holding_period": 1,
                "score_source": "input_factor",
                "cost_rate": 0.0,
                "init_cash": 100_000.0,
                "enable_tday_filter": False,
                "banding": {"enabled": True},
                "liquidity_cap": {
                    "enabled": True,
                    "max_participation": 0.25,
                    "adv_lookback_days": 2,
                },
            }
        },
        slot=slot_long,
        frequency="1h",
    )

    def _mask_3(date_str: str, stocks: list[str], side: str = "both", require_non_st: bool = True) -> list[str]:
        ts = pd.Timestamp(date_str).tz_convert("UTC") if pd.Timestamp(date_str).tzinfo else pd.Timestamp(date_str, tz="UTC")
        if ts == t2_3 and side == "buy":
            # At t2, C cannot buy (0 -> 25k blocked initially) and B cannot buy (50k -> 60k triggered by reallocation)
            return [s for s in stocks if s not in {"B", "C"}]
        return list(stocks)

    monkeypatch.setattr(runner_3, "_filter_tradeable_stocks", _mask_3)
    tw_3 = runner_3._compute_target_weights(
        scores_3,
        sub_c3,
        {t1_3.isoformat(): ["A", "B", "D"], t2_3.isoformat(): ["A", "B", "C"]},
        [t1_3.to_pydatetime(), t2_3.to_pydatetime()],
        open_df=sub_o3,
    )
    runner_3.close()
    # At t1 (A, B, D): A=25k (capped), D=25k (capped), B=50k (absorbed excess <= 60k)
    assert tw_3.loc[t1_3, "A"] == pytest.approx(25_000.0)
    assert tw_3.loc[t1_3, "B"] == pytest.approx(50_000.0)
    assert tw_3.loc[t1_3, "D"] == pytest.approx(25_000.0)
    # At t2 (A, B, C): D exits (0.0), C blocked (0 -> 25k forbidden), B reallocation buy (50k -> 60k) forbidden:
    # A must stay <= 25k ADV cap, B must remain NaN (no forbidden buy above held 50k), C remains NaN
    assert tw_3.loc[t2_3, "A"] == pytest.approx(25_000.0)
    assert pd.isna(tw_3.loc[t2_3, "B"])
    assert pd.isna(tw_3.loc[t2_3, "C"])
    assert tw_3.loc[t2_3, "D"] == pytest.approx(0.0)

    # 4. Unpatched SlotDataProvider distinguishes session-aggregated ADV from single-bar ABV under UTC ISO timestamps
    adv_real = runner_ls._slot_provider.average_daily_value(
        ["A", "B"], "2026-01-05T02:00:00+00:00", 2, None, None
    )
    abv_real = runner_ls._slot_provider.average_bar_traded_value(
        ["A", "B"], "2026-01-05T02:00:00+00:00", 2, None, None
    )
    assert adv_real == {"A": pytest.approx(2_400_000.0), "B": pytest.approx(4_800_000.0)}
    assert abv_real == {"A": pytest.approx(100_000.0), "B": pytest.approx(200_000.0)}


def test_explicit_open_entry_field_handles_nan_intersection_and_all_nan_barfeed(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    slot, close_df, _ = _make_24x7_hourly_slot(
        tmp_path,
        start="2026-01-05",
        end="2026-01-05",
        entry_price_field="open",
        allow_short=False,
        open_price=110.0,
        close_price=100.0,
    )
    sub_close = close_df.iloc[:4]
    t1 = sub_close.index[1]
    t2 = sub_close.index[2]
    scores = pd.DataFrame(
        {"A": [2.0, 1.0, 1.0, 1.0], "B": [1.0, 2.0, 2.0, 2.0]},
        index=sub_close.index,
    )

    # 1. open_df intersects both columns (A) and dates (sub_close.index),
    #    but the intersection cells are all NaN (valid X in-sample, valid A only out-of-sample).
    #    Must NOT shrink common_stocks to ["A"] or skip BarFeed resolution.
    nan_intersection_open = pd.DataFrame(
        {
            "A": [np.nan] * len(sub_close) + [99.0, 99.0],
            "X": [99.0] * len(sub_close) + [np.nan, np.nan],
        },
        index=close_df.index[: len(sub_close) + 2],
    )
    runner = VectorBTBacktestRunner(
        {"top_k_strategy": {"top_k": 1, "holding_period": 1, "score_source": "input_factor", "cost_rate": 0.0}},
        slot=slot,
        frequency="1h",
    )
    res = runner.run_backtest(
        scores,
        sub_close,
        open_df=nan_intersection_open,
        rebalance_dates=[t1.to_pydatetime(), t2.to_pydatetime()],
    )
    runner.close()
    assert "error" not in res, res
    orders = res["portfolio"].orders.records_readable
    assert len(orders) == 3  # t1 buy A, t2 sell A + buy B (B preserved!)
    assert all(float(p) == pytest.approx(110.0) for p in orders["Price"])
    traded_cols = {c[-1] if isinstance(c, tuple) else c for c in orders["Column"]}
    assert traded_cols == {"A", "B"}

    # 2. BarFeed has an 'open' column whose values are all NaN -> fail closed with ValueError
    orig_feed = slot.bar_feed

    class _AllNanOpenFeed:
        def read_signal_bars(self, instruments, frequency, *, start_utc, end_utc, as_of_utc):
            return orig_feed.read_signal_bars(
                instruments, frequency, start_utc=start_utc, end_utc=end_utc, as_of_utc=as_of_utc
            )

        def read_execution_bars(self, instruments, frequency, *, start_utc, end_utc):
            df = orig_feed.read_execution_bars(
                instruments, frequency, start_utc=start_utc, end_utc=end_utc
            ).copy()
            df["open"] = np.nan
            return df

    all_nan_slot = replace(slot, bar_feed=_AllNanOpenFeed())
    for supplied_open in (None, nan_intersection_open):
        runner_fail = VectorBTBacktestRunner(
            {"top_k_strategy": {"top_k": 1, "holding_period": 1, "score_source": "input_factor", "cost_rate": 0.0}},
            slot=all_nan_slot,
            frequency="1h",
        )
        with pytest.raises(ValueError, match="entry_price_field='open'"):
            runner_fail.run_backtest(
                scores,
                sub_close,
                open_df=supplied_open,
                rebalance_dates=[t1.to_pydatetime()],
            )
        runner_fail.close()

    # 3. Partial missing open prices preserve skip-order semantics without raising
    def _mask_t1_a_open(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        mask = out["instrument_id"].eq("A") & (pd.to_datetime(out["timestamp_utc"], utc=True) == t1)
        out.loc[mask, "open"] = np.nan
        return out

    partial_slot = replace(slot, bar_feed=type("_PartialOpenFeed", (), {
        "read_signal_bars": lambda _s, instruments, frequency, *, start_utc, end_utc, as_of_utc: orig_feed.read_signal_bars(
            instruments, frequency, start_utc=start_utc, end_utc=end_utc, as_of_utc=as_of_utc
        ),
        "read_execution_bars": lambda _s, instruments, frequency, *, start_utc, end_utc: _mask_t1_a_open(
            orig_feed.read_execution_bars(instruments, frequency, start_utc=start_utc, end_utc=end_utc)
        ),
    })())
    runner_partial = VectorBTBacktestRunner(
        {"top_k_strategy": {"top_k": 1, "holding_period": 1, "score_source": "input_factor", "cost_rate": 0.0}},
        slot=partial_slot,
        frequency="1h",
    )
    res_partial = runner_partial.run_backtest(
        scores,
        sub_close,
        open_df=nan_intersection_open,
        rebalance_dates=[t1.to_pydatetime(), t2.to_pydatetime()],
    )
    runner_partial.close()
    assert "error" not in res_partial, res_partial
    partial_orders = res_partial["portfolio"].orders.records_readable
    assert len(partial_orders) == 1
    assert pd.Timestamp(partial_orders["Timestamp"].iloc[0]).tz_convert("UTC") == t2
    assert float(partial_orders["Price"].iloc[0]) == pytest.approx(110.0)


def test_overlay_liquidity_cap_reallocation_caps_total_gross_including_blocked_holdings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    symbols = ("A", "C", "D")
    slot, close_df, open_df = _make_24x7_hourly_slot(
        tmp_path,
        start="2026-01-05",
        end="2026-01-05",
        allow_short=False,
        symbols=symbols,
        open_price=100.0,
        close_price=100.0,
    )
    sub_close = close_df.iloc[:4]
    sub_open = open_df.iloc[:4]
    t1 = sub_close.index[1]
    t2 = sub_close.index[2]
    scores = pd.DataFrame({"A": 2.0, "C": 2.0, "D": 1.0}, index=sub_close.index)

    def _make_runner() -> VectorBTBacktestRunner:
        runner = VectorBTBacktestRunner(
            {
                "top_k_strategy": {
                    "top_k": 2,
                    "holding_period": 1,
                    "score_source": "input_factor",
                    "cost_rate": 0.0,
                    "init_cash": 100_000.0,
                    "enable_tday_filter": False,
                    "banding": {"enabled": True},
                    "liquidity_cap": {
                        "enabled": True,
                        "max_participation": 0.30,
                        "adv_lookback_days": 5,
                    },
                }
            },
            slot=slot,
            frequency="1h",
        )
        # Round 1 (t1=01:00Z, signal bar t0=00:00Z available_at=t1): D cap=20k -> holds A=30k, D=20k
        # Round 2 (t2=02:00Z, signal bar t1=01:00Z available_at=t2): A cap=30k, C cap=30k -> initial_gross=60k
        def _adv(stocks, as_of, lookback):
            ts = pd.Timestamp(as_of).tz_convert("UTC") if pd.Timestamp(as_of).tzinfo else pd.Timestamp(as_of, tz="UTC")
            if ts <= t1:
                return {"A": 2_400_000.0, "C": 2_400_000.0, "D": 24.0 * 20_000.0 / 0.30}
            return {"A": 2_400_000.0, "C": 2_400_000.0, "D": 2_400_000.0}

        monkeypatch.setattr(runner, "_average_daily_value", _adv)
        return runner

    # 1. D sell blocked at t2: flexible budget = min(100k, 60k) - 20k = 40k -> A=20k, C=20k, D=20k (total 60k)
    runner_1 = _make_runner()

    def _mask_d_sell(date_str: str, stocks: list[str], side: str = "both", require_non_st: bool = True) -> list[str]:
        ts = pd.Timestamp(date_str).tz_convert("UTC") if pd.Timestamp(date_str).tzinfo else pd.Timestamp(date_str, tz="UTC")
        if ts == t2 and side == "sell":
            return [s for s in stocks if s != "D"]
        return list(stocks)

    monkeypatch.setattr(runner_1, "_filter_tradeable_stocks", _mask_d_sell)
    res_1 = runner_1.run_backtest(
        scores,
        sub_close,
        open_df=sub_open,
        dynamic_pools={t1.isoformat(): ["A", "D"], t2.isoformat(): ["A", "C"]},
        rebalance_dates=[t1.to_pydatetime(), t2.to_pydatetime()],
    )
    runner_1.close()
    assert "error" not in res_1, res_1
    tw_1 = runner_1._last_target_weights
    assert tw_1.loc[t1, "A"] == pytest.approx(30_000.0)
    assert tw_1.loc[t1, "D"] == pytest.approx(20_000.0)
    assert tw_1.loc[t2, "A"] == pytest.approx(20_000.0)
    assert tw_1.loc[t2, "C"] == pytest.approx(20_000.0)
    assert pd.isna(tw_1.loc[t2, "D"])
    av_1 = res_1["portfolio"].asset_value(group_by=False)
    assert np.asarray(av_1.loc[t2, "A"]).item() == pytest.approx(20_000.0)
    assert np.asarray(av_1.loc[t2, "C"]).item() == pytest.approx(20_000.0)
    assert np.asarray(av_1.loc[t2, "D"]).item() == pytest.approx(20_000.0)
    assert float(av_1.loc[t2].abs().sum()) == pytest.approx(60_000.0)

    # 2. If A's scale-down sell (30k -> 20k) is also sell-blocked at t2, iterative re-check locks A=30k too,
    #    leaving 60k - 20k - 30k = 10k for C (total 60k, respecting ADV caps & directional masks).
    runner_2 = _make_runner()

    def _mask_ad_sell(date_str: str, stocks: list[str], side: str = "both", require_non_st: bool = True) -> list[str]:
        ts = pd.Timestamp(date_str).tz_convert("UTC") if pd.Timestamp(date_str).tzinfo else pd.Timestamp(date_str, tz="UTC")
        if ts == t2 and side == "sell":
            return [s for s in stocks if s not in {"A", "D"}]
        return list(stocks)

    monkeypatch.setattr(runner_2, "_filter_tradeable_stocks", _mask_ad_sell)
    res_2 = runner_2.run_backtest(
        scores,
        sub_close,
        open_df=sub_open,
        dynamic_pools={t1.isoformat(): ["A", "D"], t2.isoformat(): ["A", "C"]},
        rebalance_dates=[t1.to_pydatetime(), t2.to_pydatetime()],
    )
    runner_2.close()
    assert "error" not in res_2, res_2
    tw_2 = runner_2._last_target_weights
    assert pd.isna(tw_2.loc[t2, "A"])
    assert pd.isna(tw_2.loc[t2, "D"])
    assert tw_2.loc[t2, "C"] == pytest.approx(10_000.0)
    av_2 = res_2["portfolio"].asset_value(group_by=False)
    assert np.asarray(av_2.loc[t2, "A"]).item() == pytest.approx(30_000.0)
    assert np.asarray(av_2.loc[t2, "C"]).item() == pytest.approx(10_000.0)
    assert np.asarray(av_2.loc[t2, "D"]).item() == pytest.approx(20_000.0)
    assert float(av_2.loc[t2].abs().sum()) == pytest.approx(60_000.0)


@pytest.mark.slow
def test_default_ashare_all_nan_open_df_preserves_panel_and_skips_orders(_ashare_parity_bundle) -> None:
    db_path, _, _, close_df, _, dynamic_pools, bundle_path = _ashare_parity_bundle
    close_df = close_df.copy()
    dummy_factor = pd.DataFrame(1.0, index=close_df.index, columns=close_df.columns)
    cfg = {
        "top_k_strategy": {"top_k": 2, "holding_period": 1, "enable_tday_filter": True},
        "calendar_filters": {"skip_months": []},
    }
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        slot = build_jq_ashare_local(conn, start="2023-01-03", end="2023-03-31")
        assert slot.microstructure.execution_profile.entry_price_field == "close"
        for bad_val in (np.nan, np.inf, 0.0):
            bad_open = pd.DataFrame(bad_val, index=close_df.index, columns=close_df.columns)
            runner = VectorBTBacktestRunner(
                cfg, slot=slot, bundle_path=bundle_path, factor_db_path=str(db_path)
            )
            res = runner.run_backtest(
                dummy_factor, close_df, open_df=bad_open, dynamic_pools=dynamic_pools
            )
            runner.close()
            assert res == {"error": "All weights NaN"}
    finally:
        conn.close()


def test_partial_valid_open_df_treats_non_finite_and_non_positive_as_missing(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    slot, close_df, open_df = _make_24x7_hourly_slot(
        tmp_path,
        start="2026-01-05",
        end="2026-01-05",
        entry_price_field="open",
        allow_short=False,
        open_price=110.0,
        close_price=100.0,
    )
    sub_close = close_df.iloc[:4]
    sub_open = open_df.iloc[:4]
    t1 = sub_close.index[1]
    t2 = sub_close.index[2]
    scores = pd.DataFrame(
        {"A": [2.0, 1.0, 1.0, 1.0], "B": [1.0, 2.0, 2.0, 2.0]},
        index=sub_close.index,
    )
    cfg = {"top_k_strategy": {"top_k": 1, "holding_period": 1, "score_source": "input_factor", "cost_rate": 0.0}}

    for bad_val in (np.inf, -np.inf, 0.0, -5.0):
        bad_open = sub_open.copy()
        bad_open.loc[t1, "A"] = bad_val
        runner = VectorBTBacktestRunner(cfg, slot=slot, frequency="1h")
        res = runner.run_backtest(
            scores,
            sub_close,
            open_df=bad_open,
            rebalance_dates=[t1.to_pydatetime(), t2.to_pydatetime()],
        )
        runner.close()
        assert "error" not in res, res
        orders = res["portfolio"].orders.records_readable
        assert len(orders) == 1
        col = orders["Column"].iloc[0]
        assert (col[-1] if isinstance(col, tuple) else col) == "B"
        assert pd.Timestamp(orders["Timestamp"].iloc[0]).tz_convert("UTC") == t2
        assert float(orders["Price"].iloc[0]) == pytest.approx(110.0)

    # BarFeed itself returning +inf on (t1, "A") must also skip (t1, "A") and buy B at t2 at 110.0.
    orig_feed = slot.bar_feed

    def _inf_t1_a_open(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        mask = out["instrument_id"].eq("A") & (pd.to_datetime(out["timestamp_utc"], utc=True) == t1)
        out.loc[mask, "open"] = np.inf
        return out

    inf_feed_slot = replace(
        slot,
        bar_feed=type(
            "_InfOpenFeed",
            (),
            {
                "read_signal_bars": lambda _s, instruments, frequency, *, start_utc, end_utc, as_of_utc: orig_feed.read_signal_bars(
                    instruments, frequency, start_utc=start_utc, end_utc=end_utc, as_of_utc=as_of_utc
                ),
                "read_execution_bars": lambda _s, instruments, frequency, *, start_utc, end_utc: _inf_t1_a_open(
                    orig_feed.read_execution_bars(instruments, frequency, start_utc=start_utc, end_utc=end_utc)
                ),
            },
        )(),
    )
    runner_feed = VectorBTBacktestRunner(cfg, slot=inf_feed_slot, frequency="1h")
    res_feed = runner_feed.run_backtest(
        scores,
        sub_close,
        rebalance_dates=[t1.to_pydatetime(), t2.to_pydatetime()],
    )
    runner_feed.close()
    assert "error" not in res_feed, res_feed
    feed_orders = res_feed["portfolio"].orders.records_readable
    assert len(feed_orders) == 1
    feed_col = feed_orders["Column"].iloc[0]
    assert (feed_col[-1] if isinstance(feed_col, tuple) else feed_col) == "B"
    assert pd.Timestamp(feed_orders["Timestamp"].iloc[0]).tz_convert("UTC") == t2
    assert float(feed_orders["Price"].iloc[0]) == pytest.approx(110.0)

    # All-+inf open_df on an explicit entry_price_field='open' slot has no usable open prices -> re-resolves from BarFeed (110.0).
    all_inf_open = pd.DataFrame(np.inf, index=sub_close.index, columns=sub_close.columns)
    runner_fallback = VectorBTBacktestRunner(cfg, slot=slot, frequency="1h")
    res_fallback = runner_fallback.run_backtest(
        scores,
        sub_close,
        open_df=all_inf_open,
        rebalance_dates=[t1.to_pydatetime(), t2.to_pydatetime()],
    )
    runner_fallback.close()
    assert "error" not in res_fallback, res_fallback
    fb_orders = res_fallback["portfolio"].orders.records_readable
    assert len(fb_orders) == 3
    assert all(float(p) == pytest.approx(110.0) for p in fb_orders["Price"])


@pytest.mark.parametrize("factor", [0.1, 0.5, 2.0, 10.0])
def test_ashare_fallback_exec_price_df_preserves_raw_limit_scale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, factor: float,
) -> None:
    """Spec-First I7 (C2/B1): SharedPortfolioPolicy SSOT field & fail-closed PIT fallback."""
    from factor_synthesis.vectorbt_adapter.portfolio_policy import SharedPortfolioPolicy
    from factor_synthesis.vectorbt_adapter.slot_provider import (
        SlotDataProvider,
        sanitize_execution_prices,
    )
    from utils.pit import PRICE_ADJUSTED_ATTR

    db_path = tmp_path / f"ashare_fallback_{factor}.duckdb"
    dates = pd.DatetimeIndex(["2023-01-04", "2023-01-05"])
    stocks = [
        "000001.XSHE", "000002.XSHE", "000003.XSHE",
        "000004.XSHE", "000005.XSHE", "000006.XSHE", "000007.XSHE",
    ]
    conn = duckdb.connect(str(db_path))
    declare_market_db(conn, "cn_equity")
    try:
        conn.execute(
            "CREATE TABLE price_data_daily ("
            "stock_code VARCHAR, date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, "
            "volume DOUBLE, money DOUBLE, factor DOUBLE, high_limit DOUBLE, low_limit DOUBLE, paused INTEGER)"
        )
        conn.executemany(
            "INSERT INTO price_data_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                # 000001-000003: open=NULL (C2 close fallback; open mode must fail-closed)
                ("000001.XSHE", dates[0].date(), None, 10.5, 9.5, 10.0, 1000.0, 10000.0, factor, 11.0, 9.0, 0),
                ("000002.XSHE", dates[0].date(), None, 9.5, 9.0, 9.0, 1000.0, 9000.0, factor, 11.0, 9.0, 0),
                ("000003.XSHE", dates[0].date(), None, 11.0, 10.5, 11.0, 1000.0, 11000.0, factor, 11.0, 9.0, 0),
                # 000004-000007: open != close directional boundaries
                ("000004.XSHE", dates[0].date(), 9.0, 10.5, 9.0, 10.0, 1000.0, 10000.0, factor, 11.0, 9.0, 0),
                ("000005.XSHE", dates[0].date(), 10.0, 10.5, 9.0, 9.0, 1000.0, 9000.0, factor, 11.0, 9.0, 0),
                ("000006.XSHE", dates[0].date(), 11.0, 11.0, 9.5, 10.0, 1000.0, 10000.0, factor, 11.0, 9.0, 0),
                ("000007.XSHE", dates[0].date(), 10.0, 11.0, 9.5, 11.0, 1000.0, 11000.0, factor, 11.0, 9.0, 0),
                ("000001.XSHE", dates[1].date(), 10.0, 10.5, 9.5, 10.0, 1000.0, 10000.0, factor, 11.0, 9.0, 0),
            ],
        )
        conn.execute("CREATE TABLE historical_st_daily (stock_code VARCHAR, date DATE, is_st BOOLEAN)")
    finally:
        conn.close()

    close_df = pd.DataFrame(
        [
            [10.0 * factor, 9.0 * factor, 11.0 * factor, 10.0 * factor, 9.0 * factor, 10.0 * factor, 11.0 * factor],
            [10.0 * factor] + [np.nan] * (len(stocks) - 1),
        ],
        index=dates,
        columns=stocks,
    )
    open_df = pd.DataFrame(
        [
            [10.0 * factor, 9.0 * factor, 11.0 * factor, 9.0 * factor, 10.0 * factor, 11.0 * factor, 10.0 * factor],
            [10.0 * factor] + [np.nan] * (len(stocks) - 1),
        ],
        index=dates,
        columns=stocks,
    )
    open_df.attrs[PRICE_ADJUSTED_ATTR] = True
    sanitized_open = sanitize_execution_prices(open_df)
    assert sanitized_open is not None and sanitized_open.attrs.get(PRICE_ADJUSTED_ATTR) is True

    factor_df = pd.DataFrame(1.0, index=dates, columns=stocks)
    cfg = {"top_k_strategy": {"top_k": 2, "score_source": "input_factor", "cost_rate": 0.0}}
    expected_close_sell = ["000001.XSHE", "000003.XSHE", "000004.XSHE", "000006.XSHE", "000007.XSHE"]
    expected_close_buy = ["000001.XSHE", "000002.XSHE", "000004.XSHE", "000005.XSHE", "000006.XSHE"]
    expected_open_sell = ["000005.XSHE", "000006.XSHE", "000007.XSHE"]
    expected_open_buy = ["000004.XSHE", "000005.XSHE", "000007.XSHE"]

    conn_ro = duckdb.connect(str(db_path), read_only=True)
    try:
        slot = build_jq_ashare_local(conn_ro, start="2023-01-04", end="2023-01-05")
        orig_read = slot.bar_feed.read_execution_bars

        # 1) Real SharedPortfolioPolicy close path (open_df=None): bar path & missing-bar fallback match.
        runner_close = VectorBTBacktestRunner(cfg, slot=slot)
        ctx_close = SharedPortfolioPolicy(runner_close).prepare(
            factor_df=factor_df, price_df=close_df, dynamic_pools={"2023-01-04": stocks},
            rebalance_dates=[], open_df=None,
        )
        assert ctx_close.open_df is None
        assert close_df.attrs == {}
        assert runner_close._filter_tradeable_stocks("2023-01-04", stocks, side="sell", require_non_st=False) == expected_close_sell
        assert runner_close._filter_tradeable_stocks("2023-01-04", stocks, side="buy", require_non_st=False) == expected_close_buy
        runner_close.close()

        # 2) Real SharedPortfolioPolicy open path (open_df provided): preserves attrs, enforces open & fail-closes NULL open.
        runner_open = VectorBTBacktestRunner(cfg, slot=slot)
        ctx_open = SharedPortfolioPolicy(runner_open).prepare(
            factor_df=factor_df, price_df=close_df, dynamic_pools={"2023-01-04": stocks},
            rebalance_dates=[], open_df=open_df,
        )
        assert ctx_open.exec_price_df is not ctx_open.price_df
        assert runner_open._active_exec_price_df.attrs.get(PRICE_ADJUSTED_ATTR) is True
        assert runner_open._active_exec_price_df.attrs.get("execution_price_field") == "open"
        assert "execution_price_field" not in open_df.attrs
        assert runner_open._filter_tradeable_stocks("2023-01-04", stocks, side="sell", require_non_st=False) == expected_open_sell
        assert runner_open._filter_tradeable_stocks("2023-01-04", stocks, side="buy", require_non_st=False) == expected_open_buy
        assert runner_open._filter_tradeable_stocks("2023-01-05", ["000001.XSHE"], side="both", require_non_st=False) == ["000001.XSHE"]
        runner_open.close()

        # 3) Missing bars_by_id fallback on both close and open paths + fail-closed unlabeled PIT fallback.
        monkeypatch.setattr(
            slot.bar_feed,
            "read_execution_bars",
            lambda *_a, **_kw: pd.DataFrame(columns=["instrument_id", "timestamp_utc", "session_id"]),
        )
        runner_close_fb = VectorBTBacktestRunner(cfg, slot=slot)
        SharedPortfolioPolicy(runner_close_fb).prepare(
            factor_df=factor_df, price_df=close_df, dynamic_pools={"2023-01-04": stocks},
            rebalance_dates=[], open_df=None,
        )
        assert runner_close_fb._filter_tradeable_stocks("2023-01-04", stocks, side="sell", require_non_st=False) == expected_close_sell
        assert runner_close_fb._filter_tradeable_stocks("2023-01-04", stocks, side="buy", require_non_st=False) == expected_close_buy
        runner_close_fb.close()

        runner_open_fb = VectorBTBacktestRunner(cfg, slot=slot)
        SharedPortfolioPolicy(runner_open_fb).prepare(
            factor_df=factor_df, price_df=close_df, dynamic_pools={"2023-01-04": stocks},
            rebalance_dates=[], open_df=open_df,
        )
        assert runner_open_fb._filter_tradeable_stocks("2023-01-04", stocks, side="sell", require_non_st=False) == expected_open_sell
        assert runner_open_fb._filter_tradeable_stocks("2023-01-04", stocks, side="buy", require_non_st=False) == expected_open_buy
        runner_open_fb.close()

        unlabeled_provider = SlotDataProvider(slot=slot)
        assert unlabeled_provider.filter_tradeable_stocks(
            "2023-01-04", stocks, side="sell", require_non_st=False, exec_price_df=close_df,
        ) == []
        with pytest.raises(ValueError, match="unsupported execution_price_field"):
            unlabeled_provider.filter_tradeable_stocks(
                "2023-01-04", stocks, side="sell", require_non_st=False,
                exec_price_df=close_df, execution_price_field="high",
            )
        monkeypatch.setattr(slot.bar_feed, "read_execution_bars", orig_read)

        # 4) read_execution_price_frame attaches PRICE_ADJUSTED_ATTR=False & execution_price_field='open'.
        from dataclasses import replace as _dc_replace

        monkeypatch.setattr(
            slot.microstructure,
            "execution_profile",
            _dc_replace(slot.microstructure.execution_profile, entry_price_field="open"),
        )
        aligned_open = unlabeled_provider.read_execution_price_frame(dates, ["000004.XSHE"])
        assert aligned_open is not None
        assert aligned_open.attrs.get(PRICE_ADJUSTED_ATTR) is False
        assert aligned_open.attrs.get("execution_price_field") == "open"

        # 5) Gate 1 B1: scale-only FORWARD_FACTOR or untagged bars never get certified as RAW.
        from utils.price_adjustment import PRICE_SCALE_ATTR, PriceScale, adjust_prices_by_factor

        for custom_attrs in ({PRICE_SCALE_ATTR: PriceScale.FORWARD_FACTOR}, {}):
            def _scaled_or_untagged_read(*args, _attrs=custom_attrs, **kwargs):
                bars = adjust_prices_by_factor(orig_read(*args, **kwargs))
                bars.attrs = dict(_attrs)
                return bars

            monkeypatch.setattr(slot.bar_feed, "read_execution_bars", _scaled_or_untagged_read)
            scale_provider = SlotDataProvider(slot=slot)
            assert scale_provider.filter_tradeable_stocks(
                "2023-01-04", stocks, side="buy", require_non_st=False, execution_price_field="close",
            ) == expected_close_buy
        monkeypatch.setattr(slot.bar_feed, "read_execution_bars", orig_read)
    finally:
        conn_ro.close()


@pytest.mark.parametrize(
    "frame_builder",
    [
        lambda idx: pd.DataFrame({"A": [10.0, 0.0, -1.0, np.nan, np.inf], "B": [np.nan, -np.inf, 5.5, 0.0, 2.0]}, index=idx),
        lambda idx: pd.DataFrame({"A": [10, 0, -2, 3, 1], "B": [0, 0, 0, 0, 0]}, index=idx, dtype="int64"),
        lambda idx: pd.DataFrame({"A": pd.Series([10, 0, pd.NA, 3, -1], index=idx, dtype="Int64")}),
        lambda idx: pd.DataFrame({"A": pd.Series([True, False, True, False, False], index=idx, dtype="bool")}),
        lambda idx: pd.DataFrame({"A": pd.Series(["10.0", "bad", None, "0", "-5"], index=idx, dtype=object)}),
        lambda idx: pd.DataFrame({"A": [np.nan, 0.0, -1.0, np.inf, -np.inf]}, index=idx),
    ],
    ids=["float64", "int64", "Int64", "bool", "object", "no_valid"],
)
def test_sanitize_and_has_finite_positive_prices_numpy_fast_path(frame_builder) -> None:
    """CE-5 (A4): NumPy fast path matches pd.to_numeric coercion bit-for-bit and preserves attrs."""
    from factor_synthesis.vectorbt_adapter.slot_provider import (
        has_finite_positive_prices,
        sanitize_execution_prices,
    )

    idx = pd.date_range("2023-01-04", periods=5, freq="B")
    df = frame_builder(idx)
    df.attrs = {"execution_price_field": "open", "custom": 42}
    expected_vals = df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float, copy=True)
    expected_pos = bool(np.any(np.isfinite(expected_vals) & (expected_vals > 0)))
    expected_vals[~(np.isfinite(expected_vals) & (expected_vals > 0))] = np.nan
    expected_df = pd.DataFrame(expected_vals, index=df.index, columns=df.columns, dtype=float)

    got = sanitize_execution_prices(df)
    assert got is not None and got is not df
    assert got.attrs == df.attrs
    pd.testing.assert_frame_equal(got, expected_df, check_exact=True)
    assert has_finite_positive_prices(df) is expected_pos
    assert sanitize_execution_prices(None) is None
    assert has_finite_positive_prices(None) is False


def test_slot_provider_batch_fallback_isolation_and_shared_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CE-6: 1d A-share uses batch table & deepcopyable shared cache; 5min and non-A-share stay on fallback."""
    import copy
    from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider
    from slots import build_slot_from_config

    db_path, days = tmp_path / "ce6_iso.duckdb", ["2026-01-06", "2026-01-07"]
    cols = "stock_code VARCHAR, date {t}, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, money DOUBLE, factor DOUBLE, high_limit DOUBLE, low_limit DOUBLE, paused INTEGER"
    with duckdb.connect(str(db_path)) as conn:
        declare_market_db(conn, "cn_equity")
        conn.execute(f"CREATE TABLE price_data_daily ({cols.format(t='DATE')}); CREATE TABLE price_data_5m ({cols.format(t='TIMESTAMP')})")
        for d in days:
            conn.executemany("INSERT INTO price_data_daily VALUES (?, CAST(? AS DATE), ?, ?, ?, ?, 100, 1000, 1.0, 11.0, 9.0, 0)", [("A", d, 10.0, 10.5, 9.5, 11.0), ("B", d, 11.0, 11.0, 9.5, 10.0)])
            conn.execute("INSERT INTO price_data_5m VALUES ('A', CAST(? AS TIMESTAMP), 10.0, 10.5, 9.5, 10.0, 100, 1000, 1.0, 11.0, 9.0, 0)", [f"{d} 09:35:00"])

    assert SlotDataProvider(frequency="1d").tradeability_cache == {}
    shared_cache, counts = {}, {"mask": 0, "batch": 0}
    from utils.jq_ashare_local.microstructure import AShareMicrostructure

    for kind, attr in (("mask", "tradability_mask"), ("batch", "daily_tradability_table")):
        orig = getattr(AShareMicrostructure, attr)
        monkeypatch.setattr(AShareMicrostructure, attr, lambda self, *a, _k=kind, _fn=orig, **kw: (counts.__setitem__(_k, counts[_k] + 1), _fn(self, *a, **kw))[1])

    with duckdb.connect(str(db_path), read_only=True) as ro:
        slot_1d = build_jq_ashare_local(ro, start=days[0], end=days[-1])
        p_1d = SlotDataProvider(slot=slot_1d, frequency="1d", tradeability_cache=shared_cache)
        assert p_1d.filter_tradeable_stocks(days[0], ["A", "B"], side="buy", execution_price_field="open") == ["A"] and (counts["batch"], counts["mask"]) == (1, 0)
        assert p_1d.filter_tradeable_stocks(days[0], ["A", "B"], side="sell", execution_price_field="open") == ["A", "B"] and (counts["batch"], counts["mask"]) == (1, 0)
        p_1d_reuse = SlotDataProvider(slot=slot_1d, frequency="1d", tradeability_cache=copy.deepcopy(dict(shared_cache)))
        assert p_1d_reuse.filter_tradeable_stocks(days[0], ["A", "B"], side="buy", execution_price_field="open") == ["A"] and (counts["batch"], counts["mask"]) == (1, 0)
        assert p_1d.filter_tradeable_stocks(days[0], ["A", "B"], side="buy", execution_price_field="close") == ["B"] and (counts["batch"], counts["mask"]) == (2, 0)

        p_5m = SlotDataProvider(slot=slot_1d, frequency="5min", tradeability_cache=shared_cache)
        assert p_5m.filter_tradeable_stocks(f"{days[0]}T01:30:00Z", ["A"], side="buy") == ["A"] and (counts["batch"], counts["mask"]) == (2, 2)

    crypto_slot = build_slot_from_config(ROOT / "examples/declarative_crypto/slot.yaml")
    p_crypto = SlotDataProvider(slot=crypto_slot, frequency="1h", tradeability_cache=shared_cache)
    assert not p_crypto._is_ashare_daily_batch_eligible(crypto_slot)
    assert p_crypto.filter_tradeable_stocks("2026-01-03T01:00:00Z", ["BTC-USD"], side="buy") == ["BTC-USD"]
    assert counts["batch"] == 2


def test_non_duckdb_mutable_microstructure_and_slot_config_hash_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CB-3 (I4/I6): Non-DuckDB mutable MarketSlot skips persistent cache; distinct slot_config_hash never collide in shared cache."""
    from dataclasses import replace
    from types import SimpleNamespace
    from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider
    from utils.jq_ashare_local.microstructure import AShareMicrostructure
    from utils.slots.contracts import ExecutionProfile, MarketSlot

    d = "2026-01-06"
    cal_dates = pd.DatetimeIndex([d])

    class _Cal:
        calendar_id, calendar_hash, start, end = "test_cal", "ch_cb3", cal_dates[0], cal_dates[0]
        def sessions(self, start=None, end=None): return cal_dates
        def bar_grid(self, freq, s, e):
            return pd.DataFrame({"timestamp_utc": pd.DatetimeIndex([f"{d}T01:30:00Z"]), "session_id": [d]})
        def session_at(self, ts, frequency=None): return SimpleNamespace(session_date=d)

    class _Feed:
        def read_signal_bars(self, *a, **k): return pd.DataFrame()
        def read_execution_bars(self, instruments, freq, *, start_utc, end_utc):
            return pd.DataFrame({"instrument_id": list(instruments), "timestamp_utc": [start_utc] * len(instruments), "session_id": [d] * len(instruments), "open": [10.0] * len(instruments), "close": [10.0] * len(instruments)})

    class _Uni:
        def instrument_spec(self, i): return None
        def resolve_universe(self, u, *, as_of_utc): return ["A"]
        def resolve_active_contract(self, i, *, as_of_utc): return i

    class _Aux:
        def read_aux_features(self, grid, *, features):
            return pd.DataFrame({"instrument_id": pd.Series([], dtype=str), "timestamp_utc": pd.DatetimeIndex([], tz="UTC"), "session_id": pd.Series([], dtype=str), "available_at_utc": pd.DatetimeIndex([], tz="UTC"), **{f: pd.Series([], dtype=float) for f in features}})

    class _MutableMicro:
        execution_profile = ExecutionProfile("open", "open", 1, 0, "decimal", "endpoints_only", "cross_session")
        def __init__(self): self.allow = True
        def tradability_mask(self, grid, *, instrument_id):
            return pd.Series([self.allow] * len(grid), index=grid.index, dtype=bool)

    micro = _MutableMicro()
    non_db_slot = MarketSlot("custom_non_db", _Cal(), _Feed(), _Uni(), _Aux(), micro, slot_config_hash="cfg_non_db")
    prov = SlotDataProvider(slot=non_db_slot, frequency="1d")
    assert prov.filter_tradeable_stocks(d, ["A"], side="buy") == ["A"]
    micro.allow = False
    assert prov.filter_tradeable_stocks(d, ["A"], side="buy") == []
    assert prov.tradeability_cache == {}

    db_path = tmp_path / "cb3_hash.duckdb"
    with duckdb.connect(str(db_path)) as conn:
        declare_market_db(conn, "cn_equity")
        conn.execute("CREATE TABLE price_data_daily (stock_code VARCHAR, date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, money DOUBLE, factor DOUBLE, high_limit DOUBLE, low_limit DOUBLE, paused INTEGER)")
        conn.execute("INSERT INTO price_data_daily VALUES ('A', DATE '2026-01-06', 10.0, 10.5, 9.5, 10.0, 100.0, 1000.0, 1.0, 11.0, 9.0, 0)")

    batch_calls = {"n": 0}
    orig_batch = AShareMicrostructure.daily_tradability_table
    monkeypatch.setattr(AShareMicrostructure, "daily_tradability_table", lambda self, *a, **kw: (batch_calls.__setitem__("n", batch_calls["n"] + 1), orig_batch(self, *a, **kw))[1])
    with duckdb.connect(str(db_path), read_only=True) as ro:
        base_slot = build_jq_ashare_local(ro, start=d, end=d)
        shared_cache: dict[tuple, Any] = {}
        p_a = SlotDataProvider(slot=replace(base_slot, slot_config_hash="cfg_a"), frequency="1d", tradeability_cache=shared_cache)
        p_b = SlotDataProvider(slot=replace(base_slot, slot_config_hash="cfg_b"), frequency="1d", tradeability_cache=shared_cache)
        assert p_a.filter_tradeable_stocks(d, ["A"], side="buy") == ["A"] and batch_calls["n"] == 1
        assert p_b.filter_tradeable_stocks(d, ["A"], side="buy") == ["A"] and batch_calls["n"] == 2


def test_non_cache_conn_daily_batch_queries_only_session_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CB-3 perf: When use_cache=False (writable/:memory:), daily_tradability_table scans only [session_id] x stock_list, not full exec_price_df."""
    from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider
    from utils.jq_ashare_local.microstructure import AShareMicrostructure
    from utils.price_adjustment import PriceScale, tag_price_scale

    days = [f"2026-01-{6 + i:02d}" for i in range(5)]
    stocks = ["A", "B", "C", "D"]
    db_path = tmp_path / "cb3_noncache.duckdb"
    recorded: list[tuple[list[str], list[str]]] = []
    orig_batch = AShareMicrostructure.daily_tradability_table

    def _spy(self, dates, stock_ids, **kw):
        recorded.append((list(dates), list(stock_ids)))
        return orig_batch(self, dates, stock_ids, **kw)

    monkeypatch.setattr(AShareMicrostructure, "daily_tradability_table", _spy)
    with duckdb.connect(str(db_path)) as rw:
        declare_market_db(rw, "cn_equity")
        rw.execute("CREATE TABLE price_data_daily (stock_code VARCHAR, date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, money DOUBLE, factor DOUBLE, high_limit DOUBLE, low_limit DOUBLE, paused INTEGER)")
        rw.executemany(
            "INSERT INTO price_data_daily VALUES (?, CAST(? AS DATE), 10.0, 10.5, 9.5, 10.0, 100.0, 1000.0, 1.0, 11.0, 9.0, 0)",
            [(s, d) for d in days for s in stocks],
        )
        slot_rw = build_jq_ashare_local(rw, start=days[0], end=days[-1])
        exec_df = tag_price_scale(pd.DataFrame(10.0, index=pd.DatetimeIndex(days), columns=stocks), PriceScale.RAW)
        p_rw = SlotDataProvider(slot=slot_rw, frequency="1d", tradeability_cache={})
        assert p_rw.filter_tradeable_stocks(days[0], ["A", "B"], side="buy", exec_price_df=exec_df) == ["A", "B"]
        assert recorded == [([days[0]], ["A", "B"])]

    with duckdb.connect(str(db_path), read_only=True) as ro:
        slot_ro = build_jq_ashare_local(ro, start=days[0], end=days[-1])
        p_ro = SlotDataProvider(slot=slot_ro, frequency="1d", tradeability_cache={})
        assert p_ro.filter_tradeable_stocks(days[0], ["A", "B"], side="buy", exec_price_df=exec_df) == ["A", "B"]
        assert recorded[-1] == (days, stocks)


def test_nere3265_resolve_pool_rebalance_dates_propagates_market_db_profile_error_and_reentry(
    tmp_path: Path,
) -> None:
    """NERE-3265 TD-P0-4 (I2/I4): MarketDbProfileError propagates without cal=None fallback; pool exit/re-entry stays continuous."""
    from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider
    from utils.market_db import MarketDbProfileError

    bar_dates = pd.date_range("2026-01-05 00:00:00Z", periods=6, freq="1h")
    provider = SlotDataProvider(slot=None, frequency="1h")
    with duckdb.connect(":memory:", config={"threads": 1}) as unprofiled_conn:
        with pytest.raises(MarketDbProfileError):
            provider.resolve_pool_rebalance_dates(bar_dates, ["2026-01-05"], price_db_conn=unprofiled_conn)

    slot, close_df, open_df = _make_24x7_hourly_slot(
        tmp_path, start="2026-01-05", end="2026-01-07", allow_short=False, symbols=("A", "B")
    )
    scores = pd.DataFrame({"A": 5.0, "B": 1.0}, index=close_df.index)
    dynamic_pools = {
        "2026-01-05": ["A", "B"],
        "2026-01-06": ["B"],
        "2026-01-07": ["A", "B"],
    }
    runner = VectorBTBacktestRunner(
        {"top_k_strategy": {"top_k": 1, "holding_period": 1, "score_source": "input_factor", "cost_rate": 0.0}},
        slot=slot,
        frequency="1h",
    )
    reb_dates = runner._slot_provider.resolve_pool_rebalance_dates(close_df.index, dynamic_pools.keys())
    assert [pd.Timestamp(d).strftime("%Y-%m-%d") for d in reb_dates] == ["2026-01-05", "2026-01-06", "2026-01-07"]
    # First executable bar after T-1 signal (index[1]), followed by out-of-pool day 2 and re-entry day 3.
    exec_rebs = [close_df.index[1].to_pydatetime(), reb_dates[1], reb_dates[2]]
    res = runner.run_backtest(scores, close_df, open_df=open_df, dynamic_pools=dynamic_pools, rebalance_dates=exec_rebs)
    assert "error" not in res, res
    tw = runner._last_target_weights
    assert tw.loc[pd.Timestamp(exec_rebs[0]), "A"] > 0
    assert (pd.isna(tw.loc[pd.Timestamp(exec_rebs[1]), "A"]) or tw.loc[pd.Timestamp(exec_rebs[1]), "A"] == 0.0)
    assert tw.loc[pd.Timestamp(exec_rebs[1]), "B"] > 0
    assert tw.loc[pd.Timestamp(exec_rebs[2]), "A"] > 0
    runner.close()


@pytest.fixture(scope="module")
def _cn_equity_bars_mini_db(tmp_path_factory: pytest.TempPathFactory, _warm_backtest_calendars) -> tuple[Path, SessionCalendar]:
    from fixtures.native_cn_equity_mini import build_native_cn_equity_mini_db
    from slots.cn_equity_bars import build_cn_equity_bars

    db_path = build_native_cn_equity_mini_db(
        tmp_path_factory.mktemp("cn_eq_vbt") / "mini.duckdb",
        include_5m=False,
    )
    with duckdb.connect(str(db_path), read_only=True) as ro:
        cal = build_cn_equity_bars(ro).calendar
    return db_path, cal


def test_cn_equity_bars_backtest_i6_limits_halt_t_plus_one_and_accounting(
    tmp_path: Path, _cn_equity_bars_mini_db: tuple[Path, SessionCalendar], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3303 (I6): 6-session cn_equity_bars backtest enforces limit-up/halt rejection, T+1, and accounting."""
    from datetime import date
    from fixtures.native_cn_equity_mini import OPEN_DAYS
    from slots.cn_equity_bars import CnEquityPanelReader, build_cn_equity_bars
    from utils.jq_ashare_local.microstructure import AShareMicrostructure
    from utils.price_adjustment import PriceScale, tag_price_scale

    base_db, base_cal = _cn_equity_bars_mini_db
    # 6 trading sessions: 2026-01-09, 12, 13, 14, 15, 16 (includes 01-12 split, 01-13 ST, 01-14..15 halt on 000002.XSHE).
    sessions_6 = OPEN_DAYS[3:9]
    day_strs = [d.isoformat() for d in sessions_6]
    db_path = tmp_path / "cn_eq_i6.duckdb"
    shutil.copy2(base_db, db_path)
    with duckdb.connect(str(db_path)) as rw:
        # Force 600000.XSHG limit-up on day 2 (2026-01-13): raw_close == high_limit so buy is rejected.
        raw_c = rw.execute(
            "SELECT CAST(close AS DOUBLE) FROM main.market_bars_1d "
            "WHERE instrument_id = '600000.XSHG' AND CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE) = ?",
            [date(2026, 1, 13)],
        ).fetchone()[0]
        rw.execute(
            "UPDATE main.equity_daily_limits_and_halt SET high_limit = ? "
            "WHERE instrument_id = '600000.XSHG' AND trade_date = ?",
            [float(raw_c), date(2026, 1, 13)],
        )
        # Halt 000001.XSHE on day 3 (2026-01-14) with missing bar so held position experiences blocked exit & day 4 resume.
        rw.execute(
            "UPDATE main.equity_daily_limits_and_halt SET paused = TRUE "
            "WHERE instrument_id = '000001.XSHE' AND trade_date = ?",
            [date(2026, 1, 14)],
        )
        rw.execute(
            "DELETE FROM main.market_bars_1d "
            "WHERE instrument_id = '000001.XSHE' AND CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE) = ?",
            [date(2026, 1, 14)],
        )

    legacy_batch_calls = {"n": 0}
    orig_legacy_batch = AShareMicrostructure.daily_tradability_table
    monkeypatch.setattr(
        AShareMicrostructure,
        "daily_tradability_table",
        lambda self, *a, **kw: (legacy_batch_calls.__setitem__("n", legacy_batch_calls["n"] + 1), orig_legacy_batch(self, *a, **kw))[1],
    )

    stocks = ["000001.XSHE", "000002.XSHE", "600000.XSHG", "600001.XSHG"]
    idx = pd.DatetimeIndex([pd.Timestamp(d) for d in day_strs])

    with duckdb.connect(str(db_path), read_only=True) as ro:
        slot = build_cn_equity_bars(
            ro,
            start=day_strs[0],
            end=day_strs[-1],
            commission_bps=2.5,
            sell_tax_bps=5.0,
            calendar=base_cal,
        )
        start_utc = pd.Timestamp(f"{day_strs[0]}T00:00:00Z")
        end_utc = pd.Timestamp(f"{day_strs[-1]}T07:00:00Z")
        adj_panel = CnEquityPanelReader(ro, slot.calendar).read_wide_panel(
            stocks, start_utc=start_utc, end_utc=end_utc, as_of_utc=end_utc, adjusted=True,
        )
        # Forward-fill adjusted prices across halted days (000002.XSHE on 01-14..15) so backtest carries mark-to-market NAV.
        price_df = adj_panel.set_axis(pd.DatetimeIndex(adj_panel.index.tz_convert("Asia/Shanghai").normalize().tz_localize(None)), axis=0)
        price_df = tag_price_scale(price_df.reindex(index=idx, columns=stocks).ffill(), PriceScale.BACKWARD_PIT)

        # Signal at day t executes at day t+1 close (entry_offset_bars=1):
        # d0->d1 (01-12): buy 000001.XSHE & 000002.XSHE (normal entry)
        # d1->d2 (01-13): 000002.XSHE becomes ST (exits cleanly); 600000.XSHG hits limit-up (buy rejected, no ghost fill);
        #                 000001.XSHE stays held and 600001.XSHG fills the open slot
        # d2->d3 (01-14): rotate away from 000001.XSHE (halted -> sell blocked, no ghost fill) & 000002.XSHE (halted -> buy blocked)
        # d3->d4 (01-15): 000001.XSHE resumes -> blocked exit completes cleanly
        # d4->d5 (01-16): 000002.XSHE resumes -> normal rebalance
        scores = pd.DataFrame(
            [
                [9.0, 10.0, 2.0, 0.5],   # d0 -> d1 (01-12): buy 000001 & 000002
                [9.0, 1.0, 10.0, 5.0],   # d1 -> d2 (01-13): 600000 limit-up blocked; 000002 ST exits; hold 000001, buy 600001
                [-5.0, 10.0, 8.0, 9.0],  # d2 -> d3 (01-14): try sell 000001 (halted -> blocked) & buy 000002 (halted -> blocked)
                [-5.0, 10.0, 8.0, 9.0],  # d3 -> d4 (01-15): 000001 resumes -> blocked sell completes; 000002 still halted
                [2.0, 10.0, 8.0, 9.0],   # d4 -> d5 (01-16): 000002 resumes -> normal buy
                [2.0, 10.0, 8.0, 9.0],
            ],
            index=idx,
            columns=stocks,
        )
        dynamic_pools = {d: list(stocks) for d in day_strs[1:]}
        runner = VectorBTBacktestRunner(
            {
                "top_k_strategy": {
                    "top_k": 2,
                    "holding_period": 1,
                    "score_source": "input_factor",
                    "enable_tday_filter": True,
                }
            },
            slot=slot,
            frequency="1d",
        )
        assert runner._slot_provider._uses_cn_equity_microstructure_contract(slot) is True
        assert runner._slot_provider._is_ashare_daily_batch_eligible(slot) is False
        assert runner.buy_cost_rate == pytest.approx(0.00025)
        assert runner.sell_cost_rate == pytest.approx(0.00075)

        res = runner.run_backtest(
            scores,
            price_df,
            dynamic_pools=dynamic_pools,
            rebalance_dates=[d.to_pydatetime() for d in (idx[1], idx[2], idx[3], idx[5])],
        )
        assert "error" not in res, res
        assert legacy_batch_calls["n"] == 0

        pf = res["portfolio"]
        orders = pf.orders.records_readable
        orders_by_day_sym = {
            (
                pd.Timestamp(row["Timestamp"]).strftime("%Y-%m-%d"),
                str(row["Column"][0] if isinstance(row["Column"], tuple) else row["Column"]),
                str(row["Side"]),
            )
            for _, row in orders.iterrows()
        }
        # Day 1 (01-12): normal entry of 000001.XSHE and 000002.XSHE.
        assert (day_strs[1], "000001.XSHE", "Buy") in orders_by_day_sym
        assert (day_strs[1], "000002.XSHE", "Buy") in orders_by_day_sym
        # Day 2 (01-13): 600000.XSHG limit-up buy MUST be rejected (zero ghost fill); 000002.XSHE ST exits cleanly.
        assert (day_strs[2], "600000.XSHG", "Buy") not in orders_by_day_sym
        assert (day_strs[2], "000002.XSHE", "Sell") in orders_by_day_sym
        assert (day_strs[2], "600001.XSHG", "Buy") in orders_by_day_sym
        # Day 3 (01-14): 000001.XSHE & 000002.XSHE are halted -> ZERO buy or sell fills on halted day.
        assert (day_strs[3], "000001.XSHE", "Sell") not in orders_by_day_sym
        assert (day_strs[3], "000001.XSHE", "Buy") not in orders_by_day_sym
        assert (day_strs[3], "000002.XSHE", "Buy") not in orders_by_day_sym
        # Day 4 (01-15): 000001.XSHE resumes -> blocked exit executes cleanly; 000002.XSHE still halted.
        assert (day_strs[4], "000001.XSHE", "Sell") in orders_by_day_sym
        assert (day_strs[4], "000002.XSHE", "Buy") not in orders_by_day_sym
        # Day 5 (01-16): 000002.XSHE resumes -> normal rebalance buy succeeds.
        assert (day_strs[5], "000002.XSHE", "Buy") in orders_by_day_sym
        assert runner._execution_diagnostics["blocked_exit_events"] >= 1
        assert runner._execution_diagnostics["completed_blocked_exits"] >= 1
        assert runner._execution_diagnostics["open_blocked_exits_at_end"] == 0

        # T+1 same-day sell block on cn_equity_bars microstructure (bought day 1 -> blocked day 1, allowed day 2).
        t1_grid = pd.DataFrame(
            {
                "instrument_id": ["000002.XSHE", "000002.XSHE"],
                "session_id": [day_strs[1], day_strs[2]],
                "side": ["sell", "sell"],
                "entry_session_id": [day_strs[1], day_strs[1]],
            }
        )
        t1_mask = slot.microstructure.tradability_mask(t1_grid, instrument_id="000002.XSHE", exclude_st=False)
        assert t1_mask.tolist() == [False, True]

        # Daily cash + asset value == total portfolio value, halted share continuity, and exact cash-flow ledger (P1-1).
        total_val = pf.value().to_numpy(dtype=float)
        asset_val = pf.asset_value().to_numpy(dtype=float)
        cash_val = pf.cash().to_numpy(dtype=float)
        assert len(total_val) == 6 and np.all(np.isfinite(total_val)) and np.all(total_val > 0)
        np.testing.assert_allclose(asset_val + cash_val, total_val, rtol=1e-9, atol=1e-6)

        positions = pf.assets().copy()
        positions.columns = [c[0] if isinstance(c, tuple) else c for c in positions.columns]
        halted = positions["000001.XSHE"]
        assert halted.iloc[2] > 0
        assert halted.iloc[3] == pytest.approx(halted.iloc[2])
        assert halted.iloc[4] == pytest.approx(0.0)
        sign = np.where(orders["Side"].eq("Buy"), -1.0, 1.0)
        cash_flows = (sign * orders["Size"] * orders["Price"] - orders["Fees"]).groupby(orders["Timestamp"]).sum()
        expected_cash = runner.init_cash + cash_flows.reindex(idx, fill_value=0.0).cumsum()
        np.testing.assert_allclose(pf.cash().to_numpy(), expected_cash.to_numpy(), rtol=1e-9, atol=1e-6)
        runner.close()


def test_cn_equity_bars_i7_raw_limit_scale_fees_factor_loader_and_predicate(
    tmp_path: Path, _cn_equity_bars_mini_db: tuple[Path, SessionCalendar],
) -> None:
    """NERE-3303 (I5/I7): raw-price limit scale under non-1.0 factor, explicit fees, FactorLoader slot_id, and capability predicate."""
    from dataclasses import replace
    from datetime import date
    from types import SimpleNamespace
    from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider
    from slots import build_slot_from_config
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.price_adjustment import PriceScale, tag_price_scale
    from utils.slots import load_slot_config

    base_db, base_cal = _cn_equity_bars_mini_db
    # Clone module DB, scale adjustment factors by 2.5x (000001.XSHE after 01-12 split -> factor=5.0),
    # set raw_close == high_limit on 2026-01-13, and set null ST on 600001.XSHG to verify fail-closed ST handling.
    db_path = tmp_path / "cn_eq_i7.duckdb"
    shutil.copy2(base_db, db_path)
    with duckdb.connect(str(db_path)) as rw:
        rw.execute("UPDATE main.equity_adjustment_factors_1d SET factor = factor * 2.5")
        rw.execute(
            "UPDATE main.equity_st_status_1d SET is_st = NULL "
            "WHERE instrument_id = '600001.XSHG' AND trade_date = ?",
            [date(2026, 1, 13)],
        )
        raw_o, raw_c = rw.execute(
            "SELECT CAST(open AS DOUBLE), CAST(close AS DOUBLE) FROM main.market_bars_1d "
            "WHERE instrument_id = '000001.XSHE' AND CAST(timezone('Asia/Shanghai', timestamp_utc) AS DATE) = ?",
            [date(2026, 1, 13)],
        ).fetchone()
        # raw_open < raw_close == high_limit so close hits limit-up while open does NOT.
        assert raw_o < raw_c
        rw.execute(
            "UPDATE main.equity_daily_limits_and_halt SET high_limit = ? "
            "WHERE instrument_id = '000001.XSHE' AND trade_date = ?",
            [float(raw_c), date(2026, 1, 13)],
        )

    cfg_1d = load_slot_config(ROOT / "config" / "markets" / "cn_equity_bars_v1" / "slots" / "01_daily.yaml")
    with duckdb.connect(str(db_path), read_only=True) as ro:
        slot = build_cn_equity_bars(ro, calendar=base_cal)
        slot_yaml = build_slot_from_config(cfg_1d, connection=ro)
        slot_fees = build_cn_equity_bars(ro, commission_bps=3.0, sell_tax_bps=10.0, calendar=base_cal)
        slot_aliased = replace(slot, slot_id="jq_ashare_local")

        # 1. Explicit ExecutionProfile fees (never fall back to legacy 0.003 even when fees are unset or slot_id is aliased).
        assert SlotDataProvider(slot=slot).resolve_cost_rates({}) == (0.0, 0.0)
        assert SlotDataProvider(slot=slot_yaml).resolve_cost_rates({}) == (0.0, 0.0)
        assert SlotDataProvider(slot=slot_fees).resolve_cost_rates({}) == (pytest.approx(0.0003), pytest.approx(0.0013))
        assert SlotDataProvider(slot=slot_aliased).resolve_cost_rates({}) == (0.0, 0.0)

        # 2. Legacy 1d batch fast path strictly excludes cn_equity_bars (even if slot_id is aliased).
        prov = SlotDataProvider(slot=slot, frequency="1d")
        assert prov._is_ashare_daily_batch_eligible(slot) is False
        assert prov._is_ashare_daily_batch_eligible(slot_yaml) is False
        assert prov._is_ashare_daily_batch_eligible(slot_aliased) is False

        # 3. I7: Raw limit-up check on 000001.XSHE (factor=5.0) blocks buy using RAW close == high_limit
        #    both when execution_price_field is explicit and when omitted (defaults to entry_price_field='close', not 'open').
        assert prov.filter_tradeable_stocks("2026-01-13", ["000001.XSHE"], side="buy", execution_price_field="close") == []
        assert prov.filter_tradeable_stocks("2026-01-13", ["000001.XSHE"], side="buy") == []
        assert prov.filter_tradeable_stocks("2026-01-13", ["000001.XSHE"], side="sell", require_non_st=False) == ["000001.XSHE"]
        # With explicit execution_price_field='open', raw_open < high_limit is buyable.
        assert prov.filter_tradeable_stocks("2026-01-13", ["000001.XSHE"], side="buy", execution_price_field="open") == ["000001.XSHE"]
        # ST stock 000002.XSHE on 2026-01-13: buy blocked, sell & hold(require_non_st=False) allowed.
        assert prov.filter_tradeable_stocks("2026-01-13", ["000002.XSHE"], side="buy") == []
        assert prov.filter_tradeable_stocks("2026-01-13", ["000002.XSHE"], side="sell", require_non_st=False) == ["000002.XSHE"]
        assert prov.filter_tradeable_stocks("2026-01-13", ["000002.XSHE"], side="hold", require_non_st=False) == ["000002.XSHE"]
        # Null ST on 600001.XSHG fails closed when require_non_st=True (both buy and hold).
        assert prov.filter_tradeable_stocks("2026-01-13", ["600001.XSHG"], side="buy", require_non_st=True) == []
        assert prov.filter_tradeable_stocks("2026-01-13", ["600001.XSHG"], side="hold", require_non_st=True) == []

        # Adjusted exec_price_df fallback when bar is missing: scaled value (0.5x raw_c < high_limit) must NOT fool limit-up check.
        orig_read = slot.bar_feed.read_execution_bars
        slot.bar_feed.read_execution_bars = lambda *a, **kw: pd.DataFrame(columns=["instrument_id", "timestamp_utc", "session_id"])
        try:
            adj_df = tag_price_scale(
                pd.DataFrame({"000001.XSHE": [raw_c * 0.5]}, index=pd.DatetimeIndex(["2026-01-13"])),
                PriceScale.BACKWARD_PIT,
            )
            adj_df.attrs["execution_price_field"] = "close"
            prov_fb = SlotDataProvider(slot=slot, frequency="1d")
            assert prov_fb.filter_tradeable_stocks("2026-01-13", ["000001.XSHE"], side="buy", exec_price_df=adj_df) == []
            assert prov_fb.filter_tradeable_stocks("2026-01-13", ["000001.XSHE"], side="sell", require_non_st=False, exec_price_df=adj_df) == ["000001.XSHE"]
            # Unlabeled adjusted fallback (no execution_price_field) fails closed.
            unlabeled_df = pd.DataFrame({"000001.XSHE": [raw_c * 0.5]}, index=pd.DatetimeIndex(["2026-01-13"]))
            assert prov_fb.filter_tradeable_stocks("2026-01-13", ["000001.XSHE"], side="buy", exec_price_df=unlabeled_df) == []
        finally:
            slot.bar_feed.read_execution_bars = orig_read

        # 4. FactorLoader identity retains real cn_equity_bars slot_id & market_db; unbound slot keeps legacy default.
        store_dir = tmp_path / "fstore"
        loader_yaml = SlotDataProvider(slot=slot_yaml, factor_values_store=store_dir).create_factor_loader(
            factor_db_path=None, factor_db_conn=None, shared_cache=None
        )
        assert loader_yaml is not None
        assert loader_yaml.slot_id == "cn_equity_bars_1d"
        assert loader_yaml.calendar is slot_yaml.calendar
        assert loader_yaml.market_db["db_id"] == "cn_equity_jq_20y_v1"

        loader_override = SlotDataProvider(slot=None, slot_id_override="cn_equity_custom", factor_values_store=store_dir).create_factor_loader(
            factor_db_path=None, factor_db_conn=None, shared_cache=None
        )
        assert loader_override is not None and loader_override.slot_id == "cn_equity_custom"

        loader_default = SlotDataProvider(slot=None, factor_values_store=store_dir).create_factor_loader(
            factor_db_path=None, factor_db_conn=None, shared_cache=None
        )
        assert loader_default is not None and loader_default.slot_id == "jq_ashare_local"

        # 5. Capability predicate accepts native cn_equity slots & future capability-declaring slots; rejects non-A-share.
        assert SlotDataProvider._uses_cn_equity_microstructure_contract(slot) is True
        assert SlotDataProvider._uses_cn_equity_microstructure_contract(slot_yaml) is True
        future_micro_slot = SimpleNamespace(
            slot_id="cn_equity_next",
            provider_kind="cn_equity_next",
            microstructure=SimpleNamespace(enforces_price_limits=True, t_plus_days=1),
            market_db_profile=None,
        )
        future_profile_slot = SimpleNamespace(
            slot_id="cn_equity_prof",
            provider_kind="cn_equity_prof",
            microstructure=SimpleNamespace(),
            market_db_profile=SimpleNamespace(market_domain="cn_equity", market_rules={"price_limit": True, "t_plus": 1}),
        )
        non_limit_cn_slot = SimpleNamespace(
            slot_id="cn_equity_no_limit",
            provider_kind="cn_equity_no_limit",
            microstructure=SimpleNamespace(enforces_price_limits=False, enforces_t_plus_one=True),
            market_db_profile=SimpleNamespace(market_domain="cn_equity", market_rules={"price_limit": True, "t_plus": 1}),
        )
        futures_like_slot = SimpleNamespace(
            slot_id="cn_futures_rb",
            provider_kind="cn_futures",
            microstructure=SimpleNamespace(),
            market_db_profile=SimpleNamespace(market_domain="cn_futures", market_rules={"price_limit": False, "t_plus": 0}),
        )
        assert SlotDataProvider._uses_cn_equity_microstructure_contract(future_micro_slot) is True
        assert SlotDataProvider._uses_cn_equity_microstructure_contract(future_profile_slot) is True
        assert SlotDataProvider._uses_cn_equity_microstructure_contract(non_limit_cn_slot) is False
        assert SlotDataProvider._uses_cn_equity_microstructure_contract(futures_like_slot) is False

    # 6. Legacy jq_ashare_local regression check: default fees stay 0.003 and 1d batch eligibility stays True.
    with duckdb.connect(":memory:") as ro_jq:
        declare_market_db(ro_jq, "cn_equity")
        ro_jq.execute(
            "CREATE TABLE price_data_daily (stock_code VARCHAR, date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, "
            "volume DOUBLE, money DOUBLE, factor DOUBLE, high_limit DOUBLE, low_limit DOUBLE, paused INTEGER)"
        )
        ro_jq.execute("INSERT INTO price_data_daily VALUES ('000001.XSHE', DATE '2026-01-06', 10, 11, 9, 10, 100, 1000, 1.0, 11, 9, 0)")
        jq_slot = build_jq_ashare_local(ro_jq, start="2026-01-06", end="2026-01-06")
        jq_prov = SlotDataProvider(slot=jq_slot, frequency="1d")
        assert jq_prov.resolve_cost_rates({}) == (0.003, 0.003)
        assert jq_prov._is_ashare_daily_batch_eligible(jq_slot) is True
        assert jq_prov._uses_cn_equity_microstructure_contract(jq_slot) is True


@pytest.fixture(scope="module")
def _cn_equity_bars_5m_db(tmp_path_factory: pytest.TempPathFactory, _warm_backtest_calendars) -> tuple[Path, SessionCalendar]:
    from fixtures.native_cn_equity_mini import build_native_cn_equity_mini_db
    from slots.cn_equity_bars import build_cn_equity_bars

    db_path = build_native_cn_equity_mini_db(
        tmp_path_factory.mktemp("cn_eq_vbt_5m") / "mini_5m.duckdb",
        include_5m=True,
    )
    with duckdb.connect(str(db_path), read_only=True) as ro:
        cal = build_cn_equity_bars(ro).calendar
    return db_path, cal


@pytest.mark.parametrize("unlock_mode", ["rebalance_unlock", "pending_retry_unlock"])
def test_cn_equity_bars_runner_enforces_t_plus_one(
    _cn_equity_bars_5m_db: tuple[Path, SessionCalendar], unlock_mode: str,
) -> None:
    """NERE-3303 Gate 1 P0-1 (I6): 5min runner enforces T+1 sell lock and unlocks on next session (rebalance & pending_sells retry)."""
    from slots.cn_equity_bars import build_cn_equity_bars

    db, base_cal = _cn_equity_bars_5m_db
    a, b = "000001.XSHE", "600000.XSHG"
    with duckdb.connect(str(db), read_only=True) as conn:
        slot = build_cn_equity_bars(conn, calendar=base_cal)
        grid = slot.calendar.bar_grid("5min", "2026-01-06", "2026-01-08")
        idx = pd.DatetimeIndex(
            pd.concat([grid[grid.session_id == "2026-01-06"].tail(3), grid[grid.session_id == "2026-01-08"].head(1)]).timestamp_utc
        )
        bars = slot.bar_feed.read_execution_bars([a, b], "5min", start_utc=idx[0], end_utc=idx[-1])
        prices = bars.pivot(index="timestamp_utc", columns="instrument_id", values="close").reindex(idx)
        scores = pd.DataFrame({a: [10.0, -10.0, -10.0, -10.0], b: [-10.0, 10.0, 10.0, 10.0]}, index=idx)
        cfg = {"top_k_strategy": {"top_k": 1, "holding_period": 1, "score_source": "input_factor"}}
        rebs = list(idx[1:]) if unlock_mode == "rebalance_unlock" else list(idx[1:3])

        runner = VectorBTBacktestRunner(cfg, slot=slot, frequency="5min")
        try:
            res = runner.run_backtest(
                scores, prices, rebalance_dates=rebs, dynamic_pools={d.isoformat(): [a, b] for d in idx[1:]}
            )
            orders = res["portfolio"].orders.records_readable
            cols = orders["Column"].map(lambda c: c[0] if isinstance(c, tuple) else c)
            fills_a = orders[cols == a]
            assert fills_a.loc[fills_a.Side == "Buy", "Timestamp"].tolist() == [idx[1]]
            assert fills_a.loc[fills_a.Side == "Sell", "Timestamp"].tolist() == [idx[3]]
            if unlock_mode == "rebalance_unlock":
                fills_b = orders[cols == b]
                assert fills_b.loc[fills_b.Side == "Buy", "Timestamp"].tolist() == [idx[3]]
        finally:
            runner.close()


def test_cn_equity_bars_runner_t_plus_one_intraday_add_partial_sell(
    _cn_equity_bars_5m_db: tuple[Path, SessionCalendar],
) -> None:
    """NERE-3303 Gate 1 P0-1 (I6): intraday add on prior-session holding sells only prior-session shares and unlocks same-day add next session."""
    from slots.cn_equity_bars import build_cn_equity_bars

    db, base_cal = _cn_equity_bars_5m_db
    a, b = "000001.XSHE", "600000.XSHG"
    with duckdb.connect(str(db), read_only=True) as conn:
        slot = build_cn_equity_bars(conn, calendar=base_cal)
        grid_add = slot.calendar.bar_grid("5min", "2026-01-05", "2026-01-08")
        d5_tail = grid_add[grid_add.session_id == "2026-01-05"].tail(2)
        d6_all = grid_add[grid_add.session_id == "2026-01-06"]
        d8_head = grid_add[grid_add.session_id == "2026-01-08"].head(1)
        idx_add = pd.DatetimeIndex(pd.concat([d5_tail, d6_all, d8_head]).timestamp_utc)
        bars_add = slot.bar_feed.read_execution_bars([a, b], "5min", start_utc=idx_add[0], end_utc=idx_add[-1])
        prices_add = bars_add.pivot(index="timestamp_utc", columns="instrument_id", values="close").reindex(idx_add)
        # Rebalance schedule (place intraday add/exit near 01-06 close):
        #   bar 1  (01-05 15:00): buy 50% a (prior-session lot)
        #   bar 47 (01-06 14:45): add to 100% a (same-day locked lot)
        #   bar 48 (01-06 14:50): exit a -> must sell ONLY 01-05 lot, keep 01-06 lot locked
        #   bar 49 (01-06 14:55): non-rebalance same-session pending_sells retry -> stays locked
        #   bar 50 (01-08 09:35): cross-session unlock via pending_sells -> remaining 01-06 lot sells to 0.0
        scores_add = pd.DataFrame({a: 1.0, b: 1.0}, index=idx_add)
        scores_add.loc[idx_add[0], [a, b]] = [1.0, 1.0]      # -> bar 1 (01-05 15:00): 50% a, 50% b
        scores_add.loc[idx_add[-5], [a, b]] = [10.0, -1.0]   # -> bar -4 (01-06 14:45): add a to 100%
        scores_add.loc[idx_add[-4], [a, b]] = [-10.0, 10.0]  # -> bar -3 (01-06 14:50): exit a (partial sell!)
        cfg_add = {
            "top_k_strategy": {
                "top_k": 2,
                "holding_period": 1,
                "score_source": "input_factor",
                "weighting": {"scheme": "raw_score"},
            }
        }
        runner_add = VectorBTBacktestRunner(cfg_add, slot=slot, frequency="5min")
        try:
            res_add = runner_add.run_backtest(
                scores_add,
                prices_add,
                rebalance_dates=[idx_add[1], idx_add[-4], idx_add[-3]],
                dynamic_pools={
                    idx_add[1].isoformat(): [a, b],
                    idx_add[-4].isoformat(): [a],
                    idx_add[-3].isoformat(): [b],
                },
            )
            pf_add = res_add["portfolio"]
            pos_add = pf_add.assets().copy()
            pos_add.columns = [c[0] if isinstance(c, tuple) else c for c in pos_add.columns]
            pos_a = pos_add[a]
            day1_qty = float(pos_a.iloc[1])
            after_add_qty = float(pos_a.iloc[-4])
            locked_qty = after_add_qty - day1_qty
            assert day1_qty > 0 and locked_qty > 0
            # On 01-06 14:50 (iloc[-3]) ONLY prior-session day1_qty is sold; 14:55 retry (iloc[-2]) keeps locked_qty.
            assert float(pos_a.iloc[-3]) == pytest.approx(locked_qty, rel=1e-6)
            assert float(pos_a.iloc[-2]) == pytest.approx(locked_qty, rel=1e-6)
            # On 01-08 09:35 (iloc[-1]), cross-session unlock sells remaining locked_qty to 0.
            assert float(pos_a.iloc[-1]) == pytest.approx(0.0, abs=1e-9)
        finally:
            runner_add.close()


def test_cn_equity_bars_pit_split_continuity_i7_scale_and_raw_limit_filter_off(
    tmp_path: Path, _cn_equity_bars_mini_db: tuple[Path, SessionCalendar],
) -> None:
    """NERE-3303 R3 (I6/I7): PIT accounting preserves 2:1 split continuity & k-scale invariance while microstructure enforces RAW limit-up even with enable_tday_filter=False."""
    from factor_synthesis.core.factor_data_loader import get_complete_price_data, get_factor_ratio_data
    from slots.cn_equity_bars import build_cn_equity_bars

    base_db, base_cal = _cn_equity_bars_mini_db
    a, b = "000001.XSHE", "600000.XSHG"

    # 1. Cross-2:1-split continuity + I7 constant-scale invariance (k=3.7) on PIT-adjusted valuation layer.
    with duckdb.connect(str(base_db), read_only=True) as conn:
        slot = build_cn_equity_bars(conn, calendar=base_cal)
        args = (None, "", [a, b], "2026-01-06", "2026-01-12")
        raw = get_complete_price_data(*args, slot=slot, pit_enabled=False)
        pit = get_complete_price_data(*args, slot=slot, pit_enabled=True)
        ratios = get_factor_ratio_data(*args, slot=slot)
        assert raw[a].iloc[1] == pytest.approx(20.8)
        assert pit[a].iloc[1] == pytest.approx(10.4)
        assert ratios[a].iloc[-1] == pytest.approx(2.0)

        scores = pd.DataFrame({a: 10.0, b: -10.0}, index=pit.index)
        cfg = {"top_k_strategy": {"top_k": 1, "holding_period": 1, "score_source": "input_factor"}}
        runner = VectorBTBacktestRunner(cfg, slot=slot, frequency="1d")
        try:
            res = runner.run_backtest(scores, pit, factor_ratio_df=ratios, rebalance_dates=list(pit.index[1:2]))
            pf = res["portfolio"]
            nav = pf.value().to_numpy(dtype=float)
            assert nav[-1] / nav[-2] == pytest.approx(pit[a].iloc[-1] / pit[a].iloc[-2])
            orders = pf.orders.records_readable
            sig_orders = list(zip(orders["Timestamp"], orders["Column"].map(lambda c: c[0] if isinstance(c, tuple) else c), orders["Side"]))
        finally:
            runner.close()

        pit_scaled = pit * 3.7
        pit_scaled.attrs = dict(pit.attrs)
        runner_scaled = VectorBTBacktestRunner(cfg, slot=slot, frequency="1d")
        try:
            res_s = runner_scaled.run_backtest(scores, pit_scaled, factor_ratio_df=ratios, rebalance_dates=list(pit.index[1:2]))
            pf_s = res_s["portfolio"]
            np.testing.assert_allclose(pf_s.value().to_numpy(dtype=float), nav, rtol=1e-9, atol=1e-6)
            np.testing.assert_allclose(pf_s.cash().to_numpy(dtype=float), pf.cash().to_numpy(dtype=float), rtol=1e-9, atol=1e-6)
            orders_s = pf_s.orders.records_readable
            sig_orders_s = list(zip(orders_s["Timestamp"], orders_s["Column"].map(lambda c: c[0] if isinstance(c, tuple) else c), orders_s["Side"]))
            assert sig_orders_s == sig_orders
        finally:
            runner_scaled.close()

    # 2. RAW limit-up check (high_limit=20.8 == RAW close while PIT close=10.4) rejects buy even with enable_tday_filter=False.
    db_lim = tmp_path / "cn_eq_p03_pit.duckdb"
    shutil.copy2(base_db, db_lim)
    with duckdb.connect(str(db_lim)) as conn:
        conn.execute(
            "UPDATE main.equity_daily_limits_and_halt SET high_limit=20.8 "
            "WHERE instrument_id=? AND trade_date='2026-01-08'",
            [a],
        )
    with duckdb.connect(str(db_lim), read_only=True) as conn:
        slot_lim = build_cn_equity_bars(conn, calendar=base_cal)
        pit_lim = get_complete_price_data(None, "", [a, b], "2026-01-05", "2026-01-12", slot=slot_lim, pit_enabled=True)
        pit_3 = pit_lim.iloc[:3]
        assert pit_3.loc[pd.Timestamp("2026-01-08"), a] == pytest.approx(10.4)
        scores_lim = pd.DataFrame({a: [-10.0, 10.0, 10.0], b: [10.0, -10.0, -10.0]}, index=pit_3.index)
        cfg_lim = {
            "top_k_strategy": {
                "top_k": 1,
                "holding_period": 1,
                "score_source": "input_factor",
                "enable_tday_filter": False,
            }
        }
        runner_lim = VectorBTBacktestRunner(cfg_lim, slot=slot_lim, frequency="1d")
        try:
            res_lim = runner_lim.run_backtest(scores_lim, pit_3, rebalance_dates=list(pit_3.index[1:]))
            orders_lim = res_lim["portfolio"].orders.records_readable
            symbols = orders_lim["Column"].map(lambda c: c[0] if isinstance(c, tuple) else c)
            assert b in symbols[orders_lim.Side == "Buy"].values
            assert a not in symbols[orders_lim.Side == "Buy"].values
        finally:
            runner_lim.close()


def test_cn_equity_bars_invalid_factor_fails_closed_without_pit_fallback(
    tmp_path: Path, _cn_equity_bars_mini_db: tuple[Path, SessionCalendar],
) -> None:
    """NERE-3303 R3 (P0-2 fail-closed): corrupted adjustment factor on queried date raises NATIVE_FACTOR_INVALID instead of silently falling back."""
    from factor_synthesis.core.factor_data_loader import get_complete_price_data
    from slots.cn_equity_bars import build_cn_equity_bars

    base_db, base_cal = _cn_equity_bars_mini_db
    a, b = "000001.XSHE", "600000.XSHG"
    db_bad = tmp_path / "cn_eq_bad_factor.duckdb"
    shutil.copy2(base_db, db_bad)
    args = (None, "", [a, b], "2026-01-06", "2026-01-12")
    with duckdb.connect(str(db_bad)) as conn:
        pit = get_complete_price_data(*args, slot=build_cn_equity_bars(conn, calendar=base_cal), pit_enabled=True)
        conn.execute(
            "DELETE FROM main.equity_adjustment_factors_1d WHERE instrument_id=? AND trade_date='2026-01-08'",
            [a],
        )
    with duckdb.connect(str(db_bad), read_only=True) as conn:
        cfg = {"top_k_strategy": {"top_k": 1, "holding_period": 1, "score_source": "input_factor"}}
        runner = VectorBTBacktestRunner(cfg, slot=build_cn_equity_bars(conn, calendar=base_cal), frequency="1d")
        scores = pd.DataFrame({a: 10.0, b: -10.0}, index=pit.index)
        try:
            with pytest.raises(ValueError, match="NATIVE_FACTOR_INVALID"):
                runner.run_backtest(scores, pit, rebalance_dates=list(pit.index[1:2]))
        finally:
            runner.close()


def test_jq_ashare_legacy_intraday_rotation_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    """NERE-3303 R3 (P0-R2-2 / I5): legacy jq_ashare_local preserves 5min rotation snapshot and 1d batch sell fast path."""
    from utils.jq_ashare_local.microstructure import AShareMicrostructure

    stock, day = "000001.XSHE", "2026-01-06"
    with duckdb.connect(":memory:") as conn:
        declare_market_db(conn, "cn_equity")
        fields = (
            "open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, "
            "money DOUBLE, factor DOUBLE, high_limit DOUBLE, low_limit DOUBLE, paused INTEGER"
        )
        conn.execute(f"CREATE TABLE price_data_daily (stock_code VARCHAR, date DATE, {fields})")
        conn.execute(f"CREATE TABLE price_data_5m (stock_code VARCHAR, date TIMESTAMP, {fields})")
        conn.executemany(
            "INSERT INTO price_data_daily VALUES (?, CAST(? AS DATE), 10, 10.5, 9.5, 10, 100, 1000, 1, 11, 9, 0)",
            [(stock, "2026-01-05"), (stock, "2026-01-06"), (stock, "2026-01-07")],
        )
        conn.executemany(
            "INSERT INTO price_data_5m VALUES (?, ?, 10, 10.5, 9.5, 10, 100, 1000, 1, 11, 9, 0)",
            [(stock, f"{day} {t}") for t in ("09:35:00", "09:40:00", "09:45:00")],
        )
        # 1. Verbatim legacy 5min same-day rotation snapshot unchanged.
        slot_5m = build_jq_ashare_local(conn, start=day, end=day)
        idx = pd.DatetimeIndex(slot_5m.calendar.bar_grid("5min", day, day).timestamp_utc.iloc[:3])
        prices = pd.DataFrame({stock: 10.0}, index=idx)
        cfg = {"top_k_strategy": {"top_k": 1, "holding_period": 1, "score_source": "input_factor"}}
        runner = VectorBTBacktestRunner(cfg, slot=slot_5m, frequency="5min")
        try:
            res = runner.run_backtest(
                prices,
                prices,
                rebalance_dates=list(idx[1:]),
                dynamic_pools={idx[1].isoformat(): [stock], idx[2].isoformat(): []},
            )
            orders = res["portfolio"].orders.records_readable
            assert list(zip(orders.Timestamp, orders.Side)) == [(idx[1], "Buy"), (idx[2], "Sell")]
        finally:
            runner.close()

        # 2. Explicit jq_ashare_local 1d sell continues hitting daily_tradability_table batch fast path (no entry_sessions bypass).
        counts = {"batch": 0, "mask": 0}
        for kind, attr in (("batch", "daily_tradability_table"), ("mask", "tradability_mask")):
            orig = getattr(AShareMicrostructure, attr)
            monkeypatch.setattr(
                AShareMicrostructure,
                attr,
                lambda self, *a, _k=kind, _fn=orig, **kw: (counts.__setitem__(_k, counts[_k] + 1), _fn(self, *a, **kw))[1],
            )
        slot_1d = build_jq_ashare_local(conn, start="2026-01-05", end="2026-01-07")
        idx_1d = pd.DatetimeIndex(["2026-01-05", "2026-01-06", "2026-01-07"])
        prices_1d = pd.DataFrame({stock: 10.0}, index=idx_1d)
        runner_1d = VectorBTBacktestRunner(cfg, slot=slot_1d, frequency="1d")
        try:
            res_1d = runner_1d.run_backtest(
                prices_1d,
                prices_1d,
                rebalance_dates=list(idx_1d[1:]),
                dynamic_pools={"2026-01-06": [stock], "2026-01-07": []},
            )
            orders_1d = res_1d["portfolio"].orders.records_readable
            assert list(zip(orders_1d.Timestamp, orders_1d.Side)) == [(idx_1d[1], "Buy"), (idx_1d[2], "Sell")]
            assert counts["batch"] >= 1 and counts["mask"] == 0
        finally:
            runner_1d.close()


def test_nere3476_slot_provider_and_record_artifacts_sparse_and_weekly_annualization() -> None:
    """NERE-3476: slot_provider and equity_runner/artifacts delegate to calendar_annual_periods."""
    from factor_synthesis.vectorbt_adapter.equity_runner.artifacts import _resolve_record_periods_per_year
    from utils.session_calendar import SessionCalendar

    w_mon = SessionCalendar(
        "W_MON",
        "2025-01-01",
        "2025-12-31",
        custom_sessions={
            "timezone": "UTC",
            "weekdays": [0],
            "segments": [{"open": "09:00", "close": "13:00", "open_day_offset": 0, "close_day_offset": 0}],
        },
    )
    runner_1d = VectorBTBacktestRunner({"top_k_strategy": {"top_k": 1}}, frequency="1d")
    runner_1h = VectorBTBacktestRunner({"top_k_strategy": {"top_k": 1}}, frequency="1h")
    runner_1w = VectorBTBacktestRunner({"top_k_strategy": {"top_k": 1}}, frequency="1w")
    try:
        # NERE-3476 R1 P1-4: preserve exact fractional daily basis via Timedelta without rounding drift
        wf_1d, wy_1d, bars_1d = runner_1d._slot_provider.annualization_spec(calendar=w_mon)
        assert wf_1d == "1D" and bars_1d == pytest.approx(365.0 / 7.0)
        assert pd.Timedelta(wy_1d) / pd.Timedelta(wf_1d) == pytest.approx(365.0 / 7.0)
        wf_1h, _, bars_1h = runner_1h._slot_provider.annualization_spec(calendar=w_mon)
        assert pd.Timedelta(wf_1h) == pd.Timedelta("1h") and bars_1h == pytest.approx((365.0 / 7.0) * 4.0)
        assert runner_1w._slot_provider.annualization_spec(calendar=w_mon) == ("1W", "52W", 52.0)
        assert _resolve_record_periods_per_year(w_mon, "1d", []) == pytest.approx(365.0 / 7.0)
        assert _resolve_record_periods_per_year(w_mon, "1w", []) == pytest.approx(52.0)
        assert _resolve_record_periods_per_year(w_mon, "1h", []) == pytest.approx((365.0 / 7.0) * 4.0)
    finally:
        runner_1d.close()
        runner_1h.close()
        runner_1w.close()


def _order_symbol(column):
    return column[-1] if isinstance(column, tuple) else column


@pytest.fixture
def _intraday_order_kernels(request, monkeypatch):
    """Run VectorBT's original Python kernels on tiny cases, with JIT coverage in slow."""
    if request.node.get_closest_marker("slow"):
        return
    from numba.core.registry import CPUDispatcher

    compiled = CPUDispatcher.__call__

    def dispatch(kernel, *args, **kwargs):
        if kernel.py_func.__module__.startswith("vectorbt."):
            return kernel.py_func(*args, **kwargs)
        return compiled(kernel, *args, **kwargs)

    monkeypatch.setattr(CPUDispatcher, "__call__", dispatch)


_order_universes = pytest.mark.parametrize("symbols", [
    pytest.param(("A",), id="single"),
    pytest.param(("A", "B"), id="rotation", marks=pytest.mark.slow),
])


@_order_universes
@pytest.mark.parametrize("freq,first", [("daily", 24), ("weekly", 48), ("monthly", 48)])
def test_intraday_session_orders(tmp_path, freq, first, symbols, _intraday_order_kernels):
    start, end = ("2026-01-01", "2026-01-07") if freq == "monthly" else ("2026-01-05", "2026-01-11")
    slot, close, opened = _make_24x7_hourly_slot(
        tmp_path, start=start, end=end, allow_short=False, commission_bps=5, symbols=symbols,
    )
    scores = pd.DataFrame(np.tile([[2., 1.], [1., 2.]], (84, 1)), index=close.index, columns=["A", "B"])
    scores = scores[list(symbols)]
    top = dict(top_k=1, holding_period=1, score_source="input_factor", nth_trading_day=3)
    runner = VectorBTBacktestRunner({"top_k_strategy": top}, slot=slot, frequency="1h")
    try:
        result = runner.run_backtest(scores, close, open_df=opened, rebalance_freq=freq)
        assert "error" not in result, result
        orders = result["portfolio"].orders.records_readable
        assert orders["Timestamp"].tolist() == [close.index[first]]
        assert orders["Column"].map(_order_symbol).tolist() == [symbols[-1]]
        assert orders["Side"].tolist() == ["Buy"]
        assert orders["Fees"].iloc[0] == pytest.approx(orders["Size"].iloc[0] * 100 * 0.0005)
    finally:
        runner.close()


def _hourly_synth(slot, top, field="open"):
    import logging
    from factor_synthesis.orchestration.synthesizer import FactorSynthesizer

    synth = object.__new__(FactorSynthesizer)
    synth._slot, synth._slot_is_explicit = slot, True
    synth.frequency = "1h"
    synth.price_table = "prices"
    synth.logger = logging.getLogger(__name__)
    synth.config = {
        "label_definition": {"mode": f"next_rebalance_{field}"},
        "performance_evaluation": {"top_k_strategy": top},
        "stock_pool": {"rebalance_schedule": "weekly"},
    }
    return synth


def test_intraday_short_period_prefix_and_night_session(tmp_path):
    from dataclasses import replace
    from factor_synthesis.core.calendar_skip import parse_skip_rules

    slot, _, _ = _make_24x7_hourly_slot(tmp_path, allow_short=False)
    spec = {
        "timezone": "UTC", "dates": ["2026-01-01", "2026-01-02", "2026-01-05",
                                     "2026-01-06", "2026-01-08", "2026-02-02", "2026-02-03"],
        "segments": [{"open": "22:00", "close": "02:00", "open_day_offset": -1, "close_day_offset": 0}],
    }
    cal = SessionCalendar("night", "2025-12-29", "2026-02-28", custom_sessions=spec)
    slot = replace(slot, calendar=cal, microstructure=replace(slot.microstructure, calendar=cal))
    top = dict(top_k=1, score_source="input_factor", rebalance_freq="weekly", nth_trading_day=4)
    synth = _hourly_synth(slot, top)
    bars = pd.DatetimeIndex(cal.bar_grid("1h").timestamp_utc)
    scores = pd.DataFrame({"A": 2., "B": 1.}, index=bars)
    scores.loc[bars[15], "B"] = 3.
    panel = scores.rename_axis(index="date", columns="stock_code").stack().to_frame("f")
    expected = [bars[4], bars[16], bars[24]]
    assert synth._label_rebalance_dates(panel) == expected
    assert synth._label_rebalance_dates(panel.loc[bars[5]:]) == expected[1:]
    for cut in np.random.default_rng(3802).choice(len(bars), size=20, replace=False):
        assert synth._label_rebalance_dates(panel.loc[:bars[cut]]) == [t for t in expected if t <= bars[cut]]
    top.update(rebalance_freq="monthly", nth_trading_day=1)
    assert synth._label_rebalance_dates(panel) == [pd.Timestamp("2025-12-31 22:00Z"), bars[20]]
    synth.skip_months = parse_skip_rules([2])
    assert synth._label_entry_exit_dates([bars[16], bars[24]], bars) == [(bars[16], bars[20])]
    top.update(nth_trading_day=8)
    assert synth._label_rebalance_dates(panel) == [bars[16], bars[24]]
    top.update(rebalance_freq="weekly", nth_trading_day=4)
    synth._slot = replace(slot, calendar=SessionCalendar("partial", "2025-12-29", "2026-01-06", custom_sessions=spec))
    assert synth._label_rebalance_dates(panel.loc[:bars[15]]) == [bars[4]]

    close = scores * 0 + 100
    runner = VectorBTBacktestRunner({"top_k_strategy": top}, slot=slot, frequency="1h")
    try:
        def replay(frame):
            prices = close.loc[frame.index]
            result = runner.run_backtest(frame, prices, open_df=prices)
            assert "error" not in result, result
            return result["portfolio"].orders.records_readable

        orders = replay(scores)
        assert orders["Timestamp"].unique().tolist() == expected
        changed = scores.copy()
        changed.iloc[15:] *= -1e6
        prefix = replay(scores.iloc[:15])
        for longer in (orders, replay(changed)):
            pd.testing.assert_frame_equal(prefix, longer[longer.Timestamp < bars[15]])
        assert replay(scores.iloc[:4]).empty
        assert replay(scores.iloc[5:16]).empty
    finally:
        runner.close()


@pytest.mark.parametrize("field", ["open", "close"])
def test_intraday_label_order_parity(tmp_path, field):
    slot, close, opened = _make_24x7_hourly_slot(
        tmp_path, start="2026-01-05", end="2026-01-08", allow_short=False, entry_price_field=field,
    )
    bars = close.index
    scores = pd.DataFrame({"A": np.where(bars.day % 2, 2., -2.), "B": 0.}, index=bars)
    top = dict(top_k=1, holding_period=1, rebalance_freq="daily")
    panel = scores.rename_axis(index="date", columns="stock_code").stack().to_frame("f")
    synth = _hourly_synth(slot, top, field)
    labels = synth.calculate_forward_returns(panel)
    assert labels.index.tolist() == [(d, code) for d in bars[:-24:24] for code in ("A", "B")]
    np.testing.assert_allclose(labels, 0.)
    pairs = synth._label_entry_exit_dates(synth._label_rebalance_dates(panel), bars)
    exits = [exit_ for _, exit_ in pairs]
    assert exits == bars[24::24].tolist()
    available = bars[25::24] if field == "close" else bars[24::24]
    assert labels.attrs["label_exit_dates"] == {
        entry.isoformat(): end.isoformat() for entry, end in zip(bars[::24], available)
    }

    store = tmp_path / "factors"
    grid = slot.calendar.bar_grid("1h").merge(pd.DataFrame({"instrument_id": ["A", "B"]}), how="cross")
    identity = _save_scheme_b_factor(
        store, slot_id=slot.slot_id, slot_config_hash=slot.slot_config_hash, calendar=slot.calendar,
        factor_id="f", frequency="1h", frame=grid.assign(factor_value=scores.to_numpy().ravel()),
        market_db=slot_market_db_identity(slot),
    )
    bundle = tmp_path / "bundle.json"
    model = {"train_end": "2026-01-04", "weights": {"f": 1.0}, "feature_names": ["f"],
             "standardization_method": {"ALL": "raw_zscore"}}
    bundle.write_text(json.dumps({"index": {"models": [model]}}), encoding="utf-8")
    evidence = []
    for source in ("input_factor", "bundle"):
        runner = VectorBTBacktestRunner(
            {"top_k_strategy": dict(top, score_source=source)}, slot=slot, frequency="1h",
            **(dict(bundle_path=str(bundle), factor_values_store=store, factor_identities={"f": identity})
               if source == "bundle" else {}),
        )
        try:
            result = runner.run_backtest(scores if source == "input_factor" else scores * 0, close, open_df=opened)
            assert "error" not in result, result
            orders = result["portfolio"].orders.records_readable
            assert orders.Timestamp.unique().tolist() == exits
            assert orders.loc[orders.Side == "Buy", "Column"].map(_order_symbol).tolist() == ["A", "B", "A"]
            evidence.append((runner._last_target_weights, orders))
        finally:
            runner.close()
    for direct, replayed in zip(*evidence):
        pd.testing.assert_frame_equal(direct, replayed)


def test_intraday_pool_does_not_move_label_anchor(tmp_path):
    slot, prices, _ = _make_24x7_hourly_slot(
        tmp_path, start="2026-01-05", end="2026-01-08", allow_short=False,
    )
    top = dict(top_k=1, holding_period=1, score_source="input_factor", rebalance_freq="daily")
    synth = _hourly_synth(slot, top)
    synth.config["stock_pool"]["use_dynamic_pools"] = True
    pools = {f"2026-01-0{day}": ["A", "B"] for day in (5, 6, 7)}
    synth._compute_dynamic_pools_for_topk = lambda *_: pools
    panel = prices.iloc[1:49].rename_axis(index="date", columns="stock_code").stack().to_frame("alpha")
    labels = synth.calculate_forward_returns(panel)
    assert labels.index.get_level_values("date").unique().tolist() == [pd.Timestamp("2026-01-06 00:00Z")]
    assert labels.attrs["label_exit_dates"] == {prices.index[24].isoformat(): prices.index[48].isoformat()}
    pools["2026-01-05 01:30Z"] = ["B"]
    assert synth._label_rebalance_dates(panel) == prices.index[[2, 24, 48]].tolist()


def test_intraday_pool_skips_clipped_open_before_holding_period(tmp_path, _intraday_order_kernels):
    slot, prices, opened = _make_24x7_hourly_slot(
        tmp_path, start="2026-01-05", end="2026-01-08", allow_short=False,
    )
    pools = {f"2026-01-0{day}": ["B"] for day in (5, 6, 7)}
    # A spurious first anchor would consume the first stride even without a prior signal.
    top = dict(top_k=1, holding_period=2, score_source="input_factor", rebalance_freq="daily")
    runner = VectorBTBacktestRunner({"top_k_strategy": top}, slot=slot, frequency="1h")
    try:
        window = prices.iloc[1:49][["B"]]
        result = runner.run_backtest(window, window, open_df=opened, dynamic_pools=pools)
        orders = result["portfolio"].orders.records_readable
        assert orders.Timestamp.tolist() == [prices.index[24]]
        assert orders.Column.map(_order_symbol).tolist() == ["B"]
    finally:
        runner.close()


@_order_universes
def test_intraday_pool_reentry_and_rejected_fill(tmp_path, symbols, _intraday_order_kernels):
    from dataclasses import replace
    from slots.declarative.source import FrameSource
    from utils.slots import ProviderConfig

    slot, close, opened = _make_24x7_hourly_slot(tmp_path, allow_short=False)
    if len(symbols) == 1:
        # Two bars per session retain the prior signal and all five pool transitions.
        cal = SessionCalendar("short", "2026-01-04", "2026-01-09", custom_sessions={
            "timezone": "UTC", "weekdays": list(range(7)),
            "segments": [{"open": "00:00", "close": "02:00", "open_day_offset": 0, "close_day_offset": 0}],
        })
        slot = replace(slot, calendar=cal, microstructure=replace(slot.microstructure, calendar=cal))
        bars = pd.DatetimeIndex(cal.bar_grid("1h").timestamp_utc)
        close = close.loc[bars, list(symbols)]
        opened = opened.loc[bars, list(symbols)]
    scores = pd.DataFrame({"A": 2., "B": 1.}, index=close.index)[list(symbols)]
    anchors = slot.calendar.bar_grid("1h").drop_duplicates("session_id").timestamp_utc.tolist()[1:6]
    pools = {t.date().isoformat(): list(symbols[1:]) if i % 2 else ["A"] for i, t in enumerate(anchors)}
    pd.DataFrame({
        "instrument_id": ["A", "A", "B"], "available_at_utc": [anchors[1], anchors[2], anchors[0]],
        "tradable": [False, True, True],
    }).to_csv(tmp_path / "halts.csv", index=False)
    source = FrameSource(ProviderConfig("csv_files", {"paths": ["halts.csv"]}), tmp_path, ["instrument_id"])
    slot = replace(slot, microstructure=replace(slot.microstructure, source=source))
    runner = VectorBTBacktestRunner(
        {"top_k_strategy": dict(top_k=1, holding_period=1, score_source="input_factor", rebalance_freq="monthly")},
        slot=slot, frequency="1h",
    )
    try:
        result = runner.run_backtest(scores, close, open_df=opened, dynamic_pools=pools)
        assert "error" not in result, result
        pf = result["portfolio"]
        orders = pf.orders.records_readable
        assert anchors[1] not in orders.Timestamp.tolist()
        shares = pf.asset_value(group_by=False) / 100
        shares.columns = shares.columns.get_level_values(-1)
        assert shares.loc[anchors[1], "A"] == pytest.approx(1000)
        assert shares.loc[anchors[3], "A"] == 0
        assert shares.loc[anchors[4], "A"] == pytest.approx(1000)
        fills = close * 0.
        cash = pd.Series(0., index=close.index)
        for order in orders.itertuples():
            delta = order.Size if order.Side == "Buy" else -order.Size
            fills.loc[order.Timestamp, _order_symbol(order.Column)] += delta
            cash.loc[order.Timestamp] -= delta * order.Price + order.Fees
        np.testing.assert_allclose(shares, fills.cumsum())
        np.testing.assert_allclose(pf.cash(), 100_000 + cash.cumsum(), atol=1e-8)
    finally:
        runner.close()


@pytest.mark.parametrize("freq", ["weekly", "monthly"])
def test_calendar_start_mid_period_does_not_renumber(freq):
    from factor_synthesis.vectorbt_adapter.utils import intraday_rebalance_sessions

    cal = SessionCalendar("UTC_24X7", "2026-01-07", "2026-01-11")
    assert intraday_rebalance_sessions(cal, freq, 3).empty
    full = SessionCalendar("UTC_24X7", "2026-01-01", "2026-01-07")
    expected = "2026-01-07" if freq == "weekly" else "2026-01-03"
    assert intraday_rebalance_sessions(full, freq, 3).tolist() == [pd.Timestamp(expected)]


def test_sparse_factor_row_preserves_next_executed_exit(tmp_path):
    slot, close, opened = _make_24x7_hourly_slot(
        tmp_path, start="2026-01-05", end="2026-01-08", allow_short=False,
    )
    bars = close.index
    scores = pd.DataFrame({"A": np.where(bars.day % 2, 2., -2.), "B": 0.}, index=bars)
    scores = scores.drop(bars[48])
    panel = scores.rename_axis(index="date", columns="stock_code").stack().to_frame("f")
    top = dict(top_k=1, holding_period=1, score_source="input_factor", rebalance_freq="daily")
    labels = _hourly_synth(slot, top).calculate_forward_returns(panel)
    runner = VectorBTBacktestRunner({"top_k_strategy": top}, slot=slot, frequency="1h")
    try:
        result = runner.run_backtest(scores, close, open_df=opened)
        orders = result["portfolio"].orders.records_readable
        assert bars[48] in orders.Timestamp.tolist()
        assert labels.index.get_level_values("date").unique().tolist() == [bars[0], bars[24]]
        assert pd.Timestamp(labels.attrs["label_exit_dates"][bars[24].isoformat()]) == bars[48]
    finally:
        runner.close()


def test_next_rebalance_close_respects_strict_availability(tmp_path):
    from factor_synthesis.core.pool_manager import synthesis_bar_schedule
    from factor_synthesis.qlib_adapter.panel_purged_kfold import resolve_label_exit_dates

    slot, close, _ = _make_24x7_hourly_slot(tmp_path, entry_price_field="close")
    bars = close.index[:5]
    panel = close.loc[bars].rename_axis(index="date", columns="stock_code").stack().to_frame("f")
    top = dict(top_k=1, holding_period=1, rebalance_freq="bar")
    labels = _hourly_synth(slot, top, "close").calculate_forward_returns(panel)
    exits = resolve_label_exit_dates(labels.index, labels.attrs["label_exit_dates"])
    cutoff = synthesis_bar_schedule(slot, "1h").available_at(bars[1])
    assert cutoff == bars[2]
    assert exits.loc[(bars[0], "A")] == cutoff

    from factor_synthesis.pipeline.lasso_method import _strict_label_exit_index
    from factor_synthesis.qlib_adapter.panel_purged_kfold import LabelIsolationError

    config = {"_label_exit_dates": labels.attrs["label_exit_dates"]}
    with pytest.raises(LabelIsolationError, match="no training labels"):
        _strict_label_exit_index(labels.index, config, cutoff)
    assert _strict_label_exit_index(labels.index, config, bars[3]).equals(labels.index[:2])


def test_night_plugin_uses_first_bar_of_declared_session(tmp_path):
    from dataclasses import replace
    from hashlib import sha256

    slot, _, _ = _make_24x7_hourly_slot(tmp_path, allow_short=False)
    dates = ["2026-01-05", "2026-01-06", "2026-01-07"]
    spec = {"timezone": "UTC", "dates": dates, "segments": [
        {"open": "22:00", "close": "02:00", "open_day_offset": -1, "close_day_offset": 0}]}
    cal = SessionCalendar("night", dates[0], dates[-1], custom_sessions=spec)
    slot = replace(slot, calendar=cal, microstructure=replace(slot.microstructure, calendar=cal))
    grid = cal.bar_grid("1h")
    path = tmp_path / "rebalance.json"
    path.write_text(json.dumps({"dates": dates[1:]}), encoding="utf-8")
    source = dict(path=str(path), field="dates", sha256=sha256(path.read_bytes()).hexdigest())
    top = dict(top_k=1, strategy_plugin={"rebalance_dates_source": source})
    bars = pd.DatetimeIndex(grid.timestamp_utc)
    scores = pd.DataFrame({"A": 2., "B": 1.}, index=bars)
    panel = scores.rename_axis(index="date", columns="stock_code").stack().to_frame("f")
    expected = grid.drop_duplicates("session_id").timestamp_utc.iloc[1:].tolist()
    assert _hourly_synth(slot, top)._label_rebalance_dates(panel) == expected

    scores.loc[bars[7], "B"] = 3.
    runner = VectorBTBacktestRunner(
        {"top_k_strategy": dict(top, score_source="input_factor")}, slot=slot, frequency="1h",
    )
    try:
        provider = runner._slot_provider
        assert provider.resolve_pool_rebalance_dates(bars[1:], dates) == expected
        assert provider.resolve_pool_rebalance_dates(bars.delete(4), dates) == [bars[0], bars[8]]
        prices = scores * 0 + 100
        result = runner.run_backtest(
            scores, prices, open_df=prices, dynamic_pools={bars[0].isoformat(): ["A", "B"]},
        )
        assert "error" not in result, result
        assert result["portfolio"].orders.records_readable.Timestamp.unique().tolist() == expected
    finally:
        runner.close()


@pytest.mark.parametrize("bad", ["Daily", "xyz", "", " ", " WEEKLY ", False, 6, ["daily"]])
def test_strict_hourly_rebalance_freq(tmp_path, bad):
    slot, close, opened = _make_24x7_hourly_slot(tmp_path, symbols=("A",), allow_short=False)
    top = dict(top_k=1, holding_period=6, score_source="input_factor")
    panel = close.rename_axis(index="date", columns="stock_code").stack().to_frame("f")
    synth = _hourly_synth(slot, dict(top, rebalance_freq=bad))
    with pytest.raises(ValueError, match="rebalance_freq"):
        synth.calculate_forward_returns(panel)
    runner = VectorBTBacktestRunner({"top_k_strategy": top}, slot=slot, frequency="1h")
    try:
        with pytest.raises(ValueError, match="rebalance_freq"):
            runner.run_backtest(close, close, open_df=opened, rebalance_freq=bad)
    finally:
        runner.close()


@pytest.mark.parametrize("freq,step", [("daily", 24), ("bar", 6)])
def test_strict_hourly_anchor_parity(tmp_path, freq, step, _intraday_order_kernels):
    slot, close, opened = _make_24x7_hourly_slot(tmp_path, symbols=("A",), allow_short=False)
    top = dict(top_k=1, holding_period=6, score_source="input_factor", rebalance_freq=freq)
    synth = _hourly_synth(slot, top)
    panel = close.rename_axis(index="date", columns="stock_code").stack().to_frame("f")
    assert len(panel) == 168
    expected = close.index[::step]
    assert synth._label_rebalance_dates(panel) == list(expected)
    for cut in np.linspace(25, 167, 20, dtype=int):
        changed = panel.copy()
        changed.iloc[cut:] = -1e6
        prefix = synth._label_rebalance_dates(panel.iloc[:cut])
        assert prefix == [t for t in synth._label_rebalance_dates(changed) if t < close.index[cut]]
    # One full holding interval and a signal are sufficient to trigger the first fill.
    close, opened = close.iloc[:step + 2], opened.iloc[:step + 2]
    runner = VectorBTBacktestRunner({"top_k_strategy": top}, slot=slot, frequency="1h")
    try:
        result = runner.run_backtest(close, close, open_df=opened)
        assert result["portfolio"].orders.records_readable.Timestamp.tolist() == [expected[1]]
    finally:
        runner.close()


@pytest.mark.parametrize("override,first", [(None, 1), ("weekly", 2), ("dates", 3)])
def test_strict_daily_runner_uses_config_unless_overridden(override, first, _intraday_order_kernels):
    from calendar_test_support import seed_calendar

    dates = pd.bdate_range("2026-01-05", periods=5)
    prices = pd.DataFrame({"000001.XSHE": 10.}, index=dates)
    top = dict(top_k=1, score_source="input_factor", enable_tday_filter=False, rebalance_freq="daily")
    with duckdb.connect(":memory:", config={"threads": 1}) as conn:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2026-01-05", "2026-01-09")
        runner = VectorBTBacktestRunner({"top_k_strategy": top}, price_db_conn=conn)
        try:
            kwargs = {}
            if override == "dates":
                kwargs["rebalance_dates"] = [dates[3]]
            elif override is not None:
                kwargs["rebalance_freq"] = override
            result = runner.run_backtest(prices, prices, open_df=prices, **kwargs)
            assert result["portfolio"].orders.records_readable.Timestamp.tolist() == [dates[first]]
        finally:
            runner.close()


@pytest.mark.parametrize("options,left,right,short_week,expected", [
    ({}, 0, 5, False, [2]),
    ({"rebalance_freq": None}, 0, 5, False, [2]),
    ({"rebalance_freq": "weekly"}, 0, 2, False, []),
    ({"rebalance_freq": "monthly"}, 0, 2, False, []),
    ({"rebalance_freq": "weekly"}, 1, 5, False, [2]),
    ({"rebalance_freq": "monthly"}, 1, 5, False, [2]),
    ({"rebalance_freq": "weekly"}, 0, 2, True, [1]),
])
def test_daily_calendar_label_order_parity(options, left, right, short_week, expected, _intraday_order_kernels):
    from calendar_test_support import seed_calendar
    from factor_synthesis.orchestration.synthesizer import FactorSynthesizer

    dates = pd.bdate_range("2026-03-02", periods=5, name="date")
    prices = pd.DataFrame({"000001.XSHE": 10.}, index=dates[left:right])
    top = dict(options, top_k=1, score_source="input_factor", enable_tday_filter=False)
    synth = object.__new__(FactorSynthesizer)
    synth.frequency = "1d"
    synth.config = {
        "stock_pool": {"use_dynamic_pools": False, "rebalance_schedule": "daily"},
        "performance_evaluation": {"top_k_strategy": top},
    }
    synth._compute_dynamic_pools_for_topk = lambda *_: {}
    with duckdb.connect(":memory:", config={"threads": 1}) as conn:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2026-03-01", "2026-03-31")
        if short_week:
            conn.execute("UPDATE trading_calendar SET is_open=false WHERE date BETWEEN '2026-03-04' AND '2026-03-06'")
        synth._get_label_slot = lambda: None
        synth._get_label_price_conn = lambda: conn
        anchors = synth._label_rebalance_dates(prices)
        assert anchors == dates[expected].tolist()
        runner = VectorBTBacktestRunner(synth.config["performance_evaluation"], price_db_conn=conn)
        try:
            result = runner.run_backtest(prices, prices, open_df=prices)
            assert "error" not in result, result
            assert result["portfolio"].orders.records_readable.Timestamp.tolist() == anchors
        finally:
            runner.close()


def test_daily_utc_grid_keeps_declared_week_anchor_after_clipping(tmp_path, _intraday_order_kernels):
    slot, _, _ = _make_24x7_hourly_slot(tmp_path, allow_short=False, symbols=("A",))
    grid = slot.calendar.bar_grid("1d")
    bars = pd.DatetimeIndex(grid.timestamp_utc, name="date")
    top = dict(top_k=1, score_source="input_factor", rebalance_freq="weekly")
    synth = _hourly_synth(slot, top)
    synth.frequency = "1d"
    synth._compute_dynamic_pools_for_topk = lambda *_: {}
    prices = pd.DataFrame({"A": 100.}, index=bars[3:])
    anchors = synth._label_rebalance_dates(prices)
    assert anchors == [bars[4]]  # Tuesday start, Wednesday remains the third session.
    runner = VectorBTBacktestRunner({"top_k_strategy": top}, slot=slot, frequency="1d")
    try:
        result = runner.run_backtest(prices, prices, open_df=prices)
        assert result["portfolio"].orders.records_readable.Timestamp.tolist() == anchors
    finally:
        runner.close()


def test_daily_calendar_selection_preserves_completed_weekly_bars(tmp_path, _intraday_order_kernels):
    slot, _, _ = _make_24x7_hourly_slot(
        tmp_path, start="2026-01-05", end="2026-02-01", allow_short=False, symbols=("A",),
    )
    bars = pd.DatetimeIndex(slot.calendar.bar_grid("1w").timestamp_utc, name="date")
    assert len(bars) == 4
    prices = pd.DataFrame({"A": 100.}, index=bars)
    top = dict(top_k=1, score_source="input_factor", rebalance_freq="weekly")
    synth = _hourly_synth(slot, top)
    synth.frequency = "1w"
    synth._compute_dynamic_pools_for_topk = lambda *_: {}
    assert synth._label_rebalance_dates(prices) == list(bars)
    runner = VectorBTBacktestRunner({"top_k_strategy": top}, slot=slot, frequency="1w")
    try:
        result = runner.run_backtest(prices, prices, open_df=prices)
        assert result["portfolio"].orders.records_readable.Timestamp.tolist() == [bars[1]]
    finally:
        runner.close()


def test_hourly_same_asset_active(tmp_path, _intraday_order_kernels):
    from factor_synthesis.vectorbt_adapter.benchmark_suite import run_benchmark_suite

    slot, prices, opened = _make_24x7_hourly_slot(tmp_path, symbols=("A",), allow_short=False)
    prices = prices.iloc[:48].copy()
    prices["A"] = 100. + np.arange(48) * .1
    opened = prices.copy()
    config = {"top_k_strategy": dict(top_k=1, holding_period=6, score_source="input_factor",
                                     rebalance_freq="bar", cost_rate=0., slippage=0.)}
    runner = VectorBTBacktestRunner(config, slot=slot, frequency="1h")
    try:
        candidate = runner.run_backtest(prices, prices, open_df=opened)
        assert candidate["portfolio"].orders.records_readable.Timestamp.iloc[0] == prices.index[6]
        report = run_benchmark_suite(
            base_config=config, price_df=prices, open_df=opened, factor_ratio_df=None, dynamic_pools={},
            candidate_result=candidate, random_seeds=0, slot=slot, frequency="1h",
        )
    finally:
        runner.close()
    active = report["benchmarks"]["candidate"]["active"]
    assert active["observations"] == 48
    assert active["tracking_error"] == active["annual_active_return_vs_pool_ew"] == 0
    assert report["assumptions"]["rebalance_frequency"] == "bar"
    assert report["assumptions"]["rebalance_dates"] == [d.isoformat() for d in prices.index[::6]]
    assert report["experiment_semantics_version"] == 3
    assert [row["date"] for row in candidate["selection_diagnostics"]["rows"]] == [
        d.isoformat() for d in prices.index[6::6]
    ]


@pytest.mark.parametrize("hours", [[], [6, 12, 18]], ids=["empty", "intraday"])
def test_hourly_benchmark_plan_replay(tmp_path, _intraday_order_kernels, hours):
    from hashlib import sha256
    from types import SimpleNamespace
    from factor_synthesis.orchestration.backtest_bridge import write_p2_benchmark_report
    from factor_synthesis.vectorbt_adapter.benchmark_suite import run_benchmark_suite

    slot, prices, opened = _make_24x7_hourly_slot(tmp_path, symbols=("A",), allow_short=False)
    prices, opened = prices.iloc[:24].rename_axis("date"), opened.iloc[:24]
    dates = [prices.index[hour] for hour in hours]
    top = dict(top_k=1, score_source="input_factor", rebalance_freq="bar", holding_period=6)
    cfg = {"top_k_strategy": top}
    runner = VectorBTBacktestRunner(cfg, slot=slot, frequency="1h")
    try:
        candidate = runner.run_backtest(prices, prices, open_df=opened, rebalance_dates=dates)
    finally:
        runner.close()
    report = run_benchmark_suite(base_config=cfg, price_df=prices, open_df=opened,
        factor_ratio_df=None, dynamic_pools={}, candidate_result=candidate,
        random_seeds=0, slot=slot, frequency="1h")
    synth = SimpleNamespace(config={"output_settings": {"diagnostics_output_dir": tmp_path}})
    path = Path(write_p2_benchmark_report(synth, report))
    top["strategy_plugin"] = {"rebalance_dates_source": dict(
        path=str(path), sha256=sha256(path.read_bytes()).hexdigest())}
    assert _hourly_synth(slot, top)._label_rebalance_dates(prices) == dates
    replay = VectorBTBacktestRunner(cfg, slot=slot, frequency="1h")
    try:
        result = replay.run_backtest(prices, prices, open_df=opened)
        assert result["rebalance_dates"] == dates
        assert result["portfolio"].orders.records_readable.Timestamp.tolist() == dates[:1]
    finally:
        replay.close()


@pytest.mark.parametrize("nth", [2, 3, 5])
def test_monthly_weekly_bar_anchor_is_prefix_invariant(tmp_path, nth, _intraday_order_kernels):
    from factor_synthesis.vectorbt_adapter.utils import weekly_bar_rebalance_dates

    slot, _, _ = _make_24x7_hourly_slot(
        tmp_path, start="2026-01-05", end="2026-02-08", allow_short=False, symbols=("A",),
    )
    bars = pd.DatetimeIndex(slot.calendar.bar_grid("1w").timestamp_utc, name="date")
    prices = pd.DataFrame({"A": 100.}, index=bars)
    top = dict(top_k=1, score_source="input_factor", rebalance_freq="monthly", nth_trading_day=nth)
    synth = _hourly_synth(slot, top)
    synth.frequency = "1w"
    synth._compute_dynamic_pools_for_topk = lambda *_: {}
    full = synth._label_rebalance_dates(prices)
    for cut in range(1, len(bars)):
        changed = prices.copy()
        changed.iloc[cut:] = -1e6
        assert synth._label_rebalance_dates(changed) == full
        assert synth._label_rebalance_dates(prices.iloc[:cut]) == [d for d in full if d < bars[cut]]
    january = bars[bars.month == 1]
    expected = [january[min(nth, len(january)) - 1]]
    if nth == 2:
        expected.append(bars[-1])
    assert full == expected
    assert synth._label_rebalance_dates(prices.iloc[1:]) == expected
    assert weekly_bar_rebalance_dates(bars[:1], "monthly", nth) == []
    runner = VectorBTBacktestRunner({"top_k_strategy": top}, slot=slot, frequency="1w")
    try:
        for panel in (prices.iloc[:1], prices.iloc[1:] if nth > 2 else prices):
            result = runner.run_backtest(panel, panel, open_df=panel)
            assert "error" not in result, result
            orders = result["portfolio"].orders.records_readable
            assert orders.Timestamp.tolist() == (expected[:1] if len(panel) > 1 else [])
    finally:
        runner.close()


def test_monthly_weekly_rth_orders(tmp_path, _intraday_order_kernels):
    from copy import copy
    from dataclasses import replace

    slot, _, _ = _make_24x7_hourly_slot(tmp_path, allow_short=False, symbols=("A",))
    cal = SessionCalendar("UTC_24X7", "2025-01-01", "2025-03-01", rth_reference_calendar="NYSE")
    feed = copy(slot.bar_feed)
    feed.calendar, feed.view = cal, "RTH"
    micro = replace(slot.microstructure, calendar=cal, view="RTH")
    slot = replace(slot, calendar=cal, bar_feed=feed, microstructure=micro)
    bars = pd.DatetimeIndex(cal.bar_grid("1w", view="RTH").timestamp_utc, name="date")
    prices = pd.DataFrame({"A": 100.0}, index=bars[bars.month == 1])
    top = dict(top_k=1, score_source="input_factor", rebalance_freq="monthly", nth_trading_day=2)
    runner = VectorBTBacktestRunner({"top_k_strategy": top}, slot=slot, frequency="1w")
    try:
        result = runner.run_backtest(prices, prices, open_df=prices)
        assert result["rebalance_dates"] == [prices.index[1]]
        assert result["portfolio"].orders.records_readable.Timestamp.tolist() == [prices.index[1]]
        missing = prices.drop(prices.index[1])
        with pytest.raises(ValueError, match="cover every market session"):
            runner.run_backtest(missing, missing, open_df=missing)
    finally:
        runner.close()


def test_monthly_weekly_rth_prefix_waits_for_friday_close():
    from factor_synthesis.vectorbt_adapter.utils import weekly_bar_rebalance_dates

    cal = SessionCalendar("UTC_24X7", "2025-01-01", "2025-01-30", rth_reference_calendar="NYSE")
    bars = pd.DatetimeIndex(cal.bar_grid("1w", view="RTH").timestamp_utc)
    assert weekly_bar_rebalance_dates(bars[:1], "monthly", 2, cal, view="RTH") == []
    assert weekly_bar_rebalance_dates(bars, "monthly", 2, cal, view="RTH") == [bars[1]]
    # The next ETH close is in February, but RTH still has a January close.
    assert weekly_bar_rebalance_dates(bars, "monthly", 5, cal, view="RTH") == []
    eth = pd.DatetimeIndex(cal.bar_grid("1w").timestamp_utc)
    assert weekly_bar_rebalance_dates(eth, "monthly", 2, cal, view=None) == [eth[1]]


def test_weekly_bar_rejects_zero_ordinal():
    from factor_synthesis.vectorbt_adapter.utils import weekly_bar_rebalance_dates

    with pytest.raises(ValueError, match="nth_trading_day"):
        weekly_bar_rebalance_dates(pd.DatetimeIndex([]), "monthly", 0)


@pytest.mark.parametrize("close, last_january", [
    ("06:00", "2026-01-31T22:00:00Z"),
    ("16:00", "2026-01-25T08:00:00Z"),
])
def test_monthly_weekly_fallback_waits_for_utc_month_grid(close, last_january):
    from factor_synthesis.vectorbt_adapter.utils import weekly_bar_rebalance_dates

    spec = {"timezone": "Asia/Shanghai", "weekdays": list(range(7)),
            "segments": [{"open": "00:00", "close": close}]}
    full = SessionCalendar("synthetic", "2025-12-29", "2026-02-08", custom_sessions=spec)
    grid = pd.DatetimeIndex(full.bar_grid("1w").timestamp_utc)
    expected = pd.Timestamp(last_january)
    assert weekly_bar_rebalance_dates(grid[grid.month == 1], "monthly", 5, full) == [expected]
    for end in ("2026-01-25", "2026-01-31"):
        short = SessionCalendar("synthetic", "2025-12-29", end, custom_sessions=spec)
        prefix = pd.DatetimeIndex(short.bar_grid("1w").timestamp_utc)
        prefix_expected = [expected] if expected in prefix else []
        for calendar in (full, short):
            assert weekly_bar_rebalance_dates(prefix, "monthly", 5, calendar) == prefix_expected


@pytest.mark.parametrize("start,nth,expected", [
    ("2026-11-02", 5, []),
    ("2026-11-02", 2, ["2026-11-13 20:30Z"]),
    ("2026-09-28", 5, ["2026-10-30 19:30Z"]),
    ("2026-09-28", 6, ["2026-10-30 19:30Z"]),
])
def test_weekly_monthly_prefix_ignores_uncovered_early_close(start, nth, expected):
    from factor_synthesis.vectorbt_adapter.utils import weekly_bar_rebalance_dates

    cal = SessionCalendar("NYSE", start, "2026-11-20", daily_anchor="15:30")
    bars = pd.DatetimeIndex(cal.bar_grid("1w").timestamp_utc)
    assert (bars.month == 11).sum() == 3
    assert weekly_bar_rebalance_dates(bars, "monthly", nth, cal) == list(map(pd.Timestamp, expected))
