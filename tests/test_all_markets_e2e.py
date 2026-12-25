"""Full-matrix synthetic E2E regression for 8 core markets, 3 fail-closed reservations, and I1-I7 (NERE-3176)."""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import asdict
from datetime import date
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from backtest_and_analysis.execution_record import analyze_drop_top_k, compute_delta_sharpe
from backtest_and_analysis.execution_record.metrics import compute_record_metrics
from factor_synthesis.strategy_bundle import (
    BundleArtifactRef,
    StrategyBundle,
    StrategyFactorSpec,
    sha256_file,
    write_strategy_bundle,
)
from factor_synthesis.vectorbt_adapter.equity_runner import extract_results, write_execution_record_artifact
from factor_synthesis.vectorbt_adapter.backtest_runner import VectorBTBacktestRunner
from factor_synthesis.vectorbt_adapter.futures.simulator import simulate_futures_contract_portfolio
from factor_synthesis.vectorbt_adapter.futures.types import FuturesExecutionConfig
from slots.jq_ashare_local import build_jq_ashare_local
from slots.jq_ashare_local.microstructure import AShareMicrostructure
from targets.signal_export import SignalExportTarget
from tools.agent_harness import runner as harness_runner
from tools.agent_harness.handlers import _backtest_config as bt_cfg, _backtest_diagnostics as bt_diag, backtest as bt_handler
from tools.agent_harness.handlers.backtest_batch import (
    DEFAULT_CAPITAL_TIERS,
    _extract_min_notional_rejects,
    run_capital_batch,
)
from tools.backtest_backends import BacktestBackendError, ImportVerificationOptions, export_backtest_snapshot, import_execution_record
from tools.backtest_backends.crypto_perp_native import CryptoPerpConfig, run_crypto_perp_backtest
from tools.backtest_backends.importer import ContractSpecRecord, ImportCheckId, load_contract_specs
from tools.backtest_backends.nautilus.adapter import NautilusBackendAdapter
from tools.dashboard import portfolio_adapter as dash_pa
from utils.bars.catalog import CatalogEntry, register_entry
from utils.bars.metadata import validate_instrument_metadata
from utils.contracts.execution_record import (
    BackendId,
    RetiredExecutionRecordError,
    TABLE_SCHEMAS,
    empty_cashflows_table,
    read_execution_record,
    write_execution_record,
)
from utils.contracts.execution_rules import (
    fee,
    limit_prices,
    load_execution_rules,
    order_rejected,
    parse_execution_rules,
)
from utils.market_db import MarketDbProfile, init_market_db, load_market_db_profile_yaml
from utils.price_adjustment import (
    ExecutionView,
    PriceScale,
    PriceScaleError,
    SignalView,
    adjust_prices_by_factor,
    adjust_signal_grid_prices,
    tag_price_scale,
)
from utils.session_calendar import SessionCalendar, calendar_annual_sessions
from utils.slots.contracts import ExecutionProfile, InstrumentSpec, quantize_order_qty
from utils.time_axis import Frequency

ROOT = Path(__file__).resolve().parents[1]
MARKETS_DIR = ROOT / "config" / "markets"
_CFG_SHA = "e" * 64


def _ts(iso: str) -> pd.Timestamp:
    return pd.Timestamp(iso, tz="UTC")


def _empty_tbl(name: str) -> pa.Table:
    schema = TABLE_SCHEMAS[name]
    return pa.table({f.name: pa.array([], type=f.type) for f in schema}, schema=schema)


def _write_bundle(dst: Path, *, slot_id: str, cal_hash: str, frequency: str, start: str, end: str) -> Any:
    del end
    dst.mkdir(parents=True, exist_ok=True)
    src_dir = dst.parent / f"{dst.name}_src"
    src_dir.mkdir(parents=True, exist_ok=True)
    weights = src_dir / "weights.json"
    weights.write_text(
        '{"index":{"models":[{"train_end":"2026-03-01","weights":{"syn_alpha":1.0},"feature_names":["syn_alpha"]}]},"metadata":{"method":"weighted_sum"}}\n',
        encoding="utf-8",
    )
    ret = src_dir / "returns.csv"
    ret.write_text(f"date,net_return\n{start},0.001\n", encoding="utf-8")
    nav = src_dir / "nav.csv"
    nav.write_text(f"date,nav\n{start},1.001\n", encoding="utf-8")
    exec_res = src_dir / "execution_result.json"
    exec_res.write_text(
        json.dumps({
            "schema_version": "execution_result.v1", "command": "factor-synthesis",
            "run_id": "r1", "execution_id": "e1", "config_sha256": _CFG_SHA,
            "execution": {"expected": 1, "completed": 1, "failed": 0, "errors": [], "status": "succeeded"},
            "metrics": {}, "artifacts": [],
        }) + "\n",
        encoding="utf-8",
    )
    ep = ExecutionProfile("open", "open", 1, 0, "decimal", "endpoints_only", "cross_session", allow_short=True)
    bundle = StrategyBundle(
        slot_id=slot_id,
        slot_config_hash="f" * 64,
        calendar_hash=cal_hash,
        slot_data_fingerprint={"snapshot": slot_id},
        frequency=frequency,
        factors=(StrategyFactorSpec("syn_alpha", "a" * 64, frequency),),
        synthesis_method="weighted_sum",
        model_artifacts=(BundleArtifactRef("models/weights.json", sha256_file(weights), "model_bundle", weights.stat().st_size),),
        preprocessing_params={"preprocess": {"syn_alpha": "zscore"}},
        random_seed=42,
        rebalance_config={"rebalance_freq": "daily", "selection_mode": "top_k", "top_k": 3},
        execution_profile=asdict(ep),
        universe_filter={"use_dynamic_pools": False},
        allow_short=True,
        benchmark_instrument=None,
        performance_summary={"annual_return": 0.1, "sharpe_ratio": 1.0, "max_drawdown": -0.05, "annual_turnover": 1.0},
        backtest_returns=BundleArtifactRef("backtest/returns.csv", sha256_file(ret), "backtest_returns", ret.stat().st_size),
        execution_result_ref="provenance/execution_result.json",
        execution_result_sha256=sha256_file(exec_res),
        backtest_nav=BundleArtifactRef("backtest/nav.csv", sha256_file(nav), "backtest_nav", nav.stat().st_size),
    )
    write_strategy_bundle(
        bundle,
        dst,
        source_files={
            "models/weights.json": weights,
            "backtest/returns.csv": ret,
            "backtest/nav.csv": nav,
            "provenance/execution_result.json": exec_res,
        },
    )
    return bundle


def _make_stub_slot(
    *,
    slot_id: str,
    cal: SessionCalendar,
    profile: MarketDbProfile,
    specs: Mapping[str, InstrumentSpec],
    frequency: str = "4h",
    view: str = "ETH",
) -> Any:
    return SimpleNamespace(
        slot_id=slot_id,
        slot_config_hash="f" * 64,
        adjustment_policy="none",
        calendar=cal,
        market_db_profile=profile,
        bar_feed=SimpleNamespace(view=view, frequency=Frequency.parse(frequency)),
        universe=SimpleNamespace(instrument_spec=lambda cid: specs[cid]),
    )


def _export_pack_and_snapshot(
    root: Path,
    *,
    profile: MarketDbProfile,
    cal: SessionCalendar,
    bars_df: pd.DataFrame,
    meta_rows: list[dict[str, Any]],
    signal_rows: list[dict[str, Any]],
    specs: Mapping[str, InstrumentSpec],
    slot_id: str,
    frequency: str,
    start: str,
    end: str,
    view: str = "ETH",
    aux_tables: Mapping[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    db_path = root / "market.duckdb"
    init_market_db(db_path, profile)
    with duckdb.connect(str(db_path)) as conn:
        conn.register("_bars_df", bars_df)
        conn.execute("CREATE TABLE main.market_bars AS SELECT * FROM _bars_df")
        conn.unregister("_bars_df")
        register_entry(conn, CatalogEntry(frequency, "market_bars", calendar_hash=cal.calendar_hash))
        meta_df = pd.DataFrame(meta_rows)
        conn.register("_meta_df", meta_df)
        conn.execute("CREATE TABLE main.instrument_metadata AS SELECT * FROM _meta_df")
        conn.unregister("_meta_df")
        loaded_specs = load_contract_specs(sorted(specs), conn=conn)

    slot = _make_stub_slot(slot_id=slot_id, cal=cal, profile=profile, specs=specs, frequency=frequency, view=view)
    bundle_dir = root / "bundle"
    _write_bundle(bundle_dir, slot_id=slot_id, cal_hash=cal.calendar_hash, frequency=frequency, start=start, end=end)
    pack_dir = root / "signal_pack"
    exp = SignalExportTarget().export(
        bundle_dir, pack_dir, target_positions=pd.DataFrame(signal_rows), market_db=db_path, slot=slot,
    )
    snap = export_backtest_snapshot(
        pack_dir,
        root / "snapshot_run",
        slot=slot,
        market_db=profile.db_id,
        data_bindings={"market_dbs": {profile.db_id: str(db_path)}},
        start_date=start,
        end_date=end,
        aux_tables=dict(aux_tables) if aux_tables else None,
    )
    sig_sha = next(e.sha256 for e in exp.artifacts if e.path == "target_positions.parquet")
    return {
        "db_path": db_path,
        "profile": profile,
        "cal": cal,
        "slot": slot,
        "pack_dir": pack_dir,
        "snap": snap,
        "specs": specs,
        "loaded_specs": loaded_specs,
        "bundle_hash": snap.manifest.pit_metadata["signal_bundle_hash"],
        "sig_sha": sig_sha,
        "bindings": {"market_dbs": {profile.db_id: str(db_path)}},
    }


def _perp_bars_and_marks(
    cids: list[str],
    sessions: list[str],
    *,
    hours: tuple[int, ...] = (0, 4, 8, 12, 16, 20),
    price_fn: Any,
    mark_fn: Any | None = None,
    freq: str = "4h",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    step_h = 24 // len(hours)
    bar_rows: list[dict[str, Any]] = []
    mark_rows: list[dict[str, Any]] = []
    for s_idx, sess in enumerate(sessions):
        for h_idx, h in enumerate(hours):
            ts_start = _ts(f"{sess}T{h:02d}:00:00Z")
            ts_end = ts_start + pd.Timedelta(hours=step_h)
            for cid in cids:
                o, hi, lo, c = price_fn(cid, s_idx, h_idx, sess, h)
                bar_rows.append({
                    "instrument_id": cid, "timestamp_utc": ts_start, "end_utc": ts_end,
                    "frequency": freq, "open": o, "high": hi, "low": lo, "close": c, "volume": 1000.0,
                })
                mo, mhi, mlo, mc = mark_fn(cid, s_idx, h_idx, sess, h) if mark_fn else (o, hi, lo, c)
                mark_rows.append({
                    "instrument_id": cid, "timestamp_utc": ts_start, "end_utc": ts_end,
                    "available_at_utc": ts_end, "mark_open": mo, "mark_high": mhi, "mark_low": mlo, "mark_close": mc,
                })
    return pd.DataFrame(bar_rows), pd.DataFrame(mark_rows)


def _build_roll_slot(
    dates: pd.DatetimeIndex,
    *,
    root_sym: str,
    old_cid: str,
    new_cid: str,
    currency: str,
    cal_id: str,
    multiplier: float,
    delta: float,
    roll_idx: int = 3,
) -> tuple[Any, SessionCalendar, pd.DataFrame]:
    str_dates = [d.strftime("%Y-%m-%d") for d in dates]
    cal = SessionCalendar.from_verified_sessions(str_dates, str_dates[0], str_dates[-1], calendar_id=cal_id)
    ts_utc = pd.to_datetime(cal.bar_grid("1d", str_dates[0], str_dates[-1])["timestamp_utc"], utc=True).tolist()
    base = np.array([3000.0 + 12.0 * i for i in range(len(dates))], dtype=float)
    new_close = base + float(delta)
    rows = []
    for i, (sid, ts) in enumerate(zip(str_dates, ts_utc)):
        cid = old_cid if i < roll_idx else new_cid
        px = base[i] if i < roll_idx else new_close[i]
        rows.append({
            "timestamp_utc": ts, "session_id": sid, "instrument_id": root_sym,
            "concrete_instrument_id": cid, "open": px, "close": px,
        })
        if i == roll_idx:
            rows.append({
                "timestamp_utc": ts, "session_id": sid, "instrument_id": old_cid,
                "concrete_instrument_id": old_cid, "open": base[i], "close": base[i],
            })
    bars_df = pd.DataFrame(rows)
    roll_date_str = str_dates[roll_idx]
    slot = SimpleNamespace(
        slot_id=f"synthetic_{root_sym.lower()}_futures",
        calendar=cal,
        bar_feed=SimpleNamespace(
            frequency="1d",
            options={},
            read_execution_bars=lambda insts, frequency="1d", *, start_utc=None, end_utc=None, **_kw: bars_df.loc[
                bars_df["instrument_id"].isin({str(x) for x in insts})
                | bars_df["concrete_instrument_id"].isin({str(x) for x in insts})
            ].copy(),
        ),
        universe=SimpleNamespace(
            resolve_active_contract=lambda inst, *, as_of_utc, session_date=None: (
                old_cid if str(session_date or pd.Timestamp(as_of_utc).strftime("%Y-%m-%d"))[:10] < roll_date_str else new_cid
            ),
            instrument_spec=lambda cid: InstrumentSpec(
                cid, "futures", currency, contract_multiplier=multiplier, lot_size=1,
                expiry_date=date(2026, 12, 31), instrument_kind="dated_futures", product_root=root_sym,
            ),
        ),
        microstructure=SimpleNamespace(
            execution_profile=ExecutionProfile("open", "open", 0, 0, "decimal", "endpoints_only", "cross_session"),
            has_explicit_fees=False,
            is_tradable=lambda **_kw: True,
            tradability_mask=lambda grid, **_kw: pd.Series(True, index=range(len(grid)), dtype=bool),
        ),
    )
    return slot, cal, pd.DataFrame({root_sym: np.where(np.arange(len(dates)) < roll_idx, base, new_close)}, index=dates)


@pytest.fixture(scope="module")
def _cals() -> dict[str, SessionCalendar]:
    return {
        "xshg": SessionCalendar("XSHG", "2026-03-02", "2026-03-13"),
        "xnys": SessionCalendar("XNYS", "2026-03-02", "2026-03-13"),
        "cme": SessionCalendar("CMEGlobex_Equity", "2026-03-02", "2026-03-13"),
        "utc": SessionCalendar("UTC_24X7", "2026-03-09", "2026-03-18"),
    }


# ---------------------------------------------------------------------------
# Group A: Core Markets #1 (A-Share) & #2 (US Equity ETF) + C4 (I4) + C7 (I7)
# ---------------------------------------------------------------------------


def test_core_market_1_cn_equity_ashare_rules_dividend_split_and_i4_reentry(
    tmp_path: Path, _cals: dict[str, SessionCalendar]
) -> None:
    """Core #1 + C4 (I4) + C6 (I6): A-share T+1, limits, ST, halt/re-entry, stamp duty, PIT dividend & split."""
    cal = _cals["xshg"]
    profile = load_market_db_profile_yaml(MARKETS_DIR / "cn_equity" / "database.yaml")
    days = [d.strftime("%Y-%m-%d") for d in cal.sessions("2026-03-02", "2026-03-09")]  # 6 sessions
    assert len(days) == 6
    s_norm, s_st, s_halt = "000001.XSHE", "600001.XSHG", "600002.XSHG"

    # 1. Real AShareMicrostructure rules: T+1, limit-up buy block, limit-down sell block, ST, halt + re-entry (I4).
    db_micro = tmp_path / "ashare_micro.duckdb"
    with duckdb.connect(str(db_micro)) as conn:
        conn.execute(
            "CREATE TABLE price_data_daily (date DATE, stock_code VARCHAR, open DOUBLE, high DOUBLE, low DOUBLE, "
            "close DOUBLE, volume DOUBLE, factor DOUBLE, high_limit DOUBLE, low_limit DOUBLE, paused BOOLEAN)"
        )
        conn.execute("CREATE TABLE historical_st_daily (date DATE, stock_code VARCHAR, is_st BOOLEAN)")
        rows = [
            # Normal stock: day0 normal, day1 limit-up, day2 normal, day3 limit-down, day4-5 normal (2-for-1 split day4).
            (days[0], s_norm, 20.0, 20.5, 19.5, 20.0, 1e5, 1.0, 22.0, 18.0, False),
            (days[1], s_norm, 22.0, 22.0, 21.0, 22.0, 1e5, 1.0, 22.0, 18.0, False),  # hit high_limit
            (days[2], s_norm, 21.0, 21.5, 20.5, 21.0, 1e5, 1.0, 24.2, 19.8, False),
            (days[3], s_norm, 18.9, 19.5, 18.9, 18.9, 1e5, 1.0, 23.1, 18.9, False),  # hit low_limit
            (days[4], s_norm, 10.0, 10.2, 9.8, 10.0, 2e5, 2.0, 11.0, 9.0, False),    # 2-for-1 split (factor=2.0)
            (days[5], s_norm, 10.5, 10.6, 10.2, 10.5, 2e5, 2.0, 11.0, 9.0, False),
            # ST stock: ST on days[0..2], lifted on days[3..5].
            *[(d, s_st, 10.0, 10.2, 9.8, 10.0, 1e5, 1.0, 10.5, 9.5, False) for d in days],
            # Halted stock (I4): active days[0..1], paused days[2..3], re-enters days[4..5].
            *[(d, s_halt, 15.0, 15.3, 14.7, 15.0, 0.0 if i in (2, 3) else 1e5, 1.0, 16.5, 13.5, i in (2, 3))
              for i, d in enumerate(days)],
        ]
        conn.executemany("INSERT INTO price_data_daily VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
        conn.executemany(
            "INSERT INTO historical_st_daily VALUES (?,?,?)",
            [(d, s_st, i < 3) for i, d in enumerate(days)],
        )
        micro = AShareMicrostructure(conn, cal, commission_bps=3.0, sell_tax_bps=10.0)
        assert micro.execution_profile.sell_tax_bps == 10.0
        assert micro.execution_profile.commission_bps == 3.0

        # T+1, limit-up buy block, limit-down sell block on RAW ExecutionView; SignalView rejected fail-closed.
        raw_grid = pd.DataFrame({
            "session_id": [days[0], days[0], days[1], days[2], days[3]],
            "side": ["buy", "sell", "buy", "sell", "sell"],
            "entry_session_id": pd.array([pd.NA, days[0], pd.NA, days[0], days[0]], dtype="string"),
            "close": [20.0, 20.0, 22.0, 21.0, 18.9],
        })
        tag_price_scale(raw_grid, PriceScale.RAW)
        mask = micro.tradability_mask(ExecutionView.from_frame(raw_grid), instrument_id=s_norm)
        assert mask.tolist() == [True, False, False, True, False]  # T+1 blocks day0 sell; limits block day1 buy & day3 sell
        with pytest.raises(PriceScaleError):
            micro.tradability_mask(SignalView(raw_grid.copy(), PriceScale.BACKWARD_PIT), instrument_id=s_norm)

        # I4: ST & halt/re-entry mask blocks out-of-universe/halted bars and restores cleanly on re-entry.
        tbl = micro.daily_tradability_table(days, [s_norm, s_st, s_halt], execution_price_field="close")
        assert tbl is not None
        assert tbl["buy_ok"][:, 1].tolist() == [False, False, False, True, True, True]  # ST blocked then restored
        assert tbl["buy_ok"][:, 2].tolist() == [True, True, False, False, True, True]   # halted blocked then re-entered
        assert tbl["sell_ok"][:, 2].tolist() == [True, True, False, False, True, True]

        # Scheme A1 contract (a): PIT 2-for-1 split adjustment preserves continuous BACKWARD_PIT close,
        # conserved notional, and (kP, V/k) signal->weight invariance (raw share-doubling without fill is
        # outside Scheme A1 vectorbt/importer scope).
        split_df = pd.DataFrame({
            "instrument_id": [s_norm] * 3,
            "timestamp_utc": [cal.session_on(d, "ETH").segments[-1][1] for d in days[3:6]],
            "close": [20.0, 10.0, 10.5],
            "volume": [100_000.0, 200_000.0, 200_000.0],
            "factor": [1.0, 2.0, 2.0],
        })
        adj_fwd = adjust_prices_by_factor(split_df.copy())
        assert adj_fwd["close"].tolist() == pytest.approx([20.0, 20.0, 21.0])
        assert (adj_fwd["close"] * adj_fwd["volume"]).tolist() == pytest.approx(
            (split_df["close"] * split_df["volume"]).tolist()
        )
        adj_pit = adjust_signal_grid_prices(split_df.copy())
        assert adj_pit["close"].tolist() == pytest.approx([10.0, 10.0, 10.5])
        assert adj_pit["volume"].tolist() == pytest.approx([200_000.0, 200_000.0, 200_000.0])
        scaled_split = split_df.copy()
        scaled_split["close"] = scaled_split["close"] * 2.0
        scaled_split["volume"] = scaled_split["volume"] / 2.0
        scaled_pit = adjust_signal_grid_prices(scaled_split)
        assert (scaled_pit["close"] / scaled_pit["close"].iloc[0]).tolist() == pytest.approx(
            (adj_pit["close"] / adj_pit["close"].iloc[0]).tolist()
        )
        assert (scaled_pit["close"] * scaled_pit["volume"]).tolist() == pytest.approx(
            (adj_pit["close"] * adj_pit["volume"]).tolist()
        )
        # I4 delisting lifecycle contract: InstrumentSpec enforces delisting_date >= listing_date and tracks delist boundary.
        delisted_spec = InstrumentSpec(
            s_halt, "equity", "CNY", qty_step=100.0, listing_date=date(2020, 1, 2), delisting_date=date(2026, 3, 6),
        )
        assert delisted_spec.delisting_date == date(2026, 3, 6)
        with pytest.raises(ValueError, match="delisting_date"):
            InstrumentSpec(s_halt, "equity", "CNY", listing_date=date(2026, 3, 6), delisting_date=date(2026, 3, 2))

    # 2. Real end-to-end VectorBT A-share multi-stock replay (limit-up/down, ST, halt/re-entry, asymmetric stamp duty)
    #    exporting a real 5-table execution_record.v2 via build_jq_ashare_local + write_execution_record_artifact.
    vbt_days = [d.strftime("%Y-%m-%d") for d in cal.sessions("2026-03-02", "2026-03-11")]  # 8 XSHG sessions
    assert len(vbt_days) == 8
    vbt_idx = pd.DatetimeIndex(vbt_days)
    s_ref = "000002.XSHE"
    vbt_stocks = [s_norm, s_st, s_halt, s_ref]
    vbt_db = tmp_path / "ashare_vbt_e2e.duckdb"
    init_market_db(vbt_db, profile)
    with duckdb.connect(str(vbt_db)) as conn:
        conn.execute(
            "CREATE TABLE price_data_daily ("
            "stock_code VARCHAR, date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, "
            "volume DOUBLE, money DOUBLE, factor DOUBLE, high_limit DOUBLE, low_limit DOUBLE, paused INTEGER)"
        )
        conn.execute("CREATE TABLE historical_st_daily (stock_code VARCHAR, date DATE, is_st BOOLEAN)")
        px_open: dict[str, list[float]] = {s: [] for s in vbt_stocks}
        px_close: dict[str, list[float]] = {s: [] for s in vbt_stocks}
        for i, d_str in enumerate(vbt_days):
            # s_norm: limit-up on d1 (buy blocked), normal on d2 (bought), limit-down on d3 (sell blocked), normal d4 (sold).
            if i == 1:
                o_n, c_n, hi_n, lo_n = 22.0, 22.0, 22.0, 18.0
            elif i == 3:
                o_n, c_n, hi_n, lo_n = 18.0, 18.0, 22.0, 18.0
            else:
                o_n, c_n, hi_n, lo_n = 20.0, 20.0, 22.0, 18.0
            # s_st: ST on d0..d3 (buy blocked), un-ST on d4..d7 (re-enters d5).
            # s_halt: halted on d3..d4 (buy blocked), unpaused d5..d7 (re-enters d6).
            halt_flag = 1 if i in (3, 4) else 0
            stock_rows = [
                (s_norm, d_str, o_n, hi_n, lo_n, c_n, 1e5, 2e6, 1.0, hi_n, lo_n, 0),
                (s_st, d_str, 10.0, 10.5, 9.5, 10.0, 1e5, 1e6, 1.0, 10.5, 9.5, 0),
                (s_halt, d_str, 15.0, 16.5, 13.5, 15.0, 0.0 if halt_flag else 1e5, 0.0 if halt_flag else 1.5e6, 1.0, 16.5, 13.5, halt_flag),
                (s_ref, d_str, 12.0, 13.2, 10.8, 12.0, 1e5, 1.2e6, 1.0, 13.2, 10.8, 0),
            ]
            conn.executemany("INSERT INTO price_data_daily VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", stock_rows)
            for s, _, o_v, _, _, c_v, *_ in stock_rows:
                px_open[s].append(o_v)
                px_close[s].append(c_v)
            if i < 4:
                conn.execute("INSERT INTO historical_st_daily VALUES (?, ?, true)", [s_st, d_str])

    open_df = pd.DataFrame(px_open, index=vbt_idx)
    close_df = pd.DataFrame(px_close, index=vbt_idx)
    # Signal at d_{i-1} drives target portfolio at d_i (top_k=1, holding_period=1):
    # d0->d1: want s_norm (limit-up blocked -> buys s_ref)
    # d1->d2: want s_norm (normal -> sells s_ref @15bps, buys s_norm @5bps)
    # d2->d3: want s_st (ST blocked), rotate out of s_norm (limit-down blocks sell -> holds s_norm!)
    # d3->d4: want s_halt (halted blocked -> sells s_norm @15bps, buys s_ref @5bps)
    # d4->d5: want s_st (un-ST re-entry -> sells s_ref @15bps, buys s_st @5bps)
    # d5->d6: want s_halt (unpaused re-entry -> sells s_st @15bps, buys s_halt @5bps)
    # d6->d7: want s_ref (sells s_halt @15bps, buys s_ref @5bps)
    scores_df = pd.DataFrame(
        [
            [10.0, 0.0, 0.0, 1.0],   # d0 -> d1
            [10.0, 0.0, 0.0, 1.0],   # d1 -> d2
            [0.0, 10.0, 0.0, 5.0],   # d2 -> d3
            [0.0, 0.0, 10.0, 1.0],   # d3 -> d4
            [0.0, 10.0, 0.0, 1.0],   # d4 -> d5
            [0.0, 0.0, 10.0, 1.0],   # d5 -> d6
            [0.0, 0.0, 1.0, 10.0],   # d6 -> d7
            [0.0, 0.0, 1.0, 10.0],   # d7
        ],
        index=vbt_idx,
        columns=vbt_stocks,
    )
    conn_ro = duckdb.connect(str(vbt_db), read_only=True)
    try:
        vbt_slot = build_jq_ashare_local(
            conn_ro, start=vbt_days[0], end=vbt_days[-1], commission_bps=5.0, sell_tax_bps=10.0
        )
        vbt_runner = VectorBTBacktestRunner(
            {
                "top_k_strategy": {
                    "top_k": 1,
                    "holding_period": 1,
                    "score_source": "input_factor",
                    "enable_tday_filter": True,
                },
                "calendar_filters": {"skip_months": []},
            },
            slot=vbt_slot,
            return_series_output_dir=str(tmp_path / "vbt_ashare_out"),
            return_series_trial_id="cn_ashare_e2e",
        )
        try:
            vbt_res = vbt_runner.run_backtest(
                scores_df, close_df, open_df=open_df, rebalance_dates=list(vbt_idx[1:])
            )
            vbt_rec_dir, _ = write_execution_record_artifact(
                vbt_runner, vbt_res["portfolio"], output_record_dir=tmp_path / "vbt_ashare_rec"
            )
        finally:
            vbt_runner.close()
    finally:
        conn_ro.close()

    assert vbt_rec_dir is not None
    vbt_rec = read_execution_record(vbt_rec_dir)
    assert vbt_rec.cashflows.num_rows == 0  # Scheme A1: VectorBT exports valid 5-table v2 with empty cashflows
    vbt_pm = compute_record_metrics(vbt_rec, book=100_000.0, capital_base=100_000.0, session_calendar=cal)
    assert vbt_pm.annual_trading_days == 252.0

    fills_pdf = vbt_rec.fills.to_pandas()
    fills_pdf["session_date"] = pd.to_datetime(fills_pdf["timestamp_utc"], utc=True).dt.tz_convert("Asia/Shanghai").dt.strftime("%Y-%m-%d")
    fills_pdf["side_u"] = fills_pdf["side"].astype(str).str.upper()
    pos_pdf = vbt_rec.daily_positions.to_pandas()
    pos_map = {(r.session_date, r.instrument_id): float(r.qty) for r in pos_pdf.itertuples(index=False)}

    # (a) Limit-up on d1 blocks s_norm buy; limit-down on d3 blocks s_norm sell & preserves exact d2 position!
    assert fills_pdf[(fills_pdf["instrument_id"] == s_norm) & (fills_pdf["session_date"] == vbt_days[1])].empty
    assert not fills_pdf[(fills_pdf["instrument_id"] == s_norm) & (fills_pdf["session_date"] == vbt_days[2]) & (fills_pdf["side_u"] == "BUY")].empty
    assert fills_pdf[(fills_pdf["instrument_id"] == s_norm) & (fills_pdf["session_date"] == vbt_days[3])].empty
    assert pos_map[(vbt_days[2], s_norm)] > 0.0
    assert pos_map[(vbt_days[3], s_norm)] == pytest.approx(pos_map[(vbt_days[2], s_norm)])
    assert not fills_pdf[(fills_pdf["instrument_id"] == s_norm) & (fills_pdf["session_date"] == vbt_days[4]) & (fills_pdf["side_u"] == "SELL")].empty

    # (b) ST (d0..d3) & halt (d3..d4) produce zero ghost fills while blocked, then re-enter cleanly (I4)!
    assert fills_pdf[(fills_pdf["instrument_id"] == s_st) & (fills_pdf["session_date"].isin(vbt_days[:4]))].empty
    assert not fills_pdf[(fills_pdf["instrument_id"] == s_st) & (fills_pdf["session_date"] == vbt_days[5]) & (fills_pdf["side_u"] == "BUY")].empty
    assert fills_pdf[(fills_pdf["instrument_id"] == s_halt) & (fills_pdf["session_date"].isin(vbt_days[3:5]))].empty
    assert not fills_pdf[(fills_pdf["instrument_id"] == s_halt) & (fills_pdf["session_date"] == vbt_days[6]) & (fills_pdf["side_u"] == "BUY")].empty

    # (c) Strict I6 position continuity across every stock & session: qty[t] == qty[t-1] + net_fills[t].
    for stock in vbt_stocks:
        prev_q = 0.0
        for d_str in vbt_days:
            sub_f = fills_pdf[(fills_pdf["instrument_id"] == stock) & (fills_pdf["session_date"] == d_str)]
            delta = float(sum(r.qty if r.side_u == "BUY" else -r.qty for r in sub_f.itertuples(index=False)))
            cur_q = pos_map.get((d_str, stock), 0.0)
            assert cur_q == pytest.approx(prev_q + delta, abs=1e-6)
            prev_q = cur_q

    # (d) Real exported fills["fee"] & costs["commission"] reflect asymmetric buy (5bps) vs sell (15bps incl. 10bps stamp duty).
    buys_f = fills_pdf[fills_pdf["side_u"] == "BUY"]
    sells_f = fills_pdf[fills_pdf["side_u"] == "SELL"]
    assert not buys_f.empty and not sells_f.empty
    np.testing.assert_allclose(buys_f["fee"].to_numpy(float), (buys_f["qty"] * buys_f["price"]).to_numpy(float) * 0.0005, rtol=0, atol=1e-6)
    np.testing.assert_allclose(sells_f["fee"].to_numpy(float), (sells_f["qty"] * sells_f["price"]).to_numpy(float) * 0.0015, rtol=0, atol=1e-6)
    costs_pdf = vbt_rec.costs.to_pandas().set_index("session_date")
    fee_by_day = fills_pdf.groupby("session_date")["fee"].sum().reindex(vbt_days, fill_value=0.0)
    np.testing.assert_allclose(costs_pdf.reindex(vbt_days)["commission"].to_numpy(float), fee_by_day.to_numpy(float), rtol=0, atol=1e-6)

    # 3. Scheme A1 contract (b): External execution_record.v2 cashflows(kind="dividend") + stamp duty + pit_events -> importer.
    grid = cal.bar_grid("1d", days[0], days[2], view="ETH", bucket_strategy="session")
    bar_rows = []
    px_map = {days[0]: (20.0, 20.4, 19.8, 20.0), days[1]: (20.2, 21.2, 20.0, 21.0), days[2]: (21.0, 22.0, 20.8, 21.5)}
    for sess, ts_end in zip(grid["session_id"].astype(str), pd.to_datetime(grid["timestamp_utc"], utc=True)):
        seg_start = pd.Timestamp(cal.session_on(sess, "ETH").segments[0][0]).tz_convert("UTC")
        o, hi, lo, c = px_map[sess]
        bar_rows.append({
            "instrument_id": s_norm, "timestamp_utc": seg_start, "end_utc": ts_end,
            "frequency": "1d", "open": o, "high": hi, "low": lo, "close": c, "volume": 100_000.0,
        })
    bars_df = pd.DataFrame(bar_rows)
    specs = {s_norm: InstrumentSpec(s_norm, "equity", "CNY", qty_step=100.0, contract_multiplier=1.0, venue="XSHE")}
    meta_rows = [{
        "instrument_id": s_norm, "exchange": "XSHE", "asset_class": "equity", "calendar_id": "XSHG",
        "timezone": "Asia/Shanghai", "point_value": 1.0, "qty_step": 100.0, "min_qty": 100.0, "instrument_kind": "spot",
    }]
    pit_df = pd.DataFrame([{
        "instrument_id": s_norm, "event_type": "dividend",
        "event_ts_utc": pd.Timestamp(cal.session_on(days[1], "ETH").segments[0][0]).tz_convert("UTC"),
        "available_at_utc": pd.Timestamp(cal.session_on(days[0], "ETH").segments[-1][1]).tz_convert("UTC"),
        "cash_dividend_per_share": 0.5,
    }])
    # Buy 1000 shares @ 20.0 on day0 (weight 0.2 of 100k, comm 3bps), collect 500 CNY dividend on day1, sell day2 (comm+stamp 13bps).
    init_cap = 100_000.0
    t0 = pd.Timestamp(cal.session_on(days[0], "ETH").segments[0][0]).tz_convert("UTC")
    t1 = pd.Timestamp(cal.session_on(days[1], "ETH").segments[0][0]).tz_convert("UTC")
    t2 = pd.Timestamp(cal.session_on(days[2], "ETH").segments[0][0]).tz_convert("UTC")
    sig_rows = [
        {"timestamp_utc": t0, "session_id": days[0], "instrument_id": s_norm, "target_weight": 0.2},
        {"timestamp_utc": t1, "session_id": days[1], "instrument_id": s_norm, "target_weight": 0.2},
        {"timestamp_utc": t2, "session_id": days[2], "instrument_id": s_norm, "target_weight": 0.0},
    ]
    env = _export_pack_and_snapshot(
        tmp_path / "cn_eq", profile=profile, cal=cal, bars_df=bars_df, meta_rows=meta_rows,
        signal_rows=sig_rows, specs=specs, slot_id="cn_equity_syn", frequency="1d",
        start=days[0], end=days[2], aux_tables={"pit_events": pit_df},
    )
    buy_fee = 1000.0 * 20.0 * 0.0003  # 6.0 CNY commission
    sell_fee = 1000.0 * 21.0 * (0.0003 + 0.0010)  # 27.3 CNY commission + 10bps stamp duty
    div_amt = 1000.0 * 0.5  # +500.0 CNY dividend
    pnl0 = -buy_fee
    pnl1 = 1000.0 * (21.0 - 20.0) + div_amt
    pnl2 = -sell_fee
    eq0, eq1, eq2 = init_cap + pnl0, init_cap + pnl0 + pnl1, init_cap + pnl0 + pnl1 + pnl2
    rec_dir = write_execution_record(
        tmp_path / "cn_eq_rec",
        fills=pa.Table.from_pylist([
            {"fill_id": "f1", "timestamp_utc": t0, "instrument_id": s_norm, "side": "BUY", "qty": 1000.0, "price": 20.0, "multiplier": 1.0, "fee": buy_fee, "leg_id": None, "spread_group_id": None},
            {"fill_id": "f2", "timestamp_utc": t2, "instrument_id": s_norm, "side": "SELL", "qty": 1000.0, "price": 21.0, "multiplier": 1.0, "fee": sell_fee, "leg_id": None, "spread_group_id": None},
        ], schema=TABLE_SCHEMAS["fills"]),
        daily_positions=pa.Table.from_pylist([
            {"session_date": days[0], "instrument_id": s_norm, "qty": 1000.0},
            {"session_date": days[1], "instrument_id": s_norm, "qty": 1000.0},
            {"session_date": days[2], "instrument_id": s_norm, "qty": 0.0},
        ], schema=TABLE_SCHEMAS["daily_positions"]),
        equity=pa.Table.from_pylist([
            {"timestamp_utc": pd.Timestamp(cal.session_on(days[0], "ETH").segments[-1][1]).tz_convert("UTC"), "session_date": days[0], "equity": eq0, "pnl": pnl0},
            {"timestamp_utc": pd.Timestamp(cal.session_on(days[1], "ETH").segments[-1][1]).tz_convert("UTC"), "session_date": days[1], "equity": eq1, "pnl": pnl1},
            {"timestamp_utc": pd.Timestamp(cal.session_on(days[2], "ETH").segments[-1][1]).tz_convert("UTC"), "session_date": days[2], "equity": eq2, "pnl": pnl2},
        ], schema=TABLE_SCHEMAS["equity"]),
        costs=pa.Table.from_pylist([
            {"session_date": days[0], "commission": buy_fee, "slippage": 0.0, "other": 0.0},
            {"session_date": days[1], "commission": 0.0, "slippage": 0.0, "other": 0.0},
            {"session_date": days[2], "commission": sell_fee, "slippage": 0.0, "other": 0.0},
        ], schema=TABLE_SCHEMAS["costs"]),
        cashflows=pa.Table.from_pylist([{
            "cashflow_id": "cf-div-1", "timestamp_utc": t1, "session_date": days[1],
            "instrument_id": s_norm, "venue": "XSHE", "kind": "dividend",
            "amount": div_amt, "currency": "CNY", "fx_rate_to_base": 1.0,
        }], schema=TABLE_SCHEMAS["cashflows"]),
        bundle_hash=env["bundle_hash"], signal_file_sha256=env["sig_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.VECTORBT_NATIVE,
        backend_version="cn_equity_e2e", backend_config_sha256=_CFG_SHA,
        periods_per_year=252.0, calendar_id="XSHG",
    )
    imp = import_execution_record(
        rec_dir, signal_pack=env["pack_dir"], snapshot_manifest=env["snap"], market_db=env["profile"].db_id,
        data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(initial_capital=init_cap, weight_tolerance=0.05),
    )
    assert imp.ok, f"cn_equity import failed: {imp.failed_check_id}: {imp.error}"
    assert imp.reconciliation_summary is not None and imp.reconciliation_summary.exceeding_tolerance_bars == 0


def test_core_market_2_us_equity_etf_dividend_and_c7_scale_invariance(
    tmp_path: Path, _cals: dict[str, SessionCalendar]
) -> None:
    """Core #2 + C7 (I7): US ETF dividend execution_record.v2 -> importer/metrics (252) + (kP, V/k) scale invariance."""
    cal = _cals["xnys"]
    profile = load_market_db_profile_yaml(MARKETS_DIR / "us_equity" / "database.yaml")
    days = [d.strftime("%Y-%m-%d") for d in cal.sessions("2026-03-04", "2026-03-10")]  # spans US DST switch Mar 8!
    assert len(days) == 5
    etf = "SYNSPY.XNYS"

    grid = cal.bar_grid("1d", days[0], days[2], view="ETH", bucket_strategy="session")
    px_seq = [(100.0, 101.0, 99.5, 100.5), (100.5, 102.0, 100.0, 101.5), (101.5, 102.5, 101.0, 102.0)]
    bar_rows = []
    for (sess, ts_end), (o, hi, lo, c) in zip(
        zip(grid["session_id"].astype(str), pd.to_datetime(grid["timestamp_utc"], utc=True)), px_seq
    ):
        seg_start = pd.Timestamp(cal.session_on(sess, "ETH").segments[0][0]).tz_convert("UTC")
        bar_rows.append({
            "instrument_id": etf, "timestamp_utc": seg_start, "end_utc": ts_end,
            "frequency": "1d", "open": o, "high": hi, "low": lo, "close": c, "volume": 50_000.0,
        })
    specs = {etf: InstrumentSpec(etf, "etf", "USD", qty_step=1.0, contract_multiplier=1.0, venue="XNYS")}
    meta_rows = [{
        "instrument_id": etf, "exchange": "XNYS", "asset_class": "etf", "calendar_id": "XNYS",
        "timezone": "America/New_York", "point_value": 1.0, "qty_step": 1.0, "min_qty": 1.0, "instrument_kind": "spot",
    }]
    t0 = pd.Timestamp(cal.session_on(days[0], "ETH").segments[0][0]).tz_convert("UTC")
    t1 = pd.Timestamp(cal.session_on(days[1], "ETH").segments[0][0]).tz_convert("UTC")
    t2 = pd.Timestamp(cal.session_on(days[2], "ETH").segments[0][0]).tz_convert("UTC")
    sig_rows = [
        {"timestamp_utc": t0, "session_id": days[0], "instrument_id": etf, "target_weight": 0.5},
        {"timestamp_utc": t1, "session_id": days[1], "instrument_id": etf, "target_weight": 0.5},
        {"timestamp_utc": t2, "session_id": days[2], "instrument_id": etf, "target_weight": 0.0},
    ]
    pit_df = pd.DataFrame([{
        "instrument_id": etf, "event_type": "dividend", "event_ts_utc": t1,
        "available_at_utc": pd.Timestamp(cal.session_on(days[0], "ETH").segments[-1][1]).tz_convert("UTC"),
        "cash_dividend_per_share": 0.8,
    }])
    env = _export_pack_and_snapshot(
        tmp_path / "us_etf", profile=profile, cal=cal, bars_df=pd.DataFrame(bar_rows), meta_rows=meta_rows,
        signal_rows=sig_rows, specs=specs, slot_id="us_etf_syn", frequency="1d",
        start=days[0], end=days[2], aux_tables={"pit_events": pit_df},
    )
    init_cap, qty, div_amt = 100_000.0, 500.0, 400.0
    pnl0 = qty * (100.5 - 100.0)
    pnl1 = qty * (101.5 - 100.5) + div_amt
    pnl2 = 0.0
    rec_dir = write_execution_record(
        tmp_path / "us_etf_rec",
        fills=pa.Table.from_pylist([
            {"fill_id": "u1", "timestamp_utc": t0, "instrument_id": etf, "side": "BUY", "qty": qty, "price": 100.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None},
            {"fill_id": "u2", "timestamp_utc": t2, "instrument_id": etf, "side": "SELL", "qty": qty, "price": 101.5, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None},
        ], schema=TABLE_SCHEMAS["fills"]),
        daily_positions=pa.Table.from_pylist([
            {"session_date": days[0], "instrument_id": etf, "qty": qty},
            {"session_date": days[1], "instrument_id": etf, "qty": qty},
            {"session_date": days[2], "instrument_id": etf, "qty": 0.0},
        ], schema=TABLE_SCHEMAS["daily_positions"]),
        equity=pa.Table.from_pylist([
            {"timestamp_utc": pd.Timestamp(cal.session_on(days[0], "ETH").segments[-1][1]).tz_convert("UTC"), "session_date": days[0], "equity": init_cap + pnl0, "pnl": pnl0},
            {"timestamp_utc": pd.Timestamp(cal.session_on(days[1], "ETH").segments[-1][1]).tz_convert("UTC"), "session_date": days[1], "equity": init_cap + pnl0 + pnl1, "pnl": pnl1},
            {"timestamp_utc": pd.Timestamp(cal.session_on(days[2], "ETH").segments[-1][1]).tz_convert("UTC"), "session_date": days[2], "equity": init_cap + pnl0 + pnl1 + pnl2, "pnl": pnl2},
        ], schema=TABLE_SCHEMAS["equity"]),
        costs=pa.Table.from_pylist([
            {"session_date": d, "commission": 0.0, "slippage": 0.0, "other": 0.0} for d in days[:3]
        ], schema=TABLE_SCHEMAS["costs"]),
        cashflows=pa.Table.from_pylist([{
            "cashflow_id": "cf-etf-div", "timestamp_utc": t1, "session_date": days[1],
            "instrument_id": etf, "venue": "XNYS", "kind": "dividend",
            "amount": div_amt, "currency": "USD", "fx_rate_to_base": 1.0,
        }], schema=TABLE_SCHEMAS["cashflows"]),
        bundle_hash=env["bundle_hash"], signal_file_sha256=env["sig_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.VECTORBT_NATIVE,
        backend_version="us_etf_e2e", backend_config_sha256=_CFG_SHA,
        periods_per_year=252.0, calendar_id="XNYS",
    )
    imp = import_execution_record(
        rec_dir, signal_pack=env["pack_dir"], snapshot_manifest=env["snap"], market_db=env["profile"].db_id,
        data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(initial_capital=init_cap, weight_tolerance=0.05),
    )
    assert imp.ok, f"us_equity import failed: {imp.failed_check_id}: {imp.error}"
    pm = compute_record_metrics(read_execution_record(rec_dir), book=init_cap, capital_base=init_cap, session_calendar=cal)
    assert pm.annual_trading_days == 252.0

    # C7 (I7): PIT adjustment + (k*P, V/k) scale invariance vs explicit nominal min_notional exception.
    base_df = pd.DataFrame({
        "instrument_id": [etf] * 5,
        "timestamp_utc": [pd.Timestamp(cal.session_on(d, "ETH").segments[-1][1]).tz_convert("UTC") for d in days],
        "open": [100.0, 102.0, 101.0, 51.0, 52.0],
        "high": [101.0, 103.0, 102.0, 52.0, 53.0],
        "low": [99.0, 101.0, 100.0, 50.0, 51.0],
        "close": [100.5, 102.5, 101.5, 51.5, 52.5],
        "volume": [10_000.0, 11_000.0, 9_500.0, 20_000.0, 21_000.0],
        "factor": [1.0, 1.0, 1.0, 2.0, 2.0],
    })
    ref_pit = adjust_signal_grid_prices(base_df.copy())
    # Explicit BACKWARD_PIT split verification across positions 2 and 3 (2-for-1 split at index 3).
    assert ref_pit["close"].tolist() == pytest.approx([50.25, 51.25, 50.75, 51.5, 52.5])
    assert ref_pit["close"].pct_change().iloc[3] == pytest.approx(51.5 / 50.75 - 1.0)
    ref_rets = ref_pit["close"].pct_change().dropna().to_numpy(float)
    ref_amt = (ref_pit["close"] * ref_pit["volume"]).to_numpy(float)
    # Dimensionless momentum signal -> target weight pipeline invariance under (k*P, V/k).
    ref_sig = ref_pit["close"].pct_change(periods=2).dropna()
    ref_weights = np.clip(ref_sig / ref_sig.abs().max(), -1.0, 1.0).to_numpy(float)
    for k in (0.05, 3.7, 25.0):
        scaled = base_df.copy()
        for col in ("open", "high", "low", "close"):
            scaled[col] = scaled[col] * k
        scaled["volume"] = scaled["volume"] / k
        pit_k = adjust_signal_grid_prices(scaled)
        np.testing.assert_allclose(pit_k["close"].pct_change().dropna().to_numpy(float), ref_rets, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose((pit_k["close"] * pit_k["volume"]).to_numpy(float), ref_amt, rtol=1e-11, atol=1e-11)
        sig_k = pit_k["close"].pct_change(periods=2).dropna()
        w_k = np.clip(sig_k / sig_k.abs().max(), -1.0, 1.0).to_numpy(float)
        np.testing.assert_allclose(w_k, ref_weights, rtol=1e-12, atol=1e-12)

    # Explicit nominal min_notional exception: scaling price down at fixed qty crosses min_notional=100.0.
    q_ok = quantize_order_qty(1.0, qty_step=0.01, min_qty=0.01, min_notional=100.0, exec_price=150.0)
    q_rej = quantize_order_qty(1.0, qty_step=0.01, min_qty=0.01, min_notional=100.0, exec_price=150.0 * 0.5)
    assert not q_ok.rejected and q_rej.rejected and q_rej.reject_reason == "below_min_notional"


# ---------------------------------------------------------------------------
# Group B: Core Markets #3 (CN Futures) & #4 (CME Futures) + C2/C3/C5/C6
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("market_id", "root_sym", "old_cid", "new_cid", "currency", "cal_id", "mult", "delta"), [
    ("cn_futures", "SYN", "SYN2605.SHFE", "SYN2610.SHFE", "CNY", "XSHG", 10.0, 50.0),
    ("cme_futures", "ES", "ES2606.CME", "ES2609.CME", "USD", "CMEGlobex_Equity", 50.0, 80.0),
])
def test_core_markets_3_4_futures_roll_i3_vectorbt_and_nautilus_staging(
    tmp_path: Path,
    market_id: str,
    root_sym: str,
    old_cid: str,
    new_cid: str,
    currency: str,
    cal_id: str,
    mult: float,
    delta: float,
) -> None:
    """Core #3 & #4 + C3 (I3): CN & CME futures roll gap invariance, rules (per_lot/notional/close_today/limit/MMR), VectorBT & Nautilus staging."""
    # 1. Rules verification: per_lot vs notional_rate, close_today, limit_prices + order_rejected, MMR.
    rules_path = MARKETS_DIR / market_id / "rules.yaml"
    rules = load_execution_rules(rules_path)
    assert rules.schema_version == "execution_rules.v1"
    if market_id == "cn_futures":
        assert fee(old_cid, "close_today", 2.0, 3500.0, rules=rules) == pytest.approx(12.0)
        assert fee("SYN_RATE2605.SHFE", "open", 1.0, 3000.0, rules=rules, multiplier=10.0) == pytest.approx(3.0)
        exch = "SHFE"
    else:
        assert fee(old_cid, "open", 2.0, 5000.0, rules=rules) == pytest.approx(4.5)
        assert fee(old_cid, "close_today", 2.0, 5000.0, rules=rules) == pytest.approx(4.5)
        assert fee("SYN_RATE2606.CME", "open", 1.0, 5000.0, rules=rules, product_root="SYN_RATE") == pytest.approx(10.0)
        exch = "CME"
    lim = limit_prices(pd.DataFrame({"session_id": ["2026-03-04", "2026-03-05"], "close": [3000.0, 3050.0]}), old_cid, rules=rules, product_root=root_sym)
    lim_row = lim.iloc[1].to_dict()
    assert order_rejected("buy", float(lim_row["upper_limit"]), lim_row) is True
    assert order_rejected("sell", float(lim_row["lower_limit"]), lim_row) is True
    assert order_rejected("buy", 3050.0, lim_row) is False

    # 2. VectorBT futures simulation with non-zero roll gap vs delta=0 (C3/I3 zero jump impulse).
    dates = pd.bdate_range("2026-03-02", periods=6)
    fcfg = FuturesExecutionConfig(execution_mode="futures_contract", margin_rate=0.1, roll_sizing="same_lots")
    weights = pd.DataFrame({root_sym: [0.15] + [np.nan] * 5}, index=dates)

    def _sim(d_val: float, tag: str, *, fee_rate: float = 0.0) -> Any:
        slot_obj, cal_obj, px_df = _build_roll_slot(
            dates, root_sym=root_sym, old_cid=old_cid, new_cid=new_cid,
            currency=currency, cal_id=cal_id, multiplier=mult, delta=d_val, roll_idx=3,
        )
        pf, _ = simulate_futures_contract_portfolio(
            target_weights=weights, price_aligned=px_df, open_aligned=px_df, use_open=True,
            slot=slot_obj, frequency="1d", init_cash=2_000_000.0, buy_cost_rate=fee_rate,
            sell_cost_rate=fee_rate, slippage=0.0, config=fcfg, allow_short=True,
        )
        runner = VectorBTBacktestRunner(
            {"top_k_strategy": {"top_k": 1, "init_cash": 2_000_000.0, "cost_rate": fee_rate, "slippage": 0.0}},
            slot=slot_obj, return_series_output_dir=str(tmp_path / f"{market_id}_{tag}"), return_series_trial_id=tag,
        )
        res = extract_results(runner, pf)
        return read_execution_record(res["execution_record_path"]), cal_obj

    rec_zero, _ = _sim(0.0, "zero")
    rec_gap, _ = _sim(delta, "gap")
    np.testing.assert_allclose(
        rec_gap.equity["equity"].to_numpy(zero_copy_only=False),
        rec_zero.equity["equity"].to_numpy(zero_copy_only=False),
        rtol=1e-12, atol=1e-9,
    )
    assert set(rec_gap.fills["instrument_id"].to_pylist()) == {old_cid, new_cid}
    assert all(m == pytest.approx(mult) for m in rec_gap.fills["multiplier"].to_pylist())
    # Non-zero fee VectorBT check: total commission strictly positive and reduces final equity vs zero-fee run.
    rec_fee, _ = _sim(delta, "gap_fee", fee_rate=0.0005)
    assert sum(rec_fee.fills["fee"].to_pylist()) > 0.0
    assert rec_fee.equity["equity"].to_pylist()[-1] < rec_gap.equity["equity"].to_pylist()[-1]

    # 3. Nautilus 1.231.0 parent-side adapter job v2 staging (multi-leg spread + execution_rules.v1 / legacy, zero cn_futures hardcoding).
    profile = load_market_db_profile_yaml(MARKETS_DIR / market_id / "database.yaml")
    if market_id == "cn_futures":
        n_root, n_old, n_new = "RB", "RB2605.SHFE", "RB2610.SHFE"
        cal_naut = SessionCalendar("SHFE_RB", "2026-03-04", "2026-03-10")
        n_rules_path = tmp_path / "cn_rb_rules.json"
        n_rules_path.write_text(json.dumps({
            "schema_version": "execution_rules.v1",
            "fee_model": {"kind": "offset_schedule", "supports_close_today": True, "stamp_duty_sell_rate": 0.0},
            "margin_model": {"kind": "futures_margin", "liquidation_price_source": "bar_close"},
            "carry_model": {"kind": "none"},
            "price_limit_model": {"enabled": True, "limit_reference": "prev_close"},
            "fill_model": {"kind": "bar_open", "t_plus": 0},
            "products": {"RB": {"fee_mode": "per_lot", "fee_open": 3.0, "fee_close": 3.0, "fee_close_today": 6.0, "margin_rate": 0.1, "maintenance_margin_rate": 0.06, "limit_pct": 0.05, "tick_size": 1.0, "point_value": 10.0}},
        }), encoding="utf-8")
    else:
        n_root, n_old, n_new, n_rules_path = root_sym, old_cid, new_cid, rules_path
        cal_naut = SessionCalendar("CMEGlobex_Equity", "2026-03-04", "2026-03-10")
    s_days = [d.strftime("%Y-%m-%d") for d in cal_naut.sessions("2026-03-04", "2026-03-06")]
    grid = cal_naut.bar_grid("1d", s_days[0], s_days[-1], view="ETH", bucket_strategy="session")
    bar_rows = []
    for sess, ts_end in zip(grid["session_id"].astype(str), pd.to_datetime(grid["timestamp_utc"], utc=True)):
        seg_start = pd.Timestamp(cal_naut.session_on(sess, "ETH").segments[0][0]).tz_convert("UTC")
        for cid, px in ((n_old, 3000.0), (n_new, 3000.0 + delta)):
            bar_rows.append({
                "instrument_id": cid, "timestamp_utc": seg_start, "end_utc": ts_end,
                "frequency": "1d", "open": px, "high": px + 5.0, "low": px - 5.0, "close": px, "volume": 500.0,
            })
    t0 = pd.Timestamp(cal_naut.session_on(s_days[0], "ETH").segments[0][0]).tz_convert("UTC")
    sig_rows = [
        {"timestamp_utc": t0, "session_id": s_days[0], "instrument_id": n_old, "target_weight": 0.2, "leg_id": "front", "spread_group_id": "cal_spread_1"},
        {"timestamp_utc": t0, "session_id": s_days[0], "instrument_id": n_new, "target_weight": -0.2, "leg_id": "back", "spread_group_id": "cal_spread_1"},
    ]
    specs = {
        cid: InstrumentSpec(
            cid, "futures", currency, qty_step=1.0, contract_multiplier=mult,
            expiry_date=date(2026, 12, 31), instrument_kind="dated_futures", venue=exch, product_root=n_root,
        )
        for cid in (n_old, n_new)
    }
    meta_rows = [
        {
            "instrument_id": cid, "exchange": exch, "asset_class": "futures", "calendar_id": cal_naut.calendar_id,
            "rth_reference_calendar": "SHFE_Day" if market_id == "cn_futures" else "CME Globex Equity",
            "timezone": profile.timezone, "product_root": n_root, "point_value": mult,
            "contract_expiry": "2026-12-31", "qty_step": 1.0, "instrument_kind": "dated_futures",
        }
        for cid in (n_old, n_new)
    ]
    env = _export_pack_and_snapshot(
        tmp_path / f"naut_{market_id}", profile=profile, cal=cal_naut, bars_df=pd.DataFrame(bar_rows),
        meta_rows=meta_rows, signal_rows=sig_rows, specs=specs, slot_id=f"naut_{market_id}",
        frequency="1d", start=s_days[0], end=s_days[-1],
    )
    job_dir = tmp_path / f"job_{market_id}"
    rules_sha = hashlib.sha256(n_rules_path.read_bytes()).hexdigest()
    NautilusBackendAdapter().prepare_job(
        job_dir,
        {
            "backend_id": BackendId.NAUTILUS.value,
            "bundle_hash": env["bundle_hash"],
            "snapshot_manifest_sha256": env["snap"].manifest_sha256,
            "run_key": "1" * 64,
            "output_record_dir": str(tmp_path / f"out_{market_id}"),
            "run_spec": {
                "initial_capital": 500_000.0,
                "rules_sha256": rules_sha,
                "initial_prev_close": {n_old: 3000.0, n_new: 3000.0 + delta},
            },
        },
        {
            "signal_pack": env["pack_dir"], "snapshot_dir": env["snap"].snapshot_dir,
            "slot": env["slot"], "contract_specs": env["loaded_specs"], "rules_file": n_rules_path,
        },
    )
    staged_spec = json.loads((job_dir / "run_spec.json").read_text(encoding="utf-8"))
    assert staged_spec["settlement_currency"] == currency
    assert "cal_spread_1" in staged_spec["spread_groups"]
    assert len(staged_spec["spread_groups"]["cal_spread_1"]) == 2
    assert (job_dir / "rules" / "fees.parquet").is_file()
    assert (job_dir / "rules" / "margin_rates.parquet").is_file()
    assert (job_dir / "rules" / "price_limits.parquet").is_file()


# ---------------------------------------------------------------------------
# Group C: Core Markets #5 (Crypto Spot), #6 (Linear Perp), #7 (Dated Futures)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("cid", "instrument_kind", "expiry"), [
    ("SYNUSDT.BINANCE", "spot", None),
    ("SYN260626.BINANCE", "dated_futures", date(2026, 6, 26)),
])
def test_core_markets_5_7_crypto_spot_and_dated_futures_nautilus_and_importer(
    tmp_path: Path, _cals: dict[str, SessionCalendar], cid: str, instrument_kind: str, expiry: date | None
) -> None:
    """Core #5 & #7: Crypto Spot (CurrencyPair) & Dated Futures (CryptoFuture fractional 0.001) + L2 staging & expiry I6."""
    cal = _cals["utc"]
    profile = MarketDbProfile(
        schema_version=1, db_id=f"crypto_{instrument_kind}_syn", market_domain=f"custom:crypto_{instrument_kind}",
        allowed_slot_providers=("duckdb_table",), asset_classes=("crypto",), exchanges=("BINANCE",),
        exchange_aliases={}, timezone="UTC", calendar_id="UTC_24X7", calendar_source="builtin",
        calendar_coverage="2026-03-09..2026-03-18", instrument_id_pattern=r"^[A-Z0-9]+\.BINANCE$",
        currency="USDT", frequencies=("4h",), session_views=("ETH",),
        market_rules={"st_filter": False, "price_limit": False, "t_plus": 0},
        default_execution_profile="close_to_close", created_at_utc="2026-03-09T00:00:00Z",
    )
    sessions = ["2026-03-10", "2026-03-11"]
    bars_df, _ = _perp_bars_and_marks([cid], sessions, price_fn=lambda c, s, h, *_: (100.0, 102.0, 99.0, 101.0))
    l2_df = pd.DataFrame([{
        "instrument_id": cid, "timestamp_utc": _ts("2026-03-10T00:00:00Z"),
        "available_at_utc": _ts("2026-03-10T00:00:00Z"), "sequence": 1,
        "bid_prices": [99.9, 99.8], "bid_sizes": [50.0, 50.0],
        "ask_prices": [100.1, 100.2], "ask_sizes": [50.0, 50.0],
    }])
    sig_rows = [{"timestamp_utc": _ts("2026-03-10T00:00:00Z"), "session_id": "2026-03-10", "instrument_id": cid, "target_weight": 0.25}]
    specs = {
        cid: InstrumentSpec(
            cid, "crypto", "USDT", qty_step=0.001, contract_multiplier=1.0, min_qty=0.001,
            expiry_date=expiry, instrument_kind=instrument_kind, venue="BINANCE", settlement_currency="USDT",
        )
    }
    meta_rows = [{
        "instrument_id": cid, "exchange": "BINANCE", "asset_class": "crypto", "calendar_id": "UTC_24X7",
        "timezone": "UTC", "point_value": 1.0, "qty_step": 0.001, "min_qty": 0.001,
        "instrument_kind": instrument_kind, "venue": "BINANCE", "settlement_currency": "USDT",
        **({"contract_expiry": expiry.isoformat()} if expiry else {}),
    }]
    env = _export_pack_and_snapshot(
        tmp_path / f"env_{instrument_kind}", profile=profile, cal=cal, bars_df=bars_df,
        meta_rows=meta_rows, signal_rows=sig_rows, specs=specs, slot_id=f"slot_{instrument_kind}",
        frequency="4h", start=sessions[0], end=sessions[-1], aux_tables={"orderbook_l2": l2_df},
    )
    rules_path = tmp_path / f"rules_{instrument_kind}.json"
    rules_raw = json.dumps({
        "schema_version": "execution_rules.v1",
        "fee_model": {"kind": "maker_taker", "supports_close_today": False, "stamp_duty_sell_rate": 0.0},
        "margin_model": {"kind": "futures_margin", "liquidation_price_source": "bar_close"},
        "carry_model": {"kind": "none"},
        "price_limit_model": {"enabled": False},
        "fill_model": {"kind": "l2_orderbook", "t_plus": 0},
        "defaults": {
            instrument_kind: {
                "fee_mode": "notional_rate", "fee_open": 0.0005, "fee_close": 0.0005, "fee_close_today": 0.0005,
                "margin_rate": 1.0 if instrument_kind == "spot" else 0.1,
                "maintenance_margin_rate": 1.0 if instrument_kind == "spot" else 0.05,
                "tick_size": 0.01, "point_value": 1.0,
            }
        },
    }).encode("utf-8")
    rules_path.write_bytes(rules_raw)
    job_dir = tmp_path / f"job_{instrument_kind}"
    NautilusBackendAdapter().prepare_job(
        job_dir,
        {
            "backend_id": BackendId.NAUTILUS.value,
            "bundle_hash": env["bundle_hash"],
            "snapshot_manifest_sha256": env["snap"].manifest_sha256,
            "run_key": "2" * 64,
            "output_record_dir": str(tmp_path / f"out_{instrument_kind}"),
            "run_spec": {"initial_capital": 10_000.0, "rules_sha256": hashlib.sha256(rules_raw).hexdigest()},
        },
        {
            "signal_pack": env["pack_dir"], "snapshot_dir": env["snap"].snapshot_dir,
            "slot": env["slot"], "contract_specs": env["loaded_specs"], "rules_file": rules_path,
        },
    )
    staged = json.loads((job_dir / "run_spec.json").read_text(encoding="utf-8"))
    cmeta = {item["contract_id"]: item for item in staged["contracts"]}[cid]
    assert cmeta["instrument_kind"] == instrument_kind
    assert cmeta["size_precision"] == 3
    assert staged["settlement_currency"] == "USDT"
    assert "orderbook_l2" in staged["aux_tables"]
    # Target weight 0.25 on 10,000 USDT @ 100.0 => 25.000 units; tight weight_tolerance=0.02 (P1-1).
    rec_crypto = write_execution_record(
        tmp_path / f"rec_crypto_{instrument_kind}",
        fills=pa.Table.from_pylist([{
            "fill_id": "cf1", "timestamp_utc": _ts("2026-03-10T00:00:00Z"), "instrument_id": cid,
            "side": "BUY", "qty": 25.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0,
            "leg_id": None, "spread_group_id": None,
        }], schema=TABLE_SCHEMAS["fills"]),
        daily_positions=pa.Table.from_pylist([
            {"session_date": "2026-03-10", "instrument_id": cid, "qty": 25.0},
            {"session_date": "2026-03-11", "instrument_id": cid, "qty": 25.0},
        ], schema=TABLE_SCHEMAS["daily_positions"]),
        equity=pa.Table.from_pylist([
            {"timestamp_utc": _ts("2026-03-10T23:59:59Z"), "session_date": "2026-03-10", "equity": 10_025.0, "pnl": 25.0},
            {"timestamp_utc": _ts("2026-03-11T23:59:59Z"), "session_date": "2026-03-11", "equity": 10_025.0, "pnl": 0.0},
        ], schema=TABLE_SCHEMAS["equity"]),
        costs=pa.Table.from_pylist([
            {"session_date": "2026-03-10", "commission": 0.0, "slippage": 0.0, "other": 0.0},
            {"session_date": "2026-03-11", "commission": 0.0, "slippage": 0.0, "other": 0.0},
        ], schema=TABLE_SCHEMAS["costs"]),
        cashflows=empty_cashflows_table(),
        bundle_hash=env["bundle_hash"], signal_file_sha256=env["sig_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.NAUTILUS,
        backend_version="1.231.0", backend_config_sha256=_CFG_SHA, periods_per_year=365.0, calendar_id="UTC_24X7",
    )
    imp_ok = import_execution_record(
        rec_crypto, signal_pack=env["pack_dir"], snapshot_manifest=env["snap"],
        market_db=env["profile"].db_id, data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(initial_capital=10_000.0, weight_tolerance=0.02),
    )
    assert imp_ok.ok, f"{instrument_kind} import failed: {imp_ok.failed_check_id}: {imp_ok.error}"
    assert imp_ok.reconciliation_summary is not None and imp_ok.reconciliation_summary.exceeding_tolerance_bars == 0
    if expiry is not None:
        assert cmeta["expiry_date"] == expiry.isoformat()
        # Negative I6 expiry check: holding a position after expiry fails closed on POSITION_CONTINUITY.
        imp_exp = import_execution_record(
            rec_crypto, signal_pack=env["pack_dir"], snapshot_manifest=env["snap"],
            market_db=env["profile"].db_id, data_bindings=env["bindings"], slot=env["slot"],
            options=ImportVerificationOptions(
                initial_capital=10_000.0, weight_tolerance=0.02, contract_expiries={cid: "2026-03-10"},
            ),
        )
        assert not imp_exp.ok and imp_exp.failed_check_id == ImportCheckId.POSITION_CONTINUITY.value


def _skip_without_nautilus_env() -> None:
    from tools.backtest_backends.env import check_env

    env = check_env("nautilus")
    if env.status != "ok":
        pytest.skip(f"Nautilus env unavailable: {env.detail}; repair: {env.repair_command}")


def _run_harness_cli(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    from tools.agent_harness import cli as harness_cli

    rc = harness_cli.main(argv)
    return rc, json.loads(capsys.readouterr().out)


def _build_nautilus_cli_env(
    root: Path, monkeypatch: pytest.MonkeyPatch, *, db_id: str, market_domain: str,
    asset_classes: tuple[str, ...], exchanges: tuple[str, ...], currency: str,
    calendar_id: str, timezone_name: str, rth_reference: str | None = None,
    frequency: str = "1h", start_date: str = "2026-01-05", end_date: str = "2026-01-05",
    specs: dict[str, InstrumentSpec], bar_rows: list[tuple[Any, ...]],
    signal_rows: list[dict[str, Any]], rules_payload: dict[str, Any],
    bt_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    cal = SessionCalendar(calendar_id, "2025-12-20", "2026-02-01", rth_reference_calendar=rth_reference)
    prof = MarketDbProfile(
        schema_version=1, db_id=db_id, market_domain=market_domain, allowed_slot_providers=("synthetic",),
        asset_classes=asset_classes, exchanges=exchanges, exchange_aliases={}, timezone=timezone_name,
        calendar_id=calendar_id, calendar_source="exchange_schedule", calendar_coverage="2025-12-20..2026-02-01",
        instrument_id_pattern=r"^[A-Za-z0-9._-]+$", currency=currency, frequencies=(frequency,), session_views=("ETH",),
        default_execution_profile="synthetic", market_rules={"st_filter": False, "price_limit": False, "t_plus": 0},
        created_at_utc="2026-01-01T00:00:00Z",
    )
    db_path = root / "market.duckdb"
    init_market_db(db_path, prof)
    with duckdb.connect(str(db_path)) as conn:
        conn.execute(
            "CREATE TABLE market_bars (instrument_id VARCHAR, timestamp_utc TIMESTAMPTZ, frequency VARCHAR, "
            "open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE)"
        )
        conn.executemany("INSERT INTO market_bars VALUES (?, ?, ?, ?, ?, ?, ?, ?)", bar_rows)
        conn.execute(
            "CREATE TABLE instrument_metadata (instrument_id VARCHAR, exchange VARCHAR, asset_class VARCHAR, "
            "timezone VARCHAR, calendar_id VARCHAR, product_root VARCHAR, point_value DOUBLE, expiry_date VARCHAR, "
            "qty_step DOUBLE, min_qty DOUBLE, min_notional DOUBLE, instrument_kind VARCHAR, venue VARCHAR, "
            "settlement_currency VARCHAR, pnl_model VARCHAR)"
        )
        for cid, sp in specs.items():
            conn.execute(
                "INSERT INTO instrument_metadata VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    cid, sp.venue or exchanges[0], sp.asset_class, timezone_name, calendar_id,
                    sp.product_root or cid.split(".", 1)[0], float(sp.contract_multiplier),
                    sp.expiry_date.isoformat() if sp.expiry_date else None,
                    float(sp.qty_step), float(sp.min_qty), float(sp.min_notional),
                    sp.instrument_kind, sp.venue or exchanges[0],
                    sp.settlement_currency or sp.currency, sp.pnl_model,
                ],
            )
        bstrat = "session" if frequency == "1d" else "segment_anchored"
        register_entry(conn, CatalogEntry(frequency, "market_bars", bucket_strategy=bstrat, calendar_hash=cal.calendar_hash))
    slot = _make_stub_slot(slot_id=f"{market_domain.replace(':', '_')}_slot", cal=cal, profile=prof, specs=specs, frequency=frequency)
    _write_bundle(root / "bundle", slot_id=slot.slot_id, cal_hash=cal.calendar_hash, frequency=frequency, start=start_date, end=end_date)
    pack = root / "pack"
    SignalExportTarget().export(root / "bundle", pack, market_db=db_path, slot=slot, target_positions=signal_rows)
    rules_path = root / "rules.json"
    rules_path.write_text(json.dumps(rules_payload), encoding="utf-8")
    backtest_config: dict[str, Any] = {
        "rules_path": str(rules_path), "start_date": start_date, "end_date": end_date,
        "initial_capital": 10_000.0, "weight_tolerance": 0.05, **(bt_extra or {}),
    }
    cfg_path = root / "bt.json"
    cfg_path.write_text(json.dumps({"backtest": backtest_config}), encoding="utf-8")
    bindings = {"market_dbs": {prof.db_id: str(db_path)}}
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps(bindings))
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *_a, **_kw: slot)
    return {"db_path": db_path, "profile": prof, "slot": slot, "pack": pack, "cfg": cfg_path, "cal": cal}


@pytest.mark.slow
@pytest.mark.parametrize(("market_case", "expected_inst_type", "explicit_backend"), [
    ("usd_cme_futures", "FuturesContract", True),
    ("usdt_crypto_spot", "CurrencyPair", False),
    ("usdt_crypto_dated_future", "CryptoFuture", True),
])
def test_p1_1_nautilus_1231_multi_market_real_cli_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    market_case: str, expected_inst_type: str, explicit_backend: bool,
) -> None:
    """P1-1 (slow): Real Nautilus 1.231.0 CLI replay for CME Futures, Crypto Spot, and Crypto Dated Futures (0.001 step)."""
    _skip_without_nautilus_env()
    t0 = pd.Timestamp("2026-01-05T00:00:00Z")
    if market_case == "usd_cme_futures":
        cid, ccy, ex, cal_id, tz, rth = "ES2606.CME", "USD", "CME", "CME Globex Equity", "America/Chicago", "NYSE"
        spec = InstrumentSpec(cid, "futures", "USD", contract_multiplier=50.0, qty_step=1.0, expiry_date=date(2026, 6, 19), instrument_kind="dated_futures", venue="CME", settlement_currency="USD", product_root="ES")
        bars = [(cid, t0, "1h", 100.0, 102.0, 99.0, 101.0, 500.0)]
        sigs = [{"timestamp_utc": t0.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": "2026-01-05", "instrument_id": cid, "target_weight": 0.2}]
        rules = {
            "schema_version": "execution_rules.v1",
            "fee_model": {"kind": "offset_schedule", "supports_close_today": False, "stamp_duty_sell_rate": 0.0},
            "margin_model": {"kind": "futures_margin", "liquidation_price_source": "bar_close"},
            "carry_model": {"kind": "none"}, "price_limit_model": {"enabled": False}, "fill_model": {"kind": "bar_open", "t_plus": 0},
            "products": {"ES": {"fee_mode": "per_lot", "fee_open": 2.25, "fee_close": 2.25, "fee_close_today": 2.25, "margin_rate": 0.08, "tick_size": 0.25}},
        }
        domain, assets = "global_futures", ("futures",)
    elif market_case == "usdt_crypto_spot":
        cid, ccy, ex, cal_id, tz, rth = "SYNUSDT.BINANCE", "USDT", "BINANCE", "UTC_24X7", "UTC", None
        spec = InstrumentSpec(cid, "crypto", "USDT", contract_multiplier=1.0, qty_step=0.001, instrument_kind="spot", venue="BINANCE", settlement_currency="USDT", product_root="SYN")
        bars = [(cid, t0, "1h", 103.0, 105.0, 102.0, 104.0, 500.0)]
        sigs = [{"timestamp_utc": t0.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": "2026-01-05", "instrument_id": cid, "target_weight": 0.25}]
        rules = {
            "schema_version": "execution_rules.v1",
            "fee_model": {"kind": "flat_bps", "supports_close_today": False, "stamp_duty_sell_rate": 0.0},
            "margin_model": {"kind": "none", "liquidation_price_source": "bar_close"},
            "carry_model": {"kind": "none"}, "price_limit_model": {"enabled": False}, "fill_model": {"kind": "bar_open", "t_plus": 0},
            "defaults": {"spot": {"fee_mode": "notional_rate", "fee_open": 0.001, "fee_close": 0.001, "fee_close_today": 0.001, "margin_rate": 1.0, "tick_size": 0.01}},
        }
        domain, assets = "custom:crypto_spot", ("crypto",)
    else:
        cid, ccy, ex, cal_id, tz, rth = "SYN-20260327.BINANCE", "USDT", "BINANCE", "UTC_24X7", "UTC", None
        spec = InstrumentSpec(cid, "crypto", "USDT", contract_multiplier=1.0, qty_step=0.001, expiry_date=date(2026, 3, 27), instrument_kind="dated_futures", venue="BINANCE", settlement_currency="USDT", product_root="SYN")
        bars = [(cid, t0, "1h", 203.0, 206.0, 201.0, 205.0, 500.0)]
        sigs = [{"timestamp_utc": t0.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": "2026-01-05", "instrument_id": cid, "target_weight": 0.25}]
        rules = {
            "schema_version": "execution_rules.v1",
            "fee_model": {"kind": "maker_taker", "supports_close_today": False, "stamp_duty_sell_rate": 0.0},
            "margin_model": {"kind": "futures_margin", "liquidation_price_source": "bar_close"},
            "carry_model": {"kind": "none"}, "price_limit_model": {"enabled": False}, "fill_model": {"kind": "bar_open", "t_plus": 0},
            "defaults": {"dated_futures": {"fee_mode": "notional_rate", "fee_open": 0.0004, "fee_close": 0.0004, "fee_close_today": 0.0004, "margin_rate": 0.1, "tick_size": 0.01}},
        }
        domain, assets = "custom:crypto_dated_futures", ("crypto",)

    bt_extra = {"initial_capital": 25_000.0} if market_case == "usd_cme_futures" else None
    env = _build_nautilus_cli_env(
        tmp_path / market_case, monkeypatch,
        db_id=f"e2e_{market_case}_v1", market_domain=domain, asset_classes=assets, exchanges=(ex,),
        currency=ccy, calendar_id=cal_id, timezone_name=tz, rth_reference=rth,
        start_date="2026-01-05", end_date="2026-01-05", specs={cid: spec},
        bar_rows=bars, signal_rows=sigs, rules_payload=rules, bt_extra=bt_extra,
    )
    argv = [
        "backtest", "--bundle", str(env["pack"]), "--config", str(env["cfg"]),
        *(["--backend", "nautilus"] if explicit_backend else []),
        "--output-root", str(tmp_path / f"out_{market_case}"),
    ]
    rc, res = _run_harness_cli(argv, capsys)
    assert rc == 0 and res["ok"] is True, res.get("error")
    assert all(c["passed"] for c in res["metrics"]["import_checks"])
    rec_path = Path(next(a["path"] for a in res["artifacts"] if a["artifact_type"] == "execution_record"))
    rec = read_execution_record(rec_path)
    assert rec.metadata.backend_version == "1.231.0"
    assert rec.fills.num_rows > 0
    log = json.loads((rec_path.parent / "job" / "runner.log").read_text(encoding="utf-8"))
    assert log["instrument_types"][cid] == expected_inst_type
    if market_case == "usd_cme_futures":
        assert rec.fills["qty"].to_pylist() == [1.0]
        assert rec.fills["multiplier"].to_pylist() == [50.0]
        assert rec.fills["fee"].to_pylist() == pytest.approx([2.25])
    if expected_inst_type == "CryptoFuture":
        qty = rec.fills["qty"][0].as_py()
        assert qty != int(qty)
        assert qty * 1000 == pytest.approx(round(qty * 1000))


@pytest.mark.slow
def test_nere3185_cb7_crypto_future_real_expiry_public_cli_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """NERE-3185 CB-7 (slow/I6): public backtest CLI (require_exact_open=True) accepts real Nautilus CryptoFuture exp- delivery fill."""
    _skip_without_nautilus_env()
    cid = "SYN-20260105.BINANCE"
    t0 = pd.Timestamp("2026-01-05T00:00:00Z")
    t1 = pd.Timestamp("2026-01-05T23:00:00Z")
    t2 = pd.Timestamp("2026-01-06T00:00:00Z")
    spec = InstrumentSpec(
        cid, "crypto", "USDT", contract_multiplier=1.0, qty_step=0.001,
        expiry_date=date(2026, 1, 5), instrument_kind="dated_futures",
        venue="BINANCE", settlement_currency="USDT", product_root="SYN",
    )
    bars = [
        (cid, t0, "1h", 100.0, 102.0, 99.0, 101.0, 500.0),
        (cid, t1, "1h", 101.0, 103.0, 100.0, 102.0, 500.0),
        (cid, t2, "1h", 102.0, 104.0, 101.0, 103.0, 500.0),
    ]
    sigs = [{"timestamp_utc": t0.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": "2026-01-05", "instrument_id": cid, "target_weight": 0.03}]
    rules = {
        "schema_version": "execution_rules.v1",
        "fee_model": {"kind": "maker_taker", "supports_close_today": False, "stamp_duty_sell_rate": 0.0},
        "margin_model": {"kind": "futures_margin", "liquidation_price_source": "bar_close"},
        "carry_model": {"kind": "none"}, "price_limit_model": {"enabled": False}, "fill_model": {"kind": "bar_open", "t_plus": 0},
        "defaults": {"dated_futures": {"fee_mode": "notional_rate", "fee_open": 0.0, "fee_close": 0.0, "fee_close_today": 0.0, "margin_rate": 0.1, "tick_size": 0.01}},
    }
    env = _build_nautilus_cli_env(
        tmp_path / "cf_expiry", monkeypatch,
        db_id="e2e_cf_expiry_v1", market_domain="custom:crypto_dated_futures", asset_classes=("crypto",),
        exchanges=("BINANCE",), currency="USDT", calendar_id="UTC_24X7", timezone_name="UTC", rth_reference=None,
        start_date="2026-01-05", end_date="2026-01-06", specs={cid: spec},
        bar_rows=bars, signal_rows=sigs, rules_payload=rules,
    )
    rc, res = _run_harness_cli(
        ["backtest", "--bundle", str(env["pack"]), "--config", str(env["cfg"]), "--backend", "nautilus", "--output-root", str(tmp_path / "out_cf_exp")],
        capsys,
    )
    assert rc == 0 and res["ok"] is True, res.get("error")
    rec_path = Path(next(a["path"] for a in res["artifacts"] if a["artifact_type"] == "execution_record"))
    fills = read_execution_record(rec_path).fills.to_pylist()
    assert len(fills) == 2 and fills[1]["fill_id"].startswith("exp-") and fills[1]["side"] == "SELL"
    assert fills[1]["qty"] == pytest.approx(fills[0]["qty"])


@pytest.mark.slow
def test_p1_1_nautilus_1231_futures_roll_spread_and_limit_real_cli_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """P1-1 (slow): Real Nautilus 1.231.0 futures replay for non-zero roll gap (I3), close-today fee, spread legs & limit-down rejection (I6)."""
    _skip_without_nautilus_env()
    cal = SessionCalendar("SHFE_RB", "2025-12-20", "2026-02-01", rth_reference_calendar="SHFE_Day")
    near, far = "SYN2605.SHFE", "SYN2610.SHFE"
    specs = {
        near: InstrumentSpec(near, "futures", "CNY", contract_multiplier=10.0, qty_step=1.0, expiry_date=date(2026, 5, 15), instrument_kind="dated_futures", venue="SHFE", settlement_currency="CNY", product_root="SYN"),
        far: InstrumentSpec(far, "futures", "CNY", contract_multiplier=10.0, qty_step=1.0, expiry_date=date(2026, 10, 15), instrument_kind="dated_futures", venue="SHFE", settlement_currency="CNY", product_root="SYN"),
    }
    rules = {
        "schema_version": "execution_rules.v1", "product_root_inference": "prefix_alpha",
        "fee_model": {"kind": "offset_schedule", "supports_close_today": True, "stamp_duty_sell_rate": 0.0},
        "margin_model": {"kind": "futures_margin", "liquidation_price_source": "bar_close"},
        "carry_model": {"kind": "none"},
        "price_limit_model": {"enabled": True, "limit_reference": "prev_close"},
        "fill_model": {"kind": "bar_open", "t_plus": 0},
        "products": {"SYN": {"fee_mode": "per_lot", "fee_open": 3.0, "fee_close": 3.0, "fee_close_today": 6.0, "margin_rate": 0.1, "limit_pct": 0.05, "tick_size": 1.0}},
    }

    # A. Non-zero roll gap (Δ=50 vs Δ=0) dual-contract switch + close-today fee: zero spurious roll PnL jump (I3).
    d0, d1 = "2026-01-05", "2026-01-06"
    grid_d0 = pd.to_datetime(cal.bar_grid("1h", d0, d0, view="ETH", bucket_strategy="segment_anchored")["timestamp_utc"], utc=True)
    grid_d1 = pd.to_datetime(cal.bar_grid("1h", d1, d1, view="ETH", bucket_strategy="segment_anchored")["timestamp_utc"], utc=True)
    s0_t0, s0_last = pd.Timestamp(grid_d0.iloc[0]), pd.Timestamp(grid_d0.iloc[-1])
    s1_t0, s1_t1, s1_last = pd.Timestamp(grid_d1.iloc[0]), pd.Timestamp(grid_d1.iloc[1]), pd.Timestamp(grid_d1.iloc[-1])
    roll_gross_pnls: dict[float, float] = {}
    for gap in (0.0, 50.0):
        far_px = 100.0 + gap
        roll_bars = [
            (cid, ts, "1h", px, px, px, px, 500.0)
            for ts in (s0_t0, s0_last, s1_t0, s1_t1, s1_last)
            for cid, px in ((near, 100.0), (far, far_px))
        ]
        roll_sigs = [
            {"timestamp_utc": s0_t0.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": d0, "instrument_id": near, "target_weight": 0.1},
            {"timestamp_utc": s1_t0.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": d1, "instrument_id": near, "target_weight": 0.0},
            {"timestamp_utc": s1_t0.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": d1, "instrument_id": far, "target_weight": 0.1},
            {"timestamp_utc": s1_t1.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": d1, "instrument_id": far, "target_weight": 0.0},
        ]
        env = _build_nautilus_cli_env(
            tmp_path / f"roll_gap_{int(gap)}", monkeypatch,
            db_id=f"e2e_cn_roll_{int(gap)}_v1", market_domain="cn_futures", asset_classes=("futures",),
            exchanges=("SHFE",), currency="CNY", calendar_id="SHFE_RB", timezone_name="Asia/Shanghai",
            rth_reference="SHFE_Day", start_date=d0, end_date=d1, specs=specs,
            bar_rows=roll_bars, signal_rows=roll_sigs, rules_payload=rules,
            bt_extra={"initial_capital": 200_000.0, "weight_tolerance": 0.05, "initial_prev_close": {near: 100.0, far: far_px}},
        )
        rc, res = _run_harness_cli(
            ["backtest", "--backend", "nautilus", "--bundle", str(env["pack"]), "--config", str(env["cfg"]), "--output-root", str(tmp_path / f"out_roll_{int(gap)}")],
            capsys,
        )
        assert rc == 0 and res["ok"] is True, (res.get("error"), res.get("stderr_tail"))
        assert all(c["passed"] for c in res["metrics"]["import_checks"])
        rec = read_execution_record(next(a["path"] for a in res["artifacts"] if a["artifact_type"] == "execution_record"))
        assert rec.metadata.backend_version == "1.231.0"
        fills = rec.fills.to_pandas()
        assert set(fills["instrument_id"]) == {near, far}
        assert all(m == pytest.approx(10.0) for m in fills["multiplier"])
        near_fees = fills[fills["instrument_id"] == near].sort_values("timestamp_utc")
        far_fees = fills[fills["instrument_id"] == far].sort_values("timestamp_utc")
        assert (near_fees["fee"] / near_fees["qty"]).tolist() == pytest.approx([3.0, 3.0])
        assert (far_fees["fee"] / far_fees["qty"]).tolist() == pytest.approx([3.0, 6.0])  # open=3, close-today=6!
        eq_by_day = rec.equity.to_pandas().set_index("session_date")["pnl"]
        cost_by_day = rec.costs.to_pandas().set_index("session_date")["commission"]
        roll_gross_pnls[gap] = float(eq_by_day.loc[d1] + cost_by_day.loc[d1])
    assert roll_gross_pnls[0.0] == pytest.approx(0.0, abs=1e-6)
    assert roll_gross_pnls[50.0] == pytest.approx(0.0, abs=1e-6)

    # B. Multi-leg spread (leg_id/spread_group_id) + limit-down (-5%) sell rejection (I6 position conservation).
    t0, t1 = s0_t0, s0_t0 + pd.Timedelta(hours=1)
    spd_bars = [
        (near, t0, "1h", 100.0, 100.0, 100.0, 100.0, 500.0),
        (far, t0, "1h", 100.0, 100.0, 100.0, 100.0, 500.0),
        (near, t1, "1h", 95.0, 95.0, 95.0, 95.0, 500.0),   # hits -5% limit-down -> blocks SELL exit!
        (far, t1, "1h", 100.0, 100.0, 100.0, 100.0, 500.0),
    ]
    spd_sigs = [
        {"timestamp_utc": t0.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": d0, "instrument_id": near, "target_weight": 0.2, "leg_id": "near", "spread_group_id": "SYN_SPD_1"},
        {"timestamp_utc": t0.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": d0, "instrument_id": far, "target_weight": -0.2, "leg_id": "far", "spread_group_id": "SYN_SPD_1"},
        {"timestamp_utc": t1.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": d0, "instrument_id": near, "target_weight": 0.0, "leg_id": "near", "spread_group_id": "SYN_SPD_1"},
        {"timestamp_utc": t1.strftime("%Y-%m-%dT%H:%M:%SZ"), "session_id": d0, "instrument_id": far, "target_weight": 0.0, "leg_id": "far", "spread_group_id": "SYN_SPD_1"},
    ]
    spd_env = _build_nautilus_cli_env(
        tmp_path / "spread_limit", monkeypatch,
        db_id="e2e_cn_spread_limit_v1", market_domain="cn_futures", asset_classes=("futures",),
        exchanges=("SHFE",), currency="CNY", calendar_id="SHFE_RB", timezone_name="Asia/Shanghai",
        rth_reference="SHFE_Day", start_date=d0, end_date=d0, specs=specs,
        bar_rows=spd_bars, signal_rows=spd_sigs, rules_payload=rules,
        bt_extra={"initial_capital": 100_000.0, "weight_tolerance": 1.0, "initial_prev_close": {near: 100.0, far: 100.0}},
    )
    rc2, res2 = _run_harness_cli(
        ["backtest", "--backend", "nautilus", "--bundle", str(spd_env["pack"]), "--config", str(spd_env["cfg"]), "--output-root", str(tmp_path / "out_spread_limit")],
        capsys,
    )
    assert rc2 == 0 and res2["ok"] is True, (res2.get("error"), res2.get("stderr_tail"))
    assert all(c["passed"] for c in res2["metrics"]["import_checks"])
    rec2_path = Path(next(a["path"] for a in res2["artifacts"] if a["artifact_type"] == "execution_record"))
    rec2 = read_execution_record(rec2_path)
    fills2 = rec2.fills.to_pandas()
    fills2["ts_utc"] = pd.to_datetime(fills2["timestamp_utc"], utc=True)
    # t0 enters both spread legs (near BUY, far SELL); at t1, far exits cleanly while near limit-down SELL is rejected!
    t0_fills = {
        r["instrument_id"]: (r["side"], r["leg_id"], r["spread_group_id"], r["ts_utc"])
        for r in fills2[fills2["ts_utc"] == t0].to_dict("records")
    }
    assert t0_fills == {near: ("BUY", "near", "SYN_SPD_1", t0), far: ("SELL", "far", "SYN_SPD_1", t0)}
    assert fills2[(fills2["instrument_id"] == near) & (fills2["ts_utc"] == t1)].empty
    assert len(fills2[(fills2["instrument_id"] == far) & (fills2["ts_utc"] == t1) & (fills2["side"] == "BUY")]) == 1
    log2 = json.loads((rec2_path.parent / "job" / "runner.log").read_text(encoding="utf-8"))
    diag2 = json.loads((rec2_path.parent / "diagnostics.json").read_text(encoding="utf-8"))
    assert log2["spreads"]["SYN_SPD_1"]["legs"] == [[near, 1], [far, -1]]
    assert diag2["rejected_orders"] == log2["rejected_orders"]
    assert res2["metrics"]["diagnostics"]["rejected_orders_count"] == 1
    (rej,) = log2["rejected_orders"]
    assert (rej["contract_id"], rej["timestamp_ns"], rej["side"]) == (near, int(t1.value), "SELL")
    pos2 = {r.instrument_id: float(r.qty) for r in rec2.daily_positions.to_pandas().itertuples(index=False)}
    net_by_cid = {
        cid: float(sum(r.qty if r.side == "BUY" else -r.qty for r in fills2[fills2["instrument_id"] == cid].itertuples(index=False)))
        for cid in (near, far)
    }
    assert pos2.get(near, 0.0) == pytest.approx(net_by_cid[near]) and pos2[near] > 0.0
    assert pos2.get(far, 0.0) == pytest.approx(0.0) and net_by_cid[far] == pytest.approx(0.0)


@pytest.mark.parametrize("settlement_h", [1, 4, 8])
def test_core_market_6_crypto_um_perp_funding_intervals_and_1000_prefix(
    tmp_path: Path, _cals: dict[str, SessionCalendar], settlement_h: int
) -> None:
    """Core #6 + C5 (I5): U-margined perp 1h/4h/8h funding, SYNUSDT & 1000SYNUSDT (no continuous误杀), importer I5 parity."""
    # Verify 1000SYNUSDT.BINANCE is NOT misclassified as domestic continuous futures contract.
    validated = validate_instrument_metadata(pd.DataFrame([{
        "instrument_id": "1000SYNUSDT.BINANCE", "exchange": "BINANCE", "asset_class": "crypto",
        "calendar_id": "UTC_24X7", "rth_reference_calendar": "UTC_24X7", "timezone": "UTC",
        "price_adjustment": "none", "point_value": 1.0,
    }]))
    assert validated["instrument_id"].iloc[0] == "1000SYNUSDT.BINANCE"

    cal = _cals["utc"]
    profile = load_market_db_profile_yaml(MARKETS_DIR / "crypto_binance_um_perp" / "database.yaml")
    cids = ["SYNUSDT.BINANCE", "1000SYNUSDT.BINANCE"]
    sessions = ["2026-03-10", "2026-03-11"]
    bar_freq = "1h" if settlement_h == 1 else "4h"
    bar_hours = tuple(range(24)) if settlement_h == 1 else tuple(range(0, 24, 4))
    bars_df, mark_df = _perp_bars_and_marks(
        cids, sessions, hours=bar_hours, freq=bar_freq,
        price_fn=lambda c, s, h, *_: (100.0, 101.0, 99.0, 100.0) if c.startswith("SYN") else (0.5, 0.52, 0.49, 0.5),
    )
    # Hourly funding grid over 2 sessions: settlement_h filters exact 1h, 4h, or 8h timestamps.
    fund_rows = [
        {"instrument_id": cid, "timestamp_utc": _ts(f"{sess}T{h:02d}:00:00Z"),
         "settlement_ts_utc": _ts(f"{sess}T{h:02d}:00:00Z"),
         "available_at_utc": _ts(f"{sess}T{h:02d}:00:00Z"), "funding_rate": 0.0005}
        for sess in sessions for h in range(24) for cid in cids
        if not (sess == "2026-03-10" and h == 0)  # after initial 00:00 entry
    ]
    sig_rows = [
        {"timestamp_utc": _ts("2026-03-10T00:00:00Z"), "session_id": "2026-03-10", "instrument_id": "SYNUSDT.BINANCE", "target_weight": 0.4},
        {"timestamp_utc": _ts("2026-03-10T00:00:00Z"), "session_id": "2026-03-10", "instrument_id": "1000SYNUSDT.BINANCE", "target_weight": 0.2},
    ]
    specs = {
        "SYNUSDT.BINANCE": InstrumentSpec("SYNUSDT.BINANCE", "crypto", "USDT", qty_step=0.001, contract_multiplier=1.0, min_qty=0.001, instrument_kind="linear_perp", venue="BINANCE"),
        "1000SYNUSDT.BINANCE": InstrumentSpec("1000SYNUSDT.BINANCE", "crypto", "USDT", qty_step=1.0, contract_multiplier=1.0, min_qty=1.0, instrument_kind="linear_perp", venue="BINANCE"),
    }
    meta_rows = [
        {"instrument_id": cid, "exchange": "BINANCE", "asset_class": "crypto", "calendar_id": "UTC_24X7", "timezone": "UTC",
         "point_value": 1.0, "qty_step": sp.qty_step, "min_qty": sp.min_qty, "instrument_kind": "linear_perp", "venue": "BINANCE", "settlement_currency": "USDT"}
        for cid, sp in specs.items()
    ]
    env = _export_pack_and_snapshot(
        tmp_path / f"perp_{settlement_h}h", profile=profile, cal=cal, bars_df=bars_df,
        meta_rows=meta_rows, signal_rows=sig_rows, specs=specs, slot_id=f"perp_{settlement_h}h",
        frequency=bar_freq, start=sessions[0], end=sessions[-1],
        aux_tables={"mark_and_index_bars": mark_df, "funding_rates": pd.DataFrame(fund_rows)},
    )
    rules = parse_execution_rules({
        "schema_version": "execution_rules.v1",
        "fee_model": {"kind": "maker_taker", "supports_close_today": False, "stamp_duty_sell_rate": 0.0},
        "margin_model": {"kind": "isolated_cross_mmr", "liquidation_price_source": "mark_price"},
        "carry_model": {"kind": "funding_rate", "settlement_hours": [settlement_h]},
        "price_limit_model": {"enabled": False},
        "fill_model": {"kind": "bar_open", "t_plus": 0},
        "defaults": {"linear_perp": {"fee_mode": "notional_rate", "fee_open": 0.0002, "fee_close": 0.0004, "fee_close_today": 0.0004, "margin_rate": 0.1, "maintenance_margin_rate": 0.05, "tick_size": 0.0001, "point_value": 1.0}},
    })
    res = run_crypto_perp_backtest(
        record_dir=tmp_path / f"rec_{settlement_h}h", snapshot_dir=env["snap"], signal_pack=env["pack_dir"],
        slot=env["slot"], contract_specs=env["specs"], rules=rules,
        config=CryptoPerpConfig(initial_capital=10_000.0, margin_mode="isolated"),
        bundle_hash=env["bundle_hash"], signal_file_sha256=env["sig_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
    )
    rec = read_execution_record(res.record_dir)
    expected_events_per_inst = (48 // settlement_h) - 1  # 48h window minus 2026-03-10T00:00
    assert rec.cashflows.num_rows == expected_events_per_inst * 2
    assert set(rec.cashflows["kind"].to_pylist()) == {"funding"}
    imp = import_execution_record(
        res.record_dir, signal_pack=env["pack_dir"], snapshot_manifest=env["snap"],
        market_db=env["profile"].db_id, data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=10_000.0, weight_tolerance=0.02, fill_model="bar_open",
            valuation_price_source="mark_price", carry_model_kind="funding_rate",
            funding_settlement_hours=[settlement_h], allow_close_liquidation=True,
            margin_rates={c: 0.1 for c in cids}, maintenance_margin_rates={c: 0.05 for c in cids},
            margin_mode="isolated",
        ),
    )
    assert imp.ok, f"perp {settlement_h}h import failed: {imp.failed_check_id}: {imp.error}"
    assert imp.reconciliation_summary is not None and imp.reconciliation_summary.exceeding_tolerance_bars == 0


@pytest.mark.parametrize("margin_mode", ["isolated", "cross"])
def test_core_market_6_crypto_perp_l2_sweep_and_mmr_liquidation(
    tmp_path: Path, _cals: dict[str, SessionCalendar], margin_mode: str
) -> None:
    """Core #6 + C6 (I6): U-margined perp L2 orderbook sweep + isolated/cross MMR liquidation verified by importer."""
    cal = _cals["utc"]
    profile = load_market_db_profile_yaml(MARKETS_DIR / "crypto_binance_um_perp" / "database.yaml")
    cid = "SYNUSDT.BINANCE"
    sessions = ["2026-03-10", "2026-03-11"]

    def _px(c: str, s: int, h: int, *_: Any) -> tuple[float, float, float, float]:
        if s == 0 and h == 0:
            return (100.0, 100.5, 99.5, 100.0)
        if s == 0 and h == 2:  # 08:00-12:00 crash triggers MMR liquidation on mark_low
            return (100.0, 100.0, 88.0, 89.0)
        return (89.0, 90.0, 88.5, 89.0)

    bars_df, mark_df = _perp_bars_and_marks([cid], sessions, price_fn=_px)
    l2_df = pd.DataFrame([
        # Entry sweep at 00:00: 100 qty sweeps 60 @ 100.0 + 40 @ 100.5 => VWAP 100.2
        {"instrument_id": cid, "timestamp_utc": _ts("2026-03-10T00:00:00Z"), "available_at_utc": _ts("2026-03-10T00:00:00Z"),
         "sequence": 1, "bid_prices": [99.9, 99.5], "bid_sizes": [200.0, 200.0], "ask_prices": [100.0, 100.5], "ask_sizes": [60.0, 200.0]},
        # Liquidation sweep at 12:00 (end of 08:00-12:00 mark bar)
        {"instrument_id": cid, "timestamp_utc": _ts("2026-03-10T12:00:00Z"), "available_at_utc": _ts("2026-03-10T12:00:00Z"),
         "sequence": 2, "bid_prices": [89.0, 88.5], "bid_sizes": [300.0, 300.0], "ask_prices": [89.5, 90.0], "ask_sizes": [300.0, 300.0]},
    ])
    sig_rows = [{"timestamp_utc": _ts("2026-03-10T00:00:00Z"), "session_id": "2026-03-10", "instrument_id": cid, "target_weight": 1.0}]
    specs = {cid: InstrumentSpec(cid, "crypto", "USDT", qty_step=0.001, contract_multiplier=1.0, min_qty=0.001, instrument_kind="linear_perp", venue="BINANCE")}
    meta_rows = [{"instrument_id": cid, "exchange": "BINANCE", "asset_class": "crypto", "calendar_id": "UTC_24X7", "timezone": "UTC",
                  "point_value": 1.0, "qty_step": 0.001, "min_qty": 0.001, "instrument_kind": "linear_perp", "venue": "BINANCE", "settlement_currency": "USDT"}]
    env = _export_pack_and_snapshot(
        tmp_path / f"l2_{margin_mode}", profile=profile, cal=cal, bars_df=bars_df, meta_rows=meta_rows,
        signal_rows=sig_rows, specs=specs, slot_id=f"l2_{margin_mode}", frequency="4h",
        start=sessions[0], end=sessions[-1], aux_tables={"mark_and_index_bars": mark_df, "orderbook_l2": l2_df},
    )
    rules = parse_execution_rules({
        "schema_version": "execution_rules.v1",
        "fee_model": {"kind": "maker_taker", "supports_close_today": False, "stamp_duty_sell_rate": 0.0},
        "margin_model": {"kind": "isolated_cross_mmr", "liquidation_price_source": "mark_price"},
        "carry_model": {"kind": "none"},
        "price_limit_model": {"enabled": False},
        "fill_model": {"kind": "l2_orderbook", "t_plus": 0},
        "defaults": {"linear_perp": {"fee_mode": "notional_rate", "fee_open": 0.0002, "fee_close": 0.0004, "fee_close_today": 0.0004, "margin_rate": 0.1, "maintenance_margin_rate": 0.05, "tick_size": 0.01, "point_value": 1.0}},
    })
    # Leverage 10x on 1000 USDT -> 100 qty @ ~100.2, 10% IMR; drop to 88 wipes margin below 5% MMR.
    res = run_crypto_perp_backtest(
        record_dir=tmp_path / f"rec_l2_{margin_mode}", snapshot_dir=env["snap"], signal_pack=env["pack_dir"],
        slot=env["slot"], contract_specs=env["specs"], rules=rules,
        config=CryptoPerpConfig(initial_capital=1_000.0, margin_mode=margin_mode, leverage=10.0, liquidation_fee_rate=0.005),
        bundle_hash=env["bundle_hash"], signal_file_sha256=env["sig_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
    )
    assert res.diagnostics["liquidation_count"] == 1
    rec = read_execution_record(res.record_dir)
    assert any(fid.startswith("liq-close-") for fid in rec.fills["fill_id"].to_pylist())
    assert rec.cashflows["kind"].to_pylist() == ["liquidation"]
    # L2 sweep price > 100.0 (swept across 100.0 and 100.5 levels).
    assert rec.fills["price"].to_pylist()[0] > 100.0
    imp = import_execution_record(
        res.record_dir, signal_pack=env["pack_dir"], snapshot_manifest=env["snap"],
        market_db=env["profile"].db_id, data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=1_000.0, weight_tolerance=0.05, fill_model="l2_orderbook",
            valuation_price_source="mark_price", carry_model_kind="none", allow_close_liquidation=True,
            liquidation_fee_rate=0.005, leverage=10.0, margin_rates={cid: 0.1},
            maintenance_margin_rates={cid: 0.05}, margin_mode=margin_mode,
        ),
    )
    assert imp.ok, f"L2 {margin_mode} import failed: {imp.failed_check_id}: {imp.error}"


# ---------------------------------------------------------------------------
# Group D: Core Market #8 (Cross-Venue Multi-Venue) + P0-1 Public Route + C6 (I6 Isolation)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", [None, BackendId.CRYPTO_PERP_NATIVE])
def test_dual_venue_routes_with_shipped_rules(backend: BackendId | None) -> None:
    """P0-1: Shipped crypto_multi_venue/{database,rules}.yaml routes cleanly to crypto_perp_native."""
    from tools.agent_harness.handlers._backtest_config import _resolve_backend_route

    market = MARKETS_DIR / "crypto_multi_venue"
    ids = ("SYNUSDT.BINANCE", "SYNUSDT.SYNVENUE")
    specs = {
        cid: InstrumentSpec(cid, "crypto", "USDT", instrument_kind="linear_perp", venue=cid.rsplit(".", 1)[1])
        for cid in ids
    }
    slot = SimpleNamespace(
        market_db_profile=load_market_db_profile_yaml(market / "database.yaml"),
        universe=SimpleNamespace(specs=specs),
    )
    assert (
        _resolve_backend_route(
            backend,
            slot=slot,
            explicit_ruleset=load_execution_rules(market / "rules.yaml"),
            instruments=ids,
        )
        == BackendId.CRYPTO_PERP_NATIVE
    )


def test_core_market_8_cross_venue_isolation_and_nautilus_multi_venue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    _cals: dict[str, SessionCalendar],
) -> None:
    """Core #8 + P0-1 + C6 (I6): Dual-venue same-UTC same-USDT capital & margin isolation via public backtest CLI + importer."""
    from tools.agent_harness import cli as harness_cli
    from tools.agent_harness.handlers import _backtest_config as bt_cfg, _backtest_diagnostics as bt_diag, backtest as bt_handler

    cal = _cals["utc"]
    market = MARKETS_DIR / "crypto_multi_venue"
    profile = load_market_db_profile_yaml(market / "database.yaml")
    rules_path = market / "rules.yaml"
    cid_a, cid_b = "SYNUSDT.BINANCE", "SYNUSDT.SYNVENUE"
    sessions = ["2026-03-10", "2026-03-11"]

    def _px(cid: str, s: int, h: int, *_: Any) -> tuple[float, float, float, float]:
        if cid == cid_a and (s > 0 or h >= 2):  # BINANCE crashes to trigger cross liquidation
            return (100.0, 100.0, 88.0, 88.0) if (s == 0 and h == 2) else (88.0, 88.5, 87.5, 88.0)
        return (100.0, 101.0, 99.5, 100.0)  # SYNVENUE stays flat & healthy

    bars_df, mark_df = _perp_bars_and_marks([cid_a, cid_b], sessions, price_fn=_px)
    fund_df = pd.DataFrame([
        {"instrument_id": cid, "timestamp_utc": _ts("2026-03-10T08:00:00Z"),
         "settlement_ts_utc": _ts("2026-03-10T08:00:00Z"),
         "available_at_utc": _ts("2026-03-10T08:00:00Z"), "funding_rate": 0.0001}
        for cid in (cid_a, cid_b)
    ])
    sig_rows = [
        {"timestamp_utc": _ts("2026-03-10T00:00:00Z"), "session_id": "2026-03-10", "instrument_id": cid_a, "target_weight": 1.0},
        {"timestamp_utc": _ts("2026-03-10T00:00:00Z"), "session_id": "2026-03-10", "instrument_id": cid_b, "target_weight": 0.2},
    ]
    specs = {
        cid_a: InstrumentSpec(cid_a, "crypto", "USDT", qty_step=0.001, contract_multiplier=1.0, min_qty=0.001, instrument_kind="linear_perp", venue="BINANCE"),
        cid_b: InstrumentSpec(cid_b, "crypto", "USDT", qty_step=0.001, contract_multiplier=1.0, min_qty=0.001, instrument_kind="linear_perp", venue="SYNVENUE"),
    }
    meta_rows = [
        {"instrument_id": cid, "exchange": sp.venue, "asset_class": "crypto", "calendar_id": "UTC_24X7", "timezone": "UTC",
         "point_value": 1.0, "qty_step": 0.001, "min_qty": 0.001, "instrument_kind": "linear_perp", "venue": sp.venue, "settlement_currency": "USDT"}
        for cid, sp in specs.items()
    ]
    env = _export_pack_and_snapshot(
        tmp_path / "multi_venue", profile=profile, cal=cal, bars_df=bars_df, meta_rows=meta_rows,
        signal_rows=sig_rows, specs=specs, slot_id="multi_venue_syn", frequency="4h",
        start=sessions[0], end=sessions[-1], aux_tables={"mark_and_index_bars": mark_df, "funding_rates": fund_df},
    )
    # Persist mark_and_index_bars & funding_rates into DuckDB so public backtest CLI exports & reconciles end-to-end.
    with duckdb.connect(str(env["db_path"])) as conn:
        conn.register("_mark_df", mark_df)
        conn.execute("CREATE TABLE main.mark_and_index_bars AS SELECT * FROM _mark_df")
        conn.unregister("_mark_df")
        conn.register("_fund_df", fund_df)
        conn.execute("CREATE TABLE main.funding_rates AS SELECT * FROM _fund_df")
        conn.unregister("_fund_df")

    venue_caps = {"BINANCE": 1_000.0, "SYNVENUE": 5_000.0}
    cfg_path = tmp_path / "multi_venue_bt.json"
    cfg_path.write_text(json.dumps({
        "backtest": {
            "rules_path": str(rules_path),
            "initial_capital": 6_000.0,
            "margin_mode": "cross",
            "liquidation_fee_rate": 0.005,
            "venue_capitals": venue_caps,
            "weight_tolerance": 0.05,
            "futures_execution": {"leverage": 9.5},
        },
    }), encoding="utf-8")
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps(env["bindings"]))
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *_a, **_kw: env["slot"])
    rc = harness_cli.main([
        "backtest", "--bundle", str(env["pack_dir"]), "--config", str(cfg_path),
        "--start-date", sessions[0], "--end-date", sessions[-1],
        "--output-root", str(tmp_path / "mv_cli_out"),
    ])
    cli_res = json.loads(capsys.readouterr().out)
    assert rc == 0 and cli_res["ok"] is True, cli_res.get("error")
    assert cli_res["backend"] == "crypto_perp_native"
    assert all(c["passed"] for c in cli_res["metrics"]["import_checks"])
    rec_path = Path(next(a["path"] for a in cli_res["artifacts"] if a["artifact_type"] == "execution_record"))
    rec = read_execution_record(rec_path)
    # BINANCE is liquidated while SYNVENUE stays completely intact (no cross-venue contagion!).
    assert any(fid.startswith("liq-close-") for fid in rec.fills["fill_id"].to_pylist())
    eod_pos = {(r.session_date, r.instrument_id): r.qty for r in rec.daily_positions.to_pandas().itertuples(index=False)}
    assert eod_pos[("2026-03-10", cid_a)] == 0.0
    assert eod_pos[("2026-03-11", cid_b)] > 0.0
    diag = json.loads((rec_path.parent / "diagnostics.json").read_text(encoding="utf-8"))
    assert diag["liquidation_count"] == 1

    # Nautilus multi-venue same-UTC same-USDT staging works, and cross-currency fails closed.
    mv_spot_rules = tmp_path / "mv_spot_rules.json"
    mv_spot_raw = json.dumps({
        "schema_version": "execution_rules.v1",
        "price_limit_model": {"enabled": False},
        "defaults": {"spot": {"fee_mode": "notional_rate", "fee_open": 0.001, "fee_close": 0.001, "fee_close_today": 0.001, "margin_rate": 1.0, "tick_size": 0.01}},
    }).encode("utf-8")
    mv_spot_rules.write_bytes(mv_spot_raw)
    spot_inst_specs = {
        c: InstrumentSpec(c, "crypto", "USDT", qty_step=0.001, contract_multiplier=1.0, min_qty=0.001, instrument_kind="spot", venue=v, settlement_currency="USDT")
        for c, v in ((cid_a, "BINANCE"), (cid_b, "SYNVENUE"))
    }
    spot_slot = _make_stub_slot(slot_id="multi_venue_syn", cal=cal, profile=profile, specs=spot_inst_specs, frequency="4h")
    spot_specs = {
        c: ContractSpecRecord(c, multiplier=1.0, qty_step=0.001, min_qty=0.001, instrument_kind="spot", venue=v, settlement_currency="USDT")
        for c, v in ((cid_a, "BINANCE"), (cid_b, "SYNVENUE"))
    }
    mv_job = tmp_path / "job_multi_venue"
    NautilusBackendAdapter().prepare_job(
        mv_job,
        {
            "backend_id": BackendId.NAUTILUS.value, "bundle_hash": env["bundle_hash"],
            "snapshot_manifest_sha256": env["snap"].manifest_sha256, "run_key": "4" * 64,
            "output_record_dir": str(tmp_path / "out_mv"),
            "run_spec": {"initial_capital": 6_000.0, "venue_capitals": venue_caps, "rules_sha256": hashlib.sha256(mv_spot_raw).hexdigest()},
        },
        {
            "signal_pack": env["pack_dir"], "snapshot_dir": env["snap"].snapshot_dir,
            "slot": spot_slot, "contract_specs": spot_specs, "rules_file": mv_spot_rules,
        },
    )
    mv_staged = json.loads((mv_job / "run_spec.json").read_text(encoding="utf-8"))
    assert mv_staged["venue_capitals"] == venue_caps and mv_staged["settlement_currency"] == "USDT"
    bad_ccy_specs = {**spot_specs, cid_b: ContractSpecRecord(cid_b, multiplier=1.0, qty_step=0.001, min_qty=0.001, instrument_kind="spot", venue="SYNVENUE", settlement_currency="USDC")}
    with pytest.raises(BacktestBackendError, match="single shared settlement_currency"):
        NautilusBackendAdapter().prepare_job(
            tmp_path / "job_mv_bad_ccy",
            {
                "backend_id": BackendId.NAUTILUS.value, "bundle_hash": env["bundle_hash"],
                "snapshot_manifest_sha256": env["snap"].manifest_sha256, "run_key": "5" * 64,
                "output_record_dir": str(tmp_path / "out_mv_bad"),
                "run_spec": {"initial_capital": 6_000.0, "venue_capitals": venue_caps, "rules_sha256": hashlib.sha256(mv_spot_raw).hexdigest()},
            },
            {
                "signal_pack": env["pack_dir"], "snapshot_dir": env["snap"].snapshot_dir,
                "slot": spot_slot, "contract_specs": bad_ccy_specs, "rules_file": mv_spot_rules,
            },
        )


# ---------------------------------------------------------------------------
# Group E: Synthetic NERE-3151 + S05 Pipeline (0.001 step / 4 capitals / 365 / drop-Top-3 / ΔSR)
# ---------------------------------------------------------------------------


def test_crypto_perp_batch_reads_native_min_notional_counter(tmp_path: Path) -> None:
    """P1-5 regression: _extract_min_notional_rejects & _read_crypto_perp_diagnostics read native below_min_notional_events and reject symlinks/invalid types."""
    rec_dir = tmp_path / "execution_record"
    rec_dir.mkdir()
    diag_path = tmp_path / "diagnostics.json"
    diag_path.write_text(json.dumps({"below_min_notional_events": 6, "liquidation_count": 0}), encoding="utf-8")
    assert _extract_min_notional_rejects({}, rec_dir) == 6
    read_path, read_counts = bt_diag._read_crypto_perp_diagnostics(rec_dir)
    assert read_path == str(diag_path)
    assert read_counts["below_min_notional_events"] == 6
    assert read_counts["liquidation_count"] == 0
    assert _extract_min_notional_rejects({"diagnostics": read_counts}, None) == 6

    # Reject booleans and negative integers; reject symlinked diagnostics.json fail-closed.
    diag_path.write_text(json.dumps({"below_min_notional_events": True, "liquidation_count": -1}), encoding="utf-8")
    _, bad_counts = bt_diag._read_crypto_perp_diagnostics(rec_dir)
    assert bad_counts["below_min_notional_events"] is None
    assert bad_counts["liquidation_count"] is None
    assert _extract_min_notional_rejects({}, rec_dir) is None

    target_file = tmp_path / "outside.json"
    target_file.write_text(json.dumps({"below_min_notional_events": 9}), encoding="utf-8")
    diag_path.unlink()
    diag_path.symlink_to(target_file)
    sym_path, sym_counts = bt_diag._read_crypto_perp_diagnostics(rec_dir)
    assert sym_path is None and sym_counts["below_min_notional_events"] is None
    assert _extract_min_notional_rejects({}, rec_dir) is None


def test_synthetic_nere3151_s05_batch_capitals_drop_top3_and_delta_sharpe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _cals: dict[str, SessionCalendar]
) -> None:
    """Synthetic NERE-3151 + S05: default-runner $1k/$2k/$10k/$20k batch, cache/symlink guard, 0.001 step, 365, drop-Top-3, ΔSR."""
    cal = _cals["utc"]
    market = MARKETS_DIR / "crypto_binance_um_perp"
    profile = load_market_db_profile_yaml(market / "database.yaml")
    rules_path = market / "rules.yaml"
    cid_a, cid_b = "SYNUSDT.BINANCE", "1000SYNUSDT.BINANCE"
    sessions = [f"2026-03-{d:02d}" for d in range(10, 16)]  # 6 UTC_24X7 days
    # 6 daily spread events (ev0..ev5) with distinct PnLs; small weight on cid_b triggers min_notional=$15 at $1k tier!
    event_moves = [12.0, 8.0, 6.0, 3.0, 1.5, -4.0]

    def _px(cid: str, s: int, h: int, *_: Any) -> tuple[float, float, float, float]:
        if cid == cid_a:
            if h < 3:
                return (103.0, 103.5, 102.5, 103.0)
            p = 103.0 + event_moves[s]
            return (p, max(p, 103.0) + 0.5, min(p, 103.0) - 0.5, p)
        return (10.0, 10.1, 9.9, 10.0)

    bars_df, mark_df = _perp_bars_and_marks([cid_a, cid_b], sessions, price_fn=_px)
    fund_df = pd.DataFrame([
        {"instrument_id": cid, "timestamp_utc": _ts(f"{sess}T08:00:00Z"),
         "settlement_ts_utc": _ts(f"{sess}T08:00:00Z"),
         "available_at_utc": _ts(f"{sess}T08:00:00Z"), "funding_rate": 0.0001}
        for sess in sessions for cid in (cid_a, cid_b)
    ])
    sig_rows: list[dict[str, Any]] = []
    for s_idx, sess in enumerate(sessions):
        eid = f"s05_ev_{s_idx}"
        sig_rows.extend([
            {"timestamp_utc": _ts(f"{sess}T00:00:00Z"), "session_id": sess, "instrument_id": cid_a, "target_weight": 0.2, "leg_id": "main", "spread_group_id": eid},
            {"timestamp_utc": _ts(f"{sess}T00:00:00Z"), "session_id": sess, "instrument_id": cid_b, "target_weight": 0.01, "leg_id": "hedge", "spread_group_id": eid},
            {"timestamp_utc": _ts(f"{sess}T12:00:00Z"), "session_id": sess, "instrument_id": cid_a, "target_weight": 0.0, "leg_id": "main", "spread_group_id": eid},
            {"timestamp_utc": _ts(f"{sess}T12:00:00Z"), "session_id": sess, "instrument_id": cid_b, "target_weight": 0.0, "leg_id": "hedge", "spread_group_id": eid},
        ])
    specs = {
        cid_a: InstrumentSpec(cid_a, "crypto", "USDT", qty_step=0.001, contract_multiplier=1.0, min_qty=0.001, min_notional=15.0, instrument_kind="linear_perp", venue="BINANCE"),
        cid_b: InstrumentSpec(cid_b, "crypto", "USDT", qty_step=0.001, contract_multiplier=1.0, min_qty=0.001, min_notional=15.0, instrument_kind="linear_perp", venue="BINANCE"),
    }
    meta_rows = [
        {"instrument_id": cid, "exchange": "BINANCE", "asset_class": "crypto", "calendar_id": "UTC_24X7", "timezone": "UTC",
         "point_value": 1.0, "qty_step": 0.001, "min_qty": 0.001, "min_notional": 15.0, "instrument_kind": "linear_perp", "venue": "BINANCE", "settlement_currency": "USDT"}
        for cid in (cid_a, cid_b)
    ]
    env = _export_pack_and_snapshot(
        tmp_path / "s05_env", profile=profile, cal=cal, bars_df=bars_df, meta_rows=meta_rows,
        signal_rows=sig_rows, specs=specs, slot_id="s05_syn", frequency="4h",
        start=sessions[0], end=sessions[-1], aux_tables={"mark_and_index_bars": mark_df, "funding_rates": fund_df},
    )
    # Persist mark_and_index_bars & funding_rates into DuckDB so run_capital_batch runs the default _handle_backtest + importer end-to-end.
    with duckdb.connect(str(env["db_path"])) as conn:
        conn.register("_mark_df", mark_df)
        conn.execute("CREATE TABLE main.mark_and_index_bars AS SELECT * FROM _mark_df")
        conn.unregister("_mark_df")
        conn.register("_fund_df", fund_df)
        conn.execute("CREATE TABLE main.funding_rates AS SELECT * FROM _fund_df")
        conn.unregister("_fund_df")

    cfg_path = tmp_path / "s05_bt.json"
    cfg_path.write_text(json.dumps({
        "backtest": {
            "rules_path": str(rules_path),
            "margin_mode": "isolated",
            "weight_tolerance": 0.05,
        },
    }), encoding="utf-8")
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps(env["bindings"]))
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *_a, **_kw: env["slot"])

    batch = run_capital_batch(
        bundle=env["pack_dir"], output_root=tmp_path / "batch_out",
        capitals=DEFAULT_CAPITAL_TIERS, backend="crypto_perp_native",
        config=cfg_path, start_date=sessions[0], end_date=sessions[-1], weight_tolerance=0.05,
    )
    assert batch.all_ok, [(t.initial_capital, t.error) for t in batch.tiers if not t.ok]
    assert batch.capitals == (1000.0, 2000.0, 10000.0, 20000.0)
    by_cap = {t.initial_capital: t for t in batch.tiers}
    assert all(t.annual_trading_days == 365.0 for t in batch.tiers)
    # Non-linear capital effect read via real _handle_backtest + _extract_min_notional_rejects (no custom runner!).
    assert by_cap[1000.0].min_notional_rejected_count == 6
    assert by_cap[2000.0].min_notional_rejected_count == 0
    assert by_cap[10000.0].min_notional_rejected_count == 0
    assert by_cap[20000.0].min_notional_rejected_count == 0
    assert by_cap[1000.0].fill_count < by_cap[10000.0].fill_count

    # Verify _handle_backtest exposes metrics["diagnostics"], invalidates cache when diagnostics.json is missing,
    # and fails closed without clobbering target when diagnostics.json is replaced by a symlink.
    tier1k_rec_path = Path(by_cap[1000.0].execution_record_path)
    tier1k_diag_path = tier1k_rec_path.parent / "diagnostics.json"
    assert tier1k_diag_path.is_file()
    tier1k_diag_path.unlink()
    recompute_args = argparse.Namespace(
        bundle=str(env["pack_dir"]), backend="crypto_perp_native", config=str(cfg_path), slot="",
        market_db=None, start_date=sessions[0], end_date=sessions[-1], initial_capital=1000.0, book=1000.0,
        weight_tolerance=0.05, timeout_sec=None, env_root=None, execution_dir="",
        output_root=str(tmp_path / "batch_out"), run_id="cap_1k_recompute", json_out="", dry_run=False,
        strategy_ref=None, strategy_params=None,
    )
    recomputed = bt_handler._handle_backtest(recompute_args)
    assert recomputed.ok and recomputed.metrics["reused"] is False
    assert recomputed.metrics["diagnostics_path"] == str(tier1k_diag_path)
    assert recomputed.metrics["diagnostics"]["below_min_notional_events"] == 6
    assert tier1k_diag_path.is_file()

    # Symlinked diagnostics.json must fail closed without touching target file.
    sentinel = tmp_path / "symlink_target.json"
    sentinel.write_text('{"sentinel": true}', encoding="utf-8")
    tier1k_diag_path.unlink()
    tier1k_diag_path.symlink_to(sentinel)
    sym_res = bt_handler._handle_backtest(recompute_args)
    assert not sym_res.ok
    assert sentinel.read_text(encoding="utf-8") == '{"sentinel": true}'
    tier1k_diag_path.unlink()

    # drop-Top-3: attribution vs counterfactual_rerun on the $10k execution_record.v2, plus real 0.001 fractional qty check.
    rules = load_execution_rules(rules_path)
    rec_10k = read_execution_record(by_cap[10000.0].execution_record_path)
    main_qtys = [r.qty for r in rec_10k.fills.to_pandas().itertuples(index=False) if r.instrument_id == cid_a]
    assert any(q != int(q) for q in main_qtys)
    assert all(q * 1000 == pytest.approx(round(q * 1000)) for q in main_qtys)
    drop_attr = analyze_drop_top_k(rec_10k, k=3, mode="attribution", book=10_000.0, capital_base=10_000.0, session_calendar=cal)
    assert drop_attr.dropped_event_ids == ("s05_ev_0", "s05_ev_1", "s05_ev_2")
    assert drop_attr.baseline_metrics.annual_trading_days == 365.0
    assert drop_attr.adjusted_metrics.returns < drop_attr.baseline_metrics.returns

    def _counterfactual_rerun(dropped_ids: tuple[str, ...]) -> Any:
        kept_sigs = [r for r in sig_rows if r["spread_group_id"] not in set(dropped_ids)]
        cf_env = _export_pack_and_snapshot(
            tmp_path / "s05_cf", profile=profile, cal=cal, bars_df=bars_df, meta_rows=meta_rows,
            signal_rows=kept_sigs, specs=specs, slot_id="s05_cf", frequency="4h",
            start=sessions[0], end=sessions[-1], aux_tables={"mark_and_index_bars": mark_df, "funding_rates": fund_df},
        )
        cf_out = run_crypto_perp_backtest(
            record_dir=tmp_path / "s05_cf_rec", snapshot_dir=cf_env["snap"], signal_pack=cf_env["pack_dir"],
            slot=cf_env["slot"], contract_specs=cf_env["specs"], rules=rules,
            config=CryptoPerpConfig(initial_capital=10_000.0, margin_mode="isolated"),
            bundle_hash=cf_env["bundle_hash"], signal_file_sha256=cf_env["sig_sha"],
            snapshot_manifest_sha256=cf_env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
        )
        return read_execution_record(cf_out.record_dir)

    cf_rec = _counterfactual_rerun(drop_attr.dropped_event_ids)
    drop_cf = analyze_drop_top_k(
        rec_10k, k=3, mode="counterfactual_rerun", book=10_000.0, capital_base=10_000.0,
        session_calendar=cal, counterfactual_record=cf_rec,
    )
    assert drop_attr.mode == "attribution" and drop_cf.mode == "counterfactual_rerun"
    assert drop_cf.dropped_event_ids == drop_attr.dropped_event_ids
    assert drop_cf.adjusted_metrics.annual_trading_days == 365.0
    assert drop_cf.adjusted_metrics.returns < drop_cf.baseline_metrics.returns
    cf_direct_pm = compute_record_metrics(cf_rec, book=10_000.0, capital_base=10_000.0, session_calendar=cal)
    assert drop_cf.adjusted_metrics.returns == pytest.approx(cf_direct_pm.returns, rel=1e-12, abs=1e-12)

    # Unified UTC_24X7 ΔSR comparing candidate ($10k) vs a synthetic benchmark record on the same UTC axis.
    bench_pnls = [40.0, -20.0, 35.0, -15.0, 30.0, 10.0]
    bench_rec = write_execution_record(
        tmp_path / "bench_rec",
        fills=_empty_tbl("fills"), daily_positions=_empty_tbl("daily_positions"),
        equity=pa.Table.from_pylist([
            {"timestamp_utc": _ts(f"{d}T23:59:59Z"), "session_date": d, "equity": 10_000.0 + float(e), "pnl": float(p)}
            for d, e, p in zip(sessions, np.cumsum(bench_pnls), bench_pnls)
        ], schema=TABLE_SCHEMAS["equity"]),
        costs=pa.Table.from_pylist([{"session_date": d, "commission": 0.0, "slippage": 0.0, "other": 0.0} for d in sessions], schema=TABLE_SCHEMAS["costs"]),
        cashflows=empty_cashflows_table(),
        bundle_hash="a" * 64, signal_file_sha256="b" * 64, snapshot_manifest_sha256="c" * 64,
        backend_id=BackendId.CRYPTO_PERP_NATIVE, backend_version="0.1.0", backend_config_sha256=_CFG_SHA,
        periods_per_year=365.0, calendar_id="UTC_24X7",
    )
    dsr = compute_delta_sharpe(
        rec_10k, read_execution_record(bench_rec), session_calendar=cal,
        w_base=0.5, w_cand=0.5, start_date=sessions[0], end_date=sessions[-1],
    )
    assert dsr.status == "ok"
    assert dsr.calendar_id == "UTC_24X7" and dsr.annual_trading_days == 365.0
    assert dsr.n_valid_overlap == 6
    # Independent sqrt(365) UTC-axis ΔSR reference check (constant capital_base=10,000, matching portfolio_analysis).
    cand_pnl = rec_10k.equity.to_pandas().set_index("session_date")["pnl"].reindex(sessions).to_numpy(float)
    cand_r = cand_pnl / 10_000.0
    bench_r = np.asarray(bench_pnls, dtype=float) / 10_000.0
    blend_r = 0.5 * bench_r + 0.5 * cand_r
    _sr365 = lambda arr: float(np.mean(arr) / np.std(arr, ddof=1) * math.sqrt(365.0))
    assert dsr.benchmark_sharpe == pytest.approx(_sr365(bench_r), rel=1e-12, abs=1e-12)
    assert dsr.blended_sharpe == pytest.approx(_sr365(blend_r), rel=1e-12, abs=1e-12)
    assert dsr.delta_sharpe == pytest.approx(_sr365(blend_r) - _sr365(bench_r), rel=1e-12, abs=1e-12)


# ---------------------------------------------------------------------------
# Group F: 3 Contract-Reserved Fail-Closed Verifications
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("reserved_label", "inst_kind", "pnl_model"), [
    ("inverse_pnl_model", "inverse_perp", "inverse"),
    ("option_instrument_kind", "option", "linear"),
])
def test_reserved_fail_closed_inverse_and_option_rejected_by_all_engines(
    tmp_path: Path, _cals: dict[str, SessionCalendar], reserved_label: str, inst_kind: str, pnl_model: str
) -> None:
    """Fail-Closed #1 & #2: pnl_model='inverse' and instrument_kind='option' rejected by Nautilus, crypto_perp_native & VectorBT."""
    cal = _cals["utc"]
    cid = "SYNUSD.BINANCE"
    profile = MarketDbProfile(
        schema_version=1, db_id=f"res_{reserved_label}", market_domain=f"custom:res_{reserved_label}",
        allowed_slot_providers=("duckdb_table",), asset_classes=("crypto",), exchanges=("BINANCE",),
        exchange_aliases={}, timezone="UTC", calendar_id="UTC_24X7", calendar_source="builtin",
        calendar_coverage="2026-03-09..2026-03-18", instrument_id_pattern=r"^[A-Z0-9]+\.BINANCE$",
        currency="USDT", frequencies=("4h",), session_views=("ETH",),
        market_rules={"st_filter": False, "price_limit": False, "t_plus": 0},
        default_execution_profile="close_to_close", created_at_utc="2026-03-09T00:00:00Z",
    )
    bars_df, mark_df = _perp_bars_and_marks([cid], ["2026-03-10"], price_fn=lambda *_: (100.0, 101.0, 99.0, 100.0))
    sig_rows = [{"timestamp_utc": _ts("2026-03-10T00:00:00Z"), "session_id": "2026-03-10", "instrument_id": cid, "target_weight": 0.5}]
    specs = {cid: InstrumentSpec(cid, "crypto", "USDT", qty_step=0.01, instrument_kind=inst_kind, pnl_model=pnl_model, venue="BINANCE")}
    meta_rows = [{"instrument_id": cid, "exchange": "BINANCE", "asset_class": "crypto", "calendar_id": "UTC_24X7", "timezone": "UTC",
                  "point_value": 1.0, "qty_step": 0.01, "instrument_kind": inst_kind, "pnl_model": pnl_model, "venue": "BINANCE"}]
    env = _export_pack_and_snapshot(
        tmp_path / reserved_label, profile=profile, cal=cal, bars_df=bars_df, meta_rows=meta_rows,
        signal_rows=sig_rows, specs=specs, slot_id=f"slot_{reserved_label}", frequency="4h",
        start="2026-03-10", end="2026-03-10", aux_tables={"mark_and_index_bars": mark_df},
    )
    # 1. crypto_perp_native rejects fail-closed.
    with pytest.raises(BacktestBackendError, match="fail-closed"):
        run_crypto_perp_backtest(
            record_dir=tmp_path / f"rec_{reserved_label}", snapshot_dir=env["snap"], signal_pack=env["pack_dir"],
            slot=env["slot"], contract_specs=env["specs"],
            bundle_hash=env["bundle_hash"], signal_file_sha256=env["sig_sha"],
            snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
        )
    # 2. NautilusBackendAdapter rejects fail-closed before launching subprocess.
    rules_path = tmp_path / f"rules_{reserved_label}.json"
    rules_raw = json.dumps({
        "schema_version": "execution_rules.v1",
        "price_limit_model": {"enabled": False},
        "defaults": {"spot": {"fee_mode": "notional_rate", "fee_open": 0.001, "fee_close": 0.001, "fee_close_today": 0.001, "margin_rate": 0.1, "tick_size": 0.01}},
    }).encode("utf-8")
    rules_path.write_bytes(rules_raw)
    with pytest.raises(BacktestBackendError, match="fail-closed"):
        NautilusBackendAdapter().prepare_job(
            tmp_path / f"job_{reserved_label}",
            {
                "backend_id": BackendId.NAUTILUS.value, "bundle_hash": env["bundle_hash"],
                "snapshot_manifest_sha256": env["snap"].manifest_sha256, "run_key": "3" * 64,
                "output_record_dir": str(tmp_path / f"out_{reserved_label}"),
                "run_spec": {"initial_capital": 10_000.0, "rules_sha256": hashlib.sha256(rules_raw).hexdigest()},
            },
            {
                "signal_pack": env["pack_dir"], "snapshot_dir": env["snap"].snapshot_dir,
                "slot": env["slot"], "contract_specs": env["loaded_specs"], "rules_file": rules_path,
            },
        )
    # 3. VectorBT futures simulator rejects fail-closed.
    dates = pd.bdate_range("2026-03-02", periods=3)
    slot_vbt, _, px_df = _build_roll_slot(
        dates, root_sym="SYN", old_cid=cid, new_cid=cid, currency="USDT", cal_id="UTC_24X7", multiplier=1.0, delta=0.0, roll_idx=2,
    )
    slot_vbt.universe = SimpleNamespace(
        resolve_active_contract=lambda *a, **k: cid,
        instrument_spec=lambda _c: specs[cid],
    )
    with pytest.raises(ValueError, match="Unsupported"):
        simulate_futures_contract_portfolio(
            target_weights=pd.DataFrame({"SYN": [0.2, 0.2, 0.0]}, index=dates),
            price_aligned=px_df, open_aligned=px_df, use_open=True, slot=slot_vbt, frequency="1d",
            init_cash=100_000.0, buy_cost_rate=0.0, sell_cost_rate=0.0, slippage=0.0,
            config=FuturesExecutionConfig(execution_mode="futures_contract", margin_rate=0.1),
        )


def test_reserved_external_defi_execution_record_v2_end_to_end_and_v1_retired(
    tmp_path: Path, _cals: dict[str, SessionCalendar]
) -> None:
    """Fail-Closed #3: External DeFi execution_record.v2 (with gas/interest cashflows) passes importer -> metrics -> portfolio_analysis -> dashboard; v1 fails closed."""
    cal = _cals["utc"]
    profile = load_market_db_profile_yaml(MARKETS_DIR / "crypto_binance_um_perp" / "database.yaml")
    cid = "SYNUSDT.BINANCE"
    sessions = ["2026-03-10", "2026-03-11", "2026-03-12"]
    bars_df, _ = _perp_bars_and_marks(
        [cid], sessions, hours=(0,), freq="1d",
        price_fn=lambda c, s, *_: (100.0 + 2.0 * s, 102.0 + 2.0 * s, 99.0 + 2.0 * s, 101.0 + 2.0 * s),
    )
    sig_rows = [
        {"timestamp_utc": _ts("2026-03-10T00:00:00Z"), "session_id": "2026-03-10", "instrument_id": cid, "target_weight": 0.5},
        {"timestamp_utc": _ts("2026-03-11T00:00:00Z"), "session_id": "2026-03-11", "instrument_id": cid, "target_weight": 0.5},
        {"timestamp_utc": _ts("2026-03-12T00:00:00Z"), "session_id": "2026-03-12", "instrument_id": cid, "target_weight": 0.0},
    ]
    specs = {cid: InstrumentSpec(cid, "crypto", "USDT", qty_step=0.001, contract_multiplier=1.0, min_qty=0.001, instrument_kind="spot", venue="BINANCE")}
    meta_rows = [{"instrument_id": cid, "exchange": "BINANCE", "asset_class": "crypto", "calendar_id": "UTC_24X7", "timezone": "UTC",
                  "point_value": 1.0, "qty_step": 0.001, "instrument_kind": "spot", "venue": "BINANCE", "settlement_currency": "USDT"}]
    env = _export_pack_and_snapshot(
        tmp_path / "defi_env", profile=profile, cal=cal, bars_df=bars_df, meta_rows=meta_rows,
        signal_rows=sig_rows, specs=specs, slot_id="defi_ext", frequency="1d", start=sessions[0], end=sessions[-1],
    )
    # External simulator writes execution_record.v2 directly with gas + interest cashflows.
    init_cap, qty = 10_000.0, 50.0
    # Day0: buy 50 @ 100, close=101 (+50), gas=-2.0 => pnl=+48.0, eq=10048.0
    # Day1: hold 50 (101->103 => +100), interest=+15.0 => pnl=+115.0, eq=10163.0
    # Day2: sell 50 @ 104 (103->104 => +50), gas=-2.0 => pnl=+48.0, eq=10211.0
    run_root = tmp_path / "dash_runs"
    run_dir = run_root / "ext_defi_run"
    rec_dir = write_execution_record(
        run_dir / "execution_record",
        fills=pa.Table.from_pylist([
            {"fill_id": "df1", "timestamp_utc": _ts("2026-03-10T00:00:00Z"), "instrument_id": cid, "side": "BUY", "qty": qty, "price": 100.0, "multiplier": 1.0, "fee": 0.0, "leg_id": "lp", "spread_group_id": "defi_lp_1"},
            {"fill_id": "df2", "timestamp_utc": _ts("2026-03-12T00:00:00Z"), "instrument_id": cid, "side": "SELL", "qty": qty, "price": 104.0, "multiplier": 1.0, "fee": 0.0, "leg_id": "lp", "spread_group_id": "defi_lp_1"},
        ], schema=TABLE_SCHEMAS["fills"]),
        daily_positions=pa.Table.from_pylist([
            {"session_date": "2026-03-10", "instrument_id": cid, "qty": qty},
            {"session_date": "2026-03-11", "instrument_id": cid, "qty": qty},
            {"session_date": "2026-03-12", "instrument_id": cid, "qty": 0.0},
        ], schema=TABLE_SCHEMAS["daily_positions"]),
        equity=pa.Table.from_pylist([
            {"timestamp_utc": _ts("2026-03-10T23:59:59Z"), "session_date": "2026-03-10", "equity": 10_048.0, "pnl": 48.0},
            {"timestamp_utc": _ts("2026-03-11T23:59:59Z"), "session_date": "2026-03-11", "equity": 10_163.0, "pnl": 115.0},
            {"timestamp_utc": _ts("2026-03-12T23:59:59Z"), "session_date": "2026-03-12", "equity": 10_211.0, "pnl": 48.0},
        ], schema=TABLE_SCHEMAS["equity"]),
        costs=pa.Table.from_pylist([{"session_date": d, "commission": 0.0, "slippage": 0.0, "other": 0.0} for d in sessions], schema=TABLE_SCHEMAS["costs"]),
        cashflows=pa.Table.from_pylist([
            {"cashflow_id": "cf-gas-1", "timestamp_utc": _ts("2026-03-10T00:00:00Z"), "session_date": "2026-03-10", "instrument_id": cid, "venue": "BINANCE", "kind": "gas", "amount": -2.0, "currency": "USDT", "fx_rate_to_base": 1.0},
            {"cashflow_id": "cf-int-1", "timestamp_utc": _ts("2026-03-11T12:00:00Z"), "session_date": "2026-03-11", "instrument_id": cid, "venue": "BINANCE", "kind": "interest", "amount": 15.0, "currency": "USDT", "fx_rate_to_base": 1.0},
            {"cashflow_id": "cf-gas-2", "timestamp_utc": _ts("2026-03-12T00:00:00Z"), "session_date": "2026-03-12", "instrument_id": cid, "venue": "BINANCE", "kind": "gas", "amount": -2.0, "currency": "USDT", "fx_rate_to_base": 1.0},
        ], schema=TABLE_SCHEMAS["cashflows"]),
        bundle_hash=env["bundle_hash"], signal_file_sha256=env["sig_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.CRYPTO_PERP_NATIVE,
        backend_version="external_defi_sim:1.0", backend_config_sha256=_CFG_SHA,
        periods_per_year=365.0, calendar_id="UTC_24X7",
    )
    # 1. Importer accepts external v2 record + cashflows.
    imp = import_execution_record(
        rec_dir, signal_pack=env["pack_dir"], snapshot_manifest=env["snap"], market_db=env["profile"].db_id,
        data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(initial_capital=init_cap, weight_tolerance=0.05),
    )
    assert imp.ok, f"external DeFi import failed: {imp.failed_check_id}: {imp.error}"
    rec = read_execution_record(rec_dir)
    # 2. Metrics + portfolio_analysis (drop-Top-k & ΔSR) accept external v2 record.
    pm = compute_record_metrics(rec, book=init_cap, capital_base=init_cap, session_calendar=cal)
    assert pm.annual_trading_days == 365.0 and pm.sharpe is not None
    drop = analyze_drop_top_k(rec, k=1, mode="attribution", book=init_cap, capital_base=init_cap, session_calendar=cal)
    assert drop.dropped_event_ids == ("defi_lp_1",)
    dsr_ext = compute_delta_sharpe(
        rec, rec, session_calendar=cal, w_base=0.5, w_cand=0.5, start_date=sessions[0], end_date=sessions[-1],
    )
    assert dsr_ext.status == "ok" and dsr_ext.delta_sharpe == pytest.approx(0.0, abs=1e-12)
    # 3. Dashboard portfolio_adapter renders external v2 record cleanly with matching 365 annualization.
    (run_dir / "run_meta.json").write_text(json.dumps({"calendar_id": "UTC_24X7"}), encoding="utf-8")
    detail = dash_pa.build_backtest_detail_payload(run_root, "ext_defi_run")
    assert detail["kpis"]["annualization_basis"] == "explicit:periods_per_year"
    assert math.isfinite(detail["kpis"]["sharpe"])
    assert detail["kpis"]["sharpe"] == pytest.approx(pm.sharpe, rel=1e-2, abs=1e-2)

    # 4. Retired execution_record.v1 is rejected fail-closed.
    v1_dir = tmp_path / "v1_retired"
    v1_dir.mkdir()
    rec_meta = json.loads((rec_dir / "record.json").read_text(encoding="utf-8"))
    rec_meta["schema_version"] = "execution_record.v1"
    rec_meta["tables"].pop("cashflows", None)
    (v1_dir / "record.json").write_text(json.dumps(rec_meta), encoding="utf-8")
    for tbl in ("fills", "daily_positions", "equity", "costs"):
        (v1_dir / f"{tbl}.parquet").write_bytes((rec_dir / f"{tbl}.parquet").read_bytes())
    with pytest.raises(RetiredExecutionRecordError, match="execution_record.v1"):
        read_execution_record(v1_dir)


# ---------------------------------------------------------------------------
# Group G: Explicit Spec-First C1 (I1 Prefix Invariance) & C2 (I2 Calendars)
# ---------------------------------------------------------------------------


def test_c1_i1_prefix_invariance_with_pit_events_and_funding_rates(
    tmp_path: Path, _cals: dict[str, SessionCalendar]
) -> None:
    """C1 (I1) + P1-3: Same full synthetic source (incl. late-published pit_events & future funding) -> truncated vs full matches on t < cutoff."""
    cal = _cals["utc"]
    profile = load_market_db_profile_yaml(MARKETS_DIR / "crypto_binance_um_perp" / "database.yaml")
    cid = "SYNUSDT.BINANCE"
    s_trunc = ["2026-03-10", "2026-03-11"]
    s_full = ["2026-03-10", "2026-03-11", "2026-03-12", "2026-03-13"]
    cutoff = _ts("2026-03-12T00:00:00Z")
    specs = {cid: InstrumentSpec(cid, "crypto", "USDT", qty_step=0.001, contract_multiplier=1.0, min_qty=0.001, instrument_kind="linear_perp", venue="BINANCE")}
    meta_rows = [{"instrument_id": cid, "exchange": "BINANCE", "asset_class": "crypto", "calendar_id": "UTC_24X7", "timezone": "UTC",
                  "point_value": 1.0, "qty_step": 0.001, "min_qty": 0.001, "instrument_kind": "linear_perp", "venue": "BINANCE", "settlement_currency": "USDT"}]
    rules = load_execution_rules(MARKETS_DIR / "crypto_binance_um_perp" / "rules.yaml")

    # Single shared full synthetic source with extreme future bars, future funding, and late-published PIT shock (event_ts on Mar 11, available_at on Mar 12).
    def _px(c: str, s: int, h: int, *_: Any) -> tuple[float, float, float, float]:
        if s < 2:
            p = 100.0 + 0.5 * (s * 6 + h)
            return (p, p + 0.5, p - 0.5, p + 0.2)
        return (9999.0, 10009.0, 9989.0, 9999.0)

    full_bars, full_marks = _perp_bars_and_marks([cid], s_full, price_fn=_px)
    full_fund = pd.DataFrame([
        {"instrument_id": cid, "timestamp_utc": _ts(f"{sess}T{h:02d}:00:00Z"),
         "settlement_ts_utc": _ts(f"{sess}T{h:02d}:00:00Z"),
         "available_at_utc": _ts(f"{sess}T{h:02d}:00:00Z"),
         "funding_rate": 0.0003 if s_i < 2 else 0.5}
        for s_i, sess in enumerate(s_full) for h in (0, 8, 16)
        if not (s_i == 0 and h == 0)
    ])
    full_pit_src = pd.DataFrame([
        {"instrument_id": cid, "event_type": "note", "event_ts_utc": _ts("2026-03-10T04:00:00Z"),
         "available_at_utc": _ts("2026-03-10T04:00:00Z"), "value": 1.0},
        {"instrument_id": cid, "event_type": "shock", "event_ts_utc": _ts("2026-03-11T04:00:00Z"),
         "available_at_utc": _ts("2026-03-12T00:00:00Z"), "value": 1e6},
    ])

    def _run_window(sessions: list[str], tag: str) -> Any:
        sig_rows = [
            {"timestamp_utc": _ts("2026-03-10T00:00:00Z"), "session_id": "2026-03-10", "instrument_id": cid, "target_weight": 0.4},
            {"timestamp_utc": _ts("2026-03-11T00:00:00Z"), "session_id": "2026-03-11", "instrument_id": cid, "target_weight": 0.6},
        ]
        if len(sessions) > 2:
            sig_rows.append({"timestamp_utc": _ts("2026-03-12T00:00:00Z"), "session_id": "2026-03-12", "instrument_id": cid, "target_weight": 0.1})
        env = _export_pack_and_snapshot(
            tmp_path / f"c1_{tag}", profile=profile, cal=cal, bars_df=full_bars, meta_rows=meta_rows,
            signal_rows=sig_rows, specs=specs, slot_id=f"c1_{tag}", frequency="4h",
            start=sessions[0], end=sessions[-1],
            aux_tables={"mark_and_index_bars": full_marks, "funding_rates": full_fund, "pit_events": full_pit_src},
        )
        out = run_crypto_perp_backtest(
            record_dir=tmp_path / f"c1_rec_{tag}", snapshot_dir=env["snap"], signal_pack=env["pack_dir"],
            slot=env["slot"], contract_specs=env["specs"], rules=rules,
            config=CryptoPerpConfig(initial_capital=10_000.0, margin_mode="isolated"),
            bundle_hash=env["bundle_hash"], signal_file_sha256=env["sig_sha"],
            snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
        )
        return read_execution_record(out.record_dir), env["snap"]

    rec_trunc, snap_trunc = _run_window(s_trunc, "trunc")
    rec_pert, snap_pert = _run_window(s_full, "perturbed")

    def _pit(snap: Any) -> pd.DataFrame:
        rel = snap.manifest.tables["pit_events"]["relpath"]
        return pq.read_table(snap.snapshot_dir / rel).to_pandas()

    full_pit = _pit(snap_pert)
    assert full_pit["event_type"].tolist() == ["note", "shock"]
    pd.testing.assert_frame_equal(_pit(snap_trunc), full_pit.loc[full_pit["available_at_utc"] < cutoff].reset_index(drop=True))
    for name, col, edge in (
        ("fills", "timestamp_utc", cutoff),
        ("daily_positions", "session_date", s_full[2]),
        ("equity", "session_date", s_full[2]),
        ("cashflows", "session_date", s_full[2]),
    ):
        full_df = getattr(rec_pert, name).to_pandas()
        prefix = full_df.loc[full_df[col] < edge].reset_index(drop=True)
        pd.testing.assert_frame_equal(getattr(rec_trunc, name).to_pandas(), prefix, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize(("label", "cal_id", "cid", "exch", "asset", "db_rel", "days", "ghost_start", "expected_ann"), [
    ("cn_holiday", "XSHG", "000001.XSHE", "XSHE", "equity", "cn_equity/database.yaml", ["2026-09-30", "2026-10-09"], "2026-10-01T01:30:00Z", 252.0),
    ("cme_dst", "CMEGlobex_Equity", "ES2606.CME", "CME", "futures", "cme_futures/database.yaml", ["2026-03-06", "2026-03-09"], "2026-03-07T18:00:00Z", 252.0),
    ("utc_midnight", "UTC_24X7", "SYNUSDT.BINANCE", "BINANCE", "crypto", "crypto_binance_um_perp/database.yaml", ["2026-03-06", "2026-03-07"], "2026-03-06T23:59:59.999999999Z", 365.0),
])
def test_c2_i2_calendar_consistency_snapshot_ghost_bar_filtering(
    tmp_path: Path,
    label: str,
    cal_id: str,
    cid: str,
    exch: str,
    asset: str,
    db_rel: str,
    days: list[str],
    ghost_start: str,
    expected_ann: float,
) -> None:
    """C2 (I2) + P1-4: Ghost bars on holiday/DST/midnight are stripped by snapshot export; calendar_hash & 252/365 hold."""
    prof = load_market_db_profile_yaml(MARKETS_DIR / db_rel)
    cal = SessionCalendar(cal_id, days[0], days[-1])
    assert calendar_annual_sessions(cal) == expected_ann
    starts = [pd.Timestamp(cal.session_on(d, "ETH").segments[0][0]).tz_convert("UTC") for d in days]
    ends = [pd.Timestamp(cal.session_on(d, "ETH").segments[-1][1]).tz_convert("UTC") for d in days]
    bars_df = pd.DataFrame([
        dict(instrument_id=cid, frequency="1d", timestamp_utc=ts, open=100.0, high=101.0, low=99.0, close=100.0, volume=1000.0)
        for ts in [*starts, _ts(ghost_start)]
    ])
    sig_rows = [{"timestamp_utc": starts[0], "session_id": days[0], "instrument_id": cid, "target_weight": 0.2}]
    specs = {
        cid: InstrumentSpec(
            cid, asset, prof.currency, qty_step=1.0,
            instrument_kind="dated_futures" if asset == "futures" else "spot",
            venue=exch, expiry_date=date(2026, 12, 31) if asset == "futures" else None,
        )
    }
    meta_rows = [{
        "instrument_id": cid, "exchange": exch, "asset_class": asset, "calendar_id": cal.calendar_id,
        "timezone": prof.timezone, "point_value": 1.0, "qty_step": 1.0,
        **({"contract_expiry": "2026-12-31", "product_root": "ES", "rth_reference_calendar": "CME Globex Equity"} if asset == "futures" else {}),
    }]
    env = _export_pack_and_snapshot(
        tmp_path / f"c2_{label}", profile=prof, cal=cal, bars_df=bars_df, meta_rows=meta_rows,
        signal_rows=sig_rows, specs=specs, slot_id=f"c2_{label}", frequency="1d", start=days[0], end=days[-1],
    )
    snap = env["snap"]
    rel = snap.manifest.tables["market_bars"]["relpath"]
    exported = pq.read_table(snap.snapshot_dir / rel).to_pandas()
    assert exported["timestamp_utc"].tolist() == starts
    assert exported["end_utc"].tolist() == ends
    assert snap.manifest.pit_metadata["calendar_hash"] == cal.calendar_hash
    if label == "cme_dst":
        assert starts[0].hour - starts[1].hour == 1 and ends[0].hour - ends[1].hour == 1
    elif label == "utc_midnight":
        assert str(cal.session_at(_ts("2026-03-07T00:00:00Z"), "ETH").session_date) == "2026-03-07"
        assert str(cal.session_at(_ts("2026-03-06T23:59:59.999999999Z"), "ETH").session_date) == "2026-03-06"
