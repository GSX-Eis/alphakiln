"""Spec-First C1-C5, invariant (I1/I2/I4/I5/I6), and CLI tests for crypto_perp_native (NERE-3175)."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
import json, math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from factor_synthesis.strategy_bundle import (
    BundleArtifactRef, StrategyBundle, StrategyFactorSpec, sha256_file, write_strategy_bundle,
)
from targets.signal_export import SignalExportTarget
from tools.agent_harness import cli as harness_cli, runner as harness_runner
from tools.agent_harness.handlers import _backtest_config as bt_cfg, _backtest_diagnostics as bt_diag, backtest as bt_handler
from tools.backtest_backends import (
    BacktestBackendError, ImportVerificationOptions, export_backtest_snapshot, get_backend, import_execution_record,
)
from tools.backtest_backends._l2_stream import L2BookMirror
from tools.backtest_backends.crypto_perp_native import (
    CryptoPerpConfig, CryptoPerpNativeBackendAdapter, CryptoPerpStrategy,
    LiquidationEvent, PerpContext, run_crypto_perp_backtest,
)
from tools.backtest_backends.importer import ImportCheckId, L2OrderbookStream, _L2BookSnapshot, load_contract_specs
from utils.bars.catalog import CatalogEntry, register_entry
from utils.contracts.execution_record import BackendId, TABLE_SCHEMAS, read_execution_record, write_execution_record
from utils.contracts.execution_rules import ExecutionRuleSet, parse_execution_rules
from utils.market_db import MarketDbProfile, init_market_db
from utils.session_calendar import SessionCalendar
from utils.slots.contracts import ExecutionProfile, InstrumentSpec

_S0, _S1, _S2 = "2026-03-10", "2026-03-11", "2026-03-12"
_CFG_SHA = "c" * 64


def _ts(iso: str) -> pd.Timestamp:
    return pd.Timestamp(iso, tz="UTC")


def _perp_rules(**kwargs: Any) -> ExecutionRuleSet:
    return parse_execution_rules(_perp_rule_data(**kwargs))


def _perp_rule_data(
    *, fill_kind: str = "bar_open", fee_rate: float = 0.0005, imr: float = 0.1, mmr: float = 0.05,
    settlement_hours: list[int] | None = None, kind: str = "linear_perp",
) -> dict[str, Any]:
    return {
        "schema_version": "execution_rules.v1",
        "fee_model": {"kind": "maker_taker", "supports_close_today": False, "stamp_duty_sell_rate": 0.0},
        "margin_model": {"kind": "isolated_cross_mmr", "liquidation_price_source": "mark_price"},
        "carry_model": {"kind": "funding_rate", **({"settlement_hours": settlement_hours} if settlement_hours else {})},
        "price_limit_model": {"enabled": False},
        "fill_model": {"kind": fill_kind, "t_plus": 0},
        "defaults": {
            kind: {
                "fee_mode": "notional_rate", "fee_open": fee_rate, "fee_close": fee_rate, "fee_close_today": fee_rate,
                "margin_rate": imr, "maintenance_margin_rate": mmr, "tick_size": 0.01, "point_value": 1.0,
            }
        },
        "products": {},
        "contracts": {},
    }


def _build_crypto_env(
    root: Path,
    *,
    bars_rows: list[dict[str, Any]],
    signal_rows: list[dict[str, Any]],
    specs: Mapping[str, dict[str, Any]],
    mark_df: pd.DataFrame | None = None,
    funding_df: pd.DataFrame | None = None,
    l2_df: pd.DataFrame | None = None,
    pit_events_df: pd.DataFrame | None = None,
    frequency: str = "4h",
    start: str = _S0,
    end: str = _S1,
    write_aux_to_db: bool = False,
    calendar: SessionCalendar | None = None,
) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    cal = calendar if calendar is not None else SessionCalendar("UTC_24X7", "2026-03-09", "2026-03-14")
    db_path = root / "crypto_perp.duckdb"
    profile = MarketDbProfile(
        schema_version=1, db_id="crypto_perp_syn", market_domain="custom:crypto_perp",
        allowed_slot_providers=("duckdb_table",), asset_classes=("crypto",), exchanges=("BINANCE", "VENUE_A", "VENUE_B"),
        exchange_aliases={}, timezone="UTC", calendar_id=cal.calendar_id, calendar_source="custom_schedule",
        calendar_coverage="2026-03-09..2026-03-14", instrument_id_pattern=r"^[A-Z0-9_]+\.(BINANCE|VENUE_A|VENUE_B)$",
        currency="USDT", frequencies=(frequency,), session_views=("ETH",),
        default_execution_profile="crypto_perp_sim",
        market_rules={"st_filter": False, "price_limit": False, "t_plus": 0},
        created_at_utc="2026-03-09T00:00:00Z",
    )
    inst_specs = {
        cid: InstrumentSpec(
            cid, "linear_perp", "USDT",
            qty_step=float(meta.get("qty_step", 0.01)),
            contract_multiplier=float(meta.get("multiplier", 1.0)),
            min_qty=float(meta.get("min_qty", meta.get("qty_step", 0.01))),
            min_notional=float(meta.get("min_notional", 0.0)),
            instrument_kind=meta.get("instrument_kind", "linear_perp"),
            venue=meta.get("venue", "BINANCE"),
            settlement_currency=meta.get("settlement_currency", "USDT"),
            pnl_model=meta.get("pnl_model", "linear"),
        )
        for cid, meta in specs.items()
    }

    init_market_db(db_path, profile)
    with duckdb.connect(str(db_path)) as conn:
        bars_df = pd.DataFrame(bars_rows)
        conn.register("bars_df", bars_df)
        conn.execute("CREATE TABLE main.bars_perp AS SELECT * FROM bars_df")
        conn.unregister("bars_df")
        register_entry(conn, CatalogEntry(frequency, "bars_perp", calendar_hash=cal.calendar_hash))
        meta_rows = [
            {
                "instrument_id": cid, "exchange": cid.rsplit(".", 1)[1], "asset_class": "crypto",
                "calendar_id": cal.calendar_id, "timezone": "UTC", "point_value": float(meta.get("multiplier", 1.0)),
                "qty_step": float(meta.get("qty_step", 0.01)), "min_qty": float(meta.get("min_qty", meta.get("qty_step", 0.01))),
                "min_notional": float(meta.get("min_notional", 0.0)),
                "instrument_kind": meta.get("instrument_kind", "linear_perp"),
                "venue": meta.get("venue", cid.rsplit(".", 1)[1]), "settlement_currency": meta.get("settlement_currency", "USDT"),
                "pnl_model": meta.get("pnl_model", "linear"),
            }
            for cid, meta in sorted(specs.items())
        ]
        meta_df = pd.DataFrame(meta_rows)
        conn.register("meta_df", meta_df)
        conn.execute("CREATE TABLE main.instrument_metadata AS SELECT * FROM meta_df")
        conn.unregister("meta_df")
        if write_aux_to_db:
            for tname, adf in (
                ("mark_and_index_bars", mark_df), ("funding_rates", funding_df),
                ("orderbook_l2", l2_df), ("pit_events", pit_events_df),
            ):
                if adf is not None:
                    conn.register("aux_tmp", adf)
                    conn.execute(f"CREATE TABLE main.{tname} AS SELECT * FROM aux_tmp")
                    conn.unregister("aux_tmp")

    slot = SimpleNamespace(
        slot_id="crypto_um_perp", slot_config_hash="a" * 64, adjustment_policy="none",
        calendar=cal, market_db_profile=profile,
        bar_feed=SimpleNamespace(view="ETH", provider_kind="crypto_perp"),
        universe=SimpleNamespace(instrument_spec=lambda cid: inst_specs[cid], specs=inst_specs),
    )
    src = root / "bundle_src"
    src.mkdir(parents=True, exist_ok=True)
    mf, rf, nf, ef = src / "w.json", src / "r.csv", src / "n.csv", src / "e.json"
    mf.write_text('{"index":{"models":[{"train_end":"2026-03-09","weights":{"f1":1.0},"feature_names":["f1"]}]},"metadata":{"method":"weighted_sum"}}\n', encoding="utf-8")
    rf.write_text("date,net_return\n2026-03-10,0.0\n", encoding="utf-8")
    nf.write_text("date,nav\n2026-03-10,1.0\n", encoding="utf-8")
    ef.write_text(json.dumps({"schema_version": "execution_result.v1", "command": "factor-synthesis", "run_id": "r1", "execution_id": "e1", "config_sha256": _CFG_SHA, "execution": {"expected": 1, "completed": 1, "failed": 0, "errors": [], "status": "succeeded"}, "metrics": {}, "artifacts": []}), encoding="utf-8")
    ep = ExecutionProfile("open", "open", 1, 0, "decimal", "endpoints_only", "cross_session", allow_short=True)
    bundle = StrategyBundle(
        strategy_id="crypto_perp_syn_strat", slot_id=slot.slot_id, slot_config_hash="1" * 64,
        calendar_hash=cal.calendar_hash, slot_data_fingerprint={"snapshot": slot.slot_id}, frequency=frequency,
        factors=(StrategyFactorSpec("f1", "3" * 64, frequency, "zscore", (), "factors.f1"),),
        synthesis_method="weighted_sum",
        model_artifacts=(BundleArtifactRef("models/w.json", sha256_file(mf), "model_bundle", mf.stat().st_size),),
        preprocessing_params={"preprocess": {"f1": "zscore"}}, random_seed=42,
        rebalance_config={"rebalance_freq": "daily", "selection_mode": "top_k", "top_k": 3},
        execution_profile=asdict(ep), universe_filter={"use_dynamic_pools": False}, allow_short=True,
        benchmark_instrument=None,
        performance_summary={"annual_return": 0.1, "sharpe_ratio": 1.0, "max_drawdown": -0.05, "annual_turnover": 1.0},
        backtest_returns=BundleArtifactRef("backtest/r.csv", sha256_file(rf), "backtest_returns", rf.stat().st_size),
        backtest_nav=BundleArtifactRef("backtest/n.csv", sha256_file(nf), "backtest_nav", nf.stat().st_size),
        execution_result_ref="provenance/e.json", execution_result_sha256=sha256_file(ef),
    )
    bdir = root / "bundle"
    write_strategy_bundle(bundle, bdir, source_files={"models/w.json": mf, "backtest/r.csv": rf, "backtest/n.csv": nf, "provenance/e.json": ef})
    sig_dir = root / "signal_pack"
    bindings = {"market_dbs": {profile.db_id: str(db_path)}}
    SignalExportTarget().export(bdir, sig_dir, target_positions=signal_rows, market_db=db_path, slot=slot, data_bindings=bindings)
    sig_manifest = json.loads((sig_dir / "deploy_manifest.json").read_text(encoding="utf-8"))
    sig_sha = next(e["sha256"] for e in sig_manifest["artifacts"] if e["path"] in ("target_positions.parquet", "target_positions.jsonl"))

    aux: dict[str, pd.DataFrame] = {}
    if mark_df is not None:
        aux["mark_and_index_bars"] = mark_df
    if funding_df is not None:
        aux["funding_rates"] = funding_df
    if l2_df is not None:
        aux["orderbook_l2"] = l2_df
    if pit_events_df is not None:
        aux["pit_events"] = pit_events_df
    snap = export_backtest_snapshot(
        sig_dir, root / "exec_snap", slot=slot, market_db=db_path, data_bindings=bindings,
        start_date=start, end_date=end, aux_tables=aux or None,
    )
    loaded_specs = load_contract_specs(sorted(specs), market_db=db_path, data_bindings=bindings, slot=slot)
    return dict(
        db_path=db_path, bindings=bindings, slot=slot, bundle=bundle, signal_dir=sig_dir,
        signal_sha=sig_sha, snap=snap, specs=loaded_specs, inst_specs=inst_specs,
    )


def _bars_4h(inst: str, sessions: list[str], px: float | dict[str, float]) -> list[dict[str, Any]]:
    rows = []
    for s in sessions:
        p = px[s] if isinstance(px, dict) else px
        for h in range(0, 24, 4):
            t = _ts(f"{s}T{h:02d}:00:00Z")
            rows.append({
                "instrument_id": inst, "timestamp_utc": t, "session_id": s, "frequency": "4h",
                "open": p, "high": p * 1.01, "low": p * 0.99, "close": p, "volume": 100.0,
            })
    return rows


def _mark_4h(inst: str, sessions: list[str], px_fn: Any) -> list[dict[str, Any]]:
    rows = []
    for s in sessions:
        for h in range(0, 24, 4):
            t0 = _ts(f"{s}T{h:02d}:00:00Z")
            t1 = t0 + pd.Timedelta(hours=4)
            lo, hi, cl = px_fn(s, h)
            rows.append({"instrument_id": inst, "timestamp_utc": t0, "end_utc": t1, "mark_open": cl, "mark_high": hi, "mark_low": lo, "mark_close": cl})
    return rows


# ---------------------------------------------------------------------------
# C1: I1 / I2 1h/4h/8h funding dedup, 00:00 UTC half-open boundary, I1 prefix
# ---------------------------------------------------------------------------

def test_c1_funding_1h_4h_8h_dedup_midnight_and_i1_prefix_invariance(tmp_path: Path) -> None:
    """C1 (I1/I2): mixed 1h/4h/8h funding deduplicates pushed rows, owns 00:00Z uniquely, passes importer, and is I1 prefix-invariant."""
    sessions = [_S0, _S1]
    specs = {"BTCUSDT.BINANCE": {"qty_step": 0.01}, "ETHUSDT.BINANCE": {"qty_step": 0.01}, "SOLUSDT.BINANCE": {"qty_step": 0.1}}
    bars = _bars_4h("BTCUSDT.BINANCE", sessions, 100.0) + _bars_4h("ETHUSDT.BINANCE", sessions, 50.0) + _bars_4h("SOLUSDT.BINANCE", sessions, 10.0)
    # Long BTC (+100 qty), Short ETH (-200 qty), Long SOL (+1000 qty) opened at S0 00:00Z on 100,000 capital.
    signals = [
        {"timestamp_utc": f"{_S0}T00:00:00Z", "session_id": _S0, "instrument_id": "BTCUSDT.BINANCE", "target_weight": 0.10},
        {"timestamp_utc": f"{_S0}T00:00:00Z", "session_id": _S0, "instrument_id": "ETHUSDT.BINANCE", "target_weight": -0.10},
        {"timestamp_utc": f"{_S0}T00:00:00Z", "session_id": _S0, "instrument_id": "SOLUSDT.BINANCE", "target_weight": 0.10},
    ]
    marks = pd.DataFrame(
        _mark_4h("BTCUSDT.BINANCE", sessions, lambda s, h: (100.0, 100.0, 100.0))
        + _mark_4h("ETHUSDT.BINANCE", sessions, lambda s, h: (50.0, 50.0, 50.0))
        + _mark_4h("SOLUSDT.BINANCE", sessions, lambda s, h: (10.0, 10.0, 10.0))
    )
    # Mixed 8h (BTC: 08:00, 16:00, S1 00:00), 4h (ETH: 04:00, 08:00, S1 00:00), 1h (SOL: 05:00, 06:00, S1 00:00)
    # Include exact duplicate rows AND 00:00Z midnight rows!
    fund_base = [
        {"instrument_id": "BTCUSDT.BINANCE", "timestamp_utc": _ts(f"{_S0}T08:00:00Z"), "funding_rate": 0.001},
        {"instrument_id": "BTCUSDT.BINANCE", "timestamp_utc": _ts(f"{_S0}T08:00:00Z"), "funding_rate": 0.001},  # dup push
        {"instrument_id": "BTCUSDT.BINANCE", "timestamp_utc": _ts(f"{_S0}T16:00:00Z"), "funding_rate": -0.0005},
        {"instrument_id": "BTCUSDT.BINANCE", "timestamp_utc": _ts(f"{_S1}T00:00:00Z"), "funding_rate": 0.002},  # midnight
        {"instrument_id": "BTCUSDT.BINANCE", "timestamp_utc": _ts(f"{_S1}T00:00:00Z"), "funding_rate": 0.002},  # dup midnight
        {"instrument_id": "ETHUSDT.BINANCE", "timestamp_utc": _ts(f"{_S0}T04:00:00Z"), "funding_rate": 0.001},
        {"instrument_id": "ETHUSDT.BINANCE", "timestamp_utc": _ts(f"{_S0}T08:00:00Z"), "funding_rate": 0.001},
        {"instrument_id": "ETHUSDT.BINANCE", "timestamp_utc": _ts(f"{_S1}T00:00:00Z"), "funding_rate": 0.001},
        {"instrument_id": "SOLUSDT.BINANCE", "timestamp_utc": _ts(f"{_S0}T05:00:00Z"), "funding_rate": 0.0005},
        {"instrument_id": "SOLUSDT.BINANCE", "timestamp_utc": _ts(f"{_S0}T06:00:00Z"), "funding_rate": 0.0005},
        {"instrument_id": "SOLUSDT.BINANCE", "timestamp_utc": _ts(f"{_S1}T00:00:00Z"), "funding_rate": 0.0005},
        {"instrument_id": "BTCUSDT.BINANCE", "timestamp_utc": _ts(f"{_S1}T08:00:00Z"), "funding_rate": 0.001},  # future T > S0
    ]
    rules = _perp_rules(fee_rate=0.0, settlement_hours=[1])
    cfg = CryptoPerpConfig(initial_capital=100_000.0, margin_mode="isolated")
    env = _build_crypto_env(tmp_path / "base", bars_rows=bars, signal_rows=signals, specs=specs, mark_df=marks, funding_df=pd.DataFrame(fund_base))
    res = run_crypto_perp_backtest(
        record_dir=tmp_path / "rec_base", snapshot_dir=env["snap"], signal_pack=env["signal_dir"], slot=env["slot"],
        contract_specs=env["specs"], rules=rules, config=cfg, bundle_hash=env["bundle"].bundle_hash,
        signal_file_sha256=env["signal_sha"], snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
    )
    assert res.diagnostics["duplicate_funding_rows_skipped"] == 2
    rec = read_execution_record(res.record_dir)
    cf = rec.cashflows.to_pandas()
    assert len(cf) == 10  # 12 rows - 2 duplicates
    # Midnight 2026-03-11T00:00:00Z belongs strictly to _S1 (never _S0).
    mid_rows = cf.loc[cf["timestamp_utc"] == _ts(f"{_S1}T00:00:00Z")]
    assert len(mid_rows) == 3 and set(mid_rows["session_date"]) == {_S1}
    # Check signs: BTC long pays (-10) on +0.001, receives (+5) on -0.0005; ETH short receives (+10) on +0.001.
    btc_s0 = cf.loc[(cf["instrument_id"] == "BTCUSDT.BINANCE") & (cf["session_date"] == _S0), "amount"].tolist()
    assert btc_s0 == pytest.approx([-10.0, 5.0])
    eth_s0 = cf.loc[(cf["instrument_id"] == "ETHUSDT.BINANCE") & (cf["session_date"] == _S0), "amount"].tolist()
    assert eth_s0 == pytest.approx([10.0, 10.0])

    # Independent importer reconciliation
    imp = import_execution_record(
        res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=100_000.0, valuation_price_source="mark_price", allow_close_liquidation=True,
            require_exact_open=False, margin_mode="isolated", margin_rates={c: 0.1 for c in specs},
            maintenance_margin_rates={c: 0.05 for c in specs},
        ),
    )
    assert imp.ok, imp.error

    # I1 Prefix Invariance (BOTH truncation to [_S0] AND future perturbation on _S1):
    # 1. Truncated window [_S0] must match _S0 prefix bit-for-bit across fills, daily_positions, equity, cashflows!
    bars_s0 = _bars_4h("BTCUSDT.BINANCE", [_S0], 100.0) + _bars_4h("ETHUSDT.BINANCE", [_S0], 50.0) + _bars_4h("SOLUSDT.BINANCE", [_S0], 10.0)
    marks_s0 = pd.DataFrame(
        _mark_4h("BTCUSDT.BINANCE", [_S0], lambda s, h: (100.0, 100.0, 100.0))
        + _mark_4h("ETHUSDT.BINANCE", [_S0], lambda s, h: (50.0, 50.0, 50.0))
        + _mark_4h("SOLUSDT.BINANCE", [_S0], lambda s, h: (10.0, 10.0, 10.0))
    )
    sigs_s0 = [r for r in signals if r["session_id"] == _S0]
    env_t = _build_crypto_env(tmp_path / "trunc", bars_rows=bars_s0, signal_rows=sigs_s0, specs=specs, mark_df=marks_s0, funding_df=pd.DataFrame(fund_base), start=_S0, end=_S0)
    res_t = run_crypto_perp_backtest(
        record_dir=tmp_path / "rec_trunc", snapshot_dir=env_t["snap"], signal_pack=env_t["signal_dir"], slot=env_t["slot"],
        contract_specs=env_t["specs"], rules=rules, config=cfg, bundle_hash=env_t["bundle"].bundle_hash,
        signal_file_sha256=env_t["signal_sha"], snapshot_manifest_sha256=env_t["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
    )
    rec_t = read_execution_record(res_t.record_dir)

    # 2. Future perturbation: perturb future funding rate on S1 08:00Z (+100x) and future S1 mark prices.
    fund_pert = [dict(r, funding_rate=0.5) if r["timestamp_utc"] == _ts(f"{_S1}T08:00:00Z") else dict(r) for r in fund_base]
    marks_pert = marks.copy()
    marks_pert.loc[marks_pert["timestamp_utc"] >= _ts(f"{_S1}T04:00:00Z"), ["mark_open", "mark_high", "mark_low", "mark_close"]] = 120.0
    env_p = _build_crypto_env(tmp_path / "pert", bars_rows=bars, signal_rows=signals, specs=specs, mark_df=marks_pert, funding_df=pd.DataFrame(fund_pert))
    res_p = run_crypto_perp_backtest(
        record_dir=tmp_path / "rec_pert", snapshot_dir=env_p["snap"], signal_pack=env_p["signal_dir"], slot=env_p["slot"],
        contract_specs=env_p["specs"], rules=rules, config=cfg, bundle_hash=env_p["bundle"].bundle_hash,
        signal_file_sha256=env_p["signal_sha"], snapshot_manifest_sha256=env_p["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
    )
    rec_p = read_execution_record(res_p.record_dir)
    s0_end = _ts(f"{_S1}T00:00:00Z")
    for other_rec in (rec_t, rec_p):
        assert [r for r in rec.fills.to_pylist() if r["timestamp_utc"] < s0_end] == [r for r in other_rec.fills.to_pylist() if r["timestamp_utc"] < s0_end]
        assert [r for r in rec.daily_positions.to_pylist() if r["session_date"] == _S0] == [r for r in other_rec.daily_positions.to_pylist() if r["session_date"] == _S0]
        assert [r for r in rec.equity.to_pylist() if r["session_date"] == _S0] == [r for r in other_rec.equity.to_pylist() if r["session_date"] == _S0]
        assert [r for r in rec.cashflows.to_pylist() if r["session_date"] == _S0] == [r for r in other_rec.cashflows.to_pylist() if r["session_date"] == _S0]

    # Conflicting duplicate funding rate at same (ts, inst) fails closed!
    fund_bad = [*fund_base, {"instrument_id": "BTCUSDT.BINANCE", "timestamp_utc": _ts(f"{_S0}T08:00:00Z"), "funding_rate": 0.999}]
    env_b = _build_crypto_env(tmp_path / "bad_dup", bars_rows=bars, signal_rows=signals, specs=specs, mark_df=marks, funding_df=pd.DataFrame(fund_bad))
    with pytest.raises(BacktestBackendError, match="Conflicting duplicate funding_rate"):
        run_crypto_perp_backtest(
            record_dir=tmp_path / "rec_bad", snapshot_dir=env_b["snap"], signal_pack=env_b["signal_dir"], slot=env_b["slot"],
            contract_specs=env_b["specs"], rules=rules, config=cfg, bundle_hash=env_b["bundle"].bundle_hash,
            signal_file_sha256=env_b["signal_sha"], snapshot_manifest_sha256=env_b["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
        )


# ---------------------------------------------------------------------------
# C2: I5 / I6 Same-nanosecond open / close / flip + Decimal step & dust zeroing
# ---------------------------------------------------------------------------

def test_c2_same_nanosecond_funding_open_close_flip_and_step_dust(tmp_path: Path) -> None:
    """C2 (I5/I6): fresh open at funding ns pays 0; closed prior pays 0; flip settles funding on pre-flip qty; Decimal dust snaps to 0."""
    sessions = [_S0]
    specs = {
        "OPENUSDT.BINANCE": {"qty_step": 0.1, "min_qty": 0.1},
        "CLOSEDUSDT.BINANCE": {"qty_step": 0.1, "min_qty": 0.1},
        "FLIPUSDT.BINANCE": {"qty_step": 0.1, "min_qty": 0.1},
        "DUSTUSDT.BINANCE": {"qty_step": 0.1, "min_qty": 0.5, "min_notional": 100.0},
    }
    bars = sum((_bars_4h(c, sessions, 100.0) for c in specs), [])
    marks = pd.DataFrame(sum((_mark_4h(c, sessions, lambda s, h: (100.0, 100.0, 100.0)) for c in specs), []))
    signals = [
        {"timestamp_utc": f"{_S0}T00:00:00Z", "session_id": _S0, "instrument_id": "CLOSEDUSDT.BINANCE", "target_weight": 0.10},
        {"timestamp_utc": f"{_S0}T00:00:00Z", "session_id": _S0, "instrument_id": "FLIPUSDT.BINANCE", "target_weight": 0.10},
        {"timestamp_utc": f"{_S0}T00:00:00Z", "session_id": _S0, "instrument_id": "DUSTUSDT.BINANCE", "target_weight": 0.10},
        {"timestamp_utc": f"{_S0}T04:00:00Z", "session_id": _S0, "instrument_id": "CLOSEDUSDT.BINANCE", "target_weight": 0.0},
        {"timestamp_utc": f"{_S0}T04:00:00Z", "session_id": _S0, "instrument_id": "FLIPUSDT.BINANCE", "target_weight": 0.10},
        {"timestamp_utc": f"{_S0}T04:00:00Z", "session_id": _S0, "instrument_id": "DUSTUSDT.BINANCE", "target_weight": 0.0002},
        {"timestamp_utc": f"{_S0}T08:00:00Z", "session_id": _S0, "instrument_id": "OPENUSDT.BINANCE", "target_weight": 0.10},
        {"timestamp_utc": f"{_S0}T08:00:00Z", "session_id": _S0, "instrument_id": "FLIPUSDT.BINANCE", "target_weight": -0.10},
        {"timestamp_utc": f"{_S0}T08:00:00Z", "session_id": _S0, "instrument_id": "DUSTUSDT.BINANCE", "target_weight": 0.0006},
        {"timestamp_utc": f"{_S0}T12:00:00Z", "session_id": _S0, "instrument_id": "OPENUSDT.BINANCE", "target_weight": 0.10},
        {"timestamp_utc": f"{_S0}T12:00:00Z", "session_id": _S0, "instrument_id": "FLIPUSDT.BINANCE", "target_weight": -0.10},
        {"timestamp_utc": f"{_S0}T12:00:00Z", "session_id": _S0, "instrument_id": "DUSTUSDT.BINANCE", "target_weight": 0.0004},
    ]
    funding = pd.DataFrame([
        {"instrument_id": c, "timestamp_utc": _ts(f"{_S0}T08:00:00Z"), "funding_rate": 0.01} for c in specs
    ])
    rules = _perp_rules(fee_rate=0.0005, settlement_hours=[8])
    env = _build_crypto_env(tmp_path, bars_rows=bars, signal_rows=signals, specs=specs, mark_df=marks, funding_df=funding, start=_S0, end=_S0)
    res = run_crypto_perp_backtest(
        record_dir=tmp_path / "rec", snapshot_dir=env["snap"], signal_pack=env["signal_dir"], slot=env["slot"],
        contract_specs=env["specs"], rules=rules, config=CryptoPerpConfig(initial_capital=100_000.0),
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
    )
    rec = read_execution_record(res.record_dir)
    cf = rec.cashflows.to_pandas()
    assert cf["instrument_id"].tolist() == ["FLIPUSDT.BINANCE"]
    # Pre-08:00 equity after 00:00/04:00 fees is 99,975 -> 04:00 FLIP qty floored to 99.9 -> funding = -99.9 * 100 * 0.01 = -99.9.
    assert cf["amount"].iloc[0] == pytest.approx(-99.9)
    dp = rec.daily_positions.to_pandas().set_index("instrument_id")["qty"].to_dict()
    assert dp["DUSTUSDT.BINANCE"] == 0.0 and dp["CLOSEDUSDT.BINANCE"] == 0.0 and dp["OPENUSDT.BINANCE"] > 0.0 and dp["FLIPUSDT.BINANCE"] < 0.0
    assert res.diagnostics["below_min_notional_events"] >= 1 and res.diagnostics["below_min_qty_events"] >= 1

    imp = import_execution_record(
        res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=100_000.0, valuation_price_source="mark_price", allow_close_liquidation=True,
            require_exact_open=False, margin_mode="isolated", margin_rates={c: 0.1 for c in specs},
            maintenance_margin_rates={c: 0.05 for c in specs},
        ),
    )
    assert imp.ok, imp.error


# ---------------------------------------------------------------------------
# C3: I6 Isolated vs Cross margin (same venue, same USDT) & Cross-Venue isolation
# ---------------------------------------------------------------------------

def test_c3_isolated_vs_cross_and_cross_venue_isolation(tmp_path: Path) -> None:
    """C3 (I6): isolated liquidates only ALT while preserving BTC; cross pools same venue; cross-venue isolates Venue A bankruptcy from Venue B."""
    sessions = [_S0, _S1]
    specs = {"ALTUSDT.BINANCE": {"qty_step": 1.0, "venue": "BINANCE"}, "BTCUSDT.BINANCE": {"qty_step": 0.01, "venue": "BINANCE"}}
    bars = _bars_4h("ALTUSDT.BINANCE", sessions, 10.0) + _bars_4h("BTCUSDT.BINANCE", sessions, 100.0)
    signals = [
        {"timestamp_utc": f"{_S0}T00:00:00Z", "session_id": _S0, "instrument_id": "ALTUSDT.BINANCE", "target_weight": -1.0},
        {"timestamp_utc": f"{_S0}T00:00:00Z", "session_id": _S0, "instrument_id": "BTCUSDT.BINANCE", "target_weight": 1.0},
    ]
    marks = pd.DataFrame(
        _mark_4h("ALTUSDT.BINANCE", sessions, lambda s, h: (10.6, 10.6, 10.6) if (s == _S0 and h >= 4) or s == _S1 else (10.0, 10.0, 10.0))
        + _mark_4h("BTCUSDT.BINANCE", sessions, lambda s, h: (100.0, 100.0, 100.0))
    )
    rules = _perp_rules(fee_rate=0.0, imr=0.10, mmr=0.05)
    env = _build_crypto_env(tmp_path / "same_v", bars_rows=bars, signal_rows=signals, specs=specs, mark_df=marks)

    res_iso = run_crypto_perp_backtest(
        record_dir=tmp_path / "rec_iso", snapshot_dir=env["snap"], signal_pack=env["signal_dir"], slot=env["slot"],
        contract_specs=env["specs"], rules=rules, config=CryptoPerpConfig(initial_capital=10_000.0, margin_mode="isolated"),
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
    )
    rec_iso = read_execution_record(res_iso.record_dir)
    liq_fills = [r for r in rec_iso.fills.to_pylist() if r["fill_id"].startswith("liq-close-")]
    assert len(liq_fills) == 1 and liq_fills[0]["instrument_id"] == "ALTUSDT.BINANCE"
    liq_cfs = [r for r in rec_iso.cashflows.to_pylist() if r["kind"] == "liquidation"]
    assert len(liq_cfs) == 1 and liq_cfs[0]["instrument_id"] == "ALTUSDT.BINANCE" and liq_cfs[0]["amount"] < 0.0
    dp_iso = rec_iso.daily_positions.to_pandas().loc[lambda d: d["session_date"] == _S1].set_index("instrument_id")["qty"].to_dict()
    assert dp_iso.get("ALTUSDT.BINANCE", 0.0) == 0.0 and dp_iso["BTCUSDT.BINANCE"] == pytest.approx(100.0)
    imp_iso = import_execution_record(
        res_iso.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=10_000.0, valuation_price_source="mark_price", allow_close_liquidation=True,
            require_exact_open=False, margin_mode="isolated",
            margin_rates={"ALTUSDT.BINANCE": 0.10, "BTCUSDT.BINANCE": 0.10},
            maintenance_margin_rates={"ALTUSDT.BINANCE": 0.05, "BTCUSDT.BINANCE": 0.05},
        ),
    )
    assert imp_iso.ok, imp_iso.error

    bad_fills = rec_iso.fills.to_pylist() + [{
        "fill_id": "liq-close-999999", "timestamp_utc": _ts(f"{_S0}T08:00:00Z"),
        "instrument_id": "BTCUSDT.BINANCE", "side": "SELL", "qty": 100.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0,
        "leg_id": None, "spread_group_id": None, "fill_kind": "liquidation_close",
    }]
    bad_fills.sort(key=lambda r: (r["timestamp_utc"], r["fill_id"]))
    bad_dp = pa.Table.from_pylist([{"session_date": _S0, "instrument_id": "ALTUSDT.BINANCE", "qty": 0.0}, {"session_date": _S0, "instrument_id": "BTCUSDT.BINANCE", "qty": 0.0}], schema=TABLE_SCHEMAS["daily_positions"])
    bad_rec = write_execution_record(
        tmp_path / "rec_bad_iso", fills=pa.Table.from_pylist(bad_fills, schema=TABLE_SCHEMAS["fills"]),
        daily_positions=bad_dp, equity=rec_iso.equity, costs=rec_iso.costs, cashflows=rec_iso.cashflows,
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.CRYPTO_PERP_NATIVE,
        backend_version="0.1.0", backend_config_sha256=_CFG_SHA,
    )
    imp_bad = import_execution_record(
        bad_rec, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"], market_db=env["db_path"],
        data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=10_000.0, valuation_price_source="mark_price", allow_close_liquidation=True,
            require_exact_open=False, margin_mode="isolated",
            margin_rates={"ALTUSDT.BINANCE": 0.10, "BTCUSDT.BINANCE": 0.10},
            maintenance_margin_rates={"ALTUSDT.BINANCE": 0.05, "BTCUSDT.BINANCE": 0.05},
        ),
    )
    assert not imp_bad.ok and imp_bad.failed_check_id == ImportCheckId.EQUITY_MISMATCH.value

    res_cross = run_crypto_perp_backtest(
        record_dir=tmp_path / "rec_cross", snapshot_dir=env["snap"], signal_pack=env["signal_dir"], slot=env["slot"],
        contract_specs=env["specs"], rules=rules, config=CryptoPerpConfig(initial_capital=10_000.0, margin_mode="cross"),
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
    )
    assert res_cross.diagnostics["liquidation_count"] == 0
    dp_cross = read_execution_record(res_cross.record_dir).daily_positions.to_pandas().loc[lambda d: d["session_date"] == _S1].set_index("instrument_id")["qty"].to_dict()
    assert dp_cross["ALTUSDT.BINANCE"] == pytest.approx(-1000.0) and dp_cross["BTCUSDT.BINANCE"] == pytest.approx(100.0)

    # ②b Cross mode with severe loss breaches pooled venue MMR -> BOTH legs on same venue liquidated together!
    marks_wipe = pd.DataFrame(
        _mark_4h("ALTUSDT.BINANCE", sessions, lambda s, h: (20.0, 20.0, 20.0) if (s == _S0 and h >= 4) or s == _S1 else (10.0, 10.0, 10.0))
        + _mark_4h("BTCUSDT.BINANCE", sessions, lambda s, h: (100.0, 100.0, 100.0))
    )
    env_w = _build_crypto_env(tmp_path / "cross_wipe", bars_rows=bars, signal_rows=signals, specs=specs, mark_df=marks_wipe)
    res_cw = run_crypto_perp_backtest(
        record_dir=tmp_path / "rec_cross_wipe", snapshot_dir=env_w["snap"], signal_pack=env_w["signal_dir"], slot=env_w["slot"],
        contract_specs=env_w["specs"], rules=rules, config=CryptoPerpConfig(initial_capital=10_000.0, margin_mode="cross"),
        bundle_hash=env_w["bundle"].bundle_hash, signal_file_sha256=env_w["signal_sha"],
        snapshot_manifest_sha256=env_w["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
    )
    assert res_cw.diagnostics["liquidation_count"] == 2
    imp_cw = import_execution_record(
        res_cw.record_dir, signal_pack=env_w["signal_dir"], snapshot_manifest=env_w["snap"],
        market_db=env_w["db_path"], data_bindings=env_w["bindings"], slot=env_w["slot"],
        options=ImportVerificationOptions(
            initial_capital=10_000.0, valuation_price_source="mark_price", allow_close_liquidation=True,
            require_exact_open=False, margin_mode="cross",
            maintenance_margin_rates={"ALTUSDT.BINANCE": 0.05, "BTCUSDT.BINANCE": 0.05},
        ),
    )
    assert imp_cw.ok, imp_cw.error

    mv_specs = {"ALTUSDT.VENUE_A": {"qty_step": 1.0, "venue": "VENUE_A"}, "BTCUSDT.VENUE_B": {"qty_step": 0.01, "venue": "VENUE_B"}}
    mv_bars = _bars_4h("ALTUSDT.VENUE_A", sessions, 10.0) + _bars_4h("BTCUSDT.VENUE_B", sessions, 100.0)
    mv_marks = pd.DataFrame(
        _mark_4h("ALTUSDT.VENUE_A", sessions, lambda s, h: (30.0, 30.0, 30.0) if (s == _S0 and h >= 4) or s == _S1 else (10.0, 10.0, 10.0))
        + _mark_4h("BTCUSDT.VENUE_B", sessions, lambda s, h: (100.0, 100.0, 100.0))
    )
    mv_sigs = [
        {"timestamp_utc": f"{_S0}T00:00:00Z", "session_id": _S0, "instrument_id": "ALTUSDT.VENUE_A", "target_weight": -1.0},
        {"timestamp_utc": f"{_S0}T00:00:00Z", "session_id": _S0, "instrument_id": "BTCUSDT.VENUE_B", "target_weight": 0.5},
        {"timestamp_utc": f"{_S1}T00:00:00Z", "session_id": _S1, "instrument_id": "ALTUSDT.VENUE_A", "target_weight": 0.5},
        {"timestamp_utc": f"{_S1}T00:00:00Z", "session_id": _S1, "instrument_id": "BTCUSDT.VENUE_B", "target_weight": 0.8},
    ]
    env_mv = _build_crypto_env(tmp_path / "multi_v", bars_rows=mv_bars, signal_rows=mv_sigs, specs=mv_specs, mark_df=mv_marks)
    v_caps = {"VENUE_A": 10_000.0, "VENUE_B": 50_000.0}
    res_mv = run_crypto_perp_backtest(
        record_dir=tmp_path / "rec_mv", snapshot_dir=env_mv["snap"], signal_pack=env_mv["signal_dir"], slot=env_mv["slot"],
        contract_specs=env_mv["specs"], rules=rules,
        config=CryptoPerpConfig(initial_capital=60_000.0, margin_mode="cross", venue_capitals=v_caps),
        bundle_hash=env_mv["bundle"].bundle_hash, signal_file_sha256=env_mv["signal_sha"],
        snapshot_manifest_sha256=env_mv["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
    )
    assert res_mv.venue_equities["VENUE_A"] < 0.0 and res_mv.venue_equities["VENUE_B"] == pytest.approx(50_000.0)
    dp_mv = read_execution_record(res_mv.record_dir).daily_positions.to_pandas().loc[lambda d: d["session_date"] == _S1].set_index("instrument_id")["qty"].to_dict()
    assert dp_mv.get("ALTUSDT.VENUE_A", 0.0) == 0.0 and dp_mv["BTCUSDT.VENUE_B"] == pytest.approx(400.0)
    imp_mv = import_execution_record(
        res_mv.record_dir, signal_pack=env_mv["signal_dir"], snapshot_manifest=env_mv["snap"],
        market_db=env_mv["db_path"], data_bindings=env_mv["bindings"], slot=env_mv["slot"],
        options=ImportVerificationOptions(
            initial_capital=60_000.0, valuation_price_source="mark_price", allow_close_liquidation=True,
            require_exact_open=False, margin_mode="cross",
            maintenance_margin_rates={"ALTUSDT.VENUE_A": 0.05, "BTCUSDT.VENUE_B": 0.05},
            venue_by_instrument={"ALTUSDT.VENUE_A": "VENUE_A", "BTCUSDT.VENUE_B": "VENUE_B"},
            venue_capitals=v_caps,
        ),
    )
    assert imp_mv.ok, imp_mv.error
    assert imp_mv.reconciliation_summary is not None and imp_mv.reconciliation_summary.max_abs_deviation == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# C4: Mark breaches MMR while Last flat + Streaming L2 sweep (sufficient / partial / reject / I1)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("l2_case", ["mark_only_liq", "l2_sweep_ok", "l2_long_fmt_i1", "l2_partial", "l2_reject"])
def test_c4_mark_divergence_and_streaming_l2_depth(tmp_path: Path, l2_case: str) -> None:
    """C4 (I1/I6): mark-only liquidation triggers while trade close is flat; streaming L2 sweeps VWAP or applies partial/reject depth policy."""
    specs = {"BTCUSDT.BINANCE": {"qty_step": 1.0}}
    bars = _bars_4h("BTCUSDT.BINANCE", [_S0], 100.0)  # Trade close NEVER moves from 100.0!
    signals = [{"timestamp_utc": f"{_S0}T00:00:00Z", "session_id": _S0, "instrument_id": "BTCUSDT.BINANCE", "target_weight": -1.0 if l2_case == "mark_only_liq" else 0.05}]
    if l2_case == "mark_only_liq":
        marks = pd.DataFrame(_mark_4h("BTCUSDT.BINANCE", [_S0], lambda s, h: (180.0, 180.0, 180.0) if h >= 4 else (100.0, 100.0, 100.0)))
        env = _build_crypto_env(tmp_path, bars_rows=bars, signal_rows=signals, specs=specs, mark_df=marks, start=_S0, end=_S0)
        res = run_crypto_perp_backtest(
            record_dir=tmp_path / "rec", snapshot_dir=env["snap"], signal_pack=env["signal_dir"], slot=env["slot"],
            contract_specs=env["specs"], rules=_perp_rules(fee_rate=0.0, imr=0.10, mmr=0.05),
            config=CryptoPerpConfig(initial_capital=10_000.0, margin_mode="isolated"),
            bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
            snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
        )
        rec = read_execution_record(res.record_dir)
        liqs = [r for r in rec.fills.to_pylist() if r["fill_id"].startswith("liq-close-")]
        assert len(liqs) == 1 and liqs[0]["price"] == pytest.approx(180.0)
        assert any(c["kind"] == "liquidation" for c in rec.cashflows.to_pylist())
        imp = import_execution_record(
            res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
            market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
            options=ImportVerificationOptions(
                initial_capital=10_000.0, valuation_price_source="mark_price", allow_close_liquidation=True,
                require_exact_open=False, margin_mode="isolated", margin_rates={"BTCUSDT.BINANCE": 0.10},
                maintenance_margin_rates={"BTCUSDT.BINANCE": 0.05},
            ),
        )
        assert imp.ok, imp.error
        return

    marks = pd.DataFrame(_mark_4h("BTCUSDT.BINANCE", [_S0], lambda s, h: (100.0, 100.0, 100.0)))
    if l2_case == "l2_long_fmt_i1":
        # Multi-instrument long-format L2: ETH only has a t0 snapshot while BTC advances to t1 (tests cross-instrument flush).
        specs = {"BTCUSDT.BINANCE": {"qty_step": 1.0}, "ETHUSDT.BINANCE": {"qty_step": 1.0}}
        bars = _bars_4h("BTCUSDT.BINANCE", [_S0], 100.0) + _bars_4h("ETHUSDT.BINANCE", [_S0], 50.0)
        signals = [
            {"timestamp_utc": f"{_S0}T00:00:00Z", "session_id": _S0, "instrument_id": "BTCUSDT.BINANCE", "target_weight": 0.05},
            {"timestamp_utc": f"{_S0}T00:00:00Z", "session_id": _S0, "instrument_id": "ETHUSDT.BINANCE", "target_weight": 0.01},
        ]
        marks = pd.DataFrame(_mark_4h("BTCUSDT.BINANCE", [_S0], lambda s, h: (100.0, 100.0, 100.0)) + _mark_4h("ETHUSDT.BINANCE", [_S0], lambda s, h: (50.0, 50.0, 50.0)))
        l2_df = pd.DataFrame([
            {"instrument_id": "BTCUSDT.BINANCE", "timestamp_utc": _ts(f"{_S0}T00:00:00Z"), "sequence": 1, "side": "bid", "level": 0, "price": 99.0, "size": 10.0},
            {"instrument_id": "BTCUSDT.BINANCE", "timestamp_utc": _ts(f"{_S0}T00:00:00Z"), "sequence": 1, "side": "ask", "level": 0, "price": 100.0, "size": 2.0},
            {"instrument_id": "BTCUSDT.BINANCE", "timestamp_utc": _ts(f"{_S0}T00:00:00Z"), "sequence": 1, "side": "ask", "level": 1, "price": 102.0, "size": 2.0},
            {"instrument_id": "BTCUSDT.BINANCE", "timestamp_utc": _ts(f"{_S0}T00:00:00Z"), "sequence": 1, "side": "ask", "level": 2, "price": 105.0, "size": 3.0},
            {"instrument_id": "ETHUSDT.BINANCE", "timestamp_utc": _ts(f"{_S0}T00:00:00Z"), "sequence": 1, "side": "bid", "level": 0, "price": 49.0, "size": 10.0},
            {"instrument_id": "ETHUSDT.BINANCE", "timestamp_utc": _ts(f"{_S0}T00:00:00Z"), "sequence": 1, "side": "ask", "level": 0, "price": 50.0, "size": 5.0},
            {"instrument_id": "BTCUSDT.BINANCE", "timestamp_utc": _ts(f"{_S0}T04:00:00Z"), "sequence": 2, "side": "ask", "level": 0, "price": 9999.0, "size": 1.0},
        ])
    else:
        asks_p, asks_s = ([100.0, 102.0, 105.0], [2.0, 2.0, 3.0]) if l2_case == "l2_sweep_ok" else ([100.0, 102.0], [1.0, 1.0])
        l2_df = pd.DataFrame([
            {"instrument_id": "BTCUSDT.BINANCE", "timestamp_utc": _ts(f"{_S0}T00:00:00Z"), "sequence": 1, "bid_prices": [99.0], "bid_sizes": [10.0], "ask_prices": asks_p, "ask_sizes": asks_s},
            {"instrument_id": "BTCUSDT.BINANCE", "timestamp_utc": _ts(f"{_S0}T04:00:00Z"), "sequence": 2, "bid_prices": [99.0], "bid_sizes": [10.0], "ask_prices": [999.0], "ask_sizes": [1.0]},
        ])
    policy = "reject" if l2_case == "l2_reject" else "partial"
    env = _build_crypto_env(tmp_path, bars_rows=bars, signal_rows=signals, specs=specs, mark_df=marks, l2_df=l2_df, start=_S0, end=_S0)
    res = run_crypto_perp_backtest(
        record_dir=tmp_path / "rec", snapshot_dir=env["snap"], signal_pack=env["signal_dir"], slot=env["slot"],
        contract_specs=env["specs"], rules=_perp_rules(fill_kind="l2_orderbook", fee_rate=0.0),
        config=CryptoPerpConfig(initial_capital=10_000.0, l2_insufficient_depth_policy=policy),
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
    )
    fills = read_execution_record(res.record_dir).fills.to_pylist()
    if l2_case == "l2_sweep_ok":
        assert len(fills) == 1 and fills[0]["qty"] == pytest.approx(5.0) and fills[0]["price"] == pytest.approx(101.8)
    elif l2_case == "l2_long_fmt_i1":
        by_inst = {f["instrument_id"]: f for f in fills}
        assert by_inst["BTCUSDT.BINANCE"]["qty"] == pytest.approx(5.0) and by_inst["BTCUSDT.BINANCE"]["price"] == pytest.approx(101.8)
        assert by_inst["ETHUSDT.BINANCE"]["qty"] == pytest.approx(2.0) and by_inst["ETHUSDT.BINANCE"]["price"] == pytest.approx(50.0)
    elif l2_case == "l2_partial":
        # Sweeps available 1@100 + 1@102 = 202 / 2 = 101.0 (never fills 5@100!)
        assert len(fills) == 1 and fills[0]["qty"] == pytest.approx(2.0) and fills[0]["price"] == pytest.approx(101.0)
    else:
        assert fills == [] and res.diagnostics["l2_depth_rejected_events"] == 1
    imp = import_execution_record(
        res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=10_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
            allow_close_liquidation=True,
        ),
    )
    assert imp.ok, imp.error


# ---------------------------------------------------------------------------
# C5: Fail-Closed (inverse, option, missing mark) + I4 suspended bar + CLI/Routing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_case", ["pnl_inverse", "kind_inverse_perp", "kind_option", "missing_mark"])
def test_c5_fail_closed_contracts(tmp_path: Path, bad_case: str) -> None:
    """C5: pnl_model='inverse', inverse_perp, option, and missing mark_and_index_bars all fail closed."""
    spec_kw: dict[str, Any] = {"qty_step": 0.1}
    if bad_case == "pnl_inverse":
        spec_kw["pnl_model"] = "inverse"
    elif bad_case == "kind_inverse_perp":
        spec_kw["instrument_kind"] = "inverse_perp"
    elif bad_case == "kind_option":
        spec_kw["instrument_kind"] = "option"
    bars = _bars_4h("BTCUSDT.BINANCE", [_S0], 100.0)
    signals = [{"timestamp_utc": f"{_S0}T00:00:00Z", "session_id": _S0, "instrument_id": "BTCUSDT.BINANCE", "target_weight": 0.1}]
    marks = None if bad_case == "missing_mark" else pd.DataFrame(_mark_4h("BTCUSDT.BINANCE", [_S0], lambda s, h: (100.0, 100.0, 100.0)))
    env = _build_crypto_env(tmp_path, bars_rows=bars, signal_rows=signals, specs={"BTCUSDT.BINANCE": spec_kw}, mark_df=marks, start=_S0, end=_S0)
    with pytest.raises(BacktestBackendError):
        run_crypto_perp_backtest(
            record_dir=tmp_path / "rec", snapshot_dir=env["snap"], signal_pack=env["signal_dir"], slot=env["slot"],
            contract_specs=env["specs"], rules=_perp_rules(), config=CryptoPerpConfig(initial_capital=10_000.0),
            bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
            snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
        )


def test_i4_suspended_bar_continuity_and_cli_declarative_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """I4 + Registry + Harness CLI: suspended bar preserves position without phantom fills; CLI auto-routes linear_perp rules to crypto_perp_native and reuses cache."""
    adapter = get_backend(BackendId.CRYPTO_PERP_NATIVE)
    assert isinstance(adapter, CryptoPerpNativeBackendAdapter) and adapter.implemented and adapter.in_process

    # Drop S0 08:00Z bar for BTCUSDT (simulating temporary suspension) AND emit an actual target change at 08:00Z
    # to verify the engine holds the 00:00Z position unchanged through the missing bar and rebalances cleanly on S1 recovery.
    bars = [r for r in _bars_4h("BTCUSDT.BINANCE", [_S0, _S1], 100.0) if r["timestamp_utc"] != _ts(f"{_S0}T08:00:00Z")]
    marks = pd.DataFrame(_mark_4h("BTCUSDT.BINANCE", [_S0, _S1], lambda s, h: (100.0, 100.0, 100.0)))
    funding = pd.DataFrame([{"instrument_id": "BTCUSDT.BINANCE", "timestamp_utc": _ts(f"{_S1}T00:00:00Z"), "funding_rate": 0.001}])
    signals = [
        {"timestamp_utc": f"{_S0}T00:00:00Z", "session_id": _S0, "instrument_id": "BTCUSDT.BINANCE", "target_weight": 0.20},
        {"timestamp_utc": f"{_S0}T08:00:00Z", "session_id": _S0, "instrument_id": "BTCUSDT.BINANCE", "target_weight": 0.50},
        {"timestamp_utc": f"{_S1}T00:00:00Z", "session_id": _S1, "instrument_id": "BTCUSDT.BINANCE", "target_weight": 0.10},
    ]
    env = _build_crypto_env(
        tmp_path / "cli_env", bars_rows=bars, signal_rows=signals, specs={"BTCUSDT.BINANCE": {"qty_step": 0.1}},
        mark_df=marks, funding_df=funding, write_aux_to_db=True,
    )
    rules_path = tmp_path / "perp_rules.json"
    rules_path.write_text(json.dumps({
        "schema_version": "execution_rules.v1",
        "fee_model": {"kind": "maker_taker", "supports_close_today": False, "stamp_duty_sell_rate": 0.0},
        "margin_model": {"kind": "isolated_cross_mmr", "liquidation_price_source": "mark_price"},
        "carry_model": {"kind": "funding_rate", "settlement_hours": [8]},
        "price_limit_model": {"enabled": False},
        "fill_model": {"kind": "bar_open", "t_plus": 0},
        "defaults": {"linear_perp": {"fee_mode": "notional_rate", "fee_open": 0.0005, "fee_close": 0.0005, "fee_close_today": 0.0005, "margin_rate": 0.1, "maintenance_margin_rate": 0.05, "tick_size": 0.01, "point_value": 1.0}},
    }), encoding="utf-8")
    cfg_path = tmp_path / "bt_cfg.json"
    cfg_path.write_text(json.dumps({"backtest": {"rules_path": str(rules_path), "initial_capital": 100_000.0, "margin_mode": "isolated"}}), encoding="utf-8")

    monkeypatch.setattr(bt_handler, "binding_contract", lambda **_kw: env["bindings"])
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *_a, **_kw: env["slot"])
    out_root = tmp_path / "harness_out"

    # 1. Declarative auto-routing WITHOUT --backend routes to crypto_perp_native!
    rc1 = harness_cli.main(["backtest", "--bundle", str(env["signal_dir"]), "--config", str(cfg_path), "--output-root", str(out_root), "--run-id", "run1"])
    p1 = json.loads(capsys.readouterr().out)
    assert rc1 == 0 and p1["ok"] is True and p1["backend"] == "crypto_perp_native" and p1["metrics"]["reused"] is False
    rec_path = next(a["path"] for a in p1["artifacts"] if a["artifact_type"] == "execution_record")
    rec_i4 = read_execution_record(rec_path)
    assert all(f["timestamp_utc"] != _ts(f"{_S0}T08:00:00Z") for f in rec_i4.fills.to_pylist())
    dp_i4 = rec_i4.daily_positions.to_pandas().set_index("session_date")["qty"].to_dict()
    assert dp_i4[_S0] == pytest.approx(200.0) and dp_i4[_S1] == pytest.approx(99.9)

    # 2. Explicit --backend crypto_perp_native reuses cached run_key!
    rc2 = harness_cli.main(["backtest", "--bundle", str(env["signal_dir"]), "--backend", "crypto_perp_native", "--config", str(cfg_path), "--output-root", str(out_root), "--run-id", "run2"])
    p2 = json.loads(capsys.readouterr().out)
    assert rc2 == 0 and p2["ok"] is True and p2["backend"] == "crypto_perp_native" and p2["metrics"]["reused"] is True

    # 3. Fail-closed when explicit --backend crypto_perp_native receives inverse_perp rules!
    bad_rules = tmp_path / "bad_rules.json"
    bad_rules.write_text(json.dumps({
        "schema_version": "execution_rules.v1", "price_limit_model": {"enabled": False},
        "defaults": {"inverse_perp": {"fee_mode": "notional_rate", "fee_open": 0.0, "fee_close": 0.0, "fee_close_today": 0.0, "margin_rate": 0.1, "tick_size": 0.01}},
    }), encoding="utf-8")
    bad_cfg = tmp_path / "bad_cfg.json"
    bad_cfg.write_text(json.dumps({"backtest": {"rules_path": str(bad_rules)}}), encoding="utf-8")
    rc3 = harness_cli.main(["backtest", "--bundle", str(env["signal_dir"]), "--backend", "crypto_perp_native", "--config", str(bad_cfg), "--output-root", str(out_root), "--run-id", "run3", "--dry-run"])
    p3 = json.loads(capsys.readouterr().out)
    assert rc3 == harness_runner.EXIT_PRECONDITION and p3["ok"] is False and "reserved" in p3["error"]["message"]


# ---------------------------------------------------------------------------
# Gate 1 R1 Reviewer Regression Counterexamples (P0-1..5 & P1-1,3,4)
# ---------------------------------------------------------------------------

_C = "BTCUSDT.BINANCE"


def _signal(session: str, hour: int, weight: float, cid: str = _C) -> dict[str, Any]:
    return dict(timestamp_utc=f"{session}T{hour:02d}:00:00Z", session_id=session, instrument_id=cid, target_weight=weight)


def _replay(
    root: Path, signals: list[dict[str, Any]], *, marks: pd.DataFrame | None = None,
    funding: pd.DataFrame | None = None, l2: pd.DataFrame | None = None, cfg: CryptoPerpConfig | None = None,
    specs: dict[str, dict[str, Any]] | None = None, rules: ExecutionRuleSet | None = None,
    bars: list[dict[str, Any]] | None = None, days: tuple[str, ...] = (_S0, _S1),
) -> tuple[dict[str, Any], Any, Any]:
    marks = marks if marks is not None else pd.DataFrame(_mark_4h(_C, days, lambda s, h: (100.0,) * 3))
    env = _build_crypto_env(
        root, bars_rows=bars or _bars_4h(_C, days, 100.0), signal_rows=signals,
        specs=specs or {_C: {"qty_step": 1.0}}, mark_df=marks, funding_df=funding,
        l2_df=l2, start=days[0], end=days[-1],
    )
    res = run_crypto_perp_backtest(
        record_dir=root / "rec", snapshot_dir=env["snap"], signal_pack=env["signal_dir"],
        slot=env["slot"], contract_specs=env["specs"], rules=rules or _perp_rules(fee_rate=0.0),
        config=cfg or CryptoPerpConfig(initial_capital=10_000.0),
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
    )
    return env, res, read_execution_record(res.record_dir)


@pytest.mark.parametrize("case", ["funding", "l2", "mark"])
def test_aux_availability_never_rewrites_history(tmp_path: Path, case: str) -> None:
    t = _ts(f"{_S0}T08:00:00Z")
    late = _ts(f"{_S1}T04:00:00Z")
    if case == "funding":
        kw: dict[str, Any] = dict(funding=pd.DataFrame([dict(instrument_id=_C, timestamp_utc=t, available_at_utc=late, funding_rate=0.01)]))
    elif case == "l2":
        kw = dict(
            rules=_perp_rules(fill_kind="l2_orderbook"),
            l2=pd.DataFrame([dict(instrument_id=_C, timestamp_utc=_ts(f"{_S0}T00:00:00Z"), available_at_utc=late, sequence=1, bid_prices=[99.0], bid_sizes=[20.0], ask_prices=[101.0], ask_sizes=[20.0])]),
        )
    else:
        marks = pd.DataFrame(_mark_4h(_C, [_S0, _S1], lambda s, h: (100.0,) * 3))
        marks["available_at_utc"] = marks["end_utc"]
        mask = marks["timestamp_utc"] == _ts(f"{_S0}T20:00:00Z")
        marks.loc[mask, ["mark_open", "mark_high", "mark_low", "mark_close"]] = 120.0
        marks.loc[mask, "available_at_utc"] = late
        kw = dict(marks=marks)
    try:
        _, _, rec = _replay(tmp_path, [_signal(_S0, 0, 0.1)], **kw)
    except BacktestBackendError:
        return
    assert rec.equity.to_pylist()[0]["equity"] == 10_000.0
    assert not any(r["timestamp_utc"] < late for r in rec.cashflows.to_pylist())
    if case == "l2":
        assert all(r["timestamp_utc"] >= late for r in rec.fills.to_pylist())


def test_bar_execution_uses_only_observable_prices(tmp_path: Path) -> None:
    opened = []
    for high in (101.0, 110.0):
        bars = _bars_4h(_C, [_S0], 100.0)
        bars[0]["high"] = high
        _, _, rec = _replay(
            tmp_path / str(high), [_signal(_S0, 0, 0.01)],
            bars=bars, days=(_S0,), cfg=CryptoPerpConfig(initial_capital=10_000.0, slippage_rate=0.05),
        )
        opened.append(rec.fills.to_pylist()[0]["price"])
    assert opened[0] == opened[1]
    bars[0]["close"] = 108.0
    _, _, rec = _replay(
        tmp_path / "close", [_signal(_S0, 0, 0.05)], bars=bars,
        days=(_S0,), rules=_perp_rules(fill_kind="bar_close"),
    )
    assert rec.fills.to_pylist()[0]["timestamp_utc"] >= _ts(f"{_S0}T04:00:00Z")


@pytest.mark.parametrize("midnight", [True, False])
def test_funding_precedes_mmr_at_its_timestamp(tmp_path: Path, midnight: bool) -> None:
    when = _ts(f"{_S1}T00:00:00Z" if midnight else f"{_S0}T12:00:00Z")
    # Midnight case: S0 closes healthy at mark=104 (iso_eq=600 >= maint_req=520); S1 00:00Z funding=-0.01 (-104) pushes iso_eq=496 < 520.
    marks = pd.DataFrame([
        m for m in _mark_4h(_C, [_S0, _S1], lambda s, h: (104.0,) * 3 if midnight and s == _S0 and h == 20 else (100.0,) * 3)
        if midnight or m["end_utc"] != when
    ])
    funding = pd.DataFrame([dict(instrument_id=_C, timestamp_utc=when, funding_rate=-0.01 if midnight else 0.15)])
    _, _, rec = _replay(tmp_path, [_signal(_S0, 0, -1.0 if midnight else 1.0)], marks=marks, funding=funding)
    rows = rec.cashflows.to_pylist()
    assert next(r for r in rows if r["kind"] == "funding")["amount"] == pytest.approx(-104.0 if midnight else -1500.0)
    assert next(r for r in rows if r["kind"] == "liquidation")["timestamp_utc"] == when
    # Also confirm independent importer accepts both midnight and funding-triggered liquidation records.
    env_ok, res_ok, _ = _replay(tmp_path / "imp_chk", [_signal(_S0, 0, -1.0 if midnight else 1.0)], marks=marks, funding=funding)
    imp_ok = import_execution_record(
        res_ok.record_dir, signal_pack=env_ok["signal_dir"], snapshot_manifest=env_ok["snap"],
        market_db=env_ok["db_path"], data_bindings=env_ok["bindings"], slot=env_ok["slot"],
        options=ImportVerificationOptions(
            initial_capital=10_000.0, valuation_price_source="mark_price", allow_close_liquidation=True,
            require_exact_open=False, margin_mode="isolated", margin_rates={_C: 0.1},
            maintenance_margin_rates={_C: 0.05}, liquidation_fee_rate=0.005,
        ),
    )
    assert imp_ok.ok, imp_ok.error


def test_isolated_bankruptcy_preserves_healthy_leg(tmp_path: Path) -> None:
    alt, days = "ALTUSDT.BINANCE", [_S0, _S1]
    bars = _bars_4h(_C, days, 100.0) + _bars_4h(alt, days, 10.0)
    marks = pd.DataFrame(
        _mark_4h(_C, days, lambda s, h: (100.0,) * 3)
        + _mark_4h(alt, days, lambda s, h: (30.0,) * 3 if s == _S1 or h >= 4 else (10.0,) * 3)
    )
    env, res, rec = _replay(
        tmp_path, [_signal(_S0, 0, -1.0, alt), _signal(_S0, 0, 0.5), _signal(_S1, 0, 0.5)],
        bars=bars, marks=marks, specs={cid: {"qty_step": 1.0} for cid in (_C, alt)},
    )
    # ALT loss (-20,000 - 150) is capped at its 1,000 iso_margin (+19,150 insurance_fund), leaving wallet=9,000 -> S1 target 0.5*9000/100=45.
    ins = [r for r in rec.cashflows.to_pylist() if r["kind"] == "insurance_fund"]
    assert len(ins) == 1 and ins[0]["amount"] == pytest.approx(19_150.0)
    assert [r["qty"] for r in rec.daily_positions.to_pylist() if r["session_date"] == _S1 and r["instrument_id"] == _C] == [45.0]
    imp = import_execution_record(
        res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=10_000.0, valuation_price_source="mark_price", allow_close_liquidation=True,
            require_exact_open=False, margin_mode="isolated", margin_rates={_C: 0.1, alt: 0.1},
            maintenance_margin_rates={_C: 0.05, alt: 0.05}, liquidation_fee_rate=0.005,
        ),
    )
    assert imp.ok, imp.error


def test_future_venue_does_not_resize_earlier_fill(tmp_path: Path) -> None:
    other, days = "ALTUSDT.VENUE_A", [_S0, _S1]
    sig = [_signal(_S0, 0, 0.5)]
    _, _, base = _replay(tmp_path / "base", sig)
    marks = pd.DataFrame(_mark_4h(_C, days, lambda s, h: (100.0,) * 3) + _mark_4h(other, days, lambda s, h: (10.0,) * 3))
    try:
        _, _, ext = _replay(
            tmp_path / "ext", sig + [_signal(_S1, 0, -0.5, other)],
            bars=_bars_4h(_C, days, 100.0) + _bars_4h(other, days, 10.0), marks=marks,
            specs={_C: {"qty_step": 1.0}, other: {"qty_step": 1.0, "venue": "VENUE_A"}},
        )
    except BacktestBackendError:
        return
    assert ext.fills.to_pylist()[0]["qty"] == base.fills.to_pylist()[0]["qty"]


def test_venue_weight_reconciliation_in_flat_market(tmp_path: Path) -> None:
    other, days = "ALTUSDT.VENUE_A", [_S0, _S1]
    caps = {"BINANCE": 5000.0, "VENUE_A": 5000.0}
    marks = pd.DataFrame(_mark_4h(_C, days, lambda s, h: (100.0,) * 3) + _mark_4h(other, days, lambda s, h: (10.0,) * 3))
    env, res, _ = _replay(
        tmp_path, [_signal(_S0, 0, 0.5), _signal(_S0, 0, 0.5, other)],
        bars=_bars_4h(_C, days, 100.0) + _bars_4h(other, days, 10.0), marks=marks,
        cfg=CryptoPerpConfig(initial_capital=10_000.0, venue_capitals=caps),
        specs={_C: {"qty_step": 1.0}, other: {"qty_step": 1.0, "venue": "VENUE_A"}},
    )
    result = import_execution_record(
        res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=10_000.0, valuation_price_source="mark_price", margin_mode="isolated",
            venue_by_instrument={_C: "BINANCE", other: "VENUE_A"}, venue_capitals=caps,
        ),
    )
    assert result.ok, result.error
    assert result.reconciliation_summary.max_abs_deviation == pytest.approx(0.0)


@pytest.mark.parametrize("case", ["min_qty", "margin", "depth"])
def test_final_fill_obeys_margin_and_remaining_depth(tmp_path: Path, case: str) -> None:
    sig = [_signal(_S0, 0, {"min_qty": 20.0, "margin": 10.0, "depth": 0.05}[case])]
    if case == "min_qty":
        _, _, rec = _replay(tmp_path, sig, specs={_C: {"qty_step": 1.0, "min_qty": 1100.0}})
        assert rec.fills.num_rows == 0
        return
    px, depth = (105.0, 1000.0) if case == "margin" else (100.0, 5.0)
    if case == "depth":
        sig.append(_signal(_S0, 4, 0.10))
    l2 = pd.DataFrame([dict(instrument_id=_C, timestamp_utc=_ts(f"{_S0}T00:00:00Z"), sequence=1, bid_prices=[px - 1.0], bid_sizes=[depth], ask_prices=[px], ask_sizes=[depth])])
    _, _, rec = _replay(tmp_path, sig, l2=l2, rules=_perp_rules(fill_kind="l2_orderbook", fee_rate=0.0))
    buys = [f for f in rec.fills.to_pylist() if f["side"] == "BUY"]
    if case == "margin":
        assert sum(f["qty"] * f["price"] * 0.1 for f in buys) <= 10_000.0
    else:
        assert sum(f["qty"] for f in buys) <= 5.0


def test_import_rejects_wrong_funding_with_balanced_equity(tmp_path: Path) -> None:
    funding = pd.DataFrame([dict(instrument_id=_C, timestamp_utc=_ts(f"{_S0}T08:00:00Z"), funding_rate=0.01)])
    env, _, rec = _replay(tmp_path / "source", [_signal(_S0, 0, 0.1)], funding=funding, days=(_S0,))
    cf, eq = rec.cashflows.to_pandas(), rec.equity.to_pandas()
    cf.loc[0, "amount"] += 9.0
    eq.loc[0, ["equity", "pnl"]] += 9.0
    bad = write_execution_record(
        tmp_path / "changed", fills=rec.fills, daily_positions=rec.daily_positions, equity=eq, costs=rec.costs, cashflows=cf,
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.CRYPTO_PERP_NATIVE,
        backend_version="0.1.0", backend_config_sha256=_CFG_SHA,
    )
    result = import_execution_record(
        bad, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"], market_db=env["db_path"],
        data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=10_000.0, valuation_price_source="mark_price", margin_mode="isolated",
            margin_rates={_C: 0.1}, maintenance_margin_rates={_C: 0.05},
        ),
    )
    assert not result.ok


def test_carry_none_does_not_charge_auxiliary_funding(tmp_path: Path) -> None:
    from dataclasses import replace

    rules = _perp_rules(fee_rate=0.0)
    rules = replace(rules, carry_model=rules.carry_model.model_copy(update={"kind": "none"}))
    funding = pd.DataFrame([dict(instrument_id=_C, timestamp_utc=_ts(f"{_S0}T08:00:00Z"), funding_rate=0.01)])
    _, _, rec = _replay(tmp_path, [_signal(_S0, 0, 0.1)], funding=funding, rules=rules)
    assert all(r["kind"] != "funding" for r in rec.cashflows.to_pylist())


def test_crypto_cache_keys_use_effective_initial_margin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import contextlib
    import io

    env = _build_crypto_env(
        tmp_path / "db", bars_rows=_bars_4h(_C, [_S0], 100.0),
        signal_rows=[_signal(_S0, 0, 0.1)], specs={_C: {"qty_step": 1.0}},
        mark_df=pd.DataFrame(_mark_4h(_C, [_S0], lambda s, h: (100.0,) * 3)),
        start=_S0, end=_S0, write_aux_to_db=True,
    )
    monkeypatch.setattr(bt_handler, "binding_contract", lambda **kw: env["bindings"])
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *a, **kw: env["slot"])
    keys = []
    for i, bt in enumerate(({}, {"futures_execution": {"margin_rate": 1.0}})):
        cfg = tmp_path / f"{i}.json"
        cfg.write_text(json.dumps({"backtest": bt}), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            rc = harness_cli.main([
                "backtest", "--bundle", str(env["signal_dir"]),
                "--backend", "crypto_perp_native", "--config", str(cfg),
                "--output-root", str(tmp_path / "results"), "--run-id", f"run{i}",
            ])
        data = json.loads(out.getvalue())
        assert rc == 0, data.get("error")
        keys.append(data["metrics"]["run_key"])
    assert keys[0] != keys[1]


def test_p1_exact_l2_vwap_remaining_depth_and_declarative_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-1/2/3: importer rejects non-VWAP L2 price & exhausted depth; DuckDB L2 streams windowed; routing/settlement/venue fail closed."""
    l2 = pd.DataFrame([dict(
        instrument_id=_C, timestamp_utc=_ts(f"{_S0}T00:00:00Z"), sequence=1,
        bid_prices=[99.0], bid_sizes=[10.0], ask_prices=[100.0, 102.0, 105.0], ask_sizes=[2.0, 2.0, 1.0],
    )])
    env, _, rec = _replay(tmp_path / "vwap", [_signal(_S0, 0, 0.05)], l2=l2, rules=_perp_rules(fill_kind="l2_orderbook", fee_rate=0.0), days=(_S0,))
    assert rec.fills.to_pylist()[0]["price"] == pytest.approx(101.8)
    # Tamper fill price from exact VWAP 101.8 to 100.0 (inside [100, 105] envelope) with balanced equity -> must reject!
    f_bad = rec.fills.to_pandas(); f_bad.loc[0, "price"] = 100.0
    eq_bad = rec.equity.to_pandas(); eq_bad.loc[0, ["equity", "pnl"]] = [10_000.0, 0.0]
    bad_dir = write_execution_record(
        tmp_path / "bad_vwap", fills=f_bad, daily_positions=rec.daily_positions, equity=eq_bad, costs=rec.costs, cashflows=rec.cashflows,
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.CRYPTO_PERP_NATIVE,
        backend_version="0.1.0", backend_config_sha256=_CFG_SHA,
    )
    imp_bad = import_execution_record(
        bad_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"], market_db=env["db_path"],
        data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=10_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
        ),
    )
    assert not imp_bad.ok and imp_bad.failed_check_id == ImportCheckId.FILL_OUTSIDE_BAR_RANGE.value

    # P1-2: DuckDB L2 streaming pushdown filters out-of-window rows & other instruments, and importer streams without _load_orderbook_l2.
    l2_db = pd.DataFrame([
        dict(instrument_id=_C, timestamp_utc=_ts("2026-03-09T00:00:00Z"), sequence=1, bid_prices=[99.0], bid_sizes=[10.0], ask_prices=[100.0], ask_sizes=[10.0]),
        dict(instrument_id=_C, timestamp_utc=_ts(f"{_S0}T00:00:00Z"), sequence=2, bid_prices=[99.0], bid_sizes=[10.0], ask_prices=[100.0], ask_sizes=[10.0]),
        dict(instrument_id="OTHER.BINANCE", timestamp_utc=_ts(f"{_S0}T00:00:00Z"), sequence=1, bid_prices=[9.0], bid_sizes=[10.0], ask_prices=[10.0], ask_sizes=[10.0]),
    ])
    env_db = _build_crypto_env(
        tmp_path / "l2_db", bars_rows=_bars_4h(_C, [_S0], 100.0), signal_rows=[_signal(_S0, 0, 0.05)],
        specs={_C: {"qty_step": 1.0}}, mark_df=pd.DataFrame(_mark_4h(_C, [_S0], lambda s, h: (100.0,) * 3)),
        l2_df=l2_db, start=_S0, end=_S0, write_aux_to_db=True,
    )
    snap_db = export_backtest_snapshot(
        env_db["signal_dir"], tmp_path / "snap_stream", slot=env_db["slot"], market_db=env_db["db_path"],
        data_bindings=env_db["bindings"], aux_tables={"orderbook_l2": "orderbook_l2", "mark_and_index_bars": "mark_and_index_bars"},
    )
    assert snap_db.manifest.tables["orderbook_l2"]["row_count"] == 1
    from tools.backtest_backends import importer as imp_mod
    monkeypatch.setattr(imp_mod, "_load_orderbook_l2", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("eager load forbidden")))
    res_db = run_crypto_perp_backtest(
        record_dir=tmp_path / "rec_db", snapshot_dir=snap_db, signal_pack=env_db["signal_dir"], slot=env_db["slot"],
        contract_specs=env_db["specs"], rules=_perp_rules(fill_kind="l2_orderbook", fee_rate=0.0),
        config=CryptoPerpConfig(initial_capital=10_000.0), bundle_hash=env_db["bundle"].bundle_hash,
        signal_file_sha256=env_db["signal_sha"], snapshot_manifest_sha256=snap_db.manifest_sha256, backend_config_sha256=_CFG_SHA,
    )
    imp_db = import_execution_record(
        res_db.record_dir, signal_pack=env_db["signal_dir"], snapshot_manifest=snap_db,
        market_db=env_db["db_path"], data_bindings=env_db["bindings"], slot=env_db["slot"],
        options=ImportVerificationOptions(
            initial_capital=10_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
        ),
    )
    assert imp_db.ok, imp_db.error

    # P1-3: settlement_currency mismatch and unsupported margin_model/liquidation_price_source fail closed; domain='perp' alone doesn't route.
    with pytest.raises(BacktestBackendError, match="settlement_currency"):
        _replay(tmp_path / "ccy", [_signal(_S0, 0, 0.1)], specs={_C: {"qty_step": 1.0, "settlement_currency": "USDC"}}, days=(_S0,))
    from dataclasses import replace
    bad_liq_src = replace(_perp_rules(), margin_model=_perp_rules().margin_model.model_copy(update={"liquidation_price_source": "bar_close"}))
    assert bt_cfg._backend_capability_mismatch(BackendId.CRYPTO_PERP_NATIVE, slot=env["slot"], ruleset=bad_liq_src) is not None
    no_kind_rules = parse_execution_rules({
        "schema_version": "execution_rules.v1",
        "margin_model": {"kind": "isolated_cross_mmr", "liquidation_price_source": "mark_price"},
        "carry_model": {"kind": "funding_rate", "settlement_hours": [8]},
        "price_limit_model": {"enabled": False}, "fill_model": {"kind": "bar_open", "t_plus": 0},
        "contracts": {_C: {"fee_mode": "notional_rate", "fee_open": 0.0, "fee_close": 0.0, "fee_close_today": 0.0, "margin_rate": 0.1, "tick_size": 0.01}},
    })
    domain_only_slot = SimpleNamespace(market_db_profile=env["slot"].market_db_profile, universe=SimpleNamespace(specs={}))
    assert not bt_cfg._wants_crypto_perp_native(no_kind_rules, domain_only_slot)


# ---------------------------------------------------------------------------
# Gate 1 R2 Regression Counterexamples (R2 P0-1/2/3, P1-1/3 + CLI passthrough)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model", ["bar_open", "bar_close"])
def test_import_observes_causal_execution_clock(tmp_path: Path, model: str) -> None:
    bars = _bars_4h(_C, [_S0], 100.0)
    bars[0].update(high=101.0 if model == "bar_open" else 110.0, close=100.0 if model == "bar_open" else 108.0)
    cfg = CryptoPerpConfig(initial_capital=10_000.0, slippage_rate=0.05 if model == "bar_open" else 0.0)
    env, run, rec = _replay(
        tmp_path, [_signal(_S0, 0, 0.01 if model == "bar_open" else 0.05)],
        bars=bars, days=(_S0,), cfg=cfg, rules=_perp_rules(fill_kind=model, fee_rate=0.0),
    )
    imp = import_execution_record(
        run.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=10_000.0, fill_model=model, slippage_rate=cfg.slippage_rate,
            valuation_price_source="mark_price", allow_close_liquidation=True, require_exact_open=False,
            margin_mode="isolated", margin_rates={_C: 0.1}, maintenance_margin_rates={_C: 0.05},
            liquidation_fee_rate=0.005,
        ),
    )
    assert imp.ok, imp.error
    if model == "bar_close":
        actual = pd.read_parquet(imp.deviations_path)["actual_qty"].iloc[0]
        assert actual == rec.fills.to_pylist()[0]["qty"]


def test_midnight_liquidation_keeps_session_when_trade_close_matches(tmp_path: Path) -> None:
    t = _ts(f"{_S1}T00:00:00Z")
    bars = _bars_4h(_C, [_S0, _S1], 100.0)
    for bar in bars:
        if bar["timestamp_utc"] == _ts(f"{_S0}T20:00:00Z"):
            bar.update(close=120.0, high=120.0)
    marks = pd.DataFrame(_mark_4h(_C, [_S0, _S1], lambda s, h: (120.0,) * 3 if s == _S0 and h == 20 else (100.0,) * 3))
    funding = pd.DataFrame([dict(instrument_id=_C, timestamp_utc=t, funding_rate=0.01)])
    env, run, _ = _replay(tmp_path, [_signal(_S0, 0, -1.0)], bars=bars, marks=marks, funding=funding)
    imp = import_execution_record(
        run.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=10_000.0, valuation_price_source="mark_price", allow_close_liquidation=True,
            require_exact_open=False, margin_mode="isolated", margin_rates={_C: 0.1},
            maintenance_margin_rates={_C: 0.05}, liquidation_fee_rate=0.005,
        ),
    )
    assert imp.ok, imp.error


def test_sell_margin_is_checked_after_final_resweep(tmp_path: Path) -> None:
    l2 = pd.DataFrame([dict(
        instrument_id=_C, timestamp_utc=_ts(f"{_S0}T00:00:00Z"), sequence=1,
        bid_prices=[100.0, 1.0], bid_sizes=[100.0, 900.0], ask_prices=[101.0], ask_sizes=[1000.0],
    )])
    _, _, rec = _replay(
        tmp_path, [_signal(_S0, 0, -100.0)], l2=l2, days=(_S0,),
        cfg=CryptoPerpConfig(initial_capital=1000.0), rules=_perp_rules(fill_kind="l2_orderbook", fee_rate=0.0),
    )
    sells = [f for f in rec.fills.to_pylist() if f["side"] == "SELL"]
    assert sells and sum(f["qty"] * f["price"] * 0.1 + f["fee"] for f in sells) <= 1000.0 + 1e-9


@pytest.mark.parametrize("flip_weight", [-20.0, -5.0])
def test_flip_margin_accounts_for_realized_close_pnl_and_fee(tmp_path: Path, flip_weight: float) -> None:
    """R2/R3 P0-3 flip: both larger (-20) and smaller (-5 -> -47) reversals must price close PnL & fee and enforce new-leg margin."""
    # Open +50 @ 100 on capital 1000 (open fee 50 -> wallet 950). At 04:00, L2 bid is 1000@90:
    # close 50 @ 90 -> realized pnl -500, close fee 45 -> free = 405; max short = floor(405 / (90 * 0.11)) = 40 (imr+fee = 396 <= 405).
    l2 = pd.DataFrame([
        dict(instrument_id=_C, timestamp_utc=_ts(f"{_S0}T00:00:00Z"), sequence=1, bid_prices=[99.0], bid_sizes=[500.0], ask_prices=[100.0], ask_sizes=[500.0]),
        dict(instrument_id=_C, timestamp_utc=_ts(f"{_S0}T04:00:00Z"), sequence=2, bid_prices=[90.0], bid_sizes=[1000.0], ask_prices=[91.0], ask_sizes=[500.0]),
    ])
    marks = pd.DataFrame(_mark_4h(_C, [_S0], lambda s, h: (90.0,) * 3 if h >= 4 else (100.0,) * 3))
    env, run, rec = _replay(
        tmp_path, [_signal(_S0, 0, 5.0), _signal(_S0, 4, flip_weight)], l2=l2, marks=marks, days=(_S0,),
        cfg=CryptoPerpConfig(initial_capital=1000.0), rules=_perp_rules(fill_kind="l2_orderbook", fee_rate=0.01),
    )
    fills = rec.fills.to_pylist()
    assert len(fills) == 2 and fills[1]["side"] == "SELL"
    opened_short = fills[1]["qty"] - fills[0]["qty"]
    assert opened_short == pytest.approx(40.0)
    assert opened_short * fills[1]["price"] * (0.1 + 0.01) <= 405.0 + 1e-9
    imp = import_execution_record(
        run.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=1000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
            margin_mode="isolated", margin_rates={_C: 0.1}, maintenance_margin_rates={_C: 0.05},
        ),
    )
    assert imp.ok, imp.error


def test_import_rejects_missing_required_funding(tmp_path: Path) -> None:
    funding = pd.DataFrame([dict(instrument_id=_C, timestamp_utc=_ts(f"{_S0}T08:00:00Z"), funding_rate=0.01)])
    env, _, rec = _replay(tmp_path / "source", [_signal(_S0, 0, 0.1)], funding=funding, days=(_S0,))
    eq = rec.equity.to_pandas()
    eq.loc[0, ["equity", "pnl"]] += 10.0
    bad = write_execution_record(
        tmp_path / "missing", fills=rec.fills, daily_positions=rec.daily_positions, equity=eq, costs=rec.costs,
        cashflows=rec.cashflows.slice(0, 0), bundle_hash=env["bundle"].bundle_hash,
        signal_file_sha256=env["signal_sha"], snapshot_manifest_sha256=env["snap"].manifest_sha256,
        backend_id=BackendId.CRYPTO_PERP_NATIVE, backend_version="0.1.0", backend_config_sha256=_CFG_SHA,
    )
    imp = import_execution_record(
        bad, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"], market_db=env["db_path"],
        data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(initial_capital=10_000.0, valuation_price_source="mark_price"),
    )
    assert not imp.ok


@pytest.mark.parametrize("case", ["two_missing_venues", "conflicting_venue"])
def test_missing_or_conflicting_venue_fails_closed(tmp_path: Path, case: str) -> None:
    """R2 P1-3: missing venues across distinct exchanges must never pool into DEFAULT; conflicting venue fails closed."""
    from tools.backtest_backends.importer import ContractSpecRecord

    if case == "two_missing_venues":
        other = "ALTUSDT.VENUE_A"
        bars = _bars_4h(_C, [_S0], 100.0) + _bars_4h(other, [_S0], 10.0)
        marks = pd.DataFrame(_mark_4h(_C, [_S0], lambda s, h: (100.0,) * 3) + _mark_4h(other, [_S0], lambda s, h: (10.0,) * 3))
        env = _build_crypto_env(
            tmp_path, bars_rows=bars, signal_rows=[_signal(_S0, 0, 0.5), _signal(_S0, 0, 0.5, other)],
            specs={_C: {"qty_step": 1.0}, other: {"qty_step": 1.0, "venue": "VENUE_A"}}, mark_df=marks, start=_S0, end=_S0,
        )
        # Strip explicit venue metadata from both instruments so neither carries contract_specs.venue.
        no_venue_specs = {
            cid: ContractSpecRecord(cid, multiplier=1.0, qty_step=1.0, min_qty=1.0, instrument_kind="linear_perp", venue=None, settlement_currency="USDT", pnl_model="linear")
            for cid in (_C, other)
        }
        env["slot"].universe.specs = {cid: SimpleNamespace(qty_step=1.0, multiplier=1.0, min_qty=1.0, min_notional=0.0, instrument_kind="linear_perp", venue=None, settlement_currency="USDT", pnl_model="linear") for cid in (_C, other)}
        with pytest.raises(BacktestBackendError):
            run_crypto_perp_backtest(
                record_dir=tmp_path / "rec", snapshot_dir=env["snap"], signal_pack=env["signal_dir"], slot=env["slot"],
                contract_specs=no_venue_specs, rules=_perp_rules(fee_rate=0.0), config=CryptoPerpConfig(initial_capital=10_000.0),
                bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
                snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
            )
    else:
        with pytest.raises(BacktestBackendError, match="venue"):
            _replay(tmp_path, [_signal(_S0, 0, 0.1)], specs={_C: {"qty_step": 1.0, "venue": "VENUE_A"}}, days=(_S0,))


@pytest.mark.parametrize("model", ["bar_open", "bar_close"])
def test_cli_passes_causal_fill_model_and_slippage_to_importer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    """CLI end-to-end: handlers/backtest.py passes fill_model, slippage_rate, carry_model_kind, and settlement_hours to importer."""
    import contextlib, io

    bars = _bars_4h(_C, [_S0], 100.0)
    bars[0].update(high=101.0 if model == "bar_open" else 110.0, close=100.0 if model == "bar_open" else 108.0)
    marks = pd.DataFrame(_mark_4h(_C, [_S0], lambda s, h: (100.0,) * 3))
    funding = pd.DataFrame([dict(instrument_id=_C, timestamp_utc=_ts(f"{_S0}T08:00:00Z"), funding_rate=0.01)])
    env = _build_crypto_env(
        tmp_path / "db", bars_rows=bars, signal_rows=[_signal(_S0, 0, 0.01 if model == "bar_open" else 0.05)],
        specs={_C: {"qty_step": 1.0}}, mark_df=marks, funding_df=funding, start=_S0, end=_S0, write_aux_to_db=True,
    )
    rules_path = tmp_path / "rules.json"
    rules_path.write_text(json.dumps({
        "schema_version": "execution_rules.v1",
        "fee_model": {"kind": "maker_taker", "supports_close_today": False, "stamp_duty_sell_rate": 0.0},
        "margin_model": {"kind": "isolated_cross_mmr", "liquidation_price_source": "mark_price"},
        "carry_model": {"kind": "none"},
        "price_limit_model": {"enabled": False},
        "fill_model": {"kind": model, "t_plus": 0},
        "defaults": {"linear_perp": {"fee_mode": "notional_rate", "fee_open": 0.0, "fee_close": 0.0, "fee_close_today": 0.0, "margin_rate": 0.1, "maintenance_margin_rate": 0.05, "tick_size": 0.01, "point_value": 1.0}},
    }), encoding="utf-8")
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps({"backtest": {"rules_path": str(rules_path), "initial_capital": 10_000.0, "slippage_rate": 0.05 if model == "bar_open" else 0.0}}), encoding="utf-8")
    monkeypatch.setattr(bt_handler, "binding_contract", lambda **kw: env["bindings"])
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *a, **kw: env["slot"])
    with contextlib.redirect_stdout(io.StringIO()) as out:
        rc = harness_cli.main([
            "backtest", "--bundle", str(env["signal_dir"]), "--backend", "crypto_perp_native",
            "--config", str(cfg_path), "--output-root", str(tmp_path / "out"), "--run-id", f"cli_{model}",
        ])
    data = json.loads(out.getvalue())
    assert rc == 0 and data["ok"] is True, data.get("error")
    if model == "bar_close":
        dev_path = next(a["path"] for a in data["artifacts"] if a["artifact_type"] == "execution_loss_deviations")
        assert float(pd.read_parquet(dev_path)["actual_qty"].iloc[0]) == pytest.approx(4.0)


@pytest.mark.parametrize("case", ["liquidation_with_next_day_funding", "bar_close_final_bar"])
def test_nere3185_cb1_midnight_close_prefix_invariance(tmp_path: Path, case: str) -> None:
    """NERE-3185 CB-1 (I1/I2): midnight close liquidation & bar_close fills preserve exact D prefix regardless of D+1."""
    is_liq = case == "liquidation_with_next_day_funding"
    fill_kind = "bar_open" if is_liq else "bar_close"
    rules = _perp_rules(fill_kind=fill_kind, fee_rate=0.0, imr=0.1, mmr=0.05, settlement_hours=[8])
    cfg = CryptoPerpConfig(initial_capital=10_000.0, margin_mode="isolated", liquidation_fee_rate=0.005)
    sigs_d0 = [_signal(_S0, 0 if is_liq else 20, 1.0 if is_liq else 0.5)]
    fund_df = pd.DataFrame([{"instrument_id": _C, "timestamp_utc": _ts(f"{_S1}T00:00:00Z"), "funding_rate": 0.01}]) if is_liq else None

    def _mfn(s: str, h: int) -> tuple[float, float, float]:
        if is_liq and s == _S0 and h == 20:
            return (80.0, 100.0, 92.0)
        return (100.0, 100.0, 100.0)

    recs: dict[str, tuple[Any, dict[str, Any]]] = {}
    for label, days in (("trunc", [_S0]), ("full", [_S0, _S1])):
        bars = _bars_4h(_C, days, 100.0)
        marks = pd.DataFrame(_mark_4h(_C, days, _mfn))
        env = _build_crypto_env(
            tmp_path / label, bars_rows=bars, signal_rows=sigs_d0, specs={_C: {"qty_step": 1.0}},
            mark_df=marks, funding_df=fund_df, start=days[0], end=days[-1],
        )
        res = run_crypto_perp_backtest(
            record_dir=tmp_path / f"rec_{label}", snapshot_dir=env["snap"], signal_pack=env["signal_dir"], slot=env["slot"],
            contract_specs=env["specs"], rules=rules, config=cfg, bundle_hash=env["bundle"].bundle_hash,
            signal_file_sha256=env["signal_sha"], snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
        )
        imp = import_execution_record(
            res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
            market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
            options=ImportVerificationOptions(
                initial_capital=10_000.0, fill_model=fill_kind, valuation_price_source="mark_price",
                allow_close_liquidation=True, require_exact_open=False, margin_mode="isolated",
                margin_rates={_C: 0.1}, maintenance_margin_rates={_C: 0.05}, liquidation_fee_rate=0.005,
                carry_model_kind="funding_rate" if is_liq else "none",
                funding_settlement_hours=[8] if is_liq else None,
            ),
        )
        assert imp.ok, f"{case}/{label} import failed: {imp.failed_check_id}: {imp.error}"
        assert imp.fill_session_dates is not None
        if not is_liq:
            assert list(imp.fill_session_dates.values()) == [_S0]
        recs[label] = (read_execution_record(res.record_dir), env)

    rec_t, rec_f = recs["trunc"][0], recs["full"][0]
    for tbl in ("daily_positions", "equity", "costs", "cashflows"):
        df_t = getattr(rec_t, tbl).to_pandas()
        df_f = getattr(rec_f, tbl).to_pandas()
        df_f_s0 = df_f.loc[df_f["session_date"] == _S0].reset_index(drop=True)
        pd.testing.assert_frame_equal(df_t, df_f_s0, rtol=0.0, atol=1e-12)
    pd.testing.assert_frame_equal(rec_t.fills.to_pandas(), rec_f.fills.to_pandas(), rtol=0.0, atol=1e-12)
    if is_liq:
        # Position liquidated on S0 close -> zero S1 00:00Z funding charged!
        assert rec_f.cashflows.to_pandas()["kind"].tolist() == ["liquidation"]
        assert rec_f.cashflows.to_pandas()["session_date"].tolist() == [_S0]


@pytest.mark.parametrize("funding_rate", [0.0, 0.0001])
def test_nere3185_cb2_pre_entry_mark_extrema_not_reused_by_funding(tmp_path: Path, funding_rate: float) -> None:
    """NERE-3185 CB-2 (I6): pre-entry mark bar low=80 is never re-consumed at subsequent funding/zero-rate event."""
    marks = pd.DataFrame(_mark_4h(_C, [_S0], lambda s, h: (80.0, 100.0, 100.0) if h == 0 else (100.0, 100.0, 100.0)))
    funding = pd.DataFrame([{"instrument_id": _C, "timestamp_utc": _ts(f"{_S0}T05:00:00Z"), "funding_rate": funding_rate}])
    rules = _perp_rules(fee_rate=0.0, imr=0.1, mmr=0.05, settlement_hours=[1])
    cfg = CryptoPerpConfig(initial_capital=1_000.0, margin_mode="isolated", liquidation_fee_rate=0.005)
    env = _build_crypto_env(
        tmp_path / "env", bars_rows=_bars_4h(_C, [_S0], 100.0), signal_rows=[_signal(_S0, 4, 1.0)],
        specs={_C: {"qty_step": 1.0}}, mark_df=marks, funding_df=funding, start=_S0, end=_S0,
    )
    res = run_crypto_perp_backtest(
        record_dir=tmp_path / "rec", snapshot_dir=env["snap"], signal_pack=env["signal_dir"], slot=env["slot"],
        contract_specs=env["specs"], rules=rules, config=cfg, bundle_hash=env["bundle"].bundle_hash,
        signal_file_sha256=env["signal_sha"], snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
    )
    assert res.diagnostics["liquidation_count"] == 0
    rec = read_execution_record(res.record_dir)
    assert rec.daily_positions.to_pandas()["qty"].tolist() == [10.0]
    imp = import_execution_record(
        res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=1_000.0, valuation_price_source="mark_price", allow_close_liquidation=True,
            require_exact_open=False, margin_mode="isolated", margin_rates={_C: 0.1},
            maintenance_margin_rates={_C: 0.05}, liquidation_fee_rate=0.005, carry_model_kind="funding_rate",
            funding_settlement_hours=[1],
        ),
    )
    assert imp.ok, imp.error

    # Importer must also reject a forged liquidation at 05:00 trying to reuse 00-04 mark low=80.
    t_open, t_fund = _ts(f"{_S0}T04:00:00Z"), _ts(f"{_S0}T05:00:00Z")
    f_amt = -10.0 * 100.0 * funding_rate
    forged = write_execution_record(
        tmp_path / "forged_liq",
        fills=pa.Table.from_pylist([
            {"fill_id": "f-000001", "timestamp_utc": t_open, "instrument_id": _C, "side": "BUY", "qty": 10.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None},
            {"fill_id": "liq-close-000002", "timestamp_utc": t_fund, "instrument_id": _C, "side": "SELL", "qty": 10.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None, "fill_kind": "liquidation_close"},
        ], schema=TABLE_SCHEMAS["fills"]),
        daily_positions=pa.Table.from_pylist([{"session_date": _S0, "instrument_id": _C, "qty": 0.0}], schema=TABLE_SCHEMAS["daily_positions"]),
        equity=pa.Table.from_pylist([{"timestamp_utc": _ts(f"{_S1}T00:00:00Z"), "session_date": _S0, "equity": 1_000.0 + f_amt - 5.0, "pnl": f_amt - 5.0}], schema=TABLE_SCHEMAS["equity"]),
        costs=pa.Table.from_pylist([{"session_date": _S0, "commission": 0.0, "slippage": 0.0, "other": 0.0}], schema=TABLE_SCHEMAS["costs"]),
        cashflows=pa.Table.from_pylist([
            {"cashflow_id": "cf-fund-000001", "timestamp_utc": t_fund, "session_date": _S0, "instrument_id": _C, "venue": "BINANCE", "kind": "funding", "amount": f_amt, "currency": "USDT", "fx_rate_to_base": 1.0},
            {"cashflow_id": "cf-liq-000002", "timestamp_utc": t_fund, "session_date": _S0, "instrument_id": _C, "venue": "BINANCE", "kind": "liquidation", "amount": -5.0, "currency": "USDT", "fx_rate_to_base": 1.0},
        ], schema=TABLE_SCHEMAS["cashflows"]),
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.CRYPTO_PERP_NATIVE,
        backend_version="0.1.0", backend_config_sha256=_CFG_SHA,
    )
    imp_bad = import_execution_record(
        forged, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"], market_db=env["db_path"],
        data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=1_000.0, valuation_price_source="mark_price", allow_close_liquidation=True,
            require_exact_open=False, margin_mode="isolated", margin_rates={_C: 0.1},
            maintenance_margin_rates={_C: 0.05}, liquidation_fee_rate=0.005, carry_model_kind="funding_rate",
            funding_settlement_hours=[1],
        ),
    )
    assert not imp_bad.ok and imp_bad.failed_check_id == ImportCheckId.EQUITY_MISMATCH.value


def test_nere3185_cb3_late_old_mark_bar_does_not_override_newer_mark(tmp_path: Path) -> None:
    """NERE-3185 CB-3 (I1/I5): late-arriving older mark bar (00-04 visible at 09:00) must not overwrite newer 04-08 bar (visible at 08:00)."""
    marks = pd.DataFrame([
        {"instrument_id": _C, "timestamp_utc": _ts(f"{_S0}T00:00:00Z"), "end_utc": _ts(f"{_S0}T04:00:00Z"),
         "available_at_utc": _ts(f"{_S0}T09:00:00Z"), "mark_open": 101.0, "mark_high": 101.0, "mark_low": 90.0, "mark_close": 101.0},
        {"instrument_id": _C, "timestamp_utc": _ts(f"{_S0}T04:00:00Z"), "end_utc": _ts(f"{_S0}T08:00:00Z"),
         "available_at_utc": _ts(f"{_S0}T08:00:00Z"), "mark_open": 100.0, "mark_high": 100.0, "mark_low": 100.0, "mark_close": 100.0},
    ])
    funding = pd.DataFrame([{"instrument_id": _C, "timestamp_utc": _ts(f"{_S0}T09:00:00Z"), "funding_rate": 0.01}])
    rules = _perp_rules(fee_rate=0.0, imr=0.1, mmr=0.05, settlement_hours=[1])
    cfg = CryptoPerpConfig(initial_capital=10_000.0, margin_mode="isolated")
    env = _build_crypto_env(
        tmp_path / "env", bars_rows=_bars_4h(_C, [_S0], 100.0), signal_rows=[_signal(_S0, 0, 0.1)],
        specs={_C: {"qty_step": 1.0}}, mark_df=marks, funding_df=funding, start=_S0, end=_S0,
    )
    res = run_crypto_perp_backtest(
        record_dir=tmp_path / "rec", snapshot_dir=env["snap"], signal_pack=env["signal_dir"], slot=env["slot"],
        contract_specs=env["specs"], rules=rules, config=cfg, bundle_hash=env["bundle"].bundle_hash,
        signal_file_sha256=env["signal_sha"], snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
    )
    rec = read_execution_record(res.record_dir)
    # 09:00 funding uses newer 04-08 bar close=100 (amt=-10.0), NOT stale 00-04 close=101 (-10.1), and EOD MTM uses 100.
    assert rec.cashflows.to_pandas()["amount"].tolist() == pytest.approx([-10.0])
    assert rec.equity.to_pandas()["equity"].tolist() == pytest.approx([9_990.0])
    imp = import_execution_record(
        res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=10_000.0, valuation_price_source="mark_price", allow_close_liquidation=True,
            require_exact_open=False, margin_mode="isolated", margin_rates={_C: 0.1},
            maintenance_margin_rates={_C: 0.05}, carry_model_kind="funding_rate",
            funding_settlement_hours=[1],
        ),
    )
    assert imp.ok, imp.error


@pytest.mark.parametrize(("schedule", "expected_hours"), [
    ([8], {0, 8, 16}),
    ([4], {0, 4, 8, 12, 16, 20}),
    ([1], set(range(24))),
    ([4, 12, 20], {4, 12, 20}),
    ([6, 18], {6, 18}),
    ([1, 9, 17], {1, 9, 17}),
    ([1, 4, 8], {1, 4, 8}),
    ([8, 16, 24], {0, 8, 16}),
])
def test_nere3185_cb4_settlement_hours_schedule_and_subsecond_filter(
    tmp_path: Path, schedule: list[int], expected_hours: set[int],
) -> None:
    """NERE-3185 CB-4 (I2): single-value cadence vs multi-value UTC hour schedule, and strict whole-hour microsecond rejection."""
    from utils.contracts.execution_rules import funding_settlement_hour_matches

    base = _ts(f"{_S0}T00:00:00Z")
    matched = {h for h in range(24) if funding_settlement_hour_matches((base + pd.Timedelta(hours=h)).value, schedule)}
    assert matched == expected_hours
    sample_h = min(expected_hours)
    # Microsecond (+1us) and nanosecond (+1ns) offsets off a valid hour MUST fail closed.
    assert not funding_settlement_hour_matches((base + pd.Timedelta(hours=sample_h, microseconds=1)).value, schedule)
    assert not funding_settlement_hour_matches((base + pd.Timedelta(hours=sample_h, nanoseconds=1)).value, schedule)

    if schedule == [4, 12, 20]:
        fund_rows = [
            {"instrument_id": _C, "timestamp_utc": base + pd.Timedelta(hours=h), "funding_rate": 0.001}
            for h in (0, 4, 8, 12, 16, 20)
        ] + [
            {"instrument_id": _C, "timestamp_utc": base + pd.Timedelta(hours=4, microseconds=1), "funding_rate": 0.001},
        ]
        rules = _perp_rules(fee_rate=0.0, settlement_hours=schedule)
        env = _build_crypto_env(
            tmp_path / "sched", bars_rows=_bars_4h(_C, [_S0], 100.0), signal_rows=[_signal(_S0, 0, 0.1)],
            specs={_C: {"qty_step": 1.0}}, mark_df=pd.DataFrame(_mark_4h(_C, [_S0], lambda s, h: (100.0,) * 3)),
            funding_df=pd.DataFrame(fund_rows), start=_S0, end=_S0,
        )
        res = run_crypto_perp_backtest(
            record_dir=tmp_path / "rec", snapshot_dir=env["snap"], signal_pack=env["signal_dir"], slot=env["slot"],
            contract_specs=env["specs"], rules=rules, config=CryptoPerpConfig(initial_capital=10_000.0),
            bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
            snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
        )
        cf_hours = [ts.hour for ts in read_execution_record(res.record_dir).cashflows.to_pandas()["timestamp_utc"]]
        assert cf_hours == [4, 12, 20]
        imp = import_execution_record(
            res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
            market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
            options=ImportVerificationOptions(
                initial_capital=10_000.0, valuation_price_source="mark_price",
                carry_model_kind="funding_rate", funding_settlement_hours=schedule,
                allow_close_liquidation=True, require_exact_open=False,
            ),
        )
        assert imp.ok, imp.error


@pytest.mark.parametrize(("weight", "expected_qty"), [(0.57, 57.0), (0.69, 69.0), (-0.57, -57.0)])
def test_nere3185_cb6_decimal_order_qty_exact_steps(tmp_path: Path, weight: float, expected_qty: float) -> None:
    """NERE-3185 CB-6: target qty uses exact Decimal arithmetic before step quantization (0.57->57, 0.69->69, -0.57->-57)."""
    _, _, rec = _replay(
        tmp_path, [_signal(_S0, 0, weight)], specs={_C: {"qty_step": 1.0}}, days=(_S0,),
        cfg=CryptoPerpConfig(initial_capital=10_000.0, leverage=1.0), rules=_perp_rules(fee_rate=0.0),
    )
    assert rec.fills.to_pandas()["qty"].tolist() == [abs(expected_qty)]
    assert rec.daily_positions.to_pandas()["qty"].tolist() == [expected_qty]


@pytest.mark.parametrize("slip", [0., .01])
def test_midnight_funding_liquidates_bar_close_entry(tmp_path: Path, slip: float) -> None:
    """NERE-3185 Gate1-R1 P0-1 (CB-1 / I1, I2, I6): D bar_close entry precedes D+1 00:00Z funding liquidation at same ns."""
    t = _ts(f"{_S1}T00:00:00Z")
    funding = pd.DataFrame([dict(instrument_id=_C, timestamp_utc=t, funding_rate=0.06)])
    cfg = CryptoPerpConfig(initial_capital=10_000, margin_mode="isolated", liquidation_fee_rate=0.005, slippage_rate=slip)
    env, res, rec = _replay(
        tmp_path, [_signal(_S0, 20, 0.1)], funding=funding, cfg=cfg,
        rules=_perp_rules(fill_kind="bar_close", fee_rate=0, settlement_hours=[8]),
    )
    assert rec.fills["side"].to_pylist() == ["BUY", "SELL"]
    assert rec.fills["timestamp_utc"].to_pylist() == [t, t]
    assert rec.fills["price"].to_pylist() == [100. * (1 + slip), 100.]
    assert rec.cashflows["session_date"].to_pylist() == [_S1, _S1]
    result = import_execution_record(
        res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"], slot=env["slot"],
        market_db=env["db_path"], data_bindings=env["bindings"],
        options=ImportVerificationOptions(
            initial_capital=10_000, fill_model="bar_close", valuation_price_source="mark_price",
            allow_close_liquidation=True, margin_mode="isolated", margin_rates={_C: 0.1},
            maintenance_margin_rates={_C: 0.05}, liquidation_fee_rate=0.005, carry_model_kind="funding_rate",
            funding_settlement_hours=[8], slippage_rate=slip,
        ),
    )
    assert result.ok, result.error
    assert result.fill_session_dates == {"f-000001": _S0, "liq-close-000002": _S1}


def test_partial_liq_does_not_satisfy_native_mmr(tmp_path: Path) -> None:
    """NERE-3185 Gate1-R1 P0-2 (CB-5 / I6): 1-lot liq- fill cannot mask 99 omitted liquidation lots on native record."""
    marks = pd.DataFrame(_mark_4h(_C, [_S0], lambda _, h: (85.0 if h == 8 else 100.0, 100.0, 100.0)))
    cfg = CryptoPerpConfig(initial_capital=10_000, margin_mode="isolated", liquidation_fee_rate=0.005)
    env, _, rec = _replay(tmp_path, [_signal(_S0, 0, 1.0)], marks=marks, cfg=cfg, days=(_S0,))
    fills, cfs, pos, eq = (getattr(rec, k).to_pylist() for k in ("fills", "cashflows", "daily_positions", "equity"))
    assert fills[1]["qty"] == 100 and cfs[0]["amount"] == -50
    fills[1].update(fill_id="liq-000002", qty=1.0)
    cfs[0]["amount"], pos[0]["qty"] = -0.5, 99.0
    eq[0].update(equity=9_999.5, pnl=-0.5)
    tbl = lambda rows, kind: pa.Table.from_pylist(rows, schema=TABLE_SCHEMAS[kind])
    forged = write_execution_record(
        tmp_path / "partial", fills=tbl(fills, "fills"), cashflows=tbl(cfs, "cashflows"),
        daily_positions=tbl(pos, "daily_positions"), equity=tbl(eq, "equity"), costs=rec.costs,
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.CRYPTO_PERP_NATIVE,
        backend_version="0.1.0", backend_config_sha256=_CFG_SHA,
    )
    result = import_execution_record(
        forged, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"], slot=env["slot"],
        market_db=env["db_path"], data_bindings=env["bindings"],
        options=ImportVerificationOptions(
            initial_capital=10_000, fill_model="bar_open", valuation_price_source="mark_price",
            allow_close_liquidation=True, margin_mode="isolated", margin_rates={_C: 0.1},
            maintenance_margin_rates={_C: 0.05}, liquidation_fee_rate=0.005,
        ),
    )
    assert not result.ok


def test_zero_funding_clock_cannot_hide_liquidation(tmp_path: Path) -> None:
    """NERE-3185 Gate1-R1 P0-3 (CB-5 / I6): omitting a 0% funding row must not skip trusted funding-clock MMR check."""
    # A partial sale after the healthy 04:00 mark leaves 4.47 for 15 of maintenance.
    bars = _bars_4h(_C, [_S0], 100.)
    bars[1].update(open=89., low=89.)
    funding = pd.DataFrame([dict(instrument_id=_C, timestamp_utc=_ts(f"{_S0}T05:00:00Z"), funding_rate=0.)])
    cfg = CryptoPerpConfig(initial_capital=1000, margin_mode="cross", leverage=8)
    env, res, rec = _replay(
        tmp_path, [_signal(_S0, 0, 1.), _signal(_S0, 4, .84)], days=(_S0,), bars=bars, funding=funding, cfg=cfg,
        rules=_perp_rules(fee_rate=.01, settlement_hours=[1]),
    )
    assert res.diagnostics["liquidation_count"] == 1
    assert rec.fills["qty"].to_pylist() == [80., 77., 3.]
    assert rec.fills["timestamp_utc"][-1].as_py() == _ts(f"{_S0}T05:00:00Z")
    pos, eq = rec.daily_positions.to_pylist(), rec.equity.to_pylist()
    pos[0]["qty"] = 3.
    eq[0].update(equity=4.47, pnl=-995.53)
    forged = write_execution_record(
        tmp_path / "omitted", fills=rec.fills.slice(0, 2), cashflows=rec.cashflows.slice(0, 0),
        costs=pa.Table.from_pylist([dict(rec.costs.to_pylist()[0], commission=148.53)], schema=rec.costs.schema),
        daily_positions=pa.Table.from_pylist(pos, schema=TABLE_SCHEMAS["daily_positions"]),
        equity=pa.Table.from_pylist(eq, schema=TABLE_SCHEMAS["equity"]),
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.CRYPTO_PERP_NATIVE,
        backend_version="0.1.0", backend_config_sha256=_CFG_SHA,
    )
    result = import_execution_record(
        forged, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"], slot=env["slot"],
        market_db=env["db_path"], data_bindings=env["bindings"],
        options=ImportVerificationOptions(
            initial_capital=1_000, valuation_price_source="mark_price", allow_close_liquidation=True,
            margin_mode="cross", leverage=8, margin_rates={_C: 0.1}, maintenance_margin_rates={_C: 0.05},
            liquidation_fee_rate=0.005, carry_model_kind="funding_rate", funding_settlement_hours=[1],
        ),
    )
    assert not result.ok and "Missing required cross liquidation" in (result.error or ""), result.error


def test_overlapping_mark_extrema_cannot_predate_entry(tmp_path: Path) -> None:
    """NERE-3185 Gate1-R1 P1-1 (CB-2 / I6): aggregate mark bar spanning entry cannot consume pre-entry low/high extrema."""
    marks = _mark_4h(_C, [_S0], lambda _, h: (80.0 if h == 0 else 100.0, 100.0, 100.0))
    marks[0]["end_utc"] = _ts(f"{_S0}T08:00:00Z")
    del marks[1]
    env, res, rec = _replay(
        tmp_path, [_signal(_S0, 4, 1.0)], marks=pd.DataFrame(marks), days=(_S0,),
        cfg=CryptoPerpConfig(initial_capital=1_000, margin_mode="isolated"),
        rules=_perp_rules(fee_rate=0),
    )
    assert res.diagnostics["liquidation_count"] == 0
    assert rec.daily_positions["qty"].to_pylist() == [10.0]
    imp = import_execution_record(
        res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"], slot=env["slot"],
        market_db=env["db_path"], data_bindings=env["bindings"],
        options=ImportVerificationOptions(
            initial_capital=1_000, valuation_price_source="mark_price", allow_close_liquidation=True,
            require_exact_open=False, margin_mode="isolated", margin_rates={_C: 0.1},
            maintenance_margin_rates={_C: 0.05}, carry_model_kind="none",
        ),
    )
    assert imp.ok, imp.error


# ---------------------------------------------------------------------------
# NERE-3237 (S2): G1 Causal L2 Sizing/Valuation & G4 L2 Stress Slippage + I5
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", [
    "mutate_open_100x_isolated",
    "mutate_open_100x_cross",
    "delete_bars_open_cross",
    "missing_l2_fail_closed",
    "empty_book_fail_closed",
    "mid_one_sided_fail_closed",
])
def test_nere3237_g1_l2_causal_anti_lookahead_and_fail_closed(tmp_path: Path, case: str) -> None:
    """NERE-3237 G1 (I1): use_l2=True never reads bars.open across first-open, existing-position rebalance, and cross margin; missing/invisible L2 fails closed."""
    from tools.backtest_backends.importer import L2OrderbookStream

    alt = "ETHUSDT.BINANCE"
    specs = {_C: {"qty_step": 1.0, "venue": "BINANCE"}, alt: {"qty_step": 1.0, "venue": "BINANCE"}}
    rules = _perp_rules(fill_kind="l2_orderbook", fee_rate=0.0, imr=0.1, mmr=0.05)

    if case in ("missing_l2_fail_closed", "empty_book_fail_closed", "mid_one_sided_fail_closed"):
        if case == "missing_l2_fail_closed":
            l2 = pd.DataFrame([dict(
                instrument_id=_C, timestamp_utc=_ts(f"{_S0}T00:00:00Z"),
                available_at_utc=_ts(f"{_S0}T00:00:00Z") + pd.Timedelta(nanoseconds=1),
                sequence=1, bid_prices=[99.0], bid_sizes=[10.0], ask_prices=[100.0], ask_sizes=[10.0],
            )])
            ref_mode = "bbo_directional"
        elif case == "empty_book_fail_closed":
            l2 = pd.DataFrame([dict(
                instrument_id=_C, timestamp_utc=_ts(f"{_S0}T00:00:00Z"), sequence=1,
                bid_prices=[99.0], bid_sizes=[0.0], ask_prices=[100.0], ask_sizes=[0.0],
            )])
            ref_mode = "bbo_directional"
        else:
            l2 = pd.DataFrame([dict(
                instrument_id=_C, timestamp_utc=_ts(f"{_S0}T00:00:00Z"), sequence=1,
                bid_prices=[99.0], bid_sizes=[0.0], ask_prices=[100.0], ask_sizes=[10.0],
            )])
            ref_mode = "mid"
        with pytest.raises(BacktestBackendError):
            _replay(
                tmp_path, [_signal(_S0, 0, 0.1)], l2=l2, days=(_S0,), rules=rules,
                cfg=CryptoPerpConfig(initial_capital=10_000.0, l2_reference_price=ref_mode),
            )
        return

    # Verify L2OrderbookStream.top_of_book enforces strict causal avail_ns <= ts_ns and skips depleted levels.
    t0, t1 = _ts(f"{_S0}T00:00:00Z"), _ts(f"{_S0}T04:00:00Z")
    l2_df = pd.DataFrame([
        dict(instrument_id=_C, timestamp_utc=t0, available_at_utc=t0, sequence=1, bid_prices=[99.0], bid_sizes=[50.0], ask_prices=[100.0, 102.0], ask_sizes=[20.0, 50.0]),
        dict(instrument_id=alt, timestamp_utc=t0, available_at_utc=t0, sequence=1, bid_prices=[49.0], bid_sizes=[50.0], ask_prices=[50.0], ask_sizes=[50.0]),
        dict(instrument_id=_C, timestamp_utc=t1, available_at_utc=t1, sequence=2, bid_prices=[101.0], bid_sizes=[50.0], ask_prices=[102.0], ask_sizes=[50.0]),
        dict(instrument_id=alt, timestamp_utc=t1, available_at_utc=t1, sequence=2, bid_prices=[51.0], bid_sizes=[50.0], ask_prices=[52.0], ask_sizes=[50.0]),
    ])
    stream_pq = tmp_path / "tob.parquet"
    pq.write_table(pa.Table.from_pandas(l2_df, preserve_index=False), stream_pq)
    stream = L2OrderbookStream(stream_pq)
    stream.advance_to(int(t0.value) - 1)
    assert stream.top_of_book(_C) == (None, None)
    stream.advance_to(int(t0.value))
    assert stream.top_of_book(_C) == (99.0, 100.0)
    stream.sweep(_C, "BUY", 20.0, commit=True)
    assert stream.top_of_book(_C) == (99.0, 102.0)

    margin_mode = "isolated" if case == "mutate_open_100x_isolated" else "cross"
    marks = pd.DataFrame(
        _mark_4h(_C, [_S0], lambda s, h: (100.0,) * 3 if h == 0 else (101.5,) * 3)
        + _mark_4h(alt, [_S0], lambda s, h: (50.0,) * 3 if h == 0 else (51.5,) * 3)
    )
    sigs = [
        _signal(_S0, 0, 0.2, _C),
        _signal(_S0, 0, 0.1, alt),
        _signal(_S0, 4, 0.4, _C),
        _signal(_S0, 4, 0.2, alt),
    ]
    bars_base = _bars_4h(_C, [_S0], 100.0) + _bars_4h(alt, [_S0], 50.0)
    if case == "delete_bars_open_cross":
        bars_alt = [dict(r, open=float("nan")) for r in bars_base if r["timestamp_utc"] != t1]
    else:
        bars_alt = [dict(r, open=r["open"] * 100.0) for r in bars_base]

    cfg = CryptoPerpConfig(initial_capital=10_000.0, margin_mode=margin_mode)
    env_b, res_b, rec_b = _replay(tmp_path / "base", sigs, bars=bars_base, marks=marks, l2=l2_df, specs=specs, days=(_S0,), rules=rules, cfg=cfg)
    env_a, res_a, rec_a = _replay(tmp_path / "alt", sigs, bars=bars_alt, marks=marks, l2=l2_df, specs=specs, days=(_S0,), rules=rules, cfg=cfg)

    assert res_b.diagnostics == res_a.diagnostics
    for tbl in ("fills", "daily_positions", "equity", "costs", "cashflows"):
        pd.testing.assert_frame_equal(getattr(rec_b, tbl).to_pandas(), getattr(rec_a, tbl).to_pandas(), rtol=0.0, atol=0.0)
    for env_x, res_x in ((env_b, res_b), (env_a, res_a)):
        imp = import_execution_record(
            res_x.record_dir, signal_pack=env_x["signal_dir"], snapshot_manifest=env_x["snap"],
            market_db=env_x["db_path"], data_bindings=env_x["bindings"], slot=env_x["slot"],
            options=ImportVerificationOptions(
                initial_capital=10_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
                margin_mode=margin_mode, margin_rates={_C: 0.1, alt: 0.1},
                maintenance_margin_rates={_C: 0.05, alt: 0.05}, l2_reference_price="bbo_directional",
            ),
        )
        assert imp.ok, imp.error
        assert imp.reconciliation_summary is not None
        assert imp.reconciliation_summary.compared_count == imp.reconciliation_summary.bar_count == 2
        assert imp.reconciliation_summary.coverage == pytest.approx(1.0)


@pytest.mark.parametrize("case", ["buy_flip_suppressed", "sell_flip_suppressed", "mid_vs_bbo_sizing"])
def test_nere3237_g1_bbo_directional_quantization_flip_and_mid_mode(tmp_path: Path, case: str) -> None:
    """NERE-3237 G1: bbo_directional suppresses discrete quantization direction flips inside the bid-ask band; mid mode sizes on causal mid."""
    rules = _perp_rules(fill_kind="l2_orderbook", fee_rate=0.0, imr=0.1, mmr=0.05)
    t0, t1 = _ts(f"{_S0}T00:00:00Z"), _ts(f"{_S0}T04:00:00Z")
    marks = pd.DataFrame(_mark_4h(_C, [_S0], lambda s, h: (100.0,) * 3))
    if case in ("buy_flip_suppressed", "sell_flip_suppressed"):
        # Open +10 @ 100 on capital 1000. At 04:00, bid=90, ask=110 (mid=100):
        # tw=1.05 -> prelim(mid)=10.5 (BUY) -> ask=110 gives floor(9.545)=9 (SELL flip!) -> suppressed!
        # tw=0.99 -> prelim(mid)=9.9 (SELL) -> bid=90 gives floor(11.0)=11 (BUY flip!) -> suppressed!
        l2 = pd.DataFrame([
            dict(instrument_id=_C, timestamp_utc=t0, sequence=1, bid_prices=[99.0], bid_sizes=[100.0], ask_prices=[100.0], ask_sizes=[100.0]),
            dict(instrument_id=_C, timestamp_utc=t1, sequence=2, bid_prices=[90.0], bid_sizes=[100.0], ask_prices=[110.0], ask_sizes=[100.0]),
        ])
        tw1 = 1.05 if case == "buy_flip_suppressed" else 0.99
        _, _, rec = _replay(
            tmp_path, [_signal(_S0, 0, 1.0), _signal(_S0, 4, tw1)],
            marks=marks, l2=l2, days=(_S0,), rules=rules,
            cfg=CryptoPerpConfig(initial_capital=1_000.0, l2_reference_price="bbo_directional"),
        )
        fills = rec.fills.to_pylist()
        assert len(fills) == 1 and fills[0]["qty"] == pytest.approx(10.0)
        assert rec.daily_positions.to_pylist()[0]["qty"] == pytest.approx(10.0)
    else:
        # Bid=90, Ask=110 (mid=100), capital=1000, tw=1.0: mid sizes floor(1000/100)=10; bbo_directional(BUY) sizes floor(1000/110)=9.
        l2 = pd.DataFrame([dict(
            instrument_id=_C, timestamp_utc=t0, sequence=1,
            bid_prices=[90.0], bid_sizes=[100.0], ask_prices=[110.0], ask_sizes=[100.0],
        )])
        marks_110 = pd.DataFrame(_mark_4h(_C, [_S0], lambda s, h: (110.0,) * 3))
        for mode, exp_qty in (("mid", 10.0), ("bbo_directional", 9.0)):
            env, res, rec = _replay(
                tmp_path / mode, [_signal(_S0, 0, 1.0)], marks=marks_110, l2=l2, days=(_S0,), rules=rules,
                cfg=CryptoPerpConfig(initial_capital=1_000.0, l2_reference_price=mode),
            )
            assert rec.fills.to_pylist()[0]["qty"] == pytest.approx(exp_qty)
            imp = import_execution_record(
                res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
                market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
                options=ImportVerificationOptions(
                    initial_capital=1_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
                    l2_reference_price=mode,
                ),
            )
            assert imp.ok, imp.error
            assert imp.reconciliation_summary is not None and imp.reconciliation_summary.coverage == pytest.approx(1.0)
            ref_px_recorded = float(imp.reconciliation_table["price"].iloc[0])
            assert ref_px_recorded == pytest.approx(100.0 if mode == "mid" else 110.0)


@pytest.mark.parametrize("tamper_bps", [1.0, -1.0])
def test_nere3237_g4_l2_stress_slippage_golden_and_vwap_tamper_rejection(tmp_path: Path, tamper_bps: float) -> None:
    """NERE-3237 G4 / NERE-3286 CB-G2-2 (I5 golden sample): ask BBO 100, VWAP 101, stress 1%, qty 1, EOD 100, fee 0 -> px 102.01, PnL -2.01, costs.slippage 1.01 (Decision #1: abs(recorded_px - raw_vwap), excluding depth impact); +/-1 bp tamper rejected."""
    t0 = _ts(f"{_S0}T00:00:00Z")
    l2 = pd.DataFrame([dict(
        instrument_id=_C, timestamp_utc=t0, sequence=1,
        bid_prices=[99.0], bid_sizes=[10.0], ask_prices=[100.0, 102.0], ask_sizes=[0.5, 0.5],
    )])
    marks = pd.DataFrame(_mark_4h(_C, [_S0], lambda s, h: (100.0,) * 3))
    rules = _perp_rules(fill_kind="l2_orderbook", fee_rate=0.0, imr=0.1, mmr=0.05)
    cfg = CryptoPerpConfig(initial_capital=1_000.0, slippage_rate=0.01)
    env, res, rec = _replay(
        tmp_path / "golden", [_signal(_S0, 0, 0.1)], marks=marks, l2=l2, days=(_S0,),
        specs={_C: {"qty_step": 1.0}}, rules=rules, cfg=cfg,
    )
    fill = rec.fills.to_pylist()[0]
    eq = rec.equity.to_pylist()[0]
    cost = rec.costs.to_pylist()[0]
    assert fill["qty"] == pytest.approx(1.0)
    assert fill["price"] == pytest.approx(102.01)
    assert eq["pnl"] == pytest.approx(-2.01)
    assert eq["equity"] == pytest.approx(1_000.0 - 2.01)
    assert cost["slippage"] == pytest.approx(1.01)
    assert cost["commission"] == pytest.approx(0.0)

    imp_ok = import_execution_record(
        res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=1_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
            slippage_rate=0.01, margin_mode="isolated", margin_rates={_C: 0.1},
            maintenance_margin_rates={_C: 0.05},
        ),
    )
    assert imp_ok.ok, imp_ok.error

    # Tamper fills.price by +/-1 bp with fully re-balanced equity and valid record.json digests -> importer MUST reject!
    f_bad = rec.fills.to_pandas()
    tampered_px = 102.01 * (1.0 + tamper_bps * 1e-4)
    f_bad.loc[0, "price"] = tampered_px
    eq_bad = rec.equity.to_pandas()
    tampered_pnl = 100.0 - tampered_px
    eq_bad.loc[0, "pnl"] = tampered_pnl
    eq_bad.loc[0, "equity"] = 1_000.0 + tampered_pnl
    costs_bad = rec.costs.to_pandas()
    costs_bad.loc[0, "slippage"] = abs(tampered_px - 101.0)
    bad_dir = write_execution_record(
        tmp_path / "tampered", fills=f_bad, daily_positions=rec.daily_positions, equity=eq_bad,
        costs=costs_bad, cashflows=rec.cashflows, bundle_hash=env["bundle"].bundle_hash,
        signal_file_sha256=env["signal_sha"], snapshot_manifest_sha256=env["snap"].manifest_sha256,
        backend_id=BackendId.CRYPTO_PERP_NATIVE, backend_version="0.1.0", backend_config_sha256=_CFG_SHA,
    )
    imp_bad = import_execution_record(
        bad_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"], market_db=env["db_path"],
        data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=1_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
            slippage_rate=0.01, margin_mode="isolated", margin_rates={_C: 0.1},
            maintenance_margin_rates={_C: 0.05},
        ),
    )
    assert not imp_bad.ok and imp_bad.failed_check_id == ImportCheckId.FILL_OUTSIDE_BAR_RANGE.value


def test_l2_memo_separates_depth(tmp_path: Path) -> None:
    """NERE-3286 CB-G2-2 (Codex B1): multi-level L2 costs.slippage uses raw_vwap, excluding depth impact."""
    book = pd.DataFrame([dict(
        instrument_id=_C, timestamp_utc=_ts(f"{_S0}T00:00:00Z"), sequence=1,
        bid_prices=[99.], bid_sizes=[10.], ask_prices=[100., 102.], ask_sizes=[.5, .5])])
    _, _, r = _replay(tmp_path / "case", [_signal(_S0, 0, .1)],
        l2=book, days=(_S0,), rules=_perp_rules(fill_kind="l2_orderbook",
        fee_rate=0., imr=.1, mmr=.05),
        cfg=CryptoPerpConfig(initial_capital=1000., slippage_rate=.01))
    assert r.fills["price"][0].as_py() == pytest.approx(102.01)
    assert r.costs["slippage"][0].as_py() == pytest.approx(1.01)


@pytest.mark.parametrize("case", ["isolated", "cross_mid", "cross_marked_100"])
def test_nere3237_g4_eval_open_margin_clip_with_stress_slippage(tmp_path: Path, case: str) -> None:
    """NERE-3237 G4 + Gate1-R1 P0-1: _eval_open applies stress slippage and preserves post-trade cross available margin."""
    is_iso = case == "isolated"
    is_m100 = case == "cross_marked_100"
    margin_mode = "isolated" if is_iso else "cross"
    hour = 4 if is_m100 else 0
    l2 = pd.DataFrame([dict(
        instrument_id=_C, timestamp_utc=_ts(f"{_S0}T{hour:02d}:00:00Z"), sequence=1,
        bid_prices=[100.0 if is_m100 else 99.0], bid_sizes=[1000.0], ask_prices=[100.0], ask_sizes=[1000.0],
    )])
    marks = pd.DataFrame(_mark_4h(_C, [_S0], lambda s, h: (100.0 if is_m100 else 110.0,) * 3))
    mmr = 0.01 if is_m100 else 0.05
    rules = _perp_rules(fill_kind="l2_orderbook", fee_rate=0.0, imr=0.1, mmr=mmr)
    cfg = CryptoPerpConfig(initial_capital=1_000.0, margin_mode=margin_mode, slippage_rate=0.10)
    env, res, rec = _replay(
        tmp_path, [_signal(_S0, hour, 10.0)], marks=marks, l2=l2, days=(_S0,),
        specs={_C: {"qty_step": 1.0}}, rules=rules, cfg=cfg,
    )
    fill = rec.fills.to_pylist()[0]
    assert res.diagnostics["margin_clipped_events"] == 1
    assert fill["price"] == pytest.approx(110.0)
    assert fill["qty"] * fill["price"] * 0.1 <= 1_000.0 + 1e-9
    if is_iso:
        assert fill["qty"] == pytest.approx(90.0)
    else:
        val_px = 100.0 if is_m100 else 99.5
        exp_qty = 50.0 if is_m100 else 48.0
        assert fill["qty"] == pytest.approx(exp_qty)
        marked_equity = 1_000.0 + fill["qty"] * (val_px - fill["price"])
        assert marked_equity - fill["qty"] * val_px * 0.1 >= -1e-9
    imp = import_execution_record(
        res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=1_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
            slippage_rate=0.10, margin_mode=margin_mode, margin_rates={_C: 0.1},
            maintenance_margin_rates={_C: mmr},
        ),
    )
    assert imp.ok, imp.error


def test_nere3237_g4_slippage_precedence_validation_and_liq_exemption(tmp_path: Path) -> None:
    """NERE-3237 G4 (I5): (contract_id, side) > contract_id > global slippage_rate; invalid rates fail closed; liq-close-* never gets stress slippage."""
    alt = "ETHUSDT.BINANCE"
    specs = {_C: {"qty_step": 1.0}, alt: {"qty_step": 1.0}}
    t0, t1 = _ts(f"{_S0}T00:00:00Z"), _ts(f"{_S0}T04:00:00Z")
    l2 = pd.DataFrame([
        dict(instrument_id=_C, timestamp_utc=t0, sequence=1, bid_prices=[100.0], bid_sizes=[100.0], ask_prices=[100.0], ask_sizes=[100.0]),
        dict(instrument_id=alt, timestamp_utc=t0, sequence=1, bid_prices=[50.0], bid_sizes=[100.0], ask_prices=[50.0], ask_sizes=[100.0]),
        dict(instrument_id=_C, timestamp_utc=t1, sequence=2, bid_prices=[100.0], bid_sizes=[100.0], ask_prices=[100.0], ask_sizes=[100.0]),
        dict(instrument_id=alt, timestamp_utc=t1, sequence=2, bid_prices=[50.0], bid_sizes=[100.0], ask_prices=[50.0], ask_sizes=[100.0]),
    ])
    marks = pd.DataFrame(_mark_4h(_C, [_S0], lambda s, h: (100.0,) * 3) + _mark_4h(alt, [_S0], lambda s, h: (50.0,) * 3))
    bars = _bars_4h(_C, [_S0], 100.0) + _bars_4h(alt, [_S0], 50.0)
    rules = _perp_rules(fill_kind="l2_orderbook", fee_rate=0.0, imr=0.1, mmr=0.05)
    # Global=0.001, BTC contract=0.005, (BTC, SELL)=0.02 -> BTC BUY uses 0.005, BTC SELL uses 0.02, ETH BUY/SELL use 0.001.
    overrides: dict[Any, Any] = {_C: 0.005, (_C, "SELL"): 0.02}
    sigs = [
        _signal(_S0, 0, 0.1, _C),
        _signal(_S0, 0, 0.1, alt),
        _signal(_S0, 4, 0.0, _C),
        _signal(_S0, 4, 0.0, alt),
    ]
    cfg = CryptoPerpConfig(initial_capital=10_000.0, slippage_rate=0.001, slippage_overrides=overrides)
    env, res, rec = _replay(tmp_path / "prec", sigs, bars=bars, marks=marks, l2=l2, specs=specs, days=(_S0,), rules=rules, cfg=cfg)
    by_key = {(f["instrument_id"], f["side"]): f["price"] for f in rec.fills.to_pylist()}
    assert by_key[(_C, "BUY")] == pytest.approx(100.0 * 1.005)
    assert by_key[(_C, "SELL")] == pytest.approx(100.0 * (1.0 - 0.02))
    assert by_key[(alt, "BUY")] == pytest.approx(50.0 * 1.001)
    assert by_key[(alt, "SELL")] == pytest.approx(50.0 * (1.0 - 0.001))

    imp = import_execution_record(
        res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=10_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
            slippage_rate=0.001, slippage_overrides=overrides, margin_mode="isolated",
            margin_rates={_C: 0.1, alt: 0.1}, maintenance_margin_rates={_C: 0.05, alt: 0.05},
        ),
    )
    assert imp.ok, imp.error

    # Invalid slippage configs fail closed in engine and importer.
    bad_cfgs = [
        CryptoPerpConfig(initial_capital=10_000.0, slippage_rate=-0.01),
        CryptoPerpConfig(initial_capital=10_000.0, slippage_rate=float("nan")),
        CryptoPerpConfig(initial_capital=10_000.0, slippage_rate=1.0),
        CryptoPerpConfig(initial_capital=10_000.0, slippage_overrides={(_C, "SELL"): 1.0}),
        CryptoPerpConfig(initial_capital=10_000.0, slippage_overrides={(_C, "SELL"): 1.5}),
        CryptoPerpConfig(initial_capital=10_000.0, slippage_overrides={_C: 1.0}),
        CryptoPerpConfig(initial_capital=10_000.0, slippage_overrides={_C: {"BUY": -0.001}}),
        CryptoPerpConfig(initial_capital=10_000.0, slippage_overrides={_C: {"BAD": 0.01}}),
    ]
    for idx, bcfg in enumerate(bad_cfgs):
        with pytest.raises(BacktestBackendError):
            run_crypto_perp_backtest(
                record_dir=tmp_path / f"bad_{idx}", snapshot_dir=env["snap"], signal_pack=env["signal_dir"],
                slot=env["slot"], contract_specs=env["specs"], rules=rules, config=bcfg,
                bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
                snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
            )
    imp_bad_ov = import_execution_record(
        res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=10_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
            slippage_rate=0.001, slippage_overrides={(_C, "SELL"): 1.0},
        ),
    )
    assert not imp_bad_ov.ok and imp_bad_ov.failed_check_id == ImportCheckId.FILL_OUTSIDE_BAR_RANGE.value

    # Liquidation fill (liq-close-*) on L2 MUST NOT apply stress slippage even when slippage_rate/overrides are set.
    l2_liq = pd.DataFrame([
        dict(instrument_id=_C, timestamp_utc=t0, sequence=1, bid_prices=[99.0], bid_sizes=[200.0], ask_prices=[100.0], ask_sizes=[200.0]),
        dict(instrument_id=_C, timestamp_utc=t1, sequence=2, bid_prices=[90.0], bid_sizes=[200.0], ask_prices=[91.0], ask_sizes=[200.0]),
    ])
    marks_liq = pd.DataFrame(_mark_4h(_C, [_S0], lambda s, h: (85.0, 100.0, 90.0) if h == 0 else (90.0, 90.0, 90.0)))
    env_l, res_l, rec_l = _replay(
        tmp_path / "liq_exempt", [_signal(_S0, 0, 1.0)], marks=marks_liq, l2=l2_liq, days=(_S0,),
        rules=rules, cfg=CryptoPerpConfig(initial_capital=1_000.0, slippage_rate=0.05, slippage_overrides={(_C, "SELL"): 0.10}),
    )
    fills_l = rec_l.fills.to_pylist()
    assert len(fills_l) == 2 and fills_l[1]["fill_id"].startswith("liq-close-")
    assert fills_l[0]["price"] == pytest.approx(100.0 * 1.05)  # regular BUY gets 5% stress slippage
    assert fills_l[1]["price"] == pytest.approx(90.0)  # liq-close SELL uses raw L2 VWAP 90.0 (no 10% slippage!)
    imp_l = import_execution_record(
        res_l.record_dir, signal_pack=env_l["signal_dir"], snapshot_manifest=env_l["snap"],
        market_db=env_l["db_path"], data_bindings=env_l["bindings"], slot=env_l["slot"],
        options=ImportVerificationOptions(
            initial_capital=1_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
            allow_close_liquidation=True, margin_mode="isolated", margin_rates={_C: 0.1},
            maintenance_margin_rates={_C: 0.05}, liquidation_fee_rate=0.005, slippage_rate=0.05,
            slippage_overrides={(_C, "SELL"): 0.10},
        ),
    )
    assert imp_l.ok, imp_l.error
    # Forging stress slippage onto liq-close-* MUST be rejected by importer.py!
    fl_bad = rec_l.fills.to_pandas()
    fl_bad.loc[1, "price"] = 90.0 * (1.0 - 0.10)
    bad_liq_dir = write_execution_record(
        tmp_path / "forged_liq_slip", fills=fl_bad, daily_positions=rec_l.daily_positions,
        equity=rec_l.equity, costs=rec_l.costs, cashflows=rec_l.cashflows,
        bundle_hash=env_l["bundle"].bundle_hash, signal_file_sha256=env_l["signal_sha"],
        snapshot_manifest_sha256=env_l["snap"].manifest_sha256, backend_id=BackendId.CRYPTO_PERP_NATIVE,
        backend_version="0.1.0", backend_config_sha256=_CFG_SHA,
    )
    imp_l_bad = import_execution_record(
        bad_liq_dir, signal_pack=env_l["signal_dir"], snapshot_manifest=env_l["snap"],
        market_db=env_l["db_path"], data_bindings=env_l["bindings"], slot=env_l["slot"],
        options=ImportVerificationOptions(
            initial_capital=1_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
            allow_close_liquidation=True, margin_mode="isolated", margin_rates={_C: 0.1},
            maintenance_margin_rates={_C: 0.05}, liquidation_fee_rate=0.005, slippage_rate=0.05,
            slippage_overrides={(_C, "SELL"): 0.10},
        ),
    )
    assert not imp_l_bad.ok and imp_l_bad.failed_check_id == ImportCheckId.FILL_OUTSIDE_BAR_RANGE.value


def test_nere3237_cli_run_key_and_i5_l2_reference_coverage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """NERE-3237 (I5): CLI passes l2_reference_price & slippage_overrides into run_key/importer; missing L2 reference marks 0 coverage and fails gate."""
    import contextlib, io

    t0 = _ts(f"{_S0}T00:00:00Z")
    l2 = pd.DataFrame([dict(
        instrument_id=_C, timestamp_utc=t0, sequence=1,
        bid_prices=[98.0], bid_sizes=[100.0], ask_prices=[100.0, 102.0], ask_sizes=[5.0, 100.0],
    )])
    marks = pd.DataFrame(_mark_4h(_C, [_S0], lambda s, h: (100.0,) * 3))
    env = _build_crypto_env(
        tmp_path / "db", bars_rows=_bars_4h(_C, [_S0], 100.0), signal_rows=[_signal(_S0, 0, 0.1)],
        specs={_C: {"qty_step": 1.0}}, mark_df=marks, l2_df=l2, start=_S0, end=_S0, write_aux_to_db=True,
    )
    rules_path = tmp_path / "l2_rules.json"
    rules_path.write_text(json.dumps({
        "schema_version": "execution_rules.v1",
        "fee_model": {"kind": "maker_taker", "supports_close_today": False, "stamp_duty_sell_rate": 0.0},
        "margin_model": {"kind": "isolated_cross_mmr", "liquidation_price_source": "mark_price"},
        "carry_model": {"kind": "none"}, "price_limit_model": {"enabled": False},
        "fill_model": {"kind": "l2_orderbook", "t_plus": 0},
        "defaults": {"linear_perp": {"fee_mode": "notional_rate", "fee_open": 0.0, "fee_close": 0.0, "fee_close_today": 0.0, "margin_rate": 0.1, "maintenance_margin_rate": 0.05, "tick_size": 0.01, "point_value": 1.0}},
    }), encoding="utf-8")
    monkeypatch.setattr(bt_handler, "binding_contract", lambda **kw: env["bindings"])
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *a, **kw: env["slot"])

    variants = [
        {"rules_path": str(rules_path), "initial_capital": 10_000.0, "slippage_rate": 0.001, "l2_reference_price": "bbo_directional"},
        {"rules_path": str(rules_path), "initial_capital": 10_000.0, "slippage_rate": 0.001, "l2_reference_price": "mid"},
        {"rules_path": str(rules_path), "initial_capital": 10_000.0, "slippage_rate": 0.001, "l2_reference_price": "bbo_directional", "slippage_overrides": {_C: {"BUY": 0.005}}},
    ]
    run_keys = []
    for i, bt in enumerate(variants):
        cfg = tmp_path / f"cfg_{i}.json"
        cfg.write_text(json.dumps({"backtest": bt}), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            rc = harness_cli.main([
                "backtest", "--bundle", str(env["signal_dir"]), "--backend", "crypto_perp_native",
                "--config", str(cfg), "--output-root", str(tmp_path / "out"), "--run-id", f"v{i}",
            ])
        data = json.loads(out.getvalue())
        assert rc == 0 and data["ok"] is True, data.get("error")
        assert data["metrics"]["reconciliation"]["coverage"] == pytest.approx(1.0)
        assert data["metrics"]["reconciliation"]["status"] == "ok"
        run_keys.append(data["metrics"]["run_key"])
    assert len(set(run_keys)) == 3

    # Missing L2 reference price on a 0-fill record marks 0 compared samples (no false green from bars.open) and fails max_abs_weight_deviation gate!
    late_l2 = pd.DataFrame([dict(
        instrument_id=_C, timestamp_utc=t0, available_at_utc=t0 + pd.Timedelta(hours=1),
        sequence=1, bid_prices=[99.0], bid_sizes=[10.0], ask_prices=[100.0], ask_sizes=[10.0],
    )])
    env_miss = _build_crypto_env(
        tmp_path / "miss_ref", bars_rows=_bars_4h(_C, [_S0], 100.0), signal_rows=[_signal(_S0, 0, 0.1)],
        specs={_C: {"qty_step": 1.0}}, mark_df=marks, l2_df=late_l2, start=_S0, end=_S0,
    )
    empty_rec = write_execution_record(
        tmp_path / "empty_rec",
        fills=pa.table({f.name: pa.array([], type=f.type) for f in TABLE_SCHEMAS["fills"]}, schema=TABLE_SCHEMAS["fills"]),
        daily_positions=pa.table({f.name: pa.array([], type=f.type) for f in TABLE_SCHEMAS["daily_positions"]}, schema=TABLE_SCHEMAS["daily_positions"]),
        equity=pa.Table.from_pylist([{"timestamp_utc": _ts(f"{_S1}T00:00:00Z"), "session_date": _S0, "equity": 10_000.0, "pnl": 0.0}], schema=TABLE_SCHEMAS["equity"]),
        costs=pa.Table.from_pylist([{"session_date": _S0, "commission": 0.0, "slippage": 0.0, "other": 0.0}], schema=TABLE_SCHEMAS["costs"]),
        cashflows=pa.table({f.name: pa.array([], type=f.type) for f in TABLE_SCHEMAS["cashflows"]}, schema=TABLE_SCHEMAS["cashflows"]),
        bundle_hash=env_miss["bundle"].bundle_hash, signal_file_sha256=env_miss["signal_sha"],
        snapshot_manifest_sha256=env_miss["snap"].manifest_sha256, backend_id=BackendId.CRYPTO_PERP_NATIVE,
        backend_version="0.1.0", backend_config_sha256=_CFG_SHA,
    )
    imp_miss = import_execution_record(
        empty_rec, signal_pack=env_miss["signal_dir"], snapshot_manifest=env_miss["snap"],
        market_db=env_miss["db_path"], data_bindings=env_miss["bindings"], slot=env_miss["slot"],
        options=ImportVerificationOptions(
            initial_capital=10_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
        ),
    )
    assert imp_miss.ok and imp_miss.reconciliation_summary is not None
    assert (imp_miss.reconciliation_summary.bar_count, imp_miss.reconciliation_summary.compared_count) == (1, 0)
    assert imp_miss.reconciliation_summary.coverage == pytest.approx(0.0)
    assert imp_miss.reconciliation_summary.max_abs_deviation is None
    gate_ok, gate_checks = bt_diag._evaluate_backtest_gate(
        SimpleNamespace(sharpe=0.0, drawdown=0.0), imp_miss.reconciliation_summary, {"max_abs_weight_deviation": 0.01},
    )
    assert not gate_ok and gate_checks[0]["reason"] == "no valid reconciliation samples"

    # CLI rejects invalid l2_reference_price and slippage_rate >= 1.0 fail-closed.
    for idx, bad_bt in enumerate(({"l2_reference_price": "open"}, {"slippage_rate": 1.0})):
        bad_cfg = tmp_path / f"bad_cli_{idx}.json"
        bad_cfg.write_text(json.dumps({"backtest": bad_bt}), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            rc = harness_cli.main([
                "backtest", "--bundle", str(env["signal_dir"]), "--backend", "crypto_perp_native",
                "--config", str(bad_cfg), "--output-root", str(tmp_path / "out_bad"), "--run-id", f"bad{idx}",
            ])
        assert rc == harness_runner.EXIT_PRECONDITION and json.loads(out.getvalue())["ok"] is False


@pytest.mark.parametrize("case", [
    "single_bar_partial_batch",
    "multi_bar_partial_batch",
    "suppressed_buy_flip_keeps_ask",
    "suppressed_sell_flip_keeps_bid",
])
def test_nere3237_r1_i5_partial_batch_evidence_and_suppressed_flip_direction(tmp_path: Path, case: str) -> None:
    """NERE-3237 Gate1-R1 P1-1 & P1-2: partial-batch missing L2 reference reduces coverage and fails gate; suppressed flips keep causal directional BBO."""
    t0, t1 = _ts(f"{_S0}T00:00:00Z"), _ts(f"{_S0}T04:00:00Z")
    rules = _perp_rules(fill_kind="l2_orderbook", fee_rate=0.0)
    if case in ("single_bar_partial_batch", "multi_bar_partial_batch"):
        alt = "ETHUSDT.BINANCE"
        l2_rows = [
            dict(instrument_id=_C, timestamp_utc=t0, sequence=1, bid_prices=[99.0], bid_sizes=[100.0], ask_prices=[100.0], ask_sizes=[100.0]),
            dict(instrument_id=alt, timestamp_utc=t0, sequence=1, bid_prices=[50.0], bid_sizes=[100.0], ask_prices=[51.0], ask_sizes=[100.0 if case == "multi_bar_partial_batch" else 0.0]),
        ]
        sigs = [_signal(_S0, 0, 0.1), _signal(_S0, 0, 0.8 if case == "single_bar_partial_batch" else 0.1, alt)]
        if case == "multi_bar_partial_batch":
            l2_rows.extend([
                dict(instrument_id=_C, timestamp_utc=t1, sequence=2, bid_prices=[99.0], bid_sizes=[100.0], ask_prices=[100.0], ask_sizes=[100.0]),
                dict(instrument_id=alt, timestamp_utc=t1, sequence=2, bid_prices=[50.0], bid_sizes=[100.0], ask_prices=[51.0], ask_sizes=[0.0]),
            ])
            sigs.extend([_signal(_S0, 4, 0.1), _signal(_S0, 4, 0.8, alt)])
        env, res, _ = _replay(
            tmp_path, sigs, l2=pd.DataFrame(l2_rows),
            bars=_bars_4h(_C, [_S0], 100.0) + _bars_4h(alt, [_S0], 50.0),
            marks=pd.DataFrame(_mark_4h(_C, [_S0], lambda s, h: (100.0,) * 3) + _mark_4h(alt, [_S0], lambda s, h: (50.0,) * 3)),
            specs={_C: {"qty_step": 1.0}, alt: {"qty_step": 1.0}}, days=(_S0,), rules=rules,
            cfg=CryptoPerpConfig(initial_capital=1_000.0),
        )
        imp = import_execution_record(
            res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
            market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
            options=ImportVerificationOptions(
                initial_capital=1_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
            ),
        )
        assert imp.ok and imp.reconciliation_summary is not None
        exp_cov = 0.0 if case == "single_bar_partial_batch" else 0.5
        assert imp.reconciliation_summary.coverage == pytest.approx(exp_cov)
        assert imp.reconciliation_summary.missing_reference_rows == 1
        assert imp.reconciliation_summary.status == "incomplete"
        gate_ok, gate_checks = bt_diag._evaluate_backtest_gate(
            SimpleNamespace(sharpe=0.0, drawdown=0.0), imp.reconciliation_summary, {"max_abs_weight_deviation": 0.01},
        )
        assert not gate_ok and not gate_checks[0]["passed"]
        assert gate_checks[0]["reason"] == (
            "no valid reconciliation samples" if exp_cov == 0.0
            else "incomplete reconciliation evidence (1 row(s) missing reference price)"
        )
        return

    is_buy_flip = case == "suppressed_buy_flip_keeps_ask"
    l2 = pd.DataFrame([
        dict(instrument_id=_C, timestamp_utc=t0, sequence=1, bid_prices=[99.0], bid_sizes=[100.0], ask_prices=[100.0], ask_sizes=[100.0]),
        dict(instrument_id=_C, timestamp_utc=t1, sequence=2, bid_prices=[90.0], bid_sizes=[100.0], ask_prices=[110.0], ask_sizes=[100.0]),
    ])
    tw1 = 1.01 if is_buy_flip else 0.99
    env, res, rec = _replay(
        tmp_path, [_signal(_S0, 0, 1.0), _signal(_S0, 4, tw1)], l2=l2,
        marks=pd.DataFrame(_mark_4h(_C, [_S0], lambda s, h: (100.0,) * 3)),
        specs={_C: {"qty_step": 1.0}}, days=(_S0,), rules=rules,
        cfg=CryptoPerpConfig(initial_capital=1_000.0),
    )
    assert rec.fills.num_rows == 1
    imp = import_execution_record(
        res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=1_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
        ),
    )
    assert imp.ok, imp.error
    row = imp.reconciliation_table.iloc[-1]
    assert row["price"] == pytest.approx(110.0 if is_buy_flip else 90.0)
    assert row["abs_deviation"] == pytest.approx(0.09)


@pytest.mark.parametrize("model", ["bar_open", "bar_close"])
def test_nere3237_r2_l2_margin_fix_preserves_bar_cross_sizing(tmp_path: Path, model: str) -> None:
    """NERE-3237 Gate1-R2 P1-3: L2 cross-margin post-trade check does not alter bar_open/bar_close cross sizing."""
    _, _, rec = _replay(
        tmp_path, [_signal(_S0, 4, 10.0)], days=(_S0,),
        bars=_bars_4h(_C, [_S0], 100.0),
        marks=pd.DataFrame(_mark_4h(_C, [_S0], lambda s, h: (100.0,) * 3)),
        specs={_C: {"qty_step": 1.0}},
        rules=_perp_rules(fill_kind=model, fee_rate=0, imr=0.1, mmr=0.01),
        cfg=CryptoPerpConfig(initial_capital=1_000, margin_mode="cross", slippage_rate=0.1),
    )
    fill, = rec.fills.to_pylist()
    assert fill["price"] == pytest.approx(110.0)
    assert fill["qty"] == pytest.approx(90.0)


# ---------------------------------------------------------------------------
# NERE-3239 (S3b): crypto_perp_native --strategy-ref event-driven kernel
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("eps", "take"), [(1e-12, 1.0), (0.25, 0.75)])
def test_quote_timestamp_survives_depth_consumption(eps: float, take: float) -> None:
    t0 = _ts(f"{_S0}T00:00:00Z").value
    arrival = t0 + 5_000_000_000
    snapshot = _L2BookSnapshot(t0, 1, ((99.0, 2.0),), ((100.0, 1.0), (101.0, 2.0)), arrival)
    mirror = L2BookMirror()
    stream = L2OrderbookStream({_C: [snapshot]}, mirror=mirror)
    stream.advance_to(arrival - 1)
    for book in (stream, mirror):
        assert book.top_of_book_with_ts(_C) == (None, None, None)
    stream.advance_to(arrival)
    for book in (stream, mirror):
        assert book.top_of_book_with_ts(_C) == (99.0, 100.0, t0)
        assert book.top_of_book(_C) == (99.0, 100.0)
        book.sweep(_C, "BUY", take)
        assert book.top_of_book_with_ts(_C, qty_eps=eps) == (99.0, 101.0, t0)
        assert book.top_of_book(_C, qty_eps=eps) == (99.0, 101.0)
        book.sweep(_C, "BUY", 2.0, qty_eps=eps)
        book.sweep(_C, "SELL", 2.0)
        assert book.top_of_book_with_ts(_C, qty_eps=eps) == (None, None, t0)
        assert book.top_of_book(_C, qty_eps=eps) == (None, None)


def test_same_ns_gross_depth_is_consumed_in_order() -> None:
    """NERE-3239 I5 (Reviewer P1-2 golden): same-ns gross SELL/BUY/BUY consumes L2 levels strictly in order."""
    book = _L2BookSnapshot(
        ts_ns=0, seq=None, bids=((99.0, 1.0),),
        asks=((101.0, 1.0), (103.0, 1.0)), avail_ns=5,
    )
    stream = L2OrderbookStream({"SYN": [book]})
    stream.advance_to(5)
    prices = [stream.sweep("SYN", side, 1.0)[1] for side in ("SELL", "BUY", "BUY")]
    assert prices == [99.0, 101.0, 103.0]


def test_nere3239_i1_prefix_invariance_late_data_permutation_and_immutable_ctx(tmp_path: Path) -> None:
    """NERE-3239 I1: prefix invariance under future pit_events/L2/mark/funding perturbation, late avail=+1ns, row shuffle, and immutable PerpContext."""
    t0 = _ts(f"{_S0}T00:00:00Z")
    t1 = _ts(f"{_S0}T04:00:00Z")
    t1_late = t1 + pd.Timedelta(nanoseconds=1)
    t2 = _ts(f"{_S1}T04:00:00Z")

    class _ProbeStrat(CryptoPerpStrategy):
        def __init__(self) -> None:
            super().__init__()
            self.seen: list[tuple[int, tuple[str | None, ...]]] = []
            self.immut_checks = 0

        def on_step(self, ctx: PerpContext) -> None:
            if ctx.ts_ns == int(t0.value):
                # Verify PerpContext, views, and timer causality are strictly read-only / fail-closed.
                with pytest.raises(AttributeError):
                    ctx.ts_ns = 0  # type: ignore[misc]
                with pytest.raises(TypeError):
                    ctx.venue_capitals["BINANCE"] = 0.0  # type: ignore[index]
                with pytest.raises(AttributeError):
                    ctx.position(_C).qty = 999.0  # type: ignore[misc]
                with pytest.raises(TypeError):
                    ctx.position(_C).group_qtys["hack"] = 1.0  # type: ignore[index]
                with pytest.raises(AttributeError):
                    ctx.instrument_spec(_C).imr = 0.0  # type: ignore[misc]
                with pytest.raises(BacktestBackendError, match="schedule_timer"):
                    ctx.schedule_timer(ctx.ts_ns)
                ctx.schedule_timer(int(_ts(f"{_S0}T08:00:00Z").value))
                self.immut_checks += 1
            if ctx.events:
                with pytest.raises(TypeError):
                    ctx.events[0].payload["action"] = "TAMPER"  # type: ignore[index]
                self.seen.append((ctx.ts_ns, tuple(ev.event_id for ev in ctx.events)))
                for ev in ctx.events:
                    act = ev.payload.get("action")
                    if act == "OPEN":
                        ctx.submit_order(_C, "BUY", 1.0, spread_group_id=str(ev.event_id))
                    elif act == "ADD":
                        ctx.submit_order(_C, "BUY", 1.0, spread_group_id=str(ev.event_id))

    base_l2 = [
        dict(instrument_id=_C, timestamp_utc=t0, available_at_utc=t0, sequence=1, bid_prices=[99.0], bid_sizes=[10.0], ask_prices=[100.0], ask_sizes=[10.0]),
        dict(instrument_id=_C, timestamp_utc=t1, available_at_utc=t1_late, sequence=2, bid_prices=[101.0], bid_sizes=[10.0], ask_prices=[102.0], ask_sizes=[10.0]),
    ]
    base_events = [
        {"event_ts_utc": t0, "available_at_utc": t0, "instrument_id": _C, "event_id": "e1", "action": "OPEN"},
        {"event_ts_utc": t0, "available_at_utc": t0, "instrument_id": _C, "event_id": "e1", "action": "OPEN"},  # exact dup deduped
        {"event_ts_utc": t1, "available_at_utc": t1_late, "instrument_id": _C, "event_id": "e_late", "action": "ADD"},
    ]
    rules = _perp_rules(fill_kind="l2_orderbook", fee_rate=0.0, imr=0.1, mmr=0.05)
    cfg = CryptoPerpConfig(initial_capital=10_000.0, margin_mode="isolated")

    def _run_case(label: str, *, days: list[str], extra_ev: list[dict[str, Any]], extra_l2: list[dict[str, Any]], reverse_ev: bool = False, mark_s1: float = 100.0, fund_s1: float = 0.0) -> tuple[Any, _ProbeStrat, dict[str, Any]]:
        ev_rows = list(reversed(base_events + extra_ev)) if reverse_ev else (base_events + extra_ev)
        marks = pd.DataFrame(_mark_4h(_C, days, lambda s, _h: (mark_s1,) * 3 if s == _S1 else (100.0,) * 3))
        fund = pd.DataFrame([{"instrument_id": _C, "timestamp_utc": _ts(f"{_S1}T08:00:00Z"), "funding_rate": fund_s1}]) if len(days) > 1 else None
        env = _build_crypto_env(
            tmp_path / label, bars_rows=_bars_4h(_C, days, 100.0), signal_rows=[_signal(_S0, 0, 0.0)],
            specs={_C: {"qty_step": 1.0}}, mark_df=marks, funding_df=fund,
            l2_df=pd.DataFrame(base_l2 + extra_l2), pit_events_df=pd.DataFrame(ev_rows), start=days[0], end=days[-1],
        )
        strat = _ProbeStrat()
        res = run_crypto_perp_backtest(
            record_dir=tmp_path / f"rec_{label}", snapshot_dir=env["snap"], signal_pack=env["signal_dir"], slot=env["slot"],
            contract_specs=env["specs"], rules=rules, config=cfg, bundle_hash=env["bundle"].bundle_hash,
            signal_file_sha256=env["signal_sha"], snapshot_manifest_sha256=env["snap"].manifest_sha256,
            backend_config_sha256=_CFG_SHA, strategy=strat,
        )
        assert res.diagnostics["duplicate_pit_events_skipped"] == 1
        return read_execution_record(res.record_dir), strat, env

    rec_trunc, st_trunc, _ = _run_case("trunc", days=[_S0], extra_ev=[], extra_l2=[])
    rec_full, st_full, _ = _run_case(
        "full_perturbed", days=[_S0, _S1],
        extra_ev=[{"event_ts_utc": t2, "available_at_utc": t2, "instrument_id": _C, "event_id": "e_future", "action": "ADD"}],
        extra_l2=[dict(instrument_id=_C, timestamp_utc=t2, available_at_utc=t2, sequence=3, bid_prices=[500.0], bid_sizes=[10.0], ask_prices=[505.0], ask_sizes=[10.0])],
        reverse_ev=True, mark_s1=500.0, fund_s1=0.05,
    )
    assert st_trunc.immut_checks == 1 and st_full.immut_checks == 1
    # Late event delivered strictly at t1 + 1ns (not t1) and gets late L2 ask=102.0.
    assert st_trunc.seen == [(int(t0.value), ("e1",)), (int(t1_late.value), ("e_late",))]
    assert rec_trunc.fills.to_pandas()["price"].tolist() == [100.0, 102.0]
    # Prefix fills (t <= S0 end) and settled session S0 daily tables match identically.
    s0_end = _ts(f"{_S1}T00:00:00Z")
    f_full_prefix = rec_full.fills.to_pandas()
    f_full_prefix = f_full_prefix.loc[f_full_prefix["timestamp_utc"] < s0_end].reset_index(drop=True)
    pd.testing.assert_frame_equal(rec_trunc.fills.to_pandas(), f_full_prefix, rtol=0.0, atol=1e-12)
    for tbl in ("daily_positions", "equity", "costs", "cashflows"):
        df_f = getattr(rec_full, tbl).to_pandas()
        df_f_s0 = df_f.loc[df_f["session_date"] == _S0].reset_index(drop=True)
        pd.testing.assert_frame_equal(getattr(rec_trunc, tbl).to_pandas(), df_f_s0, rtol=0.0, atol=1e-12)

    # Anti-lookahead: available_at_utc < event_ts_utc and conflicting duplicate event_id fail closed.
    for bad_label, bad_rows, err_pat in (
        ("lookahead", [{"event_ts_utc": t1, "available_at_utc": t0, "instrument_id": _C, "event_id": "bad", "action": "OPEN"}], "available_at_utc"),
        ("conflict_dup", [
            {"event_ts_utc": t0, "available_at_utc": t0, "instrument_id": _C, "event_id": "dup", "action": "OPEN"},
            {"event_ts_utc": t0, "available_at_utc": t0, "instrument_id": _C, "event_id": "dup", "action": "ADD"},
        ], "Conflicting duplicate pit_events"),
    ):
        env_bad = _build_crypto_env(
            tmp_path / bad_label, bars_rows=_bars_4h(_C, [_S0], 100.0), signal_rows=[_signal(_S0, 0, 0.0)],
            specs={_C: {"qty_step": 1.0}}, mark_df=pd.DataFrame(_mark_4h(_C, [_S0], lambda _s, _h: (100.0,) * 3)),
            l2_df=pd.DataFrame(base_l2[:1]), pit_events_df=pd.DataFrame(bad_rows), start=_S0, end=_S0,
        )
        with pytest.raises(BacktestBackendError, match=err_pat):
            run_crypto_perp_backtest(
                record_dir=tmp_path / f"rec_{bad_label}", snapshot_dir=env_bad["snap"], signal_pack=env_bad["signal_dir"],
                slot=env_bad["slot"], contract_specs=env_bad["specs"], rules=rules, config=cfg,
                bundle_hash=env_bad["bundle"].bundle_hash, signal_file_sha256=env_bad["signal_sha"],
                snapshot_manifest_sha256=env_bad["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA, strategy=_ProbeStrat(),
            )


@pytest.mark.parametrize("case", ["ce_a_d_close_liq_zero_next_funding", "ce_b_d1_funding_then_liq_and_stoploss"])
def test_nere3239_i2_midnight_dual_counterexamples_and_cb5_bidirectional(tmp_path: Path, case: str) -> None:
    """NERE-3239 I2 (Reviewer P1-2): dual UTC midnight counterexamples + CB-5 bidirectional rejection on tampered digests."""
    is_a = case == "ce_a_d_close_liq_zero_next_funding"
    t0, t_mid = _ts(f"{_S0}T00:00:00Z"), _ts(f"{_S1}T00:00:00Z")
    rules = _perp_rules(fill_kind="l2_orderbook", fee_rate=0.0, imr=0.1, mmr=0.05, settlement_hours=[8])
    cfg = CryptoPerpConfig(initial_capital=1_000.0, margin_mode="isolated", liquidation_fee_rate=0.005)
    # CE-A: D 20:00-24:00 mark low drops to 80 -> D close liquidates -> D+1 00:00Z funding=0.
    # CE-B: D 20:00-24:00 mark stays safe at 96 (iso_eq=60 >= mmr 48); D+1 00:00Z funding rate=0.02 (-19.2) pushes iso_eq=40.8 < 48 -> D+1 liquidates;
    #       simultaneous 00:00Z stop-loss pit_event runs AFTER on_liquidation and reduce_only=True rejects reverse open.
    def _mfn(s: str, h: int) -> tuple[float, float, float]:
        if is_a and s == _S0 and h == 20:
            return (80.0, 100.0, 92.0)
        if not is_a and s == _S0 and h == 20:
            return (96.0, 100.0, 96.0)
        return (100.0, 100.0, 100.0) if is_a else (96.0, 96.0, 96.0)

    marks = pd.DataFrame(_mark_4h(_C, [_S0, _S1], _mfn))
    fund = pd.DataFrame([{"instrument_id": _C, "timestamp_utc": t_mid, "funding_rate": 0.02}])
    l2 = pd.DataFrame([
        dict(instrument_id=_C, timestamp_utc=t0, sequence=1, bid_prices=[99.0], bid_sizes=[100.0], ask_prices=[100.0], ask_sizes=[100.0]),
        dict(instrument_id=_C, timestamp_utc=t_mid, sequence=2, bid_prices=[92.0 if is_a else 96.0], bid_sizes=[100.0], ask_prices=[100.0], ask_sizes=[100.0]),
    ])
    pit = pd.DataFrame([
        {"event_ts_utc": t0, "available_at_utc": t0, "instrument_id": _C, "event_id": "open_g", "action": "OPEN"},
        {"event_ts_utc": t_mid, "available_at_utc": t_mid, "instrument_id": _C, "event_id": "sl_mid", "action": "STOPLOSS"},
    ])
    env = _build_crypto_env(
        tmp_path / "env", bars_rows=_bars_4h(_C, [_S0, _S1], 100.0), signal_rows=[_signal(_S0, 0, 0.0)],
        specs={_C: {"qty_step": 1.0}}, mark_df=marks, funding_df=fund, l2_df=l2, pit_events_df=pit, start=_S0, end=_S1,
    )

    class _MidStrat(CryptoPerpStrategy):
        def __init__(self) -> None:
            super().__init__()
            self.order: list[str] = []
            self.sl_res: Any = None
            self.liqs: list[LiquidationEvent] = []
            self.old_liq_ctx: PerpContext | None = None

        def on_liquidation(self, ctx: PerpContext, event: LiquidationEvent) -> None:
            self.old_liq_ctx = ctx
            self.order.append(f"liq:{event.session_date}:{event.fill_id}")
            self.liqs.append(event)

        def on_step(self, ctx: PerpContext) -> None:
            if self.old_liq_ctx is not None:
                with pytest.raises(BacktestBackendError, match="context"):
                    self.old_liq_ctx.submit_order(_C, "BUY", 1.0)
                self.old_liq_ctx = None
            for ev in ctx.events:
                if ev.payload.get("action") == "OPEN":
                    r = ctx.submit_order(_C, "BUY", 10.0, spread_group_id="gA")
                    assert r.reject_reason is None and r.filled_qty == pytest.approx(10.0)
                elif ev.payload.get("action") == "STOPLOSS":
                    self.order.append(f"stoploss:{ctx.session_date}")
                    self.sl_res = ctx.submit_order(_C, "SELL", 10.0, spread_group_id="gA", reduce_only=True)

    strat = _MidStrat()
    res = run_crypto_perp_backtest(
        record_dir=tmp_path / "rec", snapshot_dir=env["snap"], signal_pack=env["signal_dir"], slot=env["slot"],
        contract_specs=env["specs"], rules=rules, config=cfg, bundle_hash=env["bundle"].bundle_hash,
        signal_file_sha256=env["signal_sha"], snapshot_manifest_sha256=env["snap"].manifest_sha256,
        backend_config_sha256=_CFG_SHA, strategy=strat,
    )
    imp_kw = dict(
        signal_pack=env["signal_dir"], snapshot_manifest=env["snap"], market_db=env["db_path"],
        data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=1_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
            allow_close_liquidation=True, require_exact_open=False, margin_mode="isolated",
            margin_rates={_C: 0.1}, maintenance_margin_rates={_C: 0.05}, liquidation_fee_rate=0.005,
            carry_model_kind="funding_rate", funding_settlement_hours=[8], reconcile_target_weights=False,
        ),
    )
    imp = import_execution_record(res.record_dir, **imp_kw)
    assert imp.ok, f"{case}: {imp.failed_check_id}: {imp.error}"
    assert imp.reconciliation_summary is not None and imp.reconciliation_summary.status == "not_applicable"
    assert imp.reconciliation_summary.max_abs_deviation is None
    rec = read_execution_record(res.record_dir)
    cfs = rec.cashflows.to_pandas()
    dp = rec.daily_positions.to_pandas()
    assert strat.sl_res is not None and strat.sl_res.reject_reason == "reduce_only_rejected" and strat.sl_res.filled_qty == 0.0
    assert len(strat.liqs) == 1 and strat.order[0].startswith("liq:") and strat.order[1] == f"stoploss:{_S1}"
    if is_a:
        assert cfs[["session_date", "kind"]].to_dict("records") == [{"session_date": _S0, "kind": "liquidation"}]
        assert dp.loc[dp["session_date"] == _S0, "qty"].tolist() == [0.0]
        assert dp.loc[dp["session_date"] == _S1, "qty"].tolist() == []
    else:
        assert cfs[["session_date", "kind"]].to_dict("records") == [
            {"session_date": _S1, "kind": "funding"},
            {"session_date": _S1, "kind": "liquidation"},
        ]
        assert dp.loc[dp["session_date"] == _S0, "qty"].tolist() == [10.0]
        assert dp.loc[dp["session_date"] == _S1, "qty"].tolist() == [0.0]

    # CB-5 omission check: delete the required liquidation fill & cashflow, rebuild valid digests -> importer MUST reject!
    f_no_liq = rec.fills.to_pandas()
    f_no_liq = f_no_liq.loc[~f_no_liq["fill_id"].str.startswith("liq-")].reset_index(drop=True)
    cf_no_liq = cfs.loc[cfs["kind"] != "liquidation"].reset_index(drop=True)
    f_amt = 0.0 if is_a else -10.0 * 96.0 * 0.02
    s0_eod = 1_000.0 + 10.0 * ((92.0 if is_a else 96.0) - 100.0)
    s1_eod = 1_000.0 + 10.0 * ((100.0 if is_a else 96.0) - 100.0) + f_amt
    if is_a:
        # In CE-A, if not liquidated on S0, S1 00:00Z funding would also apply (-10*92*0.02); omit liq keeping valid MTM.
        f_amt_a = -10.0 * 92.0 * 0.02
        s1_eod = 1_000.0 + f_amt_a
        cf_no_liq = pd.DataFrame([{"cashflow_id": "cf-fund-000001", "timestamp_utc": t_mid, "session_date": _S1, "instrument_id": _C, "venue": "BINANCE", "kind": "funding", "amount": f_amt_a, "currency": "USDT", "fx_rate_to_base": 1.0}])
    tampered_omit = write_execution_record(
        tmp_path / "rec_omit_liq",
        fills=pa.Table.from_pandas(f_no_liq, schema=TABLE_SCHEMAS["fills"], preserve_index=False),
        daily_positions=pa.Table.from_pylist([{"session_date": _S0, "instrument_id": _C, "qty": 10.0}, {"session_date": _S1, "instrument_id": _C, "qty": 10.0}], schema=TABLE_SCHEMAS["daily_positions"]),
        equity=pa.Table.from_pylist([
            {"timestamp_utc": t_mid, "session_date": _S0, "equity": s0_eod, "pnl": s0_eod - 1_000.0},
            {"timestamp_utc": _ts(f"{_S2}T00:00:00Z"), "session_date": _S1, "equity": s1_eod, "pnl": s1_eod - s0_eod},
        ], schema=TABLE_SCHEMAS["equity"]),
        costs=pa.Table.from_pylist([{"session_date": _S0, "commission": 0.0, "slippage": 0.0, "other": 0.0}, {"session_date": _S1, "commission": 0.0, "slippage": 0.0, "other": 0.0}], schema=TABLE_SCHEMAS["costs"]),
        cashflows=pa.Table.from_pandas(cf_no_liq, schema=TABLE_SCHEMAS["cashflows"], preserve_index=False) if not cf_no_liq.empty else None,
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.CRYPTO_PERP_NATIVE,
        backend_version="0.1.0", backend_config_sha256=_CFG_SHA,
    )
    imp_omit = import_execution_record(tampered_omit, **imp_kw)
    assert not imp_omit.ok and imp_omit.failed_check_id == ImportCheckId.EQUITY_MISMATCH.value and "Missing required isolated liquidation" in (imp_omit.error or "")

    # CB-5 spurious liquidation check: inject unwarranted liquidation at safe S0 04:00Z with valid digests -> importer MUST reject!
    t_safe = _ts(f"{_S0}T04:00:00Z")
    lf_spurious = 10.0 * 99.0 * 0.005
    eq_spurious = 1_000.0 + 10.0 * (99.0 - 100.0) - lf_spurious
    tampered_add = write_execution_record(
        tmp_path / "rec_add_liq",
        fills=pa.Table.from_pylist([
            {"fill_id": "f-000001", "timestamp_utc": t0, "instrument_id": _C, "side": "BUY", "qty": 10.0, "price": 100.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": "gA"},
            {"fill_id": "liq-close-000002", "timestamp_utc": t_safe, "instrument_id": _C, "side": "SELL", "qty": 10.0, "price": 99.0, "multiplier": 1.0, "fee": 0.0, "leg_id": None, "spread_group_id": None, "fill_kind": "liquidation_close"},
        ], schema=TABLE_SCHEMAS["fills"]),
        daily_positions=pa.Table.from_pylist([{"session_date": _S0, "instrument_id": _C, "qty": 0.0}], schema=TABLE_SCHEMAS["daily_positions"]),
        equity=pa.Table.from_pylist([
            {"timestamp_utc": t_mid, "session_date": _S0, "equity": eq_spurious, "pnl": eq_spurious - 1_000.0},
            {"timestamp_utc": _ts(f"{_S2}T00:00:00Z"), "session_date": _S1, "equity": eq_spurious, "pnl": 0.0},
        ], schema=TABLE_SCHEMAS["equity"]),
        costs=pa.Table.from_pylist([{"session_date": _S0, "commission": 0.0, "slippage": 10.0, "other": 0.0}, {"session_date": _S1, "commission": 0.0, "slippage": 0.0, "other": 0.0}], schema=TABLE_SCHEMAS["costs"]),
        cashflows=pa.Table.from_pylist([{"cashflow_id": "cf-liq-000001", "timestamp_utc": t_safe, "session_date": _S0, "instrument_id": _C, "venue": "BINANCE", "kind": "liquidation", "amount": -lf_spurious, "currency": "USDT", "fx_rate_to_base": 1.0}], schema=TABLE_SCHEMAS["cashflows"]),
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.CRYPTO_PERP_NATIVE,
        backend_version="0.1.0", backend_config_sha256=_CFG_SHA,
    )
    imp_add = import_execution_record(tampered_add, **imp_kw)
    assert not imp_add.ok and imp_add.failed_check_id == ImportCheckId.EQUITY_MISMATCH.value and "unsupported" in (imp_add.error or "")


def test_nere3239_i5_same_ns_three_groups_ioc_limit_and_cli_gates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """NERE-3239 I5: 3-group same-ns gross depth order, IOC limit_price level cap, out-of-universe reject, CLI gate/cache/SHA binding."""
    import contextlib, io
    from tools.backtest_backends import crypto_perp_native as cp_mod
    from tools.backtest_backends.importer import _fill_id_sort_key

    # Numeric fill_id sort avoids >1M lexicographical inversion.
    assert _fill_id_sort_key("f-999999") < _fill_id_sort_key("f-1000000")

    t0, t1 = _ts(f"{_S0}T00:00:00Z"), _ts(f"{_S0}T04:00:00Z")
    l2 = pd.DataFrame([
        dict(instrument_id=_C, timestamp_utc=t0, sequence=1, bid_prices=[99.0], bid_sizes=[10.0], ask_prices=[100.0], ask_sizes=[10.0]),
        dict(instrument_id=_C, timestamp_utc=t1, sequence=2, bid_prices=[99.0], bid_sizes=[1.0], ask_prices=[101.0, 103.0, 110.0], ask_sizes=[1.0, 1.0, 5.0]),
    ])
    marks = pd.DataFrame(_mark_4h(_C, [_S0], lambda _s, _h: (100.0, 100.0, 100.0)))
    pit = pd.DataFrame([
        {"event_ts_utc": t0, "available_at_utc": t0, "instrument_id": _C, "event_id": "init", "tag": "INIT"},
        {"event_ts_utc": t1, "available_at_utc": t1, "instrument_id": _C, "event_id": "batch", "tag": "BATCH"},
    ])
    # Deliberately omit t1 bar from bars_perp to also verify allow_missing_bars=True in CLI --strategy-ref mode.
    sparse_bars = [_bars_4h(_C, [_S0], 100.0)[0]]
    env = _build_crypto_env(
        tmp_path / "env", bars_rows=sparse_bars, signal_rows=[_signal(_S0, 0, 0.0)],
        specs={_C: {"qty_step": 1.0}}, mark_df=marks, l2_df=l2, pit_events_df=pit, start=_S0, end=_S0, write_aux_to_db=True,
    )

    # 1) Direct engine + importer verification of 3-group same-ns gross depth + IOC limit_price + out-of-universe reject.
    class _GrossAndIocStrat(CryptoPerpStrategy):
        def __init__(self) -> None:
            super().__init__()
            self.res: dict[str, Any] = {}

        def on_step(self, ctx: PerpContext) -> None:
            for ev in ctx.events:
                if ev.payload.get("tag") == "INIT":
                    self.res["oob"] = ctx.submit_order("UNKNOWN.BINANCE", "BUY", 1.0, spread_group_id="bad")
                    self.res["open1"] = ctx.submit_order(_C, "BUY", 1.0, spread_group_id="g1")
                elif ev.payload.get("tag") == "BATCH":
                    # SELL g1 (bid 99) -> BUY g2 (ask 101) -> BUY g3 with IOC limit_price=104 qty=3 (only ask 103 fills, NOT 110!)
                    self.res["s1"] = ctx.submit_order(_C, "SELL", 1.0, spread_group_id="g1", reduce_only=True)
                    self.res["b2"] = ctx.submit_order(_C, "BUY", 1.0, spread_group_id="g2")
                    self.res["b3_ioc"] = ctx.submit_order(_C, "BUY", 3.0, spread_group_id="g3", limit_price=104.0)
                    self.res["b4_nofill"] = ctx.submit_order(_C, "BUY", 1.0, spread_group_id="g4", limit_price=105.0)

    rules = _perp_rules(fill_kind="l2_orderbook", fee_rate=0.0, imr=0.1, mmr=0.05)
    strat = _GrossAndIocStrat()
    run_res = run_crypto_perp_backtest(
        record_dir=tmp_path / "rec_ioc", snapshot_dir=env["snap"], signal_pack=env["signal_dir"], slot=env["slot"],
        contract_specs=env["specs"], rules=rules, config=CryptoPerpConfig(initial_capital=10_000.0, slippage_rate=0.01),
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA, strategy=strat,
    )
    assert strat.res["oob"].reject_reason == "unknown_instrument" and strat.res["oob"].filled_qty == 0.0
    assert strat.res["s1"].avg_price == pytest.approx(99.0 * 0.99)
    assert strat.res["b2"].avg_price == pytest.approx(101.0 * 1.01)
    assert strat.res["b3_ioc"].filled_qty == pytest.approx(1.0) and strat.res["b3_ioc"].avg_price == pytest.approx(103.0 * 1.01)
    assert strat.res["b4_nofill"].reject_reason == "limit_price_no_fill" and strat.res["b4_nofill"].filled_qty == 0.0
    rec = read_execution_record(run_res.record_dir)
    fpdf = rec.fills.to_pandas()
    assert fpdf["spread_group_id"].tolist() == ["g1", "g1", "g2", "g3"]
    assert fpdf["fill_id"].tolist() == ["f-000001", "f-000002", "f-000003", "f-000004"]
    imp = import_execution_record(
        run_res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=10_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
            allow_close_liquidation=True, require_exact_open=False, margin_mode="isolated",
            margin_rates={_C: 0.1}, maintenance_margin_rates={_C: 0.05}, liquidation_fee_rate=0.005,
            slippage_rate=0.01, reconcile_target_weights=False,
        ),
    )
    assert imp.ok, imp.error
    assert imp.reconciliation_summary is not None and imp.reconciliation_summary.status == "not_applicable"
    assert imp.reconciliation_summary.max_abs_deviation is None

    # 2) CLI end-to-end: auto pit_events discovery, gate.max_abs_weight_deviation fail-closed, cache reuse & 1-byte invalidation.
    sdir = tmp_path / "strats"; sdir.mkdir()
    sfile = sdir / "syn_ev.py"
    sfile.write_text(
        "from tools.backtest_backends.crypto_perp_native import CryptoPerpStrategy\n"
        "class SynEv(CryptoPerpStrategy):\n"
        "    def on_step(self, ctx):\n"
        "        for ev in ctx.events:\n"
        "            if ev.payload.get('tag') == 'INIT':\n"
        "                ctx.submit_order(ev.instrument_id, 'BUY', float(self.params.get('qty', 1.0)), spread_group_id='cli_g1')\n",
        encoding="utf-8",
    )
    pfile = tmp_path / "params.json"
    pfile.write_text(json.dumps({"qty": 1.0}), encoding="utf-8")
    monkeypatch.setattr(cp_mod, "STRATEGIES_DIR", sdir)
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps(env["bindings"]))
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *_a, **_kw: env["slot"])

    # Preflight rejects gate.max_abs_weight_deviation in --strategy-ref mode.
    bad_cfg = tmp_path / "bad_gate.json"
    bad_cfg.write_text(json.dumps({"backtest": {"initial_capital": 10_000.0, "gate": {"max_abs_weight_deviation": 0.01}}}), encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()) as out_bad:
        rc_bad = harness_cli.main([
            "backtest", "--bundle", str(env["signal_dir"]), "--backend", "crypto_perp_native",
            "--strategy-ref", "syn_ev:SynEv", "--strategy-params", str(pfile),
            "--config", str(bad_cfg), "--output-root", str(tmp_path / "cli_out"), "--run-id", "bad_gate",
        ])
    p_bad = json.loads(out_bad.getvalue())
    assert rc_bad == harness_runner.EXIT_PRECONDITION and not p_bad["ok"] and "max_abs_weight_deviation" in p_bad["error"]["message"]

    good_cfg = tmp_path / "good.json"
    good_cfg.write_text(json.dumps({"backtest": {"initial_capital": 10_000.0}}), encoding="utf-8")

    def _run_cli_ev(run_id: str) -> dict[str, Any]:
        with contextlib.redirect_stdout(io.StringIO()) as out:
            rc = harness_cli.main([
                "backtest", "--bundle", str(env["signal_dir"]), "--backend", "crypto_perp_native",
                "--strategy-ref", "syn_ev:SynEv", "--strategy-params", str(pfile),
                "--config", str(good_cfg), "--output-root", str(tmp_path / "cli_out"), "--run-id", run_id,
            ])
        payload = json.loads(out.getvalue())
        assert rc == 0 and payload["ok"] is True, payload.get("error")
        return payload

    r1 = _run_cli_ev("ev1")
    r2 = _run_cli_ev("ev2")
    assert r1["metrics"]["reused"] is False and r2["metrics"]["reused"] is True
    assert r1["metrics"]["run_key"] == r2["metrics"]["run_key"]
    assert r1["metrics"]["reconciliation"]["status"] == "not_applicable"
    assert r1["metrics"]["reconciliation"]["max_abs_deviation"] is None
    assert r1["metrics"]["strategy_source_sha256"] == sha256_file(sfile)
    assert r1["metrics"]["strategy_params_sha256"] == sha256_file(pfile)

    # 1-byte change in strategy source invalidates run_key.
    sfile.write_text(sfile.read_text(encoding="utf-8") + "#1\n", encoding="utf-8")
    r3 = _run_cli_ev("ev3")
    assert r3["metrics"]["reused"] is False and r3["metrics"]["run_key"] != r1["metrics"]["run_key"]

    # 1-byte change in strategy params invalidates run_key.
    pfile.write_text(json.dumps({"qty": 2.0}), encoding="utf-8")
    r4 = _run_cli_ev("ev4")
    assert r4["metrics"]["reused"] is False and r4["metrics"]["run_key"] != r3["metrics"]["run_key"]

    # 1-byte change in pit_events table invalidates run_key.
    with duckdb.connect(str(env["db_path"])) as conn:
        conn.execute("UPDATE main.pit_events SET event_id = 'init_v2' WHERE event_id = 'init'")
    r5 = _run_cli_ev("ev5")
    assert r5["metrics"]["reused"] is False and r5["metrics"]["run_key"] != r4["metrics"]["run_key"]

    # R1 P1-3: explicit aux_tables without pit_events still auto-discovers pit_events in event mode.
    good_cfg.write_text(json.dumps({
        "backtest": {"initial_capital": 10_000.0, "aux_tables": ["mark_and_index_bars", "orderbook_l2"]},
    }), encoding="utf-8")
    r_explicit = _run_cli_ev("explicit_aux")
    rec_path = next(a["path"] for a in r_explicit["artifacts"] if a["artifact_type"] == "execution_record")
    assert read_execution_record(rec_path).fills.num_rows == 1

    # Adapter runner_source_sha256 covers engine.py, strategy.py, _l2_stream.py, and _slippage.py.
    adp = CryptoPerpNativeBackendAdapter()
    assert {p.name for p in adp.runner_source_paths()} == {"engine.py", "strategy.py", "_l2_stream.py", "_slippage.py"}
    assert len(adp.runner_source_sha256()) == 64


def test_nere3239_i6_shared_net_position_liquidation_conservation_and_fail_closed_attribution(tmp_path: Path) -> None:
    """NERE-3239 I6 (Reviewer P0-4): A+2, B+1 same-ns liq 3 zeroes both groups, conserves qty/fees, fails closed in drop-Top-K; normal partial close < $0.01."""
    from backtest_and_analysis.execution_record.portfolio_analysis import analyze_drop_top_k

    t0, t1, t2 = _ts(f"{_S0}T00:00:00Z"), _ts(f"{_S0}T04:00:00Z"), _ts(f"{_S0}T08:00:00Z")
    rules = _perp_rules(fill_kind="l2_orderbook", fee_rate=0.001, imr=0.1, mmr=0.05)

    # Part 1: Shared A +2, B +1 -> opposite open rejected -> mark crashes at t1 -> liquidation 3 zeroes A & B.
    marks_liq = pd.DataFrame(_mark_4h(_C, [_S0], lambda _s, h: (60.0, 100.0, 70.0) if h == 0 else (70.0, 70.0, 70.0)))
    l2_liq = pd.DataFrame([
        dict(instrument_id=_C, timestamp_utc=t0, sequence=1, bid_prices=[99.0], bid_sizes=[100.0], ask_prices=[100.0], ask_sizes=[100.0]),
        dict(instrument_id=_C, timestamp_utc=t1, sequence=2, bid_prices=[70.0], bid_sizes=[100.0], ask_prices=[71.0], ask_sizes=[100.0]),
    ])
    env_liq = _build_crypto_env(
        tmp_path / "shared_liq", bars_rows=_bars_4h(_C, [_S0], 100.0), signal_rows=[_signal(_S0, 0, 0.0)],
        specs={_C: {"qty_step": 1.0}}, mark_df=marks_liq, l2_df=l2_liq, start=_S0, end=_S0,
    )

    class _SharedLiqStrat(CryptoPerpStrategy):
        def __init__(self) -> None:
            super().__init__()
            self.opp_res: Any = None
            self.over_res: Any = None
            self.liqs: list[LiquidationEvent] = []
            self.post_pos: Any = None

        def on_liquidation(self, ctx: PerpContext, event: LiquidationEvent) -> None:
            self.liqs.append(event)
            self.post_pos = ctx.position(_C)

        def on_step(self, ctx: PerpContext) -> None:
            if ctx.ts_ns == int(t0.value):
                assert ctx.submit_order(_C, "BUY", 2.0, spread_group_id="A").filled_qty == pytest.approx(2.0)
                assert ctx.submit_order(_C, "BUY", 1.0, spread_group_id="B").filled_qty == pytest.approx(1.0)
                self.opp_res = ctx.submit_order(_C, "SELL", 1.0, spread_group_id="C")
                self.over_res = ctx.submit_order(_C, "SELL", 2.0, spread_group_id="B")
                assert dict(ctx.position(_C).group_qtys) == {"A": 2.0, "B": 1.0}

    st_liq = _SharedLiqStrat()
    res_liq = run_crypto_perp_backtest(
        record_dir=tmp_path / "rec_shared_liq", snapshot_dir=env_liq["snap"], signal_pack=env_liq["signal_dir"],
        slot=env_liq["slot"], contract_specs=env_liq["specs"], rules=rules,
        config=CryptoPerpConfig(initial_capital=1_000.0, margin_mode="isolated", liquidation_fee_rate=0.005),
        bundle_hash=env_liq["bundle"].bundle_hash, signal_file_sha256=env_liq["signal_sha"],
        snapshot_manifest_sha256=env_liq["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA, strategy=st_liq,
    )
    assert st_liq.opp_res.reject_reason == "opposite_direction_shared_position"
    assert st_liq.over_res.reject_reason == "opposite_direction_shared_position"
    assert len(st_liq.liqs) == 1 and st_liq.liqs[0].qty == pytest.approx(3.0) and st_liq.liqs[0].cleared_groups == ("A", "B")
    assert st_liq.post_pos.qty == pytest.approx(0.0) and dict(st_liq.post_pos.group_qtys) == {}
    rec_liq = read_execution_record(res_liq.record_dir)
    f_df = rec_liq.fills.to_pandas()
    liq_row = f_df.loc[f_df["fill_id"].str.startswith("liq-close-")].iloc[0]
    assert float(liq_row["qty"]) == pytest.approx(3.0)
    assert float(liq_row["fee"]) == pytest.approx(3.0 * 70.0 * 0.001)
    assert float(rec_liq.cashflows.to_pandas()["amount"].iloc[0]) == pytest.approx(-3.0 * 70.0 * 0.005)
    imp_liq = import_execution_record(
        res_liq.record_dir, signal_pack=env_liq["signal_dir"], snapshot_manifest=env_liq["snap"],
        market_db=env_liq["db_path"], data_bindings=env_liq["bindings"], slot=env_liq["slot"],
        options=ImportVerificationOptions(
            initial_capital=1_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
            allow_close_liquidation=True, require_exact_open=False, margin_mode="isolated",
            margin_rates={_C: 0.1}, maintenance_margin_rates={_C: 0.05}, liquidation_fee_rate=0.005,
            reconcile_target_weights=False,
        ),
    )
    assert imp_liq.ok, imp_liq.error
    with pytest.raises(ValueError, match="shared multi-group position"):
        analyze_drop_top_k(
            rec_liq, k=1, book=1_000.0, capital_base=1_000.0,
            session_calendar=env_liq["slot"].calendar, verified_fill_sessions=imp_liq.fill_session_dates,
        )

    # Part 2: Normal multi-event same-ns partial close (no liquidation) + funding split -> exact attribution (< $0.01).
    marks_ok = pd.DataFrame(_mark_4h(_C, [_S0], lambda _s, _h: (100.0, 100.0, 100.0)))
    fund_ok = pd.DataFrame([{"instrument_id": _C, "timestamp_utc": t1, "funding_rate": 0.001}])
    l2_ok = pd.DataFrame([
        dict(instrument_id=_C, timestamp_utc=t0, sequence=1, bid_prices=[99.0], bid_sizes=[100.0], ask_prices=[100.0], ask_sizes=[100.0]),
        dict(instrument_id=_C, timestamp_utc=t1, sequence=2, bid_prices=[105.0], bid_sizes=[100.0], ask_prices=[106.0], ask_sizes=[100.0]),
        dict(instrument_id=_C, timestamp_utc=t2, sequence=3, bid_prices=[102.0], bid_sizes=[100.0], ask_prices=[103.0], ask_sizes=[100.0]),
    ])
    env_ok = _build_crypto_env(
        tmp_path / "shared_ok", bars_rows=_bars_4h(_C, [_S0], 100.0), signal_rows=[_signal(_S0, 0, 0.0)],
        specs={_C: {"qty_step": 1.0}}, mark_df=marks_ok, funding_df=fund_ok, l2_df=l2_ok, start=_S0, end=_S0,
    )

    class _PartialCloseStrat(CryptoPerpStrategy):
        def on_step(self, ctx: PerpContext) -> None:
            if ctx.ts_ns == int(t0.value):
                ctx.submit_order(_C, "BUY", 2.0, spread_group_id="A")
                ctx.submit_order(_C, "BUY", 1.0, spread_group_id="B")
            elif ctx.ts_ns == int(t1.value):
                # B closes with reduce_only=True requesting 5.0 -> clipped cleanly to B's 1.0!
                r_b = ctx.submit_order(_C, "SELL", 5.0, spread_group_id="B", reduce_only=True)
                assert r_b.filled_qty == pytest.approx(1.0)
                assert dict(ctx.position(_C).group_qtys) == {"A": 2.0}
            elif ctx.ts_ns == int(t2.value):
                assert ctx.submit_order(_C, "SELL", 2.0, spread_group_id="A", reduce_only=True).filled_qty == pytest.approx(2.0)

    res_ok = run_crypto_perp_backtest(
        record_dir=tmp_path / "rec_shared_ok", snapshot_dir=env_ok["snap"], signal_pack=env_ok["signal_dir"],
        slot=env_ok["slot"], contract_specs=env_ok["specs"], rules=_perp_rules(fill_kind="l2_orderbook", fee_rate=0.0, settlement_hours=[4]),
        config=CryptoPerpConfig(initial_capital=1_000.0, margin_mode="isolated"),
        bundle_hash=env_ok["bundle"].bundle_hash, signal_file_sha256=env_ok["signal_sha"],
        snapshot_manifest_sha256=env_ok["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA, strategy=_PartialCloseStrat(),
    )
    imp_ok = import_execution_record(
        res_ok.record_dir, signal_pack=env_ok["signal_dir"], snapshot_manifest=env_ok["snap"],
        market_db=env_ok["db_path"], data_bindings=env_ok["bindings"], slot=env_ok["slot"],
        options=ImportVerificationOptions(
            initial_capital=1_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
            allow_close_liquidation=True, require_exact_open=False, margin_mode="isolated",
            margin_rates={_C: 0.1}, maintenance_margin_rates={_C: 0.05}, carry_model_kind="funding_rate",
            funding_settlement_hours=[4], reconcile_target_weights=False,
        ),
    )
    assert imp_ok.ok, imp_ok.error
    drop_res = analyze_drop_top_k(
        read_execution_record(res_ok.record_dir), k=1, book=1_000.0, capital_base=1_000.0,
        session_calendar=env_ok["slot"].calendar, verified_fill_sessions=imp_ok.fill_session_dates,
    )
    by_id = {e.event_id: e for e in drop_res.ranked_events}
    # Funding at t1 = -3 * 100 * 0.001 = -0.30 split 2/3 (-0.20) to A, 1/3 (-0.10) to B.
    # B trade PnL = +1*(105-100) = +5.0 -> net +4.90; A trade PnL = +2*(102-100) = +4.0 -> net +3.80.
    assert abs(by_id["B"].event_pnl - 4.90) < 0.01
    assert abs(by_id["A"].event_pnl - 3.80) < 0.01


def _review_event_env_and_record(
    root: Path, strategy: CryptoPerpStrategy, steps: Any, *, end: str = _S0,
    fill_kind: str = "l2_orderbook", mark: Any = lambda *_: (100.0,) * 3,
) -> tuple[dict[str, Any], Any]:
    days = [_S0] if end == _S0 else [_S0, end]
    t0 = _ts(f"{_S0}T00:00:00Z")
    l2_rows = []
    for i, (h, b, a) in enumerate(steps or (), 1):
        avail = t0 + (pd.Timedelta(hours=h) if isinstance(h, int) else h)
        raw = avail if isinstance(h, int) else avail - pd.Timedelta(nanoseconds=1)
        l2_rows.append(dict(
            instrument_id=_C, timestamp_utc=raw, available_at_utc=avail,
            sequence=i, bid_prices=[b], bid_sizes=[10.0], ask_prices=[a], ask_sizes=[10.0],
        ))
    l2 = pd.DataFrame(l2_rows) if steps is not None else None
    env = _build_crypto_env(
        root / "env", bars_rows=_bars_4h(_C, days, 100.0),
        signal_rows=[_signal(_S0, 0, 0.0)], specs={_C: {"qty_step": 1.0}},
        mark_df=pd.DataFrame(_mark_4h(_C, days, mark)), l2_df=l2, start=_S0, end=end,
    )
    run = run_crypto_perp_backtest(
        record_dir=root / "record", snapshot_dir=env["snap"],
        signal_pack=env["signal_dir"], slot=env["slot"], contract_specs=env["specs"],
        rules=_perp_rules(fill_kind=fill_kind, fee_rate=0.0), config=CryptoPerpConfig(initial_capital=1_000.0),
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA, strategy=strategy,
    )
    return env, read_execution_record(run.record_dir)


def _review_event_record(
    root: Path, strategy: CryptoPerpStrategy, steps: Any, *, end: str = _S0,
    fill_kind: str = "l2_orderbook", mark: Any = lambda *_: (100.0,) * 3,
) -> Any:
    return _review_event_env_and_record(root, strategy, steps, end=end, fill_kind=fill_kind, mark=mark)[1]


def test_nere3239_r1_p0_1_retained_context_cannot_backdate_fill(tmp_path: Path) -> None:
    """NERE-3239 R1 P0-1 (I1): expired PerpContext from on_step / on_liquidation rejects submit, timer, and live reads."""
    t0, t4 = _ts(f"{_S0}T00:00:00Z").value, _ts(f"{_S0}T04:00:00Z").value

    class Strategy(CryptoPerpStrategy):
        def __init__(self) -> None:
            super().__init__()
            self.old: PerpContext | None = None

        def on_step(self, ctx: PerpContext) -> None:
            if ctx.ts_ns == t0:
                self.old = ctx
            elif ctx.ts_ns == t4 and self.old is not None:
                with pytest.raises(BacktestBackendError, match="context"):
                    self.old.submit_order(_C, "BUY", 1)
                with pytest.raises(BacktestBackendError, match="context"):
                    self.old.schedule_timer(t4 + 1)
                with pytest.raises(BacktestBackendError, match="context"):
                    self.old.top_of_book(_C)
                with pytest.raises(BacktestBackendError, match="Expired PerpContext"):
                    self.old.top_of_book_with_ts(_C)

    steps = [(0, 90.0, 100.0), (4, 101.0, 102.0)]
    assert _review_event_record(tmp_path, Strategy(), steps).fills.num_rows == 0


def test_nere3239_r1_p0_2_midnight_book_does_not_change_settled_day(tmp_path: Path) -> None:
    """NERE-3239 R1 P0-2 (I1/I2): D close liquidation only uses D L2 book (avail < D+1 00:00Z), aligned with importer."""
    class Strategy(CryptoPerpStrategy):
        def on_step(self, ctx: PerpContext) -> None:
            if ctx.ts_ns == _ts(f"{_S0}T00:00:00Z").value:
                assert ctx.submit_order(_C, "BUY", 2).filled_qty == 2

    def mark(day: str, hour: int) -> tuple[float, float, float]:
        return (80.0, 100.0, 92.0) if day == _S0 and hour == 20 else (100.0,) * 3

    steps = [(0, 90.0, 100.0), (24, 95.0, 96.0)]
    short_env, short = _review_event_env_and_record(tmp_path / "short", Strategy(), steps, mark=mark)
    full_env, full = _review_event_env_and_record(tmp_path / "full", Strategy(), steps, end=_S1, mark=mark)
    assert [f["price"] for f in short.fills.to_pylist()] == [100.0, 90.0]
    assert short.fills.equals(full.fills)
    assert short.equity.equals(full.equity.slice(0, 1))
    for label, ev_d, r_dir in (("short", short_env, tmp_path / "short" / "record"), ("full", full_env, tmp_path / "full" / "record")):
        imp = import_execution_record(
            r_dir, signal_pack=ev_d["signal_dir"], snapshot_manifest=ev_d["snap"], market_db=ev_d["db_path"],
            data_bindings=ev_d["bindings"], slot=ev_d["slot"],
            options=ImportVerificationOptions(
                initial_capital=1_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
                allow_close_liquidation=True, require_exact_open=False, margin_mode="isolated",
                margin_rates={_C: 0.1}, maintenance_margin_rates={_C: 0.05}, liquidation_fee_rate=0.005,
                reconcile_target_weights=False,
            ),
        )
        assert imp.ok, f"{label}: {imp.failed_check_id}: {imp.error}"


def test_nere3239_r1_p0_3_view_with_ungrouped_and_grouped_orders(tmp_path: Path) -> None:
    """NERE-3239 R1 P0-3 (I6): mixed anonymous + grouped orders preserve position view, reduce_only, and fail-closed liq attribution."""
    from backtest_and_analysis.execution_record.portfolio_analysis import analyze_drop_top_k

    class Strategy(CryptoPerpStrategy):
        def on_step(self, ctx: PerpContext) -> None:
            if ctx.ts_ns == _ts(f"{_S0}T00:00:00Z").value:
                assert ctx.submit_order(_C, "BUY", 1).filled_qty == 1
                assert ctx.submit_order(_C, "BUY", 1, spread_group_id="A").filled_qty == 1
                pos = ctx.position(_C)
                assert pos.qty == 2 and dict(pos.group_qtys) == {"A": 1.0}

    def crash_mark(day: str, hour: int) -> tuple[float, float, float]:
        return (60.0, 100.0, 70.0) if day == _S0 and hour == 0 else (70.0,) * 3

    rec = _review_event_record(tmp_path, Strategy(), [(0, 90.0, 100.0), (4, 70.0, 71.0)], mark=crash_mark)
    with pytest.raises(ValueError, match="shared multi-group position"):
        analyze_drop_top_k(rec, k=1, book=1_000.0, capital_base=1_000.0, session_calendar=SessionCalendar("UTC_24X7", _S0, _S1))


def test_nere3239_r1_p0_4_event_mode_requires_l2_and_coverage_before_callbacks(tmp_path: Path) -> None:
    """NERE-3239 R1 P0-4: event-driven mode requires orderbook_l2 and full tradable-universe L2 coverage before any callback."""
    called = []

    class Strategy(CryptoPerpStrategy):
        def on_step(self, ctx: PerpContext) -> None:
            called.append(ctx.ts_ns)
            ctx.submit_order(_C, "BUY", 1)

    with pytest.raises(BacktestBackendError, match="orderbook_l2"):
        _review_event_record(tmp_path / "no_l2", Strategy(), None, fill_kind="bar_open")
    assert called == []

    # Missing L2 for one tradable instrument in universe fails closed before callbacks.
    alt = "ETHUSDT.BINANCE"
    t0 = _ts(f"{_S0}T00:00:00Z")
    l2_partial = pd.DataFrame([dict(instrument_id=_C, timestamp_utc=t0, sequence=1, bid_prices=[99.0], bid_sizes=[10.0], ask_prices=[100.0], ask_sizes=[10.0])])
    env_p = _build_crypto_env(
        tmp_path / "partial_l2", bars_rows=_bars_4h(_C, [_S0], 100.0) + _bars_4h(alt, [_S0], 50.0),
        signal_rows=[_signal(_S0, 0, 0.0, _C), _signal(_S0, 0, 0.0, alt)],
        specs={_C: {"qty_step": 1.0}, alt: {"qty_step": 1.0}},
        mark_df=pd.DataFrame(_mark_4h(_C, [_S0], lambda *_: (100.0,) * 3) + _mark_4h(alt, [_S0], lambda *_: (50.0,) * 3)),
        l2_df=l2_partial, start=_S0, end=_S0,
    )
    with pytest.raises(BacktestBackendError, match="orderbook_l2"):
        run_crypto_perp_backtest(
            record_dir=tmp_path / "rec_partial", snapshot_dir=env_p["snap"], signal_pack=env_p["signal_dir"],
            slot=env_p["slot"], contract_specs=env_p["specs"], rules=_perp_rules(fill_kind="l2_orderbook", fee_rate=0.0),
            config=CryptoPerpConfig(initial_capital=1_000.0), bundle_hash=env_p["bundle"].bundle_hash,
            signal_file_sha256=env_p["signal_sha"], snapshot_manifest_sha256=env_p["snap"].manifest_sha256,
            backend_config_sha256=_CFG_SHA, strategy=Strategy(),
        )
    assert called == []


def test_nere3239_r1_p1_1_pit_arrays_are_frozen_and_compared_in_full() -> None:
    """NERE-3239 R1 P1-1 (I1): Parquet list/ndarray payloads are deeply frozen and compared without truncation."""
    from tools.backtest_backends.crypto_perp_native.engine import _load_pit_events

    clock = "2026-03-10T00:00:00Z"
    a = [str(i) for i in range(2000)]
    b = a.copy()
    b[1000] = "changed"
    frame = pa.table({
        "event_ts_utc": [clock] * 2, "available_at_utc": [clock] * 2,
        "event_id": ["e", "e"], "levels": [a, b],
    }).to_pandas()
    kw: dict[str, Any] = dict(first_start=0, last_end=2**63 - 1, diag={})
    event, = next(iter(_load_pit_events(frame.iloc[:1], **kw).values()))
    with pytest.raises(TypeError):
        event.payload["levels"][0] = "mutated"  # type: ignore[index]
    for rows in (frame, frame.iloc[::-1]):
        with pytest.raises(BacktestBackendError, match="Conflicting duplicate"):
            _load_pit_events(rows, **kw)


def test_nere3239_r1_p1_2_l2_and_timer_use_their_own_clock(tmp_path: Path) -> None:
    """NERE-3239 R1 P1-2 (I1): independent L2 avail_ns updates and dynamic schedule_timer wake on_step on their own clocks."""
    t0 = _ts(f"{_S0}T00:00:00Z").value
    quote_ns, timer_ns = t0 + 60_000_000_001, t0 + 120_000_000_000
    seen: list[tuple[int, float | None]] = []

    class Strategy(CryptoPerpStrategy):
        def on_step(self, ctx: PerpContext) -> None:
            seen.append((ctx.ts_ns, ctx.top_of_book(_C)[0]))
            if ctx.ts_ns == t0:
                ctx.schedule_timer(timer_ns)

    _review_event_record(
        tmp_path, Strategy(),
        [(0, 90.0, 100.0), (pd.Timedelta(minutes=1, nanoseconds=1), 80.0, 81.0)],
    )
    assert seen[:3] == [(t0, 90.0), (quote_ns, 80.0), (timer_ns, 80.0)]


def test_nere3239_r1_p1_4_fill_sort_preserves_opaque_ids() -> None:
    """NERE-3239 R1 P1-4: numeric fill_id sort applies strictly to native ASCII prefixes and preserves opaque external IDs."""
    from tools.backtest_backends.importer import _fill_id_sort_key

    ext = ["trade-²", "trade-2", "trade-10"]
    assert sorted(ext, key=_fill_id_sort_key) == sorted(ext)
    assert _fill_id_sort_key("f-999999") < _fill_id_sort_key("f-1000000")
    assert _fill_id_sort_key("liq-close-999999") < _fill_id_sort_key("liq-close-1000000")


@pytest.mark.parametrize("case", ["solo_20_9", "solo_30_35", "shared_bypass", "solo_same_ns_reopen"])
def test_nere3254_cb1_engine_liquidation_group_attribution(tmp_path: Path, case: str) -> None:
    """NERE-3254 CB-1 (I6): engine-generated solo liquidation closes cleanly (even with same-ns reopen), while shared multi-group blocks map bypass."""
    from backtest_and_analysis.execution_record.portfolio_analysis import analyze_drop_top_k

    t0, t4 = _ts(f"{_S0}T00:00:00Z").value, _ts(f"{_S0}T04:00:00Z").value

    class _Strat(CryptoPerpStrategy):
        def on_step(self, ctx: PerpContext) -> None:
            if ctx.ts_ns == t0:
                if case == "solo_20_9":
                    ctx.submit_order(_C, "BUY", 2.0, spread_group_id="A")
                elif case == "solo_same_ns_reopen":
                    ctx.submit_order(_C, "BUY", 2.0, spread_group_id="A")
                else:
                    ctx.submit_order(_C, "BUY", 1.0, spread_group_id="A")
                    if case == "shared_bypass":
                        ctx.submit_order(_C, "BUY", 1.0, spread_group_id="B")
            elif case == "solo_same_ns_reopen" and ctx.ts_ns == t4:
                ctx.submit_order(_C, "BUY", 1.0, spread_group_id="C")

    if case in ("solo_20_9", "solo_same_ns_reopen"):
        steps = [(0, 90.0, 100.0), (4, 90.0, 90.0)]
        mark_fn = lambda d, h: (80.0, 100.0, 92.0) if h == 0 else (90.0,) * 3
    else:
        steps = [(0, 99.0, 100.0), (4, 70.0, 71.0)]
        mark_fn = lambda *_: (70.0,) * 3

    env, rec = _review_event_env_and_record(tmp_path, _Strat(), steps, mark=mark_fn)
    args: dict[str, Any] = dict(k=1, book=1000.0, capital_base=1000.0, session_calendar=env["slot"].calendar)
    if case == "shared_bypass":
        f_map = {rec.fills["fill_id"].to_pylist()[-1]: "A"}
        cf_map = {rec.cashflows["cashflow_id"].to_pylist()[-1]: "A"}
        with pytest.raises(ValueError, match="shared multi-group position"):
            analyze_drop_top_k(rec, **args, fill_event_map=f_map, cashflow_event_map=cf_map)
    elif case == "solo_same_ns_reopen":
        res = analyze_drop_top_k(rec, **args)
        by_id = {e.event_id: e for e in res.ranked_events}
        assert sorted(by_id) == ["A", "C"]
        # Isolated insurance-fund cap bounds A's loss at iso_margin=20.0 (realized -20.0, liq -0.9, ins +0.9).
        assert by_id["A"].is_closed is True and by_id["A"].event_pnl == pytest.approx(-20.0)
        assert by_id["C"].is_closed is False and by_id["C"].cashflow_count == 0 and by_id["C"].event_pnl == pytest.approx(0.0)
    else:
        expected = -20.0 if case == "solo_20_9" else -10.0
        res = analyze_drop_top_k(rec, **args)
        assert [(e.event_id, e.is_closed, e.event_pnl) for e in res.ranked_events] == [
            ("A", True, pytest.approx(expected)),
        ]


@pytest.mark.parametrize("case", ["anon_two_levels", "anon_one_lot", "identified_permutation_invariant"])
def test_nere3254_cb2_pit_events_tiebreak_row_order_vs_event_id(tmp_path: Path, case: str) -> None:
    """NERE-3254 CB-2 (I1): anonymous same-ns pit_events preserve snapshot row_idx order; identified events remain permutation-invariant by event_id."""
    t = _ts(f"{_S0}T00:00:00Z")
    if case == "identified_permutation_invariant":
        base_rows = [
            dict(event_ts_utc=t, available_at_utc=t, instrument_id=_C, event_id="ev_b", tag="Z"),
            dict(event_ts_utc=t, available_at_utc=t, instrument_id=_C, event_id="ev_a", tag="A"),
        ]
        orders: list[list[str]] = []
        for idx, rows in enumerate((base_rows, list(reversed(base_rows)))):
            l2 = pd.DataFrame([dict(instrument_id=_C, timestamp_utc=t, sequence=1, bid_prices=[99.0], bid_sizes=[10.0], ask_prices=[100.0, 101.0], ask_sizes=[1.0, 1.0])])
            env = _build_crypto_env(
                tmp_path / f"perm_{idx}", bars_rows=_bars_4h(_C, [_S0], 100.0), signal_rows=[_signal(_S0, 0, 0.0)],
                specs={_C: {"qty_step": 1.0}}, mark_df=pd.DataFrame(_mark_4h(_C, [_S0], lambda *_: (100.0,) * 3)),
                l2_df=l2, pit_events_df=pd.DataFrame(rows), start=_S0, end=_S0,
            )
            seen_tags: list[str] = []

            class _IdStrat(CryptoPerpStrategy):
                def on_step(self, ctx: PerpContext) -> None:
                    for ev in ctx.events:
                        seen_tags.append(str(ev.event_id))
                        ctx.submit_order(_C, "BUY", 1.0, spread_group_id=str(ev.event_id))

            run = run_crypto_perp_backtest(
                record_dir=tmp_path / f"rec_{idx}", snapshot_dir=env["snap"], signal_pack=env["signal_dir"],
                slot=env["slot"], contract_specs=env["specs"], rules=_perp_rules(fill_kind="l2_orderbook", fee_rate=0.0),
                config=CryptoPerpConfig(), bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
                snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA, strategy=_IdStrat(),
            )
            orders.append(read_execution_record(run.record_dir).fills["spread_group_id"].to_pylist())
            assert seen_tags == ["ev_a", "ev_b"]
        assert orders == [["ev_a", "ev_b"], ["ev_a", "ev_b"]]
        return

    pit = pd.DataFrame([dict(event_ts_utc=t, available_at_utc=t, instrument_id=_C, tag=x) for x in ("Z", "A")])
    if case == "anon_two_levels":
        l2 = pd.DataFrame([dict(instrument_id=_C, timestamp_utc=t, sequence=1, bid_prices=[99.0], bid_sizes=[10.0], ask_prices=[100.0, 101.0], ask_sizes=[1.0, 1.0])])
    else:
        l2 = pd.DataFrame([dict(instrument_id=_C, timestamp_utc=t, sequence=1, bid_prices=[99.0], bid_sizes=[1.0], ask_prices=[100.0], ask_sizes=[1.0])])
    env = _build_crypto_env(
        tmp_path / "env", bars_rows=_bars_4h(_C, [_S0], 100.0), signal_rows=[_signal(_S0, 0, 0.0)],
        specs={_C: {"qty_step": 1.0}}, mark_df=pd.DataFrame(_mark_4h(_C, [_S0], lambda *_: (100.0,) * 3)),
        l2_df=l2, pit_events_df=pit, start=_S0, end=_S0,
    )
    cb_order: list[str] = []

    class _AnonStrat(CryptoPerpStrategy):
        def on_step(self, ctx: PerpContext) -> None:
            for ev in ctx.events:
                cb_order.append(str(ev.payload["tag"]))
                ctx.submit_order(_C, "BUY", 1.0, spread_group_id=str(ev.payload["tag"]))

    run = run_crypto_perp_backtest(
        record_dir=tmp_path / "rec", snapshot_dir=env["snap"], signal_pack=env["signal_dir"],
        slot=env["slot"], contract_specs=env["specs"], rules=_perp_rules(fill_kind="l2_orderbook", fee_rate=0.0),
        config=CryptoPerpConfig(), bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA, strategy=_AnonStrat(),
    )
    fills = read_execution_record(run.record_dir).fills
    assert cb_order == ["Z", "A"]
    if case == "anon_two_levels":
        assert fills["spread_group_id"].to_pylist() == ["Z", "A"]
        assert fills["price"].to_pylist() == [pytest.approx(100.0), pytest.approx(101.0)]
    else:
        assert fills["spread_group_id"].to_pylist() == ["Z"]


@pytest.mark.parametrize(
    ("case", "body", "params_obj", "expect_ok"),
    [
        (
            "stdout_print_isolated",
            'print("mod_noise")\nclass S(CryptoPerpStrategy):\n'
            '    def __init__(self): super().__init__(); print("init_noise")\n'
            '    def on_step(self, ctx): print("step")',
            None,
            True,
        ),
        (
            "kwargs_no_params",
            'class S(CryptoPerpStrategy):\n'
            '    def __init__(self, **kwargs): super().__init__(kwargs)\n'
            '    def on_step(self, ctx): pass',
            None,
            True,
        ),
        (
            "kwargs_with_params",
            'class S(CryptoPerpStrategy):\n'
            '    def __init__(self, **kwargs):\n'
            '        super().__init__(kwargs)\n'
            '        self._tag = kwargs["tag"]\n'
            '        self._done = False\n'
            '    def on_step(self, ctx):\n'
            '        if not self._done:\n'
            '            self._done = True\n'
            '            ctx.submit_order("BTCUSDT.BINANCE", "BUY", 1.0, spread_group_id=self._tag)',
            {"tag": "kw_tag"},
            True,
        ),
        (
            "unsupported_required_args_precondition_error",
            'class S(CryptoPerpStrategy):\n'
            '    def __init__(self, a, b): super().__init__()\n'
            '    def on_step(self, ctx): pass',
            None,
            False,
        ),
    ],
)
def test_nere3254_cb3_cb4_cli_stdout_isolation_and_init_signatures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    case: str, body: str, params_obj: dict[str, Any] | None, expect_ok: bool,
) -> None:
    """NERE-3254 CB-3 & CB-4: isolate strategy stdout across load/init/step, support **kwargs constructors, and fail cleanly on invalid signatures."""
    from tools.backtest_backends import crypto_perp_native as cp

    t = _ts(f"{_S0}T00:00:00Z")
    l2 = pd.DataFrame([dict(instrument_id=_C, timestamp_utc=t, sequence=1, bid_prices=[99.0], bid_sizes=[10.0], ask_prices=[100.0], ask_sizes=[10.0])])
    env = _build_crypto_env(
        tmp_path / "env", bars_rows=_bars_4h(_C, [_S0], 100.0), signal_rows=[_signal(_S0, 0, 0.0)],
        specs={_C: {"qty_step": 1.0}}, mark_df=pd.DataFrame(_mark_4h(_C, [_S0], lambda *_: (100.0,) * 3)),
        l2_df=l2, start=_S0, end=_S0, write_aux_to_db=True,
    )
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps(env["bindings"]))
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *a, **kw: env["slot"])
    monkeypatch.setattr(cp, "STRATEGIES_DIR", tmp_path)
    (tmp_path / "syn_cb34.py").write_text(
        "from tools.backtest_backends.crypto_perp_native import CryptoPerpStrategy\n" + body + "\n",
        encoding="utf-8",
    )
    argv = [
        "backtest", "--bundle", str(env["signal_dir"]), "--backend", "crypto_perp_native",
        "--strategy-ref", "syn_cb34:S", "--output-root", str(tmp_path / "out"), "--run-id", case,
    ]
    if params_obj is not None:
        pf = tmp_path / "params.json"
        pf.write_text(json.dumps(params_obj), encoding="utf-8")
        argv.extend(["--strategy-params", str(pf)])
    rc = harness_cli.main(argv)
    payload = json.loads(capsys.readouterr().out)
    if expect_ok:
        assert rc == 0 and payload["ok"] is True
        if case == "kwargs_with_params":
            rec_path = next(a["path"] for a in payload["artifacts"] if a["artifact_type"] == "execution_record")
            assert read_execution_record(rec_path).fills["spread_group_id"].to_pylist() == ["kw_tag"]
    else:
        assert rc == 2 and payload["ok"] is False
        assert "constructor" in payload["error"]["message"]


def test_nere3254_cb4_constructor_business_exception_not_swallowed_or_retried() -> None:
    """NERE-3254 CB-4: exceptions raised inside strategy __init__ propagate once without retry or swallowing."""
    calls: list[int] = []

    class _InnerTypeErr(CryptoPerpStrategy):
        def __init__(self, **kwargs: Any) -> None:
            calls.append(1)
            raise TypeError("inner_type_bug")

        def on_step(self, ctx: PerpContext) -> None:
            return None

    with pytest.raises(TypeError, match="inner_type_bug"):
        bt_cfg._instantiate_crypto_perp_strategy(_InnerTypeErr, {"x": 1})
    assert len(calls) == 1


@pytest.mark.parametrize("case", ["keyword_sig", "legacy_mapping"])
def test_nere3254_r1_p1_1_constructor_parameter_binding_preserves_contract(case: str) -> None:
    """NERE-3254 R1 P1-1: positional-only sig helper allows 'sig' kwarg and preserves legacy single-arg mapping constructors."""
    class Keyword(CryptoPerpStrategy):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(kwargs)

    class Legacy(CryptoPerpStrategy):
        def __init__(self, config: Any) -> None:
            super().__init__(config)

    cls, params = (Keyword, {"sig": 7}) if case == "keyword_sig" else (Legacy, {"config": 7})
    assert dict(bt_cfg._instantiate_crypto_perp_strategy(cls, params).params) == params


def test_nere3254_cb5_non_continuous_calendar_l2_clock_advances_after_session_close(tmp_path: Path) -> None:
    """NERE-3254 CB-5 (I1/I2): L2 snapshot on exact session D close does not starve D+1 intraday L2 steps, while D prefix stays invariant."""
    cal = SessionCalendar(
        "SYN_BREAK", "2026-03-09", "2026-03-14",
        custom_sessions={
            "timezone": "UTC",
            "weekdays": [0, 1, 2, 3, 4, 5, 6],
            "segments": [{"open": "08:00", "close": "16:00", "open_day_offset": 0, "close_day_offset": 0}],
        },
    )
    t0 = _ts(f"{_S0}T08:00:00Z")
    t_close = _ts(f"{_S0}T16:00:00Z")
    t_d1_mid = _ts(f"{_S1}T10:00:00Z")

    def _run_span(label: str, days: list[str]) -> tuple[list[tuple[int, tuple[float | None, float | None]]], Any]:
        bars = [
            dict(instrument_id=_C, timestamp_utc=_ts(f"{d}T{h:02d}:00:00Z"), end_utc=_ts(f"{d}T{h + 4:02d}:00:00Z"), open=100.0, high=100.0, low=100.0, close=100.0, volume=10.0)
            for d in days for h in (8, 12)
        ]
        marks = pd.DataFrame([
            dict(instrument_id=_C, timestamp_utc=_ts(f"{d}T{h:02d}:00:00Z"), end_utc=_ts(f"{d}T{h + 4:02d}:00:00Z"), mark_low=100.0, mark_high=100.0, mark_close=100.0)
            for d in days for h in (8, 12)
        ])
        l2_rows = [
            dict(instrument_id=_C, timestamp_utc=t0, available_at_utc=t0, sequence=1, bid_prices=[100.0], bid_sizes=[100.0], ask_prices=[100.0], ask_sizes=[100.0]),
            dict(instrument_id=_C, timestamp_utc=t_close, available_at_utc=t_close, sequence=2, bid_prices=[100.0], bid_sizes=[100.0], ask_prices=[100.0], ask_sizes=[100.0]),
            dict(instrument_id=_C, timestamp_utc=t_d1_mid, available_at_utc=t_d1_mid, sequence=3, bid_prices=[200.0], bid_sizes=[100.0], ask_prices=[200.0], ask_sizes=[100.0]),
        ]
        env = _build_crypto_env(
            tmp_path / label, bars_rows=bars, signal_rows=[_signal(_S0, 8, 0.0)],
            specs={_C: {"qty_step": 1.0}}, mark_df=marks, l2_df=pd.DataFrame(l2_rows),
            start=days[0], end=days[-1], calendar=cal,
        )
        seen: list[tuple[int, tuple[float | None, float | None]]] = []

        class _Probe(CryptoPerpStrategy):
            def on_step(self, ctx: PerpContext) -> None:
                seen.append((ctx.ts_ns, ctx.top_of_book(_C)))
                if ctx.ts_ns == int(t0.value):
                    ctx.submit_order(_C, "BUY", 1.0, spread_group_id="g0")

        run = run_crypto_perp_backtest(
            record_dir=tmp_path / f"rec_{label}", snapshot_dir=env["snap"], signal_pack=env["signal_dir"],
            slot=env["slot"], contract_specs=env["specs"], rules=_perp_rules(fill_kind="l2_orderbook", fee_rate=0.0),
            config=CryptoPerpConfig(), bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
            snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA, strategy=_Probe(),
        )
        return seen, read_execution_record(run.record_dir)

    seen_short, rec_short = _run_span("short_d0", [_S0])
    seen_full, rec_full = _run_span("full_d0_d1", [_S0, _S1])
    assert (int(t_d1_mid.value), (200.0, 200.0)) in seen_full
    # D0 prefix invariance: D0 callbacks and D0 tables match identically between [D0] and [D0, D1].
    assert [s for s in seen_full if s[0] < int(t_close.value)] == seen_short
    assert rec_short.fills.equals(rec_full.fills)
    for tbl in ("daily_positions", "equity", "costs", "cashflows"):
        df_f = getattr(rec_full, tbl).to_pandas()
        pd.testing.assert_frame_equal(
            getattr(rec_short, tbl).to_pandas(),
            df_f.loc[df_f["session_date"] == _S0].reset_index(drop=True),
            rtol=0.0, atol=1e-12,
        )


@pytest.mark.parametrize("sources", [("engine.py", "strategy.py"), ("_l2_stream.py", "_slippage.py")])
def test_nere3272_r1_p1_4_runner_source_change_moves_cache_dir(
    sources: tuple[str, ...],
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """NERE-3272 R1 P1-4: 1-byte edits to runner_source_paths move CLI execution_record cache dir to new run_key with reused=False."""
    from tools.backtest_backends.crypto_perp_native import CryptoPerpNativeBackendAdapter

    env = _build_crypto_env(
        tmp_path / "db", bars_rows=_bars_4h(_C, [_S0], 100.0),
        signal_rows=[_signal(_S0, 0, 0.1)], specs={_C: {"qty_step": 1.0}},
        mark_df=pd.DataFrame(_mark_4h(_C, [_S0], lambda *_: (100.0,) * 3)),
        start=_S0, end=_S0, write_aux_to_db=True,
    )
    monkeypatch.setattr(bt_handler, "binding_contract", lambda **kw: env["bindings"])
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *a, **kw: env["slot"])
    paths = CryptoPerpNativeBackendAdapter().runner_source_paths()
    copies = {p.name: tmp_path / p.name for p in paths}
    for src in paths:
        copies[src.name].write_bytes(src.read_bytes())
    monkeypatch.setattr(CryptoPerpNativeBackendAdapter, "runner_source_paths", lambda self: tuple(copies.values()))

    def _run(run_id: str) -> tuple[str, Path, bool]:
        assert harness_cli.main([
            "backtest", "--bundle", str(env["signal_dir"]),
            "--backend", "crypto_perp_native", "--output-root", str(tmp_path / "out"),
            "--run-id", run_id,
        ]) == 0
        data = json.loads(capsys.readouterr().out)
        artifact = next(a for a in data["artifacts"] if a["artifact_type"] == "execution_record")
        return data["metrics"]["run_key"], Path(artifact["path"]).parent, data["metrics"]["reused"]

    prev_key, init_dir, init_reused = _run("initial")
    assert init_dir.name == prev_key and init_dir.is_dir() and init_reused is False
    assert _run("repeat") == (prev_key, init_dir, True)
    for name in sources:
        copies[name].write_bytes(copies[name].read_bytes() + b"\n")
        key, directory, reused = _run(name.replace(".", "-"))
        assert key != prev_key and directory.name == key and directory.is_dir() and reused is False
        prev_key = key


def test_nere3273_engine_class_structure_no_closures_no_semicolons() -> None:
    """NERE-3273: engine.py uses _CryptoPerpSimulation with explicit methods, zero semicolons, zero nested closures, and zero importer imports."""
    import ast
    import io
    import tokenize
    from tools.backtest_backends.crypto_perp_native import CryptoPerpNativeBackendAdapter, engine as cp_engine

    engine_path = Path(cp_engine.__file__).resolve()
    src = engine_path.read_text(encoding="utf-8")
    semis = [t for t in tokenize.generate_tokens(io.StringIO(src).readline) if t.type == tokenize.OP and t.string == ";"]
    assert semis == [], f"Unexpected semicolon statement separators in engine.py: {semis}"

    tree = ast.parse(src)
    nested_defs: list[tuple[str, str]] = []
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)
    assert not any("importer" in mod for mod in imported_modules), f"engine.py must not import importer: {sorted(imported_modules)}"

    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            for ch in ast.walk(node):
                if ch is not node and isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    nested_defs.append((node.name, ch.name))
        elif isinstance(node, ast.ClassDef):
            for m in node.body:
                if isinstance(m, ast.FunctionDef):
                    for ch in ast.walk(m):
                        if ch is not m and isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            nested_defs.append((f"{node.name}.{m.name}", ch.name))
    assert nested_defs == [], f"engine.py should have zero nested closures: {nested_defs}"

    sim_cls = getattr(cp_engine, "_CryptoPerpSimulation")
    for method in (
        "_validate_config_and_rules", "_init_instruments_and_venues", "_execute_signals",
        "_submit_order", "_settle_funding", "_run_liquidations", "_close_session",
        "_write_outputs", "_dispatch_strategy_events", "run",
    ):
        assert callable(getattr(sim_cls, method, None)), f"Missing _CryptoPerpSimulation.{method}"

    adapter = CryptoPerpNativeBackendAdapter()
    src_names = {p.name for p in adapter.runner_source_paths()}
    assert {"engine.py", "strategy.py", "_l2_stream.py", "_slippage.py"}.issubset(src_names)


def test_nere3273_combined_cb1_cb2_cb5_i1_i5_i6_conservation(tmp_path: Path) -> None:
    """NERE-3273 (I1/I2/I5/I6): combined CB-1/CB-2/CB-5 + funding + multi-fill + partial IOC preserves I1 prefix, I5 importer acceptance, and I6 conservation."""
    c1, c2 = "BTCUSDT.BINANCE", "ETHUSDT.BINANCE"
    cal = SessionCalendar(
        "SYN_BREAK_3273", "2026-03-09", "2026-03-14",
        custom_sessions={
            "timezone": "UTC", "weekdays": [0, 1, 2, 3, 4, 5, 6],
            "segments": [{"open": "08:00", "close": "16:00", "open_day_offset": 0, "close_day_offset": 0}],
        },
    )
    t_open, t_mid, t_close = _ts(f"{_S0}T08:00:00Z"), _ts(f"{_S0}T12:00:00Z"), _ts(f"{_S0}T16:00:00Z")
    t_d1_open, t_d1_mid, t_d1_close = _ts(f"{_S1}T08:00:00Z"), _ts(f"{_S1}T10:00:00Z"), _ts(f"{_S1}T16:00:00Z")

    class _CombinedStrategy(CryptoPerpStrategy):
        def __init__(self) -> None:
            super().__init__({})
            self.event_tags: list[str] = []
            self.liqs: list[LiquidationEvent] = []
            self.d1_seen = False

        def on_step(self, ctx: PerpContext) -> None:
            self.event_tags.extend(str(ev.payload.get("tag")) for ev in ctx.events)
            if ctx.ts_ns == int(t_open.value):
                ctx.submit_order(c1, "BUY", 4.0, leg_id="L1", spread_group_id="gA")
                ctx.submit_order(c1, "BUY", 4.0, leg_id="L2", spread_group_id="gB")
                ctx.submit_order(c2, "SELL", 10.0, leg_id="H1", spread_group_id="gA", limit_price=99.5)
            elif ctx.ts_ns == int(t_d1_mid.value):
                self.d1_seen = True
                ctx.submit_order(c2, "BUY", 1.0, leg_id="H_CLOSE", spread_group_id="gA", reduce_only=True)

        def on_liquidation(self, ctx: PerpContext, event: LiquidationEvent) -> None:
            self.liqs.append(event)

    def _run_case(tag: str, *, d1_mark: float, d1_l2: float) -> tuple[Any, _CombinedStrategy, dict[str, Any]]:
        bars = [
            dict(instrument_id=cid, timestamp_utc=_ts(f"{d}T{h:02d}:00:00Z"), end_utc=_ts(f"{d}T{h + 4:02d}:00:00Z"), session_id=d, frequency="4h", open=100.0, high=100.0, low=100.0, close=100.0, volume=10.0)
            for cid in (c1, c2) for d in (_S0, _S1) for h in (8, 12)
        ]
        marks = pd.DataFrame([
            dict(instrument_id=c1, timestamp_utc=t_open, end_utc=t_mid, mark_low=100.0, mark_high=100.0, mark_close=100.0),
            dict(instrument_id=c1, timestamp_utc=t_mid, end_utc=t_close, mark_low=88.0, mark_high=100.0, mark_close=90.0),
            dict(instrument_id=c1, timestamp_utc=t_d1_open, end_utc=t_d1_close, mark_low=d1_mark, mark_high=d1_mark, mark_close=d1_mark),
            dict(instrument_id=c2, timestamp_utc=t_open, end_utc=t_close, mark_low=100.0, mark_high=100.0, mark_close=100.0),
            dict(instrument_id=c2, timestamp_utc=t_d1_open, end_utc=t_d1_close, mark_low=d1_mark, mark_high=d1_mark, mark_close=d1_mark),
        ])
        funding = pd.DataFrame([
            dict(instrument_id=c1, timestamp_utc=t_open, available_at_utc=t_open, funding_rate=0.001),
            dict(instrument_id=c2, timestamp_utc=t_d1_open, available_at_utc=t_d1_open, funding_rate=-0.0005),
        ])
        l2 = pd.DataFrame([
            dict(instrument_id=c1, timestamp_utc=t_open, available_at_utc=t_open, sequence=1, bid_prices=[99.5, 99.0], bid_sizes=[20.0, 20.0], ask_prices=[100.0, 100.5], ask_sizes=[5.0, 20.0]),
            dict(instrument_id=c1, timestamp_utc=t_close, available_at_utc=t_close, sequence=2, bid_prices=[89.5, 89.0], bid_sizes=[20.0, 20.0], ask_prices=[90.5], ask_sizes=[20.0]),
            dict(instrument_id=c1, timestamp_utc=t_d1_mid, available_at_utc=t_d1_mid, sequence=3, bid_prices=[d1_l2 - 0.5], bid_sizes=[20.0], ask_prices=[d1_l2 + 0.5], ask_sizes=[20.0]),
            dict(instrument_id=c2, timestamp_utc=t_open, available_at_utc=t_open, sequence=1, bid_prices=[100.0, 99.5, 98.0], bid_sizes=[2.0, 3.0, 10.0], ask_prices=[100.5], ask_sizes=[20.0]),
            dict(instrument_id=c2, timestamp_utc=t_d1_mid, available_at_utc=t_d1_mid, sequence=2, bid_prices=[d1_l2 - 0.5], bid_sizes=[20.0], ask_prices=[d1_l2], ask_sizes=[20.0]),
        ])
        pit = pd.DataFrame([
            dict(event_ts_utc=t_open, available_at_utc=t_open, instrument_id=c1, event_id=None, tag="anon_1"),
            dict(event_ts_utc=t_open, available_at_utc=t_open, instrument_id=c1, event_id=None, tag="anon_2"),
            dict(event_ts_utc=t_open, available_at_utc=t_open, instrument_id=c1, event_id="id_0", tag="named_0"),
        ])
        env = _build_crypto_env(
            tmp_path / tag, bars_rows=bars,
            signal_rows=[
                {"timestamp_utc": t_open, "session_id": _S0, "instrument_id": c1, "target_weight": 0.0},
                {"timestamp_utc": t_open, "session_id": _S0, "instrument_id": c2, "target_weight": 0.0},
            ],
            specs={c1: {"qty_step": 1.0}, c2: {"qty_step": 1.0}},
            mark_df=marks, funding_df=funding, l2_df=l2, pit_events_df=pit,
            start=_S0, end=_S1, calendar=cal,
        )
        strat = _CombinedStrategy()
        rules = _perp_rules(fill_kind="l2_orderbook", fee_rate=0.0005, imr=0.1, mmr=0.05)
        cfg = CryptoPerpConfig(initial_capital=1_000.0, margin_mode="isolated", slippage_rate=0.001, liquidation_fee_rate=0.005)
        res = run_crypto_perp_backtest(
            record_dir=tmp_path / f"rec_{tag}", snapshot_dir=env["snap"], signal_pack=env["signal_dir"],
            slot=env["slot"], contract_specs=env["specs"], rules=rules, config=cfg,
            bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
            snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA, strategy=strat,
        )
        return res, strat, env

    base_res, base_strat, base_env = _run_case("base", d1_mark=99.0, d1_l2=99.0)
    pert_res, _, _ = _run_case("pert", d1_mark=550.0, d1_l2=550.0)

    # CB-1 / CB-2 / CB-5 assertions
    assert base_strat.event_tags == ["named_0", "anon_1", "anon_2"]
    assert len(base_strat.liqs) == 1 and base_strat.liqs[0].cleared_groups == ("gA", "gB")
    assert base_strat.d1_seen is True

    # I1: extreme future D1 mark & L2 perturbation leaves D0 prefix bit-for-bit identical across all 5 tables
    rec_base, rec_pert = read_execution_record(base_res.record_dir), read_execution_record(pert_res.record_dir)

    # Frozen pre-refactor (origin/dev 14c35cf) 5-table golden baseline: row-by-row, value-by-value parity
    fills_rows = rec_base.fills.to_pylist()
    assert [(row["leg_id"], row["side"], row["qty"]) for row in fills_rows] == [
        ("L1", "BUY", 4.0),
        ("L2", "BUY", 4.0),
        ("H1", "SELL", 5.0),
        (None, "SELL", 8.0),
        ("H_CLOSE", "BUY", 1.0),
    ]
    assert [(row["kind"], row["amount"]) for row in rec_base.cashflows.to_pylist()] == [
        ("liquidation", -3.98),
        ("funding", -0.25),
    ]
    expected_tables = {
        "fills": pd.DataFrame([
            dict(fill_id="f-000001", timestamp_utc=t_open, instrument_id=c1, side="BUY", qty=4.0, price=100.1, multiplier=1.0, fee=0.2002, leg_id="L1", spread_group_id="gA", fill_kind="regular"),
            dict(fill_id="f-000002", timestamp_utc=t_open, instrument_id=c1, side="BUY", qty=4.0, price=100.475375, multiplier=1.0, fee=0.20095075, leg_id="L2", spread_group_id="gB", fill_kind="regular"),
            dict(fill_id="f-000003", timestamp_utc=t_open, instrument_id=c2, side="SELL", qty=5.0, price=99.6003, multiplier=1.0, fee=0.24900075, leg_id="H1", spread_group_id="gA", fill_kind="regular"),
            dict(fill_id="liq-close-000004", timestamp_utc=t_close, instrument_id=c1, side="SELL", qty=8.0, price=99.5, multiplier=1.0, fee=0.398, leg_id=None, spread_group_id=None, fill_kind="liquidation_close"),
            dict(fill_id="f-000005", timestamp_utc=t_d1_mid, instrument_id=c2, side="BUY", qty=1.0, price=99.099, multiplier=1.0, fee=0.0495495, leg_id="H_CLOSE", spread_group_id="gA", fill_kind="regular"),
        ]),
        "daily_positions": pd.DataFrame([
            dict(session_date=_S0, instrument_id=c1, qty=0.0),
            dict(session_date=_S0, instrument_id=c2, qty=-5.0),
            dict(session_date=_S1, instrument_id=c2, qty=-4.0),
        ]),
        "equity": pd.DataFrame([
            dict(timestamp_utc=t_close, session_date=_S0, equity=986.6718485, pnl=-13.3281515),
            dict(timestamp_utc=t_d1_close, session_date=_S1, equity=991.273299, pnl=4.6014505),
        ]),
        "costs": pd.DataFrame([
            # NERE-3286 CB-G2-2 (Decision #1): raw_vwap slippage memo (0.4 + 0.4015 + 0.4985) + 0.0 for zero-slip L2 liquidation
            dict(session_date=_S0, commission=1.0481515, slippage=1.3, other=0.0),
            dict(session_date=_S1, commission=0.0495495, slippage=0.099, other=0.0),
        ]),
        "cashflows": pd.DataFrame([
            dict(cashflow_id="cf-liq-000001", timestamp_utc=t_close, session_date=_S0, instrument_id=c1, venue="BINANCE", kind="liquidation", amount=-3.98, currency="USDT", fx_rate_to_base=1.0),
            dict(cashflow_id="cf-fund-000002", timestamp_utc=t_d1_open, session_date=_S1, instrument_id=c2, venue="BINANCE", kind="funding", amount=-0.25, currency="USDT", fx_rate_to_base=1.0),
        ]),
    }
    for tbl, exp_df in expected_tables.items():
        pd.testing.assert_frame_equal(getattr(rec_base, tbl).to_pandas(), exp_df, check_exact=False, rtol=0.0, atol=1e-12)
    assert base_res.diagnostics == {
        "liquidation_count": 1, "margin_clipped_events": 0, "below_min_qty_events": 0,
        "below_min_notional_events": 0, "step_rounded_to_zero_events": 0,
        "l2_depth_rejected_events": 0, "duplicate_funding_rows_skipped": 0,
    }
    assert math.isclose(base_res.venue_equities["BINANCE"], 991.273299, rel_tol=0.0, abs_tol=1e-12)

    for tbl, col in (("fills", "timestamp_utc"), ("daily_positions", "session_date"), ("equity", "session_date"), ("costs", "session_date"), ("cashflows", "session_date")):
        df_b, df_p = getattr(rec_base, tbl).to_pandas(), getattr(rec_pert, tbl).to_pandas()
        if col == "timestamp_utc":
            df_b = df_b[df_b[col] <= t_close].reset_index(drop=True)
            df_p = df_p[df_p[col] <= t_close].reset_index(drop=True)
        else:
            df_b = df_b[df_b[col] == _S0].reset_index(drop=True)
            df_p = df_p[df_p[col] == _S0].reset_index(drop=True)
        pd.testing.assert_frame_equal(df_b, df_p, check_exact=True)

    # I5: independent importer verifies 5-table execution_record.v2 cleanly
    verdict = import_execution_record(
        base_res.record_dir, signal_pack=base_env["signal_dir"], snapshot_manifest=base_env["snap"],
        market_db=base_env["db_path"], data_bindings=base_env["bindings"], slot=base_env["slot"],
        options=ImportVerificationOptions(
            initial_capital=1_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
            allow_close_liquidation=True, require_exact_open=False, margin_mode="isolated",
            margin_rates={c1: 0.1, c2: 0.1}, maintenance_margin_rates={c1: 0.05, c2: 0.05},
            slippage_rate=0.001, liquidation_fee_rate=0.005, carry_model_kind="funding_rate",
            reconcile_target_weights=False,
        ),
    )
    assert verdict.ok, f"Importer rejected refactored execution_record: {verdict.failed_check_id}: {verdict.error}"

    # I6: session-by-session pnl telescoping and commission/position conservation
    fills_df, dp_df, eq_df, costs_df = rec_base.fills.to_pandas(), rec_base.daily_positions.to_pandas(), rec_base.equity.to_pandas(), rec_base.costs.to_pandas()
    assert math.isclose(float(costs_df["commission"].sum()), float(fills_df["fee"].sum()), rel_tol=1e-12, abs_tol=1e-9)
    assert math.isclose(float(eq_df["equity"].iloc[-1]) - 1_000.0, float(eq_df["pnl"].sum()), rel_tol=1e-12, abs_tol=1e-9)
    for _, erow in eq_df.iterrows():
        s_date, s_end = erow["session_date"], erow["timestamp_utc"]
        sub_f = fills_df[fills_df["timestamp_utc"] <= s_end]
        for cid in sorted(set(dp_df[dp_df["session_date"] == s_date]["instrument_id"])):
            f_c = sub_f[sub_f["instrument_id"] == cid]
            cum_q = sum(float(r["qty"]) * (1.0 if r["side"] == "BUY" else -1.0) for _, r in f_c.iterrows())
            rec_q = float(dp_df[(dp_df["session_date"] == s_date) & (dp_df["instrument_id"] == cid)]["qty"].iloc[0])
            assert math.isclose(cum_q, rec_q, rel_tol=1e-12, abs_tol=1e-9)


def _import_perp_bars(env: dict[str, Any], record_dir: Path, model: str = "bar_close", source: str = "mark_price"):
    return import_execution_record(
        record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=1000, fill_model=model, valuation_price_source=source, require_exact_open=False,
            margin_mode="isolated", margin_rates={c: 0.1 for c in env["specs"]},
            maintenance_margin_rates={c: 0.05 for c in env["specs"]},
        ),
    )


@pytest.mark.parametrize("signals, expected", [
    ([(8, 0.5)], []),
    pytest.param([(4, 0.5), (8, -0.5)], [("BUY", 5.0)], id="missing_close"),
])
def test_nere3413_missing_close_batch(tmp_path: Path, signals, expected) -> None:
    bars = _bars_4h(_C, [_S0], 100)
    bars.pop(2)
    env, run, rec = _replay(
        tmp_path, [_signal(_S0, h, w) for h, w in signals], bars=bars, days=(_S0,),
        rules=_perp_rules(fill_kind="bar_close", fee_rate=0), cfg=CryptoPerpConfig(initial_capital=1000),
    )
    assert [(f["side"], f["qty"]) for f in rec.fills.to_pylist()] == expected
    assert rec.equity["equity"].to_pylist() == pytest.approx([1000.0])
    assert run.diagnostics["missing_execution_bar_events"] == 1
    result = _import_perp_bars(env, run.record_dir)
    assert result.ok, result.error
    assert result.reconciliation_summary.coverage == (0.5 if expected else 0.0)
    assert result.reconciliation_summary.missing_reference_rows == 1
    assert result.reconciliation_table.actual_qty.tolist() == ([5, 5] if expected else [0])


@pytest.mark.parametrize("model", ["bar_open", "bar_close"])
def test_nere3413_missing_execution_raise(tmp_path: Path, model: str) -> None:
    bars = _bars_4h(_C, [_S0], 100)
    bars.pop(2)
    with pytest.raises(BacktestBackendError, match="Missing execution bar"):
        _replay(tmp_path, [_signal(_S0, 8, 0.5)], bars=bars, days=(_S0,),
                cfg=CryptoPerpConfig(initial_capital=1000, missing_execution_bar_policy="raise"),
                rules=_perp_rules(fill_kind=model, fee_rate=0))


@pytest.mark.parametrize("missing", [False, True])
def test_nere3413_implicit_flat_in_sparse_batch(tmp_path: Path, missing: bool) -> None:
    other = "ETHUSDT.BINANCE"
    bars = _bars_4h(other, [_S0], 100)
    if missing:
        bars.pop(2)
    marks = pd.DataFrame([r for c in (_C, other) for r in _mark_4h(c, [_S0], lambda *_: (100,) * 3)])
    env, run, rec = _replay(
        tmp_path, [_signal(_S0, 4, 0.5), _signal(_S0, 8, 0.3, other)], marks=marks,
        bars=bars + _bars_4h(_C, [_S0], 100), specs={_C: {}, other: {}}, days=(_S0,),
        cfg=CryptoPerpConfig(initial_capital=1000), rules=_perp_rules(fill_kind="bar_close", fee_rate=0),
    )
    assert [(r["timestamp_utc"].hour, r["instrument_id"], r["side"], r["qty"]) for r in rec.fills.to_pylist()] == [
        (8, _C, "BUY", 5), (12, _C, "SELL", 5),
    ] + ([] if missing else [(12, other, "BUY", 3)])
    result = _import_perp_bars(env, run.record_dir)
    assert result.ok, result.error
    assert result.reconciliation_summary.coverage == (0.5 if missing else 1.0)
    assert result.reconciliation_summary.missing_reference_rows == int(missing)
    assert result.reconciliation_summary.status == ("incomplete" if missing else "ok")


@pytest.mark.parametrize("future_px", [90, 105])
def test_nere3413_gap_midnight_recovery_prefix(tmp_path: Path, future_px: int) -> None:
    def replay(days):
        bars = _bars_4h(_C, days, {_S0: 100, _S1: future_px})
        bars.pop(5)
        signals = [_signal(_S0, 16, 0.5), _signal(_S0, 20, -0.5)]
        if len(days) > 1:
            signals.append(_signal(_S1, 0, 0))
        env, run, rec = _replay(
            tmp_path / days[-1], signals, bars=bars, days=days,
            rules=_perp_rules(fill_kind="bar_close", fee_rate=0),
            cfg=CryptoPerpConfig(initial_capital=1000, missing_execution_bar_policy="hold"),
        )
        result = _import_perp_bars(env, run.record_dir)
        assert result.ok, result.error
        return rec

    prefix, full = replay((_S0,)), replay((_S0, _S1))
    assert prefix.fills.to_pylist() == full.fills.to_pylist()[:1]
    assert prefix.equity.to_pylist() == full.equity.to_pylist()[:1]
    assert full.fills["timestamp_utc"].to_pylist() == [_ts(f"{_S0}T20:00Z"), _ts(f"{_S1}T04:00Z")]
    assert full.fills["side"].to_pylist() == ["BUY", "SELL"] and full.fills["qty"].to_pylist() == [5, 5]
    assert full.daily_positions["qty"].to_pylist() == [5, 0]
    assert full.equity["equity"].to_pylist() == pytest.approx([1000, 1000 + 5 * (future_px - 100)])


@pytest.mark.parametrize("model", ["bar_open", "bar_close"])
@pytest.mark.parametrize("provisional", [90, 105])
def test_nere3413_legacy_incomplete_bars_and_forged_fills(tmp_path: Path, provisional: int, model: str) -> None:
    """Recreate a pre-filter snapshot with valid file digests and provisional rows."""
    from dataclasses import replace
    from tools.backtest_backends.snapshot import compute_stable_snapshot_sha256
    from tools.remote.manifest import compute_manifest_content_sha256, write_snapshot_manifest

    rules = _perp_rules(fill_kind=model, fee_rate=0)
    cfg = CryptoPerpConfig(initial_capital=1000)
    bars = _bars_4h(_C, [_S0], 100)
    marks = _mark_4h(_C, [_S0], lambda *_: (100,) * 3)
    for row in bars + marks:
        row["is_complete"] = True
    env, _, original = _replay(
        tmp_path, [_signal(_S0, 8, 0.5), _signal(_S0, 12, 0.2)], bars=bars, days=(_S0,),
        marks=pd.DataFrame(marks), cfg=cfg, rules=rules,
    )
    snap = env["snap"]
    files, tables = [], {}
    for entry in snap.manifest.files:
        path = snap.snapshot_dir / entry.relpath
        frame = pd.read_parquet(path)
        trade = entry.role == "bars"
        idx = 2 if trade else 5
        frame.loc[idx, "is_complete"] = False
        frame.loc[idx, "close" if trade else "mark_close"] = provisional
        frame.to_parquet(path, index=False)
        digest = sha256_file(path)
        files.append(replace(entry, sha256=digest, size_bytes=path.stat().st_size))
        tables[entry.table] = dict(snap.manifest.tables[entry.table], sha256=digest)
    draft = replace(snap.manifest, files=tuple(files), tables=tables)
    manifest = replace(draft, content_sha256=compute_manifest_content_sha256(draft))
    write_snapshot_manifest(snap.manifest_path, manifest)
    env["snap"] = replace(snap, manifest=manifest, manifest_sha256=compute_stable_snapshot_sha256(manifest))
    meta = dict(bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
                snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA)
    run = run_crypto_perp_backtest(
        record_dir=tmp_path / "filtered", snapshot_dir=env["snap"], signal_pack=env["signal_dir"],
        slot=env["slot"], contract_specs=env["specs"], rules=rules, config=cfg, **meta,
    )
    rec = read_execution_record(run.record_dir)
    assert [(f["timestamp_utc"].hour, f["qty"]) for f in rec.fills.to_pylist()] == [(16 if model == "bar_close" else 12, 2)]
    assert rec.equity["equity"].to_pylist() == [1000]
    result = _import_perp_bars(env, run.record_dir, model)
    assert result.ok, result.error
    assert result.reconciliation_summary.missing_reference_rows == 1
    forged = [(8, 100), (12, provisional)] if model == "bar_close" else [(8, 100)]
    for hour, price in forged:
        fills = original.fills.to_pandas()
        fills.loc[0, "timestamp_utc"] = _ts(f"{_S0}T{hour:02d}:00Z")
        fills.loc[0, "price"] = price
        bad = write_execution_record(
            tmp_path / f"bad-{hour}", fills=fills, daily_positions=original.daily_positions,
            equity=original.equity, costs=original.costs, cashflows=original.cashflows,
            backend_id=BackendId.CRYPTO_PERP_NATIVE, backend_version="0.1.0", **meta,
        )
        rejected = _import_perp_bars(env, bad, model)
        assert not rejected.ok and rejected.failed_check_id == ImportCheckId.FILL_OUTSIDE_BAR_RANGE.value


@pytest.mark.parametrize("model", ["bar_open", "bar_close"])
@pytest.mark.parametrize("delayed", [False, True])
def test_i5_marks_held_leg_through_execution_gap(tmp_path: Path, model: str, delayed: bool) -> None:
    other, price = "ETHUSDT.BINANCE", 100
    bars = [b for b in _bars_4h(_C, [_S0], price)
            if b["timestamp_utc"].hour not in ((8,) if delayed else (8, 12))]
    bars += _bars_4h(other, [_S0], price)
    marks = pd.DataFrame([r for c in (_C, other)
                          for r in _mark_4h(c, [_S0], lambda *_: (price,) * 3)])
    if delayed:
        # At noon, only the 08:00 mark is visible. The next trade open is not a close.
        bars[2].update(open=150, high=150)
        marks["available_at_utc"] = marks.end_utc
        marks.loc[1, ["mark_close", "mark_high"]] = 104
        marks.loc[2, ["mark_close", "mark_high"]] = 109
        marks.loc[2, "available_at_utc"] = _ts(f"{_S0}T16:00Z")
    env, run, rec = _replay(
        tmp_path, [_signal(_S0, 4, .5), _signal(_S0, 8, .3, other)],
        bars=bars, marks=marks, specs={_C: {}, other: {}}, days=(_S0,),
        cfg=CryptoPerpConfig(initial_capital=1000),
        rules=_perp_rules(fill_kind=model, fee_rate=0),
    )
    assert [(f["instrument_id"], f["qty"]) for f in rec.fills.to_pylist()] == [
        (_C, 5), (other, 3.06 if delayed else 3),
    ]
    result = _import_perp_bars(env, run.record_dir, model)
    assert result.ok, result.error
    assert result.reconciliation_summary.missing_reference_rows == 1
    assert run.diagnostics["missing_execution_bar_events"] == 1
    table = result.reconciliation_table
    assert pd.isna(table.loc[table.instrument_id == _C, "price"].iloc[-1])
    row = table.loc[table.instrument_id == other].iloc[0]
    assert (row.price, row.equity, row.actual_weight) == pytest.approx((100, 1020 if delayed else 1000, .3))


@pytest.mark.parametrize("closing_mark,next_open", [(100, 120), (104, 98)])
def test_i5_midnight_recovery_prefix_uses_previous_session_mark(
    tmp_path: Path, closing_mark: int, next_open: int,
) -> None:
    other, days = "ETHUSDT.BINANCE", [_S0, _S1]
    bars = [b for b in _bars_4h(_C, days, 100)
            if b["timestamp_utc"] != _ts(f"{_S0}T20:00Z")]
    bars += _bars_4h(other, days, 100)
    marks = pd.DataFrame([r for c in (_C, other)
                          for r in _mark_4h(c, days, lambda *_: (100,) * 3)])
    marks = marks[["instrument_id", "timestamp_utc", "mark_close"]].copy()
    midnight = (marks.instrument_id == _C) & (marks.timestamp_utc == _ts(f"{_S1}T00:00Z"))
    marks.loc[midnight, "mark_close"] = next_open
    if closing_mark != 100:
        # The last point belongs to day D but becomes visible exactly at its close.
        last = (marks.instrument_id == _C) & (marks.timestamp_utc == _ts(f"{_S0}T20:00Z"))
        marks["available_at_utc"] = marks.timestamp_utc
        marks.loc[last, "available_at_utc"] = _ts(f"{_S1}T00:00Z")
        marks.loc[last, "mark_close"] = closing_mark
    env, run, rec = _replay(
        tmp_path, [_signal(_S0, 16, .5), _signal(_S0, 20, .3, other)],
        bars=bars, marks=marks, specs={_C: {}, other: {}}, days=tuple(days),
        cfg=CryptoPerpConfig(initial_capital=1000),
        rules=_perp_rules(fill_kind="bar_close", fee_rate=0),
    )
    expected = 1000 + 5 * (closing_mark - 100)
    assert rec.equity["equity"].to_pylist()[0] == pytest.approx(expected)
    result = _import_perp_bars(env, run.record_dir)
    assert result.ok, result.error
    assert result.reconciliation_summary.missing_reference_rows == 1
    row = result.reconciliation_table.loc[lambda table: table.instrument_id == other].iloc[0]
    assert (row.equity, row.actual_weight) == pytest.approx((expected, .3))


@pytest.mark.parametrize("case,mode,leverage,signals,expected,equity", [
    ("late_pre_open", "isolated", 1, [(8, 1.)], [("BUY", 10.)], 1000.),
    ("late_pre_open", "cross", 8, [(8, 1.)], [("BUY", 80.)], 1000.),
    ("late_pre_add_range", "isolated", 1, [(0, .083), (8, .99)], [("BUY", 1.), ("BUY", 9.)], 1020.),
    ("overlap_safe", "isolated", 1, [(8, 1.)], [("BUY", 10.)], 1000.),
    ("overlap_breach", "isolated", 1, [(8, 1.)], [("BUY", 10.), ("SELL", 10.)], 900.),
    ("funding", "isolated", 1, [(8, 1.)], [("BUY", 10.), ("SELL", 10.)], 935.),
    ("funding", "cross", 8, [(8, 1.)], [("BUY", 80.), ("SELL", 80.)], 320.),
])
def test_delayed_mark_exposure(tmp_path, case, mode, leverage, signals, expected, equity):
    bars = _bars_4h(_C, [_S0], 100.)
    marks = _mark_4h(_C, [_S0], lambda *_: (100.,) * 3)
    late = _ts(f"{_S0}T09:00:00Z")
    funding = None
    if case == "late_pre_add_range":
        bars[0].update(open=80., low=80., high=80., close=80.)
        marks[0].update(mark_open=80., mark_high=80., mark_low=80., mark_close=80.)
        marks[1].update(mark_low=80., available_at_utc=late)
    elif case == "late_pre_open":
        del marks[1]
        marks[0].update(mark_low=80., mark_close=80., available_at_utc=late)
    elif case.startswith("overlap"):
        marks[1].update(mark_low=70., mark_close=80. if case == "overlap_breach" else 100.,
                        end_utc=_ts(f"{_S0}T10:00:00Z"))
    else:
        late = _ts(f"{_S0}T13:00:00Z")
        marks[1].update(mark_high=120., mark_close=120., available_at_utc=late)
        funding = pd.DataFrame([dict(instrument_id=_C, timestamp_utc=late, funding_rate=.06 if leverage == 1 else .08)])
    for row in marks:
        row.setdefault("available_at_utc", row["end_utc"])
    env, run, rec = _replay(
        tmp_path, [_signal(_S0, h, w) for h, w in signals], days=(_S0,), bars=bars,
        marks=pd.DataFrame(marks), funding=funding, rules=_perp_rules(fill_kind="bar_open", fee_rate=0, settlement_hours=[1]),
        cfg=CryptoPerpConfig(initial_capital=1000, margin_mode=mode, leverage=leverage),
    )

    def verify(path):
        return import_execution_record(
            path, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"], slot=env["slot"],
            market_db=env["db_path"], data_bindings=env["bindings"],
            options=ImportVerificationOptions(
                initial_capital=1000, leverage=leverage, fill_model="bar_open", valuation_price_source="mark_price",
                margin_mode=mode, margin_rates={_C: .1}, maintenance_margin_rates={_C: .05},
                allow_close_liquidation=True, liquidation_fee_rate=.005, funding_settlement_hours=[1],
            ),
        )

    fills = rec.fills.to_pylist()
    if case.startswith("late_pre"):
        # Replay the balanced legacy record independently of the engine's decision.
        buys = [f for f in fills if f["side"] == "BUY"]
        qty = sum(f["qty"] for f in buys)
        px = 80. if case == "late_pre_open" else 100.
        fee = .005 * qty * px
        pnl = sum(f["qty"] * (px - f["price"]) for f in buys) - fee
        legacy = write_execution_record(
            tmp_path / "legacy",
            fills=pa.Table.from_pylist(buys + [dict(buys[0], fill_id="liq-close-000003", fill_kind="liquidation_close",
                                                    timestamp_utc=late, side="SELL", qty=qty, price=px)], schema=rec.fills.schema),
            daily_positions=pa.Table.from_pylist([dict(rec.daily_positions.to_pylist()[0], qty=0.)], schema=rec.daily_positions.schema),
            equity=pa.Table.from_pylist([dict(rec.equity.to_pylist()[0], equity=1000 + pnl, pnl=pnl)], schema=rec.equity.schema),
            costs=rec.costs, cashflows=pa.Table.from_pylist([dict(
                cashflow_id="cf-liq-000001", timestamp_utc=late, session_date=_S0, instrument_id=_C, venue="BINANCE",
                kind="liquidation", amount=-fee, currency="USDT", fx_rate_to_base=1.,
            )], schema=TABLE_SCHEMAS["cashflows"]),
            bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
            snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.CRYPTO_PERP_NATIVE,
            backend_version="0.1.0", backend_config_sha256=_CFG_SHA,
        )
        bad = verify(legacy)
        assert not bad.ok and bad.failed_check_id == ImportCheckId.EQUITY_MISMATCH.value, (bad.error, fills, pnl)
        assert "liquidation" in bad.error.lower()
    assert [(f["side"], f["qty"]) for f in fills] == expected
    assert rec.daily_positions["qty"].to_pylist() == [sum(q if side == "BUY" else -q for side, q in expected)]
    assert rec.equity["equity"].to_pylist() == pytest.approx([equity])
    assert run.diagnostics["liquidation_count"] == int(expected[-1][0] == "SELL")
    if case == "funding":
        assert rec.cashflows["amount"].to_pylist() == pytest.approx([-60., -5.] if leverage == 1 else [-640., -40.])
        assert (fills[-1]["timestamp_utc"], fills[-1]["price"]) == (late, 100.)
    if case == "overlap_breach":
        assert fills[-1]["price"] == 80.
    result = verify(run.record_dir)
    assert result.ok, result.error


@pytest.mark.parametrize("future", [None, 100., 1.])
def test_delayed_mark_cross_prefix(tmp_path, future):
    alt = "ETHUSDT.BINANCE"
    days = [_S0] if future is None else [_S0, _S1]
    marks = _mark_4h(_C, days, lambda s, h: (100. if s == _S0 else future,) * 3)
    del marks[1]
    t = _ts(f"{_S0}T09:00:00Z")
    marks[0].update(mark_low=50., mark_close=50., available_at_utc=t)
    marks.extend(_mark_4h(alt, days, lambda *_: (100.,) * 3))
    for row in marks:
        row.setdefault("available_at_utc", row["end_utc"])
    env, run, rec = _replay(
        tmp_path, [_signal(_S0, 8, .5, c) for c in (_C, alt)], days=tuple(days),
        bars=_bars_4h(_C, days, 100.) + _bars_4h(alt, days, 100.), specs={c: {"qty_step": 1.} for c in (_C, alt)},
        marks=pd.DataFrame(marks), funding=pd.DataFrame([dict(instrument_id=alt, timestamp_utc=t, funding_rate=.01)]),
        rules=_perp_rules(fee_rate=0, settlement_hours=[1]), cfg=CryptoPerpConfig(initial_capital=1000, margin_mode="cross", leverage=8),
    )
    assert rec.equity["equity"][0].as_py() == 960.
    assert [(r["instrument_id"], r["qty"]) for r in rec.daily_positions.to_pylist() if r["session_date"] == _S0] == [(_C, 40.), (alt, 40.)]
    assert [(r["kind"], r["amount"]) for r in rec.cashflows.to_pylist() if r["session_date"] == _S0] == [("funding", -40.)]
    assert run.diagnostics["liquidation_count"] == (2 if future == 1. else 0)
    result = import_execution_record(
        run.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"], slot=env["slot"],
        market_db=env["db_path"], data_bindings=env["bindings"],
        options=ImportVerificationOptions(
            initial_capital=1000, leverage=8, fill_model="bar_open", valuation_price_source="mark_price",
            margin_mode="cross", maintenance_margin_rates={_C: .05, alt: .05},
            allow_close_liquidation=True, liquidation_fee_rate=.005, funding_settlement_hours=[1],
        ),
    )
    assert result.ok, result.error


@pytest.mark.parametrize("point,rate,equity", [(99., .06, 9925.65), (90., None, 9900.0)])
def test_midnight_point_mark_liquidates_after_bar_close_entry(tmp_path, point, rate, equity):
    t = _ts(f"{_S1}T00:00:00Z")
    marks = pd.DataFrame(_mark_4h(_C, [_S0, _S1], lambda *_: (100.,) * 3))
    marks.loc[marks["timestamp_utc"] == t, "mark_close"] = point
    marks = marks[["instrument_id", "timestamp_utc", "mark_close"]]
    funding = None if rate is None else pd.DataFrame([dict(instrument_id=_C, timestamp_utc=t, funding_rate=rate)])
    env, run, rec = _replay(
        tmp_path, [_signal(_S0, 20, .1)], marks=marks, funding=funding,
        rules=_perp_rules(fill_kind="bar_close", fee_rate=0, settlement_hours=[8]),
        cfg=CryptoPerpConfig(initial_capital=10000, margin_mode="isolated"),
    )
    assert rec.metadata.liquidation_accounting == "isolated_insurance_cap_v1"
    assert rec.fills["timestamp_utc"].to_pylist() == [t, t]
    assert rec.fills["price"].to_pylist() == [100., point]
    assert rec.equity["equity"].to_pylist() == pytest.approx([10000., equity])
    assert rec.cashflows["amount"].to_pylist() == pytest.approx([-4.5, 4.5] if rate is None else [-59.4, -4.95])
    assert rec.cashflows["kind"].to_pylist() == (["liquidation", "insurance_fund"] if rate is None else ["funding", "liquidation"])
    kwargs = dict(
        signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=10000, fill_model="bar_close", valuation_price_source="mark_price",
            allow_close_liquidation=True, margin_mode="isolated", margin_rates={_C: .1},
            maintenance_margin_rates={_C: .05}, liquidation_fee_rate=.005,
            carry_model_kind="none" if rate is None else "funding_rate", funding_settlement_hours=[8],
        ),
    )
    result = import_execution_record(run.record_dir, **kwargs)
    assert result.ok, result.error
    assert result.fill_session_dates == {"f-000001": _S0, "liq-close-000002": _S1}
    if rate is not None:
        # The old engine waited until 04:00 and closed at 100. All five tables balance.
        fills, flows, daily = rec.fills.to_pylist(), rec.cashflows.to_pylist(), rec.equity.to_pylist()
        later = t + pd.Timedelta(hours=4)
        fills[-1].update(timestamp_utc=later, price=100.)
        flows[-1].update(timestamp_utc=later, amount=-5.)
        daily[-1].update(equity=9935.60, pnl=-64.40)
        delayed = write_execution_record(
            tmp_path / "delayed", fills=pa.Table.from_pylist(fills, schema=rec.fills.schema),
            costs=rec.costs, daily_positions=rec.daily_positions,
            cashflows=pa.Table.from_pylist(flows, schema=rec.cashflows.schema),
            equity=pa.Table.from_pylist(daily, schema=rec.equity.schema),
            bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
            snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.CRYPTO_PERP_NATIVE,
            backend_version="0.1.0", backend_config_sha256=_CFG_SHA,
        )
        bad = import_execution_record(delayed, **kwargs)
        assert not bad.ok and "Missing required isolated liquidation" in bad.error, bad.error


@pytest.mark.parametrize("price_eps,accepted", [(1e-5, True), (1e-8, False)])
def test_mark_liquidation_import_honors_price_eps(tmp_path, price_eps, accepted):
    bars = _bars_4h(_C, [_S0], 100.)
    if not accepted:
        # Match the trade close exactly so only the ledger can catch the mark mismatch.
        bars[2].update(low=80., close=80. + 1e-7)
    marks = pd.DataFrame(_mark_4h(_C, [_S0], lambda _, h: ((80. if h == 8 else 100.),) * 3))
    env, _, rec = _replay(
        tmp_path, [_signal(_S0, 8, 1.)], days=(_S0,), marks=marks, bars=bars,
        rules=_perp_rules(fill_kind="bar_open", fee_rate=0),
        cfg=CryptoPerpConfig(initial_capital=1000, margin_mode="isolated", liquidation_fee_rate=0.),
    )
    rows = rec.fills.to_pylist()
    rows[-1]["price"] += 1e-7
    path = write_execution_record(
        tmp_path / "rounded", fills=pa.Table.from_pylist(rows, schema=rec.fills.schema),
        costs=rec.costs, cashflows=rec.cashflows, daily_positions=rec.daily_positions, equity=rec.equity,
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.CRYPTO_PERP_NATIVE,
        backend_version="0.1.0", backend_config_sha256=_CFG_SHA,
    )
    result = import_execution_record(
        path, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(initial_capital=1000, fill_model="bar_open",
            valuation_price_source="mark_price", allow_close_liquidation=True, margin_mode="isolated",
            margin_rates={_C: .1}, maintenance_margin_rates={_C: .05}, liquidation_fee_rate=0.,
            price_eps=price_eps, equity_atol=1e-5),
    )
    assert result.ok is accepted, result.error
    if not accepted:
        assert result.failed_check_id == ImportCheckId.EQUITY_MISMATCH.value
        assert "no matching exposure-valid close" in result.error


@pytest.mark.parametrize("minimum,event", [
    ({"min_qty": 2}, "below_min_qty_events"),
    ({"min_notional": 200}, "below_min_notional_events"),
])
def test_nere3424_clipped_add_preserves_position(tmp_path, minimum, event):
    # At 10x, 990 supports 99 contracts. Target 98, then 110, then a legal reduction.
    _, run, rec = _replay(
        tmp_path, [_signal(_S0, 0, .99), _signal(_S0, 4, 1.12), _signal(_S1, 0, .97)],
        specs={_C: {"qty_step": 1, **minimum}}, cfg=CryptoPerpConfig(initial_capital=990, leverage=10),
    )
    assert run.diagnostics["margin_clipped_events"] == 1
    assert run.diagnostics[event] == 1
    assert rec.daily_positions["qty"].to_pylist() == [98, 96]
    assert [(f["side"], f["qty"]) for f in rec.fills.to_pylist()] == [("BUY", 98), ("SELL", 2)]
    assert rec.equity["equity"].to_pylist() == [990, 990]


@pytest.mark.parametrize("target,depth,expected,rejected", [
    (.2, 1, 10, True), (.2, 2, 12, False), (-.2, 11, 10, True), (0, 9, 0, False),
    (-.2, 12, -2, False), (-.2, 10, 0, False), (.05, 1, 10, True),
])
def test_nere3424_partial_l2_threshold(tmp_path, target, depth, expected, rejected):
    # Price and contract multiplier offset each other. One lot is worth 100.
    buying = target > .1
    depths = [(0, 10), (4, depth)]
    signals = [_signal(_S0, 0, .1), _signal(_S0, 4, target)]
    if target == 0:
        # The first partial close leaves one lot below the minimum. It must still be closable.
        depths.append((8, 1))
        signals.append(_signal(_S0, 8, 0))
    book = pd.DataFrame([
        dict(instrument_id=_C, timestamp_utc=_ts(f"{_S0}T{hour:02d}:00:00Z"), sequence=i,
             bid_prices=[49 if hour == 0 or buying else 50], ask_prices=[50 if hour == 0 or buying else 51],
             bid_sizes=[size], ask_sizes=[size])
        for i, (hour, size) in enumerate(depths, 1)
    ])
    _, run, rec = _replay(
        tmp_path, signals, l2=book, days=(_S0,),
        bars=_bars_4h(_C, [_S0], 50), marks=pd.DataFrame(_mark_4h(_C, [_S0], lambda *_: (50,) * 3)),
        specs={_C: {"qty_step": 1, "multiplier": 2, "min_notional": 200}},
        rules=_perp_rules(fill_kind="l2_orderbook", fee_rate=0),
    )
    assert run.diagnostics["below_min_notional_events"] == int(rejected)
    assert rec.daily_positions["qty"].to_pylist() == [expected]
    assert rec.fills["qty"].to_pylist() == ([10] if rejected else [size for _, size in depths])
    assert rec.equity["equity"].to_pylist() == [10_000]


@pytest.mark.parametrize("policy", [None, "hold", "raise"])
def test_nere3424_missing_bar_cli(tmp_path, monkeypatch, capsys, policy):
    bars = _bars_4h(_C, [_S0], 100)
    bars.pop(2)
    env = _build_crypto_env(
        tmp_path / "db", bars_rows=bars, signal_rows=[_signal(_S0, 0, .5), _signal(_S0, 8, 0)],
        specs={_C: {"qty_step": 1}}, mark_df=pd.DataFrame(_mark_4h(_C, [_S0], lambda *_: (100,) * 3)),
        write_aux_to_db=True, end=_S0,
    )
    monkeypatch.setattr(bt_handler, "binding_contract", lambda **kw: env["bindings"])
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *a, **kw: env["slot"])
    cfg = tmp_path / "bt.json"
    bt = {"initial_capital": 1000}
    if policy:
        bt["futures_execution"] = {"execution_mode": "nominal_weight", "missing_execution_bar_policy": "raise"}
        bt["top_k_strategy"] = {"futures_execution": {
            "execution_mode": "futures_contract", "missing_execution_bar_policy": policy,
        }}
    cfg.write_text(json.dumps({"backtest": bt}))
    rc = harness_cli.main(["backtest", "--bundle", str(env["signal_dir"]), "--backend", "crypto_perp_native",
                           "--config", str(cfg), "--output-root", str(tmp_path / "out")])
    data = json.loads(capsys.readouterr().out)
    if policy == "raise":
        assert rc == 2 and "Missing execution bar" in data["error"]["message"]
    else:
        assert rc == 0, data.get("error")
        record = next(a["path"] for a in data["artifacts"] if a["artifact_type"] == "execution_record")
        assert read_execution_record(record).daily_positions["qty"].to_pylist() == [5]


@pytest.mark.parametrize("overrides,second_rule,conflict", [
    ({}, {"margin_rate": .2}, None),
    ({"margin_rate": .1, "maintenance_margin_rate": .05}, {}, None),
    ({"margin_rate": .2}, {}, "margin_rate"),
    ({"maintenance_margin_rate": .02}, {}, "maintenance_margin_rate"),
    ({"margin_rate": .1}, {"margin_rate": .2}, "margin_rate"),
    ({"maintenance_margin_rate": .05}, {"maintenance_margin_rate": .02}, "maintenance_margin_rate"),
])
def test_nere3424_perp_rule_margins(tmp_path, monkeypatch, capsys, overrides, second_rule, conflict):
    other = "ETHUSDT.BINANCE"
    cids = (_C, other)
    env = _build_crypto_env(
        tmp_path / "db", bars_rows=[b for c in cids for b in _bars_4h(c, [_S0], 100)],
        signal_rows=[_signal(_S0, 0, .1, c) for c in cids], specs={c: {"qty_step": 1} for c in cids},
        mark_df=pd.DataFrame([r for c in cids for r in _mark_4h(c, [_S0], lambda *_: (100,) * 3)]),
        write_aux_to_db=True, end=_S0,
    )
    monkeypatch.setattr(bt_handler, "binding_contract", lambda **kw: env["bindings"])
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *a, **kw: env["slot"])
    rules = _perp_rule_data(fee_rate=0)
    rules["carry_model"] = {"kind": "none"}
    if second_rule:
        rules["contracts"][other] = {"instrument_kind": "linear_perp", **second_rule}
    path = tmp_path / "rules.json"
    path.write_text(json.dumps(rules))
    cfg = tmp_path / "bt.json"
    cfg.write_text(json.dumps({"backtest": {
        "rules_path": str(path), "top_k_strategy": overrides,
        "futures_execution": {"execution_mode": "futures_contract", "lot_rounding": "floor",
                              "insufficient_margin_policy": "clip", "liquidation_policy": "liquidate"},
    }}))
    args = ["backtest", "--bundle", str(env["signal_dir"]), "--config", str(cfg),
            "--output-root", str(tmp_path / "out")]
    runs = ("dry", "first") if conflict else ("dry", "first", "repeat")
    for run_id in runs:
        flags = ["--dry-run"] if run_id == "dry" else []
        rc = harness_cli.main([*args, "--run-id", run_id, *flags])
        data = json.loads(capsys.readouterr().out)
        if conflict:
            assert rc == 2 and not data["ok"] and f"futures_execution.{conflict}" in data["error"]["message"]
            assert (other if second_rule else _C) in data["error"]["message"]
        elif run_id == "dry":
            assert rc == 0 and data["ok"] and data["command"]["mode"] == "dry-run"
        else:
            assert rc == 0, data.get("error")
            assert data["metrics"]["reused"] is (run_id == "repeat")
            if run_id == "first":
                key = data["metrics"]["run_key"]
            else:
                assert data["metrics"]["run_key"] == key


@pytest.mark.parametrize("field,value", [("margin_rate", .2), ("maintenance_margin_rate", .02)])
def test_nere3424_dry_run_rejects_rule_margin_conflict(tmp_path, monkeypatch, capsys, field, value):
    env = _build_crypto_env(
        tmp_path / "db", bars_rows=_bars_4h(_C, [_S0], 100),
        signal_rows=[_signal(_S0, 0, .1)], specs={_C: {"qty_step": 1}},
        mark_df=pd.DataFrame(_mark_4h(_C, [_S0], lambda *_: (100,) * 3)),
        write_aux_to_db=True, end=_S0,
    )
    monkeypatch.setattr(bt_handler, "binding_contract", lambda **kw: env["bindings"])
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *a, **kw: env["slot"])
    rules, cfg = tmp_path / "rules.json", tmp_path / "config.json"
    rules.write_text(json.dumps({**_perp_rule_data(fee_rate=0), "carry_model": {"kind": "none"}}))
    cfg.write_text(json.dumps({"backtest": {"rules_path": str(rules), "futures_execution": {field: value}}}))
    rc = harness_cli.main([
        "backtest", "--backend", "crypto_perp_native", "--bundle", str(env["signal_dir"]),
        "--config", str(cfg), "--output-root", str(tmp_path / "out"), "--dry-run",
    ])
    data = json.loads(capsys.readouterr().out)
    assert rc == 2 and not data["ok"] and f"futures_execution.{field}" in data["error"]["message"]


@pytest.mark.parametrize("mode", ["isolated", "cross"])
@pytest.mark.parametrize("slip,mark", [(.001, 100.), (0., 99.5)])
def test_rollover_funding_liquidates_despite_slip_or_basis(tmp_path, mode, slip, mark):
    t = _ts(f"{_S1}T00:00:00Z")
    marks = _mark_4h(_C, [_S0, _S1], lambda s, h: (mark if s == _S0 else 120.,) * 3)
    env, run, rec = _replay(
        tmp_path, [_signal(_S0, 20, 1.)], marks=pd.DataFrame(marks),
        funding=pd.DataFrame([dict(instrument_id=_C, timestamp_utc=t, funding_rate=.12)]),
        cfg=CryptoPerpConfig(initial_capital=1000, margin_mode=mode, leverage=10, slippage_rate=slip),
        rules=_perp_rules(fill_kind="bar_close", fee_rate=0, settlement_hours=[8]),
    )
    assert run.diagnostics["liquidation_count"] == 1
    assert rec.fills["fill_kind"].to_pylist() == ["regular", "liquidation_close"]
    assert rec.fills["timestamp_utc"].to_pylist() == [t, t]
    assert rec.fills["price"].to_pylist() == [100 * (1 + slip), mark]
    result = import_execution_record(
        run.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"], slot=env["slot"],
        market_db=env["db_path"], data_bindings=env["bindings"],
        options=ImportVerificationOptions(
            initial_capital=1000, leverage=10, fill_model="bar_close", valuation_price_source="mark_price",
            allow_close_liquidation=True, margin_mode=mode, margin_rates={_C: .1},
            maintenance_margin_rates={_C: .05}, liquidation_fee_rate=.005, carry_model_kind="funding_rate",
            funding_settlement_hours=[8], slippage_rate=slip,
        ),
    )
    assert result.ok, result.error


@pytest.mark.parametrize("first,mid,wrong,side,qty", [
    (.5, .5, 0., "SELL", 5),
    (0., .5, .9, "BUY", 9),
    (.5, .7, .4, "SELL", 1),
    (.5, .7, .9, "BUY", 4),
])
def test_missing_close_cannot_override_prior_batch(tmp_path, first, mid, wrong, side, qty):
    def play(name, weight):
        bars = _bars_4h(_C, [_S0], 100)
        bars.pop(2)
        signals = [_signal(_S0, 0, first), _signal(_S0, 4, weight), _signal(_S0, 8, 0.)]
        return _replay(
            tmp_path / name, signals, bars=bars, days=(_S0,), cfg=CryptoPerpConfig(initial_capital=1000),
            rules=_perp_rules(fill_kind="bar_close", fee_rate=0),
        )

    env, run, rec = play("good", mid)
    assert rec.daily_positions["qty"].to_pylist() == [mid * 10]
    result = _import_perp_bars(env, run.record_dir)
    assert result.ok, result.error
    _, _, old = play("old", wrong)
    fill = old.fills.to_pylist()[-1]
    assert (fill["timestamp_utc"].hour, fill["side"], fill["qty"]) == (8, side, qty)
    bad = write_execution_record(
        tmp_path / "wrong", fills=old.fills, daily_positions=old.daily_positions,
        equity=old.equity, costs=old.costs, cashflows=old.cashflows,
        backend_id=BackendId.CRYPTO_PERP_NATIVE, backend_version="0.1.0",
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
    )
    rejected = _import_perp_bars(env, bad)
    assert not rejected.ok and "signal batch" in rejected.error


@pytest.mark.parametrize("model,source", [
    ("bar_open", "mark_price"), ("bar_close", "mark_price"), ("bar_close", "bar_close"),
])
def test_fractional_position_preserves_next_batch_size(tmp_path, model, source):
    env, run, rec = _replay(
        tmp_path, [_signal(_S0, h, w) for h, w in [(0, .3), (4, .9), (8, 1.)]],
        bars=_bars_4h(_C, [_S0], 1000.),
        marks=pd.DataFrame(_mark_4h(_C, [_S0], lambda *_: (1000.,) * 3)),
        specs={_C: {"qty_step": .1}}, days=(_S0,),
        rules=_perp_rules(fill_kind=model, fee_rate=0),
        cfg=CryptoPerpConfig(initial_capital=1000),
    )
    assert rec.fills["qty"].to_pylist() == [.3, .6, .1]
    result = _import_perp_bars(env, run.record_dir, model, source)
    assert result.ok, result.error


@pytest.mark.parametrize("delayed,expected", [(False, 3.), (True, 3.06)])
def test_held_perp_gap_allows_other_contract_fill_with_close_mtm(tmp_path, delayed, expected):
    other = "ETHUSDT.BINANCE"
    bars = _bars_4h(_C, [_S0], 100.)
    bars.pop(1)
    marks = pd.DataFrame([
        row for cid in (_C, other)
        for row in _mark_4h(cid, [_S0], lambda *_: (100.,) * 3)
    ])
    if delayed:
        # At 08:00 the 04:00 close is visible, but the 08:00 close is not.
        marks["available_at_utc"] = marks.end_utc
        marks.loc[0, ["mark_high", "mark_close"]] = 104.
        marks.loc[1, "available_at_utc"] = _ts(f"{_S0}T12:00Z")
    env, run, rec = _replay(
        tmp_path, [_signal(_S0, 0, .5), _signal(_S0, 4, 0.), _signal(_S0, 4, .3, other)],
        bars=bars + _bars_4h(other, [_S0], 100.), marks=marks,
        specs={_C: {}, other: {}}, days=(_S0,),
        cfg=CryptoPerpConfig(initial_capital=1000),
        rules=_perp_rules(fill_kind="bar_close", fee_rate=0),
    )
    assert dict(zip(rec.daily_positions["instrument_id"].to_pylist(),
                    rec.daily_positions["qty"].to_pylist())) == {_C: 5., other: expected}
    result = import_execution_record(
        run.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=1000, fill_model="bar_close", valuation_price_source="bar_close"),
    )
    assert result.ok, result.error


@pytest.fixture(scope="module")
def _nere3549_crypto_env(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("nere3549_specs")
    bars = _bars_4h(_C, [_S0], 100.0)
    marks = pd.DataFrame(_mark_4h(_C, [_S0], lambda *_a: (100.0,) * 3))
    return _build_crypto_env(
        root, bars_rows=bars, signal_rows=[_signal(_S0, 0, 0.1)],
        specs={_C: {"qty_step": 1.0}}, mark_df=marks, start=_S0, end=_S0,
    )


@pytest.mark.parametrize(
    "case",
    [
        "mult_zero", "mult_false", "mult_neg", "mult_nan", "mult_inf",
        "contract_mult_zero", "rule_point_value_zero",
        "qty_step_zero", "qty_step_false", "qty_step_neg",
        "min_qty_zero", "min_qty_false",
        "lot_size_zero", "lot_size_false", "lot_size_conflict",
        "min_notional_neg", "min_notional_false",
    ],
)
def test_nere3549_init_instruments_rejects_zero_and_invalid_spec_values(
    tmp_path: Path, _nere3549_crypto_env: dict[str, Any], case: str
) -> None:
    """NERE-3549 (#9): _init_instruments_and_venues fails closed on 0.0/False/negative/NaN/inf/conflicting spec fields."""
    from tools.backtest_backends._contract_specs import _SPEC_UNSET, ContractSpecRecord

    env = _nere3549_crypto_env
    base_kw: dict[str, Any] = dict(
        multiplier=1.0, qty_step=1.0, min_qty=1.0, min_notional=0.0,
        instrument_kind="linear_perp", venue="BINANCE", settlement_currency="USDT", pnl_model="linear",
    )
    rules: Any = _perp_rules(fee_rate=0.0)
    if case == "mult_zero":
        spec: Any = ContractSpecRecord(_C, **{**base_kw, "multiplier": 0.0})
    elif case == "mult_false":
        spec = ContractSpecRecord(_C, **{**base_kw, "multiplier": False})
    elif case == "mult_neg":
        spec = ContractSpecRecord(_C, **{**base_kw, "multiplier": -1.0})
    elif case == "mult_nan":
        spec = ContractSpecRecord(_C, **{**base_kw, "multiplier": float("nan")})
    elif case == "mult_inf":
        spec = ContractSpecRecord(_C, **{**base_kw, "multiplier": float("inf")})
    elif case == "contract_mult_zero":
        spec = SimpleNamespace(
            multiplier=None, contract_multiplier=0.0, qty_step=1.0, min_qty=1.0, min_notional=0.0,
            instrument_kind="linear_perp", venue="BINANCE", settlement_currency="USDT", pnl_model="linear",
        )
    elif case == "rule_point_value_zero":
        spec = ContractSpecRecord(_C, **{**base_kw, "multiplier": None})
        orig_rules = rules
        rules = SimpleNamespace(
            defaults=orig_rules.defaults, contracts=orig_rules.contracts,
            carry_model=orig_rules.carry_model, margin_model=orig_rules.margin_model,
            price_limit_model=orig_rules.price_limit_model, fill_model=orig_rules.fill_model,
            fee_model=orig_rules.fee_model,
            resolve=lambda cid, **_kw: SimpleNamespace(
                qty_step=1.0, min_qty=1.0, min_notional=0.0, margin_rate=0.1,
                maintenance_margin_rate=0.05, point_value=0.0,
            ),
        )
    elif case == "qty_step_zero":
        spec = ContractSpecRecord(_C, **{**base_kw, "qty_step": 0.0})
        assert spec.lot_size is None and spec.lot_size is not _SPEC_UNSET
    elif case == "qty_step_false":
        spec = ContractSpecRecord(_C, **{**base_kw, "qty_step": False})
    elif case == "qty_step_neg":
        spec = ContractSpecRecord(_C, **{**base_kw, "qty_step": -0.5})
    elif case == "min_qty_zero":
        spec = ContractSpecRecord(_C, **{**base_kw, "min_qty": 0.0})
    elif case == "min_qty_false":
        spec = ContractSpecRecord(_C, **{**base_kw, "min_qty": False})
    elif case == "lot_size_zero":
        spec = ContractSpecRecord(_C, **{**{k: v for k, v in base_kw.items() if k != "qty_step"}, "lot_size": 0})
    elif case == "lot_size_false":
        spec = ContractSpecRecord(_C, **{**{k: v for k, v in base_kw.items() if k != "qty_step"}, "lot_size": False})
    elif case == "lot_size_conflict":
        spec = SimpleNamespace(
            multiplier=1.0, lot_size=2, qty_step=0.5, min_qty=0.5, min_notional=0.0,
            instrument_kind="linear_perp", venue="BINANCE", settlement_currency="USDT", pnl_model="linear",
        )
    elif case == "min_notional_neg":
        spec = ContractSpecRecord(_C, **{**base_kw, "min_notional": -1.0})
    else:
        spec = ContractSpecRecord(_C, **{**base_kw, "min_notional": False})

    with pytest.raises(BacktestBackendError):
        run_crypto_perp_backtest(
            record_dir=tmp_path / case / "rec", snapshot_dir=env["snap"], signal_pack=env["signal_dir"],
            slot=env["slot"], contract_specs={_C: spec}, rules=rules,
            config=CryptoPerpConfig(initial_capital=10_000.0),
            bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
            snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
        )


@pytest.mark.parametrize("via_slot", [False, True])
def test_nere3549_fractional_instrument_spec(tmp_path: Path, via_slot: bool) -> None:
    """NERE-3549 R1 P1-1: fractional-step InstrumentSpec succeeds via explicit contract_specs and slot fallback."""
    env = _build_crypto_env(
        tmp_path / "inputs", bars_rows=_bars_4h(_C, [_S0], 100.0),
        signal_rows=[_signal(_S0, 0, 0.1)], specs={_C: {"qty_step": 0.1}},
        mark_df=pd.DataFrame(_mark_4h(_C, [_S0], lambda *_: (100.0,) * 3)),
        start=_S0, end=_S0,
    )
    spec = env["slot"].universe.instrument_spec(_C)
    result = run_crypto_perp_backtest(
        record_dir=tmp_path / "record", snapshot_dir=env["snap"],
        signal_pack=env["signal_dir"], slot=env["slot"],
        contract_specs={} if via_slot else {_C: spec}, rules=_perp_rules(fee_rate=0.0),
        config=CryptoPerpConfig(initial_capital=10_000.0),
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
    )
    assert read_execution_record(result.record_dir) is not None


@pytest.mark.parametrize("case", ["c1_free_margin_intact", "c2_full_cap_bankrupt", "c3_healthy_leg_survives"])
def test_nere3597_c1_c2_c3_isolated_insurance_cap_and_bankruptcy_boundary(tmp_path: Path, case: str) -> None:
    """NERE-3597 C1/C2/C3 (I6): isolated cap protects free margin, marks full-cap wipeout bankrupted, and preserves healthy legs."""
    alt = "ALTUSDT.BINANCE"
    days = [_S0, _S1]
    if case == "c3_healthy_leg_survives":
        # init_cap=150, margin_basis: Leg A (_C) takes 100 iso_margin (10@100), Leg B (alt) takes 50 iso_margin (50@10) -> free_margin=0.
        bars = _bars_4h(_C, days, 100.0) + _bars_4h(alt, days, 10.0)
        marks = pd.DataFrame(
            _mark_4h(_C, days, lambda s, h: (50.0,) * 3 if (s == _S0 and h >= 4) or s == _S1 else (100.0,) * 3)
            + _mark_4h(alt, days, lambda *_: (10.0,) * 3)
        )
        sigs = [_signal(_S0, 0, 10.0 / 1.5, _C), _signal(_S0, 0, 5.0 / 1.5, alt), _signal(_S1, 0, 5.0, alt), _signal(_S1, 4, 7.0, alt)]
        cfg = CryptoPerpConfig(initial_capital=150.0, margin_mode="isolated", liquidation_fee_rate=0.005)
        env, res, rec = _replay(tmp_path, sigs, bars=bars, marks=marks, cfg=cfg, specs={_C: {"qty_step": 1.0}, alt: {"qty_step": 1.0}})
        cfs = [(r["kind"], r["instrument_id"], r["amount"]) for r in rec.cashflows.to_pylist()]
        assert cfs == [("liquidation", _C, pytest.approx(-2.5)), ("insurance_fund", _C, pytest.approx(402.5))]
        assert rec.equity["equity"].to_pylist() == pytest.approx([50.0, 50.0])
        assert res.venue_equities["BINANCE"] == pytest.approx(50.0)
        dp = {(r["session_date"], r["instrument_id"]): r["qty"] for r in rec.daily_positions.to_pylist()}
        assert dp[(_S0, _C)] == 0.0 and dp[(_S0, alt)] == 50.0
        # Venue is NOT bankrupted: S1 reduces Leg B 50 -> 25 at 00:00 then adds back 25 -> 35 at 04:00.
        assert dp[(_S1, alt)] == 35.0
        imp = import_execution_record(
            res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
            market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
            options=ImportVerificationOptions(
                initial_capital=150.0, valuation_price_source="mark_price", allow_close_liquidation=True,
                require_exact_open=False, margin_mode="isolated", margin_rates={_C: 0.1, alt: 0.1},
                maintenance_margin_rates={_C: 0.05, alt: 0.05}, liquidation_fee_rate=0.005,
            ),
        )
        assert imp.ok, imp.error
        return

    init_cap = 1000.0 if case == "c1_free_margin_intact" else 100.0
    tw_open = 1.0 if case == "c1_free_margin_intact" else 10.0
    bars = _bars_4h(_C, days, 100.0)
    marks = pd.DataFrame(_mark_4h(_C, days, lambda s, h: (50.0,) * 3 if s == _S0 and h >= 4 else (100.0,) * 3))
    sigs = [_signal(_S0, 0, tw_open), _signal(_S1, 0, 0.5)]
    cfg = CryptoPerpConfig(initial_capital=init_cap, margin_mode="isolated", liquidation_fee_rate=0.005)
    env, res, rec = _replay(tmp_path, sigs, bars=bars, marks=marks, cfg=cfg, specs={_C: {"qty_step": 1.0}})
    fills = rec.fills.to_pylist()
    assert fills[0]["price"] == 100.0 and fills[1]["price"] == 50.0 and fills[1]["fill_kind"] == "liquidation_close"
    assert fills[1]["fee"] == 0.0
    cfs = [(r["kind"], r["amount"]) for r in rec.cashflows.to_pylist()]
    assert cfs == [("liquidation", pytest.approx(-2.5)), ("insurance_fund", pytest.approx(402.5))]
    assert rec.metadata.liquidation_accounting == "isolated_insurance_cap_v1"
    if case == "c1_free_margin_intact":
        assert rec.equity["equity"].to_pylist()[0] == pytest.approx(900.0)
        # Not bankrupted -> S1 signal opens new position cleanly (0.5 * 900 / 100 = 4.0).
        assert len(fills) == 3 and fills[2]["qty"] == 4.0
    else:
        assert rec.equity["equity"].to_pylist() == pytest.approx([0.0, 0.0])
        # Bankrupted -> S1 signal cannot open any new position.
        assert len(fills) == 2
        # Event-driven L2 path also rejects post-bankruptcy open with 'venue_bankrupted'.
        l2_rows = [
            dict(instrument_id=_C, timestamp_utc=_ts(f"{_S0}T00:00:00Z"), sequence=1, bid_prices=[100.0], bid_sizes=[100.0], ask_prices=[100.0], ask_sizes=[100.0]),
            dict(instrument_id=_C, timestamp_utc=_ts(f"{_S0}T08:00:00Z"), sequence=2, bid_prices=[50.0], bid_sizes=[100.0], ask_prices=[50.0], ask_sizes=[100.0]),
            dict(instrument_id=_C, timestamp_utc=_ts(f"{_S1}T00:00:00Z"), sequence=3, bid_prices=[100.0], bid_sizes=[100.0], ask_prices=[100.0], ask_sizes=[100.0]),
        ]
        rejects: list[str | None] = []

        class _ProbeStrat(CryptoPerpStrategy):
            def on_step(self, ctx: PerpContext) -> None:
                if ctx.ts_ns == _ts(f"{_S0}T00:00:00Z").value:
                    ctx.submit_order(_C, "BUY", 10.0)
                elif ctx.ts_ns == _ts(f"{_S1}T00:00:00Z").value:
                    rejects.append(ctx.submit_order(_C, "BUY", 1.0).reject_reason)

        env_l2 = _build_crypto_env(
            tmp_path / "l2_bankrupt", bars_rows=bars, signal_rows=[_signal(_S0, 0, 0.0)],
            specs={_C: {"qty_step": 1.0}}, mark_df=marks, l2_df=pd.DataFrame(l2_rows), start=_S0, end=_S1,
        )
        run_crypto_perp_backtest(
            record_dir=tmp_path / "l2_rec", snapshot_dir=env_l2["snap"], signal_pack=env_l2["signal_dir"],
            slot=env_l2["slot"], contract_specs=env_l2["specs"], rules=_perp_rules(fill_kind="l2_orderbook", fee_rate=0.0),
            config=cfg, bundle_hash=env_l2["bundle"].bundle_hash, signal_file_sha256=env_l2["signal_sha"],
            snapshot_manifest_sha256=env_l2["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
            strategy=_ProbeStrat(),
        )
        assert rejects == ["venue_bankrupted"]
    imp = import_execution_record(
        res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=init_cap, valuation_price_source="mark_price", allow_close_liquidation=True,
            require_exact_open=False, margin_mode="isolated", margin_rates={_C: 0.1},
            maintenance_margin_rates={_C: 0.05}, liquidation_fee_rate=0.005,
        ),
    )
    assert imp.ok, imp.error


@pytest.mark.parametrize("fill_kind", ["bar_open", "l2_orderbook"])
def test_nere3597_c4_trigger_vs_exec_price_and_regular_fee(tmp_path: Path, fill_kind: str) -> None:
    """NERE-3597 C4 (I6): mark low triggers MMR while close/L2 VWAP executes with fee_rate>0; whole deficit capped, 0 free-margin erosion."""
    # Entry 10 @ 100 -> open_fee = 10*100*0.01 = 10, iso_margin = 100, free_margin = 1000 - 10 - 100 = 890.
    # Mark bar 04:00-08:00: low=80 (triggers MMR), close=88. Bar mode executes at 88; L2 mode sweeps 5@86 + 5@82 -> VWAP=84.
    marks = pd.DataFrame(_mark_4h(_C, [_S0], lambda _, h: (80.0, 100.0, 88.0) if h == 4 else (100.0,) * 3))
    l2_df = None
    if fill_kind == "l2_orderbook":
        l2_df = pd.DataFrame([
            dict(instrument_id=_C, timestamp_utc=_ts(f"{_S0}T00:00:00Z"), sequence=1, bid_prices=[100.0], bid_sizes=[100.0], ask_prices=[100.0], ask_sizes=[100.0]),
            dict(instrument_id=_C, timestamp_utc=_ts(f"{_S0}T08:00:00Z"), sequence=2, bid_prices=[86.0, 82.0], bid_sizes=[5.0, 10.0], ask_prices=[88.0], ask_sizes=[10.0]),
        ])
    env, res, rec = _replay(
        tmp_path, [_signal(_S0, 0, 1.0)], days=(_S0,), marks=marks, l2=l2_df,
        rules=_perp_rules(fill_kind=fill_kind, fee_rate=0.01),
        cfg=CryptoPerpConfig(initial_capital=1000.0, margin_mode="isolated", fee_rate=0.01, liquidation_fee_rate=0.005),
    )
    exp_px = 84.0 if fill_kind == "l2_orderbook" else 88.0
    exp_fv = 10.0 * exp_px * 0.01
    exp_lf = 10.0 * exp_px * 0.005
    exp_realized = 10.0 * (exp_px - 100.0)
    exp_ins = -(100.0 + exp_realized - exp_fv - exp_lf)
    liq_fill = rec.fills.to_pylist()[1]
    assert liq_fill["fill_kind"] == "liquidation_close"
    assert liq_fill["price"] == pytest.approx(exp_px)
    assert liq_fill["fee"] == pytest.approx(exp_fv)
    cfs = {r["kind"]: r["amount"] for r in rec.cashflows.to_pylist()}
    assert cfs["liquidation"] == pytest.approx(-exp_lf)
    assert cfs["insurance_fund"] == pytest.approx(exp_ins)
    # Free margin after opening fee (1000 - 10 - 100 = 890) suffers 0 erosion.
    assert rec.equity["equity"].to_pylist() == pytest.approx([890.0])
    imp = import_execution_record(
        res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=1000.0, fill_model=fill_kind, valuation_price_source="mark_price",
            allow_close_liquidation=True, require_exact_open=False, margin_mode="isolated",
            margin_rates={_C: 0.1}, maintenance_margin_rates={_C: 0.05}, liquidation_fee_rate=0.005,
        ),
    )
    assert imp.ok, imp.error


@pytest.mark.parametrize("subcase", ["neg_funding_no_cap", "neg_funding_pierces_iso", "pos_funding_thickens_then_crash"])
def test_nere3597_c5_funding_plus_liquidation_three_substates(tmp_path: Path, subcase: str) -> None:
    """NERE-3597 C5 (I6): funding + liquidation across non-bankrupt, negative-funding blowout, and positive-funding absorption."""
    if subcase == "neg_funding_no_cap":
        t = _ts(f"{_S1}T00:00:00Z")
        marks = pd.DataFrame(_mark_4h(_C, [_S0, _S1], lambda *_: (100.0,) * 3))
        marks.loc[marks["timestamp_utc"] == t, "mark_close"] = 99.0
        marks = marks[["instrument_id", "timestamp_utc", "mark_close"]]
        funding = pd.DataFrame([dict(instrument_id=_C, timestamp_utc=t, funding_rate=0.06)])
        env, res, rec = _replay(
            tmp_path, [_signal(_S0, 20, 0.1)], marks=marks, funding=funding,
            rules=_perp_rules(fill_kind="bar_close", fee_rate=0.0, settlement_hours=[8]),
            cfg=CryptoPerpConfig(initial_capital=10_000.0, margin_mode="isolated", liquidation_fee_rate=0.005),
        )
        assert [r["kind"] for r in rec.cashflows.to_pylist()] == ["funding", "liquidation"]
        assert rec.equity["equity"].to_pylist()[-1] == pytest.approx(9925.65)
        fill_m, hours = "bar_close", [8]
    elif subcase == "neg_funding_pierces_iso":
        # Long 100 @ 100 -> iso_margin=1000, free_margin=9000; funding=-1500 -> iso_margin=-500, lf=50 -> insurance_fund=+550, equity=9000.
        when = _ts(f"{_S0}T08:00:00Z")
        marks = pd.DataFrame(_mark_4h(_C, [_S0], lambda *_: (100.0,) * 3))
        funding = pd.DataFrame([dict(instrument_id=_C, timestamp_utc=when, funding_rate=0.15)])
        env, res, rec = _replay(
            tmp_path, [_signal(_S0, 0, 1.0)], days=(_S0,), marks=marks, funding=funding,
            rules=_perp_rules(fill_kind="bar_open", fee_rate=0.0, settlement_hours=[8]),
            cfg=CryptoPerpConfig(initial_capital=10_000.0, margin_mode="isolated", liquidation_fee_rate=0.005),
        )
        cfs = [(r["kind"], r["amount"]) for r in rec.cashflows.to_pylist()]
        assert cfs == [("funding", pytest.approx(-1500.0)), ("liquidation", pytest.approx(-50.0)), ("insurance_fund", pytest.approx(550.0))]
        assert rec.equity["equity"].to_pylist() == pytest.approx([9000.0])
        fill_m, hours = "bar_open", [8]
    else:
        # Positive funding (+200 at 08:00Z) thickens iso_margin 1000 -> 1200; crash to 85 at 12:00Z -> realized=-1500, lf=42.5 -> ins=+342.5, eq=9000.
        marks = pd.DataFrame(_mark_4h(_C, [_S0], lambda _, h: (85.0,) * 3 if h >= 8 else (100.0,) * 3))
        funding = pd.DataFrame([dict(instrument_id=_C, timestamp_utc=_ts(f"{_S0}T08:00:00Z"), funding_rate=-0.02)])
        env, res, rec = _replay(
            tmp_path, [_signal(_S0, 0, 1.0)], days=(_S0,), marks=marks, funding=funding,
            rules=_perp_rules(fill_kind="bar_open", fee_rate=0.0, settlement_hours=[8]),
            cfg=CryptoPerpConfig(initial_capital=10_000.0, margin_mode="isolated", liquidation_fee_rate=0.005),
        )
        cfs = [(r["kind"], r["amount"]) for r in rec.cashflows.to_pylist()]
        assert cfs == [("funding", pytest.approx(200.0)), ("liquidation", pytest.approx(-42.5)), ("insurance_fund", pytest.approx(342.5))]
        assert rec.equity["equity"].to_pylist() == pytest.approx([9000.0])
        fill_m, hours = "bar_open", [8]
    imp = import_execution_record(
        res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=10_000.0, fill_model=fill_m, valuation_price_source="mark_price",
            allow_close_liquidation=True, require_exact_open=False, margin_mode="isolated",
            margin_rates={_C: 0.1}, maintenance_margin_rates={_C: 0.05}, liquidation_fee_rate=0.005,
            carry_model_kind="funding_rate", funding_settlement_hours=hours,
        ),
    )
    assert imp.ok, imp.error


def test_nere3597_c6_midnight_boundary_and_i1_prefix_invariance(tmp_path: Path) -> None:
    """NERE-3597 C6 (I1/I2/I6): midnight insurance_fund keeps exact prefix under future truncation and extreme perturbation."""
    s2 = "2026-03-12"
    t_mid = _ts(f"{_S1}T00:00:00Z")

    def _run_case(label: str, days: list[str], *, mutate_future: bool = False):
        marks = pd.DataFrame(_mark_4h(_C, days, lambda s, _: (999.0,) * 3 if mutate_future and s == s2 else (100.0,) * 3))
        marks.loc[marks["timestamp_utc"] == t_mid, "mark_close"] = 90.0
        marks = marks[["instrument_id", "timestamp_utc", "mark_close"]]
        funding = pd.DataFrame([dict(instrument_id=_C, timestamp_utc=_ts(f"{s2}T08:00:00Z"), funding_rate=0.5)]) if mutate_future else None
        bars = _bars_4h(_C, days, 100.0)
        env, res, rec = _replay(
            tmp_path / label, [_signal(_S0, 20, 0.1)], days=tuple(days), bars=bars, marks=marks, funding=funding,
            rules=_perp_rules(fill_kind="bar_close", fee_rate=0.0, settlement_hours=[8]),
            cfg=CryptoPerpConfig(initial_capital=10_000.0, margin_mode="isolated", liquidation_fee_rate=0.005),
        )
        imp = import_execution_record(
            res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
            market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
            options=ImportVerificationOptions(
                initial_capital=10_000.0, fill_model="bar_close", valuation_price_source="mark_price",
                allow_close_liquidation=True, margin_mode="isolated", margin_rates={_C: 0.1},
                maintenance_margin_rates={_C: 0.05}, liquidation_fee_rate=0.005,
                carry_model_kind="funding_rate" if mutate_future else "none",
                funding_settlement_hours=[8] if mutate_future else None,
            ),
        )
        assert imp.ok, f"{label}: {imp.error}"
        return rec

    rec_trunc = _run_case("trunc", [_S0, _S1])
    rec_ext = _run_case("ext", [_S0, _S1, s2])
    rec_mut = _run_case("mut", [_S0, _S1, s2], mutate_future=True)
    assert rec_trunc.equity["equity"].to_pylist() == pytest.approx([10_000.0, 9900.0])
    assert [(r["kind"], r["amount"]) for r in rec_trunc.cashflows.to_pylist()] == [("liquidation", -4.5), ("insurance_fund", 4.5)]
    for other in (rec_ext, rec_mut):
        pd.testing.assert_frame_equal(rec_trunc.fills.to_pandas(), other.fills.to_pandas(), rtol=0.0, atol=1e-12)
        for tbl in ("daily_positions", "equity", "costs", "cashflows"):
            df_t = getattr(rec_trunc, tbl).to_pandas()
            df_o = getattr(other, tbl).to_pandas()
            df_o = df_o.loc[df_o["session_date"].isin([_S0, _S1])].reset_index(drop=True)
            pd.testing.assert_frame_equal(df_t, df_o, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize(
    ("px", "expect_ins"),
    [
        (89.99999999995, True),
        (90.0 - 4.0 * math.ulp(90.0), False),
    ],
    ids=["small_shortfall_above_1e-12", "ulp_dust_below_1e-12"],
)
def test_nere3597_r1_p0_1_isolated_cap_small_shortfall_round_trip(tmp_path: Path, px: float, expect_ins: bool) -> None:
    """NERE-3597 R1/R2 (I6): shared ISOLATED_INSURANCE_SHORTFALL_EPS (1e-12) keeps round-trip invariant across equity_atol tiers."""
    marks = pd.DataFrame(_mark_4h(_C, [_S0], lambda _, h: (px if h >= 4 else 100.0,) * 3))
    env, res, rec = _replay(
        tmp_path, [_signal(_S0, 0, 1.0)], days=(_S0,), marks=marks,
        cfg=CryptoPerpConfig(initial_capital=1000.0, margin_mode="isolated", liquidation_fee_rate=0.0),
    )
    ins_rows = [r for r in rec.cashflows.to_pylist() if r["kind"] == "insurance_fund"]
    assert bool(ins_rows) is expect_ins
    if expect_ins:
        assert rec.equity["equity"].to_pylist() == pytest.approx([900.0], abs=0.0, rel=0.0)
    else:
        assert rec.equity["equity"].to_pylist() == pytest.approx([900.0], abs=1e-12, rel=0.0)
    for eq_atol in (1e-10, 1e-9, 1e-6):
        out = import_execution_record(
            res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
            market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
            execution_dir=tmp_path / f"imp_{eq_atol:g}",
            options=ImportVerificationOptions(
                initial_capital=1000.0, valuation_price_source="mark_price", allow_close_liquidation=True,
                margin_mode="isolated", margin_rates={_C: 0.1}, maintenance_margin_rates={_C: 0.05},
                liquidation_fee_rate=0.0, equity_atol=eq_atol,
            ),
        )
        assert out.ok, (eq_atol, out.error)


@pytest.mark.parametrize("liq_acct", ["isolated_insurance_cap_v1", None])
def test_nere3597_r1_p0_2_isolated_cap_rejects_subrelative_amount_change(tmp_path: Path, liq_acct: str | None) -> None:
    """NERE-3597 R1 P0-2 (I6): balanced +1e-7 insurance_fund tamper fails closed under absolute balance_tol for both v1 and legacy."""
    marks = pd.DataFrame(_mark_4h(_C, [_S0], lambda _, h: (50.0 if h >= 4 else 100.0,) * 3))
    env, _, rec = _replay(
        tmp_path / "source", [_signal(_S0, 0, 1.0)], days=(_S0,), marks=marks,
        cfg=CryptoPerpConfig(initial_capital=1000.0, margin_mode="isolated", liquidation_fee_rate=0.005),
    )
    rows, eq = rec.cashflows.to_pylist(), rec.equity.to_pylist()
    next(r for r in rows if r["kind"] == "insurance_fund")["amount"] += 1e-7
    eq[-1]["equity"] += 1e-7
    eq[-1]["pnl"] += 1e-7
    path = write_execution_record(
        tmp_path / "changed", fills=rec.fills, daily_positions=rec.daily_positions, costs=rec.costs,
        equity=pa.Table.from_pylist(eq, schema=TABLE_SCHEMAS["equity"]),
        cashflows=pa.Table.from_pylist(rows, schema=TABLE_SCHEMAS["cashflows"]),
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_id=BackendId.CRYPTO_PERP_NATIVE,
        backend_version="0.1.0", backend_config_sha256=_CFG_SHA,
        liquidation_accounting=liq_acct,
    )
    opts = ImportVerificationOptions(
        initial_capital=1000.0, valuation_price_source="mark_price", allow_close_liquidation=True,
        margin_mode="isolated", margin_rates={_C: 0.1}, maintenance_margin_rates={_C: 0.05},
        liquidation_fee_rate=0.005,
    )
    out = import_execution_record(
        path, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"], options=opts,
    )
    assert not out.ok and out.failed_check_id == ImportCheckId.EQUITY_MISMATCH.value, (liq_acct, out.error)


@pytest.mark.parametrize(
    ("price", "init_cap", "w0", "w1", "qty_step", "expected_qtys", "crash", "expect_ins"),
    [
        (100.0, 100_000.0, 2.0, 1.001, 1.0, [2000.0, 999.0, 1001.0], 90.0, False),
        (100.0, 1_000_000.0, 1.0, 0.283, 1.0, [10000.0, 7170.0, 2830.0], 90.0, False),
        (1_000_000.0, 1_000_000.0, 0.3, 0.2, 0.1, [0.3, 0.1, 0.2], 900_000.0, False),
        (100.0, 100_000.0, 2.0, 1.001, 1.0, [2000.0, 999.0, 1001.0], 89.0, True),
    ],
    ids=[
        "codex_2000_to_1001_exact_cap",
        "opus_10000_to_2830_exact_cap",
        "fractional_step_0p3_to_0p2_exact_cap",
        "codex_2000_to_1001_blowout_control",
    ],
)
def test_nere3628_b1_partial_reduce_isolated_margin_round_trip(
    tmp_path: Path, price: float, init_cap: float, w0: float, w1: float, qty_step: float,
    expected_qtys: list[float], crash: float, expect_ins: bool,
) -> None:
    """NERE-3628 B1 (I6): engine and ledger agree on partial-reduce isolated margin order and Decimal step precision."""
    marks = pd.DataFrame(_mark_4h(_C, [_S0], lambda _, h: (crash if h >= 8 else price,) * 3))
    cfg = CryptoPerpConfig(initial_capital=init_cap, margin_mode="isolated", liquidation_fee_rate=0.0)
    env, res, rec = _replay(
        tmp_path, [_signal(_S0, 0, w0), _signal(_S0, 4, w1)],
        days=(_S0,), bars=_bars_4h(_C, [_S0], price), marks=marks, cfg=cfg, specs={_C: {"qty_step": qty_step}},
    )
    assert rec.fills["qty"].to_pylist() == pytest.approx(expected_qtys, abs=1e-12, rel=0.0)
    ins_rows = [r for r in rec.cashflows.to_pylist() if r["kind"] == "insurance_fund"]
    assert bool(ins_rows) is expect_ins
    if expect_ins:
        assert ins_rows[0]["amount"] == pytest.approx(expected_qtys[-1] * (price * 0.9 - crash))
    for req_exact in (False, True):
        out = import_execution_record(
            res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
            market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
            execution_dir=tmp_path / f"imp_{int(req_exact)}",
            options=ImportVerificationOptions(
                initial_capital=init_cap, valuation_price_source="mark_price", allow_close_liquidation=True,
                require_exact_open=req_exact, margin_mode="isolated", margin_rates={_C: 0.1},
                maintenance_margin_rates={_C: 0.05}, liquidation_fee_rate=0.0,
            ),
        )
        assert out.ok, (req_exact, out.error)


@pytest.mark.parametrize(
    "case",
    [
        "full_capital_opus_repro",
        "tiny_free_margin_not_bankrupted",
        "tiny_free_margin_1e9_not_bankrupted",
        "short_blowout_free_margin_1_mtm_round_trip",
        "healthy_second_leg_not_bankrupted",
    ],
)
def test_nere3628_b2_large_full_capital_isolated_bankruptcy_and_guards(tmp_path: Path, case: str) -> None:
    """NERE-3628 B2 (I6): large full-capital isolated blowout marks venue_bankrupted while free margin or healthy leg stays solvent."""
    entry, qty = 101.39, 87688
    side = "SELL" if case == "short_blowout_free_margin_1_mtm_round_trip" else "BUY"
    crash = 1000.01 if side == "SELL" else 55.51
    alt = "ETHUSDT.BINANCE"
    seen: list[tuple[float, str | None]] = []
    free_after: list[float] = []
    alt_after: list[float] = []

    class _Probe(CryptoPerpStrategy):
        def on_step(self, ctx: PerpContext) -> None:
            if ctx.ts_ns == _ts(f"{_S0}T00:00:00Z").value:
                assert ctx.submit_order(_C, side, qty).filled_qty == qty
                if case in ("tiny_free_margin_not_bankrupted", "tiny_free_margin_1e9_not_bankrupted", "short_blowout_free_margin_1_mtm_round_trip"):
                    assert ctx.free_margin() > 1e-12
                if case == "healthy_second_leg_not_bankrupted":
                    assert ctx.submit_order(alt, "BUY", 10).filled_qty == 10.0

        def on_liquidation(self, ctx: PerpContext, event: LiquidationEvent) -> None:
            seen.append((ctx.position(_C).qty, ctx.submit_order(_C, "BUY", 1).reject_reason))
            free_after.append(ctx.free_margin())
            if case == "healthy_second_leg_not_bankrupted":
                alt_after.append(ctx.position(alt).qty)

    bars = _bars_4h(_C, [_S0], entry)
    marks_rows = _mark_4h(_C, [_S0], lambda _, h: (crash if h >= 4 else entry,) * 3)
    book_rows = [
        dict(instrument_id=_C, timestamp_utc=_ts(f"{_S0}T{h:02}:00:00Z"), sequence=i,
             bid_prices=[px], ask_prices=[px], bid_sizes=[2 * qty], ask_sizes=[2 * qty])
        for i, h, px in [(1, 0, entry), (2, 8, crash)]
    ]
    specs: dict[str, dict[str, Any]] = {_C: {"qty_step": 1.0}}
    margin_rates, mmr_rates = {_C: 0.1}, {_C: 0.05}
    if case == "healthy_second_leg_not_bankrupted":
        bars = bars + _bars_4h(alt, [_S0], 100.0)
        marks_rows = marks_rows + _mark_4h(alt, [_S0], lambda *_: (100.0,) * 3)
        book_rows = book_rows + [
            dict(instrument_id=alt, timestamp_utc=_ts(f"{_S0}T{h:02}:00:00Z"), sequence=i,
                 bid_prices=[100.0], ask_prices=[100.0], bid_sizes=[100.0], ask_sizes=[100.0])
            for i, h in [(3, 0), (4, 8)]
        ]
        specs[alt] = {"qty_step": 1.0}
        margin_rates[alt], mmr_rates[alt] = 0.1, 0.05

    extra_by_case = {
        "full_capital_opus_repro": 0.0,
        "tiny_free_margin_not_bankrupted": 1.0,
        "tiny_free_margin_1e9_not_bankrupted": 1e-9,
        "short_blowout_free_margin_1_mtm_round_trip": 1.0,
        "healthy_second_leg_not_bankrupted": 100.0,
    }
    init_cap = qty * entry * 0.1 + extra_by_case[case]
    sig_rows = [_signal(_S0, 0, 0.0), _signal(_S0, 0, 0.0, alt)] if case == "healthy_second_leg_not_bankrupted" else [_signal(_S0, 0, 0.0)]
    env = _build_crypto_env(
        tmp_path, bars_rows=bars, signal_rows=sig_rows,
        specs=specs, mark_df=pd.DataFrame(marks_rows), l2_df=pd.DataFrame(book_rows), start=_S0, end=_S0,
    )
    cfg = CryptoPerpConfig(initial_capital=init_cap, margin_mode="isolated", liquidation_fee_rate=0.005)
    res = run_crypto_perp_backtest(
        record_dir=tmp_path / "rec", snapshot_dir=env["snap"], signal_pack=env["signal_dir"],
        slot=env["slot"], contract_specs=env["specs"], rules=_perp_rules(fill_kind="l2_orderbook", fee_rate=0.0),
        config=cfg, bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA, strategy=_Probe(),
    )
    if case == "full_capital_opus_repro":
        assert seen == [(0.0, "venue_bankrupted")]
    elif case in ("tiny_free_margin_not_bankrupted", "short_blowout_free_margin_1_mtm_round_trip"):
        assert seen == [(0.0, "insufficient_margin")]
        assert free_after == [pytest.approx(1.0, abs=1e-7)]
    elif case == "tiny_free_margin_1e9_not_bankrupted":
        assert seen == [(0.0, "insufficient_margin")]
        assert len(free_after) == 1 and free_after[0] > 1e-12
    else:
        assert seen == [(0.0, "insufficient_margin")]
        assert alt_after == [10.0]
    imp = import_execution_record(
        res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=init_cap, fill_model="l2_orderbook", valuation_price_source="mark_price",
            allow_close_liquidation=True, require_exact_open=False, margin_mode="isolated",
            margin_rates=margin_rates, maintenance_margin_rates=mmr_rates, liquidation_fee_rate=0.005,
        ),
    )
    assert imp.ok, imp.error


