"""Full-chain synthetic E2E tests for MultiEventHedgeStrategy and Phase 1 crypto_perp_native (NERE-3240)."""
from __future__ import annotations

import contextlib
from dataclasses import asdict
import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb
import pandas as pd
import pytest

from backtest_and_analysis.execution_record.portfolio_analysis import analyze_drop_top_k
from factor_synthesis.strategy_bundle import (
    BundleArtifactRef,
    StrategyBundle,
    StrategyFactorSpec,
    sha256_file,
    write_strategy_bundle,
)
from targets.signal_export import SignalExportTarget
from tools.agent_harness import cli as harness_cli
from tools.agent_harness.handlers import _backtest_config as bt_cfg, backtest as bt_handler
from tools.agent_harness.handlers.backtest_batch import run_capital_batch
from tools.backtest_backends import ImportVerificationOptions, export_backtest_snapshot, import_execution_record
from tools.backtest_backends.crypto_perp_native import (
    CryptoPerpConfig, CryptoPerpStrategy, PerpContext, run_crypto_perp_backtest,
)
from tools.backtest_backends.crypto_perp_native.strategies import MultiEventHedgeStrategy
from tools.backtest_backends.importer import load_contract_specs
from utils.bars.catalog import CatalogEntry, register_entry
from utils.contracts.execution_record import read_execution_record
from utils.contracts.execution_rules import ExecutionRuleSet, parse_execution_rules
from utils.market_db import MarketDbProfile, init_market_db
from utils.session_calendar import SessionCalendar
from utils.slots.contracts import ExecutionProfile, InstrumentSpec
from utils.time_axis import Frequency

_CFG_SHA = "b" * 64
_STRATEGY_REF = "multi_event_hedge:MultiEventHedgeStrategy"
_SYNA = "SYNAUSDT.BINANCE"
_SYNB = "SYNBUSDT.BINANCE"
_SYNC = "SYNCUSDT.BINANCE"
_SYNH = "SYNHUSDT.BINANCE"
_SYNV = "SYNVUSDT.SYNVENUE"


def _ts(iso: str) -> pd.Timestamp:
    return pd.Timestamp(iso, tz="UTC")


def _perp_rules(
    *,
    fee_rate: float = 0.0005,
    imr: float = 0.1,
    mmr: float = 0.05,
    settlement_hours: list[int] | None = None,
    carry_model: dict[str, Any] | None = None,
    venues: tuple[str, ...] = ("BINANCE",),
) -> ExecutionRuleSet:
    return parse_execution_rules({
        "schema_version": "execution_rules.v1",
        "fee_model": {"kind": "maker_taker", "supports_close_today": False, "stamp_duty_sell_rate": 0.0},
        "margin_model": {"kind": "isolated_cross_mmr", "liquidation_price_source": "mark_price"},
        "carry_model": carry_model if carry_model is not None else (
            {"kind": "funding_rate", "settlement_hours": settlement_hours}
            if settlement_hours is not None
            else {"kind": "none"}
        ),
        "price_limit_model": {"enabled": False},
        "fill_model": {"kind": "l2_orderbook", "t_plus": 0},
        "defaults": {
            "linear_perp": {
                "fee_mode": "notional_rate",
                "fee_open": fee_rate,
                "fee_close": fee_rate,
                "fee_close_today": fee_rate,
                "margin_rate": imr,
                "maintenance_margin_rate": mmr,
                "tick_size": 0.01,
                "point_value": 1.0,
            },
        },
        "products": {},
        "contracts": {},
    })


def _write_bundle(dst: Path, *, slot_id: str, cal_hash: str, start: str) -> StrategyBundle:
    dst.mkdir(parents=True, exist_ok=True)
    src = dst.parent / f"{dst.name}_src"
    src.mkdir(parents=True, exist_ok=True)
    w_p = src / "w.json"
    w_p.write_text(
        '{"index":{"models":[{"train_end":"2026-03-01","weights":{"syn_event":1.0},"feature_names":["syn_event"]}]},"metadata":{"method":"weighted_sum"}}\n',
        encoding="utf-8",
    )
    r_p = src / "r.csv"
    r_p.write_text(f"date,net_return\n{start},0.0\n", encoding="utf-8")
    n_p = src / "n.csv"
    n_p.write_text(f"date,nav\n{start},1.0\n", encoding="utf-8")
    e_p = src / "e.json"
    e_p.write_text(
        json.dumps({
            "schema_version": "execution_result.v1", "command": "factor-synthesis",
            "run_id": "s4", "execution_id": "e1", "config_sha256": _CFG_SHA,
            "execution": {"expected": 1, "completed": 1, "failed": 0, "errors": [], "status": "succeeded"},
            "metrics": {}, "artifacts": [],
        }) + "\n",
        encoding="utf-8",
    )
    ep = ExecutionProfile("open", "open", 1, 0, "decimal", "endpoints_only", "cross_session", allow_short=True)
    bundle = StrategyBundle(
        slot_id=slot_id, slot_config_hash="c" * 64, calendar_hash=cal_hash,
        slot_data_fingerprint={"snapshot": slot_id}, frequency="4h",
        factors=(StrategyFactorSpec("syn_event", "a" * 64, "4h"),), synthesis_method="weighted_sum",
        model_artifacts=(BundleArtifactRef("models/w.json", sha256_file(w_p), "model_bundle", w_p.stat().st_size),),
        preprocessing_params={"preprocess": {}}, random_seed=7,
        rebalance_config={"rebalance_freq": "daily", "selection_mode": "top_k", "top_k": 1},
        execution_profile=asdict(ep), universe_filter={"use_dynamic_pools": False}, allow_short=True,
        benchmark_instrument=None,
        performance_summary={"annual_return": 0.0, "sharpe_ratio": 0.0, "max_drawdown": 0.0, "annual_turnover": 0.0},
        backtest_returns=BundleArtifactRef("backtest/r.csv", sha256_file(r_p), "backtest_returns", r_p.stat().st_size),
        execution_result_ref="provenance/e.json", execution_result_sha256=sha256_file(e_p),
        backtest_nav=BundleArtifactRef("backtest/n.csv", sha256_file(n_p), "backtest_nav", n_p.stat().st_size),
    )
    write_strategy_bundle(
        bundle, dst,
        source_files={"models/w.json": w_p, "backtest/r.csv": r_p, "backtest/n.csv": n_p, "provenance/e.json": e_p},
    )
    return bundle


def _bars_4h(cids: list[str], days: list[str], px: float = 100.0) -> pd.DataFrame:
    rows = []
    for d in days:
        for h in (0, 4, 8, 12, 16, 20):
            t0 = _ts(f"{d}T{h:02d}:00:00Z")
            t1 = t0 + pd.Timedelta(hours=4)
            for cid in cids:
                rows.append({
                    "instrument_id": cid, "timestamp_utc": t0, "end_utc": t1,
                    "frequency": "4h", "open": px, "high": px, "low": px, "close": px, "volume": 1_000.0,
                })
    return pd.DataFrame(rows)


def _marks_4h(cids: list[str], days: list[str], fn: Any) -> pd.DataFrame:
    rows = []
    for d in days:
        for h in (0, 4, 8, 12, 16, 20):
            t0 = _ts(f"{d}T{h:02d}:00:00Z")
            t1 = t0 + pd.Timedelta(hours=4)
            for cid in cids:
                lo, hi, cl = fn(cid, d, h)
                rows.append({
                    "instrument_id": cid, "timestamp_utc": t0, "end_utc": t1, "available_at_utc": t1,
                    "mark_open": cl, "mark_low": lo, "mark_high": hi, "mark_close": cl,
                })
    return pd.DataFrame(rows)


def _build_env(
    root: Path,
    *,
    cids: list[str],
    days: list[str],
    mark_df: pd.DataFrame,
    l2_df: pd.DataFrame,
    pit_events_df: pd.DataFrame | None = None,
    funding_df: pd.DataFrame | None = None,
    qty_step: float = 0.01,
    min_qty: float = 0.01,
    min_notional: float = 5.0,
    write_aux_to_db: bool = True,
) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    start, end = days[0], days[-1]
    cal = SessionCalendar("UTC_24X7", start, end)
    venues = sorted({c.rsplit(".", 1)[1] for c in cids})
    profile = MarketDbProfile(
        schema_version=1, db_id="syn_crypto_perp_s4_v1", market_domain="custom:crypto_perp",
        allowed_slot_providers=("duckdb_table",), asset_classes=("crypto",),
        exchanges=tuple(venues), exchange_aliases={}, timezone="UTC",
        calendar_id="UTC_24X7", calendar_source="builtin", calendar_coverage=f"{start}..{end}",
        instrument_id_pattern=r"^[A-Z0-9_]+\.(BINANCE|SYNVENUE)$", currency="USDT",
        frequencies=("4h",), session_views=("ETH",), default_execution_profile="crypto_perp_sim",
        market_rules={"st_filter": False, "price_limit": False, "t_plus": 0},
        created_at_utc="2026-03-01T00:00:00Z",
    )
    db_path = root / "market.duckdb"
    init_market_db(db_path, profile)
    bars_df = _bars_4h(cids, days)
    specs = {
        cid: InstrumentSpec(
            cid, "linear_perp", "USDT",
            qty_step=qty_step, contract_multiplier=1.0, min_qty=min_qty, min_notional=min_notional,
            instrument_kind="linear_perp", venue=cid.rsplit(".", 1)[1],
            settlement_currency="USDT", pnl_model="linear",
        )
        for cid in cids
    }
    meta_rows = [
        {
            "instrument_id": cid, "exchange": sp.venue, "asset_class": "crypto",
            "calendar_id": "UTC_24X7", "timezone": "UTC", "point_value": 1.0,
            "qty_step": sp.qty_step, "min_qty": sp.min_qty, "min_notional": sp.min_notional,
            "instrument_kind": "linear_perp", "venue": sp.venue,
            "settlement_currency": "USDT", "pnl_model": "linear",
        }
        for cid, sp in specs.items()
    ]
    with duckdb.connect(str(db_path)) as conn:
        conn.register("_b", bars_df)
        conn.execute("CREATE TABLE main.market_bars AS SELECT * FROM _b")
        conn.unregister("_b")
        register_entry(conn, CatalogEntry("4h", "market_bars", calendar_hash=cal.calendar_hash))
        conn.register("_m", pd.DataFrame(meta_rows))
        conn.execute("CREATE TABLE main.instrument_metadata AS SELECT * FROM _m")
        conn.unregister("_m")
        if write_aux_to_db:
            for tname, tdf in (
                ("mark_and_index_bars", mark_df),
                ("orderbook_l2", l2_df),
                ("funding_rates", funding_df),
                ("pit_events", pit_events_df),
            ):
                if tdf is not None:
                    conn.register("_aux", tdf)
                    conn.execute(f"CREATE TABLE main.{tname} AS SELECT * FROM _aux")
                    conn.unregister("_aux")
        loaded_specs = load_contract_specs(cids, conn=conn)

    slot = SimpleNamespace(
        slot_id="syn_crypto_perp_s4", slot_config_hash="c" * 64, adjustment_policy="none",
        calendar=cal, market_db_profile=profile,
        bar_feed=SimpleNamespace(view="ETH", frequency=Frequency.parse("4h")),
        universe=SimpleNamespace(instrument_spec=lambda cid: specs[cid]),
    )
    bundle_dir = root / "bundle"
    bundle = _write_bundle(bundle_dir, slot_id="syn_crypto_perp_s4", cal_hash=cal.calendar_hash, start=start)
    sig_rows = [
        {"timestamp_utc": _ts(f"{start}T00:00:00Z"), "session_id": start, "instrument_id": cid, "target_weight": 0.0}
        for cid in cids
    ]
    sig_dir = root / "signal_pack"
    exp = SignalExportTarget().export(bundle_dir, sig_dir, target_positions=pd.DataFrame(sig_rows), market_db=db_path, slot=slot)
    sig_sha = next(e.sha256 for e in exp.artifacts if e.path == "target_positions.parquet")
    bindings = {"market_dbs": {profile.db_id: str(db_path)}}
    aux: dict[str, pd.DataFrame] = {"mark_and_index_bars": mark_df, "orderbook_l2": l2_df}
    if funding_df is not None:
        aux["funding_rates"] = funding_df
    if pit_events_df is not None:
        aux["pit_events"] = pit_events_df
    snap = export_backtest_snapshot(
        sig_dir, root / "snap_run", slot=slot, market_db=profile.db_id, data_bindings=bindings,
        start_date=start, end_date=end, aux_tables=aux,
    )
    return {
        "db_path": db_path, "cal": cal, "slot": slot, "bundle": bundle, "signal_dir": sig_dir,
        "signal_sha": sig_sha, "snap": snap, "specs": loaded_specs, "bindings": bindings,
    }


def _write_rules_yaml(path: Path, *, fee_rate: float = 0.0005, imr: float = 0.1, mmr: float = 0.05, settlement_hours: list[int] | None = None) -> Path:
    rules_payload = {
        "schema_version": "execution_rules.v1",
        "fee_model": {"kind": "maker_taker", "supports_close_today": False, "stamp_duty_sell_rate": 0.0},
        "margin_model": {"kind": "isolated_cross_mmr", "liquidation_price_source": "mark_price"},
        "carry_model": (
            {"kind": "funding_rate", "settlement_hours": settlement_hours}
            if settlement_hours is not None
            else {"kind": "none"}
        ),
        "price_limit_model": {"enabled": False},
        "fill_model": {"kind": "l2_orderbook", "t_plus": 0},
        "defaults": {
            "linear_perp": {
                "fee_mode": "notional_rate", "fee_open": fee_rate, "fee_close": fee_rate,
                "fee_close_today": fee_rate, "margin_rate": imr, "maintenance_margin_rate": mmr,
                "tick_size": 0.01, "point_value": 1.0,
            },
        },
        "products": {},
        "contracts": {},
    }
    path.write_text(json.dumps(rules_payload, indent=2) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("bad_params", "match"),
    [
        ({"allocation_fraction": 0.0}, "allocation_fraction"),
        ({"allocation_fraction": 1.5}, "allocation_fraction"),
        ({"allocation_fraction": True}, "allocation_fraction"),
        ({"stop_loss_pct": 1.0}, "stop_loss_pct"),
        ({"stop_loss_pct": -0.1}, "stop_loss_pct"),
        ({"primary_side": "HOLD"}, "primary_side"),
        ({"hold_hours": -1.0}, "hold_hours"),
        ({"hedge_ratio": -0.5}, "hedge_ratio"),
    ],
)
def test_s4_reference_strategy_param_validation(bad_params: dict[str, Any], match: str) -> None:
    """MultiEventHedgeStrategy rejects invalid numeric/enum params fail-closed."""
    with pytest.raises(ValueError, match=match):
        MultiEventHedgeStrategy(bad_params)


def test_s4_i1_reference_strategy_prefix_invariance(tmp_path: Path) -> None:
    """NERE-3240 I1: truncating at T1 and perturbing future pit_events/L2/mark/funding leaves t <= T1 5 tables identical."""
    d0, d1 = "2026-03-10", "2026-03-11"
    cids = [_SYNA, _SYNH]
    t0 = _ts(f"{d0}T00:00:00Z")
    t_future = _ts(f"{d1}T04:00:00Z")
    base_l2 = [
        dict(instrument_id=_SYNA, timestamp_utc=t0, available_at_utc=t0, sequence=1, bid_prices=[100.0], bid_sizes=[500.0], ask_prices=[100.5], ask_sizes=[500.0]),
        dict(instrument_id=_SYNH, timestamp_utc=t0, available_at_utc=t0, sequence=1, bid_prices=[99.5], bid_sizes=[500.0], ask_prices=[100.0], ask_sizes=[500.0]),
    ]
    base_pit = [
        {"event_ts_utc": t0, "available_at_utc": t0, "instrument_id": _SYNA, "event_id": "evt_prefix", "action": "OPEN"},
    ]
    rules = _perp_rules(fee_rate=0.0005, imr=0.5, mmr=0.1, settlement_hours=[8])
    cfg = CryptoPerpConfig(initial_capital=12_000.0, margin_mode="isolated")
    params = {"hedge_instrument": _SYNH, "allocation_fraction": 1.0 / 6.0, "stop_loss_pct": 0.35, "hold_hours": 168.0}

    def _run(tag: str, days: list[str], extra_l2: list[dict[str, Any]], extra_pit: list[dict[str, Any]], m_d1: float, f_d1: float) -> Any:
        marks = _marks_4h(cids, days, lambda _c, d, _h: (m_d1,) * 3 if d == d1 else (100.0,) * 3)
        fund_rows = [{"instrument_id": _SYNH, "timestamp_utc": _ts(f"{d0}T08:00:00Z"), "funding_rate": 0.0005}]
        if len(days) > 1:
            fund_rows.append({"instrument_id": _SYNH, "timestamp_utc": _ts(f"{d1}T08:00:00Z"), "funding_rate": f_d1})
        fund = pd.DataFrame(fund_rows)
        env = _build_env(
            tmp_path / tag, cids=cids, days=days, mark_df=marks,
            l2_df=pd.DataFrame(base_l2 + extra_l2), pit_events_df=pd.DataFrame(base_pit + extra_pit), funding_df=fund,
        )
        res = run_crypto_perp_backtest(
            record_dir=tmp_path / f"rec_{tag}", snapshot_dir=env["snap"], signal_pack=env["signal_dir"],
            slot=env["slot"], contract_specs=env["specs"], rules=rules, config=cfg,
            bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
            snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
            strategy=MultiEventHedgeStrategy(params),
        )
        imp = import_execution_record(
            res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
            market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
            options=ImportVerificationOptions(
                initial_capital=12_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
                allow_close_liquidation=True, require_exact_open=False, margin_mode="isolated",
                margin_rates={c: 0.5 for c in cids}, maintenance_margin_rates={c: 0.1 for c in cids},
                liquidation_fee_rate=0.005, carry_model_kind="funding_rate", funding_settlement_hours=[8],
                reconcile_target_weights=False,
            ),
        )
        assert imp.ok, f"{tag}: {imp.failed_check_id}: {imp.error}"
        return read_execution_record(res.record_dir)

    rec_trunc = _run("trunc", [d0], [], [], 100.0, 0.0)
    rec_full = _run(
        "full_perturbed", [d0, d1],
        extra_l2=[
            dict(instrument_id=_SYNA, timestamp_utc=t_future, available_at_utc=t_future, sequence=2, bid_prices=[450.0], bid_sizes=[500.0], ask_prices=[455.0], ask_sizes=[500.0]),
            dict(instrument_id=_SYNH, timestamp_utc=t_future, available_at_utc=t_future, sequence=2, bid_prices=[10.0], bid_sizes=[500.0], ask_prices=[10.5], ask_sizes=[500.0]),
        ],
        extra_pit=[{"event_ts_utc": t_future, "available_at_utc": t_future, "instrument_id": _SYNA, "event_id": "evt_future", "action": "OPEN"}],
        m_d1=105.0, f_d1=0.02,
    )
    d1_start = _ts(f"{d1}T00:00:00Z")
    f_full = rec_full.fills.to_pandas()
    pd.testing.assert_frame_equal(
        rec_trunc.fills.to_pandas(), f_full.loc[f_full["timestamp_utc"] < d1_start].reset_index(drop=True),
        rtol=0.0, atol=1e-12,
    )
    for tbl in ("daily_positions", "equity", "costs", "cashflows"):
        df_full = getattr(rec_full, tbl).to_pandas()
        pd.testing.assert_frame_equal(
            getattr(rec_trunc, tbl).to_pandas(), df_full.loc[df_full["session_date"] == d0].reset_index(drop=True),
            rtol=0.0, atol=1e-12,
        )


def _run_midnight_strategy(
    root: Path, cids: list[str], days: list[str], l2: pd.DataFrame, strategy: CryptoPerpStrategy,
    rules: ExecutionRuleSet, funding: pd.DataFrame | None = None,
) -> tuple[dict[str, Any], Any]:
    env = _build_env(
        root / "env", cids=cids, days=days, l2_df=l2, funding_df=funding,
        mark_df=_marks_4h(cids, days, lambda *_: (100.0,) * 3),
    )
    res = run_crypto_perp_backtest(
        record_dir=root / "rec", snapshot_dir=env["snap"], signal_pack=env["signal_dir"],
        slot=env["slot"], contract_specs=env["specs"], rules=rules,
        config=CryptoPerpConfig(initial_capital=10_000.0, margin_mode="cross"),
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
        strategy=strategy,
    )
    return env, read_execution_record(res.record_dir)


def test_i1_i4_quote_timestamp_prefix_and_freshness(tmp_path: Path) -> None:
    days = ["2026-03-13", "2026-03-14"]
    cids = [_SYNA, _SYNB]
    mid = _ts(f"{days[1]}T00:00:00Z")
    t0 = mid - pd.Timedelta(hours=1)
    arrival = t0 + pd.Timedelta(seconds=5)
    recovery = mid + pd.Timedelta(seconds=1)
    check = recovery + pd.Timedelta(seconds=60)

    class FreshOnly(CryptoPerpStrategy):
        def __init__(self) -> None:
            super().__init__()
            self.seen = {}

        def on_step(self, ctx: PerpContext) -> None:
            quotes = tuple(ctx.top_of_book_with_ts(c) for c in cids)
            self.seen[ctx.ts_ns] = quotes
            if ctx.ts_ns == t0.value:
                ctx.schedule_timer(arrival.value - 1)
            if ctx.ts_ns == mid.value:
                assert ctx.top_of_book_with_ts("UNKNOWN") == (None, None, None)
                ctx.schedule_timer(check.value)
            if ctx.ts_ns in (mid.value, check.value):
                for cid, (_, ask, observed) in zip(cids, quotes):
                    if ask is not None and observed is not None and ctx.ts_ns - observed <= 60_000_000_000:
                        ctx.submit_order(cid, "BUY", 1.0)

    def run(label: str, future: bool) -> tuple[dict, list]:
        rows = [(_SYNA, t0, arrival, 1, 100.0), (_SYNB, t0, t0, 1, 101.0), (_SYNA, mid, mid, 2, 102.0)]
        if future:
            rows.append((_SYNB, recovery, recovery, 2, 150.0))
        l2 = pd.DataFrame([
            dict(instrument_id=c, timestamp_utc=t, available_at_utc=av, sequence=seq,
                 bid_prices=[px - 1], bid_sizes=[10.0], ask_prices=[px], ask_sizes=[10.0])
            for c, t, av, seq, px in rows
        ])
        strategy = FreshOnly()
        _, rec = _run_midnight_strategy(tmp_path / label, cids, days, l2, strategy, _perp_rules())
        return strategy.seen, [(f["timestamp_utc"], f["instrument_id"], f["price"]) for f in rec.fills.to_pylist()]

    base, fills = run("prefix", False)
    full, recovered = run("future", True)
    assert {t: q for t, q in base.items() if t <= mid.value} == {t: q for t, q in full.items() if t <= mid.value}
    assert base[t0.value][0] == base[arrival.value - 1][0] == (None, None, None)
    assert base[arrival.value][0] == (99.0, 100.0, t0.value)
    assert base[mid.value] == ((101.0, 102.0, mid.value), (100.0, 101.0, t0.value))
    assert fills == [(mid, _SYNA, 102.0)]
    assert full[check.value][1] == (149.0, 150.0, recovery.value)
    assert recovered == fills + [(check, _SYNB, 150.0)]


def test_i2_i6_mixed_funding_midnight_timer_rollover(tmp_path: Path) -> None:
    days = ["2026-03-13", "2026-03-14"]
    mid = _ts(f"{days[1]}T00:00:00Z")
    start = mid - pd.Timedelta(hours=9)
    close = mid + pd.Timedelta(milliseconds=500)
    entry = mid + pd.Timedelta(seconds=1)
    cadence = {_SYNA: 1, _SYNB: 4, _SYNC: 8}
    l2 = pd.DataFrame([
        dict(instrument_id=c, timestamp_utc=t, sequence=i, bid_prices=[100.0], bid_sizes=[10.0],
             ask_prices=[100.0], ask_sizes=[10.0])
        for i, t in enumerate((start, mid), 1) for c in cadence
    ])
    funding = pd.DataFrame([
        dict(instrument_id=c, timestamp_utc=mid + pd.Timedelta(hours=h), funding_rate=0.01)
        for c, step in cadence.items() for h in range(-8, 9, step)
    ])
    rules = _perp_rules(fee_rate=0.0, carry_model={"kind": "funding_rate"})
    assert rules.carry_model.settlement_hours is None

    class Roll(CryptoPerpStrategy):
        def on_step(self, ctx: PerpContext) -> None:
            if ctx.ts_ns == start.value:
                ctx.schedule_timer(close.value)
                ctx.schedule_timer(entry.value)
                for c in cadence:
                    ctx.submit_order(c, "BUY", 1.0, spread_group_id="old")
            elif ctx.ts_ns == close.value:
                for c in cadence:
                    ctx.submit_order(c, "SELL", 1.0, spread_group_id="old", reduce_only=True)
            elif ctx.ts_ns == entry.value:
                for c in cadence:
                    assert ctx.position(c).qty == 0
                    ctx.submit_order(c, "SELL", 2.0, spread_group_id="new")

    env, rec = _run_midnight_strategy(tmp_path, list(cadence), days, l2, Roll(), rules, funding)
    for c, step in cadence.items():
        fills = [f for f in rec.fills.to_pylist() if f["instrument_id"] == c]
        assert [(f["timestamp_utc"], f["spread_group_id"], f["side"], f["qty"]) for f in fills] == [
            (start, "old", "BUY", 1.0), (close, "old", "SELL", 1.0), (entry, "new", "SELL", 2.0),
        ]
        flows = [f for f in rec.cashflows.to_pylist() if f["instrument_id"] == c]
        assert [(f["timestamp_utc"], f["session_date"], f["amount"]) for f in flows] == [
            (mid + pd.Timedelta(hours=h), days[int(h >= 0)], -1.0 if h <= 0 else 2.0)
            for h in range(-8, 9) if h % step == 0
        ]
    imp = import_execution_record(
        tmp_path / "rec", signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=10_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
            allow_close_liquidation=True, require_exact_open=False, margin_mode="cross",
            margin_rates={c: 0.1 for c in cadence}, maintenance_margin_rates={c: 0.05 for c in cadence},
            carry_model_kind="funding_rate", funding_settlement_hours=None, reconcile_target_weights=False,
        ),
    )
    assert imp.ok, f"{imp.failed_check_id}: {imp.error}"


def test_s4_i2_utc_midnight_expiry_event_and_funding_ownership(tmp_path: Path) -> None:
    """NERE-3240 I2: 00:00:00Z funding + timer expiry + new event open all settle strictly on session D+1."""
    d0, d1 = "2026-03-10", "2026-03-11"
    cids = [_SYNA, _SYNB, _SYNH]
    t0, t_mid = _ts(f"{d0}T00:00:00Z"), _ts(f"{d1}T00:00:00Z")
    marks = _marks_4h(cids, [d0, d1], lambda _c, _d, _h: (100.0, 100.0, 100.0))
    l2 = pd.DataFrame([
        dict(instrument_id=c, timestamp_utc=t0, sequence=1, bid_prices=[100.0], bid_sizes=[500.0], ask_prices=[100.0], ask_sizes=[500.0])
        for c in cids
    ] + [
        dict(instrument_id=c, timestamp_utc=t_mid, sequence=2, bid_prices=[100.0], bid_sizes=[500.0], ask_prices=[100.0], ask_sizes=[500.0])
        for c in cids
    ])
    fund = pd.DataFrame([
        {"instrument_id": _SYNH, "timestamp_utc": t_mid, "funding_rate": 0.001},
    ])
    pit = pd.DataFrame([
        {"event_ts_utc": t0, "available_at_utc": t0, "instrument_id": _SYNA, "event_id": "evt_d0", "action": "OPEN", "hold_hours": 24.0},
        {"event_ts_utc": t_mid, "available_at_utc": t_mid, "instrument_id": _SYNB, "event_id": "evt_d1", "action": "OPEN", "hold_hours": 168.0},
    ])
    env = _build_env(tmp_path / "env", cids=cids, days=[d0, d1], mark_df=marks, l2_df=l2, pit_events_df=pit, funding_df=fund)
    rules = _perp_rules(fee_rate=0.0, imr=0.1, mmr=0.05, settlement_hours=[8])
    res = run_crypto_perp_backtest(
        record_dir=tmp_path / "rec", snapshot_dir=env["snap"], signal_pack=env["signal_dir"],
        slot=env["slot"], contract_specs=env["specs"], rules=rules,
        config=CryptoPerpConfig(initial_capital=12_000.0, margin_mode="isolated"),
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
        strategy=MultiEventHedgeStrategy({"hedge_instrument": _SYNH, "allocation_fraction": 1.0 / 6.0, "hold_hours": 24.0}),
    )
    imp = import_execution_record(
        res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=12_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
            allow_close_liquidation=True, require_exact_open=False, margin_mode="isolated",
            margin_rates={c: 0.1 for c in cids}, maintenance_margin_rates={c: 0.05 for c in cids},
            liquidation_fee_rate=0.005, carry_model_kind="funding_rate", funding_settlement_hours=[8],
            reconcile_target_weights=False,
        ),
    )
    assert imp.ok, f"{imp.failed_check_id}: {imp.error}"
    assert imp.fill_session_dates is not None
    rec = read_execution_record(res.record_dir)
    fills_df = rec.fills.to_pandas()
    # 2 opens at d0 00:00Z + 2 expiry closes & 2 new opens at d1 00:00Z.
    assert len(fills_df) == 6
    mid_fills = fills_df.loc[fills_df["timestamp_utc"] == t_mid]
    assert len(mid_fills) == 4
    assert all(imp.fill_session_dates[fid] == d1 for fid in mid_fills["fill_id"].tolist())
    cfs_df = rec.cashflows.to_pandas()
    # Funding at d1 00:00Z settles on pre-close evt_d0 hedge position (+20 qty * 100 * 0.001 = -2.0) in session d1.
    assert len(cfs_df) == 1 and cfs_df["session_date"].iloc[0] == d1
    assert float(cfs_df["amount"].iloc[0]) == pytest.approx(-2.0)


def test_s4_i5_reference_strategy_cli_cache_and_param_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3240 I5: built-in MultiEventHedgeStrategy hits cache on identical rerun and invalidates run_key on 1-byte param edit."""
    d0 = "2026-03-10"
    cids = [_SYNA, _SYNH]
    t0 = _ts(f"{d0}T00:00:00Z")
    marks = _marks_4h(cids, [d0], lambda _c, _d, _h: (100.0, 100.0, 100.0))
    l2 = pd.DataFrame([
        dict(instrument_id=c, timestamp_utc=t0, sequence=1, bid_prices=[100.0], bid_sizes=[500.0], ask_prices=[100.0], ask_sizes=[500.0])
        for c in cids
    ])
    pit = pd.DataFrame([
        {"event_ts_utc": t0, "available_at_utc": t0, "instrument_id": _SYNA, "event_id": "evt_c1", "action": "OPEN"},
    ])
    env = _build_env(tmp_path / "env", cids=cids, days=[d0], mark_df=marks, l2_df=l2, pit_events_df=pit)
    rules_file = _write_rules_yaml(tmp_path / "rules.json")
    cfg_file = tmp_path / "bt_cfg.json"
    cfg_file.write_text(json.dumps({"backtest": {"rules_path": str(rules_file), "initial_capital": 12_000.0}}), encoding="utf-8")
    params_file = tmp_path / "params.json"
    params_file.write_text(json.dumps({"hedge_instrument": _SYNH, "allocation_fraction": 0.2, "hold_hours": 168.0}), encoding="utf-8")

    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps(env["bindings"]))
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *_a, **_kw: env["slot"])

    def _run_cli(run_id: str, ref: str = _STRATEGY_REF) -> dict[str, Any]:
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = harness_cli.main([
                "backtest", "--bundle", str(env["signal_dir"]), "--backend", "crypto_perp_native",
                "--strategy-ref", ref, "--strategy-params", str(params_file),
                "--config", str(cfg_file), "--output-root", str(tmp_path / "out"), "--run-id", run_id,
            ])
        payload = json.loads(buf.getvalue())
        assert rc == 0 and payload["ok"] is True, payload.get("error")
        return payload

    r1 = _run_cli("run_1")
    r2 = _run_cli("run_2", ref=f"tools.backtest_backends.crypto_perp_native.strategies.{_STRATEGY_REF}")
    assert r1["metrics"]["reused"] is False and r2["metrics"]["reused"] is True
    assert r1["metrics"]["run_key"] == r2["metrics"]["run_key"]
    assert r1["metrics"]["reconciliation"]["status"] == "not_applicable"
    assert r1["metrics"]["reconciliation"]["max_abs_deviation"] is None

    rec1_path = Path(next(a["path"] for a in r1["artifacts"] if a["artifact_type"] == "execution_record"))
    rec1_json = json.loads((rec1_path / "record.json").read_text(encoding="utf-8"))
    assert rec1_json["strategy_params_sha256"] == sha256_file(params_file)

    # 1-byte change in strategy_params invalidates run_key and updates record.json strategy_params_sha256.
    params_file.write_text(json.dumps({"hedge_instrument": _SYNH, "allocation_fraction": 0.2, "hold_hours": 167.0}), encoding="utf-8")
    r3 = _run_cli("run_3")
    assert r3["metrics"]["reused"] is False and r3["metrics"]["run_key"] != r1["metrics"]["run_key"]
    rec3_path = Path(next(a["path"] for a in r3["artifacts"] if a["artifact_type"] == "execution_record"))
    rec3_json = json.loads((rec3_path / "record.json").read_text(encoding="utf-8"))
    assert rec3_json["strategy_params_sha256"] == sha256_file(params_file)
    assert rec3_json["strategy_params_sha256"] != rec1_json["strategy_params_sha256"]


def test_s4_i6_run_capital_batch_l2_impact_and_conservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3240 I6: single-wallet run_capital_batch shows monotonic L2 depth impact across tiers with 5/5 + CB-5 pass."""
    d0 = "2026-03-10"
    cids = [_SYNA, _SYNH]
    t0, t1 = _ts(f"{d0}T00:00:00Z"), _ts(f"{d0}T04:00:00Z")
    marks = _marks_4h(cids, [d0], lambda _c, _d, _h: (100.0, 100.0, 100.0))
    # Multi-level L2 book: small orders fill at top level; larger capital tiers walk deeper levels with higher impact.
    l2 = pd.DataFrame([
        dict(
            instrument_id=_SYNA, timestamp_utc=t0, sequence=1,
            bid_prices=[100.0, 98.0, 94.0], bid_sizes=[5.0, 20.0, 500.0],
            ask_prices=[100.5, 102.5, 106.5], ask_sizes=[5.0, 20.0, 500.0],
        ),
        dict(
            instrument_id=_SYNH, timestamp_utc=t0, sequence=1,
            bid_prices=[99.5, 97.5, 93.5], bid_sizes=[5.0, 20.0, 500.0],
            ask_prices=[100.0, 102.0, 106.0], ask_sizes=[5.0, 20.0, 500.0],
        ),
        dict(
            instrument_id=_SYNA, timestamp_utc=t1, sequence=2,
            bid_prices=[100.0], bid_sizes=[1_000.0], ask_prices=[100.0], ask_sizes=[1_000.0],
        ),
        dict(
            instrument_id=_SYNH, timestamp_utc=t1, sequence=2,
            bid_prices=[100.0], bid_sizes=[1_000.0], ask_prices=[100.0], ask_sizes=[1_000.0],
        ),
    ])
    pit = pd.DataFrame([
        {"event_ts_utc": t0, "available_at_utc": t0, "instrument_id": _SYNA, "event_id": "evt_cap", "action": "OPEN", "hold_hours": 4.0},
    ])
    env = _build_env(tmp_path / "env", cids=cids, days=[d0], mark_df=marks, l2_df=l2, pit_events_df=pit)
    rules_file = _write_rules_yaml(tmp_path / "rules.json", fee_rate=0.0005, imr=0.1, mmr=0.05)
    cfg_file = tmp_path / "bt_cfg.json"
    cfg_file.write_text(json.dumps({"backtest": {"rules_path": str(rules_file)}}), encoding="utf-8")
    params_file = tmp_path / "params.json"
    params_file.write_text(json.dumps({"hedge_instrument": _SYNH, "allocation_fraction": 0.25, "hold_hours": 4.0}), encoding="utf-8")

    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps(env["bindings"]))
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *_a, **_kw: env["slot"])

    batch = run_capital_batch(
        bundle=env["signal_dir"], output_root=tmp_path / "batch_out",
        capitals=(1_200.0, 8_000.0, 40_000.0), backend="crypto_perp_native",
        config=cfg_file, strategy_ref=_STRATEGY_REF, strategy_params=str(params_file),
    )
    assert batch.all_ok, [t.error for t in batch.tiers]
    entry_sell_pxs: list[float] = []
    entry_buy_pxs: list[float] = []
    net_returns: list[float] = []
    for tier in batch.tiers:
        assert tier.exit_code == 0 and tier.annual_trading_days == pytest.approx(365.0)
        assert tier.fill_count == 4 and tier.execution_record_path is not None
        rec = read_execution_record(tier.execution_record_path)
        fdf = rec.fills.to_pandas()
        p_open = fdf.loc[(fdf["instrument_id"] == _SYNA) & (fdf["side"] == "SELL")].iloc[0]
        h_open = fdf.loc[(fdf["instrument_id"] == _SYNH) & (fdf["side"] == "BUY")].iloc[0]
        entry_sell_pxs.append(float(p_open["price"]))
        entry_buy_pxs.append(float(h_open["price"]))
        # NERE-3286 CB-G2-2 (Decision #1): slippage_rate=0 -> costs.slippage memo is 0 (depth impact lives in fill prices & PnL).
        assert float(rec.costs.to_pandas()["slippage"].sum()) == pytest.approx(0.0)
        final_eq = float(rec.equity.to_pandas()["equity"].iloc[-1])
        net_returns.append((final_eq - tier.initial_capital) / tier.initial_capital)
    # Larger capital tiers suffer strictly worse L2 fill prices and lower net return due to depth impact.
    assert entry_sell_pxs[0] > entry_sell_pxs[1] > entry_sell_pxs[2]
    assert entry_buy_pxs[0] < entry_buy_pxs[1] < entry_buy_pxs[2]
    assert net_returns[0] > net_returns[1] > net_returns[2]


def test_s4_i6_multi_venue_capitals_isolation_and_single_venue_liquidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3240 I6: explicit multi-venue venue_capitals isolates wallets; liquidation on BINANCE does not affect SYNVENUE."""
    d0 = "2026-03-10"
    cids = [_SYNA, _SYNV]
    t0, t1, t2 = _ts(f"{d0}T00:00:00Z"), _ts(f"{d0}T04:00:00Z"), _ts(f"{d0}T08:00:00Z")
    # SYNA (BINANCE) crashes at 00:00-04:00 bar (liquidates BINANCE cross wallet at t1); SYNV (SYNVENUE) stays flat at 100 and closes cleanly at t2.
    def _mfn(cid: str, _d: str, h: int) -> tuple[float, float, float]:
        if cid == _SYNA and h == 0:
            return (100.0, 140.0, 130.0)
        if cid == _SYNA:
            return (130.0, 130.0, 130.0)
        return (100.0, 100.0, 100.0)

    marks = _marks_4h(cids, [d0], _mfn)
    l2 = pd.DataFrame([
        dict(instrument_id=_SYNA, timestamp_utc=t0, sequence=1, bid_prices=[100.0], bid_sizes=[500.0], ask_prices=[100.0], ask_sizes=[500.0]),
        dict(instrument_id=_SYNV, timestamp_utc=t0, sequence=1, bid_prices=[100.0], bid_sizes=[500.0], ask_prices=[100.0], ask_sizes=[500.0]),
        dict(instrument_id=_SYNA, timestamp_utc=t1, sequence=2, bid_prices=[129.0], bid_sizes=[500.0], ask_prices=[130.0], ask_sizes=[500.0]),
        dict(instrument_id=_SYNV, timestamp_utc=t1, sequence=2, bid_prices=[100.0], bid_sizes=[500.0], ask_prices=[100.0], ask_sizes=[500.0]),
        dict(instrument_id=_SYNV, timestamp_utc=t2, sequence=3, bid_prices=[98.0], bid_sizes=[500.0], ask_prices=[98.0], ask_sizes=[500.0]),
    ])
    # Initial capital = 6000 (BINANCE=1000, SYNVENUE=5000). alloc=0.5 -> 3000 notional short on each venue.
    # On BINANCE (wallet=1000), short 30 @ 100 -> mark high 140 => unrealized -1200 => eq = -200 < mmr(210) => liquidated!
    # On SYNVENUE (wallet=5000), short 30 @ 100 -> closes at 98 => +60 profit, zero liquidation!
    pit = pd.DataFrame([
        {"event_ts_utc": t0, "available_at_utc": t0, "instrument_id": _SYNA, "event_id": "evt_bin", "action": "OPEN", "hold_hours": 8.0},
        {"event_ts_utc": t0, "available_at_utc": t0, "instrument_id": _SYNV, "event_id": "evt_syn", "action": "OPEN", "hold_hours": 8.0},
    ])
    env = _build_env(tmp_path / "env", cids=cids, days=[d0], mark_df=marks, l2_df=l2, pit_events_df=pit)
    rules_file = _write_rules_yaml(tmp_path / "rules.json", fee_rate=0.0, imr=0.1, mmr=0.05)
    cfg_file = tmp_path / "bt_cfg.json"
    cfg_file.write_text(json.dumps({
        "backtest": {
            "rules_path": str(rules_file),
            "initial_capital": 6_000.0,
            "margin_mode": "cross",
            "liquidation_fee_rate": 0.005,
            "venue_capitals": {"BINANCE": 1_000.0, "SYNVENUE": 5_000.0},
        },
    }), encoding="utf-8")
    params_file = tmp_path / "params.json"
    params_file.write_text(json.dumps({"allocation_fraction": 0.5, "stop_loss_pct": None, "hold_hours": 8.0}), encoding="utf-8")

    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps(env["bindings"]))
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *_a, **_kw: env["slot"])

    with contextlib.redirect_stdout(io.StringIO()) as buf:
        rc = harness_cli.main([
            "backtest", "--bundle", str(env["signal_dir"]), "--backend", "crypto_perp_native",
            "--strategy-ref", _STRATEGY_REF, "--strategy-params", str(params_file),
            "--config", str(cfg_file), "--output-root", str(tmp_path / "out"), "--run-id", "multi_venue",
        ])
    payload = json.loads(buf.getvalue())
    assert rc == 0 and payload["ok"] is True, payload.get("error")
    rec_path = next(a["path"] for a in payload["artifacts"] if a["artifact_type"] == "execution_record")
    rec = read_execution_record(rec_path)
    fills_df = rec.fills.to_pandas()
    cfs_df = rec.cashflows.to_pandas()
    liq_fills = fills_df.loc[fills_df["fill_id"].str.startswith("liq-close-")]
    assert liq_fills["instrument_id"].tolist() == [_SYNA]
    assert cfs_df["venue"].tolist() == ["BINANCE"] and cfs_df["kind"].tolist() == ["liquidation"]
    # SYNVENUE position survived BINANCE liquidation and closed normally on its 8h timer at price 98.0.
    synv_fills = fills_df.loc[fills_df["instrument_id"] == _SYNV]
    assert synv_fills["side"].tolist() == ["SELL", "BUY"]
    assert synv_fills["price"].tolist() == [100.0, 98.0]
    assert synv_fills["spread_group_id"].tolist() == ["evt_syn", "evt_syn"]
    # Combined EOD equity = BINANCE(1000 - 30*(130-100) - 30*130*0.005) + SYNVENUE(5000 + 30*(100-98)) = 80.5 + 5060 = 5140.5.
    assert float(rec.equity.to_pandas()["equity"].iloc[-1]) == pytest.approx(5_140.5)


def test_s4_i6_three_event_collision_online_stoploss_168h_and_counterfactual_rerun(tmp_path: Path) -> None:
    """NERE-3240 I6: 3-event same-ts shared-hedge collision + online -35% L2 stop-loss + 168h timer + drop-Top-k true counterfactual parity."""
    days = [f"2026-03-{d:02d}" for d in range(1, 10)]  # Mar 1 .. Mar 9 (covers D1 + 168h = Mar 9 00:00Z)
    cids = [_SYNA, _SYNB, _SYNC, _SYNH]
    t_d0 = _ts("2026-03-01T00:00:00Z")
    t_col = _ts("2026-03-02T00:00:00Z")   # evt_1 expires (24h) + evt_2 & evt_3 open -> 3-event collision on SYNH!
    t_sl = _ts("2026-03-03T12:00:00Z")    # SYNC spikes +40% -> evt_3 triggers online -35% L2 fill-price stop-loss!
    t_168 = _ts("2026-03-09T00:00:00Z")   # evt_2 hits exact 168h timer expiry (Mar 2 00:00Z + 168h = Mar 9 00:00Z)!

    def _mfn(cid: str, d: str, h: int) -> tuple[float, float, float]:
        t = _ts(f"{d}T{h:02d}:00:00Z")
        if cid == _SYNA and t >= t_col:
            return (90.0, 90.0, 90.0)     # evt_1 short SYNA wins +10%
        if cid == _SYNB and t >= t_168:
            return (80.0, 80.0, 80.0)     # evt_2 short SYNB wins +20% (Top-1 event)
        if cid == _SYNC and t >= t_sl:
            return (129.0, 129.0, 129.0)  # +29% vs mark 100, but -35.79% vs L2 fill VWAP 95 -> proves OrderResult.avg_price stop-loss!
        return (100.0, 100.0, 100.0)

    marks = _marks_4h(cids, days, _mfn)
    l2_rows: list[dict[str, Any]] = [
        dict(instrument_id=c, timestamp_utc=t_d0, sequence=1, bid_prices=[100.0], bid_sizes=[1_000.0], ask_prices=[100.0], ask_sizes=[1_000.0])
        for c in cids
    ]
    # At collision t_col: SYNA at 90 (close evt_1), SYNB/SYNC/SYNH at 100 (open evt_2 & evt_3; close evt_1 hedge).
    l2_rows.extend([
        dict(instrument_id=_SYNA, timestamp_utc=t_col, sequence=2, bid_prices=[90.0], bid_sizes=[1_000.0], ask_prices=[90.0], ask_sizes=[1_000.0]),
        dict(instrument_id=_SYNB, timestamp_utc=t_col, sequence=2, bid_prices=[100.0], bid_sizes=[1_000.0], ask_prices=[100.0], ask_sizes=[1_000.0]),
        # Multi-level bid on SYNC: short 20 qty sweeps 10 @ 100 + 10 @ 90 -> synchronous OrderResult.avg_price = 95.0 (not 100.0!).
        dict(instrument_id=_SYNC, timestamp_utc=t_col, sequence=2, bid_prices=[100.0, 90.0], bid_sizes=[10.0, 500.0], ask_prices=[101.0], ask_sizes=[1_000.0]),
        dict(instrument_id=_SYNH, timestamp_utc=t_col, sequence=2, bid_prices=[100.0], bid_sizes=[1_000.0], ask_prices=[100.0], ask_sizes=[1_000.0]),
        # At t_sl: SYNC ask = 129.0 -> -29% vs mark 100 (would NOT trigger -35%), but -35.79% vs actual L2 avg_price 95 -> triggers online stop-loss!
        dict(instrument_id=_SYNC, timestamp_utc=t_sl, sequence=3, bid_prices=[128.0], bid_sizes=[1_000.0], ask_prices=[129.0], ask_sizes=[1_000.0]),
        dict(instrument_id=_SYNH, timestamp_utc=t_sl, sequence=3, bid_prices=[100.0], bid_sizes=[1_000.0], ask_prices=[100.0], ask_sizes=[1_000.0]),
        # At t_168: SYNB drops to 80.0 (evt_2 168h expiry closes with big profit).
        dict(instrument_id=_SYNB, timestamp_utc=t_168, sequence=3, bid_prices=[80.0], bid_sizes=[1_000.0], ask_prices=[80.0], ask_sizes=[1_000.0]),
        dict(instrument_id=_SYNH, timestamp_utc=t_168, sequence=4, bid_prices=[100.0], bid_sizes=[1_000.0], ask_prices=[100.0], ask_sizes=[1_000.0]),
    ])
    # Include shared-hedge funding while evt_2 and evt_3 are both active on SYNH.
    fund = pd.DataFrame([
        {"instrument_id": _SYNH, "timestamp_utc": _ts("2026-03-03T00:00:00Z"), "funding_rate": 0.001},
    ])
    all_events = [
        {"event_ts_utc": t_d0, "available_at_utc": t_d0, "instrument_id": _SYNA, "event_id": "evt_1", "action": "OPEN", "hold_hours": 24.0},
        {"event_ts_utc": t_col, "available_at_utc": t_col, "instrument_id": _SYNB, "event_id": "evt_2", "action": "OPEN", "hold_hours": 168.0},
        {"event_ts_utc": t_col, "available_at_utc": t_col, "instrument_id": _SYNC, "event_id": "evt_3", "action": "OPEN", "hold_hours": 168.0},
    ]
    rules = _perp_rules(fee_rate=0.0005, imr=0.5, mmr=0.1, settlement_hours=[8])
    cfg = CryptoPerpConfig(initial_capital=12_000.0, margin_mode="isolated")
    strat_params = {"hedge_instrument": _SYNH, "allocation_fraction": 1.0 / 6.0, "stop_loss_pct": 0.35, "hold_hours": 168.0}

    def _run_events(tag: str, events: list[dict[str, Any]]) -> tuple[Any, Any, dict[str, Any]]:
        env = _build_env(
            tmp_path / tag, cids=cids, days=days, mark_df=marks, l2_df=pd.DataFrame(l2_rows),
            pit_events_df=pd.DataFrame(events), funding_df=fund, write_aux_to_db=False,
        )
        res = run_crypto_perp_backtest(
            record_dir=tmp_path / f"rec_{tag}", snapshot_dir=env["snap"], signal_pack=env["signal_dir"],
            slot=env["slot"], contract_specs=env["specs"], rules=rules, config=cfg,
            bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
            snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
            strategy=MultiEventHedgeStrategy(strat_params),
        )
        imp = import_execution_record(
            res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
            market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
            options=ImportVerificationOptions(
                initial_capital=12_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
                allow_close_liquidation=True, require_exact_open=False, margin_mode="isolated",
                margin_rates={c: 0.5 for c in cids}, maintenance_margin_rates={c: 0.1 for c in cids},
                liquidation_fee_rate=0.005, carry_model_kind="funding_rate", funding_settlement_hours=[8],
                reconcile_target_weights=False,
            ),
        )
        assert imp.ok, f"{tag}: {imp.failed_check_id}: {imp.error}"
        return read_execution_record(res.record_dir), imp, env

    base_rec, base_imp, base_env = _run_events("base", all_events)
    fdf = base_rec.fills.to_pandas()

    # 1) Same-timestamp 3-event collision on shared hedge SYNH at t_col: 1 close (evt_1) + 2 opens (evt_2, evt_3).
    col_hedge = fdf.loc[(fdf["timestamp_utc"] == t_col) & (fdf["instrument_id"] == _SYNH)]
    assert len(col_hedge) == 3
    assert col_hedge["spread_group_id"].tolist() == ["evt_1", "evt_2", "evt_3"]
    assert col_hedge["side"].tolist() == ["SELL", "BUY", "BUY"]
    assert col_hedge["leg_id"].tolist() == ["hedge", "hedge", "hedge"]
    # Partial close accuracy on shared hedge at t_col and t_sl (< $0.01 notional discrepancy vs opened qty).
    for gid in ("evt_1", "evt_2", "evt_3"):
        g_h = fdf.loc[(fdf["spread_group_id"] == gid) & (fdf["instrument_id"] == _SYNH)]
        opened_q = float(g_h.loc[g_h["side"] == "BUY", "qty"].sum())
        closed_q = float(g_h.loc[g_h["side"] == "SELL", "qty"].sum())
        assert abs(opened_q - closed_q) * 100.0 < 0.01

    # 2) evt_3 filled at L2 VWAP 95.0 (asymmetric 19.0 hedge qty vs evt_2's 20.0), stopped out online at t_sl (ask 129.0 -> -35.79% vs avg_price 95.0).
    e3_open_p = fdf.loc[(fdf["spread_group_id"] == "evt_3") & (fdf["leg_id"] == "primary") & (fdf["timestamp_utc"] == t_col)].iloc[0]
    e3_open_h = fdf.loc[(fdf["spread_group_id"] == "evt_3") & (fdf["leg_id"] == "hedge") & (fdf["timestamp_utc"] == t_col)].iloc[0]
    assert float(e3_open_p["price"]) == pytest.approx(95.0)
    assert float(e3_open_h["qty"]) == pytest.approx(19.0)
    e3_close = fdf.loc[(fdf["spread_group_id"] == "evt_3") & (fdf["timestamp_utc"] > t_col)]
    assert set(e3_close["timestamp_utc"]) == {t_sl} and set(e3_close["leg_id"]) == {"primary", "hedge"}
    e2_close = fdf.loc[(fdf["spread_group_id"] == "evt_2") & (fdf["timestamp_utc"] > t_col)]
    assert set(e2_close["timestamp_utc"]) == {t_168} and set(e2_close["leg_id"]) == {"primary", "hedge"}

    # 3) Post-hoc drop-Top-1 attribution using importer-confirmed fill sessions (including exact per-group cashflow & PnL golden checks).
    attr = analyze_drop_top_k(
        base_rec, k=1, book=12_000.0, capital_base=12_000.0, mode="attribution",
        session_calendar=base_env["cal"], verified_fill_sessions=base_imp.fill_session_dates,
    )
    assert attr.total_events == 3
    assert attr.dropped_event_ids == ("evt_2",)
    assert {e.event_id: e.cashflow_pnl for e in attr.ranked_events} == pytest.approx(
        {"evt_1": 0.0, "evt_2": -2.0, "evt_3": -1.90}, abs=1e-9,
    )
    assert {e.event_id: e.event_pnl for e in attr.ranked_events} == pytest.approx(
        {"evt_1": 196.10, "evt_2": 394.20, "evt_3": -686.04}, abs=0.005,
    )
    total_eq_pnl = float(base_rec.equity.to_pandas()["pnl"].sum())
    assert abs(sum(e.event_pnl for e in attr.ranked_events) - total_eq_pnl) < 0.01

    # 4) True counterfactual rerun: filter out Top-1 event (evt_2) from pit_events and re-simulate from scratch.
    filtered_events = [ev for ev in all_events if ev["event_id"] != attr.dropped_event_ids[0]]
    cf_rec, _, _ = _run_events("counterfactual", filtered_events)
    cf = analyze_drop_top_k(
        base_rec, k=1, book=12_000.0, capital_base=12_000.0, mode="counterfactual_rerun",
        counterfactual_record=cf_rec, session_calendar=base_env["cal"],
        verified_fill_sessions=base_imp.fill_session_dates,
    )
    assert cf.mode == "counterfactual_rerun" and cf.dropped_event_ids == ("evt_2",)
    assert "evt_2" not in set(cf_rec.fills.to_pandas()["spread_group_id"].tolist())
    # With deep flat L2 and fixed initial-capital sizing, post-hoc attribution & true counterfactual net PnL match < $0.01!
    cf_total_pnl = float(cf_rec.equity.to_pandas()["pnl"].sum())
    assert abs(cf_total_pnl - (total_eq_pnl - attr.dropped_pnl)) < 0.01
    assert cf.adjusted_metrics.returns == pytest.approx(attr.adjusted_metrics.returns, abs=1e-6)
    assert cf.adjusted_metrics.annual_trading_days == pytest.approx(365.0)


def test_s4_i6_online_stoploss_liquidation_race_and_orphan_hedge_unwind(tmp_path: Path) -> None:
    """NERE-3240 I6: concurrent -35% online stop-loss & isolated MMR liquidation runs Phase 2 liq first, unwinds orphan hedge with reduce_only, zero reverse open."""
    d0 = "2026-03-10"
    cids = [_SYNA, _SYNH]
    t0, t1 = _ts(f"{d0}T00:00:00Z"), _ts(f"{d0}T04:00:00Z")

    def _mfn(cid: str, _d: str, h: int) -> tuple[float, float, float]:
        # Short SYNA @ 100 (imr=0.1 -> iso_margin=200, mmr=0.05). Mark spikes to 140 -> iso_eq=-600 < mmr(140) -> liquidated at t1!
        if cid == _SYNA and h == 0:
            return (100.0, 140.0, 138.0)
        if cid == _SYNA:
            return (138.0, 138.0, 138.0)
        return (100.0, 100.0, 100.0)

    marks = _marks_4h(cids, [d0], _mfn)
    l2 = pd.DataFrame([
        dict(instrument_id=_SYNA, timestamp_utc=t0, sequence=1, bid_prices=[100.0], bid_sizes=[500.0], ask_prices=[100.0], ask_sizes=[500.0]),
        dict(instrument_id=_SYNH, timestamp_utc=t0, sequence=1, bid_prices=[100.0], bid_sizes=[500.0], ask_prices=[100.0], ask_sizes=[500.0]),
        dict(instrument_id=_SYNA, timestamp_utc=t1, sequence=2, bid_prices=[137.0], bid_sizes=[500.0], ask_prices=[138.0], ask_sizes=[500.0]),
        dict(instrument_id=_SYNH, timestamp_utc=t1, sequence=2, bid_prices=[100.0], bid_sizes=[500.0], ask_prices=[100.0], ask_sizes=[500.0]),
    ])
    # Also inject a same-ts CLOSE event at t1 to test race against Phase 2 liquidation.
    pit = pd.DataFrame([
        {"event_ts_utc": t0, "available_at_utc": t0, "instrument_id": _SYNA, "event_id": "evt_race", "action": "OPEN"},
        {"event_ts_utc": t1, "available_at_utc": t1, "instrument_id": _SYNA, "event_id": "evt_race", "action": "CLOSE"},
    ])
    env = _build_env(tmp_path / "env", cids=cids, days=[d0], mark_df=marks, l2_df=l2, pit_events_df=pit)
    rules = _perp_rules(fee_rate=0.0005, imr=0.1, mmr=0.05)
    res = run_crypto_perp_backtest(
        record_dir=tmp_path / "rec", snapshot_dir=env["snap"], signal_pack=env["signal_dir"],
        slot=env["slot"], contract_specs=env["specs"], rules=rules,
        config=CryptoPerpConfig(initial_capital=12_000.0, margin_mode="isolated", liquidation_fee_rate=0.005),
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
        strategy=MultiEventHedgeStrategy({"hedge_instrument": _SYNH, "allocation_fraction": 1.0 / 6.0, "stop_loss_pct": 0.35, "hold_hours": 168.0}),
    )
    imp = import_execution_record(
        res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=12_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
            allow_close_liquidation=True, require_exact_open=False, margin_mode="isolated",
            margin_rates={c: 0.1 for c in cids}, maintenance_margin_rates={c: 0.05 for c in cids},
            liquidation_fee_rate=0.005, reconcile_target_weights=False,
        ),
    )
    assert imp.ok, f"{imp.failed_check_id}: {imp.error}"
    rec = read_execution_record(res.record_dir)
    fdf = rec.fills.to_pandas()
    # Exact 4 fills: open SYNA (SELL), open SYNH (BUY), liquidate SYNA (liq-close BUY), unwind orphan SYNH (SELL reduce_only).
    assert len(fdf) == 4
    assert fdf["fill_id"].iloc[2].startswith("liq-close-") and fdf["instrument_id"].iloc[2] == _SYNA
    assert fdf["instrument_id"].iloc[3] == _SYNH and fdf["side"].iloc[3] == "SELL" and fdf["spread_group_id"].iloc[3] == "evt_race"
    # Final daily positions are strictly 0.0 on both legs (no reverse open, no orphan hedge).
    dp = rec.daily_positions.to_pandas()
    assert all(abs(q) < 1e-12 for q in dp["qty"].tolist())


@pytest.mark.parametrize("action", ["STOP", "CLOSE"])
def test_partial_exit_retries_on_next_book(tmp_path: Path, action: str) -> None:
    """NERE-3240 Gate 1 R1 P1-1 (I6): group close intent persists after partial L2 exit until both legs reach zero."""
    day = "2026-03-10"
    t0, t1, t2 = [_ts(f"{day}T{h:02d}:00:00Z") for h in (0, 4, 8)]
    cids = [_SYNA, _SYNH]
    marks = _marks_4h(cids, [day], lambda *_: (100.0, 100.0, 100.0))
    l2 = pd.DataFrame([
        dict(
            instrument_id=c, timestamp_utc=t, sequence=i, bid_prices=[100.0],
            ask_prices=[140.0 if action == "STOP" and c == _SYNA and t == t1 else 100.0],
            bid_sizes=[depth], ask_sizes=[depth],
        )
        for i, (t, depth) in enumerate(((t0, 50.0), (t1, 5.0), (t2, 50.0)), 1) for c in cids
    ])
    pit = [dict(event_ts_utc=t0, available_at_utc=t0, instrument_id=_SYNA, event_id="evt", action="OPEN")]
    if action == "CLOSE":
        pit.append(dict(pit[0], event_ts_utc=t1, available_at_utc=t1, action="CLOSE"))
    env = _build_env(tmp_path / "env", cids=cids, days=[day], mark_df=marks, l2_df=l2, pit_events_df=pd.DataFrame(pit))
    res = run_crypto_perp_backtest(
        record_dir=tmp_path / "rec", snapshot_dir=env["snap"], signal_pack=env["signal_dir"],
        slot=env["slot"], contract_specs=env["specs"], rules=_perp_rules(fee_rate=0.0, imr=0.5),
        config=CryptoPerpConfig(initial_capital=12_000.0, margin_mode="isolated"),
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
        strategy=MultiEventHedgeStrategy({"hedge_instrument": _SYNH, "hold_hours": 0.0}),
    )
    assert read_execution_record(res.record_dir).daily_positions["qty"].to_pylist() == [0.0, 0.0]


@pytest.mark.parametrize(
    "scenario",
    [
        "no_hedge_quote",
        "zero_hedge_fill",
        "partial_hedge_fill",
        "primary_unwind_rejected_then_retried",
        "intentional_single_leg",
    ],
)
def test_s4_i6_multi_event_hedge_orphan_protection_and_retries(tmp_path: Path, scenario: str) -> None:
    """NERE-3266 (I6): strict hedge_intended separation, orphan unwind on no-quote/zero/partial hedge fill, and controlled retry after close rejection."""
    day = "2026-03-10"
    t0, t1, t2 = [_ts(f"{day}T{h:02d}:00:00Z") for h in (0, 4, 8)]
    cids = [_SYNA, _SYNH]

    if scenario == "no_hedge_quote":
        # Direct strategy check: pre-open missing hedge quote aborts cleanly; post-open vanished quote unwinds primary.
        from types import MappingProxyType
        from tools.backtest_backends.crypto_perp_native.strategy import (
            InstrumentView, OrderResult, PitEvent, PositionView,
        )

        for post_open_vanish in (False, True):
            qtys: dict[str, dict[str, float]] = {_SYNA: {}, _SYNH: {}}
            submits: list[tuple[str, str, float, bool]] = []
            specs = {
                c: InstrumentView(c, "BINANCE", 1.0, 0.001, 0.001, 10.0, 0.5, 0.1)
                for c in cids
            }

            def _submit(cid: str, side: str, qty: float, *, leg_id: str | None = None,
                        spread_group_id: str | None = None, reduce_only: bool = False,
                        limit_price: float | None = None) -> OrderResult:
                submits.append((cid, side, qty, reduce_only))
                sign = 1.0 if side == "BUY" else -1.0
                gid = spread_group_id or ""
                qtys[cid][gid] = qtys[cid].get(gid, 0.0) + sign * qty
                return OrderResult(qty, 100.0, 0.0, f"f{len(submits)}", None)

            def _tob(cid: str) -> tuple[float | None, float | None]:
                if cid == _SYNA:
                    return (100.0, 100.0)
                if post_open_vanish and not submits:
                    return (100.0, 100.0)
                return (None, None)

            def _pos(cid: str) -> PositionView:
                g = {k: v for k, v in qtys[cid].items() if abs(v) > 1e-12}
                return PositionView(cid, sum(g.values()), 100.0, 0.0, int(t0.value), MappingProxyType(g))

            strat = MultiEventHedgeStrategy({"hedge_instrument": _SYNH, "allocation_fraction": 1.0 / 6.0, "hold_hours": 8.0})
            ev = PitEvent(int(t0.value), int(t0.value), int(t0.value), _SYNA, "evt_nq", MappingProxyType({"action": "OPEN"}))
            ctx = PerpContext(
                ts_ns=int(t0.value), session_date=day, initial_capital=12_000.0,
                venue_capitals={"BINANCE": 12_000.0}, events=(ev,),
                wallet_fn=lambda _v=None: 12_000.0, free_margin_fn=lambda _v=None: 12_000.0,
                position_fn=_pos, spec_fn=lambda c: specs[c], tob_fn=_tob,
                mark_fn=lambda c: 100.0 if c == _SYNA else None,
                timer_fn=lambda _ts: None, submit_fn=_submit,
            )
            assert ctx.top_of_book_with_ts(_SYNA) == (100.0, 100.0, None)
            strat.on_step(ctx)
            assert abs(_pos(_SYNA).qty) < 1e-12 and abs(_pos(_SYNH).qty) < 1e-12
            assert strat._active == {}
            if not post_open_vanish:
                assert submits == []
            else:
                assert len(submits) == 2 and submits[1][3] is True
        return

    marks = _marks_4h(cids, [day], lambda *_: (100.0, 100.0, 100.0))
    pit = pd.DataFrame([
        {"event_ts_utc": t0, "available_at_utc": t0, "instrument_id": _SYNA, "event_id": "evt_1", "action": "OPEN", "hold_hours": 8.0},
    ])
    policy = "reject"
    strat_params: dict[str, Any] = {"hedge_instrument": _SYNH, "allocation_fraction": 1.0 / 6.0, "hold_hours": 8.0}

    if scenario == "zero_hedge_fill":
        # SYNH has a valid top-of-book quote at t0, but insufficient L2 depth (5 < 20 under reject policy) -> 0 fill -> primary unwinds immediately at t0.
        l2 = pd.DataFrame([
            dict(instrument_id=_SYNA, timestamp_utc=t0, sequence=1, bid_prices=[100.0], bid_sizes=[100.0], ask_prices=[100.0], ask_sizes=[100.0]),
            dict(instrument_id=_SYNH, timestamp_utc=t0, sequence=1, bid_prices=[100.0], bid_sizes=[100.0], ask_prices=[100.0], ask_sizes=[5.0]),
        ])
    elif scenario == "partial_hedge_fill":
        # Partial L2 policy: SYNH only fills 5.0 of 20.0 target -> both SYNA (20.0) and partial SYNH (5.0) unwind immediately.
        policy = "partial"
        l2 = pd.DataFrame([
            dict(instrument_id=_SYNA, timestamp_utc=t0, sequence=1, bid_prices=[100.0], bid_sizes=[100.0], ask_prices=[100.0], ask_sizes=[100.0]),
            dict(instrument_id=_SYNH, timestamp_utc=t0, sequence=1, bid_prices=[100.0], bid_sizes=[100.0], ask_prices=[100.0], ask_sizes=[5.0]),
        ])
    elif scenario == "primary_unwind_rejected_then_retried":
        # SYNA opens 20.0 on bid; SYNH fails (5 < 20 under reject policy); SYNA ask has 0.0001 depth at t0 so first reduce_only unwind is rejected;
        # fresh SYNA ask depth arrives at t1 -> controlled retry flattens primary cleanly.
        l2 = pd.DataFrame([
            dict(instrument_id=_SYNA, timestamp_utc=t0, sequence=1, bid_prices=[100.0], bid_sizes=[20.0], ask_prices=[100.0], ask_sizes=[0.0001]),
            dict(instrument_id=_SYNH, timestamp_utc=t0, sequence=1, bid_prices=[100.0], bid_sizes=[100.0], ask_prices=[100.0], ask_sizes=[5.0]),
            dict(instrument_id=_SYNA, timestamp_utc=t1, sequence=2, bid_prices=[100.0], bid_sizes=[100.0], ask_prices=[100.0], ask_sizes=[100.0]),
            dict(instrument_id=_SYNH, timestamp_utc=t1, sequence=2, bid_prices=[100.0], bid_sizes=[100.0], ask_prices=[100.0], ask_sizes=[100.0]),
        ])
    else:
        # intentional_single_leg: hedge_intended=False (no hedge_instrument, hedge_ratio=0.0, and hedge==primary).
        l2 = pd.DataFrame([
            dict(instrument_id=c, timestamp_utc=t, sequence=i, bid_prices=[100.0], bid_sizes=[100.0], ask_prices=[100.0], ask_sizes=[100.0])
            for i, t in enumerate((t0, t1, t2), 1) for c in cids
        ])
        for tag, params in (
            ("no_hedge_cid", {"allocation_fraction": 1.0 / 6.0, "hold_hours": 8.0}),
            ("zero_ratio", {"hedge_instrument": _SYNH, "hedge_ratio": 0.0, "allocation_fraction": 1.0 / 6.0, "hold_hours": 8.0}),
            ("same_cid", {"hedge_instrument": _SYNA, "allocation_fraction": 1.0 / 6.0, "hold_hours": 8.0}),
        ):
            env = _build_env(tmp_path / tag, cids=cids, days=[day], mark_df=marks, l2_df=l2, pit_events_df=pit)
            res = run_crypto_perp_backtest(
                record_dir=tmp_path / f"rec_{tag}", snapshot_dir=env["snap"], signal_pack=env["signal_dir"],
                slot=env["slot"], contract_specs=env["specs"], rules=_perp_rules(fee_rate=0.0, imr=0.5),
                config=CryptoPerpConfig(initial_capital=12_000.0, margin_mode="isolated"),
                bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
                snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
                strategy=MultiEventHedgeStrategy(params),
            )
            fdf = read_execution_record(res.record_dir).fills.to_pandas()
            assert fdf["instrument_id"].tolist() == [_SYNA, _SYNA]
            assert fdf["timestamp_utc"].tolist() == [t0, t2]  # Held full 8h; NOT falsely unwound as orphan at t0/t1!
            assert fdf["side"].tolist() == ["SELL", "BUY"]
        return

    env = _build_env(tmp_path / scenario, cids=cids, days=[day], mark_df=marks, l2_df=l2, pit_events_df=pit)
    res = run_crypto_perp_backtest(
        record_dir=tmp_path / f"rec_{scenario}", snapshot_dir=env["snap"], signal_pack=env["signal_dir"],
        slot=env["slot"], contract_specs=env["specs"], rules=_perp_rules(fee_rate=0.0, imr=0.5),
        config=CryptoPerpConfig(initial_capital=12_000.0, margin_mode="isolated", l2_insufficient_depth_policy=policy),
        bundle_hash=env["bundle"].bundle_hash, signal_file_sha256=env["signal_sha"],
        snapshot_manifest_sha256=env["snap"].manifest_sha256, backend_config_sha256=_CFG_SHA,
        strategy=MultiEventHedgeStrategy(strat_params),
    )
    imp = import_execution_record(
        res.record_dir, signal_pack=env["signal_dir"], snapshot_manifest=env["snap"],
        market_db=env["db_path"], data_bindings=env["bindings"], slot=env["slot"],
        options=ImportVerificationOptions(
            initial_capital=12_000.0, fill_model="l2_orderbook", valuation_price_source="mark_price",
            allow_close_liquidation=True, require_exact_open=False, margin_mode="isolated",
            margin_rates={c: 0.5 for c in cids}, maintenance_margin_rates={c: 0.1 for c in cids},
            liquidation_fee_rate=0.005, reconcile_target_weights=False,
        ),
    )
    assert imp.ok, f"{scenario}: {imp.failed_check_id}: {imp.error}"
    rec = read_execution_record(res.record_dir)
    fdf = rec.fills.to_pandas()
    dp = rec.daily_positions.to_pandas()
    assert all(abs(q) < 1e-12 for q in dp["qty"].tolist())
    if scenario == "zero_hedge_fill":
        assert fdf["instrument_id"].tolist() == [_SYNA, _SYNA]
        assert fdf["timestamp_utc"].tolist() == [t0, t0]
        assert fdf["side"].tolist() == ["SELL", "BUY"]
    elif scenario == "partial_hedge_fill":
        # Open SYNA (-20), partial open SYNH (+5), immediate unwind SYNA (+20) and SYNH (-5) all at t0.
        assert len(fdf) == 4 and set(fdf["timestamp_utc"]) == {t0}
        for cid in cids:
            net = float((fdf.loc[fdf["instrument_id"] == cid, "qty"] * fdf.loc[fdf["instrument_id"] == cid, "side"].map({"BUY": 1.0, "SELL": -1.0})).sum())
            assert abs(net) < 1e-12
    elif scenario == "primary_unwind_rejected_then_retried":
        assert fdf["instrument_id"].tolist() == [_SYNA, _SYNA]
        assert fdf["timestamp_utc"].tolist() == [t0, t1]  # Rejected at t0, retried and flattened at t1!
        assert fdf["side"].tolist() == ["SELL", "BUY"]
