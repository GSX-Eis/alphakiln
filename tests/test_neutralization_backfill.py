"""Canonical unit and invariant tests for Scheme B 4-mode neutralization backfill."""
from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import duckdb
import numpy as np
import pandas as pd
import pytest

from backtest_and_analysis.analysis_runner.daily_evaluation import _required_future_sessions
from tools.agent_harness.neutralization_backfill import backfill_bar_neutralizations
from backtest_and_analysis.price_fetcher import PriceFetcher
from calendar_test_support import seed_calendar
from factor_synthesis.core.single_factor_neutralization import (
    NEUTRALIZATION_MODES, build_neutralization_metadata, generate_neutralized_variants,
)
from market_db_samples import declare_market_db
from slots.jq_ashare_local import build_jq_ashare_local
from tools.agent_harness.time_series_analysis import (
    build_attribution_neutralization_meta, ingest_legacy_daily_evaluations,
    publish_legacy_daily_evaluation_variants,
)
from backtest_and_analysis.bar_evaluation import query_bar_evaluations
from utils.batch_shared_data import BatchSharedDataContext
from utils.market_db.identity import bind_market_db_fingerprint, slot_market_db_identity
from utils.market_factor import MarketFactorValueStore
from utils.market_factor.identity import build_identity_record, compute_factor_identity_hash


def _snapshot_tree(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()}


def _seed_market_db(
    db_path: Path, dates: pd.DatetimeIndex, stocks: list[str], *,
    seed: int = 42, paused_stock: str | None = None, paused_dates: set[pd.Timestamp] | None = None,
    perturb_from: int | None = None, calendar_end: str = "2024-01-20",
) -> None:
    rng = np.random.default_rng(seed)
    closes = 10.0 * np.exp(np.cumsum(rng.normal(0.001, 0.015, size=(len(dates), len(stocks))), axis=0))
    caps = 20.0 + rng.normal(0.0, 1.2, size=(len(dates), len(stocks)))
    if perturb_from is not None:
        closes[perturb_from:] *= 3.5
        caps[perturb_from:] -= 5.0
    industries = (["IND_A"] * 6 + ["IND_B"] * 6 + ["IND_C"] * 2 + ["IND_D"] * 2 + [None] * 4)[:len(stocks)]
    paused_set = paused_dates or set()
    price_rows, fund_rows, ind_rows = [], [], []
    for di, d in enumerate(dates):
        for si, s in enumerate(stocks):
            is_paused = (paused_stock == s and d in paused_set)
            c = float(closes[di, si])
            price_rows.append((d.date(), s, c * 0.995, c * 1.01, c * 0.99, c, 0.0 if is_paused else 1e5, 0.0 if is_paused else c * 1e5, 1.0, bool(is_paused), False, False))
            fund_rows.append((d.date(), s, float(caps[di, si])))
            ind_rows.append((d.date(), s, industries[si % len(industries)]))
    price_df = pd.DataFrame(price_rows, columns=["date", "stock_code", "open", "high", "low", "close", "volume", "money", "factor", "paused", "is_st", "is_new_stock"])
    fund_df = pd.DataFrame(fund_rows, columns=["date", "stock_code", "natural_log_of_market_cap"])
    ind_df = pd.DataFrame(ind_rows, columns=["date", "stock_code", "sw_l1_code"])
    with duckdb.connect(str(db_path), config={"threads": 1}) as conn:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2024-01-01", calendar_end)
        for name, df in (("_px", price_df), ("_fd", fund_df), ("_im", ind_df)):
            conn.register(name, df)
        conn.execute("CREATE TABLE price_data_daily AS SELECT CAST(date AS DATE) AS date, stock_code, open, high, low, close, volume, money, factor, paused, is_st, is_new_stock FROM _px")
        conn.execute("CREATE TABLE factor_data AS SELECT CAST(date AS DATE) AS date, stock_code, natural_log_of_market_cap FROM _fd")
        conn.execute("CREATE TABLE industry_membership AS SELECT CAST(date AS DATE) AS date, stock_code, CAST(sw_l1_code AS VARCHAR) AS sw_l1_code FROM _im")


def _write_factor_to_store(store: MarketFactorValueStore, db_path: Path, *, factor_id: str, factor_df: pd.DataFrame, batch_id: str = "seed_batch") -> str:
    start_s, end_s = factor_df.index.min().strftime("%Y-%m-%d"), factor_df.index.max().strftime("%Y-%m-%d")
    with duckdb.connect(str(db_path), read_only=True) as conn:
        slot = build_jq_ashare_local(conn, start=start_s, end=end_s)
    grid = slot.calendar.bar_grid("1d", start_s, end_s)
    ts_by_session = dict(zip(grid["session_id"].astype(str), grid["timestamp_utc"]))
    ident, payload = compute_factor_identity_hash(
        factor_id=factor_id, factor_class=f"tests.{factor_id}", source_sha256="a" * 64, params={},
        frequency="1d", session_view="ETH", analysis_mode="cross_sectional", bucket_strategy="session",
        calendar_hash=slot.calendar.calendar_hash, slot_id=slot.slot_id, slot_config_hash="b" * 64,
        adjustment_policy="none", slot_data_fingerprint=bind_market_db_fingerprint({"fixture": batch_id}, slot_market_db_identity(slot)),
        code_version="synthetic",
    )
    rows = [{
        "factor_id": factor_id, "factor_identity_hash": ident, "frequency": "1d", "session_view": "ETH",
        "instrument_id": s, "timestamp_utc": ts_by_session[d.strftime("%Y-%m-%d")], "session_id": d.strftime("%Y-%m-%d"),
        "factor_value": float(factor_df.loc[d, s]), "source_build_id": "fixture",
        "calendar_hash": slot.calendar.calendar_hash, "code_version": "synthetic",
        "created_at": pd.Timestamp("2024-02-01", tz="UTC"), "batch_id": batch_id,
    } for d in factor_df.index for s in factor_df.columns]
    store.append_factor_values(
        pd.DataFrame(rows),
        identity_record=build_identity_record(factor_identity_hash=ident, payload=payload, code_version_source="test"),
        calendar=slot.calendar,
    )
    return ident


def _run_direct_pipeline(
    market_db: Path, results_db: Path, pub_dir: Path, *, factor_id: str,
    compute_factor: Callable[[], pd.DataFrame], modes: tuple[str, ...] = NEUTRALIZATION_MODES,
) -> None:
    factor_df = compute_factor()
    start_s, end_s = factor_df.index.min().strftime("%Y-%m-%d"), factor_df.index.max().strftime("%Y-%m-%d")
    stocks = list(factor_df.columns)
    ctx, fetcher = BatchSharedDataContext(preload_common_daily=False), PriceFetcher(market_db, "price_data_daily")
    try:
        with duckdb.connect(str(market_db), read_only=True) as conn:
            exp = ctx.get_or_load_neutralization_exposures(conn, start_date=start_s, end_date=end_s, stocks=stocks, db_path=market_db, price_table="price_data_daily")
        gen_modes = tuple(dict.fromkeys(("raw", *modes)))
        all_variants = generate_neutralized_variants(factor_df, modes=gen_modes, pool_mask=None, tradable_rows=exp.tradable_rows, market_cap_wide=exp.market_cap_wide, industry_wide=exp.industry_wide, min_stocks=5)
        raw_factor_df = all_variants["raw"]
        variants = {m: all_variants[m] for m in modes}
        neu_meta = {m: build_neutralization_metadata(m, exposure_revision=exp.exposure_revision, min_stocks=5) for m in modes}
        attr_neu_meta = build_attribution_neutralization_meta(exposure_revision=exp.exposure_revision, min_stocks=5)
        pricing = fetcher.fetch(stocks, start_s, end_s, future_periods=_required_future_sessions((1,), 1))
        publish_legacy_daily_evaluation_variants(
            pub_dir, pricing=pricing, variants=variants, neutralization_meta=neu_meta,
            raw_factor_df=raw_factor_df, attribution_neutralization_meta=attr_neu_meta,
            price_fetcher=fetcher, factor_id=factor_id, pool_name="static", horizons=(1,), entry_offset_bars=1, n_quantiles=2,
        )
        ingest_legacy_daily_evaluations(pub_dir, results_db, expected_count=len(modes), run_id="direct")
    finally:
        fetcher.close()
        ctx.close()


def _compare_numeric_rows(rows_a: list[dict], rows_b: list[dict], keys: tuple[str, ...]) -> None:
    assert len(rows_a) == len(rows_b) and len(rows_a) > 0
    for ra, rb in zip(rows_a, rows_b):
        for k in keys:
            va, vb = ra.get(k), rb.get(k)
            if isinstance(va, (int, float)) or isinstance(vb, (int, float)):
                if va is None or vb is None:
                    assert va is vb
                else:
                    np.testing.assert_allclose(float(va), float(vb), rtol=0.0, atol=1e-10, equal_nan=True)
            else:
                assert va == vb


def _assert_labels_equal(run_a: dict, run_b: dict, common_dates: set[str]) -> None:
    load = lambda r: (df := pd.read_csv(r["per_bar_labels_path"])).loc[df["signal_timestamp"].astype(str).str[:10].isin(common_dates)].sort_values(["signal_timestamp", "instrument_id", "horizon_bars"]).reset_index(drop=True)
    la, lb = load(run_a), load(run_b)
    assert len(la) > 0
    pd.testing.assert_frame_equal(la[["signal_timestamp", "instrument_id", "horizon_bars", "status"]], lb[["signal_timestamp", "instrument_id", "horizon_bars", "status"]])
    np.testing.assert_allclose(la["factor_value"].to_numpy(dtype=float), lb["factor_value"].to_numpy(dtype=float), rtol=0.0, atol=1e-10, equal_nan=True)
    np.testing.assert_allclose(la["return_pct"].to_numpy(dtype=float), lb["return_pct"].to_numpy(dtype=float), rtol=0.0, atol=1e-10, equal_nan=True)


def _assert_parity(db_a: Path, db_b: Path, modes: tuple[str, ...]) -> None:
    qa, qb = query_bar_evaluations(db_a), query_bar_evaluations(db_b)
    by_a, by_b = {r["neutralization_mode"]: r for r in qa["runs"]}, {r["neutralization_mode"]: r for r in qb["runs"]}
    assert set(by_a.keys()) == set(by_b.keys()) == set(modes)
    for mode in modes:
        ra, rb = by_a[mode], by_b[mode]
        assert Path(rb["summary_path"]).is_file() and ra["data_identity"]["neutralization"] == rb["data_identity"]["neutralization"]
        for tbl, cols in (
            ("ic_by_horizon", ("horizon_bars", "mean_ic", "median_ic", "icir", "valid_count")),
            ("quantile_stats", ("horizon_bars", "quantile", "mean_return_pct", "sample_count", "total_sample_count")),
            ("cross_sections", ("signal_timestamp", "horizon_bars", "spearman_ic", "valid_count")),
        ):
            _compare_numeric_rows([r for r in qa[tbl] if r["identity_hash"] == ra["identity_hash"]], [r for r in qb[tbl] if r["identity_hash"] == rb["identity_hash"]], cols)


@pytest.fixture(scope="module")
def _backfill_panel(tmp_path_factory):
    base = tmp_path_factory.mktemp("nere3012_panel")
    dates = pd.bdate_range("2024-01-02", periods=10)
    stocks = [f"{i + 1:06d}.XSHE" for i in range(12)]
    factor_df = pd.DataFrame(np.random.default_rng(123).normal(0.0, 1.0, size=(len(dates), len(stocks))), index=dates, columns=stocks, dtype=float)
    paused_stock, paused_dates = stocks[0], {pd.Timestamp("2024-01-05"), pd.Timestamp("2024-01-08"), pd.Timestamp("2024-01-09")}
    market_db, perturbed_db = base / "market.duckdb", base / "market_perturbed.duckdb"
    _seed_market_db(market_db, dates, stocks, paused_stock=paused_stock, paused_dates=paused_dates)
    _seed_market_db(perturbed_db, dates, stocks, paused_stock=paused_stock, paused_dates=paused_dates, perturb_from=7)
    return base, dates, stocks, factor_df, market_db, perturbed_db, paused_stock, paused_dates


def _run_parity_and_skip(market_db: Path, tmp_path: Path, factor_df: pd.DataFrame, modes: tuple[str, ...], delay_s: float) -> tuple[int, int, float, float]:
    db_a, db_b = tmp_path / "direct.duckdb", tmp_path / "backfill.duckdb"
    store_b = MarketFactorValueStore.beside_results_database(db_b)
    _write_factor_to_store(store_b, market_db, factor_id="DemoFactor", factor_df=factor_df)
    before_store, calls = _snapshot_tree(store_b.root), {"count": 0}

    def _compute_fn() -> pd.DataFrame:
        calls["count"] += 1
        if delay_s > 0:
            time.sleep(delay_s)
        return factor_df

    t0 = time.perf_counter()
    _run_direct_pipeline(market_db, db_a, tmp_path / "pub_a", factor_id="DemoFactor", compute_factor=_compute_fn, modes=modes)
    direct_sec, direct_calls = time.perf_counter() - t0, calls["count"]
    t1 = time.perf_counter()
    summary = backfill_bar_neutralizations(market_db=market_db, results_db=db_b, factor_ids=["DemoFactor"], neutralization_modes=modes, horizons=(1,), n_quantiles=2, min_stocks=5, run_id="parity")
    backfill_sec, backfill_calls = time.perf_counter() - t1, calls["count"] - direct_calls
    assert summary["inserted_count"] == len(modes) and summary["noop_count"] == 0
    assert _snapshot_tree(store_b.root) == before_store and direct_calls == 1 and backfill_calls == 0
    if delay_s > 0:
        assert backfill_sec < direct_sec
    _assert_parity(db_a, db_b, modes)
    return direct_calls, backfill_calls, direct_sec, backfill_sec


def test_i5_parity_light_and_skip_recompute(_backfill_panel, tmp_path) -> None:
    """I5-Parity (light): wired factor compute hook is called once directly, zero times on backfill."""
    _, _, _, factor_df, market_db, *_ = _backfill_panel
    _run_parity_and_skip(market_db, tmp_path, factor_df.iloc[:5], ("raw",), delay_s=0.0)


@pytest.mark.slow
def test_i5_full_four_mode_parity_and_skip_recompute(_backfill_panel, tmp_path) -> None:
    """I5-Parity (full 4-mode): full snapshot parity + measured direct vs backfill speedup."""
    _, _, _, factor_df, market_db, *_ = _backfill_panel
    direct_c, backfill_c, direct_s, backfill_s = _run_parity_and_skip(market_db, tmp_path, factor_df, NEUTRALIZATION_MODES, delay_s=0.5)
    print(f"PARITY_BENCH direct_calls={direct_c} backfill_calls={backfill_c} direct_sec={direct_s:.3f} backfill_sec={backfill_s:.3f}")


@pytest.mark.parametrize("case", ["truncate", "perturb"])
def test_i1_light_prefix_labels(_backfill_panel, tmp_path, case: str) -> None:
    """I1 (light): full vs truncated/perturbed per_bar_labels match on common exit window."""
    _, dates, _, factor_df, market_db, perturbed_db, *_ = _backfill_panel
    sub = factor_df.iloc[:8]
    common_dates = {str(d.date()) for d in dates[:4]}
    db_f, db_o = tmp_path / "full.duckdb", tmp_path / f"{case}.duckdb"
    _write_factor_to_store(MarketFactorValueStore.beside_results_database(db_f), market_db, factor_id="Pit", factor_df=sub)
    if case == "truncate":
        _write_factor_to_store(MarketFactorValueStore.beside_results_database(db_o), market_db, factor_id="Pit", factor_df=sub)
        other_kw = dict(market_db=market_db, end_date=dates[5].strftime("%Y-%m-%d"))
    else:
        mut = sub.copy()
        mut.iloc[7:] = 1e6
        _write_factor_to_store(MarketFactorValueStore.beside_results_database(db_o), perturbed_db, factor_id="Pit", factor_df=mut, batch_id="pert")
        other_kw = dict(market_db=perturbed_db)
    opts = dict(factor_ids=["Pit"], neutralization_modes=("raw",), horizons=(1,), n_quantiles=2, min_stocks=5)
    backfill_bar_neutralizations(market_db=market_db, results_db=db_f, **opts)
    backfill_bar_neutralizations(results_db=db_o, **other_kw, **opts)
    _assert_labels_equal(query_bar_evaluations(db_f)["runs"][0], query_bar_evaluations(db_o)["runs"][0], common_dates)


@pytest.mark.slow
def test_i1_full_four_mode_prefix_labels(_backfill_panel, tmp_path) -> None:
    """I1 (full 4-mode): full vs truncated & future-perturbed match on cross-sections & labels."""
    _, dates, _, factor_df, market_db, perturbed_db, *_ = _backfill_panel
    common_dates = {str(d.date()) for d in dates[:4]}
    db_f, db_t, db_p = tmp_path / "f.duckdb", tmp_path / "t.duckdb", tmp_path / "p.duckdb"
    _write_factor_to_store(MarketFactorValueStore.beside_results_database(db_f), market_db, factor_id="Pit", factor_df=factor_df)
    _write_factor_to_store(MarketFactorValueStore.beside_results_database(db_t), market_db, factor_id="Pit", factor_df=factor_df)
    mut = factor_df.copy()
    mut.iloc[7:] = 1e6
    _write_factor_to_store(MarketFactorValueStore.beside_results_database(db_p), perturbed_db, factor_id="Pit", factor_df=mut, batch_id="pert")
    opts = dict(factor_ids=["Pit"], horizons=(1,), n_quantiles=2, min_stocks=5)
    backfill_bar_neutralizations(market_db=market_db, results_db=db_f, **opts)
    backfill_bar_neutralizations(market_db=market_db, results_db=db_t, end_date=dates[5].strftime("%Y-%m-%d"), **opts)
    backfill_bar_neutralizations(market_db=perturbed_db, results_db=db_p, **opts)
    qf, qt, qp = query_bar_evaluations(db_f), query_bar_evaluations(db_t), query_bar_evaluations(db_p)
    for mode in NEUTRALIZATION_MODES:
        rf = next(r for r in qf["runs"] if r["neutralization_mode"] == mode)
        for qo in (qt, qp):
            ro = next(r for r in qo["runs"] if r["neutralization_mode"] == mode)
            _assert_labels_equal(rf, ro, common_dates)
            cs = lambda q, h: [r for r in q["cross_sections"] if r["identity_hash"] == h and str(r["signal_timestamp"])[:10] in common_dates]
            _compare_numeric_rows(cs(qf, rf["identity_hash"]), cs(qo, ro["identity_hash"]), ("signal_timestamp", "horizon_bars", "spearman_ic", "valid_count"))


def test_incremental_light_noop(_backfill_panel, tmp_path) -> None:
    """Idempotent (light): raw -> (raw, industry) gives 1 inserted / 1 noop (4-mode rerun in slow suite)."""
    _, _, _, factors, market, *_ = _backfill_panel
    db = tmp_path / "inc_light.duckdb"
    _write_factor_to_store(MarketFactorValueStore.beside_results_database(db), market, factor_id="Demo", factor_df=factors.iloc[:6])
    opts = dict(market_db=market, results_db=db, horizons=(1,), n_quantiles=2, min_stocks=5, run_id="fixed")
    assert backfill_bar_neutralizations(**opts, neutralization_modes=["raw"])["inserted_count"] == 1
    inc = backfill_bar_neutralizations(**opts, neutralization_modes=["raw", "industry"])
    assert (inc["inserted_count"], inc["noop_count"]) == (1, 1)


@pytest.mark.slow
def test_incremental_backfill_then_four_noops(_backfill_panel, tmp_path) -> None:
    """R3 regression: 4-mode incremental backfill (3/1) then rerun (0/4) preserves evidence & Scheme B."""
    _, _, _, factors, market, *_ = _backfill_panel
    db = tmp_path / "incremental.duckdb"
    store = MarketFactorValueStore.beside_results_database(db)
    _write_factor_to_store(store, market, factor_id="Demo", factor_df=factors.iloc[:8])
    before_store = _snapshot_tree(store.root)
    opts = dict(market_db=market, results_db=db, horizons=(1,), n_quantiles=2, min_stocks=5, run_id="fixed")
    assert backfill_bar_neutralizations(**opts, neutralization_modes=["raw"])["inserted_count"] == 1
    ev = Path(query_bar_evaluations(db)["runs"][0]["summary_path"])
    before_ev = ev.read_bytes()
    inc = backfill_bar_neutralizations(**opts)
    assert (inc["inserted_count"], inc["noop_count"]) == (3, 1)
    assert {r["neutralization_mode"]: r["status"] for r in inc["factors"][0]["runs"]} == dict(raw="noop", industry="inserted", market_cap="inserted", both="inserted")
    again = backfill_bar_neutralizations(**opts)
    assert (again["inserted_count"], again["noop_count"]) == (0, 4) and len(query_bar_evaluations(db)["runs"]) == 4
    assert ev.read_bytes() == before_ev and _snapshot_tree(store.root) == before_store


def test_backfill_keeps_last_signal_labels(_backfill_panel, tmp_path) -> None:
    """R1 #1: backfill extends pricing to cover forward returns of the last signal date."""
    _, dates, _, factors, market, *_ = _backfill_panel
    db = tmp_path / "tail.duckdb"
    _write_factor_to_store(MarketFactorValueStore.beside_results_database(db), market, factor_id="Demo", factor_df=factors.iloc[:8])
    backfill_bar_neutralizations(market_db=market, results_db=db, horizons=(1,), n_quantiles=2, min_stocks=5)
    result = query_bar_evaluations(db)
    by_hash = {r["identity_hash"]: r["neutralization_mode"] for r in result["runs"]}
    assert {by_hash[r["identity_hash"]] for r in result["cross_sections"] if str(r["signal_timestamp"])[:10] == str(dates[7].date()) and r["valid_count"] == 12 and r["spearman_ic"] is not None} == set(NEUTRALIZATION_MODES)


def test_named_pool_requires_membership_and_i4_reentry(_backfill_panel, tmp_path) -> None:
    """R1 #2 / I4: reject unknown named pool without mask; explicit mask enforces exit/reentry counts."""
    _, dates, stocks, factors, market, *_ = _backfill_panel
    bad_db, ok_db = tmp_path / "pool.duckdb", tmp_path / "reentry.duckdb"
    _write_factor_to_store(MarketFactorValueStore.beside_results_database(bad_db), market, factor_id="Demo", factor_df=factors.iloc[:6])
    with pytest.raises(ValueError, match="pool"):
        backfill_bar_neutralizations(market_db=market, results_db=bad_db, pool_name="unknown_pit_pool", horizons=(1,), n_quantiles=2, min_stocks=5)
    assert not bad_db.exists()
    pool_mask = pd.DataFrame(True, index=dates, columns=stocks, dtype=bool)
    pool_mask.loc[[pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")], stocks[1]] = False
    _write_factor_to_store(MarketFactorValueStore.beside_results_database(ok_db), market, factor_id="Reentry", factor_df=factors.iloc[:6])
    backfill_bar_neutralizations(market_db=market, results_db=ok_db, pool_name="custom_pit", pool_mask=pool_mask, neutralization_modes=("raw", "industry"), horizons=(1,), n_quantiles=2, min_stocks=5)
    qi = query_bar_evaluations(ok_db)
    mode_by_h = {r["identity_hash"]: r["neutralization_mode"] for r in qi["runs"]}
    counts = {(mode_by_h[cs["identity_hash"]], str(cs["signal_timestamp"])[:10]): cs["valid_count"] for cs in qi["cross_sections"]}
    for mode in ("raw", "industry"):
        assert counts[(mode, "2024-01-02")] == 11 and counts[(mode, "2024-01-03")] == 11 and counts[(mode, "2024-01-04")] == 12


def test_backfill_rejects_mixed_db(_backfill_panel, tmp_path) -> None:
    """R1 #3: reject Scheme B factor values sourced from a different market database (incl. dry_run)."""
    _, dates, stocks, factors, market, *_ = _backfill_panel
    other, db = tmp_path / "other.duckdb", tmp_path / "mixed.duckdb"
    _seed_market_db(other, dates[:6], stocks, seed=43)
    with duckdb.connect(str(other)) as conn:
        conn.execute("DROP TABLE main.market_db_profile")
        declare_market_db(conn, "cn_equity", db_id="backfill_other")
    _write_factor_to_store(MarketFactorValueStore.beside_results_database(db), market, factor_id="Demo", factor_df=factors.iloc[:6])
    for dry in (False, True):
        with pytest.raises(ValueError, match="market database"):
            backfill_bar_neutralizations(market_db=other, results_db=db, horizons=(1,), neutralization_modes=["raw"], n_quantiles=2, min_stocks=5, dry_run=dry)
    assert not db.exists()


def test_dry_run_after_raw_ingest(_backfill_panel, tmp_path) -> None:
    """R1 #4: dry-run on existing modern DB matches exact evaluation identity without writes."""
    _, _, _, factors, market, *_ = _backfill_panel
    db = tmp_path / "preview.duckdb"
    _write_factor_to_store(MarketFactorValueStore.beside_results_database(db), market, factor_id="Demo", factor_df=factors.iloc[:6])
    options = dict(market_db=market, results_db=db, horizons=(1,), n_quantiles=2, min_stocks=5)
    backfill_bar_neutralizations(neutralization_modes=["raw"], **options)
    original = db.read_bytes()
    plan = backfill_bar_neutralizations(dry_run=True, **options)["plan"][0]
    assert plan["pending_modes_hint"] == ["industry", "market_cap", "both"] and db.read_bytes() == original


def test_preview_distinguishes_same_name_factor_versions(_backfill_panel, tmp_path) -> None:
    """R2 #1: dry-run distinguishes different Scheme B versions sharing the same factor_id."""
    _, _, _, factors, market, *_ = _backfill_panel
    db = tmp_path / "preview_identity.duckdb"
    store = MarketFactorValueStore.beside_results_database(db)
    sub = factors.iloc[:6]
    first = _write_factor_to_store(store, market, factor_id="Demo", factor_df=sub, batch_id="first")
    second = _write_factor_to_store(store, market, factor_id="Demo", factor_df=-sub, batch_id="second")
    assert first != second
    opts = dict(market_db=market, results_db=db, horizons=(1,), neutralization_modes=["raw"], n_quantiles=2, min_stocks=5)
    assert backfill_bar_neutralizations(factor_identity_hashes=first, **opts)["inserted_count"] == 1
    before = db.read_bytes()
    plan = backfill_bar_neutralizations(factor_identity_hashes=second, dry_run=True, **opts)["plan"][0]
    assert plan["pending_modes_hint"] == ["raw"] and db.read_bytes() == before


def test_preview_tracks_publication_code_version(_backfill_panel, tmp_path) -> None:
    """R3 #1: dry-run includes code_version / result_schema_version / execution_bars_sha256."""
    _, _, _, factors, market, *_ = _backfill_panel
    db = tmp_path / "code_revision.duckdb"
    _write_factor_to_store(MarketFactorValueStore.beside_results_database(db), market, factor_id="Demo", factor_df=factors.iloc[:6])
    opts = dict(market_db=market, results_db=db, horizons=(1,), neutralization_modes=["raw"], n_quantiles=2, min_stocks=5)
    with patch("utils.code_version.resolve_code_version", return_value=("a" * 40, "git")):
        assert backfill_bar_neutralizations(**opts)["inserted_count"] == 1
    before = db.read_bytes()
    with patch("utils.code_version.resolve_code_version", return_value=("b" * 40, "git")):
        plan = backfill_bar_neutralizations(**opts, dry_run=True)["plan"][0]
        assert db.read_bytes() == before
        assert backfill_bar_neutralizations(**opts)["inserted_count"] == 1
    assert plan["existing_modes_hint"] == [] and plan["pending_modes_hint"] == ["raw"]


def test_same_run_id_retry_keeps_committed_evidence(_backfill_panel, tmp_path) -> None:
    """R2 #2: retrying with the same run_id uses a fresh attempt dir and preserves evidence."""
    _, _, _, factors, market, *_ = _backfill_panel
    db = tmp_path / "retry.duckdb"
    _write_factor_to_store(MarketFactorValueStore.beside_results_database(db), market, factor_id="Demo", factor_df=factors.iloc[:6])
    opts = dict(market_db=market, results_db=db, horizons=(1,), neutralization_modes=["raw"], n_quantiles=2, min_stocks=5, run_id="stable")
    assert backfill_bar_neutralizations(**opts)["inserted_count"] == 1
    evidence = Path(query_bar_evaluations(db)["runs"][0]["summary_path"])
    before = evidence.read_bytes()
    retry = backfill_bar_neutralizations(**opts)
    assert (retry["inserted_count"], retry["noop_count"]) == (0, 1) and evidence.read_bytes() == before and len(query_bar_evaluations(db)["runs"]) == 1


def test_single_exposure_load_and_write_boundaries(_backfill_panel, tmp_path) -> None:
    """Skip-Recompute batch exposure caching + read-only target boundary protection."""
    _, _, _, factor_df, market_db, *_ = _backfill_panel
    results_db = tmp_path / "batch.duckdb"
    store = MarketFactorValueStore.beside_results_database(results_db)
    _write_factor_to_store(store, market_db, factor_id="A1", factor_df=factor_df.iloc[:6], batch_id="b1")
    _write_factor_to_store(store, market_db, factor_id="A2", factor_df=factor_df.iloc[:6] * 2.0, batch_id="b2")
    orig_load, calls = BatchSharedDataContext.get_or_load_neutralization_exposures, {"count": 0}
    with patch.object(BatchSharedDataContext, "get_or_load_neutralization_exposures", lambda self, *a, **kw: (calls.__setitem__("count", calls["count"] + 1), orig_load(self, *a, **kw))[1]):
        res = backfill_bar_neutralizations(market_db=market_db, results_db=results_db, factor_ids=["A1", "A2"], neutralization_modes=("raw",), horizons=(1,), n_quantiles=2, min_stocks=5)
    assert calls["count"] == 1 and res["inserted_count"] == 2
    sym_market = tmp_path / "market_link.duckdb"
    sym_market.symlink_to(market_db)
    for bad_target, match in (
        (sym_market, "differ from read-only market_db"),
        (store.root / "inside.duckdb", "Scheme B store"),
        (tmp_path / "state" / "prod.duckdb", "protected"),
    ):
        with pytest.raises(ValueError, match=match):
            backfill_bar_neutralizations(market_db=market_db, results_db=bad_target, factor_store_root=store.root, horizons=(1,), n_quantiles=2, min_stocks=5)


@pytest.mark.parametrize("missing_kind", ["tables", "cap_column"])
def test_backfill_rejects_missing_exposure_schema(tmp_path: Path, missing_kind: str) -> None:
    """CB2-bf: missing exposure table or required column fails fast with zero DB writes."""
    dates = pd.bdate_range("2024-01-02", periods=6)
    stocks = [f"{i + 1:06d}.XSHE" for i in range(12)]
    market_db = tmp_path / f"m_{missing_kind}.duckdb"
    _seed_market_db(market_db, dates, stocks, seed=7)
    with duckdb.connect(str(market_db)) as conn:
        if missing_kind == "tables":
            conn.execute("DROP TABLE industry_membership")
            conn.execute("DROP TABLE factor_data")
            match = "Missing required exposure table"
        else:
            conn.execute("CREATE OR REPLACE TABLE factor_data AS SELECT date, stock_code, 1.0 AS other_col FROM factor_data")
            match = "missing required column"
    factor_df = pd.DataFrame(np.random.default_rng(3).normal(size=(len(dates), len(stocks))), index=dates, columns=stocks)
    results_db = tmp_path / f"r_{missing_kind}.duckdb"
    _write_factor_to_store(MarketFactorValueStore.beside_results_database(results_db), market_db, factor_id="BadSchema", factor_df=factor_df)
    with pytest.raises(ValueError, match=match):
        backfill_bar_neutralizations(market_db=market_db, results_db=results_db, horizons=(1,), n_quantiles=2, min_stocks=5)
    assert not results_db.exists()


def test_backfill_short_all_four_modes(tmp_path: Path) -> None:
    """CB5-sparse (fast): 3x16=48 obs succeeds for all 4 modes without MaxLossExceededError."""
    dates = pd.bdate_range("2024-01-02", periods=4)
    stocks = [f"{i + 1:06d}.XSHE" for i in range(16)]
    factor_df = pd.DataFrame(
        np.random.default_rng(11).normal(size=(3, len(stocks))),
        index=dates[:3], columns=stocks, dtype=float,
    )
    market_db = tmp_path / "ms_short_48.duckdb"
    _seed_market_db(market_db, dates, stocks, seed=21, calendar_end="2024-02-15")
    results_db = tmp_path / "rs_short_48.duckdb"
    _write_factor_to_store(MarketFactorValueStore.beside_results_database(results_db), market_db, factor_id="Sparse", factor_df=factor_df)
    summary = backfill_bar_neutralizations(
        market_db=market_db, results_db=results_db, pool_name="static",
        horizons=(1,), n_quantiles=2, min_stocks=5,
    )
    assert summary["inserted_count"] == 4 and summary["noop_count"] == 0


@pytest.mark.slow
def test_backfill_sparse_rotating_pool_all_four_modes(tmp_path: Path) -> None:
    """CB5-sparse (slow): 22x12 rotating pool (4.55% density) succeeds for all 4 modes."""
    dates = pd.bdate_range("2024-01-02", periods=23)
    stocks = [f"{i + 1:06d}.XSHE" for i in range(264)]
    rng = np.random.default_rng(17)
    arr = np.full((22, len(stocks)), np.nan, dtype=float)
    mask_arr = np.zeros((22, len(stocks)), dtype=bool)
    for di in range(22):
        start = di * 12
        arr[di, start:start + 12] = rng.normal(size=12)
        mask_arr[di, start:start + 12] = True
    factor_df = pd.DataFrame(arr, index=dates[:22], columns=stocks, dtype=float)
    pool_mask = pd.DataFrame(mask_arr, index=dates[:22], columns=stocks, dtype=bool)
    market_db = tmp_path / "ms_rotating_sparse.duckdb"
    _seed_market_db(market_db, dates, stocks, seed=21, calendar_end="2024-02-15")
    results_db = tmp_path / "rs_rotating_sparse.duckdb"
    _write_factor_to_store(MarketFactorValueStore.beside_results_database(results_db), market_db, factor_id="Sparse", factor_df=factor_df)
    summary = backfill_bar_neutralizations(
        market_db=market_db, results_db=results_db, pool_name="rot",
        pool_mask=pool_mask, horizons=(1,), n_quantiles=2, min_stocks=5,
    )
    assert summary["inserted_count"] == 4 and summary["noop_count"] == 0


def test_named_pool_prefix_invariance(tmp_path: Path) -> None:
    """I1: named PIT pool membership is prefix-invariant under truncation & future-period perturbation."""
    import json
    from tools.agent_harness.neutralization_backfill import _load_named_pool_mask

    dates = pd.bdate_range("2024-01-01", periods=15)
    stocks = ["000001.XSHE", "000002.XSHE", "000003.XSHE"]
    market, perturbed = tmp_path / "market.duckdb", tmp_path / "market_pert.duckdb"
    _seed_market_db(market, dates, stocks, seed=31, calendar_end="2024-02-05")
    _seed_market_db(perturbed, dates, stocks, seed=31, perturb_from=10, calendar_end="2024-02-05")
    cfg = tmp_path / "pool.json"
    cfg.write_text(json.dumps({"dynamic_pools": {
        "w": {"rebalance_schedule": "weekly", "max_stocks": 1, "sort_by": "natural_log_of_market_cap"},
        "m": {"rebalance_schedule": "monthly", "max_stocks": 1, "sort_by": "natural_log_of_market_cap"},
    }}), encoding="utf-8")

    def mask(db_path: Path, pool_name: str, days: pd.DatetimeIndex) -> pd.DataFrame:
        with duckdb.connect(str(db_path), read_only=True) as conn:
            return _load_named_pool_mask(
                conn, pool_name=pool_name, pool_config_path=cfg, dates=days, stocks=stocks,
                fundamental_table="factor_data", price_table="price_data_daily", data_config_path=None,
            ).reindex(columns=stocks, fill_value=False)

    # Weekly schedule matches query_window across complete weeks and ignores future-week perturbations.
    w_full = mask(market, "w", dates)
    pd.testing.assert_frame_equal(w_full.iloc[:10], mask(market, "w", dates[:10]))
    pd.testing.assert_frame_equal(w_full.iloc[:10], mask(perturbed, "w", dates).iloc[:10])
    # Monthly schedule (complete_period + include_previous) is invariant under arbitrary truncation & future mutation.
    m_full = mask(market, "m", dates)
    pd.testing.assert_frame_equal(m_full.iloc[:6], mask(market, "m", dates[:6]))
    pd.testing.assert_frame_equal(m_full.iloc[:10], mask(perturbed, "m", dates).iloc[:10])


def _seed_three_week_pit_panel(tmp_path: Path):
    import json

    dates = pd.bdate_range("2024-01-01", periods=16)
    stocks = [f"{i + 1:06d}.XSHE" for i in range(12)]
    market_db = tmp_path / "cli_market.duckdb"
    _seed_market_db(market_db, dates, stocks, seed=31, calendar_end="2024-02-05")
    with duckdb.connect(str(market_db)) as conn:
        conn.execute("UPDATE factor_data SET natural_log_of_market_cap = 25.0 WHERE stock_code = ? AND date <= DATE '2024-01-05'", [stocks[0]])
        conn.execute("UPDATE factor_data SET natural_log_of_market_cap = -200.0 WHERE stock_code = ? AND date BETWEEN DATE '2024-01-08' AND DATE '2024-01-12'", [stocks[0]])
        conn.execute("UPDATE factor_data SET natural_log_of_market_cap = 25.0 WHERE stock_code = ? AND date >= DATE '2024-01-15'", [stocks[0]])
    factor_dates = dates[2:15]
    factor_df = pd.DataFrame(np.random.default_rng(32).normal(size=(len(factor_dates), len(stocks))), index=factor_dates, columns=stocks)
    expected_mask = pd.DataFrame(True, index=factor_dates, columns=stocks, dtype=bool)
    expected_mask.loc[factor_dates < "2024-01-05", :] = False
    expected_mask.loc[(factor_dates >= "2024-01-10") & (factor_dates < "2024-01-17"), stocks[0]] = False
    pool_cfg = tmp_path / "pools.json"
    pool_cfg_bytes = json.dumps({"dynamic_pools": {"probe-pit": {
        "enabled": True,
        "filters": [{"field": "natural_log_of_market_cap", "operator": ">", "value": -100.0}],
        "rebalance_schedule": "weekly",
    }}}).encode("utf-8")
    pool_cfg.write_bytes(pool_cfg_bytes)
    return market_db, stocks, factor_df, expected_mask, pool_cfg, pool_cfg_bytes


def test_ipc_exposures_survive_worker_pricing(tmp_path: Path) -> None:
    """Gate1-R2 B1 (CB-4): exposure cache is never evicted by pricing under tight shared budget."""
    from contextlib import closing
    from backtest_and_analysis.analysis_runner.daily_evaluation import _fetch_batch_pricing

    dates = pd.bdate_range("2024-01-01", periods=10)
    stocks = [f"{i + 1:06d}.XSHE" for i in range(16)]
    db = tmp_path / "market.duckdb"
    _seed_market_db(db, dates, stocks, calendar_end="2024-01-21")
    start, end = "2024-01-01", "2024-01-10"
    cfg = dict(duckdb_path=str(db), price_table="price_data_daily")
    pools = (stocks[:12], stocks[4:])
    with duckdb.connect(str(db), read_only=True) as conn, closing(BatchSharedDataContext()) as sizing:
        def exposure(ctx, codes):
            return ctx.get_or_load_neutralization_exposures(
                conn, db_path=db, price_table=cfg["price_table"], start_date=start, end_date=end, stocks=codes,
            )
        exposure(sizing, stocks)
        _fetch_batch_pricing(cfg, pools[0], start, end, 2, shared_context=sizing)
        stats = sizing.stats()
        limit = max(stats["current_exposure_bytes"], stats["current_pricing_bytes"]) + 10
        with closing(BatchSharedDataContext(max_panel_memory_mb=limit / 1024**2)) as parent:
            exposure(parent, stocks)
            with closing(BatchSharedDataContext.from_ipc(parent.export_to_ipc(tmp_path / "ipc"))) as worker:
                for codes in pools:
                    _fetch_batch_pricing(cfg, codes, start, end, 2, shared_context=worker)
                    exposure(worker, codes)
                assert parent.stats()["exposure_misses"] == 1 and worker.stats()["exposure_misses"] == 0
                assert worker.stats()["current_shared_bytes"] <= limit
            # Serial path in same context also preserves the union exposure across pricing fetches.
            for codes in pools:
                _fetch_batch_pricing(cfg, codes, start, end, 2, shared_context=parent)
                exposure(parent, codes)
            assert parent.stats()["exposure_misses"] == 1 and parent.stats()["current_shared_bytes"] <= limit


def test_cli_backfill_named_pit_pool_config(tmp_path: Path) -> None:
    """R3-CB8 (fast, I4/I5): CLI --pool-config matches research entry DynamicStockPoolManager."""
    import json
    from backtest_and_analysis.analysis_runner.batch_workers import parse_dynamic_pool_config
    from backtest_and_analysis.analysis_runner.factor_execution import _extract_pool_stock_filters
    from tools.agent_harness.cli import main as cli_main
    from tools.agent_harness.neutralization_backfill import _load_named_pool_mask
    from utils.dynamic_stock_pool import DynamicStockPoolManager, apply_date_level_pool_filter_to_wide_df

    market_db, stocks, factor_df, expected_mask, pool_cfg, pool_cfg_bytes = _seed_three_week_pit_panel(tmp_path)
    results_cli = tmp_path / "cli_results.duckdb"
    out_root = tmp_path / "cli_out"
    _write_factor_to_store(MarketFactorValueStore.beside_results_database(results_cli), market_db, factor_id="CliPit", factor_df=factor_df)
    rc_bad = cli_main(["backfill-bar-neutralization", "--market-db", str(market_db), "--results-db", str(results_cli), "--pool-name", "unknown", "--output-root", str(out_root)])
    assert rc_bad == 2
    rc_alias = cli_main(["backfill-bar-neutralization", "--market-db", str(market_db), "--results-db", str(results_cli), "--pool-name", "probe-pit", "--pool-config", str(pool_cfg), "--json-out", str(pool_cfg), "--output-root", str(out_root), "--run-id", "pit_alias", "--dry-run"])
    assert rc_alias == 2 and pool_cfg.read_bytes() == pool_cfg_bytes
    rc_dry = cli_main(["backfill-bar-neutralization", "--market-db", str(market_db), "--results-db", str(results_cli), "--pool-name", "probe-pit", "--pool-config", str(pool_cfg), "--horizons", "1", "--n-quantiles", "2", "--min-stocks", "5", "--output-root", str(out_root), "--run-id", "pit_dry", "--dry-run"])
    assert rc_dry == 0 and not results_cli.exists()
    with duckdb.connect(str(market_db), read_only=True) as conn:
        actual_mask = _load_named_pool_mask(conn, pool_name="probe-pit", pool_config_path=pool_cfg, dates=factor_df.index, stocks=stocks, fundamental_table="factor_data", price_table="price_data_daily", data_config_path=None)
        pc = parse_dynamic_pool_config(json.loads(pool_cfg_bytes.decode("utf-8")))[0]
        research_pools = DynamicStockPoolManager(
            db_connection=conn, fundamental_table="factor_data", price_table="price_data_daily",
        ).get_stock_pools_for_period(
            "2024-01-03", "2024-01-19", _extract_pool_stock_filters(pc),
            pc.get("max_stocks"), pc.get("sort_by"), pc.get("ascending", False),
            rebalance_period_months=pc.get("rebalance_period_months", 1),
            rebalance_schedule=pc.get("rebalance_schedule", "quarterly"),
        )
        research_mask = apply_date_level_pool_filter_to_wide_df(
            pd.DataFrame(1.0, index=factor_df.index, columns=stocks), research_pools
        ).notna().reindex(columns=stocks, fill_value=False)
        short_dates = factor_df.loc[:"2024-01-04"].index
        short_actual = _load_named_pool_mask(
            conn, pool_name="probe-pit", pool_config_path=pool_cfg,
            dates=short_dates, stocks=stocks, fundamental_table="factor_data",
            price_table="price_data_daily", data_config_path=None,
        )
        short_research_pools = DynamicStockPoolManager(
            db_connection=conn, fundamental_table="factor_data", price_table="price_data_daily",
        ).get_stock_pools_for_period(
            "2024-01-03", "2024-01-04", _extract_pool_stock_filters(pc),
            pc.get("max_stocks"), pc.get("sort_by"), pc.get("ascending", False),
            rebalance_period_months=pc.get("rebalance_period_months", 1),
            rebalance_schedule=pc.get("rebalance_schedule", "quarterly"),
        )
        short_research_mask = apply_date_level_pool_filter_to_wide_df(
            pd.DataFrame(1.0, index=short_dates, columns=stocks), short_research_pools
        ).notna().reindex(columns=stocks, fill_value=False)
    assert actual_mask.sum(axis=1).iloc[:3].tolist() == [0, 0, 12]
    assert bool(actual_mask.loc["2024-01-05", stocks[0]]) and not bool(actual_mask.loc["2024-01-10", stocks[0]]) and bool(actual_mask.loc["2024-01-17", stocks[0]])
    pd.testing.assert_frame_equal(actual_mask, research_mask)
    pd.testing.assert_frame_equal(actual_mask, expected_mask)
    # Legacy weekly (boundary=query_window, short_period=last_session) right-edge I5 parity with research entry:
    assert short_actual.sum(axis=1).tolist() == [0, 12]
    assert short_research_mask.sum(axis=1).tolist() == [0, 12]
    pd.testing.assert_frame_equal(short_actual, short_research_mask)


def test_non_raw_backfill_persists_raw_digest(_backfill_panel, tmp_path) -> None:
    """BF-1: non-raw backfill persists raw_factor_values_sha256 & attribution_group_hash."""
    _, _, _, factors, market, *_ = _backfill_panel
    db = tmp_path / "result.duckdb"
    _write_factor_to_store(MarketFactorValueStore.beside_results_database(db),
                           market, factor_id="Demo", factor_df=factors)
    result = backfill_bar_neutralizations(market_db=market, results_db=db,
        factor_ids=["Demo"], neutralization_modes=["industry"],
        horizons=(1,), n_quantiles=2, min_stocks=5)
    assert result["inserted_count"] == 1
    run, = query_bar_evaluations(db)["runs"]
    assert run["neutralization_mode"] == "industry"
    assert len(run["data_identity"]["raw_factor_values_sha256"]) == 64
    assert len(run["data_identity"]["attribution_group_hash"]) == 64


def test_raw_backfill_tracks_attribution_parameters(_backfill_panel, tmp_path) -> None:
    """BF-4: changing shared min_group isolates raw dry-run and backfill identities."""
    _, _, _, factors, market, *_ = _backfill_panel
    db = tmp_path / "attr_params.duckdb"
    _write_factor_to_store(MarketFactorValueStore.beside_results_database(db), market, factor_id="Demo", factor_df=factors.iloc[:6])
    opts = dict(market_db=market, results_db=db, neutralization_modes=["raw"], horizons=(1,), n_quantiles=2, min_stocks=5)
    first = backfill_bar_neutralizations(**opts, min_group=2, run_id="mg2")
    assert first["inserted_count"] == 1
    before = db.read_bytes()
    plan = backfill_bar_neutralizations(**opts, min_group=5, dry_run=True)["plan"][0]
    assert plan["pending_modes_hint"] == ["raw"] and plan["existing_modes_hint"] == [] and db.read_bytes() == before
    second = backfill_bar_neutralizations(**opts, min_group=5, run_id="mg5")
    assert second["inserted_count"] == 1
    runs = query_bar_evaluations(db)["runs"]
    assert len(runs) == 2
    assert len({r["identity_hash"] for r in runs}) == 2
    assert len({r["data_identity"]["attribution_group_hash"] for r in runs}) == 2
    for r in runs:
        for key in ("raw_factor_values_sha256", "attribution_group_hash"):
            digest = r["data_identity"][key]
            assert isinstance(digest, str) and len(digest) == 64 and int(digest, 16) >= 0 and digest == digest.lower()


@pytest.mark.parametrize("tamper", ["drop_raw_inh", "drop_grp_di", "mismatch_grp"])
def test_preview_classifies_legacy_or_mismatched_attribution_as_unknown(_backfill_panel, tmp_path, tamper: str) -> None:
    """dry-run: missing or inconsistent attribution digests never classify as existing."""
    import json
    from tools.agent_harness.neutralization_backfill import _classify_mode_hints, _load_existing_run_rows

    _, _, _, factors, market, *_ = _backfill_panel
    db = tmp_path / f"legacy_{tamper}.duckdb"
    _write_factor_to_store(MarketFactorValueStore.beside_results_database(db), market, factor_id="Demo", factor_df=factors.iloc[:6])
    opts = dict(market_db=market, results_db=db, neutralization_modes=["raw"], horizons=(1,), n_quantiles=2, min_stocks=5)
    assert backfill_bar_neutralizations(**opts)["inserted_count"] == 1
    baseline_rows = _load_existing_run_rows(db)
    assert len(baseline_rows) == 1
    expected = {"raw": {k: baseline_rows[0][k] for k in (
        "identity_hash", "config_hash", "calendar_hash", "code_version", "result_schema_version",
        "execution_bars_sha256", "factor_values_sha256", "raw_factor_values_sha256",
        "attribution_group_hash", "neutralization",
    )}}
    assert _classify_mode_hints("Demo", expected, baseline_rows) == (["raw"], [], [])
    with duckdb.connect(str(db)) as conn:
        inh_s, di_s = conn.execute("SELECT input_file_hashes, data_identity FROM bar_evaluation_runs").fetchone()
        inh, di = json.loads(inh_s), json.loads(di_s)
        if tamper == "drop_raw_inh":
            inh.pop("raw_factor_values_sha256", None)
        elif tamper == "drop_grp_di":
            di.pop("attribution_group_hash", None)
        else:
            di["attribution_group_hash"] = "0" * 64
        conn.execute(
            "UPDATE bar_evaluation_runs SET input_file_hashes = ?, data_identity = ?",
            [json.dumps(inh), json.dumps(di)],
        )
    rows = _load_existing_run_rows(db)
    assert _classify_mode_hints("Demo", expected, rows) == ([], ["raw"], ["raw"])


@pytest.mark.slow
def test_cli_backfill_named_pit_pool_parity(tmp_path: Path) -> None:
    """R3-CB8 (slow, I4/I5): CLI --pool-config 4-mode backfill matches research entry end-to-end."""
    import json
    from backtest_and_analysis.analysis_runner.batch_workers import _precalculate_dynamic_pools, parse_dynamic_pool_config
    from tools.agent_harness.cli import main as cli_main
    from utils.dynamic_stock_pool import apply_date_level_pool_filter_to_wide_df

    market_db, stocks, factor_df, expected_mask, pool_cfg, pool_cfg_bytes = _seed_three_week_pit_panel(tmp_path)
    results_cli, results_res = tmp_path / "cli_results.duckdb", tmp_path / "research_results.duckdb"
    _write_factor_to_store(MarketFactorValueStore.beside_results_database(results_cli), market_db, factor_id="CliPit", factor_df=factor_df)
    rc_ok = cli_main(["backfill-bar-neutralization", "--market-db", str(market_db), "--results-db", str(results_cli), "--pool-name", "probe-pit", "--pool-config", str(pool_cfg), "--horizons", "1", "--n-quantiles", "2", "--min-stocks", "5", "--output-root", str(tmp_path / "cli_out"), "--run-id", "pit_ok"])
    assert rc_ok == 0

    # Research entry path: _precalculate_dynamic_pools -> apply_date_level_pool_filter_to_wide_df -> 4-mode publish
    pool_configs = parse_dynamic_pool_config(json.loads(pool_cfg_bytes.decode("utf-8")))
    res_cfg = {
        "start_date": "2024-01-03", "end_date": "2024-01-19",
        "duckdb_path": str(market_db), "db_backend": "duckdb",
        "fundamental_table": "factor_data", "price_table": "price_data_daily",
        "use_pool_snapshot": False,
    }
    precalc = _precalculate_dynamic_pools(res_cfg, pool_configs)
    filtered_df = apply_date_level_pool_filter_to_wide_df(factor_df, precalc["probe-pit"])
    assert filtered_df.notna().sum(axis=1).iloc[:3].tolist() == [0, 0, 12]
    pd.testing.assert_frame_equal(filtered_df.notna().reindex(columns=stocks, fill_value=False), expected_mask)
    ctx, fetcher = BatchSharedDataContext(preload_common_daily=False), PriceFetcher(market_db, "price_data_daily")
    try:
        with duckdb.connect(str(market_db), read_only=True) as conn:
            exp = ctx.get_or_load_neutralization_exposures(conn, start_date="2024-01-03", end_date="2024-01-19", stocks=stocks, db_path=market_db, price_table="price_data_daily")
        all_v = generate_neutralized_variants(
            filtered_df, modes=NEUTRALIZATION_MODES, pool_mask=None, tradable_rows=exp.tradable_rows,
            market_cap_wide=exp.market_cap_wide, industry_wide=exp.industry_wide, min_stocks=5,
        )
        assert all_v["raw"].notna().sum(axis=1).iloc[:3].tolist() == [0, 0, 12]
        neu_meta = {m: build_neutralization_metadata(m, exposure_revision=exp.exposure_revision, min_stocks=5) for m in NEUTRALIZATION_MODES}
        attr_meta = build_attribution_neutralization_meta(exposure_revision=exp.exposure_revision, min_stocks=5)
        pricing = fetcher.fetch(stocks, "2024-01-03", "2024-01-19", future_periods=_required_future_sessions((1,), 1))
        pub_res = tmp_path / "pub_res"
        publish_legacy_daily_evaluation_variants(
            pub_res, pricing=pricing, variants=all_v, neutralization_meta=neu_meta,
            raw_factor_df=all_v["raw"], attribution_neutralization_meta=attr_meta,
            price_fetcher=fetcher, factor_id="CliPit", pool_name="probe-pit",
            horizons=(1,), entry_offset_bars=1, n_quantiles=2, return_legacy_results=False,
        )
        ingest_legacy_daily_evaluations(pub_res, results_res, expected_count=4, run_id="pit_res")
    finally:
        fetcher.close()
        ctx.close()

    _assert_parity(results_cli, results_res, NEUTRALIZATION_MODES)
    q_cli, q_res = query_bar_evaluations(results_cli), query_bar_evaluations(results_res)
    grp_cli = {r["neutralization_mode"]: r["data_identity"]["attribution_group_hash"] for r in q_cli["runs"]}
    grp_res = {r["neutralization_mode"]: r["data_identity"]["attribution_group_hash"] for r in q_res["runs"]}
    assert grp_cli == grp_res and len(set(grp_cli.values())) == 1
    # Verify first 3 signal days valid_count == [0, 0, 12] in both DBs
    for q in (q_cli, q_res):
        raw_h = next(r["identity_hash"] for r in q["runs"] if r["neutralization_mode"] == "raw")
        cs_by_day = {str(r["signal_timestamp"])[:10]: int(r["valid_count"]) for r in q["cross_sections"] if r["identity_hash"] == raw_h}
        assert [cs_by_day.get(d, 0) for d in ("2024-01-03", "2024-01-04", "2024-01-05")] == [0, 0, 12]
        assert cs_by_day["2024-01-10"] == 11 and cs_by_day["2024-01-17"] == 12
