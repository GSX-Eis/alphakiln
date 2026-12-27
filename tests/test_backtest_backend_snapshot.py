"""Spec-First and invariant tests for backtest data snapshot export."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import duckdb, pandas as pd, pyarrow.parquet as pq, pytest

from factor_synthesis.strategy_bundle import (
    BundleArtifactRef, StrategyBundle, StrategyFactorSpec, sha256_file, write_strategy_bundle,
)
from targets.signal_export import SignalExportTarget
from tools.backtest_backends.snapshot import (
    SNAPSHOT_ROLE_BARS, SNAPSHOT_ROLE_FUNDING_RATES, SNAPSHOT_ROLE_MARK_AND_INDEX_BARS,
    SNAPSHOT_ROLE_ORDERBOOK_L2, SNAPSHOT_ROLE_PIT_EVENTS,
    SnapshotExportError, compute_stable_snapshot_sha256, export_backtest_snapshot,
    read_backtest_snapshot_manifest, resolve_backtest_snapshot_tables, select_contract_grid_bars,
)
from utils.bars.catalog import CatalogEntry, register_entry
from utils.market_db import MarketDbProfile, adopt_market_db_sidecar, init_market_db
from utils.session_calendar import SessionCalendar
from utils.slots import ExecutionProfile

_START, _END, _T0, _T1, _T2 = "2025-12-29", "2026-01-08", "2025-12-30", "2026-01-05", "2026-01-06"


def _make_profile(db_id: str = "cn_fut_snap", *, currency: str = "CNY") -> MarketDbProfile:
    return MarketDbProfile(
        schema_version=1, db_id=db_id, market_domain="cn_futures", allowed_slot_providers=("duckdb_table",),
        asset_classes=("futures",), exchanges=("SHFE",), exchange_aliases={}, timezone="Asia/Shanghai",
        calendar_id="SHFE_RB", calendar_source="exchange_schedule", calendar_coverage=f"{_START}..{_END}",
        instrument_id_pattern=r"^[A-Za-z]+\d{4}\.SHFE$", currency=currency, frequencies=("1d",), session_views=("ETH",),
        default_execution_profile="cn_futures_sim", market_rules={"st_filter": False, "price_limit": False, "t_plus": 0},
        created_at_utc="2025-12-29T00:00:00Z",
    )


def _make_slot(profile: MarketDbProfile, *, slot_id: str = "cn_futures_rb", cal_id: str = "SHFE_RB") -> SimpleNamespace:
    cal = SessionCalendar(cal_id, _START, _END, rth_reference_calendar="SHFE_Day")
    return SimpleNamespace(
        slot_id=slot_id, slot_config_hash="a" * 64, adjustment_policy="none", calendar=cal,
        bar_feed=SimpleNamespace(view="ETH", frequency=None), market_db_profile=profile,
    )


def _build_synthetic_fixture(
    tmp_path: Path, *, with_ghosts: bool = False, use_sidecar: bool = False,
) -> tuple[Path, Path, SimpleNamespace, MarketDbProfile, SessionCalendar, list[pd.Timestamp]]:
    profile = _make_profile()
    slot = _make_slot(profile)
    cal = slot.calendar
    sessions = [s.strftime("%Y-%m-%d") for s in cal.sessions(_T0, _T2)]
    all_sessions = [s.strftime("%Y-%m-%d") for s in cal.sessions(_START, _END)]
    expected_opens = [cal.session_on(s, "ETH").segments[0][0] for s in sessions]

    rows: list[dict[str, object]] = []
    for idx, sess in enumerate(all_sessions):
        open_ts = cal.session_on(sess, "ETH").segments[0][0]
        for c_idx, cid in enumerate(("RB2505.SHFE", "RB2510.SHFE", "RB2501.SHFE", "RB8888.SHFE", "CU2505.SHFE")):
            px = 3400.0 + c_idx * 50.0 + idx * 10.0
            rows.append({
                "instrument_id": cid, "timestamp_utc": open_ts, "frequency": "1d",
                "open": px, "high": px + 25.0, "low": px - 20.0, "close": px + 5.0, "volume": 1000 + idx * 10,
            })
    if with_ghosts:
        for g_ts in (
            pd.Timestamp("2026-01-01T02:00:00Z"),  # New Year holiday
            pd.Timestamp("2026-01-03T02:00:00Z"),  # Saturday weekend
            pd.Timestamp("2025-12-31T04:00:00Z"),  # 12:00 CST lunch break
            pd.Timestamp("2025-12-31T02:00:00Z"),  # Mid-day non-anchor for 1d bar_start
        ):
            rows.append({
                "instrument_id": "RB2505.SHFE", "timestamp_utc": g_ts, "frequency": "1d",
                "open": 9999.0, "high": 9999.0, "low": 9999.0, "close": 9999.0, "volume": 1,
            })

    db_path = tmp_path / "market.duckdb"
    if not use_sidecar:
        init_market_db(db_path, profile)
    with duckdb.connect(str(db_path)) as conn:
        conn.register("bars_src", pd.DataFrame(rows))
        conn.execute("CREATE TABLE market_bars AS SELECT * FROM bars_src")
        register_entry(conn, CatalogEntry("1d", "market_bars", calendar_hash=cal.calendar_hash))
    if use_sidecar:
        adopt_market_db_sidecar(db_path, profile)

    bundle_dir, signal_dir, src = tmp_path / "bundle", tmp_path / "signal_pack", tmp_path / "src"
    src.mkdir(parents=True, exist_ok=True)
    m_f, r_f, n_f, e_f = src / "w.json", src / "r.csv", src / "n.csv", src / "e.json"
    m_f.write_text('{"index":{"models":[{"train_end":"2025-12-29","weights":{"spread_z":1.0},"feature_names":["spread_z"]}]},"metadata":{"method":"weighted_sum"}}\n', encoding="utf-8")
    r_f.write_text("date,net_return\n2025-12-30,0.01\n", encoding="utf-8")
    n_f.write_text("date,nav\n2025-12-30,1.01\n", encoding="utf-8")
    e_f.write_text(json.dumps({
        "schema_version": "execution_result.v1", "command": "factor-synthesis", "run_id": "r1",
        "execution_id": "e1", "config_sha256": "c" * 64,
        "execution": {"expected": 1, "completed": 1, "failed": 0, "errors": [], "status": "succeeded"},
        "metrics": {}, "artifacts": [],
    }), encoding="utf-8")
    ep = ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session", True, 1.0, 0.0, 0.5, None)
    bundle = StrategyBundle(
        strategy_id="rb_spread_s6", slot_id=slot.slot_id, slot_config_hash="1" * 64, calendar_hash=cal.calendar_hash,
        slot_data_fingerprint={"snapshot": slot.slot_id}, frequency="1d",
        factors=(StrategyFactorSpec("spread_z", "3" * 64, "1d", "zscore", (), "factors.spread"),),
        synthesis_method="weighted_sum",
        model_artifacts=(BundleArtifactRef("models/w.json", sha256_file(m_f), "model_bundle", m_f.stat().st_size),),
        preprocessing_params={"preprocess": {"spread_z": "zscore"}}, random_seed=42,
        rebalance_config={"rebalance_freq": "daily", "selection_mode": "top_k", "top_k": 2},
        execution_profile=asdict(ep), universe_filter={"use_dynamic_pools": False}, allow_short=True, benchmark_instrument=None,
        performance_summary={"annual_return": 0.1, "sharpe_ratio": 1.2, "max_drawdown": -0.05, "annual_turnover": 1.0},
        backtest_returns=BundleArtifactRef("backtest/r.csv", sha256_file(r_f), "backtest_returns", r_f.stat().st_size),
        backtest_nav=BundleArtifactRef("backtest/n.csv", sha256_file(n_f), "backtest_nav", n_f.stat().st_size),
        execution_result_ref="provenance/e.json", execution_result_sha256=sha256_file(e_f),
    )
    write_strategy_bundle(bundle, bundle_dir, source_files={"models/w.json": m_f, "backtest/r.csv": r_f, "backtest/n.csv": n_f, "provenance/e.json": e_f})

    sig_rows: list[dict[str, object]] = []
    for sess in sessions:
        close_ts = cal.session_on(sess, "ETH").segments[-1][1].strftime("%Y-%m-%dT%H:%M:%SZ")
        sig_rows.extend([
            {"timestamp_utc": close_ts, "session_id": sess, "instrument_id": "RB2505.SHFE", "target_weight": 0.5, "root_symbol": "RB", "spread_group_id": "G1", "leg_id": "near"},
            {"timestamp_utc": close_ts, "session_id": sess, "instrument_id": "RB2510.SHFE", "target_weight": -0.5, "root_symbol": "RB", "spread_group_id": "G1", "leg_id": "far"},
        ])
    SignalExportTarget().export(bundle_dir, signal_dir, target_positions=sig_rows, market_db=db_path, slot=slot)
    return db_path, signal_dir, slot, profile, cal, expected_opens


def test_ce1_i1_prefix_invariance_truncation_and_future_mutation(tmp_path: Path) -> None:
    """CE1 (I1): [t0, T1] matches [t0, T] prefix row-for-row; mutating t > T1 (including NULL) keeps hashes identical."""
    db_path, signal_dir, slot, _, cal, _ = _build_synthetic_fixture(tmp_path)
    bindings = {"market_dbs": {"cn_fut_snap": str(db_path)}}

    res_full = export_backtest_snapshot(signal_dir, tmp_path / "exec_full", slot=slot, data_bindings=bindings)
    res_pref = export_backtest_snapshot(signal_dir, tmp_path / "exec_pref", slot=slot, data_bindings=bindings, start_date=_T0, end_date=_T1)
    df_full = pq.read_table(res_full.snapshot_dir / res_full.manifest.tables["market_bars"]["relpath"]).to_pandas()
    df_pref = pq.read_table(res_pref.snapshot_dir / res_pref.manifest.tables["market_bars"]["relpath"]).to_pandas()
    cutoff_end = cal.session_on(_T1, "ETH").segments[-1][1]
    pd.testing.assert_frame_equal(df_pref, df_full.loc[pd.to_datetime(df_full["timestamp_utc"], utc=True) <= cutoff_end].reset_index(drop=True))

    t2_open = cal.session_on(_T2, "ETH").segments[0][0]
    t3_open = cal.session_on("2026-01-07", "ETH").segments[0][0]
    with duckdb.connect(str(db_path)) as conn:
        conn.execute("UPDATE market_bars SET close = close + 999.0, volume = NULL WHERE timestamp_utc >= ?", [t2_open.to_pydatetime()])
        conn.execute("INSERT INTO market_bars VALUES ('RB2505.SHFE', ?, '1d', 9000.0, 9100.0, 8900.0, 9050.0, 50000)", [t3_open.to_pydatetime()])

    res_mut = export_backtest_snapshot(signal_dir, tmp_path / "exec_mut", slot=slot, data_bindings=bindings, start_date=_T0, end_date=_T1)
    assert res_mut.manifest_sha256 == res_pref.manifest_sha256
    assert [f.sha256 for f in res_mut.manifest.files] == [f.sha256 for f in res_pref.manifest.files]
    pd.testing.assert_frame_equal(pq.read_table(res_mut.snapshot_dir / res_mut.manifest.tables["market_bars"]["relpath"]).to_pandas(), df_pref)


def test_ce2_ce5_i2_calendar_night_sessions_holidays_and_concrete_contracts_only(tmp_path: Path) -> None:
    """CE2 (I2) & CE5: night-session timeline equals slot calendar with zero ghost bars; concrete contracts only."""
    db_path, signal_dir, slot, profile, cal, expected_opens = _build_synthetic_fixture(tmp_path, with_ghosts=True)
    res = export_backtest_snapshot(signal_dir, tmp_path / "exec_i2", slot=slot, data_bindings={"market_dbs": {"cn_fut_snap": str(db_path)}})
    assert res.snapshot_dir == tmp_path / "exec_i2" / "job" / "snapshot" and res.manifest_path == res.snapshot_dir / "manifest.json"
    assert res.manifest.pit_metadata["calendar_hash"] == cal.calendar_hash
    assert res.manifest.pit_metadata["db_id"] == profile.db_id and res.manifest.pit_metadata["profile_hash"] == profile.profile_hash
    assert res.manifest.pit_metadata["slot_id"] == slot.slot_id and res.instruments == ("RB2505.SHFE", "RB2510.SHFE")

    bars = pq.read_table(res.snapshot_dir / res.manifest.tables["market_bars"]["relpath"]).to_pandas()
    assert set(bars["instrument_id"].unique()) == {"RB2505.SHFE", "RB2510.SHFE"}
    for cid in ("RB2505.SHFE", "RB2510.SHFE"):
        assert sorted(pd.to_datetime(bars.loc[bars["instrument_id"] == cid, "timestamp_utc"], utc=True).tolist()) == expected_opens


@pytest.mark.parametrize("attack_kind", ["dotdot", "symlink_exec", "symlink_job", "symlink_snapshot", "symlink_nested"])
def test_ce3_rejects_traversal_and_symlinks_without_external_writes(tmp_path: Path, attack_kind: str) -> None:
    """CE3: output path with '..' or pre-planted external symlink is rejected with zero writes outside."""
    db_path, signal_dir, slot, _, _, _ = _build_synthetic_fixture(tmp_path)
    bindings = {"market_dbs": {"cn_fut_snap": str(db_path)}}
    outside = tmp_path / "outside"; outside.mkdir()
    if attack_kind == "dotdot":
        exec_dir = tmp_path / "exec" / ".." / "outside"
    elif attack_kind == "symlink_exec":
        exec_dir = tmp_path / "exec_link"; exec_dir.symlink_to(outside, target_is_directory=True)
    elif attack_kind == "symlink_job":
        exec_dir = tmp_path / "exec_job"; exec_dir.mkdir(); (exec_dir / "job").symlink_to(outside, target_is_directory=True)
    elif attack_kind == "symlink_snapshot":
        exec_dir = tmp_path / "exec_snap"; (exec_dir / "job").mkdir(parents=True); (exec_dir / "job" / "snapshot").symlink_to(outside, target_is_directory=True)
    else:
        exec_dir = tmp_path / "exec_nested"; (exec_dir / "job" / "snapshot").mkdir(parents=True); (exec_dir / "job" / "snapshot" / "partitions").symlink_to(outside, target_is_directory=True)

    with pytest.raises(SnapshotExportError):
        export_backtest_snapshot(signal_dir, exec_dir, slot=slot, data_bindings=bindings)
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize("mismatch_kind", ["profile_hash", "db_id", "calendar_hash"])
def test_ce4_rejects_identity_mismatch_with_zero_residue(tmp_path: Path, mismatch_kind: str) -> None:
    """CE4: signal pack vs current market DB / slot identity mismatch fails closed with zero snapshot residue."""
    db_path, signal_dir, slot, _, _, _ = _build_synthetic_fixture(tmp_path)
    exec_dir = tmp_path / f"exec_{mismatch_kind}"
    if mismatch_kind == "profile_hash":
        other_db = tmp_path / "other_profile.duckdb"
        init_market_db(other_db, _make_profile(db_id="cn_fut_snap", currency="USD"))
        bindings, target_slot = {"market_dbs": {"cn_fut_snap": str(other_db)}}, slot
    elif mismatch_kind == "db_id":
        other_db = tmp_path / "other_dbid.duckdb"
        init_market_db(other_db, _make_profile(db_id="cn_fut_other"))
        bindings, target_slot = {"market_dbs": {"cn_fut_snap": str(other_db)}}, slot
    else:
        bindings, target_slot = {"market_dbs": {"cn_fut_snap": str(db_path)}}, _make_slot(_make_profile(), cal_id="SHFE_CU")

    with pytest.raises(SnapshotExportError):
        export_backtest_snapshot(signal_dir, exec_dir, slot=target_slot, data_bindings=bindings)
    assert not exec_dir.exists()


def test_sidecar_fingerprint_remote_disabled_and_tamper_detection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Sidecar DB records verified sidecar_fingerprint, works with ALPHAKILN_DISABLE_REMOTE=1, and catches tampering."""
    monkeypatch.setenv("ALPHAKILN_DISABLE_REMOTE", "1")
    db_path, signal_dir, slot, _, _, _ = _build_synthetic_fixture(tmp_path, use_sidecar=True)
    res = export_backtest_snapshot(signal_dir, tmp_path / "exec_sidecar", slot=slot, data_bindings={"market_dbs": {"cn_fut_snap": str(db_path)}})
    fp = res.manifest.pit_metadata["sidecar_fingerprint"]
    assert isinstance(fp, dict) and set(fp) == {"size_bytes", "mtime_ns", "header_sha256"}
    assert res.manifest.pit_metadata["profile_source"] == "sidecar"
    assert read_backtest_snapshot_manifest(res.snapshot_dir).content_sha256 == res.manifest.content_sha256
    assert compute_stable_snapshot_sha256(read_backtest_snapshot_manifest(res.snapshot_dir)) == res.manifest_sha256

    res.manifest_path.write_text(res.manifest_path.read_text(encoding="utf-8").replace("RB2505.SHFE", "RB2506.SHFE", 1), encoding="utf-8")
    with pytest.raises(SnapshotExportError):
        read_backtest_snapshot_manifest(res.snapshot_dir)


def test_snapshot_accepts_native_rb_slot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Blocker 1: native cn_futures_v1 RB slot succeeds even with another product in bar_catalog."""
    from slots.cn_futures import build_cn_futures_slot
    from utils.bars.catalog import CatalogEntry, register_entry
    from utils.bars.metadata import store_instrument_metadata
    from utils.market_db import load_market_db_profile_yaml

    monkeypatch.setitem(
        _build_synthetic_fixture.__globals__, "_make_profile",
        lambda: load_market_db_profile_yaml("config/markets/cn_futures/database.yaml"),
    )
    db, pack, fixture_slot, profile, cal, _ = _build_synthetic_fixture(tmp_path)
    other_cal = SessionCalendar("SHFE_CU", _START, _END, rth_reference_calendar="SHFE_Day")
    with duckdb.connect(str(db)) as c:
        store_instrument_metadata(c, pd.DataFrame([
            dict(instrument_id=cid, asset_class="futures", exchange="SHFE", timezone="Asia/Shanghai",
                 contract_expiry=month, contract_month=month, price_adjustment="none", point_value=10,
                 calendar_id="SHFE_RB", product_root="RB", rth_reference_calendar="SHFE_Day")
            for cid, month in [("RB2505.SHFE", "2025-05"), ("RB2510.SHFE", "2025-10")]
        ]))
        c.execute("DROP TABLE bar_catalog")
        c.execute("ALTER TABLE market_bars RENAME TO market_bars_1d")
        register_entry(c, CatalogEntry("1d", "market_bars_1d", calendar_hash=cal.calendar_hash))
        register_entry(c, CatalogEntry("1d", "market_bars_cu_1d", instrument_id="CU2505.SHFE", calendar_hash=other_cal.calendar_hash))
    with duckdb.connect(str(db), read_only=True) as c:
        slot = build_cn_futures_slot(c, product_root="RB", start=_START, end=_END, slot_id=fixture_slot.slot_id)
        result = export_backtest_snapshot(pack, tmp_path / "exec", slot=slot, data_bindings={"market_dbs": {profile.db_id: str(db)}})
    assert result.manifest.pit_metadata["calendar_hash"] == slot.calendar.calendar_hash


@pytest.mark.parametrize("frequency, use_close", [("1d", True), ("5m", False)])
def test_snapshot_obeys_catalog_frequency_and_anchor(tmp_path: Path, frequency: str, use_close: bool) -> None:
    """Blocker 2a: rejects wrong-frequency rows and daily close anchor under bar_start catalog."""
    db, pack, slot, profile, cal, expected = _build_synthetic_fixture(tmp_path)
    session = cal.session_on("2026-01-05", "ETH")
    ts = session.segments[-1][1] if use_close else session.segments[0][0]
    with duckdb.connect(str(db)) as c:
        c.execute("INSERT INTO market_bars VALUES ('RB2505.SHFE', ?, ?, 3400, 3425, 3380, 3405, 1000)", [ts.to_pydatetime(), frequency])
    result = export_backtest_snapshot(pack, tmp_path / "exec", slot=slot, data_bindings={"market_dbs": {profile.db_id: str(db)}})
    bars = pq.read_table(result.snapshot_dir / result.manifest.tables["market_bars"]["relpath"]).to_pandas()
    rb = bars.loc[bars.instrument_id.eq("RB2505.SHFE")]
    assert set(rb.frequency) == {"1d"}
    assert sorted(pd.to_datetime(rb.timestamp_utc, utc=True)) == expected


def test_snapshot_5m_uses_grid_membership() -> None:
    """Blocker 2b: S6 select_contract_grid_bars drops off-grid 5m timestamps (e.g. +1min)."""
    from datetime import date

    cal = _make_slot(_make_profile()).calendar
    day = date(2026, 1, 5)
    start = cal.session_on(str(day), "ETH").segments[0][0]
    rows = pd.DataFrame({"timestamp_utc": [start, start + pd.Timedelta(minutes=1)], "instrument_id": ["RB2505.SHFE"] * 2, "frequency": ["5m"] * 2})
    valid = select_contract_grid_bars(rows, calendar=cal, frequency="5m", start=day, cutoff=day, view="ETH")
    assert valid.timestamp_utc.tolist() == [start]


def test_snapshot_checks_grid_even_with_session_id(tmp_path: Path) -> None:
    """R2 Blocker 1: S6 grid check uses timestamp_utc even when table carries session_id."""
    db, pack, slot, profile, cal, _ = _build_synthetic_fixture(tmp_path)
    day = "2026-01-05"
    session = cal.session_on(day, "ETH")
    start, close = session.segments[0][0], session.segments[-1][1]
    with duckdb.connect(str(db)) as conn:
        conn.execute("DELETE FROM market_bars WHERE timestamp_utc <> ?", [start])
        conn.execute("ALTER TABLE market_bars ADD COLUMN session_id VARCHAR DEFAULT '2026-01-05'")
        conn.execute("INSERT INTO market_bars VALUES ('RB2505.SHFE', ?, '1d', 3400, 3425, 3380, 3405, 1000, ?)", [close, day])
    result = export_backtest_snapshot(pack, tmp_path / "exec", slot=slot, data_bindings={"market_dbs": {profile.db_id: str(db)}}, start_date=day, end_date=day)
    bars = pq.read_table(result.snapshot_dir / result.manifest.tables["market_bars"]["relpath"]).to_pandas()
    assert pd.to_datetime(bars.loc[bars.instrument_id.eq("RB2505.SHFE"), "timestamp_utc"], utc=True).tolist() == [start]


def test_snapshot_uses_bucket_strategy_per_contract(tmp_path: Path) -> None:
    """Generic exports allow mixed grids; one backtest job requires a shared grid (C3)."""
    from dataclasses import replace
    from tools.remote.snapshot_export import export_snapshot
    from utils.time_axis import BarSchedule

    profile = replace(_make_profile(), frequencies=("1h",), profile_hash="")
    slot = _make_slot(profile)
    day, table = "2026-01-05", "market_bars_1h"
    strategies = {"RB2505.SHFE": "segment_anchored", "RB2510.SHFE": "session_clock"}
    expected = {cid: BarSchedule(slot.calendar, "1h", bucket_strategy=strategy).for_session(day).start_utc.tolist() for cid, strategy in strategies.items()}
    frame = pd.Series(expected).explode().rename("timestamp_utc").rename_axis("instrument_id").reset_index()
    db = tmp_path / "canonical.duckdb"
    init_market_db(db, profile)
    with duckdb.connect(str(db)) as conn:
        conn.register("source_frame", frame.assign(frequency="1h", close=3500.))
        conn.execute("CREATE TABLE market_bars_1h AS SELECT * FROM source_frame")
        for cid, strategy in strategies.items():
            register_entry(conn, CatalogEntry("1h", table, instrument_id=cid, bucket_strategy=strategy, calendar_hash=slot.calendar.calendar_hash))
    out = tmp_path / "snapshot"
    m = export_snapshot(out, date_window=dict(start=day, feature_end=day, label_end=day), market_db=db, market_slot=slot, tables=[table], instruments=list(strategies), frequency="1h")
    bars = pq.read_table(out / m.tables[table]["relpath"]).to_pandas()
    assert bars.groupby("instrument_id").timestamp_utc.agg(list).to_dict() == expected

    from tests.test_backtest_backend_importer import _write_bundle

    bundle, _ = _write_bundle(tmp_path, slot, frequency="1h")
    pack, exec_dir = tmp_path / "pack", tmp_path / "exec"
    SignalExportTarget().export(bundle, pack, market_db=db, slot=slot, target_positions=[
        dict(timestamp_utc=ts[0].isoformat(), session_id=day, instrument_id=cid, target_weight=0.1)
        for cid, ts in expected.items()
    ])
    with pytest.raises(SnapshotExportError, match="bucket_strategy.*RB2510.SHFE"):
        export_backtest_snapshot(pack, exec_dir, slot=slot, market_db=db)
    assert not exec_dir.exists()


def test_remote_daily_frame_keeps_calendar_anchor(tmp_path: Path) -> None:
    """R2 Blocker 3 (generic remote path): daily frame with close anchor is preserved by export_snapshot."""
    from tools.remote.snapshot_export import export_snapshot

    slot = _make_slot(_make_profile())
    day = "2026-01-05"
    close = slot.calendar.bar_grid("1d", day, day).timestamp_utc.iloc[0]
    frame = pd.DataFrame({"instrument_id": ["RB2505.SHFE"], "frequency": ["1d"], "timestamp_utc": [close], "close": [3500.]})
    out = tmp_path / "remote"
    m = export_snapshot(out, date_window=dict(start=day, feature_end=day, label_end=day), market_slot=slot, frequency="1d", frames={"bars": frame})
    bars = pq.read_table(out / m.tables["bars"]["relpath"]).to_pandas()
    assert pd.to_datetime(bars.timestamp_utc, utc=True).tolist() == [close]


def test_snapshot_prefix_hash_with_sidecar(tmp_path: Path) -> None:
    """Blocker 3: mutating t > T1 and refreshing sidecar preserves files and stable manifest_sha256."""
    db, pack, slot, profile, cal, _ = _build_synthetic_fixture(tmp_path, use_sidecar=True)
    opts = dict(slot=slot, data_bindings={"market_dbs": {profile.db_id: str(db)}}, end_date="2026-01-05")
    before = export_backtest_snapshot(pack, tmp_path / "before", **opts)
    future_open = cal.session_on("2026-01-06", "ETH").segments[0][0]
    with duckdb.connect(str(db)) as c:
        c.execute("UPDATE market_bars SET close = close + 999 WHERE timestamp_utc >= ?", [future_open.to_pydatetime()])
    adopt_market_db_sidecar(db, profile)
    after = export_backtest_snapshot(pack, tmp_path / "after", **opts)
    assert before.manifest.files == after.manifest.files
    assert before.manifest_sha256 == after.manifest_sha256


def test_snapshot_rejects_missing_matching_bar_table_without_fallback(tmp_path: Path) -> None:
    """Blocker 4: missing matching bar_catalog entry fails closed without scanning other tables or slot bar_feed."""
    db, pack, slot, profile, _, _ = _build_synthetic_fixture(tmp_path)
    with duckdb.connect(str(db)) as c:
        c.execute("DELETE FROM bar_catalog")
        c.execute("CREATE TABLE other_aux (date VARCHAR, v DOUBLE)")
    with pytest.raises(SnapshotExportError, match="bar_catalog"):
        export_backtest_snapshot(pack, tmp_path / "exec_no_match", slot=slot, data_bindings={"market_dbs": {profile.db_id: str(db)}})
    assert not (tmp_path / "exec_no_match").exists()


def test_snapshot_keeps_pit_cutoff_and_night_session_dates(tmp_path: Path) -> None:
    """S6b CE1 (I1/I2): S6 pre-filtered path keeps extra_pit cutoff and uses BarSchedule owner date for night bars."""
    db, pack, slot, profile, cal, _ = _build_synthetic_fixture(tmp_path)
    opts = dict(slot=slot, data_bindings={"market_dbs": {profile.db_id: str(db)}})
    night_day = "2025-12-30"
    night = export_backtest_snapshot(pack, tmp_path / "night", start_date=night_day, end_date=night_day, **opts)
    night_meta = night.manifest.tables["market_bars"]
    night_rows = pq.read_table(night.snapshot_dir / night_meta["relpath"]).to_pandas()
    assert night_rows.timestamp_utc.tolist() == [cal.session_on(night_day, "ETH").segments[0][0]] * 2
    day = "2026-01-05"
    with duckdb.connect(str(db)) as conn:
        conn.execute("ALTER TABLE market_bars ADD COLUMN available_at_utc TIMESTAMPTZ")
        conn.execute("UPDATE market_bars SET available_at_utc = ?", [pd.Timestamp("2026-01-05T07:00Z")])
        conn.execute(
            "UPDATE market_bars SET available_at_utc = ? WHERE instrument_id = 'RB2505.SHFE'",
            [pd.Timestamp("2026-01-06T07:00Z")],
        )
    result = export_backtest_snapshot(pack, tmp_path / "pit", start_date=day, end_date=day, **opts)
    meta = result.manifest.tables["market_bars"]
    rows = pq.read_table(result.snapshot_dir / meta["relpath"]).to_pandas()
    assert rows.instrument_id.tolist() == ["RB2510.SHFE"]
    assert night_meta["min_date"] == night_meta["max_date"] == night_day


def test_remote_default_market_db_preserves_integer_width(tmp_path: Path) -> None:
    """S6b CE2 (generic remote path): default export_snapshot preserves DuckDB INTEGER as Parquet int32."""
    from tools.remote.snapshot_export import export_snapshot

    db, _, slot, _, cal, _ = _build_synthetic_fixture(tmp_path)
    day, out = "2026-01-05", tmp_path / "remote_db"
    open_ts = cal.session_on(day, "ETH").segments[0][0]
    close_ts = cal.bar_grid("1d", day, day).timestamp_utc.iloc[0]
    with duckdb.connect(str(db)) as conn:
        conn.execute("ALTER TABLE market_bars ALTER volume TYPE INTEGER")
        conn.execute("UPDATE market_bars SET timestamp_utc = ? WHERE timestamp_utc = ?", [close_ts.to_pydatetime(), open_ts.to_pydatetime()])
    manifest = export_snapshot(
        out, date_window=dict(start=day, feature_end=day, label_end=day),
        market_db=db, market_slot=slot, tables=["market_bars"],
    )
    table = pq.read_table(out / manifest.tables["market_bars"]["relpath"])
    assert table.num_rows == 5
    assert str(table.schema.field("volume").type) == "int32"


@pytest.mark.parametrize("entry", ["metadata", "signal_export"])
@pytest.mark.parametrize("cid", ["RB8888.SHFE", "RB0000.SHFE"])
def test_rb8888_continuous_contract_rejected(tmp_path: Path, entry: str, cid: str) -> None:
    """NERE-3166 R1-Blocker 1 (C4): 4-digit domestic continuous contracts fail closed at metadata and v2 export."""
    from utils.bars.metadata import validate_instrument_metadata
    from utils.contracts.bar_contracts import ContractValidationError
    from targets.contracts import DeployTargetError

    if entry == "metadata":
        frame = pd.DataFrame([dict(
            instrument_id=cid, asset_class="futures", exchange="SHFE",
            timezone="Asia/Shanghai", contract_expiry="2026-06-26",
            price_adjustment="none", point_value=10.0, calendar_id="SHFE_RB",
            rth_reference_calendar="SHFE_Day", product_root="RB",
        )])
        with pytest.raises(ContractValidationError):
            validate_instrument_metadata(frame)
    else:
        db, _, slot, _, cal, _ = _build_synthetic_fixture(tmp_path)
        rows = [dict(timestamp_utc=cal.session_on(_T0).segments[-1][1],
                     session_id=_T0, instrument_id=cid, target_weight=0.5)]
        with pytest.raises(DeployTargetError, match="concrete contract"):
            SignalExportTarget().export(tmp_path / "bundle", tmp_path / "bad_pack",
                                        market_db=db, slot=slot, target_positions=rows)


def _build_crypto_utc_fixture(tmp_path: Path, day: str = "2026-03-10") -> tuple[Path, Path, SimpleNamespace, MarketDbProfile]:
    profile = MarketDbProfile(
        schema_version=1, db_id="crypto_perp_p3a", market_domain="custom:crypto_perp",
        allowed_slot_providers=("duckdb_table",), asset_classes=("crypto",), exchanges=("BINANCE",),
        exchange_aliases={}, timezone="UTC", calendar_id="UTC_24X7", calendar_source="exchange_schedule",
        calendar_coverage="2026-03-08..2026-03-12", instrument_id_pattern=r"^[A-Z0-9]+\.BINANCE$",
        currency="USDT", frequencies=("1d",), session_views=("ETH",), default_execution_profile="crypto_perp",
        market_rules={"st_filter": False, "price_limit": False, "t_plus": 0}, created_at_utc="2026-03-08T00:00:00Z",
    )
    cal = SessionCalendar("UTC_24X7", "2026-03-08", "2026-03-12")
    slot = SimpleNamespace(
        slot_id="crypto_perp_utc", slot_config_hash="a" * 64, adjustment_policy="none",
        calendar=cal, bar_feed=SimpleNamespace(view="ETH", frequency=None), market_db_profile=profile,
    )
    db_path = tmp_path / "crypto.duckdb"
    init_market_db(db_path, profile)
    rows = [
        {"instrument_id": "BTCUSDT.BINANCE", "timestamp_utc": pd.Timestamp(f"{d}T00:00:00Z"), "frequency": "1d",
         "open": 50000.0 + i * 100.0, "high": 50500.0 + i * 100.0, "low": 49500.0 + i * 100.0, "close": 50100.0 + i * 100.0, "volume": 100.0}
        for i, d in enumerate(("2026-03-09", day, "2026-03-11"))
    ]
    with duckdb.connect(str(db_path)) as conn:
        conn.register("b_src", pd.DataFrame(rows))
        conn.execute("CREATE TABLE market_bars AS SELECT * FROM b_src")
        register_entry(conn, CatalogEntry("1d", "market_bars", calendar_hash=cal.calendar_hash))
    from tests.test_backtest_backend_importer import _write_bundle
    bdir, _ = _write_bundle(tmp_path, slot, frequency="1d")
    pack = tmp_path / "crypto_pack"
    SignalExportTarget().export(
        bdir, pack, market_db=db_path, slot=slot,
        target_positions=[{"timestamp_utc": f"{day}T00:00:00Z", "session_id": day, "instrument_id": "BTCUSDT.BINANCE", "target_weight": 0.5}],
    )
    return db_path, pack, slot, profile


def test_nere3173_c1_i1_same_day_pit_nanosecond_cutoff_and_future_invariance(tmp_path: Path) -> None:
    """NERE-3173 C1 (I1): same-day pit_events truncate at exact nanosecond UTC cutoff_utc and resist future mutations."""
    from tools.remote.contracts import ContractValidationError
    from tools.remote.snapshot_export import export_snapshot

    day, cutoff = "2026-03-10", "2026-03-10T12:00:00Z"
    db_path, pack, slot, profile = _build_crypto_utc_fixture(tmp_path, day=day)
    bindings = {"market_dbs": {profile.db_id: str(db_path)}}
    pit_df = pd.DataFrame([
        {"instrument_id": "BTCUSDT.BINANCE", "event_ts_utc": "2026-03-10T08:30:00Z", "available_at_utc": "2026-03-10T09:00:00Z", "tag": "am", "val": 10},
        {"instrument_id": "BTCUSDT.BINANCE", "event_ts_utc": "2026-03-10T11:55:00Z", "available_at_utc": "2026-03-10T20:00:00+08:00", "tag": "exact_tz", "val": 20},
        {"instrument_id": "BTCUSDT.BINANCE", "event_ts_utc": "2026-03-10T11:55:00Z", "available_at_utc": "2026-03-10T20:00:00.000000001+08:00", "tag": "plus_1ns", "val": 30},
        {"instrument_id": "BTCUSDT.BINANCE", "event_ts_utc": "2026-03-10T15:00:00Z", "available_at_utc": "2026-03-10T15:30:00Z", "tag": "pm_leak", "val": 40},
    ])
    res1 = export_backtest_snapshot(
        pack, tmp_path / "exec1", slot=slot, data_bindings=bindings,
        start_date=day, end_date=day, cutoff_utc=cutoff, aux_tables={SNAPSHOT_ROLE_PIT_EVENTS: pit_df},
    )
    assert res1.manifest.tables[SNAPSHOT_ROLE_PIT_EVENTS]["role"] == SNAPSHOT_ROLE_PIT_EVENTS
    out1 = pq.read_table(res1.snapshot_dir / res1.manifest.tables[SNAPSHOT_ROLE_PIT_EVENTS]["relpath"]).to_pandas()
    assert out1["tag"].tolist() == ["am", "exact_tz"]

    # Mutate future pit_events (> cutoff_utc) including NULL and extra future day -> identical hashes and bytes (I1)
    mut_df = pit_df.copy()
    mut_df.loc[mut_df["tag"] == "pm_leak", "val"] = None
    mut_df = pd.concat([mut_df, pd.DataFrame([
        {"instrument_id": "BTCUSDT.BINANCE", "event_ts_utc": "2026-03-11T09:00:00Z", "available_at_utc": "2026-03-11T10:00:00Z", "tag": "next_day", "val": 999},
    ])], ignore_index=True)
    res2 = export_backtest_snapshot(
        pack, tmp_path / "exec2", slot=slot, data_bindings=bindings,
        start_date=day, end_date=day, cutoff_utc=cutoff, aux_tables={SNAPSHOT_ROLE_PIT_EVENTS: mut_df},
    )
    assert res2.manifest_sha256 == res1.manifest_sha256
    assert [f.sha256 for f in res2.manifest.files] == [f.sha256 for f in res1.manifest.files]

    # Direct remote export_snapshot path also enforces nanosecond UTC cutoff_utc (not YYYY-MM-DD date truncation)
    direct = export_snapshot(
        tmp_path / "remote_direct", date_window={"start": day, "feature_end": day, "label_end": day},
        frames={"pit_events": pit_df}, cutoff_utc=cutoff, require_remote_enabled=False,
        table_roles={"pit_events": SNAPSHOT_ROLE_PIT_EVENTS},
    )
    direct_df = pq.read_table(tmp_path / "remote_direct" / direct.tables["pit_events"]["relpath"]).to_pandas()
    assert direct_df["tag"].tolist() == ["am", "exact_tz"]

    # Fail-closed on naive or null available_at_utc / naive cutoff_utc
    with pytest.raises(SnapshotExportError):
        export_backtest_snapshot(pack, tmp_path / "exec_naive_cut", slot=slot, data_bindings=bindings, start_date=day, end_date=day, cutoff_utc="2026-03-10T12:00:00", aux_tables={SNAPSHOT_ROLE_PIT_EVENTS: pit_df})
    bad_pit = pit_df.iloc[:1].assign(available_at_utc="2026-03-10T09:00:00")
    with pytest.raises(SnapshotExportError):
        export_backtest_snapshot(pack, tmp_path / "exec_naive_col", slot=slot, data_bindings=bindings, start_date=day, end_date=day, cutoff_utc=cutoff, aux_tables={SNAPSHOT_ROLE_PIT_EVENTS: bad_pit})
    with pytest.raises(ContractValidationError):
        export_snapshot(tmp_path / "remote_null", date_window={"start": day, "feature_end": day, "label_end": day}, frames={"pit_events": pit_df.iloc[:1].assign(available_at_utc=None)}, cutoff_utc=cutoff, require_remote_enabled=False)


def test_nere3173_c4_i2_aux_tables_preserve_8h_and_millisecond_timestamps(tmp_path: Path) -> None:
    """NERE-3173 C4 (I2): 8h funding_rates and millisecond orderbook_l2 bypass select_contract_grid_bars and keep exact UTC ns."""
    day = "2026-03-10"
    db_path, pack, slot, profile = _build_crypto_utc_fixture(tmp_path, day=day)
    bindings = {"market_dbs": {profile.db_id: str(db_path)}}
    funding_df = pd.DataFrame([
        {"instrument_id": "BTCUSDT.BINANCE", "timestamp_utc": "2026-03-10T00:00:00Z", "funding_rate": 0.0001},
        {"instrument_id": "BTCUSDT.BINANCE", "timestamp_utc": "2026-03-10T08:00:00Z", "funding_rate": 0.0002},
        {"instrument_id": "BTCUSDT.BINANCE", "timestamp_utc": "2026-03-10T16:00:00Z", "funding_rate": -0.0001},
    ])
    l2_df = pd.DataFrame([
        {"instrument_id": "BTCUSDT.BINANCE", "timestamp_utc": "2026-03-10T08:00:00.125Z", "sequence": 1, "side": "bid", "level": 0, "price": 50000.0, "size": 2.0},
        {"instrument_id": "BTCUSDT.BINANCE", "timestamp_utc": "2026-03-10T08:00:00.125Z", "sequence": 1, "side": "ask", "level": 0, "price": 50001.0, "size": 1.5},
        {"instrument_id": "BTCUSDT.BINANCE", "timestamp_utc": "2026-03-10T08:00:00.375Z", "sequence": 2, "side": "bid", "level": 0, "price": 50002.0, "size": 3.0},
        {"instrument_id": "BTCUSDT.BINANCE", "timestamp_utc": "2026-03-10T08:00:00.375Z", "sequence": 2, "side": "ask", "level": 0, "price": 50003.0, "size": 2.5},
    ])
    mark_df = pd.DataFrame([
        {"instrument_id": "BTCUSDT.BINANCE", "timestamp_utc": "2026-03-10T00:00:00Z", "open": 50010.0, "high": 50400.0, "low": 49600.0, "close": 50150.0, "index_close": 50140.0},
    ])
    with duckdb.connect(str(db_path)) as conn:
        conn.register("fr_src", funding_df)
        conn.execute("CREATE TABLE funding_rates AS SELECT * FROM fr_src")

    res = export_backtest_snapshot(
        pack, tmp_path / "exec_c4", slot=slot, data_bindings=bindings, start_date=day, end_date=day,
        aux_tables={
            SNAPSHOT_ROLE_FUNDING_RATES: "funding_rates",
            SNAPSHOT_ROLE_ORDERBOOK_L2: l2_df,
            SNAPSHOT_ROLE_MARK_AND_INDEX_BARS: mark_df,
        },
    )
    assert res.manifest.tables["market_bars"]["role"] == SNAPSHOT_ROLE_BARS
    assert res.manifest.tables["funding_rates"]["role"] == SNAPSHOT_ROLE_FUNDING_RATES
    assert res.manifest.tables["orderbook_l2"]["role"] == SNAPSHOT_ROLE_ORDERBOOK_L2
    assert res.manifest.tables["mark_and_index_bars"]["role"] == SNAPSHOT_ROLE_MARK_AND_INDEX_BARS

    out_fr = pq.read_table(res.snapshot_dir / res.manifest.tables["funding_rates"]["relpath"]).to_pandas()
    assert pd.to_datetime(out_fr["timestamp_utc"], utc=True).tolist() == [
        pd.Timestamp("2026-03-10T00:00:00Z"), pd.Timestamp("2026-03-10T08:00:00Z"), pd.Timestamp("2026-03-10T16:00:00Z"),
    ]
    out_l2 = pq.read_table(res.snapshot_dir / res.manifest.tables["orderbook_l2"]["relpath"]).to_pandas()
    assert sorted(pd.to_datetime(out_l2["timestamp_utc"], utc=True).unique().tolist()) == [
        pd.Timestamp("2026-03-10T08:00:00.125Z"), pd.Timestamp("2026-03-10T08:00:00.375Z"),
    ]


@pytest.mark.parametrize("case, tables_payload, ok", [
    ("legacy_single_data", {"bars": {"relpath": "p/bars.parquet", "role": "data"}}, True),
    ("explicit_bars_and_mark", {"b": {"relpath": "p/b.parquet", "role": "bars"}, "m": {"relpath": "p/m.parquet", "role": "mark_and_index_bars"}}, True),
    ("missing_role", {"bars": {"relpath": "p/bars.parquet"}}, False),
    ("multi_table_legacy_data", {"a": {"relpath": "p/a.parquet", "role": "data"}, "b": {"relpath": "p/b.parquet", "role": "data"}}, False),
    ("unknown_role", {"a": {"relpath": "p/a.parquet", "role": "mystery"}}, False),
    ("no_bars_role", {"m": {"relpath": "p/m.parquet", "role": "mark_and_index_bars"}}, False),
    ("duplicate_aux_role", {"b": {"relpath": "p/b.parquet", "role": "bars"}, "m1": {"relpath": "p/m1.parquet", "role": "mark_and_index_bars"}, "m2": {"relpath": "p/m2.parquet", "role": "mark_and_index_bars"}}, False),
])
def test_nere3173_manifest_role_boundary(case: str, tables_payload: dict[str, Any], ok: bool) -> None:
    """Frozen manifest role boundary: single-table 'data' maps to 'bars'; missing/ambiguous/unknown roles fail closed."""
    if ok:
        resolved = resolve_backtest_snapshot_tables(tables_payload)
        assert SNAPSHOT_ROLE_BARS in resolved and len(resolved[SNAPSHOT_ROLE_BARS]) == 1
    else:
        with pytest.raises(SnapshotExportError):
            resolve_backtest_snapshot_tables(tables_payload)


@pytest.mark.parametrize("times, sequence", [
    (["09:00:00.375", "09:00:00.125"], [2, 1]),
    (["09:00:00.125", "09:00:00.375"], None),
])
def test_nere3173_r1_p1_1_l2_source_order_and_sequence(tmp_path: Path, times: list[str], sequence: list[int] | None) -> None:
    """NERE-3173 R1 P1-1: L2 export validates source order before sorting and requires explicit sequence column."""
    from tools.backtest_backends.importer import _CheckFailed, _load_orderbook_l2

    db, pack, slot, profile = _build_crypto_utc_fixture(tmp_path)
    book = pd.DataFrame(dict(
        instrument_id=["BTCUSDT.BINANCE"] * 2,
        timestamp_utc=[f"2026-03-10T{t}Z" for t in times],
        side=["ask"] * 2, price=[100.0, 101.0], size=[1.0, 1.0],
    ))
    if sequence is not None:
        book["sequence"] = sequence
    with pytest.raises((SnapshotExportError, _CheckFailed)):
        snap = export_backtest_snapshot(
            pack, tmp_path / "exec", slot=slot,
            data_bindings={"market_dbs": {profile.db_id: str(db)}}, aux_tables={"orderbook_l2": book},
        )
        _load_orderbook_l2(resolve_backtest_snapshot_tables(snap.manifest.tables), snap.snapshot_dir)


def test_nere3173_r1_p1_4_aux_window_uses_event_settlement_and_bar_end(tmp_path: Path) -> None:
    """NERE-3173 R1 P1-4: aux window enforces mark end_utc, funding settlement_ts_utc, and session window intersection."""
    from tools.remote.snapshot_export import export_snapshot

    db, pack, slot, profile = _build_crypto_utc_fixture(tmp_path)
    cid, day = "BTCUSDT.BINANCE", "2026-03-10"

    def _exp(tag: str, cutoff: str, tables: dict[str, pd.DataFrame]) -> Any:
        return export_backtest_snapshot(
            pack, tmp_path / tag, slot=slot, data_bindings={"market_dbs": {profile.db_id: str(db)}},
            start_date=day, end_date=day, cutoff_utc=cutoff, aux_tables=tables,
        )

    mark = pd.DataFrame([dict(instrument_id=cid, timestamp_utc=day + "T11:00:00Z", end_utc=day + "T13:00:00Z", mark_close=123.0)])
    funding = pd.DataFrame([dict(instrument_id=cid, timestamp_utc=day + "T08:00:00Z", settlement_ts_utc=day + "T16:00:00Z", funding_rate=0.001)])
    l2_next = pd.DataFrame([dict(instrument_id=cid, timestamp_utc="2026-03-11T09:00:00.125Z", sequence=1, side="ask", price=100.0, size=1.0)])
    snap = _exp("close", day + "T12:00:00Z", {"mark_and_index_bars": mark, "funding_rates": funding})
    assert [snap.manifest.tables[k]["row_count"] for k in ("mark_and_index_bars", "funding_rates")] == [0, 0]
    snap_day = _exp("day", "2026-03-11T12:00:00Z", {"orderbook_l2": l2_next})
    assert snap_day.manifest.tables["orderbook_l2"]["row_count"] == 0

    # Generic export_snapshot also enforces cutoff_utc on orderbook_l2
    l2_pm = pd.DataFrame([dict(instrument_id=cid, timestamp_utc=day + "T13:00:00.125Z", sequence=1, side="ask", price=100.0, size=1.0)])
    m_gen = export_snapshot(
        tmp_path / "gen_l2", date_window=dict(start=day, feature_end=day, label_end=day),
        frames={"orderbook_l2": l2_pm}, table_roles={"orderbook_l2": "orderbook_l2"},
        cutoff_utc=day + "T12:00:00Z", require_remote_enabled=False,
    )
    assert m_gen.tables["orderbook_l2"]["row_count"] == 0


def test_nere3173_r1_p1_5_duckdb_pit_cutoff_preserves_one_nanosecond(tmp_path: Path) -> None:
    """NERE-3173 R1 P1-5: DuckDB TIMESTAMP_NS *_utc columns preserve exact 1ns PIT cutoff without losing precision."""
    db, pack, slot, profile = _build_crypto_utc_fixture(tmp_path)
    with duckdb.connect(str(db)) as conn:
        conn.execute(
            """CREATE TABLE pit_events AS SELECT
            TIMESTAMP_NS '2026-03-10 09:00:00' event_ts_utc,
            CAST(ts AS TIMESTAMP_NS) available_at_utc, tag
            FROM (VALUES ('2026-03-10 12:00:00.000000000', 'exact'),
                         ('2026-03-10 12:00:00.000000001', 'future')) t(ts, tag)"""
        )
    snap = export_backtest_snapshot(
        pack, tmp_path / "exec", slot=slot, data_bindings={"market_dbs": {profile.db_id: str(db)}},
        cutoff_utc="2026-03-10T12:00:00Z", aux_tables=["pit_events"],
    )
    data = pq.read_table(snap.snapshot_dir / snap.manifest.tables["pit_events"]["relpath"])
    assert data["tag"].to_pylist() == ["exact"]


def test_nere3173_r1_p1_7_aux_role_survives_source_filtering(tmp_path: Path) -> None:
    """NERE-3173 R1 P1-7: non-literal pit_events table name preserves NULL instrument_id and CSV aux bypasses bar grid."""
    from tools.remote.snapshot_export import export_snapshot

    db, pack, slot, profile = _build_crypto_utc_fixture(tmp_path)
    day = "2026-03-10"
    with duckdb.connect(str(db)) as conn:
        conn.execute(
            """CREATE TABLE announcements AS SELECT NULL::VARCHAR instrument_id,
            '2026-03-10T08:00:00Z' event_ts_utc, '2026-03-10T09:00:00Z' available_at_utc"""
        )
    snap = export_backtest_snapshot(
        pack, tmp_path / "exec", slot=slot, data_bindings={"market_dbs": {profile.db_id: str(db)}},
        aux_tables={"pit_events": "announcements"},
    )
    assert snap.manifest.tables["announcements"]["row_count"] == 1
    m_db_pit = export_snapshot(
        tmp_path / "remote_db_pit", date_window=dict(start=day, feature_end=day, label_end=day),
        market_db=db, tables=["announcements"], table_roles={"announcements": "pit_events"},
        instruments=["BTCUSDT.BINANCE"], require_remote_enabled=False,
    )
    assert m_db_pit.tables["announcements"]["row_count"] == 1

    csv = tmp_path / "book.csv"
    csv.write_text(
        "instrument_id,timestamp_utc,sequence,side,price,size\n"
        "BTCUSDT.BINANCE,2026-03-10T09:00:00.125Z,1,ask,100,1\n",
        encoding="utf-8",
    )
    manifest = export_snapshot(
        tmp_path / "remote", date_window=dict(start=day, feature_end=day, label_end=day),
        csv_sources={"orderbook_l2": csv}, table_roles={"orderbook_l2": "orderbook_l2"},
        market_slot=slot, frequency="1d", allow_slot_bar_feed_fallback=False, require_remote_enabled=False,
    )
    assert manifest.tables["orderbook_l2"]["row_count"] == 1


def test_nere3173_r2_p1_1_remote_export_rejects_reversed_l2_input(tmp_path: Path) -> None:
    """NERE-3173 R2 P1-1: general export_snapshot shares pre-sort L2 order validation with export_backtest_snapshot."""
    from tools.remote.contracts import ContractValidationError
    from tools.remote.snapshot_export import export_snapshot

    d = "2026-03-10"
    book = pd.DataFrame(dict(
        instrument_id=["BTCUSDT.BINANCE"] * 2,
        timestamp_utc=[d + "T09:00:00.375Z", d + "T09:00:00.125Z"],
        sequence=[2, 1], side=["ask"] * 2, price=[101.0, 100.0], size=[1.0, 1.0],
    ))
    with pytest.raises((ContractValidationError, SnapshotExportError)):
        export_snapshot(
            tmp_path / "remote", date_window=dict(start=d, feature_end=d, label_end=d),
            frames={"orderbook_l2": book}, table_roles={"orderbook_l2": "orderbook_l2"},
            require_remote_enabled=False,
        )


def test_nere3173_r2_p1_4_snapshot_keeps_mark_bar_ending_at_session_close(tmp_path: Path) -> None:
    """NERE-3173 R2 P1-4: single-day window keeps full daily mark bar ending at next 00:00Z while excluding next-day start."""
    from tools.remote.snapshot_export import export_snapshot

    db, pack, slot, profile = _build_crypto_utc_fixture(tmp_path)
    d = "2026-03-10"
    mark = pd.DataFrame([
        dict(instrument_id="BTCUSDT.BINANCE", timestamp_utc=d + "T00:00:00Z", end_utc="2026-03-11T00:00:00Z", available_at_utc="2026-03-11T00:00:00Z", mark_close=123.0),
        dict(instrument_id="BTCUSDT.BINANCE", timestamp_utc="2026-03-11T00:00:00Z", end_utc="2026-03-12T00:00:00Z", available_at_utc="2026-03-12T00:00:00Z", mark_close=124.0),
    ])
    result = export_backtest_snapshot(
        pack, tmp_path / "exec", slot=slot,
        data_bindings={"market_dbs": {profile.db_id: str(db)}},
        aux_tables={"mark_and_index_bars": mark}, start_date=d, end_date=d,
    )
    assert result.manifest.tables["mark_and_index_bars"]["row_count"] == 1
    out_df = pq.read_table(result.snapshot_dir / result.manifest.tables["mark_and_index_bars"]["relpath"]).to_pandas()
    assert out_df["mark_close"].tolist() == [123.0]

    # Same contract holds through general export_snapshot
    m_gen = export_snapshot(
        tmp_path / "remote_mark", date_window=dict(start=d, feature_end=d, label_end=d),
        frames={"mark_and_index_bars": mark}, table_roles={"mark_and_index_bars": "mark_and_index_bars"},
        market_slot=slot, frequency="1d", allow_slot_bar_feed_fallback=False, require_remote_enabled=False,
    )
    assert m_gen.tables["mark_and_index_bars"]["row_count"] == 1


def test_csv_keeps_mark_available_at_session_close(tmp_path: Path) -> None:
    """NERE-3173 R3 P1-4: csv_sources shares mark_and_index_bars bar-end cutoff and respects explicit intraday cutoff_utc."""
    from tools.remote.snapshot_export import export_snapshot

    _, _, slot, _ = _build_crypto_utc_fixture(tmp_path)
    d = "2026-03-10"
    csv = tmp_path / "mark.csv"
    pd.DataFrame([
        dict(instrument_id="BTCUSDT.BINANCE", timestamp_utc=d + "T00:00:00Z",
             end_utc="2026-03-11T00:00:00Z", available_at_utc="2026-03-11T00:00:00Z", mark_close=123.0),
        dict(instrument_id="BTCUSDT.BINANCE", timestamp_utc="2026-03-11T00:00:00Z",
             end_utc="2026-03-12T00:00:00Z", available_at_utc="2026-03-12T00:00:00Z", mark_close=124.0),
    ]).to_csv(csv, index=False)
    manifest = export_snapshot(
        tmp_path / "remote", date_window=dict(start=d, feature_end=d, label_end=d),
        csv_sources={"mark_and_index_bars": csv}, table_roles={"mark_and_index_bars": "mark_and_index_bars"},
        market_slot=slot, frequency="1d", allow_slot_bar_feed_fallback=False, require_remote_enabled=False,
    )
    data = pq.read_table(tmp_path / "remote" / manifest.tables["mark_and_index_bars"]["relpath"])
    assert data["mark_close"].to_pylist() == [123.0]

    # Explicit intraday cutoff_utc still truncates mark bar whose end/available_at is after 12:00Z
    m_cut = export_snapshot(
        tmp_path / "remote_cut", date_window=dict(start=d, feature_end=d, label_end=d),
        csv_sources={"mark_and_index_bars": csv}, table_roles={"mark_and_index_bars": "mark_and_index_bars"},
        market_slot=slot, frequency="1d", cutoff_utc=d + "T12:00:00Z",
        allow_slot_bar_feed_fallback=False, require_remote_enabled=False,
    )
    assert m_cut.tables["mark_and_index_bars"]["row_count"] == 0


@pytest.mark.parametrize("mode", ["wide_no_avail", "wide_with_avail", "long_decimal_avail"])
def test_nere3180_c1_duckdb_l2_external_order_preserves_ns(tmp_path: Path, mode: str) -> None:
    """NERE-3180 C1 (I1 · R2 P0-4 & P1-2): lossless ns external sort preserves +1ns/+2ns and sorts by (avail_ns, ts_ns, inst)."""
    from datetime import date
    from tools.backtest_backends.importer import L2OrderbookStream
    from tools.backtest_backends.snapshot import _stream_duckdb_l2_partition

    t0 = pd.Timestamp("2026-03-10T00:00:00Z")
    with duckdb.connect() as conn:
        if mode == "wide_no_avail":
            conn.execute("""
                CREATE TABLE orderbook_l2 AS SELECT inst AS instrument_id,
                    CAST(ts AS TIMESTAMP_NS) AS timestamp_utc, seq AS sequence,
                    [99.] AS bid_prices, [1.] AS bid_sizes, [101.] AS ask_prices, [1.] AS ask_sizes
                FROM (VALUES ('A','2026-03-10 00:00:00.000000001',1),
                             ('A','2026-03-10 00:00:00.000000002',2),
                             ('B','2026-03-10 00:00:00.000000001',1)) src(inst, ts, seq)
            """)
        elif mode == "wide_with_avail":
            conn.execute("""
                CREATE TABLE orderbook_l2 AS SELECT inst AS instrument_id,
                    CAST(ts AS TIMESTAMP_NS) AS timestamp_utc,
                    CAST(av AS TIMESTAMP_NS) AS available_at_utc, seq AS sequence,
                    [99.] AS bid_prices, [1.] AS bid_sizes, [101.] AS ask_prices, [1.] AS ask_sizes
                FROM (VALUES ('A','2026-03-10 00:00:00.000000001','2026-03-10 00:00:00.000000005',1),
                             ('A','2026-03-10 00:00:00.000000002','2026-03-10 00:00:00.000000007',2),
                             ('B','2026-03-10 00:00:00.000000001','2026-03-10 00:00:00.000000003',1)) src(inst, ts, av, seq)
            """)
        else:
            conn.execute("""
                CREATE TABLE orderbook_l2 AS SELECT inst AS instrument_id,
                    CAST(ts AS TIMESTAMP_NS) AS timestamp_utc,
                    CAST(av AS TIMESTAMP_NS) AS available_at_utc, seq AS sequence,
                    side, lvl AS level, px AS price, sz AS size
                FROM (VALUES ('A','2026-03-10 00:00:00.000000001','2026-03-10 00:00:00.000000005',1,'ask',0,101.0,1.0),
                             ('A','2026-03-10 00:00:00.000000002','2026-03-10 00:00:00.000000007',2,'ask',0,102.0,1.0),
                             ('B','2026-03-10 00:00:00.000000001','2026-03-10 00:00:00.000000003',1,'bid',0,99.0,1.0)) src(inst, ts, av, seq, side, lvl, px, sz)
            """)
        _, entry, meta = _stream_duckdb_l2_partition(
            conn, "orderbook_l2", conn.execute("DESCRIBE orderbook_l2").fetchall(), tmp_path,
            instruments=["A", "B"], start=date(2026, 3, 10), end=date(2026, 3, 10),
            start_utc=t0, cutoff_utc=t0 + pd.Timedelta(seconds=1), parsed_cutoff_utc=None,
        )
    pq_path = tmp_path / entry.relpath
    tbl = pq.read_table(pq_path)
    ts_off = (pd.DatetimeIndex(tbl["timestamp_utc"].to_pandas()).as_unit("ns").asi8 - t0.value).tolist()
    insts = tbl["instrument_id"].to_pylist()
    assert meta["row_count"] == 3
    if mode == "wide_no_avail":
        assert ts_off == [1, 1, 2] and insts == ["A", "B", "A"]
    else:
        av_off = (pd.DatetimeIndex(tbl["available_at_utc"].to_pandas()).as_unit("ns").asi8 - t0.value).tolist()
        assert av_off == [3, 5, 7] and ts_off == [1, 1, 2] and insts == ["B", "A", "A"]
    stream = L2OrderbookStream(pq_path)
    stream.validate_remaining()


def test_nere3180_c1_snapshot_export_streams_duckdb_l2_and_sorts_delayed_frames(tmp_path: Path) -> None:
    """NERE-3180 C1/C2 write side: export_backtest_snapshot streams DuckDB orderbook_l2 and sorts delayed frames by avail_ns."""
    db, pack, slot, profile = _build_crypto_utc_fixture(tmp_path)
    day = "2026-03-10"
    with duckdb.connect(str(db)) as conn:
        conn.execute("""
            CREATE TABLE orderbook_l2 AS SELECT inst AS instrument_id,
                CAST(ts AS TIMESTAMP_NS) AS timestamp_utc,
                CAST(av AS TIMESTAMP_NS) AS available_at_utc, seq AS sequence,
                [49999.] AS bid_prices, [2.] AS bid_sizes, [50001.] AS ask_prices, [2.] AS ask_sizes
            FROM (VALUES ('BTCUSDT.BINANCE','2026-03-10 00:00:00.000000001','2026-03-10 01:00:00.000000001',1),
                         ('BTCUSDT.BINANCE','2026-03-10 00:00:00.000000002','2026-03-10 01:00:00.000000002',2),
                         ('ETHUSDT.BINANCE','2026-03-10 00:00:00.000000001','2026-03-10 00:30:00.000000001',1)) src(inst, ts, av, seq)
        """)
    snap = export_backtest_snapshot(
        pack, tmp_path / "exec_db_l2", slot=slot, data_bindings={"market_dbs": {profile.db_id: str(db)}},
        start_date=day, end_date=day, aux_tables={SNAPSHOT_ROLE_ORDERBOOK_L2: "orderbook_l2"},
    )
    tbl = pq.read_table(snap.snapshot_dir / snap.manifest.tables["orderbook_l2"]["relpath"])
    assert tbl.num_rows == 2
    assert tbl["instrument_id"].to_pylist() == ["BTCUSDT.BINANCE", "BTCUSDT.BINANCE"]
    t0 = pd.Timestamp("2026-03-10T00:00:00Z").value
    assert (pd.DatetimeIndex(tbl["timestamp_utc"].to_pandas()).as_unit("ns").asi8 - t0).tolist() == [1, 2]


@pytest.mark.parametrize("cutoff", [3, 4])
def test_nere3180_r1_p0_1_long_l2_frame_is_atomic(tmp_path: Path, cutoff: int) -> None:
    """NERE-3180 R1 P0-1 (I1/C2): long-format L2 frame is cutoff/sorted/activated atomically by max level available_at_utc."""
    from datetime import date
    from tools.backtest_backends._l2_stream import L2OrderbookStream
    from tools.backtest_backends.snapshot import _stream_duckdb_l2_partition

    t0 = pd.Timestamp("2026-03-10T00:00:00Z")
    with duckdb.connect() as db:
        db.execute("""CREATE TABLE orderbook_l2 AS SELECT instrument_id,
            make_timestamp_ns(epoch_ns(TIMESTAMP_NS '2026-03-10') + 1) timestamp_utc,
            make_timestamp_ns(epoch_ns(TIMESTAMP_NS '2026-03-10') + av) available_at_utc,
            1 AS "sequence", 'ask' AS "side", price, 1.0 AS "size", "level"
            FROM (VALUES ('A',2,100.0,0),('A',4,102.0,1),('B',3,200.0,0))
            t(instrument_id,av,price,level)""")
        _, entry, _ = _stream_duckdb_l2_partition(
            db, "orderbook_l2", db.execute("DESCRIBE orderbook_l2").fetchall(), tmp_path,
            instruments=["A", "B"], start=date(2026, 3, 10), end=date(2026, 3, 10),
            start_utc=t0, cutoff_utc=t0 + pd.Timedelta(cutoff, unit="ns"), parsed_cutoff_utc=None,
        )
    stream = L2OrderbookStream(tmp_path / entry.relpath)
    stream.advance_to(t0.value + 2)
    with pytest.raises(ValueError, match="No causal"):
        stream.sweep("A", "BUY", 1, commit=False)
    stream.advance_to(t0.value + cutoff)
    if cutoff == 4:
        assert stream.sweep("A", "BUY", 2)[:2] == (2.0, 101.0)
    stream.validate_remaining()


@pytest.mark.parametrize("with_external_sort", [False, True])
def test_nere3180_r1_p0_2_duckdb_l2_decimal_schema_across_batches(tmp_path: Path, with_external_sort: bool) -> None:
    """NERE-3180 R1 P0-2 (C1/C2): streaming L2 preserves DuckDB Arrow DECIMAL(12,2) schema across 1024-row batches and external sort."""
    from datetime import date
    from tools.backtest_backends.snapshot import _stream_duckdb_l2_partition

    t0 = pd.Timestamp("2026-03-10T00:00:00Z")
    with duckdb.connect() as db:
        if not with_external_sort:
            db.execute("""CREATE TABLE orderbook_l2 AS SELECT 'A' instrument_id,
                make_timestamp_ns(epoch_ns(TIMESTAMP_NS '2026-03-10') + i) timestamp_utc,
                i AS "sequence", 'ask' AS "side",
                CAST(CASE WHEN i=1025 THEN 102.50 ELSE 99.50 END AS DECIMAL(12,2)) price,
                1 AS "size" FROM range(1, 1026) t(i)""")
            insts = ["A"]
        else:
            db.execute("""CREATE TABLE orderbook_l2 AS
                SELECT 'A' instrument_id, make_timestamp_ns(epoch_ns(TIMESTAMP_NS '2026-03-10') + i) timestamp_utc,
                    i AS "sequence", 'ask' AS "side",
                    CAST(CASE WHEN i=1025 THEN 102.50 ELSE 99.50 END AS DECIMAL(12,2)) price, 1 AS "size"
                FROM range(1, 1026) t(i)
                UNION ALL SELECT 'B', make_timestamp_ns(epoch_ns(TIMESTAMP_NS '2026-03-10') + 1), 1, 'ask',
                    CAST(100.25 AS DECIMAL(12,2)), 1""")
            insts = ["A", "B"]
        _, entry, _ = _stream_duckdb_l2_partition(
            db, "orderbook_l2", db.execute("DESCRIBE orderbook_l2").fetchall(), tmp_path,
            instruments=insts, start=date(2026, 3, 10), end=date(2026, 3, 10),
            start_utc=t0, cutoff_utc=t0 + pd.Timedelta(1025, unit="ns"), parsed_cutoff_utc=None,
        )
    prices = pq.read_table(tmp_path / entry.relpath)["price"]
    assert len(prices) == (1026 if with_external_sort else 1025) and float(prices[-1].as_py()) == 102.5


def test_nere3180_r1_p0_3_l2_cutoff_excludes_future_sequence_from_validation(tmp_path: Path) -> None:
    """NERE-3180 R1 P0-3 (I1/C1): exact ns cutoff filters future rows before sequence validation; in-window gap still fails."""
    from tools.backtest_backends.snapshot import _stream_duckdb_l2_partition

    t0 = pd.Timestamp("2026-03-10T00:00:00Z")
    with duckdb.connect() as db:
        db.execute("""CREATE TABLE orderbook_l2 AS SELECT 'A' instrument_id,
            TIMESTAMPTZ '2026-03-10 00:00:00+00' timestamp_utc,
            1 AS "sequence", 'ask' AS "side", 100.0 price, 1 AS "size" """)

        def export(cut_ns: int) -> list[int]:
            _, entry, _ = _stream_duckdb_l2_partition(
                db, "orderbook_l2", db.execute("DESCRIBE orderbook_l2").fetchall(), tmp_path,
                instruments=["A"], start=t0.date(), end=t0.date(), start_utc=t0,
                cutoff_utc=t0 + pd.Timedelta(cut_ns, unit="ns"), parsed_cutoff_utc=None,
            )
            return pq.read_table(tmp_path / entry.relpath)["sequence"].to_pylist()

        assert export(999) == [1]
        db.execute("""INSERT INTO orderbook_l2 VALUES
            ('A', TIMESTAMPTZ '2026-03-10 00:00:00.000001+00', 3, 'ask', 100.0, 1)""")
        assert export(999) == [1]
        with pytest.raises(SnapshotExportError, match="sequence gap"):
            export(1000)


@pytest.mark.parametrize("via_frame", [False, True])
def test_nere3180_r2_p1_1_long_l2_preserves_source_availability(tmp_path: Path, via_frame: bool) -> None:
    """NERE-3180 R2 P1-1 (I1/C1): long-format L2 preserves per-level source available_at_utc while cutting off/sorting/activating atomically."""
    import pyarrow as pa
    from tools.backtest_backends._l2_stream import L2OrderbookStream
    from tools.backtest_backends.snapshot import _prepare_aux_frame, _stream_duckdb_l2_partition, _write_l2_frame_partition

    t0 = pd.Timestamp("2026-03-10T00:00:00Z")
    cut = t0 + pd.Timedelta(4, unit="ns")
    if not via_frame:
        with duckdb.connect() as db:
            db.execute("""CREATE TABLE orderbook_l2 AS SELECT instrument_id,
                make_timestamp_ns(epoch_ns(TIMESTAMP_NS '2026-03-10') + 1) timestamp_utc,
                make_timestamp_ns(epoch_ns(TIMESTAMP_NS '2026-03-10') + av) available_at_utc,
                1 AS "sequence", 'ask' AS "side", price, 1.0 AS "size", "level"
                FROM (VALUES ('A',2,100.0,0),('A',4,102.0,1),('B',3,200.0,0))
                t(instrument_id,av,price,level)""")
            _, entry, _ = _stream_duckdb_l2_partition(
                db, "orderbook_l2", db.execute("DESCRIBE orderbook_l2").fetchall(), tmp_path,
                instruments=["A", "B"], start=t0.date(), end=t0.date(), start_utc=t0,
                cutoff_utc=cut, parsed_cutoff_utc=None,
            )
    else:
        raw_df = pd.DataFrame([
            {"instrument_id": "A", "timestamp_utc": t0 + pd.Timedelta(1, unit="ns"), "available_at_utc": t0 + pd.Timedelta(2, unit="ns"), "sequence": 1, "side": "ask", "price": 100.0, "size": 1.0, "level": 0},
            {"instrument_id": "A", "timestamp_utc": t0 + pd.Timedelta(1, unit="ns"), "available_at_utc": t0 + pd.Timedelta(4, unit="ns"), "sequence": 1, "side": "ask", "price": 102.0, "size": 1.0, "level": 1},
            {"instrument_id": "B", "timestamp_utc": t0 + pd.Timedelta(1, unit="ns"), "available_at_utc": t0 + pd.Timedelta(3, unit="ns"), "sequence": 1, "side": "ask", "price": 200.0, "size": 1.0, "level": 0},
        ])
        prep = _prepare_aux_frame(SNAPSHOT_ROLE_ORDERBOOK_L2, raw_df, instruments=["A", "B"], start=t0.date(), end=t0.date(), start_utc=t0, cutoff_utc=cut)
        _, entry, _ = _write_l2_frame_partition(prep, "orderbook_l2", tmp_path, start=t0.date(), end=t0.date(), parsed_cutoff_utc=None)
    pq_path = tmp_path / entry.relpath
    table = pq.read_table(pq_path)
    clocks = table["available_at_utc"].cast(pa.int64()).to_pylist()
    a_levels = {level: ns - t0.value for inst, level, ns in zip(table["instrument_id"].to_pylist(), table["level"].to_pylist(), clocks) if inst == "A"}
    assert a_levels == {0: 2, 1: 4}
    assert table["instrument_id"].to_pylist() == ["B", "A", "A"]
    stream = L2OrderbookStream(pq_path)
    stream.advance_to(t0.value + 2)
    with pytest.raises(ValueError, match="No causal"):
        stream.sweep("A", "BUY", 1, commit=False)
    stream.advance_to(t0.value + 4)
    assert stream.sweep("A", "BUY", 2)[:2] == (2.0, 101.0)
    stream.validate_remaining()


@pytest.mark.parametrize("exc_kind, expect_swallowed", [
    ("calendar_coverage", True),
    ("key_error", True),
    ("value_error", False),
    ("contract_validation", False),
    ("runtime_error", False),
    ("type_error", False),
    ("attribute_error", False),
])
def test_nere3278_snapshot_export_calendar_owner_narrows_exceptions(
    tmp_path: Path, exc_kind: str, expect_swallowed: bool,
) -> None:
    """NERE-3278: snapshot_export narrows calendar ownership catch sites without swallowing invalid inputs or bugs."""
    from datetime import date
    from tools.remote import snapshot_export as se
    from tools.remote.contracts import ContractValidationError
    from utils.session_calendar import CalendarCoverageError

    exc_cls = {
        "calendar_coverage": CalendarCoverageError,
        "key_error": KeyError,
        "value_error": ValueError,
        "contract_validation": ContractValidationError,
        "runtime_error": RuntimeError,
        "type_error": TypeError,
        "attribute_error": AttributeError,
    }[exc_kind]

    class _FaultyCal:
        timezone = "UTC"

        def session_at(self, ts_utc, view="ETH", *, frequency=None):
            raise exc_cls("injected failure")

    df = pd.DataFrame({
        "timestamp_utc": [pd.Timestamp("2026-01-05T10:00:00Z")],
        "instrument_id": ["A"],
    })
    csv_path = tmp_path / "bars.csv"
    csv_path.write_text("timestamp_utc,instrument_id,close\n2026-01-05T10:00:00Z,A,10.0\n", encoding="utf-8")

    cal = _FaultyCal()
    if expect_swallowed:
        owners = se._resolve_session_owner_dates(
            df, df["timestamp_utc"], calendar=cal, calendar_view="ETH", calendar_freq="1d", timezone_name="UTC",
        )
        assert owners.tolist() == [None]
        mask = se._filter_calendar_mask(
            df, pd.Series([date(2026, 1, 5)]), valid_sessions={date(2026, 1, 5)},
            calendar=cal, calendar_view="ETH", calendar_freq="1d", timezone_name="UTC",
        )
        assert mask.tolist() == [False]
        csv_df = se._read_csv_window_frozen(
            "bars", csv_path, start=date(2026, 1, 1), cutoff=date(2026, 1, 10),
            declared_cols=None, is_static=False, timezone_name="UTC",
            calendar=cal, calendar_view="ETH", calendar_freq="1d",
        )
        assert csv_df.empty
    else:
        with pytest.raises(exc_cls, match="injected failure"):
            se._resolve_session_owner_dates(
                df, df["timestamp_utc"], calendar=cal, calendar_view="ETH", calendar_freq="1d", timezone_name="UTC",
            )
        with pytest.raises(exc_cls, match="injected failure"):
            se._filter_calendar_mask(
                df, pd.Series([date(2026, 1, 5)]), valid_sessions={date(2026, 1, 5)},
                calendar=cal, calendar_view="ETH", calendar_freq="1d", timezone_name="UTC",
            )
        with pytest.raises(exc_cls, match="injected failure"):
            se._read_csv_window_frozen(
                "bars", csv_path, start=date(2026, 1, 1), cutoff=date(2026, 1, 10),
                declared_cols=None, is_static=False, timezone_name="UTC",
                calendar=cal, calendar_view="ETH", calendar_freq="1d",
            )


def test_nere3278_pit_base_metadata_only_swallows_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """NERE-3278: _pit_base_metadata falls back on ImportError but surfaces unexpected errors."""
    import builtins
    from tools.remote import snapshot_export as se

    orig_import = builtins.__import__

    def _raise_import(name, *a, **kw):
        if name == "backtest_and_analysis.time_series":
            raise ImportError("missing optional module")
        return orig_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", _raise_import)
    assert se._pit_base_metadata()["bar_evaluation_schema"] == "bar_evaluation.v2"

    def _raise_runtime(name, *a, **kw):
        if name == "backtest_and_analysis.time_series":
            raise RuntimeError("corrupt import state")
        return orig_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", _raise_runtime)
    with pytest.raises(RuntimeError, match="corrupt import state"):
        se._pit_base_metadata()


@pytest.mark.parametrize("field,value", [("frequency", "invalid"), ("session_view", "bad")])
def test_snapshot_rejects_invalid_calendar_fields(tmp_path: Path, field: str, value: str) -> None:
    """NERE-3278 R1 P1-1: real SessionCalendar rejects invalid frequency/session_view instead of silently dropping rows."""
    from tools.remote.snapshot_export import export_snapshot

    day = "2026-01-05"
    cal = SessionCalendar("XNYS", day, day)
    ts = cal.bar_grid("1h", day, day).timestamp_utc.iloc[:2].tolist()
    bars = pd.DataFrame(dict(
        timestamp_utc=ts, instrument_id=["A", "A"],
        frequency=["1h", "1h"], session_view=["ETH", "ETH"], close=[30.0, 31.0],
    ))
    bars.loc[1, field] = value
    with pytest.raises(ValueError, match="frequency|view"):
        export_snapshot(
            tmp_path / "snapshot", date_window=dict(start=day, feature_end=day, label_end=day),
            calendar=cal, frames={"bars": bars}, require_remote_enabled=False,
        )

    # Real out-of-coverage bar (CalendarCoverageError) still drops cleanly while in-coverage bars survive.
    out_of_cov = pd.DataFrame(dict(
        timestamp_utc=[ts[0], pd.Timestamp("2026-01-06T15:00:00Z")], instrument_id=["A", "A"],
        frequency=["1h", "1h"], session_view=["ETH", "ETH"], close=[30.0, 31.0],
    ))
    manifest = export_snapshot(
        tmp_path / "snapshot_cov", date_window=dict(start=day, feature_end=day, label_end=day),
        calendar=cal, frames={"bars": out_of_cov}, require_remote_enabled=False,
    )
    assert manifest.tables["bars"]["row_count"] == 1


@pytest.mark.parametrize("source_kind", ["csv_string", "frame_string", "frame_tz_dtype"])
def test_nere3290_c1_c2_c3_snapshot_export_tz_offset_boundary_and_i1_prefix(
    tmp_path: Path, source_kind: str,
) -> None:
    """NERE-3290 C1/C2/C3 (I1): timezone-aware timestamps normalize to UTC before date-window cropping across paths."""
    from tools.remote.snapshot_export import export_snapshot

    window = {"start": "2026-01-10", "feature_end": "2026-01-10", "label_end": "2026-01-10"}
    if source_kind == "frame_tz_dtype":
        ny_df = pd.DataFrame({
            "timestamp_utc": pd.DatetimeIndex(
                ["2026-01-10T18:00:00-05:00", "2026-01-10T23:00:00-05:00"]
            ).tz_convert("America/New_York"),
            "tag": ["ny_in_utc_10", "ny_c1_leak_utc_11"],
            "val": [1.0, 2.0],
        })
        sh_df = pd.DataFrame({
            "timestamp_utc": pd.DatetimeIndex(
                ["2026-01-11T01:00:00+08:00", "2026-01-11T09:00:00+08:00"]
            ).tz_convert("Asia/Shanghai"),
            "tag": ["sh_c2_keep_utc_10", "sh_out_utc_11"],
            "val": [3.0, 4.0],
        })
        m1 = export_snapshot(
            tmp_path / "tz_base", date_window=window, frames={"ny": ny_df, "sh": sh_df},
            require_remote_enabled=False,
        )
        out_ny = pq.read_table(tmp_path / "tz_base" / m1.tables["ny"]["relpath"]).to_pandas()
        out_sh = pq.read_table(tmp_path / "tz_base" / m1.tables["sh"]["relpath"]).to_pandas()
        assert out_ny["tag"].tolist() == ["ny_in_utc_10"]
        assert out_sh["tag"].tolist() == ["sh_c2_keep_utc_10"]

        # I1 Prefix Invariance: mutating out-of-window future tz-aware rows keeps hashes identical.
        ny_mut = ny_df.copy()
        ny_mut.loc[ny_mut["tag"] == "ny_c1_leak_utc_11", "val"] = 999999.0
        sh_mut = sh_df.copy()
        sh_mut.loc[sh_mut["tag"] == "sh_out_utc_11", "val"] = -999999.0
        m2 = export_snapshot(
            tmp_path / "tz_mut", date_window=window, frames={"ny": ny_mut, "sh": sh_mut},
            require_remote_enabled=False,
        )
        assert m2.content_sha256 == m1.content_sha256
        return

    rows = [
        {"timestamp_utc": "2026-01-10T10:00:00Z", "pub_date": "2026-01-10", "tag": "utc_in", "val": 1.0},
        {"timestamp_utc": "2026-01-11T01:00:00+08:00", "pub_date": "2026-01-11T01:00:00+08:00", "tag": "c2_plus08_keep", "val": 2.0},
        {"timestamp_utc": "2026-01-10T23:00:00-05:00", "pub_date": "2026-01-10", "tag": "c1_minus05_primary_drop", "val": 3.0},
        {"timestamp_utc": "2026-01-10T12:00:00Z", "pub_date": "2026-01-10T23:00:00-05:00", "tag": "c1_minus05_pit_drop", "val": 4.0},
        {"timestamp_utc": "2026-01-11T00:00:00Z", "pub_date": "2026-01-10", "tag": "utc_next_day_drop", "val": 5.0},
    ]
    mut_rows = [
        {**r, "val": (999999.0 if "drop" in str(r["tag"]) else r["val"])}
        for r in rows
    ] + [{"timestamp_utc": "2026-01-12T00:00:00Z", "pub_date": "2026-01-12", "tag": "extra_future", "val": -1.0}]

    if source_kind == "csv_string":
        p1, p2 = tmp_path / "base.csv", tmp_path / "mut.csv"
        pd.DataFrame(rows).to_csv(p1, index=False)
        pd.DataFrame(mut_rows).to_csv(p2, index=False)
        m1 = export_snapshot(
            tmp_path / "csv_base", date_window=window, csv_sources={"events": p1}, require_remote_enabled=False,
        )
        m2 = export_snapshot(
            tmp_path / "csv_mut", date_window=window, csv_sources={"events": p2}, require_remote_enabled=False,
        )
    else:
        m1 = export_snapshot(
            tmp_path / "df_base", date_window=window, frames={"events": pd.DataFrame(rows)}, require_remote_enabled=False,
        )
        m2 = export_snapshot(
            tmp_path / "df_mut", date_window=window, frames={"events": pd.DataFrame(mut_rows)}, require_remote_enabled=False,
        )
    out = pq.read_table((tmp_path / ("csv_base" if source_kind == "csv_string" else "df_base")) / m1.tables["events"]["relpath"]).to_pandas()
    assert out["tag"].tolist() == ["utc_in", "c2_plus08_keep"]
    assert m1.tables["events"]["max_date"] == "2026-01-10"
    assert m2.content_sha256 == m1.content_sha256


@pytest.mark.parametrize(
    ("raw", "tz_name", "expected"),
    [
        ("2026-01-10", None, "2026-01-10"),
        ("2026-01-10", "Asia/Shanghai", "2026-01-10"),
        ("2026-01-10", "America/New_York", "2026-01-10"),
        ("2026-01-10T23:00:00", "Asia/Shanghai", "2026-01-10"),
        ("2026-01-10T23:00:00-05:00", None, "2026-01-11"),
        ("2026-01-11T01:00:00+08:00", None, "2026-01-10"),
        ("2026-01-10T18:00:00Z", None, "2026-01-10"),
        ("2026-01-10T18:00:00Z", "Asia/Shanghai", "2026-01-11"),
        ("2026-01-11T01:00:00+08:00", "Asia/Shanghai", "2026-01-11"),
    ],
)
def test_nere3290_c4_parse_single_date_pure_naive_and_explicit_tz(
    raw: str, tz_name: str | None, expected: str,
) -> None:
    """NERE-3290 C4: pure dates & naive datetimes keep calendar day; tz-aware honors explicit timezone_name or UTC."""
    from datetime import date, datetime
    from tools.remote.snapshot_export import _parse_single_date

    assert _parse_single_date(raw, timezone_name=tz_name) == date.fromisoformat(expected)
    assert _parse_single_date(date(2026, 1, 10), timezone_name=tz_name) == date(2026, 1, 10)
    assert _parse_single_date(datetime(2026, 1, 10, 23, 0), timezone_name=tz_name) == date(2026, 1, 10)


def test_nere3290_c4_c5_explicit_timezone_csv_frame_parity_and_errors(tmp_path: Path) -> None:
    """NERE-3290 C4/C5: explicit timezone_name parity across CSV/DatetimeTZDtype, plus fail-closed ContractValidationError."""
    from tools.remote.contracts import ContractValidationError
    from tools.remote.snapshot_export import _parse_single_date, _series_to_dates, export_snapshot

    window = {"start": "2026-01-10", "feature_end": "2026-01-10", "label_end": "2026-01-10"}
    csv_path = tmp_path / "sh.csv"
    csv_path.write_text(
        "timestamp_utc,tag\n"
        "2026-01-10T15:00:00Z,in_sh_10\n"
        "2026-01-10T18:00:00Z,out_sh_11\n",
        encoding="utf-8",
    )
    m_csv = export_snapshot(
        tmp_path / "out_csv", date_window=window, csv_sources={"bars": csv_path},
        timezone_name="Asia/Shanghai", require_remote_enabled=False,
    )
    tz_df = pd.DataFrame({
        "timestamp_utc": pd.DatetimeIndex(["2026-01-10T15:00:00Z", "2026-01-10T18:00:00Z"]),
        "tag": ["in_sh_10", "out_sh_11"],
    })
    m_df = export_snapshot(
        tmp_path / "out_df", date_window=window, frames={"bars": tz_df},
        timezone_name="Asia/Shanghai", require_remote_enabled=False,
    )
    csv_tags = pq.read_table(tmp_path / "out_csv" / m_csv.tables["bars"]["relpath"]).to_pandas()["tag"].tolist()
    df_tags = pq.read_table(tmp_path / "out_df" / m_df.tables["bars"]["relpath"]).to_pandas()["tag"].tolist()
    assert csv_tags == df_tags == ["in_sh_10"]

    for bad in ("", "   ", "not-a-date", "2026-02-30", None, float("nan"), True, 123.45):
        with pytest.raises(ContractValidationError):
            _parse_single_date(bad)
    with pytest.raises(ContractValidationError):
        _series_to_dates(pd.Series(["2026-01-10", "not-a-date"]))
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("date,pub_date\n2026-01-10,not-a-date\n", encoding="utf-8")
    with pytest.raises(ContractValidationError):
        export_snapshot(
            tmp_path / "out_bad", date_window=window, csv_sources={"events": bad_csv},
            require_remote_enabled=False,
        )


@pytest.mark.parametrize("source_kind", ["csv", "csv_primary_compact", "frame"])
def test_nere3290_r1_p1_1_snapshot_preserves_temporal_inputs(tmp_path: Path, source_kind: str) -> None:
    """NERE-3290 R1 P1-1: CSV compact YYYYMMDD date cols stay string on re-read and frame epoch-ns ints stay supported."""
    from tools.remote import export_snapshot

    window = dict.fromkeys(("start", "feature_end", "label_end"), "2026-01-10")
    if source_kind == "csv":
        source = tmp_path / "events.csv"
        source.write_text(
            "timestamp_utc,pub_date,score\n"
            "2026-01-10T12:00:00Z,20260110,7\n"
            "2026-01-10T12:00:00Z,20260111,9\n",
            encoding="utf-8",
        )
        inputs: dict[str, Any] = {"csv_sources": {"events": source}}
    elif source_kind == "csv_primary_compact":
        source = tmp_path / "compact.csv"
        source.write_text("date,score\n20260110,7\n20260111,9\n", encoding="utf-8")
        inputs = {"csv_sources": {"events": source}}
    else:
        frame = pd.DataFrame({"timestamp_utc": [1768046400000000000, 1768132800000000000], "score": [7, 9]})
        inputs = {"frames": {"events": frame}}
    manifest = export_snapshot(
        tmp_path / "out", date_window=window, require_remote_enabled=False, **inputs,
    )
    assert manifest.tables["events"]["row_count"] == 1
    assert manifest.tables["events"]["max_date"] == "2026-01-10"
    exported = pq.read_table(tmp_path / "out" / manifest.tables["events"]["relpath"]).to_pandas()
    assert exported["score"].tolist() == [7]



@pytest.mark.parametrize("zone,expected", [("Asia/Shanghai", "2025-01-02"), (None, "2025-01-01")])
def test_epoch_session_date_and_snapshot(tmp_path, zone, expected):
    from datetime import date, datetime

    import numpy as np
    from tools.remote._temporal import parse_temporal_date
    from tools.remote.snapshot_export import export_snapshot

    def parse(raw):
        return parse_temporal_date(raw, timezone_name=zone, allow_epoch_ns=True)

    day = date(2025, 1, 1)
    iso = "2025-01-01T23:00:00Z"
    epoch = pd.Timestamp(iso).value
    assert parse(epoch) == parse(np.int64(epoch)) == parse(iso) == date.fromisoformat(expected)
    for raw in (day, str(day), datetime(2025, 1, 1, 23), pd.Timestamp("2025-01-01 23:00"),
                np.datetime64("2025-01-01T23:00")):
        assert parse(raw) == day
    for flag in (True, False):
        with pytest.raises(ValueError):
            parse(flag)

    frame = pd.DataFrame({"timestamp_utc": [pd.Timestamp("2025-01-01T15:59Z").value, epoch],
                          "tag": ["early", "late"]})
    manifest = export_snapshot(
        tmp_path, date_window=dict.fromkeys(("start", "feature_end", "label_end"), str(day)),
        frames={"events": frame}, timezone_name=zone, require_remote_enabled=False,
    )
    tags = pq.read_table(tmp_path / manifest.tables["events"]["relpath"])["tag"].to_pylist()
    assert tags == (["early"] if zone else ["early", "late"])


def test_calendar_snapshot_epoch_ns_matches_iso_and_prefix(tmp_path):
    from tools.remote.contracts import ContractValidationError
    from tools.remote.snapshot_export import export_snapshot

    day = "2025-01-02"
    calendar = SessionCalendar("XSHG", day, "2025-01-03")

    def export(name, times):
        frame = pd.DataFrame({"timestamp_utc": times, "tag": ["in_s1", "after_close_s1", "future"][:len(times)]})
        out = tmp_path / name
        manifest = export_snapshot(
            out, date_window=dict.fromkeys(("start", "feature_end", "label_end"), day),
            frames={"bars": frame}, timezone_name="Asia/Shanghai", calendar=calendar, require_remote_enabled=False,
        )
        return pq.read_table(out / manifest.tables["bars"]["relpath"]).to_pandas()

    iso = ["2025-01-02T02:00:00Z", "2025-01-02T10:00:00Z"]
    epoch = [pd.Timestamp(t).value for t in iso]
    assert export("iso", iso)["tag"].tolist() == ["in_s1"]
    bars = export("epoch", epoch)
    assert bars["tag"].tolist() == ["in_s1"]
    pd.testing.assert_frame_equal(bars, export("prefix", epoch[:1]))
    pd.testing.assert_frame_equal(bars, export("extended", [*epoch, pd.Timestamp("2025-01-03T02:00Z").value]))
    with pytest.raises(ContractValidationError):
        export("invalid", [True])


@pytest.mark.parametrize("via_db", [False, True])
def test_nere3413_snapshot_only_complete_trade_and_mark_bars(tmp_path: Path, via_db: bool) -> None:
    db, pack, slot, profile = _build_crypto_utc_fixture(tmp_path)
    with duckdb.connect(str(db)) as conn:
        conn.execute("ALTER TABLE market_bars ADD COLUMN is_complete BOOLEAN")
        conn.execute("""UPDATE market_bars SET is_complete = CASE day(timestamp_utc)
                        WHEN 9 THEN FALSE WHEN 10 THEN TRUE ELSE NULL END""")
        conn.execute("""CREATE TABLE marks AS SELECT instrument_id, timestamp_utc, close AS mark_close,
                        is_complete FROM market_bars""")
        marks = conn.execute("SELECT * FROM marks").df()
    snap = export_backtest_snapshot(
        pack, tmp_path / "exec", slot=slot, data_bindings={"market_dbs": {profile.db_id: str(db)}},
        aux_tables={"mark_and_index_bars": "marks" if via_db else marks},
        start_date="2026-03-09", end_date="2026-03-11",
    )
    assert len(snap.manifest.tables) == 2
    for info in snap.manifest.tables.values():
        frame = pd.read_parquet(snap.snapshot_dir / info["relpath"])
        assert frame.timestamp_utc.tolist() == [pd.Timestamp("2026-03-10T00:00Z")]
        assert frame.is_complete.tolist() == [True]
