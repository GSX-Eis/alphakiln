"""Spec-First tests (S3-1..S3-5 + Gate 1 R1 regressions) for local MP batch executor, attempts/ crash recovery, and atomic gate cache."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import pickle
import signal
import subprocess
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from _local_mp_batch_fixtures import (
    SyntheticBar1dLookaheadFactor as _SyntheticBar1dLookaheadFactor,
    SyntheticBar1dRatioFactor as _SyntheticBar1dRatioFactor,
    SyntheticScaleFactor as _SyntheticScaleFactor,
    SyntheticTwoStage5MinFactor as _SyntheticTwoStage5MinFactor,
    abort_during_attempt_write as _abort_during_attempt_write,
    bar_1d_dynamic_pit_factory as _bar_1d_dynamic_pit_factory,
    crash_once_factor_factory as _crash_once_factor_factory,
    injected_verify_batch as _injected_verify_batch,
    preverified_batch_fn as _preverified_batch_fn,
    spawn_factor_factory as _spawn_factor_factory,
    spawn_resource_probe_factory as _spawn_resource_probe_factory,
)
from backtest_and_analysis.analysis_runner import local_mp_batch as local_mp_batch_mod
from backtest_and_analysis.analysis_runner.local_mp_batch import (
    FactorBatchTask,
    LocalMpBatchConfig,
    REQUIRED_THREAD_ENV_VARS,
    open_worker_readonly_duckdb,
    route_factor_shards,
    run_local_mp_batch,
)
from backtest_and_analysis.evaluation.causal_gate import CausalGateResult, validate_causal_gate_evidence
from backtest_and_analysis.evaluation.causal_gate_cache import (
    build_causal_gate_cache_key,
    load_causal_gate_cache,
    save_causal_gate_cache,
)
from utils.db_transactions import import_transaction
from utils.factor_base import FactorBase
from utils.market_factor import (
    AttemptPublishError,
    AttemptPublisher,
    MarketFactorValueStore,
    assert_publish_retry_recovery,
    build_identity_record,
    compute_factor_identity_hash,
    write_isolated_attempt,
)
from utils.market_factor.writer import _owner_tag
from utils.session_calendar import SessionCalendar


def _make_synthetic_market_db(
    db_path: Path, *, perturb_future: bool = False, cal: SessionCalendar | None = None,
) -> tuple[SessionCalendar, list[str], str, str]:
    """Create a compact 2-month (2024-01 + 2024-02) CN equity synthetic DuckDB crossing weekend/month boundaries."""
    from market_db_samples import declare_market_db

    resolved_cal = cal if cal is not None else SessionCalendar("XSHG", "2024-01-29", "2024-02-07", rth_reference_calendar="XSHG")
    sessions = [ts.strftime("%Y-%m-%d") for ts in resolved_cal.sessions()]
    stocks = ["000001.XSHE", "000002.XSHE"]
    rows = []
    for si, code in enumerate(stocks):
        for di, sdate in enumerate(sessions):
            px = 10.0 + 2.0 * si + 0.25 * di + 0.1 * np.sin(di + si)
            if perturb_future and sdate >= "2024-02-05":
                px = px * 50.0 + 1000.0
            rows.append((pd.Timestamp(sdate).date(), code, float(px), 1000.0 + 10.0 * di, 1.0))
    with duckdb.connect(str(db_path)) as conn, import_transaction(conn):
        declare_market_db(conn, "cn_equity")
        conn.execute("CREATE TABLE price_data_daily (date DATE, stock_code VARCHAR, close DOUBLE, volume DOUBLE, factor DOUBLE)")
        conn.executemany("INSERT INTO price_data_daily VALUES (?, ?, ?, ?, ?)", rows)
    return resolved_cal, stocks, sessions[0], sessions[-1]


def _build_cross_month_batch(
    cal: SessionCalendar, *, factor_id: str, batch_id: str, value_offset: float = 0.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    grid = cal.bar_grid("1d")
    jan = grid.loc[grid["session_id"].str.startswith("2024-01")].iloc[:2]
    feb = grid.loc[grid["session_id"].str.startswith("2024-02")].iloc[:2]
    keys = pd.concat([jan, feb], ignore_index=True)
    opts = dict(
        factor_id=factor_id, factor_class="tests.CrossMonth", source_sha256="a" * 64, params={},
        frequency="1d", session_view="ETH", analysis_mode="cross_sectional", bucket_strategy="session",
        calendar_hash=cal.calendar_hash, slot_id="test_market", slot_config_hash="b" * 64,
        adjustment_policy="none", slot_data_fingerprint={"duckdb_version": "v1"}, code_version="test-code",
    )
    digest, payload = compute_factor_identity_hash(**opts)
    rec = build_identity_record(factor_identity_hash=digest, payload=payload, code_version_source="test")
    frames = []
    for si, inst in enumerate(("000001.XSHE", "000002.XSHE")):
        frames.append(keys.assign(
            factor_id=factor_id, factor_identity_hash=digest, frequency="1d", session_view="ETH",
            instrument_id=inst, factor_value=np.arange(len(keys), dtype=float) + si * 0.5 + value_offset,
            source_build_id="build-1", calendar_hash=cal.calendar_hash, code_version="test-code",
            created_at=pd.Timestamp("2024-03-01", tz="UTC"), batch_id=batch_id,
        ))
    return pd.concat(frames, ignore_index=True), rec


@pytest.fixture(scope="module")
def shared_calendar() -> SessionCalendar:
    return SessionCalendar("XSHG", "2024-01-29", "2024-02-07", rth_reference_calendar="XSHG")


@pytest.fixture(scope="module")
def shared_market_db(
    tmp_path_factory: pytest.TempPathFactory, shared_calendar: SessionCalendar,
) -> tuple[Path, SessionCalendar, list[str], str, str]:
    db_path = tmp_path_factory.mktemp("s3_market") / "market.duckdb"
    cal, stocks, start_date, end_date = _make_synthetic_market_db(db_path, cal=shared_calendar)
    return db_path, cal, stocks, start_date, end_date


# ---------------------------------------------------------------------------
# S3-1: Hard-crash recovery (P1-6) + deterministic winner + idempotent retry
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("crash_mode", ["sigkill", "os_exit"])
def test_s3_1_publisher_hard_crash_recovery_and_idempotent_retry(
    tmp_path: Path, shared_calendar: SessionCalendar, crash_mode: str,
) -> None:
    """S3-1 (I6): hard crash after shard 1 -> verify_store fails -> restart recovers -> retry idempotent."""
    cal = shared_calendar
    store = MarketFactorValueStore(tmp_path / "live_store", write_owner="pub-s3-1")
    attempts_root = tmp_path / "attempts"

    df_a, rec = _build_cross_month_batch(cal, factor_id="cross_month_alpha", batch_id="batch-worker-a", value_offset=0.0)
    df_b, _ = _build_cross_month_batch(cal, factor_id="cross_month_alpha", batch_id="batch-worker-b", value_offset=100.0)

    art_a = write_isolated_attempt(attempts_root, run_id="run_001", attempt_seq=1, worker_id="worker_a", df=df_a, identity_record=rec, calendar=cal)
    art_b = write_isolated_attempt(attempts_root, run_id="run_001", attempt_seq=2, worker_id="worker_b", df=df_b, identity_record=rec, calendar=cal)
    assert art_a.attempt_dir.name == "attempt_01_worker_a"
    assert art_b.attempt_dir.name == "attempt_02_worker_b"
    assert art_a.year_months == ("2024-01", "2024-02")

    cal_pkl = tmp_path / "cal.pkl"
    cal_pkl.write_bytes(pickle.dumps(cal))
    kill_expr = (
        "os.kill(os.getpid(), signal.SIGKILL)"
        if (crash_mode == "sigkill" and hasattr(signal, "SIGKILL"))
        else "os._exit(9)"
    )
    crash_script = (
        "import os, pickle, signal, sys\n"
        "from pathlib import Path\n"
        "from utils.market_factor.attempt_publisher import AttemptPublisher\n"
        "from utils.market_factor.store import MarketFactorValueStore\n"
        "cal = pickle.loads(Path(sys.argv[3]).read_bytes())\n"
        "store = MarketFactorValueStore(sys.argv[1], write_owner='pub-s3-1')\n"
        "orig = os.replace\n"
        "def crash_on_first_shard(s, d):\n"
        "    orig(s, d)\n"
        f"    if Path(d).suffix == '.parquet': {kill_expr}\n"
        "os.replace = crash_on_first_shard\n"
        "AttemptPublisher(store, attempts_root=sys.argv[2], write_owner='pub-s3-1').publish_run('run_001', calendar=cal)\n"
    )
    proc = subprocess.run([sys.executable, "-c", crash_script, str(store.root), str(attempts_root), str(cal_pkl)], check=False)
    assert proc.returncode != 0

    crashed_rep = store.verify_store()
    assert crashed_rep["ok"] is False
    assert crashed_rep["batch_count"] == 0
    assert len(crashed_rep["uncommitted_shards"]) == 1
    assert len(crashed_rep["staging_leftovers"]) == 1

    pub = AttemptPublisher(store, attempts_root=attempts_root, write_owner="pub-s3-1")
    res_recover = pub.publish_run("run_001", calendar=cal)
    assert res_recover.cleaned_uncommitted >= 2
    assert res_recover.selected_attempts == {"cross_month_alpha": "attempt_01_worker_a"}
    assert res_recover.receipts["cross_month_alpha"].inserted == len(df_a)
    assert_publish_retry_recovery(store, expected_shards=2)

    committed = store.read_factor_values(factor_id="cross_month_alpha").sort_values(["instrument_id", "timestamp_utc"]).reset_index(drop=True)
    expected = df_a.sort_values(["instrument_id", "timestamp_utc"]).reset_index(drop=True)
    np.testing.assert_allclose(committed["factor_value"].to_numpy(), expected["factor_value"].to_numpy(), rtol=1e-7, atol=1e-9)

    res_retry = pub.publish_run("run_001", calendar=cal)
    receipt_retry = res_retry.receipts["cross_month_alpha"]
    assert res_retry.cleaned_uncommitted == 0
    assert receipt_retry.inserted == 0
    assert receipt_retry.skipped == len(df_a)
    assert receipt_retry.shards_written == ()
    assert_publish_retry_recovery(store, expected_shards=2)


# ---------------------------------------------------------------------------
# Gate 1 R1 P0-1, P0-2, P1-1 regressions
# ---------------------------------------------------------------------------
def test_publisher_bounds_loaded_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shared_calendar: SessionCalendar,
) -> None:
    """R1 P0-1: publisher keeps at most O(1) candidate DataFrame live across multi-factor commit."""
    from utils.market_factor import attempt_publisher as ap

    cal = shared_calendar
    store = MarketFactorValueStore(tmp_path, write_owner="pub")
    for seq, fid in enumerate(("a", "b", "c", "d"), 1):
        df, rec = _build_cross_month_batch(cal, factor_id=fid, batch_id=f"b{seq}")
        write_isolated_attempt(store.attempts_root, run_id="bounded", attempt_seq=seq, worker_id="w", df=df, identity_record=rec, calendar=cal)
    refs: list[weakref.ref[pd.DataFrame]] = []
    read_table, append = ap.pq.read_table, store.append_factor_values

    def track(table: pa.Table) -> pd.DataFrame:
        frame = table.to_pandas()
        refs.append(weakref.ref(frame))
        return frame

    def read(path: Any, *args: Any, **kwargs: Any) -> Any:
        table = read_table(path, *args, **kwargs)
        return SimpleNamespace(to_pandas=lambda: track(table)) if Path(path).name == "values.parquet" else table

    def publish_one(*args: Any, **kwargs: Any) -> Any:
        assert sum(ref() is not None for ref in refs) <= 2
        return append(*args, **kwargs)

    monkeypatch.setattr(ap.pq, "read_table", read)
    monkeypatch.setattr(store, "append_factor_values", publish_one)
    assert len(store.publish_isolated_attempts("bounded", calendar=cal).receipts) == 4


def test_publish_recovers_staging_before_owner_marker(tmp_path: Path, shared_calendar: SessionCalendar) -> None:
    """R1 P0-2 (S3-1/I6): hard crash right after staging mkdir before owner marker recovers cleanly on retry."""
    cal = shared_calendar
    store = MarketFactorValueStore(tmp_path, write_owner="pub")
    df, rec = _build_cross_month_batch(cal, factor_id="alpha", batch_id="b1")
    write_isolated_attempt(store.attempts_root, run_id="restart", attempt_seq=1, worker_id="w", df=df, identity_record=rec, calendar=cal)
    (store.root / ".staging-b1-00000000").mkdir(parents=True, exist_ok=True)
    result = store.publish_isolated_attempts("restart", calendar=cal)
    assert result.cleaned_uncommitted >= 1
    assert result.receipts["alpha"].inserted == len(df)
    assert_publish_retry_recovery(store, expected_shards=2)


def test_publish_skips_duplicate_keys_in_first_attempt(tmp_path: Path, shared_calendar: SessionCalendar) -> None:
    """R1 P1-1 (S3-3): duplicate-key first attempt with valid SHA is skipped in favor of healthy backup."""
    cal = shared_calendar
    store = MarketFactorValueStore(tmp_path, write_owner="pub")
    bad, rec = _build_cross_month_batch(cal, factor_id="alpha", batch_id="bad")
    good, _ = _build_cross_month_batch(cal, factor_id="alpha", batch_id="good")
    artifact = write_isolated_attempt(store.attempts_root, run_id="backup", attempt_seq=1, worker_id="w", df=bad, identity_record=rec, calendar=cal)
    table = pq.read_table(artifact.data_path)
    pq.write_table(table.take(pa.array([0, 0, *range(2, table.num_rows)])), artifact.data_path)
    manifest = json.loads(artifact.manifest_path.read_text(encoding="utf-8"))
    manifest["data_sha256"] = hashlib.sha256(artifact.data_path.read_bytes()).hexdigest()
    artifact.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    write_isolated_attempt(store.attempts_root, run_id="backup", attempt_seq=2, worker_id="w", df=good, identity_record=rec, calendar=cal)
    result = store.publish_isolated_attempts("backup", calendar=cal)
    assert result.selected_attempts == {"alpha": "attempt_02_w"}
    assert result.skipped_attempts[0]["attempt_id"] == "attempt_01_w"
    assert_publish_retry_recovery(store, expected_shards=2)


def test_rerun_recovers_pre_rename_staging(
    tmp_path: Path, shared_calendar: SessionCalendar, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R1 P0-2 / R2 (I6): interruption before staging rename leaves zero .init-staging-* after new batch_id rerun."""
    cal = shared_calendar
    store = MarketFactorValueStore(tmp_path, write_owner="pub")
    first, rec = _build_cross_month_batch(cal, factor_id="alpha", batch_id="old")
    write_isolated_attempt(store.attempts_root, run_id="run", attempt_seq=1,
                           worker_id="w", df=first, identity_record=rec, calendar=cal)

    def interrupted(src: Any, dst: Any) -> None:
        raise OSError("interrupted before staging rename")

    with monkeypatch.context() as patch:
        patch.setattr(os, "rename", interrupted)
        with pytest.raises(OSError, match="interrupted before staging rename"):
            store.publish_isolated_attempts("run", calendar=cal)
    fresh = first.assign(batch_id="new")
    write_isolated_attempt(store.attempts_root, run_id="run", attempt_seq=1,
                           worker_id="w", df=fresh, identity_record=rec, calendar=cal)
    store.publish_isolated_attempts("run", calendar=cal)
    assert not list(store.root.glob(".init-staging-*"))
    assert_publish_retry_recovery(store, expected_shards=2)


def test_hard_crash_init_staging_recovery_and_foreign_isolation(
    tmp_path: Path, shared_calendar: SessionCalendar,
) -> None:
    """R1 P0-2 (I6): hard-crash .init-staging-<owner_tag>-* is flagged by verify_store and recovered across new batch_id without touching foreign owners."""
    cal = shared_calendar
    store = MarketFactorValueStore(tmp_path / "single_owner", write_owner="pub")
    store.root.mkdir(parents=True, exist_ok=True)
    pub_tag = _owner_tag("pub")
    empty_init = store.root / f".init-staging-{pub_tag}-old-dead0001"
    empty_init.mkdir()
    partial_init = store.root / f".init-staging-{pub_tag}-old-dead0002"
    partial_init.mkdir()
    (partial_init / ".writer_meta.json").write_text('{"write_owner":', encoding="utf-8")

    pre = store.verify_store()
    assert pre["ok"] is False
    assert set(pre["staging_leftovers"]) == {empty_init.name, partial_init.name}

    fresh, rec = _build_cross_month_batch(cal, factor_id="alpha", batch_id="new")
    write_isolated_attempt(store.attempts_root, run_id="run", attempt_seq=1, worker_id="w", df=fresh, identity_record=rec, calendar=cal)
    res = store.publish_isolated_attempts("run", calendar=cal)
    assert res.cleaned_uncommitted == 2
    assert not list(store.root.glob(".init-staging-*"))
    assert_publish_retry_recovery(store, expected_shards=2)

    iso_store = MarketFactorValueStore(tmp_path / "multi_owner", write_owner="pub")
    iso_store.root.mkdir(parents=True, exist_ok=True)
    own_init = iso_store.root / f".init-staging-{pub_tag}-old-11111111"
    own_init.mkdir()
    foreign_init = iso_store.root / f".init-staging-{_owner_tag('other')}-old-22222222"
    foreign_init.mkdir()
    (foreign_init / ".writer_meta.json").write_text(json.dumps({"write_owner": "other"}), encoding="utf-8")
    assert iso_store.verify_store()["ok"] is False
    assert iso_store.recover_uncommitted(write_owner="pub") == 1
    assert not own_init.exists() and foreign_init.exists()


def test_publish_validates_only_expected_factors(tmp_path: Path, shared_calendar: SessionCalendar) -> None:
    """R2 P1-1: expected_factor_ids filters out unconfirmed attempts before calendar lookup or Parquet validation."""
    cal = shared_calendar
    store = MarketFactorValueStore(tmp_path, write_owner="pub")
    for seq, fid in enumerate(("healthy", "unconfirmed"), 1):
        df, rec = _build_cross_month_batch(cal, factor_id=fid, batch_id=f"b{seq}")
        write_isolated_attempt(store.attempts_root, run_id="run", attempt_seq=seq,
                               worker_id="w", df=df, identity_record=rec, calendar=cal)
    result = store.publish_isolated_attempts("run", expected_factor_ids=["healthy"],
                                             calendars_by_factor={"healthy": cal})
    assert set(result.receipts) == {"healthy"}
    assert set(store.read_factor_values()["factor_id"]) == {"healthy"}


# ---------------------------------------------------------------------------
# S3-2: Parallel (2w) vs Serial (1w) numerical parity (I1 / I2) + thread env
# ---------------------------------------------------------------------------
@pytest.mark.slow
def test_s3_2_parallel_vs_serial_parity_and_thread_env(
    tmp_path: Path, shared_market_db: tuple[Path, SessionCalendar, list[str], str, str],
) -> None:
    """S3-2 (I1/I2): max_workers=2 matches max_workers=1 cell-for-cell, DuckDB is RO/1-thread, worker thread env == '1'."""
    db_path, cal, stocks, start_date, end_date = shared_market_db

    with open_worker_readonly_duckdb(db_path, memory_limit_mb=256) as ro_conn:
        assert int(ro_conn.execute("SELECT current_setting('threads')").fetchone()[0]) == 1
        with pytest.raises(duckdb.InvalidInputException):
            ro_conn.execute("CREATE TABLE should_fail (x INT)")

    cache_1w, cache_2w = str(tmp_path / "cache_1w"), str(tmp_path / "cache_2w")
    specs = [("f_win2", 2, 1.0), ("f_win3", 3, -1.5)]
    tasks_1w = [
        FactorBatchTask(fid, "1d", "pool_cn", {"start_date": start_date, "end_date": end_date, "stocks": stocks, "cache_dir": cache_1w, "window": w, "scale": sc})
        for fid, w, sc in specs
    ]
    tasks_2w = [
        FactorBatchTask(fid, "1d", "pool_cn", {"start_date": start_date, "end_date": end_date, "stocks": stocks, "cache_dir": cache_2w, "window": w, "scale": sc})
        for fid, w, sc in specs
    ]
    assert len(route_factor_shards(tasks_2w, max_workers=2, batch_size=10)) == 2

    store_1w = MarketFactorValueStore(tmp_path / "store_1w", write_owner="s3-2-1w")
    store_2w = MarketFactorValueStore(tmp_path / "store_2w", write_owner="s3-2-2w")

    res_1w = run_local_mp_batch(
        tasks_1w, store=store_1w, run_id="run_1w", factor_factory=_spawn_factor_factory,
        config=LocalMpBatchConfig(max_workers=1, worker_memory_limit_mb=256, verify_causality=True),
        duckdb_path=db_path, verify_batch_fn=_preverified_batch_fn, calendar=cal,
    )
    res_2w = run_local_mp_batch(
        tasks_2w, store=store_2w, run_id="run_2w", factor_factory=_spawn_factor_factory,
        config=LocalMpBatchConfig(max_workers=2, worker_memory_limit_mb=256, verify_causality=True),
        duckdb_path=db_path, verify_batch_fn=_preverified_batch_fn, calendar=cal,
    )

    assert res_1w.ok and res_2w.ok
    assert store_1w.verify_store()["ok"] is True
    assert store_2w.verify_store()["ok"] is True
    assert len(res_2w.worker_reports) == 2
    for rep in res_2w.worker_reports:
        assert rep.worker_pid != os.getpid()
        for var in REQUIRED_THREAD_ENV_VARS:
            assert rep.worker_env[var] == "1"

    df_1w = store_1w.read_factor_values().sort_values(["factor_id", "instrument_id", "timestamp_utc"]).reset_index(drop=True)
    df_2w = store_2w.read_factor_values().sort_values(["factor_id", "instrument_id", "timestamp_utc"]).reset_index(drop=True)
    assert len(df_1w) == len(df_2w) > 0
    assert df_1w[["factor_id", "instrument_id", "session_id", "timestamp_utc"]].equals(
        df_2w[["factor_id", "instrument_id", "session_id", "timestamp_utc"]]
    )
    v1, v2 = df_1w["factor_value"].to_numpy(), df_2w["factor_value"].to_numpy()
    assert np.array_equal(np.isnan(v1), np.isnan(v2))
    finite = ~np.isnan(v1)
    np.testing.assert_allclose(v2[finite], v1[finite], rtol=1e-7, atol=1e-9)


@pytest.mark.slow
def test_parallel_prefix_matches_physical_cutoff(tmp_path: Path, shared_calendar: SessionCalendar) -> None:
    """S3-2 / R1 P1-4 (I1): 2w parallel run on future-perturbed DB matches 1w run on physically truncated DB key-for-key."""
    cutoff = "2024-02-02"
    short_db, long_db = tmp_path / "short.duckdb", tmp_path / "long.duckdb"
    _make_synthetic_market_db(short_db, cal=shared_calendar)
    _, stocks, start, end = _make_synthetic_market_db(long_db, perturb_future=True, cal=shared_calendar)
    with duckdb.connect(str(short_db)) as conn, import_transaction(conn):
        conn.execute("DELETE FROM price_data_daily WHERE date > CAST(? AS DATE)", [cutoff])
    panels = []
    keys = ["factor_id", "instrument_id", "session_id", "timestamp_utc"]
    short_cal = SessionCalendar("XSHG", start, cutoff, rth_reference_calendar="XSHG")
    for workers, db, stop, cal in ((1, short_db, cutoff, short_cal), (2, long_db, end, shared_calendar)):
        payload = dict(start_date=start, end_date=stop, stocks=stocks, cache_dir=str(tmp_path / f"c{workers}"),
                       window=2, scale=1.0, preverified=True)
        tasks = [FactorBatchTask(fid, "1d", "pool", payload) for fid in ("a", "b")]
        store = MarketFactorValueStore(tmp_path / f"s{workers}", write_owner="pub")
        cfg = LocalMpBatchConfig(max_workers=workers, worker_memory_limit_mb=256, verify_causality=False)
        assert run_local_mp_batch(tasks, store=store, run_id="prefix", factor_factory=_spawn_factor_factory,
                                  config=cfg, duckdb_path=db, calendar=cal).ok
        frame = store.read_factor_values()
        panels.append(frame.loc[frame["session_id"] <= cutoff, keys + ["factor_value"]].sort_values(keys).reset_index(drop=True))
    assert panels[0]["factor_value"].notna().any()
    pd.testing.assert_frame_equal(*panels, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("direct,nested,expected", [
    (None, None, None), (3, None, 3.0), (None, "full", "full"), (3, 3.0, 3.0),
])
def test_batch_gate_window_merge(direct, nested, expected):
    kwargs = {"seed": 7}
    if nested is not None:
        kwargs["causal_gate_window_years"] = nested
    original = kwargs.copy()
    cfg = LocalMpBatchConfig(causal_gate_window_years=direct, causal_gate_kwargs=kwargs)
    assert kwargs == original
    assert cfg.causal_gate_window_years == expected
    assert cfg.causal_gate_kwargs == ({"seed": 7} if expected is None else
                                      {"seed": 7, "causal_gate_window_years": expected})


@pytest.mark.parametrize("direct,nested", [
    (3, "full"), ("full", 2), (True, 1), (1, True), (0, None), (None, -2),
    (float("nan"), None), (None, float("inf")), ("3y", None), (None, ""),
])
def test_batch_gate_window_rejects_conflicts_and_invalid_inputs(direct, nested):
    with pytest.raises(ValueError, match="causal_gate_window_years"):
        LocalMpBatchConfig(causal_gate_window_years=direct, causal_gate_kwargs={"causal_gate_window_years": nested})


def test_batch_runs_default_causal_gate(
    tmp_path: Path, shared_market_db: tuple[Path, SessionCalendar, list[str], str, str],
) -> None:
    """R2 P1-2: default verify_batch_fn=None path executes real verify_factor_causality end-to-end."""
    db, cal, stocks, start, end = shared_market_db
    payload = dict(start_date=start, end_date=end, stocks=stocks,
                   cache_dir=str(tmp_path / "cache"), window=2, scale=1.0)
    task = FactorBatchTask("alpha", "1d", "pool", payload)
    store = MarketFactorValueStore(tmp_path / "store", write_owner="pub")
    cfg = LocalMpBatchConfig(max_workers=1, worker_memory_limit_mb=256,
                             causal_gate_kwargs={"n_truncations": 1, "n_pit_samples": 1, "seed": 42})
    result = run_local_mp_batch([task], store=store, run_id="default_gate",
                                factor_factory=_spawn_factor_factory, config=cfg, duckdb_path=db, calendar=cal)
    assert result.ok
    assert result.publish_result is not None and result.publish_result.receipts["alpha"].inserted > 0


def test_fast_serial_vs_pool_parity_i1_cutoff_and_worker_env(
    tmp_path: Path, shared_calendar: SessionCalendar, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fast default contract (S3-2 / I1 / I2): serial vs 2-shard pool parity, physical cutoff I1, RO DuckDB, and thread env."""
    cutoff = "2024-02-02"
    short_db, long_db = tmp_path / "short.duckdb", tmp_path / "long.duckdb"
    _make_synthetic_market_db(short_db, cal=shared_calendar)
    _, stocks, start, end = _make_synthetic_market_db(long_db, perturb_future=True, cal=shared_calendar)
    with duckdb.connect(str(short_db)) as conn, import_transaction(conn):
        conn.execute("DELETE FROM price_data_daily WHERE date > CAST(? AS DATE)", [cutoff])

    with open_worker_readonly_duckdb(long_db, memory_limit_mb=256) as ro_conn:
        assert int(ro_conn.execute("SELECT current_setting('threads')").fetchone()[0]) == 1
        with pytest.raises(duckdb.InvalidInputException):
            ro_conn.execute("CREATE TABLE should_fail (x INT)")

    class _InlinePool:
        def __init__(self, *, max_workers: int, mp_context: Any, initializer: Any, initargs: tuple[Any, ...]) -> None:
            self.max_workers = max_workers
            initializer(*initargs)

        def __enter__(self) -> _InlinePool:
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def submit(self, fn: Any, *args: Any, **kwargs: Any) -> concurrent.futures.Future[Any]:
            fut: concurrent.futures.Future[Any] = concurrent.futures.Future()
            try:
                fut.set_result(fn(*args, **kwargs))
            except BaseException as exc:
                fut.set_exception(exc)
            return fut

    monkeypatch.setattr(local_mp_batch_mod.concurrent.futures, "ProcessPoolExecutor", _InlinePool)
    short_cal = SessionCalendar("XSHG", start, cutoff, rth_reference_calendar="XSHG")
    keys = ["factor_id", "instrument_id", "session_id", "timestamp_utc"]

    def _run(workers: int, db: Path, stop: str, cal: SessionCalendar, tag: str) -> tuple[Any, pd.DataFrame]:
        payload = dict(start_date=start, end_date=stop, stocks=stocks, cache_dir=str(tmp_path / f"c_{tag}"),
                       window=2, scale=1.0, preverified=True)
        tasks = [FactorBatchTask(fid, "1d", "pool", payload) for fid in ("f_a", "f_b")]
        store = MarketFactorValueStore(tmp_path / f"s_{tag}", write_owner=f"fast-{tag}")
        cfg = LocalMpBatchConfig(max_workers=workers, worker_memory_limit_mb=256, verify_causality=False)
        res = run_local_mp_batch(tasks, store=store, run_id=f"run_{tag}", factor_factory=_spawn_factor_factory,
                                 config=cfg, duckdb_path=db, calendar=cal)
        assert res.ok and store.verify_store()["ok"] is True
        return res, store.read_factor_values().sort_values(keys).reset_index(drop=True)

    res_1w, df_1w = _run(1, long_db, end, shared_calendar, "1w")
    res_2w, df_2w = _run(2, long_db, end, shared_calendar, "2w")
    _, df_short = _run(1, short_db, cutoff, short_cal, "short")

    assert len(res_2w.worker_reports) == 2
    for rep in res_2w.worker_reports:
        for var in REQUIRED_THREAD_ENV_VARS:
            assert rep.worker_env[var] == "1"
    pd.testing.assert_frame_equal(df_1w[keys + ["factor_value"]], df_2w[keys + ["factor_value"]], rtol=1e-7, atol=1e-9)
    prefix_2w = df_2w.loc[df_2w["session_id"] <= cutoff, keys + ["factor_value"]].reset_index(drop=True)
    assert df_short["factor_value"].notna().any()
    pd.testing.assert_frame_equal(df_short[keys + ["factor_value"]], prefix_2w, rtol=1e-7, atol=1e-9)


def test_batch_partial_calendar_map_uses_worker_calendar(
    tmp_path: Path, shared_market_db: tuple[Path, SessionCalendar, list[str], str, str],
) -> None:
    """R1 P1-2 (I2): partial calendars_by_factor still captures worker calendar for uncovered factors and runs real gate."""
    db, cal, stocks, start, end = shared_market_db
    payload = dict(start_date=start, end_date=end, stocks=stocks, cache_dir=str(tmp_path / "cache"), window=2, scale=1.0)
    tasks = [FactorBatchTask(fid, "1d", "pool", payload) for fid in ("a", "b")]
    store = MarketFactorValueStore(tmp_path / "store", write_owner="pub")
    cfg = LocalMpBatchConfig(max_workers=1, worker_memory_limit_mb=256,
                             causal_gate_kwargs={"n_truncations": 1, "n_pit_samples": 1, "seed": 42})
    result = run_local_mp_batch(tasks, store=store, run_id="calendars", factor_factory=_spawn_factor_factory,
                                config=cfg, duckdb_path=db, verify_batch_fn=_injected_verify_batch,
                                calendars_by_factor={"a": cal})
    assert result.ok
    assert set(store.read_factor_values()["factor_id"]) == {"a", "b"}


# ---------------------------------------------------------------------------
# S3-3: Incomplete / corrupt attempt rejection (skip bad or fail-closed)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("corruption", ["missing_manifest", "truncated_parquet", "corrupt_manifest_json", "bad_status"])
@pytest.mark.parametrize("has_backup", [True, False])
def test_s3_3_incomplete_and_corrupt_attempt_rejection(
    tmp_path: Path, shared_calendar: SessionCalendar, corruption: str, has_backup: bool,
) -> None:
    """S3-3: publisher skips corrupt attempts when a complete sibling exists; fails closed without touching live_store otherwise."""
    cal = shared_calendar
    store = MarketFactorValueStore(tmp_path / "live_store", write_owner="pub-s3-3")
    attempts_root = tmp_path / "attempts"
    df_a, rec = _build_cross_month_batch(cal, factor_id="alpha_s3", batch_id="b-a", value_offset=0.0)
    df_b, _ = _build_cross_month_batch(cal, factor_id="alpha_s3", batch_id="b-b", value_offset=5.0)

    art_a = write_isolated_attempt(attempts_root, run_id="run_s3", attempt_seq=1, worker_id="worker_a", df=df_a, identity_record=rec, calendar=cal)
    if corruption == "missing_manifest":
        art_a.manifest_path.unlink()
    elif corruption == "truncated_parquet":
        art_a.data_path.write_bytes(art_a.data_path.read_bytes()[:16])
    elif corruption == "corrupt_manifest_json":
        art_a.manifest_path.write_text("{truncated", encoding="utf-8")
    elif corruption == "bad_status":
        m = json.loads(art_a.manifest_path.read_text(encoding="utf-8"))
        m["status"] = "in_progress"
        art_a.manifest_path.write_text(json.dumps(m), encoding="utf-8")

    if has_backup:
        write_isolated_attempt(attempts_root, run_id="run_s3", attempt_seq=2, worker_id="worker_b", df=df_b, identity_record=rec, calendar=cal)
        res = store.publish_isolated_attempts("run_s3", attempts_root=attempts_root, calendar=cal)
        assert res.selected_attempts == {"alpha_s3": "attempt_02_worker_b"}
        assert len(res.skipped_attempts) == 1 and res.skipped_attempts[0]["attempt_id"] == "attempt_01_worker_a"
        assert store.verify_store()["ok"] is True
        vals = store.read_factor_values(factor_id="alpha_s3").sort_values(["instrument_id", "timestamp_utc"])
        np.testing.assert_allclose(vals["factor_value"].to_numpy(), df_b.sort_values(["instrument_id", "timestamp_utc"])["factor_value"].to_numpy())
    else:
        store.root.mkdir(parents=True, exist_ok=True)
        with pytest.raises(AttemptPublishError):
            store.publish_isolated_attempts("run_s3", attempts_root=attempts_root, calendar=cal)
        rep = store.verify_store()
        assert rep["ok"] is True and rep["batch_count"] == 0 and rep["committed_shard_count"] == 0


# ---------------------------------------------------------------------------
# S3-4: causal_gate_cache determinism + fsync atomic writes (fast + slow MP)
# ---------------------------------------------------------------------------
def _cache_window_evidence(start_date: str, end_date: str) -> dict[str, Any]:
    return dict(gate_window_years=2.0, effective_gate_window_years=2.0,
                effective_gate_start_date=start_date, effective_gate_end_date=end_date,
                gate_window_expanded=False, gate_window_expansion_reason=None)


def test_fast_causal_gate_cache_determinism_and_atomic_fsync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shared_market_db: tuple[Path, SessionCalendar, list[str], str, str],
) -> None:
    """Fast default contract (S3-4): deterministic cache key, fsync atomic write, and zero .tmp on os.replace failure."""
    db_path, _, stocks, start_date, end_date = shared_market_db
    cache_dir = tmp_path / "local_gate_cache"
    factor_file = tmp_path / "fast_clean_cache_factor.py"
    factor_file.write_text(
        "from utils.factor_base import FactorBase\n"
        "class FastCleanCacheFactor(FactorBase):\n"
        "    CAUSAL_VECTORIZED = True\n"
        "    def _get_raw_data_for_factor(self):\n"
        "        return self._fetch_raw_data(['close', 'factor'], table_name='price_data_daily')\n"
        "    def calculate_factor(self, data):\n"
        "        piv = data.pivot(index='date', columns='code', values='close').sort_index()\n"
        "        return piv / piv.rolling(2, min_periods=1).mean() - 1.0\n",
        encoding="utf-8",
    )
    sample_res = CausalGateResult(
        **_cache_window_evidence(start_date, end_date),
        schema_version="causal_fast_path_gate.v2", ok=True, causal_passed=True, status="verified_fast_path",
        factor_name="s3_4_fast", factor_class="FastCleanCacheFactor", fast_path_requested=True, fast_path_allowed=True,
        requested_mode="auto", candidate_mode="slot_fast", resolved_mode="slot_fast",
        resolved_reason="verified", historical_revision=False, historical_revision_reason="none",
        checks_performed=("truncation",), seed=42, truncation_cutoffs=("2024-02-01",), pit_sample_cutoffs=(),
        max_abs_diff=0.0, nan_mismatch_count=0, failure_reason=None, mismatched_samples=(), elapsed_sec=0.01,
        price_scale_invariant=True,
        effective_truncation_comparisons=({"cutoff": "2024-02-01", "completed": True, "valid_finite_count": 5, "skipped_reason": None},),
        effective_pit_comparisons=(),
    )
    sys.path.insert(0, str(factor_file.parent))
    fac = None
    try:
        import fast_clean_cache_factor as _fccf
        fac = _fccf.FastCleanCacheFactor(None, "s3_4_fast", start_date, end_date, stock_pool=stocks, duckdb_path=str(db_path), cache_dir=str(cache_dir), pit_enabled=True)
        k1 = build_causal_gate_cache_key(
            fac, schema_version="causal_fast_path_gate.v2", requested_mode="auto", candidate_mode="slot_fast",
            n_truncations=1, n_pit_samples=1, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
            chunk_size=None, has_pit_fallback=True, has_rev=False, rev_reason="none",
        )
        k2 = build_causal_gate_cache_key(
            fac, schema_version="causal_fast_path_gate.v2", requested_mode="auto", candidate_mode="slot_fast",
            n_truncations=1, n_pit_samples=1, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
            chunk_size=None, has_pit_fallback=True, has_rev=False, rev_reason="none",
        )
        assert k1 is not None and k1 == k2
        fsync_calls: list[int] = []
        real_fsync = os.fsync
        monkeypatch.setattr(os, "fsync", lambda fd: (fsync_calls.append(fd), real_fsync(fd))[1])
        save_causal_gate_cache(cache_dir, k1, sample_res)
        loaded = load_causal_gate_cache(cache_dir, k1, validate_evidence_fn=validate_causal_gate_evidence, result_cls=CausalGateResult, started=0.0)
        assert loaded is not None and loaded[0].ok is True and len(fsync_calls) >= 1
        monkeypatch.setattr(os, "replace", lambda s, d: (_ for _ in ()).throw(OSError("simulated replace failure")))
        save_causal_gate_cache(cache_dir, k1, sample_res)
        assert list((cache_dir / "causal_gate_v2").glob("*.tmp")) == []
    finally:
        if fac is not None:
            fac.close()
        sys.path.remove(str(factor_file.parent))
        sys.modules.pop("fast_clean_cache_factor", None)


@pytest.mark.slow
def test_s3_4_causal_gate_cache_cross_process_determinism_and_atomic_fsync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shared_market_db: tuple[Path, SessionCalendar, list[str], str, str],
) -> None:
    """S3-4: concurrent multiprocess save/load yields identical keys, zero corrupt JSON, zero .tmp leftovers, and fsyncs."""
    db_path, _, stocks, start_date, end_date = shared_market_db
    cache_dir = tmp_path / "gate_cache"
    factor_file = tmp_path / "clean_cache_factor.py"
    factor_file.write_text(
        "import pandas as pd\n"
        "from utils.factor_base import FactorBase\n"
        "class CleanCacheFactor(FactorBase):\n"
        "    CAUSAL_VECTORIZED = True\n"
        "    def _get_raw_data_for_factor(self):\n"
        "        return self._fetch_raw_data(['close', 'factor'], table_name='price_data_daily')\n"
        "    def calculate_factor(self, data):\n"
        "        piv = data.pivot(index='date', columns='code', values='close').sort_index()\n"
        "        return piv / piv.rolling(2, min_periods=1).mean() - 1.0\n",
        encoding="utf-8",
    )

    sample_dict: dict[str, Any] = {
        **_cache_window_evidence(start_date, end_date),
        "schema_version": "causal_fast_path_gate.v2", "ok": True, "causal_passed": True, "status": "verified_fast_path",
        "factor_name": "s3_4_fac", "factor_class": "CleanCacheFactor", "fast_path_requested": True, "fast_path_allowed": True,
        "requested_mode": "auto", "candidate_mode": "slot_fast", "resolved_mode": "slot_fast",
        "resolved_reason": "verified", "historical_revision": False, "historical_revision_reason": "none",
        "checks_performed": ["truncation"], "seed": 42, "truncation_cutoffs": ["2024-02-01"], "pit_sample_cutoffs": [],
        "max_abs_diff": 0.0, "nan_mismatch_count": 0, "failure_reason": None, "mismatched_samples": [], "elapsed_sec": 0.01,
        "price_scale_invariant": True, "use_cache": True, "cache_hit": False, "resolved_cache_dir": None,
        "effective_cache_paths": [], "adjustment_policy": None,
        "effective_truncation_comparisons": [{"cutoff": "2024-02-01", "completed": True, "valid_finite_count": 5, "skipped_reason": None}],
        "effective_pit_comparisons": [],
    }
    sample_json = json.dumps(sample_dict)

    # Launch concurrent PYTHONHASHSEED children BEFORE parent imports causal_gate so startup overlaps.
    repo_root = Path(__file__).resolve().parents[1]
    worker_cmd = (
        "import dataclasses, json, sys, types\n"
        "from pathlib import Path\n"
        "root = Path(sys.argv[8])\n"
        "sys.path.insert(0, str(root))\n"
        "for _n in ('backtest_and_analysis', 'backtest_and_analysis.evaluation'):\n"
        "    _m = types.ModuleType(_n)\n"
        "    _m.__path__ = [str(root / _n.replace('.', '/'))]\n"
        "    sys.modules[_n] = _m\n"
        "sys.path.insert(0, str(Path(sys.argv[1]).parent))\n"
        "from clean_cache_factor import CleanCacheFactor\n"
        "from backtest_and_analysis.evaluation.causal_gate_cache import build_causal_gate_cache_key, load_causal_gate_cache, save_causal_gate_cache\n"
        "d = json.loads(sys.argv[7])\n"
        "R = dataclasses.make_dataclass('R', [(k, object, None) for k in d], namespace={'to_dict': lambda self: dict(d)})\n"
        "fac = CleanCacheFactor(None, 's3_4_fac', sys.argv[4], sys.argv[5], stock_pool=json.loads(sys.argv[6]), duckdb_path=sys.argv[2], cache_dir=sys.argv[3], pit_enabled=True)\n"
        "try:\n"
        "    key = build_causal_gate_cache_key(fac, schema_version='causal_fast_path_gate.v2', requested_mode='auto', candidate_mode='slot_fast', n_truncations=1, n_pit_samples=1, seed=42, rtol=1e-10, atol=1e-12, on_failure='reject', chunk_size=None, has_pit_fallback=True, has_rev=False, rev_reason='none')\n"
        "    res = R(**d)\n"
        "    ok = 0\n"
        "    for _ in range(2):\n"
        "        save_causal_gate_cache(sys.argv[3], key, res)\n"
        "        loaded = load_causal_gate_cache(sys.argv[3], key, validate_evidence_fn=lambda g: None, result_cls=R, started=0.0)\n"
        "        ok += int(loaded is not None and loaded[0].ok is True)\n"
        "    print(json.dumps({'key': key, 'ok': ok}))\n"
        "finally:\n"
        "    fac.close()\n"
    )
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", worker_cmd, str(factor_file), str(db_path), str(cache_dir), start_date, end_date, json.dumps(stocks), sample_json, str(repo_root)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env={**os.environ, "PYTHONHASHSEED": seed},
        )
        for seed in ("1", "9999")
    ]

    sample_res = CausalGateResult(
        **_cache_window_evidence(start_date, end_date),
        schema_version="causal_fast_path_gate.v2", ok=True, causal_passed=True, status="verified_fast_path",
        factor_name="s3_4_fac", factor_class="CleanCacheFactor", fast_path_requested=True, fast_path_allowed=True,
        requested_mode="auto", candidate_mode="slot_fast", resolved_mode="slot_fast",
        resolved_reason="verified", historical_revision=False, historical_revision_reason="none",
        checks_performed=("truncation",), seed=42, truncation_cutoffs=("2024-02-01",), pit_sample_cutoffs=(),
        max_abs_diff=0.0, nan_mismatch_count=0, failure_reason=None, mismatched_samples=(), elapsed_sec=0.01,
        price_scale_invariant=True,
        effective_truncation_comparisons=({"cutoff": "2024-02-01", "completed": True, "valid_finite_count": 5, "skipped_reason": None},),
        effective_pit_comparisons=(),
    )

    sys.path.insert(0, str(factor_file.parent))
    fac = None
    try:
        import clean_cache_factor as _ccf
        fac = _ccf.CleanCacheFactor(None, "s3_4_fac", start_date, end_date, stock_pool=stocks, duckdb_path=str(db_path), cache_dir=str(cache_dir), pit_enabled=True)
        key_single = build_causal_gate_cache_key(
            fac, schema_version="causal_fast_path_gate.v2", requested_mode="auto", candidate_mode="slot_fast",
            n_truncations=1, n_pit_samples=1, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
            chunk_size=None, has_pit_fallback=True, has_rev=False, rev_reason="none",
        )
        assert key_single is not None
        local_cache = tmp_path / "local_gate_cache"
        fsync_calls: list[int] = []
        real_fsync = os.fsync
        monkeypatch.setattr(os, "fsync", lambda fd: (fsync_calls.append(fd), real_fsync(fd))[1])
        save_causal_gate_cache(local_cache, key_single, sample_res)
        loaded = load_causal_gate_cache(local_cache, key_single, validate_evidence_fn=validate_causal_gate_evidence, result_cls=CausalGateResult, started=0.0)
        assert loaded is not None and loaded[0].ok is True and len(fsync_calls) >= 1
        monkeypatch.setattr(os, "replace", lambda s, d: (_ for _ in ()).throw(OSError("simulated replace failure")))
        save_causal_gate_cache(local_cache, key_single, sample_res)
        assert list((local_cache / "causal_gate_v2").glob("*.tmp")) == []
        monkeypatch.undo()
    finally:
        if fac is not None:
            fac.close()
        sys.path.remove(str(factor_file.parent))
        sys.modules.pop("clean_cache_factor", None)

    outputs = []
    for p in procs:
        out, err = p.communicate(timeout=30)
        assert p.returncode == 0, err
        outputs.append(json.loads(out.strip()))
    assert {o["key"] for o in outputs} == {key_single}
    assert all(o["ok"] == 2 for o in outputs)
    final_loaded = load_causal_gate_cache(cache_dir, key_single, validate_evidence_fn=validate_causal_gate_evidence, result_cls=CausalGateResult, started=0.0)
    assert final_loaded is not None and final_loaded[0].ok is True
    assert list((cache_dir / "causal_gate_v2").glob("*.tmp")) == []


# ---------------------------------------------------------------------------
# S3-5: Invalid concurrency / memory limit fail-closed before spawning
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("bad_kwargs", "match"),
    [
        ({"max_workers": 0}, "max_workers"),
        ({"max_workers": -1}, "max_workers"),
        ({"max_workers": True}, "max_workers"),
        ({"max_workers": False}, "max_workers"),
        ({"max_workers": 1.5}, "max_workers"),
        ({"worker_memory_limit_mb": 0}, "worker_memory_limit_mb"),
        ({"worker_memory_limit_mb": -128}, "worker_memory_limit_mb"),
        ({"worker_memory_limit_mb": 32}, "worker_memory_limit_mb"),
        ({"worker_memory_limit_mb": True}, "worker_memory_limit_mb"),
        ({"batch_size": 0}, "batch_size"),
        ({"batch_size": True}, "batch_size"),
    ],
)
def test_s3_5_invalid_concurrency_config_fail_closed_no_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_kwargs: dict[str, Any], match: str,
) -> None:
    """S3-5: invalid max_workers / memory_limit / batch_size raises ValueError without spawning any worker."""
    spawned = False

    def _forbid_pool(*args: Any, **kwargs: Any) -> Any:
        nonlocal spawned
        spawned = True
        raise AssertionError("ProcessPoolExecutor must not be constructed on invalid config")

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", _forbid_pool)
    with pytest.raises(ValueError, match=match):
        LocalMpBatchConfig(**bad_kwargs)
    assert spawned is False


# ---------------------------------------------------------------------------
# Worker crash recovery via isolated retry, temp cleanup (P1-3) & error reporting
# ---------------------------------------------------------------------------
def test_fast_broken_pool_isolated_retry_and_temp_cleanup(
    tmp_path: Path, shared_market_db: tuple[Path, SessionCalendar, list[str], str, str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fast default contract (P1-3 / crash retry): BrokenProcessPool triggers temp cleanup, isolated retry, and fail-closed unrecoverable error."""
    db_path, cal, stocks, start_date, end_date = shared_market_db
    payload = dict(start_date=start_date, end_date=end_date, stocks=stocks, cache_dir=str(tmp_path / "c"),
                   window=2, scale=1.0, preverified=True)

    def _make_pool_cls(*, fail_retry: bool) -> type:
        calls = {"n": 0}

        class _CrashingPool:
            def __init__(self, *, max_workers: int, mp_context: Any, initializer: Any, initargs: tuple[Any, ...]) -> None:
                calls["n"] += 1
                self._attempt = calls["n"]
                initializer(*initargs)

            def __enter__(self) -> _CrashingPool:
                return self

            def __exit__(self, *args: Any) -> bool:
                return False

            def submit(self, fn: Any, job: dict[str, Any]) -> concurrent.futures.Future[Any]:
                fut: concurrent.futures.Future[Any] = concurrent.futures.Future()
                if job["run_id"] == "fast_rec":
                    assert job["causal_gate_kwargs"]["causal_gate_window_years"] == "full"
                if self._attempt == 1 or fail_retry:
                    orphan_dir = Path(job["attempts_root"]) / job["run_id"] / f"attempt_01_{job['worker_id']}"
                    orphan_dir.mkdir(parents=True, exist_ok=True)
                    (orphan_dir / ".values.parquet.partial.tmp").write_bytes(b"half")
                    fut.set_exception(concurrent.futures.process.BrokenProcessPool("simulated pool crash"))
                else:
                    fut.set_result(fn(job))
                return fut

        return _CrashingPool

    store_rec = MarketFactorValueStore(tmp_path / "store_rec", write_owner="fast-rec")
    monkeypatch.setattr(local_mp_batch_mod.concurrent.futures, "ProcessPoolExecutor", _make_pool_cls(fail_retry=False))
    res_rec = run_local_mp_batch(
        [FactorBatchTask("flaky_fast", "1d", "pool_cn", payload)], store=store_rec, run_id="fast_rec",
        factor_factory=_spawn_factor_factory,
        config=LocalMpBatchConfig(max_workers=2, worker_memory_limit_mb=256, causal_gate_window_years="full"),
        duckdb_path=db_path, calendar=cal,
    )
    assert res_rec.ok is True and res_rec.retried_shards == (0,)
    assert not list(store_rec.attempts_root.rglob("*.tmp"))
    assert store_rec.verify_store()["ok"] is True

    store_perm = MarketFactorValueStore(tmp_path / "store_perm", write_owner="fast-perm")
    store_perm.root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(local_mp_batch_mod.concurrent.futures, "ProcessPoolExecutor", _make_pool_cls(fail_retry=True))
    res_perm = run_local_mp_batch(
        [FactorBatchTask("dead_fast", "1d", "pool_cn", payload)], store=store_perm, run_id="fast_perm",
        factor_factory=_spawn_factor_factory,
        config=LocalMpBatchConfig(max_workers=2, worker_memory_limit_mb=256, verify_causality=False, retry_on_crash=True),
        duckdb_path=db_path, calendar=cal,
    )
    assert res_perm.ok is False
    assert any(e["factor_id"] == "dead_fast" and e["stage"] == "isolated_retry" for e in res_perm.errors)
    assert not list(store_perm.attempts_root.rglob("*.tmp"))
    assert store_perm.verify_store()["ok"] is True and store_perm.verify_store()["batch_count"] == 0


@pytest.mark.slow
def test_worker_crash_isolated_retry_recovers_cleanly(
    tmp_path: Path, shared_market_db: tuple[Path, SessionCalendar, list[str], str, str],
) -> None:
    """BrokenProcessPool triggers owned recovery + isolated retry and commits all factors cleanly."""
    db_path, cal, stocks, start_date, end_date = shared_market_db
    marker = tmp_path / "crash_once.flag"
    base_payload = {
        "start_date": start_date, "end_date": end_date, "stocks": stocks, "cache_dir": str(tmp_path / "c"),
        "window": 2, "scale": 1.0, "crash_marker": str(marker), "preverified": True,
    }
    store_rec = MarketFactorValueStore(tmp_path / "store_rec", write_owner="crash-rec")
    tasks_rec = [FactorBatchTask("flaky_f", "1d", "pool_cn", {**base_payload, "crash_first": True})]
    res_rec = run_local_mp_batch(
        tasks_rec, store=store_rec, run_id="run_rec", factor_factory=_crash_once_factor_factory,
        # Cold Linux retries can reserve over 256 MiB of additional address space during verification.
        config=LocalMpBatchConfig(max_workers=2, worker_memory_limit_mb=320, causal_gate_window_years="full"),
        duckdb_path=db_path, calendar=cal,
    )
    assert res_rec.ok is True
    assert res_rec.retried_shards == (0,)
    assert store_rec.verify_store()["ok"] is True
    assert set(store_rec.read_factor_values()["factor_id"].unique()) == {"flaky_f"}


@pytest.mark.slow
def test_worker_crash_unrecoverable_reports_structured_error(
    tmp_path: Path, shared_market_db: tuple[Path, SessionCalendar, list[str], str, str],
) -> None:
    """Permanent worker crash reports structured error without polluting live_store."""
    db_path, cal, stocks, start_date, end_date = shared_market_db
    base_payload = {
        "start_date": start_date, "end_date": end_date, "stocks": stocks, "cache_dir": str(tmp_path / "c"),
        "window": 2, "scale": 1.0, "crash_marker": str(tmp_path / "unused.flag"), "preverified": True,
    }
    store_perm = MarketFactorValueStore(tmp_path / "store_perm", write_owner="crash-perm")
    store_perm.root.mkdir(parents=True, exist_ok=True)
    tasks_perm = [FactorBatchTask("dead_f", "1d", "pool_cn", {**base_payload, "crash_always": True})]
    res_perm = run_local_mp_batch(
        tasks_perm, store=store_perm, run_id="run_perm", factor_factory=_crash_once_factor_factory,
        config=LocalMpBatchConfig(max_workers=2, worker_memory_limit_mb=256, verify_causality=False, retry_on_crash=True),
        duckdb_path=db_path, calendar=cal,
    )
    assert res_perm.ok is False
    assert any(e["factor_id"] == "dead_f" and e["stage"] == "isolated_retry" for e in res_perm.errors)
    assert store_perm.verify_store()["ok"] is True
    assert store_perm.verify_store()["batch_count"] == 0


@pytest.mark.slow
def test_retry_removes_worker_partial_temp(
    tmp_path: Path, shared_market_db: tuple[Path, SessionCalendar, list[str], str, str],
) -> None:
    """R1 P1-3: worker hard-exit mid-parquet write leaves zero *.tmp files after isolated retry recovery."""
    db, cal, stocks, start, end = shared_market_db
    payload = dict(start_date=start, end_date=end, stocks=stocks, cache_dir=str(tmp_path / "c"),
                   window=2, scale=1.0, marker=str(tmp_path / "crashed"), preverified=True)
    store = MarketFactorValueStore(tmp_path / "store", write_owner="pub")
    cfg = LocalMpBatchConfig(worker_memory_limit_mb=256, verify_causality=False)
    result = run_local_mp_batch(
        [FactorBatchTask("a", "1d", "pool", payload)], store=store, run_id="retry",
        factor_factory=_abort_during_attempt_write, config=cfg, duckdb_path=db, calendar=cal,
    )
    assert result.ok and result.retried_shards == (0,)
    assert not list(store.attempts_root.rglob("*.tmp"))


# ---------------------------------------------------------------------------
# NERE-3727 (P0-1): F1-1..F1-3 zero-reread 1d staging, two-stage sharing, isolation
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def _native_cn_equity_bar_db(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str]]:
    from fixtures.native_cn_equity_mini import OPEN_DAYS, build_native_cn_equity_mini_db
    from utils.data_revision import advance_revision

    db_path = build_native_cn_equity_mini_db(
        tmp_path_factory.mktemp("f1_cn_eq") / "mini.duckdb", include_5m=True,
    )
    with duckdb.connect(str(db_path)) as conn:
        advance_revision(conn)
    return db_path, [d.isoformat() for d in OPEN_DAYS]


def _assert_bitwise_fp64_parity(got_df: pd.DataFrame, ref_df: pd.DataFrame, keys: list[str]) -> None:
    """Verify exact key order, NaN mask, and FP64 bit-pattern equality (rejects 1-ULP drift)."""
    assert got_df[keys].equals(ref_df[keys])
    v_got = np.ascontiguousarray(got_df["factor_value"].to_numpy(), dtype=np.float64)
    v_ref = np.ascontiguousarray(ref_df["factor_value"].to_numpy(), dtype=np.float64)
    assert np.array_equal(np.isnan(v_got), np.isnan(v_ref))
    finite = ~np.isnan(v_ref)
    assert finite.any()
    np.testing.assert_array_equal(v_got[finite].view(np.uint64), v_ref[finite].view(np.uint64))


@pytest.fixture(scope="module")
def _f1_1_reference_values(
    tmp_path_factory: pytest.TempPathFactory,
    _native_cn_equity_bar_db: tuple[Path, list[str]],
) -> tuple[list[str], list[str], dict[str, list[str]], list[tuple[str, int, float]], pd.DataFrame]:
    """Module-scoped reference save_factor_values output for fast & slow F1-1 parity."""
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.factor_core.slot_execution_mode import build_causal_gate_scope
    from utils.market_factor.bridge import save_factor_values

    db_path, all_days = _native_cn_equity_bar_db
    days = all_days[:5]  # 5 sessions spanning holiday, weekend, split date, and pool exit/re-entry
    insts = ["000001.XSHE", "000002.XSHE", "600000.XSHG"]
    pools = {
        days[0]: ["000001.XSHE", "000002.XSHE"],
        days[2]: ["000001.XSHE", "600000.XSHG"],
        days[4]: ["000001.XSHE", "000002.XSHE", "600000.XSHG"],
    }
    specs = [("bar1d_w2", 2, 1.0), ("bar1d_w3", 3, -0.5)]
    ref_root = tmp_path_factory.mktemp("f1_1_ref")
    ref_store = MarketFactorValueStore(ref_root / "store", write_owner="f1-1-ref")
    with open_worker_readonly_duckdb(db_path, memory_limit_mb=256) as conn:
        ref_slot = build_cn_equity_bars(conn, frequency="1d")
        for fid, w, wt in specs:
            ref_fac = _SyntheticBar1dRatioFactor(
                None, fid, days[0], days[-1], stock_pool=insts, slot=ref_slot,
                data_frequency="1d", analysis_mode="cross_sectional",
                cache_dir=str(ref_root / "cache"), window=w, weight=wt,
                use_dynamic_pool=True, stock_pools_by_period=pools, dynamic_pool_mode="both",
            )
            try:
                ref_fac._causal_gate_passed = True
                ref_fac._causal_gate_price_scale_invariant = True
                ref_fac._causal_gate_scope = build_causal_gate_scope(ref_fac)
                ref_fac._causal_gate_unfiltered_union_verified = True
                panel = ref_fac.get_factor_values()
                save_factor_values(ref_fac, ref_store, factor_values=panel, factor_id=fid)
            finally:
                ref_fac.close()
    keys = ["factor_id", "instrument_id", "session_id", "timestamp_utc"]
    ref_df = ref_store.read_factor_values().sort_values(keys).reset_index(drop=True)
    return days, insts, pools, specs, ref_df


@pytest.mark.parametrize("max_workers", [1, 2])
def test_f1_1_1d_dynamic_pit_staging_zero_reread_and_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _native_cn_equity_bar_db: tuple[Path, list[str]],
    _f1_1_reference_values: tuple[list[str], list[str], dict[str, list[str]], list[tuple[str, int, float]], pd.DataFrame],
    max_workers: int,
) -> None:
    """F1-1 fast (<2s, P0-1/I4/P1-4/P1-5): 1d dynamic_pit staging does 0 extra _fetch_market_bars, holds <=1 grid, matches FP64 bits, releases grid."""
    import backtest_and_analysis._local_mp_worker as wmod
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.factor_core import bar_bridge
    from utils.factor_core.slot_execution_mode import build_causal_gate_scope

    db_path, _ = _native_cn_equity_bar_db
    days, insts, pools, specs, ref_df = _f1_1_reference_values

    if max_workers == 2:
        class _InlinePool:
            def __init__(self, *, max_workers: int, mp_context: Any, initializer: Any, initargs: tuple[Any, ...]) -> None:
                self.max_workers = max_workers
                initializer(*initargs)

            def __enter__(self) -> _InlinePool:
                return self

            def __exit__(self, *args: Any) -> bool:
                return False

            def submit(self, fn: Any, *args: Any, **kwargs: Any) -> concurrent.futures.Future[Any]:
                fut: concurrent.futures.Future[Any] = concurrent.futures.Future()
                try:
                    fut.set_result(fn(*args, **kwargs))
                except BaseException as exc:
                    fut.set_exception(exc)
                return fut

        monkeypatch.setattr(local_mp_batch_mod.concurrent.futures, "ProcessPoolExecutor", _InlinePool)

    inproc_state: dict[str, Any] = {
        "active_fid": None, "records": {}, "factors": [], "slots": {},
        "live_grids": [], "aux_released_in_stage": [], "shared_grid_mem": [],
    }
    orig_fetch = bar_bridge._fetch_market_bars
    orig_stage = wmod.stage_factor_values_attempt
    orig_batch_mat = wmod.batch_materialize_bar_factors

    def _counted_fetch(self: Any) -> pd.DataFrame:
        fid = inproc_state["active_fid"]
        if fid is not None:
            rec = inproc_state["records"].setdefault(fid, {"stage_fetch_calls": 0, "grid_alive_in_stage": False})
            rec["stage_fetch_calls"] += 1
        return orig_fetch(self)

    def _traced_stage(fac: Any, *args: Any, **kwargs: Any) -> Any:
        fid = str(kwargs.get("factor_id") or getattr(fac, "factor_name", ""))
        rec = inproc_state["records"].setdefault(fid, {"stage_fetch_calls": 0, "grid_alive_in_stage": False})
        rec["grid_alive_in_stage"] = getattr(fac, "market_bar_grid", None) is not None
        inproc_state["aux_released_in_stage"].append(
            getattr(fac, "last_raw_data", None) is None and getattr(fac, "market_bars", None) is None
        )
        prev = inproc_state["active_fid"]
        inproc_state["active_fid"] = fid
        try:
            return orig_stage(fac, *args, **kwargs)
        finally:
            inproc_state["active_fid"] = prev

    def _watched_batch_mat(factors: Any, *args: Any, **kwargs: Any) -> Any:
        stage_cb = kwargs.pop("on_factor_materialized", None)

        def _observe(i: int, factor: Any, panel: Any) -> None:
            live = [f for f in factors if getattr(f, "market_bar_grid", None) is not None]
            inproc_state["live_grids"].append(len(live))
            if len(live) >= 2:
                inproc_state["shared_grid_mem"].append(
                    bool(np.shares_memory(
                        live[0].market_bar_grid["close"].to_numpy(copy=False),
                        live[1].market_bar_grid["close"].to_numpy(copy=False),
                    ))
                )
            assert stage_cb is not None
            stage_cb(i, factor, panel)

        return orig_batch_mat(factors, *args, on_factor_materialized=_observe, **kwargs)

    def _scoped_gate_batch(factors: list[Any], **kwargs: Any) -> SimpleNamespace:
        for fac in factors:
            fac._causal_gate_passed = True
            fac._causal_gate_price_scale_invariant = True
            fac._causal_gate_scope = build_causal_gate_scope(fac)
            fac._causal_gate_unfiltered_union_verified = True
        return SimpleNamespace(results=[SimpleNamespace(ok=True, causal_passed=True) for _ in factors])

    monkeypatch.setattr(bar_bridge, "_fetch_market_bars", _counted_fetch)
    monkeypatch.setattr(wmod, "stage_factor_values_attempt", _traced_stage)
    monkeypatch.setattr(wmod, "batch_materialize_bar_factors", _watched_batch_mat)

    def _factory(task: FactorBatchTask, conn: Any) -> FactorBase:
        slot = inproc_state["slots"].get(id(conn))
        if slot is None:
            slot = build_cn_equity_bars(conn, frequency="1d")
            inproc_state["slots"][id(conn)] = slot
        p = task.payload
        fac = _SyntheticBar1dRatioFactor(
            None, task.factor_id, p["start_date"], p["end_date"],
            stock_pool=p["stocks"], slot=slot,
            data_frequency="1d", analysis_mode="cross_sectional",
            cache_dir=p["cache_dir"], window=p["window"], weight=p["weight"],
            use_dynamic_pool=True, stock_pools_by_period=p["stock_pools_by_period"], dynamic_pool_mode="both",
        )
        inproc_state["factors"].append(fac)
        return fac

    tasks = [
        FactorBatchTask(
            fid, "1d", "cn_eq_dyn",
            {
                "start_date": days[0], "end_date": days[-1], "stocks": insts,
                "stock_pools_by_period": pools, "dynamic_pool_mode": "both",
                "cache_dir": str(tmp_path / f"cache_{max_workers}w"), "window": w, "weight": wt,
            },
        )
        for fid, w, wt in specs
    ]
    store = MarketFactorValueStore(tmp_path / f"store_{max_workers}w", write_owner=f"f1-1-{max_workers}w")
    cfg = LocalMpBatchConfig(max_workers=max_workers, worker_memory_limit_mb=256, verify_causality=True)
    res = run_local_mp_batch(
        tasks, store=store, run_id=f"f1_1_{max_workers}w", factor_factory=_factory,
        config=cfg, duckdb_path=db_path, verify_batch_fn=_scoped_gate_batch,
    )
    assert res.ok is True, res.errors
    assert store.verify_store()["ok"] is True
    assert len(res.worker_reports) == max_workers
    assert len(inproc_state["factors"]) == 2
    assert inproc_state["live_grids"] == ([2, 1] if max_workers == 1 else [1, 1])
    assert inproc_state["aux_released_in_stage"] == [True, True]
    if max_workers == 1:
        assert inproc_state["shared_grid_mem"] == [True]
    for fid, _, _ in specs:
        rec = inproc_state["records"][fid]
        assert rec["grid_alive_in_stage"] is True
        assert rec["stage_fetch_calls"] == 0
    for fac in inproc_state["factors"]:
        assert fac.market_bar_grid is None
        assert fac.market_bars is None

    keys = ["factor_id", "instrument_id", "session_id", "timestamp_utc"]
    got_df = store.read_factor_values().sort_values(keys).reset_index(drop=True)
    _assert_bitwise_fp64_parity(got_df, ref_df, keys)
    # P1-4 guard: confirm FP64 bit-pattern check rejects 1-ULP drift.
    one_ulp_df = ref_df.copy()
    first_finite = int(np.flatnonzero(one_ulp_df["factor_value"].notna().to_numpy())[0])
    one_ulp_df.loc[first_finite, "factor_value"] = float(np.nextafter(one_ulp_df.loc[first_finite, "factor_value"], np.inf))
    with pytest.raises(AssertionError):
        _assert_bitwise_fp64_parity(one_ulp_df, ref_df, keys)


@pytest.mark.slow
@pytest.mark.parametrize("max_workers", [1, 2])
def test_f1_1_slow_spawn_cold_causal_gate_zero_reread_and_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _native_cn_equity_bar_db: tuple[Path, list[str]],
    _f1_1_reference_values: tuple[list[str], list[str], dict[str, list[str]], list[tuple[str, int, float]], pd.DataFrame],
    max_workers: int,
) -> None:
    """F1-1 slow E2E (P1-5): real cold batch_verify_factor_causality + real 1w/2w spawn + zero-reread staging + FP64 bit parity."""
    import backtest_and_analysis._local_mp_worker as wmod
    from backtest_and_analysis.evaluation.batch_causal_gate import batch_verify_factor_causality
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.factor_core import bar_bridge

    db_path, _ = _native_cn_equity_bar_db
    days, insts, pools, specs, ref_df = _f1_1_reference_values
    trace_dir = tmp_path / f"trace_slow_{max_workers}w"
    trace_dir.mkdir(parents=True, exist_ok=True)
    inproc_state: dict[str, Any] = {"active_fid": None, "records": {}, "factors": [], "slot": None}

    if max_workers == 1:
        orig_fetch = bar_bridge._fetch_market_bars
        orig_stage = wmod.stage_factor_values_attempt

        def _counted_fetch(self: Any) -> pd.DataFrame:
            fid = inproc_state["active_fid"]
            if fid is not None:
                rec = inproc_state["records"].setdefault(fid, {"stage_fetch_calls": 0, "grid_alive_in_stage": False})
                rec["stage_fetch_calls"] += 1
            return orig_fetch(self)

        def _traced_stage(fac: Any, *args: Any, **kwargs: Any) -> Any:
            fid = str(kwargs.get("factor_id") or getattr(fac, "factor_name", ""))
            rec = inproc_state["records"].setdefault(fid, {"stage_fetch_calls": 0, "grid_alive_in_stage": False})
            rec["grid_alive_in_stage"] = getattr(fac, "market_bar_grid", None) is not None
            prev = inproc_state["active_fid"]
            inproc_state["active_fid"] = fid
            try:
                return orig_stage(fac, *args, **kwargs)
            finally:
                inproc_state["active_fid"] = prev

        monkeypatch.setattr(bar_bridge, "_fetch_market_bars", _counted_fetch)
        monkeypatch.setattr(wmod, "stage_factor_values_attempt", _traced_stage)

        def _factory_1w(task: FactorBatchTask, conn: Any) -> FactorBase:
            if inproc_state["slot"] is None:
                inproc_state["slot"] = build_cn_equity_bars(conn, frequency="1d")
            p = task.payload
            fac = _SyntheticBar1dRatioFactor(
                None, task.factor_id, p["start_date"], p["end_date"],
                stock_pool=p["stocks"], slot=inproc_state["slot"],
                data_frequency="1d", analysis_mode="cross_sectional",
                cache_dir=p["cache_dir"], window=p["window"], weight=p["weight"],
                use_dynamic_pool=True, stock_pools_by_period=p["stock_pools_by_period"], dynamic_pool_mode="both",
            )
            inproc_state["factors"].append(fac)
            return fac

        factory: Any = _factory_1w
    else:
        factory = _bar_1d_dynamic_pit_factory

    tasks = [
        FactorBatchTask(
            fid, "1d", "cn_eq_dyn",
            {
                "start_date": days[0], "end_date": days[-1], "stocks": insts,
                "stock_pools_by_period": pools, "dynamic_pool_mode": "both",
                "cache_dir": str(tmp_path / f"cold_cache_{max_workers}w"),
                "window": w, "weight": wt, "trace_dir": str(trace_dir), "parent_pid": os.getpid(),
            },
        )
        for fid, w, wt in specs
    ]
    store = MarketFactorValueStore(tmp_path / f"store_slow_{max_workers}w", write_owner=f"f1-1-slow-{max_workers}w")
    cfg = LocalMpBatchConfig(
        max_workers=max_workers, worker_memory_limit_mb=256, verify_causality=True,
        causal_gate_kwargs={"n_truncations": 1, "n_pit_samples": 1, "seed": 42},
    )
    res = run_local_mp_batch(
        tasks, store=store, run_id=f"f1_1_slow_{max_workers}w", factor_factory=factory,
        config=cfg, duckdb_path=db_path, verify_batch_fn=batch_verify_factor_causality,
    )
    assert res.ok is True, res.errors
    assert store.verify_store()["ok"] is True
    if max_workers == 1:
        for fid, _, _ in specs:
            rec = inproc_state["records"][fid]
            assert rec["grid_alive_in_stage"] is True and rec["stage_fetch_calls"] == 0
        for fac in inproc_state["factors"]:
            assert fac.market_bar_grid is None and fac.market_bars is None
    else:
        for fid, _, _ in specs:
            tr = json.loads((trace_dir / f"{fid}.json").read_text(encoding="utf-8"))
            assert tr["pid"] != os.getpid()
            assert tr["grid_alive_in_stage"] is True
            assert tr["stage_fetch_calls"] == 0
            assert tr["grid_after_batch_is_none"] is True
            assert tr["bars_after_batch_is_none"] is True
    keys = ["factor_id", "instrument_id", "session_id", "timestamp_utc"]
    got_df = store.read_factor_values().sort_values(keys).reset_index(drop=True)
    _assert_bitwise_fp64_parity(got_df, ref_df, keys)


def test_f1_2_two_stage_5min_shared_fast_path_preserved_in_local_mp_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _native_cn_equity_bar_db: tuple[Path, list[str]],
) -> None:
    """F1-2 (P1-1 / P1-4): 2x 5min->1d two-stage factors keep _run_shared_two_stage_group active, <=1 live grid per stage, and FP64 bit parity."""
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.factor_core import batch_shared_bar_context as bsbc
    from utils.factor_core.intraday_streaming import build_intraday_streaming_proof
    from utils.factor_core.slot_execution_mode import build_causal_gate_scope
    from utils.market_factor.bridge import save_factor_values
    import backtest_and_analysis._local_mp_worker as wmod

    db_path, days = _native_cn_equity_bar_db
    insts = ["000001.XSHE", "000002.XSHE"]
    specs = [("ts5m_a", 2, 1.0), ("ts5m_b", 3, -0.5)]

    def _unlock_two_stage(fac: FactorBase) -> FactorBase:
        fac._causal_gate_passed = True
        fac._causal_gate_price_scale_invariant = True
        fac._causal_gate_scope = build_causal_gate_scope(fac)
        fac._causal_gate_unfiltered_union_verified = True
        fac._causal_gate_intraday_streaming = build_intraday_streaming_proof(fac, "two_stage")
        return fac

    # Reference solo run: measure 1-factor bar_feed read count & expected persisted values.
    ref_store = MarketFactorValueStore(tmp_path / "ref_5m_store", write_owner="f1-2-ref")
    solo_reads_first = 0
    with open_worker_readonly_duckdb(db_path, memory_limit_mb=256) as conn:
        ref_slot = build_cn_equity_bars(conn, frequency="5min")
        orig_ref_read = ref_slot.bar_feed.read_signal_bars

        def _count_solo(*args: Any, **kwargs: Any) -> Any:
            nonlocal solo_reads_first
            solo_reads_first += 1
            return orig_ref_read(*args, **kwargs)

        monkeypatch.setattr(ref_slot.bar_feed, "read_signal_bars", _count_solo)
        for idx, (fid, wd, wt) in enumerate(specs):
            fac = _unlock_two_stage(_SyntheticTwoStage5MinFactor(
                None, fid, days[0], days[5], stock_pool=insts, slot=ref_slot,
                data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
                chunk_sessions=3, window_days=wd, weight=wt,
            ))
            try:
                if idx == 1:
                    monkeypatch.setattr(ref_slot.bar_feed, "read_signal_bars", orig_ref_read)
                panel = fac.get_factor_values()
                save_factor_values(fac, ref_store, factor_values=panel, factor_id=fid)
            finally:
                fac.close()
    assert solo_reads_first > 0

    shared_group_calls = 0
    orig_two_stage = bsbc._run_shared_two_stage_group

    def _spy_two_stage(*args: Any, **kwargs: Any) -> Any:
        nonlocal shared_group_calls
        shared_group_calls += 1
        return orig_two_stage(*args, **kwargs)

    batch_stats_captured: list[dict[str, int]] = []
    live_grid_counts: list[int] = []
    compact_parts_refs: dict[str, list[weakref.ReferenceType[pd.DataFrame]]] = {}
    orig_process_chunk = bsbc._process_shared_two_stage_chunk
    orig_stage_attempt = wmod.stage_factor_values_attempt
    orig_batch_mat = wmod.batch_materialize_bar_factors

    def _track_compact_parts(ctx: Any, states: Any, *args: Any, **kwargs: Any) -> None:
        orig_process_chunk(ctx, states, *args, **kwargs)
        for st in states:
            compact_parts_refs[st.member.factor.factor_name] = [weakref.ref(p) for p in st.compact_parts]

    def _assert_sibling_parts_released_stage(factor: Any, *args: Any, **kwargs: Any) -> Any:
        assert compact_parts_refs and all(
            ref() is None
            for name, refs in compact_parts_refs.items()
            if name != factor.factor_name
            for ref in refs
        )
        return orig_stage_attempt(factor, *args, **kwargs)

    def _spy_batch_mat(factors: Any, *args: Any, **kwargs: Any) -> Any:
        stage_cb = kwargs.pop("on_factor_materialized", None)

        def _observe(i: int, factor: Any, panel: Any) -> None:
            live_grid_counts.append(sum(getattr(f, "market_bar_grid", None) is not None for f in factors))
            assert stage_cb is not None
            stage_cb(i, factor, panel)

        res = orig_batch_mat(factors, *args, on_factor_materialized=_observe, **kwargs)
        batch_stats_captured.append(dict(res.stats))
        return res

    monkeypatch.setattr(bsbc, "_run_shared_two_stage_group", _spy_two_stage)
    monkeypatch.setattr(bsbc, "_process_shared_two_stage_chunk", _track_compact_parts)
    monkeypatch.setattr(wmod, "stage_factor_values_attempt", _assert_sibling_parts_released_stage)
    monkeypatch.setattr(wmod, "batch_materialize_bar_factors", _spy_batch_mat)

    shared_state: dict[str, Any] = {"slot": None, "reads": 0}

    def _factory_5m(task: FactorBatchTask, conn: Any) -> FactorBase:
        if shared_state["slot"] is None:
            slot = build_cn_equity_bars(conn, frequency="5min")
            orig_read = slot.bar_feed.read_signal_bars

            def _count_batch(*args: Any, **kwargs: Any) -> Any:
                shared_state["reads"] += 1
                return orig_read(*args, **kwargs)

            slot.bar_feed.read_signal_bars = _count_batch  # type: ignore[method-assign]
            shared_state["slot"] = slot
        p = task.payload
        return _unlock_two_stage(_SyntheticTwoStage5MinFactor(
            None, task.factor_id, p["start_date"], p["end_date"],
            stock_pool=p["stocks"], slot=shared_state["slot"],
            data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
            chunk_sessions=3, window_days=p["window_days"], weight=p["weight"],
        ))

    tasks = [
        FactorBatchTask(fid, "5min", "cn_eq_5m", {"start_date": days[0], "end_date": days[5], "stocks": insts, "window_days": wd, "weight": wt})
        for fid, wd, wt in specs
    ]
    store = MarketFactorValueStore(tmp_path / "batch_5m_store", write_owner="f1-2-batch")
    cfg = LocalMpBatchConfig(max_workers=1, worker_memory_limit_mb=256, verify_causality=False)
    res = run_local_mp_batch(tasks, store=store, run_id="f1_2_5m", factor_factory=_factory_5m, config=cfg, duckdb_path=db_path)

    assert res.ok is True, res.errors
    assert store.verify_store()["ok"] is True
    assert shared_group_calls == 1
    assert len(batch_stats_captured) == 1 and batch_stats_captured[0]["hits"] > 0
    assert shared_state["reads"] == solo_reads_first
    assert len(compact_parts_refs) == 2 and all(len(refs) > 0 for refs in compact_parts_refs.values())
    assert live_grid_counts == [0, 0] and max(live_grid_counts) <= 1

    keys = ["factor_id", "instrument_id", "session_id", "timestamp_utc"]
    got_df = store.read_factor_values().sort_values(keys).reset_index(drop=True)
    ref_df = ref_store.read_factor_values().sort_values(keys).reset_index(drop=True)
    _assert_bitwise_fp64_parity(got_df, ref_df, keys)


def test_f1_3_stage_errors_preserve_input_order_across_batch_groups(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _native_cn_equity_bar_db: tuple[Path, list[str]],
) -> None:
    """R1 P1-2: stage failures across A/B/A batch groups preserve exact input task order and prior stage ordering."""
    import backtest_and_analysis._local_mp_worker as wmod
    from slots.cn_equity_bars import build_cn_equity_bars

    db, days = _native_cn_equity_bar_db
    slots: list[Any] = []

    def factory(task: FactorBatchTask, conn: Any) -> FactorBase:
        if task.payload == "init_fail":
            raise ValueError("init rejected")
        if not slots:
            slots.append(build_cn_equity_bars(conn, frequency="1d"))
        return _SyntheticBar1dRatioFactor(
            None, task.factor_id, days[0], task.payload, slot=slots[0],
            stock_pool=["000001.XSHE"], data_frequency="1d", analysis_mode="cross_sectional",
        )

    def reject(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("stage rejected")

    monkeypatch.setattr(wmod, "stage_factor_values_attempt", reject)
    tasks = [
        FactorBatchTask("z_init", "1d", "pool", "init_fail"),
        *[FactorBatchTask(fid, "1d", "pool", end) for fid, end in zip(("a", "b", "c"), (days[4], days[5], days[4]), strict=True)],
    ]
    result = run_local_mp_batch(
        tasks, store=MarketFactorValueStore(tmp_path / "store"), run_id="order",
        factor_factory=factory, duckdb_path=db,
        config=LocalMpBatchConfig(max_workers=1, verify_causality=False),
    )
    assert [(e["factor_id"], e["stage"]) for e in result.errors] == [
        ("z_init", "init"), ("a", "stage"), ("b", "stage"), ("c", "stage"),
    ]


def test_f1_i1_1d_dynamic_bar_published_prefix_invariance(
    tmp_path: Path,
    _native_cn_equity_bar_db: tuple[Path, list[str]],
) -> None:
    """R1 P1-3 (I1): 1d dynamic_pit Bar published prefix matches physical truncation under future +1e6 shock."""
    from shutil import copy2
    from utils.data_revision import advance_revision

    src, days = _native_cn_equity_bar_db
    cutoff, boundary = days[4], pd.Timestamp(days[5], tz="Asia/Shanghai").to_pydatetime()
    keys = ["instrument_id", "session_id", "timestamp_utc"]
    frames: list[pd.DataFrame] = []
    for tag, end, sql in (
        ("short", cutoff, "DELETE FROM market_bars_1d WHERE timestamp_utc >= ?"),
        ("future", days[-1], "UPDATE market_bars_1d SET open=open+1e6, high=high+1e6, low=low+1e6, close=close+1e6 WHERE timestamp_utc >= ?"),
    ):
        db = copy2(src, tmp_path / f"{tag}.duckdb")
        with duckdb.connect(str(db)) as conn:
            conn.execute(sql, [boundary])
            advance_revision(conn)
        task = FactorBatchTask(
            "prefix", "1d", "pool",
            dict(
                start_date=days[0], end_date=end, stocks=["000001.XSHE", "600000.XSHG"],
                parent_pid=os.getpid(), cache_dir=str(tmp_path / f"cache_{tag}"),
            ),
        )
        store = MarketFactorValueStore(tmp_path / tag)
        assert run_local_mp_batch(
            [task], store=store, run_id=tag, duckdb_path=db, factor_factory=_bar_1d_dynamic_pit_factory,
            config=LocalMpBatchConfig(max_workers=1, verify_causality=False),
        ).ok
        df = store.read_factor_values().query("session_id <= @cutoff")
        frames.append(df[keys + ["factor_value"]].sort_values(keys).reset_index(drop=True))
    assert frames[0]["factor_value"].notna().any()
    pd.testing.assert_frame_equal(*frames, check_exact=True)
    _assert_bitwise_fp64_parity(frames[1], frames[0], keys)


def test_f1_3_single_factor_stage_error_isolated_and_batch_frames_released(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _native_cn_equity_bar_db: tuple[Path, list[str]],
) -> None:
    """F1-3: RuntimeError staging factor 1 isolates failure, publishes factor 2, and releases batch frames for both."""
    import backtest_and_analysis._local_mp_worker as wmod
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.factor_core.slot_execution_mode import build_causal_gate_scope

    db_path, days = _native_cn_equity_bar_db
    insts = ["000001.XSHE", "000002.XSHE"]
    orig_stage = wmod.stage_factor_values_attempt
    created_factors: list[FactorBase] = []
    shared_slot: list[Any] = []

    def _flaky_stage(fac: Any, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("factor_id") == "fail_first":
            raise RuntimeError("injected stage failure")
        return orig_stage(fac, *args, **kwargs)

    monkeypatch.setattr(wmod, "stage_factor_values_attempt", _flaky_stage)

    def _factory(task: FactorBatchTask, conn: Any) -> FactorBase:
        if not shared_slot:
            shared_slot.append(build_cn_equity_bars(conn, frequency="1d"))
        fac = _SyntheticBar1dRatioFactor(
            None, task.factor_id, days[0], days[-1], stock_pool=insts, slot=shared_slot[0],
            data_frequency="1d", analysis_mode="cross_sectional",
            cache_dir=str(tmp_path / "cache"), window=task.payload["window"],
        )
        fac._causal_gate_passed = True
        fac._causal_gate_price_scale_invariant = True
        fac._causal_gate_scope = build_causal_gate_scope(fac)
        fac._causal_gate_unfiltered_union_verified = True
        created_factors.append(fac)
        return fac

    tasks = [
        FactorBatchTask("fail_first", "1d", "cn_eq", {"window": 2}),
        FactorBatchTask("ok_second", "1d", "cn_eq", {"window": 3}),
    ]
    store = MarketFactorValueStore(tmp_path / "store_f1_3", write_owner="f1-3")
    cfg = LocalMpBatchConfig(max_workers=1, worker_memory_limit_mb=256, verify_causality=False)
    res = run_local_mp_batch(tasks, store=store, run_id="f1_3", factor_factory=_factory, config=cfg, duckdb_path=db_path)

    assert res.ok is False
    assert len(res.errors) == 1
    assert res.errors[0]["factor_id"] == "fail_first"
    assert res.errors[0]["stage"] == "stage"
    assert "injected stage failure" in res.errors[0]["error"]
    assert store.verify_store()["ok"] is True
    assert set(store.read_factor_values()["factor_id"].unique()) == {"ok_second"}
    assert len(created_factors) == 2
    for fac in created_factors:
        assert fac.market_bar_grid is None
        assert fac.market_bars is None
        assert fac.last_raw_data is None


@pytest.mark.parametrize("scale_k", [0.01, 3.7, 100.0])
def test_f1_i7_1d_bar_local_mp_batch_adjustment_scale_invariance(
    tmp_path: Path,
    _native_cn_equity_bar_db: tuple[Path, list[str]],
    scale_k: float,
) -> None:
    """I7 (NERE-3727): 1d Bar local_mp_batch staging/publish is invariant under (P'=k*P, V'=V/k, Amt'=Amt)."""
    import shutil
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.data_revision import advance_revision
    from utils.factor_core.slot_execution_mode import build_causal_gate_scope

    src_db, days = _native_cn_equity_bar_db
    scaled_db = tmp_path / f"scaled_{scale_k}.duckdb"
    shutil.copy2(src_db, scaled_db)
    with duckdb.connect(str(scaled_db)) as conn:
        conn.execute(
            "UPDATE main.market_bars_1d SET open = open * ?, high = high * ?, low = low * ?, close = close * ?, volume = volume / ?",
            [scale_k, scale_k, scale_k, scale_k, scale_k],
        )
        conn.execute(
            "UPDATE main.equity_daily_limits_and_halt SET pre_close = pre_close * ?, high_limit = high_limit * ?, low_limit = low_limit * ?",
            [scale_k, scale_k, scale_k],
        )
        advance_revision(conn)

    insts = ["000001.XSHE", "000002.XSHE"]
    keys = ["factor_id", "instrument_id", "session_id", "timestamp_utc"]

    def _run_on(db: Path, tag: str) -> pd.DataFrame:
        slot_box: list[Any] = []

        def _factory(task: FactorBatchTask, conn: Any) -> FactorBase:
            if not slot_box:
                slot_box.append(build_cn_equity_bars(conn, frequency="1d"))
            fac = _SyntheticBar1dRatioFactor(
                None, task.factor_id, days[0], days[-1], stock_pool=insts, slot=slot_box[0],
                data_frequency="1d", analysis_mode="cross_sectional",
                cache_dir=str(tmp_path / f"c_{tag}"), window=2,
            )
            fac._causal_gate_passed = True
            fac._causal_gate_price_scale_invariant = True
            fac._causal_gate_scope = build_causal_gate_scope(fac)
            fac._causal_gate_unfiltered_union_verified = True
            return fac

        store = MarketFactorValueStore(tmp_path / f"s_{tag}", write_owner=f"i7-{tag}")
        res = run_local_mp_batch(
            [FactorBatchTask("scale_1d", "1d", "cn_eq", {})], store=store, run_id=f"i7_{tag}",
            factor_factory=_factory,
            config=LocalMpBatchConfig(max_workers=1, worker_memory_limit_mb=256, verify_causality=False),
            duckdb_path=db,
        )
        assert res.ok is True and store.verify_store()["ok"] is True
        return store.read_factor_values().sort_values(keys).reset_index(drop=True)

    ref_df = _run_on(src_db, "ref")
    scaled_df = _run_on(scaled_db, "scaled")
    assert scaled_df[keys].equals(ref_df[keys])
    v_got, v_ref = scaled_df["factor_value"].to_numpy(), ref_df["factor_value"].to_numpy()
    assert np.array_equal(np.isnan(v_got), np.isnan(v_ref))
    finite = ~np.isnan(v_ref)
    assert finite.any()
    np.testing.assert_allclose(v_got[finite], v_ref[finite], rtol=1e-7, atol=1e-9)


def test_nere3745_legacy_attempt_publisher_imports() -> None:
    """NERE-3745 R1 P1-1: preserve legacy attempt_publisher staging imports and MarketFactorValueStore inheritance."""
    from utils.market_factor import MarketFactorValueStore
    from utils.market_factor.attempt_publisher import (
        _AttemptStagingStore,
        stage_factor_values_attempt,
    )

    assert callable(stage_factor_values_attempt)
    assert issubclass(_AttemptStagingStore, MarketFactorValueStore)


def test_nere3745_attempt_staging_and_publisher_store_contract(tmp_path: Path) -> None:
    """NERE-3745 T2F-1: _AttemptStagingStore preserves MarketFactorValueStore subclassing and AttemptPublisher validates store contract."""
    from utils.market_factor.attempt_publisher import _AttemptStagingStore

    store = MarketFactorValueStore(tmp_path / "live", write_owner="pub")
    proxy = _AttemptStagingStore(store, tmp_path / "attempts", ("run1", 1, "w1", None))
    assert isinstance(proxy, MarketFactorValueStore)
    with pytest.raises(TypeError, match="MarketFactorValueStore"):
        AttemptPublisher("not_a_store")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="MarketFactorValueStore"):
        assert_publish_retry_recovery("not_a_store", 1)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# NERE-3750 (Gate 2 R1 CB-4 / CB-6 / Gemini N3): G2B-1 & G2B-2 regressions
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("omit_mode", ["delete_key", "none_value"])
def test_g2b_1_attempt_publisher_skips_unregistered_missing_identity_and_reuses_registered(
    tmp_path: Path, shared_calendar: SessionCalendar, omit_mode: str,
) -> None:
    """G2B-1 (CB-4): empty store skips attempt_01 lacking identity_record for attempt_02; registered identity allows reuse."""
    cal = shared_calendar
    store = MarketFactorValueStore(tmp_path / "store", write_owner="pub")
    for seq in (1, 2):
        df, rec = _build_cross_month_batch(cal, factor_id="alpha", batch_id=f"b-{seq}", value_offset=float(seq))
        art = write_isolated_attempt(
            store.attempts_root, run_id="r1", worker_id="w", attempt_seq=seq,
            df=df, identity_record=(None if (seq == 1 and omit_mode == "none_value") else rec), calendar=cal,
        )
        if seq == 1 and omit_mode == "delete_key":
            manifest = json.loads(art.manifest_path.read_text(encoding="utf-8"))
            del manifest["identity_record"]
            art.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    # Gemini N3: unterminated trailing line in revision_bindings.jsonl is trimmed symmetrically under write lock.
    store.root.mkdir(parents=True, exist_ok=True)
    store.revision_bindings_path.write_text('{"corrupt_partial": true', encoding="utf-8")

    res = store.publish_isolated_attempts("r1", calendar=cal)
    assert res.selected_attempts == {"alpha": "attempt_02_w"}
    assert any(s["attempt_id"] == "attempt_01_w" for s in res.skipped_attempts)
    assert store.verify_store()["ok"] is True
    assert store.revision_bindings_path.read_text(encoding="utf-8") == ""

    # After identity is registered in identities.jsonl, an attempt omitting identity_record is allowed to reuse it.
    df_reuse, _ = _build_cross_month_batch(cal, factor_id="alpha", batch_id="b-reuse", value_offset=2.0)
    art_reuse = write_isolated_attempt(
        store.attempts_root, run_id="r2", worker_id="w", attempt_seq=1,
        df=df_reuse, identity_record=None, calendar=cal,
    )
    if omit_mode == "delete_key":
        manifest = json.loads(art_reuse.manifest_path.read_text(encoding="utf-8"))
        del manifest["identity_record"]
        art_reuse.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    res_reuse = store.publish_isolated_attempts("r2", calendar=cal)
    assert res_reuse.selected_attempts == {"alpha": "attempt_01_w"}
    assert store.verify_store()["ok"] is True


@pytest.mark.parametrize(
    "tamper",
    ["del_identity_record", "none_identity_record", "del_batch_id", "del_year_months", "mismatch_batch_id"],
)
def test_g2b_1_attempt_publisher_fail_closed_before_write_when_all_uncommittable(
    tmp_path: Path, shared_calendar: SessionCalendar, tamper: str,
) -> None:
    """G2B-1 (CB-4): empty store fails closed with AttemptPublishError before writing any shard/ledger when no attempt is committable."""
    cal = shared_calendar
    store = MarketFactorValueStore(tmp_path / "store", write_owner="pub")
    store.root.mkdir(parents=True, exist_ok=True)
    # Include a second healthy factor to verify multi-factor pre-write fail-closed atomicity.
    df_ok, rec_ok = _build_cross_month_batch(cal, factor_id="alpha_ok", batch_id="b-ok")
    write_isolated_attempt(store.attempts_root, run_id="r_fail", worker_id="w", attempt_seq=1, df=df_ok, identity_record=rec_ok, calendar=cal)

    df_bad, rec_bad = _build_cross_month_batch(cal, factor_id="beta_bad", batch_id="b-bad")
    art = write_isolated_attempt(
        store.attempts_root, run_id="r_fail", worker_id="w", attempt_seq=2, df=df_bad,
        identity_record=(None if tamper == "none_identity_record" else rec_bad), calendar=cal,
    )
    if tamper != "none_identity_record":
        manifest = json.loads(art.manifest_path.read_text(encoding="utf-8"))
        if tamper == "del_identity_record":
            del manifest["identity_record"]
        elif tamper == "del_batch_id":
            del manifest["batch_id"]
        elif tamper == "del_year_months":
            del manifest["year_months"]
        elif tamper == "mismatch_batch_id":
            manifest["batch_id"] = "other-batch-id"
        art.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(AttemptPublishError):
        store.publish_isolated_attempts("r_fail", calendar=cal)
    rep = store.verify_store()
    assert rep["ok"] is True
    assert rep["batch_count"] == 0
    assert rep["committed_shard_count"] == 0
    assert rep["identity_count"] == 0


@pytest.mark.parametrize(
    "prewarm_spec",
    [
        pytest.param(0, id="cold"),
        pytest.param(
            128,
            id="warm_128mb_brk",
            marks=pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux glibc brk RLIMIT_AS probe"),
        ),
        pytest.param(
            "libc_1152mb",
            id="retained_1152mb_heap",
            marks=pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux glibc heap RLIMIT_AS probe"),
        ),
    ],
)
def test_g2b_2_serial_worker_enforces_blas_threads_and_memory_limit_with_restore(
    tmp_path: Path, prewarm_spec: int | str,
) -> None:
    """G2B-2 (CB-6): 1w enforces live BLAS threadpool=1 and Linux RLIMIT_AS 64MB cap, records MemoryError, and restores caller state."""
    from contextlib import nullcontext
    import ctypes
    import errno
    import gc
    import mmap
    from unittest import mock

    from threadpoolctl import threadpool_info, threadpool_limits
    from backtest_and_analysis import _local_mp_worker as worker

    try:
        import resource as _res_mod
    except ImportError:
        _res_mod = None  # type: ignore[assignment]

    has_linux_rlimit = sys.platform.startswith("linux") and _res_mod is not None and hasattr(_res_mod, "RLIMIT_AS")
    real_read_vm_size = worker._read_linux_vm_size_bytes
    vm_snapshots: list[int | None] = []

    def _record_vm_size() -> int | None:
        snap = real_read_vm_size()
        vm_snapshots.append(snap)
        return snap

    seen: dict[str, Any] = {"allocated": False, "blas": [], "openmp": [], "rlimit_in": None}

    def build(task: FactorBatchTask, conn: Any) -> Any:
        pools = threadpool_info()
        seen["blas"] = [int(p["num_threads"]) for p in pools if p.get("user_api") == "blas"]
        seen["openmp"] = [int(p["num_threads"]) for p in pools if p.get("user_api") == "openmp"]
        if has_linux_rlimit and _res_mod is not None:
            # Request a fresh anonymous kernel mapping strictly above live RLIMIT_AS headroom so glibc heap reuse
            # or async thread-stack teardown in shared xdist workers cannot bypass RLIMIT_AS (NERE-3758).
            rlimit_in = _res_mod.getrlimit(_res_mod.RLIMIT_AS)
            seen["rlimit_in"] = rlimit_in
            vm_now = real_read_vm_size()
            over_budget = 72 * 1024**2
            if vm_now is not None and rlimit_in[0] != _res_mod.RLIM_INFINITY:
                over_budget = max(over_budget, max(0, rlimit_in[0] - vm_now) + 8 * 1024**2)
            try:
                mm = mmap.mmap(-1, over_budget)
            except OSError as exc:
                if exc.errno == errno.ENOMEM:
                    raise MemoryError(f"Unable to allocate {over_budget} bytes under RLIMIT_AS") from exc
                raise
            try:
                mm[0] = 1
                seen["allocated"] = bool(len(mm) > 64 * 1024**2)
            finally:
                mm.close()
        else:
            buf = np.empty(72 * 1024**2, dtype=np.uint8)
            buf[0] = 1
            seen["allocated"] = bool(buf.nbytes > 64 * 1024**2)
        raise ValueError("probe complete")

    brk_pin: bytearray | None = None
    libc: Any = None
    libc_blocks: list[Any] = []
    libc_pin: Any = None
    orig_rlimit = _res_mod.getrlimit(_res_mod.RLIMIT_AS) if (_res_mod is not None and hasattr(_res_mod, "RLIMIT_AS")) else None
    store = MarketFactorValueStore(tmp_path / "store", write_owner="g2b2-1w")
    store.root.mkdir(parents=True, exist_ok=True)
    try:
        if has_linux_rlimit and isinstance(prewarm_spec, int) and prewarm_spec > 0:
            blocks = [bytearray(64 * 1024) for _ in range(prewarm_spec * 16)]
            brk_pin = bytearray(64 * 1024)
            del blocks
            gc.collect()
        elif has_linux_rlimit and prewarm_spec == "libc_1152mb":
            libc = ctypes.CDLL(None)
            libc.malloc.argtypes = [ctypes.c_size_t]
            libc.malloc.restype = ctypes.c_void_p
            libc.free.argtypes = [ctypes.c_void_p]
            libc.free.restype = None
            libc_blocks = [libc.malloc(64 * 1024) for _ in range(1152 * 16)]
            libc_pin = libc.malloc(64 * 1024)
            assert libc_pin and all(libc_blocks)
            for block in libc_blocks:
                libc.free(block)
            libc_blocks.clear()
        vm_patch = mock.patch.object(worker, "_read_linux_vm_size_bytes", _record_vm_size) if has_linux_rlimit else nullcontext()
        with vm_patch, threadpool_limits(limits=2, user_api="blas"):
            outer_blas_before = [int(p["num_threads"]) for p in threadpool_info() if p.get("user_api") == "blas"]
            res = run_local_mp_batch(
                [FactorBatchTask("synthetic", "1d", "pool")],
                store=store, run_id="review_g2b2",
                factor_factory=build,
                config=LocalMpBatchConfig(max_workers=1, worker_memory_limit_mb=64),
            )
            outer_blas_after = [int(p["num_threads"]) for p in threadpool_info() if p.get("user_api") == "blas"]
    finally:
        if libc is not None:
            for block in libc_blocks:
                if block:
                    libc.free(block)
            libc_blocks.clear()
            if libc_pin:
                libc.free(libc_pin)
                libc_pin = None
        if brk_pin is not None:
            brk_pin = None
            gc.collect()

    if outer_blas_before:
        assert seen["blas"] and max(seen["blas"]) == 1
        assert outer_blas_after == outer_blas_before
    if seen["openmp"]:
        assert max(seen["openmp"]) == 1
    assert res.ok is False
    assert any(err["factor_id"] == "synthetic" and err["stage"] == "init" for err in res.errors)
    assert store.verify_store()["ok"] is True
    if orig_rlimit is not None:
        assert _res_mod.getrlimit(_res_mod.RLIMIT_AS) == orig_rlimit
    if has_linux_rlimit and _res_mod is not None and orig_rlimit is not None:
        assert len(vm_snapshots) == 1 and vm_snapshots[0] is not None
        expected_limits = [vm_snapshots[0] + (64 << 20)]
        expected_limits.extend(limit for limit in orig_rlimit if limit != _res_mod.RLIM_INFINITY)
        assert seen["rlimit_in"] == (min(expected_limits), orig_rlimit[1])
        assert not seen["allocated"]
        assert any("allocate" in err["error"].lower() or "memory" in err["error"].lower() for err in res.errors)


def test_g2b_2_spawn_workers_enforce_blas_threads_and_normal_budget(
    tmp_path: Path, shared_market_db: tuple[Path, SessionCalendar, list[str], str, str],
) -> None:
    """G2B-2 (CB-6): max_workers=2 spawn workers clamp BLAS/OpenMP threads to 1 and succeed under normal memory budget."""
    db_path, cal, stocks, start_date, end_date = shared_market_db
    trace_dir = tmp_path / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    base_payload = {
        "start_date": start_date, "end_date": end_date, "stocks": stocks,
        "cache_dir": str(tmp_path / "cache"), "window": 2, "scale": 1.0,
        "preverified": True, "trace_dir": str(trace_dir), "alloc_mb": 4,
    }
    tasks = [
        FactorBatchTask("sp_a", "1d", "pool_cn", dict(base_payload)),
        FactorBatchTask("sp_b", "1d", "pool_cn", dict(base_payload)),
    ]
    store = MarketFactorValueStore(tmp_path / "store_2w", write_owner="g2b2-2w")
    res = run_local_mp_batch(
        tasks, store=store, run_id="g2b2_2w",
        factor_factory=_spawn_resource_probe_factory,
        config=LocalMpBatchConfig(max_workers=2, worker_memory_limit_mb=256, verify_causality=False),
        duckdb_path=db_path, calendar=cal,
    )
    assert res.ok is True, res.errors
    assert store.verify_store()["ok"] is True
    assert len(res.worker_reports) == 2
    for fid in ("sp_a", "sp_b"):
        tr = json.loads((trace_dir / f"{fid}.json").read_text(encoding="utf-8"))
        assert tr["pid"] != os.getpid()
        assert tr["allocated"] is True
        if tr["blas"]:
            assert max(tr["blas"]) == 1
        if tr["openmp"]:
            assert max(tr["openmp"]) == 1


# ---------------------------------------------------------------------------
# NERE-3750 Gate 1 R1 regressions (P0-1, P1-1..P1-4)
# ---------------------------------------------------------------------------
def test_g2b_r1_overlapping_serial_batches_restore_rlimit_and_env(tmp_path: Path) -> None:
    """Gate 1 R1 P0-1 (CB-6): overlapping 1w batches serialize process-global guardrails and restore RLIMIT_AS & env."""
    from threading import Event

    try:
        import resource as _res_mod
    except ImportError:
        _res_mod = None  # type: ignore[assignment]

    has_rlimit = sys.platform.startswith("linux") and _res_mod is not None and hasattr(_res_mod, "RLIMIT_AS")
    original = _res_mod.getrlimit(_res_mod.RLIMIT_AS) if has_rlimit else None
    orig_mem_env = os.environ.get("QUANT_DATA_STORE_MEMORY_LIMIT")
    a_active, b_active, a_done = Event(), Event(), Event()
    b_rlimit_during: list[tuple[int, int]] = []

    def run(name: str, mb: int, prerequisite: Event | None, ready: Event, release: Event, timeout: float) -> Any:
        assert prerequisite is None or prerequisite.wait(5)

        def build(*_: Any) -> Any:
            ready.set()
            if name == "b" and has_rlimit:
                b_rlimit_during.append(_res_mod.getrlimit(_res_mod.RLIMIT_AS))
            release.wait(timeout)
            raise ValueError("probe complete")

        return run_local_mp_batch(
            [FactorBatchTask(name, "1d", "pool")], run_id=name, factor_factory=build,
            store=MarketFactorValueStore(tmp_path / name, write_owner="probe"),
            config=LocalMpBatchConfig(max_workers=1, worker_memory_limit_mb=mb),
        )

    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        b = pool.submit(run, "b", 64, a_active, b_active, a_done, 5)
        try:
            run("a", 512, None, a_active, b_active, 0.5)
            a_done.set()
            b.result(timeout=5)
            assert os.environ.get("QUANT_DATA_STORE_MEMORY_LIMIT") == orig_mem_env
            if has_rlimit:
                assert b_rlimit_during and b_rlimit_during[0][0] != _res_mod.RLIM_INFINITY
                assert _res_mod.getrlimit(_res_mod.RLIMIT_AS) == original
        finally:
            a_done.set()
            if has_rlimit and original is not None:
                _res_mod.setrlimit(_res_mod.RLIMIT_AS, original)


def test_g2b_r1_mixed_batch_ids_skip_to_backup(tmp_path: Path, shared_calendar: SessionCalendar) -> None:
    """Gate 1 R1 P1-1 (CB-4): attempt Parquet containing mixed batch_id rows is rejected in favor of healthy backup."""
    cal = shared_calendar
    store = MarketFactorValueStore(tmp_path / "store", write_owner="probe")
    for seq in (1, 2):
        df, rec = _build_cross_month_batch(cal, factor_id="alpha", batch_id=f"b-{seq}")
        art = write_isolated_attempt(
            store.attempts_root, run_id="mixed", worker_id="w",
            attempt_seq=seq, df=df, identity_record=rec, calendar=cal,
        )
        if seq == 1:
            table = pq.read_table(art.data_path)
            idx = table.schema.get_field_index("batch_id")
            values = table["batch_id"].to_pylist()
            values[-1] = "other"
            pq.write_table(table.set_column(idx, "batch_id", pa.array(values)), art.data_path)
            manifest = json.loads(art.manifest_path.read_text(encoding="utf-8"))
            manifest["data_sha256"] = hashlib.sha256(art.data_path.read_bytes()).hexdigest()
            art.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    result = store.publish_isolated_attempts("mixed", calendar=cal)
    assert result.selected_attempts == {"alpha": "attempt_02_w"}
    assert any(s["attempt_id"] == "attempt_01_w" and s["reason"] == "payload_batch_id_mismatch" for s in result.skipped_attempts)
    assert store.verify_store()["ok"] is True


def test_g2b_r1_uncommittable_run_preserves_revision_ledger(tmp_path: Path, shared_calendar: SessionCalendar) -> None:
    """Gate 1 R1 P1-2 (CB-4): fail-closed publish with no committable attempts must not mutate revision_bindings.jsonl."""
    cal = shared_calendar
    store = MarketFactorValueStore(tmp_path / "store", write_owner="probe")
    df, _ = _build_cross_month_batch(cal, factor_id="alpha", batch_id="b-1")
    write_isolated_attempt(
        store.attempts_root, run_id="missing", worker_id="w",
        attempt_seq=1, df=df, calendar=cal,
    )
    tail = b'{"partial":'
    store.revision_bindings_path.write_bytes(tail)
    with pytest.raises(AttemptPublishError):
        store.publish_isolated_attempts("missing", calendar=cal)
    assert store.revision_bindings_path.read_bytes() == tail


def test_g2b_r1_core_install_clamps_loaded_blas(tmp_path: Path) -> None:
    """Gate 1 R1 P1-3 (CB-6): core install exposes threadpoolctl and clamps loaded BLAS threads to 1 then restores."""
    from threadpoolctl import threadpool_info, threadpool_limits

    def blas_counts() -> list[int]:
        return [int(p["num_threads"]) for p in threadpool_info() if p.get("user_api") == "blas"]

    seen: list[int] = []

    def build(*_: Any) -> Any:
        seen.extend(blas_counts())
        raise ValueError("probe complete")

    with threadpool_limits(limits=2, user_api="blas"):
        before = blas_counts()
        if sys.platform.startswith("linux"):
            assert before and min(before) == 2
        run_local_mp_batch(
            [FactorBatchTask("alpha", "1d", "pool")], run_id="blas", factor_factory=build,
            store=MarketFactorValueStore(tmp_path / "store", write_owner="probe"),
            config=LocalMpBatchConfig(max_workers=1),
        )
        if before:
            assert seen and max(seen) == 1
            assert blas_counts() == before


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS fallback")
def test_g2b_r1_macos_worker_reports_process_memory_overage(tmp_path: Path) -> None:
    """Gate 1 R1 P1-4 (CB-6): macOS fallback monitors live process malloc delta and rejects over-budget factor before gate."""
    def build(*_: Any) -> Any:
        return SimpleNamespace(allocation=np.full(72 * 1024**2, 1, dtype=np.uint8))

    def gate(factors: list[Any]) -> list[Any]:
        return [SimpleNamespace(ok=False, failure_reason="reached_gate") for _ in factors]

    result = run_local_mp_batch(
        [FactorBatchTask("alpha", "1d", "pool")], run_id="mac_budget",
        store=MarketFactorValueStore(tmp_path / "store", write_owner="probe"),
        factor_factory=build, verify_batch_fn=gate,
        config=LocalMpBatchConfig(max_workers=1, worker_memory_limit_mb=64),
    )
    assert not result.ok
    assert any(
        e["factor_id"] == "alpha" and ("memory" in e["error"].lower() or "allocate" in e["error"].lower())
        for e in result.errors
    )


def test_g2b_r2_stage_budget_rejection_cannot_be_published(
    tmp_path: Path,
    shared_market_db: tuple[Path, SessionCalendar, list[str], str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gate 1 R2 P1-5 (CB-6/I6): post-stage budget rejection removes the staged attempt so recovery publish cannot commit it."""
    from backtest_and_analysis import _local_mp_worker as worker

    db, cal, stocks, start, end = shared_market_db
    store = MarketFactorValueStore(tmp_path / "store", write_owner="probe")
    payload = dict(
        start_date=start, end_date=end, stocks=stocks,
        cache_dir=str(tmp_path / "cache"), window=2, scale=1.0, preverified=True,
    )
    samples = iter([0, 0, 0, 72 * 1024**2, 0])
    monkeypatch.setattr(worker, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(worker, "_read_darwin_malloc_in_use_bytes", lambda: next(samples, 0))
    result = run_local_mp_batch(
        [FactorBatchTask("alpha", "1d", "pool", payload)], run_id="mac_stage",
        store=store, factor_factory=_spawn_factor_factory, duckdb_path=db, calendar=cal,
        config=LocalMpBatchConfig(max_workers=1, worker_memory_limit_mb=64, verify_causality=False),
    )
    assert result.publish_result is None
    assert any("memory delta" in e["error"] for e in result.errors)
    with pytest.raises(AttemptPublishError):
        store.publish_isolated_attempts("mac_stage", calendar=cal)
    assert store.verify_store()["batch_count"] == 0


# ---------------------------------------------------------------------------
# NERE-3765 (Improvement B): C1..C7 default batch causal gate, anti-shattering
# homogeneous sharding, and bounded LPT duration-aware scheduling (I1/I2/I4/I7)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("frequency", ["1d", "5min"])
def test_nere3765_c1_default_batch_causal_gate_shared_reads_and_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _native_cn_equity_bar_db: tuple[Path, list[str]],
    frequency: str,
) -> None:
    """C1 (I1/I2): verify_batch_fn=None invokes batch_verify_factor_causality with 1 raw bar read and matches solo parity."""
    from backtest_and_analysis.evaluation import batch_causal_gate as bcg_mod
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.market_factor.bridge import save_factor_values

    db_path, all_days = _native_cn_equity_bar_db
    days = all_days[:5]
    insts = ["000001.XSHE", "000002.XSHE"]
    gate_kw = {"n_truncations": 1, "n_pit_samples": 1, "seed": 42, "use_cache": False}
    specs = [("b_f1", 2, 1.0), ("b_f2", 3, -0.5)] if frequency == "1d" else [("b_5m_1", 2, 1.0), ("b_5m_2", 3, -0.5)]

    def _build_factor(slot: Any, fid: str, w: int, wt: float, cache_dir: str) -> FactorBase:
        if frequency == "1d":
            return _SyntheticBar1dRatioFactor(
                None, fid, days[0], days[-1], stock_pool=insts, slot=slot,
                data_frequency="1d", analysis_mode="cross_sectional",
                cache_dir=cache_dir, window=w, weight=wt,
            )
        return _SyntheticTwoStage5MinFactor(
            None, fid, days[0], days[-1], stock_pool=insts, slot=slot,
            data_frequency="5min", output_frequency="1d", analysis_mode="cross_sectional",
            cache_dir=cache_dir, chunk_sessions=len(days), window_days=w, weight=wt,
        )

    # Solo reference using verify_factor_causality one by one.
    ref_store = MarketFactorValueStore(tmp_path / f"ref_{frequency}", write_owner=f"c1-ref-{frequency}")
    with open_worker_readonly_duckdb(db_path, memory_limit_mb=256) as conn:
        ref_slot = build_cn_equity_bars(conn, frequency=frequency)
        for fid, w, wt in specs:
            fac = _build_factor(ref_slot, fid, w, wt, str(tmp_path / f"ref_cache_{frequency}"))
            try:
                gres = verify_factor_causality(fac, **gate_kw)
                assert gres.ok and gres.causal_passed
                save_factor_values(fac, ref_store, factor_values=fac.get_factor_values(), factor_id=fid)
            finally:
                fac.close()

    # Default run_local_mp_batch(..., verify_batch_fn=None) path.
    batch_calls: list[int] = []
    orig_batch_verify = bcg_mod.batch_verify_factor_causality

    def _spy_batch_verify(factors: Any, **kwargs: Any) -> Any:
        batch_calls.append(len(factors))
        return orig_batch_verify(factors, **kwargs)

    monkeypatch.setattr(bcg_mod, "batch_verify_factor_causality", _spy_batch_verify)

    read_state: dict[str, Any] = {"slot": None, "raw_reads": 0}

    def _factory(task: FactorBatchTask, conn: Any) -> FactorBase:
        if read_state["slot"] is None:
            slot = build_cn_equity_bars(conn, frequency=frequency)
            orig_raw = slot.bar_feed.read_raw_signal_bars

            def _counted_raw(*args: Any, **kwargs: Any) -> Any:
                read_state["raw_reads"] += 1
                return orig_raw(*args, **kwargs)

            slot.bar_feed.read_raw_signal_bars = _counted_raw  # type: ignore[method-assign]
            read_state["slot"] = slot
        p = task.payload
        return _build_factor(read_state["slot"], task.factor_id, p["w"], p["wt"], p["cache_dir"])

    tasks = [
        FactorBatchTask(fid, frequency, f"cn_eq_{frequency}", {"w": w, "wt": wt, "cache_dir": str(tmp_path / f"bat_cache_{frequency}")})
        for fid, w, wt in specs
    ]
    bat_store = MarketFactorValueStore(tmp_path / f"bat_{frequency}", write_owner=f"c1-bat-{frequency}")
    cfg = LocalMpBatchConfig(max_workers=1, worker_memory_limit_mb=256, verify_causality=True, causal_gate_kwargs=gate_kw)
    res = run_local_mp_batch(
        tasks, store=bat_store, run_id=f"c1_{frequency}", factor_factory=_factory,
        config=cfg, duckdb_path=db_path, verify_batch_fn=None,
    )
    assert res.ok is True, res.errors
    assert batch_calls == [len(specs)]
    assert read_state["raw_reads"] == 1
    assert bat_store.verify_store()["ok"] is True

    keys = ["factor_id", "instrument_id", "session_id", "timestamp_utc"]
    got_df = bat_store.read_factor_values().sort_values(keys).reset_index(drop=True)
    ref_df = ref_store.read_factor_values().sort_values(keys).reset_index(drop=True)
    _assert_bitwise_fp64_parity(got_df, ref_df, keys)


def test_nere3765_c2_default_batch_gate_rejects_lookahead_zero_degradation(
    tmp_path: Path,
    _native_cn_equity_bar_db: tuple[Path, list[str]],
) -> None:
    """C2 (I1): verify_batch_fn=None publishes healthy factor and rejects shift(-1) look-ahead factor at stage='causal_gate'."""
    from slots.cn_equity_bars import build_cn_equity_bars

    db_path, all_days = _native_cn_equity_bar_db
    days = all_days[:5]
    insts = ["000001.XSHE", "000002.XSHE"]
    slot_box: list[Any] = []

    def _factory(task: FactorBatchTask, conn: Any) -> FactorBase:
        if not slot_box:
            slot_box.append(build_cn_equity_bars(conn, frequency="1d"))
        cls = _SyntheticBar1dLookaheadFactor if task.payload["cheat"] else _SyntheticBar1dRatioFactor
        return cls(
            None, task.factor_id, days[0], days[-1], stock_pool=insts, slot=slot_box[0],
            data_frequency="1d", analysis_mode="cross_sectional", cache_dir=str(tmp_path / "cache"),
        )

    tasks = [
        FactorBatchTask("healthy_1d", "1d", "cn_eq", {"cheat": False}),
        FactorBatchTask("cheat_lookahead", "1d", "cn_eq", {"cheat": True}),
    ]
    store = MarketFactorValueStore(tmp_path / "store", write_owner="c2-i1")
    cfg = LocalMpBatchConfig(
        max_workers=1, worker_memory_limit_mb=256, verify_causality=True,
        causal_gate_kwargs={"n_truncations": 1, "n_pit_samples": 1, "seed": 42, "use_cache": False},
    )
    res = run_local_mp_batch(
        tasks, store=store, run_id="c2_i1", factor_factory=_factory,
        config=cfg, duckdb_path=db_path, verify_batch_fn=None,
    )
    assert res.ok is False
    assert len(res.errors) == 1
    assert res.errors[0]["factor_id"] == "cheat_lookahead"
    assert res.errors[0]["stage"] == "causal_gate"
    assert res.errors[0]["error"]
    assert store.verify_store()["ok"] is True
    published = store.read_factor_values()
    assert set(published["factor_id"].unique()) == {"healthy_1d"}
    assert published["factor_value"].notna().any()


def test_nere3765_c3_c5_anti_shattering_and_single_group_parallelism() -> None:
    """C3 & C5: multi-group homogeneous tasks stay batched without shattering; single 2-task group still splits across 2 workers."""
    # C3: 2 homogeneous groups x 3 factors, max_workers=2, batch_size=10 -> exactly 2 shards of 3.
    tasks_c3 = [
        *[FactorBatchTask(f"ga_{i}", "1d", "pool_a") for i in range(3)],
        *[FactorBatchTask(f"gb_{i}", "1d", "pool_b") for i in range(3)],
    ]
    shards_c3 = route_factor_shards(tasks_c3, max_workers=2, batch_size=10)
    assert len(shards_c3) == 2
    assert [len(s) for s in shards_c3] == [3, 3]
    assert {tuple(t.pool_key for _, t in s) for s in shards_c3} == {("pool_a",) * 3, ("pool_b",) * 3}

    # Anti-shattering on mild imbalance (3 vs 2 equal-weight tasks) and single-dominant outlier ([100, 1, 1] vs [1, 1]).
    mild_tasks = [
        *[FactorBatchTask(f"ma_{i}", "1d", "pool_a") for i in range(3)],
        *[FactorBatchTask(f"mb_{i}", "1d", "pool_b") for i in range(2)],
    ]
    assert [len(s) for s in route_factor_shards(mild_tasks, max_workers=2, batch_size=10)] == [3, 2]

    outlier_tasks = [
        FactorBatchTask("oa_0", "1d", "pool_a", estimated_duration_s=100.0),
        FactorBatchTask("oa_1", "1d", "pool_a", estimated_duration_s=1.0),
        FactorBatchTask("oa_2", "1d", "pool_a", estimated_duration_s=1.0),
        FactorBatchTask("ob_0", "1d", "pool_b", estimated_duration_s=1.0),
        FactorBatchTask("ob_1", "1d", "pool_b", estimated_duration_s=1.0),
    ]
    assert [len(s) for s in route_factor_shards(outlier_tasks, max_workers=2, batch_size=10)] == [3, 2]

    # C5: single homogeneous group of 2 tasks with max_workers=2, batch_size=10 -> 2 shards (parallelism preserved).
    tasks_c5 = [FactorBatchTask("s_1", "1d", "pool_cn"), FactorBatchTask("s_2", "1d", "pool_cn")]
    shards_c5 = route_factor_shards(tasks_c5, max_workers=2, batch_size=10)
    assert len(shards_c5) == 2
    assert [len(s) for s in shards_c5] == [1, 1]


def test_nere3765_c4_homogeneous_revision_and_adjustment_isolation() -> None:
    """C4: identical (frequency, pool_key) with different data_revision or adjustment_key never share a shard."""
    tasks = [
        FactorBatchTask("r1_pit_a", "1d", "pool_cn", data_revision="rev_1", adjustment_key="pit"),
        FactorBatchTask("r1_pit_b", "1d", "pool_cn", data_revision="rev_1", adjustment_key="pit"),
        FactorBatchTask("r2_pit_a", "1d", "pool_cn", data_revision="rev_2", adjustment_key="pit"),
        FactorBatchTask("r1_raw_a", "1d", "pool_cn", data_revision="rev_1", adjustment_key="raw"),
        FactorBatchTask("none_a", "1d", "pool_cn"),
    ]
    shards = route_factor_shards(tasks, max_workers=2, batch_size=10)
    assert len(shards) == 4
    shard_sigs = [{(t.frequency, t.pool_key, t.data_revision or "", t.adjustment_key or "") for _, t in s} for s in shards]
    assert all(len(sig) == 1 for sig in shard_sigs)
    assert len({next(iter(sig)) for sig in shard_sigs}) == 4
    assert [len(s) for s in shards][0] == 2


@pytest.mark.parametrize(
    ("bad_kwargs", "match"),
    [
        ({"data_revision": ""}, "data_revision"),
        ({"data_revision": "   "}, "data_revision"),
        ({"data_revision": 123}, "data_revision"),
        ({"adjustment_key": ""}, "adjustment_key"),
        ({"adjustment_key": "\t\n"}, "adjustment_key"),
        ({"adjustment_key": 456}, "adjustment_key"),
        ({"estimated_duration_s": 0}, "estimated_duration_s"),
        ({"estimated_duration_s": -1.0}, "estimated_duration_s"),
        ({"estimated_duration_s": float("nan")}, "estimated_duration_s"),
        ({"estimated_duration_s": float("inf")}, "estimated_duration_s"),
        ({"estimated_duration_s": float("-inf")}, "estimated_duration_s"),
        ({"estimated_duration_s": True}, "estimated_duration_s"),
        ({"estimated_duration_s": False}, "estimated_duration_s"),
        ({"estimated_duration_s": "2.0"}, "estimated_duration_s"),
    ],
)
def test_nere3765_c4_c6_task_field_validation_fail_closed(bad_kwargs: dict[str, Any], match: str) -> None:
    """C4 & C6: invalid data_revision, adjustment_key, or estimated_duration_s fail closed with ValueError."""
    with pytest.raises(ValueError, match=match):
        FactorBatchTask("valid_fid", "1d", "pool_cn", **bad_kwargs)


def test_nere3765_c6_lpt_balanced_packing_dispatch_order_and_duration_hints() -> None:
    """C6: bounded LPT packs uneven weights better than sequential slicing, dispatches descending deterministically, and honors duration_hints."""
    # Single group uneven weights: [100, 90, 20, 15, 10, 5], batch_size=4, max_workers=2.
    raw_weights = [100.0, 90.0, 20.0, 15.0, 10.0, 5.0]
    tasks = [
        FactorBatchTask(f"w_{i}", "1d", "pool_cn", estimated_duration_s=w)
        for i, w in enumerate(raw_weights)
    ]
    shards_a = route_factor_shards(tasks, max_workers=2, batch_size=4)
    shards_b = route_factor_shards(tasks, max_workers=2, batch_size=4)
    assert shards_a == shards_b
    assert len(shards_a) == 2
    assert all(len(s) <= 4 for s in shards_a)
    shard_totals = [sum(float(t.estimated_duration_s or 1.0) for _, t in s) for s in shards_a]
    seq_max = max(sum(raw_weights[:3]), sum(raw_weights[3:]))
    assert shard_totals == [120.0, 120.0]
    assert max(shard_totals) < seq_max

    # Cross-group heavy/light mix: heavy group splits cleanly to cut makespan; output shards strictly weight-descending.
    mixed = [
        *[FactorBatchTask(f"light_{i}", "1d", "pool_light", estimated_duration_s=10.0) for i in range(2)],
        *[FactorBatchTask(f"heavy_{i}", "1d", "pool_heavy", estimated_duration_s=100.0) for i in range(4)],
    ]
    mixed_shards = route_factor_shards(mixed, max_workers=2, batch_size=10)
    mixed_totals = [sum(float(t.estimated_duration_s or 1.0) for _, t in s) for s in mixed_shards]
    assert mixed_totals == [200.0, 200.0, 20.0]
    assert mixed_totals == sorted(mixed_totals, reverse=True)

    # duration_hints overrides task.estimated_duration_s and controls dispatch order.
    override_tasks = [
        FactorBatchTask("slow_default", "1d", "pool_a", estimated_duration_s=100.0),
        FactorBatchTask("fast_default", "1d", "pool_b", estimated_duration_s=5.0),
    ]
    overridden = route_factor_shards(
        override_tasks, max_workers=2, batch_size=10,
        duration_hints={"slow_default": 2.0, "fast_default": 50.0},
    )
    assert [[t.factor_id for _, t in s] for s in overridden] == [["fast_default"], ["slow_default"]]


@pytest.mark.parametrize("bad_weight", [0, -1, -0.5, float("nan"), float("inf"), float("-inf"), True, False, None, "3.0"])
def test_nere3765_c6_invalid_duration_hints_fail_closed(bad_weight: Any) -> None:
    """C6: non-finite, <=0, bool, or non-numeric duration_hints fail closed with ValueError."""
    tasks = [FactorBatchTask("f_a", "1d", "pool_cn")]
    with pytest.raises(ValueError, match="duration_hints"):
        route_factor_shards(tasks, max_workers=2, batch_size=4, duration_hints={"f_a": bad_weight})


@pytest.mark.parametrize("mode", ["1w", "2w", "i7_scaled_1w"])
def test_nere3765_c7_kwargs_passthrough_and_i4_i7_1w_vs_2w_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _native_cn_equity_bar_db: tuple[Path, list[str]],
    _f1_1_reference_values: tuple[list[str], list[str], dict[str, list[str]], list[tuple[str, int, float]], pd.DataFrame],
    mode: str,
) -> None:
    """C7 (I4/I7): explicit batch_size/max_entries/seed kwargs pass cleanly without TypeError; 1w, 2w, and scaled (P*k, V/k) match."""
    import shutil
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.data_revision import advance_revision

    src_db, _ = _native_cn_equity_bar_db
    days, insts, pools, specs, ref_df = _f1_1_reference_values

    if mode == "2w":
        class _InlinePool:
            def __init__(self, *, max_workers: int, mp_context: Any, initializer: Any, initargs: tuple[Any, ...]) -> None:
                self.max_workers = max_workers
                initializer(*initargs)

            def __enter__(self) -> _InlinePool:
                return self

            def __exit__(self, *args: Any) -> bool:
                return False

            def submit(self, fn: Any, *args: Any, **kwargs: Any) -> concurrent.futures.Future[Any]:
                fut: concurrent.futures.Future[Any] = concurrent.futures.Future()
                try:
                    fut.set_result(fn(*args, **kwargs))
                except BaseException as exc:
                    fut.set_exception(exc)
                return fut

        monkeypatch.setattr(local_mp_batch_mod.concurrent.futures, "ProcessPoolExecutor", _InlinePool)

    db = src_db
    if mode == "i7_scaled_1w":
        db = tmp_path / "scaled_c7.duckdb"
        scale_k = 3.7
        shutil.copy2(src_db, db)
        with duckdb.connect(str(db)) as conn:
            conn.execute(
                "UPDATE main.market_bars_1d SET open = open * ?, high = high * ?, low = low * ?, close = close * ?, volume = volume / ?",
                [scale_k, scale_k, scale_k, scale_k, scale_k],
            )
            conn.execute(
                "UPDATE main.equity_daily_limits_and_halt SET pre_close = pre_close * ?, high_limit = high_limit * ?, low_limit = low_limit * ?",
                [scale_k, scale_k, scale_k],
            )
            advance_revision(conn)

    slots_by_conn: dict[int, Any] = {}

    def _factory(task: FactorBatchTask, conn: Any) -> FactorBase:
        slot = slots_by_conn.get(id(conn))
        if slot is None:
            slot = build_cn_equity_bars(conn, frequency="1d")
            slots_by_conn[id(conn)] = slot
        p = task.payload
        return _SyntheticBar1dRatioFactor(
            None, task.factor_id, days[0], days[-1], stock_pool=insts, slot=slot,
            data_frequency="1d", analysis_mode="cross_sectional",
            cache_dir=str(tmp_path / f"cache_{mode}"), window=p["w"], weight=p["wt"],
            use_dynamic_pool=True, stock_pools_by_period=pools, dynamic_pool_mode="both",
        )

    workers = 2 if mode == "2w" else 1
    tasks = [
        FactorBatchTask(fid, "1d", "cn_eq_dyn", {"w": w, "wt": wt}, data_revision="rev_a", adjustment_key="pit")
        for fid, w, wt in specs
    ]
    store = MarketFactorValueStore(tmp_path / f"store_{mode}", write_owner=f"c7-{mode}")
    cfg = LocalMpBatchConfig(
        max_workers=workers, worker_memory_limit_mb=256, verify_causality=True,
        causal_gate_kwargs={
            "batch_size": 2, "max_entries": 2, "n_truncations": 1, "n_pit_samples": 1, "seed": 42, "use_cache": False,
        },
    )
    res = run_local_mp_batch(
        tasks, store=store, run_id=f"c7_{mode}", factor_factory=_factory,
        config=cfg, duckdb_path=db, verify_batch_fn=None,
        duration_hints={specs[0][0]: 12.0, specs[1][0]: 4.0},
    )
    assert res.ok is True, res.errors
    assert store.verify_store()["ok"] is True
    assert len(res.worker_reports) == workers

    keys = ["factor_id", "instrument_id", "session_id", "timestamp_utc"]
    got_df = store.read_factor_values().sort_values(keys).reset_index(drop=True)
    if mode == "i7_scaled_1w":
        assert got_df[keys].equals(ref_df[keys])
        v_got, v_ref = got_df["factor_value"].to_numpy(), ref_df["factor_value"].to_numpy()
        assert np.array_equal(np.isnan(v_got), np.isnan(v_ref))
        finite = ~np.isnan(v_ref)
        assert finite.any()
        np.testing.assert_allclose(v_got[finite], v_ref[finite], rtol=1e-7, atol=1e-9)
    else:
        _assert_bitwise_fp64_parity(got_df, ref_df, keys)


def test_nere3765_c1_equivalent_native_slots_reuse_and_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _native_cn_equity_bar_db: tuple[Path, list[str]],
) -> None:
    """NERE-3765 R1 P1-1: fresh equivalent native slots on same connection reuse bar_feed/universe (1 read); distinct sources stay isolated."""
    from backtest_and_analysis import _local_mp_worker as wmod
    from backtest_and_analysis.evaluation import batch_causal_gate as gate
    from slots.cn_equity_bars import CnEquityBarFeed, build_cn_equity_bars

    db, days = _native_cn_equity_bar_db
    reads: list[Any] = []
    read, verify = CnEquityBarFeed.read_raw_signal_bars, gate.batch_verify_factor_causality

    def counted(feed: Any, *args: Any, **kwargs: Any) -> Any:
        reads.append(feed)
        return read(feed, *args, **kwargs)

    def checked(factors: Any, **kwargs: Any) -> Any:
        result = verify(factors, **kwargs)
        assert len(reads) == 1
        assert result.batches == 1 and result.stats["hits"] >= 1
        return result

    monkeypatch.setattr(CnEquityBarFeed, "read_raw_signal_bars", counted)
    monkeypatch.setattr(gate, "batch_verify_factor_causality", checked)
    payload = dict(
        start_date=days[0], end_date=days[4], stocks=["000001.XSHE", "000002.XSHE"],
        cache_dir=str(tmp_path / "cache"), parent_pid=os.getpid(),
    )
    tasks = [
        FactorBatchTask(fid, "1d", "cn", payload, data_revision="r1", adjustment_key="pit")
        for fid in ("a0", "a1")
    ]
    config = LocalMpBatchConfig(
        max_workers=1,
        causal_gate_kwargs=dict(n_truncations=1, n_pit_samples=1, seed=42, use_cache=False),
    )
    assert run_local_mp_batch(
        tasks, run_id="c1_native", duckdb_path=db, config=config,
        store=MarketFactorValueStore(tmp_path / "store"), factor_factory=_bar_1d_dynamic_pit_factory,
    ).ok

    # Cross-source isolation: different adjustment or different DuckDB connection must never coalesce.
    with open_worker_readonly_duckdb(db, memory_limit_mb=256) as conn_a, open_worker_readonly_duckdb(db, memory_limit_mb=256) as conn_b:
        slot_pit = build_cn_equity_bars(conn_a, frequency="1d", adjustment="dynamic_pit")
        slot_none = build_cn_equity_bars(conn_a, frequency="1d", adjustment="none")
        slot_other_conn = build_cn_equity_bars(conn_b, frequency="1d", adjustment="dynamic_pit")
        cache: dict[tuple[Any, ...], tuple[Any, Any, Any]] = {}
        f_pit = SimpleNamespace(slot=slot_pit)
        f_none = SimpleNamespace(slot=slot_none)
        f_other = SimpleNamespace(slot=slot_other_conn)
        t_ref = FactorBatchTask("iso_ref", "1d", "cn", data_revision="r1", adjustment_key="pit")
        wmod._canonicalize_native_slot_source(f_pit, t_ref, cache)
        wmod._canonicalize_native_slot_source(f_none, t_ref, cache)
        wmod._canonicalize_native_slot_source(f_other, t_ref, cache)
        assert f_none.slot.bar_feed is not f_pit.slot.bar_feed
        assert f_other.slot.bar_feed is not f_pit.slot.bar_feed
        from dataclasses import replace
        mismatch = replace(slot_pit, calendar=slot_other_conn.calendar)
        assert wmod._native_slot_source_key(mismatch, t_ref) is None


@pytest.mark.slow
def test_nere3765_c7_default_gate_spawn(
    tmp_path: Path,
    _native_cn_equity_bar_db: tuple[Path, list[str]],
    _f1_1_reference_values: tuple[list[str], list[str], dict[str, list[str]], list[tuple[str, int, float]], pd.DataFrame],
) -> None:
    """NERE-3765 R1 P1-2: real 2w spawn with verify_batch_fn=None and explicit causal_gate_kwargs matches reference FP64 bits."""
    db, _ = _native_cn_equity_bar_db
    days, stocks, pools, specs, ref = _f1_1_reference_values
    payload = dict(
        start_date=days[0], end_date=days[-1], stocks=stocks,
        stock_pools_by_period=pools, cache_dir=str(tmp_path / "cache"), parent_pid=os.getpid(),
    )
    tasks = [
        FactorBatchTask(fid, "1d", "cn", dict(payload, window=w, weight=wt), data_revision="r1", adjustment_key="pit")
        for fid, w, wt in specs
    ]
    store = MarketFactorValueStore(tmp_path / "store")
    config = LocalMpBatchConfig(
        max_workers=2, worker_memory_limit_mb=256,
        causal_gate_kwargs=dict(batch_size=2, max_entries=2, seed=42, n_truncations=1, n_pit_samples=1, use_cache=False),
    )
    result = run_local_mp_batch(
        tasks, run_id="c7_spawn", store=store, config=config, duckdb_path=db,
        factor_factory=_bar_1d_dynamic_pit_factory, verify_batch_fn=None,
    )
    assert result.ok, result.errors
    assert len(result.worker_reports) == 2
    assert all(report.worker_pid != os.getpid() for report in result.worker_reports)
    keys = ["factor_id", "instrument_id", "session_id", "timestamp_utc"]
    _assert_bitwise_fp64_parity(store.read_factor_values().sort_values(keys).reset_index(drop=True), ref, keys)


@pytest.mark.parametrize("count", [1, 3])
def test_nere3765_default_gate_rejects_result_count_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    count: int,
) -> None:
    """NERE-3765 R1 P1-3: default batch gate enforces explicit kwargs precedence and rejects mismatched result counts."""
    from backtest_and_analysis.evaluation import batch_causal_gate as gate

    kwargs = dict(batch_size=2, max_entries=3, seed=137)

    def verify(factors: Any, **received: Any) -> Any:
        from backtest_and_analysis._local_mp_worker import _TASK_RUNTIME_ERRORS
        assert received.pop("_isolate_errors") == _TASK_RUNTIME_ERRORS
        assert len(factors) == 2 and received == kwargs
        return SimpleNamespace(results=[SimpleNamespace(ok=True, causal_passed=True)] * count)

    monkeypatch.setattr(gate, "batch_verify_factor_causality", verify)
    result = run_local_mp_batch(
        [FactorBatchTask(fid, "1d", "cn") for fid in ("a0", "a1")],
        run_id="bad_count", store=MarketFactorValueStore(tmp_path / "store"),
        factor_factory=lambda task, conn: object(),
        config=LocalMpBatchConfig(max_workers=1, batch_size=10, causal_gate_kwargs=kwargs),
    )
    assert result.publish_result is None
    assert {e["factor_id"] for e in result.errors} == {"a0", "a1"}
    assert all(f"returned {count} results for 2 factors" in e["error"] for e in result.errors)


def test_nere3765_r2_jq_batch_keeps_distinct_index_tables(tmp_path: Path) -> None:
    """NERE-3765 R2 P1: JoinQuant slots with distinct DynamicStockPoolManager index tables stay isolated."""
    from market_db_samples import declare_market_db
    from slots.jq_ashare_local import build_jq_ashare_local
    from utils.dynamic_stock_pool import DynamicStockPoolManager

    db, index = tmp_path / "pools.duckdb", "000300.XSHG"
    pairs = [("pool_a", "000001.XSHE"), ("pool_b", "000002.XSHE")]
    with duckdb.connect(str(db)) as conn:
        declare_market_db(conn, "cn_equity")
        for table, stock in pairs:
            conn.execute(f"CREATE TABLE {table} (index_code VARCHAR, date DATE, stock_code VARCHAR)")
            conn.execute(f"INSERT INTO {table} VALUES (?, DATE '2026-01-05', ?)", [index, stock])

    def factory(task: FactorBatchTask, conn: Any) -> Any:
        slot = build_jq_ashare_local(conn, start="2026-01-05", end="2026-01-06")
        slot.universe.manager = DynamicStockPoolManager(conn, index_constituents_table=task.factor_id, data_bindings={})
        return SimpleNamespace(slot=slot)

    observed: list[list[str]] = []

    def verify(factors: list[Any], **kwargs: Any) -> list[Any]:
        as_of = pd.Timestamp("2026-01-05T08:00:00Z")
        observed.extend(f.slot.universe.resolve_universe(index, as_of_utc=as_of) for f in factors)
        return [SimpleNamespace(ok=False) for _ in factors]

    run_local_mp_batch(
        [FactorBatchTask(table, "1d", "same") for table, _ in pairs],
        store=MarketFactorValueStore(tmp_path / "store"), run_id="jq_pool_sources",
        config=LocalMpBatchConfig(max_workers=1), duckdb_path=db,
        factor_factory=factory, verify_batch_fn=verify,
    )
    assert observed == [[stock] for _, stock in pairs]


def test_nere3765_5m_fresh_native_slots_share_calendar_and_lockstep(
    tmp_path, monkeypatch, _native_cn_equity_bar_db,
):
    from backtest_and_analysis.evaluation import batch_causal_gate as gate
    from slots.cn_equity_bars import CnEquityBarFeed, build_cn_equity_bars

    db, days = _native_cn_equity_bar_db
    reads, stats = [], {}
    read, verify = CnEquityBarFeed.read_raw_signal_bars, gate.batch_verify_factor_causality

    def counted(feed, *args, **kwargs):
        reads.append(feed)
        return read(feed, *args, **kwargs)

    def checked(factors, **kwargs):
        result = verify(factors, **kwargs)
        stats.update(result.stats)
        assert factors[1].slot.calendar is factors[0].slot.calendar is factors[1].slot.bar_feed.calendar
        return result

    monkeypatch.setattr(CnEquityBarFeed, "read_raw_signal_bars", counted)
    monkeypatch.setattr(gate, "batch_verify_factor_causality", checked)

    def build(task, conn):
        return _SyntheticTwoStage5MinFactor(
            None, task.factor_id, days[0], days[5], stock_pool=["000001.XSHE", "000002.XSHE"],
            slot=build_cn_equity_bars(conn, frequency="5min"), data_frequency="5min", output_frequency="1d",
            analysis_mode="cross_sectional", cache_dir=str(tmp_path / "c"), chunk_sessions=2, window_days=task.payload,
        )

    tasks = [FactorBatchTask(f"m{w}", "5min", "cn", w, data_revision="r1", adjustment_key="pit") for w in (2, 3)]
    cfg = LocalMpBatchConfig(max_workers=1, causal_gate_kwargs=dict(seed=42, n_truncations=1, n_pit_samples=2, use_cache=False))
    res = run_local_mp_batch(
        tasks, store=MarketFactorValueStore(tmp_path / "s"), run_id="m5_cal",
        factor_factory=build, config=cfg, duckdb_path=db, verify_batch_fn=None,
    )
    assert res.ok, res.errors
    assert (stats["hits"], stats["baseline_hits"], stats["evictions"], len(reads)) == (3, 3, 0, 3)


@pytest.mark.parametrize("mixed", [False, True])
def test_default_worker_accepts_local_pandas_write(tmp_path, _native_cn_equity_bar_db, mixed, monkeypatch):
    from backtest_and_analysis.evaluation import causal_gate
    from slots.cn_equity_bars import build_cn_equity_bars
    from utils.contracts.factor_contract import FactorContract

    db, days = _native_cn_equity_bar_db
    stocks = ["000001.XSHE", "000002.XSHE", "600000.XSHG"]
    pools = {days[0]: stocks, days[2]: stocks[::2], days[5]: stocks}

    class Ratio(FactorBase):
        DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
        CAUSAL_VECTORIZED = True
        FACTOR_CONTRACT = FactorContract(price_scale_invariant=True, required_fields=("open", "close"))

        def calculate_factor(self, data):
            if self.factor_name == "broken":
                raise RuntimeError("factor failed")
            if self.factor_name in ("same_cell", "future") and len(data):
                col = data.columns.get_loc("close")
                data.iloc[0, col] = data.iloc[0, col]
            values = data.close / data.open - 1
            if self.factor_name == "future":
                values = values.groupby(data.instrument_id).shift(-1)
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=values)

    def build(task, conn):
        return Ratio(
            None, task.factor_id, days[0], days[-1], slot=build_cn_equity_bars(conn, frequency="1d"),
            analysis_mode="cross_sectional", use_dynamic_pool=True, stock_pools_by_period=pools, dynamic_pool_mode="raw",
        )

    names = ("future", "broken", "healthy") if mixed else ("healthy", "same_cell")
    tasks = [FactorBatchTask(fid, "1d", "same_pool") for fid in names]
    gkw = dict(seed=17, n_truncations=2, n_pit_samples=2, use_cache=False)
    retries = []
    verify = causal_gate.verify_factor_causality

    def checked(factor, **kwargs):
        assert causal_gate.get_active_batch_causal_gate_context() is None
        assert kwargs == {**gkw, "causal_gate_window_years": "full"}
        retries.append(factor.factor_name)
        gate = verify(factor, **kwargs)
        assert gate.gate_window_years == "full"
        return gate

    monkeypatch.setattr(causal_gate, "verify_factor_causality", checked)
    cfg = LocalMpBatchConfig(max_workers=1, batch_size=4, worker_memory_limit_mb=1024,
                             causal_gate_window_years="full", causal_gate_kwargs=gkw)
    store = MarketFactorValueStore(tmp_path / "store")
    result = run_local_mp_batch(tasks, store=store, run_id="run", factor_factory=build, config=cfg, duckdb_path=db)
    assert result.ok is not mixed and result.publish_result is not None, result.errors
    assert retries == ["future" if mixed else "same_cell"]
    if mixed:
        errors = {e["factor_id"]: e["error"] for e in result.errors}
        assert set(errors) == {"future", "broken"} and errors["broken"] == "factor failed"
        assert errors["future"].startswith("lookahead_"), errors
        assert all(e["stage"] == "causal_gate" for e in result.errors)
    assert set(store.read_factor_values()["factor_id"]) == ({"healthy"} if mixed else set(names))


def test_default_worker_isolates_lockstep_errors(tmp_path, _native_cn_equity_bar_db):
    from backtest_and_analysis.evaluation.batch_causal_gate import get_active_batch_causal_gate_context
    from slots.cn_equity_bars import build_cn_equity_bars

    db, days = _native_cn_equity_bar_db
    calls = set()

    class TwoStage(_SyntheticTwoStage5MinFactor):
        def reduce_intraday_session(self, bar_chunk):
            ctx = get_active_batch_causal_gate_context()
            calls.add((self.factor_name, ctx is not None))
            if self.factor_name == "broken":
                raise RuntimeError("chunk failed")
            if self.factor_name == "writer" and ctx is not None:
                frame = ctx.get_or_build_probe_frame("scratch", lambda: bar_chunk[["close"]])
                frame.iloc[0, 0] = frame.iloc[0, 0]
            return super().reduce_intraday_session(bar_chunk)

    def build(task, conn):
        return TwoStage(
            None, task.factor_id, days[0], days[3], stock_pool=["000001.XSHE", "000002.XSHE"],
            slot=build_cn_equity_bars(conn, frequency="5min"), data_frequency="5min", output_frequency="1d",
            analysis_mode="cross_sectional", chunk_sessions=2,
        )

    tasks = [FactorBatchTask(fid, "5min", "cn") for fid in ("writer", "broken", "healthy")]
    cfg = LocalMpBatchConfig(max_workers=1, batch_size=3, causal_gate_kwargs=dict(n_truncations=1, n_pit_samples=1, use_cache=False))
    store = MarketFactorValueStore(tmp_path / "store")
    result = run_local_mp_batch(tasks, store=store, run_id="m5_errors", factor_factory=build, config=cfg, duckdb_path=db)
    assert [(e["factor_id"], e["stage"], e["error"]) for e in result.errors] == [("broken", "causal_gate", "chunk failed")]
    assert set(store.read_factor_values()["factor_id"]) == {"healthy", "writer"}
    assert ("writer", True) in calls and ("writer", False) in calls and ("healthy", True) in calls
