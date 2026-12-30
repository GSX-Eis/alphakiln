"""Spec-First tests (S3-1..S3-5) for local MP batch executor, attempts/ crash recovery, and atomic gate cache."""
from __future__ import annotations

import concurrent.futures
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pytest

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
from utils.session_calendar import SessionCalendar


class _SyntheticScaleFactor(FactorBase):
    """Top-level picklable daily factor for spawn multiprocessing tests."""

    CAUSAL_VECTORIZED = True

    def __init__(self, *args: Any, window: int = 2, scale: float = 1.0, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.window = int(window)
        self.scale = float(scale)

    def _get_cache_inputs(self) -> dict[str, Any]:
        return {"window": self.window, "scale": self.scale}

    def _get_raw_data_for_factor(self) -> pd.DataFrame:
        return self._fetch_raw_data(["close", "volume", "factor"], table_name="price_data_daily")

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        piv = data.pivot(index="date", columns="code", values="close").sort_index()
        return self.scale * (piv / piv.rolling(self.window, min_periods=1).mean() - 1.0)


def _make_synthetic_market_db(db_path: Path, *, perturb_future: bool = False) -> tuple[SessionCalendar, list[str], str, str]:
    """Create a 2-month (2024-01 + 2024-02) CN equity synthetic DuckDB with holiday/weekend gaps."""
    from market_db_samples import declare_market_db

    cal = SessionCalendar("XSHG", "2024-01-25", "2024-02-22", rth_reference_calendar="XSHG")
    sessions = [ts.strftime("%Y-%m-%d") for ts in cal.sessions()]
    stocks = ["000001.XSHE", "000002.XSHE", "600000.XSHG"]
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
    return cal, stocks, sessions[0], sessions[-1]


def _build_cross_month_batch(
    cal: SessionCalendar, *, factor_id: str, batch_id: str, value_offset: float = 0.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    grid = cal.bar_grid("1d")
    jan = grid.loc[grid["session_id"].str.startswith("2024-01")].iloc[:3]
    feb = grid.loc[grid["session_id"].str.startswith("2024-02")].iloc[:3]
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


def _spawn_factor_factory(task: FactorBatchTask, db_conn: Any) -> FactorBase:
    p = task.payload
    return _SyntheticScaleFactor(
        db_conn,
        task.factor_id,
        p["start_date"],
        p["end_date"],
        stock_pool=p["stocks"],
        pit_enabled=True,
        slot_execution_mode=p.get("slot_execution_mode", "auto"),
        cache_dir=p["cache_dir"],
        window=p["window"],
        scale=p["scale"],
    )


def _injected_verify_batch(factors: list[Any], **kwargs: Any) -> SimpleNamespace:
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    return SimpleNamespace(results=[verify_factor_causality(f, **kwargs) for f in factors])


def _crash_once_factor_factory(task: FactorBatchTask, db_conn: Any) -> FactorBase:
    marker = Path(task.payload["crash_marker"])
    if task.payload.get("crash_first") and not marker.exists():
        marker.write_text("crashed-once", encoding="utf-8")
        os._exit(9)
    if task.payload.get("crash_always"):
        os._exit(9)
    return _spawn_factor_factory(task, db_conn)


# ---------------------------------------------------------------------------
# S3-1: Hard-crash recovery (P1-6) + deterministic winner + idempotent retry
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("crash_mode", ["sigkill", "os_exit"])
def test_s3_1_publisher_hard_crash_recovery_and_idempotent_retry(tmp_path: Path, crash_mode: str) -> None:
    """S3-1 (I6): hard crash after shard 1 -> verify_store fails -> restart recovers -> retry idempotent."""
    cal = SessionCalendar("XSHG", "2024-01-25", "2024-02-08", rth_reference_calendar="XSHG")
    store = MarketFactorValueStore(tmp_path / "live_store", write_owner="pub-s3-1")
    attempts_root = tmp_path / "attempts"

    df_a, rec = _build_cross_month_batch(cal, factor_id="cross_month_alpha", batch_id="batch-worker-a", value_offset=0.0)
    df_b, _ = _build_cross_month_batch(cal, factor_id="cross_month_alpha", batch_id="batch-worker-b", value_offset=100.0)

    art_a = write_isolated_attempt(attempts_root, run_id="run_001", attempt_seq=1, worker_id="worker_a", df=df_a, identity_record=rec, calendar=cal)
    art_b = write_isolated_attempt(attempts_root, run_id="run_001", attempt_seq=2, worker_id="worker_b", df=df_b, identity_record=rec, calendar=cal)
    assert art_a.attempt_dir.name == "attempt_01_worker_a"
    assert art_b.attempt_dir.name == "attempt_02_worker_b"
    assert art_a.year_months == ("2024-01", "2024-02")

    kill_expr = (
        "os.kill(os.getpid(), signal.SIGKILL)"
        if (crash_mode == "sigkill" and hasattr(signal, "SIGKILL"))
        else "os._exit(9)"
    )
    crash_script = (
        "import os, signal, sys\n"
        "from pathlib import Path\n"
        "from utils.market_factor import AttemptPublisher, MarketFactorValueStore\n"
        "from utils.session_calendar import SessionCalendar\n"
        "cal = SessionCalendar('XSHG', '2024-01-25', '2024-02-08', rth_reference_calendar='XSHG')\n"
        "store = MarketFactorValueStore(sys.argv[1], write_owner='pub-s3-1')\n"
        "orig = os.replace\n"
        "def crash_on_first_shard(s, d):\n"
        "    orig(s, d)\n"
        f"    if Path(d).suffix == '.parquet': {kill_expr}\n"
        "os.replace = crash_on_first_shard\n"
        "AttemptPublisher(store, attempts_root=sys.argv[2], write_owner='pub-s3-1').publish_run('run_001', calendar=cal)\n"
    )
    proc = subprocess.run([sys.executable, "-c", crash_script, str(store.root), str(attempts_root)], check=False)
    assert proc.returncode != 0

    # (1) At crash instant: exact uncommitted_shards=1, staging_leftovers=1, batch_count=0, ok=False.
    crashed_rep = store.verify_store()
    assert crashed_rep["ok"] is False
    assert crashed_rep["batch_count"] == 0
    assert len(crashed_rep["uncommitted_shards"]) == 1
    assert len(crashed_rep["staging_leftovers"]) == 1

    # (2) Restart single publisher: pre-cleans owned leftovers, picks deterministic attempt_01_worker_a, commits 2 shards.
    pub = AttemptPublisher(store, attempts_root=attempts_root, write_owner="pub-s3-1")
    res_recover = pub.publish_run("run_001", calendar=cal)
    assert res_recover.cleaned_uncommitted >= 2
    assert res_recover.selected_attempts == {"cross_month_alpha": "attempt_01_worker_a"}
    assert res_recover.receipts["cross_month_alpha"].inserted == len(df_a)
    assert_publish_retry_recovery(store, expected_shards=2)

    committed = store.read_factor_values(factor_id="cross_month_alpha").sort_values(["instrument_id", "timestamp_utc"]).reset_index(drop=True)
    expected = df_a.sort_values(["instrument_id", "timestamp_utc"]).reset_index(drop=True)
    np.testing.assert_allclose(committed["factor_value"].to_numpy(), expected["factor_value"].to_numpy(), rtol=1e-7, atol=1e-9)

    # (3) Second retry is 100% idempotent.
    res_retry = pub.publish_run("run_001", calendar=cal)
    receipt_retry = res_retry.receipts["cross_month_alpha"]
    assert res_retry.cleaned_uncommitted == 0
    assert receipt_retry.inserted == 0
    assert receipt_retry.skipped == len(df_a)
    assert receipt_retry.shards_written == ()
    assert_publish_retry_recovery(store, expected_shards=2)


@pytest.fixture(scope="module")
def shared_market_db(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, SessionCalendar, list[str], str, str]:
    db_path = tmp_path_factory.mktemp("s3_market") / "market.duckdb"
    cal, stocks, start_date, end_date = _make_synthetic_market_db(db_path)
    return db_path, cal, stocks, start_date, end_date


# ---------------------------------------------------------------------------
# S3-2: Parallel (2w) vs Serial (1w) numerical parity (I1 / I2) + thread env
# ---------------------------------------------------------------------------
def test_s3_2_parallel_vs_serial_parity_and_thread_env(
    tmp_path: Path, shared_market_db: tuple[Path, SessionCalendar, list[str], str, str],
) -> None:
    """S3-2 (I1/I2): max_workers=2 matches max_workers=1 cell-for-cell and worker thread env == '1'."""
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
    gate_kw = {"n_truncations": 1, "n_pit_samples": 1, "seed": 42}

    res_1w = run_local_mp_batch(
        tasks_1w, store=store_1w, run_id="run_1w", factor_factory=_spawn_factor_factory,
        config=LocalMpBatchConfig(max_workers=1, worker_memory_limit_mb=256, causal_gate_kwargs=gate_kw),
        duckdb_path=db_path, calendar=cal,
    )
    res_2w = run_local_mp_batch(
        tasks_2w, store=store_2w, run_id="run_2w", factor_factory=_spawn_factor_factory,
        config=LocalMpBatchConfig(max_workers=2, worker_memory_limit_mb=256, causal_gate_kwargs=gate_kw),
        duckdb_path=db_path, verify_batch_fn=_injected_verify_batch, calendar=cal,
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


def test_s3_2_parallel_i1_prefix_invariance(
    tmp_path: Path, shared_market_db: tuple[Path, SessionCalendar, list[str], str, str],
) -> None:
    """S3-2 (I1): future price perturbation >= 2024-02-05 leaves <= 2024-02-02 parallel outputs identical."""
    db_base, cal, stocks, start_date, end_date = shared_market_db
    db_pert = tmp_path / "pert.duckdb"
    _make_synthetic_market_db(db_pert, perturb_future=True)
    specs = [("f_win2", 2, 1.0), ("f_win3", 3, -1.5)]
    tasks = [
        FactorBatchTask(fid, "1d", "pool_cn", {"start_date": start_date, "end_date": end_date, "stocks": stocks, "cache_dir": str(tmp_path / "c"), "window": w, "scale": sc})
        for fid, w, sc in specs
    ]
    cfg_base = LocalMpBatchConfig(max_workers=1, worker_memory_limit_mb=256, causal_gate_kwargs={"n_truncations": 1, "n_pit_samples": 1, "seed": 42})
    cfg_pert = LocalMpBatchConfig(max_workers=2, worker_memory_limit_mb=256, causal_gate_kwargs={"n_truncations": 1, "n_pit_samples": 1, "seed": 42})
    store_base = MarketFactorValueStore(tmp_path / "store_base", write_owner="s3-2-base")
    store_pert = MarketFactorValueStore(tmp_path / "store_pert", write_owner="s3-2-pert")
    assert run_local_mp_batch(tasks, store=store_base, run_id="run_b", factor_factory=_spawn_factor_factory, config=cfg_base, duckdb_path=db_base, calendar=cal).ok
    assert run_local_mp_batch(tasks, store=store_pert, run_id="run_p", factor_factory=_spawn_factor_factory, config=cfg_pert, duckdb_path=db_pert, calendar=cal).ok
    base_pre = store_base.read_factor_values().sort_values(["factor_id", "instrument_id", "timestamp_utc"])
    pert_pre = store_pert.read_factor_values().sort_values(["factor_id", "instrument_id", "timestamp_utc"])
    base_pre = base_pre.loc[base_pre["session_id"] <= "2024-02-02"].reset_index(drop=True)
    pert_pre = pert_pre.loc[pert_pre["session_id"] <= "2024-02-02"].reset_index(drop=True)
    assert len(base_pre) > 0
    np.testing.assert_allclose(pert_pre["factor_value"].to_numpy(), base_pre["factor_value"].to_numpy(), rtol=1e-7, atol=1e-9, equal_nan=True)


# ---------------------------------------------------------------------------
# S3-3: Incomplete / corrupt attempt rejection (skip bad or fail-closed)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("corruption", ["missing_manifest", "truncated_parquet", "corrupt_manifest_json", "bad_status"])
@pytest.mark.parametrize("has_backup", [True, False])
def test_s3_3_incomplete_and_corrupt_attempt_rejection(tmp_path: Path, corruption: str, has_backup: bool) -> None:
    """S3-3: publisher skips corrupt attempts when a complete sibling exists; fails closed without touching live_store otherwise."""
    cal = SessionCalendar("XSHG", "2024-01-25", "2024-02-08", rth_reference_calendar="XSHG")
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
# S3-4: causal_gate_cache cross-process determinism + fsync atomic writes
# ---------------------------------------------------------------------------
def _s3_4_cache_worker(args: tuple[str, str, str, str, str, list[str], int]) -> tuple[str, int]:
    from backtest_and_analysis.factor_loader import FactorLoader

    factor_file, db_path, cache_dir, start_d, end_d, stocks, iterations = args
    cls = FactorLoader.load_factor_class_from_file(factor_file)[0]
    fac = cls(None, "s3_4_fac", start_d, end_d, stock_pool=stocks, duckdb_path=db_path, cache_dir=cache_dir, pit_enabled=True)
    try:
        key = build_causal_gate_cache_key(
            fac, schema_version="causal_fast_path_gate.v2", requested_mode="auto", candidate_mode="slot_fast",
            n_truncations=1, n_pit_samples=1, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
            chunk_size=None, has_pit_fallback=True, has_rev=False, rev_reason="none",
        )
        assert key is not None
        sample_res = CausalGateResult(
            schema_version="causal_fast_path_gate.v2", ok=True, causal_passed=True, status="verified_fast_path",
            factor_name="s3_4_fac", factor_class=cls.__name__, fast_path_requested=True, fast_path_allowed=True,
            requested_mode="auto", candidate_mode="slot_fast", resolved_mode="slot_fast",
            resolved_reason="verified", historical_revision=False, historical_revision_reason="none",
            checks_performed=("truncation",), seed=42, truncation_cutoffs=("2024-02-01",), pit_sample_cutoffs=(),
            max_abs_diff=0.0, nan_mismatch_count=0, failure_reason=None, mismatched_samples=(), elapsed_sec=0.01,
            price_scale_invariant=True,
            effective_truncation_comparisons=({"cutoff": "2024-02-01", "completed": True, "valid_finite_count": 5, "skipped_reason": None},),
            effective_pit_comparisons=(),
        )
        loaded_ok = 0
        for _ in range(iterations):
            save_causal_gate_cache(cache_dir, key, sample_res)
            loaded = load_causal_gate_cache(cache_dir, key, validate_evidence_fn=validate_causal_gate_evidence, result_cls=CausalGateResult, started=0.0)
            if loaded is not None and loaded[0].ok is True:
                loaded_ok += 1
        return key, loaded_ok
    finally:
        fac.close()


def test_s3_4_causal_gate_cache_cross_process_determinism_and_atomic_fsync(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """S3-4: concurrent multiprocess save/load yields identical keys, zero corrupt JSON, zero .tmp leftovers, and fsyncs."""
    db_path = tmp_path / "cache_market.duckdb"
    _, stocks, start_date, end_date = _make_synthetic_market_db(db_path)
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

    # (a) Verify fsync is invoked and failed os.replace leaves zero .tmp files.
    fsync_calls: list[int] = []
    real_fsync = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (fsync_calls.append(fd), real_fsync(fd))[1])
    key_single, ok_single = _s3_4_cache_worker((str(factor_file), str(db_path), str(cache_dir), start_date, end_date, stocks, 1))
    assert ok_single == 1 and len(fsync_calls) >= 1

    monkeypatch.setattr(os, "replace", lambda s, d: (_ for _ in ()).throw(OSError("simulated replace failure")))
    _s3_4_cache_worker((str(factor_file), str(db_path), str(cache_dir), start_date, end_date, stocks, 1))
    assert list((cache_dir / "causal_gate_v2").glob("*.tmp")) == []
    monkeypatch.undo()

    # (b) Concurrent spawn processes with distinct PYTHONHASHSEED verify byte-identical key & atomic save/load.
    seeds = ("1", "9999")
    procs = []
    worker_cmd = (
        "import json, sys; "
        "from test_local_mp_batch_and_attempt_publish import _s3_4_cache_worker; "
        "k, n = _s3_4_cache_worker((sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], json.loads(sys.argv[6]), 5)); "
        "print(json.dumps({'key': k, 'ok': n}))"
    )
    py_path = os.pathsep.join([str(Path(__file__).resolve().parent), *sys.path])
    for seed in seeds:
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": py_path}
        procs.append(subprocess.Popen(
            [sys.executable, "-c", worker_cmd, str(factor_file), str(db_path), str(cache_dir), start_date, end_date, json.dumps(stocks)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
        ))
    outputs = []
    for p in procs:
        out, err = p.communicate(timeout=30)
        assert p.returncode == 0, err
        outputs.append(json.loads(out.strip()))
    assert {o["key"] for o in outputs} == {key_single}
    assert all(o["ok"] == 5 for o in outputs)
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
# Bonus: Worker crash recovery via isolated retry & persistent crash reporting
# ---------------------------------------------------------------------------
def test_worker_crash_isolated_retry_recovers_cleanly(
    tmp_path: Path, shared_market_db: tuple[Path, SessionCalendar, list[str], str, str],
) -> None:
    """BrokenProcessPool triggers owned recovery + isolated retry and commits all factors cleanly."""
    db_path, cal, stocks, start_date, end_date = shared_market_db
    marker = tmp_path / "crash_once.flag"
    base_payload = {
        "start_date": start_date, "end_date": end_date, "stocks": stocks, "cache_dir": str(tmp_path / "c"),
        "window": 2, "scale": 1.0, "crash_marker": str(marker),
    }
    store_rec = MarketFactorValueStore(tmp_path / "store_rec", write_owner="crash-rec")
    tasks_rec = [
        FactorBatchTask("healthy_f", "1d", "pool_cn", {**base_payload, "crash_first": False}),
        FactorBatchTask("flaky_f", "1d", "pool_cn", {**base_payload, "crash_first": True}),
    ]
    res_rec = run_local_mp_batch(
        tasks_rec, store=store_rec, run_id="run_rec", factor_factory=_crash_once_factor_factory,
        config=LocalMpBatchConfig(max_workers=2, worker_memory_limit_mb=256, causal_gate_kwargs={"n_truncations": 1, "n_pit_samples": 1, "seed": 42}, retry_on_crash=True),
        duckdb_path=db_path, calendar=cal,
    )
    assert res_rec.ok is True
    assert len(res_rec.retried_shards) >= 1
    assert store_rec.verify_store()["ok"] is True
    assert set(store_rec.read_factor_values()["factor_id"].unique()) == {"healthy_f", "flaky_f"}


def test_worker_crash_unrecoverable_reports_structured_error(
    tmp_path: Path, shared_market_db: tuple[Path, SessionCalendar, list[str], str, str],
) -> None:
    """Permanent worker crash reports structured error without polluting live_store."""
    db_path, cal, stocks, start_date, end_date = shared_market_db
    base_payload = {
        "start_date": start_date, "end_date": end_date, "stocks": stocks, "cache_dir": str(tmp_path / "c"),
        "window": 2, "scale": 1.0, "crash_marker": str(tmp_path / "unused.flag"),
    }
    store_perm = MarketFactorValueStore(tmp_path / "store_perm", write_owner="crash-perm")
    tasks_perm = [
        FactorBatchTask("good_f", "1d", "pool_cn", {**base_payload, "crash_always": False}),
        FactorBatchTask("dead_f", "1d", "pool_cn", {**base_payload, "crash_always": True}),
    ]
    res_perm = run_local_mp_batch(
        tasks_perm, store=store_perm, run_id="run_perm", factor_factory=_crash_once_factor_factory,
        config=LocalMpBatchConfig(max_workers=2, worker_memory_limit_mb=256, causal_gate_kwargs={"n_truncations": 1, "n_pit_samples": 1, "seed": 42}, retry_on_crash=True),
        duckdb_path=db_path, calendar=cal,
    )
    assert res_perm.ok is False
    assert any(e["factor_id"] == "dead_f" and e["stage"] == "isolated_retry" for e in res_perm.errors)
    assert store_perm.verify_store()["ok"] is True
    assert set(store_perm.read_factor_values()["factor_id"].unique()) == {"good_f"}
