"""Tests for Stage 6.5b MarketFactorValueStore (Scheme B), FactorBase integration, and CLI."""
from __future__ import annotations

import datetime as dt
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import duckdb

from market_db_samples import declare_equity_bars
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_pipeline.loaders.market_bar_importer import import_market_bars
from tools.agent_harness.cli import main as harness_main
from utils.bars.builder import build_bars
from utils.factor_base import FactorBase
from utils.market_factor import (
    LEAF_ARROW_SCHEMA,
    LEAF_COLUMNS,
    TABLE_COLUMNS,
    FactorValueConflictError,
    MarketFactorValueStore,
    build_identity_record,
    canonical_float_bits,
    compute_factor_identity_hash,
    save_bar_factor_values,
)
from utils.session_calendar import SessionCalendar
from utils.time_axis import BarSchedule


def _make_sample_batch(
    *,
    factor_id: str = "alpha_test",
    frequency: str = "5min",
    session_view: str = "ETH",
    calendar_id: str = "XSHG",
    start_date: str = "2026-01-05",
    end_date: str = "2026-01-06",
    instruments: tuple[str, ...] = ("000001.XSHE", "600000.XSHG"),
    source_build_id: str = "build-001",
    code_version: str = "cv-test-1",
    params: dict | None = None,
    source_sha256: str | None = None,
    continuous_adjust: str | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict, SessionCalendar]:
    cal = SessionCalendar(calendar_id, start_date, end_date, rth_reference_calendar=calendar_id)
    schedule = BarSchedule(cal, frequency, view=session_view, bucket_strategy="segment_anchored")
    rng = np.random.default_rng(seed)
    rows = []
    now_ts = pd.Timestamp(dt.datetime.now(dt.timezone.utc))
    batch_id = uuid.uuid4().hex
    fhash, payload = compute_factor_identity_hash(
        factor_id=factor_id,
        factor_class="tests.SyntheticFactor",
        source_sha256=source_sha256 or ("a" * 64),
        params=params or {"window": 5},
        frequency=frequency,
        session_view=session_view,
        analysis_mode="time_series",
        bucket_strategy="segment_anchored",
        calendar_hash=cal.calendar_hash,
        source_build_id=source_build_id,
        continuous_adjust=continuous_adjust,
        code_version=code_version,
    )
    id_rec = build_identity_record(
        factor_identity_hash=fhash,
        payload=payload,
        code_version_source="explicit",
        created_at=now_ts.isoformat(),
    )
    for day in cal.sessions():
        sid = day.strftime("%Y-%m-%d")
        slots = schedule.for_session(sid)
        for inst in instruments:
            vals = rng.normal(0.0, 1.0, size=len(slots))
            for ts, val in zip(slots["start_utc"], vals):
                rows.append(
                    {
                        "factor_id": factor_id,
                        "factor_identity_hash": fhash,
                        "frequency": frequency,
                        "session_view": session_view,
                        "instrument_id": inst,
                        "timestamp_utc": ts,
                        "session_id": sid,
                        "factor_value": float(val),
                        "source_build_id": source_build_id,
                        "calendar_hash": cal.calendar_hash,
                        "code_version": code_version,
                        "created_at": now_ts,
                        "batch_id": batch_id,
                    }
                )
    df = pd.DataFrame(rows)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    return df, id_rec, cal


def _mp_lock_holder_worker(
    store_root: str,
    df_json_path: str,
    id_rec_json_path: str,
    lock_acquired_evt,
    release_lock_evt,
    second_df_json_path: str,
) -> None:
    store = MarketFactorValueStore(Path(store_root))
    df1 = pd.read_pickle(df_json_path)
    id_rec = json.loads(Path(id_rec_json_path).read_text(encoding="utf-8"))
    cal = SessionCalendar("XSHG", "2026-01-05", "2026-01-06", rth_reference_calendar="XSHG")
    store.append_factor_values(df1, identity_record=id_rec, calendar=cal)
    with store._write_lock():
        lock_acquired_evt.set()
        release_lock_evt.wait(timeout=10.0)
    df2 = pd.read_pickle(second_df_json_path)
    store.append_factor_values(df2, identity_record=id_rec, calendar=cal)


def test_store_requires_explicit_root_and_has_no_update_or_delete() -> None:
    with pytest.raises(ValueError, match="explicit root"):
        MarketFactorValueStore("")
    for forbidden in (
        "update_factor_values",
        "delete_factor_values",
        "overwrite_factor_values",
        "save_factor_values",
        "drop_factor_values",
        "replace_factor_values",
    ):
        assert not hasattr(MarketFactorValueStore, forbidden)
    for path in sorted((Path(__file__).resolve().parents[1] / "utils" / "market_factor").glob("*.py")):
        assert "sqlite3" not in path.read_text(encoding="utf-8")


def test_identity_hash_sensitivity_and_canonical_stability() -> None:
    cal1 = SessionCalendar("XSHG", "2026-01-05", "2026-01-06", rth_reference_calendar="XSHG")
    cal2 = SessionCalendar("XSHG", "2026-01-05", "2026-01-07", rth_reference_calendar="XSHG")
    base = dict(
        factor_id="alpha_sens",
        factor_class="pkg.AlphaOne",
        source_sha256="1" * 64,
        params={"b": 2, "a": 1},
        frequency="5min",
        session_view="ETH",
        analysis_mode="time_series",
        bucket_strategy="segment_anchored",
        calendar_hash=cal1.calendar_hash,
        source_build_id="build-1",
        continuous_adjust="none",
        code_version="cv-1",
    )
    h0, _ = compute_factor_identity_hash(**base)
    # Key insertion order in params must not alter hash
    h_reordered, _ = compute_factor_identity_hash(**{**base, "params": {"a": 1, "b": 2}})
    assert h_reordered == h0

    mutations = [
        {"factor_class": "pkg.AlphaTwo"},
        {"source_sha256": "2" * 64},
        {"params": {"a": 1, "b": 3}},
        {"code_version": "cv-2"},
        {"source_build_id": "build-2"},
        {"session_view": "RTH"},
        {"bucket_strategy": "session_clock"},
        {"calendar_hash": cal2.calendar_hash},
        {"continuous_adjust": "ratio_back_adjust"},
        {"continuous_adjust": "diff_back_adjust"},
        {"frequency": "15min"},
        {"analysis_mode": "cross_sectional"},
    ]
    for patch in mutations:
        h_mut, _ = compute_factor_identity_hash(**{**base, **patch})
        assert h_mut != h0, f"Identity failed to change for {patch}"

    with pytest.raises(ValueError):
        compute_factor_identity_hash(**{**base, "params": {"bad": float("nan")}})


def test_validation_rejects_inf_naive_non_utc_invalid_freq_view_and_c_rules(tmp_path: Path) -> None:
    store = MarketFactorValueStore(tmp_path / "store")
    df, id_rec, cal = _make_sample_batch()

    # +-inf rejected
    for bad_val in (np.inf, -np.inf):
        bad = df.copy()
        bad.loc[0, "factor_value"] = bad_val
        with pytest.raises(ValueError, match="inf"):
            store.append_factor_values(bad, identity_record=id_rec, calendar=cal)

    # Naive timestamp rejected
    bad_naive = df.copy()
    bad_naive["timestamp_utc"] = bad_naive["timestamp_utc"].dt.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware UTC"):
        store.append_factor_values(bad_naive, identity_record=id_rec, calendar=cal)

    # Non-UTC timestamp rejected
    bad_sh = df.copy()
    bad_sh["timestamp_utc"] = bad_sh["timestamp_utc"].dt.tz_convert("Asia/Shanghai")
    with pytest.raises(ValueError, match="UTC"):
        store.append_factor_values(bad_sh, identity_record=id_rec, calendar=cal)

    # Invalid frequency & view rejected
    bad_freq = df.copy()
    bad_freq["frequency"] = "5M"
    with pytest.raises(ValueError, match="frequency"):
        store.append_factor_values(bad_freq, calendar=cal)

    bad_view = df.copy()
    bad_view["session_view"] = "ALL"
    with pytest.raises(ValueError, match="session_view"):
        store.append_factor_values(bad_view, calendar=cal)

    # Reviewer (c): single batch must have only one identity
    bad_multi_id = df.copy()
    bad_multi_id.loc[0, "factor_identity_hash"] = "f" * 64
    with pytest.raises(ValueError, match="Single batch must share exactly one factor_identity_hash"):
        store.append_factor_values(bad_multi_id, calendar=cal)

    # Reviewer (c): duplicate primary keys within batch rejected
    bad_dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate primary keys"):
        store.append_factor_values(bad_dup, identity_record=id_rec, calendar=cal)

    # Reviewer (c): session_id must match SessionCalendar.session_at(timestamp_utc)
    bad_sess = df.copy()
    bad_sess.loc[0, "session_id"] = "2026-01-06" if bad_sess.loc[0, "session_id"] == "2026-01-05" else "2026-01-05"
    with pytest.raises(ValueError, match="session_id mismatch"):
        store.append_factor_values(bad_sess, identity_record=id_rec, calendar=cal)


def test_bitwise_idempotency_nan_signed_zero_and_conflict_rollback(tmp_path: Path) -> None:
    store = MarketFactorValueStore(tmp_path / "store")
    all_days, id_rec, cal = _make_sample_batch(end_date="2026-01-07")
    df = all_days.loc[all_days["session_id"] < "2026-01-07"].copy()
    df.loc[0, "factor_value"] = np.nan
    df.loc[1, "factor_value"] = -0.0
    df.loc[2, "factor_value"] = 1.25

    r1 = store.append_factor_values(df, identity_record=id_rec, calendar=cal)
    assert r1.inserted == len(df)
    assert r1.skipped == 0

    # Same values + NaN vs NaN + -0.0 vs +0.0 -> pure no-op
    replay = df.copy()
    replay.loc[1, "factor_value"] = +0.0
    r2 = store.append_factor_values(replay, identity_record=id_rec, calendar=cal)
    assert r2.inserted == 0
    assert r2.skipped == len(df)
    assert len(store.read_factor_values(factor_id="alpha_test")) == len(df)

    # 1-ULP difference rejected
    ulp_bad = df.copy()
    ulp_bad.loc[2, "factor_value"] = float(np.nextafter(1.25, np.inf))
    with pytest.raises(FactorValueConflictError) as exc_info:
        store.append_factor_values(ulp_bad, identity_record=id_rec, calendar=cal)
    assert exc_info.value.factor_id == "alpha_test"
    assert exc_info.value.conflict_count == 1
    assert len(exc_info.value.examples) == 1

    # NaN -> finite rejected
    nan_to_val = df.copy()
    nan_to_val.loc[0, "factor_value"] = 0.5
    with pytest.raises(FactorValueConflictError) as exc_nan:
        store.append_factor_values(nan_to_val, identity_record=id_rec, calendar=cal)
    assert exc_nan.value.conflict_count == 1

    # Finite -> NaN rejected
    val_to_nan = df.copy()
    val_to_nan.loc[2, "factor_value"] = np.nan
    with pytest.raises(FactorValueConflictError) as exc_fin:
        store.append_factor_values(val_to_nan, identity_record=id_rec, calendar=cal)
    assert exc_fin.value.conflict_count == 1

    # Partial overlap batch with 1 conflict and brand-new rows -> zero partial writes
    new_day = all_days.loc[all_days["session_id"] == "2026-01-07"]
    partial_bad = pd.concat([ulp_bad, new_day], ignore_index=True)
    with pytest.raises(FactorValueConflictError):
        store.append_factor_values(partial_bad, identity_record=id_rec, calendar=cal)

    after = store.read_factor_values(factor_id="alpha_test")
    assert len(after) == len(df)
    assert np.array_equal(canonical_float_bits(after["factor_value"]), canonical_float_bits(
        df.sort_values(["factor_id", "factor_identity_hash", "instrument_id", "timestamp_utc"])["factor_value"]
    ))
    assert store.verify_store()["ok"] is True


def test_multiple_identities_coexist_under_same_factor_id(tmp_path: Path) -> None:
    store = MarketFactorValueStore(tmp_path / "store")
    df1, id1, cal1 = _make_sample_batch(params={"window": 5}, seed=1)
    df2, id2, cal2 = _make_sample_batch(params={"window": 10}, seed=2)
    assert id1["factor_identity_hash"] != id2["factor_identity_hash"]

    store.append_factor_values(df1, identity_record=id1, calendar=cal1)
    store.append_factor_values(df2, identity_record=id2, calendar=cal2)

    identities = store.list_identities(factor_id="alpha_test")
    assert len(identities) == 2
    all_rows = store.read_factor_values(factor_id="alpha_test")
    assert len(all_rows) == len(df1) + len(df2)
    sub1 = store.read_factor_values(factor_identity_hash=id1["factor_identity_hash"])
    assert len(sub1) == len(df1)


def test_reviewer_b_uncommitted_shards_and_staging_invisible_but_verified(tmp_path: Path) -> None:
    store = MarketFactorValueStore(tmp_path / "store")
    df, id_rec, cal = _make_sample_batch()
    store.append_factor_values(df, identity_record=id_rec, calendar=cal)

    # Plant an uncommitted Parquet shard directly inside the Hive partition tree
    uncommitted_dir = store.parquet_root / "factor_id=alpha_test" / "frequency=5min" / "year_month=2026-01"
    uncommitted_file = uncommitted_dir / "part-uncommitted-rogue.parquet"
    rogue_df = df.copy()
    rogue_df["factor_value"] = 9999.0
    rogue_df["instrument_id"] = "999999.XSHG"
    leaf = rogue_df.loc[:, list(LEAF_COLUMNS)].copy()
    leaf["timestamp_utc"] = pd.to_datetime(leaf["timestamp_utc"], utc=True).dt.as_unit("ns")
    leaf["created_at"] = pd.to_datetime(leaf["created_at"], utc=True).dt.as_unit("ns")
    pq.write_table(pa.Table.from_pandas(leaf, schema=LEAF_ARROW_SCHEMA, preserve_index=False), str(uncommitted_file))

    # Plant a .staging leftover
    staging_leftover = store.root / ".staging-crashed-abc123"
    staging_leftover.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pandas(leaf, schema=LEAF_ARROW_SCHEMA, preserve_index=False),
        str(staging_leftover / "staged.parquet"),
    )

    # read_factor_values must NOT see rogue rows
    read_back = store.read_factor_values(factor_id="alpha_test")
    assert len(read_back) == len(df)
    assert "999999.XSHG" not in set(read_back["instrument_id"])

    # DuckDB view must NOT see rogue rows
    with duckdb.connect(":memory:") as con:
        store.create_view(con)
        view_df = con.execute("SELECT * FROM market_factor_values").fetchdf()
        assert len(view_df) == len(df)
        assert "999999.XSHG" not in set(view_df["instrument_id"])

    # verify_store must report both anomalies
    report = store.verify_store()
    assert report["ok"] is False
    assert any("part-uncommitted-rogue.parquet" in p for p in report["uncommitted_shards"])
    assert ".staging-crashed-abc123" in report["staging_leftovers"]


def test_reviewer_d_identity_hash_lookup_prunes_partitions_via_ledger(tmp_path: Path) -> None:
    store = MarketFactorValueStore(tmp_path / "store")
    df_a, id_a, cal_a = _make_sample_batch(factor_id="factor_a", frequency="5min", seed=10)
    df_b, id_b, cal_b = _make_sample_batch(factor_id="factor_b", frequency="15min", seed=20)
    store.append_factor_values(df_a, identity_record=id_a, calendar=cal_a)
    store.append_factor_values(df_b, identity_record=id_b, calendar=cal_b)

    target_hash = id_a["factor_identity_hash"]
    out = store.read_factor_values(factor_identity_hash=target_hash)
    assert len(out) == len(df_a)
    assert set(out["factor_id"]) == {"factor_a"}

    plan = store.last_read_plan
    assert plan is not None
    assert plan.resolved_factor_ids == ("factor_a",)
    assert plan.resolved_frequencies == ("5min",)
    assert len(plan.shard_paths) > 0
    assert all("factor_id=factor_a/frequency=5min/" in str(p) for p in plan.shard_paths)
    assert all("factor_b" not in str(p) and "15min" not in str(p) for p in plan.shard_paths)

    explain_text = store.explain_read(factor_identity_hash=target_hash)
    assert "READ_PARQUET" in explain_text
    assert "factor_id" in explain_text and "frequency" in explain_text


def _build_derived_factor_db(db_path: Path, *, with_build: bool) -> tuple[SessionCalendar, str]:
    cal = SessionCalendar("XSHG", "2026-01-05", "2026-01-07", rth_reference_calendar="XSHG")
    schedule = BarSchedule(cal, "5min", view="ETH", bucket_strategy="segment_anchored")
    frames = []
    for day in cal.sessions():
        sid = day.strftime("%Y-%m-%d")
        slots = schedule.for_session(sid)
        x = np.arange(len(slots), dtype=float) + 100.0
        frames.append(
            pd.DataFrame(
                {
                    "instrument_id": "000001.XSHE",
                    "timestamp_utc": slots["start_utc"],
                    "frequency": "5min",
                    "open": x,
                    "high": x + 1.0,
                    "low": x - 1.0,
                    "close": x + 0.5,
                    "volume": 100.0,
                    "money": 10000.0,
                    "factor": 1.0,
                    "source": "synthetic",
                    "data_version": "v1",
                }
            )
        )
    bars = pd.concat(frames, ignore_index=True)
    meta = pd.DataFrame(
        [
            {
                "instrument_id": "000001.XSHE",
                "asset_class": "equity",
                "exchange": "XSHE",
                "timezone": "Asia/Shanghai",
                "contract_expiry": None,
                "price_adjustment": "none",
                "point_value": 1.0,
                "calendar_id": "XSHG",
                "rth_reference_calendar": "XSHG",
            }
        ]
    )
    with duckdb.connect(str(db_path)) as conn:
        declare_equity_bars(conn)
        import_market_bars(conn, bars, meta, bucket_strategy="segment_anchored", legacy_compatibility=False)
        if with_build:
            build_bars(
                conn,
                source="5min",
                targets=["15min"],
                instruments=["000001.XSHE"],
                start="2026-01-05",
                end="2026-01-07",
                bucket_strategy="segment_anchored",
            )
    return cal, "000001.XSHE"


class _MinuteMeanFactor(FactorBase):
    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        vals = self.session_rolling(data, "close", 3)
        return data[["timestamp_utc", "instrument_id"]].assign(factor_value=vals)

    def _get_cache_inputs(self) -> dict:
        return {"window": 3}


def test_reviewer_a_factor_base_integration_and_granularity_rules(tmp_path: Path) -> None:
    db_derived = tmp_path / "derived.duckdb"
    cal, inst = _build_derived_factor_db(db_derived, with_build=True)
    store = MarketFactorValueStore(tmp_path / "store")

    # The bound feed supplies the per-session build IDs for derived bars.
    f_derived = _MinuteMeanFactor(
        None,
        "minute_mean",
        "2026-01-05",
        "2026-01-06",
        stock_pool=[inst],
        duckdb_path=str(db_derived),
        data_frequency="15min",
        analysis_mode="time_series",
        session_view="ETH",
        session_calendar=cal,
    )
    f_derived.get_bar_factor_frame()
    assert "build_ids" not in f_derived.market_bars.attrs

    receipt = save_bar_factor_values(f_derived, store, identity_scope="incremental")
    assert receipt.inserted > 0

    # Incremental append of next session with fixed calendar keeps SAME factor_identity_hash
    f_next = _MinuteMeanFactor(
        None,
        "minute_mean",
        "2026-01-07",
        "2026-01-07",
        stock_pool=[inst],
        duckdb_path=str(db_derived),
        data_frequency="15min",
        analysis_mode="time_series",
        session_view="ETH",
        session_calendar=cal,
    )
    r_next = save_bar_factor_values(f_next, store, identity_scope="incremental")
    assert r_next.factor_identity_hash == receipt.factor_identity_hash
    assert r_next.inserted > 0

    # Expanding calendar range changes calendar_hash -> new factor_identity_hash
    cal_expanded = SessionCalendar("XSHG", "2026-01-05", "2026-01-08", rth_reference_calendar="XSHG")
    f_exp = _MinuteMeanFactor(
        None,
        "minute_mean",
        "2026-01-05",
        "2026-01-06",
        stock_pool=[inst],
        duckdb_path=str(db_derived),
        data_frequency="15min",
        analysis_mode="time_series",
        session_view="ETH",
        session_calendar=cal_expanded,
    )
    r_exp = save_bar_factor_values(f_exp, store, identity_scope="incremental")
    assert r_exp.factor_identity_hash != receipt.factor_identity_hash

    # Upstream build-bars rebuild changes source_build_id:
    # - incremental scope rejects rewriting existing session under old identity
    # - exact scope generates a new version identity
    with duckdb.connect(str(db_derived)) as conn:
        conn.execute("UPDATE market_bars_5min SET close = close + 0.01 WHERE timestamp_utc = (SELECT min(timestamp_utc) FROM market_bars_5min)")
        build_bars(
            conn,
            source="5min",
            targets=["15min"],
            instruments=[inst],
            start="2026-01-05",
            end="2026-01-05",
            bucket_strategy="segment_anchored",
        )
    f_rebuilt = _MinuteMeanFactor(
        None,
        "minute_mean",
        "2026-01-05",
        "2026-01-05",
        stock_pool=[inst],
        duckdb_path=str(db_derived),
        data_frequency="15min",
        analysis_mode="time_series",
        session_view="ETH",
        session_calendar=cal,
    )
    with pytest.raises(ValueError, match="source_build_id changed"):
        save_bar_factor_values(f_rebuilt, store, identity_scope="incremental")
    r_exact = save_bar_factor_values(f_rebuilt, store, identity_scope="exact")
    assert r_exact.factor_identity_hash != receipt.factor_identity_hash

    # Native data without build IDs gets a deterministic source fingerprint.
    db_native = tmp_path / "native.duckdb"
    _build_derived_factor_db(db_native, with_build=False)
    f_native = _MinuteMeanFactor(
        None,
        "minute_mean_native",
        "2026-01-05",
        "2026-01-05",
        stock_pool=[inst],
        duckdb_path=str(db_native),
        data_frequency="5min",
        analysis_mode="time_series",
        session_view="ETH",
        data_version="v1",
        session_calendar=cal,
    )
    native = save_bar_factor_values(f_native, store)
    assert native.inserted > 0
    assert save_bar_factor_values(f_native, store).skipped == native.inserted

    # Explicit source_build_ids creates a separate exact identity.
    r_nat = save_bar_factor_values(f_native, store, source_build_ids="native-import-v1")
    assert r_nat.inserted > 0
    assert r_nat.factor_identity_hash != native.factor_identity_hash


def test_persisted_bar_identity_tracks_extracted_rolling_source(tmp_path: Path) -> None:
    database = tmp_path / "native.duckdb"
    _build_derived_factor_db(database, with_build=False)
    root = Path(__file__).resolve().parents[1]
    export = tmp_path / "export"
    for pkg in ("utils", "config", "slots", "data_pipeline", "factors"):
        shutil.copytree(root / pkg, export / pkg, ignore=shutil.ignore_patterns("__pycache__"))
    utils = export / "utils"

    command = """
import json
from pathlib import Path
import sys

from test_market_factor_values import _MinuteMeanFactor
from utils.factor_base import FactorBase
from utils.market_factor import MarketFactorValueStore, save_bar_factor_values
from utils.session_calendar import SessionCalendar

assert Path(sys.modules[FactorBase.__module__].__file__).parent == Path.cwd() / "utils"
factor = _MinuteMeanFactor(
    None, "minute_mean", "2026-01-05", "2026-01-05", stock_pool=["000001.XSHE"],
    duckdb_path=sys.argv[1], data_frequency="5min", analysis_mode="time_series",
    session_calendar=SessionCalendar("XSHG", "2026-01-05", "2026-01-07", rth_reference_calendar="XSHG"),
)
store = MarketFactorValueStore(Path(sys.argv[2]))
receipt = save_bar_factor_values(
    factor, store, source_build_ids="native-import-v1", identity_scope="incremental",
)
written = store.read_factor_values()
assert written["code_version"].unique().tolist() == ["review-export"]
print(json.dumps([receipt.factor_identity_hash, written["factor_value"].dropna().iloc[0]]))
"""
    env = {
        **os.environ,
        "QUANTATION_CODE_VERSION": "review-export",
        "PYTHONPATH": os.pathsep.join(map(str, (export, root, root / "tests"))),
    }

    def save_in_export(name: str) -> tuple[str, float]:
        result = subprocess.run(
            [sys.executable, "-B", "-c", command, str(database), str(tmp_path / name)],
            cwd=export, env=env, check=True, capture_output=True, text=True, timeout=90,
        )
        identity, value = json.loads(result.stdout)
        return identity, value

    original_hash, original_value = save_in_export("original")
    bridge = utils / "factor_core/bar_bridge.py"
    original_source = bridge.read_text()
    call = "return session_rolling(data, column, window, **kwargs)"
    assert original_source.count(call) == 1
    bridge.write_text(original_source.replace(call, f"{call} * 2"))
    edited_hash, edited_value = save_in_export("edited")

    assert original_value == pytest.approx(101.5)
    assert edited_value == pytest.approx(original_value * 2)
    assert original_hash != edited_hash


def test_market_factor_source_hashes_cover_extracted_slot_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3618 (CB-3): persisted identity source hashes cover all extracted utils/slots helpers."""
    import hashlib
    import inspect

    from utils.factor_core.cache import READER_SOURCE_DEPENDENCIES
    from utils.market_factor.bridge import _factor_source_hashes

    extracted_helpers = (
        "slots/batch_bar_context.py",
        "slots/causal_scope.py",
        "slots/frame_helpers.py",
        "slots/intraday_clock.py",
        "slots/intraday_protocol.py",
    )
    utils_root = Path(__file__).resolve().parents[1] / "utils"
    cal = SessionCalendar("XSHG", "2026-01-05", "2026-01-06", rth_reference_calendar="XSHG")
    factor = _MinuteMeanFactor(
        None, "minute_mean", "2026-01-05", "2026-01-05",
        stock_pool=["000001.XSHE"], data_frequency="5min", analysis_mode="time_series",
        session_calendar=cal,
    )

    real_hashes = _factor_source_hashes(factor)
    for rel_path in extracted_helpers:
        expected_sha = hashlib.sha256((utils_root / rel_path).read_bytes()).hexdigest()
        assert expected_sha in real_hashes, f"Missing source hash for utils/{rel_path}"

    core_files = [
        p.relative_to(utils_root).as_posix()
        for p in sorted((utils_root / "factor_core").glob("*.py"))
    ]
    copied_utils = tmp_path / "utils"
    for name in ("factor_base.py", *core_files, *READER_SOURCE_DEPENDENCIES):
        target = copied_utils / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((utils_root / name).read_bytes())
    copied_facade = copied_utils / "factor_base.py"

    original_getsourcefile = inspect.getsourcefile
    monkeypatch.setattr(
        inspect,
        "getsourcefile",
        lambda obj: str(copied_facade) if obj is FactorBase else original_getsourcefile(obj),
    )

    def _identity_for_current_sources() -> tuple[list[str], str]:
        src_hashes = _factor_source_hashes(factor)
        fhash, _ = compute_factor_identity_hash(
            factor_id="slot_closure_probe",
            factor_class="tests._MinuteMeanFactor",
            source_sha256=src_hashes,
            params={"window": 3},
            frequency="5min",
            session_view="ETH",
            analysis_mode="time_series",
            bucket_strategy="segment_anchored",
            calendar_hash=cal.calendar_hash,
            source_build_id="build-cb3",
            code_version="cv-cb3",
        )
        return src_hashes, fhash

    base_hashes, base_identity = _identity_for_current_sources()
    for rel_path in extracted_helpers:
        target = copied_utils / rel_path
        original_bytes = target.read_bytes()
        assert hashlib.sha256(original_bytes).hexdigest() in base_hashes
        target.write_bytes(original_bytes + b"\n# NERE-3618 closure mutation\n")
        try:
            mutated_hashes, mutated_identity = _identity_for_current_sources()
            assert mutated_hashes != base_hashes, f"Source hash list unchanged after mutating {rel_path}"
            assert mutated_identity != base_identity, f"Identity hash unchanged after mutating {rel_path}"
        finally:
            target.write_bytes(original_bytes)
        restored_hashes, restored_identity = _identity_for_current_sources()
        assert restored_hashes == base_hashes
        assert restored_identity == base_identity


def test_multiprocess_concurrent_write_lock_and_immediate_read(tmp_path: Path) -> None:
    store_root = tmp_path / "mp_store"
    frame, id1, _ = _make_sample_batch(seed=101)
    df1 = frame.loc[frame["session_id"] == "2026-01-05"]
    df2 = frame.loc[frame["session_id"] == "2026-01-06"]

    p1 = tmp_path / "df1.pkl"
    p2 = tmp_path / "df2.pkl"
    id_p = tmp_path / "id1.json"
    df1.to_pickle(p1)
    df2.to_pickle(p2)
    id_p.write_text(json.dumps(id1), encoding="utf-8")

    ctx = multiprocessing.get_context("spawn")
    lock_acquired = ctx.Event()
    release_lock = ctx.Event()
    proc = ctx.Process(
        target=_mp_lock_holder_worker,
        args=(str(store_root), str(p1), str(id_p), lock_acquired, release_lock, str(p2)),
    )
    proc.start()
    try:
        assert lock_acquired.wait(timeout=15.0), "Writer did not acquire lock in time"
        store = MarketFactorValueStore(store_root)
        t0 = time.monotonic()
        immediate = store.read_factor_values(factor_id="alpha_test", slot_id=id1["slot_id"])
        elapsed = time.monotonic() - t0
        # Must succeed immediately without waiting for writer lock release
        assert len(immediate) == len(df1)
        assert elapsed < 5.0
    finally:
        release_lock.set()
        proc.join(timeout=15.0)
    assert proc.exitcode == 0

    final = MarketFactorValueStore(store_root).read_factor_values(factor_id="alpha_test")
    assert len(final) == len(df1) + len(df2)


def test_cli_end_to_end_write_read_verify(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store_dir = tmp_path / "cli_store"
    out_root = tmp_path / "harness_out"
    csv_path = tmp_path / "factors.csv"

    cal = SessionCalendar("XSHG", "2026-01-05", "2026-01-05", rth_reference_calendar="XSHG")
    slots = BarSchedule(cal, "15min", view="ETH", bucket_strategy="segment_anchored").for_session("2026-01-05")
    factor_df = pd.DataFrame(
        {
            "timestamp_utc": slots["start_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "instrument_id": "000001.XSHE",
            "factor_value": np.linspace(0.1, 1.6, len(slots)),
        }
    )
    factor_df.to_csv(csv_path, index=False)

    # dry-run does not create store
    dry_json = tmp_path / "dry.json"
    rc = harness_main(
        [
            "write-factor-values",
            "--factor-values-store",
            str(store_dir),
            "--input",
            str(csv_path),
            "--dry-run",
            "--output-root",
            str(out_root),
            "--json-out",
            str(dry_json),
        ]
    )
    capsys.readouterr()
    assert rc == 0
    assert not store_dir.exists()
    assert json.loads(dry_json.read_text(encoding="utf-8"))["summary"]["reason"] == "dry_run"

    # Real write
    write_json = tmp_path / "write.json"
    rc = harness_main(
        [
            "write-factor-values",
            "--factor-values-store",
            str(store_dir),
            "--input",
            str(csv_path),
            "--factor-id",
            "cli_alpha",
            "--frequency",
            "15min",
            "--session-view",
            "ETH",
            "--analysis-mode",
            "time_series",
            "--bucket-strategy",
            "segment_anchored",
            "--calendar",
            "XSHG",
            "--calendar-start",
            "2026-01-05",
            "--calendar-end",
            "2026-01-05",
            "--source-build-id",
            "cli-build-1",
            "--output-root",
            str(out_root),
            "--json-out",
            str(write_json),
        ]
    )
    capsys.readouterr()
    assert rc == 0
    w_payload = json.loads(write_json.read_text(encoding="utf-8"))
    assert w_payload["metrics"]["inserted"] == len(slots)
    fhash = w_payload["metrics"]["factor_identity_hash"]

    # Idempotent rerun
    rc = harness_main(
        [
            "write-factor-values",
            "--factor-values-store",
            str(store_dir),
            "--input",
            str(csv_path),
            "--factor-id",
            "cli_alpha",
            "--frequency",
            "15min",
            "--session-view",
            "ETH",
            "--analysis-mode",
            "time_series",
            "--bucket-strategy",
            "segment_anchored",
            "--calendar",
            "XSHG",
            "--calendar-start",
            "2026-01-05",
            "--calendar-end",
            "2026-01-05",
            "--source-build-id",
            "cli-build-1",
            "--output-root",
            str(out_root),
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["metrics"]["inserted"] == 0
    assert out["metrics"]["skipped"] == len(slots)

    # Read & export via CLI
    export_csv = tmp_path / "exported.csv"
    rc = harness_main(
        [
            "read-factor-values",
            "--factor-values-store",
            str(store_dir),
            "--factor-identity-hash",
            fhash,
            "--list-identities",
            "--out",
            str(export_csv),
            "--output-root",
            str(out_root),
        ]
    )
    read_out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert read_out["metrics"]["row_count"] == len(slots)
    assert read_out["metrics"]["identity_count"] == 1
    assert export_csv.is_file()

    # Verify clean store -> exit 0
    rc = harness_main(
        [
            "verify-factor-values",
            "--factor-values-store",
            str(store_dir),
            "--output-root",
            str(out_root),
        ]
    )
    capsys.readouterr()
    assert rc == 0

    # Bad input (+inf) -> exit 2 (EXIT_PRECONDITION)
    bad_csv = tmp_path / "bad_inf.csv"
    bad_df = factor_df.copy()
    bad_df.loc[0, "factor_value"] = np.inf
    bad_df.to_csv(bad_csv, index=False)
    rc = harness_main(
        [
            "write-factor-values",
            "--factor-values-store",
            str(store_dir),
            "--input",
            str(bad_csv),
            "--factor-id",
            "cli_alpha",
            "--frequency",
            "15min",
            "--analysis-mode",
            "time_series",
            "--calendar",
            "XSHG",
            "--calendar-start",
            "2026-01-05",
            "--calendar-end",
            "2026-01-05",
            "--source-build-id",
            "cli-build-1",
            "--output-root",
            str(out_root),
        ]
    )
    capsys.readouterr()
    assert rc == 2

    # Conflict on full schema CSV -> exit 4 (EXIT_QUALITY_GATE)
    stored_df = pd.read_csv(export_csv, float_precision="round_trip")
    stored_df.loc[0, "factor_value"] = 999.999
    conflict_csv = tmp_path / "conflict_full.csv"
    stored_df.to_csv(conflict_csv, index=False)

    # Full schema CSV without --calendar must fail with exit 2 (EXIT_PRECONDITION)
    rc_no_cal = harness_main(
        [
            "write-factor-values",
            "--factor-values-store",
            str(store_dir),
            "--input",
            str(conflict_csv),
            "--output-root",
            str(out_root),
        ]
    )
    capsys.readouterr()
    assert rc_no_cal == 2

    rc = harness_main(
        [
            "write-factor-values",
            "--factor-values-store",
            str(store_dir),
            "--input",
            str(conflict_csv),
            "--calendar",
            "XSHG",
            "--calendar-start",
            "2026-01-05",
            "--calendar-end",
            "2026-01-05",
            "--output-root",
            str(out_root),
        ]
    )
    conf_out = json.loads(capsys.readouterr().out)
    assert rc == 4
    assert conf_out["error"]["code"] == "factor_value_conflict"
    assert conf_out["metrics"]["conflict_count"] == 1

    # Corrupt input Parquet must map PyArrow execution error to exit 3 (EXIT_EXECUTION)
    bad_pq = tmp_path / "corrupt_input.parquet"
    bad_pq.write_bytes(b"NOT_A_PARQUET_FILE")
    rc_pq = harness_main(
        [
            "write-factor-values",
            "--factor-values-store",
            str(store_dir),
            "--input",
            str(bad_pq),
            "--calendar",
            "XSHG",
            "--calendar-start",
            "2026-01-05",
            "--calendar-end",
            "2026-01-05",
            "--output-root",
            str(out_root),
        ]
    )
    pq_out = json.loads(capsys.readouterr().out)
    assert rc_pq == 3
    assert pq_out["error"]["code"] == "factor_store_execution_failed"

    # Verify CLI returns exit 4 when uncommitted shard is planted
    uncommitted = store_dir / "parquet_data" / "factor_id=cli_alpha" / "frequency=15min" / "year_month=2026-01" / "rogue.parquet"
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame(
                {
                    "factor_identity_hash": [fhash],
                    "session_view": ["ETH"],
                    "instrument_id": ["ROGUE.XSHG"],
                    "timestamp_utc": pd.to_datetime(["2026-01-05T01:30:00Z"]).as_unit("ns"),
                    "session_id": ["2026-01-05"],
                    "factor_value": [123.0],
                    "source_build_id": ["rogue"],
                    "calendar_hash": [cal.calendar_hash],
                    "code_version": ["cv"],
                    "created_at": pd.to_datetime(["2026-01-05T02:00:00Z"]).as_unit("ns"),
                    "batch_id": ["rogue-batch"],
                }
            ),
            schema=LEAF_ARROW_SCHEMA,
            preserve_index=False,
        ),
        str(uncommitted),
    )
    rc = harness_main(
        [
            "verify-factor-values",
            "--factor-values-store",
            str(store_dir),
            "--output-root",
            str(out_root),
        ]
    )
    verify_out = json.loads(capsys.readouterr().out)
    assert rc == 4
    assert verify_out["metrics"]["ok"] is False
    assert verify_out["metrics"]["uncommitted_shards"]


def _restore_legacy_shards(store: MarketFactorValueStore) -> None:
    """Keep the original tz-aware Parquet fields and historical ledger layout."""
    records = [json.loads(line) for line in store.batches_path.read_text().splitlines()]
    for record in records:
        for shard in record["shards"]:
            path = store.parquet_root / shard["part_path"]
            with pq.ParquetFile(path) as file:
                legacy = file.read(columns=list(LEAF_COLUMNS))
            pq.write_table(legacy, path, compression="zstd")
            shard.pop("has_epoch_ns", None)
    store.batches_path.write_text("".join(json.dumps(record) + "\n" for record in records))


def test_market_factor_minute_shard_nanosecond_bounds(tmp_path: Path) -> None:
    df, identity, calendar = _make_sample_batch(
        end_date="2026-01-05", instruments=("000001.XSHE",),
    )
    store = MarketFactorValueStore(tmp_path / "store")
    minutes = df.iloc[:2].copy()
    store.append_factor_values(minutes, identity_record=identity, calendar=calendar)
    _restore_legacy_shards(store)
    first, second = minutes["timestamp_utc"]
    assert first == pd.Timestamp("2026-01-05T01:30:00Z")
    assert second == pd.Timestamp("2026-01-05T01:35:00Z")
    ns = pd.Timedelta(1, unit="ns")

    for bounds, expected in [
        ({"start_utc": (first + ns).isoformat()}, minutes.iloc[[1]]),
        ({"end_utc": second - ns}, minutes.iloc[[0]]),
        ({"start_utc": first, "end_utc": first}, minutes.iloc[[0]]),
        ({"start_utc": first + ns, "end_utc": first + ns}, minutes.iloc[:0]),
        ({"start_utc": "1600-01-01T00:00:00Z", "end_utc": "2400-01-01T00:00:00Z"}, minutes),
        ({"start_utc": "2400-01-01T00:00:00Z"}, minutes.iloc[:0]),
        ({"end_utc": "1600-01-01T00:00:00Z"}, minutes.iloc[:0]),
    ]:
        actual = store.read_factor_values(**bounds)
        pd.testing.assert_frame_equal(actual, expected.reset_index(drop=True))


def test_market_factor_distinct_nanosecond_keys_and_duplicates(tmp_path: Path) -> None:
    df, identity, calendar = _make_sample_batch(
        end_date="2026-01-05", instruments=("000001.XSHE",),
    )
    store = MarketFactorValueStore(tmp_path / "store")
    first = df.iloc[[0]].copy()
    minute = first["timestamp_utc"].iloc[0]
    points = pd.concat([first, first], ignore_index=True)
    points["timestamp_utc"] = minute + pd.to_timedelta([1, 2], unit="ns")
    points["factor_value"] = [10.0, 20.0]
    mixed = pd.concat([first, points], ignore_index=True)
    receipt = store.append_factor_values(mixed.iloc[:2], identity_record=identity, calendar=calendar)
    assert (receipt.inserted, receipt.skipped) == (2, 0)
    _restore_legacy_shards(store)
    receipt = store.append_factor_values(mixed.iloc[[2]], calendar=calendar)
    assert (receipt.inserted, receipt.skipped) == (1, 0)
    replay = store.append_factor_values(points.iloc[::-1], calendar=calendar)
    assert (replay.inserted, replay.skipped) == (0, 2)
    pd.testing.assert_frame_equal(store.read_factor_values(), mixed)
    t1, t2 = points["timestamp_utc"]
    with duckdb.connect() as con:
        for start, end, expected in [
            (t1, t2, points),
            (t1, t1, points.iloc[[0]]),
            (t2, t2, points.iloc[[1]]),
            (t2, minute + pd.Timedelta(3, unit="ns"), points.iloc[[1]]),
        ]:
            actual = store.read_factor_values(start_utc=start, end_utc=end, connection=con)
            pd.testing.assert_frame_equal(actual, expected.reset_index(drop=True))


def test_market_factor_view_keeps_nanoseconds_and_empty_schema(tmp_path: Path) -> None:
    df, identity, calendar = _make_sample_batch(
        end_date="2026-01-05", instruments=("000001.XSHE",),
    )
    store = MarketFactorValueStore(tmp_path / "factor's store")
    df = df.iloc[:2].copy()
    df["timestamp_utc"] = df["timestamp_utc"].iloc[0] + pd.to_timedelta([1, 2], unit="ns")
    df["factor_value"] = [10.0, 20.0]
    query = """
        SELECT epoch_ns(timestamp_utc), factor_value
        FROM market_factor_values ORDER BY timestamp_utc
    """
    db_path = str(tmp_path / "views.duckdb")
    with duckdb.connect(db_path) as con:
        con.execute(store.view_sql())
        empty_schema = con.execute("DESCRIBE market_factor_values").fetchall()
        assert con.execute(query).fetchall() == []
        store.append_factor_values(df.iloc[[0]], identity_record=identity, calendar=calendar)
        _restore_legacy_shards(store)
        store.append_factor_values(df.iloc[[1]], calendar=calendar)
        store.create_view(con)
        assert con.execute("DESCRIBE market_factor_values").fetchall() == empty_schema
    with duckdb.connect(db_path, read_only=True) as con:
        con.execute("SET TimeZone = 'America/New_York'")
        assert con.execute(query).fetchall() == [
            (ts.value, value) for ts, value in zip(df["timestamp_utc"], df["factor_value"])
        ]
        assert con.execute("""
            SELECT factor_value FROM market_factor_values
            WHERE timestamp_utc = TIMESTAMP_NS '2026-01-05 01:30:00.000000002'
        """).fetchall() == [(20.0,)]


def test_market_factor_nanosecond_view_migration_in_non_utc_session(tmp_path: Path) -> None:
    df, identity, calendar = _make_sample_batch(
        end_date="2026-01-05", instruments=("000001.XSHE",),
    )
    store = MarketFactorValueStore(tmp_path / "store")
    df = df.iloc[:3].copy()
    minute = df["timestamp_utc"].iloc[0]
    df["timestamp_utc"] = minute + pd.to_timedelta([0, 1, 2], unit="ns")
    df["factor_value"] = [5.0, 10.0, 20.0]
    initial = store.append_factor_values(df.iloc[[0]], identity_record=identity, calendar=calendar)
    _restore_legacy_shards(store)
    shard_path = str(store.parquet_root / initial.shards_written[0]).replace("'", "''")
    db_path = str(tmp_path / "views.duckdb")
    zoned_time = "2026-01-04T20:30:00-05:00"
    with duckdb.connect(db_path) as con:
        con.execute(f"""
            CREATE VIEW market_factor_values AS
            SELECT timestamp_utc FROM read_parquet('{shard_path}')
        """)
        con.execute("""
            CREATE TABLE market_bars (
                instrument_id VARCHAR, frequency VARCHAR, timestamp_utc TIMESTAMPTZ
            )
        """)
        con.execute("INSERT INTO market_bars VALUES (?, ?, CAST(? AS TIMESTAMPTZ))", [
            df["instrument_id"].iloc[0], df["frequency"].iloc[0], zoned_time,
        ])

    store.append_factor_values(df.iloc[1:], calendar=calendar)
    with duckdb.connect(db_path) as con:
        con.execute("SET TimeZone = 'America/New_York'")
        assert con.execute("""
            SELECT count(*) FROM market_factor_values WHERE timestamp_utc = CAST(? AS TIMESTAMPTZ)
        """, [zoned_time]).fetchone() == (1,)
        store.create_view(con)

    with duckdb.connect(db_path, read_only=True) as con:
        con.execute("SET TimeZone = 'America/New_York'")
        assert con.execute("""
            SELECT count(*), min(factor_value) FROM market_factor_values
            WHERE epoch_ns(timestamp_utc) = epoch_ns(CAST(? AS TIMESTAMPTZ))
        """, [zoned_time]).fetchone() == (1, 5.0)
        assert con.execute("""
            SELECT count(*), min(f.factor_value) FROM market_factor_values AS f
            JOIN market_bars AS b
              ON f.instrument_id = b.instrument_id
             AND f.frequency = b.frequency
             AND epoch_ns(f.timestamp_utc) = epoch_ns(b.timestamp_utc)
        """).fetchone() == (1, 5.0)
        for offset, expected in [(0, (1, 5.0)), (1, (1, 10.0)), (2, (1, 20.0)), (3, (0, None))]:
            assert con.execute("""
                SELECT count(*), min(factor_value) FROM market_factor_values
                WHERE epoch_ns(timestamp_utc) = CAST(? AS BIGINT)
            """, [minute.value + offset]).fetchone() == expected


def test_market_factor_cli_preserves_nanoseconds_in_preview_and_csv(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    df, identity, calendar = _make_sample_batch(
        end_date="2026-01-05", instruments=("000001.XSHE",),
    )
    store = MarketFactorValueStore(tmp_path / "store")
    df = df.iloc[:2].copy()
    df["timestamp_utc"] = df["timestamp_utc"].iloc[0] + pd.to_timedelta([1, 2], unit="ns")
    df["created_at"] += pd.Timedelta(3, unit="ns")
    store.append_factor_values(df, identity_record=identity, calendar=calendar)
    export_path = tmp_path / "factor_values.csv"

    assert harness_main([
        "read-factor-values", "--factor-values-store", str(store.root),
        "--start-utc", df["timestamp_utc"].iloc[1].isoformat(),
        "--limit", "2", "--out", str(export_path), "--output-root", str(tmp_path / "results"),
    ]) == 0
    metrics = json.loads(capsys.readouterr().out)["metrics"]
    assert metrics["row_count"] == 1
    csv = pd.read_csv(export_path, float_precision="round_trip")
    assert len(csv) == 1
    for actual in [metrics["preview"], csv.to_dict("records")]:
        assert len(actual) == 1
        expected = df.iloc[1]
        assert pd.Timestamp(actual[0]["timestamp_utc"]) == expected["timestamp_utc"]
        assert pd.Timestamp(actual[0]["created_at"]) == expected["created_at"]
        assert actual[0]["factor_value"] == expected["factor_value"]


def test_read_filters_empty_store_and_bad_factor_id_rejection(tmp_path: Path) -> None:
    empty_store = MarketFactorValueStore(tmp_path / "empty_store")
    empty_df = empty_store.read_factor_values(factor_id="nonexistent")
    assert empty_df.empty
    assert list(empty_df.columns) == list(TABLE_COLUMNS)
    assert str(empty_df["timestamp_utc"].dtype) == "datetime64[ns, UTC]"

    df, id_rec, cal = _make_sample_batch(start_date="2026-01-05", end_date="2026-01-06")
    store = MarketFactorValueStore(tmp_path / "filter_store")
    store.append_factor_values(df, identity_record=id_rec, calendar=cal)

    # Filter by instrument + session range
    sub = store.read_factor_values(
        factor_id="alpha_test",
        instruments=["000001.XSHE"],
        session_start="2026-01-06",
        session_end="2026-01-06",
    )
    assert not sub.empty
    assert set(sub["instrument_id"]) == {"000001.XSHE"}
    assert set(sub["session_id"]) == {"2026-01-06"}

    # Filter by UTC time bounds
    t0 = sub["timestamp_utc"].min()
    t1 = sub["timestamp_utc"].iloc[2]
    sub_utc = store.read_factor_values(
        factor_id="alpha_test",
        instruments=["000001.XSHE"],
        start_utc=t0,
        end_utc=t1,
    )
    assert len(sub_utc) == 3

    # Reject unsafe factor_id
    bad_id = df.copy()
    bad_id["factor_id"] = "../escape"
    with pytest.raises(ValueError, match="factor_id"):
        store.append_factor_values(bad_id, calendar=cal)
    bad_eq = df.copy()
    bad_eq["factor_id"] = "a=b"
    with pytest.raises(ValueError, match="factor_id"):
        store.append_factor_values(bad_eq, calendar=cal)


def test_missing_calendar_or_session_id_mismatch_rejected_and_pk_conflict_across_sessions(
    tmp_path: Path,
) -> None:
    store = MarketFactorValueStore(tmp_path / "pk_store")
    df, id_rec, cal = _make_sample_batch(start_date="2026-01-05", end_date="2026-01-05")
    first = df.iloc[[0]].copy()
    first["factor_value"] = 1.25
    store.append_factor_values(first, identity_record=id_rec, calendar=cal)
    assert len(store.read_factor_values(factor_id="alpha_test")) == 1

    # Omitting calendar must be rejected and leave committed row count unchanged
    replay_diff = first.copy()
    replay_diff["session_id"] = "2026-02-02"
    replay_diff["factor_value"] = 9.5
    with pytest.raises(ValueError, match="calendar"):
        store.append_factor_values(replay_diff)
    assert len(store.read_factor_values(factor_id="alpha_test")) == 1

    # Passing calendar with forged session_id must be rejected and leave committed row count unchanged
    cal_feb = SessionCalendar("XSHG", "2026-01-05", "2026-02-05", rth_reference_calendar="XSHG")
    with pytest.raises(ValueError, match="session_id mismatch"):
        store.append_factor_values(replay_diff, calendar=cal_feb)
    assert len(store.read_factor_values(factor_id="alpha_test")) == 1

    # Even if a shard's recorded session set does not intersect incoming session_id,
    # primary key conflict detection still catches (factor_identity_hash, instrument_id, timestamp_utc)
    # via timestamp range overlap without session_id filtering.
    lines = store.batches_path.read_text(encoding="utf-8").splitlines()
    batch_obj = json.loads(lines[0])
    batch_obj["shards"][0]["sessions"] = {"2026-02-02": 1}
    store.batches_path.write_text(json.dumps(batch_obj) + "\n", encoding="utf-8")

    conflict_same_ts = first.copy()
    conflict_same_ts["factor_value"] = 9.5
    with pytest.raises(FactorValueConflictError) as exc_info:
        store.append_factor_values(conflict_same_ts, calendar=cal)
    assert exc_info.value.conflict_count == 1
    assert len(store.read_factor_values(factor_id="alpha_test")) == 1


def test_unregistered_identity_and_tampered_identity_record_rejected(tmp_path: Path) -> None:
    store = MarketFactorValueStore(tmp_path / "id_store")
    df, id_rec, cal = _make_sample_batch(start_date="2026-01-05", end_date="2026-01-05")

    # Unregistered hash without identity_record must be rejected with zero placeholder written
    with pytest.raises(ValueError, match="identity_record is required"):
        store.append_factor_values(df, calendar=cal)
    assert not store.identities_path.exists()
    assert store.read_factor_values(factor_id="alpha_test").empty

    # Empty "{}" payload in identity_record must be rejected
    bad_empty = dict(id_rec)
    bad_empty["identity_payload_json"] = "{}"
    with pytest.raises(ValueError, match="missing required keys"):
        store.append_factor_values(df, identity_record=bad_empty, calendar=cal)

    # Tampered payload that does not hash to factor_identity_hash must be rejected
    tampered = dict(id_rec)
    payload_obj = json.loads(id_rec["identity_payload_json"])
    payload_obj["params"] = {"window": 999}
    tampered["identity_payload_json"] = json.dumps(payload_obj, sort_keys=True, separators=(",", ":"))
    with pytest.raises(ValueError, match="SHA256 verification failed"):
        store.append_factor_values(df, identity_record=tampered, calendar=cal)
    assert not store.identities_path.exists()

    # Valid registration succeeds and stores full canonical JSON payload
    r1 = store.append_factor_values(df.iloc[[0]], identity_record=id_rec, calendar=cal)
    assert r1.inserted == 1
    registered = store.list_identities(factor_id="alpha_test")
    assert len(registered) == 1
    assert registered["identity_payload_json"].iloc[0] == id_rec["identity_payload_json"]
    assert registered["analysis_mode"].iloc[0] == "time_series"

    # Subsequent append for already-registered identity can omit identity_record
    r2 = store.append_factor_values(df.iloc[[1]], calendar=cal)
    assert r2.inserted == 1
    assert len(store.read_factor_values(factor_id="alpha_test")) == 2


def test_trailing_unterminated_ledger_line_allows_reads_and_subsequent_appends(tmp_path: Path) -> None:
    store = MarketFactorValueStore(tmp_path / "tail_store")
    df, id_rec, cal = _make_sample_batch(start_date="2026-01-05", end_date="2026-01-06")
    df_day1 = df.loc[df["session_id"] == "2026-01-05"].copy()
    df_day2 = df.loc[df["session_id"] == "2026-01-06"].copy()

    store.append_factor_values(df_day1, identity_record=id_rec, calendar=cal)
    assert len(store.read_factor_values(factor_id="alpha_test")) == len(df_day1)

    # Append an unterminated half-line (no trailing '\n') to batches.jsonl
    with store.batches_path.open("ab") as fh:
        fh.write(b'{"record_type":"batch","status":"comm')

    # Reader still returns all previously committed rows; verify_store reports the tail
    read_with_tail = store.read_factor_values(factor_id="alpha_test")
    assert len(read_with_tail) == len(df_day1)
    report = store.verify_store()
    assert report["ok"] is False
    assert len(report["corrupt_ledger_lines"]) == 1
    assert report["corrupt_ledger_lines"][0]["reason"] == "unterminated_line"

    # Subsequent append can proceed cleanly and heals the uncommitted tail
    r2 = store.append_factor_values(df_day2, identity_record=id_rec, calendar=cal)
    assert r2.inserted == len(df_day2)
    read_after = store.read_factor_values(factor_id="alpha_test")
    assert len(read_after) == len(df_day1) + len(df_day2)
    assert store.verify_store()["ok"] is True

    # Mid-file corrupt line (terminated by '\n') still raises ValueError
    with store.batches_path.open("ab") as fh:
        fh.write(b'{"broken":\n')
    with pytest.raises(ValueError, match="Corrupt ledger entries detected"):
        store.read_factor_values(factor_id="alpha_test")


def test_multimonth_partial_failure_cleans_up_replaced_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MarketFactorValueStore(tmp_path / "cleanup_store")
    cal = SessionCalendar("XSHG", "2026-01-30", "2026-02-02", rth_reference_calendar="XSHG")
    df_jan, id_rec, _ = _make_sample_batch(start_date="2026-01-30", end_date="2026-01-30", seed=7)
    df_feb, _, _ = _make_sample_batch(start_date="2026-02-02", end_date="2026-02-02", seed=8)
    fhash, payload = compute_factor_identity_hash(
        factor_id="alpha_test",
        factor_class="tests.SyntheticFactor",
        source_sha256="a" * 64,
        params={"window": 5},
        frequency="5min",
        session_view="ETH",
        analysis_mode="time_series",
        bucket_strategy="segment_anchored",
        calendar_hash=cal.calendar_hash,
        source_build_id="build-001",
        code_version="cv-test-1",
    )
    id_rec = build_identity_record(factor_identity_hash=fhash, payload=payload, code_version_source="explicit")
    multi_df = pd.concat([df_jan, df_feb], ignore_index=True)
    multi_df["factor_identity_hash"] = fhash
    multi_df["calendar_hash"] = cal.calendar_hash

    orig_replace = __import__("os").replace
    calls = {"count": 0}

    def flaky_replace(src, dst):
        calls["count"] += 1
        if calls["count"] == 2:
            raise OSError("simulated disk error on second month shard")
        return orig_replace(src, dst)

    monkeypatch.setattr("utils.market_factor.writer.os.replace", flaky_replace)
    with pytest.raises(OSError, match="simulated disk error"):
        store.append_factor_values(multi_df, identity_record=id_rec, calendar=cal)

    assert list(store.parquet_root.rglob("*.parquet")) == []
    assert store.verify_store()["ok"] is True


def _mp_external_append_worker(store_root: str, df_pickle_path: str, id_rec_json_path: str) -> None:
    store = MarketFactorValueStore(Path(store_root))
    cal = SessionCalendar("XSHG", "2026-01-05", "2026-01-09", rth_reference_calendar="XSHG")
    store.append_factor_values(pd.read_pickle(df_pickle_path), identity_record=json.loads(Path(id_rec_json_path).read_text(encoding="utf-8")), calendar=cal)


def _synth_slot(cal: SessionCalendar, slot_id: str) -> object:
    from types import SimpleNamespace
    from utils.slots.contracts import ExecutionProfile
    return SimpleNamespace(
        slot_id=slot_id, calendar=cal, bar_feed=SimpleNamespace(provider_kind="synthetic", uses_factor_adjusted_pricing=False),
        universe=None, aux_features=None, slot_config_hash="b" * 64, adjustment_policy="none", slot_data_fingerprint={"rev": "v1"},
        microstructure=SimpleNamespace(execution_profile=ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session")),
    )


class _FoldingTestFactor:
    session_view, data_frequency, output_frequency = "ETH", "1d", "1d"
    analysis_mode, slot_config_hash, source_revision, data_version = "cross_sectional", "b" * 64, "rev1", "v1"
    dynamic_pool_mode, use_dynamic_pool, universe_id, pit_factor_column, pit_window, pit_enabled = None, False, None, None, None, False
    def __init__(self, slot, start_date: str, end_date: str, factor_name: str = "fold_alpha") -> None:
        from types import SimpleNamespace
        self._frequency_route, self.slot, self.start_date, self.end_date, self.factor_name = SimpleNamespace(bar_grid=False), slot, start_date, end_date, factor_name


def test_source_build_id_folding_sensitivity_and_strict_conflict_ce4(tmp_path: Path) -> None:
    """CE-4 (I5): folded source_build_id tiers, hash sensitivity, and strict conflict."""
    from utils.market_factor.bridge import save_factor_values
    cal = SessionCalendar("XSHG", "2026-01-05", "2026-01-08", rth_reference_calendar="XSHG")
    sessions, insts = cal.sessions(), ["A.XSHG", "B.XSHG"]
    sids = sessions.strftime("%Y-%m-%d").tolist()
    panel = pd.DataFrame([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], index=pd.DatetimeIndex(sessions), columns=insts)
    factor = _FoldingTestFactor(_synth_slot(cal, "ce4_slot"), "2026-01-05", "2026-01-08")
    store = MarketFactorValueStore(tmp_path / "ce4_store")

    r_uniform = save_factor_values(factor, store, factor_values=panel, factor_params={})
    assert isinstance(json.loads(store.list_identities(factor_identity_hash=r_uniform.factor_identity_hash).iloc[0].identity_payload_json)["source_identity"]["source_build_id"], str)
    assert save_factor_values(factor, store, factor_values=panel, factor_params={}).skipped == 8
    with pytest.raises(FactorValueConflictError):
        save_factor_values(factor, store, factor_values=panel.assign(**{"A.XSHG": 999.0}), factor_params={})

    r_inst = save_factor_values(factor, store, factor_values=panel, factor_params={}, source_build_ids={"A.XSHG": "bA", "B.XSHG": "bB"})
    assert json.loads(store.list_identities(factor_identity_hash=r_inst.factor_identity_hash).iloc[0].identity_payload_json)["source_identity"]["source_build_id"] == {"A.XSHG": "bA", "B.XSHG": "bB"}

    per_sess_a = {(inst, sid): "b1" for inst in insts for sid in sids}
    per_sess_b = dict(per_sess_a) | {("B.XSHG", sids[-1]): "b2"}
    r_sess_a = save_factor_values(factor, store, factor_values=panel, factor_params={}, source_build_ids=per_sess_a)
    r_sess_b = save_factor_values(factor, store, factor_values=panel, factor_params={}, source_build_ids=per_sess_b)
    assert r_sess_a.factor_identity_hash != r_sess_b.factor_identity_hash
    sb_b = json.loads(store.list_identities(factor_identity_hash=r_sess_b.factor_identity_hash).iloc[0].identity_payload_json)["source_identity"]["source_build_id"]
    assert sb_b["format"] == "per_session_sha256.v1" and sb_b["pair_count"] == len(per_sess_b)

    assert save_factor_values(factor, store, factor_values=panel, factor_params={}, source_build_ids=per_sess_a, identity_scope="incremental").inserted == 8
    with pytest.raises(ValueError, match="source_build_id changed"):
        save_factor_values(factor, store, factor_values=panel, factor_params={}, source_build_ids=per_sess_b, identity_scope="incremental")

    # Exact scope keeps distinct session coverage even with uniform source_build_id (B3)
    exact_store = MarketFactorValueStore(tmp_path / "ce4_exact_cov")
    f_cov = _FoldingTestFactor(_synth_slot(cal, "ce4_slot"), "2026-01-05", "2026-01-08", "cov_alpha")
    r_full = save_factor_values(f_cov, exact_store, factor_values=panel, factor_params={}, source_build_ids="b")
    sub_panel = panel.iloc[1:].copy(); sub_panel.iloc[0, 0] = 999.0
    r_sub = save_factor_values(f_cov, exact_store, factor_values=sub_panel, factor_params={}, source_build_ids="b")
    assert r_sub.factor_identity_hash != r_full.factor_identity_hash and r_sub.inserted == 6
    assert store.verify_store()["ok"] is True


def test_legacy_nested_builds_compat_and_16_factor_compact_ledger_ce5(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CE-5: legacy nested_builds identities (direct & bridge retry) remain readable; 16 new factors stay compact."""
    from utils.market_factor import bridge
    cal = SessionCalendar("XSHG", "2026-01-05", "2026-01-16", rth_reference_calendar="XSHG")
    sessions, insts = cal.sessions(), [f"S{i:02d}.XSHG" for i in range(5)]
    sids = sessions.strftime("%Y-%m-%d").tolist()

    legacy_store = MarketFactorValueStore(tmp_path / "legacy_nested")
    fhash, payload = compute_factor_identity_hash(
        factor_id="legacy_nested_alpha", factor_class="tests.LegacyNested", source_sha256="a" * 64, params={"w": 5},
        frequency="1d", session_view="ETH", analysis_mode="cross_sectional", bucket_strategy="session",
        calendar_hash=cal.calendar_hash, source_build_id={inst: {sid: "legacy-build-hash" for sid in sids} for inst in insts},
        slot_id="legacy_slot", slot_config_hash="b" * 64, adjustment_policy="none", slot_data_fingerprint={"rev": "v0"}, code_version="cv-legacy",
    )
    id_rec = build_identity_record(factor_identity_hash=fhash, payload=payload, code_version_source="explicit")
    grid = cal.bar_grid("1d", view="ETH")
    legacy_df = pd.concat([grid.assign(
        factor_id="legacy_nested_alpha", factor_identity_hash=fhash, frequency="1d", session_view="ETH", instrument_id=inst,
        factor_value=np.arange(len(grid), dtype=float), source_build_id="legacy-build-hash", calendar_hash=cal.calendar_hash,
        code_version="cv-legacy", created_at=pd.Timestamp("2026-02-01", tz="UTC"), batch_id="legacy-b1",
    ) for inst in insts], ignore_index=True)
    assert legacy_store.append_factor_values(legacy_df, identity_record=id_rec, calendar=cal).inserted == len(legacy_df)
    assert legacy_store.verify_store()["ok"] is True and len(legacy_store.plan_read(factor_identity_hash=fhash).shard_paths) == 1
    assert len(legacy_store.read_factor_values(factor_identity_hash=fhash)) == len(legacy_df)
    assert legacy_store.append_factor_values(legacy_df, calendar=cal).skipped == len(legacy_df)

    retry_store = MarketFactorValueStore(tmp_path / "legacy_bridge_retry")
    f_retry = _FoldingTestFactor(_synth_slot(cal, "ce5_slot"), "2026-01-05", "2026-01-16", "retry_alpha")
    p_retry = pd.DataFrame({"X": [1.0, 2.0, 3.0]}, index=cal.sessions()[:3])
    real_hash = bridge.compute_factor_identity_hash
    def legacy_hash(**kwargs):
        kwargs["source_identity"], kwargs["source_build_id"] = {"identity_scope": "exact"}, {"X": {s: "b" for s in p_retry.index.strftime("%Y-%m-%d")}}
        return real_hash(**kwargs)
    opts = dict(factor_values=p_retry, factor_params={}, source_build_ids="b")
    with monkeypatch.context() as m:
        m.setattr(bridge, "compute_factor_identity_hash", legacy_hash)
        old_r = bridge.save_factor_values(f_retry, retry_store, **opts)
    new_r = bridge.save_factor_values(f_retry, retry_store, **opts)
    assert new_r.factor_identity_hash == old_r.factor_identity_hash and (new_r.inserted, new_r.skipped) == (0, 3) and len(retry_store.list_identities()) == 1

    compact_store, slot = MarketFactorValueStore(tmp_path / "compact_16"), _synth_slot(cal, "ce5_slot")
    panel = pd.DataFrame(np.ones((len(sessions), len(insts)), dtype=float), index=pd.DatetimeIndex(sessions), columns=insts)
    for idx in range(16):
        bridge.save_factor_values(_FoldingTestFactor(slot, "2026-01-05", "2026-01-16", f"compact_f{idx:02d}"), compact_store, factor_values=panel, factor_params={"idx": idx})
    assert compact_store.identities_path.stat().st_size < 100_000 and compact_store.verify_store()["ok"] is True
    assert all(isinstance(json.loads(json.loads(line)["identity_payload_json"])["source_identity"]["source_build_id"], str) for line in compact_store.identities_path.read_text(encoding="utf-8").splitlines())


@pytest.mark.parametrize("large_ledger", [False, True], ids=["small_file", "large_file"])
def test_ledger_cache_cross_instance_and_mutation_ce6(tmp_path: Path, large_ledger: bool) -> None:
    """CE-6 & R1-B2: cross-instance appends and threshold-spanning file mutations match uncached reads."""
    from utils.market_factor.ledger import _FULL_HASH_THRESHOLD, _read_jsonl, _read_jsonl_cached
    if not large_ledger:
        store_dir = tmp_path / "ce6_instances"
        store_a, store_b = MarketFactorValueStore(store_dir), MarketFactorValueStore(store_dir)
        df, id_rec, cal = _make_sample_batch(start_date="2026-01-05", end_date="2026-01-09")
        sessions = sorted(df["session_id"].unique().tolist())
        df1, df2 = df.loc[df["session_id"] == sessions[0]].copy(), df.loc[df["session_id"] == sessions[1]].copy()
        store_a.append_factor_values(df1, identity_record=id_rec, calendar=cal)
        assert len(store_a.read_factor_values(factor_id="alpha_test")) == len(df1)
        df2_alt, id_rec2, _ = _make_sample_batch(factor_id="alpha_test_2", start_date="2026-01-05", end_date="2026-01-09")
        store_b.append_factor_values(df2_alt.loc[df2_alt["session_id"] == sessions[1]].copy(), identity_record=id_rec2, calendar=cal)
        store_b.append_factor_values(df2, identity_record=id_rec, calendar=cal)
        assert len(store_a.list_identities()) == 2 and len(store_a.read_factor_values(factor_id="alpha_test")) == len(df1) + len(df2)

    p = tmp_path / f"mut_{large_ledger}.jsonl"
    pad = (_FULL_HASH_THRESHOLD + 1) if large_ledger else 100
    p.write_bytes(b'{"x": 1, "pad": "' + b"x" * pad + b'"}\n')
    assert (p.stat().st_size > _FULL_HASH_THRESHOLD) is large_ledger
    assert _read_jsonl_cached(p) == _read_jsonl(p) and _read_jsonl_cached(p)[0][0]["x"] == 1
    with p.open("r+b") as fh:
        fh.seek(6); fh.write(b"2")
    assert _read_jsonl_cached(p) == _read_jsonl(p) and _read_jsonl_cached(p)[0][0]["x"] == 2
    with p.open("ab") as fh:
        fh.write(b'{"x":3}\n')
    assert _read_jsonl_cached(p) == _read_jsonl(p)
    with p.open("r+b") as fh:
        fh.seek(0); fh.write(b"!")
    with p.open("ab") as fh:
        fh.write(b'{"x":4}\n')
    corrupted = _read_jsonl_cached(p)
    assert corrupted == _read_jsonl(p) and len(corrupted[1]) == 1


@pytest.mark.slow
def test_ledger_cache_cross_process_append_ce6(tmp_path: Path) -> None:
    """CE-6: ledger cache detects cross-process spawn appends immediately."""
    store_dir = tmp_path / "ce6_mp"
    store_a = MarketFactorValueStore(store_dir)
    df, id_rec, cal = _make_sample_batch(start_date="2026-01-05", end_date="2026-01-09")
    sessions = sorted(df["session_id"].unique().tolist())
    df1, df2 = df.loc[df["session_id"] == sessions[0]].copy(), df.loc[df["session_id"] == sessions[1]].copy()
    store_a.append_factor_values(df1, identity_record=id_rec, calendar=cal)
    assert len(store_a.read_factor_values(factor_id="alpha_test")) == len(df1)

    df2_pkl, id_json = tmp_path / "df2.pkl", tmp_path / "id_rec.json"
    df2.to_pickle(df2_pkl); id_json.write_text(json.dumps(id_rec), encoding="utf-8")
    proc = multiprocessing.get_context("spawn").Process(target=_mp_external_append_worker, args=(str(store_dir), str(df2_pkl), str(id_json)))
    proc.start(); proc.join(timeout=30); assert proc.exitcode == 0
    assert len(store_a.read_factor_values(factor_id="alpha_test")) == len(df1) + len(df2)
    bad2 = df2.iloc[[0]].copy(); bad2["factor_value"] = float(bad2["factor_value"].iloc[0]) + 10.0
    with pytest.raises(FactorValueConflictError):
        store_a.append_factor_values(bad2, calendar=cal)


@pytest.fixture(scope="module")
def _reuse_public_slot_schedules():
    """Reuse immutable PMC schedule tuples across F1/F2 calls within the same worker."""
    from functools import cache
    from utils import session_calendar

    build_schedule = session_calendar._schedule

    @cache
    def cached_schedule(
        name: str, start: pd.Timestamp, end: pd.Timestamp, overrides_json: str,
    ) -> tuple[tuple[tuple[str, tuple[session_calendar.Segment, ...]], ...], str]:
        sessions, timezone = build_schedule(name, start, end, json.loads(overrides_json))
        return tuple(sessions.items()), timezone

    def fresh_schedule(
        name: str, start: pd.Timestamp, end: pd.Timestamp, overrides: dict,
    ) -> tuple[dict[str, tuple[session_calendar.Segment, ...]], str]:
        sessions, timezone = cached_schedule(name, start, end, json.dumps(overrides, sort_keys=True))
        return dict(sessions), timezone

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(session_calendar, "_schedule", fresh_schedule)
        yield


# Real 36y XSHG and 63y XNYS public slot spans take ~2.3-2.9s on cold xdist workers,
# so only those multi-decade PMC cases are marked slow while 2y Binance & F3/F4 stay in --fast.
_PATHLESS_PUBLIC_SLOTS = [
    pytest.param(
        "config/markets/cn_index_akshare_v1/slots/1d.yaml",
        "1d",
        "000300.XSHG",
        "2026-01-05T07:00:00Z",
        "2026-01-05",
        "2026-01-06",
        id="cn_index_akshare_v1_1d",
        marks=pytest.mark.slow,
    ),
    pytest.param(
        "config/markets/crypto_binance_spot_v1/slots/1d.yaml",
        "1d",
        "BTCUSDT.BINANCE",
        "2026-01-06T00:00:00Z",
        "2026-01-05",
        "2026-01-06",
        id="crypto_binance_spot_v1_1d",
    ),
    pytest.param(
        "config/markets/crypto_binance_spot_v1/slots/1min.yaml",
        "1min",
        "BTCUSDT.BINANCE",
        "2026-01-05T00:00:00Z",
        "2026-01-05",
        "2026-01-06",
        id="crypto_binance_spot_v1_1min",
    ),
    pytest.param(
        "config/markets/kf_us_portfolios_v1/slots/1d.yaml",
        "1d",
        "AGRIC_VW.KFDL",
        "2026-01-05T21:00:00Z",
        "2026-01-05",
        "2026-01-06",
        id="kf_us_portfolios_v1_1d",
        marks=pytest.mark.slow,
    ),
]


@pytest.mark.parametrize(
    "slot_rel, frequency, instrument_id, timestamp_utc, session_id, _bad_session_id",
    _PATHLESS_PUBLIC_SLOTS,
)
def test_write_factor_values_pathless_public_slot_f1(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    _reuse_public_slot_schedules: None,
    slot_rel: str,
    frequency: str,
    instrument_id: str,
    timestamp_utc: str,
    session_id: str,
    _bad_session_id: str,
) -> None:
    """(F1): pathless declarative SlotConfig resolves standalone calendar without bar_feed init."""
    import slots as slots_pkg

    def _forbid_bar_feed_init(*_args, **_kwargs):
        raise AssertionError("bar_feed must not be initialized for self-contained calendar")

    monkeypatch.setattr(slots_pkg, "build_slot_from_config", _forbid_bar_feed_init)

    slot_path = Path(__file__).resolve().parents[1] / slot_rel
    csv_path = tmp_path / "factor.csv"
    pd.DataFrame(
        {
            "timestamp_utc": [timestamp_utc],
            "instrument_id": [instrument_id],
            "session_id": [session_id],
            "factor_value": [1.25],
        }
    ).to_csv(csv_path, index=False)

    store_dir = tmp_path / "store"
    rc = harness_main(
        [
            "write-factor-values",
            "--factor-values-store",
            str(store_dir),
            "--input",
            str(csv_path),
            "--factor-id",
            "alpha_pathless",
            "--frequency",
            frequency,
            "--analysis-mode",
            "time_series",
            "--slot-config",
            str(slot_path),
            "--slot-data-fingerprint",
            '{"snapshot":"v1"}',
            "--factor-source-sha256",
            "a" * 64,
            "--output-root",
            str(tmp_path / "out"),
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0, payload
    assert payload["metrics"]["inserted"] == 1
    stored = MarketFactorValueStore(store_dir).read_factor_values(factor_id="alpha_pathless")
    assert len(stored) == 1
    assert stored["session_id"].tolist() == [session_id]


@pytest.mark.parametrize(
    "slot_rel, frequency, instrument_id, timestamp_utc, _session_id, bad_session_id",
    _PATHLESS_PUBLIC_SLOTS,
)
def test_write_factor_values_pathless_public_slot_rejects_bad_session_id_f2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    _reuse_public_slot_schedules: None,
    slot_rel: str,
    frequency: str,
    instrument_id: str,
    timestamp_utc: str,
    _session_id: str,
    bad_session_id: str,
) -> None:
    """(F2 / I2): pathless declarative SlotConfig still rejects mismatched session_id."""
    slot_path = Path(__file__).resolve().parents[1] / slot_rel
    csv_path = tmp_path / "bad_session.csv"
    pd.DataFrame(
        {
            "timestamp_utc": [timestamp_utc],
            "instrument_id": [instrument_id],
            "session_id": [bad_session_id],
            "factor_value": [1.25],
        }
    ).to_csv(csv_path, index=False)

    store_dir = tmp_path / "store"
    rc = harness_main(
        [
            "write-factor-values",
            "--factor-values-store",
            str(store_dir),
            "--input",
            str(csv_path),
            "--factor-id",
            "alpha_bad_sess",
            "--frequency",
            frequency,
            "--analysis-mode",
            "time_series",
            "--slot-config",
            str(slot_path),
            "--slot-data-fingerprint",
            '{"snapshot":"v1"}',
            "--factor-source-sha256",
            "a" * 64,
            "--output-root",
            str(tmp_path / "out"),
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert rc == 2, payload
    assert "session_id mismatch" in payload["metrics"]["message"]
    assert MarketFactorValueStore(store_dir).read_factor_values().empty


def test_factor_value_calendar_legacy_duckdb_table_path_parity_f3(tmp_path: Path) -> None:
    """(F3 / I2): explicit options.path duckdb_table Slot matches build_slot_from_config calendar."""
    from types import SimpleNamespace
    from slots import build_slot_from_config
    from tools.agent_harness.handlers.storage import _factor_value_calendar
    from utils.market_db import init_market_db, load_market_db_profile_yaml

    root = Path(__file__).resolve().parents[1]
    profile = load_market_db_profile_yaml(root / "config/markets/us_equity/database.yaml")
    db_path = tmp_path / "us_legacy.duckdb"
    init_market_db(db_path, profile)

    slot_cfg = tmp_path / "slot_legacy.json"
    slot_cfg.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "slot_id": "us_legacy_slot",
                "market_domain": "us_equity",
                "calendar": {
                    "provider": "pmc",
                    "options": {"calendar_id": "XNYS", "start": "2026-01-05", "end": "2026-01-09"},
                },
                "bar_feed": {
                    "provider": "duckdb_table",
                    "options": {
                        "path": db_path.name,
                        "table": "bars",
                        "frequency": "1d",
                        "timestamp_anchor": "bar_end",
                        "source_timezone": "America/New_York",
                        "volume_mode": "interval",
                        "data_version": "v1",
                        "column_mapping": {
                            "instrument_id": "instrument_id",
                            "timestamp": "timestamp",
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
                    "options": {"instruments": {"AAPL.XNAS": {"asset_class": "equity", "currency": "USD"}}},
                },
                "aux_features": {"provider": "none"},
                "microstructure": {"provider": "open"},
                "execution_profile": {
                    "entry_price_field": "close",
                    "exit_price_field": "close",
                    "min_entry_offset_bars": 0,
                    "exit_adjustment": 0,
                    "return_unit": "decimal",
                    "gap_rule": "endpoints_only",
                    "boundary_policy": "cross_session",
                },
            }
        ),
        encoding="utf-8",
    )
    ref_cal = build_slot_from_config(slot_cfg).calendar
    args = SimpleNamespace(
        slot_id=None,
        slot_config_hash=None,
        adjustment_policy=None,
        adjust=None,
        slot_data_fingerprint=None,
        slot_config=str(slot_cfg),
        slot_db=None,
        calendar=None,
        calendar_start=None,
        calendar_end=None,
        rth_reference_calendar=None,
    )
    got_cal, slot_meta = _factor_value_calendar(args)
    assert slot_meta["slot_id"] == "us_legacy_slot"
    assert got_cal.calendar_hash == ref_cal.calendar_hash
    assert got_cal.timezone == ref_cal.timezone
    assert list(got_cal.sessions()) == list(ref_cal.sessions())


def test_write_factor_values_duckdb_table_missing_calendar_bounds_f4(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """(F4): missing start/end resolves via --market-db and fails cleanly with exit 2 otherwise."""
    from utils.market_db import init_market_db, load_market_db_profile_yaml

    root = Path(__file__).resolve().parents[1]
    profile = load_market_db_profile_yaml(root / "config/markets/us_equity/database.yaml")
    db_path = tmp_path / "us_market.duckdb"
    init_market_db(db_path, profile)

    slot_cfg = tmp_path / "slot_unbound.json"
    slot_cfg.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "slot_id": "us_unbound_slot",
                "market_domain": "us_equity",
                "calendar": {"provider": "pmc", "options": {"calendar_id": "XNYS"}},
                "bar_feed": {
                    "provider": "duckdb_table",
                    "options": {
                        "table": "bars",
                        "frequency": "1d",
                        "timestamp_anchor": "bar_end",
                        "source_timezone": "America/New_York",
                        "volume_mode": "interval",
                        "data_version": "v1",
                        "column_mapping": {
                            "instrument_id": "instrument_id",
                            "timestamp": "timestamp",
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
                    "options": {"instruments": {"AAPL.XNAS": {"asset_class": "equity", "currency": "USD"}}},
                },
                "aux_features": {"provider": "none"},
                "microstructure": {"provider": "open"},
                "execution_profile": {
                    "entry_price_field": "close",
                    "exit_price_field": "close",
                    "min_entry_offset_bars": 0,
                    "exit_adjustment": 0,
                    "return_unit": "decimal",
                    "gap_rule": "endpoints_only",
                    "boundary_policy": "cross_session",
                },
            }
        ),
        encoding="utf-8",
    )

    csv_path = tmp_path / "us_factor.csv"
    pd.DataFrame(
        {
            "timestamp_utc": ["2026-01-05T21:00:00Z"],
            "instrument_id": ["AAPL.XNAS"],
            "session_id": ["2026-01-05"],
            "factor_value": [2.5],
        }
    ).to_csv(csv_path, index=False)

    base_args = [
        "write-factor-values",
        "--input",
        str(csv_path),
        "--factor-id",
        "alpha_f4",
        "--frequency",
        "1d",
        "--analysis-mode",
        "time_series",
        "--slot-data-fingerprint",
        '{"snapshot":"v1"}',
        "--factor-source-sha256",
        "a" * 64,
        "--output-root",
        str(tmp_path / "out"),
    ]

    # Case 2: neither --market-db nor options.path -> exit 2 with clear guidance
    err_store = tmp_path / "err_store"
    rc_err = harness_main([*base_args, "--factor-values-store", str(err_store), "--slot-config", str(slot_cfg)])
    err_payload = json.loads(capsys.readouterr().out)
    assert rc_err == 2, err_payload
    assert "--market-db" in err_payload["metrics"]["message"]
    assert "start" in err_payload["metrics"]["message"]

    # Passing --market-db without --slot-config also exits 2 cleanly
    rc_no_slot = harness_main(
        [*base_args, "--factor-values-store", str(err_store), "--calendar", "XNYS", "--market-db", profile.db_id]
    )
    no_slot_payload = json.loads(capsys.readouterr().out)
    assert rc_no_slot == 2, no_slot_payload
    assert "--market-db requires --slot-config" in no_slot_payload["metrics"]["message"]

    # Case 1: --market-db + QUANT_DATA_BINDINGS resolves calendar bounds from MarketDbProfile
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {profile.db_id: str(db_path)}}))
    ok_store = tmp_path / "ok_store"
    rc_ok = harness_main(
        [
            *base_args,
            "--factor-values-store",
            str(ok_store),
            "--slot-config",
            str(slot_cfg),
            "--market-db",
            profile.db_id,
        ]
    )
    ok_payload = json.loads(capsys.readouterr().out)
    assert rc_ok == 0, ok_payload
    assert ok_payload["metrics"]["inserted"] == 1
    first_day, last_day = profile.calendar_coverage.split("..")
    expected_cal = SessionCalendar("XNYS", first_day, last_day, rth_reference_calendar="XNYS")
    assert (
        json.loads(ok_payload["metrics"]["identity_record"]["identity_payload_json"])["calendar_hash"]
        == expected_cal.calendar_hash
    )


def _make_multimonth_daily_batch(
    start_date: str,
    end_date: str,
    *,
    instruments: tuple[str, ...] = ("000001.XSHE", "000002.XSHE", "600000.XSHG"),
    factor_id: str = "alpha_monthly",
    batch_id: str = "batch-monthly-001",
    seed: int = 2026,
) -> tuple[pd.DataFrame, dict, SessionCalendar]:
    cal = SessionCalendar("XSHG", start_date, end_date, rth_reference_calendar="XSHG")
    grid = cal.bar_grid("1d", view="ETH", bucket_strategy="session")
    now_ts = pd.Timestamp("2026-06-01T00:00:00Z")
    fhash, payload = compute_factor_identity_hash(
        factor_id=factor_id,
        factor_class="tests.SyntheticMonthlyFactor",
        source_sha256="c" * 64,
        params={"window": 10},
        frequency="1d",
        session_view="ETH",
        analysis_mode="cross_sectional",
        bucket_strategy="session",
        calendar_hash=cal.calendar_hash,
        source_build_id="build-monthly-1",
        code_version="cv-monthly-1",
    )
    id_rec = build_identity_record(
        factor_identity_hash=fhash,
        payload=payload,
        code_version_source="explicit",
        created_at=now_ts.isoformat(),
    )
    rng = np.random.default_rng(seed)
    n_sessions = len(grid)
    frames = []
    for inst in instruments:
        frames.append(
            pd.DataFrame(
                {
                    "factor_id": factor_id,
                    "factor_identity_hash": fhash,
                    "frequency": "1d",
                    "session_view": "ETH",
                    "instrument_id": inst,
                    "timestamp_utc": grid["timestamp_utc"],
                    "session_id": grid["session_id"],
                    "factor_value": rng.normal(0.0, 1.0, size=n_sessions),
                    "source_build_id": "build-monthly-1",
                    "calendar_hash": cal.calendar_hash,
                    "code_version": "cv-monthly-1",
                    "created_at": now_ts,
                    "batch_id": batch_id,
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True).dt.as_unit("ns")
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True).dt.as_unit("ns")
    return df, id_rec, cal


def test_writer_monthly_chunked_differential_parity_w1(tmp_path: Path) -> None:
    """W1 (NERE-3540): monthly chunked Arrow write matches legacy full-table take() across months/NaN/signed-zero."""
    from backtest_and_analysis.evaluation.acceptance_binding import compute_canonical_data_sha256
    from utils.market_factor.schema import DEFAULT_ROW_GROUP_SIZE, _EPOCH_NS_COLUMNS

    df, id_rec, cal = _make_multimonth_daily_batch("2025-11-26", "2026-02-06")
    alt_nan = np.array([0x7FF8000000000042], dtype=np.uint64).view(np.float64)[0]
    df.loc[0, "factor_value"] = np.nan
    df.loc[1, "factor_value"] = alt_nan
    df.loc[2, "factor_value"] = -0.0
    df.loc[3, "factor_value"] = +0.0
    unsorted_df = df.sample(frac=1.0, random_state=7).reset_index(drop=True)

    store_new = MarketFactorValueStore(tmp_path / "new_store")
    receipt_new = store_new.append_factor_values(unsorted_df, identity_record=id_rec, calendar=cal)
    assert receipt_new.inserted == len(df)
    assert receipt_new.skipped == 0

    # Build an independent reference store using the legacy full-table Arrow conversion + take(row_idx).
    store_ref = MarketFactorValueStore(tmp_path / "ref_store")
    store_ref.parquet_root.mkdir(parents=True, exist_ok=True)
    ref_sorted = (
        unsorted_df.assign(factor_value=canonical_float_bits(unsorted_df["factor_value"]).view(np.float64))
        .sort_values(["factor_identity_hash", "instrument_id", "timestamp_utc"], kind="mergesort")
        .reset_index(drop=True)
    )
    ref_sorted["year_month"] = ref_sorted["session_id"].str.slice(0, 7)
    full_table = pa.Table.from_pandas(
        ref_sorted.loc[:, list(LEAF_COLUMNS)], schema=LEAF_ARROW_SCHEMA, preserve_index=False,
    )
    for name, epoch_col in _EPOCH_NS_COLUMNS.items():
        full_table = full_table.append_column(epoch_col, full_table[name].cast(pa.int64()))

    ref_shards_meta = []
    ref_tables_by_ym: dict[str, pa.Table] = {}
    for ym, row_idx in ref_sorted.groupby("year_month", sort=True).indices.items():
        rel = Path(f"factor_id={receipt_new.factor_id}") / "frequency=1d" / f"year_month={ym}" / f"part-ref-{ym}.parquet"
        dest = store_ref.parquet_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shard_table = full_table.take(row_idx)
        pq.write_table(shard_table, str(dest), compression="zstd", row_group_size=DEFAULT_ROW_GROUP_SIZE)
        ref_tables_by_ym[str(ym)] = pq.read_table(dest)
        part_ts = ref_sorted["timestamp_utc"].array.asi8[row_idx]
        uniq_sids, counts = np.unique(ref_sorted["session_id"].to_numpy(copy=False)[row_idx], return_counts=True)
        ref_shards_meta.append(
            {
                "year_month": str(ym),
                "part_path": str(rel),
                "row_count": int(len(row_idx)),
                "has_epoch_ns": True,
                "sessions": {str(k): int(v) for k, v in zip(uniq_sids, counts)},
                "min_timestamp_ns": int(part_ts.min()),
                "max_timestamp_ns": int(part_ts.max()),
            }
        )
    store_ref.identities_path.write_text(json.dumps(id_rec, sort_keys=True) + "\n", encoding="utf-8")
    store_ref.batches_path.write_text(
        json.dumps(
            {
                "record_type": "batch",
                "status": "committed",
                "batch_id": receipt_new.batch_id,
                "factor_id": receipt_new.factor_id,
                "factor_identity_hash": receipt_new.factor_identity_hash,
                "slot_id": id_rec["slot_id"],
                "frequency": "1d",
                "session_view": "ETH",
                "row_count": len(ref_sorted),
                "created_at": receipt_new.created_at,
                "shards": ref_shards_meta,
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    expected_yms = ["2025-11", "2025-12", "2026-01", "2026-02"]
    new_batch_rec = json.loads(store_new.batches_path.read_text(encoding="utf-8").splitlines()[-1])
    assert [s["year_month"] for s in new_batch_rec["shards"]] == expected_yms
    for new_shard, ref_shard in zip(new_batch_rec["shards"], ref_shards_meta):
        ym = new_shard["year_month"]
        assert new_shard["row_count"] == ref_shard["row_count"]
        assert new_shard["sessions"] == ref_shard["sessions"]
        assert new_shard["min_timestamp_ns"] == ref_shard["min_timestamp_ns"]
        assert new_shard["max_timestamp_ns"] == ref_shard["max_timestamp_ns"]
        assert new_shard["has_epoch_ns"] is True
        new_table = pq.read_table(store_new.parquet_root / new_shard["part_path"])
        ref_table = ref_tables_by_ym[ym]
        assert new_table.column_names == ref_table.column_names
        assert new_table.schema.types == ref_table.schema.types
        new_pdf = new_table.to_pandas()
        ref_pdf = ref_table.to_pandas()
        assert np.array_equal(canonical_float_bits(new_pdf["factor_value"]), canonical_float_bits(ref_pdf["factor_value"]))
        pd.testing.assert_frame_equal(new_pdf, ref_pdf, check_exact=True)

    new_read = store_new.read_factor_values(factor_identity_hash=receipt_new.factor_identity_hash)
    ref_read = store_ref.read_factor_values(factor_identity_hash=receipt_new.factor_identity_hash)
    pd.testing.assert_frame_equal(new_read, ref_read, check_exact=True)
    assert np.array_equal(canonical_float_bits(new_read["factor_value"]), canonical_float_bits(ref_read["factor_value"]))
    assert store_new.verify_store()["ok"] is True
    assert store_ref.verify_store()["ok"] is True

    expected_grid = ref_sorted[["instrument_id", "timestamp_utc"]]
    sha_new = compute_canonical_data_sha256(
        store_new, factor_id=receipt_new.factor_id, factor_identity_hash=receipt_new.factor_identity_hash,
        expected_grid=expected_grid, batch_ids=[receipt_new.batch_id],
    )
    sha_ref = compute_canonical_data_sha256(
        store_ref, factor_id=receipt_new.factor_id, factor_identity_hash=receipt_new.factor_identity_hash,
        expected_grid=expected_grid, batch_ids=[receipt_new.batch_id],
    )
    assert sha_new == sha_ref


def test_writer_monthly_chunked_idempotency_conflict_and_rollback_w2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W2 (NERE-3540): multi-month idempotency, conflict detection, and mid-write failure rollback."""
    from utils.market_factor import writer as market_factor_writer

    df_all, id_rec, cal = _make_multimonth_daily_batch("2025-12-25", "2026-03-05", batch_id="w2-init")
    df_3m = df_all.loc[df_all["session_id"] < "2026-03-01"].copy()
    df_3m.loc[df_3m.index[0], "factor_value"] = -0.0

    store = MarketFactorValueStore(tmp_path / "w2_store")
    r1 = store.append_factor_values(df_3m, identity_record=id_rec, calendar=cal)
    assert r1.inserted == len(df_3m) and r1.skipped == 0 and len(r1.shards_written) == 3

    # 1) Exact idempotency (with -0.0 -> +0.0) and partial-overlap incremental append.
    replay = df_3m.copy()
    replay.loc[replay.index[0], "factor_value"] = +0.0
    replay["batch_id"] = "w2-replay"
    r2 = store.append_factor_values(replay, identity_record=id_rec, calendar=cal)
    assert r2.inserted == 0 and r2.skipped == len(df_3m) and r2.shards_written == ()

    # 2) Same-key value mutation raises FactorValueConflictError without writing shards.
    conflict_df = df_3m.copy()
    mid_idx = conflict_df.loc[conflict_df["session_id"].str.startswith("2026-01")].index[0]
    conflict_df.loc[mid_idx, "factor_value"] = float(np.nextafter(conflict_df.loc[mid_idx, "factor_value"], np.inf))
    conflict_df["batch_id"] = "w2-conflict"
    shards_before_conflict = sorted(store.parquet_root.rglob("*.parquet"))
    with pytest.raises(FactorValueConflictError) as exc_info:
        store.append_factor_values(conflict_df, identity_record=id_rec, calendar=cal)
    assert exc_info.value.conflict_count == 1
    assert sorted(store.parquet_root.rglob("*.parquet")) == shards_before_conflict

    # 3) Mid-batch shard failure on month 2 rolls back month 1 replaced shard, clears staging, keeps ledger clean.
    fail_store = MarketFactorValueStore(tmp_path / "w2_fail_store")
    real_write_table = market_factor_writer.pq.write_table
    call_count = {"n": 0}

    def fail_on_second_month(table, where, *args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise OSError("simulated disk error on month 2")
        return real_write_table(table, where, *args, **kwargs)

    monkeypatch.setattr(market_factor_writer.pq, "write_table", fail_on_second_month)
    with pytest.raises(OSError, match="simulated disk error on month 2"):
        fail_store.append_factor_values(df_3m, identity_record=id_rec, calendar=cal)

    assert call_count["n"] == 2
    assert list(fail_store.parquet_root.rglob("*.parquet")) == []
    assert [p for p in fail_store.root.iterdir() if p.name.startswith(".staging")] == []
    assert not fail_store.batches_path.exists() or fail_store.batches_path.read_text(encoding="utf-8") == ""
    assert not fail_store.identities_path.exists() or fail_store.identities_path.read_text(encoding="utf-8") == ""
    assert fail_store.verify_store()["ok"] is True


@pytest.fixture(scope="module")
def _b1_bar_grid_fixture(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, SessionCalendar, str, pd.DataFrame, pd.DataFrame]:
    db_path = tmp_path_factory.mktemp("b1_shared") / "b1_native.duckdb"
    cal, inst = _build_derived_factor_db(db_path, with_build=False)
    seed_factor = _MinuteMeanFactor(
        None,
        "minute_mean_b1",
        "2026-01-05",
        "2026-01-05",
        stock_pool=[inst],
        duckdb_path=str(db_path),
        data_frequency="5min",
        analysis_mode="time_series",
        session_view="ETH",
        data_version="v1",
        session_calendar=cal,
    )
    panel_orig = seed_factor.get_factor_values(force_recalculate=True)
    explicit_grid = seed_factor.market_bar_grid.copy()
    return db_path, cal, inst, panel_orig, explicit_grid


@pytest.mark.parametrize("attr_mode", ["matching", "stripped", "stale_empty"])
def test_save_factor_values_explicit_bar_grid_avoids_fetch_b1(
    tmp_path: Path,
    _b1_bar_grid_fixture: tuple[Path, SessionCalendar, str, pd.DataFrame, pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
    attr_mode: str,
) -> None:
    """B1 (NERE-3540): explicit bar_grid bypasses _fetch_market_bars and masks incomplete bars even over stale attrs."""
    from utils.contracts.factor_bridge import incomplete_bar_keys
    from utils.market_factor import save_factor_values

    db_path, cal, inst, panel_orig, base_grid = _b1_bar_grid_fixture

    def _make_factor() -> _MinuteMeanFactor:
        return _MinuteMeanFactor(
            None,
            "minute_mean_b1",
            "2026-01-05",
            "2026-01-05",
            stock_pool=[inst],
            duckdb_path=str(db_path),
            data_frequency="5min",
            analysis_mode="time_series",
            session_view="ETH",
            data_version="v1",
            session_calendar=cal,
        )

    explicit_grid = base_grid.copy()
    # Mark two populated bars incomplete in the bar_grid to verify incomplete_bar_keys masking parity.
    explicit_grid["is_complete"] = True
    populated_ts = panel_orig[inst].dropna().index
    incomplete_timestamps = {populated_ts[0], populated_ts[5]}
    explicit_grid.loc[explicit_grid["timestamp_utc"].isin(incomplete_timestamps), "is_complete"] = False

    panel = panel_orig.copy()
    panel.attrs = dict(panel_orig.attrs)
    if attr_mode == "stripped":
        panel.attrs.pop("incomplete_bar_keys", None)
    elif attr_mode == "stale_empty":
        # Gate 1 R1 P1-1: real Bar panels carry incomplete_bar_keys=(); explicit grid is_complete must still mask.
        panel.attrs["incomplete_bar_keys"] = ()
    else:
        panel.attrs["incomplete_bar_keys"] = incomplete_bar_keys(explicit_grid)

    panel_ref = panel_orig.copy()
    panel_ref.attrs = {**panel_orig.attrs, "incomplete_bar_keys": incomplete_bar_keys(explicit_grid)}
    factor_ref = _make_factor()
    factor_ref.market_bar_grid = explicit_grid
    store_ref = MarketFactorValueStore(tmp_path / "store_ref")
    receipt_ref = save_factor_values(factor_ref, store_ref, factor_values=panel_ref)

    # Fresh factor with market_bar_grid=None and market_calendars=None must never call _fetch_market_bars().
    factor_explicit = _make_factor()
    factor_explicit.market_bar_grid = None
    factor_explicit.market_calendars = None
    fetch_calls = {"n": 0}

    def _forbid_fetch() -> pd.DataFrame:
        fetch_calls["n"] += 1
        raise AssertionError("_fetch_market_bars must not be called when explicit bar_grid is passed")

    monkeypatch.setattr(factor_explicit, "_fetch_market_bars", _forbid_fetch)
    store_explicit = MarketFactorValueStore(tmp_path / "store_explicit")
    # Also verify non-ns UTC precision (us) is normalized cleanly without losing masking parity.
    grid_us = explicit_grid.assign(timestamp_utc=explicit_grid["timestamp_utc"].dt.as_unit("us"))
    receipt_explicit = save_factor_values(
        factor_explicit, store_explicit, factor_values=panel, bar_grid=grid_us,
    )

    assert fetch_calls["n"] == 0
    assert receipt_explicit.factor_identity_hash == receipt_ref.factor_identity_hash
    assert receipt_explicit.inserted == receipt_ref.inserted

    df_ref = store_ref.read_factor_values(factor_identity_hash=receipt_ref.factor_identity_hash)
    df_exp = store_explicit.read_factor_values(factor_identity_hash=receipt_explicit.factor_identity_hash)
    assert np.array_equal(canonical_float_bits(df_exp["factor_value"]), canonical_float_bits(df_ref["factor_value"]))
    pd.testing.assert_frame_equal(
        df_exp.drop(columns=["created_at", "batch_id"]),
        df_ref.drop(columns=["created_at", "batch_id"]),
        check_exact=True,
    )
    masked_vals = df_exp.loc[df_exp["timestamp_utc"].isin(incomplete_timestamps), "factor_value"]
    assert len(masked_vals) == len(incomplete_timestamps) and masked_vals.isna().all()
    assert df_exp.loc[~df_exp["timestamp_utc"].isin(incomplete_timestamps), "factor_value"].notna().sum() > 0

    if attr_mode == "stripped":
        # Explicit bar_grid takes priority over a stale factor.market_bar_grid (all is_complete=True).
        factor_override = _make_factor()
        factor_override.market_bar_grid = explicit_grid.assign(is_complete=True)
        monkeypatch.setattr(factor_override, "_fetch_market_bars", _forbid_fetch)
        store_override = MarketFactorValueStore(tmp_path / "store_override")
        r_override = save_factor_values(factor_override, store_override, factor_values=panel, bar_grid=explicit_grid)
        df_override = store_override.read_factor_values(factor_identity_hash=r_override.factor_identity_hash)
        assert df_override.loc[df_override["timestamp_utc"].isin(incomplete_timestamps), "factor_value"].isna().all()
        assert fetch_calls["n"] == 0
    elif attr_mode == "matching":
        # Minimal 3-column explicit bar_grid without is_complete still respects panel.attrs['incomplete_bar_keys'].
        factor_min = _make_factor()
        factor_min.market_bar_grid = None
        monkeypatch.setattr(factor_min, "_fetch_market_bars", _forbid_fetch)
        store_min = MarketFactorValueStore(tmp_path / "store_min")
        minimal_grid = explicit_grid[["timestamp_utc", "instrument_id", "session_id"]].copy()
        r_min = save_factor_values(factor_min, store_min, factor_values=panel, bar_grid=minimal_grid)
        df_min = store_min.read_factor_values(factor_identity_hash=r_min.factor_identity_hash)
        assert df_min.loc[df_min["timestamp_utc"].isin(incomplete_timestamps), "factor_value"].isna().all()
        assert fetch_calls["n"] == 0
    else:
        # When both explicit bar_grid and factor.market_bar_grid are None, fallback to _fetch_market_bars still works.
        factor_fallback = _make_factor()
        factor_fallback.market_bar_grid = None
        fallback_calls = {"n": 0}
        orig_fetch = factor_fallback._fetch_market_bars

        def _count_fetch() -> pd.DataFrame:
            fallback_calls["n"] += 1
            return orig_fetch()

        monkeypatch.setattr(factor_fallback, "_fetch_market_bars", _count_fetch)
        store_fallback = MarketFactorValueStore(tmp_path / "store_fallback")
        assert save_factor_values(factor_fallback, store_fallback, factor_values=panel_orig).inserted == len(panel_orig)
        assert fallback_calls["n"] == 1


@pytest.mark.parametrize("calendar_source", ["mapping_override", "metadata_default"])
def test_save_factor_values_explicit_bar_grid_preserves_instrument_calendar_b1(
    tmp_path: Path,
    _b1_bar_grid_fixture: tuple[Path, SessionCalendar, str, pd.DataFrame, pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
    calendar_source: str,
) -> None:
    """Gate 1 R1 P1-2 (NERE-3540): explicit bar_grid resolves per-instrument calendars matching implicit load."""
    from utils.market_factor import save_factor_values

    db_path, _, inst, _, _ = _b1_bar_grid_fixture
    declared_cal = SessionCalendar("XSHG", "2025-12-29", "2026-01-09", rth_reference_calendar="XSHG")
    cal_arg = {inst: declared_cal} if calendar_source == "mapping_override" else None

    def _make_factor() -> _MinuteMeanFactor:
        return _MinuteMeanFactor(
            None,
            f"minute_calendar_{calendar_source}",
            "2026-01-05",
            "2026-01-05",
            stock_pool=[inst],
            duckdb_path=str(db_path),
            data_frequency="5min",
            analysis_mode="time_series",
            session_view="ETH",
            data_version="v1",
            session_calendar=cal_arg,
        )

    loaded, fresh = _make_factor(), _make_factor()
    panel = loaded.get_factor_values(force_recalculate=True)
    reference = save_factor_values(loaded, MarketFactorValueStore(tmp_path / "ref"), factor_values=panel)
    monkeypatch.setattr(fresh, "_fetch_market_bars", lambda: pytest.fail("unexpected fetch"))

    store = MarketFactorValueStore(tmp_path / "explicit")
    result = save_factor_values(fresh, store, factor_values=panel, bar_grid=loaded.market_bar_grid)
    rows = store.read_factor_values(factor_identity_hash=result.factor_identity_hash)
    ref_rows = MarketFactorValueStore(tmp_path / "ref").read_factor_values(
        factor_identity_hash=reference.factor_identity_hash,
    )
    assert result.factor_identity_hash == reference.factor_identity_hash
    assert not rows.empty
    if calendar_source == "mapping_override":
        assert rows["calendar_hash"].eq(declared_cal.calendar_hash).all()
    else:
        assert rows["calendar_hash"].tolist() == ref_rows["calendar_hash"].tolist()


@pytest.mark.parametrize(
    "case, exc_type, match",
    [
        ("non_df", TypeError, "DataFrame"),
        ("empty_no_cols", ValueError, "missing required columns"),
        ("empty_with_cols", ValueError, "must not be empty"),
        ("missing_session_id", ValueError, "session_id"),
        ("missing_instrument_id", ValueError, "instrument_id"),
        ("missing_timestamp_utc", ValueError, "timestamp_utc"),
        ("naive_timestamp", ValueError, "timezone-aware UTC"),
        ("non_utc_timestamp", ValueError, "timezone-aware UTC"),
        ("nat_timestamp", ValueError, "NaT"),
        ("null_session_id", ValueError, "must not contain nulls"),
        ("duplicate_cols", ValueError, "unique"),
    ],
)
def test_save_factor_values_explicit_bar_grid_validation_b1(
    tmp_path: Path,
    _b1_bar_grid_fixture: tuple[Path, SessionCalendar, str, pd.DataFrame, pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    exc_type: type[Exception],
    match: str,
) -> None:
    """B1 (NERE-3540): malformed explicit bar_grid fails fast with clear ValueError/TypeError before any fetch."""
    from utils.market_factor import save_factor_values

    db_path, cal, inst, _, _ = _b1_bar_grid_fixture
    factor = _MinuteMeanFactor(
        None, "minute_mean_b1_val", "2026-01-05", "2026-01-05",
        stock_pool=[inst], duckdb_path=str(db_path), data_frequency="5min",
        analysis_mode="time_series", session_view="ETH", data_version="v1", session_calendar=cal,
    )
    valid_grid = pd.DataFrame(
        {
            "timestamp_utc": pd.DatetimeIndex([pd.Timestamp("2026-01-05T01:30:00Z")]),
            "instrument_id": [inst],
            "session_id": ["2026-01-05"],
        }
    )
    if case == "non_df":
        bad_grid: object = {"timestamp_utc": [], "instrument_id": [], "session_id": []}
    elif case == "empty_no_cols":
        bad_grid = pd.DataFrame()
    elif case == "empty_with_cols":
        bad_grid = valid_grid.iloc[:0].copy()
    elif case == "missing_session_id":
        bad_grid = valid_grid.drop(columns=["session_id"])
    elif case == "missing_instrument_id":
        bad_grid = valid_grid.drop(columns=["instrument_id"])
    elif case == "missing_timestamp_utc":
        bad_grid = valid_grid.drop(columns=["timestamp_utc"])
    elif case == "naive_timestamp":
        bad_grid = valid_grid.assign(timestamp_utc=valid_grid["timestamp_utc"].dt.tz_localize(None))
    elif case == "non_utc_timestamp":
        bad_grid = valid_grid.assign(timestamp_utc=valid_grid["timestamp_utc"].dt.tz_convert("Asia/Shanghai"))
    elif case == "nat_timestamp":
        bad_grid = valid_grid.assign(timestamp_utc=pd.Series([pd.NaT], dtype="datetime64[ns, UTC]"))
    elif case == "null_session_id":
        bad_grid = valid_grid.assign(session_id=[None])
    else:
        bad_grid = pd.concat([valid_grid, valid_grid[["session_id"]]], axis=1)

    monkeypatch.setattr(
        factor, "_fetch_market_bars", lambda: (_ for _ in ()).throw(AssertionError("should fail before fetch")),
    )
    store = MarketFactorValueStore(tmp_path / "store_val")
    with pytest.raises(exc_type, match=match):
        save_factor_values(factor, store, bar_grid=bad_grid)  # type: ignore[arg-type]


def test_writer_monthly_chunked_peak_memory_bound_m1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M1 (NERE-3540): 24-month write converts one month at a time with dramatically lower peak allocation than full-table."""
    import gc
    import tracemalloc
    from utils.market_factor import writer as market_factor_writer
    from utils.market_factor.schema import _EPOCH_NS_COLUMNS

    instruments = tuple(f"{i:06d}.XSHG" for i in range(40))
    df, id_rec, cal = _make_multimonth_daily_batch(
        "2024-01-02", "2025-12-31", instruments=instruments, batch_id="m1-24m",
    )
    month_counts = df["session_id"].str.slice(0, 7).value_counts()
    assert len(month_counts) == 24
    max_single_month_rows = int(month_counts.max())

    # Warm up PyArrow pandas conversion helpers once so import overhead is excluded.
    _warm = pa.Table.from_pandas(df.iloc[:1].loc[:, list(LEAF_COLUMNS)], schema=LEAF_ARROW_SCHEMA, preserve_index=False)
    del _warm
    pool = pa.default_memory_pool()
    pool.release_unused()
    gc.collect()

    # Baseline: legacy full-table pa.Table.from_pandas + epoch_ns cast.
    tracemalloc.start()
    pa_before_full = pool.bytes_allocated()
    full_table = pa.Table.from_pandas(df.loc[:, list(LEAF_COLUMNS)], schema=LEAF_ARROW_SCHEMA, preserve_index=False)
    for name, epoch_col in _EPOCH_NS_COLUMNS.items():
        full_table = full_table.append_column(epoch_col, full_table[name].cast(pa.int64()))
    full_pa_peak = pool.bytes_allocated() - pa_before_full
    _, full_py_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del full_table
    pool.release_unused()
    gc.collect()

    # Actual append_factor_values monthly chunked conversion:
    # - Unified single batch baseline in pq.write_table catches cross-month Arrow table retention
    #   and measures live allocation while both the monthly table and _EPOCH_NS_COLUMNS are live (R1 P1-3).
    real_pa = market_factor_writer.pa
    real_write_table = market_factor_writer.pq.write_table
    observed_rows: list[int] = []
    monthly_py_peaks: list[int] = []
    live_pa_bytes: list[int] = []
    batch_pa_baseline = pool.bytes_allocated()

    class _TableProxy:
        @staticmethod
        def from_pandas(frame: pd.DataFrame, *args, **kwargs) -> pa.Table:
            observed_rows.append(len(frame))
            tracemalloc.start()
            try:
                tbl = real_pa.Table.from_pandas(frame, *args, **kwargs)
                _, py_peak = tracemalloc.get_traced_memory()
                monthly_py_peaks.append(py_peak)
                return tbl
            finally:
                tracemalloc.stop()

    class _PaProxy:
        Table = _TableProxy

        def __getattr__(self, name: str):
            return getattr(real_pa, name)

    def _measure_write_table(table: pa.Table, *args, **kwargs):
        live_pa_bytes.append(pool.bytes_allocated() - batch_pa_baseline)
        return real_write_table(table, *args, **kwargs)

    monkeypatch.setattr(market_factor_writer, "pa", _PaProxy())
    monkeypatch.setattr(market_factor_writer.pq, "write_table", _measure_write_table)
    store = MarketFactorValueStore(tmp_path / "m1_store")
    receipt = store.append_factor_values(df, identity_record=id_rec, calendar=cal)

    assert receipt.inserted == len(df)
    assert len(receipt.shards_written) == 24
    assert len(observed_rows) == 24
    assert max(observed_rows) == max_single_month_rows
    assert sum(observed_rows) == len(df)
    assert max(monthly_py_peaks) < full_py_peak * 0.25, (max(monthly_py_peaks), full_py_peak)
    assert len(live_pa_bytes) == 24 and max(live_pa_bytes) < full_pa_peak * 0.25, (max(live_pa_bytes), full_pa_peak)
    assert pool.bytes_allocated() - batch_pa_baseline < full_pa_peak * 0.15
    assert store.verify_store()["ok"] is True


@pytest.mark.parametrize(
    "case",
    [
        "single_cal_1d_bar_grid",
        "single_cal_1d_unsorted_bar_grid",
        "multi_cal_multi_inst",
        "per_inst_builds",
        "per_session_builds",
        "incremental_scope",
        "intraday_5min",
    ],
)
def test_compact_streaming_write_bitwise_parity_w_par_1(
    tmp_path: Path,
    _b1_bar_grid_fixture: tuple[Path, SessionCalendar, str, pd.DataFrame, pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """W-par-1 (NERE-3559): compact streaming write matches legacy append_factor_values bitwise."""
    from types import SimpleNamespace
    from backtest_and_analysis.evaluation.acceptance_binding import compute_canonical_data_sha256
    from utils.market_factor import save_factor_values
    from utils.slots import ExecutionProfile

    class _DummyBridgeFactor:
        start_date, end_date = "2026-01-05", "2026-01-09"
        analysis_mode, slot_config_hash, source_revision, data_version = "cross_sectional", "b" * 64, "rev1", "v1"
        dynamic_pool_mode, use_dynamic_pool, universe_id = None, False, None
        pit_factor_column, pit_window, pit_enabled = None, None, False

        def __init__(self, slot_obj, *, freq: str, bar_grid_route: bool, cals: dict | None = None) -> None:
            self.slot = slot_obj
            self.session_view = "ETH"
            self.factor_name = f"wpar1_{case}"
            self.data_frequency = self.output_frequency = freq
            self._frequency_route = SimpleNamespace(bar_grid=bar_grid_route)
            if cals is not None:
                self.market_calendars = cals

    cal_cn = SessionCalendar("XSHG", "2026-01-05", "2026-01-09", rth_reference_calendar="XSHG")
    cal_us = SessionCalendar("XNYS", "2026-01-05", "2026-01-09", rth_reference_calendar="XNYS")
    micro = SimpleNamespace(
        execution_profile=ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session"),
    )
    save_kw: dict[str, object] = {"batch_id": f"b-{case}"}

    if case == "intraday_5min":
        db_path, _, inst, _, _ = _b1_bar_grid_fixture
        factor = _MinuteMeanFactor(
            None, "wpar1_5min", "2026-01-05", "2026-01-05",
            stock_pool=[inst], duckdb_path=str(db_path), data_frequency="5min",
            analysis_mode="time_series", session_view="ETH", data_version="v1",
        )
        panel = factor.get_factor_values(force_recalculate=True)
        grid = factor.market_bar_grid
        assert grid is not None
        monkeypatch.setattr(factor, "_fetch_market_bars", lambda: pytest.fail("unexpected fetch"))
        save_kw.update(factor_values=panel, bar_grid=grid, factor_params={"w": 2})
    elif case in ("single_cal_1d_bar_grid", "single_cal_1d_unsorted_bar_grid"):
        grid_base = cal_cn.bar_grid("1d", view="ETH")
        bar_grid = pd.concat(
            [
                grid_base.assign(instrument_id="000001.XSHE", is_complete=[True, False, True, True, True]),
                grid_base.iloc[:-1].assign(instrument_id="600000.XSHG", is_complete=[True, True, True, True]),
            ],
            ignore_index=True,
        )
        if case == "single_cal_1d_unsorted_bar_grid":
            bar_grid = bar_grid.sample(frac=1.0, random_state=11).reset_index(drop=True)
        panel = pd.DataFrame(
            {
                "000001.XSHE": [1.5, 2.5, -0.0, np.nan, 4.5],
                "600000.XSHG": [0.0, -3.25, 7.0, 8.0, np.nan],
            },
            index=pd.DatetimeIndex(grid_base["timestamp_utc"], tz="UTC").as_unit("ns"),
        )
        slot = SimpleNamespace(
            slot_id="wpar1_slot", calendar=cal_cn,
            bar_feed=SimpleNamespace(provider_kind="synthetic", uses_factor_adjusted_pricing=False),
            universe=None, aux_features=None, microstructure=micro,
            slot_config_hash="b" * 64, adjustment_policy="none", slot_data_fingerprint=None,
        )
        factor = _DummyBridgeFactor(slot, freq="1d", bar_grid_route=True)
        # Leave factor_params=None & slot_data_fingerprint=None to exercise _realized_panel_digest parity.
        save_kw.update(factor_values=panel, bar_grid=bar_grid)
    elif case == "multi_cal_multi_inst":
        slot = SimpleNamespace(
            slot_id="wpar1_multi", calendar=cal_cn,
            bar_feed=SimpleNamespace(provider_kind="synthetic", uses_factor_adjusted_pricing=False),
            universe=None, aux_features=None, microstructure=micro,
            slot_config_hash="b" * 64, adjustment_policy="none", slot_data_fingerprint={"rev": "v1"},
        )
        factor = _DummyBridgeFactor(slot, freq="1d", bar_grid_route=False, cals={"CN_A": cal_cn, "US_B": cal_us})
        dates = pd.DatetimeIndex(["2026-01-05", "2026-01-06", "2026-01-07"])
        panel = pd.DataFrame({"CN_A": [1.0, -0.0, np.nan], "US_B": [2.0, 3.0, 4.0]}, index=dates)
        save_kw.update(factor_values=panel, factor_params={"k": 1})
    else:
        grid_base = cal_cn.bar_grid("1d", view="ETH").iloc[:3]
        dates = pd.DatetimeIndex(grid_base["session_id"])
        panel = pd.DataFrame({"A": [1.0, -0.0, 3.0], "B": [4.0, np.nan, 6.0]}, index=dates)
        slot = SimpleNamespace(
            slot_id="wpar1_builds", calendar=cal_cn,
            bar_feed=SimpleNamespace(provider_kind="synthetic", uses_factor_adjusted_pricing=False),
            universe=None, aux_features=None, microstructure=micro,
            slot_config_hash="b" * 64, adjustment_policy="none", slot_data_fingerprint={"rev": "v1"},
        )
        factor = _DummyBridgeFactor(slot, freq="1d", bar_grid_route=False)
        if case == "per_inst_builds":
            save_kw.update(factor_values=panel, factor_params={"m": 1}, source_build_ids={"A": "b-a", "B": "b-b"})
        elif case == "per_session_builds":
            sids = grid_base["session_id"].tolist()
            save_kw.update(
                factor_values=panel, factor_params={"m": 2},
                source_build_ids={(inst, sid): f"b-{inst}-{idx}" for inst in ("A", "B") for idx, sid in enumerate(sids)},
            )
        else:
            save_kw.update(
                factor_values=panel, factor_params={"m": 3},
                source_build_ids="b-inc", identity_scope="incremental",
            )

    store_compact = MarketFactorValueStore(tmp_path / "compact")
    store_legacy = MarketFactorValueStore(tmp_path / "legacy")
    # Instance-level binding forces save_factor_values onto the legacy 13-col append_factor_values path.
    store_legacy.append_factor_values = store_legacy.append_factor_values  # type: ignore[method-assign]

    r_compact = save_factor_values(factor, store_compact, **save_kw)
    r_legacy = save_factor_values(factor, store_legacy, **save_kw)

    assert r_compact.factor_identity_hash == r_legacy.factor_identity_hash
    assert r_compact.inserted == r_legacy.inserted > 0
    assert store_compact.verify_store()["ok"] is True
    assert store_legacy.verify_store()["ok"] is True

    id_c = store_compact.list_identities(factor_identity_hash=r_compact.factor_identity_hash).iloc[0]
    id_l = store_legacy.list_identities(factor_identity_hash=r_legacy.factor_identity_hash).iloc[0]
    assert id_c["identity_payload_json"] == id_l["identity_payload_json"]

    df_c = store_compact.read_factor_values(factor_identity_hash=r_compact.factor_identity_hash).drop(columns=["created_at"])
    df_l = store_legacy.read_factor_values(factor_identity_hash=r_legacy.factor_identity_hash).drop(columns=["created_at"])
    pd.testing.assert_frame_equal(df_c, df_l, check_exact=True)
    assert np.array_equal(canonical_float_bits(df_c["factor_value"]), canonical_float_bits(df_l["factor_value"]))

    expected_grid = df_l[["instrument_id", "timestamp_utc"]]
    sha_c = compute_canonical_data_sha256(
        store_compact, factor_id=r_compact.factor_id, factor_identity_hash=r_compact.factor_identity_hash,
        expected_grid=expected_grid, batch_ids=[r_compact.batch_id],
    )
    sha_l = compute_canonical_data_sha256(
        store_legacy, factor_id=r_legacy.factor_id, factor_identity_hash=r_legacy.factor_identity_hash,
        expected_grid=expected_grid, batch_ids=[r_legacy.batch_id],
    )
    assert sha_c == sha_l
    with duckdb.connect(config={"threads": "1"}) as conn_c, duckdb.connect(config={"threads": "1"}) as conn_l:
        store_compact.create_view(conn_c)
        store_legacy.create_view(conn_l)
        sql = "SELECT count(*), count(factor_value) FROM market_factor_values"
        assert conn_c.execute(sql).fetchone() == conn_l.execute(sql).fetchone()
