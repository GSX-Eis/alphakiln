"""Synthetic cross-stage evidence and independent cold stores."""
import json

import duckdb
import pytest

from test_market_factor_store_v2 import _batch
from utils.market_factor import MarketFactorValueStore
from utils.session_calendar import SessionCalendar
from backtest_and_analysis.evaluation import acceptance_binding as binding


@pytest.fixture(scope="module")
def calendar():
    return SessionCalendar("XSHG", "2026-01-05", "2026-01-16", rth_reference_calendar="XSHG")


def cold(root, calendar, *, reverse=False, change="", policy="dynamic_pit"):
    frame, identity = _batch(
        calendar, "1m", code_version="1" * 40, adjustment_policy=policy,
        slot_data_fingerprint=dict(db_id="demo", profile_hash="c" * 64, market_domain="cn_equity"),
    )
    frame["code_version"] = identity["code_version"]
    grid = frame[["instrument_id", "timestamp_utc"]].copy()
    frame.loc[1, "factor_value"] = float("nan")
    if change == "missing":
        frame = frame.drop(index=1)
    if change == "build":
        frame.loc[2, "source_build_id"] = "other"
    if change == "value":
        frame.loc[2, "factor_value"] += 1e-12
    if reverse:
        frame.loc[0, "factor_value"] = -0.
        frame = frame.iloc[::-1]
    store = MarketFactorValueStore(root)
    receipt = store.append_factor_values(frame, identity_record=identity, calendar=calendar).to_dict()
    evidence = dict(
        factor_values_store=str(store.root), store_was_empty=True, receipt=receipt,
        raw_sha256=binding.raw_hashes(store, receipt),
        db_snapshot_sha256="a" * 64, factor_identity_hash=receipt["factor_identity_hash"],
        effective_cache_paths=[dict(name=name, path=None, cache_enabled=False, cache_hit=False)
                               for name in ("factor_value", "panel", "shared", "causal_gate")],
        period_pools_map_mat={"p1": ["X"], "p2": ["X"]},
        provider="cn_equity_bars", calendar_id="XSHG", calendar_hash=calendar.calendar_hash,
        start_date="2026-01-05", end_date="2026-01-16", slot_id="test_market",
        slot_config_hash="b" * 64, profile_hash="c" * 64, adjustment_policy=policy,
        frequency="1min", output_frequency="1min",
    )
    return dict(store=store, evidence=evidence, expected_grid=grid)


def digest(run):
    receipt = run["evidence"]["receipt"]
    return binding.compute_canonical_data_sha256(
        run["store"], factor_id="alpha", factor_identity_hash=receipt["factor_identity_hash"],
        expected_grid=run["expected_grid"], batch_ids=[receipt["batch_id"]],
    )


@pytest.mark.parametrize("change", ["", "missing", "build", "value"])
def test_cold(tmp_path, calendar, change):
    a = cold(tmp_path / "a", calendar)
    b = cold(tmp_path / "b", calendar, reverse=True, change=change)
    b["expected_grid"] = b["expected_grid"].iloc[::-1]
    assert a["evidence"]["raw_sha256"] != b["evidence"]["raw_sha256"]
    assert (digest(a) == digest(b)) is (not change)
    if change:
        with pytest.raises(ValueError, match="canonical"):
            binding.verify_dual_cold_start(a, b)
    else:
        assert binding.verify_dual_cold_start(a, b) == digest(a)


@pytest.mark.parametrize("fault", ["empty", "hit", "ledger", "shard", "same"])
def test_bad_cold(tmp_path, calendar, fault):
    a = cold(tmp_path / "a", calendar)
    b = cold(tmp_path / "b", calendar)
    evidence = b["evidence"]
    if fault == "empty":
        evidence["receipt"]["inserted"] = 0
    elif fault == "hit":
        evidence["effective_cache_paths"][0]["cache_hit"] = True
    elif fault == "ledger":
        with b["store"].identities_path.open("ab") as out:
            out.write(b"\n")
    elif fault == "shard":
        next(b["store"].root.rglob("*.parquet")).write_bytes(b"broken")
    else:
        b = a
    with pytest.raises(ValueError):
        binding.verify_dual_cold_start(a, b)


def harness(metrics):
    return json.dumps(dict(ok=True, exit_code=0, metrics=metrics,
                           command=dict(name="verify-factor-causality", mode="local"))).encode()


def setup_binding(tmp_path, calendar, policy="dynamic_pit"):
    run = cold(tmp_path / "store", calendar, policy=policy)
    mat = run["evidence"]
    metrics = {k: mat[k] for k in ("slot_id", "slot_config_hash", "calendar_id", "calendar_hash",
                                  "provider", "profile_hash", "frequency", "output_frequency", "start_date", "end_date")}
    metrics["instruments"] = ["X"]
    report = dict(
        status="passed", ok=True, causal_passed=True, resolved_mode="vectorized", factor_class="tests.Alpha",
        seed=12, adjustment_policy=policy, cache_hit=False, use_cache=False, resolved_cache_dir=None,
        effective_cache_paths=[dict(name="causal_gate", path=None, cache_enabled=False, cache_hit=False)],
        checks_performed=["random_time_truncation", "future_factor_probe", "price_scale_invariant_probe",
                          "pit_replay_sample_comparison", "bfill_nan_probe"], price_scale_invariant=True,
    )
    for key, n in [("truncation", 5), ("pit", 0 if policy == "none" else 3)]:
        cutoffs = [f"2026-01-{i+5:02d}" for i in range(n)]
        report["truncation_cutoffs" if key == "truncation" else "pit_sample_cutoffs"] = cutoffs
        report[f"effective_{key}_comparisons"] = [
            dict(cutoff=c, completed=True, valid_finite_count=1, skipped_reason=None) for c in cutoffs
        ]
    metrics.update(causal_gate=report, causal_gates=[report])
    db = tmp_path / "input.duckdb"
    with duckdb.connect(str(db)) as conn:
        conn.execute("CREATE TABLE bars AS SELECT 1 AS price")
    with duckdb.connect(str(db), read_only=True) as conn:
        observed = binding.capture_inputs(conn, commit_sha="1"*40, closure={"alpha": __file__},
                                          execution={"analysis_mode": "cross_sectional"})
    mat.update({key: observed[key] for key in ("db_snapshot_sha256", "db_size", "db_mtime_ns")})
    config = dict(analysis_period={k: mat[k] for k in ("start_date", "end_date")},
                  results_database={"factor_values_store": mat["factor_values_store"]})
    return dict(materialization=run, mat_inputs=observed, gate_inputs=observed.copy(),
                config_bytes=json.dumps(config).encode(), step1_report_bytes=b'{"passed":true}', resolved_pools=mat["period_pools_map_mat"].copy(),
                gate_parameters=dict(seed=12, on_failure="reject", n_truncations=5, n_pit_samples=3),
                causal_report_bytes=harness(metrics))


def test_verified_and_replaced(tmp_path, calendar):
    args = setup_binding(tmp_path, calendar)
    record = binding.build_acceptance_binding_record(**args)
    assert binding.verify_acceptance_binding_record(record, **args)
    args["causal_report_bytes"] += b" "
    with pytest.raises(ValueError, match="binding record"):
        binding.verify_acceptance_binding_record(record, **args)
    with duckdb.connect(str(tmp_path / "input.duckdb")) as conn:
        conn.execute("UPDATE bars SET price=2")
    with duckdb.connect(str(tmp_path / "input.duckdb"), read_only=True) as conn:
        args["gate_inputs"] = binding.capture_inputs(conn, commit_sha="1"*40, closure={"alpha": __file__},
                                                     execution={"analysis_mode": "cross_sectional"})
    assert args["gate_inputs"]["db_snapshot_sha256"] != args["mat_inputs"]["db_snapshot_sha256"]
    with pytest.raises(ValueError, match="stage inputs"):
        binding.build_acceptance_binding_record(**args)


@pytest.mark.parametrize("fault", ["period pools", "batch_id", "frequency", "cache miss", "effective_cache_paths",
                                   "causal execution", "config window", "incomplete cache paths", "factor",
                                   "truncation", "pit", "price_scale_invariant", "checks_performed", "finite count"])
def test_reject(tmp_path, calendar, fault):
    args = setup_binding(tmp_path, calendar)
    mat = args["materialization"]["evidence"]
    metrics = json.loads(args["causal_report_bytes"])["metrics"]
    report = metrics["causal_gate"]
    if fault == "period pools":
        args["resolved_pools"] = {"p1": ["X"], "p2": ["Y"]}
        mat["period_pools_map_mat"] = {"p1": ["Y"], "p2": ["X"]}
    elif fault == "config window":
        args["config_bytes"] = args["config_bytes"].replace(b"2026-01-05", b"2026-01-06")
    elif fault == "incomplete cache paths":
        mat["effective_cache_paths"].pop()
    elif fault == "factor":
        report["factor_class"] = "wrong.Alpha"
    elif fault == "batch_id":
        mat["receipt"]["batch_id"] = "replacement"
        mat["raw_sha256"] = binding.raw_hashes(args["materialization"]["store"], mat["receipt"])
    elif fault == "frequency":
        metrics["frequency"] = "1h"
    elif fault == "cache miss":
        report["effective_cache_paths"].append(dict(name="shared", path="cache", cache_enabled=True, cache_hit=True))
    elif fault == "effective_cache_paths":
        mat[fault] = []
    elif fault in ("truncation", "pit"):
        report[f"effective_{fault}_comparisons"][-1].update(completed=False, skipped_reason="warmup", valid_finite_count=0)
    elif fault == "finite count":
        report["effective_truncation_comparisons"][0]["valid_finite_count"] = 0
    elif fault == "price_scale_invariant":
        report[fault] = None
        args["semantic_card_scale_exception_id"] = "approved"
    elif fault == "checks_performed":
        report[fault].append("bfill_nan_probe_skipped:missing")
    metrics["causal_gates"] = [report]
    args["causal_report_bytes"] = harness(metrics)
    if fault == "causal execution":
        args["causal_report_bytes"] = args["causal_report_bytes"].replace(b'"local"', b'"fake"')
    with pytest.raises(ValueError, match=fault):
        binding.build_acceptance_binding_record(**args)


def test_raw_requires_approval(tmp_path, calendar):
    args = setup_binding(tmp_path, calendar, "none")
    with pytest.raises(ValueError, match="P-RAW"):
        binding.build_acceptance_binding_record(**args)
    record = binding.build_acceptance_binding_record(**args, semantic_card_raw_approval_id="approved")
    assert record["common"]["adjustment_policy"] == "none"


def test_dynamic_pit_scale_exception(tmp_path, calendar):
    args = setup_binding(tmp_path, calendar)
    metrics = json.loads(args["causal_report_bytes"])["metrics"]
    report = metrics["causal_gate"]
    report["checks_performed"].remove("pit_replay_sample_comparison")
    report["checks_performed"].append("global_factor_scale_probe")
    report["price_scale_invariant"] = False
    metrics["causal_gates"] = [report]
    args["causal_report_bytes"] = harness(metrics)
    with pytest.raises(ValueError, match="price_scale_invariant"):
        binding.build_acceptance_binding_record(**args)
    assert binding.build_acceptance_binding_record(**args, semantic_card_scale_exception_id="exception-1")
