"""Synthetic cross-stage evidence and independent cold stores."""
import hashlib
import json
import os
import shutil
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from test_market_factor_store_v2 import _batch
from utils.contracts.execution_result import execution_result
from utils.market_factor import MarketFactorValueStore
from utils.session_calendar import SessionCalendar
from backtest_and_analysis.evaluation import acceptance_binding as binding


@pytest.fixture(scope="module")
def calendar():
    return SessionCalendar("XSHG", "2026-01-05", "2026-01-16", rth_reference_calendar="XSHG")


def materialized(root, calendar, *, reverse=False, change="", policy="dynamic_pit"):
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
    from backtest_and_analysis.analysis_runner.cache_and_persistence import materialization_cache_paths

    cache = root.with_name(root.name + "-cache")
    with pytest.MonkeyPatch.context() as env:
        env.setenv("QUANT_CACHE_DIR", str(cache))
        config = dict(cache_dir=cache / "factor_values", forward_returns_cache_dir=cache / "forward_returns")
        paths = materialization_cache_paths(SessionCalendar, config, False)
    evidence = dict(
        status="succeeded", mode="materialize_only",
        factor_values_store=str(store.root), store_was_empty=True, receipt=receipt,
        raw_sha256=binding.raw_hashes(store, receipt),
        db_snapshot_sha256="a" * 64, factor_identity_hash=receipt["factor_identity_hash"],
        effective_cache_paths=paths,
        period_pools_map_mat={"2026-01-05": ["X"]},
        factor_source_sha256="d" * 64,
        provider="cn_equity_bars", calendar_id="XSHG", calendar_hash=calendar.calendar_hash,
        start_date="2026-01-05", end_date="2026-01-16", slot_id="test_market",
        slot_config_hash="b" * 64, profile_hash="c" * 64, adjustment_policy=policy,
        frequency="1min", output_frequency="1min",
    )
    return dict(store=store, evidence=evidence, expected_grid=grid)


def cold(root, calendar, *, reverse=False, change="", config=None):
    run = materialized(root, calendar, reverse=reverse, change=change)
    evidence = run["evidence"]
    if config is None:
        config = {
            "analysis_period": {k: evidence[k] for k in ("start_date", "end_date")},
            "results_database": {"factor_values_store": str(root)},
        }
    config_path, result_path = root.with_suffix(".json"), root.with_suffix(".result.json")
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with execution_result(result_path, command="single-factor-analysis", config_path=config_path,
                          run_id=root.name, execution_id=root.name) as result:
        result["execution"].update(expected=1, completed=1)
        result["metrics"]["analysis_items"] = [evidence.copy()]
    evidence.update(config_sha256=result["config_sha256"], execution_id=result["execution_id"],
                    dependency_closure_sha256="e" * 64, execution={"analysis_mode": "cross_sectional"},
                    output_root=str(root.with_name(root.name + "-output")))
    return run | dict(config_bytes=config_path.read_bytes(), execution_result_bytes=result_path.read_bytes())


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


@pytest.mark.parametrize("fault", [
    "copy", "cache", "nested_cache", "execution_id", "output_root", "factor_source_sha256",
    "dependency_closure_sha256", "config_sha256", "execution", "frequency", "missing_config",
])
def test_cold_launch_integrity(tmp_path, calendar, fault):
    first = cold(tmp_path / "first", calendar)
    second = cold(tmp_path / "second", calendar)
    a, b = first["evidence"], second["evidence"]
    if fault == "copy":
        root = shutil.copytree(first["store"].root, tmp_path / "copy")
        second["store"] = MarketFactorValueStore(root)
        b.update(factor_values_store=str(root), receipt=a["receipt"], raw_sha256=a["raw_sha256"])
    elif fault == "cache":
        b["effective_cache_paths"] = a["effective_cache_paths"]
    elif fault == "nested_cache":
        shared = next(item for item in b["effective_cache_paths"] if item["name"] == "shared")
        shared["path"] = str(tmp_path / "second-cache" / ".." / "first-cache" / "sub")
    elif fault in ("execution_id", "output_root"):
        b[fault] = a[fault]
    elif fault == "execution":
        b["execution"]["seed"] = 123
    elif fault == "missing_config":
        for item in a, b:
            del item["config_sha256"]
    elif fault == "frequency":
        b[fault] = "5min"
    else:
        b[fault] = "0" * 64
    with pytest.raises(ValueError):
        binding.verify_dual_cold_start(first, second)


@pytest.mark.parametrize("fault,reason", [
    ("", None), ("pool", "frozen config"), ("input", "frozen config"), ("seed", "frozen config"),
    ("table", "frozen config"), ("window", "config window"), ("store", "config store"),
    ("raw", "config_sha256"), ("result", "config_sha256"), ("id", "execution_id"),
    ("item", "materialization evidence"), ("missing", "cold launch artifacts"),
])
def test_cold_launch_configs_bind_independent_stores(tmp_path, calendar, fault, reason):
    def launch(side, change=""):
        root = tmp_path / side
        outputs = dict(duckdb_path=str(root.with_suffix(".duckdb")), parquet_dir=str(tmp_path / f"{side}-parts"),
                       factor_values_store=str(tmp_path / "first" if change == "store" else root))
        if change == "table":
            outputs["output_table"] = "changed"
        return cold(root, calendar, config=dict(
            results_database=outputs, slot_db="other.duckdb" if change == "input" else "input.duckdb",
            dynamic_pools={"all_a": {"max_stocks": 3 if change == "pool" else 2}},
            analysis_period=dict(start_date="2026-01-12" if change == "window" else "2026-01-05",
                                 end_date="2026-01-16"),
            seed=13 if change == "seed" else 12,
        ))

    first, second = launch("first"), launch("second", fault)
    if fault == "raw":
        second["config_bytes"] += b" "
    elif fault == "result":
        second["execution_result_bytes"] = first["execution_result_bytes"]
    elif fault == "missing":
        del second["config_bytes"]
    elif fault == "id":
        second["evidence"]["execution_id"] = "other"
    elif fault == "item":
        result = json.loads(second["execution_result_bytes"])
        result["metrics"]["analysis_items"] = [first["evidence"]]
        second["execution_result_bytes"] = json.dumps(result).encode()
    if reason:
        with pytest.raises(ValueError, match=reason):
            binding.verify_dual_cold_start(first, second)
    else:
        assert first["evidence"]["config_sha256"] != second["evidence"]["config_sha256"]
        assert digest(first) == digest(second)
        assert binding.verify_dual_cold_start(first, second) == digest(first)


def harness(metrics):
    return json.dumps(dict(ok=True, exit_code=0, metrics=metrics,
                           command=dict(name="verify-factor-causality", mode="local"))).encode()


def setup_binding(tmp_path, calendar, policy="dynamic_pit"):
    run = materialized(tmp_path / "store", calendar, policy=policy)
    mat = run["evidence"]
    metrics = {k: mat[k] for k in ("slot_id", "slot_config_hash", "calendar_id", "calendar_hash",
                                  "provider", "profile_hash", "frequency", "output_frequency", "start_date", "end_date")}
    metrics["instruments"] = ["X"]
    report = dict(
        schema_version="causal_fast_path_gate.v2", gate_window_years=2.0, effective_gate_window_years=2.0,
        effective_gate_start_date=mat["start_date"], effective_gate_end_date=mat["end_date"],
        gate_window_expanded=False, gate_window_expansion_reason=None, gate_warmup_sessions=0,
        gate_calendar=dict(start=mat["start_date"], end=mat["end_date"],
                           sessions=calendar.sessions().strftime("%Y-%m-%d").tolist()),
        status="passed", ok=True, causal_passed=True, resolved_mode="vectorized", factor_class="tests.Alpha",
        seed=12, adjustment_policy=policy, cache_hit=False, use_cache=False, resolved_cache_dir=None,
        effective_cache_paths=[dict(name=name, path=None, cache_enabled=False, cache_hit=False)
                               for name in ("causal_gate", "factor")],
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
    mat.update({key: value for key, value in observed.items() if key.startswith("db_")})
    mat["factor_source_sha256"] = observed["closure_hashes"]["alpha"]
    metrics.update(factor_source_sha256=mat["factor_source_sha256"], code_version=observed["commit_sha"])
    config = dict(analysis_period={k: mat[k] for k in ("start_date", "end_date")},
                  results_database={"factor_values_store": mat["factor_values_store"]})
    config_path = tmp_path / "config.json"
    config_path.write_bytes(json.dumps(config).encode())
    result_path = tmp_path / "execution.json"
    with execution_result(result_path, command="single-factor-analysis", config_path=config_path,
                          run_id="mat", execution_id="one") as result:
        result["execution"].update(expected=1, completed=1)
        result["metrics"]["analysis_items"] = [mat]
    params = dict(seed=12, on_failure="reject", n_truncations=5, n_pit_samples=3,
                  use_cache=False, analysis_mode="cross_sectional")
    metrics.update(gate_parameters=params, db_snapshot={k: v for k, v in observed.items() if k.startswith("db_")})
    return dict(materialization=run, mat_inputs=observed, gate_inputs=json.loads(json.dumps(observed)),
                config_bytes=config_path.read_bytes(), execution_result_bytes=result_path.read_bytes(),
                step1_report_bytes=b'{"passed":true}', resolved_pools=mat["period_pools_map_mat"].copy(),
                gate_parameters=params, causal_report_bytes=harness(metrics))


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
        snapshot = binding.database_snapshot(conn)
    assert snapshot["db_snapshot_sha256"] != args["mat_inputs"]["db_snapshot_sha256"]
    metrics = json.loads(args["causal_report_bytes"])["metrics"]
    metrics["db_snapshot"] = snapshot
    args["causal_report_bytes"] = harness(metrics)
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


@pytest.mark.parametrize("pools", [
    {"2026-01-12": ["X"]},
    {"2026-01-05": ["X"], "2026-01-12": ["Y"], "2026-01-15": ["X"]},
    {"2026-01-05": ["X", "Y"], "2026-01-12": ["Y", "Z"]},
    {"2026-01-05..2026-01-15": ["X"]},
])
def test_gate_coverage(tmp_path, calendar, pools):
    args = setup_binding(tmp_path, calendar)
    mat = args["materialization"]["evidence"]
    mat["period_pools_map_mat"] = args["resolved_pools"] = pools
    metrics = json.loads(args["causal_report_bytes"])["metrics"]
    metrics["instruments"] = sorted({code for ids in pools.values() for code in ids})
    args["causal_report_bytes"] = harness(metrics)
    result = json.loads(args["execution_result_bytes"])
    result["metrics"]["analysis_items"] = [mat]
    args["execution_result_bytes"] = json.dumps(result).encode()
    with pytest.raises(ValueError, match="period pools"):
        binding.build_acceptance_binding_record(**args)


def test_static_coverage_normalizes_members_and_execution(tmp_path, calendar):
    args = setup_binding(tmp_path, calendar)
    mat = args["materialization"]["evidence"]
    mat["period_pools_map_mat"] = {"2026-01-05": ["Y", "X", "X"], "2026-01-12": ["X", "Y"]}
    args["resolved_pools"] = {"2026-01-05": ["X", "Y"], "2026-01-12": ["Y", "X"]}
    result = json.loads(args["execution_result_bytes"])
    result["metrics"]["analysis_items"] = [mat]
    args["execution_result_bytes"] = json.dumps(result).encode()
    metrics = json.loads(args["causal_report_bytes"])["metrics"]
    metrics["instruments"] = ["Y", "Y", "X"]
    args["causal_report_bytes"] = harness(metrics)
    for stage in ("mat_inputs", "gate_inputs"):
        args[stage]["execution"].update(frequency="1m", start_date="2026-1-5")
    record = binding.build_acceptance_binding_record(**args)
    expected = {"2026-01-05..2026-01-16": ["X", "Y"]}
    assert record["period_pools_map_gate"] == expected
    assert record["common"]["period_pools_sha256"] == binding._sha(binding._json(expected))
    assert record["common"]["execution"]["frequency"] == "1min"


@pytest.mark.parametrize("field,value", [
    ("frequency", "5min"), ("output_frequency", "1h"), ("start_date", "2026-01-10"),
    ("end_date", "2026-01-14"), ("analysis_mode", "time_series"), ("calendar_id", "other"),
])
def test_conflicting_execution(tmp_path, calendar, field, value):
    args = setup_binding(tmp_path, calendar)
    for stage in ("mat_inputs", "gate_inputs"):
        args[stage]["execution"][field] = value
    with pytest.raises(ValueError, match=field):
        binding.build_acceptance_binding_record(**args)


@pytest.mark.parametrize("fault", ["unrelated", "duplicate", "missing", "wrong_path", "wrong_root", "wrong_factor", "enabled"])
def test_gate_cache_evidence(tmp_path, calendar, fault):
    args = setup_binding(tmp_path, calendar)
    metrics = json.loads(args["causal_report_bytes"])["metrics"]
    report = metrics["causal_gate"]
    paths = report["effective_cache_paths"]
    if fault == "unrelated":
        paths[:] = [paths[0] | {"name": "unrelated"}]
    elif fault == "duplicate":
        paths.append(paths[-1])
    elif fault == "missing":
        paths.pop()
    elif fault == "wrong_path":
        paths[0]["path"] = str(tmp_path)
    elif fault == "wrong_root":
        paths[1]["path"] = report["resolved_cache_dir"] = str(tmp_path)
    elif fault == "wrong_factor":
        paths[1]["path"] = str(tmp_path)
    else:
        paths[1].update(cache_enabled=True, path=str(tmp_path))
    metrics["causal_gates"] = [report]
    with pytest.raises(ValueError, match="cache"):
        binding.build_acceptance_binding_record(**(args | {"causal_report_bytes": harness(metrics)}))


@pytest.mark.parametrize("fault", ["future", "missing", "I1", "I2", "I4"])
def test_raw_requires_probes(tmp_path, calendar, fault):
    args = setup_binding(tmp_path, calendar, "none")
    metrics = json.loads(args["causal_report_bytes"])["metrics"]
    report = metrics["causal_gate"]
    if fault != "missing":
        report["invariants"] = dict(I1=True, I2=True, I4=True)
        if fault == "future":
            report["checks_performed"] = ["random_time_truncation"]
        else:
            report["invariants"][fault] = False
    metrics["causal_gates"] = [report]
    with pytest.raises(ValueError, match="P-RAW"):
        binding.build_acceptance_binding_record(**(args | {"causal_report_bytes": harness(metrics)}),
                                                semantic_card_raw_approval_id="approved")


def test_raw_requires_approval(tmp_path, calendar):
    args = setup_binding(tmp_path, calendar, "none")
    args["raw_invariants"] = dict(I1=True, I2=True, I4=True)
    with pytest.raises(ValueError, match="P-RAW"):
        binding.build_acceptance_binding_record(**args)
    args["semantic_card_raw_approval_id"] = "approved"
    record = binding.build_acceptance_binding_record(**args)
    assert record["common"]["adjustment_policy"] == "none"
    assert record["raw_invariants"] == args["raw_invariants"]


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


def test_snapshot_digest_tracks_open_database(tmp_path):
    from hashlib import sha256

    live, replacement = tmp_path / "live.duckdb", tmp_path / "new.duckdb"
    for path, value in ((live, 1), (replacement, 2)):
        with duckdb.connect(str(path)) as conn:
            conn.execute("CREATE TABLE prices AS SELECT ? AS price", [value])
    original = sha256(live.read_bytes()).hexdigest()
    with duckdb.connect(str(live), read_only=True) as conn:
        assert conn.execute("SELECT price FROM prices").fetchone() == (1,)
        replacement.replace(live)
        assert conn.execute("SELECT price FROM prices").fetchone() == (1,)
        try:
            observed = binding.database_snapshot(conn)
        except ValueError:
            return
    assert observed["db_snapshot_sha256"] == original


@pytest.mark.parametrize("stage", ["config", "gate parameters"])
def test_binding_rejects_substituted_stage_evidence(tmp_path, calendar, stage):
    from hashlib import sha256

    args = setup_binding(tmp_path, calendar)
    mat = args["materialization"]["evidence"]
    mat["config_sha256"] = sha256(args["config_bytes"]).hexdigest()
    payload = json.loads(args["causal_report_bytes"])
    payload["metrics"]["gate_parameters"] = args["gate_parameters"].copy()
    args["causal_report_bytes"] = json.dumps(payload).encode()
    if stage == "config":
        config = json.loads(args["config_bytes"])
        config["dynamic_pools"] = {"other": {"max_stocks": 1}}
        args["config_bytes"] = json.dumps(config).encode()
    else:
        args["gate_parameters"].update(n_truncations=50, n_pit_samples=30)
    with pytest.raises(ValueError, match=stage):
        binding.build_acceptance_binding_record(**args)


@pytest.mark.parametrize("removed", ["forward_returns", "quant_cache"])
def test_cold_rejects_missing_configured_cache_evidence(tmp_path, calendar, removed, monkeypatch):
    from backtest_and_analysis.analysis_runner.cache_and_persistence import materialization_cache_paths

    left = cold(tmp_path / "left", calendar)
    right = cold(tmp_path / "right", calendar)
    for side, run in (("left", left), ("right", right)):
        cache = tmp_path / f"{side}-cache"
        cache.mkdir()
        monkeypatch.setenv("QUANT_CACHE_DIR", str(cache))
        config = dict(cache_dir=cache / "factor_values", forward_returns_cache_dir=cache / "forward_returns")
        run["evidence"]["effective_cache_paths"] = materialization_cache_paths(SessionCalendar, config, False)
    assert binding.verify_dual_cold_start(left, right) == digest(left)
    paths = right["evidence"]["effective_cache_paths"]
    paths.remove(next(p for p in paths if p["name"] == removed))
    with pytest.raises(ValueError, match="cache"):
        binding.verify_dual_cold_start(left, right)


@pytest.mark.parametrize("stage", ["config_sha256", "gate parameters", "gate report", "materialization evidence"])
def test_cross_check_unmodified_artifacts(tmp_path, calendar, stage):
    args = setup_binding(tmp_path, calendar)
    if stage == "config_sha256":
        args["config_bytes"] += b" "
    elif stage == "gate parameters":
        args["gate_parameters"]["n_pit_samples"] = 30
    elif stage == "gate report":
        record = binding.build_acceptance_binding_record(**args)
        args["causal_report_bytes"] += b" "
        with pytest.raises(ValueError, match="binding record"):
            binding.verify_acceptance_binding_record(record, **args)
        return
    else:
        result = json.loads(args["execution_result_bytes"])
        result["metrics"]["analysis_items"][0]["receipt"]["batch_id"] = "other"
        args["execution_result_bytes"] = json.dumps(result).encode()
    with pytest.raises(ValueError, match=stage):
        binding.build_acceptance_binding_record(**args)


def test_gate_observation_rejects_relabelled_report(tmp_path, calendar):
    args = setup_binding(tmp_path, calendar)
    assert binding.build_acceptance_binding_record(**args)
    args["gate_parameters"].update(n_truncations=50, n_pit_samples=30)
    with pytest.raises(ValueError, match="gate parameters|gate provenance"):
        binding.build_acceptance_binding_record(**args)


@pytest.mark.parametrize("field", ["db_snapshot", "gate_parameters"])
@pytest.mark.parametrize("invalid", [None, {}, [], "missing"])
def test_missing_gate_provenance(tmp_path, calendar, field, invalid):
    args = setup_binding(tmp_path, calendar)
    metrics = json.loads(args["causal_report_bytes"])["metrics"]
    if invalid == "missing":
        del metrics[field]
    else:
        metrics[field] = invalid
    args["causal_report_bytes"] = harness(metrics)
    with pytest.raises(ValueError, match="gate parameters|snapshot"):
        binding.build_acceptance_binding_record(**args)


@pytest.mark.parametrize("digest", [None, "x" * 64, "0" * 63])
def test_invalid_cold_snapshots(tmp_path, calendar, digest):
    runs = [cold(tmp_path / name, calendar) for name in ("one", "two")]
    for run in runs:
        run["evidence"]["db_snapshot_sha256"] = digest
    with pytest.raises(ValueError, match="db_snapshot_sha256"):
        binding.verify_dual_cold_start(*runs)


@pytest.fixture(scope="module")
def native_factor(tmp_path_factory):
    source = tmp_path_factory.mktemp("native_acceptance") / "ratio.py"
    source.write_text("""
from utils.factor_base import FactorBase

class Ratio(FactorBase):
    DATA_FREQUENCY = OUTPUT_FREQUENCY = "1d"
    CAUSAL_VECTORIZED = True
    WARMUP_SESSIONS = 0

    def _get_cache_inputs(self):
        return {"basis": "open"}

    def calculate_factor(self, data):
        return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data.close / data.open)
""")
    return source, Path("config/markets/cn_equity_bars_v1/slots/01_daily.yaml").resolve()


@pytest.fixture(scope="module")
def native_inputs(native_factor, warm_market_calendars):
    from fixtures.native_cn_equity_mini import build_native_cn_equity_mini_db

    db = build_native_cn_equity_mini_db(native_factor[0].with_name("native.duckdb"), include_5m=False)
    return db, *native_factor


def native_gate(tmp_path, inputs, capsys, *extra):
    from tools.agent_harness.cli import main

    db, source, slot = inputs
    rc = main(["verify-factor-causality", *extra, "--factor", str(source), "--slot", str(slot),
               "--slot-db", str(db), "--instruments", "000001.XSHE,600000.XSHG",
               "--start-date", "2026-01-05", "--end-date", "2026-01-16", "--no-cache",
               "--analysis-mode", "cross_sectional", "--n-truncations", "5", "--n-pit-samples", "3",
               "--on-failure", "reject", "--seed", "12", "--output-root", str(tmp_path / "gate")])
    output = capsys.readouterr()
    assert rc == 0, output.out + output.err
    return output.out.encode()


def native_materialization(tmp_path, inputs, monkeypatch, *, disable_pread=False):
    from backtest_and_analysis.analysis_runner.factor_execution import analyze_factor_dynamic
    from backtest_and_analysis.factor_loader import FactorLoader
    from backtest_and_analysis.result_writer import ResultWriter
    from slots import build_slot_from_config
    from utils.code_version import resolve_code_version

    db, source, slot_file = inputs
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv("QUANT_CACHE_DIR", str(cache))
    monkeypatch.setenv("QUANTATION_CODE_VERSION", "1" * 40)
    cls, = FactorLoader.load_factor_class_from_file(str(source))
    root = tmp_path / "store"
    writer = ResultWriter(duckdb_path=str(tmp_path / "out.duckdb"), factor_values_store=root)
    pools = {"2026-01-05": ["000001.XSHE", "600000.XSHG"]}
    period = dict(start_date="2026-01-05", end_date="2026-01-16")
    config_path, result_path = tmp_path / "config.json", tmp_path / "execution.json"
    config_path.write_text(json.dumps(dict(analysis_period=period, results_database=dict(factor_values_store=str(root)))))
    with duckdb.connect(str(db), read_only=True) as conn:
        observed = binding.capture_inputs(conn, commit_sha=resolve_code_version()[0], closure={"ratio": source},
                                          execution={"analysis_mode": "cross_sectional"})
        if disable_pread:
            monkeypatch.delattr("os.pread", raising=False)
        slot = build_slot_from_config(slot_file, connection=conn)
        config = dict(_slot=slot, analysis_mode="cross_sectional", materialize_only=True, **period,
                      cache_dir=str(cache / "factor_values"), forward_returns_cache_dir=str(cache / "forward_returns"),
                      _resolved_factor_start_dates={"Ratio": period["start_date"]})
        grid = slot.calendar.bar_grid("1d")[["timestamp_utc"]]
        grid = grid.merge(pd.DataFrame({"instrument_id": pools["2026-01-05"]}), how="cross")
        with execution_result(result_path, command="single-factor-analysis", config_path=config_path,
                              run_id="native", execution_id="mat") as result:
            evidence = dict(mode="materialize_only")
            assert analyze_factor_dynamic(cls, {"name": "all_a"}, config, conn, writer, None, pools, evidence=evidence)
            evidence["status"] = "succeeded"
            result["execution"].update(expected=1, completed=1)
            result["metrics"]["analysis_items"] = [evidence]
    gate_inputs = {}
    if not disable_pread:
        with duckdb.connect(str(db), read_only=True) as conn:
            gate_inputs = binding.capture_inputs(conn, commit_sha=resolve_code_version()[0], closure={"ratio": source},
                                                 execution={"analysis_mode": "cross_sectional"})
    return dict(materialization=dict(store=writer.factor_values_store, evidence=evidence, expected_grid=grid),
                mat_inputs=observed, gate_inputs=gate_inputs, config_bytes=config_path.read_bytes(), execution_result_bytes=result_path.read_bytes(),
                step1_report_bytes=b'{"passed":true}', resolved_pools=pools,
                gate_parameters=dict(seed=12, on_failure="reject", n_truncations=5, n_pit_samples=3,
                                     use_cache=False, analysis_mode="cross_sectional"))


@pytest.mark.parametrize("raw,years", [("3", 3.0), ("3", 3), ("full", "full"), ("1e308", 1e308)])
def test_native_gate_window_binding(tmp_path, native_inputs, monkeypatch, capsys, raw, years):
    args = native_materialization(tmp_path, native_inputs, monkeypatch)
    raw_report = native_gate(tmp_path, native_inputs, capsys, "--causal-gate-window-years", raw)
    args["causal_report_bytes"] = raw_report
    key = "causal_gate_window_years"
    with pytest.raises(ValueError, match="gate parameters"):
        binding.build_acceptance_binding_record(**args)
    args["gate_parameters"][key] = years
    record = binding.build_acceptance_binding_record(**args)
    gate = record["gate"]
    assert record["gate_parameters"][key] == gate["gate_window_years"] == gate["effective_gate_window_years"] == years
    assert gate["effective_gate_start_date"] == "2026-01-05"
    assert gate["effective_gate_end_date"] == "2026-01-16"
    for change in ("omit", "report", "seed_type", 2.0, None, True, "3"):
        metrics = json.loads(raw_report)["metrics"]
        if change == "omit":
            del metrics["gate_parameters"][key]
        elif change == "seed_type":
            metrics["gate_parameters"]["seed"] = float(args["gate_parameters"]["seed"])
        elif change == "report":
            metrics["causal_gate"]["gate_window_years"] = 2.0
            metrics["causal_gates"] = [metrics["causal_gate"]]
        else:
            metrics["gate_parameters"][key] = change
        with pytest.raises(ValueError, match="gate parameters|causal_gate_window_years"):
            binding.build_acceptance_binding_record(**(args | {"causal_report_bytes": harness(metrics)}))


def test_native_two_stage_binding(tmp_path, native_inputs, monkeypatch, capsys):
    args = native_materialization(tmp_path, native_inputs, monkeypatch)
    args["causal_report_bytes"] = native_gate(tmp_path, native_inputs, capsys)
    metrics = json.loads(args["causal_report_bytes"])["metrics"]
    assert metrics["gate_parameters"] == args["gate_parameters"] and len(args["gate_parameters"]) == 6
    assert metrics["causal_gate"]["gate_window_years"] == 2.0
    assert binding.build_acceptance_binding_record(**args)["gate_parameters"] == args["gate_parameters"]
    for field, key, value in (("gate_parameters", "n_pit_samples", 30), ("db_snapshot", "db_inode", 0)):
        changed = json.loads(args["causal_report_bytes"])
        assert metrics[field][key] != value
        changed["metrics"][field][key] = value
        with pytest.raises(ValueError, match="stage inputs|gate parameters"):
            binding.build_acceptance_binding_record(**(args | {"causal_report_bytes": json.dumps(changed).encode()}))


def test_native_without_pread_cannot_sign(tmp_path, native_inputs, monkeypatch, capsys, calendar):
    args = native_materialization(tmp_path, native_inputs, monkeypatch, disable_pread=True)
    run = args["materialization"]
    assert run["evidence"]["receipt"]["inserted"] > 0
    assert "db_snapshot_sha256" not in run["evidence"]
    args["causal_report_bytes"] = native_gate(tmp_path, native_inputs, capsys)
    assert json.loads(args["causal_report_bytes"])["metrics"]["db_snapshot"] is None
    with pytest.raises(ValueError, match="db_snapshot_sha256"):
        binding.build_acceptance_binding_record(**args)
    with pytest.raises(ValueError, match="db_snapshot_sha256"):
        binding.verify_dual_cold_start(run, cold(tmp_path / "other", calendar))


@pytest.mark.parametrize("key,value", [
    ("analysis_mode", "time_series"), ("use_cache", True), ("seed", 10), ("on_failure", "fallback"),
    ("n_truncations", 4), ("n_pit_samples", 2),
])
def test_matching_unsafe_parameters_still_rejected(tmp_path, calendar, key, value):
    args = setup_binding(tmp_path, calendar)
    args["gate_parameters"][key] = value
    metrics = json.loads(args["causal_report_bytes"])["metrics"]
    metrics["gate_parameters"][key] = value
    args["causal_report_bytes"] = harness(metrics)
    with pytest.raises(ValueError, match="gate parameters"):
        binding.build_acceptance_binding_record(**args)


def test_binding_rejects_changed_factor_source(
    tmp_path, native_inputs, monkeypatch, capsys,
):
    db, source, slot = native_inputs
    factor = tmp_path / "ratio.py"
    original = source.read_text()
    factor.write_text(original)
    inputs = (db, factor, slot)
    args = native_materialization(tmp_path, inputs, monkeypatch)
    changed = original.replace("data.close / data.open", "2.0 * data.close / data.open")
    assert changed != original
    factor.write_text(changed)
    args["causal_report_bytes"] = native_gate(tmp_path, inputs, capsys)
    with pytest.raises(ValueError, match="closure|source|stage inputs"):
        binding.build_acceptance_binding_record(**args)


@pytest.mark.parametrize("field,replacement", [
    ("code_version", "2" * 40), ("code_version", None),
    ("factor_source_sha256", None), ("factor_source_sha256", "3" * 64),
])
def test_gate_source_and_version_required(tmp_path, calendar, field, replacement):
    args = setup_binding(tmp_path, calendar)
    metrics = json.loads(args["causal_report_bytes"])["metrics"]
    if replacement is None:
        del metrics[field]
    else:
        metrics[field] = replacement
    args["causal_report_bytes"] = harness(metrics)
    with pytest.raises(ValueError, match="factor source|stage inputs"):
        binding.build_acceptance_binding_record(**args)


def test_helper_change_breaks_binding(tmp_path, calendar):
    args = setup_binding(tmp_path, calendar)
    helper = tmp_path / "helper.py"
    helper.write_text("scale = 1")
    with duckdb.connect(str(tmp_path / "input.duckdb"), read_only=True) as conn:
        def capture():
            return binding.capture_inputs(conn, commit_sha="1"*40, closure={"alpha": __file__, "helper": helper},
                                          execution={"analysis_mode": "cross_sectional"})

        args.update(mat_inputs=capture(), gate_inputs=capture())
        assert binding.build_acceptance_binding_record(**args)
        helper.write_text("scale = 2")
        args["gate_inputs"] = capture()
    with pytest.raises(ValueError, match="stage inputs"):
        binding.build_acceptance_binding_record(**args)


def test_closure_must_include_real_source(tmp_path, calendar):
    args = setup_binding(tmp_path, calendar)
    helper = tmp_path / "helper.py"
    helper.write_text("scale = 1")
    with duckdb.connect(str(tmp_path / "input.duckdb"), read_only=True) as conn:
        observed = binding.capture_inputs(conn, commit_sha="1"*40, closure={"helper": helper},
                                          execution={"analysis_mode": "cross_sectional"})
    args.update(mat_inputs=observed, gate_inputs=observed)
    with pytest.raises(ValueError, match="factor source"):
        binding.build_acceptance_binding_record(**args)


def test_factor_source_tracks_loader_bytes(tmp_path, native_factor):
    from hashlib import sha256
    from backtest_and_analysis.factor_loader import FactorLoader
    from examples.cn_equity_bars import NativeDailyMomentumFactor
    import inspect

    example = Path(inspect.getsourcefile(NativeDailyMomentumFactor))
    assert binding.factor_source_sha256(NativeDailyMomentumFactor) == sha256(example.read_bytes()).hexdigest()
    assert binding.factor_source_sha256(int) is None
    path = tmp_path / "factor.py"
    path.write_bytes(native_factor[0].read_bytes())
    cls, = FactorLoader.load_factor_class_from_file(str(path))
    assert binding.factor_source_sha256(cls) == sha256(path.read_bytes()).hexdigest()
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="factor source"):
        binding.factor_source_sha256(cls)


@pytest.fixture(scope="module")
def full_window_db(tmp_path_factory):
    from fixtures.native_cn_equity_mini import build_native_cn_equity_mini_db, make_cn_equity_bars_profile

    # Monthly selection needs a complete month. Keep the original open sessions
    # so the first rebalance is exactly the first day of the analysis window.
    profile = make_cn_equity_bars_profile(coverage_start="2026-01-01", coverage_end="2026-01-31")
    db = build_native_cn_equity_mini_db(tmp_path_factory.mktemp("month") / "full.duckdb",
                                       include_5m=False, profile=profile)
    with duckdb.connect(str(db)) as conn:
        conn.execute("""
            INSERT INTO ref_trading_calendar (calendar_id, trade_date, is_open)
            SELECT 'XSHG', day, false
            FROM generate_series(DATE '2026-01-01', DATE '2026-01-31', INTERVAL 1 DAY) AS days(day)
            WHERE day NOT BETWEEN DATE '2026-01-05' AND DATE '2026-01-16'
        """)
    return db


@pytest.fixture(scope="module")
def changed_db(tmp_path_factory, full_window_db):
    db = tmp_path_factory.mktemp("changed") / "other.duckdb"
    shutil.copyfile(full_window_db, db)
    with duckdb.connect(str(db)) as conn:
        conn.execute("CREATE TABLE extra AS SELECT 1 AS value")
    assert db.read_bytes() != full_window_db.read_bytes()
    return db


@pytest.fixture
def run_wrapper(monkeypatch, warm_market_calendars):
    import run_analysis_main
    from tools.agent_harness import runner
    from tools.agent_harness.cli import main

    # Keep the real worker and result-file binding in process so pread removal
    # applies to both sides of the subprocess boundary.
    def run_worker(*, command, success_metrics_builder, json_out, timeout_sec, **common):
        run_analysis_main.cli_main(command[2:])
        metrics = success_metrics_builder("", "")
        assert not metrics.pop("_execution_failed")
        common["artifacts"].extend(metrics.pop("_artifacts"))
        return runner._complete_result(
            runner._success_result(**common, command=command, mode="subprocess", metrics=metrics),
            json_out=json_out,
        )

    monkeypatch.setattr(runner, "_run_subprocess", run_worker)
    return main


@pytest.mark.parametrize("change", ["baseline", "database", "pool", "no_pread", "weekly", "weekly_raw", "monthly_raw"])
@pytest.mark.parametrize("stage", ["dry", "mat", "gate"])
def test_native_wrapper_effective_inputs(
    tmp_path, native_factor, full_window_db, run_wrapper, request, monkeypatch, capsys, change, stage,
):
    source, slot = native_factor
    weekly = change in {"weekly", "weekly_raw"}
    if weekly:
        db = request.getfixturevalue("native_inputs")[0]
    else:
        db = request.getfixturevalue("changed_db") if change == "database" else full_window_db
    if change == "no_pread":
        monkeypatch.delattr(os, "pread", raising=False)
    snapshot = hashlib.sha256(db.read_bytes()).hexdigest()
    count = 3 if change == "pool" else 2
    instruments = ["000001.XSHE", "000002.XSHE", "600000.XSHG"][:count]
    # Keep the monthly differential on the first rebalance and one subsequent session.
    start, end = ("2026-01-13", "2026-01-16") if weekly else ("2026-01-05", "2026-01-06")
    if change in {"weekly_raw", "monthly_raw"}:
        start, end = ("2026-1-13", "2026-1-16") if weekly else ("2026-1-5", "2026-1-6")
    config = tmp_path / "analysis.json"
    config.write_text(json.dumps(dict(
        slot_db=str(db), analysis_period=dict(start_date=start, end_date=end),
        dynamic_pools=dict(all_a=dict(rebalance_schedule="weekly" if weekly else "monthly", max_stocks=count)),
        results_database=dict(duckdb_path=str(tmp_path / "out.duckdb"),
                              factor_values_store=str(tmp_path / "store")),
    )))
    common = ["--slot", str(slot), "--factor", str(source), "--analysis-mode", "cross_sectional",
              "--output-root", str(tmp_path / "output")]
    analysis = ["single-factor-analysis", "--config", str(config), "--materialize-only"]
    gate = ["verify-factor-causality", "--slot-db", str(db), "--start-date", start, "--end-date", end,
            "--instruments", ",".join(reversed(instruments)), "--no-cache",
            "--n-truncations", "1", "--n-pit-samples", "1"]
    argv = {"dry": analysis + ["--dry-run"], "mat": analysis, "gate": gate}[stage]
    run_id = f"{stage}-{change}"
    rc = run_wrapper([*argv, *common, "--run-id", run_id])
    output = capsys.readouterr()
    assert rc == 0, output.out + output.err
    result = json.loads(output.out)
    assert result["ok"] and result["exit_code"] == 0
    metrics = result["metrics"]
    if not hasattr(os, "pread") or not Path("/dev/fd").is_dir():
        assert "effective_inputs" not in metrics
    else:
        period = "2026-01-13..2026-01-16" if weekly else "2026-01-05..2026-01-06"
        if weekly and stage != "gate":
            period = "2026-01-15"
        if stage == "mat":
            effective_date = "2026-01-15" if weekly else "2026-01-05"
            assert metrics["analysis_items"][0]["period_pools_map_mat"] == {effective_date: instruments}
        pools = {period: instruments}
        assert metrics["effective_inputs"] == dict(
            run_id=run_id, snapshot_sha256=snapshot,
            period_pools_sha256=binding._sha(binding._json(pools)),
            instruments_sha256=binding._sha(binding._json(instruments)),
        )


def test_constant_rebalances_share_pool_digest(tmp_path, calendar):
    args = setup_binding(tmp_path, calendar)
    pools = {"2026-01-05": ["X"], "2026-01-12": ["X"]}
    evidence = args["materialization"]["evidence"]
    evidence["period_pools_map_mat"] = args["resolved_pools"] = pools
    result = json.loads(args["execution_result_bytes"])
    result["metrics"]["analysis_items"] = [evidence]
    args["execution_result_bytes"] = json.dumps(result).encode()
    record = binding.build_acceptance_binding_record(**args)
    mat = binding.effective_input_metrics(
        "mat", evidence, pools, evidence["start_date"], evidence["end_date"]
    )["effective_inputs"]
    gate = binding.effective_input_metrics(
        "gate", evidence, record["period_pools_map_gate"],
        evidence["start_date"], evidence["end_date"],
    )["effective_inputs"]
    assert mat["period_pools_sha256"] == gate["period_pools_sha256"]
    assert mat["period_pools_sha256"] == record["common"]["period_pools_sha256"]


def test_effective_inputs_keep_dated_membership_and_union():
    from random import Random

    snapshot = {"db_snapshot_sha256": "a" * 64}
    periods = {"2026-01-05": ["A", "乙"], "2026-01-12": ["A"], "2026-01-19": ["A", "乙"]}

    def read(pools):
        return binding.effective_input_metrics("run", snapshot, pools, "2026-01-05", "2026-01-23")

    expected = dict(run_id="run", snapshot_sha256="a" * 64,
                    period_pools_sha256=binding._sha(binding._json(periods)),
                    instruments_sha256=binding._sha('["A","乙"]'.encode()))
    rng = Random(12)
    for _ in range(20):
        mixed = {}
        for key in rng.sample(list(periods), 3):
            ids = periods[key] + [rng.choice(periods[key])]
            rng.shuffle(ids)
            mixed[key] = ids
        assert read(mixed) == {"effective_inputs": expected}
    continuous = read({**periods, "2026-01-12": ["A", "乙"]})["effective_inputs"]
    assert continuous["instruments_sha256"] == expected["instruments_sha256"]
    assert continuous["period_pools_sha256"] != expected["period_pools_sha256"]
    assert continuous == read({"2026-01-05..2026-01-23": ["乙", "A"]})["effective_inputs"]
    late = {"2026-01-12": ["A", "乙"], "2026-01-19": ["A", "乙"]}
    assert read(late)["effective_inputs"]["period_pools_sha256"] == binding._sha(binding._json(late))
    assert read({}) == read({"2026-01-05": []}) == {}
    for invalid in [None, "", "a" * 63, "g" * 64]:
        snapshot["db_snapshot_sha256"] = invalid
        assert read(periods) == {}


def test_dry_run_rejects_changed_snapshot(tmp_path, native_inputs, monkeypatch, capsys):
    from backtest_and_analysis.analysis_runner import batch_workers
    from tools.agent_harness.cli import main

    if not hasattr(os, "pread") or not Path("/dev/fd").is_dir():
        pytest.skip("Physical snapshot support required")
    db, source, slot = native_inputs
    db = Path(shutil.copyfile(db, tmp_path / "moving.duckdb"))
    resolve = batch_workers._precalculate_dynamic_pools

    def move_after_read(*args):
        pools = resolve(*args)
        stat = db.stat()
        os.utime(db, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        return pools

    monkeypatch.setattr(batch_workers, "_precalculate_dynamic_pools", move_after_read)
    config = tmp_path / "analysis.json"
    config.write_text(json.dumps(dict(
        slot_db=str(db), analysis_period=dict(start_date="2026-01-13", end_date="2026-01-16"),
        dynamic_pools=dict(all_a=dict(rebalance_schedule="weekly", max_stocks=2)),
    )))
    rc = main(["single-factor-analysis", "--config", str(config), "--slot", str(slot),
               "--analysis-mode", "cross_sectional", "--factor", str(source), "--dry-run",
               "--materialize-only", "--output-root", str(tmp_path / "output")])
    result = json.loads(capsys.readouterr().out)
    assert rc == result["exit_code"] == 2 and not result["ok"]
    assert "snapshot changed" in result["error"]["message"]
    assert "effective_inputs" not in result["metrics"]


@pytest.mark.parametrize("case", [
    "exact_match", "empty_period_match", "swapped_periods", "extra_period_key", "wrong_instruments_union",
    "empty_gate_pools", "all_periods_empty", "post_window_period", "tampered_effective_inputs", "non_canonical_period_key",
])
def test_dynamic_period_pools_binding_contract(tmp_path, calendar, case):
    """P1/P2 (NERE-3481): per-period exact equality for dynamic pools, legal empty periods, and strict rejection of swaps/post-window/tampering."""
    from tools.agent_harness.handlers.causal_gate import _load_period_pools_json

    args = setup_binding(tmp_path, calendar)
    if case == "empty_period_match":
        mat_pools = {"2026-01-05": ["A", "B"], "2026-01-08": [], "2026-01-09": ["A", "B"]}
        assert _load_period_pools_json(json.dumps(mat_pools)) == mat_pools
        resolved_pools = {"2026-01-05": ["B", "A"], "2026-01-08": [], "2026-01-09": ["B", "A"]}
        gate_pools = dict(mat_pools)
        instruments = ["A", "B"]
    elif case == "post_window_period":
        mat_pools = {"2026-01-05": ["A"], "2026-01-09": ["B"], "2026-02-01": ["C"]}
        resolved_pools = dict(mat_pools)
        gate_pools = dict(mat_pools)
        instruments = ["A", "B", "C"]
    elif case == "all_periods_empty":
        mat_pools = {"2026-01-05": [], "2026-01-12": []}
        resolved_pools = dict(mat_pools)
        gate_pools = dict(mat_pools)
        instruments = ["A"]
    else:
        mat_pools = {"2026-01-05": ["A", "B"], "2026-01-12": ["B", "C"]}
        resolved_pools = {"2026-01-05": ["B", "A"], "2026-01-12": ["C", "B"]}
        gate_pools = dict(mat_pools)
        instruments = ["A", "B", "C"]
    mat = args["materialization"]["evidence"]
    mat["period_pools_map_mat"] = mat_pools
    args["resolved_pools"] = resolved_pools
    result = json.loads(args["execution_result_bytes"])
    result["metrics"]["analysis_items"] = [mat]
    args["execution_result_bytes"] = json.dumps(result).encode()

    metrics = json.loads(args["causal_report_bytes"])["metrics"]
    metrics["instruments"] = instruments
    metrics["period_pools_map_gate"] = gate_pools
    metrics.update(binding.effective_input_metrics(
        "gate-dyn", metrics["db_snapshot"], metrics["period_pools_map_gate"],
        metrics["start_date"], metrics["end_date"],
    ))
    if case == "swapped_periods":
        metrics["period_pools_map_gate"] = {"2026-01-05": ["B", "C"], "2026-01-12": ["A", "B"]}
    elif case == "extra_period_key":
        metrics["period_pools_map_gate"] = {"2026-01-05": ["A", "B"], "2026-01-08": ["A", "B"], "2026-01-12": ["B", "C"]}
    elif case == "wrong_instruments_union":
        metrics["instruments"] = ["A", "B"]
    elif case == "empty_gate_pools":
        metrics["period_pools_map_gate"] = {}
    elif case == "tampered_effective_inputs":
        metrics["effective_inputs"]["period_pools_sha256"] = "0" * 64
    elif case == "non_canonical_period_key":
        metrics["period_pools_map_gate"] = {"2026-01-05..2026-01-16": ["A", "B", "C"]}
    args["causal_report_bytes"] = harness(metrics)

    if case in ("exact_match", "empty_period_match"):
        record = binding.build_acceptance_binding_record(**args)
        assert record["period_pools_map_gate"] == mat_pools
        assert record["common"]["period_pools_sha256"] == metrics["effective_inputs"]["period_pools_sha256"]
        assert binding.verify_acceptance_binding_record(record, **args) is True
    else:
        with pytest.raises(ValueError, match="period pools|Invalid stock pool key"):
            binding.build_acceptance_binding_record(**args)


@pytest.fixture(scope="module")
def two_period_context(tmp_path_factory, full_window_db, native_factor):
    from slots import build_slot_from_config
    from utils.code_version import resolve_code_version

    source, slot_file = native_factor
    db = tmp_path_factory.mktemp("two_period") / "dyn_two_period.duckdb"
    shutil.copyfile(full_window_db, db)
    with duckdb.connect(str(db)) as conn:
        # Week 1 (<=2026-01-09): top-2 market_cap are 000001.XSHE & 000002.XSHE.
        # Week 2 (>=2026-01-12): top-2 market_cap rotate to 000002.XSHE & 600000.XSHG.
        conn.execute("""
            UPDATE equity_valuation_1d
            SET market_cap = CASE
                WHEN trade_date < DATE '2026-01-12' AND instrument_id = '000001.XSHE' THEN 300.0
                WHEN trade_date < DATE '2026-01-12' AND instrument_id = '000002.XSHE' THEN 200.0
                WHEN trade_date < DATE '2026-01-12' THEN 10.0
                WHEN trade_date >= DATE '2026-01-12' AND instrument_id = '000002.XSHE' THEN 300.0
                WHEN trade_date >= DATE '2026-01-12' AND instrument_id = '600000.XSHG' THEN 250.0
                ELSE 10.0
            END
        """)
    with pytest.MonkeyPatch.context() as mp, duckdb.connect(str(db), read_only=True) as conn:
        mp.setenv("QUANTATION_CODE_VERSION", "1" * 40)
        slot = build_slot_from_config(slot_file, connection=conn)
        ts_grid = slot.calendar.bar_grid("1d", "2026-01-05", "2026-01-16")[["timestamp_utc"]].copy()
        observed = (
            binding.capture_inputs(
                conn, commit_sha=resolve_code_version()[0], closure={"ratio": source},
                execution={"analysis_mode": "cross_sectional"},
            )
            if hasattr(os, "pread") and Path("/dev/fd").is_dir()
            else None
        )
    return db, source, slot_file, ts_grid, observed


@pytest.fixture(scope="module")
def two_period_materialization(tmp_path_factory, two_period_context, warm_market_calendars):
    """Run real single-factor-analysis --materialize-only once at module scope to stay <2s per test."""
    import io
    from contextlib import redirect_stdout
    import run_analysis_main
    from tools.agent_harness import runner
    from tools.agent_harness.cli import main

    db, source, slot_file, ts_grid, observed = two_period_context
    if observed is None:
        return None
    root = tmp_path_factory.mktemp("two_period_mat")
    cache = root / "cache"
    cache.mkdir()
    store_root = root / "store"
    config_path = root / "analysis.json"
    start, end = "2026-01-05", "2026-01-16"
    config_path.write_text(json.dumps(dict(
        slot_db=str(db),
        analysis_period=dict(start_date=start, end_date=end),
        dynamic_pools=dict(all_a=dict(rebalance_schedule="weekly", max_stocks=2, sort_by="market_cap", ascending=False)),
        results_database=dict(duckdb_path=str(root / "out.duckdb"), factor_values_store=str(store_root)),
    )), encoding="utf-8")

    def run_worker(*, command, success_metrics_builder, json_out, timeout_sec, **common):
        run_analysis_main.cli_main(command[2:])
        metrics = success_metrics_builder("", "")
        assert not metrics.pop("_execution_failed")
        common["artifacts"].extend(metrics.pop("_artifacts"))
        return runner._complete_result(
            runner._success_result(**common, command=command, mode="subprocess", metrics=metrics),
            json_out=json_out,
        )

    buf = io.StringIO()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("QUANT_CACHE_DIR", str(cache))
        mp.setenv("QUANTATION_CODE_VERSION", "1" * 40)
        mp.setattr(runner, "_run_subprocess", run_worker)
        with redirect_stdout(buf):
            rc_mat = main([
                "single-factor-analysis", "--config", str(config_path), "--materialize-only",
                "--slot", str(slot_file), "--factor", str(source), "--analysis-mode", "cross_sectional",
                "--output-root", str(root / "mat_out"), "--run-id", "dyn-mat",
            ])
    assert rc_mat == 0, buf.getvalue()
    mat_payload = json.loads(buf.getvalue())
    return dict(
        db=db, source=source, slot_file=slot_file, ts_grid=ts_grid, observed=observed,
        store_root=store_root, config_path=config_path, mat_payload=mat_payload, start=start, end=end,
    )


@pytest.mark.slow
def test_dynamic_two_period_pool_end_to_end_binding(
    tmp_path, two_period_materialization, run_wrapper, monkeypatch, capsys,
):
    """P1 (NERE-3481): real single-factor-analysis --materialize-only + verify-factor-causality --period-pools-json binding."""
    if two_period_materialization is None:
        pytest.skip("Physical snapshot support required")

    m = two_period_materialization
    monkeypatch.setenv("QUANTATION_CODE_VERSION", "1" * 40)
    mat_payload = m["mat_payload"]
    mat_item = mat_payload["metrics"]["analysis_items"][0]
    period_pools = mat_item["period_pools_map_mat"]
    assert len(period_pools) >= 2 and len({tuple(sorted(v)) for v in period_pools.values()}) >= 2

    pools_json = tmp_path / "period_pools.json"
    pools_json.write_text(json.dumps(period_pools, sort_keys=True), encoding="utf-8")
    rc_gate = run_wrapper([
        "verify-factor-causality", "--factor", str(m["source"]), "--slot", str(m["slot_file"]),
        "--slot-db", str(m["db"]), "--period-pools-json", str(pools_json),
        "--start-date", m["start"], "--end-date", m["end"], "--no-cache",
        "--analysis-mode", "cross_sectional", "--n-truncations", "5", "--n-pit-samples", "3",
        "--on-failure", "reject", "--seed", "12",
        "--output-root", str(tmp_path / "gate_out"), "--run-id", "dyn-gate",
    ])
    gate_out = capsys.readouterr()
    assert rc_gate == 0, gate_out.out + gate_out.err
    gate_payload = json.loads(gate_out.out)
    gate_metrics = gate_payload["metrics"]
    expected_canonical = {k: sorted(set(v)) for k, v in sorted(period_pools.items())}
    assert gate_metrics["period_pools_map_gate"] == expected_canonical
    assert gate_metrics["effective_inputs"]["period_pools_sha256"] == mat_payload["metrics"]["effective_inputs"]["period_pools_sha256"]
    assert gate_metrics["effective_inputs"]["instruments_sha256"] == mat_payload["metrics"]["effective_inputs"]["instruments_sha256"]

    exec_art = next(a["path"] for a in mat_payload["artifacts"] if a["artifact_type"] == "execution_result")
    union_stocks = sorted({s for ids in expected_canonical.values() for s in ids})
    grid = m["ts_grid"].merge(pd.DataFrame({"instrument_id": union_stocks}), how="cross")
    binding_args = dict(
        materialization=dict(store=MarketFactorValueStore(m["store_root"]), evidence=mat_item, expected_grid=grid),
        mat_inputs=m["observed"],
        gate_inputs=json.loads(json.dumps(m["observed"])),
        resolved_pools=expected_canonical,
        config_bytes=m["config_path"].read_bytes(),
        execution_result_bytes=Path(exec_art).read_bytes(),
        step1_report_bytes=b'{"passed":true}',
        causal_report_bytes=gate_out.out.encode(),
        gate_parameters=dict(
            seed=12, on_failure="reject", n_truncations=5, n_pit_samples=3,
            use_cache=False, analysis_mode="cross_sectional",
        ),
    )
    record = binding.build_acceptance_binding_record(**binding_args)
    assert record["period_pools_map_gate"] == expected_canonical
    assert record["common"]["period_pools_sha256"] == mat_payload["metrics"]["effective_inputs"]["period_pools_sha256"]
    assert binding.verify_acceptance_binding_record(record, **binding_args) is True


@pytest.fixture(scope="module")
def sf4_no_master_context(tmp_path_factory, full_window_db, native_factor, warm_market_calendars):
    """Module-scoped dropped-ref_security_master DB and dual cold materializations for SF-4 (<2s per test)."""
    import io
    from contextlib import redirect_stdout
    import run_analysis_main
    from slots import build_slot_from_config
    from tools.agent_harness import runner
    from tools.agent_harness.cli import main
    from utils.code_version import resolve_code_version

    if not hasattr(os, "pread") or not Path("/dev/fd").is_dir():
        return None
    source, slot_file = native_factor
    root = tmp_path_factory.mktemp("sf4_no_master")
    db = root / "no_master.duckdb"
    shutil.copyfile(full_window_db, db)
    with duckdb.connect(str(db)) as conn:
        conn.execute("DROP TABLE main.ref_security_master")
    start, end = "2026-01-05", "2026-01-16"
    with pytest.MonkeyPatch.context() as mp, duckdb.connect(str(db), read_only=True) as conn:
        mp.setenv("QUANTATION_CODE_VERSION", "1" * 40)
        slot = build_slot_from_config(slot_file, connection=conn)
        ts_grid = slot.calendar.bar_grid("1d", start, end)[["timestamp_utc"]].copy()
        observed = binding.capture_inputs(
            conn, commit_sha=resolve_code_version()[0], closure={"ratio": source},
            execution={"analysis_mode": "cross_sectional"},
        )
    grid = ts_grid.merge(pd.DataFrame({"instrument_id": ["000001.XSHE", "600000.XSHG"]}), how="cross")

    def _run_cold(name: str):
        run_root = root / name
        env_out = run_root / "env_outputs"
        env_out.mkdir(parents=True)
        store_root = run_root / "store"
        out_root = run_root / "output"
        cfg = {
            "slot_db": str(db),
            "analysis_period": {"start_date": start, "end_date": end},
            "analysis_settings": {"factor_id": "synthetic_alpha_factor"},
            "dynamic_pools": {
                "csi300_idx": {
                    "enabled": True,
                    "universe_id": "000300.XSHG",
                    "filters": [],
                    "rebalance_schedule": "monthly",
                }
            },
            "results_database": {
                "duckdb_path": str(run_root / "out.duckdb"),
                "factor_values_store": str(store_root),
            },
        }
        cfg_path = run_root / "analysis.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        def run_worker(*, command, success_metrics_builder, json_out, timeout_sec, **common):
            run_analysis_main.cli_main(command[2:])
            metrics = success_metrics_builder("", "")
            assert not metrics.pop("_execution_failed")
            common["artifacts"].extend(metrics.pop("_artifacts"))
            return runner._complete_result(
                runner._success_result(**common, command=command, mode="subprocess", metrics=metrics),
                json_out=json_out,
            )

        buf = io.StringIO()
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("ALPHAKILN_ROOT", str(env_out))
            mp.setenv("ALPHAKILN_OUTPUTS_DIR", str(env_out))
            mp.setenv("QUANTATION_CODE_VERSION", "1" * 40)
            mp.setattr(runner, "_run_subprocess", run_worker)
            with redirect_stdout(buf):
                rc = main([
                    "single-factor-analysis", "--config", str(cfg_path), "--materialize-only",
                    "--slot", str(slot_file), "--factor", str(source), "--analysis-mode", "cross_sectional",
                    "--output-root", str(out_root), "--run-id", f"sf4-{name}",
                ])
        assert rc == 0, buf.getvalue()
        payload = json.loads(buf.getvalue())
        item = payload["metrics"]["analysis_items"][0]
        store = MarketFactorValueStore(store_root)
        exec_art = Path(next(a["path"] for a in payload["artifacts"] if a["artifact_type"] == "execution_result"))
        exec_doc = json.loads(exec_art.read_text(encoding="utf-8"))
        ev_cold = dict(
            item,
            config_sha256=exec_doc["config_sha256"],
            execution_id=exec_doc["execution_id"],
            dependency_closure_sha256=observed["dependency_closure_sha256"],
            closure_hashes=observed["closure_hashes"],
            commit_sha=observed["commit_sha"],
            execution=observed["execution"],
            output_root=str(out_root),
        )
        return dict(
            payload=payload, store=store, evidence=ev_cold, raw_item=item, expected_grid=grid,
            config_bytes=cfg_path.read_bytes(), execution_result_bytes=exec_art.read_bytes(),
        )

    return dict(
        db=db, source=source, slot_file=slot_file, start=start, end=end,
        observed=observed, grid=grid, cold_runs=[_run_cold("cold1"), _run_cold("cold2")],
    )


def test_sf4_materialize_only_canonical_factor_id_and_dual_cold_start(sf4_no_master_context):
    """NERE-3519 SF-4a: canonical factor_id + universe_id without ref_security_master + dual cold start."""
    if sf4_no_master_context is None:
        pytest.skip("Physical snapshot support required")
    c0, c1 = sf4_no_master_context["cold_runs"]
    for run in (c0, c1):
        assert run["payload"]["ok"] is True
        assert run["raw_item"]["factor_name"] == "Ratio"
        assert run["raw_item"]["receipt"]["factor_id"] == "synthetic_alpha_factor"
        assert json.loads(run["store"].identities_path.read_text(encoding="utf-8").splitlines()[0])["factor_id"] == "synthetic_alpha_factor"
        assert json.loads(run["store"].batches_path.read_text(encoding="utf-8").splitlines()[0])["factor_id"] == "synthetic_alpha_factor"
    assert len(binding.verify_dual_cold_start(c0, c1)) == 64


def test_sf4_materialize_only_acceptance_binding_with_canonical_factor_id(
    tmp_path, sf4_no_master_context, run_wrapper, monkeypatch, capsys,
):
    """NERE-3519 SF-4b: end-to-end build_acceptance_binding_record + verify_acceptance_binding_record."""
    if sf4_no_master_context is None:
        pytest.skip("Physical snapshot support required")
    ctx = sf4_no_master_context
    c0 = ctx["cold_runs"][0]
    pools = c0["raw_item"]["period_pools_map_mat"]
    monkeypatch.setenv("QUANTATION_CODE_VERSION", "1" * 40)
    rc_gate = run_wrapper([
        "verify-factor-causality", "--factor", str(ctx["source"]),
        "--slot", str(ctx["slot_file"]), "--slot-db", str(ctx["db"]),
        "--period-pools-json", json.dumps(pools), "--no-cache",
        "--start-date", ctx["start"], "--end-date", ctx["end"],
        "--analysis-mode", "cross_sectional", "--n-truncations", "5",
        "--n-pit-samples", "3", "--on-failure", "reject", "--seed", "12",
        "--output-root", str(tmp_path / "gate_out"), "--run-id", "sf4-gate",
    ])
    gate_out = capsys.readouterr()
    assert rc_gate == 0, gate_out.out + gate_out.err
    gate_metrics = json.loads(gate_out.out)["metrics"]
    assert gate_metrics["period_pools_map_gate"] == {
        key: sorted(set(members)) for key, members in pools.items()
    }
    binding_args = dict(
        materialization=dict(store=c0["store"], evidence=c0["raw_item"], expected_grid=ctx["grid"]),
        mat_inputs=ctx["observed"],
        gate_inputs=json.loads(json.dumps(ctx["observed"])),
        resolved_pools=pools,
        config_bytes=c0["config_bytes"],
        execution_result_bytes=c0["execution_result_bytes"],
        step1_report_bytes=b'{"passed":true}',
        causal_report_bytes=gate_out.out.encode(),
        gate_parameters=dict(
            seed=12, on_failure="reject", n_truncations=5, n_pit_samples=3,
            use_cache=False, analysis_mode="cross_sectional",
        ),
    )
    record = binding.build_acceptance_binding_record(**binding_args)
    assert record["common"]["factor_id"] == "synthetic_alpha_factor"
    assert binding.verify_acceptance_binding_record(record, **binding_args) is True


def _sf4_run_config(tmp_path, ctx, run_wrapper, monkeypatch, capsys, name: str, *, settings: dict | None = None):
    run_root = tmp_path / name
    env_out = run_root / "env_outputs"
    env_out.mkdir(parents=True)
    store_root = run_root / "store"
    cfg = {
        "slot_db": str(ctx["db"]),
        "analysis_period": {"start_date": ctx["start"], "end_date": ctx["end"]},
        "dynamic_pools": {
            "csi300_idx": {
                "enabled": True,
                "universe_id": "000300.XSHG",
                "filters": [],
                "rebalance_schedule": "monthly",
            }
        },
        "results_database": {
            "duckdb_path": str(run_root / "out.duckdb"),
            "factor_values_store": str(store_root),
        },
    }
    if settings is not None:
        cfg["analysis_settings"] = settings
    cfg_path = run_root / "analysis.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setenv("ALPHAKILN_ROOT", str(env_out))
    monkeypatch.setenv("ALPHAKILN_OUTPUTS_DIR", str(env_out))
    monkeypatch.setenv("QUANTATION_CODE_VERSION", "1" * 40)
    rc = run_wrapper([
        "single-factor-analysis", "--config", str(cfg_path), "--materialize-only",
        "--slot", str(ctx["slot_file"]), "--factor", str(ctx["source"]), "--analysis-mode", "cross_sectional",
        "--output-root", str(run_root / "output"), "--run-id", f"sf4-{name}",
    ])
    return rc, capsys.readouterr().out, store_root


def test_sf4_materialize_only_default_factor_id(
    tmp_path, sf4_no_master_context, run_wrapper, monkeypatch, capsys,
):
    """NERE-3519 SF-4c: omitted factor_id preserves legacy default '{ClassName}_{pool_name}'."""
    if sf4_no_master_context is None:
        pytest.skip("Physical snapshot support required")
    rc_def, out_def, store_def = _sf4_run_config(tmp_path, sf4_no_master_context, run_wrapper, monkeypatch, capsys, "default_id")
    assert rc_def == 0, out_def
    item_def = json.loads(out_def)["metrics"]["analysis_items"][0]
    assert item_def["receipt"]["factor_id"] == "Ratio_csi300_idx"
    assert json.loads(MarketFactorValueStore(store_def).identities_path.read_text(encoding="utf-8").splitlines()[0])["factor_id"] == "Ratio_csi300_idx"


@pytest.mark.parametrize("bad_id", ["", "bad id", 123, None])
def test_sf4_materialize_only_invalid_factor_id_fails_closed(
    tmp_path, sf4_no_master_context, run_wrapper, monkeypatch, capsys, bad_id,
):
    """NERE-3519 SF-4d: illegal factor_id fails closed at preflight (rc=2) and runner setup."""
    from backtest_and_analysis.analysis_runner.factor_execution import _parse_dynamic_factor_setup

    if sf4_no_master_context is None:
        pytest.skip("Physical snapshot support required")
    rc_bad, out_bad, _ = _sf4_run_config(
        tmp_path, sf4_no_master_context, run_wrapper, monkeypatch, capsys, "bad", settings={"factor_id": bad_id},
    )
    assert rc_bad == 2
    assert json.loads(out_bad)["ok"] is False
    with pytest.raises(ValueError, match="factor_id"):
        _parse_dynamic_factor_setup(object, {"name": "csi300_idx"}, {"factor_id": bad_id})


def test_sf1_default_full_sha256_purity_never_silently_downgrades(tmp_path, calendar, full_window_db, monkeypatch):
    """NERE-3520 SF-1: default full_sha256 stays exact 5 keys & full-file digest even when file > sampling window."""
    if not hasattr(os, "pread") or not Path("/dev/fd").is_dir():
        pytest.skip("Physical snapshot support required")
    monkeypatch.setattr(binding, "_SAMPLED_HEAD_BYTES", 4096)
    monkeypatch.setattr(binding, "_SAMPLED_TAIL_BYTES", 4096)
    monkeypatch.setattr(binding, "_SAMPLED_INTERIOR_COUNT", 4)
    monkeypatch.setattr(binding, "_SAMPLED_INTERIOR_BLOCK_BYTES", 1024)
    assert full_window_db.stat().st_size > 4096 + 4096 + 4 * 1024

    expected_sha = hashlib.sha256(full_window_db.read_bytes()).hexdigest()
    with duckdb.connect(str(full_window_db), read_only=True) as conn:
        snap = binding.database_snapshot(conn)
        observed = binding.capture_inputs(
            conn, commit_sha="1" * 40, closure={"alpha": __file__},
            execution={"analysis_mode": "cross_sectional"},
        )
    assert set(snap.keys()) == {"db_snapshot_sha256", "db_size", "db_mtime_ns", "db_device", "db_inode"}
    assert snap["db_snapshot_sha256"] == observed["db_snapshot_sha256"] == expected_sha
    assert binding.effective_input_metrics(
        "r1", snap, {"2026-01-05": ["X"]}, "2026-01-05", "2026-01-16",
    )["effective_inputs"]["snapshot_sha256"] == expected_sha

    args = setup_binding(tmp_path, calendar)
    record = binding.build_acceptance_binding_record(**args)
    assert record["snapshot_attestation"] == {
        "snapshot_mode": "full_sha256",
        "verification_scope": "full_file_byte_digest",
        "covers_full_file_bytes": True,
    }
    assert binding.verify_acceptance_binding_record(record, **args) is True
    assert binding.verify_dual_cold_start(cold(tmp_path / "c1", calendar), cold(tmp_path / "c2", calendar))


@pytest.fixture(scope="module")
def frozen_e2e_context(tmp_path_factory, full_window_db, native_factor, warm_market_calendars):
    """Module-scoped frozen_readonly_profile E2E fixture (dual cold starts + causal gate, <2s per test)."""
    import io
    from contextlib import redirect_stdout
    import run_analysis_main
    from slots import build_slot_from_config
    from tools.agent_harness import runner
    from tools.agent_harness.cli import main
    from utils.code_version import resolve_code_version

    if not hasattr(os, "pread") or not Path("/dev/fd").is_dir():
        return None
    source, slot_file = native_factor
    root = tmp_path_factory.mktemp("sf2_frozen_e2e")
    start, end = "2026-01-05", "2026-01-16"
    with pytest.MonkeyPatch.context() as mp, duckdb.connect(str(full_window_db), read_only=True) as conn:
        mp.setenv("QUANTATION_CODE_VERSION", "1" * 40)
        slot = build_slot_from_config(slot_file, connection=conn)
        ts_grid = slot.calendar.bar_grid("1d", start, end)[["timestamp_utc"]].copy()
        observed_frozen = binding.capture_inputs(
            conn, commit_sha=resolve_code_version()[0], closure={"ratio": source},
            execution={"analysis_mode": "cross_sectional"},
            snapshot_mode=binding.SNAPSHOT_MODE_FROZEN_READONLY,
        )
        observed_full = binding.capture_inputs(
            conn, commit_sha=resolve_code_version()[0], closure={"ratio": source},
            execution={"analysis_mode": "cross_sectional"},
            snapshot_mode=binding.SNAPSHOT_MODE_FULL,
        )
    grid = ts_grid.merge(pd.DataFrame({"instrument_id": ["000001.XSHE", "600000.XSHG"]}), how="cross")

    def _run_cold(name: str, *, dry_run: bool = False):
        run_root = root / name
        env_out = run_root / "env_outputs"
        env_out.mkdir(parents=True)
        store_root = run_root / "store"
        out_root = run_root / "output"
        cfg = {
            "slot_db": str(full_window_db),
            "analysis_period": {"start_date": start, "end_date": end},
            "analysis_settings": {
                "factor_id": "synthetic_ratio_factor",
                "db_snapshot_mode": "frozen_readonly_profile",
            },
            "dynamic_pools": {
                "csi300_idx": {
                    "enabled": True,
                    "universe_id": "000300.XSHG",
                    "filters": [],
                    "rebalance_schedule": "monthly",
                }
            },
            "results_database": {
                "duckdb_path": str(run_root / "out.duckdb"),
                "factor_values_store": str(store_root),
            },
        }
        cfg_path = run_root / "analysis.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        def run_worker(*, command, success_metrics_builder, json_out, timeout_sec, **common):
            run_analysis_main.cli_main(command[2:])
            metrics = success_metrics_builder("", "")
            assert not metrics.pop("_execution_failed")
            common["artifacts"].extend(metrics.pop("_artifacts"))
            return runner._complete_result(
                runner._success_result(**common, command=command, mode="subprocess", metrics=metrics),
                json_out=json_out,
            )

        argv = [
            "single-factor-analysis", "--config", str(cfg_path), "--materialize-only",
            "--slot", str(slot_file), "--factor", str(source), "--analysis-mode", "cross_sectional",
            "--output-root", str(out_root), "--run-id", f"sf2-{name}",
        ]
        if dry_run:
            argv.append("--dry-run")
        buf = io.StringIO()
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("ALPHAKILN_ROOT", str(env_out))
            mp.setenv("ALPHAKILN_OUTPUTS_DIR", str(env_out))
            mp.setenv("QUANTATION_CODE_VERSION", "1" * 40)
            mp.setattr(runner, "_run_subprocess", run_worker)
            with redirect_stdout(buf):
                rc = main(argv)
        assert rc == 0, buf.getvalue()
        payload = json.loads(buf.getvalue())
        if dry_run:
            return payload
        item = payload["metrics"]["analysis_items"][0]
        store = MarketFactorValueStore(store_root)
        exec_art = Path(next(a["path"] for a in payload["artifacts"] if a["artifact_type"] == "execution_result"))
        exec_doc = json.loads(exec_art.read_text(encoding="utf-8"))
        ev_cold = dict(
            item,
            config_sha256=exec_doc["config_sha256"],
            execution_id=exec_doc["execution_id"],
            dependency_closure_sha256=observed_frozen["dependency_closure_sha256"],
            closure_hashes=observed_frozen["closure_hashes"],
            commit_sha=observed_frozen["commit_sha"],
            execution=observed_frozen["execution"],
            output_root=str(out_root),
        )
        return dict(
            payload=payload, store=store, evidence=ev_cold, raw_item=item, expected_grid=grid,
            config_bytes=cfg_path.read_bytes(), execution_result_bytes=exec_art.read_bytes(),
        )

    c0 = _run_cold("cold1")
    c1 = _run_cold("cold2")
    dry_payload = _run_cold("dry", dry_run=True)
    pools = c0["raw_item"]["period_pools_map_mat"]
    gate_buf = io.StringIO()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("QUANTATION_CODE_VERSION", "1" * 40)
        with redirect_stdout(gate_buf):
            rc_gate = main([
                "verify-factor-causality", "--factor", str(source),
                "--slot", str(slot_file), "--slot-db", str(full_window_db),
                "--period-pools-json", json.dumps(pools), "--no-cache",
                "--db-snapshot-mode", "frozen_readonly_profile",
                "--start-date", start, "--end-date", end,
                "--analysis-mode", "cross_sectional", "--n-truncations", "5",
                "--n-pit-samples", "3", "--on-failure", "reject", "--seed", "12",
                "--output-root", str(root / "gate_out"), "--run-id", "sf2-gate",
            ])
    assert rc_gate == 0, gate_buf.getvalue()
    return dict(
        db=full_window_db, source=source, slot_file=slot_file, start=start, end=end,
        observed_frozen=observed_frozen, observed_full=observed_full, grid=grid,
        cold_runs=[c0, c1], dry_payload=dry_payload, gate_bytes=gate_buf.getvalue().encode(),
        pools=pools,
    )


def test_sf2_frozen_readonly_profile_end_to_end_binding_and_dual_cold_start(frozen_e2e_context):
    """NERE-3520 SF-2: frozen_readonly_profile E2E materialization, causal gate, dual cold start & binding."""
    if frozen_e2e_context is None:
        pytest.skip("Physical snapshot support required")
    ctx = frozen_e2e_context
    c0, c1 = ctx["cold_runs"]
    gate_payload = json.loads(ctx["gate_bytes"])
    gate_metrics = gate_payload["metrics"]
    gate_snap = gate_metrics["db_snapshot"]

    assert "effective_inputs" not in ctx["dry_payload"]["metrics"]
    assert "effective_inputs" not in c0["payload"]["metrics"]
    assert "effective_inputs" not in gate_metrics
    for stage_map in (c0["raw_item"], c1["raw_item"], ctx["observed_frozen"], gate_snap):
        assert "db_snapshot_sha256" not in stage_map
        assert stage_map["db_snapshot_mode"] == "frozen_readonly_profile"
    assert binding.effective_input_metrics(
        "r1", gate_snap, ctx["pools"], ctx["start"], ctx["end"],
    ) == {}
    assert len(binding.verify_dual_cold_start(c0, c1)) == 64

    summaries = gate_snap["db_table_summaries"]
    assert "market_db_profile" not in summaries
    assert "equity_valuation_1d" in summaries
    with duckdb.connect(str(ctx["db"]), read_only=True) as conn:
        row_count, lo, hi = conn.execute(
            "SELECT COUNT(*), MIN(trade_date), MAX(trade_date) FROM main.equity_valuation_1d"
        ).fetchone()
    assert summaries["equity_valuation_1d"] == {
        "row_count": int(row_count),
        "date_column": "trade_date",
        "min_date": lo.isoformat(),
        "max_date": hi.isoformat(),
    }

    binding_args = dict(
        materialization=dict(store=c0["store"], evidence=c0["raw_item"], expected_grid=ctx["grid"]),
        mat_inputs=ctx["observed_frozen"],
        gate_inputs=json.loads(json.dumps(ctx["observed_frozen"])),
        resolved_pools=ctx["pools"],
        config_bytes=c0["config_bytes"],
        execution_result_bytes=c0["execution_result_bytes"],
        step1_report_bytes=b'{"passed":true}',
        causal_report_bytes=ctx["gate_bytes"],
        gate_parameters=dict(
            seed=12, on_failure="reject", n_truncations=5, n_pit_samples=3,
            use_cache=False, analysis_mode="cross_sectional",
        ),
    )
    record = binding.build_acceptance_binding_record(**binding_args)
    att = record["snapshot_attestation"]
    assert att["snapshot_mode"] == "frozen_readonly_profile"
    assert att["covers_full_file_bytes"] is False
    assert att["total_bytes"] == ctx["db"].stat().st_size
    assert 0 < att["sampled_bytes"] <= att["total_bytes"]
    assert att["table_count_verified"] == len(summaries)
    assert binding.verify_acceptance_binding_record(record, **binding_args) is True


def test_sf3_sampled_window_coverage_and_change_sensitivity(tmp_path, full_window_db, monkeypatch):
    """NERE-3520 SF-3: determinism, SQL/meta mutations, head/interior/tail byte flips, and early EOF."""
    if not hasattr(os, "pread") or not Path("/dev/fd").is_dir():
        pytest.skip("Physical snapshot support required")
    monkeypatch.setattr(binding, "_SAMPLED_HEAD_BYTES", 4096)
    monkeypatch.setattr(binding, "_SAMPLED_TAIL_BYTES", 4096)
    monkeypatch.setattr(binding, "_SAMPLED_INTERIOR_COUNT", 4)
    monkeypatch.setattr(binding, "_SAMPLED_INTERIOR_BLOCK_BYTES", 1024)

    db = tmp_path / "sample_sens.duckdb"
    shutil.copyfile(full_window_db, db)
    with duckdb.connect(str(db)) as conn:
        conn.execute("CREATE SCHEMA IF NOT EXISTS meta")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS meta.cache_revision "
            "(singleton BOOLEAN PRIMARY KEY CHECK(singleton), generation VARCHAR NOT NULL)"
        )
        conn.execute("INSERT OR REPLACE INTO meta.cache_revision VALUES (TRUE, 'gen-001')")
    assert db.stat().st_size > 4096 + 4096 + 4 * 1024

    def _snap():
        with duckdb.connect(str(db), read_only=True) as conn:
            return binding.database_snapshot(conn, snapshot_mode=binding.SNAPSHOT_MODE_FROZEN_READONLY)

    # 1. Cross-connection determinism + exact sampled_bytes < total_bytes.
    s1, s2 = _snap(), _snap()
    assert s1 == s2
    assert s1["db_sampled_bytes"] == 4096 + 4 * 1024 + 4096 < s1["db_size"]
    assert s1["db_snapshot_attestation"]["covers_full_file_bytes"] is False

    # 4. In-place byte flip at head / interior / tail with identical stat (mtime/ctime/size unchanged).
    ranges = binding._sampled_block_ranges(s1["db_size"])
    assert len(ranges) == 6  # head + 4 interior + tail
    real_pread = os.pread
    for target_off, _ in (ranges[0], ranges[2], ranges[-1]):
        def _flip_pread(fd, length, offset, _t=target_off):
            data = real_pread(fd, length, offset)
            if offset <= _t < offset + len(data):
                idx = _t - offset
                buf = bytearray(data)
                buf[idx] ^= 0xFF
                return bytes(buf)
            return data

        with monkeypatch.context() as mp:
            mp.setattr(os, "pread", _flip_pread)
            flipped = _snap()
        assert flipped["db_size"] == s1["db_size"] and flipped["db_mtime_ns"] == s1["db_mtime_ns"]
        assert flipped["db_sampled_blocks_sha256"] != s1["db_sampled_blocks_sha256"]
        assert flipped["db_snapshot_fingerprint_sha256"] != s1["db_snapshot_fingerprint_sha256"]

    # 5. Early EOF during _pread_exact raises ValueError("Invalid acceptance evidence: snapshot changed").
    with monkeypatch.context() as mp:
        mp.setattr(os, "pread", lambda fd, length, offset: b"")
        with pytest.raises(ValueError, match="Invalid acceptance evidence: snapshot changed"):
            _snap()

    # 3. Updating meta.cache_revision changes db_data_version and db_snapshot_fingerprint_sha256.
    with duckdb.connect(str(db)) as conn:
        conn.execute("UPDATE meta.cache_revision SET generation = 'gen-002'")
    s_meta = _snap()
    assert s_meta["db_data_version"] != s1["db_data_version"]
    assert s_meta["db_snapshot_fingerprint_sha256"] != s1["db_snapshot_fingerprint_sha256"]

    # 2. SQL INSERT changing row count & date range changes db_table_summaries & fingerprint.
    with duckdb.connect(str(db)) as conn:
        conn.execute(
            "INSERT INTO main.ref_trading_calendar (calendar_id, trade_date, is_open) "
            "VALUES ('XSHG', DATE '2026-02-02', true)"
        )
    s_sql = _snap()
    assert s_sql["db_table_summaries"]["ref_trading_calendar"]["row_count"] == (
        s_meta["db_table_summaries"]["ref_trading_calendar"]["row_count"] + 1
    )
    assert s_sql["db_table_summaries"]["ref_trading_calendar"]["max_date"] == "2026-02-02"
    assert s_sql["db_table_summaries_sha256"] != s_meta["db_table_summaries_sha256"]
    assert s_sql["db_snapshot_fingerprint_sha256"] != s_meta["db_snapshot_fingerprint_sha256"]


@pytest.mark.parametrize("case", [
    "missing_profile",
    "invalid_mode_sampled",
    "invalid_mode_empty",
    "invalid_mode_conflict",
    "forged_sha256_hex",
    "forged_sha256_none",
    "cross_mode_mat_full_gate_frozen",
    "cross_mode_mat_frozen_gate_full",
    "cross_mode_dual_cold",
    "tampered_summaries",
    "tampered_data_version",
    "tampered_covers_full_true",
    "forged_effective_inputs",
    "mismatched_db_profile_hash",
])
def test_sf4_anti_spoofing_and_cross_mode_isolation(
    tmp_path, frozen_e2e_context, case,
):
    """NERE-3520 SF-4: all 6 classes of spoofing, illegal modes, and cross-mode mixing fail closed."""
    from backtest_and_analysis.analysis_runner.factor_execution import _parse_dynamic_factor_setup
    from utils.config.analysis import resolve_optional_db_snapshot_mode

    if frozen_e2e_context is None:
        pytest.skip("Physical snapshot support required")

    if case == "missing_profile":
        db = tmp_path / "no_profile.duckdb"
        with duckdb.connect(str(db)) as conn:
            conn.execute("CREATE TABLE bars AS SELECT 1 AS price")
        with duckdb.connect(str(db), read_only=True) as conn:
            with pytest.raises(ValueError, match="Invalid acceptance evidence"):
                binding.database_snapshot(conn, snapshot_mode=binding.SNAPSHOT_MODE_FROZEN_READONLY)
        return

    if case in ("invalid_mode_sampled", "invalid_mode_empty", "invalid_mode_conflict"):
        bad = "sampled" if case == "invalid_mode_sampled" else ""
        if case != "invalid_mode_conflict":
            with pytest.raises(ValueError, match="db_snapshot_mode"):
                binding.normalize_snapshot_mode(bad)
            with pytest.raises(ValueError, match="db_snapshot_mode"):
                resolve_optional_db_snapshot_mode({"db_snapshot_mode": bad})
            with pytest.raises(ValueError, match="db_snapshot_mode"):
                _parse_dynamic_factor_setup(object, {"name": "all_a"}, {"analysis_settings": {"db_snapshot_mode": bad}})
        else:
            conflict = {
                "db_snapshot_mode": "full_sha256",
                "analysis_settings": {"db_snapshot_mode": "frozen_readonly_profile"},
            }
            with pytest.raises(ValueError, match="Conflicting db_snapshot_mode"):
                resolve_optional_db_snapshot_mode(conflict)
            with pytest.raises(ValueError, match="Conflicting db_snapshot_mode"):
                _parse_dynamic_factor_setup(object, {"name": "all_a"}, conflict)
        return

    ctx = frozen_e2e_context
    c0, c1 = ctx["cold_runs"]
    if case == "cross_mode_dual_cold":
        c1_copy = dict(c1, evidence=json.loads(json.dumps(c1["evidence"])))
        for k in binding._FROZEN_SNAPSHOT_FIELDS:
            c1_copy["evidence"].pop(k, None)
        c1_copy["evidence"].update({k: v for k, v in ctx["observed_full"].items() if k.startswith("db_")})
        with pytest.raises(ValueError, match="db_snapshot_mode"):
            binding.verify_dual_cold_start(c0, c1_copy)
        return

    mat_ev = json.loads(json.dumps(c0["raw_item"]))
    mat_inputs = json.loads(json.dumps(ctx["observed_frozen"]))
    gate_inputs = json.loads(json.dumps(ctx["observed_frozen"]))
    gate_payload = json.loads(ctx["gate_bytes"])
    gate_snap = gate_payload["metrics"]["db_snapshot"]
    exec_doc = json.loads(c0["execution_result_bytes"])

    def _sync_exec():
        exec_doc["metrics"]["analysis_items"] = [mat_ev]
        return json.dumps(exec_doc).encode()

    def _sync_all_snapshots(mutator):
        for target in (mat_ev, mat_inputs, gate_inputs, gate_snap):
            mutator(target)

    if case == "forged_sha256_hex":
        _sync_all_snapshots(lambda m: m.__setitem__("db_snapshot_sha256", "a" * 64))
    elif case == "forged_sha256_none":
        _sync_all_snapshots(lambda m: m.__setitem__("db_snapshot_sha256", None))
    elif case == "cross_mode_mat_full_gate_frozen":
        for target in (mat_ev, mat_inputs):
            for k in binding._FROZEN_SNAPSHOT_FIELDS:
                target.pop(k, None)
            target.update({k: v for k, v in ctx["observed_full"].items() if k.startswith("db_")})
    elif case == "cross_mode_mat_frozen_gate_full":
        full_snap = {k: v for k, v in ctx["observed_full"].items() if k.startswith("db_")}
        gate_payload["metrics"]["db_snapshot"] = dict(full_snap)
        for k in binding._FROZEN_SNAPSHOT_FIELDS:
            gate_inputs.pop(k, None)
        gate_inputs.update(full_snap)
    elif case == "tampered_summaries":
        def _tamper(m):
            m["db_table_summaries"]["equity_valuation_1d"]["row_count"] += 1
        _sync_all_snapshots(_tamper)
    elif case == "tampered_data_version":
        _sync_all_snapshots(lambda m: m.__setitem__("db_data_version", "profile:spoofed:2026:0000000000000000"))
    elif case == "tampered_covers_full_true":
        _sync_all_snapshots(lambda m: m["db_snapshot_attestation"].__setitem__("covers_full_file_bytes", True))
    elif case == "forged_effective_inputs":
        gate_payload["metrics"]["effective_inputs"] = {
            "run_id": "sf2-gate", "snapshot_sha256": "a" * 64,
            "period_pools_sha256": "b" * 64, "instruments_sha256": "c" * 64,
        }
    elif case == "mismatched_db_profile_hash":
        def _rehash_profile(m):
            m["db_profile_hash"] = "0" * 64
            m["db_snapshot_fingerprint_sha256"] = binding._frozen_snapshot_fingerprint(m)
        _sync_all_snapshots(_rehash_profile)

    binding_args = dict(
        materialization=dict(store=c0["store"], evidence=mat_ev, expected_grid=ctx["grid"]),
        mat_inputs=mat_inputs,
        gate_inputs=gate_inputs,
        resolved_pools=ctx["pools"],
        config_bytes=c0["config_bytes"],
        execution_result_bytes=_sync_exec(),
        step1_report_bytes=b'{"passed":true}',
        causal_report_bytes=json.dumps(gate_payload).encode(),
        gate_parameters=dict(
            seed=12, on_failure="reject", n_truncations=5, n_pit_samples=3,
            use_cache=False, analysis_mode="cross_sectional",
        ),
    )
    with pytest.raises(ValueError, match="Invalid acceptance evidence"):
        binding.build_acceptance_binding_record(**binding_args)


def test_frozen_summary_clean_and_after_delete_cache(tmp_path):
    """NERE-3520 R2 P1-1: clean table uses 0 SEQ_SCAN on first capture; deleted table uses 0 table SQL on repeat & invalidates on change."""
    from utils.market_db import init_market_db, load_market_db_profile_yaml

    if not hasattr(os, "pread") or not Path("/dev/fd").is_dir():
        pytest.skip("Physical snapshot support required")

    profile = load_market_db_profile_yaml(Path("config/markets/cn_equity/database.yaml"))
    db = tmp_path / "summary.duckdb"
    init_market_db(db, profile)

    class _SpyConn:
        def __init__(self, inner, *, forbid_seq_scan: bool = False, forbid_table_sql: bool = False):
            self._inner = inner
            self._forbid_seq_scan = forbid_seq_scan
            self._forbid_table_sql = forbid_table_sql
            self.table_queries: list[str] = []

        def execute(self, sql, *args):
            if '"daily"' in sql:
                self.table_queries.append(sql)
                if self._forbid_table_sql:
                    raise AssertionError(f"Unexpected repeated table scan SQL: {sql}")
                if self._forbid_seq_scan:
                    plan = self._inner.execute("EXPLAIN (ANALYZE, FORMAT JSON) " + sql).fetchone()[1]
                    assert '"operator_name": "SEQ_SCAN"' not in plan
            return self._inner.execute(sql, *args)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    # 1. Clean table (no committed deletes): 0 SEQ_SCAN even on first capture.
    with duckdb.connect(str(db), config={"threads": 1}) as conn:
        conn.execute(
            "CREATE TABLE daily AS SELECT DATE '2020-01-01' + (i % 3)::INT AS trade_date FROM range(300000) t(i)"
        )
        conn.execute("CHECKPOINT")
    with duckdb.connect(str(db), read_only=True, config={"threads": 1}) as conn:
        spy_clean = _SpyConn(conn, forbid_seq_scan=True)
        snap_clean = binding.database_snapshot(spy_clean, snapshot_mode=binding.SNAPSHOT_MODE_FROZEN_READONLY)
    assert len(spy_clean.table_queries) == 1
    assert snap_clean["db_table_summaries"]["daily"] == {
        "row_count": 300000, "date_column": "trade_date",
        "min_date": "2020-01-01", "max_date": "2020-01-03",
    }

    # 2. Committed DELETE + CHECKPOINT: 1st capture exact; 2nd capture (new read-only conn) does 0 table SQL;
    #    mutating returned summary dict does not poison the cache.
    with duckdb.connect(str(db), config={"threads": 1}) as conn:
        conn.execute("DELETE FROM daily WHERE trade_date = DATE '2020-01-01'")
        conn.execute("CHECKPOINT")
    with duckdb.connect(str(db), read_only=True, config={"threads": 1}) as conn:
        snap_del_1 = binding.database_snapshot(conn, snapshot_mode=binding.SNAPSHOT_MODE_FROZEN_READONLY)
    expected_del = {
        "row_count": 200000, "date_column": "trade_date",
        "min_date": "2020-01-02", "max_date": "2020-01-03",
    }
    assert snap_del_1["db_table_summaries"]["daily"] == expected_del
    snap_del_1["db_table_summaries"]["daily"]["row_count"] = -1  # verify deep-copy isolation

    with duckdb.connect(str(db), read_only=True, config={"threads": 1}) as conn:
        spy_repeat = _SpyConn(conn, forbid_table_sql=True)
        snap_del_2 = binding.database_snapshot(spy_repeat, snapshot_mode=binding.SNAPSHOT_MODE_FROZEN_READONLY)
    assert spy_repeat.table_queries == []
    assert snap_del_2["db_table_summaries"]["daily"] == expected_del

    # 3. Subsequent mutation + CHECKPOINT invalidates the cache and returns updated exact stats.
    with duckdb.connect(str(db), config={"threads": 1}) as conn:
        conn.execute("INSERT INTO daily VALUES (DATE '2020-01-04')")
        conn.execute("CHECKPOINT")
    with duckdb.connect(str(db), read_only=True, config={"threads": 1}) as conn:
        snap_after = binding.database_snapshot(conn, snapshot_mode=binding.SNAPSHOT_MODE_FROZEN_READONLY)
    assert snap_after["db_table_summaries"]["daily"] == {
        "row_count": 200001, "date_column": "trade_date",
        "min_date": "2020-01-02", "max_date": "2020-01-04",
    }
    assert snap_after["db_snapshot_fingerprint_sha256"] != snap_del_2["db_snapshot_fingerprint_sha256"]


@pytest.mark.parametrize("kind", ["memory", "writable_file", "none", "no_pread"])
def test_explicit_frozen_snapshot_requires_readonly_file(tmp_path, full_window_db, monkeypatch, kind):
    """NERE-3520 R2 P1-2: frozen_readonly_profile fails closed without a verifiable read-only file handle."""
    if kind == "none":
        assert binding.try_database_snapshot(None) is None
        with pytest.raises(ValueError, match="opened read-only database"):
            binding.try_database_snapshot(None, snapshot_mode=binding.SNAPSHOT_MODE_FROZEN_READONLY)
        return
    if kind == "no_pread":
        monkeypatch.delattr(os, "pread", raising=False)
        with duckdb.connect(str(full_window_db), read_only=True) as conn:
            assert binding.try_database_snapshot(conn) is None
            with pytest.raises(ValueError, match="descriptor unavailable"):
                binding.try_database_snapshot(conn, snapshot_mode=binding.SNAPSHOT_MODE_FROZEN_READONLY)
        return
    db = ":memory:" if kind == "memory" else str(tmp_path / "writable.duckdb")
    with duckdb.connect(db) as conn:
        assert binding.try_database_snapshot(conn) is None
        with pytest.raises(ValueError, match="opened read-only database"):
            binding.try_database_snapshot(
                conn, snapshot_mode=binding.SNAPSHOT_MODE_FROZEN_READONLY,
            )


def test_frozen_snapshot_requires_embedded_profile(tmp_path):
    """NERE-3520 R2 P1-3: frozen_readonly_profile rejects sidecar-only databases."""
    from utils.market_db import adopt_market_db_sidecar, load_market_db_profile_yaml

    if not hasattr(os, "pread") or not Path("/dev/fd").is_dir():
        pytest.skip("Physical snapshot support required")
    profile = load_market_db_profile_yaml(Path("config/markets/cn_equity/database.yaml"))
    db = tmp_path / "sidecar_only.duckdb"
    with duckdb.connect(str(db)) as conn:
        conn.execute("CREATE TABLE daily AS SELECT DATE '2020-01-01' AS trade_date")
    adopt_market_db_sidecar(db, profile)
    with duckdb.connect(str(db), read_only=True) as conn:
        assert binding.read_market_db_profile(conn)[1] == "sidecar"
        with pytest.raises(ValueError, match="market_db_profile"):
            binding.database_snapshot(conn, snapshot_mode=binding.SNAPSHOT_MODE_FROZEN_READONLY)


def test_acceptance_binding_rejects_non_default_window_in_6key_mode(tmp_path, native_inputs, monkeypatch, capsys):
    args = native_materialization(tmp_path, native_inputs, monkeypatch)
    raw_report = native_gate(tmp_path, native_inputs, capsys, "--causal-gate-window-years", "0.5")
    metrics = json.loads(raw_report)["metrics"]
    del metrics["gate_parameters"]["causal_gate_window_years"]
    assert metrics["causal_gate"]["gate_window_years"] == 0.5
    with pytest.raises(ValueError, match="gate parameters|causal_gate_window_years"):
        binding.build_acceptance_binding_record(**(args | {"causal_report_bytes": harness(metrics)}))


@pytest.mark.parametrize("change", [
    {"effective_gate_window_years": 2.0},
    {"effective_gate_start_date": "2026-02-31"},
    {"effective_gate_start_date": "2026-01-06"},
    {"effective_gate_end_date": "2025-12-31"},
    {"gate_window_expanded": True, "gate_window_expansion_reason": "unexpected"},
])
def test_full_binding_rejects_contradictory_effective_window(tmp_path, calendar, change):
    args = setup_binding(tmp_path, calendar)
    metrics = json.loads(args["causal_report_bytes"])["metrics"]
    key = "causal_gate_window_years"
    args["gate_parameters"][key] = metrics["gate_parameters"][key] = "full"
    report = metrics["causal_gate"]
    report.update(gate_window_years="full", effective_gate_window_years="full",
                  effective_gate_start_date=metrics["start_date"],
                  effective_gate_end_date=metrics["end_date"],
                  gate_window_expanded=False, gate_window_expansion_reason=None)
    metrics["causal_gates"] = [report]
    args["causal_report_bytes"] = harness(metrics)
    assert binding.build_acceptance_binding_record(**args)
    report.update(change)
    args["causal_report_bytes"] = harness(metrics)
    with pytest.raises(ValueError):
        binding.build_acceptance_binding_record(**args)


@pytest.fixture(scope="module")
def gate_calendar():
    # Deliberately missing exchange sessions, including a holiday inside the final target.
    days = pd.bdate_range("2020-01-01", "2025-12-31").difference(pd.to_datetime(["2025-10-01", "2024-05-01"]))
    return SessionCalendar.from_verified_sessions(days, days[0], days[-1], calendar_id="XSHG")


@pytest.mark.parametrize("effective", [2.0, 3.0, 5.0, "full"])
def test_bound_gate_window(tmp_path, calendar, gate_calendar, effective):
    args = setup_binding(tmp_path, calendar)
    metrics = json.loads(args["causal_report_bytes"])["metrics"]
    params = metrics["gate_parameters"]
    params["causal_gate_window_years"] = 2.0
    mat = args["materialization"]["evidence"]
    days = gate_calendar.sessions().strftime("%Y-%m-%d").tolist()
    metrics.update(start_date=days[0], end_date=days[-1], calendar_hash=gate_calendar.calendar_hash)
    mat.update({key: metrics[key] for key in ("start_date", "end_date", "calendar_hash")})
    report = metrics["causal_gate"]
    target = 0 if effective == "full" else len(days) - int(effective * 252)
    report.update(gate_calendar=dict(start=days[0], end=days[-1], sessions=days), gate_warmup_sessions=7,
                  effective_gate_start_date=days[max(0, target - 7)], effective_gate_end_date=days[-1],
                  effective_gate_window_years=effective, gate_window_expanded=effective != 2.0,
                  gate_window_expansion_reason=None if effective == 2.0 else "insufficient_gate_evidence")
    for kind, key in (("pit", "pit_sample_cutoffs"), ("truncation", "truncation_cutoffs")):
        for i, row in enumerate(report[f"effective_{kind}_comparisons"]):
            row["cutoff"] = report[key][i] = days[target + i]

    def check():
        return binding._check_gate_provenance(metrics, params, mat, args["mat_inputs"], args["gate_inputs"])

    assert check() == binding.SNAPSHOT_MODE_FULL
    for start, end in [("2010-01-01", "2011-12-31"), (days[-1], days[-1]),
                       (days[max(0, target - 7) + 1], days[-1]), (report["effective_gate_start_date"], days[-2])]:
        metrics["causal_gate"] = dict(report, effective_gate_start_date=start, effective_gate_end_date=end)
        with pytest.raises(ValueError, match="window"):
            check()
    metrics["causal_gate"] = report
    for kind, key in (("pit", "pit_sample_cutoffs"), ("truncation", "truncation_cutoffs")):
        row = report[f"effective_{kind}_comparisons"][0]
        for invalid in ("2025-10-01", "2026-01-01", days[target - 1] if target else "2019-12-31"):
            row["cutoff"] = report[key][0] = invalid
            with pytest.raises(ValueError, match="window"):
                check()
        row["cutoff"] = report[key][0] = days[target]
    if effective == 2.0:
        # Only three warmup sessions fit. They must not enlarge the 504-session target.
        mat["start_date"] = metrics["start_date"] = report["effective_gate_start_date"] = days[-507]
        assert check() == binding.SNAPSHOT_MODE_FULL
        report["effective_pit_comparisons"][0]["cutoff"] = report["pit_sample_cutoffs"][0] = days[-505]
        with pytest.raises(ValueError, match="window"):
            check()
        report["effective_pit_comparisons"][0]["cutoff"] = report["pit_sample_cutoffs"][0] = days[-504]
    report["gate_calendar"]["sessions"] = days[1:]
    with pytest.raises(ValueError, match="window"):
        check()


@pytest.mark.parametrize("strip", ["all", "partial", "schema_version", "gate_calendar", "gate_warmup_sessions"])
def test_reacceptance_requires_current_window(tmp_path, calendar, strip):
    from backtest_and_analysis.evaluation.causal_gate_cache import _WINDOW_FIELDS

    args = setup_binding(tmp_path, calendar)
    metrics = json.loads(args["causal_report_bytes"])["metrics"]
    report = metrics["causal_gate"]
    for key in _WINDOW_FIELDS if strip == "all" else ["effective_gate_start_date" if strip == "partial" else strip]:
        del report[key]
    metrics["causal_gates"] = [report]
    args["causal_report_bytes"] = harness(metrics)
    if strip == "all":
        raw = args["causal_report_bytes"]
        archived = binding.read_archived_causal_report(raw, trusted_sha256=hashlib.sha256(raw).hexdigest())
        assert archived["metrics"]["causal_gate"] == report
        with pytest.raises(ValueError, match="archive digest"):
            binding.read_archived_causal_report(raw, trusted_sha256="0" * 64)
    with pytest.raises(ValueError, match="window"):
        binding.build_acceptance_binding_record(**args)
