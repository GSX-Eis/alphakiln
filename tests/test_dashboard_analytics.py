"""Tests for read-only dashboard DuckDB adapter and statistical geometry kernel."""
from __future__ import annotations

import datetime as dt
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys

import duckdb
import numpy as np
import pandas as pd
import pytest

from dashboard_test_helpers import (
    create_bar_evaluation_tables,
    create_daily_legacy_results,
    create_factor_values,
    insert_cross_section_rows,
    insert_ic_rows,
    insert_quantile_rows,
    insert_run_row,
    insert_split_metrics,
    seed_v2_run,
)
from tools.dashboard import analytics as da, data_adapter as adapter
from backtest_and_analysis.bar_evaluation import schema as be_schema
from utils.contracts.bar_contracts import sha256_file
from utils.market_factor.identity import build_identity_record, compute_factor_identity_hash
from utils.market_factor.store import MarketFactorValueStore
from utils.session_calendar import SessionCalendar
from utils.time_axis import BarSchedule

_ANALYTICS_SEED_KWARGS = {
    "null_cs_at_4": True,
    "include_split_buckets": True,
    "sources": ("SYNTH",),
    "exclusion_count": 5,
    "ledger_extra": {
        "attempt_count": 1, "selection_complete": True, "split": "train",
        "pending_candidates": [], "missing_p_value_candidates": [],
    },
}


@pytest.fixture(scope="module")
def rich_v2_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("dash_v2")
    db = root / "rich.duckdb"
    with duckdb.connect(str(db)) as conn:
        create_bar_evaluation_tables(conn)
        seed_v2_run(conn, root, identity_hash="h_pass_" + "0" * 57, factor_id="alpha_pass", slot_id="slot_a", cal_status="calibrated_pass", sig_usable=True, significant=True, purged=4, train_ic=0.12, oos_ic=0.09, n_cs=30, **_ANALYTICS_SEED_KWARGS)
        seed_v2_run(conn, root, identity_hash="h_uncal_" + "1" * 56, factor_id="alpha_uncal", slot_id="slot_a", cal_status="uncalibrated", sig_usable=False, significant=True, purged=2, train_ic=0.08, oos_ic=0.04, n_cs=30, **_ANALYTICS_SEED_KWARGS)
        seed_v2_run(conn, root, identity_hash="h_fail_" + "2" * 57, factor_id="alpha_fail", slot_id="slot_b", cal_status="calibrated_fail", sig_usable=False, significant=False, purged=1, train_ic=0.03, oos_ic=-0.01, n_cs=30, **_ANALYTICS_SEED_KWARGS)
        create_daily_legacy_results(conn, [("alpha_pass", dt.date(2026, 12, 1), "A0", 1, 1, 0.1, 1.0, 0.2)])
        rng = np.random.default_rng(7)
        create_factor_values(conn, [(dt.date(2026, 12, d + 1), f"S{s}", fn, float(rng.normal())) for d in range(10) for s in range(3) for fn in ("alpha_pass", "alpha_uncal", "alpha_fail")])
    return db


@pytest.fixture(scope="module")
def degraded_dbs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    root = tmp_path_factory.mktemp("dash_deg")
    empty_db, legacy_db, single_db = root / "empty.duckdb", root / "legacy.duckdb", root / "single.duckdb"
    duckdb.connect(str(empty_db)).close()
    with duckdb.connect(str(legacy_db)) as conn:
        create_daily_legacy_results(conn, [(fn, dt.date(2026, 12, d), "A0", 1, (d % 3) + 1, 0.05 * (i + 1) + 0.01 * d, 1.2, 0.1 * ((d % 3) + 1)) for d in range(1, 7) for i, fn in enumerate(("f_a", "f_b"))])
    with duckdb.connect(str(single_db)) as conn:
        create_bar_evaluation_tables(conn)
        seed_v2_run(conn, root, identity_hash="h_single_" + "9" * 55, factor_id="solo", slot_id="slot_s", cal_status="calibrated_pass", sig_usable=True, significant=True, purged=0, train_ic=0.10, oos_ic=0.07, n_cs=5, **_ANALYTICS_SEED_KWARGS)
    return empty_db, legacy_db, single_db


def test_zero_side_effect_import(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(duckdb, "connect", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("DB touched on import")))
    import tools.dashboard as pkg
    for mod in (pkg, da, adapter):
        importlib.reload(mod)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, duckdb; "
            "duckdb.connect = lambda *a, **kw: (_ for _ in ()).throw(AssertionError('DB touched')); "
            "import tools.dashboard, tools.dashboard.analytics, tools.dashboard.data_adapter; "
            "assert 'fastapi' not in sys.modules and 'uvicorn' not in sys.modules",
        ],
        check=True,
        timeout=20,
    )


def test_c1_readonly_byte_invariance_and_preconditions(rich_v2_db: Path, tmp_path: Path) -> None:
    before = hashlib.sha256(rich_v2_db.read_bytes()).hexdigest()
    pass_id, uncal_id = "h_pass_" + "0" * 57, "h_uncal_" + "1" * 56
    assert adapter.inspect_database_capabilities(rich_v2_db)["run_count"] == 3
    for payload in (adapter.build_factor_space_payload(rich_v2_db), adapter.build_correlation_payload(rich_v2_db),
                    adapter.build_compare_payload(rich_v2_db, [pass_id, uncal_id]), adapter.build_tearsheet_payload(rich_v2_db, pass_id),
                    adapter.build_provenance_payload(rich_v2_db, pass_id)):
        json.dumps(payload, allow_nan=False)
    assert hashlib.sha256(rich_v2_db.read_bytes()).hexdigest() == before
    duckdb.connect(str(rich_v2_db), read_only=False).close()

    sqlite_file, text_file = tmp_path / "bad.sqlite", tmp_path / "bad.txt"
    sqlite_file.write_bytes(b"SQLite format 3\x00" + b"\x00" * 32)
    text_file.write_text("not a duckdb", encoding="utf-8")
    for bad in (sqlite_file, text_file):
        with pytest.raises(be_schema.BarEvaluationPreconditionError):
            adapter.inspect_database_capabilities(bad)
        with pytest.raises(be_schema.BarEvaluationPreconditionError):
            adapter.build_factor_space_payload(bad)


def test_c2_i1_causal_prefix_and_brush_invariance() -> None:
    base = dt.datetime(2026, 12, 1, 14, 30, tzinfo=dt.timezone.utc)
    ts = [(base + dt.timedelta(minutes=5 * i)).isoformat().replace("+00:00", "Z") for i in range(30)]
    raw = [None if i == 4 else float(0.05 + 0.02 * np.sin(i)) for i in range(30)]
    perturbed = raw[:15] + [0.99 if i % 2 == 0 else None for i in range(15, 30)]
    trunc, full_p = da.compute_ic_series_metrics(ts[:15], raw[:15], rolling_window=5), da.compute_ic_series_metrics(ts, perturbed, rolling_window=5)
    for k in ("rolling_ic", "cumulative_ic"):
        assert [v is None for v in trunc[k]] == [v is None for v in full_p[k][:15]]
        np.testing.assert_allclose([v for v in trunc[k] if v is not None], [v for v in full_p[k][:15] if v is not None], atol=1e-12, rtol=0.0)
    b1 = da.compute_ic_series_metrics(ts, raw, rolling_window=5, brush_start=ts[3], brush_end=ts[10])["brush_summary"]
    b2 = da.compute_ic_series_metrics(ts, perturbed, rolling_window=5, brush_start=ts[3], brush_end=ts[10])["brush_summary"]
    assert b1 == pytest.approx(b2, abs=1e-12)


@pytest.mark.parametrize("scale", [0.01, 3.7, 100.0])
def test_c3_i7_adjustment_scale_invariance(scale: float) -> None:
    panel = np.random.default_rng(42).normal(size=(25, 4))
    panel[3, 1] = np.nan
    scaled = panel.copy()
    scaled[:, 1] *= scale
    c0, _ = da.compute_spearman_matrix(panel)
    c1, _ = da.compute_spearman_matrix(scaled)
    np.testing.assert_allclose(c0, c1, atol=1e-12, rtol=0.0)
    assert da.compute_hierarchical_clustering(c0, ["A", "B", "C", "D"])["leaves"] == da.compute_hierarchical_clustering(c1, ["A", "B", "C", "D"])["leaves"]
    p0, _ = da.compute_pca_2d(c0, ["A", "B", "C", "D"], basis_mode="factor_values_spearman")
    p1, _ = da.compute_pca_2d(c1, ["A", "B", "C", "D"], basis_mode="factor_values_spearman")
    for a, b in zip(p0, p1):
        assert a["x"] == pytest.approx(b["x"], abs=1e-12) and a["y"] == pytest.approx(b["y"], abs=1e-12)


def test_c4_graceful_degradation_across_sources(degraded_dbs: tuple[Path, Path, Path]) -> None:
    empty_db, legacy_db, single_db = degraded_dbs
    assert adapter.build_factor_space_payload(empty_db)["context_options"]["data_source_mode"] == "empty"
    assert adapter.build_correlation_payload(empty_db)["mode"] == "single_factor_degraded"
    solo_fs, solo_corr = adapter.build_factor_space_payload(single_db), adapter.build_correlation_payload(single_db)
    assert solo_fs["pca_meta"]["basis_mode"] == "deferred" and solo_corr["mode"] == "single_factor_degraded" and solo_corr["degraded_reason"]
    leg_fs, leg_corr = adapter.build_factor_space_payload(legacy_db), adapter.build_correlation_payload(legacy_db)
    leg_cmp = adapter.build_compare_payload(legacy_db, ["f_a", "f_b"])
    assert leg_fs["context_options"]["data_source_mode"] == "daily_legacy" and len(leg_fs["factors"]) == 2
    assert leg_corr["mode"] == "cross_section_ic_spearman" and leg_cmp["equal_weight_summary"] is not None
    for payload in (solo_fs, solo_corr, leg_fs, leg_corr, leg_cmp):
        json.dumps(payload, allow_nan=False)


def test_c5_gate_fidelity_tearsheet_and_provenance(rich_v2_db: Path) -> None:
    fs = adapter.build_factor_space_payload(rich_v2_db)
    assert fs["funnel"] == {"total": 3, "calibrated_pass": 1, "calibrated_significant": 1, "holm_significant": 1, "descriptive_only": 1, "calibrated_fail": 1}
    by_fid = {f["factor_id"]: f for f in fs["factors"]}
    assert (by_fid["alpha_pass"]["split_purged_count"], by_fid["alpha_uncal"]["split_purged_count"], by_fid["alpha_fail"]["split_purged_count"]) == (4, 2, 1)
    pass_id = by_fid["alpha_pass"]["id"]
    ts = adapter.build_tearsheet_payload(rich_v2_db, pass_id, rolling_window=5)
    assert ts["quantiles"]["quantile_scope"] == "split:train" and adapter.build_correlation_payload(rich_v2_db)["mode"] == "cross_section_ic_spearman"
    assert ts["quantiles"]["monotonicity_spearman"] == pytest.approx(1.0, abs=1e-12) and ts["quantiles"]["spread_top_minus_bottom"] == pytest.approx(0.4, abs=1e-12)
    assert ts["ic_series"]["split_purged_count"] == 4 and ts["exclusions"]["breakdown"][0]["reason"] == "nan_factor"
    assert {k: v["status"] for k, v in adapter.build_provenance_payload(rich_v2_db, pass_id)["artifacts"].items()} == {"summary": "verified", "per_bar_labels": "mismatch", "ic_by_horizon": "missing", "quantile_stats": "verified"}
    with pytest.raises(ValueError):
        adapter.build_compare_payload(rich_v2_db, [pass_id] * 6)
    with pytest.raises(ValueError):
        adapter.build_tearsheet_payload(rich_v2_db, pass_id, rolling_window=1)
    with pytest.raises(LookupError):
        adapter.build_provenance_payload(rich_v2_db, "missing_hash")


@pytest.fixture(scope="module")
def alignment_v2_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db = tmp_path_factory.mktemp("dash_align") / "align.duckdb"
    h_cs, h_ts = "h_cs_" + "3" * 59, "h_ts_" + "4" * 59
    with duckdb.connect(str(db)) as conn:
        create_bar_evaluation_tables(conn)
        insert_run_row(conn, identity_hash=h_cs, factor_id="cs_multi", slot_id="slot_cs", frequency='["5min","15min"]', data_identity={"return_unit": "decimal"}, trial_ledger={"best": ["cs_multi", 1]})
        m_h5 = {"ic": {"icir": 1.8}, "hac": {"grid_size": 100}, "buckets": {"1": {"mean": -0.01, "n_times": 40}, "2": {"mean": 0.03, "n_times": 40}}, "direction_by_bucket": {"1": {"up_count": 12, "denominator": 40}, "2": {"up_count": 30, "denominator": 40}}}
        insert_split_metrics(conn, [
            {"identity_hash": h_cs, "row_index": 0, "split": "train", "frequency": "5min", "horizon_bars": 1, "split_purged_count": 3, "ic": 0.12, "n_observations": 80},
            {"identity_hash": h_cs, "row_index": 1, "split": "oos", "frequency": "5min", "horizon_bars": 1, "split_purged_count": 0, "ic": 0.06, "n_observations": 40},
            {"identity_hash": h_cs, "row_index": 2, "split": "train", "frequency": "5min", "horizon_bars": 5, "split_purged_count": 9, "ic": 0.08, "n_observations": 50, "metrics_json": m_h5},
            {"identity_hash": h_cs, "row_index": 3, "split": "oos", "frequency": "5min", "horizon_bars": 5, "split_purged_count": 0, "ic": None, "n_observations": 20},
            {"identity_hash": h_cs, "row_index": 4, "split": "train", "frequency": "15min", "horizon_bars": 1, "split_purged_count": 2, "ic": 0.25, "n_observations": 60},
        ])
        insert_ic_rows(conn, [
            {"identity_hash": h_cs, "row_index": 0, "frequency": "5min", "horizon_bars": 1, "valid_count": 80, "excluded_count": 20, "exclusion_counts": {"missing_bar": 15, "factor_missing": 5}, "mean_ic": 0.99, "std_ic": 0.05, "icir": 9.5, "positive_ic_ratio": 0.6},
            {"identity_hash": h_cs, "row_index": 1, "frequency": "5min", "horizon_bars": 5, "valid_count": 80, "excluded_count": 20, "exclusion_counts": {"missing_bar": 12, "factor_missing": 8}, "mean_ic": 0.77, "std_ic": 0.05, "icir": 9.5, "positive_ic_ratio": 0.6},
            {"identity_hash": h_cs, "row_index": 2, "frequency": "15min", "horizon_bars": 1, "valid_count": 80, "excluded_count": 20, "exclusion_counts": {"missing_bar": 20}, "mean_ic": 0.66, "std_ic": 0.05, "icir": 9.5, "positive_ic_ratio": 0.6},
        ])
        ts_cfg: dict = {}
        for sp, freq, mean_ic in (("train", "5min", 0.15), ("oos", "5min", 0.075), ("train", "15min", 0.30)):
            ts_cfg.setdefault(sp, {"instrument_ic_summaries": []})["instrument_ic_summaries"].append(
                {"frequency": freq, "horizon_bars": 1, "ic_summary": {"mean": mean_ic, "icir": 0.9, "n_valid": 40}, "p_value": None, "p_value_reason": "multi_asset_pvalue_undefined"}
            )
        insert_run_row(conn, identity_hash=h_ts, analysis_mode="time_series", frequency='["5min","15min"]', data_identity={"return_unit": "percent"}, split_config=ts_cfg, trial_ledger={"best": ["ts_multi", 1]}, factor_id="ts_multi", slot_id="slot_ts")
        insert_split_metrics(conn, [
            {"identity_hash": h_ts, "row_index": idx, "split": sp, "frequency": freq, "instrument_id": inst, "split_purged_count": pc, "ic": icv, "n_observations": 20, "interval_method": "bootstrap", "calibration_status": "calibrated_pass", "significance_interpretation_usable": True, "significant": True}
            for idx, (sp, freq, inst, pc, icv) in enumerate([("train", "5min", "AAPL", 2, 0.25), ("train", "5min", "MSFT", 3, 0.05), ("oos", "5min", "AAPL", 0, 0.15), ("oos", "5min", "MSFT", 0, 0.00), ("train", "15min", "AAPL", 1, 0.40), ("train", "15min", "MSFT", 1, 0.20)])
        ])
        insert_ic_rows(conn, [
            {"identity_hash": h_ts, "row_index": idx, "analysis_mode": "time_series", "scope": sc, "instrument_id": inst, "frequency": freq, "total_count": tot, "valid_count": val, "excluded_count": exc, "exclusion_counts": ex_c, "mean_spearman_ic": msp, "spearman_ic": sp_ic}
            for idx, (sc, inst, freq, tot, val, exc, ex_c, msp, sp_ic) in enumerate([
                ("per_instrument", "AAPL", "5min", 50, 40, 10, {"missing_bar": 6, "factor_missing": 4}, None, 0.25),
                ("per_instrument", "MSFT", "5min", 50, 40, 10, {"missing_bar": 7, "factor_missing": 3}, None, 0.05),
                ("multi_instrument_summary", "__ALL__", "5min", 100, 80, 20, {"missing_bar": 13, "factor_missing": 7}, 0.15, None),
                ("multi_instrument_summary", "__ALL__", "15min", 60, 50, 10, {"missing_bar": 10}, 0.30, None),
            ])
        ])
    return db


@pytest.mark.parametrize(("split", "h", "freq", "exp_ic", "exp_purged", "exp_cov", "exp_ret"), [
    ("train", 5, "5min", 0.08, 9, 50.0, None),
    ("oos", 5, "5min", None, 9, None, None),
    ("train", 1, "15min", 0.25, 2, None, None),
])
def test_selected_horizon_kpis(alignment_v2_db: Path, split: str, h: int, freq: str, exp_ic: float | None, exp_purged: int, exp_cov: float | None, exp_ret: float | None) -> None:
    ts = adapter.build_tearsheet_payload(alignment_v2_db, "cs_multi", split=split, horizon_bars=h, frequency=freq)
    kpis = ts["header"]["kpis"]
    assert ts["header"]["horizon_bars"] == h and ts["header"]["frequency"] == freq and ts["header"]["return_unit"] == "decimal"
    assert kpis["rank_ic"] == exp_ic and kpis["split_purged_count"] == exp_purged and kpis["coverage_pct"] == exp_cov and kpis["oos_retention"] == exp_ret
    assert all(pt["horizon_bars"] == h or pt["rank_ic"] is None or pt["rank_ic"] == pytest.approx(0.12 if split == "train" else 0.06) for pt in ts["ic_horizon_decay"])
    if split == "train" and h == 5:
        assert kpis["icir"] == pytest.approx(1.8) and ts["quantiles"]["quantile_scope"] == "split:train" and ts["quantiles"]["spread_top_minus_bottom"] == pytest.approx(0.04)
    with pytest.raises(LookupError):
        adapter.build_tearsheet_payload(alignment_v2_db, "cs_multi", split="train", horizon_bars=99, frequency="5min")


def test_b2_multi_instrument_multi_frequency_and_exclusions(alignment_v2_db: Path) -> None:
    fs_5 = adapter.build_factor_space_payload(alignment_v2_db, {"frequency": "5min", "split": "train"})
    ts_item = {f["factor_id"]: f for f in fs_5["factors"]}["ts_multi"]
    assert ts_item["rank_ic"] == pytest.approx(0.15) and ts_item["oos_retention"] == pytest.approx(0.5)
    assert ts_item["significant"] is None and ts_item["significance_interpretation_usable"] is False
    tearsheet_all = adapter.build_tearsheet_payload(alignment_v2_db, "ts_multi", split="train", frequency="5min")
    assert tearsheet_all["exclusions"]["total_count"] == 100 and tearsheet_all["exclusions"]["valid_count"] == 80 and tearsheet_all["exclusions"]["excluded_count"] == 20
    assert tearsheet_all["exclusions"]["exclusion_scope"] == "5min / H=1 / all_instruments"
    assert [b["reason"] for b in tearsheet_all["exclusions"]["breakdown"]] == ["factor_missing", "missing_bar"]
    tearsheet_msft = adapter.build_tearsheet_payload(alignment_v2_db, "ts_multi", split="train", frequency="5min", instrument_id="MSFT")
    assert tearsheet_msft["header"]["kpis"]["rank_ic"] == pytest.approx(0.05) and tearsheet_msft["exclusions"]["total_count"] == 50
    assert tearsheet_msft["exclusions"]["exclusion_scope"] == "5min / H=1 / MSFT"
    tearsheet_15 = adapter.build_tearsheet_payload(alignment_v2_db, "ts_multi", split="train", frequency="15min")
    assert tearsheet_15["header"]["kpis"]["rank_ic"] == pytest.approx(0.30) and tearsheet_15["exclusions"]["total_count"] == 60
    assert tearsheet_15["exclusions"]["exclusion_scope"] == "15min / H=1 / all_instruments"
    assert da.compute_exclusion_breakdown({"factor_missing": 4, "total_excluded": 4})["excluded_count"] == 4


def test_b3_scheme_b_identity_binding_and_genuine_degradation(tmp_path: Path) -> None:
    db = tmp_path / "scheme_b.duckdb"
    cal = SessionCalendar("XNYS", "2026-12-01", "2026-12-03", rth_reference_calendar="XNYS")
    slots = BarSchedule(cal, "5min", view="ETH", bucket_strategy="segment_anchored").for_session("2026-12-01").iloc[:20]
    store = MarketFactorValueStore.beside_results_database(db)
    instruments = [f"INST_{i:02d}" for i in range(10)]
    rng = np.random.default_rng(19)
    base_panel = rng.normal(size=(len(slots), len(instruments)))
    ts_arr = pd.to_datetime(slots["start_utc"], utc=True).to_numpy()
    hashes: dict[str, str] = {}
    for idx, (key, fid, sign, slot_id, ver) in enumerate((("v1", "dup_alpha", 1.0, "slot_v1", "c1"), ("v2", "dup_alpha", -1.0, "slot_v2", "c2"), ("ctrl", "ctrl_alpha", 1.0, "slot_ctrl", "c3"))):
        sch = str(idx + 1) * 64
        fhash, payload = compute_factor_identity_hash(factor_id=fid, factor_class="tests.Synth", source_sha256="a" * 64, params={"ver": ver}, frequency="5min", session_view="ETH", analysis_mode="time_series", bucket_strategy="segment_anchored", calendar_hash=cal.calendar_hash, source_build_id="b1", slot_id=slot_id, slot_config_hash=sch, adjustment_policy="none", slot_data_fingerprint="f" * 64, code_version=ver)
        hashes[key] = fhash
        id_rec = build_identity_record(factor_identity_hash=fhash, payload=payload, code_version_source="explicit", created_at="2026-12-01T14:30:00Z")
        df = pd.DataFrame({
            "factor_id": fid, "factor_identity_hash": fhash, "frequency": "5min", "session_view": "ETH",
            "instrument_id": np.tile(instruments, len(slots)),
            "timestamp_utc": np.repeat(ts_arr, len(instruments)),
            "session_id": "2026-12-01",
            "factor_value": (base_panel * sign).reshape(-1),
            "source_build_id": "b1", "calendar_hash": cal.calendar_hash, "code_version": ver,
            "created_at": pd.Timestamp("2026-12-01T14:30:00Z"), "batch_id": key,
        })
        store.append_factor_values(df, identity_record=id_rec, calendar=cal)
    with duckdb.connect(str(db)) as conn:
        create_bar_evaluation_tables(conn)
        for idx, (key, fid, slot_id) in enumerate((("v1", "dup_alpha", "slot_v1"), ("v2", "dup_alpha", "slot_v2"), ("ctrl", "ctrl_alpha", "slot_ctrl"))):
            hid = f"run_{key}_" + str(idx) * 56
            insert_run_row(conn, identity_hash=hid, analysis_mode="time_series", config_hash=f"cfg_{key}", data_identity={"factor_identity_hash": hashes[key]}, has_split=False, factor_id=fid, slot_id=slot_id)
            insert_ic_rows(conn, [{"identity_hash": hid, "row_index": 0, "analysis_mode": "time_series", "scope": "per_instrument", "instrument_id": "INST_00", "total_count": 20, "valid_count": 20, "spearman_ic": 0.1}])
    corr_pay = adapter.build_correlation_payload(db)
    assert corr_pay["mode"] == "daily_cross_sectional_spearman" and corr_pay["degraded_reason"] is None
    r1, r2, rc = "run_v1_" + "0" * 56, "run_v2_" + "1" * 56, "run_ctrl_" + "2" * 56
    # Correlation API deduplicates same (factor_id, pool) to a single latest raw run.
    assert set(corr_pay["factor_ids"]) == {r2, rc}
    pos = {fid: i for i, fid in enumerate(corr_pay["factor_ids"])}
    assert corr_pay["matrix"][pos[r2]][pos[rc]] == pytest.approx(-1.0)
    # Verify Scheme B identity binding across all three hashes (including v1 vs v2 vs ctrl).
    snap = adapter._load_snapshot(db)
    raw_factors = [{"id": r["identity_hash"], "factor_id": r["factor_id"], "display_name": r["factor_id"], "frequency": r["frequency"]} for r in snap["runs"]]
    core, reason = adapter._compute_daily_factor_values_correlation(snap, raw_factors)
    assert core is not None and reason == ""
    cpos = {fid: i for i, fid in enumerate(core["factor_ids"])}
    cm = core["corr_matrix"]
    assert cm[cpos[r1]][cpos[rc]] == pytest.approx(1.0) and cm[cpos[r2]][cpos[rc]] == pytest.approx(-1.0) and cm[cpos[r1]][cpos[r2]] == pytest.approx(-1.0)

    deg_db = tmp_path / "insufficient.duckdb"
    with duckdb.connect(str(deg_db)) as conn:
        create_bar_evaluation_tables(conn)
        for hid in ("h_ins_0_" + "5" * 56, "h_ins_1_" + "5" * 56):
            insert_run_row(conn, identity_hash=hid, config_hash=f"c_{hid[:7]}", has_split=False, factor_id=f"f_{hid[:7]}", slot_id="s1")
            insert_ic_rows(conn, [{"identity_hash": hid, "row_index": 0, "total_count": 10, "valid_count": 10, "mean_ic": 0.06, "std_ic": 0.05, "icir": 1.5, "positive_ic_ratio": 0.7}])
    ins_fs, ins_corr = adapter.build_factor_space_payload(deg_db), adapter.build_correlation_payload(deg_db)
    assert ins_corr["mode"] == "insufficient" and ins_corr["matrix"][0][1] is None and ins_corr["dendrogram"]["icoord"] == [] and ins_fs["pca_meta"]["basis_mode"] == "deferred"


def test_daily_coverage_writer_layout_and_return_unit(tmp_path: Path) -> None:
    db = tmp_path / "daily_writer.duckdb"
    with duckdb.connect(str(db)) as conn:
        rows = [("f_writer", dt.date(2026, 12, d + 1), None, 1, None, None if d == 3 else 0.1 * (d + 1), 1.5, 0.02) for d in range(4)]
        rows += [("f_writer", dt.date(2026, 12, d + 1), "A0", 1, q, None, None, 0.01 if q == 1 else 0.03) for d in range(4) for q in (1, 2)]
        create_daily_legacy_results(conn, rows)
    fs = adapter.build_factor_space_payload(db)
    item = fs["factors"][0]
    assert item["coverage_pct"] == pytest.approx(75.0) and item["rank_ic"] == pytest.approx(0.2) and item["return_unit"] == "decimal"
    ts = adapter.build_tearsheet_payload(db, "daily:f_writer")
    assert ts["header"]["return_unit"] == "decimal" and ts["quantiles"]["return_unit"] == "decimal" and ts["quantiles"]["spread_top_minus_bottom"] == pytest.approx(0.02)


def test_b5_v1_legacy_monthly_and_empty_tables(tmp_path: Path) -> None:
    v1_db, monthly_db, empty_tbl_db = tmp_path / "v1.duckdb", tmp_path / "monthly.duckdb", tmp_path / "empty_tbl.duckdb"
    sum_ok = tmp_path / "ok_summary.json"
    sum_ok.write_text(json.dumps({"config": {"factor_id": "v1_from_summary"}}), encoding="utf-8")
    with duckdb.connect(str(v1_db)) as conn:
        create_bar_evaluation_tables(conn)
        conn.execute("DROP TABLE bar_evaluation_split_metrics")
        for col in ("has_split", "split_config_json", "trial_ledger_json", "calibration_summary_json", "factor_id", "slot_id", "slot_config_hash"):
            conn.execute(f"ALTER TABLE bar_evaluation_runs DROP COLUMN {col}")
        for idx, (hid, sp, sh) in enumerate((("v1_ok_" + "6" * 58, str(sum_ok), sha256_file(sum_ok)), ("v1_unk_" + "7" * 57, str(tmp_path / "missing.json"), "0" * 64))):
            conn.execute("INSERT INTO bar_evaluation_runs (identity_hash, analysis_mode, frequency, calendar_id, calendar_hash, config_hash, input_file_hashes, data_identity, exclusion_summary, code_version, result_schema_version, summary_path, summary_sha256, per_bar_labels_path, per_bar_labels_sha256, ic_by_horizon_path, ic_by_horizon_sha256, quantile_stats_path, quantile_stats_sha256, ingested_at_utc, run_id) VALUES (?, 'cross_sectional', '5min', 'XNYS', 'ch', ?, '{}', '{}', '{}', 'v1', 'bar_evaluation.v1', ?, ?, 'b', '0', 'c', '0', 'd', '0', now(), ?)", [hid, f"cfg_{idx}", sp, sh, f"run_alias_{idx}"])
            insert_ic_rows(conn, [{"identity_hash": hid, "row_index": 0, "total_count": 10, "valid_count": 10, "mean_ic": 0.09, "std_ic": 0.03, "icir": 3.0, "positive_ic_ratio": 0.8}])
    v1_fs = adapter.build_factor_space_payload(v1_db)
    by_id = {f["id"]: f for f in v1_fs["factors"]}
    assert v1_fs["context_options"]["data_source_mode"] == "bar_evaluation_v1"
    assert by_id["v1_ok_" + "6" * 58]["factor_id"] == "v1_from_summary" and by_id["v1_unk_" + "7" * 57]["factor_id"] is None

    with duckdb.connect(str(monthly_db)) as conn:
        conn.execute("CREATE TABLE factor_monthly_results (factor_name VARCHAR, year_month VARCHAR, period_days INTEGER, monthly_ic DOUBLE, monthly_ir DOUBLE)")
        conn.execute("INSERT INTO factor_monthly_results VALUES ('m_fac', '2026-11', 5, 0.08, 1.2), ('m_fac', '2026-12', 5, 0.12, 1.6)")
    m_fs = adapter.build_factor_space_payload(monthly_db)
    assert m_fs["context_options"]["data_source_mode"] == "daily_legacy" and m_fs["factors"][0]["return_unit"] == "decimal" and m_fs["factors"][0]["rank_ic"] == pytest.approx(0.10)

    with duckdb.connect(str(empty_tbl_db)) as conn:
        create_bar_evaluation_tables(conn)
    assert adapter.inspect_database_capabilities(empty_tbl_db) == {"db_exists": True, "run_count": 0, "tables": {"bar_evaluation": True, "daily_legacy": False, "factor_values": False}}
    assert adapter.build_factor_space_payload(empty_tbl_db)["context_options"]["data_source_mode"] == "empty"


def test_b1_quick_quantiles_match_selected_split() -> None:
    run = dict(identity_hash="r", factor_id="f", frequency="5min", frequencies=["5min"], analysis_mode="cross_sectional")
    ik = dict(horizon_bars=1, frequency="5min")
    snap = dict(
        mode="bar_evaluation_v2", cross_sections={},
        ic={"r": [dict(ik, mean_ic=.9, total_count=10, valid_count=10)]},
        splits={"r": [dict(ik, split="train", ic=.1, metrics_json={"buckets": {"1": {"mean": -.01}, "2": {"mean": .03}}})]},
        quantiles={"r": [dict(ik, quantile=1, mean_return_pct=.5), dict(ik, quantile=2, mean_return_pct=.8)]},
    )
    item = adapter._summarize_run(run, snap, requested_split="train")
    assert [q["mean_return_pct"] for q in item["quick_quantiles"]] == [-.01, .03] and item["quick_quantile_scope"] == "split:train"
    assert item["oos_retention"] is None
    missing = adapter._split_slice_stats(run, snap["splits"]["r"], "oos", 1, snap["ic"]["r"])
    assert missing["rank_ic"] is None and missing["descriptive_stats_usable"] is False
    snap["splits"]["r"][0]["metrics_json"] = {}
    unavail = adapter._summarize_run(run, snap, requested_split="train")
    assert unavail["quick_quantiles"] == [] and unavail["quick_quantile_scope"] == "split:train:unavailable"


def test_b3_daily_panel_does_not_bind_bar_runs(tmp_path: Path) -> None:
    db = tmp_path / "values.duckdb"
    with duckdb.connect(str(db)) as c:
        create_factor_values(c, [(dt.date(2026, 1, 1), s, f, float(i)) for f in ("dup", "ctrl") for i, s in enumerate(("A", "B", "C"), 1)])
    fs = [dict(id=str(i), factor_id=f, frequency="5min", display_name=f, slot_id=slot) for i, f, slot in [(1, "dup", "s1"), (2, "dup", "s2"), (3, "ctrl", "s3")]]
    snap = dict(db_path=db, tables={"factor_values"}, ic={}, cross_sections={}, runs=[dict(identity_hash=x["id"], slot_id=x["slot_id"]) for x in fs])
    core = adapter._compute_correlation_core(snap, fs)
    assert core["mode"] == "insufficient" and np.isnan(core["corr_matrix"][0, 1])

    # Daily duplicate runs reject name-level binding; legal unique-name partial overlap computes only true pairs without fabricating NaN->0.
    dup_daily = [dict(id=str(i), factor_id=f, frequency="1d", data_source="daily_legacy", display_name=f, slot_id=None) for i, f in ((1, "dup"), (2, "dup"), (3, "ctrl"))]
    dup_snap = dict(db_path=db, tables={"factor_values"}, ic={}, cross_sections={}, runs=[dict(identity_hash=x["id"], data_source="daily_legacy") for x in dup_daily])
    assert adapter._compute_correlation_core(dup_snap, dup_daily)["mode"] == "insufficient"

    partial_db = tmp_path / "daily_partial.duckdb"
    with duckdb.connect(str(partial_db)) as c:
        fv_rows = (
            [(dt.date(2026, 1, d), f"S{i:02d}", "f_a", float(i)) for d in range(1, 21) for i in range(1, 11)]
            + [(dt.date(2026, 1, d), f"S{i:02d}", "f_b", float(i * 2)) for d in range(1, 21) for i in range(1, 11)]
            + [(dt.date(2026, 1, d), f"S{i:02d}", "f_c", float(10 - i)) for d in range(1, 21) for i in range(1, 6)]
        )
        c.register("_fv_p", pd.DataFrame(fv_rows, columns=["date", "stock_code", "factor_name", "factor_value"]))
        c.execute("CREATE TABLE factor_values AS SELECT CAST(date AS DATE) AS date, stock_code, factor_name, factor_value FROM _fv_p")
        create_daily_legacy_results(c, [(fn, dt.date(2026, 1, 1), "S01", 1, None, 0.1, 1.0, 0.01) for fn in ("f_a", "f_b", "f_c")])
    p_fs, p_corr = adapter.build_factor_space_payload(partial_db), adapter.build_correlation_payload(partial_db)
    assert p_corr["mode"] == "daily_cross_sectional_spearman" and p_fs["pca_meta"]["basis_mode"] == "deferred"
    assert sorted(p_corr["factor_ids"]) == ["daily:f_a", "daily:f_b"]
    assert p_corr["matrix"][0][1] == pytest.approx(1.0)
    assert [e["id"] for e in p_corr["excluded_factors"]] == ["daily:f_c"]
    assert p_corr["excluded_factors"][0]["reason"] == "insufficient_pairwise_overlap"


def test_cb2_bh_vs_holm_funnel_and_decay_inference_p(tmp_path: Path) -> None:
    db = tmp_path / "cb2.duckdb"
    with duckdb.connect(str(db)) as conn:
        create_bar_evaluation_tables(conn)
        for idx, (hid, fid, method, cal, usable, sig, inf_p) in enumerate((
            ("h_bh_pass_" + "0" * 54, "f_bh", "bh", "calibrated_pass", True, True, 0.03),
            ("h_holm_ps_" + "1" * 54, "f_holm", "holm", "calibrated_pass", True, True, 0.02),
            ("h_bh_uncl_" + "2" * 54, "f_uncal", "bh", "uncalibrated", False, True, 0.04),
        )):
            insert_run_row(conn, identity_hash=hid, config_hash=f"cfg_{idx}", trial_ledger={"method": method, "alpha": 0.05, "best": [fid, 1], "candidates": []}, factor_id=fid, slot_id="slot_a")
            insert_split_metrics(conn, [{"identity_hash": hid, "row_index": 0, "split": "train", "split_purged_count": 1, "n_observations": 50, "calibration_status": cal, "significance_interpretation_usable": usable, "p_value": 0.005, "adjusted_p_value": 0.01, "inference_adjusted_p_value": inf_p, "significant": sig}])
    fs = adapter.build_factor_space_payload(db)
    assert fs["funnel"] == {"total": 3, "calibrated_pass": 2, "calibrated_significant": 2, "holm_significant": 1, "descriptive_only": 1, "calibrated_fail": 0}
    by_fid = {f["factor_id"]: f for f in fs["factors"]}
    assert by_fid["f_bh"]["multiple_testing_method"] == "bh"
    assert by_fid["f_bh"]["adjusted_p_value"] == pytest.approx(0.01) and by_fid["f_bh"]["inference_adjusted_p_value"] == pytest.approx(0.03)
    ts_bh = adapter.build_tearsheet_payload(db, "f_bh")
    assert ts_bh["header"]["multiple_testing_method"] == "bh"
    assert ts_bh["ic_horizon_decay"][0]["inference_adjusted_p_value"] == pytest.approx(0.03)
    assert ts_bh["ic_horizon_decay"][0]["significance_interpretation_usable"] is True
    ts_uncal = adapter.build_tearsheet_payload(db, "f_uncal")
    assert ts_uncal["ic_horizon_decay"][0]["significance_interpretation_usable"] is False


@pytest.mark.parametrize(
    ("split_name", "metrics_json", "exp_spread", "exp_spread_method", "exp_hit", "exp_hit_basis"),
    [
        (
            "train",
            {"buckets": {"1": {"mean": -1.0, "n_times": 10}, "5": {"mean": 1.0, "n_times": 10}},
             "direction_by_bucket": {"1": {"up_count": 2, "denominator": 10}, "5": {"up_count": 10, "denominator": 10}},
             "spread": {"mean": 1.0, "n_times": 10}, "direction": {"accuracy": 0.6, "hits": 12, "denominator": 20}},
            1.0, "paired_spread", 0.6, "conditional_direction_accuracy",
        ),
        (
            "train",
            {"buckets": {"1": {"mean": -0.5, "n_times": 10}, "5": {"mean": 0.5, "n_times": 10}},
             "spread": {"mean": 0.0, "n_times": 10}, "direction": {"accuracy": 0.0, "hits": 0, "denominator": 10}},
            0.0, "paired_spread", 0.0, "conditional_direction_accuracy",
        ),
        (
            "train",
            {"buckets": {"1": {"mean": -0.5, "n_times": 10}, "5": {"mean": 1.5, "n_times": 10}},
             "direction_by_bucket": {"5": {"up_count": 10, "denominator": 10}}},
            2.0, "bucket_mean_diff_fallback", None, "unavailable",
        ),
        ("full", None, 0.4, "bucket_mean_diff_fallback", 0.65, "positive_ic_ratio_fallback"),
    ],
)
def test_cb4_paired_spread_and_conditional_direction_priority(
    tmp_path: Path, split_name: str, metrics_json: dict | None, exp_spread: float, exp_spread_method: str, exp_hit: float | None, exp_hit_basis: str,
) -> None:
    db = tmp_path / f"cb4_{split_name}_{exp_spread_method}.duckdb"
    hid = "h_cb4_" + "4" * 58
    with duckdb.connect(str(db)) as conn:
        create_bar_evaluation_tables(conn)
        insert_run_row(conn, identity_hash=hid, has_split=metrics_json is not None, factor_id="f_cb4", slot_id="s1")
        if metrics_json is not None:
            insert_split_metrics(conn, [{"identity_hash": hid, "row_index": 0, "split": split_name, "n_observations": 20, "metrics_json": metrics_json}])
        insert_ic_rows(conn, [{"identity_hash": hid, "row_index": 0, "total_count": 20, "valid_count": 20, "mean_ic": 0.1, "std_ic": 0.05, "icir": 2.0, "positive_ic_ratio": 0.65}])
        insert_quantile_rows(conn, [{"identity_hash": hid, "row_index": i, "quantile": q, "sample_count": 10, "mean_return_pct": mr, "positive_ratio": 1.0} for i, (q, mr) in enumerate(((1, -0.2), (5, 0.2)))])
    fs_item = adapter.build_factor_space_payload(db, {"split": split_name})["factors"][0]
    ts = adapter.build_tearsheet_payload(db, hid, split=split_name)
    for got_s, got_sm, got_h, got_hb in (
        (fs_item["quick_quantile_spread"], fs_item["quick_spread_method"], fs_item["quick_hit_rate"], fs_item["quick_hit_rate_basis"]),
        (ts["quantiles"]["spread_top_minus_bottom"], ts["quantiles"]["spread_method"], ts["quantiles"]["hit_rate"], ts["quantiles"]["hit_rate_basis"]),
    ):
        assert got_s == pytest.approx(exp_spread) and got_sm == exp_spread_method
        assert got_hb == exp_hit_basis
        assert (got_h is None if exp_hit is None else got_h == pytest.approx(exp_hit))


def test_cb5_non_overlapping_ic_preserves_zero_and_multi_asset_summary(tmp_path: Path) -> None:
    db = tmp_path / "cb5.duckdb"
    h_single, h_multi = "h_cb5_s_" + "5" * 56, "h_cb5_m_" + "6" * 56
    with duckdb.connect(str(db)) as conn:
        create_bar_evaluation_tables(conn)
        insert_run_row(conn, identity_hash=h_single, analysis_mode="time_series", config_hash="cfg_s", trial_ledger={"best": ["ts_s", 2]}, factor_id="ts_s", slot_id="s1")
        insert_split_metrics(conn, [
            {"identity_hash": h_single, "row_index": idx, "split": sp, "instrument_id": "AAPL", "horizon_bars": h, "ic": 0.12, "n_observations": 30, "interval_method": "bootstrap", "metrics_json": mj}
            for idx, (sp, h, mj) in enumerate([
                ("train", 2, {"non_overlapping_ic": {"0": {"spearman_ic": 0.0}, "1": {"spearman_ic": 0.2}}}),
                ("train", 3, {"non_overlapping_ic": {"1": {"spearman_ic": 0.25}}}),
                ("oos", 2, {}),
            ])
        ])
        insert_ic_rows(conn, [{"identity_hash": h_single, "row_index": i, "analysis_mode": "time_series", "scope": "per_instrument", "instrument_id": "AAPL", "horizon_bars": h, "total_count": 30, "valid_count": 30, "spearman_ic": 0.5, "non_overlapping_ic": 0.88} for i, h in enumerate((2, 3))])
        ts_cfg = {"train": {"instrument_ic_summaries": [{"frequency": "5min", "horizon_bars": 2, "ic_summary": {"mean": 0.1, "n_valid": 40}, "non_overlapping_ic_summary": {"0": {"mean": 0.0}, "1": {"mean": 0.15}}}]}}
        insert_run_row(conn, identity_hash=h_multi, analysis_mode="time_series", config_hash="cfg_m", split_config=ts_cfg, trial_ledger={"best": ["ts_m", 2]}, factor_id="ts_m", slot_id="s1")
        insert_split_metrics(conn, [{"identity_hash": h_multi, "row_index": i, "split": "train", "instrument_id": inst, "horizon_bars": 2, "ic": 0.1, "n_observations": 20, "interval_method": "bootstrap"} for i, inst in enumerate(("AAPL", "MSFT"))])
    ts_train = adapter.build_tearsheet_payload(db, "ts_s", split="train", horizon_bars=2)
    by_h = {pt["horizon_bars"]: pt["non_overlapping_ic"] for pt in ts_train["ic_horizon_decay"]}
    assert by_h[2] == 0.0 and by_h[2] is not None
    assert by_h[3] == pytest.approx(0.25)
    ts_oos = adapter.build_tearsheet_payload(db, "ts_s", split="oos", horizon_bars=2)
    assert ts_oos["ic_horizon_decay"][0]["non_overlapping_ic"] is None
    ts_multi = adapter.build_tearsheet_payload(db, "ts_m", split="train", horizon_bars=2)
    assert ts_multi["ic_horizon_decay"][0]["non_overlapping_ic"] == 0.0 and ts_multi["ic_horizon_decay"][0]["non_overlapping_ic"] is not None


def test_cb6_split_windows_sparkline_scope_and_daily_inf_filter(tmp_path: Path) -> None:
    db = tmp_path / "cb6.duckdb"
    hid = "h_cb6_" + "7" * 58
    with duckdb.connect(str(db)) as conn:
        create_bar_evaluation_tables(conn)
        sc = {"train": {"train_end": "2026-12-01T14:40:00Z", "oos_start": "2026-12-01T14:45:00Z"}}
        insert_run_row(conn, identity_hash=hid, exclusion_summary={"nan_factor": 2, "total_excluded": 2}, split_config=sc, factor_id="f_cb6", slot_id="s1")
        insert_split_metrics(conn, [
            {"identity_hash": hid, "row_index": 0, "split": "train", "split_purged_count": 1, "n_observations": 10, "metrics_json": {"grid_start_utc": "2026-12-01T14:30:00Z", "grid_end_utc": "2026-12-01T14:40:00Z"}},
            {"identity_hash": hid, "row_index": 1, "split": "oos", "split_purged_count": 1, "n_observations": 10, "metrics_json": {"grid_start_utc": "2026-12-01T14:45:00Z", "grid_end_utc": "2026-12-01T14:55:00Z"}},
        ])
        insert_cross_section_rows(conn, identity_hash=hid, values=[0.1 if t < 3 else 0.99 for t in range(6)], total_count=10, valid_count=10, excluded_count=0)
    fs_train = adapter.build_factor_space_payload(db, {"split": "train"})["factors"][0]
    fs_oos = adapter.build_factor_space_payload(db, {"split": "oos"})["factors"][0]
    assert fs_train["split_purged_count"] == 1 and fs_train["sparkline_scope"] == "full_sample" and fs_train["sparkline"] == [0.1, 0.1, 0.1, 0.99, 0.99, 0.99]
    assert fs_oos["sparkline_scope"] == "full_sample" and fs_oos["sparkline"] == [0.1, 0.1, 0.1, 0.99, 0.99, 0.99]
    ts = adapter.build_tearsheet_payload(db, hid, rolling_window=7)
    assert ts["ic_series"]["rolling_window"] == 7 and ts["ic_series"]["series_scope"] == "full_sample"
    assert ts["exclusions"]["exclusion_scope"] == "full_run"
    assert [(r["split"], r["window_start_utc"], r["window_end_utc"]) for r in ts["splits"]] == [
        ("train", "2026-12-01T14:30:00Z", "2026-12-01T14:40:00Z"),
        ("oos", "2026-12-01T14:45:00Z", "2026-12-01T14:55:00Z"),
    ]

    inf_db = tmp_path / "cb6_inf.duckdb"
    with duckdb.connect(str(inf_db)) as conn:
        create_daily_legacy_results(
            conn,
            [("f_inf", dt.date(2026, 12, 1), "A0", 1, None, 0.1, 1.0, 0.01), ("f_inf", dt.date(2026, 12, 2), "A0", 1, None, float("inf"), 1.0, 0.01),
             ("f_inf", dt.date(2026, 12, 3), "A0", 1, None, float("-inf"), 1.0, 0.01), ("f_inf", dt.date(2026, 12, 4), "A0", 1, None, None, 1.0, 0.01)],
        )
    inf_item = adapter.build_factor_space_payload(inf_db)["factors"][0]
    assert inf_item["coverage_pct"] == pytest.approx(25.0) and inf_item["rank_ic"] == pytest.approx(0.1)



def test_exclusion_scope_zero_counts(alignment_v2_db: Path, tmp_path: Path) -> None:
    db = tmp_path / "zero_scope.duckdb"
    db.write_bytes(alignment_v2_db.read_bytes())
    with duckdb.connect(str(db)) as conn:
        conn.execute(
            "UPDATE bar_evaluation_runs SET exclusion_summary=? WHERE factor_id='ts_multi'",
            [json.dumps({"total_count": 20, "valid_count": 14, "excluded_count": 6, "missing_bar": 6})],
        )
        conn.execute(
            "UPDATE bar_evaluation_ic SET total_count=10, valid_count=10, excluded_count=0, exclusion_counts='{}' "
            "WHERE frequency='5min' AND instrument_id='MSFT' AND horizon_bars=1",
        )
    ex = adapter.build_tearsheet_payload(db, "ts_multi", frequency="5min", horizon_bars=1, instrument_id="MSFT")["exclusions"]
    assert ex["exclusion_scope"] == "5min / H=1 / MSFT"
    assert (ex["total_count"], ex["valid_count"], ex["excluded_count"]) == (10, 10, 0)
    assert ex["breakdown"] == []


def test_nere1967_exclusion_scope_and_facade(tmp_path: Path) -> None:
    from backtest_and_analysis.bar_evaluation import readonly_facade as facade

    es_db, hid = tmp_path / "es_scope.duckdb", "h_es_" + "a" * 59
    with duckdb.connect(str(es_db)) as conn:
        create_bar_evaluation_tables(conn)
        insert_run_row(conn, identity_hash=hid, analysis_mode="time_series", config_hash="cfg1", factor_id="es_fac", slot_id="slot_es")
        insert_split_metrics(conn, [{"identity_hash": hid, "row_index": 0, "split": "train", "instrument_id": "ES", "horizon_bars": 3, "split_purged_count": 1, "ic": 0.11, "n_observations": 40, "interval_method": "bootstrap"}])
        insert_ic_rows(conn, [{"identity_hash": hid, "row_index": 0, "analysis_mode": "time_series", "scope": "per_instrument", "instrument_id": "ES", "horizon_bars": 3, "total_count": 50, "valid_count": 42, "excluded_count": 8, "exclusion_counts": {"missing_bar": 8}, "spearman_ic": 0.11}])
    adapter._clear_snapshot_cache()
    before_sha = sha256_file(es_db)
    with facade.open_read_only(es_db) as conn:
        runs = facade.query_runs_on_connection(conn, identity_hash=hid)
        assert [run["identity_hash"] for run in runs] == [hid]
        grouped = facade.fetch_grouped_evaluation_tables(conn, [hid])
        assert grouped["ic"][hid][0]["exclusion_counts"] == {"missing_bar": 8}
        assert grouped["splits"][hid][0]["split"] == "train"
    ts_es = adapter.build_tearsheet_payload(es_db, hid, frequency="5min", horizon_bars=3, instrument_id="ES")
    assert ts_es["exclusions"]["exclusion_scope"] == "5min / H=3 / ES" and ts_es["exclusions"]["total_count"] == 50

    assert sha256_file(es_db) == before_sha

    src = Path(adapter.__file__).read_text(encoding="utf-8")
    assert "be_query._" not in src and "be_schema._" not in src
    assert not any(tok in src for tok in ("._open_read_only", "._legacy_factor_id", "._frequency_matches", "._query_runs_on_conn"))


def test_nere1967_snapshot_cache_invalidation_and_lru(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db, hid = tmp_path / "cache.duckdb", "h_ca_" + "a" * 59
    with duckdb.connect(str(db)) as conn:
        create_bar_evaluation_tables(conn)
        insert_run_row(conn, identity_hash=hid, analysis_mode="time_series", config_hash="cfg1", factor_id="fac_1", slot_id="slot_es")
        insert_split_metrics(conn, [{"identity_hash": hid, "row_index": 0, "split": "train", "instrument_id": "ES", "horizon_bars": 3, "split_purged_count": 1, "ic": 0.11, "n_observations": 40, "interval_method": "bootstrap"}])
    adapter._clear_snapshot_cache()
    orig_loader, load_calls = adapter._load_snapshot_uncached, 0

    def _counting_loader(p: str | Path) -> dict[str, object]:
        nonlocal load_calls
        load_calls += 1
        return orig_loader(p)

    monkeypatch.setattr(adapter, "_load_snapshot_uncached", _counting_loader)
    assert len(adapter.build_factor_space_payload(db)["factors"]) == 1 and load_calls == 1
    assert len(adapter.build_factor_space_payload(db)["factors"]) == 1 and load_calls == 1
    before_sha = hashlib.sha256(db.read_bytes()).hexdigest()
    hid2 = "h_ca2_" + "b" * 58
    with duckdb.connect(str(db)) as conn:
        insert_run_row(conn, identity_hash=hid2, analysis_mode="time_series", config_hash="cfg2", factor_id="fac_2", slot_id="slot_es")
        insert_split_metrics(conn, [{"identity_hash": hid2, "row_index": 0, "split": "train", "instrument_id": "ES", "horizon_bars": 3, "split_purged_count": 1, "ic": 0.15, "n_observations": 40, "interval_method": "bootstrap"}])
    assert {f["factor_id"] for f in adapter.build_factor_space_payload(db)["factors"]} == {"fac_1", "fac_2"} and load_calls == 2
    after_sha = hashlib.sha256(db.read_bytes()).hexdigest()
    assert len(adapter.build_factor_space_payload(db)["factors"]) == 2 and load_calls == 2
    assert hashlib.sha256(db.read_bytes()).hexdigest() == after_sha and before_sha != after_sha

    adapter._clear_snapshot_cache()
    monkeypatch.setattr(adapter, "_SNAPSHOT_CACHE_MAXSIZE", 2)
    db2, db3 = tmp_path / "lru_2.duckdb", tmp_path / "lru_3.duckdb"
    db2.write_bytes(db.read_bytes())
    db3.write_bytes(db.read_bytes())
    for p in (db, db2, db3):
        adapter._load_snapshot(p)
    assert {k[0] for k in adapter._SNAPSHOT_CACHE} == {db2.resolve(), db3.resolve()}


@pytest.mark.parametrize("suffix", ["+00:00", ".000000+00:00", "+08:00"])
def test_nere3422_correlation_and_variant_utc_keys(suffix: str) -> None:
    factors = [{"id": fid, "display_name": fid, "horizon_bars": 1} for fid in ("a", "b")]
    rows = {
        fid: [{"signal_timestamp": f"2025-01-02T07:{i:02}:00Z", "spearman_ic": ic, "horizon_bars": 1}
              for i, ic in enumerate(values)]
        for fid, values in (("a", [0.1, 0.2, 0.3, 0.4, 0.5]), ("b", [0.2, 0.1, 0.3, 0.5, 0.4]))
    }
    snap = {"cross_sections": rows, "ic": {}}
    control = adapter._compute_correlation_core(snap, factors)
    for row in rows["b"]:
        row["signal_timestamp"] = row["signal_timestamp"].replace("Z", suffix)
    rows["b"].reverse()
    core = adapter._compute_correlation_core(snap, factors)
    a, b = (adapter._cs_timestamps_for_slice(snap, fid, None, 1)[1] for fid in ("a", "b"))
    if suffix == "+08:00":
        assert core["mode"] == "insufficient" and core["overlaps"][0, 1] == 0
        assert max(b) < min(a)
    else:
        assert core["mode"] == "cross_section_ic_spearman"
        assert core["overlaps"][0, 1] == core["overlaps"][1, 0] == 5
        assert core["corr_matrix"][0, 1] == control["corr_matrix"][0, 1] == 0.8
        assert a == b


def test_nere1967_correlation_truncation_25_factors(tmp_path: Path) -> None:
    corr_db, hashes = tmp_path / "corr_25.duckdb", [f"h_c{i:02d}_" + f"{i:02x}" * 29 for i in range(25)]
    with duckdb.connect(str(corr_db)) as conn:
        create_bar_evaluation_tables(conn)
        for i, ch in enumerate(hashes):
            insert_run_row(conn, identity_hash=ch, config_hash=f"cfg_{i}", has_split=False, factor_id=f"fac_{i:02d}", slot_id="slot_c")
            insert_cross_section_rows(conn, identity_hash=ch, values=[float(np.sin(t + i)) for t in range(6)], valid_count=10, excluded_count=0)
        insert_ic_rows(conn, [{"identity_hash": ch, "row_index": 0, "mean_ic": 0.05, "std_ic": 0.02, "icir": 2.5} for ch in hashes])
    c20, c25 = adapter.build_correlation_payload(corr_db, max_factors=20), adapter.build_correlation_payload(corr_db, max_factors=25)
    assert len(c20["factor_ids"]) == 20 and len(c20["matrix"]) == 20 and c20["truncated"] is True and c20["total_candidates"] == 25 and c20["max_factors"] == 20 and c20["truncation_note"]
    assert len(c25["factor_ids"]) == 25 and c25["truncated"] is False and c25["truncation_note"] is None


@pytest.mark.parametrize(("factor_name", "known", "exp_pool", "exp_disp"), [
    ("Alpha_5D_syn_pool_a", ("syn_pool_a",), "syn_pool_a", "Alpha_5D"),
    ("F1_wide_pool_x", ("pool_x", "wide_pool_x"), "wide_pool_x", "F1"),
    ("F2_ext_syn_pool_a", ("syn_pool_a", "ext_syn_pool_a"), "ext_syn_pool_a", "F2"),
    ("BENCHMARK_SYN_99", ("syn_pool_a",), "__synthesis_benchmark__", "BENCHMARK_SYN_99"),
    ("syn_pool_a", ("syn_pool_a",), "__synthesis_benchmark__", "syn_pool_a"),
])
def test_nere2342_c1_c3_pool_resolution(factor_name: str, known: tuple[str, ...], exp_pool: str, exp_disp: str) -> None:
    from tools.dashboard import pool_resolver as pr
    assert pr.resolve_factor_pool(factor_name, known) == (exp_pool, exp_disp)


def test_nere2342_c4_and_declarative_pool_sources(tmp_path: Path) -> None:
    from tools.dashboard import pool_resolver as pr
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    (cfg_dir / "a.json").write_text(json.dumps({"dynamic_pools": {"syn_cfg_p1": {}}, "stock_pool": {"pool_name": "syn_cfg_p2"}}), encoding="utf-8")
    (cfg_dir / "b.template").write_text(json.dumps({"dynamic_pools": {"syn_cfg_p3": {}}}), encoding="utf-8")
    (cfg_dir / "c.yaml").write_text("dynamic_pools:\n  syn_cfg_yaml: {}\n", encoding="utf-8")
    (cfg_dir / "bad.json").write_text("{not-json", encoding="utf-8")
    (cfg_dir / "bad.yaml").write_text("a: [1, 2\n", encoding="utf-8")
    assert {"syn_cfg_p1", "syn_cfg_p2", "syn_cfg_p3", "syn_cfg_yaml"} <= set(pr.load_config_pool_names(cfg_dir))
    db = tmp_path / "sources.duckdb"
    with duckdb.connect(str(db)) as conn:
        conn.execute("CREATE TABLE monthly_pool_results (pool_type VARCHAR)")
        conn.execute("INSERT INTO monthly_pool_results VALUES ('syn_db_pool'), ('synthesis'), ('unknown'), ('static'), (NULL)")
        discovered = pr.discover_known_pools(conn, config_dir=cfg_dir)
    assert "syn_db_pool" in discovered and not ({"synthesis", "unknown", "static"} & set(discovered))
    assert pr.resolve_bar_evaluation_pool({"data_identity": {}}, "alpha_syn_pool_a", "alpha_syn_pool_a") == ("bar_evaluation", "Bar Evaluation", "alpha_syn_pool_a")
    assert pr.resolve_bar_evaluation_pool({"data_identity": {"pool_name": "syn_b"}}, "f_syn_b", "f_syn_b") == ("syn_b", "syn_b", "f")


def test_nere2342_c5_duckdb_pushdown_differential_oracle(tmp_path: Path) -> None:
    db, d0 = tmp_path / "diff_oracle.duckdb", dt.date(2026, 12, 1)
    rows = [("Alpha_A_syn_pool_a", dt.date(2026, 12, d), "S1", p, q, ic, None, ret) for p in (1, 5)
            for d, q, ic, ret in [(1, None, 0.12 * p, None), (2, None, float("nan"), None), (3, None, float("inf"), None), (4, None, -0.04 * p, None), (1, 1, 0.99, -0.02), (1, 2, 0.99, 0.04)]]
    rows += [("Alpha_B_syn_pool_a", dt.date(2026, 12, d), "S1", 2, q, 0.05 * d, 1.5, 0.01 * q) for d in (1, 2, 3) for q in (1, 2)]
    rows += [("Alpha_Null_syn_pool_a", d0, s, h, q, ic, None, ret) for s, h, q, ic, ret in
             [("S1", 1, None, 0.2, None), ("S2", 1, None, -0.1, None), ("S3", None, None, 0.9, None), ("S1", 1, 1, None, float("nan")), ("S1", 1, 2, None, float("nan"))]]
    with duckdb.connect(str(db)) as conn:
        create_daily_legacy_results(conn, rows)
    df = pd.DataFrame(rows, columns=["factor_name", "ts", "code", "horizon", "quantile", "ic", "ir", "ret"])
    by_fid = {f["factor_id"]: f for f in adapter.build_factor_space_payload(db, {"pool": "syn_pool_a", "sort_by": "rank_ic", "sort_dir": "desc"}, known_pools=("syn_pool_a",))["factors"]}
    for fname, grp in df.groupby("factor_name"):
        pgrp = grp[grp["horizon"] == grp["horizon"].dropna().min()]
        ic_df = pgrp[pgrp["quantile"].isna()] if pgrp["quantile"].isna().any() else pgrp
        ics = pd.to_numeric(ic_df["ic"], errors="coerce"); ics = ics[np.isfinite(ics)]
        irs = pd.to_numeric(ic_df["ir"], errors="coerce"); irs = irs[np.isfinite(irs)]
        m_ic, got = float(ics.mean()), by_fid[fname]
        assert got["rank_ic"] == pytest.approx(m_ic, abs=1e-9) and got["coverage_pct"] == pytest.approx(len(ics) / len(ic_df) * 100.0, abs=1e-9)
        assert got["icir"] == pytest.approx(float(irs.mean()) if not irs.empty else m_ic / float(ics.std(ddof=1)), abs=1e-9) and got["quick_hit_rate"] == pytest.approx(float((ics > 0).mean()), abs=1e-9)
    ts_null = adapter.build_tearsheet_payload(db, "daily:Alpha_Null_syn_pool_a", known_pools=("syn_pool_a",))
    assert by_fid["Alpha_Null_syn_pool_a"]["rank_ic"] == pytest.approx(ts_null["header"]["kpis"]["rank_ic"], abs=1e-9) and by_fid["Alpha_Null_syn_pool_a"]["quick_quantiles"] == ts_null["quantiles"]["rows"] == []


@pytest.fixture(scope="module")
def scale_1200_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db = tmp_path_factory.mktemp("dash_scale") / "scale1200.duckdb"
    dates = [dt.date(2026, 12, d + 1) for d in range(5)]
    names = [f"FacA_{i:03d}_syn_pool_a" for i in range(500)] + [f"FacB_{i:03d}_syn_pool_b" for i in range(500)] + [f"Bench_{i:03d}" for i in range(200)]
    n_f, n_d = len(names), len(dates)
    df = pd.DataFrame({
        "factor_name": np.repeat(names, n_d), "date": np.tile(dates, n_f), "code": np.full(n_f * n_d, None, dtype=object),
        "period": np.ones(n_f * n_d, dtype=np.int32), "quantile": np.full(n_f * n_d, None, dtype=object),
        "ic": np.tile(np.linspace(0.01, 0.05, n_d), n_f), "ir": np.full(n_f * n_d, np.nan), "return": np.full(n_f * n_d, np.nan),
    })
    with duckdb.connect(str(db)) as conn:
        conn.register("_scale_df", df)
        conn.execute("CREATE TABLE factor_analysis_results AS SELECT CAST(factor_name AS VARCHAR) AS factor_name, CAST(date AS DATE) AS date, CAST(code AS VARCHAR) AS code, CAST(period AS INTEGER) AS period, CAST(quantile AS INTEGER) AS quantile, CAST(ic AS DOUBLE) AS ic, CAST(ir AS DOUBLE) AS ir, CAST(return AS DOUBLE) AS return FROM _scale_df")
    return db


def test_nere2342_c7_scale_memory_and_page_only_sparkline(scale_1200_db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import time, tracemalloc
    adapter._clear_snapshot_cache()
    known, enriched_counts, orig_enrich = ("syn_pool_a", "syn_pool_b"), [], adapter._enrich_daily_page_details
    monkeypatch.setattr(adapter, "_enrich_daily_page_details", lambda r, c, p: (enriched_counts.append(len(p)), orig_enrich(r, c, p))[1])
    tracemalloc.start()
    t0 = time.perf_counter(); pools_pay = adapter.build_pools_payload(scale_1200_db, known_pools=known); t_pools = time.perf_counter() - t0
    t1 = time.perf_counter(); fs_pay = adapter.build_factor_space_payload(scale_1200_db, {"pool": "syn_pool_a", "limit": 50, "offset": 0}, known_pools=known); t_fs = time.perf_counter() - t1
    t2 = time.perf_counter(); ts_pay = adapter.build_tearsheet_payload(scale_1200_db, "daily:FacA_000_syn_pool_a", pool="syn_pool_a", known_pools=known); t_ts = time.perf_counter() - t2
    _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
    assert pools_pay["total_factors"] == 1200 and len(pools_pay["pools"]) == 3
    assert fs_pay["total_count"] == 500 and len(fs_pay["factors"]) == 50 and enriched_counts == [50]
    assert ts_pay["header"]["factor_id"] == "FacA_000_syn_pool_a" and ts_pay["header"]["pool"] == "syn_pool_a"
    assert max(t_pools, t_fs, t_ts) < 1.5 and peak < 64 * 1024 * 1024


def test_nere2342_c8_i1_tearsheet_causal_prefix_and_short_conn(tmp_path: Path) -> None:
    db_trunc, db_pert, base_d = tmp_path / "trunc.duckdb", tmp_path / "pert.duckdb", dt.date(2026, 11, 1)
    base_rows = [("F1_syn_pool_a", base_d + dt.timedelta(days=i), "S1", 1, None, 0.05 + 0.01 * np.sin(i), 1.0, 0.01) for i in range(20)]
    pert_rows = base_rows[:10] + [("F1_syn_pool_a", base_d + dt.timedelta(days=i), "S1", 1, None, 0.95 if i % 2 == 0 else -0.85, 1.0, 0.01) for i in range(10, 20)]
    for p, r in ((db_trunc, base_rows[:10]), (db_pert, pert_rows)):
        with duckdb.connect(str(p)) as conn:
            create_daily_legacy_results(conn, r)
    before_sha = hashlib.sha256(db_pert.read_bytes()).hexdigest()
    ts_t = adapter.build_tearsheet_payload(db_trunc, "daily:F1_syn_pool_a", rolling_window=4, known_pools=("syn_pool_a",))["ic_series"]
    ts_p = adapter.build_tearsheet_payload(db_pert, "daily:F1_syn_pool_a", rolling_window=4, known_pools=("syn_pool_a",))["ic_series"]
    for k in ("rolling_ic", "cumulative_ic"):
        np.testing.assert_allclose(ts_t[k], ts_p[k][:10], atol=1e-12, rtol=0.0)
    duckdb.connect(str(db_pert), read_only=False).close()
    assert hashlib.sha256(db_pert.read_bytes()).hexdigest() == before_sha and not db_pert.with_name(db_pert.name + ".wal").exists()


def test_nere2342_rework_cache_race_spread_sort_and_all_pool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    race_db, sp_db, all_db, d = tmp_path / "race.duckdb", tmp_path / "spreads.duckdb", tmp_path / "all_pool.duckdb", dt.date(2026, 1, 1)
    with duckdb.connect(str(race_db)) as conn:
        create_daily_legacy_results(conn, [("A", d, "S1", 1, None, .1, 1., .01)])
    old = adapter._get_daily_pool_catalog(race_db)
    with duckdb.connect(str(race_db)) as conn:
        conn.execute("INSERT INTO factor_analysis_results VALUES ('B', DATE '2026-01-02', 'S1', 1, NULL, .2, 1, .01)")
    adapter._query_daily_pool_aggregates(race_db, old, "__synthesis_benchmark__")
    assert adapter.build_pools_payload(race_db)["total_factors"] == 2 and adapter.build_factor_space_payload(race_db, {"pool": "__synthesis_benchmark__"})["total_count"] == 2

    with duckdb.connect(str(sp_db)) as conn:
        create_daily_legacy_results(conn, [(f, d, "S1", 1, q, .1 if q is None else None, None, r) for f, s in (("A", .1), ("B", .2), ("C", .3)) for q, r in ((None, None), (1, 0.), (2, s))])
    calls, orig = [], adapter._query_daily_quantile_rows
    monkeypatch.setattr(adapter, "_query_daily_quantile_rows", lambda c, cols, n, h: (calls.append(tuple(n)), orig(c, cols, n, h))[1])
    res = adapter.build_factor_space_payload(sp_db, {"sort_by": "quick_quantile_spread", "limit": 1}, known_pools=())
    assert [f["factor_id"] for f in res["factors"]] == ["C"] and calls == [("C",)]

    known = ("all", "syn_pool_b")
    with duckdb.connect(str(all_db)) as conn:
        create_daily_legacy_results(conn, [(f, d, "S1", 1, None, .1, 1., .01) for f in ("A_all", "B_syn_pool_b")])
    assert "all" in {p["id"] for p in adapter.build_pools_payload(all_db, known_pools=known)["pools"]} and [f["factor_id"] for f in adapter.build_factor_space_payload(all_db, {"pool": "all"}, known_pools=known)["factors"]] == ["A_all"]


def test_nere2343_p1_p2_p3_partial_nan_pca_pruning() -> None:
    # P1: 5 factors with only (f3, f4) missing -> drop 1 factor, keep 4 with valid 2D PCA & clustering.
    c5 = np.array([
        [1.0, 0.8, 0.2, -0.3, 0.4],
        [0.8, 1.0, 0.1, -0.2, 0.3],
        [0.2, 0.1, 1.0, 0.5, -0.4],
        [-0.3, -0.2, 0.5, 1.0, np.nan],
        [0.4, 0.3, -0.4, np.nan, 1.0],
    ])
    ov5 = np.full((5, 5), 20, dtype=np.int64)
    ov5[3, 4] = ov5[4, 3] = 1
    fids5 = ["f0", "f1", "f2", "f3", "f4"]
    clust5 = da.compute_hierarchical_clustering(c5, fids5, factor_ids=fids5, overlaps=ov5)
    pts5, meta5 = da.compute_pca_2d(c5, fids5, basis_mode="factor_values_spearman", cluster_ids=clust5["cluster_ids"], overlaps=ov5)
    assert meta5["basis_mode"] == "factor_values_spearman" and meta5["included_count"] == 4
    assert meta5["excluded_factors"] == [{"id": "f4", "display_name": "f4", "reason": "insufficient_pairwise_overlap", "missing_pairs": 1}]
    assert pts5[4] == {"x": None, "y": None, "cluster_id": None}
    assert all(isinstance(pts5[i]["x"], float) and isinstance(pts5[i]["y"], float) and pts5[i]["cluster_id"] is not None for i in range(4))
    assert len(clust5["icoord"]) == 3 and clust5["cluster_ids"][4] is None

    # P2: 3 factors where f_c lacks overlap with both f_a and f_b; (f_a, f_b) finite -> drop only f_c.
    c3 = np.array([[1.0, 0.6, np.nan], [0.6, 1.0, np.nan], [np.nan, np.nan, 1.0]])
    pts3, meta3 = da.compute_pca_2d(c3, ["f_a", "f_b", "f_c"], basis_mode="factor_values_spearman")
    assert meta3["basis_mode"] == "factor_values_spearman" and meta3["included_count"] == 2
    assert [e["id"] for e in meta3["excluded_factors"]] == ["f_c"] and meta3["excluded_factors"][0]["missing_pairs"] == 2
    assert pts3[2] == {"x": None, "y": None, "cluster_id": None} and all(pts3[i]["x"] is not None for i in (0, 1))

    # P3: All off-diagonal pairs NaN -> graceful insufficient degradation, strict JSON-safe.
    c_nan = np.eye(3)
    c_nan[~np.eye(3, dtype=bool)] = np.nan
    pts_deg, meta_deg = da.compute_pca_2d(c_nan, ["x0", "x1", "x2"], basis_mode="factor_values_spearman")
    assert meta_deg["basis_mode"] == "insufficient" and meta_deg["included_count"] == 0 and meta_deg["clusters"] == []
    assert all(pt == {"x": None, "y": None, "cluster_id": None} for pt in pts_deg)
    json.dumps({"pts": pts_deg, "meta": meta_deg}, allow_nan=False)


@pytest.mark.parametrize("scale", [0.01, 3.7, 100.0])
def test_nere2343_p4_i7_partial_missing_scale_invariance(scale: float) -> None:
    rng = np.random.default_rng(123)
    panel = rng.normal(size=(12, 4))
    panel[2:, 3] = np.nan  # f3 has only 2 rows, so all pairs with f3 have < 3 overlaps.
    scaled = panel.copy()
    scaled[:, 0] *= scale
    scaled[:, 3] *= scale * 2.5
    fids = ["fa", "fb", "fc", "fd"]
    c0, ov0 = da.compute_spearman_matrix(panel, min_overlap=3)
    c1, ov1 = da.compute_spearman_matrix(scaled, min_overlap=3)
    np.testing.assert_allclose(c0, c1, atol=1e-12, rtol=0.0, equal_nan=True)
    cl0 = da.compute_hierarchical_clustering(c0, fids, factor_ids=fids, overlaps=ov0)
    cl1 = da.compute_hierarchical_clustering(c1, fids, factor_ids=fids, overlaps=ov1)
    assert cl0["leaves"] == cl1["leaves"] and cl0["excluded_factors"] == cl1["excluded_factors"]
    p0, m0 = da.compute_pca_2d(c0, fids, basis_mode="factor_values_spearman", cluster_ids=cl0["cluster_ids"], overlaps=ov0)
    p1, m1 = da.compute_pca_2d(c1, fids, basis_mode="factor_values_spearman", cluster_ids=cl1["cluster_ids"], overlaps=ov1)
    assert m0["excluded_factors"] == m1["excluded_factors"] and len(m0["excluded_factors"]) == 1
    for a, b in zip(p0, p1):
        assert a["cluster_id"] == b["cluster_id"]
        assert (a["x"] is None and b["x"] is None) or (a["x"] == pytest.approx(b["x"], abs=1e-12) and a["y"] == pytest.approx(b["y"], abs=1e-12))


def test_nere2343_pool_selection_top_ic_truncation_and_targeted_query(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "corr_pool.duckdb"
    known = ("syn_pool_a", "syn_pool_b")
    daily_rows = []
    val_rows = []
    for idx, ic_val in enumerate((0.02, -0.15, 0.08, 0.12, -0.05, 0.20)):
        fn = f"F{idx}_syn_pool_a"
        for d in range(1, 21):
            daily_rows.append((fn, dt.date(2026, 12, d), "S00", 1, None, ic_val, 1.0, 0.01))
            if idx != 1 or d <= 5:  # F1 (top |IC|=0.15) overlaps only 5 dates (<20) with F5/F3/F2 -> pruned!
                for s in range(10):
                    val_rows.append((dt.date(2026, 12, d), f"S{s:02d}", fn, float((s + 1) * (idx + 1) + d)))
    for d in range(1, 21):
        daily_rows.append(("B0_syn_pool_b", dt.date(2026, 12, d), "S00", 1, None, 0.30, 2.0, 0.02))
        for s in range(10):
            val_rows.append((dt.date(2026, 12, d), f"S{s:02d}", "B0_syn_pool_b", float(s + d)))
    with duckdb.connect(str(db)) as conn:
        create_daily_legacy_results(conn, daily_rows)
        fv_df = pd.DataFrame(val_rows, columns=["date", "stock_code", "factor_name", "factor_value"])
        conn.register("_fv_df", fv_df)
        conn.execute("CREATE TABLE factor_values AS SELECT CAST(date AS DATE) AS date, stock_code, factor_name, factor_value FROM _fv_df")

    adapter._clear_snapshot_cache()
    with pytest.raises(adapter.DashboardValidationError):
        adapter.build_correlation_payload(db, known_pools=known)

    queried: list[tuple[str, ...]] = []
    orig_loader = adapter._load_daily_legacy_for_factors
    monkeypatch.setattr(adapter, "_load_daily_legacy_for_factors", lambda c, t, names: (queried.append(tuple(sorted(names))), orig_loader(c, t, names))[1])

    pay = adapter.build_correlation_payload(db, {"pool": "syn_pool_a"}, max_factors=4, known_pools=known)
    # Top 4 by |rank_ic| in syn_pool_a: F5 (0.20), F1 (0.15), F3 (0.12), F2 (0.08); F1 pruned -> 3x3 matrix.
    expected_kept = ("daily:F2_syn_pool_a", "daily:F3_syn_pool_a", "daily:F5_syn_pool_a")
    assert queried == [("F1_syn_pool_a", "F2_syn_pool_a", "F3_syn_pool_a", "F5_syn_pool_a")]
    assert pay["mode"] == "daily_cross_sectional_spearman" and pay["degraded_reason"] is None
    assert tuple(sorted(pay["factor_ids"])) == expected_kept
    assert len(pay["matrix"]) == 3 and len(pay["cluster_ids"]) == 3
    assert pay["truncated"] is True and pay["total_candidates"] == 6 and pay["selection_basis"] == "top_abs_rank_ic"
    assert "Top 4 of 6" in (pay["truncation_note"] or "") and pay["pca_meta"]["selection_basis"] == "top_abs_rank_ic"
    assert pay["pca_meta"]["basis_mode"] == "daily_cross_sectional_spearman" and pay["pca_meta"]["included_count"] == 3
    assert [e["id"] for e in pay["excluded_factors"]] == ["daily:F1_syn_pool_a"]
    assert [e["id"] for e in pay["pca_meta"]["excluded_factors"]] == ["daily:F1_syn_pool_a"]
    assert pay["pca_points"]["daily:F1_syn_pool_a"] == {"x": None, "y": None, "cluster_id": None}
    assert all(pay["pca_points"][k]["x"] is not None for k in expected_kept)


def test_nere2343_p5_p6_single_flight_exception_and_lru_invalidation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    import time

    def _run_concurrent(n: int, fn):
        barrier, out, errs = threading.Barrier(n), [None] * n, [None] * n
        def _worker(idx: int) -> None:
            try:
                barrier.wait(timeout=5)
                out[idx] = fn()
            except BaseException as exc:
                errs[idx] = exc
        threads = [threading.Thread(target=_worker, args=(i,), daemon=True) for i in range(n)]
        for t in threads: t.start()
        for t in threads:
            t.join(timeout=5)
            assert not t.is_alive()
        return out, errs

    db = tmp_path / "sf.duckdb"
    with duckdb.connect(str(db)) as conn:
        create_daily_legacy_results(
            conn,
            [(f"F{i}_syn_pool_a", dt.date(2026, 12, d), "S1", 1, None, 0.04 * (i + 1) + 0.01 * d, 1.0, 0.01) for i in range(3) for d in range(1, 6)],
        )
    before_sha = hashlib.sha256(db.read_bytes()).hexdigest()
    adapter._clear_snapshot_cache()

    calls, orig_core, call_lock = 0, adapter._compute_correlation_core, threading.Lock()

    def _slow_core(snap, factors):
        nonlocal calls
        time.sleep(0.05)
        with call_lock:
            calls += 1
        return orig_core(snap, factors)

    monkeypatch.setattr(adapter, "_compute_correlation_core", _slow_core)
    results, errs = _run_concurrent(8, lambda: adapter.build_correlation_payload(db, {"pool": "syn_pool_a"}, known_pools=("syn_pool_a",)))
    assert calls == 1 and errs == [None] * 8 and all(r == results[0] for r in results)
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before_sha

    # P6a: Exception wakes all waiters without deadlock and does not poison cache.
    adapter._clear_snapshot_cache()

    def _boom_core(snap, factors):
        time.sleep(0.04)
        raise RuntimeError("injected_corr_failure")

    monkeypatch.setattr(adapter, "_compute_correlation_core", _boom_core)
    _, boom_errs = _run_concurrent(4, lambda: adapter.build_correlation_payload(db, {"pool": "syn_pool_a"}, known_pools=("syn_pool_a",)))
    assert all(isinstance(e, RuntimeError) and "injected_corr_failure" in str(e) for e in boom_errs)
    monkeypatch.setattr(adapter, "_compute_correlation_core", orig_core)
    recovered = adapter.build_correlation_payload(db, {"pool": "syn_pool_a"}, known_pools=("syn_pool_a",))
    assert recovered["total_candidates"] == 3

    # P6b: DB modification invalidates cache; LRU capacity evicts oldest; _clear_snapshot_cache clears _CORR_CACHE.
    with duckdb.connect(str(db)) as conn:
        for d in range(1, 6):
            conn.execute("INSERT INTO factor_analysis_results VALUES ('F3_syn_pool_a', ?, 'S1', 1, NULL, 0.25, 1.0, 0.01)", [dt.date(2026, 12, d)])
    updated = adapter.build_correlation_payload(db, {"pool": "syn_pool_a"}, known_pools=("syn_pool_a",))
    assert updated["total_candidates"] == 4

    monkeypatch.setattr(adapter, "_CORR_CACHE_MAXSIZE", 2)
    adapter._clear_snapshot_cache()
    assert len(adapter._CORR_CACHE) == 0
    for mf in (2, 3, 4):
        adapter.build_correlation_payload(db, {"pool": "syn_pool_a"}, max_factors=mf, known_pools=("syn_pool_a",))
    assert len(adapter._CORR_CACHE) == 2 and {k[6] for k in adapter._CORR_CACHE} == {3, 4}
    adapter._clear_snapshot_cache()
    assert len(adapter._CORR_CACHE) == 0


def test_corr_sidecar_refresh(tmp_path: Path) -> None:
    adapter._clear_snapshot_cache()
    db = tmp_path / "sidecar.duckdb"
    cal = SessionCalendar("XNYS", "2026-12-01", "2026-12-03", rth_reference_calendar="XNYS")
    slots = BarSchedule(cal, "5min", view="ETH", bucket_strategy="segment_anchored").for_session("2026-12-01").iloc[:20]
    store = MarketFactorValueStore.beside_results_database(db)
    instruments = [f"SYN{i:02d}" for i in range(10)]
    ts_arr = pd.to_datetime(slots["start_utc"], utc=True).to_numpy()

    def append(fid: str, h: str, rec: dict, start: int, mat: np.ndarray) -> None:
        n_t = mat.shape[0]
        df = pd.DataFrame(dict(
            factor_id=fid, factor_identity_hash=h, frequency="5min", session_view="ETH",
            instrument_id=np.tile(instruments, n_t),
            timestamp_utc=np.repeat(ts_arr[start:start + n_t], len(instruments)),
            session_id="2026-12-01", factor_value=mat.reshape(-1), source_build_id="b1",
            calendar_hash=cal.calendar_hash, code_version="v1", created_at=pd.Timestamp("2026-12-01T14:30:00Z"), batch_id=fid + str(start),
        ))
        store.append_factor_values(df, identity_record=rec, calendar=cal)

    identities = []
    with duckdb.connect(str(db)) as conn:
        create_bar_evaluation_tables(conn)
        for i, fid in enumerate(("syn_a", "syn_b")):
            h, payload = compute_factor_identity_hash(
                factor_id=fid, factor_class="tests.Synth", source_sha256="a" * 64, params={"i": i}, frequency="5min",
                session_view="ETH", analysis_mode="time_series", bucket_strategy="segment_anchored", calendar_hash=cal.calendar_hash,
                source_build_id="b1", slot_id="slot_syn", slot_config_hash=str(i + 1) * 64, adjustment_policy="none",
                slot_data_fingerprint="f" * 64, code_version="v1",
            )
            rec = build_identity_record(factor_identity_hash=h, payload=payload, code_version_source="explicit", created_at="2026-12-01T14:30:00Z")
            identities.append((fid, h, rec))
            hid = str(i + 1) * 64
            insert_run_row(conn, identity_hash=hid, analysis_mode="time_series", config_hash="cfg_" + fid, data_identity={"factor_identity_hash": h}, has_split=False, factor_id=fid, slot_id="slot_syn")
            insert_ic_rows(conn, [{"identity_hash": hid, "row_index": 0, "analysis_mode": "time_series", "scope": "per_instrument", "instrument_id": "SYN00", "total_count": 20, "valid_count": 20, "spearman_ic": 0.1}])
    base_10 = np.tile(np.arange(1.0, 11.0), (10, 1))
    for ident in identities:
        append(*ident, 0, base_10)
    st, sha = db.stat(), sha256_file(db)
    # 10 periods < DEFAULT_MIN_VALID_PERIODS (20) -> degrades gracefully without mixing.
    assert adapter.build_correlation_payload(db)["mode"] == "insufficient"
    for ident, vals in zip(identities, (base_10, -base_10)):
        append(*ident, 10, vals)
    assert (db.stat().st_mtime_ns, db.stat().st_size, sha256_file(db)) == (st.st_mtime_ns, st.st_size, sha)
    pay = adapter.build_correlation_payload(db)
    assert pay["mode"] == "daily_cross_sectional_spearman"
    assert pay["overlap_counts"][0][1] == 20 and pay["matrix"][0][1] == pytest.approx(0.0, abs=1e-12)


def test_corr_known_pool_iterator(tmp_path: Path) -> None:
    adapter._clear_snapshot_cache()
    db = tmp_path / "iter.duckdb"
    with duckdb.connect(str(db)) as conn:
        create_daily_legacy_results(conn, [("A_fake_pool", dt.date(2026, 1, i), "X", 1, None, i * 0.01, 1.0, 0.01) for i in range(1, 5)])
    pay = adapter.build_correlation_payload(db, {"pool": "fake_pool"}, known_pools=iter(["fake_pool"]))
    assert pay["factor_ids"] == ["daily:A_fake_pool"]
    assert pay == adapter.build_correlation_payload(db, {"pool": "fake_pool"}, known_pools=("fake_pool",))


def test_corr_publish_exception_wakes_waiter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    adapter._clear_snapshot_cache()
    db = tmp_path / "corr.duckdb"
    started, release, fail, waiting = (threading.Event() for _ in range(4))

    def stat(_):
        if fail.is_set():
            raise OSError("stat refresh")
        return db.resolve(), 1, 1

    def core(*args, **kwargs):
        started.set()
        assert release.wait(2)
        fail.set()
        return {"ok": True}

    monkeypatch.setattr(adapter, "_stat_cache_key", stat)
    monkeypatch.setattr(adapter, "_build_correlation_uncached", core)
    outcomes: dict[str, object] = {}

    def call(name: str) -> None:
        try:
            outcomes[name] = adapter.build_correlation_payload(db)
        except Exception as exc:
            outcomes[name] = type(exc).__name__

    leader = threading.Thread(target=call, args=("leader",), daemon=True)
    leader.start()
    assert started.wait(2)
    slot = next(iter(adapter._CORR_INFLIGHT.values()))
    wait = slot.event.wait

    def observed_wait(*args, **kwargs):
        waiting.set()
        return wait(0.5)

    monkeypatch.setattr(slot.event, "wait", observed_wait)
    follower = threading.Thread(target=call, args=("follower",), daemon=True)
    follower.start()
    assert waiting.wait(2)
    release.set()
    leader.join(2)
    follower.join(2)
    assert not leader.is_alive() and not follower.is_alive()
    assert slot.event.is_set() and outcomes["leader"] == outcomes["follower"] == "OSError"


def test_nere2380_open_dashboard_db_bounds_concurrency_and_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    import time
    from contextlib import contextmanager

    db_dir = tmp_path / "db_dir"
    scratch_root = tmp_path / "scratch_root"
    db_dir.mkdir()
    db = db_dir / "bounded.duckdb"
    duckdb.connect(str(db)).close()
    orig_managed = adapter.managed_output
    monkeypatch.setattr(adapter, "managed_output", lambda _root, purpose, **kw: orig_managed(scratch_root, purpose, **kw))
    active, max_active, state_lock = 0, 0, threading.Lock()
    orig_open = adapter.open_read_only

    @contextmanager
    def _tracked_open(p: str | Path):
        nonlocal active, max_active
        with state_lock:
            active += 1
            max_active = max(max_active, active)
        try:
            with orig_open(p) as conn:
                yield conn
        finally:
            with state_lock:
                active -= 1

    monkeypatch.setattr(adapter, "open_read_only", _tracked_open)
    barrier, results, errs = threading.Barrier(6), [None] * 6, [None] * 6

    def _worker(idx: int) -> None:
        try:
            barrier.wait(timeout=5)
            with adapter._open_dashboard_db(db) as conn:
                time.sleep(0.015)
                row = conn.execute("SELECT current_setting('memory_limit'), current_setting('threads'), current_setting('temp_directory')").fetchone()
                results[idx] = (row[0], row[1], row[2], Path(str(row[2])).is_dir())
        except BaseException as exc:
            errs[idx] = exc

    threads = [threading.Thread(target=_worker, args=(i,), daemon=True) for i in range(6)]
    for t in threads: t.start()
    for t in threads:
        t.join(timeout=5)
        assert not t.is_alive()
    assert errs == [None] * 6 and max_active == 1
    assert all(
        r is not None
        and str(r[0]).endswith("MiB") and 240.0 <= float(str(r[0]).split()[0]) <= 256.0
        and int(r[1]) == 2
        and r[3] is True
        and Path(str(r[2])).name.startswith("dashboard-duckdb-spill-")
        and not Path(str(r[2])).resolve().is_relative_to(db.parent.resolve())
        and not Path(str(r[2])).exists()
        for r in results
    )
    assert [p.name for p in db.parent.iterdir()] == [db.name]

    with pytest.raises(RuntimeError, match="boom"):
        with adapter._open_dashboard_db(db) as conn:
            spill_on_err = Path(str(conn.execute("SELECT current_setting('temp_directory')").fetchone()[0]))
            assert spill_on_err.is_dir()
            raise RuntimeError("boom")
    assert not spill_on_err.resolve().is_relative_to(db.parent.resolve())
    assert json.loads((spill_on_err / ".managed-output.json").read_text(encoding="utf-8"))["state"] == "failed"
    assert [p.name for p in db.parent.iterdir()] == [db.name]
    with adapter._open_dashboard_db(db) as conn:
        assert conn.execute("SELECT 1").fetchone() == (1,)


def test_nere2380_daily_page_details_and_tearsheet_lru_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "daily_cache.duckdb"
    with duckdb.connect(str(db)) as conn:
        rows = [
            (fn, dt.date(2026, 12, d), "A0", 1, q, 0.05 * (i + 1) + 0.01 * d if q is None else None, 1.1, 0.01 * (q or 0) if q is not None else None)
            for i, fn in enumerate(("F1_syn_pool_a", "F2_syn_pool_a")) for d in range(1, 5) for q in (None, 1, 2)
        ]
        create_daily_legacy_results(conn, rows)
        conn.execute("CREATE TABLE monthly_pool_results (pool_type VARCHAR)")
        conn.execute("INSERT INTO monthly_pool_results VALUES ('syn_pool_a')")

    adapter._clear_snapshot_cache()
    db_opens, orig_open = 0, adapter._open_dashboard_db

    def _counting_open(p: str | Path):
        nonlocal db_opens
        db_opens += 1
        return orig_open(p)

    monkeypatch.setattr(adapter, "_open_dashboard_db", _counting_open)
    fs1 = adapter.build_factor_space_payload(db, {"pool": "syn_pool_a", "limit": 2, "offset": 0})
    assert db_opens > 0 and len(fs1["factors"]) == 2
    fs1_snap = (list(fs1["factors"][0]["sparkline"]), [dict(q) for q in fs1["factors"][0]["quick_quantiles"]])
    fs1["factors"][0]["sparkline"].append(999.0)
    fs1["factors"][0]["quick_quantiles"][0]["mean_return_pct"] = 999.0

    opens_before_fs2 = db_opens
    fs2 = adapter.build_factor_space_payload(db, {"pool": "syn_pool_a", "limit": 2, "offset": 0})
    assert db_opens == opens_before_fs2
    assert fs2["factors"][0]["sparkline"] == fs1_snap[0]
    assert fs2["factors"][0]["quick_quantiles"][0]["mean_return_pct"] == fs1_snap[1][0]["mean_return_pct"]

    ts1 = adapter.build_tearsheet_payload(db, "daily:F1_syn_pool_a", pool="syn_pool_a", rolling_window=2)
    opens_after_ts1 = db_opens
    assert opens_after_ts1 > opens_before_fs2
    orig_ic, orig_len = ts1["header"]["kpis"]["rank_ic"], len(ts1["ic_series"]["rolling_ic"])
    ts1["header"]["kpis"]["rank_ic"] = 999.0
    ts1["ic_series"]["rolling_ic"].append(999.0)

    ts2 = adapter.build_tearsheet_payload(db, "daily:F1_syn_pool_a", pool="syn_pool_a", rolling_window=2)
    assert db_opens == opens_after_ts1
    assert ts2["header"]["kpis"]["rank_ic"] == orig_ic and len(ts2["ic_series"]["rolling_ic"]) == orig_len

    ts_diff = adapter.build_tearsheet_payload(db, "daily:F1_syn_pool_a", pool="syn_pool_a", rolling_window=3)
    assert db_opens > opens_after_ts1 and ts_diff["ic_series"]["rolling_window"] == 3

    with duckdb.connect(str(db)) as conn:
        conn.execute("INSERT INTO factor_analysis_results VALUES ('F1_syn_pool_a', DATE '2026-12-05', 'A0', 1, NULL, 0.40, 1.1, NULL)")
    opens_before_inv = db_opens
    fs_inv = adapter.build_factor_space_payload(db, {"pool": "syn_pool_a", "limit": 2, "offset": 0})
    ts_inv = adapter.build_tearsheet_payload(db, "daily:F1_syn_pool_a", pool="syn_pool_a", rolling_window=2)
    assert db_opens > opens_before_inv and len(fs_inv["factors"][0]["sparkline"]) == 5 and len(ts_inv["ic_series"]["timestamps"]) == 5

    monkeypatch.setattr(adapter, "_TEARSHEET_CACHE_MAXSIZE", 2)
    adapter._clear_snapshot_cache()
    assert len(adapter._DAILY_PAGE_CACHE) == 0 and len(adapter._TEARSHEET_CACHE) == 0
    for rw in (2, 3, 4):
        adapter.build_tearsheet_payload(db, "daily:F1_syn_pool_a", pool="syn_pool_a", rolling_window=rw)
    assert len(adapter._TEARSHEET_CACHE) == 2 and {k[10] for k in adapter._TEARSHEET_CACHE} == {3, 4}
    adapter._clear_snapshot_cache()
    assert len(adapter._TEARSHEET_CACHE) == 0


def test_nere2380_factor_values_row_limit_and_oom_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import pyarrow as pa
    assert not hasattr(adapter, "_FACTOR_VALUES_MAX_ROWS")
    db = tmp_path / "fv_limit.duckdb"
    with duckdb.connect(str(db)) as conn:
        create_daily_legacy_results(
            conn,
            [(f"F{i}_syn_pool_a", dt.date(2026, 12, d), "S01", 1, None, 0.05 * (i + 1) + 0.01 * d, 1.0, 0.01)
             for i in (1, 2) for d in range(1, 21)],
        )
        fv_df = pd.DataFrame(
            [(dt.date(2026, 12, d), f"S{s:02d}", f"F{i}_syn_pool_a", float(d + s * (1 if i == 1 else 2)))
             for i in (1, 2) for d in range(1, 21) for s in range(1, 11)],
            columns=["date", "stock_code", "factor_name", "factor_value"],
        )
        conn.register("_fv_lim", fv_df)
        conn.execute("CREATE TABLE factor_values AS SELECT CAST(date AS DATE) AS date, stock_code, factor_name, factor_value FROM _fv_lim")
    adapter._clear_snapshot_cache()
    pay_ok = adapter.build_correlation_payload(db, {"pool": "syn_pool_a"}, known_pools=("syn_pool_a",))
    assert pay_ok["mode"] == "daily_cross_sectional_spearman" and pay_ok["degraded_reason"] is None

    adapter._clear_snapshot_cache()

    class _OomConn:
        def __init__(self, inner):
            self._inner = inner

        def execute(self, sql: str, *args, **kwargs):
            if "FROM factor_values" in sql and "GROUP BY" in sql:
                raise duckdb.OutOfMemoryException("simulated 256MB cap exceeded")
            return self._inner.execute(sql, *args, **kwargs)

    from contextlib import contextmanager
    orig_open = adapter._open_dashboard_db

    @contextmanager
    def _oom_open(p: str | Path):
        with orig_open(p) as conn:
            yield _OomConn(conn)

    with monkeypatch.context() as mp:
        mp.setattr(adapter, "_open_dashboard_db", _oom_open)
        pay_oom = adapter.build_correlation_payload(db, {"pool": "syn_pool_a"}, known_pools=("syn_pool_a",))
        assert pay_oom["mode"] == "cross_section_ic_spearman" and pay_oom["degraded_reason"]

    adapter._clear_snapshot_cache()
    monkeypatch.setattr(adapter, "_stream_arrow_into_accumulator", lambda *a: (_ for _ in ()).throw(pa.ArrowMemoryError("synthetic allocation failure")))
    pay_arrow = adapter.build_correlation_payload(db, {"pool": "syn_pool_a"}, known_pools=("syn_pool_a",))
    assert pay_arrow["mode"] == "cross_section_ic_spearman" and pay_arrow["degraded_reason"]


def test_nere2391_bar_multipool_on_demand_and_shared_factor_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "bar_multipool.duckdb"
    h_west_shared = "h_w_shared_" + "1" * 53
    h_west_only = "h_w_only_" + "2" * 55
    h_east_shared = "h_e_shared_" + "3" * 53
    h_east_other = "h_e_other_" + "4" * 54
    with duckdb.connect(str(db)) as conn:
        create_bar_evaluation_tables(conn)
        for hid, fid, pool_name, ic in (
            (h_west_shared, "shared", "west", 0.05),
            (h_west_only, "west_only", "west", 0.08),
            (h_east_shared, "shared", "east", 0.22),
            (h_east_other, "east_other", "east", 0.11),
        ):
            insert_run_row(conn, identity_hash=hid, factor_id=fid, slot_id="slot_m", config_hash=f"cfg_{hid[:8]}",
                           data_identity={"pool_name": pool_name})
            insert_split_metrics(conn, [{"identity_hash": hid, "row_index": 0, "split": "oos", "ic": ic,
                                         "n_observations": 30, "calibration_status": "calibrated_pass",
                                         "significance_interpretation_usable": True, "inference_adjusted_p_value": 0.02, "significant": True}])
            insert_ic_rows(conn, [{"identity_hash": hid, "row_index": 0, "mean_ic": ic, "std_ic": 0.02, "icir": ic / 0.02}])
            insert_quantile_rows(conn, [{"identity_hash": hid, "row_index": 0, "quantile": 1, "mean_return_pct": -0.01},
                                        {"identity_hash": hid, "row_index": 1, "quantile": 5, "mean_return_pct": 0.02}])
            insert_cross_section_rows(conn, identity_hash=hid, values=[ic + 0.002 * t for t in range(6)])

    adapter._clear_snapshot_cache()
    orig_fetch = adapter.fetch_grouped_evaluation_tables
    seen_hashes: list[list[str]] = []

    def _spy_fetch(conn, identity_hashes, *, table_names=None, include_portfolio_metrics=True):
        seen_hashes.append(list(identity_hashes))
        return orig_fetch(
            conn, identity_hashes, table_names=table_names,
            include_portfolio_metrics=include_portfolio_metrics,
        )

    monkeypatch.setattr(adapter, "fetch_grouped_evaluation_tables", _spy_fetch)

    n0 = len(seen_hashes)
    fs = adapter.build_factor_space_payload(db, {"pool": "east"})
    assert len(seen_hashes) == n0 + 1 and set(seen_hashes[n0]) == {h_east_shared, h_east_other}
    assert [f["id"] for f in fs["factors"]] == [h_east_shared, h_east_other]
    assert fs["factors"][0]["display_name"] == "shared" and fs["factors"][0]["pool"] == "east"

    n1 = len(seen_hashes)
    corr = adapter.build_correlation_payload(db, {"pool": "east"})
    assert len(seen_hashes) == n1 + 1 and set(seen_hashes[n1]) == {h_east_shared, h_east_other}
    assert set(corr["factor_ids"]) == {h_east_shared, h_east_other}

    n2 = len(seen_hashes)
    ts = adapter.build_tearsheet_payload(db, "shared", pool="east")
    assert len(seen_hashes) == n2 + 1 and seen_hashes[n2] == [h_east_shared]
    assert ts["header"]["id"] == h_east_shared and ts["header"]["kpis"]["rank_ic"] == pytest.approx(0.22)

    n3 = len(seen_hashes)
    cmp_pay = adapter.build_compare_payload(db, ["shared"], pool="east")
    assert len(seen_hashes) == n3 + 1 and seen_hashes[n3] == [h_east_shared]
    assert len(cmp_pay["factors"]) == 1 and cmp_pay["factors"][0]["id"] == h_east_shared
    assert all(h_west_shared not in batch and h_west_only not in batch for batch in seen_hashes)

    before_count = len(seen_hashes)
    for bad_fn in (
        lambda: adapter.build_tearsheet_payload(db, h_west_shared, pool="east"),
        lambda: adapter.build_compare_payload(db, [h_west_shared], pool="east"),
        lambda: adapter.build_tearsheet_payload(db, "west_only", pool="east"),
    ):
        with pytest.raises(adapter.DashboardValidationError) as exc_info:
            bad_fn()
        assert exc_info.value.error_code == "pool_mismatch"
    with pytest.raises(adapter.DashboardLookupError) as lookup_exc:
        adapter.build_tearsheet_payload(db, "nonexistent_factor", pool="east")
    assert lookup_exc.value.error_code == "unknown_factor"
    assert len(seen_hashes) == before_count


@pytest.mark.parametrize("new_pool", ["east", "west"])
def test_nere2391_mixed_schema_cache_parity(tmp_path: Path, new_pool: str) -> None:
    db = tmp_path / "mixed.duckdb"
    with duckdb.connect(str(db)) as c:
        create_bar_evaluation_tables(c)
        for h, ver, pool in (
            ("legacy", "bar_evaluation.v1", "east"),
            ("new", "bar_evaluation.v2", new_pool),
        ):
            insert_run_row(c, identity_hash=h, factor_id=h, slot_id="s",
                           config_hash=h, result_schema_version=ver,
                           has_split=h == "new", data_identity={"pool_name": pool})
            insert_ic_rows(c, [{"identity_hash": h, "row_index": 0,
                               "mean_ic": 0.05, "std_ic": 0.02}])
        insert_split_metrics(c, [{"identity_hash": "new", "row_index": 0,
                                  "split": "oos", "ic": 0.2}])
    adapter._clear_snapshot_cache()
    cold = adapter.build_tearsheet_payload(db, "legacy", pool="east")
    adapter._clear_snapshot_cache()
    fs = adapter.build_factor_space_payload(db, {"pool": "east"})
    warm = adapter.build_tearsheet_payload(db, "legacy", pool="east")
    assert cold == warm
    assert cold["header"]["data_source"] == fs["context_options"]["data_source_mode"] == "bar_evaluation_v2"


def test_nere2391_sort_inf_adj_p_respects_significance_usable(tmp_path: Path) -> None:
    db = tmp_path / "sort_inf_p.duckdb"
    h_unusable = "h_unusable_" + "a" * 53
    h_usable = "h_usable_" + "b" * 55
    h_usable_none = "h_usablenone_" + "c" * 51
    with duckdb.connect(str(db)) as conn:
        create_bar_evaluation_tables(conn)
        for hid, fid, usable, inf_p, adj_p, p_val in (
            (h_unusable, "fac_unusable", False, 0.001, 0.001, 0.001),
            (h_usable, "fac_usable", True, 0.05, 0.04, 0.02),
            (h_usable_none, "fac_usable_none", True, None, 0.0005, 0.0005),
        ):
            insert_run_row(conn, identity_hash=hid, factor_id=fid, slot_id="slot_s", config_hash=f"cfg_{fid}",
                           data_identity={"pool_name": "pool_a"})
            insert_split_metrics(conn, [{"identity_hash": hid, "row_index": 0, "split": "oos", "ic": 0.1,
                                         "n_observations": 50, "calibration_status": "calibrated_pass" if usable else "uncalibrated",
                                         "significance_interpretation_usable": usable, "p_value": p_val,
                                         "adjusted_p_value": adj_p, "inference_adjusted_p_value": inf_p, "significant": usable}])

    adapter._clear_snapshot_cache()
    p1 = adapter.build_factor_space_payload(db, {"pool": "pool_a", "sort_by": "inf_adj_p", "sort_dir": "asc", "limit": 1, "offset": 0})
    p2 = adapter.build_factor_space_payload(db, {"pool": "pool_a", "sort_by": "inf_adj_p", "sort_dir": "asc", "limit": 1, "offset": 1})
    p3 = adapter.build_factor_space_payload(db, {"pool": "pool_a", "sort_by": "inf_adj_p", "sort_dir": "asc", "limit": 1, "offset": 2})
    assert p1["factors"][0]["id"] == h_usable
    assert {p2["factors"][0]["id"], p3["factors"][0]["id"]} == {h_unusable, h_usable_none}
    desc_all = adapter.build_factor_space_payload(db, {"pool": "pool_a", "sort_by": "inf_adj_p", "sort_dir": "desc", "limit": 10, "offset": 0})
    assert desc_all["factors"][0]["id"] == h_usable


def test_nere2437_c1_c2_c3_c4_daily_spearman_invariants() -> None:
    from scipy.stats import spearmanr

    # C1: Level drift y = x + 100*t -> daily CS == 1.0, pooled < 1.0.
    bx = np.arange(12, dtype=np.float64)
    c1 = [np.column_stack([bx, bx + 100.0 * t]) for t in range(25)]
    c1_corr, c1_ov = da.compute_daily_cross_sectional_spearman(c1)
    assert c1_corr[0, 1] == pytest.approx(1.0, abs=1e-12) and c1_ov[0, 1] == 25 and da.compute_spearman_matrix(np.vstack(c1))[0][0, 1] < 0.5

    # C2: 20 valid days (>=10 common) + 5 low-overlap days (<10 common, rho=-1) -> skipped, mean == 1.0.
    c2 = [np.column_stack([np.arange(12.0), np.arange(12.0)]) for _ in range(20)]
    for _ in range(5):
        low = np.full((12, 2), np.nan)
        low[:6, 0], low[:6, 1] = np.arange(6.0), -np.arange(6.0)
        c2.append(low)
    c2_corr, c2_ov = da.compute_daily_cross_sectional_spearman(c2)
    assert c2_corr[0, 1] == pytest.approx(1.0, abs=1e-12) and c2_ov[0, 1] == 20

    # C3 (I1 + no cross-day fill): Streaming prefix snapshots stay identical under full vs future-mutated streams.
    x = np.arange(10.0)
    a, b, c = np.column_stack([x, x]), np.column_stack([x, -x]), np.column_stack([x, -x])
    b[-1, 1] = np.nan
    def _hist(seq):
        acc = da.DailyCrossSectionalSpearmanAccumulator(2, min_valid_periods=1)
        out = []
        for p in seq:
            acc.add_cross_section(p)
            r, n = acc.finalize()
            out.append((float(r[0, 1]), int(n[0, 1])))
        return out
    prefix, full, mutated = _hist([a, b]), _hist([a, b, c]), _hist([a, b, np.column_stack([x * 1e6, np.full(10, np.nan)])])
    assert prefix == full[:2] == mutated[:2] == [(1.0, 1), (1.0, 1)]
    assert full[-1] == (0.0, 2) and mutated[-1] == (1.0, 1)
    # Intra-day <10 entities not filled from adjacent days.
    p_miss = [np.column_stack([x, x]) for _ in range(21)]
    p_miss[8][5:, 1] = np.nan
    _, ov_miss = da.compute_daily_cross_sectional_spearman(p_miss, min_valid_periods=15)
    assert ov_miss[1, 1] == 20 and ov_miss[0, 1] == 20

    # C4 (I4 + ties + differential parity vs naive per-day scipy.stats.spearmanr).
    rng4 = np.random.default_rng(2026)
    c4 = []
    for d in range(26):
        m = np.round(rng4.normal(size=(16, 4)), 1)
        if 4 <= d <= 9: m[0:3, 0] = np.nan
        if d % 2 == 0: m[2:5, 1] = np.nan
        if d % 4 == 1: m[1:6, 3] = np.nan
        c4.append(m)
    got_c, got_ov = da.compute_daily_cross_sectional_spearman(c4)
    o_sum, o_ov = np.zeros((4, 4)), np.zeros((4, 4), dtype=np.int64)
    for m in c4:
        fin = np.isfinite(m)
        for i in range(4):
            if fin[:, i].sum() >= 10: o_ov[i, i] += 1
            for j in range(i + 1, 4):
                mk = fin[:, i] & fin[:, j]
                if int(mk.sum()) >= 10 and np.ptp(m[mk, i]) > 0 and np.ptp(m[mk, j]) > 0:
                    rho = float(spearmanr(m[mk, i], m[mk, j]).statistic)
                    o_sum[i, j] += rho; o_sum[j, i] += rho
                    o_ov[i, j] += 1; o_ov[j, i] += 1
    o_c = np.full((4, 4), np.nan)
    np.fill_diagonal(o_c, 1.0)
    mask_v = o_ov >= 20
    np.fill_diagonal(mask_v, False)
    o_c[mask_v] = o_sum[mask_v] / o_ov[mask_v]
    np.testing.assert_array_equal(got_ov, o_ov)
    np.testing.assert_allclose(got_c, o_c, atol=1e-12, rtol=0.0, equal_nan=True)


@pytest.mark.parametrize("scale", [0.01, 3.7, 100.0])
def test_nere2437_c5_i7_daily_scale_and_shift_invariance(scale: float) -> None:
    rng = np.random.default_rng(77)
    panels, scaled = [], []
    for t in range(25):
        mat = np.round(rng.normal(size=(14, 4)), 2)
        if t % 5 == 0: mat[0:2, 1] = np.nan
        panels.append(mat)
        s_mat = mat.copy()
        for f in range(4):
            s_mat[:, f] = s_mat[:, f] * (scale * (1.0 + 0.25 * f + 0.03 * t)) + ((t - 10) * 40.0 - 13.0 * f)
        scaled.append(s_mat)
    fids = ["f0", "f1", "f2", "f3"]
    c0, ov0 = da.compute_daily_cross_sectional_spearman(panels)
    c1, ov1 = da.compute_daily_cross_sectional_spearman(scaled)
    np.testing.assert_allclose(c0, c1, atol=1e-12, rtol=0.0, equal_nan=True)
    cl0 = da.compute_hierarchical_clustering(c0, fids, factor_ids=fids, overlaps=ov0)
    cl1 = da.compute_hierarchical_clustering(c1, fids, factor_ids=fids, overlaps=ov1)
    assert cl0["leaves"] == cl1["leaves"] and cl0["cluster_ids"] == cl1["cluster_ids"]
    p0, _ = da.compute_pca_2d(c0, fids, basis_mode="daily_cross_sectional_spearman", cluster_ids=cl0["cluster_ids"], overlaps=ov0)
    p1, _ = da.compute_pca_2d(c1, fids, basis_mode="daily_cross_sectional_spearman", cluster_ids=cl1["cluster_ids"], overlaps=ov1)
    for a, b in zip(p0, p1):
        assert a["cluster_id"] == b["cluster_id"] and a["x"] == pytest.approx(b["x"], abs=1e-12) and a["y"] == pytest.approx(b["y"], abs=1e-12)


@pytest.mark.slow
def test_nere2437_c6_dual_path_parity_and_schema_variants(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    n_days, n_ent, fids = 25, 12, ["fa", "fb", "fc"]
    dates = [dt.date(2026, 11, 1) + dt.timedelta(days=d) for d in range(n_days)]
    cal = SessionCalendar("XNYS", "2026-11-01", "2026-12-15", rth_reference_calendar="XNYS")
    ts_list = pd.to_datetime(BarSchedule(cal, "1d", view="RTH", bucket_strategy="session").grid().iloc[:n_days]["timestamp_utc"], utc=True).to_numpy()
    entities = [f"E{i:02d}" for i in range(n_ent)]
    panel = np.round(rng.normal(size=(n_days, n_ent, 3)), 2)
    for d in range(0, n_days, 4): panel[d, 0:2, 1] = np.nan

    db_fv_daily, db_fv_bar = tmp_path / "fv_daily.duckdb", tmp_path / "fv_bar.duckdb"
    db_mfv, db_sidecar = tmp_path / "mfv_table.duckdb", tmp_path / "mfv_sidecar.duckdb"
    with duckdb.connect(str(db_fv_daily)) as conn:
        create_daily_legacy_results(conn, [(fn, dates[d], "E00", 1, None, 0.05 * (i + 1), 1.0, 0.01) for i, fn in enumerate(fids) for d in range(n_days)])
        create_factor_values(conn, [(dates[d], entities[s], fn, float(panel[d, s, i])) for d in range(n_days) for s in range(n_ent) for i, fn in enumerate(fids) if np.isfinite(panel[d, s, i])])
    with duckdb.connect(str(db_fv_bar)) as conn:
        create_bar_evaluation_tables(conn)
        bar_df = pd.DataFrame([(pd.Timestamp(ts_list[d]).tz_convert("UTC") if pd.Timestamp(ts_list[d]).tzinfo else pd.Timestamp(ts_list[d], tz="UTC"), entities[s], fn, "1d", float(panel[d, s, i])) for d in range(n_days) for s in range(n_ent) for i, fn in enumerate(fids) if np.isfinite(panel[d, s, i])], columns=["timestamp_utc", "instrument_id", "factor_id", "frequency", "factor_value"])
        conn.register("_bar_df", bar_df)
        conn.execute("CREATE TABLE factor_values AS SELECT * FROM _bar_df")
        for i, fn in enumerate(fids):
            hid = f"bar_{fn}_" + str(i) * 57
            insert_run_row(conn, identity_hash=hid, factor_id=fn, frequency="1d", slot_id="slot_1", has_split=False, data_identity={"pool_name": "p1"})
            insert_ic_rows(conn, [{"identity_hash": hid, "row_index": 0, "frequency": "1d", "mean_ic": 0.05 * (i + 1), "std_ic": 0.02}])

    store = MarketFactorValueStore.beside_results_database(db_sidecar)
    with duckdb.connect(str(db_mfv)) as c_mfv, duckdb.connect(str(db_sidecar)) as c_sc:
        create_bar_evaluation_tables(c_mfv); create_bar_evaluation_tables(c_sc)
        c_mfv.execute("CREATE TABLE market_factor_values (factor_id VARCHAR, factor_identity_hash VARCHAR, frequency VARCHAR, slot_id VARCHAR, slot_config_hash VARCHAR, session_view VARCHAR, instrument_id VARCHAR, timestamp_utc TIMESTAMPTZ, factor_value DOUBLE, created_at TIMESTAMPTZ)")
        for i, fn in enumerate(fids):
            sch = str(i + 1) * 64
            fhash, payload = compute_factor_identity_hash(factor_id=fn, factor_class="tests.Synth", source_sha256="a" * 64, params={"i": i}, frequency="1d", session_view="RTH", analysis_mode="cross_sectional", bucket_strategy="session", calendar_hash=cal.calendar_hash, source_build_id="b1", slot_id="slot_1", slot_config_hash=sch, adjustment_policy="none", slot_data_fingerprint="f" * 64, code_version="v1")
            id_rec = build_identity_record(factor_identity_hash=fhash, payload=payload, code_version_source="explicit", created_at="2026-11-01T00:00:00Z")
            rows_df = pd.DataFrame([{"factor_id": fn, "factor_identity_hash": fhash, "frequency": "1d", "session_view": "RTH", "instrument_id": entities[s], "timestamp_utc": pd.Timestamp(ts_list[d]), "session_id": pd.Timestamp(ts_list[d]).strftime("%Y-%m-%d"), "factor_value": float(panel[d, s, i]), "source_build_id": "b1", "calendar_hash": cal.calendar_hash, "code_version": "v1", "created_at": pd.Timestamp("2026-11-01T00:00:00Z"), "batch_id": f"b_{fn}"} for d in range(n_days) for s in range(n_ent) if np.isfinite(panel[d, s, i])])
            store.append_factor_values(rows_df, identity_record=id_rec, calendar=cal)
            mfv_ins = rows_df.assign(slot_id="slot_1", slot_config_hash=sch)[["factor_id", "factor_identity_hash", "frequency", "slot_id", "slot_config_hash", "session_view", "instrument_id", "timestamp_utc", "factor_value", "created_at"]]
            c_mfv.register("_mfv_df", mfv_ins)
            c_mfv.execute("INSERT INTO market_factor_values SELECT * FROM _mfv_df")
            hid = f"mfv_{fn}_" + str(i) * 57
            for conn in (c_mfv, c_sc):
                insert_run_row(conn, identity_hash=hid, factor_id=fn, frequency="1d", slot_id="slot_1", has_split=False, data_identity={"factor_identity_hash": fhash, "pool_name": "p1"})
                insert_ic_rows(conn, [{"identity_hash": hid, "row_index": 0, "frequency": "1d", "mean_ic": 0.05 * (i + 1), "std_ic": 0.02}])

    adapter._clear_snapshot_cache()
    pays = [adapter.build_correlation_payload(p) for p in (db_fv_daily, db_fv_bar, db_mfv, db_sidecar)]
    canon = lambda pay: (idx := np.argsort(pay["labels"]), [pay["labels"][k] for k in idx], np.asarray(pay["matrix"])[np.ix_(idx, idx)], np.asarray(pay["overlap_counts"])[np.ix_(idx, idx)], {frozenset(lbl for lbl, c in zip(pay["labels"], pay["cluster_ids"]) if c == cid) for cid in set(pay["cluster_ids"])})[1:]
    base = canon(pays[0])
    for pay in pays:
        assert pay["mode"] == "daily_cross_sectional_spearman" and pay["degraded_reason"] is None
        assert pay["methodology"] == {"min_common_entities": 10, "min_valid_periods": 20, "aggregation": "equal_weight_mean_daily_spearman"}
        cur = canon(pay)
        assert cur[0] == base[0] and cur[3] == base[3]
        np.testing.assert_allclose(cur[1], base[1], atol=1e-12, rtol=0.0)
        np.testing.assert_array_equal(cur[2], base[2])
    assert pays[2]["cluster_ids"] == pays[3]["cluster_ids"] == pays[1]["cluster_ids"]


def test_nere2437_c7_single_methodology_exclusion(tmp_path: Path) -> None:
    rng, db_ex = np.random.default_rng(123), tmp_path / "c7_ex.duckdb"
    with duckdb.connect(str(db_ex)) as conn:
        conn.register("_ic_ex", pd.DataFrame([(f"f{i}", dt.date(2026, 12, d), "S00", 1, None, 0.05 * (i + 1) + 0.01 * d, 1.0, 0.01) for i in range(4) for d in range(1, 26)], columns=["factor_name", "date", "code", "period", "quantile", "ic", "ir", "return"]))
        conn.execute("CREATE TABLE factor_analysis_results AS SELECT factor_name, CAST(date AS DATE) AS date, code, period, CAST(quantile AS INTEGER) AS quantile, ic, ir, \"return\" FROM _ic_ex")
        conn.register("_fv_df", pd.DataFrame([(dt.date(2026, 12, d), f"S{s:02d}", f"f{i}", float(rng.normal())) for i in range(3) for d in range(1, 26) for s in range(12)], columns=["date", "stock_code", "factor_name", "factor_value"]))
        conn.execute("CREATE TABLE factor_values AS SELECT CAST(date AS DATE) AS date, stock_code, factor_name, factor_value FROM _fv_df")
    adapter._clear_snapshot_cache()
    pay = adapter.build_correlation_payload(db_ex)
    expected_excl = [{"id": "daily:f3", "display_name": "f3", "reason": "missing_factor_values", "missing_pairs": 3}]
    assert pay["mode"] == "daily_cross_sectional_spearman" and pay["degraded_reason"] is None
    assert len(pay["factor_ids"]) == len(pay["matrix"]) == len(pay["cluster_ids"]) == 3 and "daily:f3" not in pay["factor_ids"]
    assert pay["excluded_factors"] == expected_excl and pay["pca_meta"]["excluded_factors"] == expected_excl and pay["pca_points"]["daily:f3"] == {"x": None, "y": None, "cluster_id": None}
    cmp_pay = adapter.build_compare_payload(db_ex, ["daily:f0", "daily:f1", "daily:f3"])["pairwise_correlation"]
    assert cmp_pay["mode"] == "daily_cross_sectional_spearman" and cmp_pay["excluded_factors"][0]["id"] == "daily:f3"


@pytest.mark.parametrize("f1_days", [0, 19])
def test_nere2437_c7_full_ic_degradation(tmp_path: Path, f1_days: int) -> None:
    db_one = tmp_path / f"c7_one_{f1_days}.duckdb"
    with duckdb.connect(str(db_one)) as conn:
        conn.register("_ic_one", pd.DataFrame([(f"f{i}", dt.date(2026, 12, d), "S00", 1, None, 0.04 * (i + 1) + 0.01 * d, 1.0, 0.01) for i in range(3) for d in range(1, 26)], columns=["factor_name", "date", "code", "period", "quantile", "ic", "ir", "return"]))
        conn.execute("CREATE TABLE factor_analysis_results AS SELECT factor_name, CAST(date AS DATE) AS date, code, period, CAST(quantile AS INTEGER) AS quantile, ic, ir, \"return\" FROM _ic_one")
        rows = [(dt.date(2026, 12, d), f"S{s:02d}", "f0", float(s + d)) for d in range(1, 26) for s in range(12)] + [(dt.date(2026, 12, d), f"S{s:02d}", "f1", float(-s)) for d in range(1, f1_days + 1) for s in range(12)]
        conn.register("_fv_one", pd.DataFrame(rows, columns=["date", "stock_code", "factor_name", "factor_value"]))
        conn.execute("CREATE TABLE factor_values AS SELECT CAST(date AS DATE) AS date, stock_code, factor_name, factor_value FROM _fv_one")
    adapter._clear_snapshot_cache()
    pay_deg = adapter.build_correlation_payload(db_one)
    assert pay_deg["mode"] == "cross_section_ic_spearman" and pay_deg["degraded_reason"] and len(pay_deg["factor_ids"]) == 3
    np.testing.assert_allclose(np.asarray(pay_deg["matrix"], dtype=np.float64)[~np.eye(3, dtype=bool)], 1.0, atol=1e-12)


@pytest.mark.parametrize("n_days,val_expr,where_sql,run_pairs,expect_ok", [
    (20, "1.0::DOUBLE", "", [("r1", "a"), ("r2", "a"), ("r3", "b")], False),
    (19, "CAST(i AS DOUBLE)", "", [("r1", "a"), ("r2", "a"), ("r3", "b")], False),
    (40, "CAST(i AS DOUBLE)", "WHERE (f='a' AND d<20) OR (f='b' AND d>=20)", [("r1", "a"), ("r2", "a"), ("r3", "b")], True),
    (20, "CAST(i AS DOUBLE)", "WHERE f='a'", [("r1", "a"), ("r2", "a")], True),
    (19, "CAST(i AS DOUBLE)", "WHERE f='a'", [("r1", "a"), ("r2", "a")], False),
    (20, "1.0::DOUBLE", "WHERE f='a'", [("r1", "a"), ("r2", "a")], False),
])
def test_nere2437_b1_same_target_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n_days: int, val_expr: str, where_sql: str,
    run_pairs: list[tuple[str, str]], expect_ok: bool,
) -> None:
    from contextlib import nullcontext
    with duckdb.connect() as c:
        c.execute(f"CREATE TABLE market_factor_values AS SELECT f AS factor_id, f AS factor_identity_hash, '1d' AS frequency, CAST(i AS VARCHAR) AS instrument_id, TIMESTAMP '2026-01-01' + d * INTERVAL '1 day' AS timestamp_utc, {val_expr} AS factor_value FROM (VALUES ('a'),('b')) v(f), range({n_days}) t(d), range(10) e(i) {where_sql}")
        monkeypatch.setattr(adapter, "_open_dashboard_db", lambda _: nullcontext(c))
        fs = [dict(id=r, factor_id=f, frequency="1d", display_name=r) for r, f in run_pairs]
        snap = dict(db_path=tmp_path / "x.duckdb", tables={"market_factor_values"}, runs=[dict(identity_hash=f["id"], data_identity={"factor_identity_hash": f["factor_id"]}) for f in fs])
        core, reason = adapter._compute_daily_factor_values_correlation(snap, fs)
        if expect_ok:
            assert core is not None and not reason and core["mode"] == "daily_cross_sectional_spearman"
            assert core["factor_ids"] == ["r1", "r2"] and core["corr_matrix"][0, 1] == 1.0 and core["overlaps"][0, 1] == 20
        else:
            assert core is None and reason


def test_nere2437_c8_dedup_zero_variance_and_streaming_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def pick_tie(order):
        with duckdb.connect() as c:
            c.execute("CREATE TABLE fv(date DATE, stock_code VARCHAR, factor_name VARCHAR, factor_value DOUBLE, created_at TIMESTAMP)")
            c.executemany("INSERT INTO fv VALUES ('2026-01-01','s0','f0',?,'2026-01-02')", [(v,) for v in order])
            c.execute("INSERT INTO fv VALUES ('2026-01-01','s0','f0',999,'2026-01-01')")
            return c.execute(adapter._build_streaming_corr_sql(source_sql="fv", time_col="date", time_expr="epoch_ns(CAST(fv.date AS TIMESTAMP))", entity_col="stock_code", factor_col="factor_name", has_created_at=True, n_targets=1), ["f0"]).fetchone()[3]
    assert pick_tie([1.0, 99.0]) == pick_tie([99.0, 1.0]) == 99.0

    db_c8 = tmp_path / "c8.duckdb"
    with duckdb.connect(str(db_c8)) as conn:
        create_daily_legacy_results(conn, [(fn, dt.date(2026, 12, d), "S00", 1, None, 0.1 if fn == "f0" else 0.2, 1.0, 0.01) for fn in ("f0", "f1") for d in range(1, 26)])
        rows = []
        for d in range(1, 26):
            for s in range(12):
                val = 1.0 if d <= 3 else float(s + 1)
                if d == 10 and s == 0:
                    rows.extend([(dt.date(2026, 12, d), "S00", "f0", 999.0, dt.datetime(2026, 12, 1, 9, 0)), (dt.date(2026, 12, d), "S00", "f0", val, dt.datetime(2026, 12, 2, 9, 0))])
                elif d == 11 and s == 5:
                    rows.extend([(dt.date(2026, 12, d), "S05", "f0", val - 100.0, None), (dt.date(2026, 12, d), "S05", "f0", val, None)])
                else:
                    rows.append((dt.date(2026, 12, d), f"S{s:02d}", "f0", val, dt.datetime(2026, 12, 1, 9, 0)))
                rows.append((dt.date(2026, 12, d), f"S{s:02d}", "f1", float(s + 10), dt.datetime(2026, 12, 1, 9, 0)))
        conn.register("_fv_df", pd.DataFrame(rows, columns=["date", "stock_code", "factor_name", "factor_value", "created_at"]))
        conn.execute("CREATE TABLE factor_values AS SELECT CAST(date AS DATE) AS date, stock_code, factor_name, factor_value, created_at FROM _fv_df")
    adapter._clear_snapshot_cache()
    full_pay = adapter.build_correlation_payload(db_c8)
    assert full_pay["mode"] == "daily_cross_sectional_spearman" and full_pay["overlap_counts"][0][1] == 22 and full_pay["matrix"][0][1] == pytest.approx(1.0, abs=1e-12)
    adapter._clear_snapshot_cache()
    monkeypatch.setattr(adapter, "_CORR_ARROW_BATCH_SIZE", 7)
    split_pay = adapter.build_correlation_payload(db_c8)
    assert split_pay["overlap_counts"] == full_pay["overlap_counts"]
    np.testing.assert_allclose(split_pay["matrix"], full_pay["matrix"], atol=1e-12, rtol=0.0)


def test_nere2457_cb1_cow_daily_correlation(tmp_path: Path) -> None:
    rng = np.random.default_rng(2457)
    db = tmp_path / "cb1_cow.duckdb"
    with duckdb.connect(str(db)) as conn:
        conn.register("_ic_cb1", pd.DataFrame(
            [(fn, dt.date(2026, 12, d), "S00", 1, None, 0.05 * (i + 1) + 0.005 * d, 1.0, 0.01) for i, fn in enumerate(("f0", "f1")) for d in range(1, 26)],
            columns=["factor_name", "date", "code", "period", "quantile", "ic", "ir", "return"],
        ))
        conn.execute('CREATE TABLE factor_analysis_results AS SELECT factor_name, CAST(date AS DATE) AS date, code, CAST(period AS INTEGER) AS period, CAST(quantile AS INTEGER) AS quantile, ic, ir, "return" FROM _ic_cb1')
        conn.register("_fv_cb1", pd.DataFrame(
            [(dt.date(2026, 12, d), f"S{s:02d}", fn, float(rng.normal())) for fn in ("f0", "f1") for d in range(1, 26) for s in range(12)],
            columns=["date", "stock_code", "factor_name", "factor_value"],
        ))
        conn.execute("CREATE TABLE factor_values AS SELECT CAST(date AS DATE) AS date, stock_code, factor_name, factor_value FROM _fv_cb1")
    pays = []
    for cow in (False, True):
        adapter._clear_snapshot_cache()
        with pd.option_context("mode.copy_on_write", cow):
            pays.append(adapter.build_correlation_payload(db))
    for p in pays:
        assert p["mode"] == "daily_cross_sectional_spearman" and p["degraded_reason"] is None
    assert pays[0]["labels"] == pays[1]["labels"] and pays[0]["overlap_counts"] == pays[1]["overlap_counts"]
    np.testing.assert_allclose(pays[0]["matrix"], pays[1]["matrix"], atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("has_created_at", [False, True])
def test_nere2457_cb2_varchar_utc_normalization(tmp_path: Path, has_created_at: bool) -> None:
    rng = np.random.default_rng(24572)
    db_z, db_mixed = tmp_path / f"cb2_z_{int(has_created_at)}.duckdb", tmp_path / f"cb2_mix_{int(has_created_at)}.duckdb"
    panel = rng.normal(size=(20, 12, 2))
    ca_col = ", created_at TIMESTAMPTZ" if has_created_at else ""
    t_old, t_new = pd.Timestamp("2026-12-01T00:00:00Z"), pd.Timestamp("2026-12-02T00:00:00Z")

    for db_p, mixed in ((db_z, False), (db_mixed, True)):
        with duckdb.connect(str(db_p)) as conn:
            create_bar_evaluation_tables(conn)
            conn.execute(
                "CREATE TABLE market_factor_values (factor_id VARCHAR, factor_identity_hash VARCHAR, frequency VARCHAR, "
                f"slot_id VARCHAR, slot_config_hash VARCHAR, session_view VARCHAR, instrument_id VARCHAR, timestamp_utc VARCHAR, factor_value DOUBLE{ca_col})"
            )
            rows = []
            for i, fid in enumerate(("fa", "fb")):
                hid = f"h_{fid}_" + str(i) * 58
                insert_run_row(conn, identity_hash=hid, factor_id=fid, frequency="1d", slot_id="slot1", has_split=False, data_identity={"factor_identity_hash": fid, "pool_name": "p1"})
                insert_ic_rows(conn, [{"identity_hash": hid, "row_index": 0, "frequency": "1d", "mean_ic": 0.08 / (i + 1), "std_ic": 0.02}])
                for d in range(20):
                    base = pd.Timestamp("2026-11-01T00:00:00Z") + pd.Timedelta(days=d)
                    ts_z = base.strftime("%Y-%m-%dT%H:%M:%SZ")
                    ts_str = (
                        ((base + pd.Timedelta(hours=14)).strftime("%Y-%m-%dT%H:%M:%S+14:00") if i == 0 else (base - pd.Timedelta(hours=12)).strftime("%Y-%m-%dT%H:%M:%S-12:00"))
                        if mixed else ts_z
                    )
                    for s in range(12):
                        val = float(panel[d, s, i])
                        if has_created_at:
                            rows.append((fid, fid, "1d", "slot1", "sch1", "RTH", f"E{s:02d}", ts_str, val, t_new))
                            if mixed and i == 0 and s == 0:
                                rows.append((fid, fid, "1d", "slot1", "sch1", "RTH", f"E{s:02d}", ts_z, val + 999.0, t_old))
                        else:
                            rows.append((fid, fid, "1d", "slot1", "sch1", "RTH", f"E{s:02d}", ts_str, val))
            cols = ["factor_id", "factor_identity_hash", "frequency", "slot_id", "slot_config_hash", "session_view", "instrument_id", "timestamp_utc", "factor_value"] + (["created_at"] if has_created_at else [])
            conn.register("_mfv_cb2", pd.DataFrame(rows, columns=cols))
            conn.execute("INSERT INTO market_factor_values SELECT * FROM _mfv_cb2")

    adapter._clear_snapshot_cache()
    pz, pm = adapter.build_correlation_payload(db_z), adapter.build_correlation_payload(db_mixed)
    for pay in (pz, pm):
        assert pay["mode"] == "daily_cross_sectional_spearman" and pay["degraded_reason"] is None
        assert pay["overlap_counts"] == [[20, 20], [20, 20]]
    assert pz["labels"] == pm["labels"]
    np.testing.assert_allclose(pz["matrix"], pm["matrix"], atol=1e-12, rtol=0.0)


def test_nere2457_excluded_factors_merge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "ex_merge.duckdb"
    with duckdb.connect(str(db)) as conn:
        create_daily_legacy_results(conn, [(f"f{i}", dt.date(2026, 12, d), "S00", 1, None, 0.05 * (i + 1), 1.0, 0.01) for i in range(4) for d in range(1, 5)])
    core_ex = [{"id": "daily:f3", "display_name": "f3", "reason": "missing_factor_values", "missing_pairs": 3}]
    c_mat = np.array([[1.0, 0.6, np.nan], [0.6, 1.0, np.nan], [np.nan, np.nan, 1.0]])
    ov = np.full((3, 3), 20, dtype=np.int64)
    monkeypatch.setattr(adapter, "_compute_correlation_core", lambda snap, factors: {
        "mode": "daily_cross_sectional_spearman", "degraded_reason": None, "corr_matrix": c_mat, "overlaps": ov,
        "factor_ids": ["daily:f0", "daily:f1", "daily:f2"], "labels": ["f0", "f1", "f2"], "excluded_factors": core_ex, "methodology": None,
    })
    adapter._clear_snapshot_cache()
    pay = adapter.build_correlation_payload(db)
    assert [e["id"] for e in pay["excluded_factors"]] == ["daily:f3", "daily:f2"]
    assert pay["pca_meta"]["excluded_factors"] == pay["excluded_factors"]


@pytest.mark.parametrize(
    ("ic_rows", "summary", "exp_scopes", "exp_counts", "exp_reasons"),
    [
        pytest.param(
            [
                {"frequency": "1d", "horizon_bars": 5, "scope": "overall", "total_count": 100, "valid_count": 90, "excluded_count": 10, "exclusion_counts": {"factor_missing": 10}},
                {"frequency": "1d", "horizon_bars": 5, "scope": "multi_instrument_summary", "total_count": 100, "valid_count": 90, "excluded_count": 10, "exclusion_counts": {"factor_missing": 10}},
                {"frequency": "1d", "horizon_bars": 5, "scope": "per_instrument", "instrument_id": "A", "total_count": 50, "valid_count": 45, "excluded_count": 5, "exclusion_counts": {"factor_missing": 5}},
            ],
            {"total_count": 999, "valid_count": 999, "excluded_count": 0},
            ["overall"],
            (100, 90, 10),
            {"factor_missing": 10},
            id="dedup_overall_over_multi_and_per_inst",
        ),
        pytest.param(
            [
                {"frequency": "1d", "horizon_bars": 5, "scope": "overall", "total_count": None, "valid_count": None, "excluded_count": None, "exclusion_counts": {}},
                {"frequency": "1d", "horizon_bars": 5, "scope": "multi_instrument_summary", "total_count": 100, "valid_count": 90, "excluded_count": 10, "exclusion_counts": {"factor_missing": 10}},
            ],
            {"total_count": 999},
            ["multi_instrument_summary"],
            (100, 90, 10),
            {"factor_missing": 10},
            id="empty_overall_falls_back_to_multi",
        ),
        pytest.param(
            [
                {"frequency": "1d", "horizon_bars": 1, "scope": "overall", "total_count": 50, "valid_count": 40, "excluded_count": 10, "exclusion_counts": {"missing_bar": 10}},
                {"frequency": "1d", "horizon_bars": 1, "scope": "multi_instrument_summary", "total_count": 50, "valid_count": 40, "excluded_count": 10, "exclusion_counts": {"missing_bar": 10}},
                {"frequency": "1d", "horizon_bars": 5, "scope": "multi_instrument_summary", "total_count": 60, "valid_count": 50, "excluded_count": 10, "exclusion_counts": {"factor_missing": 10}},
            ],
            None,
            ["overall", "multi_instrument_summary"],
            (110, 90, 20),
            {"factor_missing": 10, "missing_bar": 10},
            id="multi_horizon_sums_deduped_groups",
        ),
        pytest.param(
            [
                {"frequency": "1d", "horizon_bars": 5, "scope": "overall", "total_count": None, "valid_count": None, "excluded_count": None, "exclusion_counts": {}},
                {"frequency": "1d", "horizon_bars": 5, "scope": "multi_instrument_summary", "total_count": None, "valid_count": None, "excluded_count": None},
            ],
            {"total_count": 40, "valid_count": 35, "excluded_count": 5, "missing_bar": 5},
            [],
            (40, 35, 5),
            {"missing_bar": 5},
            id="all_empty_falls_back_to_summary",
        ),
        pytest.param(
            [
                {"frequency": "1d", "horizon_bars": 5, "scope": "overall", "total_count": 20, "valid_count": 20, "excluded_count": 0, "exclusion_counts": {}},
                {"frequency": "1d", "horizon_bars": 5, "scope": "multi_instrument_summary", "total_count": 20, "valid_count": 20, "excluded_count": 0, "exclusion_counts": {}},
            ],
            {"total_count": 99, "valid_count": 90, "excluded_count": 9, "missing_bar": 9},
            ["overall"],
            (20, 20, 0),
            {},
            id="zero_excluded_does_not_fallback_or_double_count",
        ),
    ],
)
def test_nere3718_p1_1_exclusion_dedup_and_fallback(
    ic_rows: list[dict[str, object]],
    summary: dict[str, object] | None,
    exp_scopes: list[str],
    exp_counts: tuple[int, int, int],
    exp_reasons: dict[str, int],
) -> None:
    selected = da.select_exclusion_ic_rows(ic_rows)
    assert [r.get("scope") for r in selected] == exp_scopes
    bd = da.compute_exclusion_breakdown(summary, ic_rows)
    assert (bd["total_count"], bd["valid_count"], bd["excluded_count"]) == exp_counts
    assert {item["reason"]: item["count"] for item in bd["breakdown"]} == exp_reasons


@pytest.mark.parametrize(
    ("q_rows", "exp_mean", "exp_med", "exp_pos", "exp_count"),
    [
        pytest.param(
            [
                {"quantile": 1, "sample_count": 99, "mean_return_pct": 2.0, "positive_ratio": 1.0, "median_return_pct": 1.5, "quantile_status": "ok"},
                {"quantile": 1, "sample_count": 1, "mean_return_pct": -10.0, "positive_ratio": 0.0, "median_return_pct": -10.0, "quantile_status": "ok"},
            ],
            1.88, None, 0.99, 100,
            id="weighted_by_sample_count_drops_median",
        ),
        pytest.param(
            [
                {"quantile": 1, "sample_count": 10, "mean_return_pct": 2.0, "positive_ratio": 0.8, "median_return_pct": 1.5, "quantile_status": "ok"},
            ],
            2.0, 1.5, 0.8, 10,
            id="single_row_preserves_median",
        ),
        pytest.param(
            [
                {"quantile": 1, "total_sample_count": 90, "mean_return_pct": 2.0, "positive_ratio": 1.0, "median_return_pct": 1.0},
                {"quantile": 1, "total_sample_count": 10, "mean_return_pct": -8.0, "positive_ratio": 0.0, "median_return_pct": -8.0},
            ],
            1.0, None, 0.9, 100,
            id="weight_fallback_total_sample_count",
        ),
        pytest.param(
            [
                {"quantile": 1, "cross_section_count": 80, "mean_return_pct": 3.0, "positive_ratio": 0.75, "median_return_pct": 2.5},
                {"quantile": 1, "cross_section_count": 20, "mean_return_pct": -2.0, "positive_ratio": 0.25, "median_return_pct": -1.5},
            ],
            2.0, None, 0.65, 0,
            id="weight_fallback_cross_section_count",
        ),
        pytest.param(
            [
                {"quantile": 1, "mean_return_pct": 2.0, "positive_ratio": 1.0, "median_return_pct": 1.5},
                {"quantile": 1, "mean_return_pct": -10.0, "positive_ratio": 0.0, "median_return_pct": -10.0},
            ],
            -4.0, None, 0.5, 0,
            id="legacy_missing_counts_falls_back_to_equal_weight",
        ),
        pytest.param(
            [
                {"quantile": 1, "instrument_id": None, "scope": "overall", "sample_count": 100, "mean_return_pct": 1.88, "positive_ratio": 0.99, "median_return_pct": 1.7},
                {"quantile": 1, "instrument_id": "A", "scope": "per_instrument", "sample_count": 99, "mean_return_pct": 2.0, "positive_ratio": 1.0, "median_return_pct": 1.5},
                {"quantile": 1, "instrument_id": "B", "scope": "per_instrument", "sample_count": 1, "mean_return_pct": -10.0, "positive_ratio": 0.0, "median_return_pct": -10.0},
            ],
            1.88, 1.7, 0.99, 100,
            id="mixed_summary_and_per_instrument_prefers_summary",
        ),
    ],
)
def test_nere3718_p1_2_quantile_weighted_aggregation(
    q_rows: list[dict[str, object]],
    exp_mean: float,
    exp_med: float | None,
    exp_pos: float,
    exp_count: int,
) -> None:
    diag = da.compute_quantile_diagnostics(q_rows)
    row = diag["rows"][0]
    assert row["quantile"] == 1
    assert row["mean_return_pct"] == pytest.approx(exp_mean, abs=1e-12)
    assert row["positive_ratio"] == pytest.approx(exp_pos, abs=1e-12)
    assert row["sample_count"] == exp_count
    assert (row["median_return_pct"] is None) if exp_med is None else (row["median_return_pct"] == pytest.approx(exp_med, abs=1e-12))


def test_nere3718_p1_2_paired_spread_and_direction_priority_preserved() -> None:
    q_rows = [
        {"quantile": 1, "sample_count": 99, "mean_return_pct": 2.0, "positive_ratio": 1.0},
        {"quantile": 1, "sample_count": 1, "mean_return_pct": -10.0, "positive_ratio": 0.0},
        {"quantile": 5, "sample_count": 99, "mean_return_pct": 4.0, "positive_ratio": 1.0},
        {"quantile": 5, "sample_count": 1, "mean_return_pct": 0.0, "positive_ratio": 0.0},
    ]
    paired = da.compute_quantile_diagnostics(q_rows, paired_spread=0.77, direction_accuracy=0.61, positive_ic_ratio=0.9)
    assert paired["spread_top_minus_bottom"] == pytest.approx(0.77) and paired["spread_method"] == "paired_spread"
    assert paired["hit_rate"] == pytest.approx(0.61) and paired["hit_rate_basis"] == "conditional_direction_accuracy"
    fallback = da.compute_quantile_diagnostics(q_rows, positive_ic_ratio=0.9)
    assert fallback["spread_top_minus_bottom"] == pytest.approx(3.96 - 1.88, abs=1e-12)
    assert fallback["spread_method"] == "bucket_mean_diff_fallback"
    assert fallback["hit_rate"] == pytest.approx(0.9) and fallback["hit_rate_basis"] == "positive_ic_ratio_fallback"


@pytest.mark.parametrize(
    ("q_rows", "exp_mean", "exp_med", "exp_pos", "exp_count"),
    [
        pytest.param(
            [
                {"quantile": 1, "sample_count": 100, "mean_return_pct": 2.0, "positive_ratio": 0.8},
                {"quantile": 1, "sample_count": 0, "mean_return_pct": -10.0, "positive_ratio": 0.0},
            ],
            2.0, None, 0.8, 100,
            id="zero_sample_row_excluded_without_unweighted_fallback",
        ),
        pytest.param(
            [
                {"quantile": 1, "sample_count": 100, "mean_return_pct": 2.0, "positive_ratio": 0.8},
                {"quantile": 1, "sample_count": -10, "mean_return_pct": -10.0, "positive_ratio": 0.0},
            ],
            2.0, None, 0.8, 100,
            id="negative_sample_row_excluded",
        ),
        pytest.param(
            [
                {"quantile": 1, "sample_count": 100, "mean_return_pct": 2.0, "positive_ratio": 0.8},
                {"quantile": 1, "sample_count": 500, "mean_return_pct": float("nan"), "positive_ratio": float("nan")},
            ],
            2.0, None, 0.8, 100,
            id="nan_metric_row_not_counted_in_sample_count",
        ),
        pytest.param(
            [
                {"quantile": 1, "sample_count": 0, "total_sample_count": 50, "mean_return_pct": 2.0, "median_return_pct": 1.5, "positive_ratio": 0.8},
            ],
            None, None, None, 0,
            id="explicit_zero_sample_count_does_not_fall_through",
        ),
        pytest.param(
            [
                {"quantile": 1, "sample_count": -10, "mean_return_pct": 2.0, "median_return_pct": 1.5, "positive_ratio": 0.8},
            ],
            None, None, None, 0,
            id="single_row_negative_sample_count_returns_none",
        ),
        pytest.param(
            [
                {"quantile": 1, "sample_count": 0, "mean_return_pct": 2.0, "positive_ratio": 0.8},
                {"quantile": 1, "sample_count": -5, "mean_return_pct": -10.0, "positive_ratio": 0.0},
            ],
            None, None, None, 0,
            id="all_nonpositive_counts_do_not_fall_back_to_unweighted",
        ),
        pytest.param(
            [
                {"quantile": 1, "mean_return_pct": 2.0, "median_return_pct": 1.5, "positive_ratio": 0.8},
            ],
            2.0, 1.5, 0.8, 0,
            id="single_row_legacy_missing_count_preserved",
        ),
        pytest.param(
            [
                {"quantile": 1, "mean_return_pct": 2.0, "sample_count": None, "total_sample_count": 50},
            ],
            None, None, None, 0,
            id="explicit_null_sample_count_does_not_fall_through",
        ),
        pytest.param(
            [
                {"quantile": 1, "mean_return_pct": 2.0},
                {"quantile": 1, "sample_count": 0, "mean_return_pct": -10.0},
            ],
            2.0, None, None, 0,
            id="excluded_zero_count_row_does_not_suppress_legacy_row",
        ),
        pytest.param(
            [
                {"quantile": 1, "mean_return_pct": 2.0},
                {"quantile": 1, "sample_count": -10, "mean_return_pct": -10.0},
            ],
            2.0, None, None, 0,
            id="excluded_negative_count_row_does_not_suppress_legacy_row",
        ),
    ],
)
def test_nere3880_quantile_sample_count_conservation_and_non_fallthrough(
    q_rows: list[dict[str, object]],
    exp_mean: float | None,
    exp_med: float | None,
    exp_pos: float | None,
    exp_count: int,
) -> None:
    assert da._quantile_row_sample_count({"sample_count": 0, "total_sample_count": 50}) == 0
    assert da._quantile_row_sample_count({"sample_count": -1, "total_sample_count": 50}) is None
    assert da._quantile_row_sample_count({"sample_count": float("nan"), "total_sample_count": 50}) is None
    assert da._quantile_row_sample_count({"sample_count": None, "total_sample_count": 50}) is None
    assert da._quantile_row_sample_count({"total_sample_count": 50}) == 50

    row = da.compute_quantile_diagnostics(q_rows)["rows"][0]
    assert row["sample_count"] == exp_count
    assert (row["mean_return_pct"] is None) if exp_mean is None else (row["mean_return_pct"] == pytest.approx(exp_mean, abs=1e-12))
    assert (row["median_return_pct"] is None) if exp_med is None else (row["median_return_pct"] == pytest.approx(exp_med, abs=1e-12))
    assert (row["positive_ratio"] is None) if exp_pos is None else (row["positive_ratio"] == pytest.approx(exp_pos, abs=1e-12))

    # Full-bar DuckDB fixed-column SQL NULL placeholders are stripped by adapter while preserving total_sample_count.
    full_rows, _ = adapter._select_quantile_rows(
        {},
        [{"horizon_bars": 1, "quantile": 1, "mean_return_pct": 2.0, "sample_count": None, "total_sample_count": 50, "cross_section_count": None}],
        "full",
        1,
    )
    full_res = da.compute_quantile_diagnostics(full_rows)["rows"][0]
    assert full_res["mean_return_pct"] == pytest.approx(2.0, abs=1e-12)
    assert full_res["sample_count"] == 50


@pytest.mark.parametrize(
    ("summary", "exp_counts", "exp_reasons"),
    [
        pytest.param({"total_count": float("nan")}, (0, 0, 0), {}, id="nan_total_count"),
        pytest.param(
            {"total_count": float("inf"), "valid_count": True, "excluded_count": -3, "factor_missing": float("nan"), "missing_bar": -2},
            (0, 0, 0),
            {},
            id="inf_bool_negative_clamped_and_sanitized",
        ),
        pytest.param(
            {"total_count": 0, "total": 50, "valid_count": 0, "excluded_count": 0},
            (0, 0, 0),
            {},
            id="explicit_zero_total_count_not_overridden_by_alias",
        ),
    ],
)
def test_nere3880_compute_exclusion_breakdown_nonfinite_and_bool_guard(
    summary: dict[str, object],
    exp_counts: tuple[int, int, int],
    exp_reasons: dict[str, int],
) -> None:
    bd = da.compute_exclusion_breakdown(summary)
    assert (bd["total_count"], bd["valid_count"], bd["excluded_count"]) == exp_counts
    assert {item["reason"]: item["count"] for item in bd["breakdown"]} == exp_reasons

    # Split metrics with explicit n_times=0 must not fall through to count or fabricate returns.
    split_zero = adapter._split_quantiles_from_metrics({"buckets": {"1": {"mean": -0.05, "n_times": 0, "count": 5}}})
    assert split_zero[0]["sample_count"] == 0
    assert da.compute_quantile_diagnostics(split_zero)["rows"][0]["mean_return_pct"] is None
