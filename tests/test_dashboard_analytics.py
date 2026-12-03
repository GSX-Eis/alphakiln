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
from utils.bar_evaluation import schema as be_schema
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
    assert solo_fs["pca_meta"]["basis_mode"] == "insufficient" and solo_corr["mode"] == "single_factor_degraded" and solo_corr["degraded_reason"]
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
    cal = SessionCalendar("XNYS", "2026-12-01", "2026-12-02", rth_reference_calendar="XNYS")
    slots = BarSchedule(cal, "5min", view="ETH", bucket_strategy="segment_anchored").for_session("2026-12-01").iloc[:8]
    store = MarketFactorValueStore.beside_results_database(db)
    base_vals = np.arange(1.0, len(slots) + 1.0)
    hashes: dict[str, str] = {}
    for idx, (key, fid, sign, slot_id, ver) in enumerate((("v1", "dup_alpha", 1.0, "slot_v1", "c1"), ("v2", "dup_alpha", -1.0, "slot_v2", "c2"), ("ctrl", "ctrl_alpha", 1.0, "slot_ctrl", "c3"))):
        sch = str(idx + 1) * 64
        fhash, payload = compute_factor_identity_hash(factor_id=fid, factor_class="tests.Synth", source_sha256="a" * 64, params={"ver": ver}, frequency="5min", session_view="ETH", analysis_mode="time_series", bucket_strategy="segment_anchored", calendar_hash=cal.calendar_hash, source_build_id="b1", slot_id=slot_id, slot_config_hash=sch, adjustment_policy="none", slot_data_fingerprint="f" * 64, code_version=ver)
        hashes[key] = fhash
        id_rec = build_identity_record(factor_identity_hash=fhash, payload=payload, code_version_source="explicit", created_at="2026-12-01T14:30:00Z")
        df = pd.DataFrame({"factor_id": fid, "factor_identity_hash": fhash, "frequency": "5min", "session_view": "ETH", "instrument_id": "AAPL", "timestamp_utc": pd.to_datetime(slots["start_utc"], utc=True), "session_id": "2026-12-01", "factor_value": base_vals * sign, "source_build_id": "b1", "calendar_hash": cal.calendar_hash, "code_version": ver, "created_at": pd.Timestamp("2026-12-01T14:30:00Z"), "batch_id": key})
        store.append_factor_values(df, identity_record=id_rec, calendar=cal)
    with duckdb.connect(str(db)) as conn:
        create_bar_evaluation_tables(conn)
        for idx, (key, fid, slot_id) in enumerate((("v1", "dup_alpha", "slot_v1"), ("v2", "dup_alpha", "slot_v2"), ("ctrl", "ctrl_alpha", "slot_ctrl"))):
            hid = f"run_{key}_" + str(idx) * 56
            insert_run_row(conn, identity_hash=hid, analysis_mode="time_series", config_hash=f"cfg_{key}", data_identity={"factor_identity_hash": hashes[key]}, has_split=False, factor_id=fid, slot_id=slot_id)
            insert_ic_rows(conn, [{"identity_hash": hid, "row_index": 0, "analysis_mode": "time_series", "scope": "per_instrument", "instrument_id": "AAPL", "total_count": 8, "valid_count": 8, "spearman_ic": 0.1}])
    corr_pay = adapter.build_correlation_payload(db)
    assert corr_pay["mode"] == "factor_values_spearman"
    pos = {fid: i for i, fid in enumerate(corr_pay["factor_ids"])}
    m = corr_pay["matrix"]
    r1, r2, rc = "run_v1_" + "0" * 56, "run_v2_" + "1" * 56, "run_ctrl_" + "2" * 56
    assert m[pos[r1]][pos[rc]] == pytest.approx(1.0) and m[pos[r2]][pos[rc]] == pytest.approx(-1.0) and m[pos[r1]][pos[r2]] == pytest.approx(-1.0)

    deg_db = tmp_path / "insufficient.duckdb"
    with duckdb.connect(str(deg_db)) as conn:
        create_bar_evaluation_tables(conn)
        for hid in ("h_ins_0_" + "5" * 56, "h_ins_1_" + "5" * 56):
            insert_run_row(conn, identity_hash=hid, config_hash=f"c_{hid[:7]}", has_split=False, factor_id=f"f_{hid[:7]}", slot_id="s1")
            insert_ic_rows(conn, [{"identity_hash": hid, "row_index": 0, "total_count": 10, "valid_count": 10, "mean_ic": 0.06, "std_ic": 0.05, "icir": 1.5, "positive_ic_ratio": 0.7}])
    ins_fs, ins_corr = adapter.build_factor_space_payload(deg_db), adapter.build_correlation_payload(deg_db)
    assert ins_corr["mode"] == "insufficient" and ins_corr["matrix"][0][1] is None and ins_corr["dendrogram"]["icoord"] == [] and ins_fs["pca_meta"]["basis_mode"] == "insufficient"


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
        create_factor_values(
            c,
            [(dt.date(2026, 1, 1), f"S{i}", "f_a", float(i)) for i in range(1, 5)]
            + [(dt.date(2026, 1, 1), f"S{i}", "f_b", float(i * 2)) for i in range(1, 5)]
            + [(dt.date(2026, 1, 1), f"S{i}", "f_c", float(10 - i)) for i in (1, 2)],
        )
        create_daily_legacy_results(c, [(fn, dt.date(2026, 1, 1), "S1", 1, None, 0.1, 1.0, 0.01) for fn in ("f_a", "f_b", "f_c")])
    p_fs, p_corr = adapter.build_factor_space_payload(partial_db), adapter.build_correlation_payload(partial_db)
    assert p_corr["mode"] == "factor_values_spearman" and p_fs["pca_meta"]["basis_mode"] == "insufficient"
    pos = {fid: i for i, fid in enumerate(p_corr["factor_ids"])}
    assert p_corr["matrix"][pos["daily:f_a"]][pos["daily:f_b"]] == pytest.approx(1.0)
    assert p_corr["matrix"][pos["daily:f_a"]][pos["daily:f_c"]] is None and p_corr["matrix"][pos["daily:f_b"]][pos["daily:f_c"]] is None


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
    from utils.bar_evaluation import readonly_facade as facade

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
