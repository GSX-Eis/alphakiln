"""Tests for configurable evaluation gates (gate_request.v2 / gate_verdict.v2)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import duckdb
import pytest

from backtest_and_analysis.evaluation.gates import (
    CHECK_REGISTRY, GATE_PROFILE_SCHEMA_VERSION, GATE_REQUEST_SCHEMA_VERSION,
    GATE_REQUEST_V2_SCHEMA_VERSION, GATE_VERDICT_SCHEMA_VERSION, PORTFOLIO_V2_METRICS,
    GateValidationError, evaluate_gate, evaluate_gate_v2, load_gate_profile, validate_gate_request_v2,
)
from backtest_and_analysis.bar_evaluation.schema import _create_tables

_PROV = {"source_type": "decision", "ref": "ref-df39abc2", "sha256": "a" * 64}
_IS_DAYS = [(f"2020-01-{d:02d}", 0.06 if d % 2 == 0 else 0.04) for d in range(2, 16)]
_OOS_DAYS = [("2020-01-20", 0.03), ("2020-01-21", 0.05)]
_PERT_DAYS = [("2020-01-20", 1e6), ("2020-01-21", float("nan"))]

_V1_CONVENTIONS_MAG = {
    "mean_estimator": "backtest_and_analysis.evaluation.cross_section._ic_summary",
    "missing_ic_policy": "exclude_non_finite_from_denominator", "direction": 1, "resolved_direction": 1,
    "direction_source": "explicit", "comparison": "signed_mean_ic > min_is_mean_ic",
    "window_purge": "none_applied_by_gate", "min_cross_section_filter": "upstream_evaluator",
    "is_significance_test": False, "calibration_domain_touched": False,
}
_V1_GOOD_BASE = {
    "n_valid": 14, "n_total": 14, "n_missing": 0, "min_valid_cross_sections": 5, "resolved_direction": 1,
    "direction_source": "explicit", "input_kind": "daily_ic_csv",
    "evidence_sha256": "1568c448c18de0c76b79b8867a9217bd322f60b0a7dd30c9729a730b85e404e3",
    "raw_mean_ic": 0.05000000000000001, "signed_mean_ic": 0.05000000000000001,
}
_V1_GOOD_DETAILS = {
    **_V1_GOOD_BASE, "median_ic": 0.05, "sample_std": 0.010377490433255414, "icir": 4.81812055829716,
    "positive_fraction": 1.0, "window": {"start": "2020-01-01", "end": "2020-01-20", "period": None},
}
_V1_UNCAL_REASON = "calendar_grid_unverifiable: daily_ic_csv lacks verifiable calendar_identity for ic_significance"
_V1_UNCAL_DETAILS: dict[str, Any] = {
    **_V1_GOOD_BASE, "grid_size": 14, "horizon": None, "alpha": 0.05, "sidedness": "two_sided",
    "window": {"start": "2020-01-01", "end": "2020-01-20", "period": None}, "raw_p_value": None, "p_value_method": None,
    "interval": None, "hac_reason": _V1_UNCAL_REASON, "calibration_status": "uncalibrated",
    "calibration_mismatch_reasons": [_V1_UNCAL_REASON], "significance_interpretation_usable": False,
    "adaptive_observation": None, "calibration_evidence": None, "interval_usability": None,
}
_V1_REJECT_DETAILS = {
    **_V1_GOOD_BASE, "raw_mean_ic": 0.01, "signed_mean_ic": 0.01, "n_valid": 2, "median_ic": 0.01,
    "sample_std": 0.0, "icir": None, "positive_fraction": 1.0, "n_total": 2, "min_valid_cross_sections": 1,
    "evidence_sha256": "8f433a50b0e29493b22037086e2d94b52305bcbc7755860d73deb32f2a3b0430",
    "window": {"start": "2020-01-01", "end": "2020-01-20", "period": None},
}
_V1_HDR = {
    "gate": "supplementary_magnitude", "protocol_version": "supplementary_magnitude.v1",
    "schema_version": GATE_VERDICT_SCHEMA_VERSION, "is_significance_test": False, "request_sha256": None,
}
_V1_GOLDEN_MAP: dict[str, dict[str, Any]] = {
    "passed": {
        **_V1_HDR, "status": "passed", "reason": "is_mean_ic_passed", "calibration_status": "not_applicable",
        "checks": {"is_mean_ic": {
            "passed": True, "status": "passed", "statistic": 0.05000000000000001, "threshold": 0.03,
            "operator": ">", "reason": "is_mean_ic_passed",
            "conventions": _V1_CONVENTIONS_MAG, "details": _V1_GOOD_DETAILS,
        }},
        "statistics": {"is_mean_ic": 0.05000000000000001, "direction": 1, **{
            k: v for k, v in _V1_GOOD_DETAILS.items() if k != "window"
        }},
        "thresholds_applied": {"min_valid_cross_sections": 5, "min_is_mean_ic": 0.03},
    },
    "rejected": {
        **_V1_HDR, "status": "rejected", "reason": "is_mean_ic_below_minimum", "calibration_status": "not_applicable",
        "checks": {"is_mean_ic": {
            "passed": False, "status": "rejected", "statistic": 0.01, "threshold": 0.03,
            "operator": ">", "reason": "is_mean_ic_below_minimum",
            "conventions": _V1_CONVENTIONS_MAG, "details": _V1_REJECT_DETAILS,
        }},
        "statistics": {"is_mean_ic": 0.01, "direction": 1, **{
            k: v for k, v in _V1_REJECT_DETAILS.items() if k != "window"
        }},
        "thresholds_applied": {"min_valid_cross_sections": 1, "min_is_mean_ic": 0.03},
    },
    "uncalibrated": {
        **_V1_HDR, "status": "uncalibrated", "reason": "uncalibrated",
        "calibration_status": "uncalibrated", "is_significance_test": True,
        "checks": {"ic_significance": {
            "passed": False, "status": "uncalibrated", "statistic": None, "threshold": 0.05,
            "operator": "<", "reason": "uncalibrated",
            "conventions": {
                "mean_estimator": "backtest_and_analysis.evaluation.cross_section._ic_summary",
                "hac_estimator": "backtest_and_analysis.evaluation.cross_section.bartlett_hac",
                "p_value_estimator": "backtest_and_analysis.evaluation.cross_section.hac_p_value",
                "calibration_resolver": "backtest_and_analysis.evaluation.calibration.evaluate_interval_usability",
                "missing_ic_policy": "preserve_grid_slots_in_hac_and_exclude_non_finite_from_mean",
                "sidedness": "two_sided", "direction": 1, "resolved_direction": 1, "direction_source": "explicit",
                "comparison": "two_sided_raw_p_value < alpha and interval_excludes_zero and calibrated_pass",
                "is_significance_test": True, "calibration_domain_touched": False,
            },
            "details": _V1_UNCAL_DETAILS,
        }},
        "statistics": {"ic_significance": None, "direction": 1, **{
            k: v for k, v in _V1_UNCAL_DETAILS.items() if k != "window"
        }},
        "thresholds_applied": {"min_valid_cross_sections": 5, "alpha": 0.05},
    },
    "evidence_blocked": {
        **_V1_HDR, "status": "evidence_blocked", "reason": "evidence_file_not_found",
        "calibration_status": "not_applicable",
        "checks": {"is_mean_ic": {
            "passed": False, "status": "evidence_blocked", "statistic": None, "threshold": 0.03,
            "operator": ">", "reason": "evidence_file_not_found",
            "conventions": {"direction": 1, "resolved_direction": 1, "direction_source": "explicit",
                            "is_significance_test": False},
            "details": {"detail": "__MISS_PATH__", "evidence_sha256": None, "n_valid": 0,
                        "min_valid_cross_sections": 1, "resolved_direction": 1, "direction_source": "explicit"},
        }},
        "statistics": {"n_valid": 0, "min_valid_cross_sections": 1, "n_total": 0, "n_missing": 0,
                       "direction": 1, "resolved_direction": 1, "direction_source": "explicit",
                       "input_kind": "daily_ic_csv", "evidence_sha256": None, "detail": "__MISS_PATH__"},
        "thresholds_applied": {"min_valid_cross_sections": 1, "min_is_mean_ic": 0.03},
    },
}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _chk(
    cid: str, metric: str, op: str, thr: object, *,
    mode: str = "block", seg: str = "is", h: int = 1, prov: object = _PROV,
) -> dict[str, object]:
    return {
        "id": cid, "metric": metric, "operator": op, "threshold": thr, "provenance": prov,
        "mode": mode, "segment": seg, "horizon": h, "description": f"{cid} desc",
    }


def _prof(d: Path, name: str, checks: list[dict[str, object]]) -> Path:
    import yaml

    p = d / f"{name}.yaml"
    p.write_text(
        yaml.safe_dump({
            "schema_version": GATE_PROFILE_SCHEMA_VERSION,
            "profile_name": name, "description": "test", "checks": checks,
        }, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return p


def _req(
    kind: str, path: Path, profile: str = "p", *, direction: object = 1,
    start: str = "2020-01-01", end: str = "2020-01-16",
    extra: dict[str, object] | None = None, ref_extra: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "schema_version": GATE_REQUEST_V2_SCHEMA_VERSION, "gate": "configurable_gate",
        "protocol_version": "configurable_gate.v2", "profile": profile, "direction": direction,
        "window": {"start": start, "end": end},
        "inputs": {"daily_ic_ref": {"kind": kind, "path": str(path), **(ref_extra or {})}},
        **(extra or {}),
    }


def _cs_list(rows: list[tuple[str, object]], *, h: int = 1) -> list[dict[str, object]]:
    return [
        {
            "frequency": "1d", "horizon_bars": h, "signal_timestamp": f"{d}T14:30:00+00:00",
            "valid_count": 30, "valid_instruments": 30,
            "spearman_ic": None if (isinstance(v, float) and not math.isfinite(v)) else v,
        } for d, v in rows
    ]


def _bar_summary(
    cs_rows: list[tuple[str, object]], *, oos_rows: list[tuple[str, object]] | None = None,
    split_purged: int = 0,
) -> dict[str, Any]:
    tr_vals = [v for _, v in cs_rows if isinstance(v, (int, float)) and math.isfinite(v)]
    splits: dict[str, Any] = {
        "train": {
            "train_end": "2020-01-16", "oos_start": "2020-01-17",
            "split_purged_count": {"1": split_purged},
            "horizons": [{
                "frequency": "1d", "horizon_bars": 1, "split_purged_count": split_purged,
                "grid_start_utc": f"{cs_rows[0][0]}T00:00:00+00:00",
                "grid_end_utc": f"{cs_rows[-1][0]}T23:59:59+00:00",
                "ic": {"mean": sum(tr_vals) / len(cs_rows), "icir": 2.5, "n_valid": len(cs_rows),
                       "positive_fraction": 1.0},
                "hac": {"grid_size": len(cs_rows)}, "spread": {"mean": 0.02},
                "buckets": {"1": {"mean": -0.01}, "2": {"mean": 0.0}, "3": {"mean": 0.01}},
                "interval_usability": {"calibration_status": "calibrated_pass"},
            }],
            "turnover": {"1d": {"values": [[0.2, 0.3], [0.25, 0.25]]}},
        }
    }
    if oos_rows is not None:
        ov = [v for _, v in oos_rows if isinstance(v, (int, float)) and math.isfinite(v)]
        splits["oos"] = {
            "train_end": "2020-01-16", "oos_start": "2020-01-17", "split_purged_count": {"1": 0},
            "horizons": [{
                "frequency": "1d", "horizon_bars": 1, "split_purged_count": 0,
                "grid_start_utc": f"{oos_rows[0][0]}T00:00:00+00:00",
                "grid_end_utc": f"{oos_rows[-1][0]}T23:59:59+00:00",
                "ic": {"mean": (sum(ov) / len(oos_rows)) if ov else None, "icir": 1.5,
                       "n_valid": len(ov), "positive_fraction": 1.0},
                "hac": {"grid_size": len(oos_rows)}, "spread": {"mean": 0.015},
            }],
        }
    pms = [{
        "split": "train", "frequency": "1d", "scope": "cross_sectional", "horizon_bars": 1,
        "sharpe": 1.8, "drawdown": 0.08, "turnover": 0.35, "margin_bps": 12.0,
        "yearly": [{"year": 2020, "n_days": 14, "sharpe": 1.8, "returns": 0.25, "turnover": 0.35, "drawdown": 0.08}],
        "long_short_count": {"long_mean": 15.0, "long_median": 15.0, "long_min": 12,
                             "short_mean": 15.0, "short_median": 15.0, "short_min": 12, "n_periods": 14},
    }]
    return {
        "result_schema_version": "bar_evaluation.v2", "analysis_mode": "cross_sectional", "frequency": "1d",
        "cross_sections": _cs_list(cs_rows) + (_cs_list(oos_rows) if oos_rows else []),
        "splits": splits, "portfolio_metrics": pms,
    }


def _strip_verdict_hashes(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: ("__SHA__" if k == "evidence_sha256" else _strip_verdict_hashes(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_strip_verdict_hashes(v) for v in obj]
    return obj


def _write_bar_duckdb(db: Path, summary: dict[str, Any], *, write_summary: bool = True) -> Path:
    sum_p = db.with_suffix(".summary.json")
    sum_sha = "0"
    if write_summary:
        sum_b = json.dumps(summary).encode("utf-8")
        sum_p.write_bytes(sum_b)
        sum_sha = hashlib.sha256(sum_b).hexdigest()
    conn = duckdb.connect(str(db))
    _create_tables(conn)
    split_cfg = {k: {sk: sv for sk, sv in v.items() if sk != "horizons"}
                 for k, v in (summary.get("splits") or {}).items()}
    conn.execute(
        "INSERT INTO bar_evaluation_runs (identity_hash, analysis_mode, frequency, calendar_hash, config_hash,"
        " input_file_hashes, data_identity, code_version, result_schema_version, exclusion_summary, summary_path,"
        " summary_sha256, per_bar_labels_path, per_bar_labels_sha256, ic_by_horizon_path, ic_by_horizon_sha256,"
        " quantile_stats_path, quantile_stats_sha256, ingested_at_utc, has_split, split_config_json)"
        " VALUES ('id_1', 'cross_sectional', '1d', 'ch', 'cfg', '{}', '{}', 'v1', 'bar_evaluation.v2', '{}',"
        " ?, ?, 'p', '0', 'i', '0', 'q', '0', now(), true, ?)",
        [str(sum_p), sum_sha, json.dumps(split_cfg)],
    )
    cs_sql = ("INSERT INTO bar_evaluation_cross_sections (identity_hash, row_index, frequency, horizon_bars,"
              " signal_timestamp, valid_count, valid_instruments, spearman_ic) VALUES ('id_1', ?, ?, ?, ?, ?, ?, ?)")
    for i, r in enumerate(summary["cross_sections"]):
        conn.execute(cs_sql, [i, r["frequency"], r["horizon_bars"], r["signal_timestamp"],
                              r["valid_count"], r["valid_instruments"], r["spearman_ic"]])
    sp_sql = ("INSERT INTO bar_evaluation_split_metrics (identity_hash, row_index, split, frequency, horizon_bars,"
              " split_purged_count, n_observations, interval_method, calibration_status,"
              " descriptive_stats_usable, significance_interpretation_usable, metrics_json)"
              " VALUES ('id_1', ?, ?, '1d', 1, 0, 14, 'hac', 'calibrated_pass', true, true, ?)")
    for sp_idx, (sp_n, hr) in enumerate(
        (k, hr) for k, v in (summary.get("splits") or {}).items() for hr in (v.get("horizons") or [])
    ):
        conn.execute(sp_sql, [sp_idx, sp_n, json.dumps(hr)])
    pm_sql = ("INSERT INTO bar_evaluation_portfolio_metrics (identity_hash, row_index, split, frequency, scope,"
              " horizon_bars, book, capital_base, status, n_days, n_periods, sharpe, returns, drawdown, turnover,"
              " margin_bps, fitness, long_count_mean, long_count_median, long_count_min, short_count_mean,"
              " short_count_median, short_count_min, yearly_json)"
              " VALUES ('id_1', ?, ?, '1d', 'cross_sectional', 1, 1.0, 1.0, 'ok', 14, 14, ?, 0.2, ?, ?, ?, 1.0,"
              " ?, ?, ?, ?, ?, ?, ?)")
    for p_idx, pm in enumerate(summary.get("portfolio_metrics") or []):
        lsc = pm["long_short_count"]
        conn.execute(pm_sql, [
            p_idx, pm["split"], pm["sharpe"], pm["drawdown"], pm["turnover"], pm["margin_bps"],
            lsc["long_mean"], lsc["long_median"], lsc["long_min"], lsc["short_mean"], lsc["short_median"],
            lsc["short_min"], json.dumps(pm["yearly"]),
        ])
    conn.close()


def _write_fa_duckdb(p: Path, rows: list[tuple[str, object]], *, period: int = 1) -> Path:
    conn = duckdb.connect(str(p))
    conn.execute(
        "CREATE TABLE factor_analysis_results "
        "(factor_name VARCHAR, date DATE, code VARCHAR, period INTEGER, quantile INTEGER, ic DOUBLE)"
    )
    for d, v in rows:
        val = None if isinstance(v, float) and not math.isfinite(v) else v
        conn.execute("INSERT INTO factor_analysis_results VALUES ('f1', ?, 'ALL', ?, NULL, ?)", [d, period, val])
    conn.close()
    return p


def test_v1_golden_regression(tmp_path: Path) -> None:
    assert list(CHECK_REGISTRY) == ["is_mean_ic", "window_mean_ic", "ic_significance"]
    good, bad, miss = tmp_path / "good.csv", tmp_path / "bad.csv", tmp_path / "m.csv"
    good.write_text("date,ic\n" + "\n".join(f"{d},{v}" for d, v in _IS_DAYS) + "\n", encoding="utf-8")
    bad.write_text("date,ic\n2020-01-02,0.01\n2020-01-03,0.01\n", encoding="utf-8")
    cases = (
        (good, ["is_mean_ic"], {"min_is_mean_ic": 0.03, "min_valid_cross_sections": 5}, "passed"),
        (bad, ["is_mean_ic"], {"min_is_mean_ic": 0.03, "min_valid_cross_sections": 1}, "rejected"),
        (good, ["ic_significance"], {"min_valid_cross_sections": 5, "alpha": 0.05}, "uncalibrated"),
        (miss, ["is_mean_ic"], {"min_is_mean_ic": 0.03, "min_valid_cross_sections": 1}, "evidence_blocked"),
    )
    for path, chks, thr, exp_name in cases:
        req = {
            "schema_version": GATE_REQUEST_SCHEMA_VERSION, "gate": "supplementary_magnitude",
            "protocol_version": "supplementary_magnitude.v1", "checks": chks, "direction": 1, "thresholds": thr,
            "window": {"start": "2020-01-01", "end": "2020-01-20"},
            "inputs": {"daily_ic_ref": {"kind": "daily_ic_csv", "path": str(path)}},
        }
        got = evaluate_gate(req).to_dict()
        expected = json.loads(json.dumps(_V1_GOLDEN_MAP[exp_name]).replace("__MISS_PATH__", str(miss.resolve())))
        assert got == expected


@pytest.mark.parametrize("case", [
    "req_thresholds", "req_threshold_overrides", "req_overrides", "req_checks",
    "metric_returns", "metric_fitness", "metric_unknown", "unknown_profile",
    "path_traversal",
    "missing_provenance", "portfolio_horizon_5", "between_inverted", "nan_json", "oos_without_guard",
    "horizon_conflict_bar", "horizon_conflict_fa", "window_crosses_oos_no_guard", "full_contains_oos_no_guard",
])
def test_validation_rejection_matrix(tmp_path: Path, case: str) -> None:
    ic_csv = tmp_path / "ic.csv"
    ic_csv.write_text("date,ic\n2020-01-02,0.05\n", encoding="utf-8")
    pdir = tmp_path / "profs"
    pdir.mkdir()
    _prof(pdir, "ok", [_chk("c1", "is_mean_ic", ">", 0.02)])
    req: dict[str, Any] = _req("daily_ic_csv", ic_csv, "ok")
    use_def = False
    bad_checks = {
        "missing_provenance": _chk("c1", "is_mean_ic", ">", 0.02, prov=None),
        "portfolio_horizon_5": _chk("c1", "sharpe", ">=", 1.0, h=5),
        "between_inverted": _chk("c1", "turnover", "between", [0.8, 0.2]),
        "oos_without_guard": _chk("c1", "oos_retention", ">=", 0.5, seg="oos"),
    }
    if case.startswith("req_"):
        req[case.removeprefix("req_")] = {"min_is_mean_ic": 0.01} if case != "req_checks" else ["is_mean_ic"]
    elif case.startswith("metric_"):
        _prof(pdir, "bad", [_chk("c1", case.removeprefix("metric_"), ">", 0.1)])
        req["profile"] = "bad"
    elif case in ("unknown_profile", "path_traversal"):
        req["profile"] = "does_not_exist" if case == "unknown_profile" else "../exploration"
    elif case in bad_checks:
        _prof(pdir, "bad", [bad_checks[case]])
        req["profile"] = "bad"
    elif case == "nan_json":
        nan_yaml = (
            "schema_version: gate_profile.v1\n"
            "profile_name: bad\n"
            "description: d\n"
            "checks:\n"
            "  - id: c1\n"
            "    metric: is_mean_ic\n"
            "    operator: '>'\n"
            "    threshold: .nan\n"
            "    provenance:\n"
            "      source_type: x\n"
            "      ref: y\n"
            "    mode: block\n"
            "    segment: is\n"
            "    horizon: 1\n"
            "    description: d\n"
        )
        (pdir / "bad.yaml").write_text(nan_yaml, encoding="utf-8")
        req["profile"] = "bad"
    elif case == "horizon_conflict_bar":
        req = _req("bar_evaluation_summary", ic_csv, "ok", ref_extra={"horizon_bars": 2})
    elif case == "horizon_conflict_fa":
        req = _req("duckdb_factor_analysis", ic_csv, "ok", ref_extra={"factor_name": "f1", "period": 2})
    elif case in ("window_crosses_oos_no_guard", "full_contains_oos_no_guard"):
        sp = tmp_path / "oos_sum.json"
        sp.write_text(json.dumps(_bar_summary(_IS_DAYS, oos_rows=_OOS_DAYS)), encoding="utf-8")
        seg = "window" if case.startswith("window_") else "full"
        _prof(pdir, "oos_seg", [_chk("c1", "mean_ic", ">", 0.02, seg=seg)])
        with pytest.raises(GateValidationError):
            evaluate_gate_v2(_req("bar_evaluation_summary", sp, "oos_seg", end="2020-01-21"), profiles_dir=pdir)
        return
    with pytest.raises(GateValidationError):
        validate_gate_request_v2(req, profiles_dir=None if use_def else pdir)


@pytest.mark.parametrize("kind", ["bar_evaluation_summary", "duckdb_factor_analysis"])
def test_i1_prefix_invariance(tmp_path: Path, kind: str) -> None:
    pdir = tmp_path / "profs"
    pdir.mkdir()
    _prof(pdir, "is_prof", [
        _chk("ic", "is_mean_ic", ">", 0.02), _chk("n", "valid_cross_sections", ">=", 10),
        _chk("cov", "coverage", ">=", 0.9), _chk("sh", "sharpe", ">=", 1.0),
    ])
    if kind == "bar_evaluation_summary":
        st, sp = tmp_path / "t.json", tmp_path / "p.json"
        st.write_text(json.dumps(_bar_summary(_IS_DAYS)), encoding="utf-8")
        pe = _bar_summary(_IS_DAYS, oos_rows=_PERT_DAYS)
        pe["portfolio_metrics"].append({**pe["portfolio_metrics"][0], "split": "oos", "sharpe": -9.0})
        sp.write_text(json.dumps(pe), encoding="utf-8")
        vt = evaluate_gate_v2(_req(kind, st, "is_prof"), profiles_dir=pdir).to_dict()
        vp = evaluate_gate_v2(_req(kind, sp, "is_prof"), profiles_dir=pdir).to_dict()
        assert vt["status"] == "passed"
        assert vt["checks"]["sh"]["statistic"] == 1.8 and vt["calibration_status"] == "calibrated_pass"
    else:
        ref_x = {"factor_name": "f1", "period": 1}
        r_tr = _req(kind, _write_fa_duckdb(tmp_path / "t.duckdb", _IS_DAYS), "is_prof", ref_extra=ref_x)
        r_pe = _req(kind, _write_fa_duckdb(tmp_path / "p.duckdb", _IS_DAYS + _PERT_DAYS), "is_prof", ref_extra=ref_x)
        vt = evaluate_gate_v2(r_tr, profiles_dir=pdir).to_dict()
        vp = evaluate_gate_v2(r_pe, profiles_dir=pdir).to_dict()
        assert vt["status"] == "indeterminate" and vt["checks"]["sh"]["status"] == "indeterminate"
    assert vt["checks"]["ic"]["statistic"] == pytest.approx(0.05)
    assert vt["checks"]["n"]["statistic"] == 14.0 and vt["checks"]["cov"]["statistic"] == pytest.approx(1.0)
    assert _strip_verdict_hashes(vt) == _strip_verdict_hashes(vp)


def test_is_portfolio_prefix(tmp_path: Path) -> None:
    _prof(tmp_path, "p", [_chk("sh", "sharpe", ">=", 1.0)])
    p = tmp_path / "s.json"
    req = _req("bar_evaluation_summary", p)
    a = _bar_summary(_IS_DAYS)
    b = _bar_summary(_IS_DAYS + [("2020-01-20", -0.9)])
    for s in (a, b):
        s["splits"]["train"]["train_end"] = "2020-01-21"
        s["splits"]["train"]["oos_start"] = "2020-01-22"
    b["portfolio_metrics"][0]["sharpe"] = -0.5
    p.write_text(json.dumps(a), encoding="utf-8")
    va = evaluate_gate_v2(req, profiles_dir=tmp_path)
    p.write_text(json.dumps(b), encoding="utf-8")
    vb = evaluate_gate_v2(req, profiles_dir=tmp_path)
    assert (va.status, va.checks["sh"].statistic) == (vb.status, vb.checks["sh"].statistic) == ("indeterminate", None)


def test_b1_truncated_vs_in_split_future_and_duckdb(tmp_path: Path) -> None:
    _prof(tmp_path, "p", [_chk("ic", "is_mean_ic", ">", 0.02), _chk("sh", "sharpe", ">=", 1.0)])
    p_tr, p_fu = tmp_path / "tr.json", tmp_path / "fu.json"
    s_tr = _bar_summary(_IS_DAYS)
    s_fu = _bar_summary(_IS_DAYS + [("2020-01-20", -0.9)])
    s_fu["splits"]["train"]["train_end"] = "2020-01-21"
    s_fu["splits"]["train"]["oos_start"] = "2020-01-22"
    s_fu["portfolio_metrics"][0]["sharpe"] = -0.5
    p_tr.write_text(json.dumps(s_tr), encoding="utf-8")
    p_fu.write_text(json.dumps(s_fu), encoding="utf-8")
    v_tr = evaluate_gate_v2(_req("bar_evaluation_summary", p_tr), profiles_dir=tmp_path)
    v_fu = evaluate_gate_v2(_req("bar_evaluation_summary", p_fu), profiles_dir=tmp_path)
    assert (v_tr.status, v_tr.checks["sh"].statistic) == ("passed", 1.8)
    assert (v_fu.status, v_fu.checks["sh"].statistic) == ("indeterminate", None)
    assert v_fu.checks["ic"].statistic == pytest.approx(v_tr.checks["ic"].statistic)

    db = tmp_path / "split_leak.duckdb"
    _write_bar_duckdb(db, s_fu)
    v_db = evaluate_gate_v2(
        _req("duckdb_bar_evaluation", db, ref_extra={"identity_hash": "id_1"}), profiles_dir=tmp_path,
    )
    assert (v_db.status, v_db.checks["sh"].statistic) == ("indeterminate", None)


@pytest.mark.parametrize("mode", ["block", "advisory"])
def test_bad_bar_ic_blocks_before_quality(tmp_path: Path, mode: str) -> None:
    _prof(tmp_path, "p", [_chk("n", "valid_cross_sections", ">=", 0, mode=mode)])
    _prof(tmp_path, "p_port", [_chk("sh", "sharpe", ">=", 1.0, mode=mode)])
    p = tmp_path / "s.json"
    s = _bar_summary(_IS_DAYS)
    s["cross_sections"][0]["spearman_ic"] = 1.5
    p.write_text(json.dumps(s), encoding="utf-8")
    for prof in ("p", "p_port"):
        v = evaluate_gate_v2(_req("bar_evaluation_summary", p, prof), profiles_dir=tmp_path)
        assert v.status == "evidence_blocked" and v.reason == "ic_out_of_range"


def test_profile_input_horizon_conflict(tmp_path: Path) -> None:
    _prof(tmp_path, "p", [_chk("ic", "mean_ic", ">=", 0.05)])
    _prof(tmp_path, "p_h2", [_chk("ic2", "mean_ic", ">=", 0.05, h=2)])
    p = tmp_path / "s.json"
    s = _bar_summary([("2020-01-02", 0.01)])
    s["cross_sections"].append({**s["cross_sections"][0], "horizon_bars": 2, "spearman_ic": 0.10})
    p.write_text(json.dumps(s), encoding="utf-8")
    with pytest.raises(GateValidationError):
        evaluate_gate_v2(_req("bar_evaluation_summary", p, ref_extra={"horizon_bars": 2}), profiles_dir=tmp_path)
    v_h2 = evaluate_gate_v2(_req("bar_evaluation_summary", p, "p_h2"), profiles_dir=tmp_path)
    assert v_h2.status == "passed" and v_h2.checks["ic2"].horizon == 2
    assert v_h2.checks["ic2"].statistic == pytest.approx(0.10)


def test_b4_oos_segment_clipping_and_empty_intersection(tmp_path: Path) -> None:
    _prof(tmp_path, "p_is", [_chk("ic", "is_mean_ic", ">", 0.02), _chk("sh", "sharpe", ">=", 1.0)])
    s = _bar_summary(_IS_DAYS, oos_rows=[("2020-01-20", -0.9), ("2020-01-21", -0.9)])
    db = tmp_path / "oos_db.duckdb"
    _write_bar_duckdb(db, s)
    ref_x = {"identity_hash": "id_1"}
    v_clip = evaluate_gate_v2(
        _req("duckdb_bar_evaluation", db, "p_is", direction="auto_from_is_mean_ic", end="2020-01-21", ref_extra=ref_x),
        profiles_dir=tmp_path,
    )
    assert v_clip.status == "passed" and v_clip.statistics["resolved_direction"] == 1
    assert v_clip.checks["ic"].statistic == pytest.approx(0.05)

    v_empty = evaluate_gate_v2(
        _req("duckdb_bar_evaluation", db, "p_is", start="2020-01-18", end="2020-01-21", ref_extra=ref_x),
        profiles_dir=tmp_path,
    )
    assert v_empty.status == "indeterminate" and v_empty.reason == "empty_segment_window"


def test_b5_single_snapshot_integrity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdir = tmp_path / "profs"
    pdir.mkdir()
    _prof(pdir, "multi_h", [_chk("c1", "is_mean_ic", ">", 0.02, h=1), _chk("c2", "is_mean_ic", ">", 0.02, h=2)])
    db = _write_fa_duckdb(tmp_path / "fa.duckdb", _IS_DAYS, period=1)
    conn = duckdb.connect(str(db))
    for d, v in _IS_DAYS:
        conn.execute("INSERT INTO factor_analysis_results VALUES ('f1', ?, 'ALL', 2, NULL, ?)", [d, v])
    conn.close()

    import backtest_and_analysis.evaluation.gates.generic as generic_mod

    orig_loader = generic_mod.load_daily_ic_evidence

    def _mutating_loader(ref: Any, win: Any, *, base_dir: Any = None) -> Any:
        if ref.period == 2:
            c2 = duckdb.connect(str(db))
            c2.execute("INSERT INTO factor_analysis_results VALUES ('f1', '2020-01-16', 'ALL', 2, NULL, 0.05)")
            c2.close()
        return orig_loader(ref, win, base_dir=base_dir)

    monkeypatch.setattr(generic_mod, "load_daily_ic_evidence", _mutating_loader)
    v = evaluate_gate_v2(
        _req("duckdb_factor_analysis", db, "multi_h", ref_extra={"factor_name": "f1"}), profiles_dir=pdir,
    )
    assert v.status == "evidence_blocked" and v.reason == "evidence_sha256_mismatch"

    csv_p = tmp_path / "snap.csv"
    csv_p.write_text("date,ic\n2020-01-02,0.05\n2020-01-03,0.05\n", encoding="utf-8")
    csv_sha = _sha(csv_p)
    _prof(pdir, "single_h", [_chk("c1", "is_mean_ic", ">", 0.02, h=2)])
    store = generic_mod._load_evidence_store(
        validate_gate_request_v2(_req("daily_ic_csv", csv_p, "single_h"), profiles_dir=pdir), None,
    )
    csv_p.write_text("date,ic\n2020-01-02,999.0\n", encoding="utf-8")
    ev_frozen = store.get_ic(2, segment="window")
    assert ev_frozen.blocked_reason is None and ev_frozen.source_sha256 == csv_sha and ev_frozen.n_valid == 2


@pytest.mark.parametrize("seg", ["is", "full"])
def test_unsplit_portfolio_covered(tmp_path: Path, seg: str) -> None:
    _prof(tmp_path, "p", [_chk("sh", "sharpe", ">=", 1.0, seg=seg)])
    s = _bar_summary(_IS_DAYS)
    s["splits"] = {}
    s["config"] = {"start_date": "2020-01-01", "end_date": "2020-01-16"}
    s["portfolio_metrics"][0].update(split="full", count_series={
        "timestamps": [r["signal_timestamp"] for r in s["cross_sections"]],
        "long_count": [15] * 14, "short_count": [15] * 14, "granularity": "period",
    })
    p = tmp_path / "s.json"
    p.write_text(json.dumps(s), encoding="utf-8")
    v = evaluate_gate_v2(_req("bar_evaluation_summary", p), profiles_dir=tmp_path)
    assert (v.status, v.checks["sh"].statistic) == ("passed", 1.8)

    s_unverified = _bar_summary(_IS_DAYS)
    s_unverified["splits"] = {}
    s_unverified["portfolio_metrics"][0]["split"] = "full"
    p_u = tmp_path / "su.json"
    p_u.write_text(json.dumps(s_unverified), encoding="utf-8")
    vu = evaluate_gate_v2(_req("bar_evaluation_summary", p_u), profiles_dir=tmp_path)
    assert (vu.status, vu.checks["sh"].statistic) == ("indeterminate", None)


@pytest.mark.parametrize("mode", ["block", "advisory"])
def test_empty_daily_evidence_blocks(tmp_path: Path, mode: str) -> None:
    _prof(tmp_path, "p", [_chk("n", "valid_cross_sections", ">=", 1, mode=mode)])
    p = tmp_path / "ic.csv"
    p.write_text("date,ic\n", encoding="utf-8")
    v = evaluate_gate_v2(_req("daily_ic_csv", p), profiles_dir=tmp_path)
    assert v.status == "evidence_blocked"


def test_malformed_portfolio_year_blocks(tmp_path: Path) -> None:
    _prof(tmp_path, "p", [_chk("sh", "sharpe", ">=", 1.0)])
    s = _bar_summary(_IS_DAYS)
    s["portfolio_metrics"][0]["yearly"][0]["year"] = "bad"
    p = tmp_path / "s.json"
    p.write_text(json.dumps(s), encoding="utf-8")
    v = evaluate_gate_v2(_req("bar_evaluation_summary", p), profiles_dir=tmp_path)
    assert v.status == "evidence_blocked"


def test_csv_significance_horizon(tmp_path: Path) -> None:
    _prof(tmp_path, "p", [_chk("sig", "ic_significance", "alpha", 0.05, h=2)])
    p = tmp_path / "ic.csv"
    p.write_text("date,ic\n2020-01-02,0.05\n2020-01-03,0.06\n", encoding="utf-8")
    req: dict[str, Any] = _req("daily_ic_csv", p)
    req["window"]["period"] = 2
    v = evaluate_gate_v2(req, profiles_dir=tmp_path)
    assert v.checks["sig"].details["horizon"] == v.checks["sig"].horizon == 2


def test_b4_intraday_split_clocks_and_invalid_bounds(tmp_path: Path) -> None:
    _prof(tmp_path, "p_is", [_chk("ic", "is_mean_ic", ">", 0.02)])
    s = _bar_summary(_IS_DAYS, oos_rows=[("2020-01-16", -0.90), ("2020-01-17", -0.90)])
    for sp_k in ("train", "oos"):
        s["splits"][sp_k]["train_end"] = "2020-01-16T12:00:00+00:00"
        s["splits"][sp_k]["oos_start"] = "2020-01-16T12:00:01+00:00"
    s["splits"]["oos"]["horizons"][0]["grid_start_utc"] = "2020-01-16T14:30:00+00:00"
    s["cross_sections"].insert(len(_IS_DAYS), {
        "frequency": "1d", "horizon_bars": 1, "signal_timestamp": "2020-01-16T09:30:00+00:00",
        "valid_count": 30, "valid_instruments": 30, "spearman_ic": 0.05,
    })
    p, pb = tmp_path / "intraday.json", tmp_path / "bad_bounds.json"
    p.write_text(json.dumps(s), encoding="utf-8")
    v_ok = evaluate_gate_v2(_req("bar_evaluation_summary", p, "p_is"), profiles_dir=tmp_path)
    assert v_ok.status == "passed" and v_ok.checks["ic"].statistic == pytest.approx(0.05)
    # Narrow window without verified availability clocks fails closed.
    v_sub = evaluate_gate_v2(_req("bar_evaluation_summary", p, "p_is", start="2020-01-03"), profiles_dir=tmp_path)
    assert v_sub.status == "indeterminate" and v_sub.reason == "split_extends_beyond_window"
    assert v_sub.checks["ic"].statistic is None
    assert v_sub.statistics["n_valid"] is None

    s_bad = _bar_summary(_IS_DAYS, oos_rows=_OOS_DAYS)
    s_bad["splits"]["train"]["train_end"] = s_bad["splits"]["oos"]["train_end"] = "2020-01-18"
    pb.write_text(json.dumps(s_bad), encoding="utf-8")
    vb = evaluate_gate_v2(_req("bar_evaluation_summary", pb, "p_is"), profiles_dir=tmp_path)
    assert vb.status == "evidence_blocked" and vb.reason == "invalid_split_bounds"


def test_b4_purged_train_contract_and_frozen_direction(tmp_path: Path) -> None:
    _prof(tmp_path, "p_ic", [_chk("ic", "is_mean_ic", ">", 0.03)])
    _prof(tmp_path, "p_sig", [_chk("sig", "ic_significance", "alpha", 0.05)])
    _prof(tmp_path, "p_oos", [_chk("sig", "ic_significance", "alpha", 0.05, seg="oos")])
    s = _bar_summary(_IS_DAYS, oos_rows=_OOS_DAYS, split_purged=2)
    s["splits"]["train"]["horizons"][0]["ic"]["mean"] = 0.025
    p, po = tmp_path / "purged.json", tmp_path / "oos_dir.json"
    p.write_text(json.dumps(s), encoding="utf-8")
    v_st1 = evaluate_gate_v2(_req("bar_evaluation_summary", p, "p_ic"), profiles_dir=tmp_path)
    assert v_st1.status == "rejected" and v_st1.checks["ic"].statistic == pytest.approx(0.025)
    v_st3 = evaluate_gate_v2(_req("bar_evaluation_summary", p, "p_ic", end="2020-01-10"), profiles_dir=tmp_path)
    assert v_st3.status == "indeterminate" and v_st3.reason == "purged_train_series_unavailable"
    vsig = evaluate_gate_v2(_req("bar_evaluation_summary", p, "p_sig"), profiles_dir=tmp_path)
    assert vsig.status == "indeterminate" and vsig.reason == "purged_train_series_unavailable"

    po.write_text(json.dumps(_bar_summary(_IS_DAYS, oos_rows=[("2020-01-20", -0.04), ("2020-01-21", -0.04)])), "utf-8")
    v_oos = evaluate_gate_v2(_req(
        "bar_evaluation_summary", po, "p_oos", direction="auto_from_is_mean_ic", end="2020-01-22",
        extra={"allow_oos": True, "oos_exposure_ref": "oos-1"},
    ), profiles_dir=tmp_path)
    det = v_oos.checks["sig"].details
    assert det["resolved_direction"] == 1 and det["direction_source"] == "is_mean_ic_sign"
    assert det["signed_mean_ic"] == pytest.approx(-0.04)


def test_advisory_indeterminate_metadata_and_all_metrics(tmp_path: Path) -> None:
    pdir, summary = tmp_path / "profs", tmp_path / "sum.json"
    pdir.mkdir()
    summary.write_text(json.dumps(_bar_summary(_IS_DAYS, oos_rows=_OOS_DAYS)), encoding="utf-8")
    checks = [
        _chk("c_ic", "mean_ic", ">", 0.03), _chk("c_is", "is_mean_ic", ">", 0.03),
        _chk("c_win", "window_mean_ic", ">", 0.03, seg="window"), _chk("c_n", "valid_cross_sections", ">=", 10),
        _chk("c_icir", "icir", ">=", 1.0), _chk("c_pos", "positive_ic_ratio", ">=", 0.8),
        _chk("c_sp", "long_short_spread", ">", 0.01), _chk("c_mo", "quantile_monotonicity", ">=", 0.9),
        _chk("c_cov", "coverage", ">=", 0.9), _chk("c_oos", "oos_retention", ">=", 0.5, seg="oos"),
        _chk("c_qto", "quantile_turnover", "<=", 0.5), _chk("c_sh", "sharpe", ">=", 1.5),
        _chk("c_dd", "drawdown", "<=", 0.1), _chk("c_to", "turnover", "between", [0.1, 0.5]),
        _chk("c_mb", "margin_bps", ">=", 10.0), _chk("c_wys", "worst_year_sharpe", ">=", 1.0),
        _chk("c_pyr", "positive_year_ratio", ">=", 0.5), _chk("c_lm", "long_count_median", ">=", 10),
        _chk("c_lmin", "long_count_min", ">=", 10), _chk("c_sm", "short_count_median", ">=", 10),
        _chk("c_smin", "short_count_min", ">=", 10), _chk("adv_fail", "sharpe", ">=", 99.0, mode="advisory"),
        _chk("adv_miss", "rank_autocorrelation", ">=", 0.5, mode="advisory"),
    ]
    prof_path = _prof(pdir, "full_ok", checks)
    req = _req("bar_evaluation_summary", summary, "full_ok", direction="auto_from_is_mean_ic", end="2020-01-22",
               extra={"allow_oos": True, "oos_exposure_ref": "oos-1", "request_sha256": "b" * 64})
    verdict = evaluate_gate_v2(req, profiles_dir=pdir).to_dict()
    assert json.dumps(verdict, allow_nan=False)
    assert verdict["status"] == "passed" and verdict["calibration_status"] == "calibrated_pass"
    assert verdict["profile_name"] == "full_ok" and verdict["profile_sha256"] == _sha(prof_path)
    assert verdict["request_sha256"] == "b" * 64 and len(verdict["advisory_findings"]) == 2
    assert verdict["checks"]["adv_fail"]["status"] == "rejected"
    assert verdict["checks"]["adv_miss"]["status"] == "indeterminate"
    for m in PORTFOLIO_V2_METRICS:
        cid = next(c["id"] for c in checks if c["metric"] == m)
        conv = verdict["checks"][cid]["conventions"]
        assert all(conv[k] is True for k in ("horizon_1_only", "gross_return", "assumes_shorting"))
        assert verdict["thresholds_applied"][cid]["provenance"] == _PROV
    for name, chks, exp in (
        ("indet_sig", [_chk("sig", "ic_significance", "alpha", 0.05)], "indeterminate"),
        ("indet_miss", [_chk("ac", "rank_autocorrelation", ">=", 0.2)], "indeterminate"),
        ("rej_indet", [_chk("ac", "rank_autocorrelation", ">=", 0.2), _chk("ic", "is_mean_ic", ">", 0.9)], "rejected"),
    ):
        _prof(pdir, name, chks)
        assert evaluate_gate_v2(_req("bar_evaluation_summary", summary, name), profiles_dir=pdir).status == exp


def test_duckdb_readonly_wal_and_repo_templates(tmp_path: Path) -> None:
    pdir, db = tmp_path / "profs", tmp_path / "bar.duckdb"
    pdir.mkdir()
    _prof(pdir, "db_prof", [_chk("ic", "is_mean_ic", ">", 0.02), _chk("sh", "sharpe", ">=", 1.0)])
    _write_bar_duckdb(db, _bar_summary(_IS_DAYS))
    before, ref_x = _sha(db), {"identity_hash": "id_1"}
    v_ok = evaluate_gate_v2(_req("duckdb_bar_evaluation", db, "db_prof", ref_extra=ref_x), profiles_dir=pdir)
    assert v_ok.status == "passed" and _sha(db) == before
    v_miss_id = evaluate_gate_v2(
        _req("duckdb_bar_evaluation", db, "db_prof", ref_extra={"identity_hash": "missing"}), profiles_dir=pdir,
    )
    assert v_miss_id.status == "evidence_blocked" and v_miss_id.reason == "evidence_identity_not_found"
    Path(f"{db}.wal").write_bytes(b"dirty-wal")
    v_wal = evaluate_gate_v2(_req("duckdb_bar_evaluation", db, "db_prof", ref_extra=ref_x), profiles_dir=pdir)
    assert v_wal.status == "evidence_blocked" and v_wal.reason == "evidence_wal_present" and _sha(db) == before
    corrupt_db, empty_db = tmp_path / "corrupt.duckdb", tmp_path / "empty.duckdb"
    corrupt_db.write_bytes(b"not-a-duckdb")
    _mk_db(empty_db, "CREATE TABLE other (x INT)")
    for bad_db in (corrupt_db, empty_db):
        v_err = evaluate_gate_v2(_req("duckdb_bar_evaluation", bad_db, "db_prof", ref_extra=ref_x), profiles_dir=pdir)
        assert v_err.status == "evidence_blocked" and v_err.reason == "evidence_read_error"
    v_absent = evaluate_gate_v2(
        _req("duckdb_bar_evaluation", tmp_path / "absent.duckdb", "db_prof", ref_extra=ref_x), profiles_dir=pdir,
    )
    assert v_absent.status == "evidence_blocked" and v_absent.reason == "evidence_file_not_found"


@pytest.mark.parametrize("data_identity", ['"not an object"', "[1]", "42"])
def test_duckdb_malformed_data_identity_blocks(tmp_path: Path, data_identity: str) -> None:
    _prof(tmp_path, "p", [_chk("ic", "is_mean_ic", ">", 0.02)])
    db = tmp_path / "bar.duckdb"
    _write_bar_duckdb(db, _bar_summary(_IS_DAYS))
    with duckdb.connect(str(db)) as conn:
        conn.execute(
            "UPDATE bar_evaluation_runs SET data_identity=? WHERE identity_hash='id_1'",
            [data_identity],
        )
    before = _sha(db)
    req = _req("duckdb_bar_evaluation", db, ref_extra={"identity_hash": "id_1"})
    verdict = evaluate_gate_v2(req, profiles_dir=tmp_path)
    assert (verdict.status, verdict.reason) == ("evidence_blocked", "evidence_read_error")
    assert _sha(db) == before


@pytest.mark.parametrize("cfg", [
    {"start_date": "2020-02-01"}, {"end_date": "2019-12-31"}, {"start_date": "2020-01-02"},
])
def test_unsplit_partial_config_outside_window(tmp_path: Path, cfg: dict[str, str]) -> None:
    _prof(tmp_path, "p", [_chk("sh", "sharpe", ">=", 1.0)])
    s = _bar_summary(_IS_DAYS)
    s["splits"], s["config"] = {}, cfg
    s["portfolio_metrics"][0].update(split="full", count_series={
        "timestamps": [r["signal_timestamp"] for r in s["cross_sections"]],
        "long_count": [15] * 14, "short_count": [15] * 14, "granularity": "period",
    })
    p = tmp_path / "s.json"
    p.write_text(json.dumps(s), encoding="utf-8")
    v = evaluate_gate_v2(_req("bar_evaluation_summary", p), profiles_dir=tmp_path)
    assert v.status == "indeterminate" and v.checks["sh"].statistic is None


@pytest.mark.parametrize("mode", ["block", "advisory"])
@pytest.mark.parametrize("damage", ["grid", "horizons"])
def test_corrupt_split_evidence_blocks(tmp_path: Path, mode: str, damage: str) -> None:
    _prof(tmp_path, "p", [_chk("sh", "sharpe", ">=", 1.0, mode=mode)])
    s = _bar_summary(_IS_DAYS)
    tr = s["splits"]["train"]
    if damage == "grid":
        tr["horizons"][0]["grid_end_utc"] = "bad"
    else:
        tr["horizons"] = 1
    p = tmp_path / "s.json"
    p.write_text(json.dumps(s), encoding="utf-8")
    v = evaluate_gate_v2(_req("bar_evaluation_summary", p), profiles_dir=tmp_path)
    assert v.status == "evidence_blocked"


@pytest.mark.parametrize("kind", ["oos_only", "purge_mismatch", "oos_purge_nonzero"])
def test_b4_paired_splits_and_purge_consistency(tmp_path: Path, kind: str) -> None:
    _prof(tmp_path, "p", [_chk("ic", "is_mean_ic", ">", 0.02)])
    s = _bar_summary(_IS_DAYS, oos_rows=_OOS_DAYS)
    if kind == "oos_only":
        s["splits"].pop("train")
    elif kind == "purge_mismatch":
        s["splits"]["train"]["horizons"][0]["split_purged_count"] = 2
    else:
        s["splits"]["oos"]["split_purged_count"] = {"1": 1}
        s["splits"]["oos"]["horizons"][0]["split_purged_count"] = 1
    p = tmp_path / "s.json"
    p.write_text(json.dumps(s), encoding="utf-8")
    v = evaluate_gate_v2(_req("bar_evaluation_summary", p), profiles_dir=tmp_path)
    assert v.status == "evidence_blocked" and v.reason == "invalid_split_bounds"


@pytest.mark.parametrize("case", ["intraday_cross_oos", "daily_mean_boundary", "omitted_gran_date_boundary"])
def test_b4_count_series_utc_clocks(tmp_path: Path, case: str) -> None:
    _prof(tmp_path, "p", [_chk("sh", "sharpe", ">=", 1.0)])
    s = _bar_summary(_IS_DAYS, oos_rows=[("2020-01-16", -0.9), ("2020-01-17", -0.9)])
    for sp_k in ("train", "oos"):
        s["splits"][sp_k]["train_end"] = "2020-01-16T12:00:00+00:00"
        s["splits"][sp_k]["oos_start"] = "2020-01-16T12:00:01+00:00"
    s["splits"]["oos"]["horizons"][0]["grid_start_utc"] = "2020-01-16T14:30:00+00:00"
    ts_bad = ["2020-01-02T09:30:00+00:00", "2020-01-16T14:30:00+00:00"]
    cs: dict[str, Any] = (
        {"timestamps": ts_bad, "granularity": "period"} if case == "intraday_cross_oos"
        else {"timestamps": ["2020-01-02", "2020-01-16"]}
    )
    if case == "daily_mean_boundary":
        cs["granularity"] = "daily_mean"
    s["portfolio_metrics"][0]["count_series"] = cs
    p = tmp_path / "s.json"
    p.write_text(json.dumps(s), encoding="utf-8")
    v = evaluate_gate_v2(_req("bar_evaluation_summary", p), profiles_dir=tmp_path)
    assert v.status == "indeterminate" and v.checks["sh"].statistic is None


def test_canonical_daily_mean_count_series(tmp_path: Path) -> None:
    _prof(tmp_path, "p", [_chk("sh", "sharpe", ">=", 1.0)])
    s = _bar_summary(_IS_DAYS)
    s["splits"], s["config"] = {}, {"start_date": "2020-01-02", "end_date": "2020-01-15"}
    s["portfolio_metrics"][0].update(split="full", count_series={
        "timestamps": [d for d, _ in _IS_DAYS], "long_count": [15.0] * 14,
        "short_count": [15.0] * 14, "granularity": "daily_mean",
    })
    p = tmp_path / "s.json"
    p.write_text(json.dumps(s), encoding="utf-8")
    v = evaluate_gate_v2(_req("bar_evaluation_summary", p), profiles_dir=tmp_path)
    assert (v.status, v.checks["sh"].statistic) == ("passed", 1.8)


def _panel_rows(
    days: list[str], *, scale_cand: float = 1.0, shift_cand: float = 0.0,
    scale_ref: float = 1.0, suspend_e0: bool = False,
) -> list[dict[str, Any]]:
    import numpy as np

    rng, rows = np.random.default_rng(42), []
    for di, d in enumerate(days):
        base = np.arange(12, dtype=np.float64) + 0.1 * di
        cand = base + 0.42 * rng.standard_normal(12)
        ortho = np.cos(np.arange(12, dtype=np.float64) * 1.7 + di)
        for ei in range(12):
            if suspend_e0 and ei == 0 and di in (2, 3):
                continue
            ent = f"E{ei:02d}"
            for fn, val in (
                ("f_cand", cand[ei] * scale_cand + shift_cand),
                ("f_ref1", base[ei] * scale_ref), ("f_ref2", ortho[ei]),
            ):
                rows.append({"date": d, "stock_code": ent, "factor_name": fn, "factor_value": float(val)})
    return rows


def _write_fv_duckdb(db: Path, rows: list[dict[str, Any]], *, market: bool = False) -> Path:
    ddl = (
        "CREATE TABLE market_factor_values (timestamp_utc TIMESTAMPTZ, instrument_id VARCHAR, "
        "factor_id VARCHAR, factor_value DOUBLE, frequency VARCHAR, session_view VARCHAR)"
        if market else "CREATE TABLE factor_values (date DATE, stock_code VARCHAR, factor_name VARCHAR, "
        "factor_value DOUBLE)"
    )
    ins = "INSERT INTO market_factor_values VALUES (?,?,?,?,'1d','RTH')" if market else (
        "INSERT INTO factor_values VALUES (?,?,?,?)"
    )
    recs = [(f"{r['date']}T14:30:00+00:00" if market else r["date"],
             r["stock_code"], r["factor_name"], r["factor_value"]) for r in rows]
    return _mk_db(db, ddl, ins, recs)


def _corr_req(
    sum_path: Path, prof: str, corr_ref: dict[str, Any], *, end: str = "2020-01-16", oos: bool = False,
) -> dict[str, Any]:
    ex: dict[str, Any] = {"inputs": {
        "daily_ic_ref": {"kind": "bar_evaluation_summary", "path": str(sum_path)}, "correlation_ref": corr_ref,
    }}
    if oos:
        ex.update({"allow_oos": True, "oos_exposure_ref": "oos:ref-bffafd44"})
    return _req("bar_evaluation_summary", sum_path, prof, end=end, extra=ex)


def _corr_setup(
    tmp_path: Path, prof_name: str, checks: list[dict[str, Any]], *, rows: list[dict[str, Any]] | None = None,
) -> tuple[Path, Path, Path]:
    pdir, sp, pj = tmp_path / "profs", tmp_path / "sum.json", tmp_path / "panel.json"
    pdir.mkdir(exist_ok=True)
    _prof(pdir, prof_name, checks)
    sp.write_text(json.dumps(_bar_summary(_IS_DAYS)), encoding="utf-8")
    pj_rows = rows if rows is not None else _panel_rows([d for d, _ in _IS_DAYS[:6]])
    pj.write_text(json.dumps({"rows": pj_rows}), "utf-8")
    return pdir, sp, pj


def test_pool_correlation_i1_i4_i7_invariants(tmp_path: Path) -> None:
    """I1 prefix invariance, I4 pool re-entry parity, and I7 positive affine invariance."""
    from scipy.stats import spearmanr

    is_days = [d for d, _ in _IS_DAYS[:6]]
    base_rows = _panel_rows(is_days, suspend_e0=True)
    pdir, sp, p_json = _corr_setup(
        tmp_path, "corr_p", [_chk("corr", "max_pool_correlation", "<=", 0.70)], rows=base_rows,
    )
    ref_base = {"kind": "factor_panel_json", "path": str(p_json), "pool_id": "pool_a",
                "candidate_factor": "f_cand", "reference_factors": ["f_ref2", "f_ref1"],
                "min_common_entities": 10, "min_valid_periods": 5}
    res_i4 = _eval_corr(
        "factor_panel_json", p_json, cand="f_cand", refs=["f_ref2", "f_ref1"],
        n=10, p=5, win=("2020-01-01", "2020-01-16"), pool_id="pool_a",
    )
    assert res_i4.max_abs_corr is not None and res_i4.most_correlated_factor == "f_ref1"
    for rname in ("f_ref1", "f_ref2"):
        rhos = [
            float(spearmanr(
                [r["factor_value"] for r in base_rows if r["date"] == d and r["factor_name"] == "f_cand"],
                [r["factor_value"] for r in base_rows if r["date"] == d and r["factor_name"] == rname],
            ).statistic) for d in is_days
        ]
        assert res_i4.per_factor_summary[rname]["corr"] == pytest.approx(sum(rhos) / len(rhos), abs=1e-12)
        assert res_i4.per_factor_summary[rname]["valid_periods"] == len(rhos)

    fut_rows = [{"date": "2020-01-25", "stock_code": f"E{i:02d}", "factor_name": fn, "factor_value": 1e6 * ((-1) ** i)}
                for i in range(12) for fn in ("f_cand", "f_ref1", "f_ref2")]
    p_fut, p_sc = tmp_path / "fut.json", tmp_path / "sc.json"
    p_fut.write_text(json.dumps({"rows": base_rows + fut_rows}), encoding="utf-8")
    vb = evaluate_gate_v2(_corr_req(sp, "corr_p", ref_base), profiles_dir=pdir).to_dict()
    vf = evaluate_gate_v2(_corr_req(sp, "corr_p", {**ref_base, "path": str(p_fut)}), profiles_dir=pdir).to_dict()
    assert vb["checks"]["corr"]["statistic"] == vf["checks"]["corr"]["statistic"]
    assert vb["checks"]["corr"]["details"]["most_correlated_factor"] == "f_ref1"
    for d in (vb, vf):
        d["checks"]["corr"]["details"]["reference_pool_identity"].pop("source_sha256")
        d["statistics"]["reference_pool_identity"].pop("source_sha256")
        d["statistics"]["reference_pool_identities_by_check"]["corr"].pop("source_sha256")
    assert _strip_verdict_hashes(vb) == _strip_verdict_hashes(vf)

    p_sc.write_text(json.dumps({"rows": _panel_rows(
        is_days, scale_cand=7.3, shift_cand=100.0, scale_ref=0.05, suspend_e0=True)}), encoding="utf-8")
    res_sc = _eval_corr(
        "factor_panel_json", p_sc, cand="f_cand", refs=["f_ref2", "f_ref1"],
        n=10, p=5, win=("2020-01-01", "2020-01-16"), pool_id="pool_a",
    )
    assert res_sc.max_abs_corr == pytest.approx(res_i4.max_abs_corr, abs=1e-12)


def _mk_db(path: Path, ddl: str, ins: str = "", rows: list[tuple[Any, ...]] = ()) -> Path:  # type: ignore[assignment]
    with duckdb.connect(str(path)) as con:
        con.execute(ddl)
        if ins and rows:
            con.executemany(ins, rows)
    return path


def _cli_corr(
    tmp_path: Path, capsys: Any, monkeypatch: Any, pdir: Path, req: dict[str, Any], *extra: str, rid: str = "r",
) -> tuple[int, dict[str, Any]]:
    from backtest_and_analysis.evaluation.gates import profiles as gp
    from tools.agent_harness import cli

    monkeypatch.setattr(gp, "DEFAULT_PROFILES_DIR", pdir)
    rp = tmp_path / f"{rid}.json"
    rp.write_text(json.dumps(req), encoding="utf-8")
    rc = cli.main(["gate-evaluate", "--request", str(rp), "--output-root", str(tmp_path / f"h_{rid}"), *extra])
    return rc, json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("mode,exp_rc,exp_status", [("block", 4, "rejected"), ("advisory", 0, "passed")])
def test_pool_correlation_block_vs_advisory_and_identity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
    mode: str, exp_rc: int, exp_status: str,
) -> None:
    """Counter-example #1 & #3: high corr rejects (rc=4) or logs advisory (rc=0) with reference_pool_identity."""
    from tools.agent_harness.run_result import validate_execution_result_payload, validate_gate_verdict

    pdir, sp, _ = _corr_setup(tmp_path, f"p_{mode}", [
        _chk("ic", "is_mean_ic", ">", 0.02), _chk("corr", "max_pool_correlation", "<=", 0.70, mode=mode),
    ])
    csv_p, rows = tmp_path / "panel.csv", _panel_rows([d for d, _ in _IS_DAYS[:6]])
    csv_p.write_text(
        "date,stock_code,factor_name,factor_value\n"
        + "\n".join(f"{r['date']},{r['stock_code']},{r['factor_name']},{r['factor_value']}" for r in rows) + "\n",
        encoding="utf-8",
    )
    req = _corr_req(sp, f"p_{mode}", {
        "kind": "factor_panel_csv", "path": str(csv_p), "pool_id": "synth_pool",
        "candidate_factor": "f_cand", "reference_factors": ["f_ref2", "f_ref1"],
        "min_common_entities": 10, "min_valid_periods": 5,
    })
    rc, raw_out = _cli_corr(tmp_path, capsys, monkeypatch, pdir, req, "--run-id", mode, rid=mode)
    assert rc == exp_rc
    verdict = validate_execution_result_payload(raw_out, require_succeeded=(exp_rc == 0))["gate_verdict"]
    validate_gate_verdict(verdict)
    assert verdict["status"] == exp_status and verdict["checks"]["corr"]["statistic"] > 0.70
    ident = verdict["statistics"]["reference_pool_identity"]
    assert ident == verdict["checks"]["corr"]["details"]["reference_pool_identity"]
    assert ident["pool_id"] == "synth_pool" and ident["reference_factors"] == ["f_ref1", "f_ref2"]
    assert ident["correlation_mode"] == "daily_cross_sectional_spearman" and len(ident["reference_set_sha256"]) == 64
    assert (len(verdict["advisory_findings"]) == 1) if mode == "advisory" else (verdict["advisory_findings"] == [])


@pytest.mark.parametrize("case", ["empty_pool", "short_periods", "missing_ref", "missing_candidate"])
def test_pool_correlation_indeterminate_exit_5(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    """Counter-example #2: empty pool, insufficient periods, missing ref/candidate yield indeterminate (rc=5)."""
    from tools.agent_harness.run_result import validate_execution_result_payload, validate_gate_verdict

    pdir, sp, pj = _corr_setup(tmp_path, "p_indet", [_chk("corr", "max_pool_correlation", "<=", 0.70)])
    req = _req("bar_evaluation_summary", sp, "p_indet")
    if case != "missing_ref":
        req["inputs"]["correlation_ref"] = {
            "kind": "factor_panel_json", "path": str(pj),
            "candidate_factor": "absent_f" if case == "missing_candidate" else "f_cand",
            "reference_factors": [] if case == "empty_pool" else ["f_ref1"],
            "min_common_entities": 10, "min_valid_periods": 99 if case == "short_periods" else 5,
        }
    rc, out = _cli_corr(tmp_path, capsys, monkeypatch, pdir, req, "--run-id", case, rid=case)
    assert rc == 5
    verdict = validate_execution_result_payload(out, require_succeeded=False)["gate_verdict"]
    validate_gate_verdict(verdict)
    assert verdict["status"] == "indeterminate" and verdict["checks"]["corr"]["statistic"] is None


@pytest.mark.parametrize("market", [False, True])
def test_pool_correlation_duckdb_readonly_wal_and_write_guards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, market: bool,
) -> None:
    """Counter-example #4: DuckDB SHA-256 immutable, non-empty WAL blocks, and --json-out protects DB/WAL."""
    pdir, sp, _ = _corr_setup(tmp_path, "p_db", [_chk("corr", "max_pool_correlation", "<=", 1.0)])
    db = _write_fv_duckdb(tmp_path / "fv.duckdb", _panel_rows([d for d, _ in _IS_DAYS[:6]]), market=market)
    before, corr_kind = _sha(db), ("duckdb_market_factor_values" if market else "duckdb_factor_values")
    req_d = _corr_req(sp, "p_db", {
        "kind": corr_kind, "path": str(db), "candidate_factor": "f_cand", "reference_factors": ["f_ref1", "f_ref2"],
        "min_common_entities": 10, "min_valid_periods": 5})
    assert evaluate_gate_v2(req_d, profiles_dir=pdir).status == "passed" and _sha(db) == before
    rc0, dry = _cli_corr(tmp_path, capsys, monkeypatch, pdir, req_d, "--dry-run", rid="d1")
    rc2, blk = _cli_corr(tmp_path, capsys, monkeypatch, pdir, req_d, "--json-out", str(db), rid="d2")
    assert rc0 == 0 and dry["metrics"]["correlation_ref"]["kind"] == corr_kind
    assert rc2 == 2 and blk["metrics"]["error_code"] == "GATE_PROTECTED_PATH_CONFLICT" and _sha(db) == before
    Path(f"{db}.wal").write_bytes(b"dirty-wal")
    v_wal = evaluate_gate_v2(req_d, profiles_dir=pdir)
    assert v_wal.status == "evidence_blocked" and v_wal.reason == "evidence_wal_present" and _sha(db) == before


def test_pool_correlation_profile_validation_and_templates(tmp_path: Path) -> None:
    for bad_op, bad_thr in [(">", 0.7), (">=", 0.7), ("<=", 1.2), ("<=", -0.1), ("<", 0.0)]:
        _prof(tmp_path, "bad_corr", [_chk("c", "max_pool_correlation", bad_op, bad_thr)])
        with pytest.raises(GateValidationError):
            load_gate_profile("bad_corr", profiles_dir=tmp_path)


def test_corr_no_cross_timestamp_pair(tmp_path: Path) -> None:
    from backtest_and_analysis.evaluation.gates import CorrelationRefV2, GateWindow, evaluate_pool_correlation

    p = tmp_path / "p.json"
    rows = [
        dict(timestamp_utc=f"2024-01-02T{hour}:00:00Z", instrument_id=str(i), factor_id=f, factor_value=i)
        for f, hour in [("c", "10"), ("r", "14")] for i in range(3)
    ]
    p.write_text(json.dumps(rows), encoding="utf-8")
    ref = CorrelationRefV2("factor_panel_json", str(p), "c", ("r",), min_common_entities=3, min_valid_periods=1)
    assert evaluate_pool_correlation(ref, GateWindow("2024-01-02", "2024-01-02")).max_abs_corr is None


def _eval_corr(
    kind: str, path: Path, *, cand: str = "c", refs: list[str] | tuple[str, ...] = ("r",),
    n: int = 4, p: int = 1, win: tuple[str, str] = ("2024-01-02", "2024-01-02"),
    te_bound: Any = None, **extra: Any,
):
    from backtest_and_analysis.evaluation.gates import GateWindow, evaluate_pool_correlation
    from backtest_and_analysis.evaluation.gates.correlation import parse_correlation_ref_v2

    ref = parse_correlation_ref_v2({
        "kind": kind, "path": str(path), "candidate_factor": cand,
        "reference_factors": list(refs), "min_common_entities": n, "min_valid_periods": p, **extra,
    })
    return evaluate_pool_correlation(ref, GateWindow(win[0], win[1]), te_bound=te_bound)


def test_corr_same_day_timestamps_order_and_duplicates(tmp_path: Path) -> None:
    """B1: Same-day distinct timestamps stay separated; duplicates are fail-closed or created_at-resolved."""
    rows = [
        dict(timestamp_utc=f"2024-01-02T{h}:00:00Z", instrument_id=str(i), factor_id=f,
             factor_value=(3 - i if (h == "14" and f == "r") else i))
        for h in ("10", "14") for f in ("c", "r") for i in range(4)
    ]
    p1, p2, dup_p = tmp_path / "fwd.json", tmp_path / "rev.json", tmp_path / "dup.json"
    p1.write_text(json.dumps(rows), encoding="utf-8")
    p2.write_text(json.dumps(list(reversed(rows))), encoding="utf-8")
    dup_p.write_text(json.dumps([*rows, rows[0]]), encoding="utf-8")
    r_fwd, r_rev = _eval_corr("factor_panel_json", p1, p=2), _eval_corr("factor_panel_json", p2, p=2)
    assert r_fwd.per_factor_summary["r"] == {"corr": pytest.approx(0.0, abs=1e-12),
                                             "abs_corr": pytest.approx(0.0, abs=1e-12), "valid_periods": 2}
    assert r_rev.per_factor_summary == r_fwd.per_factor_summary
    assert _eval_corr("factor_panel_json", dup_p).blocked_reason == "duplicate_factor_observation"

    db_noc = _mk_db(
        tmp_path / "noc.duckdb", "CREATE TABLE factor_values (date DATE, stock_code VARCHAR, "
        "factor_name VARCHAR, factor_value DOUBLE)", "INSERT INTO factor_values VALUES (?, ?, ?, ?)",
        [*[("2024-01-02", str(i), f, float(i)) for f in ("c", "r") for i in range(4)], ("2024-01-02", "0", "r", 99.0)],
    )
    assert _eval_corr("duckdb_factor_values", db_noc).blocked_reason == "duplicate_factor_observation"
    db_ver = _mk_db(
        tmp_path / "ver.duckdb", "CREATE TABLE factor_values (date DATE, stock_code VARCHAR, factor_name VARCHAR, "
        "factor_value DOUBLE, created_at TIMESTAMP)", "INSERT INTO factor_values VALUES (?, ?, ?, ?, ?)", [
            *[("2024-01-02", str(i), "c", float(i), "2024-01-02 09:00:00") for i in range(4)],
            *[("2024-01-02", str(i), "r", float(3 - i), "2024-01-02 09:00:00") for i in range(4)],
            *[("2024-01-02", str(i), "r", float(i), "2024-01-02 10:00:00") for i in range(4)],
        ],
    )
    assert _eval_corr("duckdb_factor_values", db_ver).per_factor_summary["r"]["corr"] == pytest.approx(1.0, abs=1e-12)
    with duckdb.connect(str(db_ver)) as con:
        con.execute("INSERT INTO factor_values VALUES ('2024-01-02', '0', 'r', 42.0, '2024-01-02 10:00:00')")
    assert _eval_corr("duckdb_factor_values", db_ver).blocked_reason == "duplicate_factor_observation"


def test_corr_market_ns_training(tmp_path: Path) -> None:
    from backtest_and_analysis.evaluation.gates import GateWindow, evaluate_pool_correlation
    from backtest_and_analysis.evaluation.gates.correlation import parse_correlation_ref_v2
    from backtest_and_analysis.evaluation.gates.generic import _parse_split_bound

    db = _mk_db(
        tmp_path / "m.duckdb",
        "CREATE TABLE market_factor_values (timestamp_utc TIMESTAMP_NS, instrument_id VARCHAR, "
        "factor_id VARCHAR, factor_value DOUBLE)",
        "INSERT INTO market_factor_values VALUES (?,?,?,?)", [
            *[("2024-01-02 10:00:00", str(i), f, float(i)) for i in range(3) for f in ("c", "r")],
            *[("2024-01-02 15:00:00", str(i), f, float(10 - i if f == "r" else i))
              for i in range(3) for f in ("c", "r")],
            ("2024-01-02 15:00:00", "0", "r", 999.0),
        ],
    )
    ref = parse_correlation_ref_v2(dict(
        kind="duckdb_market_factor_values", path=str(db), candidate_factor="c",
        reference_factors=["r"], min_common_entities=3, min_valid_periods=1,
    ))
    te = _parse_split_bound("2024-01-02T13:00:00Z")
    res_m = evaluate_pool_correlation(ref, GateWindow("2024-01-02", "2024-01-02"), te_bound=te)
    assert res_m.max_abs_corr == pytest.approx(1.0, abs=1e-12)
    db_date = _mk_db(
        tmp_path / "d_only.duckdb",
        "CREATE TABLE factor_values (date DATE, stock_code VARCHAR, factor_name VARCHAR, factor_value DOUBLE)",
        "INSERT INTO factor_values VALUES (?, ?, ?, ?)",
        [("2024-01-02", str(i), f, float(i)) for i in range(3) for f in ("c", "r")],
    )
    res_d = _eval_corr("duckdb_factor_values", db_date, n=3, te_bound=te)
    assert res_d.max_abs_corr is None and res_d.indeterminate_reason == "split_coverage_unverified"


@pytest.mark.parametrize("bad", ["factor_a", 123, {"r": 1}, None])
def test_corr_ref_rejects_non_list(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, bad: Any,
) -> None:
    from backtest_and_analysis.evaluation.gates import CorrelationRefV2
    from backtest_and_analysis.evaluation.gates.correlation import parse_correlation_ref_v2

    with pytest.raises(GateValidationError):
        parse_correlation_ref_v2(dict(
            kind="factor_panel_json", path="p.json", candidate_factor="c", reference_factors=bad,
        ))
    with pytest.raises(GateValidationError):
        parse_correlation_ref_v2(dict(kind="factor_panel_json", path="p.json", reference_factors=["r"]))
    assert CorrelationRefV2("duckdb_market_factor_values", "m.duckdb", "c").table == "market_factor_values"
    pdir, sp, pj = _corr_setup(tmp_path, "p_b3", [_chk("corr", "max_pool_correlation", "<=", 0.7)])
    rc, out = _cli_corr(tmp_path, capsys, monkeypatch, pdir, _corr_req(sp, "p_b3", {
        "kind": "factor_panel_json", "path": str(pj), "reference_factors": ["f_ref1"],
    }), rid="b3")
    assert rc == 2 and out["metrics"]["error_code"] == "GATE_REQUEST_INVALID"


def test_corr_market_identity_binding_and_filters(tmp_path: Path) -> None:
    """B4: Reject ambiguous hashes, missing filter cols, and verify mixed hash/id + explicit resolution."""
    h_c, h_r1, h_r2 = "a" * 64, "b" * 64, "c" * 64
    db = _mk_db(
        tmp_path / "mkt_id.duckdb",
        "CREATE TABLE market_factor_values (timestamp_utc TIMESTAMP_NS, instrument_id VARCHAR, factor_id VARCHAR, "
        "factor_identity_hash VARCHAR, frequency VARCHAR, session_view VARCHAR, factor_value DOUBLE)",
        "INSERT INTO market_factor_values VALUES (?, ?, ?, ?, ?, ?, ?)", [
            *[("2024-01-02 10:00:00", f"S{i}", "f_cand", h_c, "1d", "RTH", float(i)) for i in range(4)],
            *[("2024-01-02 10:00:00", f"S{i}", "f_ref", h_r1, "1d", "RTH", float(i)) for i in range(4)],
            *[("2024-01-02 10:00:00", f"S{i}", "f_ref", h_r2, "15m", "ETH", float(3 - i)) for i in range(4)],
        ],
    )
    kw = dict(cand="f_cand", refs=["f_ref"])
    assert _eval_corr("duckdb_market_factor_values", db, **kw).blocked_reason == "ambiguous_factor_identity"
    miss_col = _eval_corr("duckdb_market_factor_values", db, slot_id="cn", **kw)
    assert miss_col.blocked_reason == "missing_required_columns"
    narrow = _eval_corr("duckdb_market_factor_values", db, cand=h_c, refs=["f_ref"], frequency="1d", session_view="RTH")
    assert narrow.max_abs_corr == pytest.approx(1.0, abs=1e-12)
    assert narrow.reference_pool_identity["resolved_factor_identities"] == {h_c: h_c, "f_ref": h_r1}
    bound = _eval_corr("duckdb_market_factor_values", db, factor_identity_hashes={"f_ref": h_r2}, **kw)
    assert bound.reference_pool_identity["resolved_factor_identities"] == {"f_cand": h_c, "f_ref": h_r2}


def test_corr_view_rejection_all_status_identity_and_non_duckdb_wal_guard(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B5 & B6: Reject SQL views, keep identity across empty/blocked/multi-segment, guard non-.duckdb WAL."""
    db_v = _mk_db(
        tmp_path / "view_panel.db",
        "CREATE TABLE base_t (timestamp_utc TIMESTAMP_NS, instrument_id VARCHAR, "
        "factor_id VARCHAR, factor_value DOUBLE); CREATE VIEW market_factor_values AS SELECT * FROM base_t",
    )
    assert _eval_corr("duckdb_market_factor_values", db_v, n=3).blocked_reason == "evidence_unfrozen_view"

    pdir, sp, _ = _corr_setup(tmp_path, "p_multi", [
        _chk("corr_is", "max_pool_correlation", "<=", 1.0, seg="is"),
        _chk("corr_oos", "max_pool_correlation", "<=", 1.0, seg="oos"),
    ])
    db_phys = tmp_path / "custom_panel.db"
    _write_fv_duckdb(db_phys, [*_panel_rows([d for d, _ in _IS_DAYS[:6]]), *_panel_rows(["2020-01-20", "2020-01-21"])])
    sp.write_text(json.dumps(_bar_summary(_IS_DAYS, oos_rows=[("2020-01-20", 0.04), ("2020-01-21", 0.05)])), "utf-8")
    cref = {"kind": "duckdb_factor_values", "path": str(db_phys), "candidate_factor": "f_cand",
            "reference_factors": ["f_ref1"], "min_common_entities": 10, "min_valid_periods": 2}
    v_multi = evaluate_gate_v2(_corr_req(sp, "p_multi", cref, end="2020-01-25", oos=True), profiles_dir=pdir)
    by_chk = v_multi.statistics["reference_pool_identities_by_check"]
    assert v_multi.status == "passed" and set(by_chk) == {"corr_is", "corr_oos"}
    assert by_chk["corr_is"]["window"]["end"] == "2020-01-16" and by_chk["corr_oos"]["window"]["start"] == "2020-01-17"

    req_emp = _corr_req(sp, "p_multi", cref, end="2020-01-15", oos=True)
    v_emp = evaluate_gate_v2(req_emp, profiles_dir=pdir)
    assert v_emp.status == "indeterminate"
    assert v_emp.checks["corr_oos"].details["reference_pool_identity"]["source_sha256"] is None
    assert v_emp.checks["corr_oos"].details["reference_pool_identity"]["window"]["start"] is None

    v_blk = evaluate_gate_v2(_corr_req(tmp_path / "missing_sum.json", "p_multi", cref, oos=True), profiles_dir=pdir)
    assert v_blk.status == "evidence_blocked"
    assert v_blk.checks["corr_is"].details["reference_pool_identity"]["source_sha256"] is None
    assert set(v_blk.statistics["reference_pool_identities_by_check"]) == {"corr_is", "corr_oos"}

    rc_wal, wal_out = _cli_corr(tmp_path, capsys, monkeypatch, pdir, req_emp, "--json-out", f"{db_phys}.wal", rid="w")
    assert rc_wal == 2 and wal_out["metrics"]["error_code"] == "GATE_PROTECTED_PATH_CONFLICT"


@pytest.mark.parametrize("kind", ["factor_panel_json", "duckdb_market_factor_values"])
def test_corr_disjoint_nanoseconds(tmp_path: Path, kind: str) -> None:
    from backtest_and_analysis.evaluation.gates.generic import _parse_split_bound

    rows = [
        (f"2024-01-02T10:00:00.00000000{n}", str(i), f, float(i))
        for f, n in [("c", 1), ("r", 2)] for i in range(3)
    ]
    if kind == "factor_panel_json":
        p = tmp_path / "panel.json"
        p.write_text(json.dumps([
            dict(timestamp_utc=f"{t}Z", instrument_id=e, factor_id=f, factor_value=v) for t, e, f, v in rows
        ]), encoding="utf-8")
    else:
        p = _mk_db(
            tmp_path / "panel.duckdb",
            "CREATE TABLE market_factor_values(timestamp_utc TIMESTAMP_NS,"
            "instrument_id VARCHAR,factor_id VARCHAR,factor_value DOUBLE)",
            "INSERT INTO market_factor_values VALUES (?,?,?,?)", rows,
        )
    result = _eval_corr(kind, p, n=3)
    assert result.max_abs_corr is None
    assert result.per_factor_summary["r"]["valid_periods"] == 0

    if kind == "duckdb_market_factor_values":
        db_ns = _mk_db(
            tmp_path / "ns_bound.duckdb",
            "CREATE TABLE market_factor_values(timestamp_utc TIMESTAMP_NS,"
            "instrument_id VARCHAR,factor_id VARCHAR,factor_value DOUBLE)",
            "INSERT INTO market_factor_values VALUES (?,?,?,?)", [
                *[("2024-01-02 10:00:00.000000001", str(i), f, float(i)) for f in ("c", "r") for i in range(3)],
                *[("2024-01-02 10:00:00.000000002", str(i), "r", float(2 - i)) for i in range(3)],
                ("2024-01-02 10:00:00.000000002", "0", "r", 99.0),
            ],
        )
        ns_cut = _parse_split_bound("2024-01-02T10:00:00.000000001Z")
        res_ns = _eval_corr("duckdb_market_factor_values", db_ns, n=3, te_bound=ns_cut)
        assert res_ns.max_abs_corr == pytest.approx(1.0, abs=1e-12)


def test_corr_conflicting_older_version(tmp_path: Path) -> None:
    db = _mk_db(
        tmp_path / "versions.duckdb",
        "CREATE TABLE factor_values(date DATE, stock_code VARCHAR,"
        "factor_name VARCHAR,factor_value DOUBLE,created_at TIMESTAMP)",
        "INSERT INTO factor_values VALUES (?,?,?,?,?)",
        [("2024-01-02", str(i), f, float(i), "2024-01-02 11:00:00") for f in ("c", "r") for i in range(3)]
        + [("2024-01-02", "0", "r", v, "2024-01-02 10:00:00") for v in (1.0, 2.0)],
    )
    assert _eval_corr("duckdb_factor_values", db, n=3).blocked_reason == "duplicate_factor_observation"


def test_corr_tabular_binding_requires_evidence(tmp_path: Path) -> None:
    p = tmp_path / "panel.json"
    p.write_text(json.dumps([
        dict(date="2024-01-02", stock_code=str(i), factor_name=f, factor_value=i)
        for f in ("c", "r") for i in range(3)
    ]), encoding="utf-8")
    result = _eval_corr("factor_panel_json", p, n=3, factor_identity_hashes={"r": "b" * 64})
    assert result.blocked_reason == "missing_required_columns"
    assert result.max_abs_corr is None
    assert result.reference_pool_identity["resolved_factor_identities"] is None

    h_c, h_r1, h_r2 = "a" * 64, "b" * 64, "c" * 64
    p_with_hash = tmp_path / "panel_hash.json"
    p_with_hash.write_text(json.dumps([
        *[dict(date="2024-01-02", stock_code=str(i), factor_id="c", factor_identity_hash=h_c, factor_value=i)
          for i in range(3)],
        *[dict(date="2024-01-02", stock_code=str(i), factor_id="r", factor_identity_hash=h_r1, factor_value=i)
          for i in range(3)],
        *[dict(date="2024-01-02", stock_code=str(i), factor_id="r", factor_identity_hash=h_r2, factor_value=2 - i)
          for i in range(3)],
    ]), encoding="utf-8")
    res_b = _eval_corr("factor_panel_json", p_with_hash, n=3, factor_identity_hashes={"r": h_r2})
    assert res_b.per_factor_summary["r"]["corr"] == pytest.approx(-1.0, abs=1e-12)
    assert res_b.reference_pool_identity["resolved_factor_identities"] == {"c": h_c, "r": h_r2}


def test_corr_ns_midnight_segment(tmp_path: Path) -> None:
    day = "2024-01-02"
    te, os = [f"{day}T00:00:00.00000000{n}Z" for n in (1, 3)]
    clocks = {"train_end": te, "oos_start": os}
    sp, panel = tmp_path / "summary.json", tmp_path / "panel.json"
    sp.write_text(json.dumps({
        "result_schema_version": "bar_evaluation.v2", "analysis_mode": "cross_sectional", "frequency": "1d",
        "cross_sections": [dict(
            frequency="1d", horizon_bars=1, signal_timestamp=te,
            valid_count=3, valid_instruments=3, spearman_ic=0.5,
        )],
        "splits": {"train": clocks, "oos": clocks},
    }), encoding="utf-8")
    panel.write_text(json.dumps([
        dict(timestamp_utc=te, instrument_id=str(i), factor_id=f, factor_value=i)
        for f in ("c", "r") for i in range(3)
    ]), encoding="utf-8")
    _prof(tmp_path, "p", [_chk("corr", "max_pool_correlation", "<=", 0.7)])
    req = _req("bar_evaluation_summary", sp, start=day, end=day)
    req["inputs"]["correlation_ref"] = dict(
        kind="factor_panel_json", path=str(panel), candidate_factor="c",
        reference_factors=["r"], min_common_entities=3, min_valid_periods=1,
    )
    verdict = evaluate_gate_v2(req, profiles_dir=tmp_path)
    assert verdict.status == "rejected"
    assert verdict.checks["corr"].statistic == pytest.approx(1.0, abs=1e-12)


def test_ns_split_matches_train_endpoint() -> None:
    from backtest_and_analysis.evaluation.gates.generic import (
        _bounds_ordered, _parse_row_ts_utc, _parse_split_bound, _row_matches_split,
    )

    t = "2024-01-02T10:00:00.000000001Z"
    te = _parse_split_bound(t)
    os = _parse_split_bound("2024-01-02T10:00:00.000000003Z")
    assert te is not None and os is not None
    assert _bounds_ordered(te, os)
    assert _row_matches_split("2024-01-02", _parse_row_ts_utc(t), "train", te, os)


def test_date_only_window_end_beyond_ns_range(tmp_path: Path) -> None:
    _prof(tmp_path, "p", [_chk("ic", "mean_ic", ">", 0.02)])
    p = tmp_path / "s.json"
    p.write_text(json.dumps({
        "result_schema_version": "bar_evaluation.v2",
        "analysis_mode": "cross_sectional", "frequency": "1d",
        "cross_sections": _cs_list([("2020-01-02", 0.05)]),
        "splits": {"train": {"train_end": "2020-01-16", "oos_start": "2020-01-17"}},
    }), encoding="utf-8")
    req = _req("bar_evaluation_summary", p, end="2300-01-01")
    verdict = evaluate_gate_v2(req, profiles_dir=tmp_path)
    assert verdict.status == "passed"
    assert verdict.checks["ic"].statistic == pytest.approx(0.05)


@pytest.mark.parametrize("thr,exp_status,exp_reason", [
    (1.0, "indeterminate", "reference_factor_unestimable"),
    (0.70, "rejected", "corr_failed"),
])
def test_cb1_partial_unestimable_pool_correlation(
    tmp_path: Path, thr: float, exp_status: str, exp_reason: str,
) -> None:
    rows = [r for r in _panel_rows([d for d, _ in _IS_DAYS[:6]]) if r["factor_name"] != "f_ref2"]
    pdir, sp, pj = _corr_setup(tmp_path, "p_cb1", [_chk("corr", "max_pool_correlation", "<=", thr)], rows=rows)
    req = _corr_req(sp, "p_cb1", {
        "kind": "factor_panel_json", "path": str(pj), "candidate_factor": "f_cand",
        "reference_factors": ["f_ref2", "f_ref1"], "min_common_entities": 10, "min_valid_periods": 5,
    })
    v = evaluate_gate_v2(req, profiles_dir=pdir)
    det = v.checks["corr"].details
    assert v.status == exp_status and v.reason == exp_reason
    assert det["unestimable_factors"] == ["f_ref2"] and det["observed_max_abs_corr"] > 0.70
    assert det["per_factor_summary"]["f_ref2"]["abs_corr"] is None
    assert (v.checks["corr"].statistic is None) if exp_status == "indeterminate" else (
        v.checks["corr"].statistic == pytest.approx(det["observed_max_abs_corr"])
    )


@pytest.mark.parametrize("wrapper,extra_kv", [
    ("evaluation_ref", {"thresholds": {"x": 1}}),
    ("daily_ic_ref", {"overrides": {"x": 1}}),
    ("source", {"checks": ["is_mean_ic"]}),
    ("evaluation_ref", {"unknown_key": 1}),
    ("flat", {"threshold_overrides": {"x": 1}}),
    ("flat", {"bogus_key": 1}),
])
def test_cb2_input_ref_overrides_and_unknown_fields_rejected(
    tmp_path: Path, wrapper: str, extra_kv: dict[str, Any],
) -> None:
    ic = tmp_path / "ic.csv"
    ic.write_text("date,ic\n2020-01-02,0.05\n", encoding="utf-8")
    _prof(tmp_path, "p", [_chk("ic", "is_mean_ic", ">", 0.02)])
    base_ref = {"kind": "daily_ic_csv", "path": str(ic), **extra_kv}
    inputs = base_ref if wrapper == "flat" else {wrapper: base_ref}
    req = {**_req("daily_ic_csv", ic), "inputs": inputs}
    with pytest.raises(GateValidationError):
        validate_gate_request_v2(req, profiles_dir=tmp_path)


@pytest.mark.parametrize("kind", ["daily_ic_csv", "daily_ic_json"])
def test_cb4_single_column_daily_ic_multi_horizon_rejected(tmp_path: Path, kind: str) -> None:
    p = tmp_path / ("ic.csv" if kind == "daily_ic_csv" else "ic.json")
    p.write_text("date,ic\n2020-01-02,0.05\n" if kind == "daily_ic_csv"
                 else json.dumps([{"date": "2020-01-02", "ic": 0.05}]), encoding="utf-8")
    _prof(tmp_path, "mh", [_chk("c1", "is_mean_ic", ">", 0.02, h=1), _chk("c2", "mean_ic", ">", 0.02, h=5)])
    with pytest.raises(GateValidationError):
        validate_gate_request_v2(_req(kind, p, "mh"), profiles_dir=tmp_path)
    _prof(tmp_path, "mc", [
        _chk("c1", "is_mean_ic", ">", 0.02, h=1), _chk("c2", "max_pool_correlation", "<=", 0.7, h=5),
    ])
    assert validate_gate_request_v2(_req(kind, p, "mc"), profiles_dir=tmp_path).profile == "mc"


@pytest.mark.parametrize("mode,ic_val,exp_status", [
    ("cross_sectional", 0.05, "passed"),
    ("cross_sectional", 0.01, "rejected"),
    ("time_series", 0.05, "passed"),
    ("time_series", 0.01, "rejected"),
])
def test_cb3_summary_fallback_no_cross_sections(
    tmp_path: Path, mode: str, ic_val: float, exp_status: str,
) -> None:
    _prof(tmp_path, "p", [_chk("ic", "is_mean_ic", ">", 0.03)])
    s = _bar_summary(_IS_DAYS)
    s["analysis_mode"] = mode
    s["cross_sections"] = []
    s["splits"]["train"]["horizons"][0]["ic"] = (
        {"mean": ic_val, "n_valid": 14} if mode == "cross_sectional"
        else {"spearman_ic": ic_val, "sample_count": 14}
    )
    p = tmp_path / "s.json"
    p.write_text(json.dumps(s), encoding="utf-8")
    v = evaluate_gate_v2(_req("bar_evaluation_summary", p), profiles_dir=tmp_path)
    assert v.status == exp_status and v.checks["ic"].statistic == pytest.approx(ic_val)


@pytest.mark.parametrize("mode,exp_status,exp_rc", [
    ("block", "indeterminate", 5),
    ("advisory", "passed", 0),
])
def test_cb5_bar_zero_valid_ic_significance_maps_to_indeterminate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
    mode: str, exp_status: str, exp_rc: int,
) -> None:
    pdir, sp, _ = _corr_setup(tmp_path, "p_sig", [
        _chk("n", "valid_cross_sections", ">=", 0),
        _chk("sig", "ic_significance", "alpha", 0.05, mode=mode),
    ])
    s = _bar_summary([(d, float("nan")) for d, _ in _IS_DAYS[:5]])
    s["splits"]["train"]["horizons"][0]["ic"].update({"mean": None, "n_valid": 0})
    sp.write_text(json.dumps(s), encoding="utf-8")
    rc, out = _cli_corr(tmp_path, capsys, monkeypatch, pdir, _req("bar_evaluation_summary", sp, "p_sig"), rid=mode)
    assert rc == exp_rc and out["gate_verdict"]["status"] == exp_status
    assert out["gate_verdict"]["checks"]["sig"]["status"] == "indeterminate"
    assert out["gate_verdict"]["calibration_status"] == "uncalibrated"


@pytest.mark.parametrize("case,exp_status,exp_reason,exp_rc", [
    ("all_nan", "indeterminate", "no_valid_cross_sections", 5),
    ("zero_mean", "rejected", "zero_mean_ic_direction_undefined", 4),
])
def test_cb6_auto_direction_missing_vs_zero_mean(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
    case: str, exp_status: str, exp_reason: str, exp_rc: int,
) -> None:
    pdir, sp, _ = _corr_setup(tmp_path, "p_dir", [_chk("ic", "is_mean_ic", ">", 0.02)])
    rows = [(d, float("nan")) for d, _ in _IS_DAYS[:4]] if case == "all_nan" else [
        ("2020-01-02", 0.04), ("2020-01-03", -0.04),
    ]
    s = _bar_summary(rows)
    if case == "all_nan":
        s["splits"]["train"]["horizons"][0]["ic"].update({"mean": None, "n_valid": 0})
    sp.write_text(json.dumps(s), encoding="utf-8")
    rc, out = _cli_corr(
        tmp_path, capsys, monkeypatch, pdir,
        _req("bar_evaluation_summary", sp, "p_dir", direction="auto_from_is_mean_ic"), rid=case,
    )
    assert rc == exp_rc and out["gate_verdict"]["status"] == exp_status and out["gate_verdict"]["reason"] == exp_reason


@pytest.mark.parametrize("tr_ic,oos_ic,exp_status,exp_stat", [
    (0.08, 0.06, "passed", 0.75),
    (1e-13, 0.05, "indeterminate", None),
])
def test_cb7_oos_retention_time_series_and_tiny_denom(
    tmp_path: Path, tr_ic: float, oos_ic: float, exp_status: str, exp_stat: float | None,
) -> None:
    _prof(tmp_path, "p", [_chk("ret", "oos_retention", ">=", 0.5, seg="oos")])
    s = _bar_summary(_IS_DAYS, oos_rows=_OOS_DAYS)
    s["analysis_mode"] = "time_series"
    s["splits"]["train"]["horizons"][0]["ic"] = {"spearman_ic": tr_ic, "sample_count": 14}
    s["splits"]["oos"]["horizons"][0]["ic"] = {"spearman_ic": oos_ic, "sample_count": 2}
    p = tmp_path / "ts.json"
    p.write_text(json.dumps(s), encoding="utf-8")
    v = evaluate_gate_v2(_req(
        "bar_evaluation_summary", p, end="2020-01-22",
        extra={"allow_oos": True, "oos_exposure_ref": "oos-ts"},
    ), profiles_dir=tmp_path)
    assert v.status == exp_status
    if exp_stat is None:
        assert v.reason == "oos_retention_unavailable" and v.checks["ret"].statistic is None
    else:
        assert v.checks["ret"].statistic == pytest.approx(exp_stat)


@pytest.mark.parametrize("cfg,req_dir,exp_status,exp_reason", [
    ({"direction": -1}, -1, "passed", "all_checks_passed"),
    ({"direction": 1}, -1, "indeterminate", "portfolio_direction_mismatch"),
    ({}, -1, "indeterminate", "portfolio_direction_mismatch"),
    ({"direction": 1}, "auto_from_is_mean_ic", "rejected", "zero_mean_ic_direction_undefined"),
])
def test_cb8_portfolio_evaluation_direction_parity(
    tmp_path: Path, cfg: dict[str, Any], req_dir: Any, exp_status: str, exp_reason: str,
) -> None:
    _prof(tmp_path, "p", [_chk("sh", "sharpe", ">=", 1.0)])
    rows = [("2020-01-02", 0.04), ("2020-01-03", -0.04)] if req_dir == "auto_from_is_mean_ic" else _IS_DAYS
    s = _bar_summary(rows)
    if cfg:
        s["config"] = cfg
    p = tmp_path / "s.json"
    p.write_text(json.dumps(s), encoding="utf-8")
    v = evaluate_gate_v2(_req("bar_evaluation_summary", p, direction=req_dir), profiles_dir=tmp_path)
    assert v.status == exp_status and v.reason == exp_reason
    assert v.checks["sh"].conventions["evaluation_direction"] == cfg.get("direction")


@pytest.mark.parametrize("buckets,req_q", [
    ({"1": {"mean": -0.01}, "2": {"mean": None}, "3": {"mean": 0.01}}, None),
    ({"1": {"mean": -0.01}, "3": {"mean": 0.01}}, None),
    ({"1": {"mean": -0.01}, "2": {"mean": 0.0}, "3": {"mean": 0.01}}, 5),
])
def test_cb11_quantile_monotonicity_requires_full_buckets(
    tmp_path: Path, buckets: dict[str, Any], req_q: int | None,
) -> None:
    _prof(tmp_path, "p", [_chk("mo", "quantile_monotonicity", ">=", 0.9)])
    s = _bar_summary(_IS_DAYS)
    hr = s["splits"]["train"]["horizons"][0]
    hr["buckets"] = buckets
    if req_q is not None:
        hr["requested_quantiles"] = req_q
    p = tmp_path / "s.json"
    p.write_text(json.dumps(s), encoding="utf-8")
    v = evaluate_gate_v2(_req("bar_evaluation_summary", p), profiles_dir=tmp_path)
    assert v.status == "indeterminate" and v.reason == "quantile_monotonicity_missing"
    assert v.checks["mo"].statistic is None


@pytest.mark.parametrize("direction,status", [(1, "indeterminate"), (-1, "passed")])
def test_cb8_db_direction_parity(tmp_path: Path, direction: int, status: str) -> None:
    _prof(tmp_path, "p", [_chk("sh", "sharpe", ">=", 1.0)])
    s = _bar_summary(_IS_DAYS)
    s["config"] = {"direction": -1}
    p = tmp_path / "s.json"
    p.write_text(json.dumps(s), encoding="utf-8")
    db = tmp_path / "s.duckdb"
    _write_bar_duckdb(db, s)
    with duckdb.connect(str(db)) as con:
        con.execute("UPDATE bar_evaluation_runs SET summary_path=?, summary_sha256=?", [str(p), _sha(p)])
    for kind, path, extra in [
        ("bar_evaluation_summary", p, {}),
        ("duckdb_bar_evaluation", db, {"identity_hash": "id_1"}),
    ]:
        v = evaluate_gate_v2(_req(kind, path, direction=direction, ref_extra=extra), profiles_dir=tmp_path)
        assert v.status == status and v.checks["sh"].conventions["evaluation_direction"] == -1
    p.unlink()
    v_miss = evaluate_gate_v2(
        _req("duckdb_bar_evaluation", db, direction=1, ref_extra={"identity_hash": "id_1"}), profiles_dir=tmp_path,
    )
    assert v_miss.status == "indeterminate" and v_miss.reason == "portfolio_direction_mismatch"
    s["portfolio_metrics"][0]["direction"] = 1
    p.write_text(json.dumps(s), encoding="utf-8")
    v_conf = evaluate_gate_v2(_req("bar_evaluation_summary", p, direction=-1), profiles_dir=tmp_path)
    assert v_conf.status == "indeterminate" and v_conf.reason == "portfolio_direction_mismatch"


@pytest.mark.parametrize("kind", ["bar_evaluation_summary", "duckdb_bar_evaluation"])
def test_cb11_requested_buckets_parity(tmp_path: Path, kind: str) -> None:
    _prof(tmp_path, "p", [_chk("mo", "quantile_monotonicity", ">=", 0.9)])
    s = _bar_summary(_IS_DAYS)
    s["config"] = {"n_quantiles": 5}
    s["splits"]["train"]["horizons"][0]["requested_quantiles"] = 3
    p = tmp_path / "s.json"
    p.write_text(json.dumps(s), encoding="utf-8")
    extra: dict[str, Any] = {}
    if kind == "duckdb_bar_evaluation":
        p = tmp_path / "s.duckdb"
        s_db = {**s, "splits": {**s["splits"], "train": {**s["splits"]["train"], "horizons": [
            {k: v for k, v in s["splits"]["train"]["horizons"][0].items() if k != "requested_quantiles"},
        ]}}}
        s_db.pop("config", None)
        _write_bar_duckdb(p, s_db)
        with duckdb.connect(str(p)) as con:
            con.executemany(
                "INSERT INTO bar_evaluation_quantiles (identity_hash, row_index, analysis_mode, frequency, "
                "horizon_bars, quantile, requested_quantiles, mean_return_pct) VALUES ('id_1', ?, 'cross_sectional', '1d', 1, ?, 5, ?)",
                [(0, 1, -0.01), (1, 2, 0.0), (2, 3, 0.01)],
            )
        extra = {"identity_hash": "id_1"}
    v = evaluate_gate_v2(_req(kind, p, ref_extra=extra), profiles_dir=tmp_path)
    assert v.status == "indeterminate" and v.checks["mo"].reason == "quantile_monotonicity_missing"
    assert v.checks["mo"].statistic is None


def test_cb8_unverified_db_config(tmp_path: Path) -> None:
    _prof(tmp_path, "p", [_chk("sh", "sharpe", ">=", 1.0)])
    s = _bar_summary(_IS_DAYS)
    s["config"] = {"direction": -1}
    db = tmp_path / "bad.duckdb"
    _write_bar_duckdb(db, s, write_summary=False)
    sum_p = db.with_suffix(".summary.json")
    sum_p.write_text(json.dumps(s), encoding="utf-8")
    v = evaluate_gate_v2(_req("duckdb_bar_evaluation", db, direction=1, ref_extra={"identity_hash": "id_1"}), profiles_dir=tmp_path)
    assert v.status in ("indeterminate", "evidence_blocked") and v.checks["sh"].statistic is None
    with duckdb.connect(str(db)) as con:
        con.execute("UPDATE bar_evaluation_runs SET summary_sha256=?", ["0" * 64])
    v2 = evaluate_gate_v2(_req("duckdb_bar_evaluation", db, direction=1, ref_extra={"identity_hash": "id_1"}), profiles_dir=tmp_path)
    assert v2.status in ("indeterminate", "evidence_blocked") and v2.checks["sh"].statistic is None


def test_cb8_unavailable_config_with_other_direction(tmp_path: Path) -> None:
    _prof(tmp_path, "p", [_chk("sh", "sharpe", ">=", 1.0)])
    s = _bar_summary(_IS_DAYS)
    s["config"] = {"direction": -1}
    db = tmp_path / "s.duckdb"
    _write_bar_duckdb(db, s)
    with duckdb.connect(str(db)) as con:
        con.execute("UPDATE bar_evaluation_runs SET data_identity=?, summary_sha256=?", [json.dumps({"direction": 1}), "0"])
    v = evaluate_gate_v2(_req("duckdb_bar_evaluation", db, direction=1, ref_extra={"identity_hash": "id_1"}), profiles_dir=tmp_path)
    assert v.status == "indeterminate" and v.checks["sh"].reason == "portfolio_direction_mismatch" and v.checks["sh"].statistic is None


@pytest.mark.parametrize("direction", [-1, "auto_from_is_mean_ic"])
def test_nere3570_h4_reverse_positive_ic_ratio_uses_purged_negative_fraction(
    tmp_path: Path, direction: int | str,
) -> None:
    """NERE-3570 C5 (H4, I1/I2): direction=-1/auto consumes split negative_fraction (not 1 - positive_fraction)."""
    _prof(tmp_path, "rev_ic", [_chk("pos", "positive_ic_ratio", ">", 0.5)])
    s = _bar_summary(_IS_DAYS, oos_rows=_OOS_DAYS, split_purged=2)
    train_ic = s["splits"]["train"]["horizons"][0]["ic"]
    train_ic.update(mean=-0.05, positive_fraction=0.0, negative_fraction=0.75)
    p = tmp_path / "reverse.json"
    p.write_text(json.dumps(s), encoding="utf-8")
    v = evaluate_gate_v2(_req("bar_evaluation_summary", p, "rev_ic", direction=direction), profiles_dir=tmp_path)
    assert v.status == "passed" and v.checks["pos"].statistic == pytest.approx(0.75)


@pytest.mark.parametrize(("case_id", "split_purged", "with_cs", "neg_val", "exp_reason"), [
    ("c6_legacy_missing_purged", 2, True, "__omit__", "purged_train_series_unavailable"),
    ("c6_none_purged", 2, True, None, "purged_train_series_unavailable"),
    ("c6_nan_purged", 2, True, float("nan"), "purged_train_series_unavailable"),
    ("c6_below_zero_purged", 2, True, -0.1, "purged_train_series_unavailable"),
    ("c6_above_one_purged", 2, True, 1.5, "purged_train_series_unavailable"),
    ("c6_bool_purged", 2, True, True, "purged_train_series_unavailable"),
    ("c6_legacy_unpurged_no_cs", 0, False, "__omit__", "positive_ic_ratio_missing"),
    ("c6_legacy_unpurged_with_cs", 0, True, "__omit__", "positive_ic_ratio_missing"),
])
def test_nere3570_h4_reverse_positive_ic_ratio_missing_or_invalid_fails_closed(
    tmp_path: Path, case_id: str, split_purged: int, with_cs: bool, neg_val: Any, exp_reason: str,
) -> None:
    """NERE-3570 C6 (H4, I1): missing/invalid negative_fraction never falls back to unpurged cross_sections."""
    _prof(tmp_path, "rev_ic", [_chk("pos", "positive_ic_ratio", ">", 0.5)])
    s = _bar_summary(_IS_DAYS, oos_rows=_OOS_DAYS, split_purged=split_purged)
    train_ic = s["splits"]["train"]["horizons"][0]["ic"]
    train_ic.update(mean=-0.05, positive_fraction=0.0)
    if neg_val != "__omit__":
        train_ic["negative_fraction"] = neg_val
    if not with_cs:
        s["cross_sections"] = []
    p = tmp_path / f"{case_id}.json"
    p.write_text(json.dumps(s, allow_nan=True), encoding="utf-8")
    v = evaluate_gate_v2(_req("bar_evaluation_summary", p, "rev_ic", direction=-1), profiles_dir=tmp_path)
    assert v.status == "indeterminate" and v.checks["pos"].reason == exp_reason and v.checks["pos"].statistic is None


def test_nere3570_h4_ic_summary_negative_fraction() -> None:
    """NERE-3570 C7 (H4): _ic_summary computes strict negative_fraction with zeros in denominator."""
    import numpy as np
    from backtest_and_analysis.evaluation.cross_section import _ic_summary

    s_mix = _ic_summary(np.array([-0.1, -0.2, 0.0, 0.05], dtype=np.float64))
    assert s_mix.positive_fraction == pytest.approx(0.25)
    assert s_mix.negative_fraction == pytest.approx(0.50)

    s_empty = _ic_summary(np.array([], dtype=np.float64))
    assert math.isnan(s_empty.positive_fraction) and s_empty.negative_fraction is not None and math.isnan(s_empty.negative_fraction)

    s_single = _ic_summary(np.array([-0.1], dtype=np.float64))
    assert s_single.positive_fraction == 0.0 and s_single.negative_fraction == 1.0

    s_zero_std = _ic_summary(np.array([-0.2, -0.2], dtype=np.float64))
    assert s_zero_std.positive_fraction == 0.0 and s_zero_std.negative_fraction == 1.0


@pytest.mark.parametrize(("future_ic", "future"), [(-1, [4, 3, 2, 1]), (1, [1, 2, 3, 4])])
def test_nere3570_h4_reverse_ic_uses_actual_purge(tmp_path: Path, future_ic: int, future: list[int]) -> None:
    """NERE-3570 C7 / R1 P1 (H4, I1/I2): real evaluate_splits -> build_bar_splits -> evaluate_gate_v2 purge closure."""
    import numpy as np
    import pandas as pd
    from backtest_and_analysis.evaluation.panel import EvaluationPanel
    from backtest_and_analysis.evaluation.split import SplitConfig, evaluate_splits
    from backtest_and_analysis.time_series.inference import build_bar_splits

    dates = pd.bdate_range("2020-01-02 14:30", periods=6, tz="UTC")
    index = pd.MultiIndex.from_product([dates, list("ABCD")], names=["datetime", "asset"])
    returns = [[4, 3, 2, 1], [4, 3, 2, 1], [2, 4, 1, 3], [1, 2, 3, 4], future, future]
    panel = EvaluationPanel.from_long(
        pd.DataFrame({"factor": np.tile([1.0, 2.0, 3.0, 4.0], 6), 1: np.ravel(returns)}, index=index)
    )
    exits = np.repeat(dates[[1, 2, 3, 5, 5, 5]].tz_localize(None).to_numpy(dtype="datetime64[ns]")[:, None], 4, axis=1)
    exits[4, :2] = (dates[5] + pd.Timedelta(days=1)).tz_localize(None).to_datetime64()
    split = SplitConfig(dates[4], dates[5])
    results = evaluate_splits(
        panel, split, mode="cross_section", signal_available_at=dates,
        exit_timestamps={1: exits}, min_samples=3, n_quantiles=2, hac_lag=0, frequency="bar",
    )
    reports = build_bar_splits([("1d", None, results)], horizons=(1,), mode="cross_sectional", split=split)
    assert reports["train"]["split_purged_count"] == {1: 2}
    train_ic = reports["train"]["horizons"][0]["ic"]
    assert train_ic["n_valid"] == 4
    assert train_ic["positive_fraction"] == pytest.approx(0.25)
    assert train_ic["negative_fraction"] == pytest.approx(0.50)

    days = dates.strftime("%Y-%m-%d")
    s = _bar_summary(list(zip(days[:5], [-1, -1, 0, 1, future_ic])), oos_rows=[(days[5], future_ic)])
    s["splits"] = reports
    _prof(tmp_path, "reverse", [_chk("pos", "positive_ic_ratio", ">=", 0.5)])
    p = tmp_path / "reverse_summary.json"
    p.write_text(json.dumps(s, default=str), encoding="utf-8")
    v = evaluate_gate_v2(
        _req("bar_evaluation_summary", p, "reverse", direction=-1, start=days[0], end=days[4]),
        profiles_dir=tmp_path,
    )
    assert (v.status, v.checks["pos"].statistic) == ("passed", 0.5)


def _write_and_ingest_bar_eval(
    tmp_path: Path, name: str, ev: Any, cal: Any,
) -> tuple[Path, Path, str]:
    from backtest_and_analysis.bar_evaluation import ingest_evaluation
    from backtest_and_analysis.time_series import (
        RESULT_SCHEMA_VERSION, ResultIdentity, write_evaluation_artifacts,
    )

    out_dir = tmp_path / name
    ident = ResultIdentity(
        hashlib.sha256(name.encode("utf-8")).hexdigest(),
        {"bars": "b" * 64},
        cal.calendar_hash,
        "test",
        RESULT_SCHEMA_VERSION,
    )
    paths = write_evaluation_artifacts(ev, out_dir, result_identity=ident)
    db_path = tmp_path / f"{name}.duckdb"
    receipt = ingest_evaluation(
        db_path, out_dir, artifacts=paths,
        expected_hashes={k: _sha(Path(v)) for k, v in paths.items()},
    )
    return Path(paths["summary"]), db_path, receipt.identity_hash


@pytest.mark.parametrize("direction", [-1, "auto_from_is_mean_ic"])
@pytest.mark.parametrize("shock", [1, -1])
def test_nere3720_p0_1_zero_purge_availability_clock_parity(
    tmp_path: Path, direction: int | str, shock: int,
) -> None:
    """NERE-3720 P0-1 (I1/I2): zero-purge train gate consumes availability-clocked splits across JSON & DuckDB."""
    import pandas as pd
    from backtest_and_analysis.time_series import BarReturnLabeler, evaluate_bars
    from utils.session_calendar import SessionCalendar

    times = pd.date_range("2026-01-02", periods=8, freq="h", tz="UTC")
    cal = SessionCalendar("UTC_24X7", "2026-01-02", "2026-01-02")
    _prof(tmp_path, "reverse", [_chk("pos", "positive_ic_ratio", ">=", 0.9, seg="train")])
    bars = pd.DataFrame([
        dict(
            timestamp_utc=t, instrument_id=a, frequency="1h",
            open=100.0, high=105.0, low=95.0,
            close=100.0 + r * (shock if i == 4 else -1),
            volume=10.0, is_complete=True, factor_value=float(r),
            source="synthetic", data_version="v1",
        )
        for i, t in enumerate(times) for r, a in enumerate("ABCD", 1)
    ])
    ev = evaluate_bars(
        bars, labeler=BarReturnLabeler(cal, horizons=[1]), analysis_mode="cross_sectional",
        n_quantiles=2, split={"train_end": times[3], "oos_start": times[5]},
    )
    assert ev.splits["train"]["horizons"][0]["split_purged_count"] == 0
    sum_path, db_path, id_hash = _write_and_ingest_bar_eval(tmp_path, f"s_{shock}_{direction}", ev, cal)
    for kind, path, ref_extra in (
        ("bar_evaluation_summary", sum_path, {}),
        ("duckdb_bar_evaluation", db_path, {"identity_hash": id_hash}),
    ):
        req = _req(
            kind, path, "reverse", direction=direction,
            start="2026-01-02", end="2026-01-02", ref_extra=ref_extra,
        )
        verdict = evaluate_gate_v2(req, profiles_dir=tmp_path)
        chk = verdict.checks["pos"]
        assert (verdict.status, chk.status, chk.statistic) == ("passed", "passed", pytest.approx(1.0))
        assert verdict.statistics["resolved_direction"] == -1


@pytest.mark.parametrize("direction", [-1, "auto_from_is_mean_ic"])
def test_nere3720_p0_1_zero_purge_entry_offset_2_parity(
    tmp_path: Path, direction: int | str,
) -> None:
    """NERE-3720 P0-1 (I1/I2): entry_offset_bars=2 zero-purge train ratio matches splits['train'] (2/3, not 0.75)."""
    import pandas as pd
    from backtest_and_analysis.time_series import BarReturnLabeler, evaluate_bars
    from utils.session_calendar import SessionCalendar

    times = pd.date_range("2026-01-02", periods=8, freq="h", tz="UTC")
    cal = SessionCalendar("UTC_24X7", "2026-01-02", "2026-01-02")
    _prof(tmp_path, "reverse", [_chk("pos", "positive_ic_ratio", ">=", 0.6, seg="train")])
    # Bar 2 (avail 03:00, enters 04:00, exits 05:00) gets +1 IC; bars 0, 1, 3 get -1 IC.
    # splits['train'] has bars {0, 1, 2} -> negative_fraction = 2/3, whereas cross_sections <= 03:00 gives 3/4.
    bars = pd.DataFrame([
        dict(
            timestamp_utc=t, instrument_id=a, frequency="1h",
            open=100.0, high=105.0, low=95.0,
            close=100.0 + r * (1 if i == 4 else -1),
            volume=10.0, is_complete=True, factor_value=float(r),
            source="synthetic", data_version="v1",
        )
        for i, t in enumerate(times) for r, a in enumerate("ABCD", 1)
    ])
    ev = evaluate_bars(
        bars, labeler=BarReturnLabeler(cal, entry_offset_bars=2, horizons=[1]),
        analysis_mode="cross_sectional", n_quantiles=2,
        split={"train_end": times[3], "oos_start": times[5]},
    )
    assert ev.splits["train"]["horizons"][0]["split_purged_count"] == 0
    assert ev.splits["train"]["horizons"][0]["ic"]["negative_fraction"] == pytest.approx(2 / 3)
    sum_path, db_path, id_hash = _write_and_ingest_bar_eval(tmp_path, f"off2_{direction}", ev, cal)
    for kind, path, ref_extra in (
        ("bar_evaluation_summary", sum_path, {}),
        ("duckdb_bar_evaluation", db_path, {"identity_hash": id_hash}),
    ):
        req = _req(
            kind, path, "reverse", direction=direction,
            start="2026-01-02", end="2026-01-02", ref_extra=ref_extra,
        )
        verdict = evaluate_gate_v2(req, profiles_dir=tmp_path)
        chk = verdict.checks["pos"]
        assert (verdict.status, chk.status, chk.statistic) == ("passed", "passed", pytest.approx(2 / 3))


@pytest.mark.parametrize("direction", [-1, "auto_from_is_mean_ic"])
def test_nere3720_p0_1_zero_purge_narrow_window_boundary(
    tmp_path: Path, direction: int | str,
) -> None:
    """NERE-3720 P0-1 (I1/I2): narrow zero-purge window touching train_end fails closed; strictly earlier passes."""
    import pandas as pd
    from backtest_and_analysis.time_series import BarReturnLabeler, evaluate_bars
    from utils.session_calendar import SessionCalendar

    times = pd.date_range("2026-01-01 20:00", periods=12, freq="h", tz="UTC")
    cal = SessionCalendar("UTC_24X7", "2026-01-01", "2026-01-02")
    _prof(tmp_path, "reverse", [_chk("pos", "positive_ic_ratio", ">=", 0.9, seg="train")])
    # times[4] == 2026-01-02T00:00Z, times[7] == 2026-01-02T03:00Z, times[9] == 2026-01-02T05:00Z.
    bars = pd.DataFrame([
        dict(
            timestamp_utc=t, instrument_id=a, frequency="1h",
            open=100.0, high=105.0, low=95.0,
            close=100.0 + r * (1 if i == 8 else -1),
            volume=10.0, is_complete=True, factor_value=float(r),
            source="synthetic", data_version="v1",
        )
        for i, t in enumerate(times) for r, a in enumerate("ABCD", 1)
    ])
    ev = evaluate_bars(
        bars, labeler=BarReturnLabeler(cal, horizons=[1]), analysis_mode="cross_sectional",
        n_quantiles=2, split={"train_end": times[7], "oos_start": times[9]},
    )
    assert ev.splits["train"]["horizons"][0]["split_purged_count"] == 0
    sum_path, _, _ = _write_and_ingest_bar_eval(tmp_path, f"narrow_{direction}", ev, cal)
    # With verified calendar_identity, narrow windows filter by availability clock (excluding 03:00->04:00).
    for win_day in ("2026-01-02", "2026-01-01"):
        v_ver = evaluate_gate_v2(
            _req("bar_evaluation_summary", sum_path, "reverse", direction=direction, start=win_day, end=win_day),
            profiles_dir=tmp_path,
        )
        assert (v_ver.status, v_ver.checks["pos"].statistic) == ("passed", pytest.approx(1.0))
    # Without verifiable calendar_identity, narrow zero-purge window fails closed.
    raw = json.loads(sum_path.read_text(encoding="utf-8"))
    raw["calendar_identity"] = {}
    unver_path = tmp_path / f"narrow_unver_{direction}.json"
    unver_path.write_text(json.dumps(raw), encoding="utf-8")
    v_unver = evaluate_gate_v2(
        _req("bar_evaluation_summary", unver_path, "reverse", direction=direction, start="2026-01-02", end="2026-01-02"),
        profiles_dir=tmp_path,
    )
    assert v_unver.status == "indeterminate" and v_unver.reason == "split_extends_beyond_window"
    assert v_unver.checks["pos"].statistic is None and v_unver.statistics["n_valid"] is None


@pytest.fixture(scope="module")
def _nere3720_overnight_cme_fixture(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, list[tuple[Path, Path, str]]]:
    import pandas as pd
    from backtest_and_analysis.time_series import BarReturnLabeler, evaluate_bars
    from utils.session_calendar import SessionCalendar

    root = tmp_path_factory.mktemp("nere3720_cme")
    cal = SessionCalendar("CME", "2026-01-05", "2026-01-06")
    times = cal.bar_grid("4h").timestamp_utc
    _prof(root, "p", [
        _chk("pos", "positive_ic_ratio", ">=", 0.9, seg="train"),
        _chk("n", "valid_cross_sections", ">=", 1, seg="train"),
    ])
    artifacts: list[tuple[Path, Path, str]] = []
    for shock in (-1, 1):
        bars = pd.DataFrame([
            dict(
                timestamp_utc=t, instrument_id=a, frequency="4h", open=100.0, high=105.0, low=95.0,
                close=100.0 + r * (shock if i == 7 else -1), volume=10.0, is_complete=True,
                factor_value=float(r), source="synthetic", data_version="v1",
            )
            for i, t in enumerate(times) for r, a in enumerate("ABCD", 1)
        ])
        ev = evaluate_bars(
            bars, labeler=BarReturnLabeler(cal, horizons=[1]), analysis_mode="cross_sectional",
            n_quantiles=2, split={"train_end": "2026-01-06 01:00Z", "oos_start": "2026-01-06 10:00Z"},
        )
        assert ev.splits["train"]["horizons"][0]["split_purged_count"] == 0
        artifacts.append(_write_and_ingest_bar_eval(root, f"shock_{shock}", ev, cal))
    return root, artifacts


@pytest.mark.parametrize("artifact_index", [0, 1], ids=["negative_shock", "positive_shock"])
@pytest.mark.parametrize("direction", [-1, "auto_from_is_mean_ic"])
@pytest.mark.parametrize("narrow", [True, False])
def test_nere3720_overnight_train_clock(
    _nere3720_overnight_cme_fixture: tuple[Path, list[tuple[Path, Path, str]]],
    narrow: bool, direction: int | str, artifact_index: int,
) -> None:
    """NERE-3720 R1/R2 P0-1, P1-1..P1-3 (I1/I2): availability-clock split + original request window & aligned counts."""
    root, artifacts = _nere3720_overnight_cme_fixture
    summary, db, identity = artifacts[artifact_index]
    start, end = ("2026-01-05", "2026-01-05") if narrow else ("2026-01-04", "2026-01-06")
    expected = 4 if narrow else 5
    for kind, path, ref in (
        ("bar_evaluation_summary", summary, {}),
        ("duckdb_bar_evaluation", db, {"identity_hash": identity}),
    ):
        req = _req(kind, path, direction=direction, start=start, end=end, ref_extra=ref)
        verdict = evaluate_gate_v2(req, profiles_dir=root)
        assert (verdict.status, verdict.checks["pos"].statistic) == ("passed", 1.0)
        assert verdict.statistics["resolved_direction"] == -1
        assert verdict.checks["n"].statistic == verdict.statistics["n_valid"] == expected
        assert (verdict.statistics["n_total"], verdict.statistics["n_missing"]) == (expected + 1, 1)


@pytest.mark.parametrize("artifact_index", [0, 1], ids=["negative_shock", "positive_shock"])
@pytest.mark.parametrize("direction", [-1, "auto_from_is_mean_ic"])
@pytest.mark.parametrize("narrow", [False, True])
def test_nere3729_overnight_cme_ic_significance_train_clock_parity(
    _nere3720_overnight_cme_fixture: tuple[Path, list[tuple[Path, Path, str]]],
    artifact_index: int, direction: int | str, narrow: bool,
) -> None:
    """NERE-3729 CB1 (I1/I2): zero-purge train ic_significance uses verified availability clock across JSON & DuckDB."""
    root, artifacts = _nere3720_overnight_cme_fixture
    _prof(root, "nere3729_both", [
        _chk("sig", "ic_significance", "alpha", 0.05, seg="train"),
        _chk("n", "valid_cross_sections", ">=", 1, seg="train"),
        _chk("avg", "mean_ic", ">", 0.0, seg="train"),
    ])
    summary, db, identity = artifacts[artifact_index]
    start, end = ("2026-01-05", "2026-01-05") if narrow else ("2026-01-04", "2026-01-06")
    expected = 4 if narrow else 5
    for kind, path, ref in (
        ("bar_evaluation_summary", summary, {}),
        ("duckdb_bar_evaluation", db, {"identity_hash": identity}),
    ):
        req = _req(kind, path, "nere3729_both", direction=direction, start=start, end=end, ref_extra=ref)
        v = evaluate_gate_v2(req, profiles_dir=root)
        sig_det = v.checks["sig"].details
        assert sig_det["n_valid"] == v.statistics["n_valid"] == v.checks["n"].statistic == expected
        assert sig_det["signed_mean_ic"] == pytest.approx(v.checks["avg"].statistic) == pytest.approx(1.0)
        assert v.statistics["resolved_direction"] == -1


@pytest.fixture(scope="module")
def _nere3729_daily_utc_fixture(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, list[tuple[Path, Path, str]]]:
    import numpy as np
    import pandas as pd
    from backtest_and_analysis.time_series import BarReturnLabeler, evaluate_bars
    from utils.session_calendar import SessionCalendar
    from utils.time_axis import BarSchedule

    root = tmp_path_factory.mktemp("nere3729_daily")
    cal = SessionCalendar("UTC_24X7", "2026-01-01", "2026-03-15")
    sched = BarSchedule(cal, "1d")
    slots = pd.concat(
        [sched.for_session(d.strftime("%Y-%m-%d")) for d in cal.sessions("2026-01-02", "2026-02-20")],
        ignore_index=True,
    )
    _prof(root, "sig_daily", [
        _chk("sig", "ic_significance", "alpha", 0.05, seg="train"),
        _chk("n", "valid_cross_sections", ">=", 1, seg="train"),
        _chk("avg", "mean_ic", ">", 0.0, seg="train"),
    ])
    artifacts: list[tuple[Path, Path, str]] = []
    for shock in (-1, 1):
        rng = np.random.default_rng(7)
        bars = pd.DataFrame([
            dict(
                timestamp_utc=row.start_utc, instrument_id=a, frequency="1d",
                open=100.0, high=200.0, low=50.0,
                close=(100.0 + r * shock * 5.0) if i == 20 else (
                    100.0 + r * (1.0 + 0.1 * (i % 3)) + float(rng.normal(0.0, 0.2))
                ),
                volume=10.0, is_complete=True, factor_value=float(r),
                source="synthetic", data_version="v1",
            )
            for i, row in slots.iterrows() for r, a in enumerate("ABCDEF", 1)
        ])
        lbl = BarReturnLabeler(cal, horizons=[1])
        lbl.boundary_policy = "cross_session"
        ev = evaluate_bars(
            bars, labeler=lbl, analysis_mode="cross_sectional", n_quantiles=2,
            split={"train_end": "2026-01-21T12:00:00Z", "oos_start": "2026-01-25T00:00:00Z"},
        )
        assert ev.splits["train"]["horizons"][0]["split_purged_count"] == 0
        artifacts.append(_write_and_ingest_bar_eval(root, f"daily_{shock}", ev, cal))
    return root, artifacts


@pytest.mark.parametrize("narrow", [False, True], ids=["full_train", "narrow_train"])
def test_nere3729_daily_ic_significance_zero_purge_invariance_and_fail_closed(
    _nere3729_daily_utc_fixture: tuple[Path, list[tuple[Path, Path, str]]],
    tmp_path: Path, narrow: bool,
) -> None:
    """NERE-3729 CB1 (I1/I2): daily 1d zero-purge ic_significance is invariant to post-train_end bar shock & fails closed."""
    root, artifacts = _nere3729_daily_utc_fixture
    start, end = ("2026-01-05", "2026-01-21") if narrow else ("2026-01-02", "2026-01-21")
    expected_n = 16 if narrow else 19
    by_kind: dict[str, list[tuple[float | None, float | None, int, int]]] = {
        "bar_evaluation_summary": [], "duckdb_bar_evaluation": [],
    }
    for sum_p, db_p, id_hash in artifacts:
        for kind, path, ref in (
            ("bar_evaluation_summary", sum_p, {}),
            ("duckdb_bar_evaluation", db_p, {"identity_hash": id_hash}),
        ):
            v = evaluate_gate_v2(
                _req(kind, path, "sig_daily", direction=1, start=start, end=end, ref_extra=ref),
                profiles_dir=root,
            )
            det = v.checks["sig"].details
            assert det["n_valid"] == v.statistics["n_valid"] == v.checks["n"].statistic == expected_n
            assert det["grid_size"] == v.statistics["n_total"] == expected_n
            assert det["n_missing"] == 0
            assert det["signed_mean_ic"] == pytest.approx(v.checks["avg"].statistic, abs=1e-12)
            by_kind[kind].append((det["signed_mean_ic"], v.checks["sig"].statistic, det["n_valid"], det["grid_size"]))

    for kind, results in by_kind.items():
        (m0, p0, nv0, gs0), (m1, p1, nv1, gs1) = results
        assert (nv0, gs0) == (nv1, gs1) == (expected_n, expected_n), kind
        assert m0 == pytest.approx(m1, abs=1e-12), kind
        assert p0 == p1 or (p0 is not None and p1 is not None and p0 == pytest.approx(p1, abs=1e-12)), kind

    first_sum_path = artifacts[0][0]
    raw = json.loads(first_sum_path.read_text(encoding="utf-8"))
    # Missing or mismatched calendar_identity fails closed for both narrow and full zero-purge train windows.
    for tag, bad_cal in (
        ("empty", {}),
        ("bad_hash", {**raw["calendar_identity"], "calendar_hash": "0" * 64}),
    ):
        unver_p = tmp_path / f"daily_unver_{tag}_{narrow}.json"
        unver_p.write_text(json.dumps({**raw, "calendar_identity": bad_cal}), encoding="utf-8")
        v_unver = evaluate_gate_v2(
            _req("bar_evaluation_summary", unver_p, "sig_daily", direction=1, start=start, end=end),
            profiles_dir=root,
        )
        assert v_unver.checks["sig"].status == "indeterminate"
        assert v_unver.checks["sig"].statistic is None
        assert v_unver.calibration_status == "uncalibrated"
        assert v_unver.checks["sig"].reason == (
            "split_extends_beyond_window" if narrow else "split_coverage_unverified"
        )
    # Positive purge (p_count > 0) keeps existing fail-closed interception.
    raw_purged = json.loads(first_sum_path.read_text(encoding="utf-8"))
    raw_purged["splits"]["train"]["split_purged_count"] = {"1": 2}
    raw_purged["splits"]["train"]["horizons"][0]["split_purged_count"] = 2
    purged_p = tmp_path / f"daily_purged_{narrow}.json"
    purged_p.write_text(json.dumps(raw_purged), encoding="utf-8")
    v_purged = evaluate_gate_v2(
        _req("bar_evaluation_summary", purged_p, "sig_daily", direction=1, start=start, end=end),
        profiles_dir=root,
    )
    assert v_purged.checks["sig"].status == "indeterminate"
    assert v_purged.checks["sig"].reason == "purged_train_series_unavailable"
    assert v_purged.calibration_status == "uncalibrated"


def test_nere3729_window_session_mapping_compatibility(
    _nere3729_daily_utc_fixture: tuple[Path, list[tuple[Path, Path, str]]],
) -> None:
    """NERE-3729 R1 P1-1: seg='window' preserves baseline session mapping on 24/7 daily bars."""
    root, artifacts = _nere3729_daily_utc_fixture
    summary, db, identity = artifacts[0]
    _prof(root, "window_compat", [
        _chk("sig", "ic_significance", "alpha", 0.05, seg="window"),
        _chk("avg", "mean_ic", ">", 0.0, seg="window"),
    ])
    for kind, path, ref in (
        ("bar_evaluation_summary", summary, {}),
        ("duckdb_bar_evaluation", db, {"identity_hash": identity}),
    ):
        request = _req(
            kind, path, "window_compat", direction=1,
            start="2026-01-20", end="2026-01-20", ref_extra=ref,
        )
        verdict = evaluate_gate_v2(request, profiles_dir=root)
        assert verdict.checks["sig"].details["signed_mean_ic"] == -1.0
        assert verdict.checks["avg"].statistic == -1.0


def test_nere3729_daily_grid_excludes_pre_sample_session(
    _nere3729_daily_utc_fixture: tuple[Path, list[tuple[Path, Path, str]]],
) -> None:
    """NERE-3729 R1 P1-2: train HAC grid intersects verified split bounds and excludes pre-sample sessions."""
    root, artifacts = _nere3729_daily_utc_fixture
    summary, db, identity = artifacts[0]
    for kind, path, ref in (
        ("bar_evaluation_summary", summary, {}),
        ("duckdb_bar_evaluation", db, {"identity_hash": identity}),
    ):
        request = _req(
            kind, path, "sig_daily", direction=1,
            start="2026-01-01", end="2026-01-21", ref_extra=ref,
        )
        verdict = evaluate_gate_v2(request, profiles_dir=root)
        sig = verdict.checks["sig"].details
        assert sig["n_valid"] == verdict.statistics["n_valid"] == 19
        assert sig["grid_size"] == verdict.statistics["n_total"] == 19
        assert sig["n_missing"] == verdict.statistics["n_missing"] == 0
