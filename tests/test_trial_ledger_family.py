"""Tests for trial_family.v1 schema validation and `trial-ledger-adjust` CLI wrapper (/ E7)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from backtest_and_analysis.evaluation.calibration import REGISTERED_CALIBRATIONS, Trial, TrialLedger, evaluate_interval_usability
from backtest_and_analysis.evaluation.cross_section import bartlett_hac, hac_p_value
from backtest_and_analysis.evaluation.gates import (
    TRIAL_FAMILY_SCHEMA_VERSION,
    TrialFamilyValidationError,
    evaluate_gate,
    evaluate_trial_family,
    validate_trial_family,
)
from backtest_and_analysis.evaluation.types import IntervalUsability, interval_usability_payload
from tools.agent_harness import cli
from tools.agent_harness.run_result import read_execution_result, validate_execution_result_payload


def _hist_member(
    factor_id: str, raw_p: float, *, scenario: str = "positive_effect", horizon: int = 1,
    cal_status: str = "calibrated_pass", passes: bool = True,
) -> tuple[dict, Trial]:
    ev = next(e for e in REGISTERED_CALIBRATIONS if e.method == "cross_section_hac" and e.scenario == scenario and e.passes == passes)
    use = IntervalUsability(None, cal_status, ev if cal_status != "uncalibrated" else None, True, cal_status == "calibrated_pass", horizon if cal_status != "uncalibrated" else None)
    trial = Trial(0.05, raw_p, 512, (0.01, 0.09), use, None)
    return {
        "factor_id": factor_id, "horizon": horizon, "status": "completed", "statistic": 0.05, "n_effective": 512,
        "raw_p_value": raw_p, "p_value_method": None, "interval": [0.01, 0.09],
        "calibration_status": cal_status, "interval_usability": interval_usability_payload(use),
    }, trial


def _eval_e6_bar(path: Path, dates: list[str], cal_meta: dict, ics: np.ndarray, direction: int | str) -> dict:
    rows = [{"frequency": "1d", "horizon_bars": 5, "signal_timestamp": f"{d}T15:00:00+08:00", "valid_count": 48, "spearman_ic": float(v)} for d, v in zip(dates, ics, strict=True)]
    path.write_text(json.dumps({"result_schema_version": "bar_evaluation.v2", "calendar_identity": cal_meta, "cross_sections": rows}), encoding="utf-8")
    return evaluate_gate({
        "schema_version": "gate_request.v1", "gate": "supplementary_magnitude", "protocol_version": "supplementary_magnitude.v1",
        "checks": ["is_mean_ic", "ic_significance"], "direction": direction,
        "thresholds": {"min_is_mean_ic": 0.02, "min_valid_cross_sections": 100, "alpha": 0.05},
        "window": {"start": dates[0], "end": dates[-1], "period": 5},
        "inputs": {"daily_ic_ref": {"kind": "bar_evaluation_summary", "path": str(path), "horizon_bars": 5}},
    }).to_dict()["statistics"]


@pytest.fixture(scope="module")
def e6_pos(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict, tuple[list[str], dict]]:
    import pandas as pd
    from utils.session_calendar import SessionCalendar

    root, rng = tmp_path_factory.mktemp("e7_e6_pos"), np.random.default_rng(20261208)
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2008-01-01", periods=4200)]
    sched = {"timezone": "Asia/Shanghai", "weekdays": [0, 1, 2, 3, 4], "segments": [{"open": "09:30", "close": "15:00"}]}
    cal = SessionCalendar("XSHG", dates[0], dates[-1], custom_sessions=sched)
    cal_meta = {"calendar_id": cal.calendar_id, "calendar_hash": cal.calendar_hash, "view": "RTH",
                "schedule": {"start_date": dates[0], "end_date": dates[-1], "rth_reference_calendar": cal.rth_reference_calendar, "custom_sessions": sched}}
    return _eval_e6_bar(root / "pos.json", dates, cal_meta, 0.055 + rng.normal(0.0, 0.04, 4200), 1), (dates, cal_meta)


@pytest.fixture(scope="module")
def e6_verdicts(tmp_path_factory: pytest.TempPathFactory, e6_pos: tuple[dict, tuple[list[str], dict]]) -> dict[str, dict]:
    pos, (dates, cal_meta) = e6_pos
    root, rng = tmp_path_factory.mktemp("e7_e6_bridge"), np.random.default_rng(20261209)
    neg = _eval_e6_bar(root / "neg.json", dates, cal_meta, -0.050 + rng.normal(0.0, 0.04, 4200), "auto_from_is_mean_ic")

    def _fast_sig(ics: np.ndarray) -> dict:
        hac = bartlett_hac(ics, lag="auto", min_lag=4, alpha=0.05)
        mean_ic = float(ics.mean())
        use = evaluate_interval_usability(hac, point_estimate=mean_ic, horizon=5, cross_section_sizes=np.full(ics.size, 48), ic_method="spearman")
        raw_p, p_method = hac_p_value(hac, mean_ic)
        return {"raw_mean_ic": mean_ic, "n_valid": int(ics.size), "horizon": 5, "raw_p_value": float(raw_p), "p_value_method": p_method,
                "interval": [float(hac.lower), float(hac.upper)], "calibration_status": use.calibration_status, "interval_usability": interval_usability_payload(use)}

    return {"pos": pos, "neg": neg, "noise": _fast_sig(rng.normal(0.0, 0.05, 4200)), "uncal_1457": _fast_sig(0.055 + rng.normal(0.0, 0.04, 1457))}


@pytest.mark.parametrize("method,expected_adj", [("holm", [0.006, 0.048, 0.048]), ("bh", [0.006, 0.036, 0.04])])
def test_c1_holm_and_bh_parity_and_cli_override(tmp_path: Path, capsys: pytest.CaptureFixture[str], method: str, expected_adj: list[float]) -> None:
    specs = [("f_best", 0.002), ("f_mid", 0.024), ("f_edge", 0.04)]
    built = [_hist_member(fid, p) for fid, p in specs]
    fam_path, out_root, json_out = tmp_path / "family.json", tmp_path / "harness", tmp_path / "out.json"
    fam_path.write_text(json.dumps({"schema_version": TRIAL_FAMILY_SCHEMA_VERSION, "family_id": "fam_c1", "pool_id": "csi500", "method": "holm", "alpha": 0.05, "members": [m for m, _ in built]}), encoding="utf-8")
    assert cli.main(["trial-ledger-adjust", "--family", str(fam_path), "--method", method, "--alpha", "0.05", "--output-root", str(out_root), "--run-id", f"c1-{method}", "--json-out", str(json_out)]) == cli.EXIT_SUCCESS
    payload = json.loads(capsys.readouterr().out)
    validate_execution_result_payload(payload, require_succeeded=True, require_identity=True)
    exec_file = next((out_root / "trial-ledger-adjust" / f"c1-{method}").rglob("execution_result.json"))
    read_execution_result(exec_file, command="trial-ledger-adjust", run_id=f"c1-{method}", execution_id=payload["execution_id"], source_sha256=payload["config_sha256"])
    assert json.loads(json_out.read_text(encoding="utf-8")) == payload

    metrics = payload["metrics"]
    assert metrics["selection_ready"] is True and metrics["best"] == {"factor_id": "f_best", "horizon": 1}
    assert [m["audit_adjusted_p_value"] for m in metrics["members"]] == pytest.approx(expected_adj)
    assert [m["inference_adjusted_p_value"] for m in metrics["members"]] == pytest.approx(expected_adj)
    assert [m["significant"] for m in metrics["members"]] == [True, True, True]

    ledger = TrialLedger([(fid, 1) for fid, _ in specs])
    for (fid, _), (_, tr) in zip(specs, built, strict=True):
        ledger.record((fid, 1), tr)
    sel = ledger.select_best(method=method, alpha=0.05)  # type: ignore[arg-type]
    for row, out_m in zip(sel.trials, metrics["members"], strict=True):
        assert out_m["audit_adjusted_p_value"] == pytest.approx(row.adjusted_p_value)
        assert out_m["inference_adjusted_p_value"] == pytest.approx(sel.inference_adjusted_p_values[row.key])
        assert out_m["significant"] is row.significant


def test_c2_mixed_calibrated_and_ineligible_retains_denominator() -> None:
    m_pass, t_pass = _hist_member("f_pass", 0.02, cal_status="calibrated_pass")
    m_uncal, t_uncal = _hist_member("f_uncal", 0.001, cal_status="uncalibrated")
    m_fail, t_fail = _hist_member("f_fail", 0.0005, scenario="ar1_null", cal_status="calibrated_fail", passes=False)
    res = evaluate_trial_family(validate_trial_family({"schema_version": TRIAL_FAMILY_SCHEMA_VERSION, "family_id": "fam_c2", "members": [m_pass, m_uncal, m_fail]}))
    assert res["selection_ready"] is True and res["attempt_count"] == 3 and res["best"] is None
    by_id = {m["factor_id"]: m for m in res["members"]}
    assert by_id["f_pass"]["inference_eligible"] is True and by_id["f_pass"]["inference_adjusted_p_value"] == pytest.approx(0.06)
    assert by_id["f_pass"]["significant"] is False and by_id["f_pass"]["significance_reason"] == "inference_adjusted_p_value_exceeds_alpha"
    for bad in ("f_uncal", "f_fail"):
        assert not by_id[bad]["inference_eligible"] and by_id[bad]["participated_as_p_one"] and by_id[bad]["inference_adjusted_p_value"] is None and not by_id[bad]["significant"]

    ledger = TrialLedger([("f_pass", 1), ("f_uncal", 1), ("f_fail", 1)])
    for k, tr in ((("f_pass", 1), t_pass), (("f_uncal", 1), t_uncal), (("f_fail", 1), t_fail)):
        ledger.record(k, tr)
    sel = ledger.select_best(method="holm", alpha=0.05)
    assert sel.best is None and sel.inference_adjusted_p_values == {("f_pass", 1): pytest.approx(0.06)}


@pytest.mark.parametrize("tamper_case", [
    "missing_usability", "missing_evidence", "missing_obs", "tampered_sha", "tampered_df",
    "tampered_interval", "mismatched_top_status", "malformed_usability_reason", "missing_usability_reason",
])
def test_c3_spoofed_calibrated_pass_rejected_by_trial_inference_eligible(e6_pos: tuple[dict, tuple[list[str], dict]], tamper_case: str) -> None:
    member: dict = {"factor_id": "f_spoof", "status": "completed", **json.loads(json.dumps(e6_pos[0])), "calibration_status": "calibrated_pass"}
    iu = member["interval_usability"]
    muts = {
        "missing_usability": lambda: member.__setitem__("interval_usability", None),
        "missing_evidence": lambda: iu.__setitem__("calibration_evidence", None),
        "missing_obs": lambda: iu.__setitem__("adaptive_observation", None),
        "tampered_sha": lambda: iu["calibration_evidence"].__setitem__("report_sha256", "0" * 64),
        "tampered_df": lambda: iu["adaptive_observation"].__setitem__("effective_df", 10.0),
        "tampered_interval": lambda: member.__setitem__("interval", [0.01, 0.99]),
        "mismatched_top_status": lambda: iu.__setitem__("calibration_status", "uncalibrated"),
        "malformed_usability_reason": lambda: iu.__setitem__("reason", 123),
        "missing_usability_reason": lambda: iu.pop("reason"),
    }
    muts[tamper_case]()
    res = evaluate_trial_family(validate_trial_family({"schema_version": TRIAL_FAMILY_SCHEMA_VERSION, "family_id": f"fam_{tamper_case}", "members": [member]}))
    out = res["members"][0]
    assert res["selection_ready"] and res["best"] is None and not out["inference_eligible"] and not out["significant"] and out["participated_as_p_one"] and out["significance_reason"] == "not_inference_eligible"


@pytest.mark.parametrize("case,expected_reason", [
    ("pending", "pending_candidates"), ("failed", "missing_member_results"), ("null_raw_p", "missing_member_results"),
    ("null_statistic", "missing_member_results"), ("zero_n_effective", "missing_member_results"),
])
def test_c4_missing_results_blocks_selection(tmp_path: Path, capsys: pytest.CaptureFixture[str], case: str, expected_reason: str) -> None:
    m_ok, _ = _hist_member("f_ok", 0.001)
    bad = {"factor_id": "f_wait", "horizon": 1, "status": "pending"} if case == "pending" else (
        {"factor_id": "f_wait", "horizon": 1, "status": "failed", "raw_p_value": None} if case == "failed" else
        {**m_ok, "factor_id": "f_wait", "raw_p_value" if case == "null_raw_p" else ("statistic" if case == "null_statistic" else "n_effective"): (0 if case == "zero_n_effective" else None)}
    )
    fam_path = tmp_path / f"c4_{case}.json"
    fam_path.write_text(json.dumps({"schema_version": TRIAL_FAMILY_SCHEMA_VERSION, "family_id": f"fam_{case}", "members": [m_ok, bad]}), encoding="utf-8")
    assert cli.main(["trial-ledger-adjust", "--family", str(fam_path), "--output-root", str(tmp_path / "h"), "--run-id", case]) == cli.EXIT_PRECONDITION
    payload = json.loads(capsys.readouterr().out)
    validate_execution_result_payload(payload, require_succeeded=False, require_identity=True)
    m = payload["metrics"]
    assert m["selection_ready"] is False and m["best"] is None and m["reason"] == expected_reason and all(not x["significant"] for x in m["members"])


@pytest.mark.parametrize("bad_case", [
    "empty_members", "duplicate_key", "bad_schema", "bad_method", "alpha_zero", "alpha_one",
    "alpha_overflow", "stat_overflow", "bad_status", "bad_interval", "cli_alpha_nan", "protected_json_out",
])
def test_c5_invalid_schema_and_cli_fail_closed(tmp_path: Path, capsys: pytest.CaptureFixture[str], bad_case: str) -> None:
    m1, _ = _hist_member("f1", 0.01)
    doc: dict = {"schema_version": TRIAL_FAMILY_SCHEMA_VERSION, "family_id": "fam_c5", "members": [m1]}
    muts = {
        "empty_members": lambda: doc.__setitem__("members", []),
        "duplicate_key": lambda: doc.__setitem__("members", [m1, dict(m1)]),
        "bad_schema": lambda: doc.__setitem__("schema_version", "trial_family.v0"),
        "bad_method": lambda: doc.__setitem__("method", "bonferroni"),
        "alpha_zero": lambda: doc.__setitem__("alpha", 0.0),
        "alpha_one": lambda: doc.__setitem__("alpha", 1.0),
        "alpha_overflow": lambda: doc.__setitem__("alpha", 10**400),
        "stat_overflow": lambda: doc.__setitem__("members", [{**m1, "statistic": 10**400}]),
        "bad_status": lambda: doc.__setitem__("members", [{**m1, "status": "unknown"}]),
        "bad_interval": lambda: doc.__setitem__("members", [{**m1, "interval": [0.2, 0.1]}]),
    }
    if bad_case in muts:
        muts[bad_case]()
        with pytest.raises(TrialFamilyValidationError):
            validate_trial_family(doc)
    fam_path = tmp_path / f"bad_{bad_case}.json"
    fam_path.write_text(json.dumps(doc), encoding="utf-8")
    extra = ["--alpha", "nan"] if bad_case == "cli_alpha_nan" else (["--json-out", str(fam_path)] if bad_case == "protected_json_out" else [])
    assert cli.main(["trial-ledger-adjust", "--family", str(fam_path), "--output-root", str(tmp_path / "h"), *extra]) == cli.EXIT_PRECONDITION
    payload = json.loads(capsys.readouterr().out)
    assert payload["execution"]["status"] == "failed" and payload["metrics"]["selection_ready"] is False


def test_b1_terminal_uninferable_attempt_is_not_pending(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a, _ = _hist_member("a", 0.01)
    b = {**a, "factor_id": "b", "status": "terminal_uninferable", "reason": "evaluated_but_interval_unavailable",
         "raw_p_value": None, "interval": None, "calibration_status": "uncalibrated", "interval_usability": None}
    fam_path = tmp_path / "terminal.json"
    fam_path.write_text(json.dumps({"schema_version": TRIAL_FAMILY_SCHEMA_VERSION, "family_id": "terminal", "members": [a, b]}), encoding="utf-8")
    assert cli.main(["trial-ledger-adjust", "--family", str(fam_path), "--dry-run", "--output-root", str(tmp_path / "hd")]) == cli.EXIT_SUCCESS
    dry = json.loads(capsys.readouterr().out)["metrics"]
    assert (dry["pending_count"], dry["terminal_uninferable_count"], dry["missing_result_count"]) == (0, 1, 0)
    r = evaluate_trial_family(validate_trial_family(json.loads(fam_path.read_text(encoding="utf-8"))))
    assert r["selection_ready"] and r["attempt_count"] == 2 and r["terminal_uninferable_count"] == 1
    assert r["best"] == {"factor_id": "a", "horizon": 1}
    assert r["members"][0]["inference_adjusted_p_value"] == pytest.approx(0.02)
    assert r["members"][1]["raw_p_value"] is None and r["members"][1]["audit_adjusted_p_value"] is None
    assert r["members"][1]["participated_as_p_one"] and r["members"][1]["terminal_uninferable"] and not r["members"][1]["significant"]


@pytest.mark.parametrize(
    "bad_override",
    [
        {"status": "failed", "statistic": 0.015, "n_effective": 512, "raw_p_value": None, "interval": None, "calibration_status": None, "interval_usability": None, "reason": "evaluation_worker_interrupted"},
        {"status": "failed", "statistic": 0.015, "n_effective": 512, "raw_p_value": None, "interval": None, "calibration_status": "uncalibrated", "interval_usability": None, "reason": "evaluation_worker_interrupted"},
        {"status": "terminal_uninferable", "statistic": 0.015, "n_effective": 512, "raw_p_value": None, "interval": None, "calibration_status": "uncalibrated", "interval_usability": None, "reason": None},
        {"status": "terminal_uninferable", "statistic": None, "n_effective": 512, "raw_p_value": None, "interval": None, "calibration_status": "uncalibrated", "interval_usability": None, "reason": "evaluated_but_interval_unavailable"},
        {"status": "terminal_uninferable", "statistic": 0.015, "n_effective": 0, "raw_p_value": None, "interval": None, "calibration_status": "uncalibrated", "interval_usability": None, "reason": "evaluated_but_interval_unavailable"},
        {"status": "terminal_uninferable", "statistic": 0.015, "n_effective": 512, "raw_p_value": None, "interval": None, "calibration_status": "calibrated_pass", "interval_usability": None, "reason": "evaluated_but_interval_unavailable"},
    ],
    ids=[
        "failed_interrupted_no_cal",
        "failed_interrupted_uncal",
        "terminal_missing_reason",
        "terminal_missing_statistic",
        "terminal_zero_n_effective",
        "terminal_claims_calibrated_pass",
    ],
)
def test_cb3_failed_and_incomplete_terminal_members_block_selection(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bad_override: dict,
) -> None:
    a, _ = _hist_member("a", 0.003)
    b = {**a, "factor_id": "b", **bad_override}
    fam_path = tmp_path / "blocked.json"
    fam_path.write_text(json.dumps({"schema_version": TRIAL_FAMILY_SCHEMA_VERSION, "family_id": "cb3", "members": [a, b]}), encoding="utf-8")

    assert cli.main(["trial-ledger-adjust", "--family", str(fam_path), "--dry-run", "--output-root", str(tmp_path / "hd")]) == cli.EXIT_SUCCESS
    dry = json.loads(capsys.readouterr().out)["metrics"]
    assert (dry["pending_count"], dry["terminal_uninferable_count"], dry["missing_result_count"]) == (0, 0, 1)

    assert cli.main(["trial-ledger-adjust", "--family", str(fam_path), "--output-root", str(tmp_path / "h")]) == cli.EXIT_PRECONDITION
    m = json.loads(capsys.readouterr().out)["metrics"]
    assert m["selection_ready"] is False and m["best"] is None and m["reason"] == "missing_member_results"
    assert m["terminal_uninferable_count"] == 0 and m["missing_result_candidates"] == [{"factor_id": "b", "horizon": 1}]
    assert all(not item["significant"] and not item["inference_eligible"] for item in m["members"])


def test_c6_e6_bridge_and_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str], e6_verdicts: dict[str, dict]) -> None:
    fam_path = tmp_path / "e6_fam.json"
    fam_path.write_text(json.dumps({
        "schema_version": TRIAL_FAMILY_SCHEMA_VERSION, "family_id": "fam_e6_bridge", "pool_id": "synthetic_pool", "method": "holm", "alpha": 0.05,
        "members": [{"factor_id": k, "status": "completed", **e6_verdicts[v]} for k, v in (("f_pos", "pos"), ("f_neg", "neg"), ("f_noise", "noise"), ("f_1457", "uncal_1457"))],
    }), encoding="utf-8")
    assert cli.main(["trial-ledger-adjust", "--family", str(fam_path), "--dry-run", "--output-root", str(tmp_path / "h_dry")]) == cli.EXIT_SUCCESS
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["metrics"]["dry_run"] is True and dry_payload["artifacts"] == []

    assert cli.main(["trial-ledger-adjust", "--family", str(fam_path), "--output-root", str(tmp_path / "h05")]) == cli.EXIT_SUCCESS
    p05 = json.loads(capsys.readouterr().out)["metrics"]
    by05 = {m["factor_id"]: m for m in p05["members"]}
    assert (p05["attempt_count"], p05["eligible_count"], p05["significant_count"]) == (4, 3, 2)
    assert by05["f_pos"]["significant"] and by05["f_neg"]["significant"] and not by05["f_noise"]["significant"] and not by05["f_1457"]["inference_eligible"]
    assert by05["f_pos"]["certified_p_value_alphas"] == [0.01, 0.05] and by05["f_pos"]["p_value_for_adjustment"] == pytest.approx(0.01)
    assert by05["f_pos"]["inference_adjusted_p_value"] == pytest.approx(0.04)

    assert cli.main(["trial-ledger-adjust", "--family", str(fam_path), "--alpha", "0.01", "--output-root", str(tmp_path / "h01")]) == cli.EXIT_SUCCESS
    p01 = json.loads(capsys.readouterr().out)["metrics"]
    assert p01["best"] is None and p01["members"][0]["significance_reason"] == "certified_alpha_floor_exceeds_family_alpha"
