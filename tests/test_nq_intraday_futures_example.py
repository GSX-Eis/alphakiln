"""End-to-end tests for the declarative NQ 1min intraday futures example (ETH & RTH)."""
from __future__ import annotations

from datetime import date
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from backtest_and_analysis.time_series import evaluate_slot
from slots import build_slot_from_config
from utils.time_axis import Frequency

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_DIR = ROOT / "examples" / "nq_intraday_futures"


def _read_cli_outputs(payload: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    assert payload["ok"] is True, payload
    assert payload["metrics"]["causal_gate"]["status"] == "passed"
    items = {item["artifact_type"]: Path(item["path"]) for item in payload["artifacts"]}
    for kind in ("per_bar_labels", "ic_by_horizon", "quantile_stats", "evaluation_summary"):
        item = next(entry for entry in payload["artifacts"] if entry["artifact_type"] == kind)
        assert hashlib.sha256(items[kind].read_bytes()).hexdigest() == item["sha256"]
    summary = json.loads(items["evaluation_summary"].read_text(encoding="utf-8"))
    labels = pd.read_csv(items["per_bar_labels"])
    labels["signal_timestamp"] = pd.to_datetime(labels["signal_timestamp"], utc=True)
    return (
        labels,
        pd.read_csv(items["ic_by_horizon"]),
        pd.read_csv(items["quantile_stats"]),
        summary,
    )


@pytest.mark.parametrize(
    ("manifest_name", "expected_view", "expected_slot_id"),
    [
        ("slot_eth.yaml", "ETH", "nq_intraday_eth"),
        ("slot_rth.yaml", "RTH", "nq_intraday_rth"),
    ],
)
def test_nq_intraday_slot_configs_load_with_expected_metadata_and_calendar(
    manifest_name: str,
    expected_view: str,
    expected_slot_id: str,
) -> None:
    slot = build_slot_from_config(EXAMPLE_DIR / manifest_name)
    assert slot.slot_id == expected_slot_id
    assert slot.bar_feed.view == expected_view
    assert slot.microstructure.view == expected_view
    assert slot.bar_feed.frequency.canonical == "1min"
    assert slot.bar_feed.spec.timestamp_anchor == "bar_start"
    assert slot.bar_feed.spec.source_timezone == "UTC"
    assert slot.bar_feed.spec.volume_mode == "interval"
    assert slot.calendar.calendar_id == "CME Globex Equity"
    assert slot.calendar.rth_reference_calendar == "NYSE"
    assert slot.calendar.sessions().strftime("%Y-%m-%d").tolist() == ["2026-12-01", "2026-12-02"]

    spec = slot.universe.instrument_spec("NQZ26")
    assert spec.asset_class == "futures"
    assert spec.currency == "USD"
    assert spec.contract_multiplier == pytest.approx(20.0)
    assert spec.expiry_date == date(2026, 12, 18)

    profile = slot.microstructure.execution_profile
    assert (profile.entry_price_field, profile.exit_price_field) == ("open", "close")
    assert (profile.min_entry_offset_bars, profile.exit_adjustment) == (1, -1)
    assert (profile.return_unit, profile.gap_rule, profile.boundary_policy, profile.allow_short) == (
        "decimal",
        "endpoints_only",
        "same_session",
        True,
    )

    bars = slot.bar_feed.load(instruments=["NQZ26"])
    assert not bars.empty
    assert set(bars.instrument_id) == {"NQZ26"}
    assert bars.frequency.eq("1min").all()
    if expected_view == "ETH":
        assert len(bars) == 30
        assert pd.Timestamp("2026-12-01T04:00:00Z") in set(bars.timestamp_utc)
        assert pd.Timestamp("2026-12-01T21:00:00Z") in set(bars.timestamp_utc)
    else:
        assert len(bars) == 21
        assert pd.Timestamp("2026-12-01T04:00:00Z") not in set(bars.timestamp_utc)
        assert pd.Timestamp("2026-12-01T21:00:00Z") not in set(bars.timestamp_utc)


@pytest.mark.parametrize("view", ["ETH", "RTH"])
def test_nq_intraday_evaluate_slot_and_cli_hand_computed_oracles(tmp_path: Path, view: str) -> None:
    suffix = view.lower()
    slot = build_slot_from_config(EXAMPLE_DIR / f"slot_{suffix}.yaml")
    bars = slot.bar_feed.read_execution_bars(
        ["NQZ26"],
        Frequency.parse("1m"),
        start_utc=pd.Timestamp("2026-11-30T23:00:00Z"),
        end_utc=pd.Timestamp("2026-12-02T22:00:00Z"),
    )
    factors = bars[["timestamp_utc", "instrument_id"]].assign(factor_value=bars["close"] - bars["open"])

    direct = evaluate_slot(
        slot,
        factors,
        frequency="1m",
        start_date="2026-12-01",
        end_date="2026-12-02",
        instruments=["NQZ26"],
        horizons=[1, 5, 15, 60],
        entry_offset_bars=1,
        analysis_mode="time_series",
        n_quantiles=5,
        min_ic_samples=3,
        apply_tradability_mask=True,
    )

    out_dir = tmp_path / f"eval_{suffix}"
    harness_root = tmp_path / f"harness_{suffix}"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.agent_harness.cli",
            "time-series-analysis",
            "--config",
            f"examples/nq_intraday_futures/eval_{suffix}.json",
            "--output-dir",
            str(out_dir),
            "--output-root",
            str(harness_root),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    labels, ic_df, quantiles_df, summary = _read_cli_outputs(json.loads(proc.stdout))

    assert summary["analysis_mode"] == "time_series"
    assert summary["frequency"] == "1min"
    assert summary["return_unit"] == "decimal"
    assert summary["calendar_identity"]["view"] == view
    assert summary["calendar_identity"]["boundary_policy"] == "same_session"

    # CLI (full-grid FactorBase) and direct evaluate_slot (observed signal keys) must agree on all valid metrics.
    direct_ic = direct.ic_by_horizon.query("scope == 'per_instrument'").set_index("horizon_bars")
    cli_ic = ic_df.query("scope == 'per_instrument'").set_index("horizon_bars")
    for h in (1, 5, 15, 60):
        assert cli_ic.loc[h, "valid_count"] == direct_ic.loc[h, "valid_count"]
        assert cli_ic.loc[h, "spearman_ic"] == pytest.approx(direct_ic.loc[h, "spearman_ic"], nan_ok=True)
        assert cli_ic.loc[h, "ic_status"] == direct_ic.loc[h, "ic_status"]
        assert json.loads(cli_ic.loc[h, "exclusion_counts"])["session_boundary"] == direct_ic.loc[
            h, "exclusion_counts"
        ]["session_boundary"]

    # 1. Valid block: exact entry/exit timestamps, decimal returns, Spearman IC = 1.0, and quantiles.
    by_h_ts = labels.set_index(["horizon_bars", "signal_timestamp"])
    for idx in range(10):
        sig_ts = pd.Timestamp(f"2026-12-01T14:{30 + idx:02d}:00Z")
        row = by_h_ts.loc[(1, sig_ts)]
        assert row["status"] == "valid"
        assert pd.isna(row["exclusion_reason"])
        assert pd.Timestamp(row["entry_timestamp"]) == pd.Timestamp(f"2026-12-01T14:{31 + idx:02d}:00Z")
        assert pd.Timestamp(row["exit_timestamp"]) == pd.Timestamp(f"2026-12-01T14:{32 + idx:02d}:00Z")
        assert row["entry_price"] == pytest.approx(20000.0)
        assert row["exit_price"] == pytest.approx(20000.0 + 20.0 * (idx + 2))
        assert row["return_pct"] == pytest.approx((idx + 2) * 0.001)

    for idx in range(6):
        sig_ts = pd.Timestamp(f"2026-12-01T14:{30 + idx:02d}:00Z")
        row5 = by_h_ts.loc[(5, sig_ts)]
        assert row5["status"] == "valid"
        assert pd.Timestamp(row5["entry_timestamp"]) == pd.Timestamp(f"2026-12-01T14:{31 + idx:02d}:00Z")
        assert pd.Timestamp(row5["exit_timestamp"]) == pd.Timestamp(f"2026-12-01T14:{36 + idx:02d}:00Z")
        assert row5["return_pct"] == pytest.approx((idx + 6) * 0.001)

    assert cli_ic.loc[1, "valid_count"] == (21 if view == "ETH" else 15)
    assert cli_ic.loc[1, "spearman_ic"] == pytest.approx(1.0)
    assert cli_ic.loc[1, "non_overlapping_ic"] == pytest.approx(1.0)
    assert cli_ic.loc[5, "valid_count"] == 6
    assert cli_ic.loc[5, "spearman_ic"] == pytest.approx(1.0)
    assert cli_ic.loc[15, "valid_count"] == 0
    assert cli_ic.loc[15, "ic_status"] == "insufficient_samples"

    q1 = quantiles_df.loc[quantiles_df["horizon_bars"].eq(1)].sort_values("quantile")
    assert q1["quantile"].tolist() == [1, 2, 3, 4, 5]
    if view == "RTH":
        assert q1["sample_count"].tolist() == [3, 3, 3, 3, 3]
        assert q1["mean_return_pct"].tolist() == pytest.approx([0.003, 0.006, 0.009, 0.0125, 0.059 / 3])
        assert q1["median_return_pct"].tolist() == pytest.approx([0.003, 0.006, 0.009, 0.0125, 0.017])
        assert q1["positive_ratio"].eq(1.0).all()
    else:
        assert q1["sample_count"].tolist() == [5, 4, 4, 4, 4]
        assert q1["mean_return_pct"].tolist() == pytest.approx([0.00295, 0.0075, 0.011875, 0.0175, 0.02325])

    # 2. Near-close same_session boundary: RTH truncates at 21:00Z (16:00 ET), ETH continues until 22:00Z (17:00 ET).
    rth_edge_h1 = by_h_ts.loc[(1, pd.Timestamp("2026-12-01T20:59:00Z"))]
    if view == "RTH":
        assert rth_edge_h1["exclusion_reason"] == "session_boundary"
        assert np.isnan(rth_edge_h1["return_pct"])
        for ts_str in ("2026-12-01T20:57:00Z", "2026-12-01T20:58:00Z", "2026-12-01T20:59:00Z"):
            ts = pd.Timestamp(ts_str)
            assert by_h_ts.loc[(5, ts), "exclusion_reason"] == "session_boundary"
            assert by_h_ts.loc[(60, ts), "exclusion_reason"] == "session_boundary"
        assert cli_ic.loc[60, "valid_count"] == 0
    else:
        assert rth_edge_h1["status"] == "valid"
        assert rth_edge_h1["return_pct"] == pytest.approx(0.018)
        assert by_h_ts.loc[(1, pd.Timestamp("2026-12-01T21:58:00Z")), "status"] == "valid"
        assert by_h_ts.loc[(1, pd.Timestamp("2026-12-01T21:58:00Z")), "return_pct"] == pytest.approx(0.022)
        assert by_h_ts.loc[(1, pd.Timestamp("2026-12-01T21:59:00Z")), "exclusion_reason"] == "session_boundary"
        for ts_str in ("2026-12-01T21:57:00Z", "2026-12-01T21:58:00Z", "2026-12-01T21:59:00Z"):
            ts = pd.Timestamp(ts_str)
            assert by_h_ts.loc[(5, ts), "exclusion_reason"] == "session_boundary"
            assert by_h_ts.loc[(60, ts), "exclusion_reason"] == "session_boundary"
        for idx, ts_str in enumerate(("2026-12-01T20:57:00Z", "2026-12-01T20:58:00Z", "2026-12-01T20:59:00Z")):
            row60 = by_h_ts.loc[(60, pd.Timestamp(ts_str))]
            assert row60["status"] == "valid"
            assert row60["return_pct"] == pytest.approx(0.020 + idx * 0.001)
        assert cli_ic.loc[60, "valid_count"] == 3
        assert cli_ic.loc[60, "spearman_ic"] == pytest.approx(1.0)

    # 3. Missing bar (15:02Z omitted): grid slot is factor_missing; adjacent signals record missing_bar without shifting.
    assert by_h_ts.loc[(1, pd.Timestamp("2026-12-01T15:00:00Z")), "status"] == "valid"
    assert by_h_ts.loc[(1, pd.Timestamp("2026-12-01T15:00:00Z")), "return_pct"] == pytest.approx(0.0125)
    assert by_h_ts.loc[(5, pd.Timestamp("2026-12-01T15:00:00Z")), "exclusion_reason"] == "missing_bar"
    assert by_h_ts.loc[(1, pd.Timestamp("2026-12-01T15:01:00Z")), "exclusion_reason"] == "missing_bar"
    assert np.isnan(by_h_ts.loc[(1, pd.Timestamp("2026-12-01T15:01:00Z")), "return_pct"])
    assert by_h_ts.loc[(1, pd.Timestamp("2026-12-01T15:02:00Z")), "exclusion_reason"] == "factor_missing"
    assert by_h_ts.loc[(1, pd.Timestamp("2026-12-01T15:03:00Z")), "status"] == "valid"
    assert by_h_ts.loc[(1, pd.Timestamp("2026-12-01T15:03:00Z")), "return_pct"] == pytest.approx(0.014)
    assert by_h_ts.loc[(1, pd.Timestamp("2026-12-01T15:04:00Z")), "exclusion_reason"] == "missing_bar"
    assert by_h_ts.loc[(1, pd.Timestamp("2026-12-02T15:35:00Z")), "exclusion_reason"] == "insufficient_history"


def test_nq_intraday_output_dir_from_repo_root_creates_no_repo_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spec-First C1: NQ example with --output-dir creates no outputs/tmp/cache in repo root."""
    import os
    import shutil
    from tools.agent_harness import cli, runner

    fake_repo = (tmp_path / "repo").resolve()
    shutil.copytree(EXAMPLE_DIR, fake_repo / "examples" / "nq_intraday_futures")
    existing_py = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv("PYTHONPATH", f"{ROOT}{os.pathsep}{existing_py}" if existing_py else str(ROOT))
    monkeypatch.setattr(runner, "REPO_ROOT", fake_repo)
    monkeypatch.setattr(runner, "DEFAULT_OUTPUT_ROOT", fake_repo / "outputs" / "agent_harness")
    monkeypatch.delenv("ALPHAKILN_OUTPUTS_DIR", raising=False)
    monkeypatch.delenv("TASK_MANAGER_ROOT", raising=False)
    monkeypatch.chdir(fake_repo)

    out_dir = (tmp_path / "nq_eth_out").resolve()
    args = cli.build_parser().parse_args([
        "time-series-analysis",
        "--config", "examples/nq_intraday_futures/eval_eth.json",
        "--output-dir", str(out_dir),
    ])
    result = cli._handle_time_series_analysis(args)
    assert result.ok is True, result.error
    assert (out_dir / "summary.json").is_file()
    assert result.output_dir.resolve().is_relative_to(tmp_path / ".nq_eth_out.harness" / "agent_harness")
    for name in ("outputs", "tmp", "cache"):
        assert not (fake_repo / name).exists()


def _copy_isolated_source_tree(dest: Path) -> Path:
    """Copy runtime packages into an exclusive temporary repo tree for subprocess isolation."""
    import shutil

    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "tests", ".git", "static")
    for name in (
        "backtest_and_analysis",
        "config",
        "data_pipeline",
        "examples",
        "factor_mining",
        "factor_synthesis",
        "factors",
        "slots",
        "targets",
        "tools",
        "utils",
    ):
        src = ROOT / name
        if src.is_dir():
            shutil.copytree(src, dest / name, ignore=ignore)
    if (ROOT / "pyproject.toml").is_file():
        shutil.copy2(ROOT / "pyproject.toml", dest / "pyproject.toml")
    return dest.resolve()


@pytest.fixture(scope="module")
def full_report_bundle(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Run the deterministic NQ 1m full-report ETH/RTH pipeline once for the module."""
    import os
    from examples.nq_intraday_futures import run_full_report_example as full_report_mod

    out_dir = tmp_path_factory.mktemp("nq_full_report")
    isolated_root = _copy_isolated_source_tree(tmp_path_factory.mktemp("nq_isolated_repo_root"))
    external_outputs_dir = tmp_path_factory.mktemp("external_quantation_outputs")
    before_entries = {p.name for p in isolated_root.iterdir()}
    existing_py = os.environ.get("PYTHONPATH", "")
    orig_run = full_report_mod.subprocess.run
    checked_cli_invocations = 0

    def _checked_run(command, **kwargs):
        nonlocal checked_cli_invocations
        if len(command) >= 3 and command[1:3] == ["-m", "tools.agent_harness.cli"]:
            assert Path(kwargs["cwd"]).resolve() == isolated_root
            if checked_cli_invocations == 0:
                probe_code = (
                    "from pathlib import Path\n"
                    "from tools.agent_harness import runner\n"
                    "from utils.local_outputs import output_root\n"
                    "cwd = Path.cwd().resolve()\n"
                    "assert runner.REPO_ROOT.resolve() == cwd, runner.REPO_ROOT\n"
                    "assert runner._is_external_workspace() is False\n"
                    "assert output_root().resolve() == cwd, output_root()\n"
                )
                check = orig_run(
                    [command[0], "-c", probe_code],
                    cwd=kwargs["cwd"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert check.returncode == 0, check.stderr
            checked_cli_invocations += 1
        return orig_run(command, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(full_report_mod, "REPO_ROOT", isolated_root)
        mp.setattr(
            full_report_mod,
            "FACTOR_FILE",
            isolated_root / "examples" / "nq_intraday_futures" / "full_report_factor.py",
        )
        mp.setattr(full_report_mod.subprocess, "run", _checked_run)
        mp.setenv("PYTHONPATH", f"{isolated_root}{os.pathsep}{existing_py}" if existing_py else str(isolated_root))
        mp.delenv("ALPHAKILN_ROOT", raising=False)
        mp.setenv("ALPHAKILN_OUTPUTS_DIR", str(external_outputs_dir))
        summary = full_report_mod.run_full_report(
            out_dir,
            seed=42,
            n_boot=199,
            min_valid_replicates=180,
            run_dry_readback=False,
        )
    after_entries = {p.name for p in isolated_root.iterdir()}
    return {
        "out_dir": out_dir,
        "isolated_root": isolated_root,
        "before_entries": before_entries,
        "after_entries": after_entries,
        "checked_cli_invocations": checked_cli_invocations,
        "external_outputs_dir": external_outputs_dir,
        "summary": summary,
    }


@pytest.mark.parametrize(
    "cutoff_iso",
    [
        "2026-12-01T14:44:00Z",
        "2026-12-02T20:59:00Z",
    ],
)
def test_nq_full_report_factor_i1_prefix_invariance_and_future_perturbation(
    tmp_path: Path,
    cutoff_iso: str,
) -> None:
    """Spec-First C4 (I1): Multi-TF PIT factor is invariant to future truncation and perturbation."""
    from examples.nq_intraday_futures.full_report_factor import NqMultiTimeframeMomentumFactor
    from examples.nq_intraday_futures.run_full_report_example import generate_synthetic_nq_bars

    raw = generate_synthetic_nq_bars(tmp_path / "bars.csv", seed=42)
    raw_bars = pd.DataFrame({
        "timestamp_utc": pd.to_datetime(raw["timestamp"], utc=True),
        "instrument_id": raw["symbol"],
        "open": raw["open"],
        "high": raw["high"],
        "low": raw["low"],
        "close": raw["close"],
        "volume": raw["volume"],
        "observed": True,
    })

    factor = NqMultiTimeframeMomentumFactor(
        None,
        "nq_mtf_probe",
        "2026-12-01",
        "2026-12-04",
        stock_pool=["NQZ26"],
        data_frequency="1m",
        analysis_mode="time_series",
        session_view="ETH",
    )

    cutoff = pd.Timestamp(cutoff_iso)
    full_out = factor.calculate_factor(raw_bars)
    naive_out = factor.calculate_factor(
        raw_bars.assign(timestamp_utc=raw_bars["timestamp_utc"].dt.tz_localize(None))
    )
    pd.testing.assert_frame_equal(naive_out, full_out, check_exact=False, rtol=1e-12, atol=1e-12)
    trunc_bars = raw_bars.loc[raw_bars["timestamp_utc"] <= cutoff].copy()
    trunc_out = factor.calculate_factor(trunc_bars)

    perturbed_bars = raw_bars.copy()
    future_mask = perturbed_bars["timestamp_utc"] > cutoff
    perturbed_bars.loc[future_mask, ["open", "high", "low", "close"]] = 1e6
    perturbed_bars.loc[future_mask, "volume"] = 1.0
    perturbed_out = factor.calculate_factor(perturbed_bars)

    full_prefix = full_out.loc[full_out["timestamp_utc"] <= cutoff].reset_index(drop=True)
    pert_prefix = perturbed_out.loc[perturbed_out["timestamp_utc"] <= cutoff].reset_index(drop=True)
    trunc_prefix = trunc_out.reset_index(drop=True)

    pd.testing.assert_frame_equal(full_prefix, trunc_prefix, check_exact=False, rtol=1e-12, atol=1e-12)
    pd.testing.assert_frame_equal(pert_prefix, trunc_prefix, check_exact=False, rtol=1e-12, atol=1e-12)
    assert full_prefix["factor_value"].notna().sum() >= 512


@pytest.mark.slow
def test_oos_cannot_change_training_fit(full_report_bundle: dict) -> None:
    """Spec-First C4 (I1): Perturbing OOS bars does not mutate the frozen training fit_identity."""
    from examples.nq_intraday_futures.full_report_factor import NqMultiTimeframeMomentumFactor

    out = full_report_bundle["out_dir"]
    slot = build_slot_from_config(out / "config" / "slot_rth.yaml")
    raw = slot.bar_feed.load(instruments=["NQZ26"])
    factor = NqMultiTimeframeMomentumFactor(
        None,
        "probe",
        "2026-12-01",
        "2026-12-04",
        stock_pool=["NQZ26"],
        slot=slot,
        data_frequency="1m",
        analysis_mode="time_series",
        session_view="RTH",
    )
    changed = raw.timestamp_utc.ge(pd.Timestamp("2026-12-02T23:00:00Z"))
    assert changed.any()
    raw.loc[changed, "close"] = raw.loc[changed, "open"] * 1.4
    factors = factor.calculate_factor(raw)
    res = evaluate_slot(
        slot,
        factors,
        frequency="1m",
        start_date="2026-12-01",
        end_date="2026-12-04",
        instruments=["NQZ26"],
        horizons=[1],
        analysis_mode="time_series",
        apply_tradability_mask=True,
        split={"train_end": "2026-12-02T22:00:00Z", "oos_start": "2026-12-02T23:00:00Z"},
        standardization="zscore",
    )
    summary = json.loads((out / "rth" / "summary.json").read_text(encoding="utf-8"))
    assert res.splits["train"]["fit_identity"] == summary["splits"]["train"]["fit_identity"]
    assert res.splits["oos"]["fit_identity"] == res.splits["train"]["fit_identity"]


@pytest.mark.slow
@pytest.mark.parametrize("view", ["ETH", "RTH"])
def test_nq_full_report_e2e_contracts_and_session_isolation(
    full_report_bundle: dict,
    view: str,
) -> None:
    """Spec-First C4/C5 (I1/I2): Full-report artifacts, causal_gate, splits, bootstrap, and same_session."""
    from utils.session_calendar import SessionCalendar

    out_dir = full_report_bundle["out_dir"]
    isolated_root = full_report_bundle["isolated_root"]
    summary = full_report_bundle["summary"]
    assert summary["ok"] is True
    assert full_report_bundle["checked_cli_invocations"] == 3
    assert {name: (isolated_root / name).exists() for name in ("outputs", "tmp", "cache")} == {
        "outputs": False,
        "tmp": False,
        "cache": False,
    }
    assert full_report_bundle["after_entries"] == full_report_bundle["before_entries"]
    assert list(full_report_bundle["external_outputs_dir"].iterdir()) == []

    view_info = summary["views"][view]
    view_dir = out_dir / view.lower()
    assert view_info["causal_gate_status"] == "passed"
    assert view_info["summary_return_unit"] == "decimal"
    assert view_info["diagnostics_return_unit"] == "decimal"
    assert view_info["fit_identity_consistent"] is True
    assert len(view_info["artifacts"]) == 6
    assert all(
        Path(entry["path"]).is_file() and entry["verified"] is True
        for entry in view_info["artifacts"].values()
    )

    # Verify Harness metadata, tmp, and cache stayed under out_dir/.harness/<view> rather than repo root or ALPHAKILN_OUTPUTS_DIR.
    assert (out_dir / ".harness" / view.lower() / "time-series-analysis").is_dir()
    assert not (out_dir / f".{view.lower()}.harness").exists()

    summary_json = json.loads((view_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary_json["result_schema_version"] == "bar_evaluation.v2"
    assert summary_json["return_unit"] == "decimal"
    assert summary_json["diagnostics_report"]["return_unit"] == "decimal"
    assert "Returns are in decimal." in (view_dir / "diagnostics_report.md").read_text(encoding="utf-8")
    assert summary_json["splits"]["train"]["fit_identity"] == summary_json["splits"]["oos"]["fit_identity"]
    assert summary_json["trial_ledger"] is not None

    for split_name in ("train", "oos"):
        split_payload = summary_json["splits"][split_name]
        assert split_payload["quantile_scheme"] == "fitted_on_train"
        by_h = {row["horizon_bars"]: row for row in split_payload["horizons"]}
        for h in (1, 5, 15):
            row = by_h[h]
            assert row["ic"]["sample_count"] >= 512
            assert -1.0 < row["ic"]["spearman_ic"] < 1.0
            boot = row["bootstrap"]
            assert boot["method_version"] == "ts_boot_adaptive_v3_p"
            assert boot["reason"] is None
            assert boot["lower"] < boot["upper"]
            assert boot["p_value"] is None
            assert boot["p_value_reason"] == "insufficient_replicates_for_pvalue"
            assert row["interval_usability"]["descriptive_stats_usable"] is True
            assert row["interval_usability"]["calibration_status"] == "uncalibrated"
            assert sorted(int(k) for k in row["non_overlapping_ic"]) == list(range(h))

    import csv
    from examples.nq_intraday_futures.run_full_report_example import _verify_diagnostics_csv_parity

    with (view_dir / "diagnostics_report.csv").open(newline="", encoding="utf-8") as stream:
        _verify_diagnostics_csv_parity(view, summary_json["diagnostics_report"], list(csv.DictReader(stream)))

    labels = pd.read_csv(view_dir / "per_bar_labels.csv")
    labels["signal_timestamp"] = pd.to_datetime(labels["signal_timestamp"], utc=True)
    h1 = labels.loc[labels["horizon_bars"] == 1].set_index("signal_timestamp")
    close_ts = pd.Timestamp("2026-12-01T21:59:00Z") if view == "ETH" else pd.Timestamp("2026-12-01T20:59:00Z")
    assert h1.loc[close_ts, "exclusion_reason"] == "session_boundary"
    assert h1.loc[pd.Timestamp("2026-12-01T15:02:00Z"), "exclusion_reason"] == "factor_missing"
    assert h1.loc[pd.Timestamp("2026-12-01T15:01:00Z"), "exclusion_reason"] == "missing_bar"

    calendar = SessionCalendar(
        "CMEGlobex_Equity", "2026-12-01", "2026-12-04", rth_reference_calendar="NYSE",
    )
    assert summary_json["calendar_identity"]["calendar_hash"] == calendar.calendar_hash
    assert summary_json["calendar_identity"]["view"] == view
    grid = calendar.bar_grid("1m", "2026-12-01", "2026-12-04", view=view)
    expected = pd.DatetimeIndex(grid["timestamp_utc"])
    for _, rows in labels.groupby("horizon_bars"):
        assert pd.DatetimeIndex(rows["signal_timestamp"]).equals(expected)

    session_of = grid.set_index("timestamp_utc")["session_id"]
    valid_labels = labels.loc[labels["status"] == "valid"]
    entry_ts = pd.to_datetime(valid_labels["entry_timestamp"], utc=True)
    exit_bar_start = pd.to_datetime(valid_labels["exit_timestamp"], utc=True) - pd.Timedelta(minutes=1)
    sig_sess = valid_labels["signal_timestamp"].map(session_of)
    assert sig_sess.notna().all()
    assert entry_ts.map(session_of).equals(sig_sess)
    assert exit_bar_start.map(session_of).equals(sig_sess)


@pytest.mark.slow
def test_nq_full_report_duckdb_readback_and_store_queries(full_report_bundle: dict) -> None:
    """Spec-First C5: Verify atomic DuckDB ingestion, CLI readback, and store queries."""
    from backtest_and_analysis.bar_evaluation import (
        get_bar_evaluation_filter_options,
        query_bar_evaluation_detail,
        query_bar_evaluation_runs,
    )

    out_dir = full_report_bundle["out_dir"]
    summary = full_report_bundle["summary"]
    db_path = Path(summary["results_db"]["path"])
    expected_hashes = {summary["views"]["ETH"]["identity_hash"], summary["views"]["RTH"]["identity_hash"]}
    assert db_path.is_file()
    assert summary["results_db"]["all_tables_exist"] is True
    assert summary["results_db"]["run_count"] == 2
    assert summary["results_db"]["cli_readback_run_count"] == 2
    assert set(summary["results_db"]["verified_identity_hashes"]) == expected_hashes
    assert (out_dir / ".harness" / "read-bar-evaluations").is_dir()

    options = get_bar_evaluation_filter_options(db_path)
    assert options["slot_ids"] == ["nq_intraday_full_eth", "nq_intraday_full_rth"]
    runs = query_bar_evaluation_runs(db_path, factor_name="nq_mtf_momentum")
    assert {run["identity_hash"] for run in runs} == expected_hashes
    for run in runs:
        detail = query_bar_evaluation_detail(db_path, run["identity_hash"])
        assert detail["run"]["return_unit"] == "decimal"
        assert len(detail["split_metrics"]) == 6


@pytest.mark.parametrize("symlink_kind", ["live_symlink", "dangling_symlink"])
def test_full_report_refuses_symlink_output_dir(tmp_path: Path, symlink_kind: str) -> None:
    """Gate 2 CB1: Full-report runner rejects live and dangling symlink --output-dir paths."""
    from examples.nq_intraday_futures.run_full_report_example import run_full_report

    target = tmp_path / ("existing_target" if symlink_kind == "live_symlink" else "missing_target")
    if symlink_kind == "live_symlink":
        target.mkdir()
    link = tmp_path / "out_symlink"
    link.symlink_to(target, target_is_directory=True)

    with pytest.raises(ValueError, match="symlink"):
        run_full_report(link)
    if symlink_kind == "live_symlink":
        assert list(target.iterdir()) == []
    else:
        assert not target.exists()


def test_full_report_refuses_existing_run(tmp_path: Path) -> None:
    """Spec-First B1 / CB4: Re-running into a non-empty output directory fails closed without mutating files."""
    from examples.nq_intraday_futures.run_full_report_example import run_full_report

    out = tmp_path / "already"
    paths = [out / rel for rel in ("data/bars.csv", "eth/summary.json", "rth/summary.json", "evaluations.duckdb")]
    for idx, path in enumerate(paths):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"sentinel-{idx}\n", encoding="utf-8")
    before = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    with pytest.raises(FileExistsError):
        run_full_report(out, seed=43, n_boot=199, min_valid_replicates=180)
    assert [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths] == before


def _make_sample_diagnostics_bundle() -> tuple[dict, str, list[dict[str, str]], str]:
    """Build a minimal valid time_series_diagnostics.v2 report + CSV/Markdown in memory."""
    import csv
    import io
    from backtest_and_analysis.time_series.diagnostics_report import (
        diagnostics_csv_columns,
        diagnostics_rows,
        render_diagnostics_markdown,
    )
    from backtest_and_analysis.time_series.evaluator import EXCLUSION_COLUMNS

    direction = {
        "hits": 300, "denominator": 550, "up_count": 280,
        "accuracy": 0.5454545454545454, "up_baseline": 0.509090909090909,
        "lift": 0.03636363636363637, "reason": None,
    }
    ret_dist = {
        "n_samples": 550, "mean": 0.00012, "standard_error": 0.00004,
        "p5": -0.0015, "p25": -0.0004, "p50": 0.0001, "p75": 0.0006, "p95": 0.0017,
        "mean_le_p5": -0.0021, "mean_le_p25": -0.0009, "mean_ge_p75": 0.0011, "mean_ge_p95": 0.0023,
        "reason": None,
    }
    excl = {k: 0 for k in EXCLUSION_COLUMNS}
    horizons = []
    for split_name in ("train", "oos"):
        for h in (1, 5, 15):
            horizons.append({
                "instrument_id": "NQZ26",
                "frequency": "1min",
                "horizon_bars": h,
                "split": split_name,
                "split_purged_count": 0 if split_name == "train" else 2,
                "counts": {"total_count": 780, "valid_count": 550, "excluded_count": 230, "exclusion_counts": excl},
                "ic": {"sample_count": 550, "spearman_ic": 0.12, "reason": None},
                "bootstrap": {
                    "grid_size": 780, "block_length": 5, "seed": 42, "n_boot": 199,
                    "valid_replicates": 199, "min_valid_replicates": 180, "alpha": 0.05,
                    "lower": 0.04, "upper": 0.20, "reason": None,
                    "method_version": "ts_boot_adaptive_v3_p",
                    "p_value": None, "p_value_reason": "insufficient_replicates_for_pvalue",
                },
                "direction": dict(direction),
                "return_distribution": dict(ret_dist),
                "buckets": {str(q): {"direction": dict(direction), "return_distribution": dict(ret_dist)} for q in range(1, 6)},
                "non_overlapping_ic": {str(p): {"sample_count": 550 // h, "spearman_ic": 0.11, "reason": None} for p in range(h)},
            })
    report = {
        "schema": "time_series_diagnostics.v2",
        "return_unit": "decimal",
        "quantile_scope": "fitted_on_train",
        "horizons": horizons,
    }
    raw_rows = diagnostics_rows(report)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=diagnostics_csv_columns(report))
    writer.writeheader()
    writer.writerows(raw_rows)
    csv_text = buf.getvalue()
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    md_text = render_diagnostics_markdown(report, raw_rows)
    return report, csv_text, rows, md_text


@pytest.mark.parametrize(
    "mutation",
    ["missing_group", "bad_ci", "bad_bucket_return_p50", "missing_bucket_row"],
)
def test_full_report_diagnostics_rejects_mutations(mutation: str) -> None:
    """Spec-First B3 / Gate 2 CB2: Diagnostics parity check rejects overall, bucket, and group corruptions."""
    from examples.nq_intraday_futures.run_full_report_example import _verify_diagnostics_csv_parity

    report, _, rows, _ = _make_sample_diagnostics_bundle()
    _verify_diagnostics_csv_parity("ETH", report, rows)

    if mutation == "missing_group":
        report["horizons"] = [
            r for r in report["horizons"] if (r["split"], r["horizon_bars"]) != ("oos", 15)
        ]
        rows = [r for r in rows if (r["split"], r["horizon_bars"]) != ("oos", "15")]
    elif mutation == "bad_ci":
        next(r for r in rows if r["scope"] == "overall")["bootstrap_lower"] = "0.99"
    elif mutation == "bad_bucket_return_p50":
        next(r for r in rows if r["scope"] == "bucket")["return_p50"] = "123"
    else:
        drop_idx = next(i for i, r in enumerate(rows) if r["scope"] == "bucket")
        rows.pop(drop_idx)

    with pytest.raises(AssertionError):
        _verify_diagnostics_csv_parity("ETH", report, rows)


@pytest.mark.parametrize("mutation", ["json_percent", "markdown_percent"])
def test_full_report_view_payload_rejects_unit_mismatch(tmp_path: Path, mutation: str) -> None:
    """Gate 2 CB2: _verify_view_payload rejects non-decimal diagnostics_report JSON or Markdown units."""
    from examples.nq_intraday_futures.run_full_report_example import _verify_view_payload

    report, csv_text, _, md_text = _make_sample_diagnostics_bundle()
    view_dir = tmp_path / "eth"
    view_dir.mkdir()
    fit_identity = {"1min": {"NQZ26": {"sha256": "f" * 64}}}
    splits = {}
    for split_name in ("train", "oos"):
        splits[split_name] = {
            "quantile_scheme": "fitted_on_train",
            "fit_identity": fit_identity,
            "horizons": [
                {
                    "horizon_bars": h["horizon_bars"],
                    "split_purged_count": h["split_purged_count"],
                    "ic": h["ic"],
                    "bootstrap": h["bootstrap"],
                    "interval_usability": {"descriptive_stats_usable": True},
                    "direction": h["direction"],
                    "non_overlapping_ic": h["non_overlapping_ic"],
                }
                for h in report["horizons"]
                if h["split"] == split_name
            ],
        }
    summary_obj = {
        "result_schema_version": "bar_evaluation.v2",
        "return_unit": "decimal",
        "trial_ledger": {"method": "holm"},
        "interval_usability": {"descriptive_stats_usable": True},
        "splits": splits,
        "diagnostics_report": report,
    }
    files = {
        "per_bar_labels": view_dir / "per_bar_labels.csv",
        "ic_by_horizon": view_dir / "ic_by_horizon.csv",
        "quantile_stats": view_dir / "quantile_stats.csv",
        "evaluation_summary": view_dir / "summary.json",
        "diagnostics_report_csv": view_dir / "diagnostics_report.csv",
        "diagnostics_report_markdown": view_dir / "diagnostics_report.md",
    }
    for kind in ("per_bar_labels", "ic_by_horizon", "quantile_stats"):
        files[kind].write_text("col\n1\n", encoding="utf-8")
    files["diagnostics_report_csv"].write_text(csv_text, encoding="utf-8")
    files["diagnostics_report_markdown"].write_text(md_text, encoding="utf-8")
    files["evaluation_summary"].write_text(json.dumps(summary_obj), encoding="utf-8")

    def _build_payload() -> dict:
        return {
            "metrics": {
                "causal_gate": {"status": "passed"},
                "result_identity": {"identity_hash": "a" * 64},
            },
            "artifacts": [
                {
                    "artifact_type": kind,
                    "path": str(path),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
                for kind, path in files.items()
            ],
        }

    # Baseline unmutated payload must pass before applying the unit mutation.
    _verify_view_payload("ETH", _build_payload(), view_dir, min_valid_replicates=180)

    if mutation == "json_percent":
        summary_obj["diagnostics_report"]["return_unit"] = "percent"
        files["evaluation_summary"].write_text(json.dumps(summary_obj), encoding="utf-8")
    else:
        assert "Returns are in decimal." in md_text
        files["diagnostics_report_markdown"].write_text(
            md_text.replace("Returns are in decimal.", "Returns are in percent."),
            encoding="utf-8",
        )

    with pytest.raises(AssertionError, match="decimal"):
        _verify_view_payload("ETH", _build_payload(), view_dir, min_valid_replicates=180)
