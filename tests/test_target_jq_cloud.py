"""Exercise the bundle compiler and virtual JoinQuant runtime with offline inputs."""
from __future__ import annotations

import ast
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import duckdb

from market_db_samples import declare_market_db
import pandas as pd
import pytest

from test_deploy_target_contracts_and_signal_export import _make_bundle
from factor_synthesis import StrategyFactorSpec, write_strategy_bundle
from factor_synthesis.strategy_bundle import sha256_file
from factor_synthesis.vectorbt_adapter.slot_provider import SlotDataProvider
from tools.alignment.virtual_cloud_check import execute_bundle_candidate
from slots.jq_ashare_local import build_jq_ashare_local
from utils.time_axis import BarSchedule, Frequency
from targets import (
    TARGET_ALIGNMENT_MISMATCH,
    TARGET_ARTIFACT_INTEGRITY_FAILED,
    TARGET_AUX_FEATURE_UNSUPPORTED,
    TARGET_BUNDLE_INVALID,
    TARGET_EXECUTION_CONTRACT_UNSUPPORTED,
    TARGET_SIGNAL_SOURCE_MISSING,
    TARGET_SLOT_INCOMPATIBLE,
    DeployTarget,
    DeployArtifactManifest,
    DeployTargetError,
    build_default_target_registry,
    verify_deploy_manifest,
)
from targets.jq_cloud import JqCloudTarget
from targets.jq_cloud.compiler import DUMPER_FILENAME, REQUIREMENTS_FILENAME, STRATEGY_FILENAME

ROOT = Path(__file__).resolve().parents[1]
STOCKS = ["000001.XSHE", "000002.XSHE", "600001.XSHG"]
FREEZE_PATHS = (
    "targets/jq_cloud/_runtime/factor_base.py.txt",
    "targets/jq_cloud/_runtime/jq_factor_adapter.py.txt",
)


@pytest.fixture
def cloud_bundle(tmp_path):
    return _build_cloud_bundle(tmp_path)


def _build_cloud_bundle(tmp_path, frequency="1d", *, aux_features=("close",)):
    bundle, sources = _make_bundle(
        tmp_path, slot_id="jq_ashare_local", frequency=frequency, allow_short=False,
        benchmark_instrument="000300.XSHG",
        rebalance_config={"selection_mode": "top_k", "top_k": 1},
    )
    factors = (
        replace(bundle.factors[0], source_module="fixture.alpha.Alpha", aux_features_required=aux_features),
        StrategyFactorSpec("beta", "4" * 64, frequency, source_module="fixture.beta.Beta"),
    )
    bundle = replace(bundle, factors=factors, bundle_hash="")
    model_path = sources["models/weights.json"]
    payload = json.loads(model_path.read_text())
    payload["index"]["models"][0]["standardize"] = False
    model_path.write_text(json.dumps(payload), encoding="utf-8")
    bundle = replace(
        bundle,
        model_artifacts=(replace(bundle.model_artifacts[0], sha256=sha256_file(model_path), size_bytes=model_path.stat().st_size),),
        bundle_hash="",
    )
    bundle_dir = write_strategy_bundle(bundle, tmp_path / "bundle", source_files=sources)
    files = {}
    for factor_id, name, field, operation in (
        ("alpha", "Alpha", "close", "* 2"),
        ("beta", "Beta", "open", "+ 1"),
    ):
        path = tmp_path / (name + ".py")
        path.write_text(
            "from utils.factor_base import FactorBase\n"
            f"class {name}(FactorBase):\n"
            f"    required_fields = [{field!r}]\n"
            "    def calculate_factor(self, frame):\n"
            f"        return frame.pivot(index='date', columns='code', values={field!r}) {operation}\n",
            encoding="utf-8",
        )
        files[factor_id] = path
    requirements = tmp_path / "requirements.json"
    requirements.write_text(json.dumps({"factors": {
        "Alpha": {"requirements": {"daily": {"min_days": 1, "fields": ["close"]}}},
        "Beta": {"requirements": {"daily": {"min_days": 1, "fields": ["open"]}}},
        "Unused": {"requirements": {"daily": {"min_days": 999, "fields": ["volume"]}}},
    }}), encoding="utf-8")
    frames = pd.DataFrame({
        "date": pd.Timestamp("2023-03-01"), "code": STOCKS,
        "close": [1.5, 1.0, float("nan")], "open": [0.0, 4.0, 6.0],
    })
    return bundle, bundle_dir, files, requirements, frames


@pytest.mark.parametrize("slot_id", ["cn_futures", "global_futures", "declarative_custom"])
def test_incompatible_market_slots(tmp_path, slot_id):
    bundle, _ = _make_bundle(
        tmp_path, slot_id=slot_id, frequency="1d", allow_short=False, benchmark_instrument=None,
    )
    report = JqCloudTarget().check_compatibility(bundle)
    assert not report.compatible
    assert report.issues[0].code == TARGET_SLOT_INCOMPATIBLE


def test_execution_and_auxiliary_feature_gates(tmp_path, cloud_bundle):
    target = JqCloudTarget()
    short_bundle, _ = _make_bundle(
        tmp_path, slot_id="jq_ashare_local", frequency="1d", allow_short=True, benchmark_instrument=None,
    )
    weekly_bundle = replace(short_bundle, allow_short=False,
                            execution_profile=dict(short_bundle.execution_profile, allow_short=False),
                            frequency="1w", bundle_hash="")
    bundle, _, files, _, _ = cloud_bundle
    unsupported_model = replace(bundle, synthesis_method="lightgbm", bundle_hash="")
    for candidate in (short_bundle, weekly_bundle, unsupported_model):
        assert target.check_compatibility(candidate).issues[0].code == TARGET_EXECUTION_CONTRACT_UNSUPPORTED

    alpha, beta = bundle.factors
    restricted = replace(bundle, factors=(
        replace(alpha, aux_features_required=("unmapped_volume", "unknown_alpha")),
        replace(beta, aux_features_required=("unknown_beta",)),
    ), bundle_hash="")
    report = target.check_compatibility(restricted, factor_files=files)
    assert not report.compatible
    assert {issue.code for issue in report.issues} == {TARGET_AUX_FEATURE_UNSUPPORTED}
    assert all(field in report.issues[0].message for field in ("alpha", "unknown_alpha", "unmapped_volume"))
    assert "beta" in report.issues[1].message
    assert "unknown_beta" in report.issues[1].message
    assert target.check_compatibility(bundle).issues[0].code == TARGET_BUNDLE_INVALID


def _export(target, fixture, output, **kwargs):
    bundle, bundle_dir, files, requirements, _ = fixture
    return target.export(
        bundle, output, bundle_dir=bundle_dir, factor_files=files,
        requirements_path=requirements, **kwargs,
    )




def _verify(target, fixture, artifact, **kwargs):
    bundle, bundle_dir, _, _, frames = fixture
    inputs = {
        "bundle_dir": bundle_dir,
        "trusted_manifest_hash": artifact.manifest_hash if isinstance(artifact, DeployArtifactManifest) else None,
        "virtual_cloud_inputs": {
            "stocks": STOCKS, "asof": "2023-03-01", "bars_by_frequency": {"daily": frames},
        },
        "local_factor_values": pd.DataFrame({
            "beta": [7.0, 5.0, 1.0], "alpha": [float("nan"), 2.0, 3.0],
        }, index=STOCKS[::-1]),
        "local_positions": {STOCKS[1]: 1.0},
    }
    inputs.update(kwargs)
    return target.verify_alignment(bundle, artifact, **inputs)


def test_compile_probe_and_virtual_alignment(tmp_path, cloud_bundle):
    target = build_default_target_registry().get("jq_cloud")
    assert isinstance(target, DeployTarget)
    bundle, bundle_dir, files, _, _ = cloud_bundle
    assert target.check_compatibility(bundle_dir, factor_files=list(files.values())).compatible
    output = tmp_path / "candidate"
    output.mkdir()
    manifest = _export(target, cloud_bundle, output)
    assert manifest.bundle_hash == bundle.bundle_hash
    assert manifest.slot_id == bundle.slot_id
    assert manifest.metadata["auto_deploy_blocked"] is True
    assert manifest.metadata["human_approval_required"] is True
    assert len(manifest.metadata["frozen_cloud_runtime_hashes"]) == 2
    assert set(path.name for path in output.iterdir()) == {
        STRATEGY_FILENAME, DUMPER_FILENAME, REQUIREMENTS_FILENAME, "deploy_manifest.json",
    }
    assert verify_deploy_manifest(output) == manifest
    for filename in (STRATEGY_FILENAME, DUMPER_FILENAME):
        code = (output / filename).read_text()
        ast.parse(code, feature_version=(3, 6))
        assert "STRATEGY_BUNDLE_METADATA" in code
        assert all(f"class {name}" in code for name in ("Alpha", "Beta"))
    assert "def dump_factor_values(" in (output / DUMPER_FILENAME).read_text()
    assert set(json.loads((output / REQUIREMENTS_FILENAME).read_text())["factors"]) == {"Alpha", "Beta"}

    modules = {name: sys.modules.get(name) for name in ("jqdata", "jqfactor", "factor_base", "jq_adapter")}
    report = _verify(target, cloud_bundle, manifest, write_report=True)
    assert report.passed, report.to_dict()
    assert report.max_abs_diff <= 1e-12
    assert report.metrics["factor_values_count"] == 6
    assert report.metrics["target_positions_count"] == 1
    assert {check.name for check in report.checks} >= {
        "python36_syntax", "bundle_imports", "legacy_pandas_api",
        "cloud_runtime_budget:Alpha", "cloud_runtime_budget:Beta",
        "virtual_cloud_load", "factor_values", "target_positions",
    }
    assert all(sys.modules.get(name) is old for name, old in modules.items())
    assert json.loads((output / "alignment_report.json").read_text()) == report.to_dict()
    with pytest.raises(DeployTargetError, match="empty output directory"):
        _export(target, cloud_bundle, output)


def test_virtual_price_api_uses_frozen_adapter(tmp_path, cloud_bundle):
    target = JqCloudTarget()
    manifest = _export(target, cloud_bundle, tmp_path / "candidate")
    frames = cloud_bundle[-1].assign(volume=100.0, factor=1.0)
    calls = []

    def get_price(**kwargs):
        calls.append(kwargs)
        codes = kwargs["security"]
        if isinstance(codes, str):
            codes = [codes]
        fields = kwargs.get("fields", ["open", "close", "volume", "factor"])
        return frames.loc[frames.code.isin(codes), ["date", "code", *fields]]

    report = _verify(
        target, cloud_bundle, manifest,
        virtual_cloud_inputs={"stocks": STOCKS, "asof": "2023-03-01", "api": {"get_price": get_price}},
    )
    assert report.passed, report.to_dict()
    assert any(call.get("fq") == "pre" and set(call["fields"]) >= {"open", "close"} for call in calls)


def _minute_requirements(fixture, frequency, bars):
    path = fixture[3]
    config = json.loads(path.read_text())
    for name, field in (("Alpha", "close"), ("Beta", "open")):
        config["factors"][name]["requirements"] = {
            frequency: {"min_bars": bars, "fields": [field]},
        }
    path.write_text(json.dumps(config))


def _minute_session(day):
    return pd.date_range(day + " 09:45", periods=8, freq="15min").append(
        pd.date_range(day + " 13:15", periods=8, freq="15min")
    )


def _price_api(frames):
    def get_price(*, security, end_date, frequency, fields=None, count=None, **kwargs):
        frame = frames[frequency]
        codes = [security] if isinstance(security, str) else security
        data = frame.loc[frame.code.isin(codes) & (frame.date <= pd.Timestamp(end_date))]
        columns = ["date", "code", *fields] if fields is not None else list(data.columns)
        return data.sort_values("date").groupby("code").tail(count)[columns]

    return get_price


def test_incomplete_minute_session_rejected_by_both_price_inputs(tmp_path, cloud_bundle):
    target = JqCloudTarget()
    _minute_requirements(cloud_bundle, "5m", 1)
    manifest = _export(target, cloud_bundle, tmp_path / "candidate")
    frames = {"5m": cloud_bundle[-1].assign(date=pd.Timestamp("2023-03-01 09:45"))}
    for provider in ({"bars_by_frequency": frames}, {"api": {"get_price": _price_api(frames)}}):
        report = _verify(target, cloud_bundle, manifest, virtual_cloud_inputs={
            "stocks": STOCKS, "asof": "2023-03-01", **provider,
        })
        assert not report.passed
        assert "factor_input_empty" in report.checks[-1].reason


def test_full_15_minute_session_initializes_and_runs_daily_factor(tmp_path, cloud_bundle):
    target = JqCloudTarget()
    _minute_requirements(cloud_bundle, "15m", 16)
    manifest = _export(target, cloud_bundle, tmp_path / "candidate")
    bars = pd.concat([cloud_bundle[-1].assign(date=ts) for ts in _minute_session("2023-03-01")])
    report = _verify(target, cloud_bundle, manifest, virtual_cloud_inputs={
        "stocks": STOCKS, "asof": "2023-03-01", "bars_by_frequency": {"15m": bars},
    })
    assert report.passed, report.to_dict()


def test_minute_factor_frequency_plan_mismatch_rejected_before_export(tmp_path):
    fixture = _build_cloud_bundle(tmp_path, "15min")
    _minute_requirements(fixture, "5m", 48)
    bundle, _, files, requirements, _ = fixture
    target = JqCloudTarget()
    report = target.check_compatibility(bundle, factor_files=files, requirements_path=requirements)
    assert not report.compatible
    assert report.issues[0].code == TARGET_EXECUTION_CONTRACT_UNSUPPORTED
    with pytest.raises(DeployTargetError) as error:
        _export(target, fixture, tmp_path / "candidate")
    assert error.value.code == TARGET_EXECUTION_CONTRACT_UNSUPPORTED
    assert not (tmp_path / "candidate").exists()


def test_minute_signal_and_callback_use_available_slot_bar(tmp_path):
    frequency = Frequency.parse("5min")
    fixture = _build_cloud_bundle(tmp_path, frequency.canonical)
    _minute_requirements(fixture, frequency.joinquant, 48)
    target = JqCloudTarget()
    output = tmp_path / "candidate"
    manifest = _export(target, fixture, output)
    previous_day, day = "2023-02-28", "2023-03-01"

    with duckdb.connect(":memory:") as conn:
        declare_market_db(conn, 'cn_equity')
        slot = build_jq_ashare_local(conn, start=previous_day, end=day)
        grid = slot.calendar.bar_grid(frequency, previous_day, day)
        schedule = BarSchedule(slot.calendar, frequency)
        available = pd.DatetimeIndex([schedule.available_at(key) for key in grid.timestamp_utc])
        local_ends = available.tz_convert("Asia/Shanghai").tz_localize(None)
        winners = {"09:35": 0, "09:55": 0, "10:00": 1, "10:05": 2, "11:30": 1}
        bars = pd.concat([
            fixture[-1].assign(
                date=end, close=[10.0 if i == winners.get(end.strftime("%H:%M"), 2) else 1.0 for i in range(3)],
                open=1.0, high=10.0, low=1.0, volume=1.0, factor=1.0,
            )
            for end in local_ends
        ], ignore_index=True)
        conn.register("fixture_prices", bars)
        conn.execute("CREATE TABLE price_data_5m AS SELECT code AS stock_code, * EXCLUDE (code) FROM fixture_prices")
        frames = {frequency.joinquant: bars}
        utc_frames = {frequency.joinquant: bars.assign(date=bars.date.dt.tz_localize("Asia/Shanghai").dt.tz_convert("UTC"))}
        namespace = execute_bundle_candidate(
            (output / STRATEGY_FILENAME).read_text(), STRATEGY_FILENAME, {"get_price": _price_api(frames)},
        )
        context = SimpleNamespace(
            previous_date=pd.Timestamp(previous_day).date(),
            strategy_universe=STOCKS, strategy_rebalance_due=True,
        )
        namespace["initialize"](context)

        for decision, expected_open, winner in (
            ("09:30", "2023-02-28T06:55:00+00:00", STOCKS[2]),
            ("09:35", "2023-03-01T01:30:00+00:00", STOCKS[0]),
            ("10:00", "2023-03-01T01:55:00+00:00", STOCKS[1]),
            ("10:05", "2023-03-01T02:00:00+00:00", STOCKS[2]),
            ("13:00", "2023-03-01T03:25:00+00:00", STOCKS[1]),
        ):
            local_decision = pd.Timestamp(day + " " + decision, tz="Asia/Shanghai")
            decision_utc = local_decision.tz_convert("UTC")
            signal_open = grid.timestamp_utc[available <= decision_utc].iloc[-1]
            key = SlotDataProvider.bar_key(signal_open, daily_naive=False)
            assert key == expected_open
            local = slot.bar_feed.read_signal_bars(
                STOCKS, frequency, start_utc=signal_open, end_utc=signal_open, as_of_utc=decision_utc,
            ).set_index("instrument_id")
            factors = pd.DataFrame({"alpha": local.close * 2, "beta": local.open + 1})
            scores = factors.alpha * 0.6 + factors.beta * 0.4
            assert scores.idxmax() == winner
            expected = {winner: 1.0}
            report = _verify(target, fixture, manifest, virtual_cloud_inputs={
                "stocks": STOCKS, "asof": key, "bars_by_frequency": utc_frames,
            }, local_factor_values=factors, local_positions=expected)
            assert report.passed, report.to_dict()
            context.current_dt = local_decision.tz_localize(None)
            namespace["handle_data"](context, None)
            assert context.strategy_target_weights == expected

    missing = (bars.date == pd.Timestamp(day + " 09:35")) & (bars.code == STOCKS[0])
    report = _verify(target, fixture, manifest, virtual_cloud_inputs={
        "stocks": STOCKS, "asof": day + "T01:55:00Z",
        "bars_by_frequency": {frequency.joinquant: bars.loc[~missing]},
    })
    assert not report.passed
    assert "factor_input_incomplete_current_session" in report.checks[-1].reason


def test_preflight_rejects_aux_unmapped_at_actual_input_frequency(tmp_path):
    fixture = _build_cloud_bundle(tmp_path, aux_features=("close", "style_factor_exposure.beta"))
    _minute_requirements(fixture, "15m", 16)
    bundle, _, files, requirements, _ = fixture
    target = JqCloudTarget()
    report = target.check_compatibility(bundle, factor_files=files, requirements_path=requirements)
    assert not report.compatible
    issue = report.issues[0]
    assert issue.code == TARGET_AUX_FEATURE_UNSUPPORTED
    assert "style_factor_exposure.beta" in issue.message
    assert "15m" in issue.message
    with pytest.raises(DeployTargetError) as error:
        _export(target, fixture, tmp_path / "candidate")
    assert error.value.code == issue.code
    assert str(error.value) == f"[{issue.code}] {issue.message}"


def test_qualified_aux_field_reaches_slice_and_virtual_api(tmp_path):
    fixture = _build_cloud_bundle(tmp_path, aux_features=("close", "style_factor_exposure.beta"))
    bundle, _, files, _, bars = fixture
    target = JqCloudTarget()
    assert target.check_compatibility(bundle, factor_files=files).compatible
    source = files["alpha"]
    source.write_text(source.read_text().replace(
        "        return frame.pivot", "        assert 'FACTOR_CNE5_BETA' in frame.columns\n        return frame.pivot",
    ))
    output = tmp_path / "candidate"
    manifest = _export(target, fixture, output)
    requirements = json.loads((output / REQUIREMENTS_FILENAME).read_text())
    assert requirements["factors"]["Alpha"]["requirements"]["daily"]["fields"] == ["FACTOR_CNE5_BETA", "close"]
    calls = []

    def get_factor_values(*, securities, factors, start_date, end_date):
        calls.append(factors)
        return {"beta": pd.DataFrame(1.0, index=[pd.Timestamp("2023-03-01")], columns=securities)}

    report = _verify(target, fixture, manifest, virtual_cloud_inputs={
        "stocks": STOCKS, "asof": "2023-03-01", "bars_by_frequency": {"daily": bars},
        "api": {"get_factor_values": get_factor_values},
    })
    assert report.passed, report.to_dict()
    assert calls == [["beta"]]


@pytest.mark.parametrize("failure", ["factor", "position", "sha256", "keys", "missing", "symlink", "binding", "asof"])
def test_alignment_fails_closed(tmp_path, cloud_bundle, failure):
    target = JqCloudTarget()
    output = tmp_path / "candidate"
    manifest = _export(target, cloud_bundle, output, generate_dumper=False)
    expected_code = TARGET_ALIGNMENT_MISMATCH
    kwargs = {"trusted_manifest_hash": manifest.manifest_hash}
    if failure == "factor":
        kwargs["local_factor_values"] = pd.DataFrame({
            "alpha": [3 + 2e-12, 2.0, float("nan")], "beta": [1.0, 5.0, 7.0],
        }, index=STOCKS)
    elif failure == "position":
        kwargs["local_positions"] = {STOCKS[1]: 0.99}
    elif failure == "keys":
        kwargs["local_positions"] = {STOCKS[0]: 1.0}
    elif failure == "missing":
        kwargs["local_positions"] = None
        expected_code = TARGET_SIGNAL_SOURCE_MISSING
    elif failure == "asof":
        expected_code = TARGET_SIGNAL_SOURCE_MISSING
        kwargs["virtual_cloud_inputs"] = {
            "stocks": STOCKS, "asof": "today", "bars_by_frequency": {"daily": cloud_bundle[-1]},
        }
    else:
        expected_code = TARGET_ARTIFACT_INTEGRITY_FAILED
        path = output / STRATEGY_FILENAME
        if failure == "sha256":
            path.write_text("# changed\n")
        elif failure == "symlink":
            outside = tmp_path / "outside.py"
            path.replace(outside)
            path.symlink_to(outside)
        else:
            manifest_path = output / "deploy_manifest.json"
            manifest_path.write_text(replace(manifest, bundle_hash="a" * 64, manifest_hash="").to_json())
    report = _verify(target, cloud_bundle, output, **kwargs)
    assert not report.passed
    assert report.error_code == expected_code, report.to_dict()
    if failure in {"factor", "position"}:
        assert report.max_abs_diff > 1e-12
    if failure == "asof":
        assert "ISO date" in report.checks[-1].reason


def test_alignment_requires_trusted_export_and_references_before_loading(tmp_path, cloud_bundle, monkeypatch):
    target = JqCloudTarget()
    output = tmp_path / "candidate"
    manifest = _export(target, cloud_bundle, output, generate_dumper=False)

    def unexpected_load(*args, **kwargs):
        pytest.fail("Candidate reached the virtual runtime without trusted provenance and inputs")

    monkeypatch.setattr("targets.jq_cloud.verifier.execute_bundle_candidate", unexpected_load)
    missing = _verify(target, cloud_bundle, manifest, local_positions=None)
    assert missing.error_code == TARGET_SIGNAL_SOURCE_MISSING
    untrusted = _verify(target, cloud_bundle, output)
    assert untrusted.checks[-1].name == "trusted_compilation"
    assert untrusted.error_code == TARGET_ARTIFACT_INTEGRITY_FAILED

    strategy = output / STRATEGY_FILENAME
    strategy.write_text(strategy.read_text() + "\n# Alternate candidate\n")
    entries = tuple(
        replace(item, sha256=sha256_file(strategy), size_bytes=strategy.stat().st_size)
        if item.path == STRATEGY_FILENAME else item
        for item in manifest.artifacts
    )
    rebuilt = replace(manifest, artifacts=entries, manifest_hash="")
    (output / "deploy_manifest.json").write_text(rebuilt.to_json())
    rejected = _verify(target, cloud_bundle, output, trusted_manifest_hash=manifest.manifest_hash)
    assert rejected.checks[-1].name == "trusted_compilation"
    assert rejected.error_code == TARGET_ARTIFACT_INTEGRITY_FAILED


def test_budget_preflight_uses_runtime_window(tmp_path, cloud_bundle):
    target = JqCloudTarget()
    bundle, bundle_dir, files, requirements, _ = cloud_bundle
    config = json.loads(requirements.read_text())
    config["factors"]["Alpha"] = {
        "requirements": {"5m": {"min_bars": 100, "fields": ["close"]}},
        "runtime": {"window": 5001},
    }
    requirements.write_text(json.dumps(config))
    manifest = _export(target, cloud_bundle, tmp_path / "candidate")
    report = _verify(target, cloud_bundle, manifest)
    assert report.error_code == TARGET_EXECUTION_CONTRACT_UNSUPPORTED, report.to_dict()
    assert any("cloud_runtime_budget_risk:5m:bars=5040" in warning for warning in report.warnings)
    assert not any(check.name == "virtual_cloud_load" for check in report.checks)


@pytest.mark.parametrize(("window", "request_count"), [(4992, 5040), (4993, 5088)])
def test_budget_preflight_counts_partial_session_and_rounding(tmp_path, window, request_count):
    fixture = _build_cloud_bundle(tmp_path, "5min")
    _minute_requirements(fixture, "5m", window)
    target = JqCloudTarget()
    output = tmp_path / "candidate"
    manifest = _export(target, fixture, output)
    bars = fixture[-1].assign(date=pd.Timestamp("2023-03-01 09:35"))
    get_price = _price_api({"5m": bars})
    calls = []

    def record_price(**kwargs):
        calls.append(kwargs["count"])
        return get_price(**kwargs)

    report = _verify(target, fixture, manifest, virtual_cloud_inputs={
        "stocks": STOCKS, "asof": "2023-03-01 09:35", "api": {"get_price": record_price},
    })
    assert report.error_code == TARGET_EXECUTION_CONTRACT_UNSUPPORTED, (report.to_dict(), calls)
    assert f"Alpha:cloud_runtime_budget_risk:5m:bars={request_count}" in report.warnings
    candidate = execute_bundle_candidate(
        (output / STRATEGY_FILENAME).read_text(), STRATEGY_FILENAME, {"get_price": record_price},
    )
    with pytest.raises(ValueError, match=f"cloud_runtime_budget_risk:5m:bars={request_count}"):
        candidate["compute_bundle_signal"](STOCKS, "2023-03-01 09:35")
    assert not calls


def test_target_preserves_frozen_files_and_has_no_upload_imports(tmp_path, cloud_bundle):
    contents = {path: (ROOT / path).read_bytes() for path in FREEZE_PATHS}
    for protected_dir in (ROOT / "targets/jq_cloud/_runtime", ROOT / "backtest_and_analysis/evaluation/calibration_data"):
        with pytest.raises(DeployTargetError, match="protected input"):
            _export(JqCloudTarget(), cloud_bundle, protected_dir)
    _export(JqCloudTarget(), cloud_bundle, tmp_path / "candidate")
    assert contents == {path: (ROOT / path).read_bytes() for path in FREEZE_PATHS}
    for path in (ROOT / "targets/jq_cloud").glob("*.py"):
        source = path.read_text()
        assert "jq_api_upload_run" not in source
        assert "manual_cloud_deploy" not in source


def test_jq_cloud_build_helpers_parity_and_updated_banner(tmp_path, cloud_bundle, monkeypatch):
    from datetime import datetime
    from targets.jq_cloud import build_strategy
    from targets.jq_cloud._build import assembler as build_assembler
    from targets.jq_cloud._build.probe import render_bundle_probe
    from targets.jq_cloud._build.virtual_cloud_check import inspect_candidate_source

    assert not (ROOT / "scripts/build").exists()
    assert not (ROOT / "scripts/build_jq_strategy.py").exists()
    assert callable(build_strategy.main)

    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2024, 1, 2, 3, 4, 5, tzinfo=tz)

    monkeypatch.setattr(build_assembler, "datetime", FixedClock)
    banner = build_assembler.header_banner("1.0")
    assert "Generated at: 2024-01-02 03:04:05" in banner
    assert "WARNING: This file is generated by targets.jq_cloud.build_strategy / targets.jq_cloud." in banner
    assert "scripts/build_jq_strategy.py" not in banner
    assert "tools/build_jq_strategy.py" not in banner

    output = tmp_path / "candidate"
    _export(JqCloudTarget(), cloud_bundle, output)
    candidate = (output / STRATEGY_FILENAME).read_text(encoding="utf-8")
    probe = (output / DUMPER_FILENAME).read_text(encoding="utf-8")
    assert probe == render_bundle_probe(candidate)
    assert all(item["passed"] for item in inspect_candidate_source(candidate, STRATEGY_FILENAME))
    ast.parse(candidate, feature_version=(3, 6))


def test_jq_cloud_has_no_reverse_imports_from_moved_scripts():
    forbidden = ("scripts.build.assembler", "scripts.alignment")
    offenders = []
    for path in sorted((ROOT / "targets/jq_cloud").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(forbidden):
                        offenders.append(f"{path}:{node.lineno}:{alias.name}")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module.startswith(forbidden):
                    offenders.append(f"{path}:{node.lineno}:{module}")
    assert offenders == []


def test_pyproject_excludes_scripts_and_alignment_resolves_packaged_config_from_empty_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NERE-3277: pyproject excludes scripts* and alignment config lookup works without repo CWD."""
    import tomllib
    from tools.alignment import alignment_cycle, strategy_cycle

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    includes = pyproject["tool"]["setuptools"]["packages"]["find"]["include"]
    assert not any(entry == "scripts" or entry.startswith("scripts") for entry in includes)

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.setattr(alignment_cycle, "REPO_ROOT", empty_dir)
    monkeypatch.setattr(strategy_cycle, "ROOT", empty_dir)
    cfg = alignment_cycle._package_config_path("targets", "jq_cloud", "api_mapping.yaml")
    assert cfg.is_file()
    contracts = strategy_cycle._load_cloud_field_contracts()
    assert isinstance(contracts, dict) and contracts


def test_export_keeps_explicit_plan_with_computed_source_window(cloud_bundle):
    """Gate 1 R1 #6 (I5): explicit export requirements remain compatible when source declares a computed window."""
    bundle, _, files, requirements, _ = cloud_bundle
    source = files["alpha"]
    source.write_text(
        source.read_text(encoding="utf-8").replace(
            "class Alpha(FactorBase):\n",
            "class Alpha(FactorBase):\n    REQUIRED_HISTORY_WINDOW = 2 * 3\n",
        ),
        encoding="utf-8",
    )
    report = JqCloudTarget().check_compatibility(
        bundle, factor_files=files, requirements_path=requirements,
    )
    assert report.compatible, report.to_dict()


def test_exported_requirements_can_be_reused(tmp_path, cloud_bundle):
    """Gate 1 R2 (I5): exported v2 factor_requirements_slice.json stays reusable while conflicting min_days/min_bars fail closed."""
    from targets.jq_cloud._build.virtual_cloud_check import run_check

    bundle, _, files, _, _ = cloud_bundle
    target = JqCloudTarget()
    output = tmp_path / "export"
    _export(target, cloud_bundle, output)
    requirements = output / REQUIREMENTS_FILENAME
    report = target.check_compatibility(
        bundle, factor_files=files, requirements_path=requirements,
    )
    result = run_check(
        factor=files["alpha"], factor_class="Alpha",
        bundle=output / STRATEGY_FILENAME, requirements=requirements,
    )
    assert report.compatible, report.issues
    assert result["status"] == "PASS", result["error_code"]

    # Conflicting daily min_days vs min_bars must still be rejected.
    bad = json.loads(requirements.read_text(encoding="utf-8"))
    bad["factors"]["Alpha"]["requirements"]["daily"]["min_bars"] = 99
    bad_path = tmp_path / "conflicting.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    assert not target.check_compatibility(bundle, factor_files=files, requirements_path=bad_path).compatible
    assert run_check(
        factor=files["alpha"], factor_class="Alpha",
        bundle=output / STRATEGY_FILENAME, requirements=bad_path,
    )["status"] == "FAIL"


def test_report_stays_in_manifest_named_directory(tmp_path, cloud_bundle, monkeypatch):
    from targets.jq_cloud import verifier

    target = JqCloudTarget()
    output = tmp_path / "deploy_manifest.json"
    output.mkdir()
    manifest = _export(target, cloud_bundle, output)
    destinations = []
    monkeypatch.setattr(
        verifier, "_write_report",
        lambda report, root, **kwargs: destinations.append(root),
    )
    report = _verify(
        target, cloud_bundle, output,
        trusted_manifest_hash=manifest.manifest_hash, write_report=True,
    )
    assert report.passed
    assert destinations == [output]


def _unallowlisted_jq_adapter_diffs(local_src: str, cloud_src: str) -> list[str]:
    """Normalize explicitly allowlisted cloud-compat differences and return any remaining unified diff."""
    import difflib

    # Explicit allowlist of intentional differences between utils/jq_factor_adapter.py (local)
    # and targets/jq_cloud/_runtime/jq_factor_adapter.py.txt (Python 3.6 / legacy pandas / no-utils-import cloud).
    local_norm = local_src
    cloud_norm = cloud_src

    # 1. Module docstring
    local_doc = '"""JoinQuant data adapter; cloud bundles inline the synchronized targets/jq_cloud/_runtime/jq_factor_adapter.py.txt."""'
    cloud_doc = '"""JoinQuant cloud runtime data adapter (synchronized from utils/jq_factor_adapter.py)."""'
    assert local_doc in local_norm and cloud_doc in cloud_norm
    cloud_norm = cloud_norm.replace(cloud_doc, local_doc, 1)

    # 2. Python 3.6 stdlib imports & AdapterRuntimeConfig boilerplate (cloud avoids Python 3.7+ dataclasses).
    # Only exact boilerplate lines are normalized; validation & MappingProxyType freeze stay unmasked!
    local_imports = (
        "from contextlib import contextmanager\n"
        "from dataclasses import dataclass, field, replace\n"
        "from types import MappingProxyType\n"
        "from typing import Callable, Optional, Tuple"
    )
    cloud_imports = (
        "from contextlib import contextmanager\n"
        "import sys\n"
        "from types import MappingProxyType"
    )
    assert local_imports in local_norm and cloud_imports in cloud_norm
    cloud_norm = cloud_norm.replace(cloud_imports, local_imports, 1)

    local_cal_import = (
        "try:\n"
        "    from utils.session_calendar import CalendarCoverageError\n"
        "except ImportError:  # pragma: no cover - standalone cloud fallback\n"
        '    CalendarCoverageError = type("_MissingCalendarCoverageError", (ValueError,), {})  # type: ignore[assignment,misc]'
    )
    cloud_cal_import = 'CalendarCoverageError = type("_MissingCalendarCoverageError", (ValueError,), {})'
    assert local_cal_import in local_norm and cloud_cal_import in cloud_norm
    cloud_norm = cloud_norm.replace(cloud_cal_import, local_cal_import, 1)

    cloud_cfg_head = (
        "class AdapterRuntimeConfig:\n"
        '    """Immutable runtime hook and Cloud API mapping configuration for JQFactorAdapter."""\n'
        "\n"
        "    _FIELDS = (\n"
        '        "cloud_api_mapping",\n'
        '        "external_get_price",\n'
        '        "external_get_factor_values",\n'
        '        "external_get_valuation",\n'
        '        "external_fundamentals_api",\n'
        '        "external_pit_mode",\n'
        "    )\n"
        "\n"
        "    def __init__(\n"
        "        self,\n"
        "        cloud_api_mapping=_UNSET,\n"
        "        external_get_price=None,\n"
        "        external_get_factor_values=None,\n"
        "        external_get_valuation=None,\n"
        "        external_fundamentals_api=None,\n"
        "        external_pit_mode=None,\n"
        "    ):"
    )
    local_cfg_head = (
        "@dataclass(frozen=True)\n"
        "class AdapterRuntimeConfig:\n"
        '    """Immutable runtime hook and Cloud API mapping configuration for JQFactorAdapter."""\n'
        "\n"
        "    cloud_api_mapping: Mapping = field(default_factory=lambda: MappingProxyType({}))\n"
        "    external_get_price: Optional[Callable] = None\n"
        "    external_get_factor_values: Optional[Callable] = None\n"
        "    external_get_valuation: Optional[Callable] = None\n"
        "    external_fundamentals_api: Optional[Tuple] = None\n"
        "    external_pit_mode: Optional[str] = None\n"
        "\n"
        "    def __post_init__(self):"
    )
    assert cloud_cfg_head in cloud_norm and local_cfg_head in local_norm
    cloud_norm = cloud_norm.replace(cloud_cfg_head, local_cfg_head, 1)

    cloud_cfg_tail = (
        '        object.__setattr__(self, "cloud_api_mapping", frozen_map)\n'
        '        object.__setattr__(self, "external_get_price", external_get_price)\n'
        '        object.__setattr__(self, "external_get_factor_values", external_get_factor_values)\n'
        '        object.__setattr__(self, "external_get_valuation", external_get_valuation)\n'
        '        object.__setattr__(self, "external_fundamentals_api", external_fundamentals_api)\n'
        '        object.__setattr__(self, "external_pit_mode", external_pit_mode)\n'
        "\n"
        "    def __setattr__(self, name, value):\n"
        '        raise AttributeError("AdapterRuntimeConfig is immutable")\n'
        "\n"
        "    def __delattr__(self, name):\n"
        '        raise AttributeError("AdapterRuntimeConfig is immutable")\n'
        "\n"
        "    def __eq__(self, other):\n"
        "        if not isinstance(other, AdapterRuntimeConfig):\n"
        "            return NotImplemented\n"
        "        return all(getattr(self, field_name) == getattr(other, field_name) for field_name in self._FIELDS)\n"
        "\n"
        "    def __repr__(self):\n"
        '        parts = ", ".join("{}={!r}".format(field_name, getattr(self, field_name)) for field_name in self._FIELDS)\n'
        '        return "AdapterRuntimeConfig({})".format(parts)\n'
        "\n"
        "\n"
        "def _replace_runtime_config(config, **updates):\n"
        "    values = {field_name: getattr(config, field_name) for field_name in AdapterRuntimeConfig._FIELDS}\n"
        "    values.update(updates)\n"
        "    return AdapterRuntimeConfig(**values)"
    )
    local_cfg_tail = '        object.__setattr__(self, "cloud_api_mapping", frozen_map)'
    assert cloud_cfg_tail in cloud_norm and local_cfg_tail in local_norm
    cloud_norm = cloud_norm.replace(cloud_cfg_tail, local_cfg_tail, 1)

    # Normalize only the exact variable-name binding inside AdapterRuntimeConfig validation body;
    # any logic change (e.g. disabling external_pit_mode validation) remains exposed in the diff.
    for cloud_expr, local_expr in (
        ("if external_pit_mode is not None and external_pit_mode not in (",
         "if self.external_pit_mode is not None and self.external_pit_mode not in ("),
        ('raise ValueError("invalid_pit_mode: {!r}".format(external_pit_mode))',
         'raise ValueError("invalid_pit_mode: {!r}".format(self.external_pit_mode))'),
        ("if cloud_api_mapping is _UNSET or cloud_api_mapping is None:",
         "raw_map = self.cloud_api_mapping\n        if raw_map is None:"),
        ("elif isinstance(cloud_api_mapping, Mapping):\n            frozen_map = _freeze_mapping(cloud_api_mapping)",
         "elif isinstance(raw_map, Mapping):\n            frozen_map = _freeze_mapping(raw_map)"),
    ):
        if cloud_expr in cloud_norm:
            cloud_norm = cloud_norm.replace(cloud_expr, local_expr, 1)
    cloud_norm = cloud_norm.replace("_replace_runtime_config(", "replace(")

    # 3. _bars_per_day inline lookup (cloud forbids static `from utils...` imports)
    local_bars = (
        "    def _bars_per_day(self, freq: str) -> int:\n"
        "        from utils.time_axis.stock_requirements import stock_bars_per_session\n"
        "        return stock_bars_per_session(freq)"
    )
    cloud_bars = (
        "    def _bars_per_day(self, freq: str) -> int:\n"
        '        if freq == "1m":\n            return 240\n'
        '        if freq == "5m":\n            return 48\n'
        '        if freq == "15m":\n            return 16\n'
        '        if freq == "30m":\n            return 8\n'
        '        if freq == "60m":\n            return 4\n'
        "        return 1"
    )
    assert local_bars in local_norm and cloud_bars in cloud_norm
    cloud_norm = cloud_norm.replace(cloud_bars, local_bars, 1)

    # 4. Legacy pandas .stack(...) (JoinQuant pandas 0.x/1.x lacks future_stack=True)
    for cloud_call, local_call in (
        ("df.stack(dropna=False).reset_index()", "df.stack(future_stack=True).reset_index()"),
        ("res_direct.stack(dropna=False).reset_index()", "res_direct.stack(future_stack=True).reset_index()"),
        ("df.stack(level=lvl_code).reset_index()", 'df.stack(level=lvl_code, future_stack=True).dropna(how="all").reset_index()'),
        ("dff.stack(dropna=False).reset_index()", "dff.stack(future_stack=True).reset_index()"),
    ):
        assert cloud_call in cloud_norm and local_call in local_norm
        cloud_norm = cloud_norm.replace(cloud_call, local_call, 1)

    # 5. Dynamic CalendarCoverageError resolution in run_factor without static utils import
    cloud_cov_block = (
        "            cal_cov_err = getattr(\n"
        '                sys.modules.get("utils.session_calendar"),\n'
        '                "CalendarCoverageError",\n'
        "                CalendarCoverageError,\n"
        "            )\n"
        "            calendar_fallback_errors = (\n"
        "                cal_cov_err,\n"
        "                CalendarCoverageError,"
    )
    local_cov_block = (
        "            calendar_fallback_errors = (\n"
        "                CalendarCoverageError,"
    )
    assert cloud_cov_block in cloud_norm and local_cov_block in local_norm
    cloud_norm = cloud_norm.replace(cloud_cov_block, local_cov_block, 1)
    cloud_norm = cloud_norm.replace("except (cal_cov_err, CalendarCoverageError):", "except CalendarCoverageError:", 1)

    return list(difflib.unified_diff(
        local_norm.splitlines(), cloud_norm.splitlines(),
        fromfile="utils/jq_factor_adapter.py",
        tofile="targets/jq_cloud/_runtime/jq_factor_adapter.py.txt",
        lineterm="",
    ))


def _canonical_func_ast(
    source: str, func_name: str, *, class_name: str | None = None, drop_arg: str | None = None,
    replace_name: tuple[str, str] | None = None,
) -> str:
    """Return normalized AST unparse of a function/method (ignoring docstrings and explicit wiring)."""
    tree = ast.parse(source)
    body = tree.body
    if class_name is not None:
        cls = next(node for node in body if isinstance(node, ast.ClassDef) and node.name == class_name)
        body = cls.body
    fn = next(node for node in body if isinstance(node, ast.FunctionDef) and node.name == func_name)
    fn.decorator_list = []
    if (fn.body and isinstance(fn.body[0], ast.Expr)
            and isinstance(fn.body[0].value, ast.Constant)
            and isinstance(fn.body[0].value.value, str)):
        fn.body = fn.body[1:]
    if drop_arg is not None:
        fn.args.args = [arg for arg in fn.args.args if arg.arg != drop_arg]
    if replace_name is not None:
        old_name, new_name = replace_name
        for node in ast.walk(fn):
            if isinstance(node, ast.Name) and node.id == old_name:
                node.id = new_name
    return ast.unparse(ast.fix_missing_locations(fn))


def _unallowlisted_factor_base_shared_diffs(cloud_fb_src: str) -> list[str]:
    """Compare shared pure-logic FactorBase methods against canonical local utils/factor_core implementations."""
    import difflib

    legacy_storage_src = (ROOT / "utils/factor_core/legacy_storage.py").read_text(encoding="utf-8")
    execution_src = (ROOT / "utils/factor_core/execution.py").read_text(encoding="utf-8")

    shared_methods = (
        ("_parse_stock_pool_intervals", legacy_storage_src, None, None),
        ("_get_stock_pool_intervals", legacy_storage_src, "factor_base_cls", ("factor_base_cls", "FactorBase")),
        ("get_stock_pool_for_date", legacy_storage_src, "factor_base_cls", ("factor_base_cls", "FactorBase")),
        ("_normalize_factor_dataframe", execution_src, None, None),
        ("vectorized_rolling_window", execution_src, None, None),
    )
    diffs: list[str] = []
    for method_name, local_src, drop_arg, rename in shared_methods:
        local_norm = _canonical_func_ast(local_src, method_name, drop_arg=drop_arg, replace_name=rename)
        cloud_norm = _canonical_func_ast(cloud_fb_src, method_name, class_name="FactorBase")
        if local_norm != cloud_norm:
            diffs.extend(difflib.unified_diff(
                local_norm.splitlines(), cloud_norm.splitlines(),
                fromfile=f"local:{method_name}", tofile=f"cloud:{method_name}", lineterm="",
            ))
    return diffs


def test_jq_cloud_runtime_sync_and_intentional_allowlist():
    """NERE-3268 (I5): detect any unallowlisted drift between local and cloud runtime files."""
    local_adapter = (ROOT / "utils/jq_factor_adapter.py").read_text(encoding="utf-8")
    cloud_adapter = (ROOT / "targets/jq_cloud/_runtime/jq_factor_adapter.py.txt").read_text(encoding="utf-8")
    cloud_fb = (ROOT / "targets/jq_cloud/_runtime/factor_base.py.txt").read_text(encoding="utf-8")

    # Line 1 of local adapter no longer falsely claims verbatim inlining.
    first_line = local_adapter.splitlines()[0]
    assert "verbatim" not in first_line.lower()
    assert "targets/jq_cloud/_runtime/jq_factor_adapter.py.txt" in first_line

    # Zero unallowlisted drift between local and cloud adapter.
    diffs = _unallowlisted_jq_adapter_diffs(local_adapter, cloud_adapter)
    assert diffs == [], "Unallowlisted drift detected:\n" + "\n".join(diffs[:40])

    # Self-check: injecting a non-allowlisted change MUST trigger drift detection.
    drifted = cloud_adapter.replace("batch_size = max(1, int(max_rows // per_security))",
                                    "batch_size = max(2, int(max_rows // per_security))", 1)
    assert _unallowlisted_jq_adapter_diffs(local_adapter, drifted), "Drift detector failed to catch unallowlisted edit"

    # Cloud factor_base.py.txt has zero obsolete pickle cache or deprecated factor_bridge imports,
    # and shared pure-logic methods match canonical utils/factor_core implementations.
    assert "import pickle" not in cloud_fb
    assert "pickle." not in cloud_fb
    assert "import tempfile" not in cloud_fb
    assert "backtest_and_analysis.time_series.factor_bridge" not in cloud_fb
    fb_diffs = _unallowlisted_factor_base_shared_diffs(cloud_fb)
    assert fb_diffs == [], "Unallowlisted FactorBase shared-logic drift:\n" + "\n".join(fb_diffs[:40])

    # Self-check: unallowlisted change to shared FactorBase logic MUST fail drift detection.
    fb_drifted = cloud_fb.replace("if len(data) < window_size:", "if len(data) <= window_size:", 1)
    assert fb_drifted != cloud_fb
    assert _unallowlisted_factor_base_shared_diffs(fb_drifted), "FactorBase drift guard missed shared-logic mutation"

    ast.parse(cloud_adapter, feature_version=(3, 6))
    ast.parse(cloud_fb, feature_version=(3, 6))


def test_adapter_drift_guard_rejects_changes_to_pit_validation():
    """NERE-3268 Gate1-R1 P1-4 (I5): drift guard must not mask changes inside AdapterRuntimeConfig validation."""
    local = (ROOT / "utils/jq_factor_adapter.py").read_text(encoding="utf-8")
    cloud = (ROOT / "targets/jq_cloud/_runtime/jq_factor_adapter.py.txt").read_text(encoding="utf-8")
    changed = cloud.replace(
        "if external_pit_mode is not None and external_pit_mode not in (",
        "if False and external_pit_mode not in (",
        1,
    )
    assert changed != cloud
    assert _unallowlisted_jq_adapter_diffs(local, changed)


def test_cloud_factor_sort_preserves_attrs_on_repeat():
    """NERE-3268 Gate1-R1 P1-1 (I5): repeated optimize_dataframe_operations preserves attrs without TypeError."""
    from targets.jq_cloud._build.compiler_pipeline import lift_minimal_factor_base

    ns = {"__name__": "__cloud_runtime__"}
    exec(lift_minimal_factor_base(), ns)
    cls = ns["FactorBase"]
    factor = object.__new__(cls)
    data = pd.DataFrame({
        "date": pd.to_datetime(["2024-02-28", "2024-02-27"]),
        "code": ["A", "A"],
    })
    data.attrs["month_end_dates"] = ("2024-02-28",)
    first = factor.optimize_dataframe_operations(data)
    second = factor.optimize_dataframe_operations(first)
    pd.testing.assert_frame_equal(second, first)
    assert second.attrs == {
        "month_end_dates": ("2024-02-28",), "_sorted_by_code_date": True,
    }


def test_cloud_legacy_runtime_config_is_thread_isolated():
    """NERE-3268 Gate1-R1 P1-2 (I5): Python 3.6 ContextVar fallback isolates threads and restores nested overrides."""
    import builtins
    from concurrent.futures import ThreadPoolExecutor
    from targets.jq_cloud._build.assembler import compose_adapter_block


    def legacy_import(name, *args, **kwargs):
        if name == "contextvars":
            raise ImportError(name)
        return builtins.__import__(name, *args, **kwargs)

    ns = {"__name__": "__cloud_runtime__",
          "__builtins__": dict(vars(builtins), __import__=legacy_import)}
    exec(compose_adapter_block(), ns)
    adapter = ns["JQFactorAdapter"]({}, freq="daily", window=10)
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(adapter._resolve_pit_mode).result() == "backtest"
        with ns["adapter_runtime_context"](external_pit_mode="research"):
            assert adapter._resolve_pit_mode() == "research"
            assert pool.submit(adapter._resolve_pit_mode).result() == "backtest"
            with ns["adapter_runtime_context"](external_pit_mode="backtest"):
                assert adapter._resolve_pit_mode() == "backtest"
            assert adapter._resolve_pit_mode() == "research"
        assert adapter._resolve_pit_mode() == "backtest"


def test_cloud_runtime_vs_local_adapter_parity_i1_i2_i5():
    """NERE-3268 (I1/I2/I5): cloud runtime matches local adapter on ContextVar, df.attrs, month_end_dates & prefix invariance."""
    from targets.jq_cloud._build.assembler import compose_adapter_block
    from targets.jq_cloud._build.compiler_pipeline import lift_minimal_factor_base
    import utils.factor_base as local_fb
    import utils.jq_factor_adapter as local_mod

    # Execute cloud runtime sources in an isolated namespace (just like compiled bundles).
    cloud_ns: dict = {"__name__": "__test_cloud_runtime__"}
    exec((ROOT / "utils/pit.py").read_text(encoding="utf-8"), cloud_ns)
    exec(lift_minimal_factor_base(), cloud_ns)
    exec(compose_adapter_block(), cloud_ns)

    # Verify ContextVar isolation & immutability on cloud runtime.
    cfg = cloud_ns["AdapterRuntimeConfig"](external_pit_mode="research")
    with pytest.raises(AttributeError):
        cfg.external_pit_mode = "backtest"
    assert cloud_ns["current_adapter_runtime_config"]().external_pit_mode is None

    # Calendar with weekend & custom holiday (Feb 29 removed -> Feb 28 is month-end; Mar 30/31 weekend -> Mar 29).
    trade_days = [
        "2024-01-30", "2024-01-31",
        "2024-02-27", "2024-02-28",
        "2024-03-28", "2024-03-29",
    ]

    def fake_trade_days(start_date, end_date):
        lo, hi = pd.Timestamp(start_date), pd.Timestamp(end_date)
        return [d for d in trade_days if lo <= pd.Timestamp(d) <= hi]

    def make_probe_cls(base_cls):
        class MonthEndAttrFactor(base_cls):
            def __init__(self, **kwargs):
                super().__init__(pit_enabled=False, **kwargs)

            def _get_month_end_dates(self):
                return []

            def calculate_factor(self, data):
                assert data.attrs.get("seed_attr") == "keep_me"
                month_ends = set(data.attrs.get("month_end_dates", ()))
                frame = self.optimize_dataframe_operations(data)
                assert frame.attrs.get("seed_attr") == "keep_me"
                assert set(frame.attrs.get("month_end_dates", ())) == month_ends
                wide = frame.pivot(index="date", columns="code", values="close").sort_index()
                is_me = pd.Series(
                    [d.strftime("%Y-%m-%d") in month_ends for d in wide.index],
                    index=wide.index,
                    dtype="float64",
                )
                return wide.mul(1.0 + 0.5 * is_me, axis=0)

        return MonthEndAttrFactor

    dates = pd.to_datetime(trade_days)
    raw = pd.DataFrame({
        "date": [d for d in dates for _ in ("A", "B")],
        "code": ["A", "B"] * len(dates),
        "close": [10.0, 20.0, 12.0, 22.0, 14.0, 24.0, 16.0, 26.0, 18.0, 28.0, 20.0, 30.0],
    })
    raw.attrs = {"seed_attr": "keep_me"}

    # Perturbed future (after 2024-02-28) & truncated prefix for I1 Prefix Invariance.
    cutoff = pd.Timestamp("2024-02-28")
    raw_truncated = raw[raw["date"] <= cutoff].copy()
    raw_truncated.attrs = {"seed_attr": "keep_me"}
    raw_perturbed = raw.copy()
    raw_perturbed.loc[raw_perturbed["date"] > cutoff, "close"] = [1e6, float("nan"), 1e6, -999.0]
    raw_perturbed.attrs = {"seed_attr": "keep_me"}

    def run_pair(mod, base_cls, frame):
        probe_cls = make_probe_cls(base_cls)
        with mod["adapter_runtime_context"](
            external_fundamentals_api=(fake_trade_days, None, None, None, None),
            external_pit_mode="research",
        ):
            adapter = mod["JQFactorAdapter"]({}, freq="daily", window=10)
            assert adapter._resolve_pit_mode() == "research"
            out = adapter.run_factor(probe_cls, frame)
        # Context must restore cleanly after exit.
        assert mod["current_adapter_runtime_config"]().external_pit_mode is None
        return out

    local_ns = {
        "adapter_runtime_context": local_mod.adapter_runtime_context,
        "current_adapter_runtime_config": local_mod.current_adapter_runtime_config,
        "JQFactorAdapter": local_mod.JQFactorAdapter,
    }
    out_local = run_pair(local_ns, local_fb.FactorBase, raw)
    out_cloud = run_pair(cloud_ns, cloud_ns["FactorBase"], raw)
    pd.testing.assert_frame_equal(out_cloud, out_local, check_exact=True)

    # Verify month-end holiday shift actually affected Feb 28 (x1.5) and Mar 29 (x1.5), not Feb 27 (x1.0).
    assert out_cloud.loc[pd.Timestamp("2024-02-27"), "A"] == pytest.approx(14.0)
    assert out_cloud.loc[pd.Timestamp("2024-02-28"), "A"] == pytest.approx(24.0)
    assert out_cloud.loc[pd.Timestamp("2024-03-29"), "A"] == pytest.approx(30.0)

    # I1 Prefix Invariance: both truncation and future perturbation preserve t <= cutoff identically.
    for variant in (raw_truncated, raw_perturbed):
        v_local = run_pair(local_ns, local_fb.FactorBase, variant)
        v_cloud = run_pair(cloud_ns, cloud_ns["FactorBase"], variant)
        pd.testing.assert_frame_equal(v_cloud.loc[:cutoff], out_cloud.loc[:cutoff], check_exact=True)
        pd.testing.assert_frame_equal(v_local.loc[:cutoff], out_local.loc[:cutoff], check_exact=True)
        pd.testing.assert_frame_equal(v_cloud.loc[:cutoff], v_local.loc[:cutoff], check_exact=True)

    # Verify cloud FactorBase cache methods are disabled no-ops without pickle.
    fb_inst = cloud_ns["FactorBase"](None, "CacheNoop", "2024-01-01", "2024-01-31", stock_pool=["A"], pit_enabled=False)
    assert fb_inst._get_cache_key(raw) is None
    assert fb_inst._load_from_cache("any-key") is None
    assert fb_inst._save_to_cache(out_cloud, "any-key") is None


def test_py36_ast_preserves_values_strings_literal_annotated_and_shadowing():
    """NERE-3891 Spec-First #1/#2 (I5): AST py36 lowering preserves values/strings/Literal/Annotated/shadowed builtins."""
    from typing import get_args
    from targets.jq_cloud._build.compiler_pipeline import normalize_indexers_in_fstring_expressions
    from targets.jq_cloud._build.py36_compat import apply_py36_fixes
    from targets.jq_cloud._build.virtual_cloud_check import inspect_candidate_source

    # 1. Values, attribute access, strings, Literal[1 | 2], Annotated metadata, and pandas AST rewrites.
    source = (
        "from typing import Annotated, Literal, Optional\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "class Box:\n"
        "    list = [7]\n"
        "def f() -> Literal[1 | 2]:\n"
        "    return 3\n"
        "def g(xs: list[int], opt: Annotated[list[int] | None, 1 | 2, [0][0]]) -> Optional[tuple[int, str, str]]:\n"
        "    df = pd.DataFrame({'a': [2.0, 1.0]}).sort_values('a', kind='stable')\n"
        "    arr = df['a'].to_numpy(dtype=np.dtype('float64'), copy=True)\n"
        "    assert arr.tolist() == [1.0, 2.0]\n"
        "    return (Box().list[0], 'list[int]', \"x.to_numpy() kind='stable'\")\n"
    )
    fixed, issues = apply_py36_fixes(source)
    assert issues == []
    ast.parse(fixed, feature_version=(3, 6))
    assert all(c["passed"] for c in inspect_candidate_source(fixed, "literal_annotated.py"))
    ns: dict = {}
    exec(compile(fixed, "<py36_test>", "exec", dont_inherit=True), ns)
    assert get_args(ns["f"].__annotations__["return"]) == (3,)
    assert ns["g"].__annotations__["opt"].__metadata__ == (3, 0)
    assert ns["g"]([1], None) == (7, "list[int]", "x.to_numpy() kind='stable'")
    assert "kind='mergesort'" in fixed or 'kind="mergesort"' in fixed
    assert ".values.astype(" in fixed

    # 2. Unrewritten Annotated type-arg BitOr still rejected by virtual_cloud_check; metadata BitOr allowed.
    bad_ann = "from typing import Annotated\ndef h(x: Annotated[int | str, 1 | 2]) -> int:\n    return 1\n"
    bad_checks = [c for c in inspect_candidate_source(bad_ann, "bad_ann.py") if not c["passed"]]
    assert len(bad_checks) == 1 and "PEP 604" in bad_checks[0]["reason"]
    ok_ann = "from typing import Annotated\ndef h(x: Annotated[int, 1 | 2]) -> int:\n    return x\n"
    assert all(c["passed"] for c in inspect_candidate_source(ok_ann, "ok_ann.py"))

    # 3. Shadowed builtin `list` is never rewritten to typing.List.
    shadowed = "list = [42]\ndef peek(x: list[0]) -> int:\n    return x\n"
    shadowed_fixed, shadowed_issues = apply_py36_fixes(shadowed)
    assert shadowed_issues == [] and "_jq_py36_typing" not in shadowed_fixed
    sh_ns: dict = {}
    exec(compile(shadowed_fixed, "<py36_shadowed>", "exec", dont_inherit=True), sh_ns)
    assert sh_ns["peek"].__annotations__["x"] == 42

    # 4. Standalone fragment with existing `from typing import Optional` + user `List` and alias collisions.
    collision = (
        "from typing import Optional\n"
        "from builtins import len as List\n"
        "_jq_py36_typing = 100\n"
        "_jq_pep604_union = 23\n"
        "def count(xs: list[int] | None) -> Optional[int]:\n"
        "    return List(xs) if xs is not None else _jq_py36_typing + _jq_pep604_union\n"
    )
    col_fixed, col_issues = apply_py36_fixes(collision)
    assert col_issues == [] and "_jq_py36_typing_1" in col_fixed
    col_ns: dict = {}
    exec(compile(col_fixed, "<py36_collision>", "exec", dont_inherit=True), col_ns)
    assert col_ns["count"]([1, 2, 3]) == 3
    assert col_ns["count"](None) == 123

    # 5. f-string quote normalizer leaves non-f-string literals on the same line untouched.
    untouched = "msg = f'v={d[\"a\"]}' + \"keep['single']\""
    assert normalize_indexers_in_fstring_expressions(untouched) == untouched
    if sys.version_info >= (3, 12):
        pep701 = "msg = f'v={d['a']}' + \"keep['single']\""
        norm = normalize_indexers_in_fstring_expressions(pep701)
        assert norm == untouched
        ast.parse(norm, feature_version=(3, 6))


def test_py36_future_annotations_boundary_and_virtual_cloud_check():
    """NERE-3891 (I5): combined future imports, safe forward refs, and AST future detection."""
    from targets.jq_cloud._build.py36_compat import apply_py36_fixes
    from targets.jq_cloud._build.virtual_cloud_check import inspect_candidate_source

    ok_src = (
        "from __future__ import division, annotations\n"
        "class Node:\n"
        "    def clone(self) -> Node:\n"
        "        return self\n"
        "def make() -> list[Later] | None:\n"
        "    return [Later()]\n"
        "class Later:\n"
        "    pass\n"
    )
    fixed, issues = apply_py36_fixes(ok_src)
    assert issues == []
    assert "from __future__ import division" in fixed
    assert "annotations" not in fixed
    ast.parse(fixed, feature_version=(3, 6))
    ns: dict = {}
    exec(compile(fixed, "<py36_future>", "exec", dont_inherit=True), ns)
    assert isinstance(ns["Node"]().clone(), ns["Node"])
    assert isinstance(ns["make"]()[0], ns["Later"])

    # TYPE_CHECKING-only imports referenced in annotations fail with a located diagnostic.
    tc_src = (
        "from __future__ import annotations\n"
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from collections import deque as SecretType\n"
        "def _bad(x: SecretType) -> int:\n"
        "    return 1\n"
    )
    _, tc_issues = apply_py36_fixes(tc_src)
    assert tc_issues and "line 5" in tc_issues[0] and "SecretType" in tc_issues[0]

    # String literal containing future import must not trip virtual_cloud_check; combined future import must fail.
    assert all(c["passed"] for c in inspect_candidate_source('MSG = "from __future__ import annotations"\n', "str.py"))
    comb_fail = [c for c in inspect_candidate_source("from __future__ import division, annotations\n", "comb.py") if not c["passed"]]
    assert len(comb_fail) == 1 and "future annotations" in comb_fail[0]["reason"] and "line 1" in comb_fail[0]["reason"]


@pytest.mark.parametrize(
    ("case_id", "extra_code", "expected_fragment"),
    [
        ("posonly_kwonly", "def _bad(a, /, *, b):\n    return a + b\n", "positional-only"),
        ("match_case", "def _bad(x):\n    match x:\n        case 1:\n            return 2\n    return 0\n", "match/case"),
        ("walrus", "def _bad(xs):\n    if (n := len(xs)) > 0:\n        return n\n    return 0\n", ":="),
        (
            "deferred_unresolved_symbol",
            "from __future__ import annotations\n"
            "def _bad(x: UnresolvedType) -> int:\n    return 1\n",
            "UnresolvedType",
        ),
        (
            "deferred_complex_forward_ref",
            "from __future__ import annotations\n"
            "def _bad(x: LaterBox.Inner) -> int:\n    return 1\n"
            "class LaterBox:\n    class Inner:\n        pass\n",
            "LaterBox",
        ),
        pytest.param(
            "type_alias_312",
            "type NumList = list[int]\n",
            "type alias",
            marks=pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 requires Python 3.12+"),
        ),
    ],
)
def test_py36_unsupported_syntax_diagnostics_parity_cli_and_bundle(
    tmp_path, cloud_bundle, capsys, case_id, extra_code, expected_fragment
):
    """NERE-3891 Spec-First #3: CLI and Bundle emit consistent located diagnostics for unsupported 3.6 syntax."""
    from targets.jq_cloud._build.compiler_pipeline import build_jq_strategy_main

    _, _, files, requirements, _ = cloud_bundle
    alpha_path = files["alpha"]
    # Keep `from __future__` at module top if present in extra_code.
    header, body = "", extra_code
    if extra_code.startswith("from __future__"):
        header, _, body = extra_code.partition("\n")
        header += "\n"
    alpha_path.write_text(
        header + "from utils.factor_base import FactorBase\n" + body + "\n"
        "class Alpha(FactorBase):\n"
        "    required_fields = ['close']\n"
        "    def calculate_factor(self, frame):\n"
        "        return frame.pivot(index='date', columns='code', values='close') * 2\n",
        encoding="utf-8",
    )

    cli_out = tmp_path / f"cli_{case_id}.py"
    rc = build_jq_strategy_main([
        "--public", "--factor-files", str(alpha_path),
        "--requirements", str(requirements), "--freq", "daily", "--out", str(cli_out),
    ])
    captured = capsys.readouterr()
    assert rc == 1
    assert not cli_out.exists()
    assert "py36_compat_unsupported" in captured.err
    assert "line " in captured.err
    assert expected_fragment in captured.err

    with pytest.raises(DeployTargetError) as exc_info:
        _export(JqCloudTarget(), cloud_bundle, tmp_path / f"bundle_{case_id}")
    assert exc_info.value.code == TARGET_BUNDLE_INVALID
    bundle_msg = str(exc_info.value)
    assert "py36_compat_unsupported" in bundle_msg
    assert "line " in bundle_msg
    assert expected_fragment in bundle_msg


def _write_py36_parity_alpha(path: Path) -> None:
    path.write_text(
        "from __future__ import annotations\n"
        "from builtins import len as List\n"
        "from typing import Annotated, Literal, Optional\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "from utils.factor_base import FactorBase\n"
        "class Box:\n"
        "    list = [7]\n"
        "class Alpha(FactorBase):\n"
        "    required_fields = ['close']\n"
        "    def _probe_literal(self) -> Literal[1 | 2]:\n"
        "        return 3\n"
        "    def _probe_values(self, xs: list[int] | None, meta: Annotated[list[int] | None, 1 | 2]) -> Optional[tuple[int, str, str, int]]:\n"
        "        return (Box().list[0], 'list[int]', \"x.to_numpy() kind='stable'\", List(xs or []))\n"
        "    def calculate_factor(self, frame: pd.DataFrame) -> pd.DataFrame:\n"
        "        ordered = frame.sort_values(['date', 'code'], kind='stable')\n"
        "        vals = ordered['close'].to_numpy(dtype=np.float64, copy=True)\n"
        "        ordered = ordered.assign(close=vals)\n"
        "        return ordered.pivot(index='date', columns='code', values='close') * 2\n",
        encoding="utf-8",
    )


def test_py36_ast_cli_numerical_parity_i5(tmp_path, cloud_bundle, monkeypatch):
    """NERE-3891 Spec-First #1/#2/#4 (I5): source factor and public CLI build match numerically bar-for-bar."""
    import importlib.util
    from typing import get_args
    from targets.jq_cloud._build.compiler_pipeline import build_jq_strategy_main

    _, _, files, requirements, frames = cloud_bundle
    _write_py36_parity_alpha(files["alpha"])

    src_spec = importlib.util.spec_from_file_location("src_alpha_i5", files["alpha"])
    src_mod = importlib.util.module_from_spec(src_spec)
    src_spec.loader.exec_module(src_mod)
    source_alpha = src_mod.Alpha(None, "Alpha", "2023-03-01", "2023-03-01", stock_pool=STOCKS, pit_enabled=False)
    expected_frame = source_alpha.calculate_factor(frames)
    assert source_alpha._probe_values([10, 20], None) == (7, "list[int]", "x.to_numpy() kind='stable'", 2)

    cli_out = tmp_path / "cli_alpha.py"
    assert build_jq_strategy_main([
        "--public", "--factor-files", str(files["alpha"]),
        "--requirements", str(requirements), "--freq", "daily", "--out", str(cli_out),
    ]) == 0
    cli_code = cli_out.read_text(encoding="utf-8")
    ast.parse(cli_code, feature_version=(3, 6))
    for name in ("factor_base", "utils.factor_base", "jq_adapter", "utils.jq_adapter"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name))
    cli_spec = importlib.util.spec_from_file_location("cli_alpha_i5", cli_out)
    cli_mod = importlib.util.module_from_spec(cli_spec)
    cli_spec.loader.exec_module(cli_mod)
    cli_alpha = cli_mod.Alpha(None, "Alpha", "2023-03-01", "2023-03-01", stock_pool=STOCKS, pit_enabled=False)
    pd.testing.assert_frame_equal(cli_alpha.calculate_factor(frames), expected_frame, check_exact=True)
    assert cli_alpha._probe_values([10, 20], None) == (7, "list[int]", "x.to_numpy() kind='stable'", 2)
    assert get_args(cli_mod.Alpha._probe_literal.__annotations__["return"]) == (3,)


def test_py36_ast_bundle_numerical_parity_i5(tmp_path, cloud_bundle):
    """NERE-3891 Spec-First #1/#2/#4 (I5): source factor and Bundle export match numerically bar-for-bar."""
    import importlib.util
    from typing import get_args

    _, _, files, _, frames = cloud_bundle
    _write_py36_parity_alpha(files["alpha"])

    src_spec = importlib.util.spec_from_file_location("src_alpha_bundle_i5", files["alpha"])
    src_mod = importlib.util.module_from_spec(src_spec)
    src_spec.loader.exec_module(src_mod)
    expected_frame = src_mod.Alpha(
        None, "Alpha", "2023-03-01", "2023-03-01", stock_pool=STOCKS, pit_enabled=False
    ).calculate_factor(frames)

    bundle_dir_out = tmp_path / "bundle_out"
    manifest = _export(JqCloudTarget(), cloud_bundle, bundle_dir_out)
    bundle_code = (bundle_dir_out / STRATEGY_FILENAME).read_text(encoding="utf-8")
    ast.parse(bundle_code, feature_version=(3, 6))
    report = _verify(JqCloudTarget(), cloud_bundle, manifest)
    assert report.passed, report.to_dict()
    assert report.max_abs_diff == 0.0
    ns = execute_bundle_candidate(bundle_code, STRATEGY_FILENAME)
    bundle_alpha = ns["Alpha"](None, "Alpha", "2023-03-01", "2023-03-01", stock_pool=STOCKS, pit_enabled=False)
    pd.testing.assert_frame_equal(bundle_alpha.calculate_factor(frames), expected_frame, check_exact=True)
    assert bundle_alpha._probe_values([10, 20], None) == (7, "list[int]", "x.to_numpy() kind='stable'", 2)
    assert get_args(ns["Alpha"]._probe_literal.__annotations__["return"]) == (3,)


@pytest.mark.parametrize("qualified", [False, True])
def test_py36_special_forms_load_without_modern_stdlib_typing(qualified):
    import builtins
    import types
    import typing
    from targets.jq_cloud._build.py36_compat import apply_py36_fixes

    legacy = types.ModuleType('typing')
    legacy.__dict__.update({k: v for k, v in vars(typing).items()
                            if k not in {'Literal', 'Annotated'}})

    def legacy_import(name, *args, **kwargs):
        return legacy if name == 'typing' else builtins.__import__(name, *args, **kwargs)

    fixed, issues = apply_py36_fixes(
        'import typing as t\ndef f(x: t.Annotated[list[int], 1 | 2]) -> t.Literal[1 | 2]: return 3\n'
        if qualified else
        'from typing import Literal, Annotated\n'
        'def f(x: Annotated[list[int], 1 | 2]) -> Literal[1 | 2]: return 3\n'
    )
    assert not issues
    ns = {'__name__': 'case', '__builtins__': dict(vars(builtins), __import__=legacy_import)}
    exec(compile(fixed, '<case>', 'exec', dont_inherit=True), ns)
    assert typing.get_args(ns['f'].__annotations__['return']) == (3,)
    assert ns['f'].__annotations__['x'].__metadata__ == (3,)
    assert ns['f'].__annotations__['x'].__origin__ == typing.List[int]
    # Also exercise the 3.6 branch where types.GenericAlias does not exist.
    def old_import(name, *args, **kwargs):
        return SimpleNamespace(SimpleNamespace=SimpleNamespace) if name == 'types' else legacy_import(name, *args, **kwargs)

    ns = {'__name__': 'case', '__builtins__': dict(vars(builtins), __import__=old_import)}
    exec(compile(fixed, '<case>', 'exec', dont_inherit=True), ns)
    assert ns['f'].__annotations__['return'].__args__ == (3,)
    assert isinstance(ns['f'].__annotations__['return'], type)
    assert isinstance(ns['f'].__annotations__['x'], type)
    assert ns['f'].__annotations__['x'].__metadata__ == (3,)


@pytest.mark.parametrize("entry", ["cli", "bundle"])
def test_combined_future_survives_cli_and_bundle(tmp_path, cloud_bundle, entry):
    from targets.jq_cloud._build.compiler_pipeline import build_jq_strategy_main

    _, _, files, requirements, _ = cloud_bundle
    files['alpha'].write_text(
        'from __future__ import division, annotations\n'
        'from utils.factor_base import FactorBase\n'
        'class Alpha(FactorBase):\n'
        '    required_fields = ["close"]\n'
        '    def clone(self) -> Alpha: return self\n'
        '    def calculate_factor(self, frame): return frame\n', encoding='utf-8',
    )
    files['beta'].write_text('from __future__ import division\n' + files['beta'].read_text())
    if entry == "cli":
        path = tmp_path / "cli.py"
        assert build_jq_strategy_main([
            "--public", "--factor-files", str(files["alpha"]), "--requirements",
            str(requirements), "--freq", "daily", "--out", str(path),
        ]) == 0
    else:
        bundle = tmp_path / "cloud"
        _export(JqCloudTarget(), cloud_bundle, bundle)
        path = bundle / STRATEGY_FILENAME
    code = path.read_text(encoding="utf-8")
    compile(code, str(path), "exec", dont_inherit=True)
    assert code.count("from __future__ import division") == 1
    assert ast.unparse(ast.parse(code).body[1]) == "from __future__ import division"


def test_py36_typing_alias_avoids_nested_import_binding():
    from typing import List
    from targets.jq_cloud._build.py36_compat import apply_py36_fixes

    fixed, issues = apply_py36_fixes(
        'import typing as _jq_py36_typing\n'
        'def outer():\n'
        '    import math as _jq_py36_typing\n'
        '    def f(x: list[int]): return x\n'
        '    return f\n'
    )
    assert not issues
    ns = {}
    exec(compile(fixed, '<case>', 'exec', dont_inherit=True), ns)
    assert ns['outer']().__annotations__['x'] == List[int]


def test_py36_annotations_resolve_bindings_at_the_signature():
    from typing import List, get_args
    from targets.jq_cloud._build.py36_compat import apply_py36_fixes

    fixed, issues = apply_py36_fixes(
        'from typing import Literal\n'
        'def early(x: list[int]) -> Literal[1 | 2]: return 3\n'
        'list = [0, 0, 0, 42]\n'
        'Literal = [7]\n'
        'def late(x: list[1 | 2]): return x\n'
    )
    assert not issues
    ns = {}
    exec(compile(fixed, '<case>', 'exec', dont_inherit=True), ns)
    assert ns['early'].__annotations__['x'] == List[int]
    assert get_args(ns['early'].__annotations__['return']) == (3,)
    assert ns['late'].__annotations__['x'] == 42
    from targets.jq_cloud._build.virtual_cloud_check import inspect_candidate_source
    assert all(check["passed"] for check in inspect_candidate_source(fixed, "bindings.py"))


@pytest.mark.parametrize(("form", "args"), [("Annotated", "int, tag"), ("Literal", "tag | 1")])
def test_py36_rejects_unavailable_deferred_metadata(form, args):
    from targets.jq_cloud._build.py36_compat import apply_py36_fixes

    _, issues = apply_py36_fixes(
        'from __future__ import annotations\n'
        f'from typing import {form}\n'
        f'def f(x: {form}[{args}]): return x\n'
        'tag = 3\n'
    )
    assert any('line 3' in issue and 'tag' in issue for issue in issues)


def test_py36_pandas_lowering_preserves_results_and_call_order():
    import pandas as pd
    from targets.jq_cloud._build.py36_compat import apply_py36_fixes

    source = '''def label(kind): return kind
def probe(series):
    state = [float]
    def flag():
        state[0] = int
        return False
    return series.to_numpy(copy=flag(), dtype=state[0]).tolist(), label(kind = 'stable')
'''
    fixed, issues = apply_py36_fixes(source)
    assert not issues
    src, compiled = {}, {}
    for code, ns in ((source, src), (fixed, compiled)):
        exec(compile(code, '<case>', 'exec', dont_inherit=True), ns)
    series = pd.Series([1.5])
    assert src['probe'](series) == compiled['probe'](series) == ([1], 'stable')


def test_py36_diagnostic_locates_original_factor_line(tmp_path, cloud_bundle, capsys):
    from targets.jq_cloud._build.compiler_pipeline import build_jq_strategy_main

    _, _, files, requirements, _ = cloud_bundle
    src = files['alpha']
    text = '@staticmethod\ndef test_helper(x, /): return x\n' + '# filler\n' * 2 + (
        'from utils.factor_base import FactorBase\n'
        'class Alpha(FactorBase):\n'
        '    required_fields = ["close"]\n'
        '    def calculate_factor(self, frame): return frame\n'
        '    def bad(self, x, /, *, y): return x + y\n'
    )
    src.write_text(text, encoding='utf-8')
    assert build_jq_strategy_main([
        '--public', '--factor-files', str(src), '--requirements', str(requirements),
        '--freq', 'daily', '--out', str(tmp_path / 'cli.py'),
    ]) == 1
    expected = f'({src.name}): line 9:'
    assert expected in capsys.readouterr().err
    with pytest.raises(DeployTargetError, match='line 9') as error:
        _export(JqCloudTarget(), cloud_bundle, tmp_path / 'cloud')
    assert expected in str(error.value)


def test_py36_typing_alias_shared_by_factor_blocks(tmp_path, cloud_bundle):
    from typing import List

    _, _, files, _, _ = cloud_bundle
    alpha, beta = files["alpha"], files["beta"]
    alpha.write_text(alpha.read_text() + (
        "    def probe(self):\n"
        "        def f(x: list[int]): return x\n"
        "        return f.__annotations__['x']\n"
    ))
    beta.write_text("import math as _jq_py36_typing\n" + beta.read_text())
    out = tmp_path / "shared"
    _export(JqCloudTarget(), cloud_bundle, out)
    ns = execute_bundle_candidate((out / STRATEGY_FILENAME).read_text(), STRATEGY_FILENAME)
    assert ns["Alpha"].probe(None) == List[int]


@pytest.mark.parametrize("bindings", [
    "from typing import List\nAlias = List",
    "import typing as t\nAlias = t.List",
    "from typing import List as L\nFirst = L\nAlias = First",
])
def test_py36_preserves_type_context_through_list_alias(bindings):
    from typing import List, Union
    from targets.jq_cloud._build.py36_compat import apply_py36_fixes
    from targets.jq_cloud._build.virtual_cloud_check import inspect_candidate_source

    source = bindings + "\ndef f(x: Alias[int | str]): return x\n"
    assert not inspect_candidate_source(source, "alias.py")[0]["passed"]
    fixed, issues = apply_py36_fixes(source)
    assert not issues
    assert not any(isinstance(node, ast.BitOr) for node in ast.walk(ast.parse(fixed)))
    assert all(check["passed"] for check in inspect_candidate_source(fixed, "alias.py"))
    ns = {}
    exec(compile(fixed, "<case>", "exec", dont_inherit=True), ns)
    assert ns["f"].__annotations__["x"] == List[Union[int, str]]


def test_py36_preserves_qualified_typing_extensions_literal():
    import builtins
    import types
    import typing
    from typing_extensions import Literal
    from targets.jq_cloud._build.py36_compat import apply_py36_fixes

    legacy = types.ModuleType('typing')
    legacy.__dict__.update({k: v for k, v in vars(typing).items() if k != 'Literal'})

    def old_import(name, *args, **kwargs):
        if name == 'typing':
            return legacy
        if name == 'types':
            return types.SimpleNamespace(SimpleNamespace=types.SimpleNamespace)
        return builtins.__import__(name, *args, **kwargs)

    code, issues = apply_py36_fixes(
        'import typing_extensions as te\nfrom typing import Optional\n'
        'def f() -> Optional[te.Literal[1 | 2]]: return 3\n',
    )
    assert not issues
    ns = {'__name__': 'case', '__builtins__': dict(vars(builtins), __import__=old_import)}
    exec(compile(code, '<case>', 'exec', dont_inherit=True), ns)
    assert ns['f'].__annotations__['return'] == typing.Optional[Literal[3]]


@pytest.mark.parametrize("entry", ["cli", "bundle"])
def test_py36_ignores_unsupported_syntax_in_stripped_test_helper(tmp_path, cloud_bundle, entry):
    from targets.jq_cloud._build.compiler_pipeline import build_jq_strategy_main

    _, _, files, requirements, _ = cloud_bundle
    src = files["alpha"]
    text = src.read_text(encoding="utf-8")
    src.write_text(text + "\ndef test_helper(x, /, *, y): return x + y\n", encoding="utf-8")
    if entry == "cli":
        out = tmp_path / "cli.py"
        assert build_jq_strategy_main([
            "--public", "--factor-files", str(src), "--requirements", str(requirements),
            "--freq", "daily", "--out", str(out),
        ]) == 0
    else:
        _export(JqCloudTarget(), cloud_bundle, tmp_path / "cloud")
        out = tmp_path / "cloud" / STRATEGY_FILENAME
    assert "test_helper" not in out.read_text(encoding="utf-8")


def test_py36_value_alias_uses_parameter_instead_of_outer_type():
    from targets.jq_cloud._build.py36_compat import apply_py36_fixes

    source = (
        'from typing import List\n'
        'def probe(List):\n'
        '    lookup = List\n'
        '    def f(arg: lookup[1 | 2]): return arg\n'
        '    return f.__annotations__["arg"]\n'
    )
    code, issues = apply_py36_fixes(source)
    assert not issues
    ns = {}
    exec(compile(code, '<case>', 'exec', dont_inherit=True), ns)
    assert ns['probe']([0, 0, 0, 42]) == 42


@pytest.mark.parametrize("binding", ["    Alias = List\n", "    if True:\n        Alias = List\n"])
def test_py36_local_type_alias_and_direct_parameter(binding):
    from typing import List, Union
    from targets.jq_cloud._build.py36_compat import apply_py36_fixes

    source = (
        "from typing import List\n"
        "def direct(List):\n"
        "    def f(arg: List[1 | 2]): return arg\n"
        "    return f.__annotations__['arg']\n"
        "def unshadowed():\n"
        f"{binding}"
        "    def f(arg: Alias[int | str]): return arg\n"
        "    return f.__annotations__['arg']\n"
    )
    code, issues = apply_py36_fixes(source)
    assert not issues
    ns = {}
    exec(compile(code, "<case>", "exec", dont_inherit=True), ns)
    assert ns["direct"]([0, 0, 0, 42]) == 42
    assert ns["unshadowed"]() == List[Union[int, str]]
    assert sum(isinstance(n, ast.BitOr) for n in ast.walk(ast.parse(code))) == 1


def test_cli_preserves_literal_alias_after_dead_branch(tmp_path, monkeypatch):
    """NERE-3977 CB4 (I5): dead compile-time branches do not pollute Literal/Annotated aliases in py36 lowering."""
    from runpy import run_path
    from typing import Optional, Union, get_args
    from targets.jq_cloud.build_strategy import main
    from targets.jq_cloud._build.py36_compat import apply_py36_fixes

    src, out = tmp_path / "factor.py", tmp_path / "strategy.py"
    src.write_text(
        "from typing import Literal, Optional\n"
        "from utils.factor_base import FactorBase\n"
        "class Alpha(FactorBase):\n"
        "    required_fields = ['close']\n"
        "    REQUIRED_HISTORY_WINDOW = 2\n"
        "    Hint = Literal\n"
        "    if False:\n"
        "        Hint = Optional\n"
        "    def probe(self) -> Hint[1 | 2]:\n"
        "        return 3\n"
        "    def calculate_factor(self, frame):\n"
        "        return frame.pivot(index='date', columns='code', values='close') * int(type(self).probe.__annotations__['return'].__args__[0])\n",
        encoding="utf-8",
    )
    assert main([
        "--public", "--factor-files", str(src), "--freq", "daily", "--out", str(out),
    ]) == 0
    for name in ("factor_base", "utils.factor_base", "jq_adapter", "utils.jq_adapter"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name))
    alpha = run_path(str(out))["Alpha"]
    assert get_args(alpha.probe.__annotations__["return"]) == (3,)
    frame = pd.DataFrame({"date": ["2023-03-01"], "code": ["000001.XSHE"], "close": [2.0]})
    result = alpha.calculate_factor(object.__new__(alpha), frame)
    assert float(result.iloc[0, 0]) == 6.0

    # Also verify `if True:` keeps Literal and `if False: ... else:` uses the reachable branch.
    fixed_true, issues_true = apply_py36_fixes(
        "from typing import Literal, Optional\n"
        "if True:\n    Hint = Literal\nelse:\n    Hint = Optional\n"
        "def f() -> Hint[1 | 2]: return 3\n"
    )
    assert not issues_true
    ns_t = {}
    exec(compile(fixed_true, "<t>", "exec", dont_inherit=True), ns_t)
    assert get_args(ns_t["f"].__annotations__["return"]) == (3,)

    fixed_else, issues_else = apply_py36_fixes(
        "from typing import Literal, Optional\n"
        "if False:\n    Hint = Literal\nelse:\n    Hint = Optional\n"
        "def f() -> Hint[int | str]: return None\n"
    )
    assert not issues_else
    ns_e = {}
    exec(compile(fixed_else, "<e>", "exec", dont_inherit=True), ns_e)
    assert ns_e["f"].__annotations__["return"] == Optional[Union[int, str]]


def test_py36_ambiguous_conditional_alias_diagnostics_parity(tmp_path, capsys):
    """NERE-3977 CB4 (I5): dynamic conditional alias ambiguity fails closed with source line in py36_compat, CLI, and virtual_cloud_check."""
    from targets.jq_cloud.build_strategy import main
    from targets.jq_cloud._build.py36_compat import apply_py36_fixes
    from targets.jq_cloud._build.virtual_cloud_check import _parse_py36

    ambiguous_src = (
        "from typing import Literal, Optional\n"
        "from utils.factor_base import FactorBase\n"
        "flag = False\n"
        "class Alpha(FactorBase):\n"
        "    required_fields = ['close']\n"
        "    REQUIRED_HISTORY_WINDOW = 2\n"
        "    Hint = Literal\n"
        "    if flag:\n"
        "        Hint = Optional\n"
        "    def probe(self) -> Hint[1 | 2]:\n"
        "        return 3\n"
        "    def calculate_factor(self, frame):\n"
        "        return frame.pivot(index='date', columns='code', values='close')\n"
    )
    fixed, issues = apply_py36_fixes(ambiguous_src)
    assert any("line 10:" in item and "Hint" in item for item in issues), issues
    assert "Union[1, 2]" not in fixed

    vc_result = _parse_py36(ambiguous_src, "ambiguous.py", compiled=True)
    assert not vc_result["passed"]
    assert "line 10" in vc_result["reason"] and "Hint" in vc_result["reason"]

    src_file, out_file = tmp_path / "ambig.py", tmp_path / "ambig_out.py"
    src_file.write_text(ambiguous_src, encoding="utf-8")
    rc = main(["--public", "--factor-files", str(src_file), "--freq", "daily", "--out", str(out_file)])
    assert rc == 1
    assert not out_file.exists()
    err = capsys.readouterr().err
    assert "py36_compat_unsupported" in err and "line 10" in err and "Hint" in err

    # Consistent try/except typing fallback (same special-form kind) must not false-positive.
    ok_src = (
        "try:\n    from typing import Literal\nexcept ImportError:\n    from typing_extensions import Literal\n"
        "def f() -> Literal[1 | 2]: return 3\n"
    )
    ok_fixed, ok_issues = apply_py36_fixes(ok_src)
    assert not ok_issues
    assert "Union[1, 2]" not in ok_fixed
    assert _parse_py36(ok_fixed, "ok.py", compiled=True)["passed"]


@pytest.mark.parametrize(
    ("case_id", "src", "expect_ambig_line"),
    [
        (
            "r1_p1_2_rebind_before_raise_in_try",
            "from typing import Literal, Optional\n"
            "Hint = Optional\n"
            "try:\n"
            "    Hint = Literal\n"
            "    raise RuntimeError\n"
            "except RuntimeError:\n"
            "    def probe() -> Hint[1 | 2]: return 3\n",
            None,
        ),
        (
            "r1_p1_2_may_raise_before_and_after_rebind",
            "from typing import Literal, Optional\n"
            "Hint = Optional\n"
            "def step(): pass\n"
            "try:\n"
            "    step()\n"
            "    Hint = Literal\n"
            "    raise RuntimeError\n"
            "except RuntimeError:\n"
            "    def probe() -> Hint[1 | 2]: return 3\n",
            9,
        ),
        (
            "r1_p1_2_conditional_rebind_before_raise",
            "from typing import Literal, Optional\n"
            "Hint = Optional\n"
            "flag = True\n"
            "try:\n"
            "    if flag:\n"
            "        Hint = Literal\n"
            "        raise RuntimeError\n"
            "except RuntimeError:\n"
            "    def probe() -> Hint[1 | 2]: return 3\n",
            9,
        ),
        (
            "r2_p1_2_empty_finally_preserves_definite_literal",
            "from typing import Literal, Optional\n"
            "Hint = Optional\n"
            "try:\n"
            "    Hint = Literal\n"
            "finally:\n"
            "    pass\n"
            "def probe() -> Hint[1 | 2]: return 3\n",
            None,
        ),
        (
            "r2_p1_2_may_raise_before_literal_finally_pass_post_ok",
            "from typing import Literal, Optional\n"
            "Hint = Optional\n"
            "def step(): pass\n"
            "try:\n"
            "    step()\n"
            "    Hint = Literal\n"
            "finally:\n"
            "    pass\n"
            "def probe() -> Hint[1 | 2]: return 3\n",
            None,
        ),
        (
            "r2_p1_2_may_raise_before_literal_finally_annot_ambig_only",
            "from typing import Literal, Optional\n"
            "Hint = Optional\n"
            "def step(): pass\n"
            "try:\n"
            "    step()\n"
            "    Hint = Literal\n"
            "finally:\n"
            "    def in_finally() -> Hint[1 | 2]: return 3\n"
            "def probe() -> Hint[1 | 2]: return 3\n",
            8,
        ),
    ],
)
def test_py36_tracks_rebinding_before_exception(case_id, src, expect_ambig_line):
    """NERE-3977 Gate 1 R1/R2 P1-2 (I5): except/finally track reachable exception edges while preserving post-try definite bindings."""
    from typing import get_args
    from targets.jq_cloud._build.py36_compat import apply_py36_fixes
    from targets.jq_cloud._build.virtual_cloud_check import _parse_py36

    emitted, issues = apply_py36_fixes(src)
    if expect_ambig_line is not None:
        assert any(
            f"line {expect_ambig_line}:" in item and "ambiguous annotation alias 'Hint'" in item
            for item in issues
        ), (case_id, issues)
        if case_id == "r2_p1_2_may_raise_before_literal_finally_annot_ambig_only":
            assert not any("line 9:" in item for item in issues), issues
        assert "Union[1, 2]" not in emitted, case_id
        vc = _parse_py36(src, f"{case_id}.py", compiled=True)
        assert not vc["passed"] and f"line {expect_ambig_line}:" in vc["reason"], vc
        return
    assert not issues, (case_id, issues)
    assert _parse_py36(emitted, f"{case_id}.py", compiled=True)["passed"]
    ns = {}
    exec(compile(emitted, "<case>", "exec", dont_inherit=True), ns)
    assert get_args(ns["probe"].__annotations__["return"]) == (3,), case_id
