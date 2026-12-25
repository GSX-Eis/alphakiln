"""Stage 6-1 tests: DeployTarget contracts, TargetRegistry, and SignalExportTarget."""
from __future__ import annotations

import json
import os
import re
from dataclasses import FrozenInstanceError, asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from factor_synthesis import (
    BundleArtifactRef,
    StrategyBundle,
    StrategyFactorSpec,
    verify_strategy_bundle,
    write_strategy_bundle,
)
from factor_synthesis.strategy_bundle import sha256_file
from targets import (
    DEPLOY_ARTIFACT_MANIFEST_SCHEMA_VERSION,
    DEPLOY_MANIFEST_FILENAME,
    TARGET_ALIGNMENT_MISMATCH,
    TARGET_ARTIFACT_INTEGRITY_FAILED,
    TARGET_AUX_FEATURE_UNSUPPORTED,
    TARGET_BUNDLE_INVALID,
    TARGET_EXECUTION_CONTRACT_UNSUPPORTED,
    TARGET_SIGNAL_SOURCE_MISSING,
    TARGET_SLOT_INCOMPATIBLE,
    AlignmentCheckItem,
    AlignmentReport,
    CompatibilityIssue,
    CompatibilityReport,
    DeployArtifactEntry,
    DeployArtifactManifest,
    DeployTarget,
    DeployTargetError,
    SignalExportTarget,
    StrategyBundleSource,
    TargetRegistry,
    build_default_target_registry,
    compute_deploy_manifest_hash,
    resolve_verified_bundle,
    verify_deploy_manifest,
    write_deploy_manifest,
)
from utils.slots import ExecutionProfile

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_bundle(
    tmp_path: Path,
    *,
    slot_id: str,
    frequency: str,
    allow_short: bool,
    benchmark_instrument: str | None,
    strategy_id: str = "demo_strategy",
    aux_features: tuple[str, ...] = (),
    rebalance_config: dict | None = None,
    execution_status: str = "succeeded",
    extra_model_artifacts: tuple[tuple[BundleArtifactRef, Path], ...] = (),
) -> tuple[StrategyBundle, dict[str, Path]]:
    src = tmp_path / f"src_{strategy_id}_{slot_id}_{execution_status}"
    src.mkdir(parents=True, exist_ok=True)
    model_file = src / "weights.json"
    model_file.write_text(
        json.dumps(
            {
                "index": {
                    "models": [
                        {
                            "train_end": "2023-02-24",
                            "weights": {"alpha": 0.6, "beta": 0.4},
                            "feature_names": ["alpha", "beta"],
                        }
                    ]
                },
                "metadata": {"method": "weighted_sum"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    returns_file = src / "returns.csv"
    returns_file.write_text("date,net_return\n2023-03-01,0.01\n", encoding="utf-8")
    nav_file = src / "nav.csv"
    nav_file.write_text("date,nav\n2023-03-01,1.01\n", encoding="utf-8")
    exec_file = src / "execution_result.json"
    exec_file.write_text(
        json.dumps(
            {
                "schema_version": "execution_result.v1",
                "command": "factor-synthesis",
                "run_id": f"run-{strategy_id}",
                "execution_id": f"exec-{strategy_id}",
                "config_sha256": "c" * 64,
                "execution": {
                    "expected": 1,
                    "completed": 1 if execution_status == "succeeded" else 0,
                    "failed": 0 if execution_status == "succeeded" else 1,
                    "errors": [] if execution_status == "succeeded" else [{"item": "bt", "error": "boom"}],
                    "status": execution_status,
                },
                "metrics": {},
                "artifacts": [],
            }
        ),
        encoding="utf-8",
    )

    profile = ExecutionProfile(
        entry_price_field="close",
        exit_price_field="close",
        min_entry_offset_bars=0,
        exit_adjustment=0,
        return_unit="decimal",
        gap_rule="endpoints_only",
        boundary_policy="cross_session",
        allow_short=allow_short,
        commission_bps=2.5,
        sell_tax_bps=10.0 if slot_id == "jq_ashare_local" else 0.0,
        slippage_bps=1.0,
        benchmark_instrument=benchmark_instrument,
    )
    model_refs = [
        BundleArtifactRef(
            path="models/weights.json",
            sha256=sha256_file(model_file),
            artifact_type="model_bundle",
            size_bytes=model_file.stat().st_size,
        ),
        *(ref for ref, _ in extra_model_artifacts),
    ]
    bundle = StrategyBundle(
        strategy_id=strategy_id,
        slot_id=slot_id,
        slot_config_hash="1" * 64,
        calendar_hash="2" * 64,
        slot_data_fingerprint={"snapshot": slot_id},
        frequency=frequency,
        factors=(
            StrategyFactorSpec(
                factor_id="alpha",
                factor_identity_hash="3" * 64,
                frequency=frequency,
                preprocessing="zscore",
                aux_features_required=aux_features,
                source_module="factors.alpha",
            ),
        ),
        synthesis_method="weighted_sum",
        model_artifacts=tuple(model_refs),
        preprocessing_params={"preprocess": {"alpha": "zscore"}},
        random_seed=42,
        rebalance_config=(
            rebalance_config
            if rebalance_config is not None
            else {"rebalance_freq": "weekly", "selection_mode": "top_k", "top_k": 5}
        ),
        execution_profile=asdict(profile),
        universe_filter={"use_dynamic_pools": False},
        allow_short=allow_short,
        benchmark_instrument=benchmark_instrument,
        performance_summary={
            "annual_return": 0.14,
            "sharpe_ratio": 1.35,
            "max_drawdown": -0.07,
            "annual_turnover": 1.8,
        },
        backtest_returns=BundleArtifactRef(
            path="backtest/returns.csv",
            sha256=sha256_file(returns_file),
            artifact_type="backtest_returns",
            size_bytes=returns_file.stat().st_size,
        ),
        backtest_nav=BundleArtifactRef(
            path="backtest/nav.csv",
            sha256=sha256_file(nav_file),
            artifact_type="backtest_nav",
            size_bytes=nav_file.stat().st_size,
        ),
        execution_result_ref="provenance/execution_result.json",
        execution_result_sha256=sha256_file(exec_file),
    )
    sources = {
        "models/weights.json": model_file,
        "backtest/returns.csv": returns_file,
        "backtest/nav.csv": nav_file,
        "provenance/execution_result.json": exec_file,
        **{ref.path: src_path for ref, src_path in extra_model_artifacts},
    }
    return bundle, sources


def test_deploy_target_contracts_immutability_errors_and_registry(tmp_path: Path) -> None:
    expected_codes = {
        TARGET_BUNDLE_INVALID,
        TARGET_SLOT_INCOMPATIBLE,
        TARGET_AUX_FEATURE_UNSUPPORTED,
        TARGET_EXECUTION_CONTRACT_UNSUPPORTED,
        TARGET_SIGNAL_SOURCE_MISSING,
        TARGET_ARTIFACT_INTEGRITY_FAILED,
        TARGET_ALIGNMENT_MISMATCH,
    }
    assert len(expected_codes) == 7

    err = DeployTargetError("bad bundle", code=TARGET_BUNDLE_INVALID)
    assert isinstance(err, ValueError)
    assert err.code == TARGET_BUNDLE_INVALID
    assert TARGET_BUNDLE_INVALID in str(err)

    issue = CompatibilityIssue(code=TARGET_SLOT_INCOMPATIBLE, message="unsupported slot", field="slot_id")
    compat = CompatibilityReport(
        target_id="signal_export",
        compatible=False,
        bundle_hash="a" * 64,
        slot_id="custom",
        issues=(issue,),
        warnings=("advisory",),
    )
    with pytest.raises((FrozenInstanceError, TypeError)):
        compat.compatible = True  # type: ignore[misc]
    with pytest.raises(DeployTargetError, match="compatible=True"):
        CompatibilityReport(
            target_id="signal_export",
            compatible=True,
            bundle_hash="a" * 64,
            slot_id="custom",
            issues=(issue,),
        )

    artifact_file = tmp_path / "positions.jsonl"
    artifact_file.write_text('{"target_weight":1.0}\n', encoding="utf-8")
    entry = DeployArtifactEntry(
        path="positions.jsonl",
        sha256=sha256_file(artifact_file),
        artifact_type="target_positions_jsonl",
        size_bytes=artifact_file.stat().st_size,
    )
    manifest = DeployArtifactManifest(
        target_id="signal_export",
        strategy_id="strat_1",
        bundle_hash="b" * 64,
        slot_id="declarative_custom",
        frequency="1h",
        created_at_utc="2026-11-23T00:00:00Z",
        artifacts=(entry,),
        metadata={"nested": {"count": 1}},
    )
    assert manifest.schema_version == DEPLOY_ARTIFACT_MANIFEST_SCHEMA_VERSION
    assert len(manifest.manifest_hash) == 64
    with pytest.raises((FrozenInstanceError, TypeError)):
        manifest.target_id = "other"  # type: ignore[misc]
    with pytest.raises(TypeError):
        manifest.metadata["nested"] = {}  # type: ignore[index]
    with pytest.raises(DeployTargetError, match="non-finite"):
        DeployArtifactManifest(
            target_id="signal_export",
            strategy_id="strat_1",
            bundle_hash="b" * 64,
            slot_id="declarative_custom",
            frequency="1h",
            created_at_utc="2026-11-23T00:00:00Z",
            artifacts=(entry,),
            metadata={"bad": float("nan")},
        )

    manifest_path = write_deploy_manifest(manifest, tmp_path)
    assert manifest_path == (tmp_path / DEPLOY_MANIFEST_FILENAME).resolve()
    verified_manifest = verify_deploy_manifest(tmp_path)
    assert verified_manifest.manifest_hash == manifest.manifest_hash

    check = AlignmentCheckItem(name="parity", passed=True, reason="ok")
    report = AlignmentReport(
        target_id="signal_export",
        passed=True,
        bundle_hash="b" * 64,
        checks=(check,),
        metrics={"max_diff": 0.0},
        max_abs_diff=0.0,
    )
    with pytest.raises((FrozenInstanceError, TypeError)):
        report.passed = False  # type: ignore[misc]
    with pytest.raises(DeployTargetError, match="max_abs_diff"):
        AlignmentReport(
            target_id="signal_export",
            passed=True,
            bundle_hash="b" * 64,
            max_abs_diff=float("inf"),
        )

    target = SignalExportTarget()
    assert isinstance(target, DeployTarget)

    registry = TargetRegistry()
    assert registry.list_targets() == ()
    registry.register(target)
    assert registry.list_targets() == ("signal_export",)
    assert registry.get("signal_export") is target
    with pytest.raises(ValueError, match="already registered"):
        registry.register(target)
    with pytest.raises(KeyError, match="Unknown DeployTarget"):
        registry.get("missing_target")
    with pytest.raises(TypeError, match="DeployTarget"):
        registry.register(SimpleNamespace(target_id="bad"))  # type: ignore[arg-type]

    default_reg = build_default_target_registry()
    assert default_reg.list_targets() == ("jq_cloud", "signal_export")
    assert isinstance(default_reg.get("signal_export"), SignalExportTarget)


def test_signal_export_end_to_end_across_three_market_slots(tmp_path: Path) -> None:
    target = build_default_target_registry().get("signal_export")

    # 1. jq_ashare_local (allow_short=False, long-only + optional fields)
    ashare_bundle, ashare_sources = _make_bundle(
        tmp_path,
        slot_id="jq_ashare_local",
        frequency="1d",
        allow_short=False,
        benchmark_instrument="000300.XSHG",
        strategy_id="ashare_ls_off",
        aux_features=("factor_data.natural_log_of_market_cap",),
    )
    ashare_bundle_dir = tmp_path / "ashare_bundle"
    write_strategy_bundle(ashare_bundle, ashare_bundle_dir, source_files=ashare_sources)
    assert target.check_compatibility(ashare_bundle).compatible is True

    ashare_positions = pd.DataFrame(
        [
            {
                "timestamp_utc": "2023-03-02T07:00:00Z",
                "session_id": "2023-03-02",
                "instrument_id": "600519.XSHG",
                "target_weight": 0.4,
                "signal_score": 0.85,
                "reference_price": 1750.0,
                "lot_size": 100,
                "contract_multiplier": 1.0,
            },
            {
                "timestamp_utc": "2023-03-01T07:00:00Z",
                "session_id": "2023-03-01",
                "instrument_id": "000001.XSHE",
                "target_weight": 0.6,
                "signal_score": 1.25,
                "reference_price": 13.5,
                "lot_size": 100,
                "contract_multiplier": 1.0,
            },
            {
                "timestamp_utc": "2023-03-01T07:00:00Z",
                "session_id": "2023-03-01",
                "instrument_id": "600519.XSHG",
                "target_weight": 0.4,
                "signal_score": 0.90,
                "reference_price": 1740.0,
                "lot_size": 100,
                "contract_multiplier": 1.0,
            },
            {
                "timestamp_utc": "2023-03-02T07:00:00Z",
                "session_id": "2023-03-02",
                "instrument_id": "000001.XSHE",
                "target_weight": 0.0,
                "signal_score": -0.10,
                "reference_price": 13.2,
                "lot_size": 100,
                "contract_multiplier": 1.0,
            },
        ]
    )
    ashare_out = tmp_path / "out_ashare"
    ashare_manifest = target.export(
        ashare_bundle,
        ashare_out,
        target_positions=ashare_positions,
        bundle_dir=ashare_bundle_dir,
    )
    assert verify_deploy_manifest(ashare_out).manifest_hash == ashare_manifest.manifest_hash
    ashare_report = target.verify_alignment(
        ashare_bundle,
        ashare_out,
        reference_positions=ashare_positions,
        bundle_dir=ashare_bundle_dir,
    )
    assert ashare_report.passed is True
    assert ashare_report.max_abs_diff == 0.0
    assert ashare_report.error_code == ""

    ashare_orders = [
        json.loads(line)
        for line in (ashare_out / "trade_orders.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [(o["session_id"], o["instrument_id"], o["action"], o["delta_weight"]) for o in ashare_orders] == [
        ("2023-03-01", "000001.XSHE", "BUY", 0.6),
        ("2023-03-01", "600519.XSHG", "BUY", 0.4),
        ("2023-03-02", "000001.XSHE", "SELL", -0.6),
        ("2023-03-02", "600519.XSHG", "HOLD", 0.0),
    ]

    # 2. cn_futures (allow_short=True + futures contract codes + contract_multiplier)
    futures_bundle, futures_sources = _make_bundle(
        tmp_path,
        slot_id="cn_futures",
        frequency="1d",
        allow_short=True,
        benchmark_instrument="IF2406.CCFX",
        strategy_id="cn_fut_ls",
    )
    futures_bundle_dir = tmp_path / "futures_bundle"
    write_strategy_bundle(futures_bundle, futures_bundle_dir, source_files=futures_sources)
    futures_source = StrategyBundleSource.from_dir(futures_bundle_dir)
    assert target.check_compatibility(futures_source).compatible is True
    futures_positions = [
        {
            "timestamp_utc": pd.Timestamp("2024-03-01T07:00:00Z"),
            "session_id": "2024-03-01",
            "instrument_id": "RB2405.XSGE",
            "target_weight": 0.5,
            "contract_multiplier": 10.0,
        },
        {
            "timestamp_utc": pd.Timestamp("2024-03-01T07:00:00Z"),
            "session_id": "2024-03-01",
            "instrument_id": "IF2406.CCFX",
            "target_weight": -0.5,
            "contract_multiplier": 300.0,
        },
        {
            "timestamp_utc": pd.Timestamp("2024-03-04T07:00:00Z"),
            "session_id": "2024-03-04",
            "instrument_id": "IF2406.CCFX",
            "target_weight": -0.2,
            "contract_multiplier": 300.0,
        },
        {
            "timestamp_utc": pd.Timestamp("2024-03-04T07:00:00Z"),
            "session_id": "2024-03-04",
            "instrument_id": "RB2405.XSGE",
            "target_weight": 0.0,
            "contract_multiplier": 10.0,
        },
    ]
    futures_out = tmp_path / "out_futures"
    futures_manifest = target.export(
        futures_source,
        futures_out,
        target_positions=futures_positions,
    )
    assert target.verify_alignment(futures_source, futures_manifest).passed is True
    futures_jsonl = [
        json.loads(line)
        for line in (futures_out / "target_positions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [(r["instrument_id"], r["side"]) for r in futures_jsonl] == [
        ("IF2406.CCFX", "SHORT"),
        ("RB2405.XSGE", "LONG"),
        ("IF2406.CCFX", "SHORT"),
        ("RB2405.XSGE", "FLAT"),
    ]

    # 3. declarative_custom (Crypto 24/7 long/short, 1h frequency, current_positions -> SHORT/COVER)
    crypto_bundle, crypto_sources = _make_bundle(
        tmp_path,
        slot_id="declarative_custom",
        frequency="1h",
        allow_short=True,
        benchmark_instrument=None,
        strategy_id="crypto_24x7",
        rebalance_config={"rebalance_freq": "1h", "selection_mode": "top_pct", "top_pct": 0.25, "top_k": None},
    )
    crypto_bundle_dir = tmp_path / "crypto_bundle"
    write_strategy_bundle(crypto_bundle, crypto_bundle_dir, source_files=crypto_sources)
    assert target.check_compatibility(crypto_bundle).compatible is True
    crypto_positions = pd.DataFrame(
        [
            {
                "timestamp_utc": pd.Timestamp("2026-01-01T09:00:00+08:00"),
                "session_id": "2026-01-01",
                "instrument_id": "BTC-USDT",
                "target_weight": -0.2,
            },
            {
                "timestamp_utc": pd.Timestamp("2026-01-01T09:00:00+08:00"),
                "session_id": "2026-01-01",
                "instrument_id": "ETH-USDT",
                "target_weight": -0.4,
            },
            {
                "timestamp_utc": pd.Timestamp("2026-01-01T02:00:00Z"),
                "session_id": "2026-01-01",
                "instrument_id": "BTC-USDT",
                "target_weight": 0.3,
            },
        ]
    )
    crypto_out = tmp_path / "out_crypto"
    crypto_manifest = target.export(
        crypto_bundle_dir,
        crypto_out,
        target_positions=crypto_positions,
        current_positions={"BTC-USDT": -0.5, "SOL-USDT": 0.2},
    )
    crypto_report = target.verify_alignment(
        crypto_bundle_dir,
        crypto_out / DEPLOY_MANIFEST_FILENAME,
        reference_positions=crypto_positions,
    )
    assert crypto_report.passed is True
    assert crypto_report.max_abs_diff == 0.0

    crypto_orders = [
        json.loads(line)
        for line in (crypto_out / "trade_orders.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [
        (o["timestamp_utc"], o["instrument_id"], o["prev_weight"], o["target_weight"], o["action"])
        for o in crypto_orders
    ] == [
        ("2026-01-01T01:00:00Z", "BTC-USDT", -0.5, -0.2, "COVER"),
        ("2026-01-01T01:00:00Z", "ETH-USDT", 0.0, -0.4, "SHORT"),
        ("2026-01-01T01:00:00Z", "SOL-USDT", 0.2, 0.0, "SELL"),
        ("2026-01-01T02:00:00Z", "BTC-USDT", -0.2, 0.3, "BUY"),
        ("2026-01-01T02:00:00Z", "ETH-USDT", -0.4, 0.0, "COVER"),
    ]
    for order in crypto_orders:
        assert order["delta_weight"] == order["target_weight"] - order["prev_weight"]
    assert crypto_manifest.metadata["initial_positions"] == {"BTC-USDT": -0.5, "SOL-USDT": 0.2}


def test_signal_export_reference_alignment_tolerance_and_single_format(tmp_path: Path) -> None:
    target = SignalExportTarget()
    bundle, sources = _make_bundle(
        tmp_path,
        slot_id="declarative_custom",
        frequency="15m",
        allow_short=True,
        benchmark_instrument=None,
        strategy_id="tolerance_test",
    )
    bundle_dir = tmp_path / "tolerance_bundle"
    write_strategy_bundle(bundle, bundle_dir, source_files=sources)
    positions = pd.DataFrame(
        [
            {
                "timestamp_utc": "2026-02-01T00:15:00Z",
                "session_id": "2026-02-01",
                "instrument_id": "BTC-USDT",
                "target_weight": 0.5,
            }
        ]
    )
    out_dir = tmp_path / "jsonl_only"
    manifest = target.export(
        bundle,
        out_dir,
        target_positions=positions,
        bundle_dir=bundle_dir,
        formats=("jsonl",),
    )
    assert [entry.path for entry in manifest.artifacts] == [
        "target_positions.jsonl",
        "trade_orders.jsonl",
    ]
    assert not (out_dir / "target_positions.parquet").exists()

    within_tol = positions.assign(target_weight=0.5 + 5e-13)
    ok_report = target.verify_alignment(
        bundle, out_dir, reference_positions=within_tol, bundle_dir=bundle_dir
    )
    assert ok_report.passed is True
    assert ok_report.max_abs_diff == pytest.approx(5e-13, abs=1e-16)

    outside_tol = positions.assign(target_weight=0.5 + 2e-12)
    bad_report = target.verify_alignment(
        bundle, out_dir, reference_positions=outside_tol, bundle_dir=bundle_dir
    )
    assert bad_report.passed is False
    assert bad_report.error_code == TARGET_ALIGNMENT_MISMATCH
    assert bad_report.max_abs_diff == pytest.approx(2e-12, abs=1e-16)


def test_signal_export_fail_closed_boundaries_and_tampering(tmp_path: Path) -> None:
    target = SignalExportTarget()
    long_only_bundle, sources = _make_bundle(
        tmp_path,
        slot_id="jq_ashare_local",
        frequency="1d",
        allow_short=False,
        benchmark_instrument="000300.XSHG",
        strategy_id="fail_closed",
    )
    valid_bundle_dir = tmp_path / "valid_bundle"
    write_strategy_bundle(long_only_bundle, valid_bundle_dir, source_files=sources)
    valid_pos = pd.DataFrame(
        [
            {
                "timestamp_utc": "2023-03-01T07:00:00Z",
                "session_id": "2023-03-01",
                "instrument_id": "000001.XSHE",
                "target_weight": 0.5,
            }
        ]
    )

    # 1. check_compatibility rejects invalid rebalance_config & corrupted execution_profile
    bad_rebal = replace(long_only_bundle, rebalance_config={}, bundle_hash="")
    compat_bad_rebal = target.check_compatibility(bad_rebal)
    assert compat_bad_rebal.compatible is False
    assert compat_bad_rebal.issues[0].code == TARGET_BUNDLE_INVALID

    corrupted_bundle = replace(long_only_bundle)
    object.__setattr__(corrupted_bundle, "execution_profile", {"allow_short": False})
    compat_bad_exec = target.check_compatibility(corrupted_bundle)
    assert compat_bad_exec.compatible is False
    assert compat_bad_exec.issues[0].code == TARGET_BUNDLE_INVALID

    # 2. Missing or empty target_positions fails closed with TARGET_SIGNAL_SOURCE_MISSING
    with pytest.raises(DeployTargetError, match=TARGET_SIGNAL_SOURCE_MISSING):
        target.export(
            long_only_bundle,
            tmp_path / "missing_src",
            target_positions=None,
            bundle_dir=valid_bundle_dir,
        )
    with pytest.raises(DeployTargetError, match=TARGET_SIGNAL_SOURCE_MISSING):
        target.export(
            long_only_bundle,
            tmp_path / "empty_src",
            target_positions=valid_pos.iloc[0:0],
            bundle_dir=valid_bundle_dir,
        )

    # 3. Negative target_weight / negative current_positions rejected when allow_short=False
    with pytest.raises(DeployTargetError, match=TARGET_EXECUTION_CONTRACT_UNSUPPORTED):
        target.export(
            long_only_bundle,
            tmp_path / "neg_weight",
            target_positions=valid_pos.assign(target_weight=-0.2),
            bundle_dir=valid_bundle_dir,
        )
    with pytest.raises(DeployTargetError, match=TARGET_EXECUTION_CONTRACT_UNSUPPORTED):
        target.export(
            long_only_bundle,
            tmp_path / "neg_current",
            target_positions=valid_pos,
            current_positions={"000001.XSHE": -0.1},
            bundle_dir=valid_bundle_dir,
        )

    # 4. NaN, Inf, naive timestamps, and duplicate primary keys rejected
    for bad_df in (
        valid_pos.assign(target_weight=float("nan")),
        valid_pos.assign(target_weight=float("inf")),
        valid_pos.assign(timestamp_utc="2023-03-01 07:00:00"),
        pd.concat([valid_pos, valid_pos], ignore_index=True),
    ):
        with pytest.raises(DeployTargetError, match=TARGET_BUNDLE_INVALID):
            target.export(
                long_only_bundle,
                tmp_path / "bad_rows",
                target_positions=bad_df,
                bundle_dir=valid_bundle_dir,
            )

    # 5. Tampered bundle_dir rejected by verify_strategy_bundle via resolve_verified_bundle
    tampered_bundle_dir = tmp_path / "tampered_bundle"
    write_strategy_bundle(long_only_bundle, tampered_bundle_dir, source_files=sources)
    (tampered_bundle_dir / "models/weights.json").write_text('{"tampered": true}\n', encoding="utf-8")
    with pytest.raises(DeployTargetError, match=TARGET_BUNDLE_INVALID):
        resolve_verified_bundle(long_only_bundle, bundle_dir=tampered_bundle_dir)
    with pytest.raises(DeployTargetError, match=TARGET_BUNDLE_INVALID):
        target.export(
            long_only_bundle,
            tmp_path / "from_tampered_bundle",
            target_positions=valid_pos,
            bundle_dir=tampered_bundle_dir,
        )

    # 6. Artifact tampering, manifest tampering, path traversal, symlink escape, and bundle_hash mismatch
    export_dir = tmp_path / "tamper_export"
    manifest = target.export(
        long_only_bundle,
        export_dir,
        target_positions=valid_pos,
        bundle_dir=valid_bundle_dir,
    )

    # 6a. Other bundle_hash mismatch
    other_bundle, other_sources = _make_bundle(
        tmp_path,
        slot_id="jq_ashare_local",
        frequency="1d",
        allow_short=False,
        benchmark_instrument="000300.XSHG",
        strategy_id="other_strategy",
    )
    other_bundle_dir = tmp_path / "other_bundle"
    write_strategy_bundle(other_bundle, other_bundle_dir, source_files=other_sources)
    mismatch_report = target.verify_alignment(
        other_bundle, export_dir, bundle_dir=other_bundle_dir
    )
    assert mismatch_report.passed is False
    assert mismatch_report.error_code == TARGET_BUNDLE_INVALID

    # 6b. Tamper exported file content -> SHA-256 mismatch
    jsonl_path = export_dir / "target_positions.jsonl"
    orig_jsonl = jsonl_path.read_bytes()
    jsonl_path.write_text('{"tampered": 1}\n', encoding="utf-8")
    with pytest.raises(DeployTargetError, match=TARGET_ARTIFACT_INTEGRITY_FAILED):
        verify_deploy_manifest(export_dir)
    tampered_file_report = target.verify_alignment(
        long_only_bundle, export_dir, bundle_dir=valid_bundle_dir
    )
    assert tampered_file_report.passed is False
    assert tampered_file_report.error_code == TARGET_ARTIFACT_INTEGRITY_FAILED
    jsonl_path.write_bytes(orig_jsonl)

    # 6c. Tamper deploy_manifest.json -> manifest_hash mismatch
    manifest_path = export_dir / DEPLOY_MANIFEST_FILENAME
    orig_manifest_bytes = manifest_path.read_bytes()
    manifest_payload = json.loads(orig_manifest_bytes.decode("utf-8"))
    manifest_payload["strategy_id"] = "tampered_id"
    manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")
    with pytest.raises(DeployTargetError, match=TARGET_ARTIFACT_INTEGRITY_FAILED):
        verify_deploy_manifest(export_dir)
    tampered_manifest_report = target.verify_alignment(
        long_only_bundle, export_dir, bundle_dir=valid_bundle_dir
    )
    assert tampered_manifest_report.passed is False
    assert tampered_manifest_report.error_code == TARGET_ARTIFACT_INTEGRITY_FAILED
    manifest_path.write_bytes(orig_manifest_bytes)

    # 6d. Path traversal rejected at entry construction and in raw JSON
    with pytest.raises(DeployTargetError, match=TARGET_ARTIFACT_INTEGRITY_FAILED):
        DeployArtifactEntry(
            path="../escape.jsonl",
            sha256="a" * 64,
            artifact_type="target_positions_jsonl",
            size_bytes=10,
        )

    # 6e. Symlink escape rejected fail-closed
    outside_file = tmp_path / "outside_secret.jsonl"
    outside_file.write_bytes(orig_jsonl)
    jsonl_path.unlink()
    jsonl_path.symlink_to(outside_file)
    with pytest.raises(DeployTargetError, match=TARGET_ARTIFACT_INTEGRITY_FAILED):
        verify_deploy_manifest(export_dir)
    symlink_report = target.verify_alignment(
        long_only_bundle, export_dir, bundle_dir=valid_bundle_dir
    )
    assert symlink_report.passed is False
    assert symlink_report.error_code == TARGET_ARTIFACT_INTEGRITY_FAILED


def test_in_memory_bundle_cannot_bypass_gate_and_failed_exec_or_missing_files_fail(
    tmp_path: Path,
) -> None:
    target = SignalExportTarget()
    positions = pd.DataFrame(
        [
            {
                "timestamp_utc": "2024-03-01T07:00:00Z",
                "session_id": "2024-03-01",
                "instrument_id": "RB2405.XSGE",
                "target_weight": 0.5,
            }
        ]
    )

    # Failed execution_result.json with valid SHA-256 and valid bundle_hash
    failed_bundle, failed_sources = _make_bundle(
        tmp_path,
        slot_id="cn_futures",
        frequency="1d",
        allow_short=True,
        benchmark_instrument="IF2406.CCFX",
        strategy_id="failed_exec",
        execution_status="failed",
    )
    with pytest.raises(DeployTargetError, match=TARGET_BUNDLE_INVALID):
        target.export(failed_bundle, tmp_path / "out_mem_failed", target_positions=positions)

    # Missing referenced file on disk -> write_strategy_bundle / manual manifest fails gate
    missing_dir = tmp_path / "missing_file_bundle"
    valid_bundle, valid_sources = _make_bundle(
        tmp_path,
        slot_id="cn_futures",
        frequency="1d",
        allow_short=True,
        benchmark_instrument="IF2406.CCFX",
        strategy_id="missing_ref",
    )
    write_strategy_bundle(valid_bundle, missing_dir, source_files=valid_sources)
    (missing_dir / "provenance/execution_result.json").unlink()
    with pytest.raises(DeployTargetError, match=TARGET_BUNDLE_INVALID):
        target.export(valid_bundle, tmp_path / "out_missing_dir", target_positions=positions, bundle_dir=missing_dir)

    # Also write failed execution_result bundle manually and verify directory gate rejects it
    failed_dir = tmp_path / "failed_exec_dir"
    failed_dir.mkdir(parents=True, exist_ok=True)
    for rel, src in failed_sources.items():
        dst = failed_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())
    (failed_dir / "manifest.json").write_text(json.dumps(failed_bundle.to_dict()), encoding="utf-8")
    with pytest.raises(DeployTargetError, match=TARGET_BUNDLE_INVALID):
        target.export(failed_bundle, tmp_path / "out_dir_failed", target_positions=positions, bundle_dir=failed_dir)

    # Raw in-memory bundle without bundle_dir is rejected by verify_alignment too
    good_dir = tmp_path / "good_gate_bundle"
    write_strategy_bundle(valid_bundle, good_dir, source_files=valid_sources)
    good_out = tmp_path / "good_out"
    target.export(valid_bundle, good_out, target_positions=positions, bundle_dir=good_dir)
    unverified_align = target.verify_alignment(valid_bundle, good_out)
    assert unverified_align.passed is False
    assert unverified_align.error_code == TARGET_BUNDLE_INVALID

    # Even a StrategyBundle returned by verify_strategy_bundle() cannot omit bundle_dir via implicit global state
    verified_obj = verify_strategy_bundle(good_dir)
    with pytest.raises(DeployTargetError, match=TARGET_BUNDLE_INVALID):
        target.export(verified_obj, tmp_path / "out_bare_verified", target_positions=positions)
    bare_verified_align = target.verify_alignment(verified_obj, good_out)
    assert bare_verified_align.passed is False
    assert bare_verified_align.error_code == TARGET_BUNDLE_INVALID

    # Explicit StrategyBundleSource carries directory without global state and re-runs S5 gate on every read
    explicit_src = StrategyBundleSource.from_dir(good_dir)
    out_from_source = tmp_path / "out_from_source"
    target.export(explicit_src, out_from_source, target_positions=positions)
    assert target.verify_alignment(explicit_src, out_from_source).passed is True

    # Tampering on disk after constructing StrategyBundleSource is still caught because read re-runs S5 gate
    tamper_after_src_dir = tmp_path / "tamper_after_src"
    write_strategy_bundle(valid_bundle, tamper_after_src_dir, source_files=valid_sources)
    stale_src = StrategyBundleSource.from_dir(tamper_after_src_dir)
    (tamper_after_src_dir / "models/weights.json").write_text('{"tampered": true}\n', encoding="utf-8")
    with pytest.raises(DeployTargetError, match=TARGET_BUNDLE_INVALID):
        target.export(stale_src, tmp_path / "out_stale_src", target_positions=positions)
    stale_align = target.verify_alignment(stale_src, out_from_source)
    assert stale_align.passed is False
    assert stale_align.error_code == TARGET_BUNDLE_INVALID


def test_signal_export_from_verified_bundle_dir_bound_signal_and_failures(tmp_path: Path) -> None:
    target = SignalExportTarget()
    sig_src = tmp_path / "sig_src"
    sig_src.mkdir(parents=True, exist_ok=True)
    sig_df = pd.DataFrame(
        [
            {
                "timestamp_utc": "2026-03-02T07:00:00Z",
                "session_id": "2026-03-02",
                "instrument_id": "BTC-USDT",
                "target_weight": 0.4,
                "signal_score": 1.1,
            },
            {
                "timestamp_utc": "2026-03-03T07:00:00Z",
                "session_id": "2026-03-03",
                "instrument_id": "ETH-USDT",
                "target_weight": -0.3,
                "signal_score": -0.8,
            },
        ]
    )
    sig_parquet = sig_src / "target_positions.parquet"
    sig_df.to_parquet(sig_parquet, index=False)
    sig_ref = BundleArtifactRef(
        path="signals/target_positions.parquet",
        sha256=sha256_file(sig_parquet),
        artifact_type="target_positions_parquet",
        size_bytes=sig_parquet.stat().st_size,
    )
    bundle, sources = _make_bundle(
        tmp_path,
        slot_id="declarative_custom",
        frequency="1d",
        allow_short=True,
        benchmark_instrument=None,
        strategy_id="dir_signal_parquet",
        extra_model_artifacts=((sig_ref, sig_parquet),),
    )
    bdir = tmp_path / "dir_signal_bundle"
    write_strategy_bundle(bundle, bdir, source_files=sources)

    # Export and verify alignment using ONLY verified bundle_dir (omitting target_positions & reference_positions)
    out_dir = tmp_path / "dir_signal_out"
    manifest = target.export(bdir, out_dir)
    assert manifest.metadata["signal_source"] == "bundle_artifact"
    assert manifest.metadata["signal_artifact_path"] == "signals/target_positions.parquet"
    report = target.verify_alignment(bdir, out_dir)
    assert report.passed is True
    assert report.max_abs_diff == 0.0
    assert report.metrics["reference_sources"] == ("bundle_bound",)
    assert report.metrics["verification_levels"]["L3"]["status"] == "executed_passed"
    both = target.verify_alignment(bdir, out_dir, reference_positions=sig_df)
    assert both.passed
    assert both.metrics["reference_sources"] == ("external_explicit", "bundle_bound")
    assert report.metrics["provenance"]["original_target_positions"] == {
        "source": "bundle_artifact", "path": sig_ref.path, "sha256": sig_ref.sha256,
    }

    # An explicit reference matching the export cannot override the bound signal.
    conflicting_positions = sig_df.assign(target_weight=[0.5, -0.3])
    conflicting_out = tmp_path / "conflicting_positions"
    target.export(bdir, conflicting_out, target_positions=conflicting_positions, formats=("jsonl",))
    r = target.verify_alignment(bdir, conflicting_out)
    assert not r.passed and r.error_code == TARGET_ALIGNMENT_MISMATCH
    assert r.metrics["reference_sources"] == ("bundle_bound",)
    assert r.metrics["verification_levels"]["L3"]["status"] == "executed_failed"
    conflict = target.verify_alignment(bdir, conflicting_out, reference_positions=conflicting_positions)
    assert not conflict.passed
    assert "reference conflict" in conflict.checks[-1].reason.lower()
    assert "BTC-USDT" in conflict.checks[-1].reason and "2026-03-02" in conflict.checks[-1].reason
    assert conflict.metrics["reference_sources"] == ("external_explicit", "bundle_bound")
    assert conflict.metrics["verification_levels"]["L3"]["status"] == "executed_failed"

    # Also test JSONL bound signal artifact
    sig_jsonl = sig_src / "target_positions.jsonl"
    sig_jsonl.write_text(
        "\n".join(json.dumps(row) for row in sig_df.to_dict(orient="records")) + "\n",
        encoding="utf-8",
    )
    jsonl_ref = BundleArtifactRef(
        path="signals/target_positions.jsonl",
        sha256=sha256_file(sig_jsonl),
        artifact_type="target_positions_jsonl",
        size_bytes=sig_jsonl.stat().st_size,
    )
    j_bundle, j_sources = _make_bundle(
        tmp_path,
        slot_id="declarative_custom",
        frequency="1d",
        allow_short=True,
        benchmark_instrument=None,
        strategy_id="dir_signal_jsonl",
        extra_model_artifacts=((jsonl_ref, sig_jsonl),),
    )
    j_bdir = tmp_path / "dir_signal_jsonl_bundle"
    write_strategy_bundle(j_bundle, j_bdir, source_files=j_sources)
    j_out = tmp_path / "dir_signal_jsonl_out"
    j_source = StrategyBundleSource.from_dir(j_bdir)
    target.export(j_source, j_out)
    assert target.verify_alignment(j_source, j_out).passed is True

    # Failure 1: Tampered bound signal file -> TARGET_BUNDLE_INVALID
    (bdir / "signals/target_positions.parquet").write_bytes(b"corrupted-not-parquet")
    tampered = target.verify_alignment(bdir, out_dir)
    assert not tampered.passed and tampered.error_code == TARGET_BUNDLE_INVALID
    assert tampered.metrics["verification_levels"]["L1"]["status"] == "executed_failed"
    assert tampered.metrics["verification_levels"]["L3"]["status"] == "not_executed"
    with pytest.raises(DeployTargetError, match=TARGET_BUNDLE_INVALID):
        target.export(bdir, tmp_path / "tampered_dir_signal_out")

    # Failure 2: Corrupted signal content with matching SHA-256 -> TARGET_ARTIFACT_INTEGRITY_FAILED
    bad_sig = sig_src / "bad.parquet"
    bad_sig.write_bytes(b"not-a-valid-parquet-payload")
    bad_sig_ref = BundleArtifactRef(
        path="signals/target_positions.parquet",
        sha256=sha256_file(bad_sig),
        artifact_type="target_positions_parquet",
        size_bytes=bad_sig.stat().st_size,
    )
    bad_bundle, bad_sources = _make_bundle(
        tmp_path,
        slot_id="declarative_custom",
        frequency="1d",
        allow_short=True,
        benchmark_instrument=None,
        strategy_id="bad_dir_signal_content",
        extra_model_artifacts=((bad_sig_ref, bad_sig),),
    )
    bad_bdir = tmp_path / "bad_sig_content_bundle"
    write_strategy_bundle(bad_bundle, bad_bdir, source_files=bad_sources)
    with pytest.raises(DeployTargetError, match=TARGET_ARTIFACT_INTEGRITY_FAILED):
        target.export(bad_bdir, tmp_path / "bad_sig_content_out")

    # Failure 3: Ambiguous multiple signal artifacts -> TARGET_BUNDLE_INVALID
    amb_bundle, amb_sources = _make_bundle(
        tmp_path,
        slot_id="declarative_custom",
        frequency="1d",
        allow_short=True,
        benchmark_instrument=None,
        strategy_id="ambiguous_dir_signals",
        extra_model_artifacts=((sig_ref, sig_parquet), (jsonl_ref, sig_jsonl)),
    )
    amb_bdir = tmp_path / "ambiguous_sig_bundle"
    write_strategy_bundle(amb_bundle, amb_bdir, source_files=amb_sources)
    with pytest.raises(DeployTargetError, match=TARGET_BUNDLE_INVALID):
        target.export(amb_bdir, tmp_path / "ambiguous_sig_out")

    # Failure 4: Verified bundle_dir with no bound signal artifact and no target_positions -> TARGET_SIGNAL_SOURCE_MISSING
    no_sig_bundle, no_sig_sources = _make_bundle(
        tmp_path,
        slot_id="declarative_custom",
        frequency="1d",
        allow_short=True,
        benchmark_instrument=None,
        strategy_id="no_dir_signal",
    )
    no_sig_bdir = tmp_path / "no_sig_bundle"
    write_strategy_bundle(no_sig_bundle, no_sig_bdir, source_files=no_sig_sources)
    with pytest.raises(DeployTargetError, match=TARGET_SIGNAL_SOURCE_MISSING):
        target.export(no_sig_bdir, tmp_path / "no_sig_out")


def test_rebalance_config_preflight_validation_and_cross_market_support(tmp_path: Path) -> None:
    target = SignalExportTarget()
    base_bundle, _ = _make_bundle(
        tmp_path,
        slot_id="declarative_custom",
        frequency="1d",
        allow_short=True,
        benchmark_instrument=None,
        strategy_id="rebal_checks",
    )

    # Combined invalid fields from review: invalid rebalance_freq, mismatched selection_mode/top_k/top_pct, nth_trading_day=0, skip_months=[13]
    invalid_cfg = {
        "rebalance_freq": "not_a_frequency",
        "rebalance_schedule": "weekly",
        "holding_period": 5,
        "nth_trading_day": 0,
        "selection_mode": "top_pct",
        "top_k": 5,
        "skip_months": [13],
    }
    bad_bundle = replace(base_bundle, rebalance_config=invalid_cfg, bundle_hash="")
    bad_report = target.check_compatibility(bad_bundle)
    assert bad_report.compatible is False
    bad_fields = {issue.field for issue in bad_report.issues}
    assert all(issue.code == TARGET_BUNDLE_INVALID for issue in bad_report.issues)
    assert {
        "rebalance_config.rebalance_freq",
        "rebalance_config.nth_trading_day",
        "rebalance_config.top_pct",
        "rebalance_config.top_k",
        "rebalance_config.skip_months",
    }.issubset(bad_fields)

    # Additional invalid edge cases: top_k mode with top_pct set, invalid selection_mode, holding_period=0, bad schedule
    for extra_bad in (
        {"rebalance_freq": "weekly", "selection_mode": "top_k", "top_k": 5, "top_pct": 0.2},
        {"rebalance_freq": "weekly", "selection_mode": "unknown_mode", "top_k": 5},
        {"rebalance_freq": "weekly", "rebalance_schedule": "bogus", "selection_mode": "top_k", "top_k": 5},
        {"rebalance_freq": "weekly", "holding_period": 0, "selection_mode": "top_k", "top_k": 5},
    ):
        rep = target.check_compatibility(replace(base_bundle, rebalance_config=extra_bad, bundle_hash=""))
        assert rep.compatible is False
        assert all(issue.code == TARGET_BUNDLE_INVALID for issue in rep.issues)

    # Valid S5 and cross-market configs must pass
    for valid_cfg in (
        {
            "rebalance_freq": "weekly",
            "rebalance_schedule": "weekly",
            "holding_period": 5,
            "nth_trading_day": 3,
            "selection_mode": "top_k",
            "top_k": 5,
            "top_pct": None,
            "skip_months": ["01-16:02-05", 12],
            "synthesis_name": "ws",
            "trial_id": "t1",
        },
        {
            "rebalance_freq": "1h",
            "holding_period": 1,
            "nth_trading_day": 1,
            "selection_mode": "top_pct",
            "top_pct": 0.25,
            "top_k": None,
            "skip_months": [],
        },
        {
            "rebalance_freq": "monthly",
            "rebalance_schedule": "quarterly",
            "top_k": 10,
        },
    ):
        ok_rep = target.check_compatibility(replace(base_bundle, rebalance_config=valid_cfg, bundle_hash=""))
        assert ok_rep.compatible is True, ok_rep.issues


def test_failed_reexport_preserves_prior_publication_and_uses_exclusive_staging(
    tmp_path: Path,
) -> None:
    target = SignalExportTarget()
    bundle, sources = _make_bundle(
        tmp_path,
        slot_id="cn_futures",
        frequency="1d",
        allow_short=True,
        benchmark_instrument="IF2406.CCFX",
        strategy_id="reexport_safety",
    )
    bdir = tmp_path / "reexport_bundle"
    write_strategy_bundle(bundle, bdir, source_files=sources)

    out_dir = tmp_path / "reexport_out"
    pos_v1 = [
        {
            "timestamp_utc": "2024-03-01T07:00:00Z",
            "session_id": "2024-03-01",
            "instrument_id": "IF2406.CCFX",
            "target_weight": 0.2,
        }
    ]
    pos_v2 = [
        {
            "timestamp_utc": "2024-03-01T07:00:00Z",
            "session_id": "2024-03-01",
            "instrument_id": "IF2406.CCFX",
            "target_weight": 0.5,
        }
    ]

    manifest_v1 = target.export(bdir, out_dir, target_positions=pos_v1)
    assert target.verify_alignment(bdir, out_dir, reference_positions=pos_v1).passed is True
    v1_snapshot = {
        name: (out_dir / name).read_bytes()
        for name in (
            "target_positions.parquet",
            "target_positions.jsonl",
            "trade_orders.jsonl",
            DEPLOY_MANIFEST_FILENAME,
        )
    }

    # Plant fixed-name temp symlinks to verify exclusive temp staging does not follow/reuse them
    decoy_target = tmp_path / "decoy_secret.txt"
    decoy_target.write_text("do-not-overwrite", encoding="utf-8")
    (out_dir / f".{DEPLOY_MANIFEST_FILENAME}.tmp").symlink_to(decoy_target)
    (out_dir / ".target_positions.parquet.tmp").symlink_to(decoy_target)

    # Failed re-export with invalid created_at_utc must not corrupt v1 artifacts or manifest
    with pytest.raises(DeployTargetError, match=TARGET_ARTIFACT_INTEGRITY_FAILED):
        target.export(
            bdir,
            out_dir,
            target_positions=pos_v2,
            created_at_utc="not-a-utc-timestamp",
        )

    for name, expected_bytes in v1_snapshot.items():
        assert (out_dir / name).read_bytes() == expected_bytes
    assert decoy_target.read_text(encoding="utf-8") == "do-not-overwrite"
    still_ok = target.verify_alignment(bdir, out_dir, reference_positions=pos_v1)
    assert still_ok.passed is True
    assert verify_deploy_manifest(out_dir).manifest_hash == manifest_v1.manifest_hash

    # Valid re-export updates cleanly
    manifest_v2 = target.export(bdir, out_dir, target_positions=pos_v2, created_at_utc="2026-11-23T01:00:00Z")
    assert manifest_v2.manifest_hash != manifest_v1.manifest_hash
    assert decoy_target.read_text(encoding="utf-8") == "do-not-overwrite"
    assert target.verify_alignment(bdir, out_dir, reference_positions=pos_v2).passed is True


def _resign_manifest_dir(
    out_dir: Path,
    *,
    bundle: StrategyBundle,
    artifacts: tuple[DeployArtifactEntry, ...],
    metadata: dict,
) -> DeployArtifactManifest:
    """Helper for tests constructing SHA-valid synthetic manifests to test verifier edge cases."""
    provenance = metadata.get("provenance")
    if provenance and metadata.get("signal_source") == "explicit_target_positions":
        original = provenance["original_target_positions"]
        for entry in artifacts:
            if entry.path == original.get("path"):
                metadata = {
                    **metadata, "provenance": {
                        **provenance, "original_target_positions": {**original, "sha256": entry.sha256},
                    },
                }
                break
    manifest = DeployArtifactManifest(
        target_id="signal_export",
        strategy_id=bundle.strategy_id,
        bundle_hash=bundle.bundle_hash,
        slot_id=bundle.slot_id,
        frequency=bundle.frequency,
        created_at_utc="2026-11-23T00:00:00Z",
        artifacts=artifacts,
        metadata=metadata,
    )
    write_deploy_manifest(manifest, out_dir)
    return manifest


def test_verifier_rejects_incomplete_contradictory_and_malformed_artifacts_without_raw_exceptions(
    tmp_path: Path,
) -> None:
    target = SignalExportTarget()
    bundle, sources = _make_bundle(
        tmp_path,
        slot_id="cn_futures",
        frequency="1d",
        allow_short=True,
        benchmark_instrument="IF2406.CCFX",
        strategy_id="verifier_edge",
    )
    bdir = tmp_path / "verifier_bundle"
    write_strategy_bundle(bundle, bdir, source_files=sources)

    positions = [
        {
            "timestamp_utc": "2024-03-01T07:00:00Z",
            "session_id": "2024-03-01",
            "instrument_id": "IF2406.CCFX",
            "target_weight": 0.4,
        },
        {
            "timestamp_utc": "2024-03-01T07:00:00Z",
            "session_id": "2024-03-01",
            "instrument_id": "RB2405.XSGE",
            "target_weight": 0.6,
        },
    ]

    # 1. Manifest declares formats=['parquet', 'jsonl'] but lists only parquet artifact
    incomplete_dir = tmp_path / "incomplete_formats"
    base_manifest = target.export(bdir, incomplete_dir, target_positions=positions)
    only_parquet_and_orders = tuple(
        entry for entry in base_manifest.artifacts if entry.artifact_type != "target_positions_jsonl"
    )
    _resign_manifest_dir(
        incomplete_dir,
        bundle=bundle,
        artifacts=only_parquet_and_orders,
        metadata=dict(base_manifest.metadata),
    )
    rep_incomplete = target.verify_alignment(bdir, incomplete_dir)
    assert rep_incomplete.passed is False
    assert rep_incomplete.error_code == TARGET_ARTIFACT_INTEGRITY_FAILED

    # 2. Duplicate artifact_type in manifest
    dup_type_dir = tmp_path / "dup_type"
    target.export(bdir, dup_type_dir, target_positions=positions, formats=("parquet",))
    parquet_copy = dup_type_dir / "target_positions_copy.parquet"
    parquet_copy.write_bytes((dup_type_dir / "target_positions.parquet").read_bytes())
    dup_artifacts = (
        DeployArtifactEntry(
            path="target_positions.parquet",
            sha256=sha256_file(dup_type_dir / "target_positions.parquet"),
            artifact_type="target_positions_parquet",
            size_bytes=(dup_type_dir / "target_positions.parquet").stat().st_size,
        ),
        DeployArtifactEntry(
            path="target_positions_copy.parquet",
            sha256=sha256_file(parquet_copy),
            artifact_type="target_positions_parquet",
            size_bytes=parquet_copy.stat().st_size,
        ),
        DeployArtifactEntry(
            path="trade_orders.jsonl",
            sha256=sha256_file(dup_type_dir / "trade_orders.jsonl"),
            artifact_type="trade_orders_jsonl",
            size_bytes=(dup_type_dir / "trade_orders.jsonl").stat().st_size,
        ),
    )
    _resign_manifest_dir(
        dup_type_dir,
        bundle=bundle,
        artifacts=dup_artifacts,
        metadata={**dict(base_manifest.metadata), "formats": ["parquet"]},
    )
    rep_dup_type = target.verify_alignment(bdir, dup_type_dir)
    assert rep_dup_type.passed is False
    assert rep_dup_type.error_code == TARGET_ARTIFACT_INTEGRITY_FAILED

    # 3. Single-format SHA-valid artifacts with conflicting session_id at the same timestamp_utc
    conflict_dir = tmp_path / "session_conflict"
    m_single = target.export(bdir, conflict_dir, target_positions=positions, formats=("jsonl",))
    jsonl_lines = [
        json.loads(line)
        for line in (conflict_dir / "target_positions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    jsonl_lines[1]["session_id"] = "2024-03-01-OTHER"
    (conflict_dir / "target_positions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in jsonl_lines) + "\n",
        encoding="utf-8",
    )
    _resign_manifest_dir(
        conflict_dir,
        bundle=bundle,
        artifacts=(
            DeployArtifactEntry(
                path="target_positions.jsonl",
                sha256=sha256_file(conflict_dir / "target_positions.jsonl"),
                artifact_type="target_positions_jsonl",
                size_bytes=(conflict_dir / "target_positions.jsonl").stat().st_size,
            ),
            DeployArtifactEntry(
                path="trade_orders.jsonl",
                sha256=sha256_file(conflict_dir / "trade_orders.jsonl"),
                artifact_type="trade_orders_jsonl",
                size_bytes=(conflict_dir / "trade_orders.jsonl").stat().st_size,
            ),
        ),
        metadata=dict(m_single.metadata),
    )
    rep_conflict = target.verify_alignment(bdir, conflict_dir)
    assert rep_conflict.passed is False
    assert rep_conflict.error_code == TARGET_ALIGNMENT_MISMATCH

    # 4. Null weight in initial_positions -> returns failed AlignmentReport (no TypeError)
    null_init_dir = tmp_path / "null_initial_positions"
    m_init = target.export(bdir, null_init_dir, target_positions=positions, formats=("jsonl",))
    _resign_manifest_dir(
        null_init_dir,
        bundle=bundle,
        artifacts=m_init.artifacts,
        metadata={**dict(m_init.metadata), "initial_positions": {"IF2406.CCFX": None}},
    )
    rep_null_init = target.verify_alignment(bdir, null_init_dir)
    assert rep_null_init.passed is False
    assert rep_null_init.error_code == TARGET_ARTIFACT_INTEGRITY_FAILED

    _resign_manifest_dir(
        null_init_dir,
        bundle=bundle,
        artifacts=m_init.artifacts,
        metadata={**dict(m_init.metadata), "initial_positions": ["bad"]},
    )
    rep_list_init = target.verify_alignment(bdir, null_init_dir)
    assert rep_list_init.passed is False
    assert rep_list_init.error_code == TARGET_ARTIFACT_INTEGRITY_FAILED

    # 5. Corrupt Parquet bytes with valid SHA-256 -> returns failed AlignmentReport (no ArrowInvalid/OSError)
    bad_pq_dir = tmp_path / "corrupt_parquet"
    m_pq = target.export(bdir, bad_pq_dir, target_positions=positions, formats=("parquet",))
    (bad_pq_dir / "target_positions.parquet").write_bytes(b"corrupt-parquet-bytes")
    _resign_manifest_dir(
        bad_pq_dir,
        bundle=bundle,
        artifacts=(
            DeployArtifactEntry(
                path="target_positions.parquet",
                sha256=sha256_file(bad_pq_dir / "target_positions.parquet"),
                artifact_type="target_positions_parquet",
                size_bytes=(bad_pq_dir / "target_positions.parquet").stat().st_size,
            ),
            DeployArtifactEntry(
                path="trade_orders.jsonl",
                sha256=sha256_file(bad_pq_dir / "trade_orders.jsonl"),
                artifact_type="trade_orders_jsonl",
                size_bytes=(bad_pq_dir / "trade_orders.jsonl").stat().st_size,
            ),
        ),
        metadata=dict(m_pq.metadata),
    )
    rep_bad_pq = target.verify_alignment(bdir, bad_pq_dir)
    assert rep_bad_pq.passed is False
    assert rep_bad_pq.error_code == TARGET_ARTIFACT_INTEGRITY_FAILED

    # 6. Malformed order field types (target_weight=null) with valid SHA-256 -> returns failed AlignmentReport
    bad_order_dir = tmp_path / "bad_order_field"
    m_ord = target.export(bdir, bad_order_dir, target_positions=positions, formats=("jsonl",))
    ord_lines = [
        json.loads(line)
        for line in (bad_order_dir / "trade_orders.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    ord_lines[0]["target_weight"] = None
    (bad_order_dir / "trade_orders.jsonl").write_text(
        "\n".join(json.dumps(r) for r in ord_lines) + "\n",
        encoding="utf-8",
    )
    _resign_manifest_dir(
        bad_order_dir,
        bundle=bundle,
        artifacts=(
            DeployArtifactEntry(
                path="target_positions.jsonl",
                sha256=sha256_file(bad_order_dir / "target_positions.jsonl"),
                artifact_type="target_positions_jsonl",
                size_bytes=(bad_order_dir / "target_positions.jsonl").stat().st_size,
            ),
            DeployArtifactEntry(
                path="trade_orders.jsonl",
                sha256=sha256_file(bad_order_dir / "trade_orders.jsonl"),
                artifact_type="trade_orders_jsonl",
                size_bytes=(bad_order_dir / "trade_orders.jsonl").stat().st_size,
            ),
        ),
        metadata=dict(m_ord.metadata),
    )
    rep_bad_ord = target.verify_alignment(bdir, bad_order_dir)
    assert rep_bad_ord.passed is False
    assert rep_bad_ord.error_code == TARGET_ALIGNMENT_MISMATCH


def test_review_regressions_concurrent_reexport_overlap_signal_selection_overflow_and_duplicate_formats(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = SignalExportTarget()
    bundle, sources = _make_bundle(
        tmp_path,
        slot_id="cn_futures",
        frequency="1d",
        allow_short=True,
        benchmark_instrument="IF2406.CCFX",
        strategy_id="review_round2_regressions",
    )
    bdir = tmp_path / "reg_bundle"
    write_strategy_bundle(bundle, bdir, source_files=sources)

    # 1a. Concurrent / interleaved re-export is exclusively rejected before modifying published files
    out_dir = tmp_path / "concurrent_out"
    pos_01 = [
        {
            "timestamp_utc": "2024-03-01T07:00:00Z",
            "session_id": "2024-03-01",
            "instrument_id": "IF2406.CCFX",
            "target_weight": 0.1,
        }
    ]
    pos_02 = [
        {
            "timestamp_utc": "2024-03-01T07:00:00Z",
            "session_id": "2024-03-01",
            "instrument_id": "IF2406.CCFX",
            "target_weight": 0.2,
        }
    ]
    pos_05 = [
        {
            "timestamp_utc": "2024-03-01T07:00:00Z",
            "session_id": "2024-03-01",
            "instrument_id": "IF2406.CCFX",
            "target_weight": 0.5,
        }
    ]
    target.export(bdir, out_dir, target_positions=pos_01)
    real_replace = os.replace
    interleaved_errors: list[str] = []
    triggered = {"done": False}

    def _interleaving_replace(
        src: str | os.PathLike[str], dst: str | os.PathLike[str], **kwargs: Any
    ) -> None:
        real_replace(src, dst, **kwargs)
        if not triggered["done"] and Path(dst).name == "target_positions.parquet":
            triggered["done"] = True
            try:
                target.export(bdir, out_dir, target_positions=pos_05)
            except DeployTargetError as exc:
                interleaved_errors.append(exc.code)

    with monkeypatch.context() as mctx:
        mctx.setattr("targets.signal_export.exporter.os.replace", _interleaving_replace)
        manifest_02 = target.export(bdir, out_dir, target_positions=pos_02)

    assert triggered["done"] is True
    assert interleaved_errors == [TARGET_ARTIFACT_INTEGRITY_FAILED]
    assert verify_deploy_manifest(out_dir).manifest_hash == manifest_02.manifest_hash
    assert target.verify_alignment(bdir, out_dir, reference_positions=pos_02).passed is True

    # 1b. Failure during final verify_deploy_manifest(root) rolls back completely (including removing newly added format files)
    single_out = tmp_path / "rollback_single_out"
    m_v1 = target.export(bdir, single_out, target_positions=pos_01, formats=("jsonl",))
    v1_jsonl_bytes = (single_out / "target_positions.jsonl").read_bytes()
    v1_orders_bytes = (single_out / "trade_orders.jsonl").read_bytes()
    v1_manifest_bytes = (single_out / DEPLOY_MANIFEST_FILENAME).read_bytes()

    real_verify_manifest = verify_deploy_manifest
    call_count = {"n": 0}

    def _fail_final_root_verify(artifact, *, output_dir=None):  # type: ignore[no-untyped-def]
        call_count["n"] += 1
        # exporter calls write_deploy_manifest (which calls verify_deploy_manifest on stage_dir) first,
        # then calls verify_deploy_manifest(root) directly inside publish rollback block.
        if Path(artifact).resolve() == single_out.resolve():
            raise DeployTargetError("injected final verification failure", code=TARGET_ARTIFACT_INTEGRITY_FAILED)
        return real_verify_manifest(artifact, output_dir=output_dir)

    with monkeypatch.context() as mctx:
        mctx.setattr("targets.signal_export.exporter.verify_deploy_manifest", _fail_final_root_verify)
        with pytest.raises(DeployTargetError, match="injected final verification failure"):
            target.export(bdir, single_out, target_positions=pos_05, formats=("parquet", "jsonl"))

    assert not (single_out / "target_positions.parquet").exists()
    assert (single_out / "target_positions.jsonl").read_bytes() == v1_jsonl_bytes
    assert (single_out / "trade_orders.jsonl").read_bytes() == v1_orders_bytes
    assert (single_out / DEPLOY_MANIFEST_FILENAME).read_bytes() == v1_manifest_bytes
    assert verify_deploy_manifest(single_out).manifest_hash == m_v1.manifest_hash
    assert target.verify_alignment(bdir, single_out, reference_positions=pos_01).passed is True

    # 2. Output directory overlapping input StrategyBundle manifest or referenced files is rejected without mutating bundle
    sig_root_file = tmp_path / "root_signal.jsonl"
    sig_root_file.write_text(
        json.dumps(
            {
                "timestamp_utc": "2024-03-01T07:00:00Z",
                "session_id": "2024-03-01",
                "instrument_id": "IF2406.CCFX",
                "target_weight": 0.3,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    root_sig_ref = BundleArtifactRef(
        path="target_positions.jsonl",
        sha256=sha256_file(sig_root_file),
        artifact_type="target_positions_jsonl",
        size_bytes=sig_root_file.stat().st_size,
    )
    overlap_bundle, overlap_sources = _make_bundle(
        tmp_path,
        slot_id="cn_futures",
        frequency="1d",
        allow_short=True,
        benchmark_instrument="IF2406.CCFX",
        strategy_id="overlap_root",
        extra_model_artifacts=((root_sig_ref, sig_root_file),),
    )
    overlap_bdir = tmp_path / "overlap_bundle"
    write_strategy_bundle(overlap_bundle, overlap_bdir, source_files=overlap_sources)
    orig_sig_sha = sha256_file(overlap_bdir / "target_positions.jsonl")

    with pytest.raises(DeployTargetError, match=TARGET_ARTIFACT_INTEGRITY_FAILED):
        target.export(overlap_bdir, overlap_bdir, target_positions=pos_05)
    assert sha256_file(overlap_bdir / "target_positions.jsonl") == orig_sig_sha
    assert verify_strategy_bundle(overlap_bdir).bundle_hash == overlap_bundle.bundle_hash

    # Also test subdirectory collision when output_dir == bundle_dir / "signals"
    sub_pq = tmp_path / "sub_sig.parquet"
    pd.DataFrame(pos_01).to_parquet(sub_pq, index=False)
    sub_pq_ref = BundleArtifactRef(
        path="signals/target_positions.parquet",
        sha256=sha256_file(sub_pq),
        artifact_type="target_positions_parquet",
        size_bytes=sub_pq.stat().st_size,
    )
    sub_bundle, sub_sources = _make_bundle(
        tmp_path,
        slot_id="cn_futures",
        frequency="1d",
        allow_short=True,
        benchmark_instrument="IF2406.CCFX",
        strategy_id="overlap_sub",
        extra_model_artifacts=((sub_pq_ref, sub_pq),),
    )
    sub_bdir = tmp_path / "overlap_sub_bundle"
    write_strategy_bundle(sub_bundle, sub_bdir, source_files=sub_sources)
    with pytest.raises(DeployTargetError, match=TARGET_ARTIFACT_INTEGRITY_FAILED):
        target.export(sub_bdir, sub_bdir / "signals", target_positions=pos_05, formats=("jsonl",))
    assert verify_strategy_bundle(sub_bdir).bundle_hash == sub_bundle.bundle_hash

    # 3. Explicit export verification fails when its bound reference cannot be decoded.
    bad_bound_sig = tmp_path / "unparseable_signal.parquet"
    bad_bound_sig.write_bytes(b"corrupt-parquet-bytes-matching-sha")
    bad_bound_ref = BundleArtifactRef(
        path="signals/target_positions.parquet",
        sha256=sha256_file(bad_bound_sig),
        artifact_type="target_positions_parquet",
        size_bytes=bad_bound_sig.stat().st_size,
    )
    unparseable_bundle, unparseable_sources = _make_bundle(
        tmp_path,
        slot_id="cn_futures",
        frequency="1d",
        allow_short=True,
        benchmark_instrument="IF2406.CCFX",
        strategy_id="unused_bad_bundle_sig",
        extra_model_artifacts=((bad_bound_ref, bad_bound_sig),),
    )
    unparseable_bdir = tmp_path / "unused_bad_sig_bundle"
    write_strategy_bundle(unparseable_bundle, unparseable_bdir, source_files=unparseable_sources)
    explicit_out = tmp_path / "explicit_over_bad_bundle_sig"
    explicit_manifest = target.export(unparseable_bdir, explicit_out, target_positions=pos_02)
    assert explicit_manifest.metadata["signal_source"] == "explicit_target_positions"
    explicit_report = target.verify_alignment(unparseable_bdir, explicit_out)
    assert not explicit_report.passed
    assert explicit_report.metrics["verification_levels"]["L3"]["status"] == "executed_failed"

    # 4. Huge ints exceeding float range in top_pct and manifest initial_positions return reports (no OverflowError)
    huge_int = 10**400
    huge_pct_bundle = replace(
        bundle,
        rebalance_config={"rebalance_freq": "weekly", "selection_mode": "top_pct", "top_pct": huge_int},
        bundle_hash="",
    )
    huge_pct_report = target.check_compatibility(huge_pct_bundle)
    assert huge_pct_report.compatible is False
    assert huge_pct_report.issues[0].code == TARGET_BUNDLE_INVALID

    overflow_init_dir = tmp_path / "overflow_init_positions"
    m_ovf = target.export(bdir, overflow_init_dir, target_positions=pos_01, formats=("jsonl",))
    _resign_manifest_dir(
        overflow_init_dir,
        bundle=bundle,
        artifacts=m_ovf.artifacts,
        metadata={**dict(m_ovf.metadata), "initial_positions": {"IF2406.CCFX": huge_int}},
    )
    rep_ovf_init = target.verify_alignment(bdir, overflow_init_dir)
    assert rep_ovf_init.passed is False
    assert rep_ovf_init.error_code == TARGET_ARTIFACT_INTEGRITY_FAILED

    # 5. Duplicate declared formats rejected in both export and verify_alignment
    with pytest.raises(DeployTargetError, match=TARGET_BUNDLE_INVALID):
        target.export(bdir, tmp_path / "dup_fmt_export", target_positions=pos_01, formats=("jsonl", "jsonl"))

    dup_fmt_dir = tmp_path / "dup_fmt_verify"
    m_dup_fmt = target.export(bdir, dup_fmt_dir, target_positions=pos_01, formats=("jsonl",))
    _resign_manifest_dir(
        dup_fmt_dir,
        bundle=bundle,
        artifacts=m_dup_fmt.artifacts,
        metadata={**dict(m_dup_fmt.metadata), "formats": ["jsonl", "jsonl"]},
    )
    rep_dup_fmt = target.verify_alignment(bdir, dup_fmt_dir)
    assert rep_dup_fmt.passed is False
    assert rep_dup_fmt.error_code == TARGET_ARTIFACT_INTEGRITY_FAILED


def test_review_regressions_managed_dir_conflict_position_overflow_and_signal_source_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = SignalExportTarget()
    bundle, sources = _make_bundle(
        tmp_path,
        slot_id="cn_futures",
        frequency="1d",
        allow_short=True,
        benchmark_instrument="IF2406.CCFX",
        strategy_id="review_round3_regressions",
    )
    bdir = tmp_path / "r3_bundle"
    write_strategy_bundle(bundle, bdir, source_files=sources)

    pos_01 = [
        {
            "timestamp_utc": "2024-03-01T07:00:00Z",
            "session_id": "2024-03-01",
            "instrument_id": "IF2406.CCFX",
            "target_weight": 0.1,
        }
    ]
    pos_02 = [
        {
            "timestamp_utc": "2024-03-01T07:00:00Z",
            "session_id": "2024-03-01",
            "instrument_id": "IF2406.CCFX",
            "target_weight": 0.2,
        }
    ]

    # 1a. Pre-existing directory occupying a managed filename (e.g., target_positions.parquet)
    #     is rejected before publishing, preserves the original directory, and leaves no valid manifest.
    dir_occupied_out = tmp_path / "dir_occupied_out"
    blocking_dir = dir_occupied_out / "target_positions.parquet"
    blocking_dir.mkdir(parents=True)
    sentinel_file = blocking_dir / "keep.txt"
    sentinel_file.write_text("keep-me", encoding="utf-8")

    with pytest.raises(DeployTargetError, match=TARGET_ARTIFACT_INTEGRITY_FAILED):
        target.export(bdir, dir_occupied_out, target_positions=pos_01, formats=("jsonl",))

    assert blocking_dir.is_dir()
    assert sentinel_file.read_text(encoding="utf-8") == "keep-me"
    assert not (dir_occupied_out / "target_positions.jsonl").exists()
    assert not (dir_occupied_out / "trade_orders.jsonl").exists()
    assert not (dir_occupied_out / DEPLOY_MANIFEST_FILENAME).exists()
    with pytest.raises(DeployTargetError, match=TARGET_ARTIFACT_INTEGRITY_FAILED):
        verify_deploy_manifest(dir_occupied_out)

    # 1b. Mid-publish failure rolls back only paths modified by the failed export and keeps prior state intact.
    partial_out = tmp_path / "partial_publish_out"
    m_prior = target.export(bdir, partial_out, target_positions=pos_01, formats=("jsonl",))
    prior_jsonl = (partial_out / "target_positions.jsonl").read_bytes()
    prior_orders = (partial_out / "trade_orders.jsonl").read_bytes()
    prior_manifest = (partial_out / DEPLOY_MANIFEST_FILENAME).read_bytes()

    real_replace = os.replace

    def _fail_on_orders_replace(
        src: str | os.PathLike[str], dst: str | os.PathLike[str], **kwargs: Any
    ) -> None:
        if Path(dst).name == "trade_orders.jsonl":
            raise OSError("injected mid-publish replace failure")
        real_replace(src, dst, **kwargs)

    with monkeypatch.context() as mctx:
        mctx.setattr("targets.signal_export.exporter.os.replace", _fail_on_orders_replace)
        with pytest.raises(DeployTargetError, match=TARGET_ARTIFACT_INTEGRITY_FAILED):
            target.export(bdir, partial_out, target_positions=pos_02, formats=("parquet", "jsonl"))

    assert not (partial_out / "target_positions.parquet").exists()
    assert (partial_out / "target_positions.jsonl").read_bytes() == prior_jsonl
    assert (partial_out / "trade_orders.jsonl").read_bytes() == prior_orders
    assert (partial_out / DEPLOY_MANIFEST_FILENAME).read_bytes() == prior_manifest
    assert verify_deploy_manifest(partial_out).manifest_hash == m_prior.manifest_hash

    # 2a. Record with target_weight=10**400 triggers stable DeployTargetError / AlignmentReport (no OverflowError).
    overflow_records = [
        {
            "timestamp_utc": "2024-03-01T07:00:00Z",
            "session_id": "2024-03-01",
            "instrument_id": "IF2406.CCFX",
            "target_weight": 10**400,
        }
    ]
    with pytest.raises(DeployTargetError, match=TARGET_BUNDLE_INVALID):
        target.export(bdir, tmp_path / "overflow_record_export", target_positions=overflow_records)

    valid_out = tmp_path / "valid_for_overflow_ref"
    target.export(bdir, valid_out, target_positions=pos_01)
    rep_overflow_ref = target.verify_alignment(bdir, valid_out, reference_positions=overflow_records)
    assert rep_overflow_ref.passed is False
    assert rep_overflow_ref.error_code == TARGET_ALIGNMENT_MISMATCH

    # 2b. Extreme finite positions (1e308 vs -1e308) producing inf diff return TARGET_ALIGNMENT_MISMATCH report.
    pos_max = [
        {
            "timestamp_utc": "2024-03-01T07:00:00Z",
            "session_id": "2024-03-01",
            "instrument_id": "IF2406.CCFX",
            "target_weight": 1e308,
        }
    ]
    pos_min = [
        {
            "timestamp_utc": "2024-03-01T07:00:00Z",
            "session_id": "2024-03-01",
            "instrument_id": "IF2406.CCFX",
            "target_weight": -1e308,
        }
    ]
    extreme_out = tmp_path / "extreme_finite_out"
    target.export(bdir, extreme_out, target_positions=pos_max)
    rep_inf_diff = target.verify_alignment(bdir, extreme_out, reference_positions=pos_min)
    assert rep_inf_diff.passed is False
    assert rep_inf_diff.error_code == TARGET_ALIGNMENT_MISMATCH
    assert rep_inf_diff.max_abs_diff is None
    assert rep_inf_diff.metrics.get("reference_max_abs_diff_overflow") is True

    # 3. Manifest signal_source enum & mutual-exclusion checks are enforced even when reference_positions is given.
    unknown_src_dir = tmp_path / "unknown_signal_source"
    m_src = target.export(bdir, unknown_src_dir, target_positions=pos_01, formats=("jsonl",))
    _resign_manifest_dir(
        unknown_src_dir,
        bundle=bundle,
        artifacts=m_src.artifacts,
        metadata={**dict(m_src.metadata), "signal_source": "unknown_source"},
    )
    rep_unknown_no_ref = target.verify_alignment(bdir, unknown_src_dir)
    assert rep_unknown_no_ref.passed is False
    assert rep_unknown_no_ref.error_code == TARGET_ARTIFACT_INTEGRITY_FAILED
    rep_unknown_with_ref = target.verify_alignment(bdir, unknown_src_dir, reference_positions=pos_01)
    assert rep_unknown_with_ref.passed is False
    assert rep_unknown_with_ref.error_code == TARGET_ARTIFACT_INTEGRITY_FAILED

    conflict_src_dir = tmp_path / "conflict_signal_source"
    m_conf = target.export(bdir, conflict_src_dir, target_positions=pos_01, formats=("jsonl",))
    _resign_manifest_dir(
        conflict_src_dir,
        bundle=bundle,
        artifacts=m_conf.artifacts,
        metadata={
            **dict(m_conf.metadata),
            "signal_source": "explicit_target_positions",
            "signal_artifact_path": "signals/target_positions.parquet",
        },
    )
    rep_conf_no_ref = target.verify_alignment(bdir, conflict_src_dir)
    assert rep_conf_no_ref.passed is False
    assert rep_conf_no_ref.error_code == TARGET_ARTIFACT_INTEGRITY_FAILED
    rep_conf_with_ref = target.verify_alignment(bdir, conflict_src_dir, reference_positions=pos_01)
    assert rep_conf_with_ref.passed is False
    assert rep_conf_with_ref.error_code == TARGET_ARTIFACT_INTEGRITY_FAILED

    # An explicit reference requires checking agreement with the bound signal.
    bad_bound_sig = tmp_path / "r3_unparseable_signal.parquet"
    bad_bound_sig.write_bytes(b"corrupt-parquet-bytes-matching-sha")
    bad_bound_ref = BundleArtifactRef(
        path="signals/target_positions.parquet",
        sha256=sha256_file(bad_bound_sig),
        artifact_type="target_positions_parquet",
        size_bytes=bad_bound_sig.stat().st_size,
    )
    unparseable_bundle, unparseable_sources = _make_bundle(
        tmp_path,
        slot_id="cn_futures",
        frequency="1d",
        allow_short=True,
        benchmark_instrument="IF2406.CCFX",
        strategy_id="r3_unused_bad_bundle_sig",
        extra_model_artifacts=((bad_bound_ref, bad_bound_sig),),
    )
    unparseable_bdir = tmp_path / "r3_unused_bad_sig_bundle"
    write_strategy_bundle(unparseable_bundle, unparseable_bdir, source_files=unparseable_sources)
    explicit_out = tmp_path / "r3_explicit_over_bad_sig"
    target.export(unparseable_bdir, explicit_out, target_positions=pos_02)
    unresolved = target.verify_alignment(unparseable_bdir, explicit_out, reference_positions=pos_02)
    assert not unresolved.passed
    assert unresolved.metrics["verification_levels"]["L1"]["status"] == "executed_passed"
    assert unresolved.metrics["verification_levels"]["L3"]["status"] == "executed_failed"

    # And bundle_artifact manifest with mismatched signal_artifact_path is rejected even with reference_positions
    bad_path_dir = tmp_path / "bad_bundle_sig_path"
    m_bp = target.export(unparseable_bdir, bad_path_dir, target_positions=pos_02, formats=("jsonl",))
    _resign_manifest_dir(
        bad_path_dir,
        bundle=unparseable_bundle,
        artifacts=m_bp.artifacts,
        metadata={
            **dict(m_bp.metadata),
            "signal_source": "bundle_artifact",
            "signal_artifact_path": "signals/wrong.parquet",
        },
    )
    rep_bp_with_ref = target.verify_alignment(
        unparseable_bdir, bad_path_dir, reference_positions=pos_02
    )
    assert rep_bp_with_ref.passed is False
    assert rep_bp_with_ref.error_code == TARGET_BUNDLE_INVALID


def test_review_r4_regressions_manifest_rollback_backup_lot_size_overflow_and_cyclic_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = SignalExportTarget()
    bundle, sources = _make_bundle(
        tmp_path,
        slot_id="cn_futures",
        frequency="1d",
        allow_short=True,
        benchmark_instrument="IF2406.CCFX",
        strategy_id="review_round4_regressions",
    )
    bdir = tmp_path / "r4_bundle"
    write_strategy_bundle(bundle, bdir, source_files=sources)

    pos_01 = [
        {
            "timestamp_utc": "2024-03-01T07:00:00Z",
            "session_id": "2024-03-01",
            "instrument_id": "IF2406.CCFX",
            "target_weight": 0.1,
        }
    ]

    # 1. When post-publish verification fails AND restoring prior deploy_manifest.json fails,
    #    the failed new manifest is withdrawn (cannot pass verify_deploy_manifest) and the old
    #    manifest backup is preserved for recovery.
    rb_out = tmp_path / "r4_manifest_rollback_fail"
    m_v1 = target.export(
        bdir,
        rb_out,
        target_positions=pos_01,
        formats=("jsonl",),
        created_at_utc="2024-03-01T08:00:00Z",
    )
    v1_manifest_bytes = (rb_out / DEPLOY_MANIFEST_FILENAME).read_bytes()
    assert not list(rb_out.glob(".signal_export_backup_*"))

    real_replace = os.replace

    def _fail_manifest_restore(
        src: str | os.PathLike[str], dst: str | os.PathLike[str], **kwargs: Any
    ) -> None:
        src_p = Path(src)
        dst_p = Path(dst)
        src_fd = kwargs.get("src_dir_fd")
        is_backup = src_p.parent.name.startswith(".signal_export_backup_")
        if not is_backup and src_fd is not None:
            fst = os.fstat(src_fd)
            is_backup = any(
                (os.lstat(b).st_dev, os.lstat(b).st_ino) == (fst.st_dev, fst.st_ino)
                for b in rb_out.glob(".signal_export_backup_*")
            )
        if is_backup and dst_p.name == DEPLOY_MANIFEST_FILENAME:
            raise OSError("injected manifest rollback replace failure")
        real_replace(src, dst, **kwargs)

    def _fail_post_verify(_artifact: object, **_kwargs: object) -> object:
        raise DeployTargetError(
            "injected post-publish verify failure",
            code=TARGET_ARTIFACT_INTEGRITY_FAILED,
        )

    with monkeypatch.context() as mctx:
        mctx.setattr("targets.signal_export.exporter.os.replace", _fail_manifest_restore)
        mctx.setattr("targets.signal_export.exporter.verify_deploy_manifest", _fail_post_verify)
        with pytest.raises(DeployTargetError, match=TARGET_ARTIFACT_INTEGRITY_FAILED):
            target.export(
                bdir,
                rb_out,
                target_positions=pos_01,
                formats=("jsonl",),
                created_at_utc="2024-03-01T09:00:00Z",
            )

    assert not (rb_out / DEPLOY_MANIFEST_FILENAME).exists()
    with pytest.raises(DeployTargetError, match=TARGET_ARTIFACT_INTEGRITY_FAILED):
        verify_deploy_manifest(rb_out)

    backup_dirs = sorted(rb_out.glob(".signal_export_backup_*"))
    assert len(backup_dirs) == 1
    preserved_manifest = backup_dirs[0] / DEPLOY_MANIFEST_FILENAME
    assert preserved_manifest.is_file()
    assert preserved_manifest.read_bytes() == v1_manifest_bytes

    # Manual recovery using the preserved backup restores the prior v1 manifest cleanly.
    real_replace(preserved_manifest, rb_out / DEPLOY_MANIFEST_FILENAME)
    assert verify_deploy_manifest(rb_out).manifest_hash == m_v1.manifest_hash

    # 2. Huge lot_size values (10**400, 10**20, 2**63, float 1e20) are rejected before pandas/PyArrow
    #    conversion: export raises TARGET_BUNDLE_INVALID, alignment returns TARGET_ALIGNMENT_MISMATCH.
    valid_lot_out = tmp_path / "r4_valid_lot_out"
    max_valid_lot = (1 << 63) - 1
    pos_max_lot = [
        {
            "timestamp_utc": "2024-03-01T07:00:00Z",
            "session_id": "2024-03-01",
            "instrument_id": "IF2406.CCFX",
            "target_weight": 0.1,
            "lot_size": max_valid_lot,
        }
    ]
    target.export(bdir, valid_lot_out, target_positions=pos_max_lot)
    assert target.verify_alignment(bdir, valid_lot_out, reference_positions=pos_max_lot).passed is True

    for bad_lot in (10**400, 10**20, 1 << 63, 1e20):
        bad_lot_rows = [
            {
                "timestamp_utc": "2024-03-01T07:00:00Z",
                "session_id": "2024-03-01",
                "instrument_id": "IF2406.CCFX",
                "target_weight": 0.1,
                "lot_size": bad_lot,
            }
        ]
        with pytest.raises(DeployTargetError, match=TARGET_BUNDLE_INVALID):
            target.export(
                bdir,
                tmp_path / f"bad_lot_export_{type(bad_lot).__name__}_{abs(hash(bad_lot))}",
                target_positions=bad_lot_rows,
            )
        rep_bad_lot = target.verify_alignment(
            bdir,
            valid_lot_out,
            reference_positions=bad_lot_rows,
        )
        assert rep_bad_lot.passed is False
        assert rep_bad_lot.error_code == TARGET_ALIGNMENT_MISMATCH

    # Also ensure an oversized lot_size in a re-signed exported JSONL artifact returns TARGET_ALIGNMENT_MISMATCH.
    jsonl_lot_dir = tmp_path / "r4_tampered_lot_jsonl"
    m_lot = target.export(bdir, jsonl_lot_dir, target_positions=pos_max_lot, formats=("jsonl",))
    jsonl_path = jsonl_lot_dir / "target_positions.jsonl"
    row_obj = json.loads(jsonl_path.read_text(encoding="utf-8").splitlines()[0])
    row_obj["lot_size"] = 10**20
    jsonl_path.write_text(json.dumps(row_obj, separators=(",", ":")) + "\n", encoding="utf-8")
    resigned_artifacts = tuple(
        DeployArtifactEntry(
            path=entry.path,
            sha256=sha256_file(jsonl_lot_dir / entry.path),
            artifact_type=entry.artifact_type,
            size_bytes=(jsonl_lot_dir / entry.path).stat().st_size,
        )
        for entry in m_lot.artifacts
    )
    _resign_manifest_dir(
        jsonl_lot_dir,
        bundle=bundle,
        artifacts=resigned_artifacts,
        metadata=dict(m_lot.metadata),
    )
    rep_tampered_lot = target.verify_alignment(bdir, jsonl_lot_dir)
    assert rep_tampered_lot.passed is False
    assert rep_tampered_lot.error_code == TARGET_ALIGNMENT_MISMATCH

    # 3. Cyclic symlinks on managed filenames (including stale unchosen format target_positions.parquet)
    #    converge to TARGET_ARTIFACT_INTEGRITY_FAILED instead of leaking RuntimeError.
    cyclic_out = tmp_path / "r4_cyclic_symlink_out"
    cyclic_out.mkdir(parents=True)
    cyclic_pq = cyclic_out / "target_positions.parquet"
    os.symlink("target_positions.parquet", cyclic_pq)

    with pytest.raises(DeployTargetError, match=TARGET_ARTIFACT_INTEGRITY_FAILED):
        target.export(bdir, cyclic_out, target_positions=pos_01, formats=("jsonl",))

    assert cyclic_pq.is_symlink()
    assert not (cyclic_out / "target_positions.jsonl").exists()
    assert not (cyclic_out / "trade_orders.jsonl").exists()
    assert not (cyclic_out / DEPLOY_MANIFEST_FILENAME).exists()

    loop_manifest_dir = tmp_path / "r4_cyclic_manifest_dir"
    loop_manifest_dir.mkdir(parents=True)
    os.symlink("deploy_manifest.json", loop_manifest_dir / DEPLOY_MANIFEST_FILENAME)
    with pytest.raises(DeployTargetError, match=TARGET_ARTIFACT_INTEGRITY_FAILED):
        verify_deploy_manifest(loop_manifest_dir)


@pytest.mark.parametrize(
    "case",
    ["self_loop", "two_hop_loop", "dir_loop_subpath", "nonexistent_target", "dangling_in_dir"],
)
def test_resolve_path_checked_and_export_symlink_contracts(tmp_path: Path, case: str) -> None:
    """Verify Python 3.11-3.13 cyclic symlink fail-closed rejection and legal path handling."""
    from targets._contracts.normalization import resolve_path_checked

    target = SignalExportTarget()
    bundle, sources = _make_bundle(
        tmp_path,
        slot_id="declarative_custom",
        frequency="1d",
        allow_short=True,
        benchmark_instrument=None,
        strategy_id=f"symlink_contract_{case}",
    )
    bdir = tmp_path / f"bundle_{case}"
    write_strategy_bundle(bundle, bdir, source_files=sources)
    positions = [
        {
            "timestamp_utc": "2024-03-01T00:00:00Z",
            "session_id": "2024-03-01",
            "instrument_id": "AAPL",
            "target_weight": 0.2,
        }
    ]
    out_dir = tmp_path / f"out_{case}"
    if case == "nonexistent_target":
        missing = out_dir / "nested" / "target_positions.parquet"
        assert resolve_path_checked(missing, label="missing") == missing.resolve()
        manifest = target.export(bdir, out_dir / "nested", target_positions=positions, formats=("jsonl",))
        assert manifest.target_id == "signal_export"
        return

    out_dir.mkdir(parents=True)
    pq_path = out_dir / "target_positions.parquet"
    if case == "dangling_in_dir":
        os.symlink("missing_inside.parquet", pq_path)
        resolved = resolve_path_checked(pq_path, label="dangling")
        assert resolved == out_dir.resolve() / "missing_inside.parquet"
        manifest = target.export(bdir, out_dir, target_positions=positions, formats=("jsonl",))
        assert manifest.target_id == "signal_export"
        return

    if case == "self_loop":
        os.symlink("target_positions.parquet", pq_path)
        loop_probe = pq_path
    elif case == "two_hop_loop":
        os.symlink("alias.parquet", pq_path)
        os.symlink("target_positions.parquet", out_dir / "alias.parquet")
        loop_probe = pq_path
    else:
        loop_dir = out_dir / "loop_dir"
        os.symlink("loop_dir", loop_dir)
        os.symlink("loop_dir/nested.parquet", pq_path)
        loop_probe = loop_dir / "target_positions.parquet"

    with pytest.raises(DeployTargetError, match=TARGET_ARTIFACT_INTEGRITY_FAILED):
        resolve_path_checked(loop_probe, label=case)
    with pytest.raises(DeployTargetError, match=TARGET_ARTIFACT_INTEGRITY_FAILED):
        target.export(bdir, out_dir, target_positions=positions, formats=("jsonl",))
    assert pq_path.is_symlink()


@pytest.mark.parametrize("relative_path", ["manifest.json", "models/weights.json"])
def test_bundle_gate_rejects_internal_symlink_loop(tmp_path: Path, relative_path: str) -> None:
    bundle, sources = _make_bundle(
        tmp_path,
        slot_id="declarative_custom",
        frequency="1d",
        allow_short=True,
        benchmark_instrument=None,
    )
    bundle_dir = tmp_path / "bundle"
    write_strategy_bundle(bundle, bundle_dir, source_files=sources)
    source = StrategyBundleSource.from_dir(bundle_dir)
    target = SignalExportTarget()
    positions = [
        {
            "timestamp_utc": "2023-03-01T00:00:00Z",
            "session_id": "2023-03-01",
            "instrument_id": "BTC-USD",
            "target_weight": 0.1,
        }
    ]
    output_dir = tmp_path / "output"
    target.export(source, output_dir, target_positions=positions, formats=("jsonl",))

    loop = bundle_dir / relative_path
    loop.unlink()
    loop.symlink_to(loop.name)

    with pytest.raises(DeployTargetError, match=TARGET_BUNDLE_INVALID):
        StrategyBundleSource.from_dir(bundle_dir)
    with pytest.raises(DeployTargetError, match=TARGET_BUNDLE_INVALID):
        target.export(source, output_dir, target_positions=positions, formats=("jsonl",))
    report = target.verify_alignment(bundle_dir, output_dir)
    assert report.passed is False
    assert report.error_code == TARGET_BUNDLE_INVALID
    assert report.checks[0].name == "bundle_valid"


def test_targets_core_and_signal_export_contain_no_jq_ashare_or_private_paths() -> None:
    forbidden_patterns = (
        re.compile(r"\bjqdata\b"),
        re.compile(r"\bjqfactor\b"),
        re.compile(r"jq_api_upload_run"),
        re.compile(r"manual_cloud_deploy"),
        re.compile(r"\.XSHG\b"),
        re.compile(r"\.XSHE\b"),
        re.compile(r"000300"),
    )
    target_files = [
        REPO_ROOT / "targets" / "__init__.py",
        REPO_ROOT / "targets" / "contracts.py",
        REPO_ROOT / "targets" / "registry.py",
        *sorted((REPO_ROOT / "targets" / "_contracts").rglob("*.py")),
        *sorted((REPO_ROOT / "targets" / "signal_export").rglob("*.py")),
    ]
    assert all(p.is_file() for p in target_files)
    for py_file in target_files:
        text = py_file.read_text(encoding="utf-8")
        for pattern in forbidden_patterns:
            assert not pattern.search(text), (
                f"Forbidden pattern {pattern.pattern!r} found in {py_file.relative_to(REPO_ROOT)}"
            )


def test_targets_contracts_facade_and_subpackage_acyclic() -> None:
    import ast, importlib, targets, targets.contracts as contracts_facade

    expected_all = {
        "AlignmentCheckItem", "AlignmentReport", "CompatibilityIssue", "CompatibilityReport",
        "DEPLOY_ARTIFACT_MANIFEST_SCHEMA_VERSION", "DEPLOY_MANIFEST_FILENAME",
        "DeployArtifactEntry", "DeployArtifactManifest", "DeployTarget", "DeployTargetError",
        "StrategyBundleSource", "TARGET_ALIGNMENT_MISMATCH", "TARGET_ARTIFACT_INTEGRITY_FAILED",
        "TARGET_AUX_FEATURE_UNSUPPORTED", "TARGET_BUNDLE_INVALID",
        "TARGET_EXECUTION_CONTRACT_UNSUPPORTED", "TARGET_SIGNAL_SOURCE_MISSING",
        "TARGET_SLOT_INCOMPATIBLE", "compute_deploy_manifest_hash", "resolve_contained_file",
        "resolve_path_checked", "resolve_verified_bundle", "resolve_verified_bundle_with_dir",
        "utc_now_iso", "validate_utc_iso_timestamp", "verify_deploy_manifest", "write_deploy_manifest",
    }
    assert set(contracts_facade.__all__) == expected_all
    for symbol in expected_all:
        assert hasattr(contracts_facade, symbol)
        if hasattr(targets, symbol):
            assert getattr(targets, symbol) is getattr(contracts_facade, symbol)
    submodules: dict[str, set[str]] = {}
    for py_file in sorted((REPO_ROOT / "targets" / "_contracts").glob("*.py")):
        mod_name = "targets._contracts" if py_file.stem == "__init__" else f"targets._contracts.{py_file.stem}"
        importlib.import_module(mod_name)
        deps: set[str] = set()
        for node in ast.walk(ast.parse(py_file.read_text(encoding="utf-8"))):
            names = [node.module] if isinstance(node, ast.ImportFrom) and node.module else ([a.name for a in node.names] if isinstance(node, ast.Import) else [])
            for name in names:
                assert not name.startswith(("targets.jq_cloud", "targets.signal_export", "scripts"))
                if name.startswith("targets._contracts"):
                    deps.add(name)
        submodules[mod_name] = deps
    visiting, visited = set(), set()
    def _visit(node: str) -> None:
        assert node not in visiting, f"Cycle detected at {node}"
        if node not in visited:
            visiting.add(node)
            for dep in submodules.get(node, ()): _visit(dep)
            visiting.remove(node); visited.add(node)
    for mod in submodules: _visit(mod)


def test_signal_export_verifier_steps_unit_contracts(tmp_path: Path) -> None:
    from targets.signal_export import verifier as sev

    bundle, sources = _make_bundle(tmp_path, slot_id="declarative_custom", frequency="1d", allow_short=False, benchmark_instrument=None, strategy_id="step_contracts")
    bdir, out_dir = tmp_path / "bundle", tmp_path / "export"
    write_strategy_bundle(bundle, bdir, source_files=sources)
    positions = [{"timestamp_utc": "2023-03-01T00:00:00Z", "session_id": "2023-03-01", "instrument_id": "AAPL", "target_weight": 0.5}]
    manifest = SignalExportTarget().export(bdir, out_dir, target_positions=positions)
    vb, vdir = sev._step_verify_bundle(bdir, bundle_dir=None)
    checks: list[AlignmentCheckItem] = []
    lm, root = sev._step_verify_manifest_integrity(out_dir, output_dir=None, checks=checks)
    sev._step_verify_bundle_binding(lm, vb, target_id="signal_export", checks=checks)
    pq_e, js_e, ord_e = sev._step_resolve_declared_artifacts(lm)
    pq_r, pq_o, js_r, js_o, can_r, can_o = sev._step_load_and_validate_positions(root, vb, pq_e, js_e, checks=checks)
    md = sev._step_verify_parquet_jsonl_parity(pq_r, pq_o, js_r, js_o, checks=checks)
    allow_s = sev._step_verify_allow_short(vb, lm, can_r, max_abs_diff=md, checks=checks)
    raw_o = sev._step_verify_trade_orders_closure(root, vb, lm, ord_e, can_r, can_o, allow_short=allow_s, max_abs_diff=md, checks=checks)
    rd, td = sev._step_verify_reference_alignment(can_r, raw_o, positions, None, allow_short=allow_s, max_abs_diff=md, checks=checks)
    assert (vb.bundle_hash, md, allow_s, rd, td) == (bundle.bundle_hash, 0.0, False, 0.0, 0.0)
    bad_ord_m = replace(manifest, metadata={**dict(manifest.metadata), "order_count": 99}, manifest_hash="")
    for expected, fn in (
        (("bundle_binding", TARGET_BUNDLE_INVALID), lambda: sev._step_verify_bundle_binding(lm, vb, target_id="other", checks=[])),
        (("parquet_jsonl_parity", TARGET_ALIGNMENT_MISMATCH), lambda: sev._step_verify_parquet_jsonl_parity(pq_r, pq_o, [dict(js_r[0], target_weight=0.6)], js_o, checks=[])),
        (("allow_short_constraint", TARGET_EXECUTION_CONTRACT_UNSUPPORTED), lambda: sev._step_verify_allow_short(vb, lm, [dict(can_r[0], target_weight=-0.2, side="SHORT")], max_abs_diff=0.0, checks=[])),
        (("trade_orders_closure", TARGET_ALIGNMENT_MISMATCH), lambda: sev._step_verify_trade_orders_closure(root, vb, bad_ord_m, ord_e, can_r, can_o, allow_short=False, max_abs_diff=0.0, checks=[])),
        (("reference_positions_alignment", TARGET_ALIGNMENT_MISMATCH), lambda: sev._step_verify_reference_alignment(can_r, raw_o, [{**positions[0], "target_weight": 0.51}], None, allow_short=False, max_abs_diff=0.0, checks=[])),
    ):
        with pytest.raises(sev._VerificationStepFailed) as exc:
            fn()
        assert (exc.value.name, exc.value.code) == expected


@pytest.mark.parametrize("failure_mode", ["ok", "allow_short_violation", "parquet_jsonl_mismatch", "manifest_tampered", "missing_orders"])
def test_signal_export_alignment_branches_and_conservation(tmp_path: Path, failure_mode: str) -> None:
    target = SignalExportTarget()
    bundle, sources = _make_bundle(tmp_path, slot_id="declarative_custom", frequency="1d", allow_short=False, benchmark_instrument=None, strategy_id=f"branch_{failure_mode}")
    bdir, out_dir = tmp_path / f"bundle_{failure_mode}", tmp_path / f"out_{failure_mode}"
    write_strategy_bundle(bundle, bdir, source_files=sources)
    positions = [{"timestamp_utc": "2023-03-01T00:00:00Z", "session_id": "2023-03-01", "instrument_id": "AAPL", "target_weight": 0.6}]
    manifest = target.export(bdir, out_dir, target_positions=positions)
    if failure_mode == "missing_orders":
        entries = tuple(e for e in manifest.artifacts if e.artifact_type != "trade_orders_jsonl")
        _resign_manifest_dir(out_dir, bundle=bundle, artifacts=entries, metadata=dict(manifest.metadata))
        r = target.verify_alignment(bdir, out_dir)
        assert not r.passed and r.error_code == TARGET_ARTIFACT_INTEGRITY_FAILED
        levels = r.metrics["verification_levels"]
        assert levels["L1"]["status"] == "executed_failed"
        assert levels["L2"]["status"] == "not_executed"
        return
    prefix = [
        {"name": "manifest_integrity", "passed": True, "reason": "manifest_hash, path containment, and artifact SHA-256 checksums verified", "code": ""},
        {"name": "bundle_binding", "passed": True, "reason": "bundle_hash, slot_id, frequency, and strategy_id match StrategyBundle", "code": ""},
        {"name": "position_schema", "passed": True, "reason": "Exported target position rows satisfy UTC, sort, key uniqueness, session uniqueness, and metadata contracts", "code": ""},
    ]
    pq_ok = {"name": "parquet_jsonl_parity", "passed": True, "reason": "Parquet and JSONL target positions match bit-for-bit (max_abs_diff == 0.0)", "code": ""}
    def _resign_all(*, sync_normalized_rows: bool = False) -> None:
        meta = dict(manifest.metadata)
        if sync_normalized_rows:
            from targets.signal_export.schema import build_position_jsonl_records, compute_normalized_rows_sha256, read_jsonl_records
            from targets.signal_export.verifier import _validate_position_rows

            rows, opt_cols = _validate_position_rows(
                read_jsonl_records(out_dir / "target_positions.jsonl", label="target_positions.jsonl"),
                bundle=bundle, source_name="target_positions.jsonl",
            )
            prov = dict(meta["provenance"])
            prov["original_target_positions"] = {
                **prov["original_target_positions"],
                "sha256": compute_normalized_rows_sha256(build_position_jsonl_records(rows, opt_cols)),
            }
            meta["provenance"] = prov
        resigned = tuple(DeployArtifactEntry(e.path, sha256_file(out_dir / e.path), e.artifact_type, (out_dir / e.path).stat().st_size) for e in manifest.artifacts)
        _resign_manifest_dir(out_dir, bundle=bundle, artifacts=resigned, metadata=meta)
    if failure_mode == "ok":
        rep = target.verify_alignment(bdir, out_dir, reference_positions=positions)
        expected = {
            "target_id": "signal_export", "passed": True, "bundle_hash": bundle.bundle_hash, "warnings": [], "max_abs_diff": 0.0, "error_code": "",
            "metrics": {"row_count": 1, "order_count": 1, "parquet_checked": True, "jsonl_checked": True, "reference_max_abs_diff": 0.0},
            "checks": prefix + [pq_ok,
                {"name": "allow_short_constraint", "passed": True, "reason": "All positions respect allow_short=False", "code": ""},
                {"name": "trade_orders_closure", "passed": True, "reason": "All trade orders satisfy delta_weight == target_weight - prev_weight and rebalance state continuity", "code": ""},
                {"name": "reference_positions_alignment", "passed": True, "reason": "Reference weights aligned within rtol=0, atol=1e-12 (max_abs_diff=0.000e+00)", "code": ""},
            ],
        }
    elif failure_mode == "manifest_tampered":
        payload = json.loads((out_dir / DEPLOY_MANIFEST_FILENAME).read_text(encoding="utf-8"))
        payload["manifest_hash"] = "0" * 64
        (out_dir / DEPLOY_MANIFEST_FILENAME).write_text(json.dumps(payload), encoding="utf-8")
        rep = target.verify_alignment(bdir, out_dir)
        expected = {
            "target_id": "signal_export", "passed": False, "bundle_hash": bundle.bundle_hash, "warnings": [], "metrics": {}, "max_abs_diff": None, "error_code": TARGET_ARTIFACT_INTEGRITY_FAILED,
            "checks": [{"name": "manifest_integrity", "passed": False, "reason": f"[TARGET_ARTIFACT_INTEGRITY_FAILED] manifest_hash mismatch: expected {manifest.manifest_hash}, got {'0' * 64}", "code": TARGET_ARTIFACT_INTEGRITY_FAILED}],
        }
    elif failure_mode == "parquet_jsonl_mismatch":
        js_path = out_dir / "target_positions.jsonl"
        row = json.loads(js_path.read_text(encoding="utf-8").splitlines()[0]); row["target_weight"] = 0.55
        js_path.write_text(json.dumps(row, separators=(",", ":")) + "\n", encoding="utf-8"); _resign_all()
        rep = target.verify_alignment(bdir, out_dir)
        diff = abs(0.6 - 0.55)
        expected = {
            "target_id": "signal_export", "passed": False, "bundle_hash": bundle.bundle_hash, "warnings": [], "metrics": {}, "max_abs_diff": diff, "error_code": TARGET_ALIGNMENT_MISMATCH,
            "checks": prefix + [{"name": "parquet_jsonl_parity", "passed": False, "reason": f"Row 0 numeric field 'target_weight' differs by {diff}: parquet=0.6, jsonl=0.55", "code": TARGET_ALIGNMENT_MISMATCH}],
        }
    else:
        js_path = out_dir / "target_positions.jsonl"
        row = json.loads(js_path.read_text(encoding="utf-8").splitlines()[0]); row["target_weight"], row["side"] = -0.25, "SHORT"
        js_path.write_text(json.dumps(row, separators=(",", ":")) + "\n", encoding="utf-8")
        pd.DataFrame([row]).to_parquet(out_dir / "target_positions.parquet", index=False); _resign_all(sync_normalized_rows=True)
        rep = target.verify_alignment(bdir, out_dir)
        expected = {
            "target_id": "signal_export", "passed": False, "bundle_hash": bundle.bundle_hash, "warnings": [], "metrics": {}, "max_abs_diff": 0.0, "error_code": TARGET_EXECUTION_CONTRACT_UNSUPPORTED,
            "checks": prefix + [pq_ok, {"name": "allow_short_constraint", "passed": False, "reason": "Negative weight -0.25 for 'AAPL' violates execution_profile.allow_short=False", "code": TARGET_EXECUTION_CONTRACT_UNSUPPORTED}],
        }
    actual = rep.to_dict()
    levels = actual["metrics"].pop("verification_levels")
    actual["metrics"].pop("reference_sources")
    actual["metrics"].pop("provenance", None)
    assert actual == expected
    assert levels["L1"]["status"] == ("executed_failed" if failure_mode == "manifest_tampered" else "executed_passed")
    assert levels["L2"]["status"] == {
        "ok": "executed_passed", "manifest_tampered": "not_executed",
        "parquet_jsonl_mismatch": "executed_failed", "allow_short_violation": "executed_failed",
    }[failure_mode]


@pytest.mark.parametrize(("case", "error", "expected_l3", "reason"), [
    ("no_reference", "", "not_executed", "No reference positions"),
    ("required", TARGET_SIGNAL_SOURCE_MISSING, "not_executed", "require_reference=True"),
    ("aligned", "", "executed_passed", "aligned"),
    ("weight", TARGET_ALIGNMENT_MISMATCH, "executed_failed", "AAPL' at 2023-03-01"),
    ("missing", TARGET_ALIGNMENT_MISMATCH, "executed_failed", "first missing position: 'TSLA'"),
    ("extra", TARGET_ALIGNMENT_MISMATCH, "executed_failed", "first extra position: 'MSFT'"),
    ("session", TARGET_ALIGNMENT_MISMATCH, "executed_failed", "session_id mismatch"),
    ("date", TARGET_ALIGNMENT_MISMATCH, "executed_failed", "2023-03-02T00:00:00Z"),
])
def test_signal_export_reference_levels(tmp_path, case, error, expected_l3, reason):
    bundle, sources = _make_bundle(
        tmp_path, slot_id="declarative_custom", frequency="1d", allow_short=False, benchmark_instrument=None,
    )
    bdir, out = tmp_path / "bundle", tmp_path / "out"
    write_strategy_bundle(bundle, bdir, source_files=sources)
    base = {"timestamp_utc": "2023-03-01T00:00:00Z", "session_id": "2023-03-01", "target_weight": 0.25}
    a, b = dict(base, instrument_id="AAPL"), dict(base, instrument_id="MSFT")
    reference = {
        "no_reference": None, "required": None, "aligned": [b, a],
        "weight": [dict(a, target_weight=0.5), b],
        "missing": [a, b, dict(b, instrument_id="TSLA")], "extra": [a],
        "session": [dict(a, session_id="alternate"), dict(b, session_id="alternate")],
        "date": [dict(a, timestamp_utc="2023-03-02T00:00:00Z"), b],
    }[case]
    target = SignalExportTarget()
    manifest = target.export(bdir, out, target_positions=[a, b], formats=("jsonl",))
    if case == "no_reference":
        # Old deploy manifests lacked the provenance block, as did their bundles' plan metadata.
        metadata = {key: value for key, value in manifest.metadata.items() if key != "provenance"}
        _resign_manifest_dir(out, bundle=bundle, artifacts=manifest.artifacts, metadata=metadata)
    report = target.verify_alignment(bdir, out, reference_positions=reference, require_reference=case == "required")
    levels = report.metrics["verification_levels"]
    assert report.passed == (not error) and report.error_code == error
    assert [levels[name]["status"] for name in ("L1", "L2", "L3", "L4")] == [
        "executed_passed", "executed_passed", expected_l3, "not_executed",
    ]
    assert reason in levels["L3"]["reason"]
    assert report.metrics["reference_sources"] == (() if reference is None else ("external_explicit",))
    assert report.metrics["provenance"]["rebalance_plan"] == {"status": "missing"}
    if case == "weight":
        assert report.metrics["reference_max_abs_diff"] == 0.25


def test_signal_export_frozen_decision_and_order_replay(tmp_path: Path) -> None:
    """I5/I6: recompute a frozen Top-K decision and replay fully filled deltas across three bars."""
    from utils.strategy_kernel import equal_target_weights, rank_scores, weighted_score

    plan = {"version": 1, "input_digest": "d" * 64}
    bundle, sources = _make_bundle(
        tmp_path, slot_id="declarative_custom", frequency="1d", allow_short=False, benchmark_instrument=None,
        rebalance_config={"rebalance_freq": "daily", "selection_mode": "top_k", "top_k": 2, "rebalance_plan": plan},
    )
    bdir, out = tmp_path / "bundle", tmp_path / "out"
    write_strategy_bundle(bundle, bdir, source_files=sources)
    instruments = ("A", "B", "C")
    panels = {
        "2023-03-01": ((5, 0), (2, 0), (0, 7)),
        "2023-03-02": ((0, 0), (5, None), (0, 6)),
        "2023-03-03": ((2, 3), (2, 3), (None, None)),
    }
    model = json.loads((bdir / "models/weights.json").read_text())["index"]["models"][0]
    positions = []
    recomputed = {}
    for day, values in panels.items():
        panel = pd.DataFrame(values, index=instruments, columns=["alpha", "beta"])
        selected = rank_scores(weighted_score(panel, model["weights"]))[:2]
        positions.extend(
            {"timestamp_utc": f"{day}T00:00:00Z", "session_id": day, "instrument_id": inst, "target_weight": weight}
            for inst, weight in equal_target_weights(selected).items()
        )
        # Independent scalar oracle, with no access to the exported decisions.
        scores = [
            (0.6 * (alpha or 0) + 0.4 * (beta or 0), inst)
            for inst, (alpha, beta) in zip(instruments, values) if alpha is not None or beta is not None
        ]
        recomputed[day] = {inst: 0.5 for _, inst in sorted(scores, key=lambda row: (-row[0], row[1]))[:2]}
    assert recomputed == {
        "2023-03-01": {"A": 0.5, "C": 0.5},
        "2023-03-02": {"B": 0.5, "C": 0.5},
        "2023-03-03": {"A": 0.5, "B": 0.5},
    }

    target = SignalExportTarget()
    state = {"X": 0.25}
    manifest = target.export(bdir, out, target_positions=positions, current_positions=state, formats=("jsonl",))
    export_path = out / "target_positions.jsonl"
    rows = [json.loads(line) for line in export_path.read_text().splitlines()]
    orders = [json.loads(line) for line in (out / "trade_orders.jsonl").read_text().splitlines()]
    for day, expected in recomputed.items():
        exported = {row["instrument_id"]: row["target_weight"] for row in rows if row["session_id"] == day}
        assert exported == pytest.approx(expected, rel=0, abs=1e-12)
        next_state = state.copy()
        day_orders = [order for order in orders if order["session_id"] == day]
        order_instruments = state.keys() | expected.keys()
        assert len(day_orders) == len(order_instruments)
        assert {order["instrument_id"] for order in day_orders} == order_instruments
        for order in day_orders:
            inst = order["instrument_id"]
            previous = state.get(inst, 0.0)
            assert order["prev_weight"] == previous
            assert (order["action"] == "HOLD") == (previous == expected.get(inst, 0.0))
            next_state[inst] = previous + order["delta_weight"]
            assert next_state[inst] == order["target_weight"]
        state = {inst: weight for inst, weight in next_state.items() if weight}
        assert state == expected

    evidence = target.verify_alignment(bdir, out).to_dict()["metrics"]
    assert evidence["provenance"] == manifest.to_dict()["metadata"]["provenance"]
    assert evidence["provenance"]["rebalance_plan"] == {"status": "recorded", **plan}
    original = evidence["provenance"]["original_target_positions"]
    assert original["source"] == "normalized_rows" and "path" not in original
    assert original["sha256"] != sha256_file(export_path)
    reordered = target.export(bdir, tmp_path / "reordered", target_positions=positions[::-1], formats=("parquet",))
    assert reordered.metadata["provenance"]["original_target_positions"] == original
    assert evidence["verification_levels"]["L4"]["status"] == "not_executed"


@pytest.mark.parametrize("case,formats", [
    ("codex_mismatch", ("jsonl",)),
    ("codex_mismatch", ("parquet",)),
    ("codex_mismatch", ("parquet", "jsonl")),
    ("match", ("jsonl",)),
    ("match", ("parquet",)),
    ("match", ("parquet", "jsonl")),
    ("explicit_file", ("jsonl",)),
    ("missing_provenance", ("jsonl",)),
    ("reordered_rows", ("parquet", "jsonl")),
])
def test_signal_export_normalized_rows_provenance_binding(
    tmp_path: Path, case: str, formats: tuple[str, ...],
) -> None:
    """(G2-B2): L1 recomputes normalized_rows digest from exported rows."""
    bundle, sources = _make_bundle(
        tmp_path, slot_id="declarative_custom", frequency="1d",
        allow_short=False, benchmark_instrument=None, strategy_id=f"b2_{case}",
    )
    bdir, out_dir = tmp_path / "bundle", tmp_path / "out"
    write_strategy_bundle(bundle, bdir, source_files=sources)
    target = SignalExportTarget()
    pos_half = [
        {"timestamp_utc": "2023-03-01T00:00:00Z", "session_id": "2023-03-01", "instrument_id": "AAPL", "target_weight": 0.5},
        {"timestamp_utc": "2023-03-01T00:00:00Z", "session_id": "2023-03-01", "instrument_id": "MSFT", "target_weight": 0.25},
    ]
    pos_full = [
        {"timestamp_utc": "2023-03-01T00:00:00Z", "session_id": "2023-03-01", "instrument_id": "AAPL", "target_weight": 1.0},
        {"timestamp_utc": "2023-03-01T00:00:00Z", "session_id": "2023-03-01", "instrument_id": "MSFT", "target_weight": 0.25},
    ]
    if case == "explicit_file":
        pos_file = tmp_path / "positions.jsonl"
        pos_file.write_text("\n".join(json.dumps(r) for r in pos_full) + "\n", encoding="utf-8")
        manifest = target.export(bdir, out_dir, target_positions=pos_file, formats=formats)
        report = target.verify_alignment(bdir, out_dir, reference_positions=pos_full)
        levels = report.metrics["verification_levels"]
        assert report.passed is True and report.error_code == ""
        assert levels["L1"]["status"] == "executed_passed"
        assert "自声明引用、未复核" in levels["L1"]["reason"]
        assert report.metrics["provenance"]["original_target_positions"] == manifest.metadata["provenance"]["original_target_positions"]
        return

    export_input = pos_full[::-1] if case == "reordered_rows" else pos_full
    manifest = target.export(bdir, out_dir, target_positions=export_input, formats=formats)
    if case == "codex_mismatch":
        other = target.export(bdir, tmp_path / "other", target_positions=pos_half, formats=formats)
        other_sha = other.metadata["provenance"]["original_target_positions"]["sha256"]
        assert other_sha != manifest.metadata["provenance"]["original_target_positions"]["sha256"]
        tampered_meta = {
            **dict(manifest.metadata),
            "provenance": {
                **manifest.metadata["provenance"],
                "original_target_positions": {"source": "normalized_rows", "sha256": other_sha},
            },
        }
        _resign_manifest_dir(out_dir, bundle=bundle, artifacts=manifest.artifacts, metadata=tampered_meta)
        report = target.verify_alignment(bdir, out_dir, reference_positions=pos_full)
        levels = report.metrics["verification_levels"]
        assert report.passed is False and report.error_code == TARGET_ARTIFACT_INTEGRITY_FAILED
        assert [levels[k]["status"] for k in ("L1", "L2", "L3", "L4")] == [
            "executed_failed", "not_executed", "not_executed", "not_executed",
        ]
        assert "来源摘要与产物不符" in levels["L1"]["reason"]
        assert other_sha in levels["L1"]["reason"]
        return

    if case == "missing_provenance":
        meta_no_prov = {k: v for k, v in manifest.metadata.items() if k != "provenance"}
        _resign_manifest_dir(out_dir, bundle=bundle, artifacts=manifest.artifacts, metadata=meta_no_prov)
        report = target.verify_alignment(bdir, out_dir, reference_positions=pos_full)
        levels = report.metrics["verification_levels"]
        assert report.passed is True and report.error_code == ""
        assert levels["L1"]["status"] == "executed_passed"
        assert "missing" in levels["L1"]["reason"]
        assert report.metrics["provenance"]["rebalance_plan"] == {"status": "missing"}
        return

    if case == "reordered_rows":
        canonical = target.export(bdir, tmp_path / "canonical", target_positions=pos_full, formats=formats)
        assert manifest.metadata["provenance"]["original_target_positions"] == canonical.metadata["provenance"]["original_target_positions"]

    report = target.verify_alignment(bdir, out_dir, reference_positions=pos_full)
    levels = report.metrics["verification_levels"]
    assert report.passed is True and report.error_code == ""
    assert [levels[k]["status"] for k in ("L1", "L2", "L3", "L4")] == [
        "executed_passed", "executed_passed", "executed_passed", "not_executed",
    ]
    assert "normalized_rows source digest verified" in levels["L1"]["reason"]


@pytest.mark.parametrize("bad_price,code", [
    (None, TARGET_ARTIFACT_INTEGRITY_FAILED),
    (0.0, TARGET_ALIGNMENT_MISMATCH),
])
@pytest.mark.parametrize("formats", [("jsonl",), ("parquet", "jsonl")])
def test_invalid_position_input_stays_in_l2(tmp_path, monkeypatch, bad_price, code, formats):
    from targets.signal_export import schema, verifier
    bundle, sources = _make_bundle(tmp_path, slot_id="declarative_custom", frequency="1d",
                                   allow_short=False, benchmark_instrument=None)
    bdir, out = tmp_path / "bundle", tmp_path / "out"
    write_strategy_bundle(bundle, bdir, source_files=sources)
    rows = [dict(timestamp_utc="2023-03-01T00:00:00Z", session_id="2023-03-01",
                 instrument_id="AAPL", target_weight=0.1, reference_price=100.0)]
    target = SignalExportTarget()
    target.export(bdir, out, target_positions=rows, formats=formats)

    def read_invalid(path, *, label):
        if label != "target_positions.jsonl":
            return schema.read_jsonl_records(path, label=label)
        if bad_price is None:
            return schema.read_jsonl_records(b"[]\n", label=label)
        return [{**schema.read_jsonl_records(path, label=label)[0], "reference_price": bad_price}]

    monkeypatch.setattr(verifier, "read_jsonl_records", read_invalid)
    report = target.verify_alignment(bdir, out, reference_positions=rows)
    assert not report.passed and report.error_code == code
    assert [v["status"] for v in report.metrics["verification_levels"].values()] == [
        "executed_passed", "executed_failed", "not_executed", "not_executed"]
    assert "digest not compared: rows rejected by L2" in report.metrics["verification_levels"]["L1"]["reason"]


def test_signal_export_side_validation_stays_in_l2(tmp_path, monkeypatch):
    from targets.signal_export import verifier
    bundle, sources = _make_bundle(
        tmp_path, slot_id="declarative_custom", frequency="1d",
        allow_short=False, benchmark_instrument=None,
    )
    bdir, out = tmp_path / "bundle", tmp_path / "out"
    write_strategy_bundle(bundle, bdir, source_files=sources)
    rows = [dict(timestamp_utc="2023-03-01T00:00:00Z", session_id="2023-03-01",
                 instrument_id="AAPL", target_weight=0.1)]
    target = SignalExportTarget()
    target.export(bdir, out, target_positions=rows, formats=("jsonl",))
    read = verifier.read_jsonl_records
    calls = 0

    def read_with_wrong_side(path, *, label):
        nonlocal calls
        if label == "target_positions.jsonl":
            calls += 1
        records = read(path, label=label)
        if label == "target_positions.jsonl":
            records[0]["side"] = "SHORT"
        return records

    monkeypatch.setattr(verifier, "read_jsonl_records", read_with_wrong_side)
    report = target.verify_alignment(bdir, out)
    levels = report.metrics["verification_levels"]
    assert calls == 1
    assert report.error_code == TARGET_ALIGNMENT_MISMATCH
    assert (levels["L1"]["status"], levels["L2"]["status"]) == ("executed_passed", "executed_failed")


def _make_synthetic_cn_futures_db(tmp_path: Path, name: str = "cn_futures.duckdb", **overrides: object) -> tuple[Path, object]:
    import duckdb
    from tests.market_db_samples import declare_futures_bars

    db_path = tmp_path / name
    with duckdb.connect(str(db_path)) as conn:
        profile = declare_futures_bars(conn, "SHFE", **overrides)
    return db_path, profile


def _make_cn_futures_slot(slot_id: str = "cn_futures", *, with_night: bool = True) -> SimpleNamespace:
    from utils.session_calendar import SessionCalendar

    segments = (
        [
            {"open": "21:00", "close": "23:00", "open_day_offset": -1, "close_day_offset": -1},
            {"open": "09:00", "close": "15:00"},
        ]
        if with_night
        else [{"open": "09:00", "close": "15:00"}]
    )
    cal = SessionCalendar(
        "CN_FUTURES_TEST",
        "2025-03-03",
        "2025-03-07",
        custom_sessions={"timezone": "Asia/Shanghai", "weekdays": [0, 1, 2, 3, 4], "segments": segments},
    )
    return SimpleNamespace(slot_id=slot_id, calendar=cal)


def _sample_futures_spread_positions() -> list[dict[str, object]]:
    return [
        {
            "timestamp_utc": "2025-03-03T07:00:00Z", "session_id": "2025-03-03",
            "instrument_id": "RB2505.SHFE", "target_weight": 0.5,
            "root_symbol": "RB", "spread_group_id": "G1", "leg_id": "near",
        },
        {
            "timestamp_utc": "2025-03-03T07:00:00Z", "session_id": "2025-03-03",
            "instrument_id": "RB2510.SHFE", "target_weight": -0.5,
            "root_symbol": "RB", "spread_group_id": "G1", "leg_id": "far",
        },
        {
            "timestamp_utc": "2025-03-04T07:00:00Z", "session_id": "2025-03-04",
            "instrument_id": "RB2505.SHFE", "target_weight": 0.25,
            "root_symbol": "RB", "spread_group_id": "G1", "leg_id": "near",
        },
        {
            "timestamp_utc": "2025-03-04T07:00:00Z", "session_id": "2025-03-04",
            "instrument_id": "RB2510.SHFE", "target_weight": -0.25,
            "root_symbol": "RB", "spread_group_id": "G1", "leg_id": "far",
        },
    ]


def _resign_dir(out_dir: Path, bundle: StrategyBundle, artifacts: tuple[DeployArtifactEntry, ...], metadata: dict) -> None:
    resigned = tuple(
        DeployArtifactEntry(e.path, sha256_file(out_dir / e.path), e.artifact_type, (out_dir / e.path).stat().st_size)
        for e in artifacts
    )
    _resign_manifest_dir(out_dir, bundle=bundle, artifacts=resigned, metadata=metadata)


@pytest.fixture
def reviewed_v2(tmp_path: Path):
    db, profile = _make_synthetic_cn_futures_db(tmp_path)
    slot = _make_cn_futures_slot()
    bundle, sources = _make_bundle(
        tmp_path, slot_id="cn_futures", frequency="1d", allow_short=True,
        benchmark_instrument=None, strategy_id="nere2766_review",
    )
    bundle = replace(bundle, calendar_hash=slot.calendar.calendar_hash, bundle_hash="")
    bdir, out = tmp_path / "bundle", tmp_path / "v2"
    write_strategy_bundle(bundle, bdir, source_files=sources)
    target, rows = SignalExportTarget(), _sample_futures_spread_positions()
    manifest = target.export(bdir, out, target_positions=rows, market_db=db, slot=slot)
    return target, bundle, bdir, out, db, slot, rows, manifest, profile


@pytest.mark.parametrize("bad_instrument", ["RB", "RB.SHFE"])
def test_signal_export_v2_futures_concrete_contract_and_root_rejection(
    tmp_path: Path, reviewed_v2, bad_instrument: str,
) -> None:
    """CE1: v2 futures package requires concrete contracts and rejects root symbols."""
    from targets.signal_export import SIGNAL_EXPORT_SCHEMA_VERSION_V2

    target, bundle, bdir, out_dir, db_path, slot, _, manifest, profile = reviewed_v2
    bad_positions = [{"timestamp_utc": "2025-03-03T07:00:00Z", "session_id": "2025-03-03", "instrument_id": bad_instrument, "target_weight": 0.5}]
    with pytest.raises(DeployTargetError) as exc:
        target.export(bdir, tmp_path / "bad_out", target_positions=bad_positions, market_db=db_path, slot=slot)
    assert exc.value.code == TARGET_BUNDLE_INVALID

    assert manifest.metadata["schema_version"] == SIGNAL_EXPORT_SCHEMA_VERSION_V2
    assert dict(manifest.metadata["market_identity"]) == {
        "db_id": profile.db_id, "profile_hash": profile.profile_hash,
        "calendar_hash": slot.calendar.calendar_hash, "slot_id": "cn_futures",
    }
    assert target.verify_alignment(bdir, out_dir, market_db=db_path, slot=slot).passed is True

    for fname in ("target_positions.jsonl", "trade_orders.jsonl"):
        (out_dir / fname).write_text((out_dir / fname).read_text(encoding="utf-8").replace("RB2505.SHFE", bad_instrument), encoding="utf-8")
    df = pd.read_parquet(out_dir / "target_positions.parquet")
    df["instrument_id"] = df["instrument_id"].replace("RB2505.SHFE", bad_instrument)
    df.sort_values(["timestamp_utc", "instrument_id"], kind="mergesort").reset_index(drop=True).to_parquet(out_dir / "target_positions.parquet", index=False)
    from targets.signal_export.schema import build_position_jsonl_records, compute_normalized_rows_sha256, read_jsonl_records
    from targets.signal_export.verifier import _validate_position_rows

    re_rows, re_opt_cols = _validate_position_rows(
        read_jsonl_records(out_dir / "target_positions.jsonl", label="target_positions.jsonl"),
        bundle=bundle, source_name="target_positions.jsonl",
    )
    meta = dict(manifest.metadata)
    prov = dict(meta["provenance"])
    prov["original_target_positions"] = {
        **prov["original_target_positions"],
        "sha256": compute_normalized_rows_sha256(build_position_jsonl_records(re_rows, re_opt_cols)),
    }
    meta["provenance"] = prov
    _resign_dir(out_dir, bundle, manifest.artifacts, meta)
    report = target.verify_alignment(bdir, out_dir, market_db=db_path, slot=slot)
    assert not report.passed and any(c.name == "market_identity" and not c.passed and "instrument_id" in c.reason for c in report.checks)


@pytest.mark.parametrize(
    "case_name,expected_field",
    [
        ("missing_calendar_hash", "calendar_hash"),
        ("missing_db_id", "db_id"),
        ("profile_hash_mismatch", "profile_hash"),
        ("unsupported_schema_version", "schema_version"),
        ("explicit_null_version", "schema_version"),
    ],
)
def test_signal_export_v2_market_identity_fail_closed(tmp_path: Path, reviewed_v2, case_name: str, expected_field: str) -> None:
    """CE2 & R1-#3: v2 verifier fails closed and names missing/mismatched fields or null schema_version."""
    target, bundle, bdir, out_dir, db_path, slot, rows, manifest, _ = reviewed_v2
    if case_name == "missing_calendar_hash":
        with pytest.raises(TypeError):
            target.export(bdir, out_dir, target_positions=rows, market_identity={})  # type: ignore[call-arg]
        with pytest.raises(DeployTargetError):
            target.export(bdir, out_dir, target_positions=rows, market_db=db_path)

    verify_db = db_path
    meta = {k: (dict(v) if k == "market_identity" else v) for k, v in manifest.metadata.items()}
    if case_name == "missing_calendar_hash":
        del meta["market_identity"]["calendar_hash"]
    elif case_name == "missing_db_id":
        del meta["market_identity"]["db_id"]
    elif case_name == "unsupported_schema_version":
        meta["schema_version"] = "signal_export.v99"
    elif case_name == "explicit_null_version":
        meta["schema_version"] = None
    else:
        verify_db, _ = _make_synthetic_cn_futures_db(tmp_path, "db_b.duckdb", calendar_coverage="2018-01-01..2026-12-31")
    if case_name != "profile_hash_mismatch":
        _resign_manifest_dir(out_dir, bundle=bundle, artifacts=manifest.artifacts, metadata=meta)

    report = target.verify_alignment(bdir, out_dir, market_db=verify_db, slot=slot)
    failed = [c for c in report.checks if not c.passed]
    assert not report.passed and failed and failed[0].name == "market_identity" and expected_field in failed[0].reason


@pytest.mark.parametrize("case,field", [("missing_slot", "calendar_hash"), ("wrong_profile", "profile_hash")])
def test_v2_requires_current_calendar_and_matching_slot_profile(tmp_path: Path, reviewed_v2, case: str, field: str) -> None:
    """R1-#2 (I2): v2 verification requires current slot and matching slot.market_db_profile."""
    target, _, bdir, out, db, slot, _, _, _ = reviewed_v2
    if case == "missing_slot":
        slot = None
    else:
        _, slot.market_db_profile = _make_synthetic_cn_futures_db(tmp_path, "other.duckdb", calendar_coverage="2018-01-01..2026-12-31")
    result = target.verify_alignment(bdir, out, market_db=db, slot=slot)
    assert not result.passed and any(not c.passed and field in c.reason for c in result.checks)


def test_v2_rejects_futures_root_in_liquidation_and_non_scalar_optional_str(tmp_path: Path, reviewed_v2) -> None:
    """R1-#4 (I6) & R1-#5: reject futures root in liquidation orders and non-scalar optional strings."""
    import numpy as np

    target, bundle, bdir, out, db, slot, rows, _, _ = reviewed_v2
    with pytest.raises(DeployTargetError, match="RB"):
        target.export(bdir, out, target_positions=rows, market_db=db, slot=slot, current_positions={"RB": 0.25})
    liq_out = tmp_path / "liquidation"
    manifest = target.export(bdir, liq_out, target_positions=rows, market_db=db, slot=slot, current_positions={"RB2501.SHFE": 0.25})
    assert target.verify_alignment(bdir, liq_out, market_db=db, slot=slot).passed is True
    orders = liq_out / "trade_orders.jsonl"
    orders.write_text(orders.read_text(encoding="utf-8").replace("RB2501.SHFE", "RB"), encoding="utf-8")
    _resign_dir(liq_out, bundle, manifest.artifacts, {**dict(manifest.metadata), "initial_positions": {"RB": 0.25}})
    result = target.verify_alignment(bdir, liq_out, market_db=db, slot=slot)
    assert not result.passed and any(not c.passed and "RB" in c.reason for c in result.checks)

    bad_rows = [dict(r) for r in rows]
    bad_rows[0]["root_symbol"] = np.array(["RB", "CU"])
    with pytest.raises(DeployTargetError, match="root_symbol"):
        target.export(bdir, tmp_path / "bad_scalar", target_positions=bad_rows, market_db=db, slot=slot)


@pytest.mark.parametrize("bad_case", ["single_leg", "incomplete_at_second_ts", "duplicate_leg_id", "unpaired_leg_id"])
def test_signal_export_spread_group_completeness_and_uniqueness(tmp_path: Path, reviewed_v2, bad_case: str) -> None:
    """CE3: spread groups require complete legs at every timestamp and unique leg_id per group."""
    target, bundle, bdir, out_dir, db_path, slot, rows, manifest, _ = reviewed_v2
    bad_rows = (
        [rows[0]] if bad_case == "single_leg"
        else rows[:3] if bad_case == "incomplete_at_second_ts"
        else [rows[0], {**rows[1], "leg_id": "near"}] if bad_case == "duplicate_leg_id"
        else [{**rows[0], "leg_id": None}]
    )
    with pytest.raises(DeployTargetError):
        target.export(bdir, tmp_path / f"bad_{bad_case}", target_positions=bad_rows, market_db=db_path, slot=slot)

    js_lines = [json.loads(line) for line in (out_dir / "target_positions.jsonl").read_text(encoding="utf-8").splitlines()]
    tampered = (
        [js_lines[0]] if bad_case == "single_leg"
        else js_lines[:3] if bad_case == "incomplete_at_second_ts"
        else [js_lines[0], {**js_lines[1], "leg_id": "near"}] if bad_case == "duplicate_leg_id"
        else [{**js_lines[0], "leg_id": None}, js_lines[1]]
    )
    (out_dir / "target_positions.jsonl").write_text("\n".join(json.dumps(r, separators=(",", ":")) for r in tampered) + "\n", encoding="utf-8")
    df = pd.DataFrame(tampered)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df.to_parquet(out_dir / "target_positions.parquet", index=False)
    _resign_dir(out_dir, bundle, manifest.artifacts, {**dict(manifest.metadata), "row_count": len(tampered)})
    report = target.verify_alignment(bdir, out_dir, market_db=db_path, slot=slot)
    assert not report.passed and any(c.name == "position_schema" and not c.passed for c in report.checks)


def test_signal_export_v2_i5_parity_and_i2_calendar_hash_isolation(tmp_path: Path, reviewed_v2) -> None:
    """CE4 (I5 / frozen pre-change baseline) & CE5 (I2): exact weight parity and calendar_hash isolation."""
    from utils.slots import resolve_slot_calendar_hash

    target, _, bdir, out_v2_night, db_path, slot_night, v2_rows, m_night, _ = reviewed_v2
    slot_day = _make_cn_futures_slot(with_night=False)
    v1_rows = [{k: v for k, v in r.items() if k not in ("root_symbol", "spread_group_id", "leg_id")} for r in v2_rows]
    out_v1, out_v2_day = tmp_path / "out_v1", tmp_path / "out_v2_day"
    m_v1 = target.export(bdir, out_v1, target_positions=v1_rows)

    # I5 / R1-#6: frozen pre-change baseline expectations + v1/v2 exact parity.
    expected = pd.DataFrame({
        "timestamp_utc": pd.to_datetime(["2025-03-03T07:00:00Z"] * 2 + ["2025-03-04T07:00:00Z"] * 2, utc=True),
        "instrument_id": ["RB2505.SHFE", "RB2510.SHFE"] * 2,
        "target_weight": [0.5, -0.5, 0.25, -0.25],
    })
    df_v1, df_v2 = pd.read_parquet(out_v1 / "target_positions.parquet"), pd.read_parquet(out_v2_night / "target_positions.parquet")
    pd.testing.assert_frame_equal(df_v2[expected.columns], expected, check_exact=True)
    pd.testing.assert_frame_equal(
        df_v1[["timestamp_utc", "session_id", "instrument_id", "target_weight", "side"]],
        df_v2[["timestamp_utc", "session_id", "instrument_id", "target_weight", "side"]],
        check_exact=True,
    )
    assert (out_v1 / "trade_orders.jsonl").read_text(encoding="utf-8") == (out_v2_night / "trade_orders.jsonl").read_text(encoding="utf-8")
    assert "schema_version" not in m_v1.metadata and target.verify_alignment(bdir, out_v1).passed is True

    # I2: removing night session changes calendar_hash; verifier rejects old hash against new calendar.
    cal_night, cal_day = resolve_slot_calendar_hash(slot_night), resolve_slot_calendar_hash(slot_day)
    assert cal_night != cal_day
    assert m_night.metadata["market_identity"]["calendar_hash"] == cal_night
    assert target.verify_alignment(bdir, out_v2_night, market_db=db_path, slot=slot_night).passed is True
    with pytest.raises(DeployTargetError, match="calendar_hash"):
        target.export(bdir, out_v2_day, target_positions=v2_rows, market_db=db_path, slot=slot_day)
    assert not out_v2_day.exists()
    mismatch = target.verify_alignment(bdir, out_v2_night, market_db=db_path, slot=slot_day)
    failed = [c for c in mismatch.checks if not c.passed]
    assert not mismatch.passed and failed and failed[0].name == "market_identity" and "calendar_hash" in failed[0].reason


def _write_harness_v2_fixture(tmp_path: Path, *, with_night: bool = True, db_id: str = "cn_futures_v2",
                              db_name: str = "cn_futures_a.duckdb",
                              calendar_coverage: str = "2025-01-01..2025-12-31") -> tuple[Path, Path, object]:
    import duckdb
    from tests.market_db_samples import declare_futures_bars

    db_path = tmp_path / db_name
    with duckdb.connect(str(db_path)) as conn:
        profile = declare_futures_bars(
            conn, "SHFE", db_id=db_id, allowed_slot_providers=("duckdb_table",),
            calendar_id="CN_FUTURES_TEST", calendar_source="custom_sessions",
            calendar_coverage=calendar_coverage,
        )
        conn.execute(
            """CREATE TABLE bars (instrument_id VARCHAR, timestamp TIMESTAMP,
               open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE)"""
        )
        conn.execute("INSERT INTO bars VALUES ('RB2505.SHFE', TIMESTAMP '2025-03-03 15:00:00', 3500, 3510, 3490, 3505, 100)")
    segments = (
        [{"open": "21:00", "close": "23:00", "open_day_offset": -1, "close_day_offset": -1},
         {"open": "09:00", "close": "15:00"}]
        if with_night else [{"open": "09:00", "close": "15:00"}]
    )
    slot_doc = {
        "schema_version": 1, "slot_id": "cn_futures", "market_domain": "cn_futures",
        "calendar": {"provider": "custom_sessions", "options": {
            "calendar_id": "CN_FUTURES_TEST", "start": "2025-03-03", "end": "2025-03-07",
            "custom_sessions": {"timezone": "Asia/Shanghai", "weekdays": [0, 1, 2, 3, 4], "segments": segments},
        }},
        "bar_feed": {"provider": "duckdb_table", "options": {
            "table": "bars", "frequency": "1d", "timestamp_anchor": "bar_end",
            "source_timezone": "Asia/Shanghai", "volume_mode": "interval", "data_version": "fixture",
            "column_mapping": {c: c for c in ("instrument_id", "timestamp", "open", "high", "low", "close", "volume")},
        }},
        "universe": {"provider": "static", "options": {"instruments": {
            "RB2505.SHFE": {"asset_class": "futures", "currency": "CNY", "expiry_date": "2025-05-15"},
            "RB2510.SHFE": {"asset_class": "futures", "currency": "CNY", "expiry_date": "2025-10-15"},
        }}},
        "aux_features": {"provider": "none", "options": {}},
        "microstructure": {"provider": "open", "options": {}},
        "execution_profile": {
            "entry_price_field": "close", "exit_price_field": "close", "min_entry_offset_bars": 0,
            "exit_adjustment": 0, "return_unit": "decimal", "gap_rule": "endpoints_only",
            "boundary_policy": "cross_session", "allow_short": True,
        },
    }
    slot_path = tmp_path / f"slot_{'night' if with_night else 'day'}.json"
    slot_path.write_text(json.dumps(slot_doc), encoding="utf-8")
    return db_path, slot_path, profile


def _run_deploy_cli(argv: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict, int]:
    from tools.agent_harness.handlers.deploy import handle_deploy
    from tools.agent_harness.parser import build_parser

    monkeypatch.setenv("ALPHAKILN_OUTPUTS_DIR", str(tmp_path / "harness_runs"))
    args = build_parser().parse_args(argv)
    return handle_deploy(args)


def _freeze_bundle_calendar(bundle: StrategyBundle, db_id: str, slot_path: Path, base_dir: Path) -> tuple[StrategyBundle, str]:
    from slots.research import open_research_slot, resolve_research_slot
    from utils.slots import resolve_slot_calendar_hash

    cfg, resolved_base = resolve_research_slot(str(slot_path), None, base_dir)
    with open_research_slot(db_id, cfg, resolved_base) as (slot, _):
        cal_hash = resolve_slot_calendar_hash(slot)
    return replace(bundle, calendar_hash=cal_hash, bundle_hash=""), cal_hash


def test_harness_signal_export_v2_roundtrip_and_v1_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CE1 & CE4: harness v2 export/verify roundtrip and v1 compatibility default."""
    from utils.market_db import open_market_db
    from slots.research import open_research_slot, resolve_research_slot
    from utils.slots import resolve_slot_calendar_hash

    db_path, slot_night, _ = _write_harness_v2_fixture(tmp_path, with_night=True)
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {"cn_futures_v2": str(db_path)}}))
    bundle, sources = _make_bundle(
        tmp_path, slot_id="cn_futures", frequency="1d", allow_short=True,
        benchmark_instrument=None, strategy_id="nere2776_harness",
    )
    bundle, expected_cal_hash = _freeze_bundle_calendar(bundle, "cn_futures_v2", slot_night, tmp_path)
    bdir, pos_path = tmp_path / "bundle", tmp_path / "positions.jsonl"
    write_strategy_bundle(bundle, bdir, source_files=sources)
    pos_path.write_text(
        "\n".join(json.dumps(r, separators=(",", ":")) for r in _sample_futures_spread_positions()) + "\n",
        encoding="utf-8",
    )

    out_v2 = tmp_path / "out_v2"
    res, code = _run_deploy_cli([
        "export-strategy", "--target", "signal_export", "--bundle-dir", str(bdir),
        "--output-dir", str(out_v2), "--target-positions", str(pos_path),
        "--market-db", "cn_futures_v2", "--slot", str(slot_night),
    ], tmp_path, monkeypatch)
    assert code == 0 and res["execution"]["status"] == "succeeded"
    manifest_meta = res["metrics"]["deploy_manifest"]["metadata"]
    assert manifest_meta["schema_version"] == "signal_export.v2"

    with open_market_db("cn_futures_v2", read_only=True) as (_, expected_profile, _):
        pass
    assert manifest_meta["market_identity"] == {
        "db_id": expected_profile.db_id,
        "profile_hash": expected_profile.profile_hash,
        "calendar_hash": expected_cal_hash,
        "slot_id": "cn_futures",
    }

    vres, vcode = _run_deploy_cli([
        "verify-target-alignment", "--target", "signal_export", "--bundle-dir", str(bdir),
        "--artifact-dir", str(out_v2), "--market-db", "cn_futures_v2", "--slot-config", str(slot_night),
    ], tmp_path, monkeypatch)
    assert vcode == 0 and vres["metrics"]["alignment_report"]["passed"] is True

    # CE4: omitting both flags keeps historical v1 output intact.
    out_v1 = tmp_path / "out_v1"
    v1_res, v1_code = _run_deploy_cli([
        "export-strategy", "--target", "signal_export", "--bundle-dir", str(bdir),
        "--output-dir", str(out_v1), "--target-positions", str(pos_path),
    ], tmp_path, monkeypatch)
    assert v1_code == 0
    v1_meta = v1_res["metrics"]["deploy_manifest"]["metadata"]
    src = v1_meta["provenance"]["original_target_positions"]
    assert Path(src["path"]).name == pos_path.name
    assert src["sha256"] == sha256_file(pos_path)
    assert src["source"] == "explicit_file" and src["path"] == pos_path.name
    r = SignalExportTarget().verify_alignment(bdir, out_v1)
    assert r.passed and r.metrics["provenance"]["original_target_positions"] == src
    assert "schema_version" not in v1_meta and "market_identity" not in v1_meta
    v1_vres, v1_vcode = _run_deploy_cli([
        "verify-target-alignment", "--target", "signal_export", "--bundle-dir", str(bdir),
        "--artifact-dir", str(out_v1),
    ], tmp_path, monkeypatch)
    assert v1_vcode == 0 and v1_vres["metrics"]["alignment_report"]["passed"] is True
    v1_verify_args = [
        "verify-target-alignment", "--target", "signal_export", "--bundle-dir", str(bdir),
        "--artifact-dir", str(out_v1), "--require-reference",
    ]
    required, required_code = _run_deploy_cli(v1_verify_args, tmp_path, monkeypatch)
    required_report = required["metrics"]["alignment_report"]
    assert required_code == 4 and required_report["error_code"] == TARGET_SIGNAL_SOURCE_MISSING
    assert required_report["metrics"]["verification_levels"]["L3"]["status"] == "not_executed"
    aligned, aligned_code = _run_deploy_cli(
        v1_verify_args + ["--reference-positions", str(pos_path)], tmp_path, monkeypatch,
    )
    assert aligned_code == 0
    assert aligned["metrics"]["alignment_report"]["metrics"]["reference_sources"] == ["external_explicit"]

    (bdir / bundle.backtest_returns.path).write_text("modified", encoding="utf-8")
    tampered, tampered_code = _run_deploy_cli(v1_verify_args, tmp_path, monkeypatch)
    assert tampered_code == 4
    assert tampered["metrics"]["alignment_report"]["metrics"]["verification_levels"]["L1"]["status"] == "executed_failed"


@pytest.mark.parametrize("mismatch_kind,expected_token", [
    ("slot_no_night", "calendar_hash"),
    ("other_db", "profile_hash"),
])
def test_harness_signal_export_v2_verify_detects_slot_or_db_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mismatch_kind: str, expected_token: str,
) -> None:
    """CE2 (I2): verify-target-alignment fails closed on calendar_hash or profile_hash mismatch."""
    db_a, slot_night, _ = _write_harness_v2_fixture(tmp_path, with_night=True, db_name="db_a.duckdb")
    db_b, slot_day, _ = _write_harness_v2_fixture(
        tmp_path, with_night=False, db_name="db_b.duckdb", calendar_coverage="2018-01-01..2026-12-31",
    )
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {"cn_futures_v2": str(db_a)}}))
    bundle, sources = _make_bundle(
        tmp_path, slot_id="cn_futures", frequency="1d", allow_short=True,
        benchmark_instrument=None, strategy_id=f"nere2776_{mismatch_kind}",
    )
    bundle, _ = _freeze_bundle_calendar(bundle, "cn_futures_v2", slot_night, tmp_path)
    bdir, pos_path, out_v2 = tmp_path / "bundle", tmp_path / "positions.jsonl", tmp_path / "out_v2"
    write_strategy_bundle(bundle, bdir, source_files=sources)
    pos_path.write_text(
        "\n".join(json.dumps(r, separators=(",", ":")) for r in _sample_futures_spread_positions()) + "\n",
        encoding="utf-8",
    )
    _, code = _run_deploy_cli([
        "export-strategy", "--target", "signal_export", "--bundle-dir", str(bdir),
        "--output-dir", str(out_v2), "--target-positions", str(pos_path),
        "--market-db", "cn_futures_v2", "--slot", str(slot_night),
    ], tmp_path, monkeypatch)
    assert code == 0

    verify_slot = slot_day if mismatch_kind == "slot_no_night" else slot_night
    if mismatch_kind == "other_db":
        monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {"cn_futures_v2": str(db_b)}}))
    vres, vcode = _run_deploy_cli([
        "verify-target-alignment", "--target", "signal_export", "--bundle-dir", str(bdir),
        "--artifact-dir", str(out_v2), "--market-db", "cn_futures_v2", "--slot", str(verify_slot),
    ], tmp_path, monkeypatch)
    assert vcode == 4 and vres["metrics"]["alignment_report"]["passed"] is False
    failed = [c for c in vres["metrics"]["alignment_report"]["checks"] if not c["passed"]]
    assert failed and failed[0]["name"] == "market_identity" and expected_token in failed[0]["reason"]


@pytest.mark.parametrize("case,extra_args,expected_token", [
    ("only_market_db", ["--market-db", "cn_futures_v2"], "--slot"),
    ("only_slot", ["--slot", "{slot}"], "--market-db"),
    ("missing_db_id", ["--market-db", "no_such_db", "--slot", "{slot}"], "no_such_db"),
    ("missing_slot_file", ["--market-db", "cn_futures_v2", "--slot", "{missing_slot}"], "No such file"),
    ("jq_cloud_rejects_v2_flags", ["--market-db", "cn_futures_v2", "--slot", "{slot}"], "signal_export"),
])
def test_harness_signal_export_v2_fail_closed_preconditions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, extra_args: list[str], expected_token: str,
) -> None:
    """CE3: partial/invalid --market-db or --slot fails closed with no output package."""
    db_path, slot_night, _ = _write_harness_v2_fixture(tmp_path, with_night=True)
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {"cn_futures_v2": str(db_path)}}))
    bundle, sources = _make_bundle(
        tmp_path, slot_id="cn_futures", frequency="1d", allow_short=True,
        benchmark_instrument=None, strategy_id=f"nere2776_{case}",
    )
    bdir, pos_path, out_dir = tmp_path / "bundle", tmp_path / "positions.jsonl", tmp_path / f"out_{case}"
    write_strategy_bundle(bundle, bdir, source_files=sources)
    pos_path.write_text(
        "\n".join(json.dumps(r, separators=(",", ":")) for r in _sample_futures_spread_positions()) + "\n",
        encoding="utf-8",
    )
    fmt = {"slot": str(slot_night), "missing_slot": str(tmp_path / "does_not_exist.yaml")}
    resolved_extra = [arg.format(**fmt) for arg in extra_args]
    target_name = "jq_cloud" if case == "jq_cloud_rejects_v2_flags" else "signal_export"
    argv = [
        "export-strategy", "--target", target_name, "--bundle-dir", str(bdir),
        "--output-dir", str(out_dir), *resolved_extra,
    ]
    if target_name == "signal_export":
        argv.extend(["--target-positions", str(pos_path)])
    res, code = _run_deploy_cli(argv, tmp_path, monkeypatch)
    assert code == 2 and res["execution"]["status"] == "failed"
    assert any(expected_token in str(err) for err in res["execution"]["errors"])
    assert not out_dir.exists()
    if case in ("only_market_db", "only_slot"):
        vres, vcode = _run_deploy_cli([
            "verify-target-alignment", "--target", "signal_export", "--bundle-dir", str(bdir),
            "--artifact-dir", str(out_dir), *resolved_extra,
        ], tmp_path, monkeypatch)
        assert vcode == 2 and any(expected_token in str(err) for err in vres["execution"]["errors"])


@pytest.mark.parametrize("nested", [False, True], ids=["standalone-pack", "nested-pack"])
def test_harness_v2_rejects_bundle_calendar_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], nested: bool,
) -> None:
    """R1-#1 (I2): harness v2 export & verify reject slot calendar_hash conflicting with bundle."""
    db, night, _ = _write_harness_v2_fixture(tmp_path, with_night=True)
    _, day, _ = _write_harness_v2_fixture(tmp_path, with_night=False, db_name="other.duckdb")
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {"cn_futures_v2": str(db)}}))
    bundle, sources = _make_bundle(
        tmp_path, slot_id="cn_futures", frequency="1d", allow_short=True, benchmark_instrument=None,
    )
    bundle, _ = _freeze_bundle_calendar(bundle, "cn_futures_v2", night, tmp_path)
    bdir, pos, out = (tmp_path / name for name in ("bundle", "positions.jsonl", "out"))
    write_strategy_bundle(bundle, bdir, source_files=sources)
    pos.write_text("".join(json.dumps(r) + "\n" for r in _sample_futures_spread_positions()), encoding="utf-8")

    result, code = _run_deploy_cli([
        "export-strategy", "--target", "signal_export", "--bundle-dir", str(bdir),
        "--output-dir", str(out), "--target-positions", str(pos),
        "--market-db", "cn_futures_v2", "--slot", str(day),
    ], tmp_path, monkeypatch)
    assert code == 2 and not out.exists()
    assert "calendar_hash" in str(result["execution"]["errors"])

    # Re-create a legacy pack whose market identity matched its execution slot
    # while its research provenance came from a different calendar.
    from tools.agent_harness import cli
    from tools.agent_harness.handlers import _backtest_config as bt_cfg
    from slots.research import open_research_slot, resolve_research_slot

    oob_out = bdir / "signal_export" if nested else tmp_path / "oob_day"
    cfg_night, base_night = resolve_research_slot(str(night), None, tmp_path)
    with open_research_slot("cn_futures_v2", cfg_night, base_night) as (slot_night_obj, _):
        manifest = SignalExportTarget().export(
            bdir, oob_out, target_positions=_sample_futures_spread_positions(),
            market_db="cn_futures_v2", slot=slot_night_obj,
        )
    cfg_day, base_day = resolve_research_slot(str(day), None, tmp_path)
    with open_research_slot("cn_futures_v2", cfg_day, base_day) as (slot_day_obj, _):
        day_hash = slot_day_obj.calendar.calendar_hash
    identity = {**manifest.metadata["market_identity"], "calendar_hash": day_hash}
    if not nested:
        capsys.readouterr()
        monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *_args: slot_day_obj)
        rc = cli.main(["backtest", "--bundle", str(oob_out),
                       "--output-root", str(tmp_path / "backtest-out"), "--dry-run"])
        backtest = json.loads(capsys.readouterr().out)
        assert rc != 0 and backtest["ok"] is False and "Resolved calendar_hash" in backtest["error"]["message"]
    _resign_manifest_dir(oob_out, bundle=bundle, artifacts=manifest.artifacts,
                         metadata={**manifest.metadata, "market_identity": identity})
    verify_args = [
        "verify-target-alignment", "--target", "signal_export", "--bundle-dir", str(bdir),
        "--artifact-dir", str(oob_out), "--market-db", "cn_futures_v2", "--slot", str(day),
    ]
    vres, vcode = _run_deploy_cli(verify_args, tmp_path, monkeypatch)
    assert vcode == 4 and vres["metrics"]["alignment_report"]["passed"] is False
    assert any(not c["passed"] and "calendar_hash" in c["reason"] for c in vres["metrics"]["alignment_report"]["checks"])
    vres, vcode = _run_deploy_cli(verify_args + ["--require-reference"], tmp_path, monkeypatch)
    report = vres["metrics"]["alignment_report"]
    assert vcode == 4 and report["error_code"] == TARGET_ALIGNMENT_MISMATCH
    assert report["metrics"]["verification_levels"]["L2"]["status"] == "executed_failed"
    assert report["metrics"]["verification_levels"]["L3"]["status"] == "not_executed"

    if nested:
        provenance = manifest.metadata["provenance"]
        provenance = {**provenance, "inputs": {**provenance["inputs"], "calendar_hash": day_hash}}
        _resign_manifest_dir(oob_out, bundle=bundle, artifacts=manifest.artifacts,
                             metadata={**manifest.metadata, "market_identity": identity, "provenance": provenance})

    capsys.readouterr()
    monkeypatch.setattr(bt_cfg, "_resolve_slot", lambda *_args: slot_day_obj)
    rc = cli.main(["backtest", "--bundle", str(bdir if nested else oob_out),
                   "--output-root", str(tmp_path / "backtest-out"), "--dry-run"])
    backtest = json.loads(capsys.readouterr().out)
    assert rc != 0 and backtest["ok"] is False and "calendar_hash" in backtest["error"]["message"]


@pytest.mark.parametrize(("case", "error"), [
    ("matching", ""),
    ("calendar_mismatch", "calendar_hash"),
    ("invalid_bundle", "Failed to parse StrategyBundle manifest"),
])
def test_colocated_calendar(tmp_path: Path, reviewed_v2, case: str, error: str) -> None:
    from tools.agent_harness import cli
    from tools.agent_harness.handlers import backtest

    target, bundle, root, _, db, night, rows, _, _ = reviewed_v2
    manifest = target.export(root, root, target_positions=rows, market_db=db, slot=night)
    slot = night
    if case == "calendar_mismatch":
        slot = _make_cn_futures_slot(with_night=False)
        calendar_hash = slot.calendar.calendar_hash
        provenance = manifest.metadata["provenance"]
        metadata = {
            **manifest.metadata,
            "market_identity": {**manifest.metadata["market_identity"], "calendar_hash": calendar_hash},
            "provenance": {**provenance, "inputs": {**provenance["inputs"], "calendar_hash": calendar_hash}},
        }
        _resign_manifest_dir(root, bundle=bundle, artifacts=manifest.artifacts, metadata=metadata)
    elif case == "invalid_bundle":
        (root / "manifest.json").write_text("{", encoding="utf-8")

    alignment = target.verify_alignment(root, root, market_db=db, slot=slot)
    assert alignment.passed is (not error)
    args = cli.build_parser().parse_args([
        "backtest", "--bundle", str(root), "--output-root", str(tmp_path / "out"), "--dry-run",
    ])
    args.slot = slot
    result = backtest._handle_backtest(args)
    assert result.ok is (not error)
    if error:
        assert error in result.error["message"]


@pytest.mark.parametrize("field", ["factors", "model_artifacts"])
def test_colocated_null_list(tmp_path, reviewed_v2, field):
    from tools.agent_harness import cli
    from tools.agent_harness.handlers import backtest
    target, _, root, _, db, night, rows, _, _ = reviewed_v2
    target.export(root, root, target_positions=rows, market_db=db, slot=night)
    path = root / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data[field] = None
    path.write_text(json.dumps(data), encoding="utf-8")
    dest = tmp_path / "result.json"
    args = cli.build_parser().parse_args(["backtest", "--bundle", str(root),
        "--output-root", str(tmp_path / "out"), "--json-out", str(dest), "--dry-run"])
    args.slot = night
    result = backtest._handle_backtest(args)
    assert not result.ok and result.exit_code != 0
    saved = json.loads(dest.read_text(encoding="utf-8"))
    assert saved["ok"] is False and saved["summary"]["reason"] == "backend_failed"


@pytest.mark.parametrize("overlap_kind", ["direct_db", "symlink_db", "symlink_sidecar"])
def test_harness_v2_rejects_output_overlapping_market_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overlap_kind: str,
) -> None:
    """R1-#2: harness v2 export refuses to overwrite read-only market_db or its profile sidecar."""
    from utils.market_db.storage import market_db_sidecar_path

    db_name = "target_positions.parquet" if overlap_kind == "direct_db" else "cn_futures_ro.duckdb"
    db_path, slot_night, _ = _write_harness_v2_fixture(tmp_path, with_night=True, db_name=db_name)
    before_bytes = db_path.read_bytes()
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {"cn_futures_v2": str(db_path)}}))
    bundle, sources = _make_bundle(
        tmp_path, slot_id="cn_futures", frequency="1d", allow_short=True,
        benchmark_instrument=None, strategy_id=f"nere2776_overlap_{overlap_kind}",
    )
    bundle, _ = _freeze_bundle_calendar(bundle, "cn_futures_v2", slot_night, tmp_path)
    bdir, pos = tmp_path / "bundle", tmp_path / "positions.jsonl"
    write_strategy_bundle(bundle, bdir, source_files=sources)
    pos.write_text("".join(json.dumps(r) + "\n" for r in _sample_futures_spread_positions()), encoding="utf-8")

    if overlap_kind == "direct_db":
        out_dir = tmp_path
    else:
        out_dir = tmp_path / f"out_{overlap_kind}"
        out_dir.mkdir()
        target_file = db_path if overlap_kind == "symlink_db" else market_db_sidecar_path(db_path)
        (out_dir / "deploy_manifest.json").symlink_to(target_file)

    res, code = _run_deploy_cli([
        "export-strategy", "--target", "signal_export", "--bundle-dir", str(bdir),
        "--output-dir", str(out_dir), "--target-positions", str(pos),
        "--market-db", "cn_futures_v2", "--slot", str(slot_night),
    ], tmp_path, monkeypatch)
    assert code == 2 and res["execution"]["status"] == "failed"
    assert res["metrics"]["error_code"] == TARGET_ARTIFACT_INTEGRITY_FAILED
    assert "overlaps read-only market database" in str(res["execution"]["errors"])
    assert db_path.read_bytes() == before_bytes


@pytest.mark.parametrize(("instrument_id", "should_pass"), [
    ("BTCUSDT.BINANCE", True),
    ("ETHUSDC.BINANCE", True),
    ("1000BONKUSDT.BINANCE", True),
    ("BTC-20260626.BINANCE", True),
    ("BTC-PERP.BINANCE", True),
    ("BTC-USDT-SWAP.BINANCE", True),
    ("BTC.BINANCE", False),
    ("USDT.BINANCE", False),
    ("RB888.BINANCE", False),
    ("RB8888.BINANCE", False),
    ("RB000.BINANCE", False),
    ("RB0000.BINANCE", False),
    ("NQ_CONT.BINANCE", False),
])
def test_signal_export_v2_crypto_futures_symbol_validation_nere3166(instrument_id: str, should_pass: bool) -> None:
    """C4: signal_export v2 accepts BTCUSDT/1000BONKUSDT/dated crypto contracts while blocking roots & continuous."""
    from targets.signal_export.schema import validate_instruments_for_market_profile
    from utils.market_db import MarketDbProfile

    profile = MarketDbProfile(
        schema_version=1, db_id="crypto_binance_perp_v1", market_domain="custom:crypto_binance_perp",
        allowed_slot_providers=("duckdb_table",), asset_classes=("futures",),
        timezone="UTC", calendar_id="UTC_24X7", calendar_source="builtin",
        calendar_coverage="2025-01-01..2026-12-31", exchanges=("BINANCE",),
        exchange_aliases={}, instrument_id_pattern=r"^[A-Z0-9_-]+\.BINANCE$",
        currency="USDT", frequencies=("1d", "1h"), session_views=("ETH", "RTH"),
        market_rules={"st_filter": False, "price_limit": False, "t_plus": 0},
        default_execution_profile="close_to_close", created_at_utc="2026-01-01T00:00:00Z",
    )
    if should_pass:
        validate_instruments_for_market_profile(
            [instrument_id], profile, source_name="target_positions", code=TARGET_BUNDLE_INVALID,
        )
    else:
        with pytest.raises(DeployTargetError) as exc:
            validate_instruments_for_market_profile(
                [instrument_id], profile, source_name="target_positions", code=TARGET_BUNDLE_INVALID,
            )
        assert exc.value.code == TARGET_BUNDLE_INVALID


def test_signal_export_v2_crypto_btcusdt_roundtrip_and_unknown_col_frozen_nere3166(tmp_path: Path) -> None:
    """C3/C4: End-to-end v2 signal_export with USDT + UTC_24X7 + BTCUSDT.BINANCE; v2 schema stays frozen."""
    from targets.signal_export import SIGNAL_EXPORT_SCHEMA_VERSION_V2
    from utils.market_db import MarketDbProfile, init_market_db
    from utils.session_calendar import SessionCalendar

    profile = MarketDbProfile(
        schema_version=1, db_id="crypto_perp_v2_e2e", market_domain="custom:crypto_perp_v2_e2e",
        allowed_slot_providers=("duckdb_table",), asset_classes=("futures",),
        timezone="UTC", calendar_id="UTC_24X7", calendar_source="builtin",
        calendar_coverage="2026-03-01..2026-03-31", exchanges=("BINANCE",),
        exchange_aliases={}, instrument_id_pattern=r"^[A-Z0-9_-]+\.BINANCE$",
        currency="USDT", frequencies=("1d",), session_views=("ETH", "RTH"),
        market_rules={"st_filter": False, "price_limit": False, "t_plus": 0},
        default_execution_profile="close_to_close", created_at_utc="2026-03-01T00:00:00Z",
    )
    db_path = tmp_path / "crypto_perp.duckdb"
    init_market_db(db_path, profile)
    cal = SessionCalendar("UTC_24X7", "2026-03-01", "2026-03-31")
    slot = SimpleNamespace(slot_id="crypto_perp_1d", calendar=cal, market_db_profile=profile)

    bundle, sources = _make_bundle(
        tmp_path, slot_id="crypto_perp_1d", frequency="1d", allow_short=True,
        benchmark_instrument=None, strategy_id="nere3166_crypto_v2",
    )
    bundle = replace(bundle, calendar_hash=cal.calendar_hash, bundle_hash="")
    bdir, out_dir = tmp_path / "bundle", tmp_path / "v2_out"
    write_strategy_bundle(bundle, bdir, source_files=sources)

    rows = [
        {"timestamp_utc": "2026-03-08T00:00:00Z", "session_id": "2026-03-08", "instrument_id": "BTCUSDT.BINANCE", "target_weight": 0.5},
        {"timestamp_utc": "2026-03-08T00:00:00Z", "session_id": "2026-03-08", "instrument_id": "1000BONKUSDT.BINANCE", "target_weight": -0.25},
    ]
    target = SignalExportTarget()
    manifest = target.export(bdir, out_dir, target_positions=rows, market_db=db_path, slot=slot)
    assert manifest.metadata["schema_version"] == SIGNAL_EXPORT_SCHEMA_VERSION_V2
    assert manifest.metadata["market_identity"]["profile_hash"] == profile.profile_hash
    assert target.verify_alignment(bdir, out_dir, market_db=db_path, slot=slot).passed is True

    # Unknown columns in signal_export.v2 remain strictly rejected (frozen schema).
    from targets.signal_export.schema import POSITION_BASE_OUTPUT_COLUMNS, read_jsonl_records, validate_market_identity_mapping
    from targets.signal_export.verifier import _validate_position_rows

    exported_df = pd.read_parquet(out_dir / "target_positions.parquet")
    assert tuple(exported_df.columns) == POSITION_BASE_OUTPUT_COLUMNS
    tampered_rows = [{**rec, "unexpected_extra_col": 123} for rec in read_jsonl_records(out_dir / "target_positions.jsonl", label="target_positions.jsonl")]
    with pytest.raises(DeployTargetError, match="unexpected fields"):
        _validate_position_rows(tampered_rows, bundle=bundle, source_name="target_positions.jsonl")
    with pytest.raises(DeployTargetError, match="unknown fields"):
        validate_market_identity_mapping(
            {**manifest.metadata["market_identity"], "unexpected_field": "x"},
            expected_slot_id="crypto_perp_1d",
        )


@pytest.mark.parametrize(("market_rel", "bad_symbol"), [
    ("config/markets/cn_futures/database.yaml", "RBUSDT.SHFE"),
    ("config/markets/cn_futures/database.yaml", "RB8888.SHFE"),
    ("config/markets/global_futures/database.yaml", "NQUSDT.CME"),
])
def test_traditional_futures_rejects_crypto_style_and_continuous_symbols_nere3166(
    market_rel: str, bad_symbol: str,
) -> None:
    """NERE-3166 R1-Blocker 2 (C4): Traditional dated-futures profiles reject crypto perp & continuous symbols."""
    from targets.contracts import DeployTargetError as ContractDeployTargetError
    from targets.signal_export.schema import validate_instruments_for_market_profile
    from utils.market_db import load_market_db_profile_yaml

    profile_path = Path(__file__).resolve().parents[1] / market_rel
    profile = load_market_db_profile_yaml(profile_path)
    with pytest.raises(ContractDeployTargetError, match="concrete contract"):
        validate_instruments_for_market_profile(
            [bad_symbol], profile, source_name="target_positions", code=TARGET_BUNDLE_INVALID,
        )


@pytest.mark.parametrize("bad", ["positions", "calendar"])
def test_signal_export_dry_run_rejects_invalid_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], bad: str,
) -> None:
    """NERE-3278 R1 P1-2: CLI and MCP signal_export --dry-run reject missing positions & mismatched calendar_hash."""
    import os
    from tools import _mcp_worker as worker, mcp_server
    from tools.agent_harness import cli

    db, slot, _ = _write_harness_v2_fixture(tmp_path)
    db_id = "cn_futures_v2"
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {db_id: str(db)}}))
    monkeypatch.setattr(
        mcp_server._WORKER, "call",
        lambda entrypoint, argv=(): worker._handle_request({
            "entrypoint": entrypoint, "argv": list(argv), "cwd": os.getcwd(), "env": dict(os.environ),
        }),
    )
    bundle, sources = _make_bundle(
        tmp_path, slot_id="cn_futures", frequency="1d",
        allow_short=True, benchmark_instrument=None,
    )
    bdir, positions, out = (tmp_path / name for name in ("bundle", "positions.jsonl", "out"))
    if bad == "positions":
        bundle, _ = _freeze_bundle_calendar(bundle, db_id, slot, tmp_path)
    else:
        positions.write_text("\n".join(map(json.dumps, _sample_futures_spread_positions())) + "\n", encoding="utf-8")
    write_strategy_bundle(bundle, bdir, source_files=sources)
    rc = cli.main([
        "export-strategy", "--target=signal_export", f"--bundle-dir={bdir}",
        f"--output-dir={out}", f"--market-db={db_id}", f"--slot={slot}",
        f"--target-positions={positions}", "--dry-run",
    ])
    payload = json.loads(capsys.readouterr().out)
    mcp_payload = mcp_server.export_strategy(
        str(bdir), "signal_export", str(out),
        market_db=db_id, slot=str(slot), target_positions=str(positions), dry_run=True,
    )
    assert rc == 2 and payload["ok"] is False and payload == mcp_payload and not out.exists()
    assert ("positions.jsonl" if bad == "positions" else "calendar_hash") in payload["error"]["message"]
