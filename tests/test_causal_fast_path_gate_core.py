"""Core causal fast-path gate, CLI integration, A-share CB1/CB2, futures, and capability dispatch tests."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest

from slots import build_slot_from_config
from slots.cn_futures import build_cn_futures_slot
from slots.global_futures import build_global_futures_slot
from test_slot_futures import _populate
from test_slot_pit_replay_fast_path import _build_minute_declarative_slot
from tools.agent_harness import cli as harness_cli
from backtest_and_analysis.evaluation.causal_gate import (
    CAUSAL_GATE_SCHEMA_VERSION,
    validate_causal_gate_evidence,
    verify_factor_causality,
)
from tools.agent_harness.run_result import execution_result, read_execution_result, validate_execution_result_payload
from utils.bars.futures_roll import build_roll_schedule
from utils.factor_base import FactorBase
from utils.factor_core.slot_execution_mode import (
    IncrementalRollingSpec,
    fast_path_request_status,
    resolve_slot_execution_mode,
    slot_has_historical_revision,
)
from utils.slots import ExecutionProfile, ProviderConfig, load_slot_config
from utils.time_axis import BarSchedule
from utils.session_calendar import SessionCalendar

import duckdb


from _causal_fast_path_gate_helpers import (
    EXAMPLE,
    REPO_ROOT,
    _BfillLookaheadFactor,
    _PIV,
    _US_5M_SESS_SPEC,
    _build_dense_declarative_slot,
    _factor_src,
    _gate_call,
    _make_dyn_5m_gate_slot,
    _reload_clean,
    _run_cli_inprocess,
    _setup_managed_gate,
    _track_cold_gates,
    _vc,
    _write_and_load_factor,
    _write_factor_module,
)


class _CausalVecFactor(FactorBase):
    CAUSAL_VECTORIZED = True

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        vals = self.session_rolling(data, "close", 4, min_periods=2, within_session=False)
        return data[["timestamp_utc", "instrument_id"]].assign(factor_value=vals)

    def _get_cache_inputs(self) -> dict:
        return {"kind": "causal_rolling_4"}


class _CausalBuiltinIncFactor(FactorBase):
    CAUSAL_VECTORIZED = False
    INCREMENTAL_ENGINE = IncrementalRollingSpec(
        column="close", window=4, min_periods=2, within_session=False
    )

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        vals = self.session_rolling(data, "close", 4, min_periods=2, within_session=False)
        return data[["timestamp_utc", "instrument_id"]].assign(factor_value=vals)

    def _get_cache_inputs(self) -> dict:
        return {"kind": "causal_inc_4"}


class _ShiftFutureLookaheadFactor(FactorBase):
    CAUSAL_VECTORIZED = True

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        ordered = data.sort_values(["instrument_id", "timestamp_utc"])
        vals = ordered.groupby("instrument_id", sort=False)["close"].shift(-1)
        return ordered[["timestamp_utc", "instrument_id"]].assign(
            factor_value=vals.reindex(data.index)
        )


class _CenterRollingLookaheadFactor(FactorBase):
    CAUSAL_VECTORIZED = True

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        ordered = data.sort_values(["instrument_id", "timestamp_utc"])
        vals = ordered.groupby("instrument_id", sort=False)["close"].transform(
            lambda s: s.rolling(5, min_periods=1, center=True).mean()
        )
        return ordered[["timestamp_utc", "instrument_id"]].assign(
            factor_value=vals.reindex(data.index)
        )


class _FullSampleZScoreLookaheadFactor(FactorBase):
    CAUSAL_VECTORIZED = True

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        ordered = data.sort_values(["instrument_id", "timestamp_utc"])
        vals = ordered.groupby("instrument_id", sort=False)["close"].transform(
            lambda s: (s - s.mean()) / s.std()
        )
        return ordered[["timestamp_utc", "instrument_id"]].assign(
            factor_value=vals.reindex(data.index)
        )


@pytest.mark.slow
def test_aux_features_historical_revision_detection(tmp_path: Path) -> None:
    # 1. Built-in 'none' aux_features and DeclarativeAuxFeatures must NOT be falsely downgraded.
    slot_none, _ = _build_dense_declarative_slot(tmp_path / "none", with_aux=False)
    slot_decl_aux, _ = _build_dense_declarative_slot(tmp_path / "decl", with_aux=True)

    for label, slot in [("none", slot_none), ("declarative_aux", slot_decl_aux)]:
        f = _CausalVecFactor(
            None, f"vec_{label}", "2026-01-05", "2026-01-06",
            stock_pool=["BTC-USD", "ETH-USD"], slot=slot,
            data_frequency="60min", analysis_mode="time_series",
        )
        has_rev, reason = slot_has_historical_revision(f)
        assert has_rev is False, f"{label} unexpectedly flagged: {reason}"
        mode, mode_reason = resolve_slot_execution_mode(f, FactorBase)
        assert mode == "vectorized"
        assert mode_reason == "auto_causal_vectorized"

    # 2. Custom aux_features without has_historical_revision=False must fall back to pit_replay.
    class _UnverifiedCustomAux:
        def read_aux_features(self, grid: pd.DataFrame, *, features):
            return grid[["instrument_id", "timestamp_utc", "session_id"]].assign(
                available_at_utc=grid["timestamp_utc"],
                **{feat: 1.0 for feat in features},
            )

    slot_custom_unverified = replace(slot_none, aux_features=_UnverifiedCustomAux())
    for req_mode in ("auto", "vectorized"):
        f_unv = _CausalVecFactor(
            None, "unv_aux", "2026-01-05", "2026-01-06",
            stock_pool=["BTC-USD", "ETH-USD"], slot=slot_custom_unverified,
            data_frequency="60min", analysis_mode="time_series",
            slot_execution_mode=req_mode,
        )
        has_rev, rev_reason = slot_has_historical_revision(f_unv)
        assert has_rev is True
        assert rev_reason == "unverified_aux_features"
        mode, mode_reason = resolve_slot_execution_mode(f_unv, FactorBase)
        assert mode == "pit_replay"
        assert mode_reason == "fallback_pit_replay:unverified_aux_features"
        f_unv.get_factor_values()
        assert f_unv.last_slot_execution_mode == "pit_replay"

    f_inc_unv = _CausalBuiltinIncFactor(
        None, "inc_unv_aux", "2026-01-05", "2026-01-06",
        stock_pool=["BTC-USD", "ETH-USD"], slot=slot_custom_unverified,
        data_frequency="60min", analysis_mode="time_series",
        slot_execution_mode="incremental",
    )
    assert resolve_slot_execution_mode(f_inc_unv, FactorBase) == (
        "pit_replay",
        "fallback_pit_replay:unverified_aux_features",
    )

    # 3. aux_features with explicit has_historical_revision=True must fall back to pit_replay.
    class _RevisingAux(_UnverifiedCustomAux):
        has_historical_revision = True

    slot_revising = replace(slot_none, aux_features=_RevisingAux())
    f_rev = _CausalVecFactor(
        None, "rev_aux", "2026-01-05", "2026-01-06",
        stock_pool=["BTC-USD", "ETH-USD"], slot=slot_revising,
        data_frequency="60min", analysis_mode="time_series",
        slot_execution_mode="vectorized",
    )
    assert slot_has_historical_revision(f_rev) == (True, "aux_features_has_historical_revision")
    assert resolve_slot_execution_mode(f_rev, FactorBase) == (
        "pit_replay",
        "fallback_pit_replay:aux_features_has_historical_revision",
    )
    gate_rev = verify_factor_causality(f_rev)
    assert gate_rev.ok is True
    assert gate_rev.causal_passed is None
    assert gate_rev.status == "blocked_historical_revision"
    assert gate_rev.resolved_mode == "pit_replay"
    assert gate_rev.fast_path_allowed is False
    validate_causal_gate_evidence(gate_rev.to_dict())

    # 4. Custom aux_features with explicit has_historical_revision=False is allowed.
    class _StaticCustomAux(_UnverifiedCustomAux):
        has_historical_revision = False

    slot_static_aux = replace(slot_none, aux_features=_StaticCustomAux())
    f_static = _CausalVecFactor(
        None, "static_aux", "2026-01-05", "2026-01-06",
        stock_pool=["BTC-USD", "ETH-USD"], slot=slot_static_aux,
        data_frequency="60min", analysis_mode="time_series",
        slot_execution_mode="vectorized",
    )
    assert slot_has_historical_revision(f_static) == (False, "immutable_no_revision")
    assert resolve_slot_execution_mode(f_static, FactorBase) == ("vectorized", "explicit_vectorized")

    # 5. Native futures slot (adjustment='none') uses _FuturesData as aux_features and must NOT regress.
    with duckdb.connect(config={"threads": 1}) as conn:
        _populate(conn, root="CU", exchange="SHFE", start="2026-01-05", end="2026-01-09", expiries=["2026-02", "2026-03"])
        build_roll_schedule(conn, product_roots=["CU"], start="2026-01-06", end="2026-01-09")
        fut_slot = build_cn_futures_slot(conn, product_root="CU", start="2026-01-05", end="2026-01-09", adjustment="none")
        f_fut = _CausalVecFactor(
            None, "fut_static", "2026-01-06", "2026-01-09",
            stock_pool=["CU"], slot=fut_slot,
            data_frequency="1d", analysis_mode="time_series",
        )
        assert slot_has_historical_revision(f_fut) == (False, "immutable_no_revision")


@pytest.mark.slow
def test_causal_vectorized_repositioned_as_request_and_gate_enforced(tmp_path: Path) -> None:
    slot, _ = _build_dense_declarative_slot(tmp_path)
    factor = _CausalVecFactor(
        None, "req_only", "2026-01-05", "2026-01-06",
        stock_pool=["BTC-USD", "ETH-USD"], slot=slot,
        data_frequency="60min", analysis_mode="time_series",
    )
    assert fast_path_request_status(factor, FactorBase) == (True, "vectorized", "auto_vectorized_requested")
    # Strict verification requirement blocks unverified CAUSAL_VECTORIZED=True declarations.
    assert resolve_slot_execution_mode(
        factor, FactorBase, require_causal_verification=True
    ) == ("pit_replay", "fallback_pit_replay:causal_verification_required")
    # Failed gate blocks fast path even without require_causal_verification.
    assert resolve_slot_execution_mode(
        factor, FactorBase, causal_verified=False
    ) == ("pit_replay", "fallback_pit_replay:causal_gate_failed")

    gate = verify_factor_causality(factor, n_truncations=3, n_pit_samples=4, seed=7)
    assert gate.ok is True
    assert gate.causal_passed is True
    assert gate.status == "passed"
    assert gate.fast_path_requested is True
    assert gate.fast_path_allowed is True
    assert gate.resolved_mode == "vectorized"
    assert gate.nan_mismatch_count == 0
    assert gate.failure_reason is None
    assert len(gate.truncation_cutoffs) == 3
    assert gate.adjustment_policy == "none" and "pit_replay_sample_comparison" in gate.checks_performed
    assert gate.pit_sample_cutoffs == gate.effective_pit_comparisons == ()
    validate_causal_gate_evidence(gate.to_dict())

    factor._require_causal_verification = True
    assert resolve_slot_execution_mode(factor, FactorBase) == ("vectorized", "auto_causal_vectorized")
    vec_df = factor.get_factor_values()
    assert factor.last_slot_execution_mode == "vectorized"
    pit_factor = _CausalVecFactor(
        None, "pit_ref", "2026-01-05", "2026-01-06",
        stock_pool=["BTC-USD", "ETH-USD"], slot=slot,
        data_frequency="60min", analysis_mode="time_series",
        slot_execution_mode="pit_replay",
    )
    pd.testing.assert_frame_equal(vec_df, pit_factor.get_factor_values(), check_exact=False, rtol=0, atol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("factor_cls", "dense"),
    [
        (_ShiftFutureLookaheadFactor, False),
        (_CenterRollingLookaheadFactor, False),
        (_BfillLookaheadFactor, False),
        (_BfillLookaheadFactor, True),
        (_FullSampleZScoreLookaheadFactor, False),
    ],
    ids=[
        "shift_minus_1",
        "rolling_center_true",
        "bfill_with_nans",
        "bfill_dense_nan_probe",
        "full_sample_zscore",
    ],
)
def test_lookahead_factors_with_wrong_causal_declaration_are_blocked(
    tmp_path: Path, factor_cls: type[FactorBase], dense: bool
) -> None:
    if dense:
        slot, _ = _build_dense_declarative_slot(tmp_path)
    else:
        slot = _build_minute_declarative_slot(
            tmp_path, days=("2026-01-05", "2026-01-06"), frequency="60min", with_gaps_and_nans=True
        )

    # Reject policy (default)
    bad_reject = factor_cls(
        None, "bad_reject", "2026-01-05", "2026-01-06",
        stock_pool=["BTC-USD", "ETH-USD"], slot=slot,
        data_frequency="60min", analysis_mode="time_series",
        slot_execution_mode="vectorized",
    )
    gate_reject = verify_factor_causality(bad_reject, n_truncations=3, n_pit_samples=4, seed=11, on_failure="reject")
    assert gate_reject.ok is False
    assert gate_reject.causal_passed is False
    assert gate_reject.status == "failed_rejected"
    assert gate_reject.fast_path_requested is True
    assert gate_reject.fast_path_allowed is False
    assert gate_reject.resolved_mode == "pit_replay"
    assert gate_reject.failure_reason is not None
    assert len(gate_reject.truncation_cutoffs) >= 1
    assert len(gate_reject.mismatched_samples) >= 1
    assert (gate_reject.nan_mismatch_count > 0) or (
        gate_reject.max_abs_diff is not None and gate_reject.max_abs_diff > 1e-12
    )
    validate_causal_gate_evidence(gate_reject.to_dict())
    # Applying gate result permanently blocks fast path on that factor instance.
    assert resolve_slot_execution_mode(bad_reject, FactorBase) == (
        "pit_replay",
        "fallback_pit_replay:causal_gate_failed",
    )

    # Fallback policy downgrades safely to pit_replay.
    bad_fallback = factor_cls(
        None, "bad_fallback", "2026-01-05", "2026-01-06",
        stock_pool=["BTC-USD", "ETH-USD"], slot=slot,
        data_frequency="60min", analysis_mode="time_series",
        slot_execution_mode="auto",
    )
    gate_fb = verify_factor_causality(bad_fallback, n_truncations=3, n_pit_samples=4, seed=11, on_failure="fallback")
    assert gate_fb.ok is True
    assert gate_fb.causal_passed is False
    assert gate_fb.status == "failed_fallback"
    assert gate_fb.fast_path_allowed is False
    assert gate_fb.resolved_mode == "pit_replay"
    assert bad_fallback.slot_execution_mode == "pit_replay"
    bad_fallback.get_factor_values()
    assert bad_fallback.last_slot_execution_mode == "pit_replay"


def test_incremental_and_panel_slot_fast_paths_verified_by_gate(tmp_path: Path) -> None:
    slot = _build_minute_declarative_slot(
        tmp_path, days=("2026-01-05", "2026-01-06"), frequency="60min", with_gaps_and_nans=True
    )
    inc_factor = _CausalBuiltinIncFactor(
        None, "inc_ok", "2026-01-05", "2026-01-06",
        stock_pool=["BTC-USD", "ETH-USD"], slot=slot,
        data_frequency="60min", analysis_mode="time_series",
    )
    inc_gate = verify_factor_causality(inc_factor, n_truncations=3, n_pit_samples=3, seed=5)
    assert inc_gate.ok is True
    assert inc_gate.causal_passed is True
    assert inc_gate.resolved_mode == "incremental"
    assert inc_gate.nan_mismatch_count == 0

    class _CausalPanelFactor(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self):
            return self._fetch_raw_data(["close", "volume"], table_name="price_data")

        def calculate_factor(self, data):
            return data.assign(val=data["close"] * data["volume"]).pivot(
                index="date", columns="code", values="val"
            )

    class _LookaheadPanelFactor(_CausalPanelFactor):
        def calculate_factor(self, data):
            wide = super().calculate_factor(data)
            return (wide - wide.mean(axis=0)) / wide.std(axis=0)

    good_panel = _CausalPanelFactor(
        None, "panel_ok", "2026-01-05", "2026-01-06",
        stock_pool=["BTC-USD"], slot=slot, data_frequency="60min", analysis_mode=None,
    )
    bad_panel = _LookaheadPanelFactor(
        None, "panel_bad", "2026-01-05", "2026-01-06",
        stock_pool=["BTC-USD"], slot=slot, data_frequency="60min", analysis_mode=None,
    )
    assert verify_factor_causality(good_panel, seed=3).causal_passed is True
    bad_panel_gate = verify_factor_causality(bad_panel, seed=3)
    assert bad_panel_gate.ok is False
    assert bad_panel_gate.causal_passed is False
    assert bad_panel_gate.resolved_mode == "pit_replay"


@pytest.mark.slow
def test_cli_verify_factor_causality_and_time_series_gate_integration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, slot_json = _build_dense_declarative_slot(tmp_path / "slot_env")
    good_py = _write_factor_module(
        tmp_path / "good_factor.py",
        """
class GoodRollingFactor(FactorBase):
    CAUSAL_VECTORIZED = True
    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        vals = self.session_rolling(data, "close", 3, min_periods=1, within_session=False)
        return data[["timestamp_utc", "instrument_id"]].assign(factor_value=vals)
""",
    )
    bad_py = _write_factor_module(
        tmp_path / "bad_factor.py",
        """
class BadShiftFactor(FactorBase):
    CAUSAL_VECTORIZED = True
    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        ordered = data.sort_values(["instrument_id", "timestamp_utc"])
        vals = ordered.groupby("instrument_id", sort=False)["close"].shift(-1)
        return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=vals.reindex(data.index))
""",
    )

    # 1. CLI dry-run (in-process)
    dry_proc = _run_cli_inprocess(
        capsys, monkeypatch,
        "verify-factor-causality", "--dry-run", "--factor", str(good_py), "--slot", str(slot_json),
        "--output-root", str(tmp_path / "out_dry"),
    )
    assert dry_proc.returncode == 0, dry_proc.stderr
    assert json.loads(dry_proc.stdout)["summary"]["reason"] == "dry_run"

    # 2. CLI verify-factor-causality passes causal factor (real subprocess smoke)
    ok_proc = subprocess.run(
        [
            sys.executable, "-m", "tools.agent_harness.cli",
            "verify-factor-causality", "--factor", str(good_py), "--slot", str(slot_json),
            "--frequency", "60min", "--start-date", "2026-01-05", "--end-date", "2026-01-06",
            "--output-root", str(tmp_path / "out_ok"),
        ],
        cwd=str(REPO_ROOT), text=True, capture_output=True, timeout=60, check=False,
    )
    assert ok_proc.returncode == 0, ok_proc.stderr
    ok_payload = json.loads(ok_proc.stdout)
    assert ok_payload["ok"] is True
    assert ok_payload["metrics"]["causal_gate"]["status"] == "passed"
    assert ok_payload["metrics"]["causal_gate"]["resolved_mode"] == "vectorized"

    # 3. CLI verify-factor-causality rejects shift(-1) with EXIT_QUALITY_GATE (4)
    rej_proc = _run_cli_inprocess(
        capsys, monkeypatch,
        "verify-factor-causality", "--factor", str(bad_py), "--slot", str(slot_json),
        "--frequency", "60min", "--start-date", "2026-01-05", "--end-date", "2026-01-06",
        "--output-root", str(tmp_path / "out_rej"),
    )
    assert rej_proc.returncode == harness_cli.EXIT_QUALITY_GATE, rej_proc.stderr
    rej_payload = json.loads(rej_proc.stdout)
    assert rej_payload["ok"] is False
    assert rej_payload["summary"]["reason"] == "causal_fast_path_gate_failed"
    assert rej_payload["metrics"]["causal_gate"]["status"] == "failed_rejected"
    assert rej_payload["metrics"]["causal_gate"]["failure_reason"] is not None

    # 4. CLI verify-factor-causality with --on-failure fallback succeeds safely in pit_replay
    fb_proc = _run_cli_inprocess(
        capsys, monkeypatch,
        "verify-factor-causality", "--factor", str(bad_py), "--slot", str(slot_json),
        "--frequency", "60min", "--start-date", "2026-01-05", "--end-date", "2026-01-06",
        "--on-failure", "fallback", "--output-root", str(tmp_path / "out_fb"),
    )
    assert fb_proc.returncode == 0, fb_proc.stderr
    fb_payload = json.loads(fb_proc.stdout)
    assert fb_payload["ok"] is True
    assert fb_payload["metrics"]["causal_gate"]["status"] == "failed_fallback"
    assert fb_payload["metrics"]["causal_gate"]["resolved_mode"] == "pit_replay"
    assert fb_payload["warnings"]

    # 5. single-factor-analysis -> time-series-analysis with --slot & --factor enforces gate end-to-end
    ts_cfg = tmp_path / "ts_cfg.json"
    ts_cfg.write_text(
        json.dumps(
            {
                "start_date": "2026-01-05",
                "end_date": "2026-01-06",
                "frequency": "60min",
                "horizons": [1, 2],
                "n_quantiles": 2,
                "min_ic_samples": 2,
                "min_cross_section_size": 2,
            }
        ),
        encoding="utf-8",
    )
    ts_bad = _run_cli_inprocess(
        capsys, monkeypatch,
        "single-factor-analysis",
        "--slot", str(slot_json),
        "--factor", str(bad_py),
        "--analysis-mode", "time_series",
        "--config", str(ts_cfg),
        "--output-root", str(tmp_path / "out_ts_bad"),
    )
    assert ts_bad.returncode == harness_cli.EXIT_QUALITY_GATE, ts_bad.stderr
    ts_bad_payload = json.loads(ts_bad.stdout)
    assert ts_bad_payload["ok"] is False
    assert ts_bad_payload["summary"]["reason"] == "causal_fast_path_gate_failed"
    assert ts_bad_payload["metrics"]["causal_gate"]["causal_passed"] is False

    ts_good = _run_cli_inprocess(
        capsys, monkeypatch,
        "single-factor-analysis",
        "--slot", str(slot_json),
        "--factor", str(good_py),
        "--analysis-mode", "time_series",
        "--config", str(ts_cfg),
        "--causal-gate-window-years", "full",
        "--output-root", str(tmp_path / "out_ts_good"),
    )
    assert ts_good.returncode == 0, f"stderr={ts_good.stderr}\nstdout={ts_good.stdout}"
    ts_good_payload = json.loads(ts_good.stdout)
    assert ts_good_payload["ok"] is True
    assert ts_good_payload["metrics"]["causal_gate"]["status"] == "passed"
    assert ts_good_payload["metrics"]["causal_gate"]["gate_window_years"] == "full"
    assert ts_good_payload["metrics"]["causal_gate"]["resolved_mode"] == "vectorized"

    ts_fallback = _run_cli_inprocess(
        capsys, monkeypatch,
        "single-factor-analysis",
        "--slot", str(slot_json),
        "--factor", str(bad_py),
        "--analysis-mode", "time_series",
        "--causal-gate-policy", "fallback",
        "--config", str(ts_cfg),
        "--output-root", str(tmp_path / "out_ts_fallback"),
    )
    assert ts_fallback.returncode == 0, f"stderr={ts_fallback.stderr}\nstdout={ts_fallback.stdout}"
    ts_fb_payload = json.loads(ts_fallback.stdout)
    assert ts_fb_payload["ok"] is True
    assert ts_fb_payload["metrics"]["causal_gate"]["status"] == "failed_fallback"
    assert ts_fb_payload["metrics"]["causal_gate"]["resolved_mode"] == "pit_replay"
    assert ts_fb_payload["warnings"]


@pytest.mark.slow
def test_run_result_and_run_analysis_main_causal_gate_contract(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    import run_analysis_main

    cfg = tmp_path / "cfg.json"
    cfg.write_text("{}", encoding="utf-8")
    res_path = tmp_path / "attempt" / "result.json"
    with execution_result(
        res_path, command="single-factor-analysis", run_id="r1", execution_id="attempt", config_path=cfg
    ) as payload:
        payload["execution"].update(expected=1, completed=1)
        payload["metrics"]["causal_gate"] = {
            "schema_version": CAUSAL_GATE_SCHEMA_VERSION,
            "ok": True,
            "causal_passed": True,
            "status": "passed",
            "fast_path_requested": True,
            "fast_path_allowed": True,
            "resolved_mode": "vectorized",
            "truncation_cutoffs": ["2026-01-05T12:00:00+00:00"],
            "pit_sample_cutoffs": ["2026-01-05T12:00:00+00:00"],
            "max_abs_diff": 0.0,
            "nan_mismatch_count": 0,
            "failure_reason": None,
        }
    loaded = read_execution_result(
        res_path, command="single-factor-analysis", run_id="r1", execution_id="attempt",
        source_sha256=harness_cli.config_sha256(cfg),
    )
    assert loaded["metrics"]["causal_gate"]["status"] == "passed"

    # Malformed causal_gate metadata is rejected by run_result contract.
    bad_payload = dict(loaded, metrics={"causal_gate": {"schema_version": "wrong"}})
    with pytest.raises(ValueError, match="causal_gate"):
        validate_execution_result_payload(bad_payload, require_identity=False)

    # _run_causal_gate_for_factor intercepts lookahead A-share factor declaring CAUSAL_VECTORIZED=True.
    raw_panel = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]),
            "code": ["000001.XSHE"] * 4,
            "close": [10.0, 11.0, 12.0, 13.0],
        }
    )

    class _AShareLookahead(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self):
            return raw_panel.copy()

        def calculate_factor(self, data):
            wide = data.pivot(index="date", columns="code", values="close")
            return wide.shift(-1)

    ashare_bad = _AShareLookahead(
        None, "ashare_bad", "2026-01-05", "2026-01-08",
        stock_pool=["000001.XSHE"], data_bindings={}, pit_enabled=False,
    )
    run_cfg: dict = {"causal_gate_policy": "reject"}
    with pytest.raises(Exception, match="Causal fast-path gate rejected"):
        run_analysis_main._run_causal_gate_for_factor(ashare_bad, run_cfg)
    assert run_cfg["_causal_gate_failure"]["causal_passed"] is False
    assert run_cfg["_causal_gate_failure"]["failure_reason"] == "lookahead_truncation_mismatch"
    assert run_cfg["_causal_gate_failure"]["resolved_mode"] == "rejected"

    # A-share panel factors have no pit_replay execution path, so fallback policy MUST still reject.
    ashare_fb = _AShareLookahead(
        None, "ashare_fb", "2026-01-05", "2026-01-08",
        stock_pool=["000001.XSHE"], data_bindings={}, pit_enabled=False,
    )
    gate_ashare_fb = verify_factor_causality(ashare_fb, on_failure="fallback", apply_to_factor=True)
    assert gate_ashare_fb.ok is False
    assert gate_ashare_fb.causal_passed is False
    assert gate_ashare_fb.status == "failed_rejected"
    assert gate_ashare_fb.fast_path_allowed is False
    assert gate_ashare_fb.resolved_mode == "rejected"
    assert gate_ashare_fb.resolved_reason.startswith("rejected_no_pit_replay:")
    assert ashare_fb.slot_execution_mode != "pit_replay"
    validate_causal_gate_evidence(gate_ashare_fb.to_dict())
    with pytest.raises(RuntimeError, match="no pit_replay fallback"):
        ashare_fb.get_factor_values()

    fb_cfg: dict = {"causal_gate_policy": "fallback"}
    with pytest.raises(Exception, match="Causal fast-path gate rejected"):
        run_analysis_main._run_causal_gate_for_factor(ashare_fb, fb_cfg)
    assert fb_cfg["_causal_gate_failure"]["status"] == "failed_rejected"
    assert fb_cfg["_causal_gate_failure"]["resolved_mode"] == "rejected"

    # End-to-end single-factor-analysis CLI with --causal-gate-policy fallback must reject A-share lookahead.
    ashare_py = _write_factor_module(
        tmp_path / "ashare_lookahead_factor.py",
        """
class AShareLookaheadCliFactor(FactorBase):
    CAUSAL_VECTORIZED = True

    def _get_raw_data_for_factor(self):
        return pd.DataFrame({
            "date": pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]),
            "code": ["000001.XSHE"] * 4,
            "close": [10.0, 11.0, 12.0, 13.0],
            "factor": [1.0, 1.0, 1.0, 1.0],
        })

    def calculate_factor(self, data):
        wide = data.pivot(index="date", columns="code", values="close")
        return wide.shift(-1)
""",
    )
    ashare_cfg = tmp_path / "ashare_cfg.json"
    ashare_db = tmp_path / "ashare_dummy.duckdb"
    with duckdb.connect(str(ashare_db)) as conn:
        conn.execute(
            "CREATE TABLE price_data_daily (code VARCHAR, date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, factor DOUBLE)"
        )
    ashare_cfg.write_text(
        json.dumps(
            {
                "duckdb_path": str(ashare_db),
                "start_date": "2026-01-05",
                "end_date": "2026-01-08",
                "code_list": ["000001.XSHE"],
                "use_dynamic_pools": False,
                "use_precomputed_returns": False,
                "max_workers": 1,
            }
        ),
        encoding="utf-8",
    )
    ashare_cli_proc = _run_cli_inprocess(
        capsys, monkeypatch,
        "single-factor-analysis",
        "--config", str(ashare_cfg),
        "--factor", str(ashare_py),
        "--causal-gate-policy", "fallback",
        "--output-root", str(tmp_path / "out_ashare_fb"),
    )
    assert ashare_cli_proc.returncode == harness_cli.EXIT_QUALITY_GATE, (
        f"stderr={ashare_cli_proc.stderr}\nstdout={ashare_cli_proc.stdout}"
    )
    ashare_cli_payload = json.loads(ashare_cli_proc.stdout)
    assert ashare_cli_payload["ok"] is False
    assert ashare_cli_payload["summary"]["reason"] == "causal_fast_path_gate_failed"


def test_causal_gate_non_blocking_diagnostics_and_time_series_helpers(tmp_path: Path) -> None:
    from tools.agent_harness.time_series_analysis import _default_slot_instruments, _evaluate_slot

    slot, slot_json = _build_dense_declarative_slot(tmp_path)

    # 1. Skipped statuses report causal_passed=None and pass evidence validation.
    class _UnmarkedFactor(FactorBase):
        CAUSAL_VECTORIZED = False

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"])

    unmarked = _UnmarkedFactor(
        None, "unmarked", "2026-01-05", "2026-01-06",
        stock_pool=["BTC-USD", "ETH-USD"], slot=slot,
        data_frequency="60min", analysis_mode="time_series",
    )
    skipped_gate = verify_factor_causality(unmarked)
    assert skipped_gate.status == "skipped_not_requested"
    assert skipped_gate.causal_passed is None
    validate_causal_gate_evidence(skipped_gate.to_dict())

    pit_req_gate = verify_factor_causality(unmarked, requested_mode="pit_replay")
    assert pit_req_gate.status == "skipped_pit_replay"
    assert pit_req_gate.causal_passed is None
    validate_causal_gate_evidence(pit_req_gate.to_dict())

    # 2. bfill_nan_probe records explicit skip reason when calculate_factor raises on NaN injection.
    class _NanProbeErrorFactor(FactorBase):
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            if data["close"].isna().any():
                raise ValueError("probe saw NaN")
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"])

    probe_err_factor = _NanProbeErrorFactor(
        None, "nan_err", "2026-01-05", "2026-01-06",
        stock_pool=["BTC-USD", "ETH-USD"], slot=slot,
        data_frequency="60min", analysis_mode="time_series",
    )
    probe_gate = verify_factor_causality(probe_err_factor, n_truncations=2, n_pit_samples=2, seed=3)
    assert not probe_gate.ok and probe_gate.causal_passed is False and not probe_gate.fast_path_allowed
    assert probe_gate.failure_reason == "bfill_nan_probe_skipped:ValueError"
    assert "bfill_nan_probe_skipped:ValueError" in probe_gate.checks_performed

    # 3. _default_slot_instruments inference across static, specs, root, and missing universe.
    from types import SimpleNamespace

    assert _default_slot_instruments(slot) == ["BTC-USD", "ETH-USD"]
    no_static_slot = SimpleNamespace(
        universe=SimpleNamespace(static=None, specs={"CL": {}, "NG": {}}),
        bar_feed=SimpleNamespace(root=None),
    )
    assert _default_slot_instruments(no_static_slot) == ["CL", "NG"]
    root_slot = SimpleNamespace(
        universe=SimpleNamespace(static=None, specs=None),
        bar_feed=SimpleNamespace(root="CU"),
    )
    assert _default_slot_instruments(root_slot) == ["CU"]
    empty_slot = SimpleNamespace(
        universe=SimpleNamespace(static=None, specs=None),
        bar_feed=SimpleNamespace(root=None),
    )
    with pytest.raises(ValueError, match="instruments must be provided"):
        _default_slot_instruments(empty_slot)

    # 4. time_series_analysis._evaluate_slot rejects unmapped session dates cleanly instead of producing NaT.
    bad_session_py = _write_factor_module(
        tmp_path / "bad_session_factor.py",
        """
class UnmappedSessionFactor(FactorBase):
    CAUSAL_VECTORIZED = False

    def __init__(self, *args, **kwargs):
        kwargs["output_frequency"] = "1d"
        super().__init__(*args, **kwargs)

    def get_factor_values(self, force_recalculate=False):
        return pd.DataFrame(
            {"BTC-USD": [1.0, 2.0]},
            index=pd.to_datetime(["2026-01-05", "2099-01-01"]),
        )
""",
    )
    with pytest.raises(ValueError, match="could not be mapped to Slot session timestamps"):
        _evaluate_slot(
            {
                "slot": str(slot_json),
                "factor_file": str(bad_session_py),
                "start_date": "2026-01-05",
                "end_date": "2026-01-06",
                "frequency": "60min",
                "instruments": ["BTC-USD"],
            },
            {"analysis_mode": "cross_sectional"},
        )


def test_ashare_causal_gate_fails_closed_for_unverified_and_lookahead_factors() -> None:
    from utils.factor_core.slot_execution_mode import _ACTIVE_ASHARE_PROBE_IDS, require_ashare_causal_gate

    raw_panel = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09"] * 2
            ),
            "code": ["000001.XSHE"] * 5 + ["000002.XSHE"] * 5,
            "close": [10.0, 11.0, 12.0, 13.0, 14.0, 20.0, 21.0, 22.0, 23.0, 24.0],
        }
    )

    class _CausalAShareFactor(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self):
            return raw_panel.copy()

        def calculate_factor(self, data):
            wide = data.pivot(index="date", columns="code", values="close").sort_index()
            return wide.pct_change(fill_method=None)

    class _LegacyAShareFactor(FactorBase):
        def _get_raw_data_for_factor(self):
            return raw_panel.copy()

        def calculate_factor(self, data):
            return data.pivot(index="date", columns="code", values="close").sort_index()

    class _FutureReturnAShareFactor(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self):
            return raw_panel.copy()

        def calculate_factor(self, data):
            prices = data.pivot(index="date", columns="code", values="close").sort_index()
            return prices.shift(-2) / prices.shift(-1) - 1.0

    # 1. Unverified CAUSAL_VECTORIZED=True A-share factor MUST fail closed on all direct evaluation entry points.
    unverified = _CausalAShareFactor(
        None, "ashare_unverified", "2026-01-05", "2026-01-09",
        stock_pool=["000001.XSHE", "000002.XSHE"], data_bindings={}, pit_enabled=False,
    )
    for method_name in ("get_factor_values", "get_factor_values_unfiltered", "_get_market_factor_values"):
        with pytest.raises(RuntimeError, match="verify_factor_causality"):
            getattr(unverified, method_name)()

    # apply_to_factor=False must leave the factor unverified and still blocked.
    preview_gate = verify_factor_causality(unverified, apply_to_factor=False)
    assert preview_gate.ok is True
    assert preview_gate.causal_passed is True
    assert getattr(unverified, "_causal_gate_passed", None) is None
    with pytest.raises(RuntimeError, match="verify_factor_causality"):
        unverified.get_factor_values()

    # Requesting slot_execution_mode="pit_replay" on A-share MUST fail closed (no pit_replay exists).
    pit_mode_ashare = _CausalAShareFactor(
        None, "ashare_pit_mode", "2026-01-05", "2026-01-09",
        stock_pool=["000001.XSHE", "000002.XSHE"], data_bindings={}, pit_enabled=False,
        slot_execution_mode="pit_replay",
    )
    rejected_pit = verify_factor_causality(pit_mode_ashare, apply_to_factor=True)
    assert rejected_pit.ok is False
    assert rejected_pit.causal_passed is False
    assert rejected_pit.status == "failed_rejected"
    assert rejected_pit.resolved_mode == "rejected"
    assert rejected_pit.failure_reason == "pit_replay_unsupported_on_panel"
    validate_causal_gate_evidence(rejected_pit.to_dict())
    with pytest.raises(RuntimeError, match="no pit_replay fallback"):
        pit_mode_ashare.get_factor_values()

    # 2. Legacy A-share factor without CAUSAL_VECTORIZED=True remains unaffected in direct calls,
    #    but enforces verification once _require_causal_verification=True is set.
    legacy = _LegacyAShareFactor(
        None, "ashare_legacy", "2026-01-05", "2026-01-09",
        stock_pool=["000001.XSHE", "000002.XSHE"], data_bindings={}, pit_enabled=False,
    )
    assert not legacy.get_factor_values().empty
    assert not legacy.get_factor_values_unfiltered().empty
    assert not legacy.get_factor_values_unfiltered_chunked(1).empty
    legacy._require_causal_verification = True
    for method_name, args in (
        ("get_factor_values", ()),
        ("get_factor_values_unfiltered", ()),
        ("get_factor_values_unfiltered_chunked", (1,)),
        ("_get_market_factor_values", ()),
    ):
        with pytest.raises(RuntimeError, match="verify_factor_causality"):
            getattr(legacy, method_name)(*args)

    # 3. Valid causal A-share factor passes verify_factor_causality(apply_to_factor=True) and evaluates normally.
    ok_gate = verify_factor_causality(unverified, apply_to_factor=True)
    assert ok_gate.ok is True
    assert ok_gate.causal_passed is True
    assert getattr(unverified, "_causal_gate_passed", None) is True
    df_filtered = unverified.get_factor_values()
    df_unfiltered = unverified.get_factor_values_unfiltered()
    assert not df_filtered.empty
    pd.testing.assert_frame_equal(df_filtered, df_unfiltered)

    # 4. Internal probe context allows re-entrant gate checks only during verify_factor_causality and cleans up on error.
    class _ProbeCheckAndErrorFactor(_CausalAShareFactor):
        def _get_raw_data_for_factor(self):
            require_ashare_causal_gate(self)
            raise RuntimeError("boom_in_raw_fetch")

    probe_err = _ProbeCheckAndErrorFactor(
        None, "ashare_probe_err", "2026-01-05", "2026-01-09",
        stock_pool=["000001.XSHE"], data_bindings={}, pit_enabled=False,
    )
    with pytest.raises(RuntimeError, match="boom_in_raw_fetch"):
        verify_factor_causality(probe_err, apply_to_factor=True)
    assert id(probe_err) not in _ACTIVE_ASHARE_PROBE_IDS.get()
    with pytest.raises(RuntimeError, match="verify_factor_causality"):
        probe_err.get_factor_values()

    # 5. Future-return factor (shift(-2)/shift(-1) - 1) cannot produce values with or without calling the gate.
    unverified_future = _FutureReturnAShareFactor(
        None, "ashare_future_unverified", "2026-01-05", "2026-01-09",
        stock_pool=["000001.XSHE", "000002.XSHE"], data_bindings={}, pit_enabled=False,
    )
    with pytest.raises(RuntimeError, match="verify_factor_causality"):
        unverified_future.get_factor_values()

    for policy in ("reject", "fallback"):
        checked_future = _FutureReturnAShareFactor(
            None, f"ashare_future_{policy}", "2026-01-05", "2026-01-09",
            stock_pool=["000001.XSHE", "000002.XSHE"], data_bindings={}, pit_enabled=False,
        )
        gate_res = verify_factor_causality(checked_future, on_failure=policy, apply_to_factor=True)
        assert gate_res.ok is False
        assert gate_res.causal_passed is False
        assert gate_res.status == "failed_rejected"
        assert gate_res.resolved_mode == "rejected"
        assert gate_res.failure_reason == "lookahead_truncation_mismatch"
        with pytest.raises(RuntimeError, match="no pit_replay fallback"):
            checked_future.get_factor_values()


@pytest.mark.slow
def test_ashare_causal_gate_rejects_factor_end_leak_and_accepts_causal_factors(tmp_path: Path) -> None:
    """Spec-First I1: causal gate rejects full-window factor_end leaks and passes causal A-share factors."""
    from calendar_test_support import seed_calendar
    from market_db_samples import declare_market_db
    from utils.pit import apply_pit_adjustment

    split_raw = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"] * 2),
        "code": ["000001.XSHE"] * 4 + ["000002.XSHE"] * 4,
        "close": [100.0, 102.0, 52.0, 53.0, 20.0, 21.0, 22.0, 23.0],
        "volume": [1000.0, 1000.0, 2000.0, 2000.0, 500.0, 500.0, 500.0, 500.0],
        "factor": [1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0],
    })
    const_factor_raw = split_raw.assign(factor=1.0)

    def _make_daily(raw_df, calc_fn, *, override_pit=False):
        attrs = {"CAUSAL_VECTORIZED": True, "_get_raw_data_for_factor": lambda self: raw_df.copy(), "calculate_factor": calc_fn}
        if override_pit:
            attrs["_apply_pit_adjustment"] = lambda self, df: apply_pit_adjustment(df, self.pit_factor_column)
        return type("_DailyProbe", (FactorBase,), attrs)

    def _strict_close(self, data):
        if data["close"].isna().any():
            raise ValueError("strict non-NaN close required")
        return data.pivot(index="date", columns="code", values="close").sort_index()

    leaky_override = _make_daily(split_raw, lambda self, d: d.pivot(index="date", columns="code", values="close").sort_index(), override_pit=True)
    leaky_inline = _make_daily(const_factor_raw, lambda self, d: apply_pit_adjustment(d).pivot(index="date", columns="code", values="close").sort_index())
    leaky_shift = _make_daily(split_raw, lambda self, d: d.pivot(index="date", columns="code", values="close").sort_index().shift(-1))

    gate_override = verify_factor_causality(leaky_override(None, "leaky_override", "2024-01-02", "2024-01-05", stock_pool=["000001.XSHE", "000002.XSHE"], data_bindings={}, pit_enabled=True), n_truncations=2, seed=42)
    assert not gate_override.ok and not gate_override.causal_passed and gate_override.status == "failed_rejected"
    assert gate_override.failure_reason == "unverifiable_overridden_execution_path"

    for cls, pit in ((leaky_inline, False), (leaky_shift, True)):
        gate_bad = verify_factor_causality(cls(None, "leaky", "2024-01-02", "2024-01-05", stock_pool=["000001.XSHE", "000002.XSHE"], data_bindings={}, pit_enabled=pit), n_truncations=2, seed=42)
        assert not gate_bad.ok and not gate_bad.causal_passed and gate_bad.status == "failed_rejected"
        assert gate_bad.failure_reason and gate_bad.failure_reason.startswith("lookahead_") and len(gate_bad.mismatched_samples) >= 1

    for calc_fn in (
        lambda self, d: d.pivot(index="date", columns="code", values="close").sort_index(),
        lambda self, d: (w := d.pivot(index="date", columns="code", values="close").sort_index()).rolling(2).mean() - w,
        lambda self, d: d.pivot(index="date", columns="code", values="close").sort_index().pct_change(fill_method=None),
        lambda self, d: d.pivot(index="date", columns="code", values="close").sort_index().rank(axis=1),
    ):
        good = _make_daily(split_raw, calc_fn)(None, "good", "2024-01-02", "2024-01-05", stock_pool=["000001.XSHE", "000002.XSHE"], data_bindings={}, pit_enabled=True)
        gate_ok = verify_factor_causality(good, n_truncations=2, seed=42)
        assert gate_ok.ok and gate_ok.causal_passed and gate_ok.status == "passed" and not good.get_factor_values().empty

    # Constant factor + NaN-rejecting calculate_factor: overridden _apply_pit_adjustment fails closed and inline fails future_factor_probe.
    strict_override = _make_daily(const_factor_raw, _strict_close, override_pit=True)(None, "strict_override", "2024-01-02", "2024-01-05", stock_pool=["000001.XSHE", "000002.XSHE"], data_bindings={}, pit_enabled=True)
    strict_override_gate = verify_factor_causality(strict_override, n_truncations=2, seed=42)
    assert not strict_override_gate.causal_passed and strict_override_gate.failure_reason == "unverifiable_overridden_execution_path"

    strict_bad = _make_daily(const_factor_raw, lambda self, d: _strict_close(self, apply_pit_adjustment(d)))(None, "strict_bad", "2024-01-02", "2024-01-05", stock_pool=["000001.XSHE", "000002.XSHE"], data_bindings={}, pit_enabled=False)
    strict_bad_gate = verify_factor_causality(strict_bad, n_truncations=2, seed=42)
    assert not strict_bad_gate.causal_passed and strict_bad_gate.failure_reason == "lookahead_future_factor_probe_mismatch"
    assert "future_factor_probe" in strict_bad_gate.checks_performed

    strict_ok = _make_daily(const_factor_raw, _strict_close)(None, "strict_ok", "2024-01-02", "2024-01-05", stock_pool=["000001.XSHE", "000002.XSHE"], data_bindings={}, pit_enabled=True)
    strict_ok_gate = verify_factor_causality(strict_ok, n_truncations=2, seed=42)
    assert not strict_ok_gate.ok and strict_ok_gate.causal_passed is False and not strict_ok_gate.fast_path_allowed
    assert strict_ok_gate.failure_reason == "bfill_nan_probe_skipped:ValueError"
    assert "future_factor_probe" in strict_ok_gate.checks_performed and "bfill_nan_probe_skipped:ValueError" in strict_ok_gate.checks_performed

    # 5m A-share bar_grid factor (marked slow; keeps full 2-day 96-cutoff assertions; daily & lightweight cases stay <1s).
    db_5m, db_5m_const = tmp_path / "gate_5m.duckdb", tmp_path / "gate_5m_const.duckdb"
    cal = SessionCalendar("XSHG", "2024-01-02", "2024-01-03")
    grid_5m = cal.bar_grid("5min", "2024-01-02", "2024-01-03")
    rows_5m, rows_const = [], []
    for day_str, f_val in (("2024-01-02", 1.0), ("2024-01-03", 2.0)):
        times = (grid_5m.loc[grid_5m["session_id"] == day_str, "timestamp_utc"] + pd.Timedelta(minutes=5)).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
        for idx, ts in enumerate(times):
            px, px_c = (100.0 + idx) / f_val, 100.0 + idx
            rows_5m.append(("000001.XSHE", ts, px, px, px, px, 100.0 * f_val, px * 100.0 * f_val, f_val))
            rows_const.append(("000001.XSHE", ts, px_c, px_c, px_c, px_c, 100.0, px_c * 100.0, 1.0))
    for db_target, rdata in ((db_5m, rows_5m), (db_5m_const, rows_const)):
        with duckdb.connect(str(db_target)) as conn:
            declare_market_db(conn, "cn_equity")
            seed_calendar(conn, "2024-01-01", "2024-01-10")
            conn.from_df(pd.DataFrame(rdata, columns=["stock_code", "date", "open", "high", "low", "close", "volume", "money", "factor"])).create("price_data_5m")

    def _inline_5m(data):
        adj = apply_pit_adjustment(data.rename(columns={"instrument_id": "code", "timestamp_utc": "date"}))
        return adj.rename(columns={"code": "instrument_id", "date": "timestamp_utc"})[["timestamp_utc", "instrument_id"]].assign(factor_value=adj["close"].to_numpy())

    class _Causal5mBarFactor(FactorBase):
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data):
            if len(self.market_bars) != len(data.loc[data["observed"]]) or getattr(self.market_bars, "attrs", {}).get("price_adjusted"):
                raise ValueError("market_bars out of sync or unexpectedly adjusted")
            cov = (self.market_bars["timestamp_utc"].min(), self.market_bars["timestamp_utc"].max())
            assert self.market_bars.attrs["raw_coverage_end_utc"] == data.attrs["raw_coverage_end_utc"] == cov[1]
            assert self.market_bars.attrs["raw_coverage_by_instrument"] == data.attrs["raw_coverage_by_instrument"] == {"000001.XSHE": cov}
            assert self.market_bars.attrs["raw_coverage_by_key"] == data.attrs["raw_coverage_by_key"] == {("000001.XSHE", "5min"): cov}
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=self.session_rolling(data, "close", 2, min_periods=1, within_session=False))

    class _Leaky5mAnchorFactor(FactorBase):
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data):
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"] / float(self.market_bars["factor"].iloc[-1]))

    class _Leaky5mCoverageFactor(FactorBase):
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data):
            cov_end = self.market_bars.attrs["raw_coverage_end_utc"]
            assert data.attrs["raw_coverage_end_utc"] == cov_end
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=float(cov_end.value))

    class _Strict5mConstFactor(FactorBase):
        CAUSAL_VECTORIZED = True

        def __init__(self, *args, leak=False, **kwargs):
            self._leak = leak
            super().__init__(*args, **kwargs)

        def calculate_factor(self, data):
            if data["close"].isna().any():
                raise ValueError("strict non-NaN 5m close required")
            return _inline_5m(data) if self._leak else data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"])

    class _CustomFetch5mFactor(_Causal5mBarFactor):
        def _fetch_market_bars(self):
            return super()._fetch_market_bars()

    with duckdb.connect(str(db_5m), read_only=True) as conn:
        kw5 = dict(stock_pool=["000001.XSHE"], data_frequency="5m", analysis_mode="time_series")
        good_5m = _Causal5mBarFactor(conn, "good_5m", "2024-01-02", "2024-01-03", pit_enabled=True, **kw5)
        assert verify_factor_causality(good_5m, n_truncations=2, seed=42).causal_passed is True
        assert not good_5m.get_factor_values().empty
        leaky_5m = verify_factor_causality(type("_L5", (FactorBase,), {"CAUSAL_VECTORIZED": True, "calculate_factor": lambda self, d: _inline_5m(d)})(conn, "leaky_5m", "2024-01-02", "2024-01-03", pit_enabled=False, **kw5), n_truncations=2, seed=42)
        assert not leaky_5m.causal_passed and leaky_5m.failure_reason and leaky_5m.failure_reason.startswith("lookahead_")
        assert verify_factor_causality(_Leaky5mAnchorFactor(conn, "anchor_5m", "2024-01-02", "2024-01-03", pit_enabled=False, **kw5), n_truncations=2, seed=42).failure_reason == "lookahead_truncation_mismatch"
        cov_leaky = verify_factor_causality(_Leaky5mCoverageFactor(conn, "cov_5m", "2024-01-02", "2024-01-03", pit_enabled=True, **kw5), n_truncations=2, seed=42)
        assert not cov_leaky.causal_passed and cov_leaky.failure_reason == "lookahead_truncation_mismatch"
        assert verify_factor_causality(_CustomFetch5mFactor(conn, "cf_5m", "2024-01-02", "2024-01-03", pit_enabled=True, **kw5), n_truncations=2, seed=42).failure_reason == "lookahead_unverifiable_custom_fetch"

    with duckdb.connect(str(db_5m_const), read_only=True) as conn:
        assert verify_factor_causality(_Leaky5mAnchorFactor(conn, "anchor_const", "2024-01-02", "2024-01-03", pit_enabled=False, **kw5), n_truncations=2, seed=42).failure_reason == "lookahead_future_factor_probe_mismatch"
        strict_l5 = verify_factor_causality(_Strict5mConstFactor(conn, "strict_l5", "2024-01-02", "2024-01-03", pit_enabled=False, leak=True, **kw5), n_truncations=2, seed=42)
        assert not strict_l5.causal_passed and strict_l5.failure_reason == "lookahead_future_factor_probe_mismatch" and "future_factor_probe" in strict_l5.checks_performed
        strict_ok5 = verify_factor_causality(_Strict5mConstFactor(conn, "strict_ok5", "2024-01-02", "2024-01-03", pit_enabled=True, leak=False, **kw5), n_truncations=2, seed=42)
        assert not strict_ok5.ok and strict_ok5.causal_passed is False and not strict_ok5.fast_path_allowed
        assert strict_ok5.failure_reason == "bfill_nan_probe_skipped:ValueError"
        assert "future_factor_probe" in strict_ok5.checks_performed and "bfill_nan_probe_skipped:ValueError" in strict_ok5.checks_performed


@pytest.mark.parametrize(
    "price_pair",
    [(100.0, 75.0), (75.0, 100.0), (600.0, 10.0), (10.0, 600.0)],
    ids=["a_gt_b", "a_lt_b", "wide_600_10", "wide_10_600"],
)
def test_ashare_causal_gate_cb1_preadjusted_raw_and_cb2_heterogeneous_rank_probe(
    tmp_path: Path, price_pair: tuple[float, float]
) -> None:
    """Spec-First I1/I7: block pre-adjusted daily raw (CB-1) and catch rank leaks on const factor=1 (CB-2)."""
    from calendar_test_support import seed_calendar
    from market_db_samples import declare_market_db
    from backtest_and_analysis.evaluation.causal_gate import _perturb_future_factor
    from utils.pit import PRICE_ADJUSTED_ATTR, apply_pit_adjustment
    from utils.price_adjustment import adjust_prices_by_factor

    px_a, px_b = price_pair
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    split_raw = pd.DataFrame({
        "date": list(dates) * 2,
        "code": ["000001.XSHE"] * 4 + ["000002.XSHE"] * 4,
        "close": [px_a, px_a + 1.0, px_a / 2.0 + 1.0, px_a / 2.0 + 2.0, px_b, px_b + 1.0, px_b + 2.0, px_b + 3.0],
        "volume": [1000.0, 1000.0, 2000.0, 2000.0, 500.0, 500.0, 500.0, 500.0],
        "factor": [1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0],
    })
    const_raw = split_raw.assign(close=[px_a] * 4 + [px_b] * 4, factor=1.0)

    def _make_daily(raw_fn, calc_fn):
        return type("_DailyCbProbe", (FactorBase,), {
            "CAUSAL_VECTORIZED": True,
            "_get_raw_data_for_factor": lambda self: raw_fn(),
            "calculate_factor": calc_fn,
        })

    if price_pair == (100.0, 75.0):
        # CB-1: pre-adjusted daily raw (non-empty and empty with attr) must fail closed; explicit False passes.
        for pit_flag in (True, False):
            pre_cls = _make_daily(
                lambda: apply_pit_adjustment(split_raw.copy()),
                lambda self, d: d.pivot(index="date", columns="code", values="close").sort_index(),
            )
            cb1_gate = verify_factor_causality(
                pre_cls(None, f"cb1_{pit_flag}", "2024-01-02", "2024-01-05",
                        stock_pool=["000001.XSHE", "000002.XSHE"], data_bindings={}, pit_enabled=pit_flag),
                n_truncations=2, seed=42,
            )
            assert cb1_gate.causal_passed is False and cb1_gate.ok is False
            assert cb1_gate.failure_reason == "lookahead_unverifiable_custom_fetch"
            assert "unverifiable_adjusted_raw" in cb1_gate.checks_performed

        def _empty_preadj():
            empty = split_raw.iloc[:0].copy()
            empty.attrs[PRICE_ADJUSTED_ATTR] = True
            return empty

        empty_pre_gate = verify_factor_causality(
            _make_daily(_empty_preadj, lambda self, d: d.pivot(index="date", columns="code", values="close"))(
                None, "cb1_empty", "2024-01-02", "2024-01-05",
                stock_pool=["000001.XSHE", "000002.XSHE"], data_bindings={}, pit_enabled=True,
            ),
            n_truncations=2, seed=42,
        )
        assert empty_pre_gate.causal_passed is False
        assert empty_pre_gate.failure_reason == "lookahead_unverifiable_custom_fetch"

        def _unadj_with_false_attr():
            df = split_raw.copy()
            df.attrs[PRICE_ADJUSTED_ATTR] = False
            return df

        unadj_ok = verify_factor_causality(
            _make_daily(
                _unadj_with_false_attr,
                lambda self, d: d.pivot(index="date", columns="code", values="close").sort_index().rank(axis=1),
            )(None, "cb1_ok", "2024-01-02", "2024-01-05",
              stock_pool=["000001.XSHE", "000002.XSHE"], data_bindings={}, pit_enabled=True),
            n_truncations=2, seed=42,
        )
        assert unadj_ok.causal_passed is True

        # Direct _perturb_future_factor check: single stock -> *2.0; multi-stock -> distinct bounded positive scales.
        single_df = const_raw.loc[const_raw["code"] == "000001.XSHE"].copy()
        mask_single = single_df["date"].gt(pd.Timestamp("2024-01-03"))
        assert _perturb_future_factor(single_df, mask_single, "factor") is True
        assert np.allclose(single_df.loc[mask_single, "factor"], 2.0)
        assert np.allclose(single_df.loc[~mask_single, "factor"], 1.0)

        for sym_col in ("instrument_id", "code", "stock_code"):
            multi_df = const_raw.rename(columns={"code": sym_col}).copy()
            multi_df[sym_col] = multi_df[sym_col].astype("category")
            mask_multi = multi_df["date"].gt(pd.Timestamp("2024-01-03"))
            for mode in ("parity_pos", "parity_neg", "half_pos", "half_neg"):
                probe_df = multi_df.copy()
                assert _perturb_future_factor(probe_df, mask_multi, "factor", mode=mode) is True
                scales = probe_df.loc[mask_multi].groupby(sym_col, observed=True)["factor"].unique().explode()
                assert len(scales.unique()) >= 2
                assert np.all(np.isfinite(scales.astype(float))) and np.all(scales.astype(float) >= 2.0)
                assert np.allclose(probe_df.loc[~mask_multi, "factor"], 1.0)

    # CB-2 (daily): leaky cross-sectional rank on constant factor=1 rejected; causal adjust_prices_by_factor passes.
    daily_rank_leak = _make_daily(
        lambda: const_raw.copy(),
        lambda self, d: apply_pit_adjustment(d).pivot(index="date", columns="code", values="close").sort_index().rank(axis=1),
    )(None, "cb2_daily_leak", "2024-01-02", "2024-01-05",
      stock_pool=["000001.XSHE", "000002.XSHE"], data_bindings={}, pit_enabled=False)
    daily_leak_gate = verify_factor_causality(daily_rank_leak, n_truncations=2, seed=42)
    assert daily_leak_gate.causal_passed is False
    assert daily_leak_gate.failure_reason == "lookahead_future_factor_probe_mismatch"
    assert "future_factor_probe" in daily_leak_gate.checks_performed

    daily_rank_causal = _make_daily(
        lambda: const_raw.copy(),
        lambda self, d: adjust_prices_by_factor(d).pivot(index="date", columns="code", values="close").sort_index().rank(axis=1),
    )(None, "cb2_daily_ok", "2024-01-02", "2024-01-05",
      stock_pool=["000001.XSHE", "000002.XSHE"], data_bindings={}, pit_enabled=False)
    daily_ok_gate = verify_factor_causality(daily_rank_causal, n_truncations=2, seed=42)
    assert daily_ok_gate.causal_passed is True and "future_factor_probe" in daily_ok_gate.checks_performed

    # CB-2 (5m bar_grid): leaky cross-sectional rank on constant factor=1 rejected; causal & unadjusted pass.
    db_5m = tmp_path / "cb2_5m.duckdb"
    cal = SessionCalendar("XSHG", "2024-01-02", "2024-01-03")
    grid_5m = cal.bar_grid("5min", "2024-01-02", "2024-01-03")
    rows_5m = []
    for sym, px in (("000001.XSHE", px_a), ("000002.XSHE", px_b)):
        for day_str in ("2024-01-02", "2024-01-03"):
            times = (grid_5m.loc[grid_5m["session_id"] == day_str, "timestamp_utc"] + pd.Timedelta(minutes=5)).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
            for ts in times:
                rows_5m.append((sym, ts, px, px, px, px, 100.0, px * 100.0, 1.0))
    with duckdb.connect(str(db_5m)) as conn:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2024-01-01", "2024-01-10")
        conn.from_df(pd.DataFrame(rows_5m, columns=["stock_code", "date", "open", "high", "low", "close", "volume", "money", "factor"])).create("price_data_5m")

    def _rank_5m(data: pd.DataFrame, *, leaky: bool) -> pd.DataFrame:
        renamed = data.rename(columns={"instrument_id": "code", "timestamp_utc": "date"})
        adj = apply_pit_adjustment(renamed) if leaky else adjust_prices_by_factor(renamed)
        wide = adj.pivot(index="date", columns="code", values="close").sort_index().rank(axis=1)
        return wide.reset_index().melt(id_vars="date", var_name="code", value_name="factor_value").rename(
            columns={"date": "timestamp_utc", "code": "instrument_id"}
        )

    with duckdb.connect(str(db_5m), read_only=True) as conn:
        kw5 = dict(stock_pool=["000001.XSHE", "000002.XSHE"], data_frequency="5m", analysis_mode="time_series")
        leak_5m_cls = type("_Leaky5mRank", (FactorBase,), {"CAUSAL_VECTORIZED": True, "calculate_factor": lambda self, d: _rank_5m(d, leaky=True)})
        causal_5m_cls = type("_Causal5mRank", (FactorBase,), {"CAUSAL_VECTORIZED": True, "calculate_factor": lambda self, d: _rank_5m(d, leaky=False)})
        unadj_5m_cls = type("_Unadj5mRank", (FactorBase,), {
            "CAUSAL_VECTORIZED": True,
            "calculate_factor": lambda self, d: d.pivot(index="timestamp_utc", columns="instrument_id", values="close").sort_index().rank(axis=1),
        })
        gate_5m_leak = verify_factor_causality(leak_5m_cls(conn, "cb2_5m_leak", "2024-01-02", "2024-01-03", pit_enabled=False, session_calendar=cal, **kw5), n_truncations=2, seed=42)
        assert gate_5m_leak.causal_passed is False
        assert gate_5m_leak.failure_reason == "lookahead_future_factor_probe_mismatch"
        assert "future_factor_probe" in gate_5m_leak.checks_performed
        assert verify_factor_causality(causal_5m_cls(conn, "cb2_5m_ok", "2024-01-02", "2024-01-03", pit_enabled=False, session_calendar=cal, **kw5), n_truncations=2, seed=42).causal_passed is True
        assert verify_factor_causality(unadj_5m_cls(conn, "cb2_5m_unadj", "2024-01-02", "2024-01-03", pit_enabled=True, session_calendar=cal, **kw5), n_truncations=2, seed=42).causal_passed is True


def _build_mem_ashare_5m_slot(
    symbols: list[str],
    opens: list[float],
    *,
    closes: list[float] | None = None,
    days: tuple[str, str] = ("2024-01-02", "2024-01-03"),
) -> object:
    from utils.factor_core.slot_binding import (
        AShareFactorAux,
        AShareFactorCalendar,
        AShareFactorFeed,
        AShareFactorMicrostructure,
        AShareFactorUniverse,
    )
    from utils.slots import MarketSlot

    base_cal = SessionCalendar("XSHG", days[0], days[1])
    grid = base_cal.bar_grid("5min", days[0], days[1])

    class _CachedGridCalendar(AShareFactorCalendar):
        def __init__(self) -> None:
            super().__init__(days[0], days[1], base_cal, load_profile=lambda: None)
            self._grid_cache: dict[tuple, pd.DataFrame] = {}
            self._session_cache: dict[tuple, object] = {}

        def bar_grid(self, frequency, start=None, end=None, *, view="ETH", bucket_strategy=None):
            key = (getattr(frequency, "canonical", frequency), start, end, view, bucket_strategy)
            cached = self._grid_cache.get(key)
            if cached is None:
                cached = base_cal.bar_grid(frequency, start, end, view=view, bucket_strategy=bucket_strategy)
                self._grid_cache[key] = cached
            return cached

        def session_at(self, timestamp, view="ETH", *, frequency=None):
            key = (pd.Timestamp(timestamp), view, getattr(frequency, "canonical", frequency))
            cached = self._session_cache.get(key)
            if cached is None:
                cached = base_cal.session_at(timestamp, view, frequency=frequency)
                self._session_cache[key] = cached
            return cached

        def for_instrument(self, metadata: dict) -> "_CachedGridCalendar":
            return self

    ts_utc = pd.DatetimeIndex(grid["timestamp_utc"], tz="UTC")
    sessions = grid["session_id"].astype(str).to_numpy()
    nan_col = np.full(len(ts_utc), np.nan, dtype=float)
    ones_col = np.ones(len(ts_utc), dtype=float)
    close_vals = closes if closes is not None else [100.0] * len(symbols)
    bars_by_inst: dict[str, pd.DataFrame] = {}
    for sym, opx, cpx in zip(symbols, opens, close_vals):
        ov = np.full(len(ts_utc), opx, dtype=float)
        cv = np.full(len(ts_utc), cpx, dtype=float)
        frame = pd.DataFrame({
            "instrument_id": sym,
            "timestamp_utc": ts_utc,
            "session_id": sessions,
            "open": ov,
            "high": np.maximum(ov, cv),
            "low": np.minimum(ov, cv),
            "close": cv,
            "volume": np.full(len(ts_utc), 100.0, dtype=float),
            "money": cv * 100.0,
            "factor": ones_col,
            "pre_close": nan_col,
            "avg": nan_col,
            "high_limit": nan_col,
            "low_limit": nan_col,
            "paused": nan_col,
        })
        frame.attrs["sources"] = ["price_data_5m"]
        bars_by_inst[sym] = frame

    metadata_df = pd.DataFrame({
        "instrument_id": symbols,
        "asset_class": "cn_equity",
        "currency": "CNY",
        "lot_size": 100,
        "contract_multiplier": 1.0,
        "calendar_id": "XSHG",
        "timezone": "Asia/Shanghai",
        "rth_reference_calendar": "XSHG",
        "listing_date": None,
        "expiry_date": None,
    })

    class _MemAShareFactorFeed(AShareFactorFeed):
        def __init__(self) -> None:
            super().__init__(None, None, None, lambda: None, "ETH", profile=None)

        def calendar_profile(self):
            return None

        def instrument_metadata(self, instruments):
            return metadata_df.loc[metadata_df["instrument_id"].isin(instruments)].reset_index(drop=True)

        def read_execution_bars(self, instruments, frequency, *, start_utc, end_utc):
            start_ts = pd.Timestamp(start_utc)
            end_ts = pd.Timestamp(end_utc)
            start_ts = start_ts.tz_localize("UTC") if start_ts.tzinfo is None else start_ts.tz_convert("UTC")
            end_ts = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")
            parts = [bars_by_inst[inst] for inst in instruments if inst in bars_by_inst]
            out = parts[0] if len(parts) == 1 else pd.concat(parts, ignore_index=True)
            mask = out["timestamp_utc"].between(start_ts, end_ts)
            return out if mask.all() else out.loc[mask].reset_index(drop=True)

        def read_signal_bars(self, instruments, frequency, *, start_utc, end_utc, as_of_utc):
            return self.read_execution_bars(instruments, frequency, start_utc=start_utc, end_utc=end_utc)

    cal = _CachedGridCalendar()
    feed = _MemAShareFactorFeed()
    return MarketSlot(
        "jq_ashare_local",
        cal,
        feed,
        AShareFactorUniverse(feed, cal),
        AShareFactorAux(feed, cal),
        AShareFactorMicrostructure(feed, cal),
    )


@pytest.fixture(scope="module")
def _cb2_60stock_5m_env() -> tuple[object, list[str], list[str]]:
    s60 = [f"{i:06}.XSHE" for i in range(1, 61)]
    pair60 = s60[29:31]
    opens60 = [100.0] * 29 + [105.0, 95.0] + [100.0] * 29
    return _build_mem_ashare_5m_slot(s60, opens60), s60, pair60


@pytest.mark.parametrize("leaky", [True, False], ids=["5m_leak", "5m_causal"])
def test_ashare_causal_gate_cb2_60stock_open_5m(
    _cb2_60stock_5m_env: tuple[object, list[str], list[str]], leaky: bool
) -> None:
    """Spec-First I1/I7: 60-stock 5m open=[105, 95] subset catches lookahead and allows fixed-base causal."""
    from utils.pit import apply_pit_adjustment
    from utils.price_adjustment import adjust_prices_by_factor

    slot60, s60, pair60 = _cb2_60stock_5m_env

    def _open_rank_5m(data: pd.DataFrame) -> pd.DataFrame:
        renamed = pd.DataFrame({
            "code": data["instrument_id"].to_numpy(),
            "date": data["timestamp_utc"].to_numpy(),
            "open": data["open"].to_numpy(),
            "factor": data["factor"].to_numpy(),
        })
        adj = apply_pit_adjustment(renamed) if leaky else adjust_prices_by_factor(renamed)
        return adj.pivot(index="date", columns="code", values="open")[pair60].rank(axis=1).reindex(columns=s60)

    cls = type(f"_Open60{'Leak' if leaky else 'Ok'}5m", (FactorBase,), {"CAUSAL_VECTORIZED": True, "calculate_factor": lambda self, d: _open_rank_5m(d)})
    factor = cls(None, f"cb2_open60_5m_{leaky}", "2024-01-02", "2024-01-03",
                 stock_pool=s60, data_frequency="5m", analysis_mode="time_series",
                 pit_enabled=False, slot=slot60, data_bindings={})
    gate = verify_factor_causality(factor, n_truncations=1, seed=42)
    if leaky:
        assert gate.causal_passed is False
        assert gate.failure_reason == "lookahead_future_factor_probe_mismatch"
        assert "future_factor_probe" in gate.checks_performed
    else:
        assert gate.causal_passed is True
        assert "future_factor_probe" in gate.checks_performed


def test_ashare_causal_gate_cb2_subset_rank_daily() -> None:
    """Spec-First I1/I7: 8/9-stock endpoint subsets and 60-stock open=[105, 95] daily subset."""
    from utils.pit import apply_pit_adjustment
    from utils.price_adjustment import adjust_prices_by_factor

    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])

    def _make_daily(raw_df: pd.DataFrame, calc_fn):
        return type("_DailySubProbe", (FactorBase,), {
            "CAUSAL_VECTORIZED": True,
            "_get_raw_data_for_factor": lambda self, df=raw_df: df.copy(),
            "calculate_factor": calc_fn,
        })

    for pool_n, closes_n in ((8, [100.0] + [90.0] * 6 + [75.0]), (9, [100.0] + [90.0] * 7 + [75.0])):
        sn = [f"{i:06}.XSHE" for i in range(1, pool_n + 1)]
        rawn = pd.DataFrame({
            "date": list(dates) * pool_n,
            "code": [sym for sym in sn for _ in dates],
            "close": [px for px in closes_n for _ in dates],
            "factor": 1.0,
        })
        sub_leak = _make_daily(
            rawn,
            lambda self, d, cols=sn: apply_pit_adjustment(d).pivot(index="date", columns="code", values="close")[[cols[0], cols[-1]]].rank(axis=1).reindex(columns=cols),
        )(None, f"cb2_sub{pool_n}_leak", "2024-01-02", "2024-01-05", stock_pool=sn, data_bindings={}, pit_enabled=False)
        sub_leak_gate = verify_factor_causality(sub_leak, n_truncations=2, seed=42)
        assert sub_leak_gate.causal_passed is False
        assert sub_leak_gate.failure_reason == "lookahead_future_factor_probe_mismatch"
        assert "future_factor_probe" in sub_leak_gate.checks_performed

        sub_ok = _make_daily(
            rawn,
            lambda self, d, cols=sn: adjust_prices_by_factor(d).pivot(index="date", columns="code", values="close")[[cols[0], cols[-1]]].rank(axis=1).reindex(columns=cols),
        )(None, f"cb2_sub{pool_n}_ok", "2024-01-02", "2024-01-05", stock_pool=sn, data_bindings={}, pit_enabled=False)
        assert verify_factor_causality(sub_ok, n_truncations=2, seed=42).causal_passed is True

    s60 = [f"{i:06}.XSHE" for i in range(1, 61)]
    pair60 = s60[29:31]
    opens60 = [100.0] * 29 + [105.0, 95.0] + [100.0] * 29
    raw60 = pd.DataFrame({
        "date": list(dates) * 60,
        "code": [sym for sym in s60 for _ in dates],
        "close": 100.0,
        "open": [px for px in opens60 for _ in dates],
        "factor": 1.0,
    })
    open60_leak = _make_daily(
        raw60,
        lambda self, d: apply_pit_adjustment(d).pivot(index="date", columns="code", values="open")[pair60].rank(axis=1).reindex(columns=s60),
    )(None, "cb2_open60_leak", "2024-01-02", "2024-01-05", stock_pool=s60, data_bindings={}, pit_enabled=False)
    open60_leak_gate = verify_factor_causality(open60_leak, n_truncations=2, seed=42)
    assert open60_leak_gate.causal_passed is False
    assert open60_leak_gate.failure_reason == "lookahead_future_factor_probe_mismatch"

    open60_ok = _make_daily(
        raw60,
        lambda self, d: adjust_prices_by_factor(d).pivot(index="date", columns="code", values="open")[pair60].rank(axis=1).reindex(columns=s60),
    )(None, "cb2_open60_ok", "2024-01-02", "2024-01-05", stock_pool=s60, data_bindings={}, pit_enabled=False)
    assert verify_factor_causality(open60_ok, n_truncations=2, seed=42).causal_passed is True


def _run_cb2_probe_pair(
    monkeypatch: pytest.MonkeyPatch,
    freq: str,
    s_pool: list[str],
    closes: list[float],
    calc_fn,
    *,
    expected_causal_rounds: int,
    max_leak_rounds: int = 1,
) -> None:
    import backtest_and_analysis.evaluation.causal_gate as causal_gate_mod

    orig_perturb = causal_gate_mod._perturb_future_factor
    probe_calls: list[object] = []

    def _counting_perturb(*args, **kwargs):
        probe_calls.append(kwargs.get("mode"))
        return orig_perturb(*args, **kwargs)

    monkeypatch.setattr(causal_gate_mod, "_perturb_future_factor", _counting_perturb)

    if freq == "5m":
        slot = _build_mem_ashare_5m_slot(s_pool, closes, closes=closes, days=("2024-01-02", "2024-01-02"))

        def _make_factor(leaky: bool) -> FactorBase:
            cls = type(f"_Cb2_5m_{leaky}", (FactorBase,), {
                "CAUSAL_VECTORIZED": True,
                "calculate_factor": lambda self, d, lk=leaky: calc_fn(d, leaky=lk),
            })
            return cls(
                None, f"cb2_5m_{leaky}", "2024-01-02", "2024-01-02",
                stock_pool=s_pool, data_frequency="5m", analysis_mode="time_series",
                pit_enabled=False, slot=slot, data_bindings={},
            )
    else:
        dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
        raw = pd.DataFrame({
            "date": list(dates) * len(s_pool),
            "code": [sym for sym in s_pool for _ in dates],
            "close": [px for px in closes for _ in dates],
            "factor": 1.0,
        })

        def _make_factor(leaky: bool) -> FactorBase:
            cls = type(f"_Cb2_1d_{leaky}", (FactorBase,), {
                "CAUSAL_VECTORIZED": True,
                "_get_raw_data_for_factor": lambda self: raw.copy(),
                "calculate_factor": lambda self, d, lk=leaky: calc_fn(d, leaky=lk),
            })
            return cls(
                None, f"cb2_1d_{leaky}", "2024-01-02", "2024-01-05",
                stock_pool=s_pool, data_bindings={}, pit_enabled=False,
            )

    n_trunc = 1 if freq == "5m" else 2
    probe_calls.clear()
    leak_gate = verify_factor_causality(_make_factor(True), n_truncations=n_trunc, seed=42)
    assert leak_gate.causal_passed is False
    assert leak_gate.fast_path_allowed is False
    assert leak_gate.failure_reason == "lookahead_future_factor_probe_mismatch"
    assert "future_factor_probe" in leak_gate.checks_performed
    assert 1 <= len(probe_calls) <= max_leak_rounds

    probe_calls.clear()
    causal_gate = verify_factor_causality(_make_factor(False), n_truncations=n_trunc, seed=42)
    assert causal_gate.causal_passed is True
    expected_fast = freq != "5m"
    assert causal_gate.fast_path_allowed is expected_fast
    if not expected_fast:
        assert causal_gate.resolved_mode == "pit_replay"
    assert "future_factor_probe" in causal_gate.checks_performed
    assert len(probe_calls) == expected_causal_rounds


@pytest.mark.parametrize(
    ("freq", "pool_size", "active_indices", "expected_causal_rounds"),
    [
        ("1d", 1, [0], 1),
        ("1d", 2, [0, 1], 2),
        ("1d", 30, [19], 4),
        ("1d", 30, [19, 27], 6),
        ("5m", 30, [19, 27], 6),
        ("1d", 30, [1, 3, 19, 21, 27], 10),
    ],
    ids=[
        "daily_n1_m1",
        "daily_n2_m2_full",
        "daily_n30_m1_sparse",
        "daily_n30_m2_same_parity_half",
        "5m_n30_m2_same_parity_half",
        "daily_n30_m5_non_pow2",
    ],
)
def test_ashare_causal_gate_cb2_sparse_active_subset_logarithmic_probe(
    monkeypatch: pytest.MonkeyPatch,
    freq: str,
    pool_size: int,
    active_indices: list[int],
    expected_causal_rounds: int,
) -> None:
    """Spec-First I1/I7: sparse active subsets use active_syms log2 + zero-regression fallback."""
    from utils.pit import apply_pit_adjustment
    from utils.price_adjustment import adjust_prices_by_factor

    s_pool = [f"{i:06}.XSHE" for i in range(1, pool_size + 1)]
    active_cols = [s_pool[idx] for idx in active_indices]
    closes = [100.0 + (idx % 5) for idx in range(pool_size)]
    if pool_size >= 28:
        closes[19], closes[27] = 100.0, 75.0

    def _calc(data: pd.DataFrame, *, leaky: bool) -> pd.DataFrame:
        norm = data.rename(columns={"timestamp_utc": "date", "instrument_id": "code"})
        adj = apply_pit_adjustment(norm) if leaky else adjust_prices_by_factor(norm)
        wide = adj.pivot(index="date", columns="code", values="close")[active_cols]
        vals = wide if len(active_cols) == 1 else wide.rank(axis=1)
        return vals.reindex(columns=s_pool)

    _run_cb2_probe_pair(
        monkeypatch, freq, s_pool, closes, _calc,
        expected_causal_rounds=expected_causal_rounds, max_leak_rounds=2,
    )


@pytest.mark.parametrize("freq", ["1d", "5m"], ids=["daily", "5m"])
@pytest.mark.parametrize(
    ("prices", "n_out", "expected_causal_rounds"),
    [
        ([100.0, 75.0], 1, 2),
        ([90.0, 95.0, 100.0, 75.0], 2, 6),
    ],
    ids=["n2_m1_rank_then_mask", "n4_m2_inactive_reference_syms"],
)
def test_ashare_causal_gate_cb2_zero_regression_inactive_input_deps(
    monkeypatch: pytest.MonkeyPatch,
    freq: str,
    prices: list[float],
    n_out: int,
    expected_causal_rounds: int,
) -> None:
    """Spec-First I1/I7 (B1): catch cross-symbol leaks when output hides inactive input deps."""
    from utils.pit import apply_pit_adjustment
    from utils.price_adjustment import adjust_prices_by_factor

    s_pool = [f"{i:06}.XSHE" for i in range(1, len(prices) + 1)]

    def _calc_hidden_dep(data: pd.DataFrame, *, leaky: bool) -> pd.DataFrame:
        norm = data.rename(columns={"timestamp_utc": "date", "instrument_id": "code"})
        adj = apply_pit_adjustment(norm) if leaky else adjust_prices_by_factor(norm)
        wide = adj.pivot(index="date", columns="code", values="close")
        rank = wide[s_pool[-2:]].rank(axis=1)[s_pool[-2]]
        return pd.DataFrame({sym: rank for sym in s_pool[:n_out]}, index=wide.index).reindex(columns=s_pool)

    _run_cb2_probe_pair(
        monkeypatch, freq, s_pool, prices, _calc_hidden_dep,
        expected_causal_rounds=expected_causal_rounds, max_leak_rounds=2,
    )


@pytest.mark.parametrize(
    ("factor_scale", "n_inactive"),
    [(1.0, 0), (3.7, 0), (1.0, 2)],
    ids=["factor_1_k0", "factor_3_7_k0", "factor_1_k2_ref_syms"],
)
def test_ashare_causal_gate_cb2_large_panel_bounded_probe(
    monkeypatch: pytest.MonkeyPatch,
    factor_scale: float,
    n_inactive: int,
) -> None:
    """Spec-First I1/I7: m = 70 > 64 uses output-ordered O(1) <= 4 probe rounds."""
    import backtest_and_analysis.evaluation.causal_gate as causal_gate_mod
    from utils.pit import apply_pit_adjustment
    from utils.price_adjustment import adjust_prices_by_factor

    n_total = 70 + n_inactive
    s_pool = [f"{i:06}.XSHE" for i in range(1, n_total + 1)]
    active_cols = s_pool[:70]
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    raw = pd.DataFrame({
        "date": list(dates) * n_total,
        "code": [sym for sym in s_pool for _ in dates],
        "close": [(100.0 + ((idx * 17) % n_total)) / factor_scale for idx in range(n_total) for _ in dates],
        "factor": factor_scale,
    })

    orig_perturb = causal_gate_mod._perturb_future_factor
    probe_calls: list[str | None] = []

    def _counting_perturb(*args, **kwargs):
        probe_calls.append(kwargs.get("mode"))
        return orig_perturb(*args, **kwargs)

    monkeypatch.setattr(causal_gate_mod, "_perturb_future_factor", _counting_perturb)

    def _make_70(leaky: bool) -> FactorBase:
        def _calc(self, data: pd.DataFrame) -> pd.DataFrame:
            adj = apply_pit_adjustment(data) if leaky else adjust_prices_by_factor(data)
            wide = adj.pivot(index="date", columns="code", values="close")
            if n_inactive == 0:
                return wide.rank(axis=1)
            # Active 70 columns broadcast rank computed from inactive reference pair to test k > 0 coverage.
            ref_rank = wide[s_pool[-2:]].rank(axis=1)[s_pool[-2]]
            return pd.DataFrame(
                {sym: ref_rank + idx * 1e-3 for idx, sym in enumerate(active_cols)},
                index=wide.index,
            ).reindex(columns=s_pool)

        cls = type(f"_Cb2_70_{leaky}", (FactorBase,), {
            "CAUSAL_VECTORIZED": True,
            "_get_raw_data_for_factor": lambda self: raw.copy(),
            "calculate_factor": _calc,
        })
        return cls(
            None, f"cb2_70_{leaky}", "2024-01-02", "2024-01-05",
            stock_pool=s_pool, data_bindings={}, pit_enabled=False,
        )

    probe_calls.clear()
    leak_gate = verify_factor_causality(_make_70(True), n_truncations=2, seed=42)
    assert leak_gate.causal_passed is False
    assert leak_gate.fast_path_allowed is False
    assert leak_gate.failure_reason == "lookahead_future_factor_probe_mismatch"
    assert len(probe_calls) == 1

    probe_calls.clear()
    ok_gate = verify_factor_causality(_make_70(False), n_truncations=2, seed=42)
    assert ok_gate.causal_passed is True
    assert ok_gate.fast_path_allowed is True
    assert "future_factor_probe" in ok_gate.checks_performed
    assert len(probe_calls) <= 4
    assert probe_calls == ["parity_pos", "parity_neg", "half_pos", "half_neg"]


_FUTURES_TEST_SPECS = {
    "cn_futures": (build_cn_futures_slot, "RB", "SHFE", ["2026-02", "2026-03"], None, None),
    "global_futures": (
        build_global_futures_slot,
        "NQ",
        "CME",
        ["2026-03-20", "2026-06-18"],
        "CME Globex Equity",
        "NYSE",
    ),
}


@pytest.fixture(scope="module")
def _futures_meta_slot(request: pytest.FixtureRequest):
    provider = request.param
    builder, root, exchange, expiries, calendar_id, reference = _FUTURES_TEST_SPECS[provider]
    with duckdb.connect(config={"threads": 1}) as conn:
        _populate(
            conn,
            root=root,
            exchange=exchange,
            start="2026-01-05",
            end="2026-01-09",
            expiries=expiries,
            calendar_id=calendar_id,
            reference=reference,
        )
        slot = builder(conn, product_root=root, start="2026-01-05", end="2026-01-09")
        yield slot, root


@pytest.fixture(scope="module")
def _futures_cli_slot(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory):
    from dataclasses import asdict

    provider = request.param
    builder, root, exchange, expiries, calendar_id, reference = _FUTURES_TEST_SPECS[provider]
    sub = tmp_path_factory.mktemp(f"futures_gate_{provider}")
    db_path = sub / f"{provider}.duckdb"
    with duckdb.connect(str(db_path), config={"threads": 1}) as conn:
        _populate(
            conn,
            root=root,
            exchange=exchange,
            start="2026-01-05",
            end="2026-01-09",
            expiries=expiries,
            calendar_id=calendar_id,
            reference=reference,
        )
        build_roll_schedule(conn, product_roots=[root], start="2026-01-06", end="2026-01-09")
        slot = builder(conn, product_root=root, start="2026-01-05", end="2026-01-09")
        exec_prof = asdict(slot.microstructure.execution_profile)
        cal_tz = slot.calendar.timezone

    cal_opts: dict[str, object] = {"start": "2026-01-05", "end": "2026-01-09"}
    if calendar_id is not None:
        cal_opts["calendar_id"] = calendar_id
        cal_opts["timezone"] = cal_tz
    slot_json = sub / f"{provider}_slot.json"
    slot_json.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "slot_id": provider,
                "calendar": {"provider": provider, "options": cal_opts},
                "bar_feed": {"provider": provider, "options": {"product_root": root}},
                "universe": {"provider": provider},
                "aux_features": {"provider": provider},
                "microstructure": {"provider": provider},
                "execution_profile": exec_prof,
            }
        ),
        encoding="utf-8",
    )
    factor_py = _write_factor_module(
        sub / f"{provider}_factor.py",
        """
class FuturesCausalProbeFactor(FactorBase):
    CAUSAL_VECTORIZED = True

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        vals = self.session_rolling(data, "close", 2, min_periods=1, within_session=False)
        return data[["timestamp_utc", "instrument_id"]].assign(factor_value=vals)
""",
    )
    return {"root": root, "db_path": db_path, "slot_json": slot_json, "factor_py": factor_py}


@pytest.mark.parametrize("_futures_meta_slot", ["cn_futures", "global_futures"], indirect=True)
def test_futures_slot_default_instruments_prefers_root_over_specs(_futures_meta_slot) -> None:
    """Spec-First C1: futures slots resolve [root] before concrete specs when instruments omitted."""
    from tools.agent_harness.handlers.causal_gate import _default_instruments_for_slot
    from tools.agent_harness.time_series_analysis import _default_slot_instruments

    slot, root = _futures_meta_slot
    assert len(slot.universe.specs) == 2
    assert slot.bar_feed.root == root
    assert _default_slot_instruments(slot) == [root]
    assert _default_instruments_for_slot(slot, None) == [root]
    first_contract = sorted(slot.universe.specs.keys())[0]
    assert _default_instruments_for_slot(slot, first_contract) == [first_contract]


def test_default_instruments_for_slot_declarative_and_static_unchanged(tmp_path: Path) -> None:
    """Spec-First C2: declarative static/specs behavior remains unchanged."""
    from types import SimpleNamespace
    from tools.agent_harness.handlers.causal_gate import _default_instruments_for_slot

    slot, _ = _build_dense_declarative_slot(tmp_path)
    assert _default_instruments_for_slot(slot, None) == ["BTC-USD", "ETH-USD"]

    no_static_slot = SimpleNamespace(
        universe=SimpleNamespace(static=None, specs={"CL": {}, "NG": {}}),
        bar_feed=SimpleNamespace(root=None),
    )
    assert _default_instruments_for_slot(no_static_slot, None) == ["CL", "NG"]

    empty_slot = SimpleNamespace(
        universe=SimpleNamespace(static=None, specs=None),
        bar_feed=SimpleNamespace(root=None),
    )
    with pytest.raises(ValueError, match="--instruments is required"):
        _default_instruments_for_slot(empty_slot, None)


@pytest.mark.parametrize("_futures_cli_slot", ["cn_futures", "global_futures"], indirect=True)
def test_verify_factor_causality_futures_slot_omits_instruments(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    _futures_cli_slot: dict[str, object],
) -> None:
    """Spec-First C1: verify-factor-causality resolves [root] when --instruments is omitted."""
    root = str(_futures_cli_slot["root"])
    proc = _run_cli_inprocess(
        capsys,
        monkeypatch,
        "verify-factor-causality",
        "--factor",
        str(_futures_cli_slot["factor_py"]),
        "--slot",
        str(_futures_cli_slot["slot_json"]),
        "--slot-db",
        str(_futures_cli_slot["db_path"]),
        "--frequency",
        "1d",
        "--start-date",
        "2026-01-06",
        "--end-date",
        "2026-01-09",
        "--n-truncations",
        "1",
        "--n-pit-samples",
        "1",
        "--output-root",
        str(tmp_path / "gate_out"),
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert payload["metrics"]["instruments"] == [root]
    assert payload["metrics"]["causal_gate"]["status"] == "passed"


@pytest.mark.parametrize(
    "panel_fast_path,feed_rev,adjusted_pricing,expected_mode,expected_rev_reason",
    [
        (False, False, False, "vectorized", "immutable_no_revision"),
        (False, True, False, "pit_replay", "feed_has_historical_revision"),
        (False, None, False, "pit_replay", "unverified_bar_feed"),
        (True, False, False, "vectorized", "immutable_no_revision"),
        (True, True, True, "pit_replay", "feed_has_historical_revision"),
    ],
)
def test_protocol_capability_dispatch_for_synthetic_slot_c2(
    panel_fast_path: bool, feed_rev: bool | None, adjusted_pricing: bool,
    expected_mode: str, expected_rev_reason: str,
) -> None:
    """Spec-First C2: synthetic Protocol Slot runs FactorBase end-to-end without A-share binding."""
    from types import SimpleNamespace
    from utils.factor_core.bar_bridge import PRICE_ADJUSTED_ATTR, execution_panel
    from utils.factor_core.slot_binding import adjust_panel, config_identity, uses_ashare_panel
    from utils.session_calendar import SessionCalendar
    from utils.slots import ExecutionProfile, InstrumentSpec, MarketSlot

    cal = SessionCalendar("XSHG", "2026-01-05", "2026-01-06")
    profile = ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session")

    def _read_bars(instruments, frequency, *, start_utc, end_utc, as_of_utc=None):
        df = pd.DataFrame([
            {"instrument_id": i, "timestamp_utc": ts, "open": px, "high": px + 0.5, "low": px - 0.5,
             "close": px, "volume": 100.0, "amount": px * 100.0, "factor": 2.0}
            for i in instruments for ts, px in (
                (pd.Timestamp("2026-01-05T07:00:00Z"), 10.0),
                (pd.Timestamp("2026-01-06T07:00:00Z"), 11.0),
            )
        ])
        return df.loc[df["timestamp_utc"].between(pd.Timestamp(start_utc), pd.Timestamp(end_utc))].reset_index(drop=True)

    feed_ns: dict[str, object] = {
        "provider_kind": "synthetic_proto",
        "supports_panel_fast_path": panel_fast_path,
        "uses_factor_adjusted_pricing": adjusted_pricing,
        "read_signal_bars": _read_bars,
        "read_execution_bars": _read_bars,
        "adjust_factor_panel": lambda frame, col: frame.assign(close=frame["close"] * 2.0),
    }
    if feed_rev is not None:
        feed_ns["supports_historical_revision"] = feed_rev
    synth_slot = MarketSlot(
        "synthetic_c2", cal, SimpleNamespace(**feed_ns),
        SimpleNamespace(provider_kind="synthetic_proto", supports_historical_revision=False,
                        instrument_spec=lambda i: InstrumentSpec(i, "equity", "CNY", 100),
                        resolve_universe=lambda u, **kw: ["A"], resolve_active_contract=lambda i, **kw: i),
        SimpleNamespace(provider_kind="synthetic_proto", supports_historical_revision=False,
                        read_aux_features=lambda grid, **kw: grid.assign(available_at_utc=grid.timestamp_utc)),
        SimpleNamespace(provider_kind="synthetic_proto", execution_profile=profile,
                        tradability_mask=lambda grid, **kw: pd.Series(True, index=grid.index)),
    )
    assert uses_ashare_panel(synth_slot) is False
    assert config_identity(synth_slot) is None

    class _ProtoFactor(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self):
            return self._fetch_raw_data(["close"], table_name="price_data")

        def calculate_factor(self, data):
            time, inst = ("date", "code") if "date" in data else ("timestamp_utc", "instrument_id")
            return data.pivot(index=time, columns=inst, values="close")

        def _get_cache_inputs(self):
            return {}

    factor = _ProtoFactor(
        None, "proto_c2", "2026-01-05", "2026-01-06", stock_pool=["A"],
        data_bindings={}, slot=synth_slot, pit_enabled=True, pit_factor_column="factor",
    )
    assert factor._ashare_panel is False and factor.slot is synth_slot
    assert slot_has_historical_revision(factor) == (expected_mode == "pit_replay", expected_rev_reason)
    assert resolve_slot_execution_mode(factor, FactorBase)[0] == expected_mode
    expected_closes = [20.0, 22.0] if adjusted_pricing else [10.0, 11.0]
    assert factor.get_factor_values()["A"].tolist() == expected_closes
    exec_panel = execution_panel(factor, "close", adjusted=True)
    assert exec_panel["A"].tolist() == expected_closes
    assert exec_panel.attrs[PRICE_ADJUSTED_ATTR] is adjusted_pricing
    assert float(adjust_panel(factor, pd.DataFrame({"close": [10.0], "factor": [2.0]}))["close"].iloc[0]) == (20.0 if adjusted_pricing else 10.0)


@pytest.fixture(scope="module")
def _c4_slot_bundle(tmp_path_factory: pytest.TempPathFactory):
    from market_db_samples import declare_market_db
    from slots.jq_ashare_local import build_jq_ashare_local

    decl_slot, _ = _build_dense_declarative_slot(tmp_path_factory.mktemp("decl_c4"), with_aux=True)
    with duckdb.connect(config={"threads": 1}) as fut_conn, duckdb.connect(config={"threads": 1}) as cn_conn:
        _populate(fut_conn, root="CU", exchange="SHFE", start="2026-01-05", end="2026-01-09", expiries=["2026-02", "2026-03"])
        fut_none = build_cn_futures_slot(fut_conn, product_root="CU", start="2026-01-05", end="2026-01-09", adjustment="none")
        fut_adj = build_cn_futures_slot(fut_conn, product_root="CU", start="2026-01-05", end="2026-01-09", adjustment="ratio_back")
        declare_market_db(cn_conn, "cn_equity")
        cn_slot = build_jq_ashare_local(cn_conn, start="2026-01-05", end="2026-01-07")
        yield {"decl": decl_slot, "fut_none": fut_none, "fut_adj": fut_adj, "cn_slot": cn_slot, "cn_conn": cn_conn}


def test_builtin_slot_families_capability_and_mode_compatibility_c4(_c4_slot_bundle: dict[str, object]) -> None:
    """Spec-First C4: A-share, Declarative, and Futures slots preserve exact dispatch."""
    from types import SimpleNamespace
    from utils.factor_core.slot_binding import bind_ashare_slot, config_identity, uses_ashare_panel

    decl_slot = _c4_slot_bundle["decl"]
    assert (decl_slot.provider_kind, decl_slot.supports_historical_revision, decl_slot.supports_panel_fast_path) == ("declarative", False, False)
    assert uses_ashare_panel(decl_slot) is False
    assert config_identity(decl_slot) == decl_slot.slot_config_hash
    assert config_identity(replace(decl_slot, slot_config_hash=None)) is not None
    assert slot_has_historical_revision(SimpleNamespace(slot=decl_slot)) == (False, "immutable_no_revision")

    fut_none, fut_adj = _c4_slot_bundle["fut_none"], _c4_slot_bundle["fut_adj"]
    assert (fut_none.provider_kind, fut_none.supports_historical_revision, fut_adj.supports_historical_revision) == ("futures", False, True)
    assert uses_ashare_panel(fut_none) is False and config_identity(fut_none) is not None
    assert slot_has_historical_revision(SimpleNamespace(slot=fut_none)) == (False, "immutable_no_revision")
    assert slot_has_historical_revision(SimpleNamespace(slot=fut_adj))[0] is True

    cn_slot, cn_conn = _c4_slot_bundle["cn_slot"], _c4_slot_bundle["cn_conn"]
    assert (cn_slot.provider_kind, cn_slot.supports_historical_revision,
            cn_slot.uses_factor_adjusted_pricing, cn_slot.supports_panel_fast_path) == ("jq_ashare_local", True, True, True)

    class _FactorProbe:
        db_connection, _duckdb_adapter, duckdb_path = cn_conn, None, None
        data_bindings, data_config_path, session_view, session_calendar = {}, None, "ETH", None
        start_date, end_date = "2026-01-05", "2026-01-07"

    bound = bind_ashare_slot(_FactorProbe(), cn_slot)
    assert uses_ashare_panel(bound) is True and config_identity(bound) is not None


def test_declarative_custom_aux_has_no_implicit_cache_identity(_c4_slot_bundle: dict[str, object]) -> None:
    """B2 regression: subclasses of built-in Slots do not inherit cache identity."""
    import copy
    from dataclasses import replace
    from slots.declarative.slot import DeclarativeAuxFeatures
    from utils.factor_core.slot_binding import config_identity

    class ChangedAux(DeclarativeAuxFeatures):
        def read_aux_features(self, grid, *, features):
            return super().read_aux_features(grid, features=features).assign(val_ep=1.0)

    decl_slot = _c4_slot_bundle["decl"]
    assert config_identity(replace(decl_slot, slot_config_hash=None, aux_features=ChangedAux(decl_slot.aux_features.source))) is None

    fut_none = _c4_slot_bundle["fut_none"]
    class CustomFutures(type(fut_none.bar_feed)): pass
    custom_fut = copy.copy(fut_none.bar_feed)
    custom_fut.__class__ = CustomFutures
    assert config_identity(replace(fut_none, slot_config_hash=None, bar_feed=custom_fut, universe=custom_fut, aux_features=custom_fut, microstructure=custom_fut)) is None


def test_causal_gate_package_boundary_and_legacy_alias_c1() -> None:
    """Spec-First C1: causal_gate lives under backtest_and_analysis with zero tools/scripts imports."""
    import ast
    from backtest_and_analysis.evaluation import causal_gate as new_mod
    from tools.agent_harness import causal_gate as legacy_mod

    assert legacy_mod is new_mod
    for attr in (
        "CAUSAL_GATE_SCHEMA_VERSION",
        "CausalFastPathGateError",
        "CausalGateResult",
        "causal_gate_semantic_summary",
        "validate_causal_gate_evidence",
        "verify_factor_causality",
        "_perturb_future_factor",
    ):
        assert getattr(legacy_mod, attr) is getattr(new_mod, attr)

    forbidden_prefixes = (
        "tools",
        "scripts",
        "backtest_and_analysis.time_series.csv_reader",
        "backtest_and_analysis.time_series.factor_bridge",
    )
    causal_path = REPO_ROOT / "backtest_and_analysis/evaluation/causal_gate.py"
    tree = ast.parse(causal_path.read_text(encoding="utf-8"), filename=str(causal_path))
    bad_imports: list[str] = []
    for node in ast.walk(tree):
        mods = (
            [alias.name for alias in node.names]
            if isinstance(node, ast.Import)
            else [node.module]
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module
            else []
        )
        for mod in mods:
            if any(mod == prefix or mod.startswith(f"{prefix}.") for prefix in forbidden_prefixes):
                bad_imports.append(mod)
    assert bad_imports == []

    for caller_rel in (
        "run_analysis_main.py",
        "tools/agent_harness/handlers/causal_gate.py",
        "tools/agent_harness/handlers/time_series.py",
        "tools/agent_harness/time_series_analysis.py",
    ):
        caller_tree = ast.parse((REPO_ROOT / caller_rel).read_text(encoding="utf-8"), filename=caller_rel)
        legacy_refs: list[str] = []
        for node in ast.walk(caller_tree):
            if isinstance(node, ast.ImportFrom) and node.module == "tools.agent_harness.causal_gate":
                legacy_refs.append(node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "tools.agent_harness.causal_gate":
                        legacy_refs.append(alias.name)
        assert legacy_refs == [], f"{caller_rel} still imports {legacy_refs}"


@pytest.mark.parametrize("leaky", [True, False])
def test_causal_gate_legacy_and_canonical_paths_i1_parity_c2_c3(
    leaky: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spec-First C2/C3: lookahead rejection (C2), causal pass with future perturbation (C3), and monkeypatch parity."""
    import run_analysis_main
    from backtest_and_analysis.evaluation import causal_gate as new_mod
    from tools.agent_harness import causal_gate as legacy_mod

    dates = pd.bdate_range("2026-01-05", periods=8)
    raw = pd.DataFrame({
        "date": list(dates) * 2,
        "code": ["000001.XSHE"] * len(dates) + ["000002.XSHE"] * len(dates),
        "close": [10.0 + i for i in range(len(dates))] + [20.0 + 0.5 * i for i in range(len(dates))],
        "factor": [1.0] * (2 * len(dates)),
    })
    perturbed_raw = raw.copy()
    future_mask = perturbed_raw["date"] > dates[3]
    perturbed_raw.loc[future_mask, "close"] = perturbed_raw.loc[future_mask, "close"] * 100.0

    def _make_factor(panel: pd.DataFrame) -> FactorBase:
        class _Probe(FactorBase):
            CAUSAL_VECTORIZED = True

            def _get_raw_data_for_factor(self):
                return panel.copy()

            def calculate_factor(self, data):
                wide = data.pivot(index="date", columns="code", values="close").sort_index()
                return wide.shift(-1) if leaky else wide.rolling(2, min_periods=1).mean()

        return _Probe(
            None, f"probe_{leaky}", dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d"),
            stock_pool=["000001.XSHE", "000002.XSHE"], data_bindings={}, pit_enabled=False,
        )

    g_new = new_mod.verify_factor_causality(_make_factor(raw), n_truncations=2, seed=11)
    g_old = legacy_mod.verify_factor_causality(_make_factor(raw), n_truncations=2, seed=11)
    assert g_new.causal_passed is (not leaky)
    assert g_old.causal_passed is (not leaky)
    assert g_new.status == g_old.status
    assert g_new.failure_reason == g_old.failure_reason
    validate_causal_gate_evidence(g_new.to_dict())

    if leaky:
        cfg: dict = {"causal_gate_policy": "reject"}
        with pytest.raises(legacy_mod.CausalFastPathGateError) as exc_info:
            run_analysis_main._run_causal_gate_for_factor(_make_factor(raw), cfg)
        assert isinstance(exc_info.value, new_mod.CausalFastPathGateError)
    else:
        f_base = _make_factor(raw)
        f_pert = _make_factor(perturbed_raw)
        assert new_mod.verify_factor_causality(f_base, n_truncations=2, seed=11).causal_passed is True
        assert new_mod.verify_factor_causality(f_pert, n_truncations=2, seed=11).causal_passed is True
        prefix_base = f_base.get_factor_values().loc[:dates[3]]
        prefix_pert = f_pert.get_factor_values().loc[:dates[3]]
        pd.testing.assert_frame_equal(prefix_base, prefix_pert)

        # Monkeypatching via legacy module alias must transparently reach run_analysis_main callers.
        calls: list[str] = []
        orig_verify = new_mod.verify_factor_causality

        def _wrapped_verify(factor_arg, **kwargs):
            calls.append(factor_arg.factor_name)
            return orig_verify(factor_arg, **kwargs)

        monkeypatch.setattr(legacy_mod, "verify_factor_causality", _wrapped_verify)
        report = run_analysis_main._run_causal_gate_for_factor(_make_factor(raw), {"causal_gate_policy": "reject"})
        assert calls == ["probe_False"]
        assert report is not None and report["status"] == "passed"


@pytest.mark.parametrize(
    ("variant", "causal_flag", "slot_mode", "expected_ok", "expected_status", "expected_mode", "expected_reason"),
    [
        ("c1_shift_neg2", None, "auto", False, "failed_rejected", "rejected", "lookahead_truncation_mismatch"),
        ("c2_bfill", None, "auto", False, "failed_rejected", "rejected", "lookahead_bfill_nan_probe_mismatch"),
        ("c2_full_zscore", None, "auto", False, "failed_rejected", "rejected", "lookahead_truncation_mismatch"),
        ("c3_causal_pct_change", None, "auto", True, "passed", "vectorized", None),
        ("c4_non_causal_false", False, "auto", False, "failed_rejected", "rejected", "non_causal_factor"),
        ("c5_pit_replay_none", None, "pit_replay", False, "failed_rejected", "rejected", "pit_replay_unsupported_on_panel"),
        ("c5_pit_replay_true", True, "pit_replay", False, "failed_rejected", "rejected", "pit_replay_unsupported_on_panel"),
        ("c7_missing_raw_hook", None, "auto", False, "failed_rejected", "rejected", "unverifiable_missing_raw_data_hook"),
    ],
)
@pytest.mark.parametrize("policy", ["reject", "fallback"])
def test_ashare_undeclared_and_boundary_causal_gate_i1(
    variant: str,
    causal_flag: bool | None,
    slot_mode: str,
    expected_ok: bool,
    expected_status: str,
    expected_mode: str,
    expected_reason: str | None,
    policy: str,
) -> None:
    """Spec-First C1-C5/C7 (, I1): enforce A-share causal gate without CAUSAL_VECTORIZED=True."""
    import run_analysis_main
    from backtest_and_analysis.evaluation.causal_gate import CausalFastPathGateError

    dates = pd.bdate_range("2026-01-05", periods=10)
    raw = pd.DataFrame({
        "date": list(dates) * 2,
        "code": ["000001.XSHE"] * len(dates) + ["000002.XSHE"] * len(dates),
        "close": [10.0 + i * 1.1 + (0.4 if i % 2 else -0.2) for i in range(len(dates))]
        + [20.0 + i * 0.7 + (0.3 if i % 3 else -0.1) for i in range(len(dates))],
        "factor": [1.0] * (2 * len(dates)),
    })

    if variant == "c7_missing_raw_hook":
        class _ProbeFactor(FactorBase):
            CAUSAL_VECTORIZED = causal_flag

            def get_factor_values(self, force_recalculate: bool = False) -> pd.DataFrame:
                return raw.pivot(index="date", columns="code", values="close").sort_index()
    else:
        def _calc(_self, data: pd.DataFrame) -> pd.DataFrame:
            prices = data.pivot(index="date", columns="code", values="close").sort_index()
            if variant == "c1_shift_neg2":
                return prices.shift(-2) / prices - 1.0
            if variant == "c2_bfill":
                return prices.bfill()
            if variant == "c2_full_zscore":
                return (prices - prices.mean()) / prices.std()
            return prices.pct_change(5, fill_method=None)

        class _ProbeFactor(FactorBase):
            CAUSAL_VECTORIZED = causal_flag

            def _get_raw_data_for_factor(self) -> pd.DataFrame:
                return raw.copy()

            calculate_factor = _calc

    factor = _ProbeFactor(
        None, f"probe_{variant}", dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d"),
        stock_pool=["000001.XSHE", "000002.XSHE"], data_bindings={}, pit_enabled=False,
        slot_execution_mode=slot_mode,
    )
    if variant == "c4_non_causal_false":
        with pytest.raises(RuntimeError, match="no pit_replay fallback"):
            factor.get_factor_values()
        with pytest.raises(RuntimeError, match="no pit_replay fallback"):
            factor.get_factor_values_unfiltered_chunked(1)

    gate = verify_factor_causality(factor, n_truncations=2, seed=42, on_failure=policy, apply_to_factor=True)
    assert gate.ok is expected_ok
    assert gate.causal_passed is expected_ok
    assert gate.status == expected_status
    assert gate.resolved_mode == expected_mode
    assert gate.failure_reason == expected_reason
    validate_causal_gate_evidence(gate.to_dict())

    cfg: dict = {"causal_gate_policy": policy}
    if not expected_ok:
        if variant != "c7_missing_raw_hook":
            with pytest.raises(RuntimeError, match="no pit_replay fallback"):
                factor.get_factor_values()
        else:
            with pytest.raises(RuntimeError, match="no pit_replay fallback"):
                factor.get_factor_values_unfiltered()
        with pytest.raises(RuntimeError, match="no pit_replay fallback"):
            factor.get_factor_values_unfiltered_chunked(1)
        with pytest.raises(CausalFastPathGateError):
            run_analysis_main._run_causal_gate_for_factor(factor, cfg)
        assert cfg["_causal_gate_failure"]["status"] == "failed_rejected"
        assert cfg["_causal_gate_failure"]["resolved_mode"] == "rejected"
        return

    report = run_analysis_main._run_causal_gate_for_factor(factor, cfg)
    assert report is not None and report["status"] == "passed" and report["resolved_mode"] == "vectorized"
    # I1: truncating or mutating future dates leaves t <= T1 identical.
    cutoff = dates[6]
    perturbed_raw = raw.copy()
    perturbed_raw.loc[perturbed_raw["date"] > cutoff, "close"] *= 50.0
    base_vals = factor.get_factor_values().loc[:cutoff]
    pert_factor = _ProbeFactor(
        None, "probe_pert", dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d"),
        stock_pool=["000001.XSHE", "000002.XSHE"], data_bindings={}, pit_enabled=False,
    )
    pert_factor._get_raw_data_for_factor = lambda: perturbed_raw.copy()
    assert verify_factor_causality(pert_factor, n_truncations=2, seed=42, apply_to_factor=True).ok is True
    pd.testing.assert_frame_equal(base_vals, pert_factor.get_factor_values().loc[:cutoff])


@pytest.mark.parametrize("leaky", [True, False], ids=["c1_undeclared_shift_neg2_rejected", "c3_undeclared_causal_passed"])
def test_single_factor_analysis_cli_blocks_undeclared_lookahead_and_passes_causal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, leaky: bool,
) -> None:
    """Spec-First C1/C3: CLI single-factor-analysis exits 4 on undeclared shift(-2) and 0 on causal pct_change."""
    from calendar_test_support import seed_calendar
    from market_db_samples import declare_market_db

    monkeypatch.delenv("QUANT_DATA_BINDINGS", raising=False)
    all_dates = pd.bdate_range("2026-01-05", periods=25)
    dates = all_dates[:20]
    all_date_list = [d.strftime("%Y-%m-%d") for d in all_dates]
    date_list = [d.strftime("%Y-%m-%d") for d in dates]
    cfg_path = tmp_path / "ashare_cli.json"
    db_path = tmp_path / "ashare_cli.duckdb"
    stocks = ["000001.XSHE", "000002.XSHE", "000003.XSHE", "000004.XSHE", "000005.XSHE"]
    with duckdb.connect(str(db_path)) as conn:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2026-01-01", "2026-02-20")
        rows = [
            (d, s, 10.0 + i * 0.5 + j, 10.2 + i * 0.5 + j, 9.8 + i * 0.5 + j, 10.0 + i * 0.5 + j, 1000.0, 10000.0, 1.0)
            for i, d in enumerate(all_date_list)
            for j, s in enumerate(stocks)
        ]
        frame = pd.DataFrame(rows, columns=["date", "stock_code", "open", "high", "low", "close", "volume", "money", "factor"])
        conn.register("_px", frame)
        conn.execute("CREATE TABLE price_data_daily AS SELECT CAST(date AS DATE) AS date, stock_code, open, high, low, close, volume, money, factor FROM _px")
    cfg_path.write_text(
        json.dumps({
            "duckdb_path": str(db_path),
            "price_table": "price_data_daily",
            "results_duckdb_path": str(tmp_path / "results.duckdb"),
            "results_export_parquet": False,
            "start_date": date_list[0],
            "end_date": date_list[-1],
            "code_list": stocks,
            "ic_periods": [1],
            "n_quantiles": 2,
            "use_dynamic_pools": False,
            "use_precomputed_returns": False,
            "max_workers": 1,
        }),
        encoding="utf-8",
    )
    raw_block = (
        f"        dates = pd.to_datetime({date_list!r})\n"
        f"        return pd.DataFrame({{'date': list(dates) * {len(stocks)}, "
        f"'code': [s for s in {stocks!r} for _ in dates], "
        f"'close': [10.0 + i * (1 + j * 0.2) + (i % 3) * 0.1 for j in range({len(stocks)}) for i in range(len(dates))], "
        f"'factor': [1.0] * ({len(stocks)} * len(dates))}})\n"
    )
    formula = "        return prices.shift(-2) / prices - 1.0\n" if leaky else "        return prices.pct_change(2, fill_method=None)\n"
    factor_py = _write_factor_module(
        tmp_path / ("undeclared_shift.py" if leaky else "undeclared_causal.py"),
        f"class Undeclared{'Lookahead' if leaky else 'Causal'}Factor(FactorBase):\n"
        "    def _get_raw_data_for_factor(self):\n"
        + raw_block
        + "    def calculate_factor(self, data):\n"
        "        prices = data.pivot(index='date', columns='code', values='close').sort_index()\n"
        + formula,
    )
    extra = ("--causal-gate-policy", "fallback") if leaky else ()
    proc = _run_cli_inprocess(
        capsys, monkeypatch,
        "single-factor-analysis", "--config", str(cfg_path), "--factor", str(factor_py),
        *extra, "--output-root", str(tmp_path / "out_cli"),
    )
    payload = json.loads(proc.stdout)
    if leaky:
        assert proc.returncode == harness_cli.EXIT_QUALITY_GATE
        assert payload["ok"] is False
        assert payload["summary"]["reason"] == "causal_fast_path_gate_failed"
        assert payload["metrics"]["causal_gate"]["status"] == "failed_rejected"
        assert payload["metrics"]["causal_gate"]["resolved_mode"] == "rejected"
    else:
        assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
        assert payload["ok"] is True
        assert payload["metrics"]["causal_gate"]["status"] == "passed"
        assert payload["metrics"]["causal_gate"]["causal_passed"] is True
        assert payload["metrics"]["causal_gate"]["resolved_mode"] == "vectorized"


def test_ashare_gate_checks_actual_unfiltered_execution_i1() -> None:
    import run_analysis_main
    from backtest_and_analysis.evaluation.causal_gate import CausalFastPathGateError

    dates = pd.bdate_range("2026-01-05", periods=12)
    raw = pd.DataFrame({"date": dates, "code": "A", "close": [10.0 + i * i / 5 for i in range(12)], "factor": 1.0})

    class Probe(FactorBase):
        def _get_raw_data_for_factor(self):
            return raw.copy()

        def calculate_factor(self, data):
            return data.pivot(index="date", columns="code", values="close").pct_change(2, fill_method=None)

        def get_factor_values_unfiltered(self, force_recalculate=False):
            p = self._get_raw_data_for_factor().pivot(index="date", columns="code", values="close")
            return p.shift(-2) / p - 1

    f = Probe(None, "actual_route", "2026-01-05", "2026-01-20", stock_pool=["A"], data_bindings={}, pit_enabled=False)
    with pytest.raises(CausalFastPathGateError):
        run_analysis_main._run_causal_gate_for_factor(f, {})


@pytest.mark.parametrize("route", ["static", "dynamic"])
def test_ashare_gate_checks_execution_arguments_i1(route: str) -> None:
    import run_analysis_main
    from backtest_and_analysis.evaluation.causal_gate import CausalFastPathGateError

    dates = pd.bdate_range("2026-01-05", periods=12)
    raw = pd.DataFrame({
        "date": dates,
        "code": "A",
        "close": [10.0 + i * i / 5 for i in range(12)],
        "factor": 1.0,
    })

    class Base(FactorBase):
        def _get_raw_data_for_factor(self):
            return raw.copy()

        def calculate_factor(self, data):
            return data.pivot(index="date", columns="code", values="close").pct_change(2, fill_method=None)

        def actual(self, use_probe_path):
            data = self._get_raw_data_for_factor()
            if use_probe_path:
                return self.calculate_factor(data)
            p = data.pivot(index="date", columns="code", values="close")
            return p.shift(-2) / p - 1

    class Static(Base):
        def get_factor_values(self, force_recalculate=False):
            return self.actual(force_recalculate)

    class Dynamic(Base):
        def get_factor_values_unfiltered_chunked(self, chunk_size):
            return self.actual(chunk_size > 0)

    cls = Static if route == "static" else Dynamic
    f = cls(None, "arg_probe", "2026-01-05", "2026-01-20", stock_pool=["A"], data_bindings={}, pit_enabled=False)
    with pytest.raises(CausalFastPathGateError):
        run_analysis_main._run_causal_gate_for_factor(f, {})


@pytest.mark.parametrize(
    ("method_name", "override_kind", "expected_ok"),
    [
        ("get_factor_values", "class_lookahead", False),
        ("get_factor_values_unfiltered", "class_lookahead", False),
        ("get_factor_values_unfiltered_chunked", "class_lookahead", False),
        ("_get_factor_values_from_prepared_stock_chunks", "class_lookahead", False),
        ("_get_factor_values_by_rebalance_pool", "class_super", False),
        ("_get_market_factor_values", "class_super", False),
        ("get_bar_factor_frame", "class_super", False),
        ("get_factor_values_unfiltered", "class_super", False),
        ("get_factor_values_unfiltered_chunked", "class_super", False),
        ("_apply_pit_adjustment", "class_super", False),
        ("_get_factor_values_from_prepared_stock_chunks", "class_super", False),
        ("get_factor_values_unfiltered", "instance_patch", False),
        ("_get_factor_values_from_prepared_stock_chunks", "instance_patch", False),
        (None, "standard_clean", True),
    ],
)
def test_ashare_overridden_execution_paths_fail_closed_i1(
    method_name: str | None, override_kind: str, expected_ok: bool,
) -> None:
    """Round 3 (I1): overridden FactorBase execution paths fail closed; standard hooks pass."""
    import run_analysis_main
    from backtest_and_analysis.evaluation.causal_gate import CausalFastPathGateError

    dates = pd.bdate_range("2026-01-05", periods=12)
    raw = pd.DataFrame({
        "date": list(dates) * 2,
        "code": ["000001.XSHE"] * 12 + ["000002.XSHE"] * 12,
        "close": [10.0 + i * i / 5 for i in range(12)] + [20.0 + i * 0.5 for i in range(12)],
        "factor": 1.0,
    })

    def _override(self, *_args, **_kwargs):
        if override_kind == "class_super":
            return getattr(super(type(self), self), method_name)(*_args, **_kwargs)
        p = self._get_raw_data_for_factor().pivot(index="date", columns="code", values="close").sort_index()
        return p.shift(-2) / p - 1.0

    attrs = {
        "_get_raw_data_for_factor": lambda _self: raw.copy(),
        "calculate_factor": lambda _self, data: data.pivot(index="date", columns="code", values="close").sort_index().pct_change(2, fill_method=None),
    }
    if method_name is not None and override_kind != "instance_patch":
        attrs[method_name] = _override
    cls = type(f"_Override_{method_name}_{override_kind}", (FactorBase,), attrs)
    factor = cls(
        None, "override_probe", "2026-01-05", "2026-01-20",
        stock_pool=["000001.XSHE", "000002.XSHE"], data_bindings={}, pit_enabled=False,
    )
    if override_kind == "instance_patch" and method_name is not None:
        setattr(factor, method_name, lambda *_args, **_kwargs: raw.pivot(index="date", columns="code", values="close").pct_change(2, fill_method=None))
    gate = verify_factor_causality(factor, n_truncations=2, seed=42, apply_to_factor=True)
    validate_causal_gate_evidence(gate.to_dict())
    assert gate.ok is expected_ok
    if not expected_ok:
        assert gate.status == "failed_rejected"
        assert gate.causal_passed is False
        assert gate.fast_path_allowed is False
        assert gate.resolved_mode == "rejected"
        assert gate.failure_reason == "unverifiable_overridden_execution_path"
        assert gate.resolved_reason == "rejected_no_pit_replay:unverifiable_overridden_execution_path"
        with pytest.raises(CausalFastPathGateError):
            run_analysis_main._run_causal_gate_for_factor(factor, {})
    else:
        assert gate.status == "passed"
        assert gate.resolved_mode == "vectorized"
        report = run_analysis_main._run_causal_gate_for_factor(factor, {})
        assert report is not None and report["status"] == "passed"


def test_pit_gate_accepts_target_only_factor() -> None:
    """B5 & B7: fast causal gate checks daily split leaks, strict non-NaN, and tail(1) target-only PIT factors."""
    d = pd.bdate_range("2024-01-02", periods=4)
    raw = pd.DataFrame({"date": d, "code": "A", "close": [10., 12., 7., 8.], "factor": [1., 1., 2., 2.]})
    class F(FactorBase):
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, x): return x.pivot(index="date", columns="code", values="close").sort_index().tail(1)
    f = F(None, "target", "2024-01-02", "2024-01-05", stock_pool=["A"], data_bindings={}, pit_enabled=True)
    assert f.get_factor_values()["A"].tolist() == [10., 12., 7., 8.]
    assert verify_factor_causality(f, n_truncations=2, seed=42).causal_passed is True
    # Lightweight fast-shard causal checks on daily shift(-1) leak & causal non-I7 rolling.
    class ShiftLeak(FactorBase):
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, x): return x.pivot(index="date", columns="code", values="close").sort_index().shift(-1)
    assert verify_factor_causality(ShiftLeak(None, "sl", "2024-01-02", "2024-01-05", stock_pool=["A"], data_bindings={}, pit_enabled=True), n_truncations=2, seed=42).failure_reason == "lookahead_truncation_mismatch"


@pytest.mark.parametrize("fake,code,status,reason", [
    ("success", 0, "fake", "ok"),
    ("failure", 3, "failed", "command_failed"),
    ("degraded", 4, "failed", "research_metrics_degraded"),
    ("alignment_failed", 4, "failed", "alignment_threshold_failed"),
])
def test_verify_causality_fake_result(tmp_path, capsys, monkeypatch, fake, code, status, reason):
    proc = _run_cli_inprocess(
        capsys, monkeypatch, "verify-factor-causality", "--factor", "examples/momentum.py",
        "--fake-result", fake, "--output-root", str(tmp_path),
    )
    payload = json.loads(proc.stdout)
    assert proc.returncode == payload["exit_code"] == code
    assert payload["ok"] is (code == 0)
    assert payload["summary"]["status"] == status
    assert payload["summary"]["reason"] == reason
    assert payload["metrics"]["fake_result"] == fake


@pytest.mark.parametrize("route", ["panel_60d", "slot_72h"])
def test_nere3717_tail_boundary_cutoff_catches_last_step_lookahead(tmp_path: Path, route: str) -> None:
    """NERE-3717 (I1/I2): default 3-slot truncation includes tail cutoff t-1 and catches t-1 -> t leak."""
    if route == "panel_60d":
        dates = pd.bdate_range("2024-01-02", periods=60)
        stocks = ["000001.XSHE", "000002.XSHE", "000003.XSHE"]
        raw = pd.DataFrame(
            [(s, d, 100.0 + si * 10.0 + di, 1000.0, 1.0) for si, s in enumerate(stocks) for di, d in enumerate(dates)],
            columns=["code", "date", "close", "volume", "factor"],
        )

        class _TailLeakPanel(FactorBase):
            CAUSAL_VECTORIZED = True

            def _get_raw_data_for_factor(self):
                return raw.copy()

            def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
                c = data.pivot(index="date", columns="code", values="close").sort_index()
                out = c.copy()
                if len(c) >= 60:
                    out.iloc[58] = c.iloc[59]
                return out

        class _CausalPanel(FactorBase):
            CAUSAL_VECTORIZED = True

            def _get_raw_data_for_factor(self):
                return raw.copy()

            def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
                return data.pivot(index="date", columns="code", values="close").sort_index()

        kw = dict(stock_pool=stocks, data_bindings={}, pit_enabled=False)
        f_leak = _TailLeakPanel(None, "tail_leak_60d", str(dates[0].date()), str(dates[-1].date()), **kw)
        f_ok = _CausalPanel(None, "causal_60d", str(dates[0].date()), str(dates[-1].date()), **kw)
        g_leak = verify_factor_causality(f_leak, use_cache=False)
        g_ok = verify_factor_causality(f_ok, use_cache=False)
        assert (g_leak.ok, g_leak.status, g_leak.failure_reason) == (
            False, "failed_rejected", "lookahead_truncation_mismatch",
        )
        assert (g_ok.ok, g_ok.status, g_ok.failure_reason) == (True, "passed", None)
        assert len(g_ok.truncation_cutoffs) == 4
        assert dates[1].isoformat() in g_ok.truncation_cutoffs
        assert dates[-2].isoformat() in g_ok.truncation_cutoffs
        validate_causal_gate_evidence(g_leak.to_dict())
        validate_causal_gate_evidence(g_ok.to_dict())

        # I1 prefix invariance: future shock at t=59 must not alter causal values on t <= 58.
        perturbed = raw.copy()
        perturbed.loc[perturbed["date"] > dates[-2], "close"] = 99999.0
        base_prefix = f_ok.calculate_factor(raw).loc[: dates[-2]]
        pert_prefix = f_ok.calculate_factor(perturbed).loc[: dates[-2]]
        trunc_prefix = f_ok.calculate_factor(raw.loc[raw["date"] <= dates[-2]]).loc[: dates[-2]]
        pd.testing.assert_frame_equal(base_prefix, pert_prefix)
        pd.testing.assert_frame_equal(base_prefix, trunc_prefix)
        return

    slot, _ = _build_dense_declarative_slot(tmp_path, days=("2026-01-05", "2026-01-07"), frequency="60min")

    class _TailLeak72h(FactorBase):
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ordered = data.sort_values(["instrument_id", "timestamp_utc"]).copy()
            vals = ordered["close"].astype(float).copy()
            for _, grp in ordered.groupby("instrument_id", sort=False):
                if len(grp) >= 72:
                    vals.loc[grp.index[70]] = float(grp["close"].iloc[71])
            return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=vals)

    class _Causal72h(FactorBase):
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"].astype(float))

    kw_72 = dict(
        stock_pool=["BTC-USD", "ETH-USD"],
        slot=slot,
        data_frequency="60min",
        analysis_mode="time_series",
        pit_enabled=False,
    )
    f_leak = _TailLeak72h(None, "tail_leak_72h", "2026-01-05", "2026-01-07", **kw_72)
    f_ok = _Causal72h(None, "causal_72h", "2026-01-05", "2026-01-07", **kw_72)
    g_leak = verify_factor_causality(f_leak, use_cache=False)
    g_ok = verify_factor_causality(f_ok, use_cache=False)
    assert (g_leak.ok, g_leak.status, g_leak.failure_reason) == (
        False, "failed_rejected", "lookahead_truncation_mismatch",
    )
    assert (g_ok.ok, g_ok.status, g_ok.failure_reason) == (True, "passed", None)
    assert len(g_ok.truncation_cutoffs) == 3
    avail_clock = set(pd.DatetimeIndex(f_ok._slot_clock()["signal_available_at"]).unique())
    expected_tail = sorted(avail_clock)[-2]
    assert expected_tail.isoformat() in g_ok.truncation_cutoffs
    # I2 calendar/clock consistency: every selected cutoff is a declared slot availability timestamp.
    assert {pd.Timestamp(ts) for ts in g_ok.truncation_cutoffs} <= avail_clock


def test_nere3717_tail_probe_coexists_with_high_priority_cutoffs_within_budget(tmp_path: Path) -> None:
    """NERE-3717 (I1/I2): tail cutoff shares the 3-slot budget with pool, boundary, and month-end probes."""
    from backtest_and_analysis.evaluation import causal_gate as cg

    interior = list(pd.bdate_range("2024-01-02", periods=60)[:-1])
    tail = interior[-1]
    pool = [interior[10], interior[30]]
    boundary = [interior[5], interior[25]]
    period = cg._find_period_boundary_cutoffs(interior, [*interior, pd.Timestamp("2024-03-26")])
    rng = np.random.default_rng(42)

    sel_all = cg._select_cutoffs(
        interior, 3, rng, priority=cg._build_truncation_priority(interior, primary=pool, secondary=boundary, period=period),
    )
    assert len(sel_all) == 3 and set(sel_all) == {pool[0], boundary[0], tail}

    sel_nb = cg._select_cutoffs(
        interior, 3, rng, priority=cg._build_truncation_priority(interior, primary=pool, period=period),
    )
    assert len(sel_nb) == 3 and set(sel_nb) == {pool[0], period[0], tail}

    sel_np = cg._select_cutoffs(
        interior, 3, rng, priority=cg._build_truncation_priority(interior, secondary=boundary, period=period),
    )
    assert len(sel_np) == 3 and set(sel_np) == {boundary[0], period[0], tail}

    # Rebalancing active cutoffs stays within the 3-slot budget, keeps active output tail, and preserves structural probes.
    output_active = interior[10:-3]
    sup = cg._supplement_active_cutoffs([interior[0], interior[1], tail], interior[10:], output_active, period, 3, rng)
    assert len(sup) <= 3 and output_active[-1] in sup
    sup_struct = cg._supplement_active_cutoffs(
        [period[0], interior[1], tail], interior[10:], interior[-10:-3], period, 3, rng,
        preserve_priority=period[:1],
    )
    assert len(sup_struct) <= 3 and period[0] in sup_struct and interior[-4] in sup_struct
    pinned_out = interior[2]
    sup_pinned = cg._supplement_active_cutoffs(
        [pinned_out, period[0], tail], interior[10:], output_active, period, 3, rng,
        preserve_priority=period[:1],
        pinned_cutoffs=(pinned_out,),
    )
    assert len(sup_pinned) <= 3 and pinned_out in sup_pinned and output_active[-1] in sup_pinned

    # End-to-end dynamic pool + month-end + NaN gap boundary + random draw + tail leak.
    slot, _ = _build_dense_declarative_slot(tmp_path, days=("2026-01-30", "2026-02-02"), frequency="60min")
    bars_csv = tmp_path / "slot_data" / "bars.csv"
    bars_df = pd.read_csv(bars_csv)
    bars_df.loc[bars_df.index[4], "close"] = np.nan
    bars_df.to_csv(bars_csv, index=False)

    pools_by_period = {
        "2026-01-30": ["BTC-USD"],
        "2026-02-01": ["BTC-USD", "ETH-USD"],
    }

    class _MultiProbeTailLeak(FactorBase):
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ordered = data.sort_values(["instrument_id", "timestamp_utc"]).copy()
            vals = ordered["close"].astype(float).copy()
            for _, grp in ordered.groupby("instrument_id", sort=False):
                if len(grp) >= 96:
                    vals.loc[grp.index[-2]] = float(grp["close"].iloc[-1])
            return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=vals)

    class _MultiProbeCausal(FactorBase):
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"].astype(float))

    kw_multi = dict(
        slot=slot,
        data_frequency="60min",
        analysis_mode="time_series",
        pit_enabled=False,
        use_dynamic_pool=True,
        stock_pools_by_period=pools_by_period,
    )
    g_leak = verify_factor_causality(
        _MultiProbeTailLeak(None, "mp_leak", "2026-01-30", "2026-02-02", **kw_multi),
        use_cache=False,
    )
    g_ok = verify_factor_causality(
        _MultiProbeCausal(None, "mp_ok", "2026-01-30", "2026-02-02", **kw_multi),
        use_cache=False,
    )
    assert (g_leak.ok, g_leak.status, g_leak.failure_reason) == (
        False, "failed_rejected", "lookahead_truncation_mismatch",
    )
    assert (g_ok.ok, g_ok.status, g_ok.failure_reason) == (True, "passed", None)
    assert g_ok.truncation_cutoffs == g_leak.truncation_cutoffs
    assert len(g_ok.truncation_cutoffs) == 4
    assert {"2026-01-30T04:00:00+00:00", "2026-02-01T00:00:00+00:00"} <= set(g_ok.truncation_cutoffs)
    assert pd.Timestamp("2026-02-02T23:00:00+00:00").isoformat() in g_ok.truncation_cutoffs

    # Rebalance-only dynamic pool replay with 4 decision dates catches penultimate-cutoff tail leak.
    rdates = pd.bdate_range("2024-01-02", periods=20)
    rraw = pd.DataFrame(
        [(s, d, 10.0 + si + di, 100.0, 1.0) for si, s in enumerate(["A", "B", "C"]) for di, d in enumerate(rdates)],
        columns=["code", "date", "close", "volume", "factor"],
    )
    rpools = {
        str(rdates[2].date()): ["A"],
        str(rdates[6].date()): ["B"],
        str(rdates[10].date()): ["C"],
        str(rdates[14].date()): ["A", "B"],
        str(rdates[18].date()): ["A", "C"],
    }

    class _RebalTailLeak(FactorBase):
        def _get_rebalance_pool_spec(self):
            return {"window_bars": 2, "rebalance_only": True}

        def _get_raw_data_for_factor(self):
            return rraw.loc[rraw["code"].isin(self.all_stocks)].copy()

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            piv = data.pivot(index="date", columns="code", values="close").sort_index()
            if pd.Timestamp(self.end_date) >= rdates[18] and rdates[13] in piv.index:
                piv.loc[rdates[13]] = piv.loc[rdates[13]] + 999.0
            return piv

    f_rleak = _RebalTailLeak(
        None, "rebal_tail_leak", str(rdates[0].date()), str(rdates[-1].date()),
        use_dynamic_pool=True, pit_enabled=False, data_bindings={}, stock_pools_by_period=rpools,
    )
    g_rleak = verify_factor_causality(f_rleak, use_cache=False)
    assert (g_rleak.ok, g_rleak.status, g_rleak.failure_reason) == (
        False, "failed_rejected", "lookahead_truncation_mismatch",
    )


@pytest.mark.parametrize("seed", [42, 0])
def test_nere3717_sparse_warmup_keeps_effective_tail_within_default_budget(seed: int) -> None:
    """NERE-3717 R1/R2 P1-2: warmup with trailing NaN days keeps effective tail and actual evals within 4 slots including the shock."""
    from unittest.mock import patch

    from backtest_and_analysis.evaluation import causal_gate as cg

    dates = pd.bdate_range("2024-01-02", periods=60)
    raw = pd.DataFrame(dict(date=dates, code="000001.XSHE", close=100.0 + np.arange(60), factor=1.0))

    class _CausalWarmup(FactorBase):
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 18

        def _get_raw_data_for_factor(self):
            return raw.copy()

        def calculate_factor(self, data):
            panel = data.pivot(index="date", columns="code", values="close")
            panel.loc[panel.index >= dates[-2]] = np.nan
            return panel

    factor = _CausalWarmup(
        None, f"warmup_{seed}", str(dates[18].date()), str(dates[-1].date()),
        stock_pool=["000001.XSHE"], data_bindings={}, pit_enabled=False,
    )
    original = cg._run_panel_truncation_checks
    executed: list[pd.Timestamp] = []

    def count_truncations(*args, **kwargs):
        with patch.object(cg, "_eval_panel_trunc_at", wraps=cg._eval_panel_trunc_at) as calls:
            output = original(*args, **kwargs)
            executed.extend(call.args[3] for call in calls.call_args_list)
        return output

    with patch.object(cg, "_run_panel_truncation_checks", count_truncations):
        result = verify_factor_causality(factor, seed=seed, use_cache=False)
    assert result.ok
    assert len(executed) == 4, executed
    assert len(executed) == len(result.truncation_cutoffs)
    assert {ts.isoformat() for ts in executed} == set(result.truncation_cutoffs)
    assert dates[-3].isoformat() in result.truncation_cutoffs
    assert pd.Timestamp("2024-02-29").isoformat() in result.truncation_cutoffs
    assert len(result.truncation_cutoffs) == 4


@pytest.mark.parametrize("seed", [42, 106])
def test_nere3730_sparse_tail_without_warmup_panel(seed: int) -> None:
    """NERE-3730 (I1): WARMUP_SESSIONS=0 sparse trailing-NaN panel catches active-tail leak within 4 slots including the shock."""
    from unittest.mock import patch

    from backtest_and_analysis.evaluation import causal_gate as cg

    dates = pd.bdate_range("2024-01-02", periods=60)
    raw = pd.DataFrame(dict(date=dates, code="000001.XSHE", close=100.0 + np.arange(60), factor=1.0))

    class _SparseTailLeakPanel(FactorBase):
        CAUSAL_VECTORIZED = True
        WARMUP_SESSIONS = 0

        def _get_raw_data_for_factor(self):
            return raw.copy()

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            if len(c) > 58:
                c.iloc[57] = c.iloc[58]
            c.loc[c.index > dates[57]] = np.nan
            return c

    class _SparseTailCausalPanel(FactorBase):
        CAUSAL_VECTORIZED = True
        WARMUP_SESSIONS = 0

        def _get_raw_data_for_factor(self):
            return raw.copy()

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            c.loc[c.index > dates[57]] = np.nan
            return c

    kw = dict(stock_pool=["000001.XSHE"], data_bindings={}, pit_enabled=False)
    f_leak = _SparseTailLeakPanel(None, f"sparse_tail_leak_{seed}", str(dates[0].date()), str(dates[-1].date()), **kw)
    f_ok = _SparseTailCausalPanel(None, f"sparse_tail_ok_{seed}", str(dates[0].date()), str(dates[-1].date()), **kw)

    g_leak = verify_factor_causality(f_leak, use_cache=False, seed=seed)
    assert (g_leak.ok, g_leak.status, g_leak.failure_reason) == (
        False, "failed_rejected", "lookahead_truncation_mismatch",
    )
    assert len(g_leak.truncation_cutoffs) == 4
    assert dates[57].isoformat() in g_leak.truncation_cutoffs

    original = cg._run_panel_truncation_checks
    executed: list[pd.Timestamp] = []

    def _count_truncations(*args, **kwargs):
        with patch.object(cg, "_eval_panel_trunc_at", wraps=cg._eval_panel_trunc_at) as calls:
            output = original(*args, **kwargs)
            executed.extend(call.args[3] for call in calls.call_args_list)
        return output

    with patch.object(cg, "_run_panel_truncation_checks", _count_truncations):
        g_ok = verify_factor_causality(f_ok, use_cache=False, seed=seed)
    assert (g_ok.ok, g_ok.status, g_ok.failure_reason) == (True, "passed", None)
    assert len(executed) == 4, executed
    assert len(executed) == len(g_ok.truncation_cutoffs)
    assert {ts.isoformat() for ts in executed} == set(g_ok.truncation_cutoffs)
    assert dates[57].isoformat() in g_ok.truncation_cutoffs
    assert pd.Timestamp("2024-02-29").isoformat() in g_ok.truncation_cutoffs

    # I1 prefix invariance: future shock after active tail dates[57] must not change causal prefix outputs.
    perturbed = raw.copy()
    perturbed.loc[perturbed["date"] > dates[57], "close"] = 99999.0
    pd.testing.assert_frame_equal(
        f_ok.calculate_factor(raw).loc[: dates[57]],
        f_ok.calculate_factor(perturbed).loc[: dates[57]],
    )
    pd.testing.assert_frame_equal(
        f_ok.calculate_factor(raw).loc[: dates[57]],
        f_ok.calculate_factor(raw.loc[raw["date"] <= dates[57]]).loc[: dates[57]],
    )


@pytest.mark.parametrize("route", ["panel_multistock", "slot_72h", "dynamic_bar_72h"])
def test_nere3730_sparse_tail_without_warmup_multistock_and_slot(tmp_path: Path, route: str) -> None:
    """NERE-3730 (I1/I2): WARMUP_SESSIONS=0 sparse trailing-NaN leak is caught on multi-stock panel, slot, and dynamic bar grid."""
    if route == "panel_multistock":
        days = pd.bdate_range("2024-01-02", periods=60)
        stocks = ["A", "B", "C"]
        raw = pd.DataFrame(
            [(d, s, 100.0 + i + j, 1000.0, 1.0) for i, d in enumerate(days) for j, s in enumerate(stocks)],
            columns=["date", "code", "close", "volume", "factor"],
        )

        class _MultiSparseLeak(FactorBase):
            CAUSAL_VECTORIZED = True
            WARMUP_SESSIONS = 0

            def _get_raw_data_for_factor(self):
                return raw.copy()

            def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
                close = data.pivot(index="date", columns="code", values="close").sort_index()
                out = close.copy()
                out.loc[out.index >= days[-2]] = np.nan
                if days[-2] in close.index:
                    out.loc[days[-3]] = close.loc[days[-2]]
                return out

        class _MultiSparseCausal(FactorBase):
            CAUSAL_VECTORIZED = True
            WARMUP_SESSIONS = 0

            def _get_raw_data_for_factor(self):
                return raw.copy()

            def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
                close = data.pivot(index="date", columns="code", values="close").sort_index()
                out = close.copy()
                out.loc[out.index >= days[-2]] = np.nan
                return out

        kw = dict(stock_pool=stocks, data_bindings={}, pit_enabled=False)
        g_leak = verify_factor_causality(
            _MultiSparseLeak(None, "multi_sparse_leak", str(days[0].date()), str(days[-1].date()), **kw),
            use_cache=False,
        )
        g_ok = verify_factor_causality(
            _MultiSparseCausal(None, "multi_sparse_ok", str(days[0].date()), str(days[-1].date()), **kw),
            use_cache=False,
        )
        assert (g_leak.ok, g_leak.status, g_leak.failure_reason) == (
            False, "failed_rejected", "lookahead_truncation_mismatch",
        )
        assert len(g_leak.truncation_cutoffs) == 4
        assert (g_ok.ok, g_ok.status, g_ok.failure_reason) == (True, "passed", None)
        assert len(g_ok.truncation_cutoffs) == 4
        assert days[-3].isoformat() in g_ok.truncation_cutoffs
        return

    if route == "slot_72h":
        slot, _ = _build_dense_declarative_slot(tmp_path, days=("2026-01-05", "2026-01-07"), frequency="60min")
        pit_flag = False
        instruments = ["BTC-USD", "ETH-USD"]
    else:
        from types import SimpleNamespace
        from utils.session_calendar import BarSchedule
        from utils.slots import ExecutionProfile, InstrumentSpec, MarketSlot

        base_slot, _ = _build_dense_declarative_slot(tmp_path, days=("2026-01-05", "2026-01-07"), frequency="60min")
        cal = base_slot.calendar
        sched = BarSchedule(cal, "60min", view="ETH", bucket_strategy="segment_anchored")
        bar_rows = []
        instruments = ["BTC-USD", "ETH-USD"]
        for inst_idx, inst in enumerate(instruments):
            step = 0
            for day in cal.sessions():
                for ts in sched.for_session(day.strftime("%Y-%m-%d"))["start_utc"]:
                    step += 1
                    px = 100.0 + 15.0 * inst_idx + 0.4 * step
                    bar_rows.append({
                        "instrument_id": inst, "timestamp_utc": pd.Timestamp(ts),
                        "open": px, "high": px + 1.0, "low": px - 1.0, "close": px + 0.2,
                        "volume": 50.0, "amount": (px + 0.2) * 50.0, "factor": 1.0,
                    })
        bars_all = pd.DataFrame(bar_rows)

        def _read_bars(insts, frequency, *, start_utc, end_utc, as_of_utc=None, **kwargs):
            m = (
                bars_all["instrument_id"].isin(list(insts))
                & bars_all["timestamp_utc"].between(pd.Timestamp(start_utc), pd.Timestamp(end_utc))
            )
            return bars_all.loc[m].reset_index(drop=True)

        profile = ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session")
        slot = MarketSlot(
            "synthetic_dyn_bar_72h", cal,
            SimpleNamespace(
                provider_kind="synthetic_proto", supports_panel_fast_path=False,
                uses_factor_adjusted_pricing=True, supports_historical_revision=False,
                read_signal_bars=_read_bars, read_execution_bars=_read_bars,
            ),
            SimpleNamespace(
                provider_kind="synthetic_proto", supports_historical_revision=False,
                instrument_spec=lambda i: InstrumentSpec(i, "crypto", "USD", 1),
                resolve_universe=lambda u, **kw: list(instruments), resolve_active_contract=lambda i, **kw: i,
            ),
            SimpleNamespace(
                provider_kind="synthetic_proto", supports_historical_revision=False,
                read_aux_features=lambda grid, **kw: grid.assign(available_at_utc=grid.timestamp_utc),
            ),
            SimpleNamespace(
                provider_kind="synthetic_proto", execution_profile=profile,
                tradability_mask=lambda grid, **kw: pd.Series(True, index=grid.index),
            ),
        )
        pit_flag = True

    class _SparseTailLeak72h(FactorBase):
        CAUSAL_VECTORIZED = True
        WARMUP_SESSIONS = 0

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ordered = data.sort_values(["instrument_id", "timestamp_utc"]).copy()
            vals = ordered["close"].astype(float).copy()
            all_ts = sorted(ordered["timestamp_utc"].unique())
            cutoff_ts = all_ts[69] if len(all_ts) >= 70 else None
            for _, grp in ordered.groupby("instrument_id", sort=False):
                if len(grp) >= 71:
                    vals.loc[grp.index[69]] = float(grp["close"].iloc[70])
            if cutoff_ts is not None:
                vals.loc[ordered["timestamp_utc"] > cutoff_ts] = np.nan
            return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=vals)

    class _SparseTailCausal72h(FactorBase):
        CAUSAL_VECTORIZED = True
        WARMUP_SESSIONS = 0

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            ordered = data.sort_values(["instrument_id", "timestamp_utc"]).copy()
            vals = ordered["close"].astype(float).copy()
            all_ts = sorted(ordered["timestamp_utc"].unique())
            if len(all_ts) >= 70:
                vals.loc[ordered["timestamp_utc"] > all_ts[69]] = np.nan
            return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=vals)

    kw_72 = dict(
        stock_pool=instruments,
        slot=slot,
        data_frequency="60min",
        analysis_mode="time_series",
        pit_enabled=pit_flag,
    )
    f_leak = _SparseTailLeak72h(None, f"sparse_72h_leak_{route}", "2026-01-05", "2026-01-07", **kw_72)
    f_ok = _SparseTailCausal72h(None, f"sparse_72h_ok_{route}", "2026-01-05", "2026-01-07", **kw_72)
    g_leak = verify_factor_causality(f_leak, use_cache=False)
    g_ok = verify_factor_causality(f_ok, use_cache=False)
    assert (g_leak.ok, g_leak.status, g_leak.failure_reason) == (
        False, "failed_rejected", "lookahead_truncation_mismatch",
    )
    assert 0 < len(g_leak.truncation_cutoffs) <= 3
    assert (g_ok.ok, g_ok.status, g_ok.failure_reason) == (True, "passed", None)
    assert 0 < len(g_ok.truncation_cutoffs) <= 3
    avail_clock = set(pd.DatetimeIndex(f_ok._slot_clock()["signal_available_at"]).unique())
    expected_active_tail = sorted(avail_clock)[-3]
    assert expected_active_tail.isoformat() in g_ok.truncation_cutoffs
    assert {pd.Timestamp(ts) for ts in g_ok.truncation_cutoffs} <= avail_clock


def test_nere3730_keeps_month_end_with_nan_output() -> None:
    """NERE-3730 Gate 1 R1 P1-1 (I1): retain structural month-end cutoff whose prefix still has finite comparable output."""
    from unittest.mock import patch

    from backtest_and_analysis.evaluation import causal_gate as cg

    days = pd.bdate_range("2024-01-02", periods=60)
    raw = pd.DataFrame(dict(date=days, code="000001.XSHE", close=100.0 + np.arange(60), factor=1.0))

    class SparsePanel(FactorBase):
        CAUSAL_VECTORIZED = True
        WARMUP_SESSIONS = 0

        def _get_raw_data_for_factor(self):
            return raw.copy()

        def calculate_factor(self, data):
            out = data.pivot(index="date", columns="code", values="close").sort_index()
            if pd.Timestamp("2024-03-01") in out.index:
                out.loc["2024-02-28"] = out.loc["2024-03-01"]
            out.loc[(out.index > days[-3]) | (out.index == pd.Timestamp("2024-02-29"))] = np.nan
            return out

    class SparseCausalPanel(FactorBase):
        CAUSAL_VECTORIZED = True
        WARMUP_SESSIONS = 0

        def _get_raw_data_for_factor(self):
            return raw.copy()

        def calculate_factor(self, data):
            out = data.pivot(index="date", columns="code", values="close").sort_index()
            out.loc[(out.index > days[-3]) | (out.index == pd.Timestamp("2024-02-29"))] = np.nan
            return out

    factor = SparsePanel(
        None, "review_month", "2024-01-02", "2024-03-25",
        stock_pool=["000001.XSHE"], data_bindings={}, pit_enabled=False,
    )
    result = verify_factor_causality(factor, use_cache=False, seed=42)
    assert (result.ok, result.failure_reason) == (False, "lookahead_truncation_mismatch")
    assert len(result.truncation_cutoffs) == 4
    assert {"2024-02-29T00:00:00", days[-3].isoformat()} <= set(result.truncation_cutoffs)

    causal_factor = SparseCausalPanel(
        None, "review_month_ok", "2024-01-02", "2024-03-25",
        stock_pool=["000001.XSHE"], data_bindings={}, pit_enabled=False,
    )
    original = cg._run_panel_truncation_checks
    executed: list[pd.Timestamp] = []

    def _count_truncations(*args, **kwargs):
        with patch.object(cg, "_eval_panel_trunc_at", wraps=cg._eval_panel_trunc_at) as calls:
            output = original(*args, **kwargs)
            executed.extend(call.args[3] for call in calls.call_args_list)
        return output

    with patch.object(cg, "_run_panel_truncation_checks", _count_truncations):
        ok_res = verify_factor_causality(causal_factor, use_cache=False, seed=42)
    assert (ok_res.ok, ok_res.status, ok_res.failure_reason) == (True, "passed", None)
    assert len(executed) == len(ok_res.truncation_cutoffs) == 4
    assert {ts.isoformat() for ts in executed} == set(ok_res.truncation_cutoffs)
    assert {days[1].isoformat(), "2024-01-09T00:00:00", "2024-02-29T00:00:00", days[-3].isoformat()} == set(ok_res.truncation_cutoffs)

    # Structural cutoff strictly before first active output has no comparable prefix and must not consume a slot.
    interior = list(days[:-1])
    jan_end = pd.Timestamp("2024-01-31")
    feb_end = pd.Timestamp("2024-02-29")
    post_feb_active = [d for d in interior if d >= pd.Timestamp("2024-02-15") and d <= days[-3]]
    rng = np.random.default_rng(42)
    sup_pre = cg._supplement_active_cutoffs(
        [interior[5], jan_end, interior[-1]],
        post_feb_active,
        [],
        [jan_end],
        3,
        rng,
        pinned_cutoffs=(interior[5],),
    )
    assert len(sup_pre) <= 3 and jan_end not in sup_pre and days[-3] in sup_pre
    # Two outside structural cutoffs cannot evict pinned_in_target or active_tail within 3-slot budget.
    sup_two = cg._supplement_active_cutoffs(
        [interior[5], jan_end, feb_end],
        [d for d in interior if d <= days[-3] and d not in {jan_end, feb_end}],
        [],
        [jan_end, feb_end],
        3,
        rng,
        preserve_priority=[jan_end, feb_end],
        pinned_cutoffs=(interior[5],),
    )
    assert len(sup_two) == 3 and {interior[5], days[-3]} <= set(sup_two) and (jan_end in sup_two or feb_end in sup_two)


@pytest.mark.parametrize("attack", [None, "pool", "ex", "period", "shock", "overlap", "flat"])
def test_sparse_event_prefixes(attack):
    days = pd.bdate_range("2023-12-11", "2024-02-09")
    a, b = "000001.XSHE", "000002.XSHE"
    pos = dict(pool=9, ex=20, period=14, shock=28)
    if attack == "overlap":
        pos = dict.fromkeys(pos, 14)
    if attack == "flat":
        days = days[:12]
        pos = {}
    raw = pd.DataFrame([(d, s, 100., 1.) for d in days for s in (a, b)],
                       columns=["date", "code", "close", "adj_factor"])
    pools = {str(days[0].date()): [a]}
    if pos:
        pools[str(days[pos["pool"] + 1].date())] = [a, b]
        raw.loc[raw.date >= days[pos["ex"]], "adj_factor"] = 2.
        raw.loc[raw.date >= days[pos["shock"]], "close"] = 180.

    class Daily(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self):
            return raw.copy()

        def calculate_factor(self, data):
            x = data.pivot(index="date", columns="code", values="close").sort_index()
            if attack in pos:
                i = pos[attack]
                if days[i] in x.index:
                    if attack == "pool":
                        x.loc[days[i], a] += int(b in self.get_stock_pool_for_date(str(days[i + 1].date())))
                    elif days[i + 1] in x.index:
                        x.loc[days[i], a] += x.loc[days[i + 1], a]
            return x

    factor = Daily(None, "events", str(days[0].date()), str(days[-1].date()),
                   use_dynamic_pool=True, monthly_stock_pools=pools, dynamic_pool_mode="factor",
                   data_bindings={}, pit_enabled=False)
    result = verify_factor_causality(factor, seed=42, use_cache=False)
    if attack in pos:
        assert not result.causal_passed and result.failure_reason == "lookahead_truncation_mismatch", result
        return
    assert result.causal_passed, result
    completed = {r["cutoff"] for r in result.effective_truncation_comparisons if r["completed"]}
    expected = {days[i].isoformat() for i in pos.values()} | {days[-2].isoformat()}
    assert expected <= completed
    assert len(completed) == len(result.truncation_cutoffs) == max(3, len(expected) + 1)
    for kind, i in pos.items():
        assert f"event_cutoff:{kind}:{days[i].isoformat()}:completed" in result.checks_performed


@pytest.mark.parametrize("bar", [True, False])
def test_sparse_event_slot_year_end_at_midnight(tmp_path, bar):
    start, end = "2025-12-29", "2026-01-03"
    slot, _ = _build_dense_declarative_slot(tmp_path, days=(start, end), frequency="60min")

    class ClosingPrice(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self):
            return self._fetch_raw_data(["close"], table_name="price_data")

        def calculate_factor(self, data):
            if bar:
                return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data.close)
            return data.pivot(index="date", columns="code", values="close")

    factor = ClosingPrice(None, "midnight", start, end, stock_pool=["BTC-USD", "ETH-USD"],
                          slot=slot, data_frequency="60min", analysis_mode="time_series" if bar else None,
                          pit_enabled=False)
    result = verify_factor_causality(factor, use_cache=False)
    assert result.causal_passed, result
    assert "event_cutoff:period:2026-01-01T00:00:00+00:00:completed" in result.checks_performed
    assert any(c.startswith("event_cutoff:shock:") and c.endswith(":completed") for c in result.checks_performed)


@pytest.mark.parametrize("leak", [True, False])
def test_sparse_shock_does_not_count_multiday_gaps(leak):
    days = pd.bdate_range("2024-05-01", periods=21)
    a, b, c = "000001.XSHE", "000002.XSHE", "000003.XSHE"
    raw = pd.DataFrame(
        [(d, s, (500. if s != c and i >= 10 else 100.) * (1.2 if i >= 14 else 1.))
         for i, d in enumerate(days) for s in (a, b, c) if s == c or not 5 <= i < 10],
        columns=["date", "code", "close"],
    )

    class Panel(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self):
            return raw.copy()

        def calculate_factor(self, data):
            x = data.pivot(index="date", columns="code", values="close")
            if leak and days[15] in x.index:
                x.loc[days[14], c] += x.loc[days[15], c]
            return x

    f = Panel(None, "shock", "2024-05-01", "2024-05-29",
              stock_pool=[a, b, c], pit_enabled=False, data_bindings={})
    r = verify_factor_causality(f, use_cache=False, seed=42)
    assert "event_cutoff:shock:2024-05-21T00:00:00:completed" in r.checks_performed
    if leak:
        assert (r.causal_passed, r.failure_reason) == (False, "lookahead_truncation_mismatch")
    else:
        assert r.causal_passed and r.failure_reason is None


@pytest.mark.parametrize("leak", [True, False])
def test_sparse_shock_ignores_full_cross_section_unobserved_gap(leak):
    """NERE-3980 CB-4A: full cross-section observed=False gap must not collapse the session axis."""
    days = pd.bdate_range("2024-01-02", periods=20)
    raw = pd.DataFrame(dict(date=days, code="A", close=[100.0] * 5 + [np.nan] * 5 + [500.0] * 4 + [600.0] * 6))
    raw["observed"] = raw.close.notna()

    class Daily(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self):
            return raw.copy()

        def calculate_factor(self, data):
            x = data.pivot(index="date", columns="code", values="close")
            if leak and days[15] in x.index:
                x.loc[days[14], "A"] += x.loc[days[15], "A"]
            return x

    factor = Daily(
        None, "shock_unobs", "2024-01-02", "2024-01-29",
        stock_pool=["A"], data_bindings={}, pit_enabled=False,
    )
    result = verify_factor_causality(factor, use_cache=False)
    assert "event_cutoff:shock:2024-01-22T00:00:00:completed" in result.checks_performed
    if leak:
        assert (result.causal_passed, result.failure_reason) == (False, "lookahead_truncation_mismatch")
    else:
        assert result.causal_passed and result.failure_reason is None


@pytest.mark.parametrize("scenario", ["clean", "leak_ex", "leak_shock", "fallback_ex", "batch_diff_warmup"])
def test_warmup_sparse_events_prefer_output_window_panel_g2_7(scenario):
    """NERE-3981 CB-7 (I1/I7): WARMUP_SESSIONS>0 prefers output-window ex/shock events and isolates batch meta cache."""
    from backtest_and_analysis.evaluation.causal_gate import batch_verify_factor_causality

    days = pd.bdate_range("2023-06-01", periods=100)
    warmup_n = 60
    w_ex, w_shock = days[20], days[30]
    o_ex, o_shock = days[72], days[82]
    prices = [100.0]
    for i in range(1, len(days)):
        if i == 30:
            prices.append(prices[-1] * 1.40)  # Warmup shock > output shock.
        elif i == 82:
            prices.append(prices[-1] * 1.15)
        else:
            prices.append(prices[-1] * 1.002)
    rows = []
    for i, d in enumerate(days):
        if i < 20:
            fv = 1.0
        elif scenario == "fallback_ex" or i < 72:
            fv = 2.0
        else:
            fv = 4.0
        for j, s in enumerate(("A", "B")):
            rows.append((d, s, prices[i] * (1.0 + 0.1 * j), fv))
    raw = pd.DataFrame(rows, columns=["date", "code", "close", "factor"])

    class WarmupPanel(FactorBase):
        CAUSAL_VECTORIZED = True
        WARMUP_SESSIONS = warmup_n

        def _get_raw_data_for_factor(self):
            return raw.copy()

        def calculate_factor(self, data):
            x = data.pivot(index="date", columns="code", values="close").sort_index()
            out = x / x.rolling(2, min_periods=1).mean()
            if scenario == "leak_ex" and o_ex in out.index and days[73] in x.index:
                out.loc[o_ex] = out.loc[o_ex] + x.shift(-1).loc[o_ex]
            elif scenario == "leak_shock" and o_shock in out.index and days[83] in x.index:
                out.loc[o_shock] = out.loc[o_shock] + x.shift(-1).loc[o_shock]
            return out

    if scenario == "batch_diff_warmup":
        class NoWarmupPanel(WarmupPanel):
            WARMUP_SESSIONS = 0

        f_no = NoWarmupPanel(
            None, "no_warmup", str(days[0].date()), str(days[-1].date()),
            stock_pool=["A", "B"], data_bindings={}, pit_enabled=False,
        )
        f_yes = WarmupPanel(
            None, "with_warmup", str(days[warmup_n].date()), str(days[-1].date()),
            stock_pool=["A", "B"], data_bindings={}, pit_enabled=False,
        )
        batch = batch_verify_factor_causality([f_no, f_yes], use_cache=False)
        r_no, r_yes = batch.results
        assert r_no.ok and r_yes.ok
        assert f"event_cutoff:ex:{w_ex.isoformat()}:completed" in r_no.checks_performed
        assert f"event_cutoff:shock:{w_shock.isoformat()}:completed" in r_no.checks_performed
        assert f"event_cutoff:ex:{o_ex.isoformat()}:completed" in r_yes.checks_performed
        assert f"event_cutoff:shock:{o_shock.isoformat()}:completed" in r_yes.checks_performed
        return

    factor = WarmupPanel(
        None, f"warmup_{scenario}", str(days[warmup_n].date()), str(days[-1].date()),
        stock_pool=["A", "B"], data_bindings={}, pit_enabled=False,
    )
    gate = verify_factor_causality(factor, use_cache=False, causal_gate_window_years="full", seed=42)
    if scenario == "clean":
        assert gate.ok is True, gate
        assert f"event_cutoff:ex:{o_ex.isoformat()}:completed" in gate.checks_performed
        assert f"event_cutoff:shock:{o_shock.isoformat()}:completed" in gate.checks_performed
    elif scenario == "leak_ex":
        assert gate.failure_reason == "lookahead_truncation_mismatch", gate
        assert f"event_cutoff:ex:{o_ex.isoformat()}:completed" in gate.checks_performed
    elif scenario == "leak_shock":
        assert gate.failure_reason == "lookahead_truncation_mismatch", gate
        assert f"event_cutoff:shock:{o_shock.isoformat()}:completed" in gate.checks_performed
    else:
        assert gate.ok is True, gate
        assert f"event_cutoff:ex:{w_ex.isoformat()}:completed" in gate.checks_performed
        assert f"event_cutoff:shock:{o_shock.isoformat()}:completed" in gate.checks_performed


@pytest.mark.parametrize("scenario", ["clean", "leak_ex", "leak_shock", "fallback_ex"])
def test_warmup_sparse_events_prefer_output_window_slot_g2_7(tmp_path, scenario):
    """NERE-3981 CB-7 (I1/I7): Slot path with WARMUP_SESSIONS>0 prefers output-window ex/shock and falls back cleanly."""
    from dataclasses import replace as dc_replace
    from slots import build_slot_from_config
    from utils.slots import ExecutionProfile, ProviderConfig, load_slot_config

    days = pd.bdate_range("2024-01-02", periods=36)
    warmup_n = 16
    w_ex, w_shock = days[5], days[9]
    o_ex, o_shock = days[22], days[28]
    prices = [100.0]
    for i in range(1, len(days)):
        if i == 9:
            prices.append(prices[-1] * 1.40)
        elif i == 28:
            prices.append(prices[-1] * 1.15)
        else:
            prices.append(prices[-1] * 1.002)
    rows = []
    for i, d in enumerate(days):
        if i < 5:
            fv = 1.0
        elif scenario == "fallback_ex" or i < 22:
            fv = 2.0
        else:
            fv = 4.0
        ts = d.strftime("%Y-%m-%dT07:00:00Z")
        for j, inst in enumerate(("000001.XSHE", "000002.XSHE")):
            p = prices[i] * (1.0 + 0.1 * j)
            rows.append({
                "time": ts, "instrument_id": inst,
                "open": p, "high": p + 1.0, "low": p - 1.0, "close": p,
                "volume": 100.0, "factor": fv,
            })
    data_dir = tmp_path / f"slot_{scenario}"
    data_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(data_dir / "bars.csv", index=False)

    cfg = load_slot_config(REPO_ROOT / "examples/declarative_crypto/slot.yaml")
    sess_spec = {"timezone": "UTC", "weekdays": [0, 1, 2, 3, 4], "segments": [{"open": "07:00", "close": "08:00"}]}
    instruments = ("000001.XSHE", "000002.XSHE")
    new_cfg = dc_replace(
        cfg,
        slot_id=f"slot_warmup_events_{scenario}",
        calendar=ProviderConfig("custom_sessions", {
            "calendar_id": "syn_daily_utc", "start": str(days[0].date()), "end": str(days[-1].date()),
            "custom_sessions": sess_spec,
        }),
        bar_feed=ProviderConfig("csv_files", {
            **cfg.bar_feed.options,
            "frequency": "1d", "timestamp_anchor": "bar_start",
            "source_timezone": "UTC", "price_adjustment": "none",
            "column_mapping": {
                "time": "timestamp", "instrument_id": "instrument_id",
                "open": "open", "high": "high", "low": "low", "close": "close",
                "volume": "volume", "factor": "factor",
            },
            "paths": ["bars.csv"],
        }),
        universe=ProviderConfig("static", {
            "instruments": {inst: {"asset_class": "equity", "currency": "CNY"} for inst in instruments},
            "universes": {"main": list(instruments)},
        }),
        aux_features=ProviderConfig("none", {}),
        execution_profile=ExecutionProfile("open", "close", 1, -1, "decimal", "endpoints_only", "cross_session"),
    )
    slot = build_slot_from_config(new_cfg, base_dir=data_dir)

    class WarmupSlotPanel(FactorBase):
        CAUSAL_VECTORIZED = True
        WARMUP_SESSIONS = warmup_n

        def _get_raw_data_for_factor(self):
            return self._fetch_raw_data(["close", "factor"], table_name="price_data")

        def calculate_factor(self, data):
            x = data.pivot(index="date", columns="code", values="close").sort_index()
            out = x / x.rolling(2, min_periods=1).mean()
            if scenario == "leak_ex" and o_ex in out.index and days[23] in x.index:
                out.loc[o_ex] = out.loc[o_ex] + x.shift(-1).loc[o_ex]
            elif scenario == "leak_shock" and o_shock in out.index and days[29] in x.index:
                out.loc[o_shock] = out.loc[o_shock] + x.shift(-1).loc[o_shock]
            return out

    factor = WarmupSlotPanel(
        None, f"slot_{scenario}", str(days[warmup_n].date()), str(days[-1].date()),
        stock_pool=list(instruments), slot=slot, data_frequency="1d", pit_enabled=False,
    )
    gate = verify_factor_causality(factor, use_cache=False, causal_gate_window_years="full", seed=42)
    ex_prefix = f"event_cutoff:ex:{(w_ex if scenario == 'fallback_ex' else o_ex).date().isoformat()}"
    shock_prefix = f"event_cutoff:shock:{o_shock.date().isoformat()}"
    if scenario in ("clean", "fallback_ex"):
        assert gate.ok is True, gate
        assert any(c.startswith(ex_prefix) and c.endswith(":completed") for c in gate.checks_performed), gate.checks_performed
        assert any(c.startswith(shock_prefix) and c.endswith(":completed") for c in gate.checks_performed), gate.checks_performed
    elif scenario == "leak_ex":
        assert gate.failure_reason == "lookahead_truncation_mismatch", gate
        assert any(c.startswith(ex_prefix) and c.endswith(":completed") for c in gate.checks_performed), gate.checks_performed
    else:
        assert gate.failure_reason == "lookahead_truncation_mismatch", gate
        assert any(c.startswith(shock_prefix) and c.endswith(":completed") for c in gate.checks_performed), gate.checks_performed

