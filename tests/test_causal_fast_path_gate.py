"""Tests for automatic causal verification gate and aux_features revision checks."""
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


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "declarative_crypto"
REPO_ROOT = Path(__file__).resolve().parents[1]


def _build_dense_declarative_slot(
    tmp_path: Path,
    *,
    days: tuple[str, str] = ("2026-01-05", "2026-01-06"),
    frequency: str = "60min",
    instruments: tuple[str, ...] = ("BTC-USD", "ETH-USD"),
    with_aux: bool = False,
) -> tuple[object, Path]:
    config = load_slot_config(EXAMPLE / "slot.yaml")
    cal = SessionCalendar(
        "crypto_utc",
        days[0],
        days[1],
        custom_sessions=config.calendar.options["custom_sessions"],
    )
    sched = BarSchedule(cal, frequency, view="ETH", bucket_strategy="segment_anchored")
    rows = []
    for inst_idx, inst in enumerate(instruments):
        step = 0
        for day in cal.sessions():
            slots = sched.for_session(day.strftime("%Y-%m-%d"))
            for ts in slots["start_utc"]:
                step += 1
                base = 100.0 + 15.0 * inst_idx + 0.4 * step + np.sin(step * 0.25)
                rows.append(
                    {
                        "time": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "instrument_id": inst,
                        "open": base,
                        "high": base + 1.0,
                        "low": base - 1.0,
                        "close": base + 0.2,
                        "volume": 50.0 + (step % 7) * 5.0,
                    }
                )
    data_dir = tmp_path / "slot_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(data_dir / "bars.csv", index=False)
    if with_aux:
        pd.read_csv(EXAMPLE / "funding.csv").to_csv(data_dir / "funding.csv", index=False)

    universe_opts = dict(config.universe.options)
    universe_opts["instruments"] = {
        inst: {
            "asset_class": "crypto",
            "currency": "USD",
            "lot_size": 1,
            "contract_multiplier": 1.0,
        }
        for inst in instruments
    }
    universe_opts["universes"] = {"spot": list(instruments)}
    bar_opts = {
        **config.bar_feed.options,
        "frequency": frequency,
        "timestamp_anchor": "bar_start",
        "column_mapping": {
            "time": "timestamp",
            "instrument_id": "instrument_id",
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "volume": "volume",
        },
        "paths": ["bars.csv"],
    }
    bar_opts.pop("instrument_id", None)
    aux_cfg = (
        config.aux_features
        if with_aux
        else ProviderConfig("none", {})
    )
    new_cfg = replace(
        config,
        calendar=replace(
            config.calendar,
            options={**config.calendar.options, "start": days[0], "end": days[1]},
        ),
        bar_feed=ProviderConfig("csv_files", bar_opts),
        universe=ProviderConfig("static", universe_opts),
        aux_features=aux_cfg,
        execution_profile=ExecutionProfile(
            "open", "close", 1, -1, "decimal", "endpoints_only", "cross_session"
        ),
    )
    slot_yaml = data_dir / "slot.json"
    slot_yaml.write_text(json.dumps(new_cfg.as_dict(), indent=2), encoding="utf-8")
    slot = build_slot_from_config(new_cfg, base_dir=data_dir)
    slot = replace(slot, slot_data_fingerprint="dense-fp-v1")
    return slot, slot_yaml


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


class _BfillLookaheadFactor(FactorBase):
    CAUSAL_VECTORIZED = True

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        ordered = data.sort_values(["instrument_id", "timestamp_utc"])
        vals = ordered.groupby("instrument_id", sort=False)["close"].transform(
            lambda s: s.bfill()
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
    assert len(gate.pit_sample_cutoffs) == 4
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


def _write_factor_module(path: Path, body: str) -> Path:
    path.write_text(
        "import numpy as np\nimport pandas as pd\nfrom utils.factor_base import FactorBase\n\n" + body,
        encoding="utf-8",
    )
    return path


def _run_cli_inprocess(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    *argv: str,
) -> subprocess.CompletedProcess[str]:
    monkeypatch.chdir(REPO_ROOT)
    capsys.readouterr()
    try:
        returncode = int(harness_cli.main(list(argv)))
    except SystemExit as exc:
        returncode = int(exc.code) if isinstance(exc.code, int) else 1
    captured = capsys.readouterr()
    return subprocess.CompletedProcess(
        ["tools.agent_harness.cli", *argv], returncode, captured.out, captured.err
    )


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
        "--output-root", str(tmp_path / "out_ts_good"),
    )
    assert ts_good.returncode == 0, f"stderr={ts_good.stderr}\nstdout={ts_good.stdout}"
    ts_good_payload = json.loads(ts_good.stdout)
    assert ts_good_payload["ok"] is True
    assert ts_good_payload["metrics"]["causal_gate"]["status"] == "passed"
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
    assert probe_gate.ok is True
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
    assert strict_ok_gate.causal_passed and "future_factor_probe" in strict_ok_gate.checks_performed and "bfill_nan_probe_skipped:ValueError" in strict_ok_gate.checks_performed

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
        assert strict_ok5.causal_passed and "future_factor_probe" in strict_ok5.checks_performed and "bfill_nan_probe_skipped:ValueError" in strict_ok5.checks_performed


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


@pytest.mark.parametrize("causal_flag", [None, True], ids=["undeclared_none", "declared_true"])
def test_compiled_mined_factor_declarative_chunk_spec_passes_causal_gate_i1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, causal_flag: bool | None,
) -> None:
    """Spec-First M1 (, I1): compiled MinedFactor uses declarative chunk spec and passes causal gate."""
    import importlib.util, run_analysis_main
    from calendar_test_support import seed_calendar
    from factor_mining.symbolic.compiler import compile_factor_file
    from factor_mining.symbolic.expression import ExpressionNode, expression_complexity
    from factor_mining.symbolic.feature_space import build_feature_space
    from factor_mining.symbolic.search_base import SearchCandidate
    from market_db_samples import declare_market_db

    monkeypatch.delenv("QUANT_DATA_BINDINGS", raising=False)
    dates, stocks = pd.bdate_range("2026-01-05", periods=8), ["000001.XSHE", "000002.XSHE", "000003.XSHE"]
    db_path = tmp_path / "mined_gate.duckdb"
    rows = [
        (d.strftime("%Y-%m-%d"), s, 10.0 + i * (1.0 + 0.3 * j), 10.2 + i, 9.8 + i, 10.0 + i * (1.0 + 0.3 * j), 1000.0, 10000.0, 1.0)
        for i, d in enumerate(dates) for j, s in enumerate(stocks)
    ]
    with duckdb.connect(str(db_path)) as conn:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2026-01-01", "2026-01-31")
        conn.register("_mpx", pd.DataFrame(rows, columns=["date", "stock_code", "open", "high", "low", "close", "volume", "money", "factor"]))
        conn.execute("CREATE TABLE price_data_daily AS SELECT CAST(date AS DATE) AS date, stock_code, open, high, low, close, volume, money, factor FROM _mpx")

    expr = ExpressionNode(kind="operator", value="cs_rank", children=(ExpressionNode(kind="operator", value="delta", children=(ExpressionNode(kind="feature", value="daily_close"), ExpressionNode(kind="window", value=1))),))
    cfg = {"features": {"daily_price_fields": ["close", "factor"]}, "label": {"target_period": 1}}
    fpath = tmp_path / "compiled_m1.py"
    compile_factor_file(SearchCandidate(expr, {}, {}, 0.0, expression_complexity(expr)), cfg, build_feature_space(cfg), fpath)
    mod_name = f"nere1838_m1_{causal_flag}"
    spec = importlib.util.spec_from_file_location(mod_name, fpath)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
        fcls = type("CompiledM1Declared", (mod.CompiledM1,), {"CAUSAL_VECTORIZED": True}) if causal_flag is True else mod.CompiledM1
        factor = fcls(
            None, "mined_m1", dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d"),
            stock_pool=stocks, duckdb_path=str(db_path), price_table="price_data_daily", pit_enabled=True, use_duckdb_cache=False,
        )
        assert factor._get_prepared_stock_chunk_spec() is not None
        gate = verify_factor_causality(factor, n_truncations=2, seed=42, apply_to_factor=True)
        assert (gate.ok, gate.causal_passed, gate.status, gate.resolved_mode) == (True, True, "passed", "vectorized")
        assert "prepared_chunk_spec" in gate.checks_performed
        validate_causal_gate_evidence(gate.to_dict())
        report = run_analysis_main._run_causal_gate_for_factor(factor, {})
        assert report is not None and report["status"] == "passed"
        vals_full, vals_chunked = factor.get_factor_values(), factor.get_factor_values_unfiltered_chunked(1)
        vals_calc = factor.calculate_factor(factor._apply_pit_adjustment(factor._get_raw_data_for_factor()))
        pd.testing.assert_frame_equal(vals_full, vals_chunked, check_exact=False, rtol=1e-12, atol=1e-12)
        pd.testing.assert_frame_equal(vals_full, vals_calc, check_exact=False, rtol=1e-12, atol=1e-12)
    finally:
        sys.modules.pop(mod_name, None)


@pytest.mark.parametrize(
    ("variant", "expected_reason"),
    [
        ("prepare_shift_neg2", "lookahead_prepared_chunk_spec_mismatch"),
        ("calc_shift_neg2", "lookahead_prepared_chunk_spec_mismatch"),
        ("prepare_bfill", "lookahead_prepared_chunk_spec_mismatch"),
        ("stage_error", "unverifiable_prepared_chunk_spec"),
        ("invalid_tuple_len", "unverifiable_prepared_chunk_spec"),
        ("invalid_non_callable", "unverifiable_prepared_chunk_spec"),
        ("invalid_bool_min_rows", "unverifiable_prepared_chunk_spec"),
        ("invalid_neg_min_rows", "unverifiable_prepared_chunk_spec"),
        ("spec_raises", "unverifiable_prepared_chunk_spec"),
    ],
)
def test_prepared_stock_chunk_spec_adversarial_and_invalid_fail_closed_i1(variant: str, expected_reason: str) -> None:
    """Spec-First M2 (, I1): leaky or malformed _get_prepared_stock_chunk_spec fails closed."""
    import run_analysis_main
    from backtest_and_analysis.evaluation.causal_gate import CausalFastPathGateError

    dates = pd.bdate_range("2026-01-05", periods=10)
    raw = pd.DataFrame({
        "date": list(dates) * 2, "code": ["000001.XSHE"] * 10 + ["000002.XSHE"] * 10,
        "close": [10.0 + i * 1.1 + (0.3 if i % 2 else -0.1) for i in range(10)] + [20.0 + i * 0.8 + (0.2 if i % 3 else -0.1) for i in range(10)],
        "factor": [1.0] * 20,
    })

    class _ChunkSpecAdversary(FactorBase):
        def _get_raw_data_for_factor(self) -> pd.DataFrame: return raw.copy()
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data.pivot(index="date", columns="code", values="close").sort_index().pct_change(2, fill_method=None)
        def _get_prepared_stock_chunk_spec(self):
            if variant == "spec_raises": raise RuntimeError("spec_boom")
            if variant == "invalid_tuple_len": return (lambda d: d, self.calculate_factor)
            if variant == "invalid_non_callable": return ("not_fn", self.calculate_factor, "m", 0)
            if variant == "invalid_bool_min_rows": return (lambda d: d, self.calculate_factor, "m", True)
            if variant == "invalid_neg_min_rows": return (lambda d: d, self.calculate_factor, "m", -1)
            if variant == "stage_error": return (lambda d: d, lambda _df: (_ for _ in ()).throw(ValueError("stage_boom")), "m", 0)
            if variant == "prepare_shift_neg2":
                return (lambda d: d.sort_values("date").assign(close=lambda x: x["close"].shift(-2)), self.calculate_factor, "m", 0)
            if variant == "prepare_bfill": return (lambda d: d.sort_values("date").bfill(), self.calculate_factor, "m", 0)
            return (lambda d: d, lambda d: (p := d.pivot(index="date", columns="code", values="close").sort_index()).shift(-2) / p - 1.0, "m", 0)

    factor = _ChunkSpecAdversary(None, f"adv_{variant}", str(dates[0].date()), str(dates[-1].date()), stock_pool=["000001.XSHE", "000002.XSHE"], data_bindings={}, pit_enabled=False)
    gate = verify_factor_causality(factor, n_truncations=2, seed=42, apply_to_factor=True)
    assert (gate.ok, gate.causal_passed, gate.status, gate.resolved_mode, gate.failure_reason) == (False, False, "failed_rejected", "rejected", expected_reason)
    validate_causal_gate_evidence(gate.to_dict())
    with pytest.raises(CausalFastPathGateError): run_analysis_main._run_causal_gate_for_factor(factor, {})
    with pytest.raises(RuntimeError, match="no pit_replay fallback"): factor.get_factor_values_unfiltered_chunked(1)


def test_prepared_chunk_long_output_and_sector_granularity_contracts() -> None:
    """Gate 1 #1/#2 (, I1/I5): normalize long output; reject chunk-sensitive sector rank; check requested chunk_size."""
    ds, cs = pd.bdate_range("2026-01-05", periods=6), [f"00000{j}.XSHE" for j in range(1, 5)]
    raw = pd.DataFrame([(d, s, 10.0 + i + j, j // 2) for i, d in enumerate(ds) for j, s in enumerate(cs)], columns=["date", "code", "close", "sector"])

    class _LongOutFactor(FactorBase):
        def _get_raw_data_for_factor(self): return raw.loc[raw.code.isin(self.all_stocks), ["date", "code", "close"]].copy()
        def calculate_factor(self, d): return d.pivot(index="date", columns="code", values="close")
        def _get_prepared_stock_chunk_spec(self): return (lambda d: d, lambda d: d.rename(columns={"close": "factor"}), "long", 0)

    f_long = _LongOutFactor(None, "long", str(ds[0].date()), str(ds[-1].date()), stock_pool=cs, data_bindings={}, pit_enabled=False)
    assert verify_factor_causality(f_long, n_truncations=2).ok is True
    chunked = f_long.get_factor_values_unfiltered_chunked(1)
    assert chunked.shape == (6, 4)
    pd.testing.assert_frame_equal(chunked, f_long.get_factor_values_unfiltered())

    class _SectorRankFactor(FactorBase):
        def _get_raw_data_for_factor(self): return raw[raw.code.isin(self.all_stocks)].copy()
        def prepare(self, d): return d.assign(score=d.groupby(["date", "sector"])["close"].rank(pct=True))
        def calculate_factor(self, d): return self.prepare(d).pivot(index="date", columns="code", values="score")
        def _get_prepared_stock_chunk_spec(self): return (self.prepare, lambda d: d.pivot(index="date", columns="code", values="score"), "rank", 0)

    f_bad = _SectorRankFactor(None, "rank", str(ds[0].date()), str(ds[-1].date()), stock_pool=cs, data_bindings={}, pit_enabled=False)
    g_bad = verify_factor_causality(f_bad, n_truncations=2)
    assert not g_bad.ok and g_bad.failure_reason == "lookahead_prepared_chunk_spec_mismatch"

    pools = {str(ds[0].date()): cs[:3], str(ds[3].date()): cs}
    f_dyn = _LongOutFactor(None, "dyn", str(ds[0].date()), str(ds[-1].date()), stock_pool=cs, use_dynamic_pool=True, monthly_stock_pools=pools, data_bindings={}, pit_enabled=False)
    assert verify_factor_causality(f_dyn, n_truncations=2).ok is True and f_dyn.use_dynamic_pool is True
    res_fb = f_dyn.get_factor_values_unfiltered_chunked(3)
    assert f_dyn.last_performance_metrics["stock_chunk_mode"] == "fallback_full"
    pd.testing.assert_frame_equal(res_fb, f_dyn.get_factor_values_unfiltered())
    assert verify_factor_causality(f_dyn, n_truncations=2, chunk_size=3).ok is True
    res_3 = f_dyn.get_factor_values_unfiltered_chunked(3)
    assert f_dyn.last_performance_metrics["stock_chunk_mode"] == "long"
    pd.testing.assert_frame_equal(res_3, f_dyn.get_factor_values_unfiltered())

    # 5-stock pool with 2nd stock completely missing market rows at chunk_size=2.
    cs5 = [f"00000{j}.XSHE" for j in range(1, 6)]
    raw_miss = pd.DataFrame([(d, s, 10.0 + i + j) for i, d in enumerate(ds) for j, s in enumerate(cs5) if s != cs5[1]], columns=["date", "code", "close"])

    class _MissingStockCovFactor(FactorBase):
        def _get_raw_data_for_factor(self): return raw_miss[raw_miss.code.isin(self.all_stocks)].copy()
        def calculate_factor(self, d): return d.pivot(index="date", columns="code", values="close")
        def prepare(self, d): return d.assign(close=d.close * (d.code.nunique() / len(self.all_stocks)))
        def _get_prepared_stock_chunk_spec(self): return (self.prepare, self.calculate_factor, "coverage", 0)

    f_miss = _MissingStockCovFactor(None, "missing", str(ds[0].date()), str(ds[-1].date()), stock_pool=cs5, data_bindings={}, pit_enabled=False)
    g_miss = verify_factor_causality(f_miss, n_truncations=2, chunk_size=2)
    assert not g_miss.ok and g_miss.failure_reason == "lookahead_prepared_chunk_spec_mismatch"


@pytest.mark.parametrize("variant", ["noncallable", "nan_stage_error", "nan_both_raise"])
def test_prepared_chunk_hook_failure_evidence(variant: str) -> None:
    """Gate 1 #3: non-callable hook and NaN stage exceptions fail closed with valid evidence."""
    ds, cs = pd.bdate_range("2026-01-05", periods=6), [f"00000{j}.XSHE" for j in range(1, 5)]
    raw = pd.DataFrame([(d, s, 10.0 + i + j) for i, d in enumerate(ds) for j, s in enumerate(cs)], columns=["date", "code", "close"])

    class _HookFailFactor(FactorBase):
        def _get_raw_data_for_factor(self): return raw[raw.code.isin(self.all_stocks)].copy()
        def calculate_factor(self, d):
            if variant == "nan_both_raise" and d.close.isna().any(): raise ValueError("missing close")
            return d.pivot(index="date", columns="code", values="close")
        def prepare(self, d):
            if d.close.isna().any(): raise ValueError("missing close")
            return d
        def _get_prepared_stock_chunk_spec(self): return (self.prepare, self.calculate_factor, "stage", 0)

    if variant == "noncallable":
        _HookFailFactor._get_prepared_stock_chunk_spec = None
    f = _HookFailFactor(None, "bad", str(ds[0].date()), str(ds[-1].date()), stock_pool=cs, data_bindings={}, pit_enabled=False)
    g = verify_factor_causality(f, n_truncations=2)
    assert (g.ok, g.causal_passed, g.status, g.resolved_mode, g.failure_reason) == (False, False, "failed_rejected", "rejected", "unverifiable_prepared_chunk_spec")
    validate_causal_gate_evidence(g.to_dict())


@pytest.mark.parametrize(("variant", "expected_ok"), [("compiled_5m_daily_causal", True), ("compiled_5m_daily_cross_session_lookahead", False), ("true_5m_intraday_lookahead", False)])
def test_compiled_intraday_daily_signal_causal_gate(variant: str, expected_ok: bool) -> None:
    """Gate 1 #4 (, I1): 5m->daily uses session cutoffs, rejects cross-session leaks & true-5m leaks."""
    from calendar_test_support import synthetic_calendar
    from factor_mining.symbolic.compiler import render_factor_class
    from factor_mining.symbolic.expression import ExpressionNode
    from factor_mining.symbolic.feature_space import build_feature_space
    from factor_mining.symbolic.search_base import SearchCandidate

    ds, cs = pd.bdate_range("2026-01-05", periods=4), ["000001.XSHE", "000002.XSHE"]
    mins = list(range(575, 691, 5)) + list(range(785, 901, 5))
    raw = pd.DataFrame([(d + pd.Timedelta(minutes=m), s, 10.0 + i + j + k, 1.0) for i, d in enumerate(ds) for j, s in enumerate(cs) for k, m in enumerate(mins)], columns=["date", "code", "close", "factor"])
    if variant == "true_5m_intraday_lookahead":
        class _True5mLeakyFactor(FactorBase):
            DATA_FREQUENCY = "5m"
            def _get_raw_data_for_factor(self): return raw[raw.code.isin(self.all_stocks)].copy()
            def calculate_factor(self, d): return (p := d.pivot(index="date", columns="code", values="close").sort_index()).shift(-2) / p - 1.0
        f = _True5mLeakyFactor(None, "true_5m", str(ds[0].date()), str(ds[-1].date()), stock_pool=cs, data_frequency="5m", data_bindings={}, pit_enabled=False)
    else:
        cfg = {"features": {"daily_price_fields": ["close"], "intraday_5m_fields": ["close"], "intraday_aggregators": ["mean"]}, "label": {"target_period": 1}}
        ns = {"__name__": "review_mined_intraday"}
        exec(render_factor_class(SearchCandidate(ExpressionNode(kind="feature", value="intraday_mean_close"), {}, {}, 0.0, 1), cfg, build_feature_space(cfg), Path("review_mined_intraday.py")), ns)
        class _Compiled5mFactor(ns["ReviewMinedIntraday"]):
            def _get_raw_data_for_factor(self): return raw[raw.code.isin(self.all_stocks)].copy()
            def calculate_factor(self, d):
                res = super().calculate_factor(d)
                return res.shift(-1) if variant == "compiled_5m_daily_cross_session_lookahead" else res
        f = _Compiled5mFactor(None, "intraday", str(ds[0].date()), str(ds[-1].date()), stock_pool=cs, data_bindings={}, pit_enabled=False, session_calendar=synthetic_calendar("2026-01-01", "2026-01-31"))

    g = verify_factor_causality(f, n_truncations=2, seed=42)
    assert g.ok is expected_ok
    validate_causal_gate_evidence(g.to_dict())
    if expected_ok:
        pd.testing.assert_frame_equal(f.get_factor_values_unfiltered_chunked(1), f.get_factor_values())
    else:
        assert g.status == "failed_rejected" and g.resolved_mode == "rejected"


@pytest.mark.parametrize("mode", ["require_chunk_match", "require_not_none"])
def test_prepared_chunk_raw_diagnostic_context_parity(mode: str):
    from utils.factor_base import FactorBase

    dates = pd.date_range("2026-01-05", periods=4, freq="B")
    stocks = ["000001.XSHE", "000002.XSHE", "600000.XSHG"]
    raw_df = pd.DataFrame(
        [
            {"date": d, "code": s, "close": float(i + 1) + 0.1 * j}
            for i, d in enumerate(dates)
            for j, s in enumerate(stocks)
        ]
    )

    class _RawCtxPreparedFactor(FactorBase):
        OUTPUT_FREQUENCY = "daily"

        def _get_raw_data_for_factor(self):
            return raw_df[raw_df["code"].isin(self.all_stocks)].copy()

        def _get_prepared_stock_chunk_spec(self):
            def prepare_chunk(df):
                if mode == "require_chunk_match":
                    if self.last_raw_data is not df or len(self.last_raw_data) != len(df):
                        raise AssertionError("last_raw_data does not match chunk")
                elif self.last_raw_data is None:
                    raise RuntimeError("last_raw_data missing in chunk context")
                return pd.DataFrame({"date": df["date"], "code": df["code"], "factor": df["close"] * 2.0})

            def calculate_prepared(prepared_df):
                return prepared_df[["date", "code", "factor"]]

            return (prepare_chunk, calculate_prepared, "auto", 1)

        def calculate_factor(self, raw_data):
            return pd.DataFrame({"date": raw_data["date"], "code": raw_data["code"], "factor": raw_data["close"] * 2.0})

    f = _RawCtxPreparedFactor(None, "custom", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=False)
    g = verify_factor_causality(f, n_truncations=2, seed=42)
    assert (g.ok, g.causal_passed, g.status, g.resolved_mode, g.failure_reason) == (
        False, False, "failed_rejected", "rejected", "unverifiable_prepared_chunk_spec",
    )
    validate_causal_gate_evidence(g.to_dict())


@pytest.mark.parametrize("route", ["daily", "5m_bar_grid", "prepared_chunk_spec"])
def test_ashare_global_factor_scale_probe_blocks_pseudo_pit_and_locks_nere1829_i1_i7(
    tmp_path: Path, route: str,
) -> None:
    """Spec-First CE-2 & CE-3: global factor scale probe + blocked execution lock."""
    from backtest_and_analysis.evaluation.causal_gate import _BLOCKED_ASHARE_EXEC_METHODS
    from calendar_test_support import seed_calendar
    from market_db_samples import declare_market_db
    from utils.price_adjustment import adjust_prices_by_factor

    assert {
        "get_factor_values", "get_factor_values_unfiltered", "get_factor_values_unfiltered_chunked",
        "_get_factor_values_from_prepared_stock_chunks", "_get_factor_values_by_rebalance_pool",
        "_get_market_factor_values", "get_bar_factor_frame", "_apply_pit_adjustment",
    } <= set(_BLOCKED_ASHARE_EXEC_METHODS)

    if route == "5m_bar_grid":
        from data_pipeline.loaders.market_bar_importer import import_market_bars
        from market_db_samples import declare_equity_bars

        cal = SessionCalendar("XSHG", "2024-01-02", "2024-01-02")
        bar_times = cal.bar_grid("5min", "2024-01-02", "2024-01-02")["timestamp_utc"].iloc[:3]
        rows = [
            dict(timestamp_utc=ts, instrument_id="000001.XSHE", frequency="5min", open=20.0, high=20.0, low=20.0, close=20.0, volume=100.0, source="SYNTHETIC", data_version="v1", factor=1.0)
            for ts in bar_times
        ]
        meta = pd.DataFrame([dict(instrument_id="000001.XSHE", asset_class="equity", exchange="XSHE", timezone="Asia/Shanghai", contract_expiry=None, price_adjustment="split_dividend_factor", point_value=1.0, calendar_id="XSHG", rth_reference_calendar="XSHG")])
        class _PseudoPitBar(FactorBase):
            def calculate_factor(self, data):
                return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"] * data["factor"])
        with duckdb.connect(":memory:") as conn:
            declare_equity_bars(conn); import_market_bars(conn, pd.DataFrame(rows), meta, legacy_compatibility=False)
            g_bar = verify_factor_causality(
                _PseudoPitBar(conn, "pseudo_bar", "2024-01-02", "2024-01-02", stock_pool=["000001.XSHE"],
                              data_frequency="5m", analysis_mode="time_series", data_version="v1", session_calendar=cal, pit_enabled=True),
                n_truncations=1, seed=42,
            )
        assert (g_bar.ok, g_bar.causal_passed, g_bar.status, g_bar.failure_reason) == (False, False, "failed_rejected", "lookahead_global_factor_scale_mismatch")
        assert "global_factor_scale_probe" in g_bar.checks_performed
        return

    dates, stocks = pd.bdate_range("2024-01-02", periods=6), ["000001.XSHE", "000002.XSHE"]
    raw = pd.DataFrame({
        "date": list(dates) * 2, "code": [stocks[0]] * 6 + [stocks[1]] * 6,
        "close": [10.0 + i for i in range(6)] + [20.0 + i for i in range(6)],
        "factor": ([1.0, 1.0, 2.0, 2.0, 2.0, 2.0] + [1.5] * 6) if route == "daily" else 1.0,
    })
    if route == "daily":
        class _OverriddenForwardPit(FactorBase):
            def _get_raw_data_for_factor(self): return raw.copy()
            def _apply_pit_adjustment(self, df): return adjust_prices_by_factor(df, self.pit_factor_column)
            def calculate_factor(self, data):
                w = data.pivot(index="date", columns="code", values="close").sort_index()
                return w.rolling(2).mean() - w
        g_ov = verify_factor_causality(_OverriddenForwardPit(None, "ov_fwd", "2024-01-02", "2024-01-09", stock_pool=stocks, data_bindings={}, pit_enabled=True), n_truncations=2, seed=42)
        assert (g_ov.ok, g_ov.causal_passed, g_ov.status, g_ov.failure_reason) == (False, False, "failed_rejected", "unverifiable_overridden_execution_path")
        validate_causal_gate_evidence(g_ov.to_dict())
        class _PseudoPitDirect(FactorBase):
            def _get_raw_data_for_factor(self): return raw.copy()
            def calculate_factor(self, data):
                return data.pivot(index="date", columns="code", values="close").sort_index() * data.pivot(index="date", columns="code", values="factor").sort_index()
        f_pseudo = _PseudoPitDirect(None, "pseudo_daily", "2024-01-02", "2024-01-09", stock_pool=stocks, data_bindings={}, pit_enabled=True)
    else:
        class _PseudoPitChunk(FactorBase):
            def _get_raw_data_for_factor(self): return raw.loc[raw["code"].isin(self.all_stocks)].copy()
            def calculate_factor(self, data): return data.pivot(index="date", columns="code", values="close").sort_index()
            def _get_prepared_stock_chunk_spec(self):
                return (lambda d: d.assign(v=d["close"] * d["factor"])[["date", "code", "v"]], lambda p: p.pivot(index="date", columns="code", values="v").sort_index(), "pseudo_chunk", 0)
        f_pseudo = _PseudoPitChunk(None, "pseudo_chunk", "2024-01-02", "2024-01-09", stock_pool=stocks, data_bindings={}, pit_enabled=True)
    g_pseudo = verify_factor_causality(f_pseudo, n_truncations=2, seed=42)
    assert (g_pseudo.ok, g_pseudo.causal_passed, g_pseudo.status, g_pseudo.failure_reason) == (False, False, "failed_rejected", "lookahead_global_factor_scale_mismatch")
    assert "global_factor_scale_probe" in g_pseudo.checks_performed
    validate_causal_gate_evidence(g_pseudo.to_dict())






def test_ashare_probe_prefers_nonempty_warmup_cutoff_and_records_no_active_interior_i1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spec-First B2 (, I1): future/bfill probes pick finite active interior cutoffs and never claim false probe passes."""
    from backtest_and_analysis.evaluation import causal_gate as cg

    dates = pd.bdate_range("2024-01-02", periods=8)
    raw = pd.DataFrame({"date": dates, "code": "A", "close": list(range(10, 18)), "factor": 1.0})

    class _WarmupFactor(FactorBase):
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, d):
            w = d.pivot(index="date", columns="code", values="close").sort_index()
            return w.rolling(7).mean() - w

    seen = []
    orig = cg._run_future_factor_probe

    def _trace(*args, **kwargs):
        seen.append((args[3], int(kwargs["base_slice_fn"]()["factor_value"].notna().sum())))
        return orig(*args, **kwargs)

    monkeypatch.setattr(cg, "_run_future_factor_probe", _trace)
    f_ok = _WarmupFactor(None, "warm_ok", "2024-01-02", "2024-01-11", stock_pool=["A"], data_bindings={}, pit_enabled=True)
    g_ok = cg.verify_factor_causality(f_ok, n_truncations=1, seed=42)
    assert g_ok.ok and seen == [(dates[6], 1)]

    # When valid values only exist on cutoffs[-1] (all interior days are NaN), skip probes truthfully.
    seen.clear()
    f_last_only = _WarmupFactor(None, "warm_last", "2024-01-02", "2024-01-10", stock_pool=["A"], data_bindings={}, pit_enabled=True)
    raw_7 = raw.iloc[:7].copy()
    f_last_only._get_raw_data_for_factor = lambda: raw_7.copy()
    g_last = cg.verify_factor_causality(f_last_only, n_truncations=1, seed=42)
    assert g_last.ok and not seen
    assert "future_factor_probe" not in g_last.checks_performed
    assert "bfill_nan_probe" not in g_last.checks_performed
    assert {"future_factor_probe_skipped:no_active_interior", "bfill_nan_probe_skipped:no_active_interior"} <= set(g_last.checks_performed)


@pytest.mark.parametrize("pit_enabled", [False, True])
def test_prepared_chunk_gate_factor_dynamic_pool_mode_i1(pit_enabled: bool) -> None:
    """(I1): factor-mode dynamic pool (need_refetch=False) must still evaluate unfiltered truncation for chunk parity."""
    dates = pd.bdate_range("2024-01-29", periods=6)
    stocks = ["A", "B", "C"]
    rows = [
        {"date": d, "code": c, "close": 10.0 + di + ci * 2.0, "factor": 1.0}
        for di, d in enumerate(dates)
        for ci, c in enumerate(stocks)
    ]
    raw = pd.DataFrame(rows)
    pools = {
        "2024-01": ["A", "B"],
        "2024-02": ["A", "B", "C"],
    }

    class _FactorModeChunk(FactorBase):
        def _get_raw_data_for_factor(self):
            return raw.loc[raw["code"].isin(self.all_stocks)].copy()

        def calculate_factor(self, data):
            wide = self._calc(self._prepare(data))
            return self._apply_dynamic_pool_to_factor_df(wide) if self.use_dynamic_pool else wide

        def _prepare(self, data):
            out = data.sort_values(["code", "date"]).copy()
            out["ret"] = out.groupby("code")["close"].diff()
            return out[["date", "code", "ret"]]

        def _calc(self, prepared):
            wide = prepared.pivot(index="date", columns="code", values="ret").sort_index()
            return wide.sub(wide.mean(axis=1), axis=0)

        def _get_prepared_stock_chunk_spec(self):
            return (self._prepare, self._calc, "prepared_factor_pool", 0)

    fac = _FactorModeChunk(
        None, "dyn_factor_chunk", str(dates[0].date()), str(dates[-1].date()),
        stock_pool=stocks, monthly_stock_pools=pools,
        use_dynamic_pool=True, dynamic_pool_mode="factor",
        data_bindings={}, pit_enabled=pit_enabled,
    )
    gate = verify_factor_causality(fac, n_truncations=2, seed=42, chunk_size=1, apply_to_factor=True)
    assert (gate.ok, gate.causal_passed, gate.status) == (True, True, "passed")
    assert "prepared_chunk_spec" in gate.checks_performed
    assert fac._verified_prepared_chunk_sizes == frozenset({1, 2})
    validate_causal_gate_evidence(gate.to_dict())
    pd.testing.assert_frame_equal(
        fac.get_factor_values_unfiltered_chunked(1),
        fac.get_factor_values_unfiltered(),
        atol=1e-12,
        rtol=0.0,
    )


def test_prepared_chunk_gate_preserves_scale_as_of_and_coverage_cb2() -> None:
    """Spec-First CB-2 (, I1/I5): causal_gate prepared chunk eval keeps BACKWARD_PIT, pit_as_of, and coverage."""
    from backtest_and_analysis.evaluation.causal_gate import _BLOCKED_ASHARE_EXEC_METHODS
    from utils.price_adjustment import PRICE_ADJUSTED_ATTR, PriceScale, resolve_price_scale

    assert len(_BLOCKED_ASHARE_EXEC_METHODS) == 8

    dates = pd.bdate_range("2024-01-02", periods=3)
    stocks = ["A", "B"]
    raw = pd.DataFrame(
        [{"date": dt, "code": code, "close": float(c), "factor": float(f)}
         for code in stocks for dt, c, f in zip(dates, [2.0, 3.0, 4.0], [1.0, 1.0, 2.0])]
    )

    def _stamp(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        by_inst = {k: (g["date"].min(), g["date"].max()) for k, g in out.groupby("code")}
        out.attrs["raw_coverage_by_instrument"] = by_inst
        out.attrs["raw_coverage_by_key"] = {(k, "1d"): v for k, v in by_inst.items()}
        out.attrs["raw_coverage_start_utc"] = out["date"].min()
        out.attrs["raw_coverage_end_utc"] = out["date"].max()
        return out

    class _PreparedGateMetadataFactor(FactorBase):
        def __init__(self, *args, **kwargs):
            self.chunk_pit_as_of_seen: list[tuple[pd.Timestamp, pd.Timestamp]] = []
            super().__init__(*args, **kwargs)

        def _get_raw_data_for_factor(self):
            return _stamp(raw.loc[raw["code"].isin(self.all_stocks)].copy())

        def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
            return df.copy()

        def _calc_prepared_impl(self, prep: pd.DataFrame, *, require_as_of: bool) -> pd.DataFrame:
            target_day = pd.to_datetime(prep["date"]).max().normalize()
            cov = prep.attrs.get("raw_coverage_by_instrument", {})
            cov_ok = (
                set(cov.keys()) == {"A", "B"}
                and all(pd.Timestamp(hi) <= target_day for _, hi in cov.values())
                and pd.Timestamp(prep.attrs.get("raw_coverage_end_utc")) <= target_day
            )
            as_of_val = prep.attrs.get("pit_as_of")
            if require_as_of:
                self.chunk_pit_as_of_seen.append((target_day, pd.Timestamp(as_of_val) if as_of_val is not None else pd.NaT))
                as_of_ok = as_of_val is not None and pd.Timestamp(as_of_val) == target_day
            else:
                as_of_ok = as_of_val is None or pd.Timestamp(as_of_val) == target_day
            ok = (
                resolve_price_scale(prep) is PriceScale.BACKWARD_PIT
                and bool(prep.attrs.get(PRICE_ADJUSTED_ATTR))
                and as_of_ok
                and cov_ok
            )
            wide = prep.pivot(index="date", columns="code", values="close").sort_index()
            return wide if ok else (wide * 0.0)

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return self._calc_prepared_impl(self._prepare(data), require_as_of=False)

        def _get_prepared_stock_chunk_spec(self):
            return (self._prepare, lambda prep: self._calc_prepared_impl(prep, require_as_of=True), "prepared_meta_gate", 0)

    fac = _PreparedGateMetadataFactor(
        None, "cb2_gate", "2024-01-02", "2024-01-04", stock_pool=stocks, data_bindings={}, pit_enabled=True,
    )
    gate = verify_factor_causality(fac, n_truncations=2, seed=42, chunk_size=1, apply_to_factor=True)
    assert (gate.ok, gate.causal_passed, gate.status) == (True, True, "passed")
    assert "prepared_chunk_spec" in gate.checks_performed
    assert fac.chunk_pit_as_of_seen and all(seen == expected for expected, seen in fac.chunk_pit_as_of_seen)
    validate_causal_gate_evidence(gate.to_dict())
    pd.testing.assert_frame_equal(
        fac.get_factor_values_unfiltered_chunked(1),
        fac.get_factor_values_unfiltered(),
        check_exact=True,
    )


def test_nonpit_prepared_gate_keeps_execution_parity() -> None:
    """Spec-First B1 (Gate 1): non-PIT prepared gate must match execution concat semantics and reject divergence."""
    d = pd.date_range("2024-01-02", periods=3)
    raw = pd.DataFrame(
        [(t, c, i + 2.0, 1.0) for i, t in enumerate(d) for c in "AB"],
        columns=["date", "code", "close", "factor"],
    )

    class _NonPitPreparedMeta(FactorBase):
        def _get_raw_data_for_factor(self):
            return raw[raw.code.isin(self.all_stocks)].copy()

        def prep(self, x):
            p = x.copy()
            p.attrs["raw_coverage_by_instrument"] = {
                k: (g.date.min(), g.date.max()) for k, g in x.groupby("code")
            }
            return p

        def calc(self, x):
            w = x.pivot(index="date", columns="code", values="close")
            return w if set(x.attrs.get("raw_coverage_by_instrument", {})) == {"A", "B"} else w * 0

        def calculate_factor(self, x):
            return self.calc(self.prep(x))

        def _get_prepared_stock_chunk_spec(self):
            return self.prep, self.calc, "meta", 0

    f = _NonPitPreparedMeta(
        None, "review_nonpit", "2024-01-02", "2024-01-04",
        stock_pool=["A", "B"], data_bindings={}, pit_enabled=False,
    )
    gate = verify_factor_causality(f, n_truncations=2, seed=42, chunk_size=1, apply_to_factor=True)
    assert not gate.ok and not gate.causal_passed
    assert gate.status == "failed_rejected"


@pytest.mark.parametrize("dtype, vals", [
    ("Int64", [2**53 + 1, pd.NA]),
    ("float32", [0.5, 1.25]),
])
def test_panel_lookup_preserves_scalar_dtype_and_value(dtype, vals):
    """Gate 1 regression: preserve exact Int64 big-int/NA and float32 dtypes."""
    from utils.contracts.factor_bridge import _lookup_panel_values

    days = pd.date_range("2026-01-05", periods=2)
    panel = pd.DataFrame({"A": pd.array(vals, dtype=dtype)}, index=days)
    insts = pd.Index(["A", "A"])
    expected = pd.Series([panel.at[d, i] for d, i in zip(days, insts)])
    got = pd.Series(_lookup_panel_values(panel, days, insts))
    pd.testing.assert_series_equal(got, expected, check_exact=True)


@pytest.mark.parametrize("panel_dtype", ["float64", "float32", "int64", "Float64", "Int64", "object"])
def test_vectorized_panel_lookup_parity_and_miss_safety_c4(panel_dtype: str) -> None:
    """(I1, C4): vectorized lookup matches scalar panel.at in value and dtype, never wraps -1."""
    from utils.contracts.factor_bridge import _lookup_panel_values

    dates = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"])
    if panel_dtype == "float64":
        panel = pd.DataFrame({"A": [1.0, np.nan, 3.0], "B": [4.0, 5.0, 6.0]}, index=dates)
    elif panel_dtype == "float32":
        panel = pd.DataFrame(
            {
                "A": pd.array([0.5, 1.25, 2.5], dtype="float32"),
                "B": pd.array([3.5, 4.25, 5.5], dtype="float32"),
            },
            index=dates,
        )
    elif panel_dtype == "int64":
        panel = pd.DataFrame(
            {
                "A": pd.array([2**53 + 1, 2, 3], dtype="int64"),
                "B": pd.array([4, 5, 6], dtype="int64"),
            },
            index=dates,
        )
    elif panel_dtype == "Float64":
        panel = pd.DataFrame(
            {
                "A": pd.Series([1.0, pd.NA, 3.0], dtype="Float64", index=dates),
                "B": pd.Series([4.0, 5.0, pd.NA], dtype="Float64", index=dates),
            }
        )
    elif panel_dtype == "Int64":
        panel = pd.DataFrame(
            {
                "A": pd.Series([2**53 + 1, pd.NA, 3], dtype="Int64", index=dates),
                "B": pd.Series([4, 5, pd.NA], dtype="Int64", index=dates),
            }
        )
    else:
        panel = pd.DataFrame(
            {
                "A": pd.Series([1.0, pd.NA, 3.0], dtype=object, index=dates),
                "B": pd.Series([4.0, None, 6.0], dtype=object, index=dates),
            }
        )

    # Pure hit parity (checks exact dtype & value preservation, including float32/int64/Int64 <NA> hits)
    hit_dates = pd.Series([dates[0], dates[1], dates[2], dates[0]])
    hit_insts = pd.Series(["A", "A", "B", "A"])
    got_hits = pd.Series(_lookup_panel_values(panel, hit_dates, hit_insts))
    exp_hits = pd.Series([panel.at[d, i] for d, i in zip(hit_dates, hit_insts)])
    pd.testing.assert_series_equal(got_hits, exp_hits, check_exact=True)

    # Misses + hits (missing column, missing date, NA cell, duplicate (day, inst), anti-wrap)
    q_dates = pd.Series([dates[0], dates[1], pd.Timestamp("2026-01-12"), dates[0], dates[2], pd.Timestamp("2026-01-12")])
    q_insts = pd.Series(["A", "MISSING_COL", "A", "A", "B", "MISSING_COL"])
    got = pd.Series(_lookup_panel_values(panel, q_dates, q_insts))
    expected = pd.Series(
        [panel.at[d, i] if (d in panel.index and i in panel.columns) else np.nan for d, i in zip(q_dates, q_insts)]
    )
    pd.testing.assert_series_equal(got, expected, check_exact=True)
    # Specifically verify missing col/date never wrapped to last element
    assert pd.isna(got.iloc[1]) and pd.isna(got.iloc[2]) and pd.isna(got.iloc[5])

    # Empty targets, empty-column panel, and empty-row panel
    assert len(_lookup_panel_values(panel, q_dates.iloc[:0], q_insts.iloc[:0])) == 0
    empty_cols_panel = pd.DataFrame(index=dates)
    assert np.all(np.isnan(_lookup_panel_values(empty_cols_panel, q_dates, q_insts)))
    assert len(_lookup_panel_values(empty_cols_panel, q_dates, q_insts)) == len(q_dates)
    empty_rows_panel = panel.iloc[:0]
    assert np.all(np.isnan(_lookup_panel_values(empty_rows_panel, q_dates, q_insts)))
    assert len(_lookup_panel_values(empty_rows_panel, q_dates, q_insts)) == len(q_dates)


def test_vectorized_panel_slot_and_bar_bridge_prefix_invariance_c4(tmp_path: Path) -> None:
    """(I1, C4): run_vectorized_panel_slot & _calculate_panel_from_raw handle misses/Int64 and keep I1."""
    from utils.factor_core import bar_bridge, slot_fast_path

    slot = _build_minute_declarative_slot(
        tmp_path, days=("2026-01-05", "2026-01-07"), frequency="60min", with_gaps_and_nans=True,
    )
    perturbed = False

    class _NullableSparsePanelFactor(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self):
            raw = self._fetch_raw_data(["close"], table_name="price_data")
            if perturbed:
                cutoff = pd.Timestamp("2026-01-06 00:00:00+00:00")
                raw = raw.copy()
                raw.loc[raw["date"] > cutoff, "close"] = 1e6
            return raw

        def calculate_factor(self, data):
            wide = data.pivot(index="date", columns="code", values="close")
            # Drop ETH-USD column and one fixed timestamp row to force missing col/row (-1) + Int64 nullable dtype
            drop_ts = pd.Timestamp("2026-01-05 03:00:00+00:00")
            kept = wide.loc[wide.index != drop_ts, ["BTC-USD"]].round().astype("Int64")
            return kept

    fac = _NullableSparsePanelFactor(
        None, "c4_panel_sparse", "2026-01-05", "2026-01-07",
        stock_pool=["BTC-USD", "ETH-USD"], slot=slot, data_frequency="60min", analysis_mode=None,
    )
    clock = fac._slot_clock()
    targets = pd.concat([clock, clock.iloc[:2]], ignore_index=True)

    full_fast = slot_fast_path.run_vectorized_panel_slot(
        fac, clock, targets, panel_dates_fn=bar_bridge._panel_dates,
    )
    full_bridge = bar_bridge._calculate_panel_from_raw(
        fac, fac._get_raw_data_for_factor(), targets, force_recalculate=True, input_hash=None,
    )
    pd.testing.assert_frame_equal(
        full_fast[["timestamp_utc", "instrument_id", "factor_value"]],
        full_bridge[["timestamp_utc", "instrument_id", "factor_value"]],
        check_exact=True,
    )
    # Verify both paths against an independent scalar panel.at reference
    raw_full = fac._get_raw_data_for_factor()
    oracle_panel = fac.calculate_factor(raw_full).reindex(index=pd.DatetimeIndex(bar_bridge._panel_dates(fac, targets).unique()))
    oracle_vals = [
        oracle_panel.at[day, inst] if inst in oracle_panel.columns else np.nan
        for day, inst in zip(bar_bridge._panel_dates(fac, targets), targets["instrument_id"])
    ]
    pd.testing.assert_series_equal(
        full_fast["factor_value"].reset_index(drop=True),
        pd.Series(oracle_vals, name="factor_value"),
        check_exact=True,
    )
    eth_vals = full_fast.loc[full_fast["instrument_id"].eq("ETH-USD"), "factor_value"]
    assert eth_vals.isna().all()

    # I1 prefix invariance: truncate targets/clock at T1 and perturb t > T1 in raw data
    t1 = pd.Timestamp("2026-01-05 23:00:00+00:00")
    sub_clock = clock.loc[clock["signal_available_at"].le(t1)].copy()
    sub_targets = targets.loc[targets["signal_available_at"].le(t1)].copy()

    trunc_fast = slot_fast_path.run_vectorized_panel_slot(
        fac, sub_clock, sub_targets, panel_dates_fn=bar_bridge._panel_dates,
    )
    perturbed = True
    pert_fast = slot_fast_path.run_vectorized_panel_slot(
        fac, clock, targets, panel_dates_fn=bar_bridge._panel_dates,
    )
    pert_bridge = bar_bridge._calculate_panel_from_raw(
        fac, fac._get_raw_data_for_factor(), targets, force_recalculate=True, input_hash=None,
    )

    prefix_mask = targets["signal_available_at"].le(t1).to_numpy()
    cols = ["timestamp_utc", "instrument_id", "factor_value"]
    pd.testing.assert_frame_equal(
        full_fast.loc[prefix_mask, cols].reset_index(drop=True),
        trunc_fast[cols].reset_index(drop=True),
        check_exact=True,
    )
    pd.testing.assert_frame_equal(
        full_fast.loc[prefix_mask, cols].reset_index(drop=True),
        pert_fast.loc[prefix_mask, cols].reset_index(drop=True),
        check_exact=True,
    )
    pd.testing.assert_frame_equal(
        full_bridge.loc[prefix_mask, cols].reset_index(drop=True),
        pert_bridge.loc[prefix_mask, cols].reset_index(drop=True),
        check_exact=True,
    )


def test_vectorized_panel_lookup_large_panel_budget_c5() -> None:
    """(C5): 15,665 x 49 (~767k points) vectorized lookup runs far below 0.5s."""
    from utils.contracts.factor_bridge import _lookup_panel_values

    n_days, n_inst = 15665, 49
    dates = pd.bdate_range("1964-01-02", periods=n_days)
    insts = [f"S{i:02d}" for i in range(n_inst)]
    arr = np.arange(n_days * n_inst, dtype=float).reshape(n_days, n_inst)
    panel = pd.DataFrame(arr, index=dates, columns=insts)
    q_dates = pd.Series(np.repeat(dates.to_numpy(), n_inst))
    q_insts = pd.Series(np.tile(insts, n_days))

    t0 = time.perf_counter()
    got = _lookup_panel_values(panel, q_dates, q_insts)
    elapsed = time.perf_counter() - t0
    np.testing.assert_array_equal(got, arr.ravel())
    assert elapsed < 0.5, f"767k vectorized lookup took {elapsed:.4f}s"


@pytest.mark.parametrize(
    "market_case",
    ["ashare_panel", "ashare_bar_grid", "us_equity_dynamic_pit_bar", "us_equity_dynamic_pit_panel", "declarative_immutable_bar"],
)
def test_unified_causal_gate_fail_closed_across_markets_c1(tmp_path: Path, market_case: str) -> None:
    """C1: consistent capability-based Fail-Closed gate & shift(-1)/attrs rejection across all markets."""
    from data_pipeline.loaders.market_bar_importer import import_market_bars
    from slots import build_slot_from_config
    from utils.factor_core.slot_execution_mode import (
        require_ashare_causal_gate,
        require_causal_fast_path_gate,
        resolve_slot_execution_mode,
        supports_pit_replay_fallback,
    )
    from utils.market_db import init_market_db, load_market_db_profile_yaml
    from utils.slots import ExecutionProfile, ProviderConfig, SlotConfig
    from utils.time_axis import BarSchedule, Frequency

    assert require_ashare_causal_gate is require_causal_fast_path_gate
    slot, conn = None, None
    freq, mode, start_d, end_d, pool = "daily", None, "2026-01-05", "2026-01-09", ["000001.XSHE", "000002.XSHE"]
    dates = pd.bdate_range(start_d, end_d)
    raw_panel = pd.DataFrame({
        "date": list(dates) * 2,
        "code": ["000001.XSHE"] * len(dates) + ["000002.XSHE"] * len(dates),
        "close": [10.0 + i for i in range(len(dates))] + [20.0 + 0.5 * i for i in range(len(dates))],
        "factor": [1.0, 1.0, 2.0, 2.0, 2.0] * 2,
    })

    if market_case == "declarative_immutable_bar":
        slot, _ = _build_dense_declarative_slot(tmp_path / "decl")
        freq, mode, start_d, end_d, pool = "60min", "time_series", "2026-01-05", "2026-01-06", ["BTC-USD", "ETH-USD"]
    elif market_case in ("us_equity_dynamic_pit_bar", "us_equity_dynamic_pit_panel"):
        db_path = tmp_path / "us_c1.duckdb"
        init_market_db(db_path, load_market_db_profile_yaml(REPO_ROOT / "config/market_databases/us_equity.yaml"))
        start_d, end_d, pool = "2026-03-02", "2026-03-06", ["AAPL.XNAS", "MSFT.XNAS"]
        cal = SessionCalendar("XNYS", start_d, end_d)
        sched = BarSchedule(cal, Frequency.parse("1d"), bucket_strategy="session")
        rows = [
            {"timestamp_utc": sched.for_session(d.strftime("%Y-%m-%d")).start_utc.item(), "instrument_id": sym, "frequency": "1d",
             "open": (100.0 + idx) / (fv := 2.0 if idx >= 2 else 1.0), "high": 101.0, "low": 99.0,
             "close": (100.0 + idx + j * 10.0) / fv, "volume": 100.0 * fv, "factor": fv, "source": "syn", "data_version": "v1"}
            for j, sym in enumerate(pool) for idx, d in enumerate(cal.sessions())
        ]
        meta = pd.DataFrame([
            {"instrument_id": s, "exchange": "XNAS", "asset_class": "equity", "calendar_id": "XNYS",
             "rth_reference_calendar": "XNYS", "timezone": "America/New_York", "price_adjustment": "split_dividend_factor"}
            for s in pool
        ])
        with duckdb.connect(str(db_path)) as c:
            import_market_bars(c, pd.DataFrame(rows), meta)
            c.execute("CREATE VIEW us_c1_bars AS SELECT instrument_id, timestamp_utc, open, high, low, close, volume, factor FROM market_bars_1d")
        slot = build_slot_from_config(SlotConfig(
            1, "us_c1", ProviderConfig("pmc", {"calendar_id": "XNYS", "start": start_d, "end": end_d}),
            ProviderConfig("duckdb_table", {
                "path": str(db_path), "table": "us_c1_bars", "frequency": "1d", "timestamp_anchor": "bar_start",
                "source_timezone": "America/New_York", "volume_mode": "interval", "data_version": "v1",
                "column_mapping": {"timestamp_utc": "timestamp", **{k: k for k in ("instrument_id", "open", "high", "low", "close", "volume")}},
            }),
            ProviderConfig("static", {"instruments": {s: {"asset_class": "equity", "currency": "USD"} for s in pool}}),
            ProviderConfig("none"), ProviderConfig("open"),
            ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session"), market_domain="us_equity",
        ), base_dir=tmp_path)
        freq, mode = "1d", ("cross_sectional" if market_case == "us_equity_dynamic_pit_bar" else None)
    elif market_case == "ashare_bar_grid":
        db_path = tmp_path / "cn_c1.duckdb"
        init_market_db(db_path, load_market_db_profile_yaml(REPO_ROOT / "config/market_databases/cn_equity.yaml"))
        start_d, end_d, pool = "2024-01-02", "2024-01-02", ["000001.XSHE"]
        bgrid = SessionCalendar("XSHG", start_d, end_d).bar_grid(Frequency.parse("5m"), start_d, end_d, view="RTH")
        rows = [
            {"stock_code": "000001.XSHE", "date": ts.tz_convert("Asia/Shanghai").tz_localize(None) + pd.Timedelta(minutes=5),
             "open": 10.0 + i, "high": 10.5 + i, "low": 9.5 + i, "close": (10.0 + i) / (fv := 2.0 if i >= 24 else 1.0),
             "volume": 100.0 * fv, "money": (10.0 + i) * 100.0, "factor": fv, "paused": 0}
            for i, ts in enumerate(bgrid["timestamp_utc"])
        ]
        with duckdb.connect(str(db_path)) as c:
            c.from_df(pd.DataFrame(rows)).create("price_data_5m")
        conn, freq, mode = duckdb.connect(str(db_path), read_only=True), "5m", "time_series"

    is_panel = market_case in ("ashare_panel", "us_equity_dynamic_pit_panel")

    def _make_factor(variant: str, *, causal_flag: bool | None = True, req_mode: str = "auto") -> FactorBase:
        class _Probe(FactorBase):
            CAUSAL_VECTORIZED = causal_flag

            def _get_raw_data_for_factor(self):
                return raw_panel.copy() if market_case == "ashare_panel" else (
                    self._fetch_raw_data(["close", "volume"], table_name="price_data") if is_panel else NotImplementedError()
                )

            def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
                if variant == "attrs_tamper":
                    data.attrs["raw_coverage_end_utc"] = pd.Timestamp("2099-01-01", tz="UTC")
                elif variant == "attrs_replace":
                    data.attrs = {**data.attrs, "raw_coverage_end_utc": pd.Timestamp("2099-01-01", tz="UTC")}
                elif variant == "causal":
                    data.attrs["user_non_contract_note"] = "allowed"
                if is_panel:
                    wide = data.pivot(index="date", columns="code", values="close").sort_index()
                    if variant == "shift_neg1":
                        return wide.shift(-1)
                    return wide * 0.0 + 1.0 if variant.startswith("attrs_") else wide.pct_change(fill_method=None)
                ordered = data.sort_values(["instrument_id", "timestamp_utc"])
                vals = (ordered.groupby("instrument_id", sort=False)["close"].shift(-1) if variant == "shift_neg1" else
                        pd.Series(1.0, index=ordered.index) if variant.startswith("attrs_") else
                        ordered.groupby("instrument_id", sort=False)["close"].pct_change(fill_method=None)).reindex(data.index)
                return data[["timestamp_utc", "instrument_id"]].assign(factor_value=vals)

        return _Probe(conn, f"c1_{market_case}_{variant}", start_d, end_d, stock_pool=pool, slot=slot, data_frequency=freq,
                      analysis_mode=mode, slot_execution_mode=req_mode,
                      data_bindings={} if market_case == "ashare_panel" else None, pit_enabled=(market_case != "declarative_immutable_bar"))

    try:
        f_nc, f_fail, f_unv = _make_factor("causal", causal_flag=False, req_mode="vectorized"), _make_factor("causal", req_mode="vectorized"), _make_factor("causal", req_mode="vectorized")
        f_fail._causal_gate_passed, f_unv._require_causal_verification = False, True
        has_fallback = supports_pit_replay_fallback(f_nc)
        assert has_fallback is (market_case != "ashare_panel")
        if not has_fallback:
            for item in (f_nc, f_fail, f_unv):
                with pytest.raises(RuntimeError, match="no pit_replay fallback"):
                    item.get_factor_values()
        else:
            for item in (f_nc, f_fail, f_unv):
                assert resolve_slot_execution_mode(item, FactorBase)[0] == "pit_replay"
            f_fail._require_causal_verification = True
            with pytest.raises(RuntimeError, match="rejected factor"):
                f_fail.get_factor_values()

        for bad_var in ("shift_neg1", "attrs_tamper", "attrs_replace"):
            g_bad = verify_factor_causality(_make_factor(bad_var), n_truncations=1, n_pit_samples=1, seed=7)
            assert g_bad.ok is False and g_bad.causal_passed is False and g_bad.status == "failed_rejected"
            if bad_var.startswith("attrs_"):
                assert g_bad.failure_reason == "lookahead_input_attrs_tampered"
        f_ok = _make_factor("causal")
        g_ok = verify_factor_causality(f_ok, n_truncations=1, n_pit_samples=1, seed=7)
        assert g_ok.ok is True and g_ok.causal_passed is True and g_ok.status == "passed"
        f_ok.get_factor_values(force_recalculate=True)
        if has_fallback:
            assert g_ok.resolved_mode == f_ok.last_slot_execution_mode
            assert g_ok.fast_path_allowed is (g_ok.resolved_mode in ("vectorized", "incremental"))
        else:
            assert g_ok.resolved_mode == "vectorized" and g_ok.fast_path_allowed is True
    finally:
        if conn is not None:
            conn.close()


def _us_dyn_slot(tmp_path: Path):
    try:
        from tests.test_causal_pit_perf import _build_us_dynamic_pit_slot
    except ImportError:
        from test_causal_pit_perf import _build_us_dynamic_pit_slot
    return _build_us_dynamic_pit_slot(tmp_path)


@pytest.mark.parametrize("tamper", [None, "item", "replace", "remove"])
def test_dynamic_bar_gate_report_and_coverage(tmp_path: Path, tamper: str | None) -> None:
    """Gate 1 regression (Blocker 1 & 2): gate report matches pit_replay scheduling and blocks attrs mutation/replacement."""
    slot, days = _us_dyn_slot(tmp_path)

    class Probe(FactorBase):
        CAUSAL_VECTORIZED = True
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            if tamper == "item": data.attrs["raw_coverage_end_utc"] = pd.Timestamp("2099-01-01", tz="UTC")
            elif tamper == "replace": data.attrs = {**data.attrs, "raw_coverage_end_utc": pd.Timestamp("2099-01-01", tz="UTC")}
            elif tamper == "remove": data.attrs = {}
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=1.0)

    f = Probe(None, "review_probe", days[0], days[-1], stock_pool=["AAPL.XNAS", "NVDA.XNAS", "MSFT.XNAS"],
              slot=slot, data_frequency="1d", analysis_mode="cross_sectional", pit_enabled=True, cache_dir=None)
    result = verify_factor_causality(f, n_truncations=1, n_pit_samples=1, seed=7)
    if tamper:
        assert not result.ok and result.causal_passed is False and result.failure_reason == "lookahead_input_attrs_tampered"
    else:
        assert result.ok
        f.get_factor_values(force_recalculate=True)
        assert result.resolved_mode == f.last_slot_execution_mode == "pit_replay" and result.fast_path_allowed is False


def test_dynamic_panel_gate_respects_coverage_fallback(tmp_path: Path) -> None:
    """Gate 1 regression (Blocker 3): dynamic_pit panel gate enforces slot_replay coverage eligibility."""
    from dataclasses import replace
    slot, days = _us_dyn_slot(tmp_path)
    orig, calls = slot.bar_feed, []

    class Feed:
        has_historical_revision = uses_factor_adjusted_pricing = supports_raw_plus_dynamic_pit = True
        def __getattr__(self, name): return getattr(orig, name)
        def read_execution_bars(self, *a, **kw): return orig.read_execution_bars(*a, **kw)
        def read_raw_signal_bars(self, inst, freq, *, start_utc, end_utc, as_of_utc=None):
            df = orig.read_raw_signal_bars(inst, freq, start_utc=start_utc, end_utc=end_utc, as_of_utc=as_of_utc)
            df.attrs["raw_coverage_by_instrument"] = {i: (pd.Timestamp("2020-01-01T00:00Z"), pd.Timestamp(as_of_utc or end_utc)) for i in inst}
            return df
        def read_signal_bars(self, *a, **kw):
            calls.append(kw["as_of_utc"])
            return orig.read_signal_bars(*a, **kw)

    class Probe(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self): return self._fetch_raw_data(["close", "volume"], table_name="price_data")
        def calculate_factor(self, d: pd.DataFrame) -> pd.DataFrame: return d.pivot(index="date", columns="code", values="close") * 0 + 1

    f = Probe(None, "nr", days[0], days[-1], stock_pool=["AAPL.XNAS", "NVDA.XNAS", "MSFT.XNAS"],
              slot=replace(slot, bar_feed=Feed()), data_frequency="1d", analysis_mode=None, cache_dir=None, pit_enabled=True)
    g = verify_factor_causality(f, n_truncations=1, n_pit_samples=1)
    assert (not g.ok or len(set(calls)) >= 2) and not any("KeyError" in c for c in g.checks_performed)


_US_5M_SESS_SPEC = {
    "timezone": "America/New_York",
    "weekdays": [0, 1, 2, 3, 4],
    "segments": [{"open": "09:30", "close": "09:50"}],
}


@pytest.fixture(scope="module")
def _us_5m_dyn_slot_mod(tmp_path_factory):
    from data_pipeline.loaders.market_bar_importer import import_market_bars
    from utils.market_db import init_market_db, load_market_db_profile_yaml

    work = tmp_path_factory.mktemp("us_5m_dyn_gate")
    db_path = work / "us_5m.duckdb"
    profile = replace(
        load_market_db_profile_yaml(REPO_ROOT / "config/market_databases/us_equity.yaml"),
        frequencies=("1d", "5min"),
        calendar_source="custom_sessions",
        calendar_id="us_5m_short",
        profile_hash="",
    )
    init_market_db(db_path, profile)
    day = "2026-03-02"
    cal = SessionCalendar("us_5m_short", day, day, custom_sessions=_US_5M_SESS_SPEC)
    sched = BarSchedule(cal, "5m", view="RTH", bucket_strategy="segment_anchored")
    pool = ["AAPL.XNAS", "MSFT.XNAS"]
    ts_list = list(sched.for_session(day).start_utc)
    rows = [
        {
            "timestamp_utc": ts, "instrument_id": sym, "frequency": "5min",
            "open": (100.0 + idx + j * 10.0) / (fv := 2.0 if idx >= 2 else 1.0),
            "high": (101.0 + idx + j * 10.0) / fv, "low": (99.0 + idx + j * 10.0) / fv,
            "close": (100.0 + idx + j * 10.0) / fv, "volume": 100.0 * fv, "factor": fv,
            "source": "syn", "data_version": "v1",
        }
        for j, sym in enumerate(pool) for idx, ts in enumerate(ts_list)
    ]
    meta = pd.DataFrame([
        {
            "instrument_id": s, "exchange": "XNAS", "asset_class": "equity",
            "calendar_id": "us_5m_short", "rth_reference_calendar": "XNYS",
            "custom_sessions": json.dumps(_US_5M_SESS_SPEC),
            "timezone": "America/New_York", "price_adjustment": "split_dividend_factor",
        }
        for s in pool
    ])
    with duckdb.connect(str(db_path)) as conn:
        import_market_bars(conn, pd.DataFrame(rows), meta)
        conn.execute(
            "CREATE VIEW us_5m_bars AS SELECT instrument_id, timestamp_utc, open, high, low, close, volume, factor FROM market_bars_5min"
        )
    slot = build_slot_from_config(
        replace(
            load_slot_config(REPO_ROOT / "examples/declarative_crypto/slot.yaml"),
            schema_version=1, slot_id="us_5m_gate",
            calendar=ProviderConfig("custom_sessions", {
                "calendar_id": "us_5m_short", "start": day, "end": day, "custom_sessions": _US_5M_SESS_SPEC,
            }),
            bar_feed=ProviderConfig("duckdb_table", {
                "path": str(db_path), "table": "us_5m_bars", "frequency": "5m", "timestamp_anchor": "bar_start",
                "source_timezone": "America/New_York", "volume_mode": "interval", "data_version": "v1",
                "column_mapping": {"timestamp_utc": "timestamp", **{k: k for k in ("instrument_id", "open", "high", "low", "close", "volume")}},
            }),
            universe=ProviderConfig("static", {"instruments": {s: {"asset_class": "equity", "currency": "USD"} for s in pool}}),
            aux_features=ProviderConfig("none"), microstructure=ProviderConfig("open"),
            execution_profile=ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session"),
            market_domain="us_equity",
        ),
        base_dir=work,
    )
    return slot, day, pool


def test_contract_attrs_guard_accepts_unchanged_numpy_and_blocks_mutation_cb3(_us_5m_dyn_slot_mod) -> None:
    """CB-3 (I1): nested numpy/pandas contract attrs pass unchanged and still fail/restore on mutation."""
    from backtest_and_analysis.evaluation.causal_gate import _snapshot_contract_attrs, _verify_and_restore_attrs

    attrs = {
        "instrument_metadata": [{
            "instrument_id": "A", "custom": np.array([1, 2]),
            "custom_nan": np.array([1.0, np.nan]), "custom_str": np.array(["x", "y"]),
            "custom_struct": np.array([(1, "a")], dtype=[("i", "i4"), ("s", "U1")]),
            "custom_series": pd.Series([1.0, np.nan]),
        }]
    }
    snap = _snapshot_contract_attrs(attrs)
    assert not _verify_and_restore_attrs(snap, attrs)
    attrs["instrument_metadata"][0]["custom"][0] = 99
    assert _verify_and_restore_attrs(snap, attrs) and attrs["instrument_metadata"][0]["custom"].tolist() == [1, 2]

    slot, day, pool = _us_5m_dyn_slot_mod
    orig_u, orig_cal = slot.universe, slot.calendar

    class _NpCal(SessionCalendar):
        def for_instrument(self, rec): return orig_cal

    class _NpUniverse:
        has_historical_revision = supports_historical_revision = False
        def resolve_universe(self, *a, **kw): return orig_u.resolve_universe(*a, **kw)
        def instrument_spec(self, *a, **kw): return orig_u.instrument_spec(*a, **kw)
        def resolve_active_contract(self, *a, **kw): return orig_u.resolve_active_contract(*a, **kw)
        def __getattr__(self, name): return getattr(orig_u, name)
        def instrument_metadata(self, instruments):
            return pd.DataFrame([{
                "instrument_id": inst, "exchange": "XNAS", "asset_class": "equity",
                "calendar_id": "us_5m_short", "rth_reference_calendar": "XNYS",
                "timezone": "America/New_York", "price_adjustment": "split_dividend_factor",
                "contract_multiplier": 1.0, "expiry_date": None, "custom": np.array([1.0, 2.0]),
            } for inst in instruments])

    np_slot = replace(slot, calendar=_NpCal("us_5m_short", day, day, custom_sessions=_US_5M_SESS_SPEC), universe=_NpUniverse())

    class _NpMetaFactor(FactorBase):
        CAUSAL_VECTORIZED = True
        def __init__(self, *a, mutate: bool = False, **kw):
            self._mutate = mutate
            super().__init__(*a, **kw)
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            if self._mutate: data.attrs["instrument_metadata"][0]["custom"][0] = 99.0
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"])

    kw = dict(stock_pool=pool, slot=np_slot, data_frequency="5m", analysis_mode="cross_sectional", session_view="RTH", pit_enabled=True)
    g_ok = verify_factor_causality(_NpMetaFactor(None, "np_ok", day, day, **kw), n_truncations=1, n_pit_samples=1, seed=7)
    assert g_ok.ok and g_ok.causal_passed
    g_bad = verify_factor_causality(_NpMetaFactor(None, "np_bad", day, day, mutate=True, **kw), n_truncations=1, n_pit_samples=1, seed=7)
    assert not g_bad.ok and g_bad.failure_reason == "lookahead_input_attrs_tampered"


@pytest.mark.parametrize("bar_grid", [True, False], ids=["bar_grid", "panel"])
def test_dynamic_pit_gate_blocks_scale_leak_even_when_pit_disabled_cb4(
    _us_5m_dyn_slot_mod, bar_grid: bool,
) -> None:
    """CB-4 (I7): dynamic_pit slot enforces global_factor_scale_probe even when pit_enabled=False."""
    slot, day, pool = _us_5m_dyn_slot_mod

    class _ScaleBadBar(FactorBase):
        CAUSAL_VECTORIZED = True
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"] * data["factor"])

    class _ScaleBadPanel(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close", "factor"], table_name="price_data")
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return (data["close"] * data["factor"]).rename("v").to_frame().assign(
                date=data["date"], code=data["code"]
            ).pivot(index="date", columns="code", values="v")

    cls = _ScaleBadBar if bar_grid else _ScaleBadPanel
    f = cls(
        None, f"cb4_{bar_grid}", day, day, stock_pool=pool, slot=slot,
        data_frequency="5m", analysis_mode=("cross_sectional" if bar_grid else None),
        session_view="RTH", pit_enabled=False,
    )
    gate = verify_factor_causality(f, n_truncations=1, n_pit_samples=1, seed=7, on_failure="reject")
    assert not gate.ok and gate.failure_reason == "lookahead_global_factor_scale_mismatch"
    assert "global_factor_scale_probe" in gate.checks_performed


def test_dynamic_bar_gate_5m_respects_slot_factor_column_and_pit_as_of_cb5(_us_5m_dyn_slot_mod) -> None:
    """CB-5 (I1/I2/I7): 5m dynamic_pit bar_grid gate matches runtime pit_as_of, market_bars, and factor col."""
    slot, day, pool = _us_5m_dyn_slot_mod

    class _CheckContractBarFactor(FactorBase):
        CAUSAL_VECTORIZED = True
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            assert data.attrs["pit_as_of"] > data["timestamp_utc"].max()
            assert self.market_bars.attrs.get("price_adjusted") is True
            df = data.sort_values(["instrument_id", "timestamp_utc"])
            return df[["timestamp_utc", "instrument_id"]].assign(
                factor_value=df.groupby("instrument_id")["close"].pct_change(fill_method=None)
            )

    f = _CheckContractBarFactor(
        None, "c_5m_cb5", day, day, stock_pool=pool, slot=slot,
        data_frequency="5m", analysis_mode="cross_sectional", session_view="RTH",
        pit_enabled=True, pit_factor_column="custom_adj",
    )
    assert f.get_factor_values(force_recalculate=True).shape[1] == 2
    gate = verify_factor_causality(f, n_truncations=1, n_pit_samples=1, seed=7, on_failure="reject")
    assert gate.ok and gate.causal_passed


def test_dynamic_panel_gate_5m_opening_bar_and_bar_keys_slice_cb6(_us_5m_dyn_slot_mod) -> None:
    """CB-6 (I1/I2): dynamic PIT panel gate uses signal_available_at and _BAR_KEYS slicing."""
    slot, day, pool = _us_5m_dyn_slot_mod

    class _OpeningBarPanelFactor(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close", "factor"], table_name="price_data")
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            df = data.sort_values(["code", "date"]).copy()
            df["val"] = np.where(df["date"] == df["date"].min(), df["close"], np.nan)
            return df.pivot(index="date", columns="code", values="val")

    f = _OpeningBarPanelFactor(
        None, "open_5m_cb6", day, day, stock_pool=pool, slot=slot,
        data_frequency="5m", analysis_mode=None, session_view="RTH", pit_enabled=True,
    )
    gate = verify_factor_causality(f, n_truncations=1, n_pit_samples=1, seed=7, on_failure="reject")
    assert gate.ok and "future_factor_probe" in gate.checks_performed

    orig_cal, orig_u = slot.calendar, slot.universe

    class _StaggeredCal(SessionCalendar):
        def __init__(self, extra: pd.Timedelta):
            super().__init__("us_5m_short", day, day, custom_sessions=_US_5M_SESS_SPEC)
            self._extra = extra
        @property
        def calendar_hash(self) -> str:
            return f"{super().calendar_hash}_{int(self._extra.total_seconds())}"
        def bar_grid(self, frequency, start, end, *, view="ETH", bucket_strategy="segment_anchored"):
            g = orig_cal.bar_grid(frequency, start, end, view=view, bucket_strategy=bucket_strategy)
            return g.assign(signal_available_at=g["timestamp_utc"] + pd.Timedelta(minutes=5) + self._extra)
        def for_instrument(self, rec):
            return _StaggeredCal(pd.Timedelta(minutes=10)) if rec["instrument_id"] == "MSFT.XNAS" else _StaggeredCal(pd.Timedelta(0))

    class _StaggeredUniverse:
        has_historical_revision = supports_historical_revision = False
        def resolve_universe(self, *a, **kw): return orig_u.resolve_universe(*a, **kw)
        def instrument_spec(self, *a, **kw): return orig_u.instrument_spec(*a, **kw)
        def resolve_active_contract(self, *a, **kw): return orig_u.resolve_active_contract(*a, **kw)
        def __getattr__(self, name): return getattr(orig_u, name)
        def instrument_metadata(self, instruments):
            return pd.DataFrame([{
                "instrument_id": inst, "exchange": "XNAS", "asset_class": "equity",
                "calendar_id": "us_5m_short", "rth_reference_calendar": "XNYS",
                "timezone": "America/New_York", "price_adjustment": "split_dividend_factor",
                "contract_multiplier": 1.0, "expiry_date": None,
            } for inst in instruments])

    staggered_slot = replace(slot, calendar=_StaggeredCal(pd.Timedelta(0)), universe=_StaggeredUniverse())

    class _StaggeredCheckPanel(_OpeningBarPanelFactor):
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            if data.attrs.get("pit_as_of") == pd.Timestamp("2026-03-02 14:35:00+00:00"):
                assert set(data["code"].unique()) == {"AAPL.XNAS"}
            return super().calculate_factor(data)

    f_stag = _StaggeredCheckPanel(
        None, "stag_cb6", day, day, stock_pool=pool, slot=staggered_slot,
        data_frequency="5m", analysis_mode=None, session_view="RTH", pit_enabled=True,
    )
    g_stag = verify_factor_causality(f_stag, n_truncations=2, n_pit_samples=1, seed=7, on_failure="reject")
    assert g_stag.ok and "future_factor_probe" in g_stag.checks_performed


@pytest.mark.parametrize("kind", ["series", "frame"])
def test_contract_attrs_nested_pandas_object_mutation(kind: str) -> None:
    """Gate 1 B1 (I1): snapshot/verify/restore deep-isolates pandas object-dtype cells."""
    from backtest_and_analysis.evaluation.causal_gate import (
        _snapshot_contract_attrs,
        _verify_and_restore_attrs,
    )

    cell = {"nested": np.array([1, 2])}
    obj = pd.Series([cell], dtype=object) if kind == "series" else pd.DataFrame({"x": [cell]})
    attrs = {"instrument_metadata": [{"custom": obj}]}
    snap = _snapshot_contract_attrs(attrs)
    assert not _verify_and_restore_attrs(snap, attrs)
    cell["nested"][0] = 99
    assert _verify_and_restore_attrs(snap, attrs)
    restored = attrs["instrument_metadata"][0]["custom"]
    got = restored.iloc[0] if kind == "series" else restored.iloc[0, 0]
    assert got["nested"].tolist() == [1, 2]


def test_dynamic_gate_bar_and_grid_same_price_scale(_us_5m_dyn_slot_mod) -> None:
    """Gate 1 B2 (I1/I7): fixed-anchor and bfill probes keep data and market_bars on same scale."""
    slot, day, pool = _us_5m_dyn_slot_mod

    class Ratio(FactorBase):
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            keys = ["timestamp_utc", "instrument_id"]
            bars = self.market_bars.set_index(keys)["close"]
            ratio = data.set_index(keys)["close"].div(bars)
            return ratio.rename("factor_value").reset_index()

    f = Ratio(
        None, "ratio", day, day, stock_pool=pool, slot=slot,
        data_frequency="5m", analysis_mode="cross_sectional", session_view="RTH", pit_enabled=True,
    )
    np.testing.assert_allclose(f.get_factor_values(force_recalculate=True).to_numpy(), np.ones((4, 2)), rtol=0, atol=1e-12)
    gate = verify_factor_causality(f, n_truncations=2, n_pit_samples=1, seed=7, on_failure="reject")
    assert gate.ok and gate.causal_passed


@pytest.mark.parametrize("kind", ["nested_array", "structured", "tuple_index"])
def test_contract_snapshot_preserves_object_shape(kind: str) -> None:
    """Gate 1 B3 (I1): snapshot/verify preserves nested object ndarray, structured object dtype, and tuple Index."""
    from backtest_and_analysis.evaluation.causal_gate import (
        _snapshot_contract_attrs,
        _verify_and_restore_attrs,
    )

    if kind == "nested_array":
        obj = np.empty(2, dtype=object)
        obj[0], obj[1] = np.array([1, 2]), np.array([3, 4])
    elif kind == "structured":
        obj = np.empty(1, dtype=[("num", "i4"), ("payload", object)])
        obj["num"] = 1
        obj["payload"][0] = {"x": [1, 2]}
    else:
        obj = pd.Index([("A", 1), ("B", 2)], tupleize_cols=False, name="pair")
    attrs = {"instrument_metadata": [{"custom": obj}]}
    snap = _snapshot_contract_attrs(attrs)
    cloned = snap["instrument_metadata"][0]["custom"]
    assert type(cloned) is type(obj) and cloned.dtype == obj.dtype
    assert not _verify_and_restore_attrs(snap, attrs)
    assert attrs["instrument_metadata"][0]["custom"] is obj


@pytest.mark.parametrize("mutation", ["none", "series_attrs", "frame_attrs", "series_name"])
def test_nested_pandas_attrs_mutation_is_rejected(mutation: str) -> None:
    """R2-B1 (I1): nested Series/DataFrame attrs and Series.name mutations are rejected and restored."""

    class _NestedPandasAttrsFactor(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            d = pd.DataFrame(
                dict(date=pd.date_range("2026-01-05", periods=5), code="000001.XSHE", close=[10.0, 11.0, 12.0, 13.0, 14.0])
            )
            s = pd.Series([1.0, 2.0], name="orig_series")
            s.attrs["units"] = "USD"
            meta_df = pd.DataFrame({"val": [1.0, 2.0]})
            meta_df.attrs["units"] = "USD"
            d.attrs["instrument_metadata"] = [{"custom": s, "custom_df": meta_df}]
            return d

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            self.seen_data = data
            meta = data.attrs["instrument_metadata"][0]
            if mutation == "series_attrs":
                meta["custom"].attrs["units"] = "EUR"
            elif mutation == "frame_attrs":
                meta["custom_df"].attrs["units"] = "EUR"
            elif mutation == "series_name":
                meta["custom"].name = "tampered"
            return data.pivot(index="date", columns="code", values="close")

    f = _NestedPandasAttrsFactor(
        None, f"nested_attrs_{mutation}", "2026-01-05", "2026-01-09",
        stock_pool=["000001.XSHE"], data_bindings={}, pit_enabled=False,
    )
    try:
        g = verify_factor_causality(f, n_truncations=2, n_pit_samples=1, apply_to_factor=False, on_failure="reject")
        meta_after = f.seen_data.attrs["instrument_metadata"][0]
        assert meta_after["custom"].attrs == {"units": "USD"}
        assert meta_after["custom"].name == "orig_series"
        assert meta_after["custom_df"].attrs == {"units": "USD"}
    finally:
        f.close()
    if mutation == "none":
        assert g.ok and g.causal_passed
    else:
        assert not g.ok and g.failure_reason == "lookahead_input_attrs_tampered"


@pytest.fixture(scope="module")
def _causal_gate_benchmark_fixtures(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    """Shared deterministic daily, delayed-slot, and 2-session 5m bar fixtures for the 8-leak benchmark."""
    from data_pipeline.loaders.market_bar_importer import import_market_bars
    from market_db_samples import market_profile
    from utils.market_db.storage import _create_profile_table

    root = tmp_path_factory.mktemp("causal_gate_bench")
    dates = pd.bdate_range("2024-01-02", periods=8)
    stocks = [f"{600000 + i:06d}.XSHG" for i in range(4)]
    split_rows, const_rows = [], []
    for s_idx, code in enumerate(stocks):
        for d_idx, d in enumerate(dates):
            f = 1.0 if d_idx < 4 else (1.5 + 0.25 * (s_idx % 3))
            px = 15.0 + s_idx * 2.5 + 0.3 * d_idx + 0.5 * np.sin(d_idx + s_idx)
            split_rows.append((code, d, px / f, f))
            const_rows.append((code, d, px, 1.0))

    slot_1d = _build_minute_declarative_slot(
        root / "slot_delayed", days=("2026-01-05", "2026-01-09"), frequency="1d", with_gaps_and_nans=False,
    )

    class _SlotCloseVec(FactorBase):
        CAUSAL_VECTORIZED = True

        def calculate_factor(self, d: pd.DataFrame) -> pd.DataFrame:
            return d[["timestamp_utc", "instrument_id"]].assign(factor_value=d["close"])

    clk = _SlotCloseVec(
        None, "dl_ref", "2026-01-05", "2026-01-09",
        stock_pool=["BTC-USD", "ETH-USD"], slot=slot_1d, data_frequency="1d", analysis_mode="time_series",
    )._slot_clock()
    first_ts = clk["timestamp_utc"].iloc[0]
    release_ts = clk["signal_available_at"].loc[clk["signal_available_at"] > first_ts].iloc[1]
    orig_read = slot_1d.bar_feed.read_signal_bars

    class _DelayedBarFeed:
        has_historical_revision = False
        supports_historical_revision = False

        def __getattr__(self, name: str):
            return getattr(slot_1d.bar_feed, name)

        def read_execution_bars(self, *args, **kwargs):
            return slot_1d.bar_feed.read_execution_bars(*args, **kwargs)

        def read_signal_bars(self, *args, **kwargs):
            frame = orig_read(*args, **kwargs)
            if pd.Timestamp(kwargs["as_of_utc"]) < release_ts:
                return frame.loc[frame["timestamp_utc"] != first_ts]
            return frame

    delayed_slot = replace(slot_1d, bar_feed=_DelayedBarFeed())

    custom_5m = {
        "timezone": "Asia/Shanghai",
        "dates": ["2024-01-02", "2024-01-03"],
        "segments": [{"open": "09:30", "close": "09:50"}],
    }
    cal_5m = SessionCalendar(
        "SYNTH_5M_2SESS", "2024-01-02", "2024-01-03",
        custom_sessions=custom_5m,
    )
    grid_5m = cal_5m.bar_grid("5min", "2024-01-02", "2024-01-03")
    bar_stocks = ["000001.XSHE", "000002.XSHE"]
    bar_rows = []
    for s_idx, code in enumerate(bar_stocks):
        for b_idx, row in enumerate(grid_5m.itertuples(index=False)):
            f_val = 1.0 if row.session_id == "2024-01-02" else 2.0
            px = (100.0 + 5.0 * s_idx + b_idx) / f_val
            bar_rows.append(dict(
                timestamp_utc=row.timestamp_utc, instrument_id=code, frequency="5min",
                open=px, high=px, low=px, close=px, volume=100.0 * f_val,
                source="SYNTHETIC", data_version="v1", factor=f_val,
            ))
    meta_5m = pd.DataFrame([
        dict(
            instrument_id=code, asset_class="equity", exchange="XSHE", timezone="Asia/Shanghai",
            contract_expiry=None, price_adjustment="split_dividend_factor", point_value=1.0,
            calendar_id="SYNTH_5M_2SESS", rth_reference_calendar="SYNTH_5M_2SESS",
            custom_sessions=json.dumps(custom_5m),
        )
        for code in bar_stocks
    ])
    profile_5m = market_profile(
        "us_equity",
        market_domain="custom:synth_5m",
        db_id="synth_5m",
        calendar_id="SYNTH_5M_2SESS",
        calendar_source="custom_sessions",
        calendar_coverage="2024-01-01..2024-01-05",
        timezone="Asia/Shanghai",
        exchanges=("XSHE",),
        exchange_aliases={},
        instrument_id_pattern=r"^00000[12]\.XSHE$",
        frequencies=("5min",),
        allowed_slot_providers=("duckdb_table", "jq_ashare_local"),
    )
    db_5m = root / "bench_5m.duckdb"
    with duckdb.connect(str(db_5m)) as conn:
        _create_profile_table(conn, profile_5m)
        import_market_bars(conn, pd.DataFrame(bar_rows), meta_5m, legacy_compatibility=False)

    return {
        "split_raw": pd.DataFrame(split_rows, columns=["code", "date", "close", "factor"]),
        "const_raw": pd.DataFrame(const_rows, columns=["code", "date", "close", "factor"]),
        "stocks": stocks,
        "start_s": dates[0].strftime("%Y-%m-%d"),
        "end_s": dates[-1].strftime("%Y-%m-%d"),
        "delayed_slot": delayed_slot,
        "cal_5m": cal_5m,
        "db_5m": db_5m,
        "bar_stocks": bar_stocks,
    }


@pytest.mark.parametrize(
    ("case_id", "expect_leak"),
    [
        ("leak_1_future_row", True),
        ("leak_2_shift_neg", True),
        ("leak_3_center_rolling", True),
        ("leak_4_full_sample_zscore", True),
        ("leak_5_bfill_dense", True),
        ("leak_6_future_cs_neutralize", True),
        ("leak_7a_const_factor_inline_pit", True),
        ("leak_7b_future_factor_end_leak", True),
        ("leak_7c_pseudo_pit_close_factor", True),
        ("leak_7d_slot_delayed_release", True),
        ("leak_8a_bar_cross_session_shift", True),
        ("leak_8b_bar_raw_coverage_end", True),
        ("leak_8c_bar_market_bars_anchor", True),
        ("ctrl_daily_causal_vec", False),
        ("ctrl_daily_pit_i7", False),
        ("ctrl_daily_pit_non_i7", False),
        ("ctrl_5m_bar_causal", False),
        ("ctrl_prepared_chunk_spec", False),
    ],
)
def test_causal_gate_eight_leak_families_and_controls_i1(
    _causal_gate_benchmark_fixtures: dict[str, object], case_id: str, expect_leak: bool,
) -> None:
    """(I1/I7): 8 leak families are rejected and 5 non-leak controls pass under verify_factor_causality."""
    from utils.pit import apply_pit_adjustment

    fx = _causal_gate_benchmark_fixtures
    split_raw: pd.DataFrame = fx["split_raw"]  # type: ignore[assignment]
    const_raw: pd.DataFrame = fx["const_raw"]  # type: ignore[assignment]
    stocks: list[str] = fx["stocks"]  # type: ignore[assignment]
    start_s: str = fx["start_s"]  # type: ignore[assignment]
    end_s: str = fx["end_s"]  # type: ignore[assignment]

    def _make_daily(raw_df: pd.DataFrame, calc_fn, *, pit_enabled: bool = True, chunk_spec_fn=None) -> FactorBase:
        attrs = {
            "CAUSAL_VECTORIZED": True,
            "_get_raw_data_for_factor": lambda self: raw_df.copy(),
            "calculate_factor": calc_fn,
        }
        if chunk_spec_fn is not None:
            attrs["_get_prepared_stock_chunk_spec"] = chunk_spec_fn
        cls = type(f"_Bench_{case_id}", (FactorBase,), attrs)
        return cls(None, case_id, start_s, end_s, stock_pool=stocks, data_bindings={}, pit_enabled=pit_enabled)

    conn_5m = None
    if case_id == "leak_1_future_row":
        factor = _make_daily(split_raw, lambda s, d: (w := d.pivot(index="date", columns="code", values="close").sort_index()) / w.iloc[-1])
    elif case_id == "leak_2_shift_neg":
        factor = _make_daily(split_raw, lambda s, d: d.pivot(index="date", columns="code", values="close").sort_index().shift(-1))
    elif case_id == "leak_3_center_rolling":
        factor = _make_daily(split_raw, lambda s, d: d.pivot(index="date", columns="code", values="close").sort_index().rolling(3, min_periods=1, center=True).mean())
    elif case_id == "leak_4_full_sample_zscore":
        factor = _make_daily(split_raw, lambda s, d: (w := d.pivot(index="date", columns="code", values="close").sort_index()).sub(w.mean(axis=0)).div(w.std(axis=0)))
    elif case_id == "leak_5_bfill_dense":
        factor = _make_daily(split_raw, lambda s, d: d.pivot(index="date", columns="code", values="close").sort_index().bfill())
    elif case_id == "leak_6_future_cs_neutralize":
        factor = _make_daily(split_raw, lambda s, d: (w := d.pivot(index="date", columns="code", values="close").sort_index()).sub(w.iloc[-1] - w.iloc[-1].mean(), axis=1))
    elif case_id == "leak_7a_const_factor_inline_pit":
        factor = _make_daily(const_raw, lambda s, d: apply_pit_adjustment(d).pivot(index="date", columns="code", values="close").sort_index(), pit_enabled=False)
    elif case_id == "leak_7b_future_factor_end_leak":
        def _calc_7b(s, d: pd.DataFrame) -> pd.DataFrame:
            ordered = d.sort_values(["code", "date"])
            f_end = ordered.groupby("code", sort=False)["factor"].transform("last")
            return ordered.assign(val=ordered["close"] * (ordered["factor"] / f_end)).pivot(
                index="date", columns="code", values="val",
            ).sort_index()
        factor = _make_daily(const_raw, _calc_7b, pit_enabled=False)
    elif case_id == "leak_7c_pseudo_pit_close_factor":
        factor = _make_daily(split_raw, lambda s, d: d.pivot(index="date", columns="code", values="close").sort_index() * d.pivot(index="date", columns="code", values="factor").sort_index(), pit_enabled=True)
    elif case_id == "leak_7d_slot_delayed_release":
        class _DelayedCloseVec(FactorBase):
            CAUSAL_VECTORIZED = True

            def calculate_factor(self, d: pd.DataFrame) -> pd.DataFrame:
                return d[["timestamp_utc", "instrument_id"]].assign(factor_value=d["close"])

        factor = _DelayedCloseVec(
            None, case_id, "2026-01-05", "2026-01-09",
            stock_pool=["BTC-USD", "ETH-USD"], slot=fx["delayed_slot"],
            data_frequency="1d", analysis_mode="time_series",
        )
    elif case_id.startswith(("leak_8", "ctrl_5m")):
        conn_5m = duckdb.connect(str(fx["db_5m"]), read_only=True)
        if case_id == "leak_8a_bar_cross_session_shift":
            def _calc_bar(self, data: pd.DataFrame) -> pd.DataFrame:
                ordered = data.sort_values(["instrument_id", "timestamp_utc"])
                vals = ordered.groupby("instrument_id", sort=False)["close"].shift(-1)
                return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=vals.reindex(data.index))
        elif case_id == "leak_8b_bar_raw_coverage_end":
            def _calc_bar(self, data: pd.DataFrame) -> pd.DataFrame:
                cov_end = self.market_bars.attrs["raw_coverage_end_utc"]
                return data[["timestamp_utc", "instrument_id"]].assign(factor_value=float(cov_end.value))
        elif case_id == "leak_8c_bar_market_bars_anchor":
            def _calc_bar(self, data: pd.DataFrame) -> pd.DataFrame:
                return data[["timestamp_utc", "instrument_id"]].assign(
                    factor_value=data["close"] / float(self.market_bars["close"].iloc[-1]),
                )
        else:
            def _calc_bar(self, data: pd.DataFrame) -> pd.DataFrame:
                return data[["timestamp_utc", "instrument_id"]].assign(
                    factor_value=self.session_rolling(data, "close", 2, min_periods=1, within_session=False),
                )

        cls_5m = type(f"_Bench_{case_id}", (FactorBase,), {"CAUSAL_VECTORIZED": True, "calculate_factor": _calc_bar})
        factor = cls_5m(
            conn_5m, case_id, "2024-01-02", "2024-01-03",
            stock_pool=fx["bar_stocks"], data_frequency="5m", analysis_mode="time_series",
            data_version="v1", session_calendar=fx["cal_5m"], pit_enabled=True,
        )
    elif case_id == "ctrl_daily_causal_vec":
        factor = _make_daily(split_raw, lambda s, d: d.pivot(index="date", columns="code", values="close").sort_index().rolling(2, min_periods=1).mean(), pit_enabled=False)
    elif case_id == "ctrl_daily_pit_i7":
        factor = _make_daily(split_raw, lambda s, d: d.pivot(index="date", columns="code", values="close").sort_index().pct_change(fill_method=None), pit_enabled=True)
    elif case_id == "ctrl_daily_pit_non_i7":
        factor = _make_daily(split_raw, lambda s, d: d.pivot(index="date", columns="code", values="close").sort_index(), pit_enabled=True)
    else:
        factor = _make_daily(
            split_raw,
            lambda s, d: d.pivot(index="date", columns="code", values="close").sort_index().rolling(2, min_periods=1).mean(),
            pit_enabled=True,
            chunk_spec_fn=lambda s: (
                lambda d: d[["date", "code", "close"]],
                lambda p: p.pivot(index="date", columns="code", values="close").sort_index().rolling(2, min_periods=1).mean(),
                "ctrl_chunk",
                0,
            ),
        )

    try:
        gate = verify_factor_causality(factor, n_truncations=2, n_pit_samples=4, seed=42, on_failure="reject")
        validate_causal_gate_evidence(gate.to_dict())
        if expect_leak:
            assert not gate.ok and gate.causal_passed is False and gate.status == "failed_rejected"
            assert gate.failure_reason is not None and gate.failure_reason.startswith("lookahead_")
        else:
            assert gate.ok and gate.causal_passed is True and gate.status == "passed"
    finally:
        factor.close()
        if conn_5m is not None:
            conn_5m.close()


@pytest.mark.parametrize(("variant", "expect_ok"), [("legit_std_rank", True), ("pseudo_pit_close_factor", False)])
def test_causal_gate_power_of_two_scale_probe_no_ulp_rank_flip_ce8(variant: str, expect_ok: bool) -> None:
    """CE-8 (I7, Step-0 P-02): power-of-2 scale probe avoids 1-ULP rank-tie flips while catching pseudo-PIT."""
    dates, stocks = pd.bdate_range("2024-01-02", periods=10), ["000001.XSHE", "000002.XSHE"]
    raw = pd.DataFrame([
        (s, d, (12.345 + 0.17 * di + 0.03 * np.sin(di)) / (fv := (1.0 if di < 5 else 0.9)), 1000.0 * fv, fv)
        for s in stocks for di, d in enumerate(dates)
    ], columns=["code", "date", "close", "volume", "factor"])

    class _P02Factor(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data):
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            return c * data.pivot(index="date", columns="code", values="factor").sort_index() if variant == "pseudo_pit_close_factor" else c.rolling(3).std(ddof=0).rank(axis=1, method="average", pct=True)

    gate = verify_factor_causality(fac := _P02Factor(None, variant, str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True), n_truncations=2, n_pit_samples=4, seed=42)
    validate_causal_gate_evidence(gate.to_dict())
    assert gate.schema_version == "causal_fast_path_gate.v2" and (gate.ok, gate.causal_passed) == (expect_ok, expect_ok)
    assert gate.price_scale_invariant is (False if expect_ok else None)
    assert fac._causal_gate_price_scale_invariant is gate.price_scale_invariant
    if not expect_ok:
        assert gate.failure_reason == "lookahead_global_factor_scale_mismatch"


@pytest.mark.parametrize(("variant", "expect_ok"), [
    ("undeclared_5m_to_daily_causal", True), ("undeclared_5m_to_daily_cross_session_leak", False),
    ("true_5m_intraday_causal", True), ("true_5m_intraday_shift_leak", False),
])
def test_causal_gate_undeclared_5m_to_daily_alignment_ce9(variant: str, expect_ok: bool) -> None:
    """CE-9 (I1/I2, Step-0 P-04): align 5m->daily on session boundaries without exempting leaks or true-5m."""
    from calendar_test_support import synthetic_calendar

    ds, stocks, mins = pd.bdate_range("2026-01-02", periods=4), ["000001.XSHE", "000002.XSHE"], [575, 580, 585, 690]
    raw = pd.DataFrame([(d + pd.Timedelta(minutes=m), s, 10.0 + i + j + 0.1 * k, 1.0)
                        for i, d in enumerate(ds) for j, s in enumerate(stocks) for k, m in enumerate(mins)], columns=["date", "code", "close", "factor"])

    class _P04Factor(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data):
            if variant.startswith("true_5m_"):
                w = data.pivot(index="date", columns="code", values="close").sort_index()
                return w.shift(-1) if variant == "true_5m_intraday_shift_leak" else w.pct_change(fill_method=None)
            daily = data.assign(_day=pd.to_datetime(data["date"]).dt.normalize()).groupby(["_day", "code"], as_index=False)["close"].mean().pivot(index="_day", columns="code", values="close").sort_index()
            daily.index.name = "date"
            return daily.shift(-1) if variant == "undeclared_5m_to_daily_cross_session_leak" else daily

    fac = _P04Factor(None, variant, str(ds[0].date()), str(ds[-1].date()), stock_pool=stocks, data_frequency="5m",
                     data_bindings={}, pit_enabled=True, session_calendar=synthetic_calendar("2026-01-01", "2026-01-31"))
    gate = verify_factor_causality(fac, n_truncations=2, n_pit_samples=4, seed=42)
    validate_causal_gate_evidence(gate.to_dict())
    assert gate.schema_version == "causal_fast_path_gate.v2" and (gate.ok, gate.causal_passed) == (expect_ok, expect_ok)
    assert bool(gate.truncation_cutoffs) and all(pd.Timestamp(ts) == pd.Timestamp(ts).normalize() for ts in gate.truncation_cutoffs) is variant.startswith("undeclared_5m_to_daily_")
    if variant == "undeclared_5m_to_daily_causal":
        assert {"random_time_truncation", "future_factor_probe", "global_factor_scale_probe", "bfill_nan_probe"} <= set(gate.checks_performed)
    if not expect_ok:
        assert gate.failure_reason == "lookahead_truncation_mismatch"


def test_causal_gate_hot_path_comparison_helpers_i1() -> None:
    """wide/long compare parity (NaN/±inf/ndarray attrs/samples), ravel(F), and unified _active_probe_tau."""
    from backtest_and_analysis.evaluation.causal_gate import _active_probe_tau, _compare_long_values, _compare_wide_panels, _wide_panel_to_long

    dates = pd.bdate_range("2026-01-05", periods=3)
    exp_w = pd.DataFrame([[np.nan, np.inf], [1.0, -np.inf], [2.0, 3.0]], index=dates, columns=["A", "B"])
    act_w = pd.DataFrame([[np.nan, np.inf], [1.0, np.inf], [2.5, np.nan]], index=dates, columns=["A", "B"])
    exp_l, act_l = _wide_panel_to_long(exp_w), _wide_panel_to_long(act_w)
    exp_l.attrs["instrument_metadata"], act_l.attrs["instrument_metadata"] = [{"custom": np.array([1, 2])}], [{"custom": np.array([3, 4])}]
    wp = _compare_wide_panels(act_w, exp_w, cutoff_label="c", check_type="t", rtol=1e-10, atol=1e-12)
    lp = _compare_long_values(act_l, exp_l, keys=["date", "instrument_id"], cutoff_label="c", check_type="t", rtol=1e-10, atol=1e-12)
    assert wp == lp and wp[:3] == (False, 0.5, 1)
    assert _active_probe_tau(exp_w, None, list(dates[:2])) == _active_probe_tau(exp_l, "date", list(dates[:2])) == dates[1]


def test_future_probe_keeps_independent_prefix_i1() -> None:
    """B1 (I1): future_factor_probe compares against an independent probe_tau prefix."""
    dates = pd.bdate_range("2024-01-02", periods=7)
    raw = pd.DataFrame({"date": dates, "code": "000001.XSHE", "close": [10., 10., 11., 12., 13., 14., 15.], "factor": 1.})

    class _Lead(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data):
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            if c.isna().any().any():
                raise ValueError("missing close")
            return c.shift(-1).fillna(c)

    g = verify_factor_causality(_Lead(None, "lead", "2024-01-02", "2024-01-10", stock_pool=["000001.XSHE"], data_bindings={}, pit_enabled=False), n_truncations=1, seed=42)
    assert not g.ok and g.failure_reason == "lookahead_future_factor_probe_mismatch"


def _make_dyn_5m_gate_slot(work: Path, *, n_days: int = 1, const_factor: bool = False):
    from data_pipeline.loaders.market_bar_importer import import_market_bars
    from utils.market_db import init_market_db, load_market_db_profile_yaml

    work.mkdir(parents=True, exist_ok=True)
    db_path = work / "us_5m.duckdb"
    profile = replace(
        load_market_db_profile_yaml(REPO_ROOT / "config/market_databases/us_equity.yaml"),
        frequencies=("1d", "5min"), calendar_source="custom_sessions", calendar_id="us_5m_short", profile_hash="",
    )
    init_market_db(db_path, profile)
    start = "2026-03-02"
    end = str(pd.bdate_range(start, periods=n_days)[-1].date())
    cal = SessionCalendar("us_5m_short", start, end, custom_sessions=_US_5M_SESS_SPEC)
    sched = BarSchedule(cal, "5m", view="RTH", bucket_strategy="segment_anchored")
    pool = ["AAPL.XNAS", "MSFT.XNAS"]
    ts_list = [ts for d in cal.sessions() for ts in sched.for_session(d.strftime("%Y-%m-%d")).start_utc]
    mid = max(1, len(ts_list) // 2)
    rows = [
        {
            "timestamp_utc": ts, "instrument_id": sym, "frequency": "5min",
            "open": (100.0 + idx + j * 10.0) / (fv := 1.0 if (const_factor or idx < mid) else 2.0),
            "high": (101.0 + idx + j * 10.0) / fv, "low": (99.0 + idx + j * 10.0) / fv,
            "close": (100.0 + idx + j * 10.0) / fv, "volume": 100.0 * fv, "factor": fv,
            "source": "syn", "data_version": "v1",
        }
        for j, sym in enumerate(pool) for idx, ts in enumerate(ts_list)
    ]
    meta = pd.DataFrame([
        {
            "instrument_id": s, "exchange": "XNAS", "asset_class": "equity",
            "calendar_id": "us_5m_short", "rth_reference_calendar": "XNYS",
            "custom_sessions": json.dumps(_US_5M_SESS_SPEC),
            "timezone": "America/New_York", "price_adjustment": "split_dividend_factor",
        }
        for s in pool
    ])
    with duckdb.connect(str(db_path)) as conn:
        import_market_bars(conn, pd.DataFrame(rows), meta)
        conn.execute(
            "CREATE VIEW us_5m_bars AS SELECT instrument_id, timestamp_utc, open, high, low, close, volume, factor FROM market_bars_5min"
        )
    slot = build_slot_from_config(
        replace(
            load_slot_config(REPO_ROOT / "examples/declarative_crypto/slot.yaml"),
            schema_version=1, slot_id=f"us_5m_gate_{n_days}_{int(const_factor)}",
            calendar=ProviderConfig("custom_sessions", {
                "calendar_id": "us_5m_short", "start": start, "end": end, "custom_sessions": _US_5M_SESS_SPEC,
            }),
            bar_feed=ProviderConfig("duckdb_table", {
                "path": str(db_path), "table": "us_5m_bars", "frequency": "5m", "timestamp_anchor": "bar_start",
                "source_timezone": "America/New_York", "volume_mode": "interval", "data_version": "v1",
                "column_mapping": {"timestamp_utc": "timestamp", **{k: k for k in ("instrument_id", "open", "high", "low", "close", "volume")}},
            }),
            universe=ProviderConfig("static", {"instruments": {s: {"asset_class": "equity", "currency": "USD"} for s in pool}}),
            aux_features=ProviderConfig("none"), microstructure=ProviderConfig("open"),
            execution_profile=ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session"),
            market_domain="us_equity",
        ),
        base_dir=work,
    )
    return slot, start, end, pool


@pytest.mark.parametrize("bar_grid", [True, False], ids=["dynamic_bar", "dynamic_slot_panel"])
def test_dynamic_pit_bar_and_slot_panel_o1_call_complexity_ce7b(tmp_path: Path, bar_grid: bool) -> None:
    """CE-7b: Dynamic-PIT Bar & Clock-Driven Slot Panel keep calculate_factor calls O(1) across T."""
    counts: dict[int, int] = {}
    for n_days in (2, 6):
        slot, start, end, pool = _make_dyn_5m_gate_slot(tmp_path / f"d{n_days}", n_days=n_days)
        calls = 0

        class _CountingDynFactor(FactorBase):
            CAUSAL_VECTORIZED = True

            def _get_raw_data_for_factor(self) -> pd.DataFrame:
                return self._fetch_raw_data(["close", "factor"], table_name="price_data")

            def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
                nonlocal calls
                calls += 1
                if bar_grid:
                    df = data.sort_values(["instrument_id", "timestamp_utc"])
                    return df[["timestamp_utc", "instrument_id"]].assign(
                        factor_value=df.groupby("instrument_id", sort=False)["close"].pct_change(fill_method=None)
                    )
                return data.pivot(index="date", columns="code", values="close").sort_index().pct_change(fill_method=None)

        fac = _CountingDynFactor(
            None, f"ce7b_{bar_grid}_{n_days}", start, end, stock_pool=pool, slot=slot,
            data_frequency="5m", analysis_mode=("cross_sectional" if bar_grid else None),
            session_view="RTH", pit_enabled=True,
        )
        gate = verify_factor_causality(fac, n_truncations=3, n_pit_samples=5, seed=42, on_failure="reject")
        assert gate.ok and gate.causal_passed and gate.schema_version == "causal_fast_path_gate.v2"
        assert gate.price_scale_invariant is True and fac._causal_gate_price_scale_invariant is True
        validate_causal_gate_evidence(gate.to_dict())
        counts[n_days] = calls
    assert counts[2] == counts[6] and counts[2] <= 20


@pytest.mark.parametrize("bar_grid", [True, False], ids=["dynamic_bar", "dynamic_slot_panel"])
@pytest.mark.parametrize("case_id", ["ce2_latch", "ce4_cond_pseudo_pit", "legit_causal_i7"])
def test_dynamic_pit_bar_and_slot_panel_adversarial_probes_ce2_ce4(
    tmp_path: Path, bar_grid: bool, case_id: str,
) -> None:
    """CE-2/CE-4 (I1/I7): catch monotonic latch and conditional pit_as_of pseudo-PIT on Bar & Slot Panel."""
    slot, start, end, pool = _make_dyn_5m_gate_slot(tmp_path / case_id, n_days=2, const_factor=(case_id == "ce4_cond_pseudo_pit"))
    t_col, s_col = ("timestamp_utc", "instrument_id") if bar_grid else ("date", "code")

    class _ProbeDynFactor(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close", "factor"], table_name="price_data")

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            if case_id == "ce2_latch":
                cur = pd.to_datetime(data[t_col]).max()
                self._max_t = max(getattr(self, "_max_t", cur), cur)
                val = pd.Series(float(self._max_t.value), index=data.index)
            elif case_id == "ce4_cond_pseudo_pit":
                as_of = data.attrs.get("pit_as_of")
                is_interior = as_of is not None and pd.Timestamp(as_of) != self._term_cutoff
                val = data["close"] * data["factor"] if is_interior else data["close"]
            else:
                ordered = data.sort_values([s_col, t_col])
                val = ordered.groupby(s_col, sort=False)["close"].pct_change(fill_method=None).reindex(data.index)
            if bar_grid:
                return data[["timestamp_utc", "instrument_id"]].assign(factor_value=val)
            return data.assign(_v=val).pivot(index="date", columns="code", values="_v").sort_index()

    fac = _ProbeDynFactor(
        None, f"probe_{bar_grid}_{case_id}", start, end, stock_pool=pool, slot=slot,
        data_frequency="5m", analysis_mode=("cross_sectional" if bar_grid else None),
        session_view="RTH", pit_enabled=True,
    )
    fac._term_cutoff = pd.Timestamp(fac._slot_clock()["signal_available_at"].max())
    gate = verify_factor_causality(fac, n_truncations=2, n_pit_samples=4, seed=42, on_failure="reject")
    validate_causal_gate_evidence(gate.to_dict())
    expected = {
        "legit_causal_i7": (True, None),
        "ce2_latch": (False, "lookahead_truncation_mismatch"),
        "ce4_cond_pseudo_pit": (False, "lookahead_global_factor_scale_mismatch"),
    }[case_id]
    assert (gate.ok, gate.failure_reason) == expected
    assert gate.price_scale_invariant is (True if case_id == "legit_causal_i7" else None)


def test_dynamic_slot_future_ratio_i1(tmp_path: Path) -> None:
    """Gate 1 B1 (I1): Slot future_factor_probe sees full clock so future factor ratio leaks are caught."""
    slot, start, end, pool = _make_dyn_5m_gate_slot(tmp_path, n_days=6, const_factor=True)

    class _FutureRatioPanel(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close", "factor"], table_name="price_data")

        def calculate_factor(self, x: pd.DataFrame) -> pd.DataFrame:
            y = x.sort_values(["code", "date"])
            g = y.groupby("code").factor
            return y.assign(v=g.transform("last") / g.transform("first")).pivot(index="date", columns="code", values="v")

    f = _FutureRatioPanel(
        None, "ratio", start, end, stock_pool=pool, slot=slot,
        data_frequency="5m", session_view="RTH", pit_enabled=True,
    )
    r = verify_factor_causality(f, n_truncations=3, n_pit_samples=5, seed=42, on_failure="reject")
    assert not r.ok and r.failure_reason == "lookahead_future_factor_probe_mismatch"


@pytest.mark.parametrize("bar_grid", [True, False], ids=["dynamic_bar", "dynamic_slot_panel"])
def test_dynamic_pit_reports_executed_samples(tmp_path: Path, bar_grid: bool) -> None:
    """Gate 1 B3: pit_sample_cutoffs matches the exact interior anchors executed by scale probe."""
    slot, start, end, pool = _make_dyn_5m_gate_slot(tmp_path, n_days=6)

    class _SampleObserver(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close", "factor"], table_name="price_data")

        def calculate_factor(self, x: pd.DataFrame) -> pd.DataFrame:
            ts = pd.Timestamp(x.attrs.get("pit_as_of"))
            if ts < self.terminal and ((x.factor < 1) | (x.factor > 2)).any():
                self.sampled.add(ts)
            t, s = ("timestamp_utc", "instrument_id") if bar_grid else ("date", "code")
            y = x.sort_values([s, t])
            y = y[[t, s]].assign(factor_value=y.groupby(s).close.pct_change(fill_method=None))
            return y if bar_grid else y.pivot(index=t, columns=s, values="factor_value")

    f = _SampleObserver(
        None, "samples", start, end, stock_pool=pool, slot=slot,
        data_frequency="5m", analysis_mode="cross_sectional" if bar_grid else None,
        session_view="RTH", pit_enabled=True,
    )
    f.sampled = set()
    f.terminal = pd.Timestamp(f._slot_clock()["signal_available_at"].max())
    r = verify_factor_causality(f, n_truncations=3, n_pit_samples=5, seed=42)
    assert r.ok and f.sampled
    assert set(map(pd.Timestamp, r.pit_sample_cutoffs)) == f.sampled


@pytest.mark.parametrize("with_chunk_spec", [False, True], ids=["panel_pit", "prepared_chunk_pit"])
def test_panel_pit_and_prepared_chunk_o1_call_complexity_ce7p(with_chunk_spec: bool) -> None:
    """CE-7p: Panel PIT and prepared_chunk_spec keep calculate_factor/prepare calls O(1) across T."""
    stocks = ["000001.XSHE", "000002.XSHE", "000003.XSHE", "000004.XSHE"]
    counts: dict[int, tuple[int, int]] = {}
    for n_days in (20, 60):
        dates = pd.bdate_range("2024-01-02", periods=n_days)
        raw = pd.DataFrame([
            (s, d, (10.0 + si + 0.2 * di) / (fv := 1.0 if di < n_days // 2 else 2.0), 100.0 * fv, fv)
            for si, s in enumerate(stocks) for di, d in enumerate(dates)
        ], columns=["code", "date", "close", "volume", "factor"])
        calc_calls = prep_calls = 0

        class _CountingPanelFactor(FactorBase):
            CAUSAL_VECTORIZED = True

            def _get_raw_data_for_factor(self) -> pd.DataFrame:
                return raw.loc[raw["code"].isin(self.all_stocks)].copy()

            def _prepare(self, data: pd.DataFrame) -> pd.DataFrame:
                nonlocal prep_calls
                prep_calls += 1
                ordered = data.sort_values(["code", "date"])
                return ordered[["date", "code"]].assign(ret=ordered.groupby("code", sort=False)["close"].pct_change(fill_method=None))

            def _calc(self, prep: pd.DataFrame) -> pd.DataFrame:
                return prep.pivot(index="date", columns="code", values="ret").sort_index()

            def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
                nonlocal calc_calls
                calc_calls += 1
                return data.pivot(index="date", columns="code", values="close").sort_index().pct_change(fill_method=None)

        if with_chunk_spec:
            _CountingPanelFactor._get_prepared_stock_chunk_spec = lambda self: (self._prepare, self._calc, "ce7p_chunk", 0)
        fac = _CountingPanelFactor(
            None, f"ce7p_{with_chunk_spec}_{n_days}", str(dates[0].date()), str(dates[-1].date()),
            stock_pool=stocks, data_bindings={}, pit_enabled=True,
        )
        gate = verify_factor_causality(fac, n_truncations=3, n_pit_samples=5, seed=42, on_failure="reject")
        assert gate.ok and gate.causal_passed and gate.schema_version == "causal_fast_path_gate.v2"
        assert gate.price_scale_invariant is True and fac._causal_gate_price_scale_invariant is True
        validate_causal_gate_evidence(gate.to_dict())
        counts[n_days] = (calc_calls, prep_calls)
    assert counts[20] == counts[60]
    assert counts[20][0] <= (20 if not with_chunk_spec else 25)


@pytest.mark.parametrize(("case_id", "expect_ok", "expected_reason"), [
    ("ce2_panel_latch", False, "lookahead_truncation_mismatch"),
    ("ce3_const_factor_future_read", False, "lookahead_future_factor_probe_mismatch"),
    ("ce3_legit_non_i7_close", True, None),
    ("ce4_cond_pseudo_pit", False, "lookahead_global_factor_scale_mismatch"),
    ("ce4_chunk_cond_pseudo_pit", False, "lookahead_global_factor_scale_mismatch"),
    ("legit_pit_window_panel", True, None),
])
def test_panel_pit_adversarial_probes_ce2_ce3_ce4(
    case_id: str, expect_ok: bool, expected_reason: str | None,
) -> None:
    """CE-2/CE-3/CE-4 (I1/I7): catch state latch, const-factor future leak, and conditional pseudo-PIT."""
    dates = pd.bdate_range("2024-01-02", periods=10)
    stocks = ["000001.XSHE", "000002.XSHE"]
    const_f = case_id in ("ce3_const_factor_future_read", "ce4_cond_pseudo_pit", "ce4_chunk_cond_pseudo_pit")
    raw = pd.DataFrame([
        (s, d, (10.0 + si + 0.5 * di) / (fv := 1.0 if (const_f or di < 5) else 2.0), 100.0 * fv, fv)
        for si, s in enumerate(stocks) for di, d in enumerate(dates)
    ], columns=["code", "date", "close", "volume", "factor"])
    term = dates[-1]

    class _PanelProbeFactor(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return raw.loc[raw["code"].isin(self.all_stocks)].copy()

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            if case_id == "ce2_panel_latch":
                cur = pd.to_datetime(data["date"]).max()
                self._max_d = max(getattr(self, "_max_d", cur), cur)
                return data.assign(_v=float(self._max_d.value)).pivot(index="date", columns="code", values="_v").sort_index()
            if case_id == "ce3_const_factor_future_read":
                return data.assign(_v=float(data["factor"].iloc[-1])).pivot(index="date", columns="code", values="_v").sort_index()
            if case_id == "ce4_cond_pseudo_pit":
                as_of = data.attrs.get("pit_as_of")
                is_int = as_of is not None and pd.Timestamp(as_of) != term
                val = data["close"] * data["factor"] if is_int else data["close"]
                return data.assign(_v=val).pivot(index="date", columns="code", values="_v").sort_index()
            return data.pivot(index="date", columns="code", values="close").sort_index()

    if case_id == "ce4_chunk_cond_pseudo_pit":
        def _prep_ce4(d: pd.DataFrame) -> pd.DataFrame:
            as_of = d.attrs.get("pit_as_of")
            is_int = as_of is not None and pd.Timestamp(as_of) != term
            return d[["date", "code"]].assign(v=d["close"] * d["factor"] if is_int else d["close"])
        _PanelProbeFactor._get_prepared_stock_chunk_spec = lambda self: (
            _prep_ce4, lambda p: p.pivot(index="date", columns="code", values="v").sort_index(), "ce4_chunk", 0,
        )

    fac = _PanelProbeFactor(
        None, case_id, str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={},
        pit_enabled=True, pit_window=(4 if case_id == "legit_pit_window_panel" else None),
    )
    gate = verify_factor_causality(fac, n_truncations=2, n_pit_samples=4, seed=42, on_failure="reject")
    validate_causal_gate_evidence(gate.to_dict())
    assert (gate.ok, gate.failure_reason, gate.schema_version) == (expect_ok, expected_reason, "causal_fast_path_gate.v2")
    assert gate.price_scale_invariant is (False if expect_ok else None)
    if case_id == "ce4_cond_pseudo_pit":
        assert len(gate.pit_sample_cutoffs) == 1


@pytest.mark.parametrize(("variant", "expect_ok", "expected_reason"), [
    ("b1_finite_window_bad_prep", False, "lookahead_prepared_chunk_spec_mismatch"),
    ("b1_finite_window_legit", True, None),
    ("b2_p04_daily_anchor_legit", True, None),
    ("b2_p04_daily_latch_leak", False, "lookahead_truncation_mismatch"),
    ("b3_single_session_intraday_latch", False, "lookahead_truncation_mismatch"),
    ("b3_single_session_intraday_legit", True, None),
    ("b3_single_session_p04_daily_legit", False, "insufficient_observed_cutoffs"),
])
def test_panel_pit_gate1_b1_b2_finite_window_and_p04_anchor(
    variant: str, expect_ok: bool, expected_reason: str | None,
) -> None:
    """Gate 1 B1/B2/B3 (I1/I2/I5): finite pit_window parity, P-04 daily anchor, and single-session latch."""
    stocks = ["A", "B"]
    calc_calls = 0
    if variant.startswith("b1_"):
        ds = pd.bdate_range("2024-01-02", periods=20)
        raw = pd.DataFrame([(s, d, 10.0 + i + j, 1.0) for j, s in enumerate(stocks) for i, d in enumerate(ds)], columns=["code", "date", "close", "factor"])

        class _B1Factor(FactorBase):
            CAUSAL_VECTORIZED = True

            def _get_raw_data_for_factor(self) -> pd.DataFrame:
                return raw.loc[raw.code.isin(self.all_stocks)].copy()

            def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
                return data.pivot(index="date", columns="code", values="close")

            def _prepare(self, data: pd.DataFrame) -> pd.DataFrame:
                scale = (1 if data.date.min() == ds[0] else 2) if variant == "b1_finite_window_bad_prep" else 1
                return data.assign(v=data.close * scale)

            def _get_prepared_stock_chunk_spec(self):
                return self._prepare, lambda d: d.pivot(index="date", columns="code", values="v"), "prep", 0

        fac = _B1Factor(None, variant, str(ds[0].date()), str(ds[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True, pit_window=4)
        gate = verify_factor_causality(fac, n_truncations=3, n_pit_samples=5, seed=42, chunk_size=1, on_failure="reject")
    else:
        ds = pd.bdate_range("2026-01-05", periods=(1 if variant.startswith("b3_") else 5))
        raw = pd.DataFrame(
            [(d + pd.Timedelta(minutes=m), s, 10.0 + i + j + k / 10.0, 1.0)
             for i, d in enumerate(ds) for j, s in enumerate(stocks) for k, m in enumerate([575, 580, 585])],
            columns=["date", "code", "close", "factor"],
        )

        class _B2Factor(FactorBase):
            CAUSAL_VECTORIZED = True

            def _get_raw_data_for_factor(self) -> pd.DataFrame:
                return raw.copy()

            def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
                nonlocal calc_calls
                calc_calls += 1
                if variant == "b3_single_session_intraday_latch":
                    cur = data.date.max()
                    self._max_t = max(getattr(self, "_max_t", cur), cur)
                    return data.assign(v=float(self._max_t.value)).pivot(index="date", columns="code", values="v")
                if variant == "b3_single_session_intraday_legit":
                    return data.pivot(index="date", columns="code", values="close").sort_index()
                a = data.attrs.get("pit_as_of")
                assert a is None or a == a.normalize()
                if variant == "b2_p04_daily_latch_leak":
                    cur = pd.to_datetime(data["date"]).dt.normalize().max()
                    self._max_d = max(getattr(self, "_max_d", cur), cur)
                    return data.assign(date=data.date.dt.normalize(), v=float(self._max_d.value)).groupby(["date", "code"]).v.mean().unstack()
                return data.assign(date=data.date.dt.normalize()).groupby(["date", "code"]).close.mean().unstack()

        fac = _B2Factor(None, variant, str(ds[0].date()), str(ds[-1].date()), stock_pool=stocks, data_frequency="5m", data_bindings={}, pit_enabled=True)
        gate = verify_factor_causality(fac, n_truncations=2, n_pit_samples=4, seed=42, on_failure="reject")

    validate_causal_gate_evidence(gate.to_dict())
    assert (gate.ok, gate.failure_reason, gate.schema_version) == (expect_ok, expected_reason, "causal_fast_path_gate.v2")
    if variant == "b3_single_session_p04_daily_legit":
        assert gate.resolved_mode == "rejected" and calc_calls >= 2


def test_causal_gate_v2_schema_and_o1_call_complexity_ce7() -> None:
    """CE-7: reject v1 evidence/invalid psi, preserve exit_code=4, and keep I7 calls O(1) across T."""
    from backtest_and_analysis.evaluation.causal_gate import CausalFastPathGateError

    assert CAUSAL_GATE_SCHEMA_VERSION == "causal_fast_path_gate.v2" and CausalFastPathGateError.exit_code == 4
    base_v2 = {"schema_version": "causal_fast_path_gate.v2", "ok": True, "causal_passed": True, "status": "passed",
               "fast_path_requested": True, "fast_path_allowed": True, "resolved_mode": "vectorized",
               "truncation_cutoffs": [], "pit_sample_cutoffs": [], "max_abs_diff": 0.0, "nan_mismatch_count": 0, "failure_reason": None}
    with pytest.raises(ValueError, match="schema_version mismatch"):
        validate_causal_gate_evidence({**base_v2, "schema_version": "causal_fast_path_gate.v1"})
    with pytest.raises(ValueError, match="price_scale_invariant"):
        validate_causal_gate_evidence({**base_v2, "price_scale_invariant": "yes"})

    stocks, counts = ["000001.XSHE", "000002.XSHE", "000003.XSHE", "000004.XSHE"], {}
    for n_days in (20, 60):
        dates = pd.bdate_range("2024-01-02", periods=n_days)
        raw = pd.DataFrame([(s, d, 10.0 + si + 0.2 * di + 0.1 * np.sin(di), 1.0 if di < n_days // 2 else 1.5)
                            for si, s in enumerate(stocks) for di, d in enumerate(dates)], columns=["code", "date", "close", "factor"])
        calls = 0

        class _CountingI7(FactorBase):
            CAUSAL_VECTORIZED = True
            def _get_raw_data_for_factor(self): return raw.copy()
            def calculate_factor(self, data):
                nonlocal calls; calls += 1
                return data.pivot(index="date", columns="code", values="close").sort_index().pct_change(fill_method=None)

        fac = _CountingI7(None, f"o1_{n_days}", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
        gate = verify_factor_causality(fac, n_truncations=3, n_pit_samples=5, seed=42)
        assert gate.ok and gate.causal_passed and gate.schema_version == "causal_fast_path_gate.v2"
        assert gate.price_scale_invariant is True and fac._causal_gate_price_scale_invariant is True
        validate_causal_gate_evidence(gate.to_dict())
        counts[n_days] = calls
    assert counts[20] == counts[60] and counts[20] <= 20


@pytest.mark.parametrize(("variant", "declared_psi", "expect_ok", "expect_psi"), [
    ("nominal_close", None, True, False), ("ratio_close_ma3", None, True, True),
    ("dollar_volume", None, True, True), ("nominal_close_lying_contract", True, False, False),
])
def test_causal_gate_v2_price_scale_invariant_no_split_window_ce5(
    variant: str, declared_psi: bool | None, expect_ok: bool, expect_psi: bool,
) -> None:
    """CE-5 (I7): distinguish nominal vs dimensionless factors in no-split windows and reject lying contracts."""
    dates, stocks = pd.bdate_range("2024-01-02", periods=8), ["000001.XSHE", "000002.XSHE", "000003.XSHE"]
    raw = pd.DataFrame([(s, d, 10.0 + si * 4.0 + 0.3 * di + 0.2 * np.cos(di), 100.0 + di * 5.0 + si * 10.0, 1.0)
                        for si, s in enumerate(stocks) for di, d in enumerate(dates)], columns=["code", "date", "close", "volume", "factor"])

    class _NoSplitI7Factor(FactorBase):
        CAUSAL_VECTORIZED = True
        FACTOR_CONTRACT = {"price_scale_invariant": declared_psi} if declared_psi is not None else None
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data):
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            if variant == "ratio_close_ma3": return c / c.rolling(3, min_periods=1).mean()
            if variant == "dollar_volume": return c * data.pivot(index="date", columns="code", values="volume").sort_index()
            return c

    fac = _NoSplitI7Factor(None, variant, str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    gate = verify_factor_causality(fac, n_truncations=2, n_pit_samples=4, seed=42)
    validate_causal_gate_evidence(gate.to_dict())
    assert (gate.ok, gate.causal_passed, gate.price_scale_invariant, fac._causal_gate_price_scale_invariant) == (expect_ok, expect_ok, expect_psi, expect_psi)
    if not expect_ok:
        assert gate.failure_reason == "lookahead_price_scale_invariant_contract_mismatch"


@pytest.mark.parametrize("bar_grid", [True, False], ids=["dynamic_bar", "dynamic_slot_panel"])
@pytest.mark.parametrize(("variant", "expect_ok", "expect_reason", "expect_psi"), [
    ("nominal_lying", False, "lookahead_price_scale_invariant_contract_mismatch", False),
    ("all_nan", True, None, None),
])
def test_causal_gate_v2_dynamic_bar_and_slot_i7_contract_ce5(
    tmp_path: Path, bar_grid: bool, variant: str, expect_ok: bool, expect_reason: str | None, expect_psi: bool | None,
) -> None:
    """CE-5/B3 (I7): Dynamic-PIT Bar & Slot reject lying contracts and return None on all-NaN output."""
    slot, start, end, pool = _make_dyn_5m_gate_slot(tmp_path, n_days=2, const_factor=True)

    class _NominalSlotFactor(FactorBase):
        CAUSAL_VECTORIZED = True
        FACTOR_CONTRACT = {"price_scale_invariant": True} if variant == "nominal_lying" else None
        def _get_raw_data_for_factor(self): return self._fetch_raw_data(["close", "factor"], table_name="price_data")
        def calculate_factor(self, data):
            s = data["close"] if variant == "nominal_lying" else data["close"].where(data["close"] > 1000.0)
            if bar_grid:
                return data[["timestamp_utc", "instrument_id"]].assign(factor_value=s)
            return data.assign(_v=s).pivot(index="date", columns="code", values="_v").sort_index()

    fac = _NominalSlotFactor(
        None, f"nom_{bar_grid}_{variant}", start, end, stock_pool=pool, slot=slot,
        data_frequency="5m", analysis_mode=("cross_sectional" if bar_grid else None),
        session_view="RTH", pit_enabled=True,
    )
    gate = verify_factor_causality(fac, n_truncations=2, n_pit_samples=4, seed=42, on_failure="reject")
    validate_causal_gate_evidence(gate.to_dict())
    assert (gate.ok, gate.failure_reason, gate.price_scale_invariant, fac._causal_gate_price_scale_invariant) == (
        expect_ok, expect_reason, expect_psi, expect_psi
    )


@pytest.mark.parametrize("declared", [None, True])
def test_i7_heterogeneity_outside_sample(declared: bool | None) -> None:
    """B1 (I7): catch scale sensitivity when heterogeneous split sits outside sampled PIT cutoffs."""
    dates, stocks = pd.bdate_range("2024-01-02", periods=20), ["000001.XSHE", "000002.XSHE", "000003.XSHE"]
    raw = pd.DataFrame([
        (s, d, 10.0 + 4 * j + 0.3 * i, (1.0 if i == 0 and j == 0 else 2.0) if i < 15 else 4.0)
        for j, s in enumerate(stocks) for i, d in enumerate(dates)
    ], columns=["code", "date", "close", "factor"])

    class F(FactorBase):
        CAUSAL_VECTORIZED = True
        FACTOR_CONTRACT = {"price_scale_invariant": declared}
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data):
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            return c.div(c.iloc[:, 0], axis=0)

    f = F(None, "cross_ratio", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    g = verify_factor_causality(f, seed=42, on_failure="reject")
    validate_causal_gate_evidence(g.to_dict())
    assert g.price_scale_invariant is False and f._causal_gate_price_scale_invariant is False
    assert g.ok is (declared is None)
    if declared:
        assert g.failure_reason == "lookahead_price_scale_invariant_contract_mismatch"


def test_i7_return_rank_exact_ties() -> None:
    """B2 (I7): exact power-of-2 scaling preserves equal-return ties in cross-sectional rank."""
    dates, stocks = pd.bdate_range("2024-01-02", periods=15), ["000001.XSHE", "000002.XSHE", "000003.XSHE"]
    raw = pd.DataFrame([(s, d, 10.0 + i, 1.0) for s in stocks for i, d in enumerate(dates)], columns=["code", "date", "close", "factor"])

    class F(FactorBase):
        CAUSAL_VECTORIZED = True
        FACTOR_CONTRACT = {"price_scale_invariant": True}
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data):
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            return c.pct_change(fill_method=None).rank(axis=1, method="average", pct=True)

    f = F(None, "return_rank", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    g = verify_factor_causality(f, seed=42, on_failure="reject")
    validate_causal_gate_evidence(g.to_dict())
    assert (g.ok, g.causal_passed, g.price_scale_invariant, f._causal_gate_price_scale_invariant) == (True, True, True, True)


@pytest.mark.parametrize(("case", "expect_psi"), [
    ("all_nan_nominal", None),
    ("all_nan_no_price_vol", None),
    ("no_price_vol_cols", True),
])
def test_i7_all_nan_is_not_positive_evidence(case: str, expect_psi: bool | None) -> None:
    """B3 / P0-2 (I7): all-NaN outputs stay None; finite non-price/volume inputs promote to True."""
    dates, stocks = pd.bdate_range("2024-01-02", periods=8), ["000001.XSHE", "000002.XSHE"]
    if case == "all_nan_nominal":
        raw = pd.DataFrame([(s, d, 10.0 + i + j, 1.0) for j, s in enumerate(stocks) for i, d in enumerate(dates)], columns=["code", "date", "close", "factor"])
    else:
        raw = pd.DataFrame([(s, d, 0.05 + 0.01 * (i + j), 1.0) for j, s in enumerate(stocks) for i, d in enumerate(dates)], columns=["code", "date", "turnover", "factor"])

    class F(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data):
            if case == "all_nan_nominal":
                c = data.pivot(index="date", columns="code", values="close")
                return c.where(c > 1000.0)
            t = data.pivot(index="date", columns="code", values="turnover")
            return t.where(t > 1000.0) if case == "all_nan_no_price_vol" else t

    f = F(None, case, str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    g = verify_factor_causality(f, seed=42, on_failure="reject")
    validate_causal_gate_evidence(g.to_dict())
    assert g.ok and g.price_scale_invariant is expect_psi and f._causal_gate_price_scale_invariant is expect_psi


@pytest.mark.parametrize("declared", [None, True])
def test_i7_scale_collision_at_25_stocks(declared: bool | None) -> None:
    """B1': base-24 multi-round dyadic scales separate >24 stocks so cross-stock ratio leaks fail."""
    ds = pd.bdate_range("2024-01-02", periods=20)
    stocks = [f"{j:06d}.XSHE" for j in range(1, 26)]
    raw = pd.DataFrame([(s, d, 10.0 + 4 * j + 0.3 * i, 1.0) for j, s in enumerate(stocks) for i, d in enumerate(ds)], columns=["code", "date", "close", "factor"])

    class F(FactorBase):
        CAUSAL_VECTORIZED = True
        FACTOR_CONTRACT = {"price_scale_invariant": declared}
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data):
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            return c[[stocks[-1]]].div(c[stocks[0]], axis=0)

    f = F(None, "pair_ratio", str(ds[0].date()), str(ds[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    g = verify_factor_causality(f, seed=42, on_failure="reject")
    validate_causal_gate_evidence(g.to_dict())
    assert g.price_scale_invariant is False and f._causal_gate_price_scale_invariant is False
    assert g.ok is (declared is None)
    if declared:
        assert g.failure_reason == "lookahead_price_scale_invariant_contract_mismatch"


def test_i7_zero_volume_is_not_perturbation_evidence() -> None:
    """B3': all-zero volume leaves values unchanged under 0/k==0 and returns conservative psi=None."""
    ds, stocks = pd.bdate_range("2024-01-02", periods=8), ["000001.XSHE", "000002.XSHE"]
    raw = pd.DataFrame([(s, d, 0.0, 1.0) for s in stocks for d in ds], columns=["code", "date", "volume", "factor"])

    class F(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data): return data.pivot(index="date", columns="code", values="volume")

    f = F(None, "zero_volume", str(ds[0].date()), str(ds[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    g = verify_factor_causality(f, seed=42, on_failure="reject")
    validate_causal_gate_evidence(g.to_dict())
    assert g.ok and g.causal_passed and g.price_scale_invariant is None and f._causal_gate_price_scale_invariant is None


def test_i7_capacity_limit_and_bar_slot_multi_round_scale_rounds() -> None:
    """B1'/B3': >24^3 symbol overflow conservatively yields None; shared multi-round s_map separates Bar/Slot."""
    from backtest_and_analysis.evaluation.causal_gate import _apply_i7_price_volume_scale, _build_i7_scale_rounds, _measure_price_scale_invariant

    over_df = pd.DataFrame({"instrument_id": [f"S{i:05d}" for i in range(24 ** 3 + 1)], "close": 10.0})
    rounds_over, covered = _build_i7_scale_rounds(over_df)
    assert not covered and rounds_over == []
    st, ch = {"diff": None, "nan": 0, "reason": None, "samples": []}, []
    assert _measure_price_scale_invariant(object(), pit_cutoffs=[], scale_frames=(over_df,), eval_pit_pair_fn=lambda _: None, eval_full_scaled_fn=lambda _: over_df, full_out=over_df, state=st, checks=ch, cutoff_label="", rtol=1e-9, atol=1e-12, wide=True) is None

    grid = pd.DataFrame({"instrument_id": [f"B{i:02d}" for i in range(25)], "close": 10.0})
    bars = pd.DataFrame({"instrument_id": [f"B{i:02d}" for i in range(25)], "volume": 100.0})
    rounds, ok = _build_i7_scale_rounds(grid, bars)
    assert ok and len(rounds) == 2
    g_s, g_ok = _apply_i7_price_volume_scale(grid, rounds[1])
    b_s, b_ok = _apply_i7_price_volume_scale(bars, rounds[1])
    assert g_ok and b_ok and (g_s.loc[24, "close"] / g_s.loc[0, "close"]) == 4.0 and (b_s.loc[24, "volume"] / b_s.loc[0, "volume"]) == 0.25


@pytest.mark.parametrize("kind", ["ratio_ma", "return_rank", "non_i7_diff", "tail_only"])
def test_panel_pit_one_pass_and_same_anchor_parity_ce1_ce2_ce4(kind: str) -> None:
    """CE-1/CE-2/CE-4 (I1/I5/I7): one_pass & same_anchor_pit_replay match day-by-day replay with 0 drift."""
    from utils.contracts.factor_contract import FactorContract

    dates = pd.bdate_range("2024-01-02", periods=12)
    stocks = ["000001.XSHE", "000002.XSHE", "000003.XSHE", "000004.XSHE"]
    raw = pd.DataFrame([
        (s, d, (12.0 + si * 3.0 + 0.4 * di + (0.5 if di == 6 and si == 1 else 0.0)) / (fv := 1.0 if di < 4 else (2.0 if (di < 8 or si == 2) else 4.0)), 100.0 * fv, fv)
        for si, s in enumerate(stocks) for di, d in enumerate(dates)
        if not (s == "000004.XSHE" and di < 6) and not (di == 5 and si == 0)
    ], columns=["code", "date", "close", "volume", "factor"])
    calls: list[int] = []

    class _PanelModeFactor(FactorBase):
        FACTOR_CONTRACT = FactorContract(required_fields=("close", "volume"))
        def _get_raw_data_for_factor(self) -> pd.DataFrame: return raw.copy()
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            calls.append(len(data))
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            if kind == "ratio_ma": return c / c.rolling(3, min_periods=1).mean()
            if kind == "return_rank": return c.pct_change(fill_method=None).rank(axis=1, method="average", pct=True)
            if kind == "tail_only": return (c / c.rolling(3, min_periods=1).mean()).tail(1)
            return c - c.rolling(3, min_periods=1).mean()

    ref = _PanelModeFactor(None, f"ref_{kind}", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    ref_out = ref.get_factor_values(force_recalculate=True)
    assert ref.last_performance_metrics["pit_execution_mode"] == "pit_replay" and len(calls) == len(dates)

    gated = _PanelModeFactor(None, f"gated_{kind}", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    gate = verify_factor_causality(gated, n_truncations=2, n_pit_samples=4, seed=42, on_failure="reject")
    assert gate.ok and gate.causal_passed
    calls.clear()
    fast_out = gated.get_factor_values(force_recalculate=True)
    pd.testing.assert_frame_equal(fast_out.sort_index(axis=1), ref_out.sort_index(axis=1), check_exact=False, rtol=1e-12, atol=1e-12)
    exp_mode = "one_pass" if kind in ("ratio_ma", "return_rank") else ("same_anchor_pit_replay" if kind == "non_i7_diff" else "pit_replay")
    assert gated.last_performance_metrics["pit_execution_mode"] == fast_out.attrs["factor_input_fingerprint"]["pit_execution_mode"] == exp_mode
    assert len(calls) == (1 if exp_mode == "one_pass" else (3 if kind == "non_i7_diff" else len(calls))) and (kind != "tail_only" or len(calls) > 3)

    calls.clear()
    gated._causal_gate_passed, gated._causal_gate_price_scale_invariant = False, True
    with pytest.raises(RuntimeError, match="rejected factor"):
        gated.get_factor_values(force_recalculate=True)
    assert len(calls) == 0


def test_factor_contract_dataclass_lying_psi_rejected_ce3() -> None:
    """CE-3 (I7): FactorContract(price_scale_invariant=True) on nominal factor is rejected by Gate v2."""
    from utils.contracts.factor_contract import FactorContract

    dates, stocks = pd.bdate_range("2024-01-02", periods=8), ["000001.XSHE", "000002.XSHE"]
    raw = pd.DataFrame([(s, d, 10.0 + si + 0.2 * di, 1.0) for si, s in enumerate(stocks) for di, d in enumerate(dates)], columns=["code", "date", "close", "factor"])

    class _LyingContractFactor(FactorBase):
        CAUSAL_VECTORIZED = True
        FACTOR_CONTRACT = FactorContract(price_scale_invariant=True, required_fields=("close",))
        def _get_raw_data_for_factor(self) -> pd.DataFrame: return raw.copy()
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame: return data.pivot(index="date", columns="code", values="close").sort_index()

    fac = _LyingContractFactor(None, "lying_dc", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    gate = verify_factor_causality(fac, n_truncations=2, n_pit_samples=4, seed=42, on_failure="reject")
    assert not gate.ok and gate.failure_reason == "lookahead_price_scale_invariant_contract_mismatch" and gate.price_scale_invariant is False
    with pytest.raises(RuntimeError, match="rejected factor"):
        fac.get_factor_values()


@pytest.mark.parametrize("case", ["window", "contract_window", "one_pass", "min_rows_nonempty", "min_rows_empty", "tail"])
def test_pit_gate_route_preserves_legacy_values_and_mode(tmp_path: Path, case: str) -> None:
    """Gate 1 B1-B3 (I5/I7): explicit window, MIN_REQUIRED_ROWS, strict 1-call one_pass, and mode/cache honesty."""
    from utils.contracts.factor_contract import FactorContract

    dates, stocks = pd.bdate_range("2024-01-02", periods=8), ["000001.XSHE", "000002.XSHE"]
    raw = pd.DataFrame([(s, d, 2.0 ** i * (j + 1), 1.0) for i, d in enumerate(dates) for j, s in enumerate(stocks)], columns=["code", "date", "close", "factor"])
    calls: list[int] = []

    class F(FactorBase):
        MIN_REQUIRED_ROWS = 5 if case.startswith("min_rows") else 0
        FACTOR_CONTRACT = FactorContract(lookback_sessions=2, price_scale_invariant=False) if case == "contract_window" else None
        def _get_cache_inputs(self): return {"case": case}
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data):
            calls.append(len(data))
            if case == "min_rows_empty" and len(data) < self.MIN_REQUIRED_ROWS:
                return pd.DataFrame()
            c = data.pivot(index="date", columns="code", values="close")
            out = c / c.expanding().mean()
            return out.tail(1) if case == "tail" else out

    def make(cdir: str | None = None):
        return F(None, "probe", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True, pit_window=(2 if case == "window" else None), cache_dir=cdir)

    cdir = str(tmp_path / f"cache_{case}")
    ref, gated, cached = make(), make(cdir), make(cdir)
    try:
        expected = ref.get_factor_values(force_recalculate=True)
        g = verify_factor_causality(gated, n_truncations=2, n_pit_samples=4, seed=42)
        assert g.ok and g.price_scale_invariant is True
        cached._causal_gate_passed, cached._causal_gate_price_scale_invariant = g.causal_passed, g.price_scale_invariant
        calls.clear()
        actual = gated.get_factor_values(force_recalculate=False)
        pd.testing.assert_frame_equal(actual, expected, rtol=1e-12, atol=1e-12)
        actual_mode = gated.last_performance_metrics["pit_execution_mode"]
        assert actual.attrs["factor_input_fingerprint"]["pit_execution_mode"] == actual_mode
        expected_mode = {"window": "windowed_pit_replay", "contract_window": "windowed_pit_replay", "one_pass": "one_pass", "min_rows_nonempty": "same_anchor_pit_replay", "min_rows_empty": "same_anchor_pit_replay", "tail": "pit_replay"}[case]
        assert actual_mode == expected_mode
        assert (case != "one_pass" or len(calls) == 1) and (not case.startswith("min_rows") or len(calls) == 3)
        assert len(actual) == (6 if case == "min_rows_empty" else len(dates))
        assert ("effective_pit_window" in actual.attrs["factor_input_fingerprint"]) is (expected_mode == "windowed_pit_replay")
        warm = cached.get_factor_values(force_recalculate=False)
        pd.testing.assert_frame_equal(warm, expected, rtol=1e-12, atol=1e-12)
        assert warm.attrs["factor_input_fingerprint"]["pit_execution_mode"] == cached.last_performance_metrics["pit_execution_mode"] == actual_mode
        assert cached.last_performance_metrics["slot_cache_hit"] is (expected_mode in ("windowed_pit_replay", "one_pass"))
    finally:
        ref.close(); gated.close(); cached.close()


@pytest.mark.parametrize("n", [8, 16])
def test_one_pass_mode_is_actual_one_call(n: int) -> None:
    """Gate 1 R2 (CE-1): pit_execution_mode=='one_pass' iff calculate_factor is called strictly once."""
    dates = pd.bdate_range("2024-01-02", periods=n)
    stocks = ["000001.XSHE", "000002.XSHE"]
    calls: list[int] = []
    raw = pd.DataFrame([(s, d, 2.0 ** i * (j + 1), 1.0) for i, d in enumerate(dates) for j, s in enumerate(stocks)], columns=["code", "date", "close", "factor"])

    class F(FactorBase):
        MIN_REQUIRED_ROWS = 100
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data):
            calls.append(len(data))
            c = data.pivot(index="date", columns="code", values="close")
            return c / c.expanding().mean()

    f = F(None, "probe", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True, cache_dir=None)
    try:
        g = verify_factor_causality(f, n_truncations=2, n_pit_samples=4, seed=42)
        assert g.ok and g.price_scale_invariant is True
        calls.clear()
        out = f.get_factor_values(force_recalculate=True)
        mode = f.last_performance_metrics["pit_execution_mode"]
        assert mode == "pit_replay" and out.attrs["factor_input_fingerprint"]["pit_execution_mode"] == mode
        assert mode != "one_pass" or len(calls) == 1
    finally:
        f.close()


_PIV = "data.pivot(index='date', columns='code', values='close').sort_index()"


def _vc(fac: FactorBase, **kw: Any):
    return verify_factor_causality(fac, n_truncations=2, n_pit_samples=4, seed=42, **kw)


def _setup_managed_gate(tmp_path: Path, n_dates: int = 10, n_stocks: int = 2):
    from market_db_samples import declare_market_db
    from utils.db_transactions import import_transaction
    dates, stocks = pd.bdate_range("2024-01-02", periods=n_dates), [f"00000{i + 1}.XSHE" for i in range(n_stocks)]
    db_path = tmp_path / "prices.duckdb"
    rows = [(d.date(), s, (10.0 + si + 0.3 * di) / (fv := 1.0 if di < n_dates // 2 else 2.0), 100.0 * fv, fv)
            for si, s in enumerate(stocks) for di, d in enumerate(dates)]
    with duckdb.connect(str(db_path)) as conn, import_transaction(conn):
        declare_market_db(conn, "cn_equity")
        conn.execute("CREATE TABLE price_data_daily "
                     "(date DATE, stock_code VARCHAR, close DOUBLE, volume DOUBLE, factor DOUBLE)")
        conn.executemany("INSERT INTO price_data_daily VALUES (?, ?, ?, ?, ?)", rows)
    return dates, stocks, db_path, tmp_path / "cache"


def _factor_src(
    calc_body: str = f"        return {_PIV}", *, imports: str = "", extra: str = "", cols: str = "['close']",
) -> str:
    head, body = (f"{imports}\n" if imports else ""), (f"    {extra}\n" if extra else "")
    return (f"{head}import pandas as pd\nfrom utils.factor_base import FactorBase\nclass F(FactorBase):\n"
            f"    CAUSAL_VECTORIZED = True\n{body}    def _get_raw_data_for_factor(self): "
            f"return self._fetch_raw_data({cols}, table_name='price_data')\n"
            f"    def calculate_factor(self, data):\n{calc_body}\n")


def _write_and_load_factor(path: Path, code: str) -> tuple[type[FactorBase], Any]:
    from backtest_and_analysis.factor_loader import FactorLoader
    path.write_text(code, encoding="utf-8")
    cls = FactorLoader.load_factor_class_from_file(str(path))[0]
    return cls, sys.modules[cls.__module__]


def _gate_call(cls: type[FactorBase] | tuple[Path, str], name: str, env: Any, *, end_i: int = -1,
               n_trunc: int = 2, seed: int = 42, use_cache: bool = True, chunk_size: int | None = None,
               close: bool = True, with_db: bool = True, stock_pool: list[str] | None = None, **kw: Any):
    dates, stocks, db_path, cache_dir = env
    if isinstance(cls, tuple):
        cls = _write_and_load_factor(*cls)[0]
    fac = cls(None, name, str(dates[0].date()), str(dates[end_i].date()), stock_pool=stock_pool or stocks,
              cache_dir=(None if cache_dir is None else str(cache_dir)), pit_enabled=kw.pop("pit_enabled", True),
              **({"duckdb_path": str(db_path)} if with_db else {}), **kw)
    try:
        return verify_factor_causality(fac, n_truncations=n_trunc, n_pit_samples=4, seed=seed,
                                       use_cache=use_cache, chunk_size=chunk_size), fac
    finally:
        if close:
            fac.close()


def _track_cold_gates(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    from backtest_and_analysis.evaluation import causal_gate as cg_mod
    runs, orig = [0], cg_mod._snapshot_factor_state
    monkeypatch.setattr(cg_mod, "_snapshot_factor_state", lambda f: (runs.__setitem__(0, runs[0] + 1), orig(f))[1])
    return runs


def _reload_clean(pkg_dir: Path, *mod_names: str) -> None:
    import importlib, shutil
    shutil.rmtree(pkg_dir / "__pycache__", ignore_errors=True)
    importlib.invalidate_caches()
    for mod_name in mod_names:
        importlib.reload(sys.modules[mod_name])


def test_causal_gate_cache_hit_and_source_helper_invalidation_ce1_ce2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CE-1/CE-2/B1 (I1): hits on reload, blocks stale helper/FactorLoader edits, invalidates on reload."""
    cold_runs, env = _track_cold_gates(monkeypatch), _setup_managed_gate(tmp_path)
    cdir, hmod = env[3], f"local_helper_ce2_{abs(hash(str(tmp_path)))}"
    hpy, fpy = tmp_path / f"{hmod}.py", tmp_path / "cached_ratio_factor.py"
    ok_h = "WIN_LEN = 2\ndef compute_sig(c): return c / c.rolling(WIN_LEN, min_periods=1).mean()\n"
    hpy.write_text(ok_h, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    ok_line = f"        return compute_sig({_PIV}) + 0.0 * WIN_LEN"
    body = _factor_src(ok_line, imports=f"from {hmod} import WIN_LEN, compute_sig", cols="['close', 'volume']")
    try:
        g1, _ = _gate_call((fpy, body), "ce12", env)
        g2, f2 = _gate_call((fpy, body), "ce12", env)
        assert g1.ok and g1.price_scale_invariant and f2._causal_gate_price_scale_invariant is True
        assert cold_runs[0] == 1 and len(list((cdir / "causal_gate_v2").glob("*.json"))) == 1
        assert g2.semantic_summary() == g1.semantic_summary()
        hpy.write_text("WIN_LEN = 2\ndef compute_sig(c): return c.shift(-1)\n", encoding="utf-8")
        _gate_call((fpy, body), "ce12", env)
        _reload_clean(tmp_path, hmod)
        g3, _ = _gate_call((fpy, body), "ce12", env)
        assert cold_runs[0] == 3 and not g3.ok and g3.failure_reason == "lookahead_truncation_mismatch"
        hpy.write_text(ok_h, encoding="utf-8")
        _reload_clean(tmp_path, hmod)
        stale_cls, _ = _write_and_load_factor(fpy, body)
        fpy.write_text(body.replace(ok_line, f"        return {_PIV}.shift(-1)"), encoding="utf-8")
        assert _gate_call(stale_cls, "ce12", env)[0].ok and cold_runs[0] == 4
        g4, _ = _gate_call((fpy, fpy.read_text(encoding="utf-8")), "ce12", env)
        assert cold_runs[0] == 5 and not g4.ok and g4.failure_reason == "lookahead_truncation_mismatch"
    finally:
        sys.modules.pop(hmod, None)


def test_causal_gate_cache_stale_class_constant_b1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """B1 (I1): stale loaded class with old class constant LEAD=0 must not pollute LEAD=1 cache key."""
    _track_cold_gates(monkeypatch)
    env = _setup_managed_gate(tmp_path)
    p, body = tmp_path / "cc.py", _factor_src(f"        return {_PIV}.shift(-self.LEAD)", extra="LEAD = 0")
    old, _ = _write_and_load_factor(p, body)
    assert _gate_call(old, "cc", env)[0].ok
    new, _ = _write_and_load_factor(p, body.replace("LEAD = 0", "LEAD = 1"))
    assert _gate_call(old, "cc", env)[0].ok and len(list((env[3] / "causal_gate_v2").glob("*.json"))) == 1
    cold, warm = _gate_call(new, "cc", env, use_cache=False)[0], _gate_call(new, "cc", env)[0]
    assert not cold.ok and not warm.ok and warm.semantic_summary() == cold.semantic_summary()


@pytest.mark.parametrize("variant", ["default_arg", "closure", "dict_cfg", "wrapper_outer", "numba_py_func"])
def test_causal_gate_cache_live_callable_and_helper_variants_b1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str,
) -> None:
    """B1 (I1): default args, closures, dict globals, @wraps wrappers, and Numba py_func dispatchers."""
    cold_runs, env = _track_cold_gates(monkeypatch), _setup_managed_gate(tmp_path)
    hp, fp, hmod = tmp_path / f"b1_{variant}_{abs(hash(str(tmp_path)))}.py", tmp_path / "hf.py", ""
    hmod = hp.stem
    base_helper = (
        "import functools\nCFG = {'lead': 0}\n_CLOS = (lambda n: lambda c: c.shift(-n) if n else c)(0)\n"
        "class _NB:\n    def __init__(self, f): self.py_func, self.targetoptions = f, {'nopython': True}\n"
        "def _dec(fn):\n    @functools.wraps(fn)\n    def _in(*a, **kw): return fn(*a, **kw)\n    return _in\n"
        "@_dec\ndef sig_def(c, lead=0): return c.shift(-lead) if lead else c\n"
        "def _kern(c): return c\nJIT = _NB(_kern)\n"
        "def sig_all(c): return _CLOS(sig_def(JIT.py_func(c))) if CFG['lead'] == 0 else c.shift(-CFG['lead'])\n")
    hp.write_text(base_helper, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    fbody = _factor_src(f"        return sig_all({_PIV})", imports=f"from {hmod} import sig_all")
    repls = {"default_arg": ("lead=0):", "lead=1):"), "closure": ("(0)", "(1)"),
             "dict_cfg": ("{'lead': 0}", "{'lead': 1}"),
             "wrapper_outer": ("return fn(*a, **kw)", "return fn(*a, **kw).shift(-1)"),
             "numba_py_func": ("def _kern(c): return c", "def _kern(c): return c.shift(-1)")}
    try:
        assert _gate_call((fp, fbody), "hf", env)[0].ok and cold_runs[0] == 1
        hp.write_text(base_helper.replace(*repls[variant]), encoding="utf-8")
        _gate_call((fp, fbody), "hf", env)
        _reload_clean(tmp_path, hmod)
        assert not _gate_call((fp, fbody), "hf", env)[0].ok and cold_runs[0] == 3
    finally:
        sys.modules.pop(hmod, None)


@pytest.mark.parametrize("mutation", [
    "end_date", "stock_pool", "duckdb_row", "seed", "pit_enabled",
    "factor_contract", "instance_attr", "instance_attr_slots", "n_truncations",
])
def test_causal_gate_cache_contract_and_data_invalidation_ce3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str,
) -> None:
    """CE-3/B2 (I1): contract, pool, date, DB row, seed, PIT, and regular/__slots__ attr mutations miss."""
    from utils.contracts.factor_contract import FactorContract
    from utils.db_transactions import import_transaction
    cold_runs, env = _track_cold_gates(monkeypatch), _setup_managed_gate(tmp_path, n_stocks=3)
    stocks, db_path = env[1], env[2]
    sdecl = "__slots__ = ('win',)\n    " if mutation == "instance_attr_slots" else ""
    extra = (f"{sdecl}FACTOR_CONTRACT = FactorContract(lookback_sessions=3)\n    def __init__(self, *a, win=2, **kw):\n"
             "        super().__init__(*a, **kw)\n        self.win = win")
    cls, _ = _write_and_load_factor(tmp_path / "contract_factor.py", _factor_src(
        f"        c = {_PIV}\n        return c / c.rolling(self.win, min_periods=1).mean()",
        imports="from utils.contracts.factor_contract import FactorContract", extra=extra))
    assert _gate_call(cls, "ce3", env, stock_pool=stocks[:2], end_i=-2)[0].ok and cold_runs[0] == 1
    if mutation == "duckdb_row":
        with duckdb.connect(str(db_path)) as conn, import_transaction(conn):
            conn.execute("UPDATE price_data_daily SET close = close * 1.1 WHERE stock_code = '000001.XSHE'")
    elif mutation == "factor_contract":
        cls.FACTOR_CONTRACT = FactorContract(lookback_sessions=4)
    kw = {"end_i": -1 if mutation == "end_date" else -2, "n_trunc": 3 if mutation == "n_truncations" else 2,
          "seed": 99 if mutation == "seed" else 42, **({"pit_enabled": False} if mutation == "pit_enabled" else {}),
          **({"win": 3} if mutation in ("instance_attr", "instance_attr_slots") else {}),
          "stock_pool": stocks if mutation == "stock_pool" else stocks[:2]}
    assert _gate_call(cls, "ce3", env, **kw)[0].ok and cold_runs[0] == 2


@pytest.mark.parametrize("case", [
    "no_cache_dir", "use_cache_false", "dynamic_exec", "no_db_revision",
    "unserializable_attr", "corrupt_json", "legacy_v1_payload",
])
def test_causal_gate_cache_fail_closed_skip_and_corruption_ce4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    """CE-4 (I1): missing revision/source, unserializable attrs, or corrupt/v1 cache files fail closed."""
    cold_runs, env = _track_cold_gates(monkeypatch), _setup_managed_gate(tmp_path, n_dates=8)
    dates, stocks, db_path, cache_dir = env
    body = _factor_src()
    cls, _ = _write_and_load_factor(tmp_path / "fc_factor.py", body)
    if case == "dynamic_exec":
        ns: dict[str, object] = {"FactorBase": FactorBase, "pd": pd}
        exec(body.replace("import pandas as pd\nfrom utils.factor_base import FactorBase\n", ""), ns)
        assert _gate_call(ns["F"], "exec", env)[0].ok and not (cache_dir / "causal_gate_v2").exists()
        return
    if case == "no_db_revision":
        cols = ["code", "date", "close", "factor"]
        rows = [(s, d, 10.0 + i + j, 1.0) for j, s in enumerate(stocks) for i, d in enumerate(dates)]
        mem = type("_M", (cls,), {"_get_raw_data_for_factor": lambda s: pd.DataFrame(rows, columns=cols)})
        assert _gate_call(mem, "mem", env, with_db=False, data_bindings={})[0].ok
    elif case in ("corrupt_json", "legacy_v1_payload"):
        assert _gate_call(cls, "fc", env)[0].ok and cold_runs[0] == 1
        target = next((cache_dir / "causal_gate_v2").glob("*.json"))
        old_pl = json.loads(target.read_text(encoding="utf-8"))
        v1 = {**old_pl, "gate_result": {**old_pl["gate_result"], "schema_version": "causal_fast_path_gate.v1"}}
        target.write_text("{bad" if case == "corrupt_json" else json.dumps(v1), encoding="utf-8")
        assert _gate_call(cls, "fc", env)[0].ok and cold_runs[0] == 2
        return
    else:
        fac = cls(None, "fc", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, duckdb_path=str(db_path),
                  cache_dir=(None if case == "no_cache_dir" else str(cache_dir)), pit_enabled=True)
        if case == "unserializable_attr":
            fac.custom_closure = lambda x: x
        assert _vc(fac, use_cache=(case != "use_cache_false")).ok
        fac.close()
    assert not (cache_dir / "causal_gate_v2").exists()


def test_causal_gate_cache_unversioned_memory_catalog_b3(tmp_path: Path) -> None:
    """B3 (I1): attached managed aux DB must not mask an unversioned :memory: main catalog."""
    from market_db_samples import declare_market_db
    dates, stocks, aux, _ = _setup_managed_gate(tmp_path)
    src = _factor_src(f"        c = {_PIV}\n        return c.shift(-1) if c.iloc[0, 0] > 20 else c")
    cls, _ = _write_and_load_factor(tmp_path / "mem_f.py", src)
    with duckdb.connect(":memory:") as conn:
        declare_market_db(conn, "cn_equity")
        conn.execute("CREATE TABLE price_data_daily(date DATE, stock_code VARCHAR, close DOUBLE, factor DOUBLE)")
        rows = [(d.date(), s, 10 + i + j, 1.0) for j, s in enumerate(stocks) for i, d in enumerate(dates)]
        conn.executemany("INSERT INTO price_data_daily VALUES (?,?,?,?)", rows)
        conn.execute(f"ATTACH '{aux}' AS auxiliary")
        for bad in (False, True):
            if bad:
                conn.execute("UPDATE price_data_daily SET close = close + 100")
            fac = cls(conn, "b3", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks,
                      cache_dir=str(tmp_path / "c"), pit_enabled=False)
            assert _vc(fac).ok is (not bad) and not fac.close()
        assert not list((tmp_path / "c" / "causal_gate_v2").glob("*.json"))


@pytest.mark.parametrize("corrupt_field", [None, "price_scale_invariant", "verified_prepared_chunk_sizes"])
def test_causal_gate_cache_hit_preserves_one_pass_chunk_spec_and_fallback_ce5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corrupt_field: str | None,
) -> None:
    """CE-5/B4 (I5): hit preserves psi/chunks/fallback; missing any recovery field invalidates fail-closed."""
    cold_runs, env = _track_cold_gates(monkeypatch), _setup_managed_gate(tmp_path, n_stocks=4)
    cache_dir = env[3]
    extra = (
        "def _prep(self, d):\n        o = d.sort_values(['code', 'date'])\n        return o[['date', 'code']].assign("
        "sig=o.groupby('code', sort=False)['close'].pct_change(fill_method=None))\n"
        "    def _calc(self, p): return p.pivot(index='date', columns='code', values='sig').sort_index()\n"
        "    def _get_prepared_stock_chunk_spec(self): return (self._prep, self._calc, 'ce5_chunk', 0)")
    cls, _ = _write_and_load_factor(
        tmp_path / "chunk_one_pass_factor.py",
        _factor_src(f"        return {_PIV}.pct_change(fill_method=None)", extra=extra, cols="['close', 'volume']"))
    g1, f1 = _gate_call(cls, "ce5", env, chunk_size=1, close=False)
    assert g1.ok and g1.price_scale_invariant is True and cold_runs[0] == 1
    assert f1._verified_prepared_chunk_sizes == frozenset({1, 2})
    cold_vals = f1.get_factor_values(force_recalculate=True)
    f1.close()
    if corrupt_field is not None:
        t = next((cache_dir / "causal_gate_v2").glob("*.json"))
        pl = json.loads(t.read_text(encoding="utf-8"))
        del (pl["gate_result"] if corrupt_field == "price_scale_invariant" else pl)[corrupt_field]
        t.write_text(json.dumps(pl), encoding="utf-8")
    g2, f2 = _gate_call(cls, "ce5", env, chunk_size=1, close=False)
    assert cold_runs[0] == (1 if corrupt_field is None else 2) and g2.semantic_summary() == g1.semantic_summary()
    assert f2._causal_gate_passed and f2._causal_gate_price_scale_invariant
    assert f2._verified_prepared_chunk_sizes == frozenset({1, 2})
    calls, orig = [0], f2.calculate_factor
    f2.calculate_factor = lambda d: (calls.__setitem__(0, calls[0] + 1) or orig(d))
    warm_vals = f2.get_factor_values(force_recalculate=True)
    assert calls[0] == 1 and f2.last_performance_metrics["pit_execution_mode"] == "one_pass"
    pd.testing.assert_frame_equal(warm_vals, cold_vals)
    pd.testing.assert_frame_equal(
        f2.get_factor_values_unfiltered_chunked(1).sort_index(axis=1), cold_vals.sort_index(axis=1))
    assert f2.last_performance_metrics["stock_chunk_mode"] == "ce5_chunk"
    f2.get_factor_values_unfiltered_chunked(3)
    assert f2.last_performance_metrics["stock_chunk_mode"] == "fallback_full"
    f2.close()
    if corrupt_field is not None:
        return
    slot, bgs = _build_dense_declarative_slot(tmp_path / "bar_slot")[0], []
    bar_cls, _ = _write_and_load_factor(tmp_path / "bar_bad.py", _factor_src(
        "        o = data.sort_values(['instrument_id', 'timestamp_utc'])\n"
        "        return o[['timestamp_utc', 'instrument_id']].assign("
        "factor_value=o.groupby('instrument_id', sort=False)['close'].shift(-1).reindex(data.index))"))
    bkw = {"stock_pool": ["BTC-USD", "ETH-USD"], "slot": slot, "data_frequency": "60min",
           "analysis_mode": "time_series", "cache_dir": str(cache_dir)}
    for _ in (0, 1):
        bf = bar_cls(None, "bfb", "2026-01-05", "2026-01-06", **bkw)
        bg = _vc(bf, on_failure="fallback")
        assert bg.ok and bg.status == "failed_fallback" and bf.slot_execution_mode == "pit_replay"
        assert not bf._causal_gate_passed and cold_runs[0] == 2
        bgs.append(bg)
        bf.close()
    assert bgs[1].semantic_summary() == bgs[0].semantic_summary()


def test_causal_gate_cache_helper_inherited_behavior_b1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """B1 (I1): helper class base-list change Pick(Safe) -> Pick(Leak) must miss/reject after reload."""
    env, hmod = _setup_managed_gate(tmp_path), f"b1_base_{abs(hash(str(tmp_path)))}"
    hp, fp = tmp_path / f"{hmod}.py", tmp_path / "inherit_factor.py"
    src = ("class Safe:\n    @staticmethod\n    def f(c): return c\nclass Leak:\n    @staticmethod\n"
           "    def f(c): return c.shift(-1)\nclass Pick(Safe): pass\n")
    hp.write_text(src, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    body = _factor_src(f"        return h.Pick.f({_PIV})", imports=f"import {hmod} as h")
    try:
        assert _gate_call((fp, body), "inherit", env)[0].ok
        hp.write_text(src.replace("Pick(Safe)", "Pick(Leak)"), encoding="utf-8")
        assert _gate_call((fp, body), "inherit", env)[0].ok
        _reload_clean(tmp_path, hmod)
        w, c = _gate_call((fp, body), "inherit", env)[0], _gate_call((fp, body), "inherit", env, use_cache=False)[0]
        assert not c.ok and not w.ok and w.semantic_summary() == c.semantic_summary()
    finally:
        sys.modules.pop(hmod, None)


@pytest.mark.parametrize("case", ["itemgetter", "wrapped_obj", "two_hop_inherit"])
def test_causal_gate_cache_stateful_callable_and_two_hop_helper_b1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    """B1 (I1): stateful callables fail-closed; cross-module two-hop base change invalidates."""
    env, s = _setup_managed_gate(tmp_path), f"{case}_{abs(hash(str(tmp_path)))}"
    monkeypatch.syspath_prepend(str(tmp_path))
    h1n, h2n = f"b1_h1_{s}", f"b1_h2_{s}"
    h1p, h2p, fp = tmp_path / f"{h1n}.py", tmp_path / f"{h2n}.py", tmp_path / "f2hop.py"
    try:
        if case != "two_hop_inherit":
            h1p.write_text(
                "import operator\nPICK = operator.itemgetter(0)\n" if case == "itemgetter"
                else "class _W:\n    __wrapped__ = staticmethod(lambda c: c)\n    def __call__(self, c): return c\n"
                     "PICK = _W()\n",
                encoding="utf-8")
            assert _gate_call((fp, _factor_src(imports=f"import {h1n}")), "fc_call", env)[0].ok
            assert not (env[3] / "causal_gate_v2").exists()
            return
        h2_src = "K = 0\nclass Safe:\n    @classmethod\n    def f(cls, c): return c.shift(-K) if K else c\n"
        h2p.write_text(h2_src, encoding="utf-8")
        h1p.write_text(f"import {h2n} as b\nclass Pick(b.Safe): pass\n", encoding="utf-8")
        body = _factor_src(f"        return h.Pick.f({_PIV})", imports=f"import {h1n} as h")
        assert _gate_call((fp, body), "hop2", env)[0].ok
        h2p.write_text(h2_src.replace("K = 0", "K = 1"), encoding="utf-8")
        assert _gate_call((fp, body), "hop2", env)[0].ok
        _reload_clean(tmp_path, h2n, h1n)
        w, c = _gate_call((fp, body), "hop2", env)[0], _gate_call((fp, body), "hop2", env, use_cache=False)[0]
        assert not c.ok and not w.ok and w.semantic_summary() == c.semantic_summary()
    finally:
        for n in (h1n, h2n):
            sys.modules.pop(n, None)


@pytest.mark.parametrize("case", ["one_pass_rolling", "windowed_expanding", "override_contract", "opt_out_false"])
def test_factor_contract_window_one_pass_priority_and_opt_out_r1_ce1_ce2_ce5(case: str) -> None:
    """(Option A): FactorContract.lookback_sessions vs explicit pit_window & price_scale_invariant=False opt-out."""
    from utils.contracts.factor_contract import FactorContract

    dates, stocks = pd.bdate_range("2024-01-02", periods=25), ["000001.XSHE", "000002.XSHE"]
    raw = pd.DataFrame([
        (s, d, (20.0 + si + 0.3 * di) / (2.0 if di >= 12 else 1.0), 100.0 * (2.0 if di >= 12 else 1.0), 2.0 if di >= 12 else 1.0)
        for si, s in enumerate(stocks) for di, d in enumerate(dates)
    ], columns=["code", "date", "close", "volume", "factor"])
    calls: list[int] = []

    class _ContractRouteFactor(FactorBase):
        FACTOR_CONTRACT = (
            FactorContract(lookback_sessions=5, price_scale_invariant=True)
            if case in ("one_pass_rolling", "windowed_expanding")
            else (FactorContract(price_scale_invariant=False) if case == "opt_out_false" else None)
        )
        pit_window = 5 if case == "windowed_expanding" else None
        if case == "override_contract":
            def get_factor_contract(self): return FactorContract(lookback_sessions=5, price_scale_invariant=True)
        def _get_raw_data_for_factor(self): return raw.loc[raw["code"].isin(self.all_stocks)].copy()
        def _prep(self, d): return d.copy()
        def _calc(self, d):
            calls.append(len(d))
            c = d.pivot(index="date", columns="code", values="close").sort_index()
            return (c / c.expanding().mean()) if case == "windowed_expanding" else (c / c.rolling(5, min_periods=1).mean())
        if case == "windowed_expanding":
            def _get_prepared_stock_chunk_spec(self): return (self._prep, self._calc, "r1_ce2", 0)
        def calculate_factor(self, data): return self._calc(data)

    fac = _ContractRouteFactor(None, f"r1_{case}", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True, pit_window=(5 if case == "windowed_expanding" else None))
    ref = _ContractRouteFactor(None, f"ref_{case}", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True, pit_window=(5 if case == "windowed_expanding" else None))
    g = verify_factor_causality(fac, n_truncations=2, n_pit_samples=5, seed=42)
    validate_causal_gate_evidence(g.to_dict())
    assert g.ok and g.price_scale_invariant is True
    ref_out = ref.get_factor_values_unfiltered(force_recalculate=True)
    calls.clear()
    out = fac.get_factor_values_unfiltered(force_recalculate=True)
    pd.testing.assert_frame_equal(out, ref_out, rtol=1e-12, atol=1e-12)
    mode = fac.last_performance_metrics["pit_execution_mode"]
    if case in ("one_pass_rolling", "override_contract"):
        assert mode == "one_pass" and len(calls) == 1
    elif case == "windowed_expanding":
        assert mode == "windowed_pit_replay" and fac.last_performance_metrics["effective_pit_window"] == 5
        pd.testing.assert_frame_equal(fac.get_factor_values_unfiltered_chunked(1).sort_index(axis=1), out.sort_index(axis=1), rtol=1e-12, atol=1e-12)
    else:
        assert mode == "same_anchor_pit_replay"


@pytest.mark.parametrize("declared_psi", [None, True])
def test_i7_multi_split_and_bidirectional_scale_catches_threshold_r1_ce6(declared_psi: bool | None) -> None:
    """R1-CE6 (CB-4): catch single-stock 3-segment nominal threshold under default and lying psi=True."""
    from utils.contracts.factor_contract import FactorContract

    dates = pd.bdate_range("2024-01-02", periods=60)
    raw = pd.DataFrame([
        ("000001.XSHE", d, 100.0 / (fv := 10.0 if di < 20 else (2.0 if di < 40 else 1.0)), 100.0 * fv, fv)
        for di, d in enumerate(dates)
    ], columns=["code", "date", "close", "volume", "factor"])

    class _Thresh(FactorBase):
        FACTOR_CONTRACT = FactorContract(price_scale_invariant=declared_psi) if declared_psi is not None else None
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data):
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            return (c >= 20.0).astype(float)

    f = _Thresh(None, "ce6", str(dates[0].date()), str(dates[-1].date()), stock_pool=["000001.XSHE"], data_bindings={}, pit_enabled=True)
    g = verify_factor_causality(f, n_truncations=2, n_pit_samples=5, seed=42)
    validate_causal_gate_evidence(g.to_dict())
    assert g.price_scale_invariant is False
    if declared_psi is None:
        assert g.ok and f.get_factor_values_unfiltered(force_recalculate=True).equals(
            _Thresh(None, "ce6_r", str(dates[0].date()), str(dates[-1].date()), stock_pool=["000001.XSHE"], data_bindings={}, pit_enabled=True).get_factor_values_unfiltered(force_recalculate=True)
        )
        assert f.last_performance_metrics["pit_execution_mode"] == "same_anchor_pit_replay"
    else:
        assert not g.ok and g.failure_reason == "lookahead_price_scale_invariant_contract_mismatch"


@pytest.mark.parametrize("factor_val", [2.0, 1.0])
def test_month_end_boundary_priority_catches_periodic_cheat_r1_ce7_and_n2(factor_val: float) -> None:
    """R1-CE7 (CB-5) & N2 (R1-CE8): O(1) month-end priority catches pit_as_of.is_month_end; _finish clears stale attrs."""
    from types import SimpleNamespace
    from utils.contracts.factor_contract import FactorContract

    dates, stocks = pd.bdate_range("2024-01-02", periods=90), ["000001.XSHE", "000002.XSHE"]
    raw = pd.DataFrame([(s, d, 10.0 + si + 0.1 * di, 100.0, factor_val) for si, s in enumerate(stocks) for di, d in enumerate(dates)],
                       columns=["code", "date", "close", "volume", "factor"])
    calls = [0]

    class _MonthEndCheat(FactorBase):
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data):
            calls[0] += 1
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            as_of = data.attrs.get("pit_as_of")
            if as_of is not None and pd.Timestamp(as_of).is_month_end:
                return c * data.pivot(index="date", columns="code", values="factor").sort_index()
            return c

    cheat = _MonthEndCheat(None, f"me_{factor_val}", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    g = verify_factor_causality(cheat, n_truncations=2, n_pit_samples=4, seed=42)
    validate_causal_gate_evidence(g.to_dict())
    assert not g.ok and calls[0] <= 20

    class _CleanRolling(FactorBase):
        FACTOR_CONTRACT = FactorContract(lookback_sessions=5, price_scale_invariant=True)
        def _get_raw_data_for_factor(self): return raw.iloc[:50].copy()
        def calculate_factor(self, data):
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            return c / c.rolling(5, min_periods=1).mean()

    inst = _CleanRolling(None, "n2", str(dates[0].date()), str(dates[24].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    assert verify_factor_causality(inst, n_truncations=2, n_pit_samples=4, seed=42).ok
    assert inst._causal_gate_passed is True and inst._causal_gate_price_scale_invariant is True
    assert not hasattr(inst, "_causal_gate_one_pass_window_equivalent")
    inst.slot = SimpleNamespace(bar_feed=SimpleNamespace(has_historical_revision=False), universe=SimpleNamespace(has_historical_revision=False), adjustment_policy=None)
    g_skip = verify_factor_causality(inst, requested_mode="pit_replay")
    assert g_skip.status == "skipped_pit_replay"
    for attr in ("_causal_gate_passed", "_causal_gate_price_scale_invariant"):
        assert getattr(inst, attr, None) is None


@pytest.mark.parametrize("gap_mode", ["drop_rows", "nan_close"])
def test_window_one_pass_preserves_suspension_reentry(gap_mode: str) -> None:
    """(I4): explicit pit_window=5 enforces windowed_pit_replay on suspension re-entry."""
    from utils.contracts.factor_contract import FactorContract
    ds, ss = pd.bdate_range("2024-01-02", periods=60), ["000001.XSHE", "000002.XSHE"]
    raw = pd.DataFrame(
        [(s, d, 10 + i + 0.3 * j, 100.0, 1.0) for i, s in enumerate(ss) for j, d in enumerate(ds) if gap_mode == "nan_close" or not (i == 1 and 5 <= j <= 9)],
        columns=["code", "date", "close", "volume", "factor"],
    )
    if gap_mode == "nan_close":
        raw.loc[(raw.code == ss[1]) & raw.date.isin(ds[5:10]), "close"] = float("nan")
    class _F(FactorBase):
        FACTOR_CONTRACT = FactorContract(lookback_sessions=5, price_scale_invariant=True)
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, d):
            d = (d.dropna(subset=["close"]) if gap_mode == "nan_close" else d).sort_values(["code", "date"]).copy()
            d["v"] = d.close / d.groupby("code").close.transform(lambda x: x.rolling(5, min_periods=1).mean())
            return d.pivot(index="date", columns="code", values="v")
    make = lambda n: _F(None, n, str(ds[0].date()), str(ds[-1].date()), stock_pool=ss, data_bindings={}, pit_enabled=True, pit_window=5)
    ref = make("ref").get_factor_values_unfiltered(force_recalculate=True)
    f = make("gate")
    g = verify_factor_causality(f, n_truncations=2, n_pit_samples=5, seed=42)
    validate_causal_gate_evidence(g.to_dict())
    assert g.ok and g.price_scale_invariant is True
    pd.testing.assert_frame_equal(f.get_factor_values_unfiltered(force_recalculate=True), ref, rtol=1e-12, atol=1e-12)
    assert f.last_performance_metrics["pit_execution_mode"] == "windowed_pit_replay"


def test_split_signatures_preserve_duplicate_row_labels() -> None:
    """R2-B2: unique business keys with duplicate RangeIndex labels do not crash signature checks."""
    from utils.contracts.factor_contract import FactorContract
    ds, ss = pd.bdate_range("2024-01-02", periods=25), ["000001.XSHE", "000002.XSHE"]
    raw = pd.concat([
        pd.DataFrame([(s, d, (20 + i + 0.3 * j) / (2 if j >= 12 else 1), 100.0, 2.0 if j >= 12 else 1.0) for j, d in enumerate(ds)], columns=["code", "date", "close", "volume", "factor"])
        for i, s in enumerate(ss)
    ])
    assert not raw.index.is_unique and not raw.duplicated(["code", "date"]).any()
    class _F(FactorBase):
        FACTOR_CONTRACT = FactorContract(lookback_sessions=5, price_scale_invariant=True)
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, d):
            c = d.pivot(index="date", columns="code", values="close")
            return c / c.rolling(5, min_periods=1).mean()
    g = verify_factor_causality(_F(None, "dup", str(ds[0].date()), str(ds[-1].date()), stock_pool=ss, data_bindings={}, pit_enabled=True), n_truncations=2, n_pit_samples=5, seed=42)
    validate_causal_gate_evidence(g.to_dict())
    assert g.ok and g.price_scale_invariant is True


@pytest.mark.parametrize("n", [24, 25, 289, 5000, 24 ** 3])
def test_i7_bounded_bidirectional_codes(n: int) -> None:
    """R2-B3: <=13,824 symbols get unique bidirectional I7 scale codes within 2-3 rounds."""
    from backtest_and_analysis.evaluation.causal_gate import _build_i7_scale_rounds
    ss = [f"S{i:05d}" for i in range(n)]
    rounds, ok = _build_i7_scale_rounds(pd.DataFrame({"code": ss, "close": 10.0}))
    assert ok and 2 <= len(rounds) <= 3
    codes = [tuple(r[s] for r in rounds) for s in ss]
    assert len(set(codes)) == n and all(min(c) < 1 < max(c) for c in codes)


def test_gate_cache_invalidates_on_transitive_infra_helper_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R1-CE9/CE10 (CB-2): transitive infra AST closure catches indirect edits and BarSchedule deps."""
    from backtest_and_analysis.evaluation import causal_gate_cache as cgc

    cold, env = _track_cold_gates(monkeypatch), _setup_managed_gate(tmp_path)
    infra = tmp_path / "rvinfra"
    infra.mkdir()
    (infra / "__init__.py").write_text("", encoding="utf-8")
    real = cgc._is_repo_infra_file
    monkeypatch.setattr(cgc, "_is_repo_infra_file", lambda p: real(p) or p.is_relative_to(infra.resolve()))
    (infra / "b.py").write_text("def core(c): return c / c.rolling(3, min_periods=1).mean()\n", encoding="utf-8")
    (infra / "a.py").write_text(
        "import threading\nfrom rvinfra.b import core\n_LOCK = threading.RLock()\ndef feat(c): return core(c)\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    body = _factor_src(
        f"        _ = BarSchedule\n        return feat({_PIV})",
        imports="from rvinfra.a import feat\nfrom utils.time_axis.schedule import BarSchedule",
        cols="['close', 'volume']",
    )
    fpy = tmp_path / "rv_factor.py"
    try:
        g1, f1 = _gate_call((fpy, body), "rv", env, close=False)
        try:
            assert g1.ok and cold[0] == 1
            sources, _ = cgc._collect_factor_sources(f1)
            assert "utils/time_axis/frequency.py" in sources["helpers"]
            assert "utils/session_calendar.py" in sources["helpers"]
            assert "utils/data_revision.py" in sources["core"]["repo_infra_closure"]
        finally:
            f1.close()
        g_warm, _ = _gate_call((fpy, body), "rv", env)
        assert g_warm.ok and cold[0] == 1
        (infra / "b.py").write_text("def core(c): return c.shift(-1)\n", encoding="utf-8")
        _reload_clean(infra, "rvinfra.b", "rvinfra.a")
        g2, _ = _gate_call((fpy, body), "rv", env)
        assert cold[0] == 2 and not g2.ok and g2.failure_reason == "lookahead_truncation_mismatch"
    finally:
        for m in ("rvinfra", "rvinfra.a", "rvinfra.b"):
            sys.modules.pop(m, None)


@pytest.mark.parametrize("mode", ["db_and_unmanaged_parquet", "pure_parquet_with_source_revision"])
def test_causal_gate_cache_rejects_unmanaged_parquet_even_with_db_conn(tmp_path: Path, mode: str) -> None:
    """R1-CE11 (CB-3): unmanaged parquet never reuses gate cache via conn/source_revision fallback."""
    from backtest_and_analysis.evaluation.causal_gate_cache import build_causal_gate_cache_key
    from backtest_and_analysis.factor_loader import FactorLoader
    from utils.data_revision import advance_revision

    dates, stocks = pd.bdate_range("2024-01-02", periods=8), ["000001.XSHE", "000002.XSHE"]
    raw = pd.DataFrame(
        [(s, d, 20.0 + si + 0.3 * di, 100.0, 1.0) for si, s in enumerate(stocks) for di, d in enumerate(dates)],
        columns=["code", "date", "close", "volume", "factor"],
    )
    db_path, pq_dir, cdir = tmp_path / "m.duckdb", tmp_path / "unmanaged_pq", tmp_path / "cache"
    pq_dir.mkdir()
    raw.to_parquet(pq_dir / "prices.parquet")
    fpy = tmp_path / "pq_f.py"
    fpy.write_text(
        "import pandas as pd\nfrom utils.factor_base import FactorBase\nclass PqF(FactorBase):\n"
        "    CAUSAL_VECTORIZED = True\n"
        "    def _get_raw_data_for_factor(self): return pd.read_parquet(self.parquet_dir + '/prices.parquet')\n"
        "    def calculate_factor(self, d):\n        c = d.pivot(index='date', columns='code', values='close').sort_index()\n"
        "        return c / c.rolling(3, min_periods=1).mean()\n",
        encoding="utf-8",
    )
    cls = FactorLoader.load_factor_class_from_file(str(fpy))[0]
    key_kw = dict(
        schema_version="causal_fast_path_gate.v2", requested_mode="auto", candidate_mode="vectorized",
        n_truncations=2, n_pit_samples=4, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
        chunk_size=None, has_pit_fallback=False, has_rev=True, rev_reason="test",
    )
    if mode == "db_and_unmanaged_parquet":
        with duckdb.connect(str(db_path)) as c:
            c.execute("CREATE TABLE price_data AS SELECT * FROM raw")
            advance_revision(c)
        with duckdb.connect(str(db_path), read_only=True) as ro:
            fac = cls(
                ro, "pq", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, cache_dir=str(cdir),
                duckdb_path=str(db_path), parquet_dir=str(pq_dir), source_policy="duckdb_then_parquet_on_empty",
                data_bindings={}, pit_enabled=True,
            )
            try:
                assert fac._duckdb_adapter.cache_revision() is None
                assert build_causal_gate_cache_key(fac, **key_kw) is None
                assert _vc(fac).ok and not (cdir / "causal_gate_v2").exists()
            finally:
                fac.close()
    else:
        fac = cls(
            None, "pq_rev", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, cache_dir=str(cdir),
            parquet_dir=str(pq_dir), source_revision="v1", data_bindings={}, pit_enabled=True,
        )
        try:
            assert fac._duckdb_adapter.cache_revision() is None
            assert build_causal_gate_cache_key(fac, **key_kw) is None
            assert _vc(fac).ok and not (cdir / "causal_gate_v2").exists()
        finally:
            fac.close()


@pytest.mark.parametrize("kind", ["rolling", "rolling_override", "expanding_one_pass", "expanding_pit_window"])
def test_causal_gate_cache_preserves_deterministic_routing_r1_ce12(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str,
) -> None:
    """(Option A / I5): cold/warm gate cache hit preserves deterministic one_pass vs pit_window routing."""
    cold, env = _track_cold_gates(monkeypatch), _setup_managed_gate(tmp_path, n_dates=25)
    cdir = env[3]
    is_exp = kind.startswith("expanding")
    is_win = kind == "expanding_pit_window"
    extra = (
        "def get_factor_contract(self): return FactorContract(lookback_sessions=5, price_scale_invariant=True)"
        if kind == "rolling_override"
        else "FACTOR_CONTRACT = FactorContract(lookback_sessions=5, price_scale_invariant=True)"
    )
    expr = f"c / c.{'expanding()' if is_exp else 'rolling(5, min_periods=1)'}.mean()"
    body = _factor_src(
        f"        c = {_PIV}\n        return {expr}",
        imports="from utils.contracts.factor_contract import FactorContract",
        extra=extra, cols="['close', 'volume']",
    )
    fpy = tmp_path / f"win_{kind}.py"
    kw = {"pit_window": 5} if is_win else {}
    g1, f1 = _gate_call((fpy, body), f"ce12_{kind}", env, close=False, **kw)
    f1.close()
    g2, f2 = _gate_call((fpy, body), f"ce12_{kind}", env, close=False, **kw)
    try:
        assert cold[0] == 1 and g1.semantic_summary() == g2.semantic_summary()
        assert not hasattr(f2, "_causal_gate_one_pass_window_equivalent")
        calls, orig = [0], f2.calculate_factor
        f2.calculate_factor = lambda d: (calls.__setitem__(0, calls[0] + 1) or orig(d))
        f2.get_factor_values_unfiltered(force_recalculate=True)
        mode = f2.last_performance_metrics["pit_execution_mode"]
        if is_win:
            assert mode == "windowed_pit_replay"
        else:
            assert mode == "one_pass" and calls[0] == 1
    finally:
        f2.close()
    target = next((cdir / "causal_gate_v2").glob("*.json"))
    pl = json.loads(target.read_text(encoding="utf-8"))
    pl["gate_result"]["one_pass_window_equivalent"] = True
    target.write_text(json.dumps(pl), encoding="utf-8")
    g3, _ = _gate_call((fpy, body), f"ce12_{kind}", env, **kw)
    assert cold[0] == 2 and g3.price_scale_invariant is True


@pytest.mark.parametrize("case", ["cross_repo_dir", "single_read_bytes_ast"])
def test_infra_closure_crosses_repo_and_parses_hashed_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    """R2-B1/B2 (CB-2): follow all in-repo successors and parse exact hashed bytes."""
    from backtest_and_analysis.evaluation import causal_gate_cache as cgc

    monkeypatch.setattr(cgc, "_REPO_ROOT", tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    if case == "cross_repo_dir":
        a, b = tmp_path / "utils/a.py", tmp_path / "factors/b.py"
        a.parent.mkdir()
        b.parent.mkdir()
        a.write_text("from factors.b import feature\n", encoding="utf-8")
        b.write_text("def feature(c): return c\n", encoding="utf-8")
        before = cgc._collect_repo_infra_closure([a])
        b.write_text("def feature(c): return c + 1\n", encoding="utf-8")
        after = cgc._collect_repo_infra_closure([a])
        assert "factors/b.py" in before and before["factors/b.py"] != after["factors/b.py"]
    else:
        a, b = tmp_path / "utils/a.py", tmp_path / "utils/b.py"
        a.parent.mkdir()
        a.write_text("from .b import x\n", encoding="utf-8")
        b.write_text("x=1\n", encoding="utf-8")
        read_text = Path.read_text
        with monkeypatch.context() as m:
            m.setattr(Path, "read_text", lambda self, *args, **kw: "x=0\n" if self == a else read_text(self, *args, **kw))
            cgc._collect_repo_infra_closure([a])
        before = cgc._collect_repo_infra_closure([a])
        b.write_text("x=2\n", encoding="utf-8")
        after = cgc._collect_repo_infra_closure([a])
        assert "utils/b.py" in before and before["utils/b.py"] != after["utils/b.py"]


def _setup_r2_25d_db(
    tmp_path: Path, *, mutate_future: bool = False, name: str = "r2_25d.duckdb",
) -> tuple[pd.DatetimeIndex, list[str], Path, Path]:
    from market_db_samples import declare_market_db
    from utils.db_transactions import import_transaction

    dates = pd.bdate_range("2024-01-02", periods=25)
    stocks = ["000001.XSHE", "000002.XSHE"]
    closes = [20.0] + [10.0] * 10 + [21.0] * 5 + [10.0] * 5 + [22.0] * 4
    db_path, cdir = tmp_path / name, tmp_path / "cache"
    rows = [
        (
            d.date(),
            s,
            (closes[di] * (si + 1)) * (3.7 if (mutate_future and di >= 11) else 1.0),
            100.0 * (1.0 / 3.7 if (mutate_future and di >= 11) else 1.0),
            3.0 if (mutate_future and di >= 11) else 1.0,
        )
        for si, s in enumerate(stocks)
        for di, d in enumerate(dates)
    ]
    with duckdb.connect(str(db_path)) as conn, import_transaction(conn):
        declare_market_db(conn, "cn_equity")
        conn.execute("CREATE TABLE price_data_daily (date DATE, stock_code VARCHAR, close DOUBLE, volume DOUBLE, factor DOUBLE)")
        conn.executemany("INSERT INTO price_data_daily VALUES (?, ?, ?, ?, ?)", rows)
    return dates, stocks, db_path, cdir


@pytest.mark.parametrize("route_case", ["contract_one_pass", "pit_window_only", "pit_window_with_contract"])
def test_option_a_expanding_deterministic_routing_and_three_way_parity_ce1_ce2(
    tmp_path: Path, route_case: str,
) -> None:
    """A-CE1/A-CE2 (I1/I7): deterministic one_pass vs pit_window(5) across 11d/25d, future perturbation, and 3-way parity."""
    dates, stocks, db_path, cdir = _setup_r2_25d_db(tmp_path)
    _, _, db_mut, _ = _setup_r2_25d_db(tmp_path, mutate_future=True, name="r2_25d_mut.duckdb")

    contract_line = (
        ""
        if route_case == "pit_window_only"
        else "FACTOR_CONTRACT = FactorContract(lookback_sessions=5, price_scale_invariant=True)"
    )
    exp_cls, _ = _write_and_load_factor(
        tmp_path / f"exp_max_{route_case}.py",
        _factor_src(
            f"        c = {_PIV}\n        return c / c.expanding().max()",
            imports="from utils.contracts.factor_contract import FactorContract",
            extra=f"{contract_line}\n    def _get_cache_inputs(self): return {{'route': {route_case!r}}}",
            cols="['close', 'volume']",
        ),
    )

    class _RefOracle(FactorBase):
        def _get_raw_data_for_factor(self):
            return self._fetch_raw_data(["close", "volume"], table_name="price_data")
        def calculate_factor(self, data):
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            return c / c.expanding().max()

    pw = None if route_case == "contract_one_pass" else 5
    exp_mode = "one_pass" if pw is None else "windowed_pit_replay"
    exp_day6 = 0.5 if pw is None else 1.0

    def _run(cls, end_idx: int, dbp: Path, *, gate: bool, pit_win: int | None, cache: Path | None = None):
        fac = cls(
            None, f"r2_{route_case}", str(dates[0].date()), str(dates[end_idx].date()),
            stock_pool=stocks, duckdb_path=str(dbp), cache_dir=(str(cache) if cache else None),
            pit_enabled=True, pit_window=pit_win,
        )
        try:
            if gate:
                g = verify_factor_causality(fac, n_truncations=2, n_pit_samples=4, seed=42, use_cache=bool(cache))
                assert g.ok and g.price_scale_invariant is True
            out = (
                fac.get_factor_values(force_recalculate=False)
                if cache is not None
                else fac.get_factor_values_unfiltered(force_recalculate=True)
            )
            return out, dict(fac.last_performance_metrics)
        finally:
            fac.close()

    short_out, short_m = _run(exp_cls, 10, db_path, gate=True, pit_win=pw)
    full_cold, cold_m = _run(exp_cls, 24, db_path, gate=True, pit_win=pw, cache=cdir)
    assert len(list((cdir / "causal_gate_v2").glob("*.json"))) == 1
    full_warm, warm_m = _run(exp_cls, 24, db_path, gate=True, pit_win=pw, cache=cdir)
    mut_full, mut_m = _run(exp_cls, 24, db_mut, gate=True, pit_win=pw)
    ref_out, ref_m = _run(_RefOracle, 24, db_path, gate=False, pit_win=pw)

    assert short_m["pit_execution_mode"] == cold_m["pit_execution_mode"] == warm_m["pit_execution_mode"] == mut_m["pit_execution_mode"] == exp_mode
    assert cold_m["slot_cache_hit"] is False and warm_m["slot_cache_hit"] is True
    assert ref_m["pit_execution_mode"] == ("pit_replay" if pw is None else "windowed_pit_replay")
    assert (short_out.loc[dates[5]] == exp_day6).all() and (full_cold.loc[dates[5]] == exp_day6).all()
    pd.testing.assert_frame_equal(short_out, full_cold.loc[short_out.index], rtol=1e-12, atol=1e-12)
    pd.testing.assert_frame_equal(mut_full.loc[short_out.index], short_out, rtol=1e-12, atol=1e-12)
    pd.testing.assert_frame_equal(full_cold, full_warm, rtol=1e-12, atol=1e-12)
    pd.testing.assert_frame_equal(full_cold, ref_out, rtol=1e-12, atol=1e-12)


def test_option_a_rolling_i7_four_way_parity_and_opt_out_ce3_ce5(tmp_path: Path) -> None:
    """A-CE3 & A-CE5: rolling(5) I7 4-way parity (1 call) and price_scale_invariant=False opt-out."""
    from utils.contracts.factor_contract import FactorContract

    dates, stocks, db_path, cdir = _setup_r2_25d_db(tmp_path)
    calls = [0]

    class _Roll5(FactorBase):
        FACTOR_CONTRACT = FactorContract(lookback_sessions=5, price_scale_invariant=True)
        def _get_cache_inputs(self):
            return {"case": "ce3_roll5"}
        def _get_raw_data_for_factor(self):
            return self._fetch_raw_data(["close", "volume"], table_name="price_data")
        def calculate_factor(self, data):
            calls[0] += 1
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            return c / c.rolling(5, min_periods=1).mean()

    class _Roll5Ref(_Roll5):
        FACTOR_CONTRACT = None

    class _Roll5OptOut(_Roll5):
        FACTOR_CONTRACT = FactorContract(lookback_sessions=5, price_scale_invariant=False)

    f_op = _Roll5(None, "ce3_op", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, duckdb_path=str(db_path), cache_dir=str(cdir), pit_enabled=True)
    f_w = _Roll5(None, "ce3_op", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, duckdb_path=str(db_path), cache_dir=str(cdir), pit_enabled=True)
    f_pit = _Roll5Ref(None, "ce3_pit", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, duckdb_path=str(db_path), pit_enabled=True)
    f_win = _Roll5Ref(None, "ce3_win", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, duckdb_path=str(db_path), pit_enabled=True, pit_window=5)
    f_opt = _Roll5OptOut(None, "ce5_opt", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, duckdb_path=str(db_path), pit_enabled=True)
    try:
        assert verify_factor_causality(f_op, n_truncations=2, n_pit_samples=4, seed=42).ok
        calls[0] = 0
        out_cold = f_op.get_factor_values(force_recalculate=False)
        assert f_op.last_performance_metrics["pit_execution_mode"] == "one_pass" and f_op.last_performance_metrics["slot_cache_hit"] is False and calls[0] == 1
        assert verify_factor_causality(f_w, n_truncations=2, n_pit_samples=4, seed=42).ok
        calls[0] = 0
        out_warm = f_w.get_factor_values(force_recalculate=False)
        assert f_w.last_performance_metrics["pit_execution_mode"] == "one_pass" and f_w.last_performance_metrics["slot_cache_hit"] is True and calls[0] == 0
        out_pit = f_pit.get_factor_values_unfiltered(force_recalculate=True)
        out_win = f_win.get_factor_values_unfiltered(force_recalculate=True)
        assert f_pit.last_performance_metrics["pit_execution_mode"] == "pit_replay"
        assert f_win.last_performance_metrics["pit_execution_mode"] == "windowed_pit_replay"
        for ref_df in (out_warm, out_pit, out_win):
            pd.testing.assert_frame_equal(out_cold, ref_df, rtol=1e-12, atol=1e-12)

        g_opt = verify_factor_causality(f_opt, n_truncations=2, n_pit_samples=4, seed=42)
        assert g_opt.ok and g_opt.price_scale_invariant is True
        out_opt = f_opt.get_factor_values_unfiltered(force_recalculate=True)
        assert f_opt.last_performance_metrics["pit_execution_mode"] == "windowed_pit_replay"
        assert f_opt.last_performance_metrics["effective_pit_window"] == 5
        pd.testing.assert_frame_equal(out_opt, out_cold, rtol=1e-12, atol=1e-12)
    finally:
        for obj in (f_op, f_w, f_pit, f_win, f_opt):
            obj.close()


@pytest.mark.parametrize("case", ["one_pass_contract", "explicit_pit_window"])
def test_option_a_prepared_chunk_spec_dual_entry_parity_ce4(case: str) -> None:
    """A-CE4 (I5): get_factor_values_unfiltered vs chunked(1) have 0 drift in both one_pass & pit_window=2."""
    from utils.contracts.factor_contract import FactorContract

    dates, stocks = pd.bdate_range("2024-01-02", periods=10), ["000001.XSHE", "000002.XSHE"]
    closes = [20.0] + [10.0] * 6 + [21.0] * 3
    raw = pd.DataFrame([
        (s, d, (closes[di] * (si + 1)) / (2.0 if di >= 5 else 1.0), 100.0 * (2.0 if di >= 5 else 1.0), 2.0 if di >= 5 else 1.0)
        for si, s in enumerate(stocks) for di, d in enumerate(dates)
    ], columns=["code", "date", "close", "volume", "factor"])

    class _PreparedExpMax(FactorBase):
        FACTOR_CONTRACT = (
            FactorContract(lookback_sessions=2, price_scale_invariant=True)
            if case == "one_pass_contract"
            else None
        )
        def _get_raw_data_for_factor(self):
            return raw.loc[raw["code"].isin(self.all_stocks)].copy()
        def _prep(self, d):
            return d.copy()
        def _calc(self, d):
            c = d.pivot(index="date", columns="code", values="close").sort_index()
            return c / c.expanding().max()
        def _get_prepared_stock_chunk_spec(self):
            return (self._prep, self._calc, f"ce4_{case}", 0)
        def calculate_factor(self, data):
            return self._calc(data)

    fac = _PreparedExpMax(
        None, f"ce4_{case}", str(dates[0].date()), str(dates[-1].date()),
        stock_pool=stocks, data_bindings={}, pit_enabled=True,
        pit_window=(2 if case == "explicit_pit_window" else None),
    )
    assert verify_factor_causality(fac, n_truncations=2, n_pit_samples=4, seed=42).ok
    direct = fac.get_factor_values_unfiltered(force_recalculate=True).sort_index(axis=1)
    chunked = fac.get_factor_values_unfiltered_chunked(1).sort_index(axis=1)
    pd.testing.assert_frame_equal(direct, chunked, rtol=1e-12, atol=1e-12)
    exp_mode = "one_pass" if case == "one_pass_contract" else "windowed_pit_replay"
    assert fac.last_performance_metrics["stock_chunk_mode"] == f"ce4_{case}"
    assert (direct.loc[dates[3]] == (0.5 if exp_mode == "one_pass" else 1.0)).all()


@pytest.mark.parametrize("case", ["minimum_rows", "target_only", "minimum_rows_pit_window", "target_only_pit_window"])
def test_option_a_fallback_dual_entry_parity(case: str) -> None:
    """Gate 1 R1 (I5): one_pass MIN_REQUIRED_ROWS/target-only fallbacks keep full prefix and match chunked(1)."""
    from utils.contracts.factor_contract import FactorContract

    ds, ss = pd.bdate_range("2024-01-02", periods=11), ["000001.XSHE", "000002.XSHE"]
    raw = pd.DataFrame(
        [(s, d, float(([20] + [10] * 10)[i]) * (j + 1), 100.0, 1.0) for i, d in enumerate(ds) for j, s in enumerate(ss)],
        columns=["code", "date", "close", "volume", "factor"],
    )
    is_pw, base_case = case.endswith("_pit_window"), case.removesuffix("_pit_window")

    class _FallbackParityFactor(FactorBase):
        FACTOR_CONTRACT = FactorContract(lookback_sessions=5, price_scale_invariant=True)
        MIN_REQUIRED_ROWS = 3 if base_case == "minimum_rows" else 0
        def _get_raw_data_for_factor(self): return raw.loc[raw.code.isin(self.all_stocks)].copy()
        def calculate_factor(self, d):
            if len(d) < self.MIN_REQUIRED_ROWS: return pd.DataFrame()
            c = d.pivot(index="date", columns="code", values="close").sort_index()
            out = c / c.expanding().max()
            return out.tail(1) if base_case == "target_only" else out
        def _get_prepared_stock_chunk_spec(self):
            return (lambda d: d.copy(), self.calculate_factor, "probe", self.MIN_REQUIRED_ROWS)

    f = _FallbackParityFactor(
        None, "probe", str(ds[0].date()), str(ds[-1].date()),
        stock_pool=ss, data_bindings={}, pit_enabled=True, pit_window=(5 if is_pw else None),
    )
    try:
        g = verify_factor_causality(f, n_truncations=2, n_pit_samples=4, seed=42, use_cache=False)
        assert g.ok and g.price_scale_invariant is True
        a = f.get_factor_values_unfiltered(force_recalculate=True)
        direct_m = dict(f.last_performance_metrics)
        b = f.get_factor_values_unfiltered_chunked(1)
        exp_mode = "windowed_pit_replay" if is_pw else ("same_anchor_pit_replay" if base_case == "minimum_rows" else "pit_replay")
        assert direct_m["pit_execution_mode"] == exp_mode
        assert ("effective_pit_window" in direct_m) is is_pw
        assert f.last_performance_metrics["stock_chunk_mode"] == "probe"
        assert (a.loc[ds[5]] == (1.0 if is_pw else 0.5)).all()
        pd.testing.assert_frame_equal(a, b)
    finally:
        f.close()


@pytest.fixture(scope="module")
def _managed_gate_env_mod(tmp_path_factory: pytest.TempPathFactory):
    return _setup_managed_gate(tmp_path_factory.mktemp("managed_gate_mod"))


def test_causal_gate_cache_batch_shared_context_hit_ce1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _managed_gate_env_mod: Any,
) -> None:
    """CE-1 (fast, I1): factor._batch_shared_data does not break causal_gate_v2 cache hit."""
    from utils.batch_shared_data import BatchSharedDataContext

    dates, stocks, db_path, _ = _managed_gate_env_mod
    cdir = tmp_path / "cache"
    cls, _ = _write_and_load_factor(
        tmp_path / "bsd_ce1_factor.py",
        _factor_src(
            f"        return {_PIV}",
            imports="import datetime as dt\nfrom datetime import datetime, timedelta\nimport pandas as pd",
            extra=(
                "REPR_FN = dt.date.__repr__\n"
                "    def __init__(self, *a, **kw):\n"
                "        super().__init__(*a, **kw)\n"
                "        self.cutoff_ts = pd.Timestamp('2024-01-04', tz='UTC')\n"
                "        self._anchor_dt = datetime(2024, 1, 5) + timedelta(days=1)"
            ),
        ),
    )
    cold_runs = _track_cold_gates(monkeypatch)
    shared = BatchSharedDataContext()
    kw = dict(stock_pool=stocks, duckdb_path=str(db_path), cache_dir=str(cdir), pit_enabled=True)
    f1 = cls(None, "ce1_fast", str(dates[0].date()), str(dates[-1].date()), **kw)
    f2 = cls(None, "ce1_fast", str(dates[0].date()), str(dates[-1].date()), **kw)
    try:
        f1._batch_shared_data, f2._batch_shared_data = shared, shared
        g1 = verify_factor_causality(f1, n_truncations=2, n_pit_samples=4, seed=42)
        g2 = verify_factor_causality(f2, n_truncations=2, n_pit_samples=4, seed=42)
        assert g1.ok and g2.ok and cold_runs[0] == 1
        assert len(list((cdir / "causal_gate_v2").glob("*.json"))) == 1
        pd.testing.assert_frame_equal(f1.get_factor_values_unfiltered(), f2.get_factor_values_unfiltered())
    finally:
        f1.close()
        f2.close()


@pytest.mark.slow
@pytest.mark.parametrize("max_workers", [1, 2])
def test_causal_gate_cache_e2e_run_analysis_main_batch_shared_ce1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, max_workers: int,
) -> None:
    """CE-1 (I1, slow E2E): full run_analysis_main._main_impl with batch_shared_data=True hits causal_gate_v2 cache."""
    import numpy as np
    import run_analysis_main as runner
    from calendar_test_support import seed_calendar
    from market_db_samples import declare_market_db
    from utils.db_transactions import import_transaction
    from utils.market_factor import MarketFactorValueStore

    dates, stocks = pd.bdate_range("2024-01-02", periods=16), [f"00000{i}.XSHE" for i in range(1, 7)]
    db_path, cdir, fdir = tmp_path / "ce1.duckdb", tmp_path / "cache", tmp_path / "factors"
    fdir.mkdir()
    rows = [
        (d.date(), s, c * 0.99, c * 1.01, c * 0.98, c, 1000.0 + si * 50.0, c * 1000.0, 0, fv)
        for di, d in enumerate(dates) for si, s in enumerate(stocks)
        for fv in (2.0 if di >= 7 else 1.0,) for c in ((10.0 + si * 1.3 + 0.25 * di + 0.15 * np.sin((di + 1) * (si + 1))) / fv,)
    ]
    px_df = pd.DataFrame(rows, columns=["date", "stock_code", "open", "high", "low", "close", "volume", "money", "paused", "factor"])
    with duckdb.connect(str(db_path)) as conn, import_transaction(conn):
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, "2024-01-01", "2024-01-31")
        conn.register("_px", px_df)
        conn.execute("CREATE TABLE price_data_daily AS SELECT CAST(date AS DATE) AS date, stock_code, open, high, low, close, volume, money, paused, factor FROM _px")
        conn.execute("CREATE VIEW price_data AS SELECT * FROM price_data_daily")

    log_path = tmp_path / f"calc_calls_{max_workers}.log"
    if max_workers == 1:
        # 1 factor in serial mode exercises the full _main_impl + batch_shared_data path in < 2s.
        factor_src = (
            "import datetime as dt, os\nfrom datetime import datetime, timedelta\n"
            "import pandas as pd\nfrom utils.factor_base import FactorBase\n"
            "def _log_call(name):\n"
            "    if (lp := os.environ.get('CE1_CALC_LOG')):\n"
            "        with open(lp, 'a', encoding='utf-8') as h: h.write(f'{name}\\n')\n"
            "class Ce1TsReprFactor(FactorBase):\n"
            "    CAUSAL_VECTORIZED = True\n    REPR_FN = dt.date.__repr__\n    STR_FN = dt.date.__str__\n"
            "    def __init__(self, *a, **kw):\n"
            "        super().__init__(*a, **kw)\n"
            "        self.cutoff_ts = pd.Timestamp('2024-01-04', tz='UTC')\n"
            "        self._anchor_dt = datetime(2024, 1, 5) + timedelta(days=1)\n"
            "    def _get_raw_data_for_factor(self): return self._fetch_raw_data(['close', 'volume'], table_name='price_data')\n"
            "    def calculate_factor(self, data):\n"
            "        _log_call('F1')\n"
            "        c = data.pivot(index='date', columns='code', values='close').sort_index()\n"
            "        return c / c.rolling(2, min_periods=1).mean()\n"
        )
        expected_fids = ("Ce1TsReprFactor",)
    else:
        factor_src = (
            "import datetime as dt, os\nfrom datetime import datetime, timedelta\n"
            "import pandas as pd\nfrom utils.factor_base import FactorBase\n"
            "def _log_call(name):\n"
            "    if (lp := os.environ.get('CE1_CALC_LOG')):\n"
            "        with open(lp, 'a', encoding='utf-8') as h: h.write(f'{name}\\n')\n"
            "class Ce1TsReprFactor(FactorBase):\n"
            "    CAUSAL_VECTORIZED = True\n    REPR_FN = dt.date.__repr__\n"
            "    def __init__(self, *a, **kw):\n"
            "        super().__init__(*a, **kw)\n        self.cutoff_ts = pd.Timestamp('2024-01-04')\n"
            "    def _get_raw_data_for_factor(self): return self._fetch_raw_data(['close', 'volume'], table_name='price_data')\n"
            "    def calculate_factor(self, data):\n"
            "        _log_call('F1')\n"
            "        c = data.pivot(index='date', columns='code', values='close').sort_index()\n"
            "        return c / c.rolling(2, min_periods=1).mean()\n"
            "class Ce1DatetimeFactor(FactorBase):\n"
            "    CAUSAL_VECTORIZED = True\n    STR_FN = dt.date.__str__\n"
            "    def __init__(self, *a, **kw):\n"
            "        super().__init__(*a, **kw)\n        self.cutoff_ts = pd.Timestamp('2024-01-05', tz='UTC')\n        self._anchor_dt = datetime(2024, 1, 5) + timedelta(days=1)\n"
            "    def _get_raw_data_for_factor(self): return self._fetch_raw_data(['close', 'volume'], table_name='price_data')\n"
            "    def calculate_factor(self, data):\n"
            "        _log_call('F2')\n"
            "        c = data.pivot(index='date', columns='code', values='close').sort_index()\n"
            "        return c.pct_change(fill_method=None)\n"
        )
        expected_fids = ("Ce1TsReprFactor", "Ce1DatetimeFactor")
    (fdir / "ce1_pair.py").write_text(factor_src, encoding="utf-8")
    monkeypatch.setenv("CE1_CALC_LOG", str(log_path))
    monkeypatch.delenv("QUANT_DATA_BINDINGS", raising=False)
    cold_runs = _track_cold_gates(monkeypatch) if max_workers == 1 else None
    base_cfg = {
        "start_date": "2024-01-02", "end_date": str(dates[11].date()), "data_frequency": "daily",
        "duckdb_path": str(db_path), "results_export_parquet": False, "price_table": "price_data",
        "n_quantiles": 2, "ic_periods": [1], "factor_dir": str(fdir), "cache_dir": str(cdir),
        "use_dynamic_pools": False, "code_list": stocks, "use_precomputed_returns": False,
        "max_workers": max_workers, "batch_shared_data": True,
    }
    ex1, ex2 = {}, {}
    out1, out2 = tmp_path / f"res1_{max_workers}.duckdb", tmp_path / f"res2_{max_workers}.duckdb"
    runner._main_impl({**base_cfg, "results_duckdb_path": str(out1)}, execution=ex1)
    assert ex1["completed"] == len(expected_fids) and ex1["failed"] == 0
    cache_files = sorted((cdir / "causal_gate_v2").glob("*.json"))
    assert len(cache_files) == len(expected_fids)
    mtimes1 = {p.name: p.stat().st_mtime_ns for p in cache_files}
    calls_round1 = log_path.read_text(encoding="utf-8").splitlines()
    assert calls_round1.count("F1") >= 4 and (len(expected_fids) == 1 or calls_round1.count("F2") >= 4)

    log_path.write_text("", encoding="utf-8")
    runner._main_impl({**base_cfg, "results_duckdb_path": str(out2)}, execution=ex2)
    assert ex2["completed"] == len(expected_fids) and ex2["failed"] == 0
    assert {p.name: p.stat().st_mtime_ns for p in sorted((cdir / "causal_gate_v2").glob("*.json"))} == mtimes1
    if cold_runs is not None:
        assert cold_runs[0] == len(expected_fids)
    calls_round2 = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln]
    assert calls_round2.count("F1") == 1 and (len(expected_fids) == 1 or calls_round2.count("F2") == 1)
    s1, s2 = MarketFactorValueStore.beside_results_database(out1), MarketFactorValueStore.beside_results_database(out2)
    for fid in expected_fids:
        v1 = s1.read_factor_values(factor_id=fid).sort_values(["instrument_id", "timestamp_utc"]).reset_index(drop=True)
        v2 = s2.read_factor_values(factor_id=fid).sort_values(["instrument_id", "timestamp_utc"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(v1[["instrument_id", "timestamp_utc", "factor_value"]], v2[["instrument_id", "timestamp_utc", "factor_value"]], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("pair_case", ["unit_s_vs_ns", "tz_utc_impl", "nat_and_subclass"])
def test_causal_gate_cache_timestamp_and_datetime_variants_ce2(
    tmp_path: Path, _managed_gate_env_mod: Any, pair_case: str,
) -> None:
    """CE-2 / B1: Timestamp unit/tz/NaT keys differ; datetime subclasses & custom tzinfo fail closed."""
    import datetime as dt
    import zoneinfo
    from backtest_and_analysis.evaluation.causal_gate_cache import (
        _LiveFingerprinter, _canonical_json_value, _json_dumps, build_causal_gate_cache_key,
    )

    ts = pd.Timestamp("2024-01-04")
    ts_s, ts_ns, ts_2500_s = ts.as_unit("s"), ts.as_unit("ns"), pd.Timestamp("2500-01-01").as_unit("s")
    fp = _LiveFingerprinter(object(), {})
    class _TradeDate(dt.date):
        pass
    td = _TradeDate(2024, 1, 4)
    td.session = "RTH"

    if pair_case == "unit_s_vs_ns":
        assert ts_s.unit != ts_ns.unit
        assert _canonical_json_value(ts_s) != _canonical_json_value(ts_ns)
        assert fp.fingerprint(ts_s) != fp.fingerprint(ts_ns)
        variants = [
            ts_s, ts_ns, ts_2500_s,
            pd.Timestamp("2024-01-04 00:00:00", tz=dt.timezone.utc),
            pd.Timestamp("2024-01-04 00:00:00", tz=zoneinfo.ZoneInfo("UTC")),
            pd.Timestamp("2024-01-04 00:00:00", tz=zoneinfo.ZoneInfo("Asia/Shanghai")),
            pd.Timestamp("2024-01-04 08:00:00", tz=zoneinfo.ZoneInfo("Asia/Shanghai")),
            pd.NaT, None, "NaT",
        ]
        assert len({_json_dumps(_canonical_json_value(v)) for v in variants}) == len(variants)
        assert len({_json_dumps(fp.fingerprint(v)) for v in variants}) == len(variants)
    elif pair_case == "nat_and_subclass":
        from dateutil.tz import tzrange
        class _CustomTz(dt.tzinfo):
            def utcoffset(self, _dt): return dt.timedelta(hours=8)
            def dst(self, _dt): return dt.timedelta(0)
            def tzname(self, _dt): return "CUST"
        bads: list[Any] = [td, pd.Timestamp("2024-01-04", tz=_CustomTz())]
        for tz_bad in (_CustomTz(), tzrange("STD", 0, "DST", 3600), tzrange("STD", 0, "DST", 7200)):
            bads.append(dt.datetime(2024, 1, 1, tzinfo=tz_bad))
        for bad in bads:
            with pytest.raises(TypeError):
                _canonical_json_value(bad)
            with pytest.raises(TypeError):
                fp.fingerprint(bad)

    dates, stocks, db_path, _ = _managed_gate_env_mod
    cls, _ = _write_and_load_factor(
        tmp_path / "ts_ce2_factor.py",
        _factor_src(
            f"        return {_PIV}",
            extra="def __init__(self, *a, custom_ts=None, **kw):\n        super().__init__(*a, **kw)\n        self.custom_ts = custom_ts",
        ),
    )
    fac = cls(None, "ce2_ts", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, duckdb_path=str(db_path))
    try:
        def _k(val: Any) -> str | None:
            fac.custom_ts = val
            return build_causal_gate_cache_key(
                fac, schema_version=CAUSAL_GATE_SCHEMA_VERSION, requested_mode="auto", candidate_mode="vectorized",
                n_truncations=2, n_pit_samples=4, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
                chunk_size=None, has_pit_fallback=False, has_rev=False, rev_reason="not_applicable",
            )
        if pair_case == "unit_s_vs_ns":
            k1, k2, k_2500 = _k(ts_s), _k(ts_ns), _k(ts_2500_s)
            assert k1 is not None and k2 is not None and isinstance(k_2500, str)
            assert len({k1, k2, k_2500}) == 3
            fac.custom_ts = ts_2500_s
            assert verify_factor_causality(fac, n_truncations=2, n_pit_samples=4, seed=42).ok
        elif pair_case == "tz_utc_impl":
            k1 = _k(pd.Timestamp("2024-01-04", tz=dt.timezone.utc))
            k2 = _k(pd.Timestamp("2024-01-04", tz=zoneinfo.ZoneInfo("UTC")))
            assert k1 is not None and k2 is not None and k1 != k2
        else:
            from dateutil.tz import tzrange
            assert _k(pd.NaT) is not None and _k(td) is None
            assert _k(dt.datetime(2024, 1, 1, tzinfo=tzrange("STD", 0, "DST", 3600))) is None
    finally:
        fac.close()


def test_causal_gate_cache_wrapper_descriptor_ce3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _managed_gate_env_mod: Any,
) -> None:
    """CE-3: WrapperDescriptorType generates deterministic distinct keys; untrackable fails closed."""
    import datetime as dt
    from backtest_and_analysis.evaluation.causal_gate_cache import _LiveFingerprinter, build_causal_gate_cache_key

    fp = _LiveFingerprinter(object(), {})
    assert fp.fingerprint(dt.date.__repr__) != fp.fingerprint(dt.date.__str__)

    dates, stocks, db_path, _ = _managed_gate_env_mod
    cdir = tmp_path / "cache"
    cold_runs = _track_cold_gates(monkeypatch)
    src_repr = _factor_src(
        f"        return {_PIV}",
        imports="import datetime as dt",
        extra="REPR_FN = dt.date.__repr__",
    )
    cls_repr, _ = _write_and_load_factor(tmp_path / "wd_repr.py", src_repr)
    cls_str, _ = _write_and_load_factor(tmp_path / "wd_str.py", src_repr.replace("dt.date.__repr__", "dt.date.__str__"))
    kw = dict(stock_pool=stocks, duckdb_path=str(db_path), cache_dir=str(cdir))
    f_repr = cls_repr(None, "wd_ce3", str(dates[0].date()), str(dates[-1].date()), **kw)
    f_repr_2 = cls_repr(None, "wd_ce3", str(dates[0].date()), str(dates[-1].date()), **kw)
    f_str = cls_str(None, "wd_ce3", str(dates[0].date()), str(dates[-1].date()), **kw)
    try:
        g1 = verify_factor_causality(f_repr, n_truncations=2, n_pit_samples=4, seed=42)
        g2 = verify_factor_causality(f_repr_2, n_truncations=2, n_pit_samples=4, seed=42)
        assert g1.ok and g2.ok and cold_runs[0] == 1
        k_repr = next((cdir / "causal_gate_v2").glob("*.json")).stem
        k_str = build_causal_gate_cache_key(
            f_str, schema_version=CAUSAL_GATE_SCHEMA_VERSION, requested_mode="auto", candidate_mode="vectorized",
            n_truncations=2, n_pit_samples=4, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
            chunk_size=None, has_pit_fallback=False, has_rev=False, rev_reason="not_applicable",
        )
        assert k_str is not None and k_repr != k_str

        class _UnpinnedObj: pass
        f_repr.extra_fn = _UnpinnedObj()
        assert build_causal_gate_cache_key(
            f_repr, schema_version=CAUSAL_GATE_SCHEMA_VERSION, requested_mode="auto", candidate_mode="vectorized",
            n_truncations=2, n_pit_samples=4, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
            chunk_size=None, has_pit_fallback=False, has_rev=False, rev_reason="not_applicable",
        ) is None
    finally:
        for f in (f_repr, f_repr_2, f_str):
            f.close()


def test_causal_gate_cache_keeps_live_python_class_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _managed_gate_env_mod: Any,
) -> None:
    """Gate 1 B2: stdlib Python classes keep live class fingerprints so runtime mutations invalidate keys."""
    from csv import Dialect
    from logging import Filter
    from backtest_and_analysis.evaluation.causal_gate_cache import _LiveFingerprinter, build_causal_gate_cache_key

    before_fp = _LiveFingerprinter(object(), {}).fingerprint(Filter)
    monkeypatch.setattr(Filter, "review_marker", 1, raising=False)
    after_fp = _LiveFingerprinter(object(), {}).fingerprint(Filter)
    assert before_fp != after_fp

    dates, stocks, db_path, _ = _managed_gate_env_mod
    cls, _ = _write_and_load_factor(
        tmp_path / "dialect_ref.py",
        _factor_src(f"        return {_PIV}", imports="from csv import Dialect", extra="REF_CLS = Dialect"),
    )
    fac = cls(None, "b2_dialect", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, duckdb_path=str(db_path))
    try:
        key_before = build_causal_gate_cache_key(
            fac, schema_version=CAUSAL_GATE_SCHEMA_VERSION, requested_mode="auto", candidate_mode="vectorized",
            n_truncations=2, n_pit_samples=4, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
            chunk_size=None, has_pit_fallback=False, has_rev=False, rev_reason="not_applicable",
        )
        monkeypatch.setattr(Dialect, "review_marker", 1, raising=False)
        key_after = build_causal_gate_cache_key(
            fac, schema_version=CAUSAL_GATE_SCHEMA_VERSION, requested_mode="auto", candidate_mode="vectorized",
            n_truncations=2, n_pit_samples=4, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
            chunk_size=None, has_pit_fallback=False, has_rev=False, rev_reason="not_applicable",
        )
        assert key_before is not None and key_after is not None and key_before != key_after
    finally:
        fac.close()


def test_causal_gate_cache_missing_revision_warns_once_readonly_ce4(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """CE-4: DuckDB missing meta.cache_revision stays fail-closed, never writes DB, and deduplicates WARNING."""
    import logging
    from backtest_and_analysis.evaluation import causal_gate_cache as cgc

    dates, stocks = pd.bdate_range("2024-01-02", periods=8), ["000001.XSHE", "000002.XSHE"]
    db_path = tmp_path / "unversioned.duckdb"
    rows = [(d.date(), s, 10.0 + si + 0.1 * di, 1.0) for si, s in enumerate(stocks) for di, d in enumerate(dates)]
    with duckdb.connect(str(db_path)) as conn:
        conn.execute("CREATE TABLE price_data_daily (date DATE, stock_code VARCHAR, close DOUBLE, factor DOUBLE)")
        conn.executemany("INSERT INTO price_data_daily VALUES (?, ?, ?, ?)", rows)
    cls, _ = _write_and_load_factor(tmp_path / "ce4_factor.py", _factor_src())
    cgc._WARNED_MISSING_CACHE_REVISION.discard(f"path:{db_path.resolve()}")
    fac = cls(None, "ce4", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, duckdb_path=str(db_path), cache_dir=str(tmp_path / "c"))
    try:
        with caplog.at_level(logging.WARNING, logger=cgc.__name__):
            k1 = cgc.build_causal_gate_cache_key(
                fac, schema_version=CAUSAL_GATE_SCHEMA_VERSION, requested_mode="auto", candidate_mode="vectorized",
                n_truncations=2, n_pit_samples=4, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
                chunk_size=None, has_pit_fallback=False, has_rev=False, rev_reason="not_applicable",
            )
            k2 = cgc.build_causal_gate_cache_key(
                fac, schema_version=CAUSAL_GATE_SCHEMA_VERSION, requested_mode="auto", candidate_mode="vectorized",
                n_truncations=2, n_pit_samples=4, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
                chunk_size=None, has_pit_fallback=False, has_rev=False, rev_reason="not_applicable",
            )
        assert k1 is None and k2 is None
        warns = [r.getMessage() for r in caplog.records if "python -m utils.data_revision --database" in r.getMessage()]
        assert len(warns) == 1
    finally:
        fac.close()
    with duckdb.connect(str(db_path), read_only=True) as conn:
        cnt = conn.execute("SELECT COUNT(*) FROM duckdb_tables() WHERE schema_name='meta' AND table_name='cache_revision'").fetchone()[0]
        assert cnt == 0


def test_p02_money_only_promotes_one_pass_and_preserves_fail_closed_ce5(monkeypatch: pytest.MonkeyPatch) -> None:
    """CE-5a/5b/5c (I1/I7): non-price/volume factors promote to psi=True & one_pass; empty/unperturbed/nominal fail closed."""
    from backtest_and_analysis.evaluation import causal_gate as cg
    from utils.contracts.factor_contract import FactorContract

    dates, stocks = pd.bdate_range("2024-01-02", periods=10), ["000001.XSHE", "000002.XSHE"]
    money_raw = pd.DataFrame([
        (s, d, 1000.0 + i * 50.0 + j * 120.0, 1.0 if i < 5 else 2.0)
        for j, s in enumerate(stocks) for i, d in enumerate(dates)
    ], columns=["code", "date", "money", "factor"])

    class _MoneyRatio(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self): return money_raw.copy()
        def calculate_factor(self, data):
            m = data.pivot(index="date", columns="code", values="money").sort_index()
            return m / m.rolling(3, min_periods=1).mean()

    class _MoneyOracle(FactorBase):
        def _get_raw_data_for_factor(self): return money_raw.copy()
        def calculate_factor(self, data):
            m = data.pivot(index="date", columns="code", values="money").sort_index()
            return m / m.rolling(3, min_periods=1).mean()

    class _MoneyOptOut(_MoneyRatio):
        FACTOR_CONTRACT = FactorContract(price_scale_invariant=False)

    f_op = _MoneyRatio(None, "ce5a_op", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    f_ref = _MoneyOracle(None, "ce5a_ref", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    f_opt = _MoneyOptOut(None, "ce5a_opt", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
    g_op = verify_factor_causality(f_op, n_truncations=2, n_pit_samples=4, seed=42)
    g_opt = verify_factor_causality(f_opt, n_truncations=2, n_pit_samples=4, seed=42)
    assert g_op.ok and g_op.price_scale_invariant is True
    assert g_opt.ok and g_opt.price_scale_invariant is True
    out_op = f_op.get_factor_values_unfiltered(force_recalculate=True)
    out_ref = f_ref.get_factor_values_unfiltered(force_recalculate=True)
    out_opt = f_opt.get_factor_values_unfiltered(force_recalculate=True)
    assert f_op.last_performance_metrics["pit_execution_mode"] == "one_pass"
    assert f_ref.last_performance_metrics["pit_execution_mode"] == "pit_replay"
    assert f_opt.last_performance_metrics["pit_execution_mode"] != "one_pass"
    pd.testing.assert_frame_equal(out_op, out_ref, rtol=1e-8, atol=1e-8)
    pd.testing.assert_frame_equal(out_op, out_opt, rtol=1e-8, atol=1e-8)

    # CE-5b: (1) all-NaN money output, (2) all-NaN close/all-0 volume (not perturbed), (3) covered=False -> psi=None
    class _EmptyMoney(_MoneyRatio):
        def calculate_factor(self, data):
            m = data.pivot(index="date", columns="code", values="money").sort_index()
            return m.where(m < 0.0)

    class _UnperturbedPrice(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self):
            return money_raw.assign(close=np.nan, volume=0.0)
        def calculate_factor(self, data):
            return data.pivot(index="date", columns="code", values="money").sort_index()

    for cls_b in (_EmptyMoney, _UnperturbedPrice):
        fb = cls_b(None, "ce5b", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
        gb = verify_factor_causality(fb, n_truncations=2, n_pit_samples=4, seed=42)
        assert gb.ok and gb.price_scale_invariant is None

    with monkeypatch.context() as mp:
        mp.setattr(cg, "_build_i7_scale_rounds", lambda *dfs: ([], False))
        f_cov = _MoneyRatio(None, "ce5b_cov", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True)
        g_cov = verify_factor_causality(f_cov, n_truncations=2, n_pit_samples=4, seed=42)
        assert g_cov.ok and g_cov.price_scale_invariant is None

    # CE-5c: nominal price threshold / lying contract / nominal factor dependency
    price_raw = money_raw.assign(close=lambda df: [10.0 + 0.5 * i for i in range(len(df))])

    class _NominalClose(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self): return price_raw.copy()
        def calculate_factor(self, data):
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            return (c > 10.0).astype(float)

    class _NominalLying(_NominalClose):
        FACTOR_CONTRACT = FactorContract(price_scale_invariant=True)

    class _NominalFactorCol(_MoneyRatio):
        def calculate_factor(self, data):
            return data.pivot(index="date", columns="code", values="money").sort_index() * data.pivot(index="date", columns="code", values="factor").sort_index()

    g_nom = verify_factor_causality(_NominalClose(None, "ce5c_nom", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True), n_truncations=2, n_pit_samples=4, seed=42)
    assert g_nom.ok and g_nom.price_scale_invariant is False
    g_lie = verify_factor_causality(_NominalLying(None, "ce5c_lie", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True), n_truncations=2, n_pit_samples=4, seed=42)
    assert not g_lie.ok and g_lie.failure_reason == "lookahead_price_scale_invariant_contract_mismatch" and g_lie.price_scale_invariant is False
    g_fac = verify_factor_causality(_NominalFactorCol(None, "ce5c_fac", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, pit_enabled=True), n_truncations=2, n_pit_samples=4, seed=42)
    assert not g_fac.ok and g_fac.failure_reason == "lookahead_global_factor_scale_mismatch"


@pytest.mark.parametrize("override_kind", ["class_override", "instance_override"])
def test_d1_blocked_exec_precheck_skips_cache_and_closure_ce6(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override_kind: str,
) -> None:
    """CE-6: overridden D1 paths reject before build_causal_gate_cache_key and _collect_repo_infra_closure."""
    from backtest_and_analysis.evaluation import causal_gate as cg, causal_gate_cache as cgc

    dates, stocks = pd.bdate_range("2024-01-02", periods=6), ["000001.XSHE", "000002.XSHE"]
    raw = pd.DataFrame([(s, d, 10.0 + i, 1.0) for s in stocks for i, d in enumerate(dates)], columns=["code", "date", "close", "factor"])
    calls = {"key": 0, "closure": 0}
    orig_key, orig_closure = cg.build_causal_gate_cache_key, cgc._collect_repo_infra_closure
    monkeypatch.setattr(cg, "build_causal_gate_cache_key", lambda *a, **kw: (calls.__setitem__("key", calls["key"] + 1), orig_key(*a, **kw))[1])
    monkeypatch.setattr(cgc, "_collect_repo_infra_closure", lambda *a, **kw: (calls.__setitem__("closure", calls["closure"] + 1), orig_closure(*a, **kw))[1])

    class _BasePanel(FactorBase):
        def _get_raw_data_for_factor(self): return raw.copy()
        def calculate_factor(self, data): return data.pivot(index="date", columns="code", values="close").sort_index()

    if override_kind == "class_override":
        class _D1(_BasePanel):
            def get_factor_values(self, *a, **kw): return super().get_factor_values(*a, **kw)
        fac = _D1(None, "d1_cls", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, cache_dir=str(tmp_path), pit_enabled=True)
    else:
        fac = _BasePanel(None, "d1_inst", str(dates[0].date()), str(dates[-1].date()), stock_pool=stocks, data_bindings={}, cache_dir=str(tmp_path), pit_enabled=True)
        fac._apply_pit_adjustment = lambda df, *a, **kw: df

    gate = verify_factor_causality(fac, use_cache=True, cache_dir=tmp_path, on_failure="reject")
    validate_causal_gate_evidence(gate.to_dict())
    assert not gate.ok and gate.causal_passed is False and gate.status == "failed_rejected"
    assert gate.failure_reason == "unverifiable_overridden_execution_path"
    assert gate.resolved_reason == "rejected_no_pit_replay:unverifiable_overridden_execution_path"
    assert fac._causal_gate_passed is False and calls == {"key": 0, "closure": 0}
    assert not (tmp_path / "causal_gate_v2").exists()


@pytest.mark.parametrize("route_mode", ["bar_grid", "panel"])
def test_bar_gate_preserves_initial_pit_window(route_mode: str) -> None:
    """dynamic bar and panel routes capture initial pit_window before factor probes mutate state."""
    if route_mode == "bar_grid":
        raw = pd.DataFrame({
            "timestamp_utc": pd.date_range("2024-01-02 01:00", periods=8, freq="5min", tz="UTC"),
            "instrument_id": "000001.XSHE",
            "close": np.arange(8.) + 10,
            "factor": 1.0,
        })

        class _BarMutatingFactor(FactorBase):
            CAUSAL_VECTORIZED = True

            def _fetch_market_bars(self):
                return raw.copy()

            def calculate_factor(self, data):
                self.pit_window = 0
                return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data.close)

        fac = _BarMutatingFactor(
            None, "bar", "2024-01-02", "2024-01-03",
            stock_pool=["000001.XSHE", "000002.XSHE", "000003.XSHE"],
            data_bindings={}, data_frequency="5m",
            analysis_mode="time_series", pit_enabled=False,
        )
    else:
        dates, stocks = pd.bdate_range("2024-01-02", periods=6), ["000001.XSHE", "000002.XSHE"]
        raw = pd.DataFrame(
            [(s, d, 10.0 + i, 1.0 if i < 3 else 1.5) for s in stocks for i, d in enumerate(dates)],
            columns=["code", "date", "close", "factor"],
        )

        class _PanelMutatingFactor(FactorBase):
            CAUSAL_VECTORIZED = True

            def _get_raw_data_for_factor(self):
                return raw.copy()

            def calculate_factor(self, data):
                self.pit_window = 0
                return data.pivot(index="date", columns="code", values="close").sort_index()

        fac = _PanelMutatingFactor(
            None, "panel_pit", str(dates[0].date()), str(dates[-1].date()),
            stock_pool=stocks, data_bindings={}, pit_enabled=True, pit_window=3,
        )
    assert verify_factor_causality(fac, use_cache=False).status == "passed"


def _build_1m_prefix_crypto_slot(
    tmp_path: Path,
    n_bars: int,
    *,
    instruments: tuple[str, ...] = ("BTC-USD",),
    drop_indices: set[int] | None = None,
    nan_indices: set[int] | None = None,
    tag: str = "",
):
    config = load_slot_config(EXAMPLE / "slot.yaml")
    day = "2026-01-05"
    cal = SessionCalendar("crypto_utc", day, day, custom_sessions=config.calendar.options["custom_sessions"])
    slots = BarSchedule(cal, "1min", view="ETH", bucket_strategy="segment_anchored").for_session(day)
    rows = []
    for inst_idx, inst in enumerate(instruments):
        for idx, ts in enumerate(slots["start_utc"].iloc[:n_bars]):
            if drop_indices and idx in drop_indices:
                continue
            base = 100.0 + 10.0 * inst_idx + 0.1 * idx + np.sin(idx * 0.2)
            rows.append({
                "time": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "instrument_id": inst,
                "open": base,
                "high": base + 0.5,
                "low": base - 0.5,
                "close": np.nan if (nan_indices and idx in nan_indices) else (base + 0.1),
                "volume": 10.0 + idx,
            })
    data_dir = tmp_path / f"prefix_{n_bars}_{tag}"
    data_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(data_dir / "bars.csv", index=False)
    universe_opts = dict(config.universe.options)
    universe_opts["instruments"] = {
        inst: {"asset_class": "crypto", "currency": "USD", "lot_size": 1, "contract_multiplier": 1.0}
        for inst in instruments
    }
    universe_opts["universes"] = {"spot": list(instruments)}
    bar_opts = {
        **config.bar_feed.options,
        "frequency": "1min",
        "timestamp_anchor": "bar_start",
        "column_mapping": {
            "time": "timestamp", "instrument_id": "instrument_id",
            "open": "open", "high": "high", "low": "low", "close": "close", "volume": "volume",
        },
        "paths": ["bars.csv"],
    }
    bar_opts.pop("instrument_id", None)
    cfg = replace(
        config,
        calendar=replace(config.calendar, options={**config.calendar.options, "start": day, "end": day}),
        bar_feed=ProviderConfig("csv_files", bar_opts),
        universe=ProviderConfig("static", universe_opts),
        aux_features=ProviderConfig("none", {}),
        execution_profile=ExecutionProfile("open", "close", 1, -1, "decimal", "endpoints_only", "cross_session"),
    )
    return build_slot_from_config(cfg, base_dir=data_dir)


class _PrefixLookaheadReturnFactor(FactorBase):
    CAUSAL_VECTORIZED = True

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        ordered = data.sort_values(["instrument_id", "timestamp_utc"])
        vals = ordered.groupby("instrument_id", sort=False)["close"].shift(-1) / ordered["close"] - 1.0
        return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=vals.reindex(data.index))


class _PrefixCausalReturnFactor(FactorBase):
    CAUSAL_VECTORIZED = True

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        ordered = data.sort_values(["instrument_id", "timestamp_utc"])
        vals = ordered.groupby("instrument_id", sort=False)["close"].shift(1) / ordered["close"] - 1.0
        return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=vals.reindex(data.index))


def test_prefix_coverage_causal_gate_e1_e2_e3_i1_i2(tmp_path: Path) -> None:
    """E1/E2/E3 (I1/I2): restrict gate cutoffs to observed bars across 20 seeds without false rejections."""
    day = "2026-01-05"
    slot_90 = _build_1m_prefix_crypto_slot(tmp_path, 90, tag="e1_90")
    obs_start = pd.Timestamp("2026-01-05T00:00:00+00:00")
    obs_end = pd.Timestamp("2026-01-05T01:29:00+00:00")

    # E1: 90 observed bars on 1440-slot calendar must reject close.shift(-1) for all seeds 0..19.
    for seed in range(20):
        fac = _PrefixLookaheadReturnFactor(
            None, "e1_la", day, day, stock_pool=["BTC-USD"], slot=slot_90,
            data_frequency="1min", analysis_mode="time_series", pit_enabled=False,
        )
        gate = verify_factor_causality(fac, seed=seed, use_cache=False)
        assert gate.causal_passed is False
        assert gate.fast_path_allowed is False
        assert gate.resolved_mode == "pit_replay"
        assert gate.failure_reason == "lookahead_truncation_mismatch"
        assert gate.truncation_cutoffs
        assert all(obs_start <= pd.Timestamp(ts) < obs_end for ts in gate.truncation_cutoffs)

    # E3: legitimate causal return factor passes on the same 90-bar prefix with observed cutoffs only.
    fac_ok = _PrefixCausalReturnFactor(
        None, "e3_ok", day, day, stock_pool=["BTC-USD"], slot=slot_90,
        data_frequency="1min", analysis_mode="time_series", pit_enabled=False,
    )
    gate_ok = verify_factor_causality(fac_ok, seed=42, use_cache=False)
    assert gate_ok.ok is True and gate_ok.causal_passed is True
    assert gate_ok.resolved_mode == "vectorized" and gate_ok.fast_path_allowed is True
    assert gate_ok.truncation_cutoffs and gate_ok.pit_sample_cutoffs
    assert all(obs_start <= pd.Timestamp(ts) < obs_end for ts in gate_ok.truncation_cutoffs)
    assert all(obs_start <= pd.Timestamp(ts) <= obs_end for ts in gate_ok.pit_sample_cutoffs)

    # E2: full 1440-bar slot continues to reject lookahead with lookahead_truncation_mismatch.
    slot_full = _build_1m_prefix_crypto_slot(tmp_path, 1440, tag="e2_full")
    fac_full = _PrefixLookaheadReturnFactor(
        None, "e2_la", day, day, stock_pool=["BTC-USD"], slot=slot_full,
        data_frequency="1min", analysis_mode="time_series", pit_enabled=False,
    )
    gate_full = verify_factor_causality(fac_full, seed=42, use_cache=False)
    assert gate_full.causal_passed is False and gate_full.failure_reason == "lookahead_truncation_mismatch"


def test_sparse_and_boundary_bfill_and_insufficient_cutoffs_e4_i1_i2(tmp_path: Path) -> None:
    """E4 (I1/I2): catch mid-gap/tail bfill and fail closed on 1-2 bar sparse observations."""
    from backtest_and_analysis.evaluation.causal_gate import _find_boundary_cutoffs

    day = "2026-01-05"
    # Direct unit check of _find_boundary_cutoffs for both missing->observed and observed->missing transitions.
    ts_grid = pd.date_range("2026-01-05 00:00", periods=6, freq="1min", tz="UTC")
    clock = pd.DataFrame({
        "timestamp_utc": ts_grid, "instrument_id": "BTC-USD", "signal_available_at": ts_grid,
    })
    grid = pd.DataFrame({
        "timestamp_utc": ts_grid, "instrument_id": "BTC-USD",
        "observed": [True, False, True, True, False, False],
        "close": [10.0, np.nan, 12.0, 13.0, np.nan, np.nan],
    })
    boundaries = _find_boundary_cutoffs(grid, clock, list(ts_grid[:-1]))
    assert boundaries == [ts_grid[0], ts_grid[1], ts_grid[3]]

    # E4 ① middle gap & ② tail NaN catch bfill().
    for tag, kw in (
        ("mid_gap", {"drop_indices": {30, 31, 32}}),
        ("tail_nan", {"nan_indices": {89}}),
    ):
        slot_gap = _build_1m_prefix_crypto_slot(tmp_path, 90, tag=tag, **kw)
        fac_bf = _BfillLookaheadFactor(
            None, f"bf_{tag}", day, day, stock_pool=["BTC-USD"], slot=slot_gap,
            data_frequency="1min", analysis_mode="time_series", pit_enabled=False,
        )
        gate_bf = verify_factor_causality(fac_bf, seed=42, use_cache=False)
        assert gate_bf.causal_passed is False
        assert gate_bf.failure_reason == "lookahead_bfill_nan_probe_mismatch"

    # E4 ③: 1-bar and 2-bar sparse inputs that cannot form two-sided interior cutoffs are rejected directly
    # without pit_replay fallback (even under on_failure="fallback"); 2 distinct timestamps still catch shift(-1).
    for sparse_tag, slot_sparse, pool_sp, panel_dates, panel_closes in (
        ("1_bar", _build_1m_prefix_crypto_slot(tmp_path, 1, tag="sparse_1"), ["BTC-USD"], pd.bdate_range("2026-01-05", periods=1), [10.0]),
        ("2_bar_same_ts", _build_1m_prefix_crypto_slot(tmp_path, 1, instruments=("BTC-USD", "ETH-USD"), tag="sparse_2ts"), ["BTC-USD", "ETH-USD"], pd.bdate_range("2026-01-05", periods=2), [10.0, np.nan]),
    ):
        for on_fail in ("reject", "fallback"):
            fac_sp = _PrefixCausalReturnFactor(
                None, f"sp_{sparse_tag}_{on_fail}", day, day, stock_pool=pool_sp, slot=slot_sparse,
                data_frequency="1min", analysis_mode="time_series", pit_enabled=False,
            )
            gate_sp = verify_factor_causality(fac_sp, seed=42, on_failure=on_fail, use_cache=False)
            validate_causal_gate_evidence(gate_sp.to_dict())
            assert gate_sp.ok is False and gate_sp.causal_passed is False
            assert gate_sp.status == "failed_rejected" and gate_sp.fast_path_allowed is False
            assert gate_sp.resolved_mode == "rejected"
            assert gate_sp.failure_reason == "insufficient_observed_cutoffs"
            assert gate_sp.resolved_reason == "rejected:insufficient_observed_cutoffs"
            assert fac_sp.slot_execution_mode == "auto"

        raw_nb = pd.DataFrame({"date": panel_dates, "code": "000001.XSHE", "close": panel_closes})

        class _SparsePanel(FactorBase):
            CAUSAL_VECTORIZED = True
            def _get_raw_data_for_factor(self): return raw_nb.copy()
            def calculate_factor(self, d): return d.pivot(index="date", columns="code", values="close").sort_index()

        fac_p = _SparsePanel(
            None, f"panel_sp_{sparse_tag}", str(panel_dates[0].date()), str(panel_dates[-1].date()),
            stock_pool=["000001.XSHE"], data_bindings={}, pit_enabled=False,
        )
        gate_p = verify_factor_causality(fac_p, seed=42, on_failure="fallback", use_cache=False)
        assert gate_p.ok is False and gate_p.causal_passed is False
        assert gate_p.resolved_mode == "rejected" and gate_p.fast_path_allowed is False
        assert gate_p.failure_reason == "insufficient_observed_cutoffs"
        assert gate_p.resolved_reason == "rejected_no_pit_replay:insufficient_observed_cutoffs"

    # 2 distinct valid bars still verify interior cutoff t0 and catch shift(-1) lookahead.
    slot_2_valid = _build_1m_prefix_crypto_slot(tmp_path, 2, tag="sparse_2valid")
    fac_2_la = _PrefixLookaheadReturnFactor(
        None, "sp_2_la", day, day, stock_pool=["BTC-USD"], slot=slot_2_valid,
        data_frequency="1min", analysis_mode="time_series", pit_enabled=False,
    )
    gate_2_la = verify_factor_causality(fac_2_la, seed=42, use_cache=False)
    assert gate_2_la.causal_passed is False and gate_2_la.failure_reason == "lookahead_truncation_mismatch"


def _build_us_1m_dyn_slot(tmp_path: Path, n_bars: int, *, tag: str, bar_day: str = "2026-03-02"):
    from data_pipeline.loaders.market_bar_importer import import_market_bars
    from utils.market_db import init_market_db, load_market_db_profile_yaml

    crypto_cfg = load_slot_config(EXAMPLE / "slot.yaml")
    full_spec = {
        "timezone": "America/New_York",
        "weekdays": [0, 1, 2, 3, 4],
        "segments": [{"open": "00:00", "close": "00:00", "open_day_offset": 0, "close_day_offset": 1}],
    }
    day = "2026-03-02"
    cal = SessionCalendar("us_1m_full", bar_day, bar_day, custom_sessions=full_spec)
    ts_list = list(BarSchedule(cal, "1min", view="ETH", bucket_strategy="segment_anchored").for_session(bar_day)["start_utc"])
    work = tmp_path / tag
    work.mkdir(parents=True, exist_ok=True)
    db_path = work / "us_1m.duckdb"
    profile = replace(
        load_market_db_profile_yaml(REPO_ROOT / "config/market_databases/us_equity.yaml"),
        frequencies=("1d", "1min"), calendar_source="custom_sessions", calendar_id="us_1m_full", profile_hash="",
    )
    init_market_db(db_path, profile)
    rows = [
        {
            "timestamp_utc": ts, "instrument_id": "AAPL.XNAS", "frequency": "1min",
            "open": 100.0 + i, "high": 101.0 + i, "low": 99.0 + i,
            "close": 100.0 + i + np.sin(i * 0.2), "volume": 100.0 + i, "factor": 1.0,
            "source": "syn", "data_version": "v1",
        }
        for i, ts in enumerate(ts_list[:n_bars])
    ]
    meta = pd.DataFrame([{
        "instrument_id": "AAPL.XNAS", "exchange": "XNAS", "asset_class": "equity",
        "calendar_id": "us_1m_full", "rth_reference_calendar": "XNYS",
        "custom_sessions": json.dumps(full_spec), "timezone": "America/New_York",
        "price_adjustment": "split_dividend_factor",
    }])
    with duckdb.connect(str(db_path)) as conn:
        import_market_bars(conn, pd.DataFrame(rows), meta)
        conn.execute(
            "CREATE VIEW us_1m_bars AS SELECT instrument_id, timestamp_utc, open, high, low, close, volume, factor FROM market_bars_1min"
        )
    slot = build_slot_from_config(
        replace(
            crypto_cfg,
            schema_version=1, slot_id=f"us_1m_{tag}",
            calendar=ProviderConfig("custom_sessions", {
                "calendar_id": "us_1m_full", "start": day, "end": day, "custom_sessions": full_spec,
            }),
            bar_feed=ProviderConfig("duckdb_table", {
                "path": str(db_path), "table": "us_1m_bars", "frequency": "1min",
                "timestamp_anchor": "bar_start", "source_timezone": "America/New_York",
                "volume_mode": "interval", "data_version": "v1",
                "column_mapping": {
                    "timestamp_utc": "timestamp",
                    **{k: k for k in ("instrument_id", "open", "high", "low", "close", "volume")},
                },
            }),
            universe=ProviderConfig("static", {"instruments": {"AAPL.XNAS": {"asset_class": "equity", "currency": "USD"}}}),
            aux_features=ProviderConfig("none"), microstructure=ProviderConfig("open"),
            execution_profile=ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session"),
            market_domain="us_equity",
        ),
        base_dir=work,
    )
    return slot, ts_list


def test_dynamic_bar_use_slot_clock_prefix_coverage_e5_i1_i2(tmp_path: Path) -> None:
    """E5 (I1/I2): dynamic bar path (use_slot_clock=True) restricts cutoffs to observed prefix."""
    day = "2026-03-02"
    slot_90, ts_list = _build_us_1m_dyn_slot(tmp_path, 90, tag="dyn_90")
    obs_start, obs_end = pd.Timestamp(ts_list[0]), pd.Timestamp(ts_list[89])

    fac_la = _PrefixLookaheadReturnFactor(
        None, "e5_la", day, day, stock_pool=["AAPL.XNAS"], slot=slot_90,
        data_frequency="1min", analysis_mode="time_series", session_view="ETH", pit_enabled=True,
    )
    gate_la = verify_factor_causality(fac_la, seed=42, use_cache=False)
    assert gate_la.causal_passed is False and gate_la.failure_reason == "lookahead_truncation_mismatch"
    assert gate_la.truncation_cutoffs
    assert all(obs_start <= pd.Timestamp(ts) < obs_end for ts in gate_la.truncation_cutoffs)

    fac_ok = _PrefixCausalReturnFactor(
        None, "e5_ok", day, day, stock_pool=["AAPL.XNAS"], slot=slot_90,
        data_frequency="1min", analysis_mode="time_series", session_view="ETH", pit_enabled=True,
    )
    gate_ok = verify_factor_causality(fac_ok, seed=42, use_cache=False)
    assert gate_ok.ok is True and gate_ok.causal_passed is True
    assert gate_ok.truncation_cutoffs
    assert all(obs_start <= pd.Timestamp(ts) < obs_end for ts in gate_ok.truncation_cutoffs)

    slot_1, _ = _build_us_1m_dyn_slot(tmp_path, 1, tag="dyn_1")
    fac_1 = _PrefixCausalReturnFactor(
        None, "e5_1", day, day, stock_pool=["AAPL.XNAS"], slot=slot_1,
        data_frequency="1min", analysis_mode="time_series", session_view="ETH", pit_enabled=True,
    )
    gate_1 = verify_factor_causality(fac_1, seed=42, on_failure="fallback", use_cache=False)
    assert gate_1.ok is False and gate_1.causal_passed is False
    assert gate_1.resolved_mode == "rejected" and gate_1.failure_reason == "insufficient_observed_cutoffs"
    assert fac_1.slot_execution_mode == "auto"


def test_causal_gate_cache_invalidates_across_gate_code_edits_e6(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E6: causal_gate_v2 cache key hashes causal_gate.py bytes so stale pre-fix passes cannot be reused."""
    from backtest_and_analysis.evaluation import causal_gate_cache as cgc

    assert any(p.name == "causal_gate.py" for p in cgc._CORE_FILES)
    slot_90 = replace(_build_1m_prefix_crypto_slot(tmp_path, 90, tag="e6_cache"), slot_data_fingerprint="prefix-e6-fp-v1")
    cache_dir = tmp_path / "gate_cache"
    day = "2026-01-05"
    fpy = tmp_path / "e6_prefix_factor.py"
    fac_cls, _ = _write_and_load_factor(
        fpy,
        "import pandas as pd\n"
        "from utils.factor_base import FactorBase\n"
        "class E6PrefixLookaheadFactor(FactorBase):\n"
        "    CAUSAL_VECTORIZED = True\n"
        "    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:\n"
        "        ordered = data.sort_values(['instrument_id', 'timestamp_utc'])\n"
        "        vals = ordered.groupby('instrument_id', sort=False)['close'].shift(-1) / ordered['close'] - 1.0\n"
        "        return ordered[['timestamp_utc', 'instrument_id']].assign(factor_value=vals.reindex(data.index))\n",
    )
    fac = fac_cls(
        None, "e6_la", day, day, stock_pool=["BTC-USD"], slot=slot_90,
        data_frequency="1min", analysis_mode="time_series", pit_enabled=False, cache_dir=str(cache_dir),
    )
    key_kwargs = dict(
        schema_version=CAUSAL_GATE_SCHEMA_VERSION, requested_mode="auto", candidate_mode="vectorized",
        n_truncations=3, n_pit_samples=5, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
        chunk_size=None, has_pit_fallback=True, has_rev=False, rev_reason="immutable_no_revision",
    )
    cur_key = cgc.build_causal_gate_cache_key(fac, **key_kwargs)
    assert cur_key is not None

    orig_sha = cgc._sha256
    cg_path = cgc._CORE_FILES[0].resolve()
    with monkeypatch.context() as mp:
        mp.setattr(
            cgc,
            "_sha256",
            lambda val: "0" * 64 if isinstance(val, Path) and val.resolve() == cg_path else orig_sha(val),
        )
        stale_key = cgc.build_causal_gate_cache_key(fac, **key_kwargs)
    assert stale_key is not None and stale_key != cur_key

    stale_dir = cache_dir / cgc._CACHE_SUBDIR
    stale_dir.mkdir(parents=True, exist_ok=True)
    fake_pass_payload = {
        "cache_schema": cgc._CACHE_SCHEMA,
        "cache_key": stale_key,
        "verified_prepared_chunk_sizes": None,
        "gate_result": {
            "schema_version": CAUSAL_GATE_SCHEMA_VERSION, "ok": True, "causal_passed": True, "status": "passed",
            "factor_name": "e6_la", "factor_class": f"{fac_cls.__module__}.{fac_cls.__qualname__}",
            "fast_path_requested": True, "fast_path_allowed": True, "requested_mode": "auto",
            "candidate_mode": "vectorized", "resolved_mode": "vectorized", "resolved_reason": "auto_causal_vectorized",
            "historical_revision": False, "historical_revision_reason": "immutable_no_revision",
            "checks_performed": ["random_time_truncation"], "seed": 42,
            "truncation_cutoffs": [], "pit_sample_cutoffs": [], "max_abs_diff": 0.0, "nan_mismatch_count": 0,
            "failure_reason": None, "mismatched_samples": [], "elapsed_sec": 0.01, "price_scale_invariant": None,
        },
    }
    (stale_dir / f"{stale_key}.json").write_text(json.dumps(fake_pass_payload), encoding="utf-8")

    gate = verify_factor_causality(fac, cache_dir=cache_dir, use_cache=True)
    assert gate.causal_passed is False and gate.resolved_mode == "pit_replay"
    assert gate.failure_reason == "lookahead_truncation_mismatch"


def test_panel_observed_cutoffs_stay_on_calendar() -> None:
    """B2 (I1/I2): panel observed cutoffs stay intersected with the declared trading calendar."""
    from calendar_test_support import synthetic_calendar

    class Daily(FactorBase):
        CAUSAL_VECTORIZED = True
        OUTPUT_FREQUENCY = "daily"
        def _get_raw_data_for_factor(self):
            return pd.DataFrame({"date": pd.date_range("2026-01-09", periods=4), "code": "000001.XSHE", "close": [10.0, 11.0, 12.0, 13.0]})
        def calculate_factor(self, d): return d.pivot(index="date", columns="code", values="close")

    f = Daily(None, "cal", "2026-01-09", "2026-01-12", stock_pool=["000001.XSHE"], data_bindings={}, pit_enabled=False, session_calendar=synthetic_calendar("2026-01-05", "2026-01-12"))
    g = verify_factor_causality(f, use_cache=False)
    assert g.ok is True and g.causal_passed is True and g.truncation_cutoffs == ("2026-01-09T00:00:00",)


def test_inferred_daily_rejects_one_observed_session() -> None:
    """B2 (I1/I2): inferred daily realignment re-checks observed sessions and ignores empty tails."""
    from calendar_test_support import synthetic_calendar

    dates = pd.to_datetime(["2026-01-05 09:30", "2026-01-05 09:35", "2026-01-06 09:30", "2026-01-07 09:30", "2026-01-08 09:30", "2026-01-09 09:30"])
    cal = synthetic_calendar("2026-01-05", "2026-01-12")

    class Daily(FactorBase):
        CAUSAL_VECTORIZED = True
        DATA_FREQUENCY = "5m"
        def __init__(self, *args, closes: list[float], **kwargs):
            self._closes = closes
            super().__init__(*args, **kwargs)
        def _get_raw_data_for_factor(self): return pd.DataFrame({"date": dates[:len(self._closes)], "code": "000001.XSHE", "close": self._closes})
        def calculate_factor(self, d): return d.assign(date=d.date.dt.normalize()).pivot_table(index="date", columns="code", values="close", aggfunc="last", dropna=False)

    f_one = Daily(None, "infer_1", "2026-01-05", "2026-01-09", stock_pool=["000001.XSHE"], data_frequency="5m", data_bindings={}, pit_enabled=False, session_calendar=cal, closes=[10.0, 11.0, np.nan, np.nan, np.nan, np.nan])
    g_one = verify_factor_causality(f_one, on_failure="fallback", use_cache=False)
    assert (g_one.ok, g_one.causal_passed, g_one.resolved_mode, g_one.failure_reason) == (False, False, "rejected", "insufficient_observed_cutoffs")

    f_single = Daily(None, "infer_single", "2026-01-05", "2026-01-05", stock_pool=["000001.XSHE"], data_frequency="5m", data_bindings={}, pit_enabled=False, session_calendar=cal, closes=[10.0, 11.0])
    g_single = verify_factor_causality(f_single, on_failure="fallback", use_cache=False)
    assert (g_single.ok, g_single.causal_passed, g_single.resolved_mode, g_single.failure_reason) == (False, False, "rejected", "insufficient_observed_cutoffs")

    f_two = Daily(None, "infer_2", "2026-01-05", "2026-01-09", stock_pool=["000001.XSHE"], data_frequency="5m", data_bindings={}, pit_enabled=False, session_calendar=cal, closes=[10.0, 11.0, 12.0, np.nan, np.nan, np.nan])
    g_two = verify_factor_causality(f_two, use_cache=False)
    assert g_two.ok is True and g_two.causal_passed is True and g_two.truncation_cutoffs == ("2026-01-05T00:00:00",)


@pytest.mark.parametrize("route", ["empty_panel", "empty_slot_clock", "empty_dynamic_raw"])
def test_zero_observation_inputs_reject_without_fallback(tmp_path: Path, route: str) -> None:
    """B3 (I1): empty panel, empty slot clock, and empty dynamic raw fail closed without pit_replay."""
    if route == "empty_panel":
        class Empty(FactorBase):
            CAUSAL_VECTORIZED = True
            def _get_raw_data_for_factor(self):
                return pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "code": pd.Series(dtype=str), "close": pd.Series(dtype=float)})
            def calculate_factor(self, d): return d.pivot(index="date", columns="code", values="close")
        fac = Empty(None, "empty", "2026-01-05", "2026-01-09", stock_pool=["000001.XSHE"], data_bindings={}, pit_enabled=False)
    elif route == "empty_slot_clock":
        class EmptyClockFactor(_PrefixCausalReturnFactor):
            def _slot_clock(self) -> pd.DataFrame: return pd.DataFrame(columns=["instrument_id", "timestamp_utc", "signal_available_at"])
        fac = EmptyClockFactor(None, "empty_clk", "2026-01-05", "2026-01-05", stock_pool=["BTC-USD"], slot=_build_1m_prefix_crypto_slot(tmp_path, 2, tag="e_clk"), data_frequency="1min", analysis_mode="time_series", pit_enabled=False)
    else:
        slot_0, _ = _build_us_1m_dyn_slot(tmp_path, 1, tag="dyn_0", bar_day="2026-03-03")
        fac = _PrefixCausalReturnFactor(None, "empty_dyn", "2026-03-02", "2026-03-02", stock_pool=["AAPL.XNAS"], slot=slot_0, data_frequency="1min", analysis_mode="time_series", session_view="ETH", pit_enabled=True)

    gate = verify_factor_causality(fac, on_failure="fallback", use_cache=False)
    validate_causal_gate_evidence(gate.to_dict())
    assert (gate.ok, gate.causal_passed, gate.resolved_mode, gate.failure_reason) == (False, False, "rejected", "insufficient_observed_cutoffs")
    assert fac.slot_execution_mode == "auto"




def test_resolve_factor_db_context_forwards_matching_data_bindings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """forward data_bindings only when the resolved DB matches QUANT_DATA_BINDINGS.input_db."""
    from tools.agent_harness.handlers.causal_gate import _resolve_factor_db_context

    bound_db = tmp_path / "bound.duckdb"
    other_db = tmp_path / "other.duckdb"
    contract = {
        "input_db": str(bound_db),
        "inputs": {"price_data_daily": {"role": "input", "table": "price_data_daily", "version": "v1"}},
    }
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({**contract, "market_dbs": {"cn_equity_jq_v1": str(bound_db)}}))

    assert _resolve_factor_db_context(slot_db=None, market_db=None) == (None, None)
    assert _resolve_factor_db_context(slot_db=str(bound_db), market_db=None) == (str(bound_db.resolve()), contract)
    assert _resolve_factor_db_context(slot_db=None, market_db="cn_equity_jq_v1") == (str(bound_db.resolve()), contract)
    assert _resolve_factor_db_context(slot_db=str(other_db), market_db=None) == (str(other_db.resolve()), None)






@pytest.mark.parametrize("oob_side", ["right", "left"])
def test_observed_panel_outside_calendar_fails_closed(oob_side: str) -> None:
    """(B3/I2): observed bars outside declared calendar fail closed while observed=False aux dates pass."""
    from types import SimpleNamespace
    from backtest_and_analysis.evaluation.causal_gate import _prepare_panel_verification_context
    from utils.session_calendar import CalendarCoverageError, SessionCalendar

    cal = SessionCalendar("XSHG", "2024-01-02", "2024-01-04")
    f = SimpleNamespace(session_calendar=cal, OUTPUT_FREQUENCY="daily")
    oob_date = "2024-01-05" if oob_side == "right" else "2023-12-29"
    dates = ["2024-01-02", "2024-01-03", "2024-01-04", oob_date] if oob_side == "right" else [oob_date, "2024-01-02", "2024-01-03", "2024-01-04"]
    raw_oob = pd.DataFrame(
        {
            "date": pd.to_datetime(dates),
            "code": ["A"] * 4,
            "close": [10.0, 11.0, 12.0, 13.0],
            "observed": [True] * 4,
        }
    )
    with pytest.raises(CalendarCoverageError):
        _prepare_panel_verification_context(
            f, raw_oob, n_truncations=2, rng=np.random.default_rng(1), pit_enabled=False, pit_factor_col="factor"
        )

    raw_aux = pd.DataFrame(
        {
            "date": pd.to_datetime(["2023-12-29", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-06", "2024-01-05"]),
            "code": ["A"] * 6,
            "close": [np.nan, 10.0, 11.0, 12.0, np.nan, np.nan],
            "observed": [False, True, True, True, False, False],
        }
    )
    ctx = _prepare_panel_verification_context(
        f, raw_aux, n_truncations=2, rng=np.random.default_rng(1), pit_enabled=False, pit_factor_col="factor"
    )
    assert ctx["cutoffs"] == list(pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]))




def _create_side_channel_test_db(db_path: Path) -> None:
    from calendar_test_support import seed_calendar
    from market_db_samples import declare_market_db

    dates = pd.bdate_range("2024-01-02", "2024-01-16")
    rows_d = [(d.date(), c, 10.0 + i * 0.1, 10.0 + i * 0.1, 10.0 + i * 0.1, 10.0 + i * 0.1, 100.0, 1000.0, 1.0, 0) for i, d in enumerate(dates) for c in ("000001.XSHE", "600000.XSHG")]
    rows_5m = [(f"{d:%Y-%m-%d} {tm}", c, 10.0 + i * 0.1, 10.0 + i * 0.1, 10.0 + i * 0.1, 10.0 + i * 0.1, 100, 1000.0, 1.0) for i, d in enumerate(dates) for tm in ("09:35:00", "15:00:00") for c in ("000001.XSHE", "600000.XSHG")]
    with duckdb.connect(str(db_path)) as conn:
        declare_market_db(conn, "cn_equity"); seed_calendar(conn, "2024-01-01", "2024-01-31")
        conn.execute("CREATE TABLE price_data_daily (date DATE, stock_code VARCHAR, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, money DOUBLE, factor DOUBLE, paused BIGINT)")
        conn.executemany("INSERT INTO price_data_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows_d)
        conn.execute("CREATE TABLE price_data_5m (date TIMESTAMP, stock_code VARCHAR, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume BIGINT, money DOUBLE, factor DOUBLE)")
        conn.executemany("INSERT INTO price_data_5m VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows_5m)
        conn.execute("CREATE TABLE dividend_events (stock_code VARCHAR, a_ex_dividend_date DATE, bonus_ratio_rmb DOUBLE)")
        conn.execute("INSERT INTO dividend_events VALUES ('000001.XSHE', DATE '2024-01-04', 10.0)")


def _probe_side_db(self_obj: FactorBase, db_path: Path, *, bare: bool = False, swallow: bool = False, via_framework: bool = False) -> None:
    from utils.data_store import connect_read_only
    try:
        if via_framework:
            self_obj._fetch_raw_data(["close"], table_name="price_data_daily")
        elif bare:
            with duckdb.connect(str(db_path), read_only=True) as conn: conn.execute("SELECT COUNT(*) FROM dividend_events").fetchone()
        else:
            with connect_read_only(db_path) as conn: conn.execute("SELECT COUNT(*) FROM dividend_events").fetchone()
    except Exception:
        if not swallow: raise


def _assert_side_channel_rejected(res: CausalGateResult) -> None:
    assert (res.ok, res.causal_passed, res.status, res.resolved_mode, res.failure_reason) == (False, False, "failed_rejected", "rejected", "unverifiable_side_channel_db_read")
    assert "side_channel_db_read_guard" in res.checks_performed
    validate_causal_gate_evidence(res.to_dict())


@pytest.mark.parametrize("surface", [
    "calc_connect_read_only", "calc_swallow_connect_read_only", "calc_swallow_bare_duckdb_connect",
    "calc_via_fetch_raw_data", "cache_inputs_connect_read_only", "cache_inputs_via_fetch_raw_data",
    "prepared_chunk_spec_db_read", "prepare_chunk_swallow_db_read", "calculate_prepared_via_fetch_raw",
    "custom_raw_connect_ro", "custom_raw_bare_swallow", "custom_bars_connect_ro", "custom_bars_bare_swallow",
])
def test_causal_gate_rejects_panel_side_channel_db_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, surface: str) -> None:
    """(C3-C5): reject side-channel DB reads in panel/dynamic-bar compute, cache, prepared, and reader hooks."""
    monkeypatch.delenv("QUANT_DATA_BINDINGS", raising=False)
    db_path, cache_dir, is_bars = tmp_path / "side_channel.duckdb", tmp_path / "gate_cache", surface.startswith("custom_bars")
    _create_side_channel_test_db(db_path)
    _calc_prep = lambda df: df.pivot(index="date", columns="code", values="close")

    class _AttackPanelFactor(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self):
            df = self._fetch_raw_data(["close"], table_name="price_data_daily")
            if surface.startswith("custom_raw"): _probe_side_db(self, db_path, bare="bare" in surface, swallow="swallow" in surface)
            return df
        if is_bars:
            def _fetch_market_bars(self, *args, **kwargs):
                bars = super()._fetch_market_bars(*args, **kwargs)
                _probe_side_db(self, db_path, bare="bare" in surface, swallow="swallow" in surface)
                return bars
        def _get_cache_inputs(self) -> dict[str, Any]:
            if surface.startswith("cache_inputs_"): _probe_side_db(self, db_path, via_framework=surface.endswith("fetch_raw_data"))
            return {"surface": surface}
        def _get_prepared_stock_chunk_spec(self):
            if surface == "prepared_chunk_spec_db_read": _probe_side_db(self, db_path)
            elif surface == "prepare_chunk_swallow_db_read": return (lambda c: (_probe_side_db(self, db_path, swallow=True), c)[1], _calc_prep, "panel", 1)
            elif surface == "calculate_prepared_via_fetch_raw": return (lambda c: c, lambda p: (_probe_side_db(self, db_path, via_framework=True), _calc_prep(p))[1], "panel", 1)
            return None
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            if surface.startswith("calc_"): _probe_side_db(self, db_path, bare="bare" in surface, swallow="swallow" in surface, via_framework=surface.endswith("fetch_raw_data"))
            return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"]) if is_bars else data.pivot(index="date", columns="code", values="close")

    factor = _AttackPanelFactor(
        None, f"atk_{surface}", "2024-01-02", "2024-01-16", stock_pool=["000001.XSHE", "600000.XSHG"],
        duckdb_path=str(db_path), data_bindings={}, use_duckdb_cache=False, cache_dir=str(cache_dir), slot=None,
        data_frequency="5m" if is_bars else "daily", analysis_mode="time_series" if is_bars else None, pit_enabled=not is_bars,
    )
    try:
        res = verify_factor_causality(factor, n_truncations=2, use_cache=surface.startswith("cache_inputs_"))
    finally:
        factor.close()
    _assert_side_channel_rejected(res)
    assert not any(cache_dir.rglob("*.json"))


@pytest.mark.parametrize("slot_case", ["init_incremental_state", "step_incremental", "legal_panel"])
def test_causal_gate_side_channel_slot_and_legal_baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, slot_case: str) -> None:
    """(C4/C6): reject incremental DB hooks and verify legal _fetch_raw_data panel passes."""
    from utils.data_store import connect_read_only
    if slot_case == "legal_panel":
        monkeypatch.delenv("QUANT_DATA_BINDINGS", raising=False)
        db_path = tmp_path / "legal_panel.duckdb"
        _create_side_channel_test_db(db_path)
        class _LegalFactor(FactorBase):
            CAUSAL_VECTORIZED = True
            def _get_raw_data_for_factor(self): return self._fetch_raw_data(["close"], table_name="price_data_daily")
            def calculate_factor(self, data): return data.pivot(index="date", columns="code", values="close")
        factor = _LegalFactor(None, "legal_panel", "2024-01-02", "2024-01-16", stock_pool=["000001.XSHE", "600000.XSHG"], duckdb_path=str(db_path), data_bindings={}, use_duckdb_cache=False, cache_dir=str(tmp_path / "legal_cache"), slot=None)
        try: res = verify_factor_causality(factor, n_truncations=2, use_cache=True)
        finally: factor.close()
        assert (res.ok, res.causal_passed, res.status, res.resolved_mode) == (True, True, "passed", "vectorized")
        with connect_read_only(db_path) as conn: assert conn.execute("SELECT COUNT(*) FROM price_data_daily").fetchone()[0] > 0
        return
    slot, _ = _build_dense_declarative_slot(tmp_path / f"slot_{slot_case}", frequency="60min")
    db_extra = tmp_path / "extra.duckdb"
    with duckdb.connect(str(db_extra)) as conn:
        conn.execute("CREATE TABLE dividend_events (x INTEGER); INSERT INTO dividend_events VALUES (1)")
    class _SlotCheater(FactorBase):
        def calculate_factor(self, data): return data[["timestamp_utc", "instrument_id"]].assign(factor_value=data["close"])
        def init_incremental_state(self):
            if slot_case == "init_incremental_state": _probe_side_db(self, db_extra, bare=True, swallow=True)
            return {}
        def step_incremental(self, state, bar_slice):
            if slot_case == "step_incremental": _probe_side_db(self, db_extra, bare=True, swallow=True)
            return bar_slice[["timestamp_utc", "instrument_id"]].assign(factor_value=bar_slice["close"])
    factor = _SlotCheater(None, f"slot_{slot_case}", "2026-01-05", "2026-01-06", stock_pool=["BTC-USD", "ETH-USD"], slot=slot, data_frequency="60min", analysis_mode="time_series", slot_execution_mode="incremental", cache_dir=None)
    try: res = verify_factor_causality(factor, requested_mode="incremental", n_truncations=2, use_cache=False)
    finally: factor.close()
    _assert_side_channel_rejected(res)


def test_side_channel_db_guard_b1_concurrent_and_b2_preheld_conn_and_b3_cache_sticky(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """(B1-B3): refcounted concurrent guard, existing-connection/slot boundaries, and sticky cache checks."""
    import threading
    from utils.data_store import SideChannelDbReadError, side_channel_db_guard

    monkeypatch.delenv("QUANT_DATA_BINDINGS", raising=False)
    db_path = tmp_path / "b123.duckdb"
    _create_side_channel_test_db(db_path)

    barrier, b_err = threading.Barrier(2), []
    def _wa():
        with side_channel_db_guard(): barrier.wait(timeout=5)
    def _wb():
        with side_channel_db_guard() as st:
            barrier.wait(timeout=5); ta.join(timeout=5)
            try: duckdb.connect(str(db_path), read_only=True)
            except SideChannelDbReadError: b_err.append(st.tripped)
    ta, tb = threading.Thread(target=_wa), threading.Thread(target=_wb)
    ta.start(); tb.start(); tb.join(timeout=5)
    assert b_err == [True]
    with duckdb.connect(str(db_path), read_only=True) as conn: assert conn.execute("SELECT COUNT(*) FROM dividend_events").fetchone()[0] == 1

    with duckdb.connect(str(db_path), read_only=True) as pre_conn:
        for mode in ("calc_preheld_swallow", "calc_aux_reader", "calc_feed_reader", "raw_extra_conn", "raw_db_conn_swallow"):
            class _ConnCheater(FactorBase):
                CAUSAL_VECTORIZED = True
                def __init__(self, *a, **kw):
                    super().__init__(*a, **kw)
                    if mode == "raw_extra_conn": self._extra_conn = pre_conn
                def _get_raw_data_for_factor(self):
                    df = self._fetch_raw_data(["close"], table_name="price_data_daily")
                    if mode == "raw_extra_conn": self._extra_conn.execute("SELECT COUNT(*) FROM dividend_events").fetchone()
                    elif mode == "raw_db_conn_swallow":
                        try: self.db_connection.execute("SELECT COUNT(*) FROM dividend_events").fetchone()
                        except Exception: pass
                    return df
                def calculate_factor(self, data):
                    try:
                        if mode == "calc_preheld_swallow": self.db_connection.execute("SELECT COUNT(*) FROM dividend_events").fetchone()
                        elif mode == "calc_aux_reader": self.slot.aux_features.read_factor_panel(self, ["close"], "date", "stock_code", "price_data_daily", "")
                        elif mode == "calc_feed_reader": self.slot.bar_feed.read_factor_panel(self, ["close"], "date", "stock_code", "price_data_daily", "")
                    except Exception:
                        if mode != "calc_preheld_swallow": raise
                    return data.pivot(index="date", columns="code", values="close")
            fb2 = _ConnCheater(pre_conn, f"b2_{mode}", "2024-01-02", "2024-01-16", stock_pool=["000001.XSHE", "600000.XSHG"], data_bindings={}, use_duckdb_cache=False, cache_dir=None)
            _assert_side_channel_rejected(verify_factor_causality(fb2, n_truncations=2, use_cache=False)); fb2.close()

        class _LegalPreConn(FactorBase):
            CAUSAL_VECTORIZED = True
            def _get_raw_data_for_factor(self): return self._fetch_raw_data(["close"], table_name="price_data_daily")
            def calculate_factor(self, data): return data.pivot(index="date", columns="code", values="close")
        f_legal = _LegalPreConn(pre_conn, "b2_legal", "2024-01-02", "2024-01-16", stock_pool=["000001.XSHE", "600000.XSHG"], data_bindings={}, use_duckdb_cache=False, cache_dir=None)
        try:
            r_legal = verify_factor_causality(f_legal, n_truncations=2, use_cache=False)
            assert (r_legal.ok, r_legal.causal_passed, r_legal.status, r_legal.resolved_mode) == (True, True, "passed", "vectorized")
        finally: f_legal.close()

        from backtest_and_analysis.evaluation.causal_gate import _guard_side_channel_db_reads
        from utils.duckdb_adapter import get_data_adapter
        s_adapter = get_data_adapter(duckdb_path=str(db_path), data_bindings={}, use_cache=False)
        raw_ac, bar_res = s_adapter._get_connection(), threading.Barrier(2)
        fa = _LegalPreConn(pre_conn, "sa", "2024-01-02", "2024-01-16", stock_pool=["000001.XSHE", "600000.XSHG"], data_bindings={}, use_duckdb_cache=False, cache_dir=None)
        fb = _LegalPreConn(None, "sb", "2024-01-02", "2024-01-16", stock_pool=["000001.XSHE", "600000.XSHG"], slot=fa.slot, use_duckdb_cache=False, cache_dir=None)
        s_slot, fa._duckdb_adapter, fb._duckdb_adapter = fa.slot, s_adapter, s_adapter
        caught: list[bool] = []
        def _ga():
            with side_channel_db_guard() as sa, _guard_side_channel_db_reads(fa, sa): bar_res.wait(timeout=5)
        def _gb():
            with side_channel_db_guard() as sb, _guard_side_channel_db_reads(fb, sb):
                bar_res.wait(timeout=5); t_ga.join(timeout=5)
                for fn in (lambda: s_slot.bar_feed.connection.execute("SELECT 1").fetchone(), lambda: s_adapter._conn.execute("SELECT 1").fetchone()):
                    try: fn()
                    except SideChannelDbReadError: caught.append(sb.tripped)
        t_ga, t_gb = threading.Thread(target=_ga), threading.Thread(target=_gb)
        t_ga.start(); t_gb.start(); t_gb.join(timeout=5)
        assert caught == [True, True] and s_slot.bar_feed.connection is pre_conn and s_adapter._conn is raw_ac
        assert pre_conn.execute("SELECT 1").fetchone() == (1,) and raw_ac.execute("SELECT 1").fetchone() == (1,)
        fa.close(); fb.close(); s_adapter.close()

        from types import SimpleNamespace
        from utils.data_store import (
            _GuardedConnectionProxy,
            _restore_factor_conn_attrs,
            _wrap_factor_conn_attrs,
            guard_connection_proxy,
            trusted_framework_db_read,
        )
        with side_channel_db_guard() as st_t2:
            proxy = guard_connection_proxy(pre_conn)
            with trusted_framework_db_read():
                exec_fn, rel, cur = proxy.execute, proxy.sql("SELECT 1"), proxy.cursor()
            t2_caught: list[bool] = []
            for probe_fn in (lambda: exec_fn("SELECT 1"), lambda: rel.fetchall(), lambda: cur.execute("SELECT 1")):
                try: probe_fn()
                except SideChannelDbReadError: t2_caught.append(st_t2.tripped)
            assert t2_caught == [True, True, True]

        with duckdb.connect(":memory:") as orig2:
            holder = SimpleNamespace(connection=pre_conn)
            dummy = SimpleNamespace(slot=SimpleNamespace(bar_feed=holder, aux_features=None))
            s1 = _wrap_factor_conn_attrs(dummy)
            p1 = holder.connection
            assert isinstance(p1, _GuardedConnectionProxy)
            holder.connection = orig2
            s2 = _wrap_factor_conn_attrs(dummy)
            p2 = holder.connection
            assert isinstance(p2, _GuardedConnectionProxy) and p2 is not p1
            _restore_factor_conn_attrs(s1)
            assert holder.connection is p2
            with side_channel_db_guard() as st_t3:
                try: holder.connection.execute("SELECT 1")
                except SideChannelDbReadError: pass
                assert st_t3.tripped is True
            _restore_factor_conn_attrs(s2)
            assert holder.connection is orig2

    for adapter_attr in ("_get_connection", "_conn"):
        class _AdapterConnCheater(FactorBase):
            CAUSAL_VECTORIZED = True
            def _get_raw_data_for_factor(self):
                df = self._fetch_raw_data(["close"], table_name="price_data_daily")
                conn_obj = self._duckdb_adapter._get_connection() if adapter_attr == "_get_connection" else self._duckdb_adapter._conn
                conn_obj.execute("SELECT COUNT(*) FROM dividend_events").fetchone()
                return df
            def calculate_factor(self, data): return data.pivot(index="date", columns="code", values="close")
        fa_chk = _AdapterConnCheater(None, f"b2_{adapter_attr}", "2024-01-02", "2024-01-16", stock_pool=["000001.XSHE", "600000.XSHG"], duckdb_path=str(db_path), data_bindings={}, use_duckdb_cache=False, cache_dir=None)
        assert fa_chk._duckdb_adapter._conn is None
        _assert_side_channel_rejected(verify_factor_causality(fa_chk, n_truncations=2, use_cache=False)); fa_chk.close()

    dates, stocks, mg_db, _ = _setup_managed_gate(tmp_path)
    extra_b3 = (
        "CALLS, MODE = {'c': 0}, 'post'\n"
        "def _probe(s):\n    from utils.data_store import connect_read_only\n    try:\n"
        "        if MODE == 'post':\n            with connect_read_only(s.duckdb_path) as c: c.execute('SELECT 1').fetchone()\n"
        "        else: s._fetch_raw_data(['close'], table_name='price_data')\n    except Exception: pass\n"
    )
    f_cls, f_mod = _write_and_load_factor(tmp_path / "b3_mod.py", extra_b3 + _factor_src(
        extra="def _get_cache_inputs(self):\n        if MODE == 'post':\n            CALLS['c'] += 1\n            if CALLS['c'] >= 2: _probe(self)\n        return {'m': 1}\n"
              "    def _get_prepared_stock_chunk_spec(self):\n"
              "        try:\n            v = open(f'{self.cache_dir}.flag').read()\n            open(f'{self.cache_dir}.flag', 'w').write('1')\n"
              "            if v == '1': _probe(self)\n        except FileNotFoundError: pass\n        return None\n"
    ))
    try:
        for b3_mode in ("post", "hit"):
            f_mod.MODE, f_mod.CALLS["c"], cdir = b3_mode, 0, tmp_path / f"c_{b3_mode}"
            if b3_mode == "hit":
                assert _gate_call(f_cls, "b3w", (dates, stocks, mg_db, cdir), pit_enabled=False)[0].ok is True
                assert list((cdir / "causal_gate_v2").glob("*.json"))
                Path(f"{cdir}.flag").write_text("0", encoding="utf-8")
            chk_res, chk = _gate_call(f_cls, "b3w", (dates, stocks, mg_db, cdir), pit_enabled=False, close=False)
            try: _assert_side_channel_rejected(chk_res); assert getattr(chk, "_causal_gate_passed", None) is False
            finally: chk.close()
            if b3_mode == "post": assert not any(cdir.rglob("*.json"))
    finally:
        sys.modules.pop(f_cls.__module__, None)


@pytest.mark.parametrize("explicit_analysis_mode", [None, "time_series"])
def test_legacy_5m_panel_factor_cli_preserves_panel_route_and_bar_default_i1(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    explicit_analysis_mode: Optional[str],
) -> None:
    """(I1): verify-factor-causality CLI preserves panel route for legacy 5m factors while Bar factors default to time_series."""
    import duckdb
    from market_db_samples import declare_market_db
    from slots.jq_ashare_local import build_jq_ashare_local
    from tools.agent_harness.handlers.causal_gate import _instantiate_gate_factor

    class _Legacy5mDailyPanelFactor(FactorBase):
        CAUSAL_VECTORIZED = True

        def __init__(self, *args, **kwargs):
            kwargs["data_frequency"] = "5m"
            super().__init__(*args, **kwargs)

        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close", "volume"], table_name="price_data_5m")

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            if not {"date", "code"} <= set(data.columns):
                raise KeyError("legacy panel columns date/code required")
            df = data.loc[data["volume"].notna() & (data["close"] > 0)].copy()
            if df["date"].nunique() < 2:
                return pd.DataFrame()
            df["day"] = pd.to_datetime(df["date"]).dt.normalize()
            daily_last = df.sort_values("date").groupby(["day", "code"])["close"].last().unstack("code")
            return daily_last.rolling(2, min_periods=2).mean()

    class _BarNative5mFactor(FactorBase):
        pass

    def _seed_5m(conn: duckdb.DuckDBPyConnection, *, tail_multiplier: float = 1.0) -> None:
        declare_market_db(conn, "cn_equity")
        conn.execute("""CREATE TABLE price_data_5m (
            stock_code VARCHAR, date TIMESTAMP,
            open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
            volume BIGINT, money DOUBLE, factor DOUBLE)""")
        conn.execute("""CREATE TABLE price_data_daily (
            stock_code VARCHAR, date DATE,
            open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
            volume BIGINT, money DOUBLE, factor DOUBLE,
            paused BIGINT, high_limit DOUBLE, low_limit DOUBLE)""")
        rows_5m, rows_d = [], []
        for d_idx, day in enumerate(["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]):
            mult = tail_multiplier if d_idx == 3 else 1.0
            for code, base in [("000001.XSHE", 10.0), ("600000.XSHG", 20.0)]:
                px = (base + d_idx) * mult
                rows_5m.append((code, f"{day} 09:35:00", px, px + 0.1, px - 0.1, px, 100, px * 100, 1.0))
                rows_5m.append((code, f"{day} 14:55:00", px, px + 0.2, px - 0.1, px + 0.1, 200, (px + 0.1) * 200, 1.0))
                rows_d.append((code, day, px, px + 0.2, px - 0.1, px + 0.1, 300, (px + 0.1) * 300, 1.0, 0, px * 1.1, px * 0.9))
        # Suspended NA volume placeholder must work across both bar-grid and panel readers.
        rows_5m.append(("000001.XSHE", "2026-01-06 10:00:00", float("nan"), float("nan"), float("nan"), float("nan"), None, 0.0, 1.0))
        conn.executemany("INSERT INTO price_data_5m VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows_5m)
        conn.executemany("INSERT INTO price_data_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows_d)

    db_file = tmp_path / "cli_legacy.duckdb"
    with duckdb.connect(str(db_file)) as conn_file:
        _seed_5m(conn_file, tail_multiplier=1.0)

    if explicit_analysis_mode is None:
        legacy_py = tmp_path / "legacy_5m_panel_factor.py"
        legacy_py.write_text(
            "import pandas as pd\n"
            "from utils.factor_base import FactorBase\n"
            "class Legacy5mCliFactor(FactorBase):\n"
            "    CAUSAL_VECTORIZED = True\n"
            "    def __init__(self, *args, **kwargs):\n"
            "        kwargs['data_frequency'] = '5m'\n"
            "        super().__init__(*args, **kwargs)\n"
            "    def _get_raw_data_for_factor(self):\n"
            "        return self._fetch_raw_data(['close', 'volume'], table_name='price_data_5m')\n"
            "    def calculate_factor(self, data):\n"
            "        if not {'date', 'code'} <= set(data.columns):\n"
            "            raise KeyError('code/date required')\n"
            "        df = data.loc[data['volume'].notna() & (data['close'] > 0)].copy()\n"
            "        if df['date'].nunique() < 2:\n"
            "            return pd.DataFrame()\n"
            "        df['day'] = pd.to_datetime(df['date']).dt.normalize()\n"
            "        return df.sort_values('date').groupby(['day', 'code'])['close'].last().unstack('code').rolling(2, min_periods=2).mean()\n",
            encoding="utf-8",
        )
        proc = _run_cli_inprocess(
            capsys, monkeypatch,
            "verify-factor-causality",
            "--factor", str(legacy_py),
            "--slot", "jq_ashare_local",
            "--slot-db", str(db_file),
            "--start-date", "2026-01-05",
            "--end-date", "2026-01-08",
            "--instruments", "000001.XSHE,600000.XSHG",
            "--output-root", str(tmp_path / "out_cli"),
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert json.loads(proc.stdout)["metrics"]["causal_gate"]["status"] == "passed"

        # Omitted --analysis-mode still defaults Bar-native factors to time_series bar_grid=True.
        with duckdb.connect(str(db_file), read_only=True) as ro:
            slot_ro = build_jq_ashare_local(ro, start="2026-01-05", end="2026-01-08")
            fake_args = type("Args", (), {"analysis_mode": None, "frequency": None, "view": "ETH", "slot_execution_mode": None})()
            bar_fac = _instantiate_gate_factor(
                _BarNative5mFactor,
                start_date="2026-01-05", end_date="2026-01-08",
                instruments=["000001.XSHE"], slot=slot_ro, frequency="5m", args=fake_args,
            )
            assert bar_fac._frequency_route.bar_grid is True and bar_fac.analysis_mode == "time_series"
            # Explicit canonical --frequency 5min keeps bar_grid=True and analysis_mode=='time_series' even on subclasses overriding _get_raw_data_for_factor.
            class _DualCanonicalPanelFactor(FactorBase):
                def _get_raw_data_for_factor(self) -> pd.DataFrame:
                    return self._fetch_raw_data(["close", "volume"], table_name="price_data_5m")

            class _LegacyDailyPanelFactor(FactorBase):
                def __init__(self, *args, **kwargs):
                    kwargs["data_frequency"] = "daily"
                    super().__init__(*args, **kwargs)

                def _get_raw_data_for_factor(self) -> pd.DataFrame:
                    return self._fetch_raw_data(["close"], table_name="price_data_daily")

            canon_args = type("Args", (), {"analysis_mode": None, "frequency": "5min", "view": "ETH", "slot_execution_mode": None})()
            canon_fac = _instantiate_gate_factor(
                _DualCanonicalPanelFactor,
                start_date="2026-01-05", end_date="2026-01-08",
                instruments=["000001.XSHE"], slot=slot_ro, frequency="5min", args=canon_args,
            )
            assert canon_fac._frequency_route.bar_grid is True and canon_fac.analysis_mode == "time_series"

            daily_fac = _instantiate_gate_factor(
                _LegacyDailyPanelFactor,
                start_date="2026-01-05", end_date="2026-01-08",
                instruments=["000001.XSHE"], slot=slot_ro, frequency="1d", args=fake_args,
            )
            assert daily_fac.analysis_mode == "time_series"

    with duckdb.connect(":memory:") as conn_a, duckdb.connect(":memory:") as conn_b:
        _seed_5m(conn_a, tail_multiplier=1.0)
        _seed_5m(conn_b, tail_multiplier=5.0)
        slot_a = build_jq_ashare_local(conn_a, start="2026-01-05", end="2026-01-08")
        slot_b = build_jq_ashare_local(conn_b, start="2026-01-05", end="2026-01-08")

        if explicit_analysis_mode is None:
            fac_a = _Legacy5mDailyPanelFactor(
                None, "legacy_e1_a", "2026-01-05", "2026-01-08",
                stock_pool=["000001.XSHE", "600000.XSHG"], slot=slot_a,
                data_frequency="1d", analysis_mode=None,
            )
            fac_b = _Legacy5mDailyPanelFactor(
                None, "legacy_e1_b", "2026-01-05", "2026-01-08",
                stock_pool=["000001.XSHE", "600000.XSHG"], slot=slot_b,
                data_frequency="1d", analysis_mode=None,
            )
            assert fac_a._frequency_route.bar_grid is False
            gate_a = verify_factor_causality(fac_a, use_cache=False)
            gate_b = verify_factor_causality(fac_b, use_cache=False)
            assert gate_a.ok is True and gate_b.ok is True
            out_a = fac_a.get_factor_values(force_recalculate=True)
            out_b = fac_b.get_factor_values(force_recalculate=True)
            cutoff = pd.Timestamp("2026-01-07")
            pd.testing.assert_frame_equal(out_a.loc[out_a.index <= cutoff], out_b.loc[out_b.index <= cutoff])
        else:
            bar_fac = _BarNative5mFactor(
                None, "bar_native", "2026-01-05", "2026-01-08",
                stock_pool=["000001.XSHE"], slot=slot_a, data_frequency="5m", analysis_mode=explicit_analysis_mode,
            )
            assert bar_fac._frequency_route.bar_grid is True


def _seed_warmup_ashare_db(conn: duckdb.DuckDBPyConnection, dates: pd.DatetimeIndex, stocks: list[str], *, scale: float = 1.0, split_idx: int | None = None) -> None:
    rng = np.random.default_rng(19)
    rows = []
    for si, code in enumerate(stocks):
        px = (20.0 + si * 5.0) * np.exp(np.cumsum(rng.normal(0.001, 0.015, size=len(dates))))
        for di, d in enumerate(dates):
            fac = 2.0 if (split_idx is not None and di >= split_idx) else 1.0
            rows.append((d, code, float(px[di] * scale / fac), float(1000.0 * fac / scale), fac))
    conn.register("src_warmup", pd.DataFrame(rows, columns=["date", "stock_code", "close", "volume", "factor"]))
    conn.execute("CREATE OR REPLACE TABLE price_data_daily AS SELECT * FROM src_warmup")


@pytest.mark.parametrize("variant", ["causal", "warmup_shift_neg1", "output_shift_neg1", "output_full_mean", "output_bfill"])
def test_warmup_causal_gate_anti_dilution_c2(variant: str) -> None:
    """C2 (I1): Long warmup keeps truncation probes in output window and rejects warmup/output lookahead."""
    dates = SessionCalendar("XSHG", "2024-01-02", "2024-04-15").sessions()[:50]
    stocks = ["000001.XSHE", "000002.XSHE", "000003.XSHE"]
    win_start, win_end = str(dates[40].date()), str(dates[-1].date())
    start_ts = pd.Timestamp(win_start)

    class _WarmupGateFactor(FactorBase):
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 40
        def _get_raw_data_for_factor(self) -> pd.DataFrame: return self._fetch_raw_data(["close"], table_name="price_data")
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            out = c / c.rolling(20, min_periods=20).mean()
            mask = out.index >= start_ts
            if variant == "warmup_shift_neg1": out.loc[~mask] = (c.shift(-1) / c).loc[~mask]
            elif variant == "output_shift_neg1": out.loc[mask] = (c.shift(-1) / c).loc[mask]
            elif variant == "output_full_mean": out.loc[mask] = c.mean(axis=0).to_numpy()
            elif variant == "output_bfill": out.loc[mask] = c.bfill().loc[mask]
            return out

    with duckdb.connect(":memory:") as conn:
        _seed_warmup_ashare_db(conn, dates, stocks, split_idx=44)
        fac = _WarmupGateFactor(conn, f"c2_{variant}", win_start, win_end, stock_pool=stocks, pit_enabled=True)
        gate = verify_factor_causality(fac, n_truncations=2, n_pit_samples=3, seed=42)
        if variant == "causal":
            assert gate.ok is True and gate.causal_passed is True
            assert any(pd.Timestamp(ts) >= start_ts for ts in gate.truncation_cutoffs)
        else:
            assert gate.ok is False and gate.causal_passed is False


@pytest.mark.parametrize("seed", [1, 5])
def test_warmup_does_not_remove_month_end_probe_b2(seed: int) -> None:
    """B2 (I1): Supplementing active output cutoffs retains month-end / warmup truncation probes."""
    dates, stock = SessionCalendar("XSHG", "2024-01-02", "2024-03-22").sessions(), "000001.XSHE"

    class MonthEndLeak(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self) -> pd.DataFrame: return self._fetch_raw_data(["close"], table_name="price_data")
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            w = data.pivot(index="date", columns="code", values="close").sort_index()
            w.loc[w.index.is_month_end] = w.shift(-1).loc[w.index.is_month_end]
            return w

    with duckdb.connect(":memory:") as c:
        c.register("src", pd.DataFrame(dict(date=dates, stock_code=stock, close=np.arange(len(dates), dtype=float) + 100.0)))
        c.execute("CREATE TABLE price_data_daily AS SELECT * FROM src")
        long_f = MonthEndLeak(c, "long", "2024-01-02", "2024-03-22", stock_pool=[stock], pit_enabled=False)
        short_f = MonthEndLeak(c, "short", "2024-03-11", "2024-03-22", stock_pool=[stock], pit_enabled=False)
        short_f.WARMUP_SESSIONS = 43
        for f in (long_f, short_f):
            g = verify_factor_causality(f, n_truncations=2, n_pit_samples=3, seed=seed)
            assert not g.ok and not g.causal_passed and g.failure_reason == "lookahead_truncation_mismatch"


@pytest.mark.parametrize("warmup,start", [(0, "2024-01-02"), (3, "2024-01-05")])
def test_warmup_preserves_bfill_probe_at_min_rows(warmup: int, start: str) -> None:
    """B2-R2 (I1): MIN_REQUIRED_ROWS equal to raw rows must still run future/bfill probes."""
    dates, stock = pd.bdate_range("2024-01-02", periods=6), "000001.XSHE"

    class Bfill(FactorBase):
        CAUSAL_VECTORIZED, MIN_REQUIRED_ROWS = True, 6
        def _get_raw_data_for_factor(self) -> pd.DataFrame: return self._fetch_raw_data(["close"], table_name="price_data")
        def calculate_factor(self, d: pd.DataFrame) -> pd.DataFrame:
            return d.pivot(index="date", columns="code", values="close").sort_index().bfill()

    with duckdb.connect(":memory:") as c:
        c.register("src", pd.DataFrame(dict(date=dates, stock_code=stock, close=np.arange(6, dtype=float) + 10.0)))
        c.execute("CREATE TABLE price_data_daily AS SELECT * FROM src")
        f = Bfill(c, "bfill", start, "2024-01-09", stock_pool=[stock], pit_enabled=False)
        f.WARMUP_SESSIONS = warmup
        assert len(f._get_raw_data_for_factor()) == 6
        g = verify_factor_causality(f, n_truncations=2, n_pit_samples=3, seed=42, use_cache=False)
        assert not g.ok and not g.causal_passed and g.failure_reason == "lookahead_bfill_nan_probe_mismatch"


@pytest.mark.parametrize("periods,min_rows,warmup", [(10, 8, 0), (10, 8, 4), (6, 6, 0), (6, 6, 2)])
@pytest.mark.parametrize("variant", ["ratio_causal", "ratio_leaky", "avail_causal", "avail_leaky", "guarded_tail_error"])
def test_warmup_pit_min_rows_nan_probe(periods: int, min_rows: int, warmup: int, variant: str) -> None:
    """B2-R3 (I1): PIT NaN probe recovers when verifiable (N=10, M=8) and fails closed for N=M=6."""
    dates, stock = pd.bdate_range("2024-01-02", periods=periods), "000001.XSHE"
    leaky = variant in ("ratio_leaky", "avail_leaky", "guarded_tail_error")

    class GuardedFactor(FactorBase):
        CAUSAL_VECTORIZED, MIN_REQUIRED_ROWS = True, min_rows

        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close"], table_name="price_data")

        def calculate_factor(self, d: pd.DataFrame) -> pd.DataFrame:
            if len(d) < self.MIN_REQUIRED_ROWS:
                return pd.DataFrame()
            c = d.pivot(index="date", columns="code", values="close").sort_index()
            if variant == "guarded_tail_error" and c.tail(2).isna().all().all():
                raise ValueError("terminal data missing")
            if variant.startswith("avail_"):
                return (c.bfill() if leaky else c.ffill()).notna().astype(float)
            return (c.bfill() if leaky else c.ffill()) / c.ffill()

    with duckdb.connect(":memory:") as conn:
        conn.register("src", pd.DataFrame(dict(date=dates, stock_code=stock, close=np.arange(periods, dtype=float) + 10.0, factor=1.0)))
        conn.execute("CREATE TABLE price_data_daily AS SELECT * FROM src")
        f = GuardedFactor(conn, "gf", str(dates[warmup].date()), str(dates[-1].date()), stock_pool=[stock], pit_enabled=True)
        f.WARMUP_SESSIONS = warmup
        g = verify_factor_causality(f, n_truncations=2, n_pit_samples=3, seed=42, use_cache=False)
        if periods > min_rows:
            assert g.ok == g.causal_passed == (not leaky) and "bfill_nan_probe" in g.checks_performed
            if leaky:
                assert g.failure_reason == "lookahead_bfill_nan_probe_mismatch"
        else:
            assert not g.ok and not g.causal_passed
            assert g.failure_reason == "insufficient_observed_cutoffs"
            assert "bfill_nan_probe_unverifiable:min_required_rows" in g.checks_performed


@pytest.mark.parametrize("exec_mode", ["auto", "pit_replay"])
def test_warmup_declarative_panel_parity_b1(tmp_path: Path, exec_mode: str) -> None:
    """B1 (I1/I2): Non-legacy declarative panel keeps warmup history in vectorized and pit_replay."""
    slot, _ = _build_dense_declarative_slot(tmp_path, days=("2024-02-12", "2024-02-23"), frequency="1d", instruments=("BTC-USD",))

    class Roll(FactorBase):
        CAUSAL_VECTORIZED = True
        def _get_raw_data_for_factor(self) -> pd.DataFrame: return self._fetch_raw_data(["close"], table_name="price_data")
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data.pivot(index="date", columns="code", values="close").rolling(3).mean()

    kw = dict(stock_pool=["BTC-USD"], slot=slot, data_frequency="1d", analysis_mode=None, pit_enabled=False)
    long_f = Roll(None, "long", "2024-02-12", "2024-02-23", **kw)
    short_f = Roll(None, "short", "2024-02-19", "2024-02-23", slot_execution_mode=exec_mode, **kw)
    short_f.WARMUP_SESSIONS = 3
    assert short_f._get_raw_data_for_factor().date.min() == pd.Timestamp("2024-02-16")
    for f in (long_f, short_f):
        assert verify_factor_causality(f, n_truncations=2, n_pit_samples=3, seed=42).ok
    expected = long_f.get_factor_values(force_recalculate=True).loc["2024-02-19":]
    actual = short_f.get_factor_values(force_recalculate=True)
    assert short_f.start_date == "2024-02-19"
    pd.testing.assert_frame_equal(actual, expected, rtol=1e-12, atol=1e-12)


def test_warmup_calendar_resolution_c4(tmp_path: Path) -> None:
    """C4 (I2): Calendar-driven warmup across holidays and graceful fallback on short override calendars."""
    from market_db_samples import declare_market_db
    from utils.factor_core.legacy_storage import _resolve_warmup_start_date

    class _DummyWarmup(FactorBase):
        WARMUP_SESSIONS = 5
        def _get_raw_data_for_factor(self) -> pd.DataFrame: return pd.DataFrame()
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame: return pd.DataFrame()

    # 2024-02-19 is first XSHG session after Spring Festival; 5 previous sessions start at 2024-02-02.
    with duckdb.connect(":memory:") as conn:
        f_mem = _DummyWarmup(conn, "cal_mem", "2024-02-19", "2024-02-23", stock_pool=["000001.XSHE"], pit_enabled=False)
        assert _resolve_warmup_start_date(f_mem) == "2024-02-02"

    db_file = tmp_path / "cal_profile.duckdb"
    with duckdb.connect(str(db_file)) as conn:
        declare_market_db(conn, "cn_equity")
        conn.execute("CREATE TABLE price_data_daily(date DATE, stock_code VARCHAR, close DOUBLE)")
    f_prof = _DummyWarmup(None, "cal_prof", "2024-02-19", "2024-02-23", stock_pool=["000001.XSHE"], duckdb_path=str(db_file), pit_enabled=False)
    try:
        assert _resolve_warmup_start_date(f_prof) == "2024-02-02"
    finally:
        f_prof.close()

    # Short override calendar falls back to earliest valid session <= start_date without crashing.
    short_cal = SessionCalendar("XSHG", "2024-02-06", "2024-02-23")
    f_short = _DummyWarmup(None, "cal_short", "2024-02-19", "2024-02-23", stock_pool=["000001.XSHE"], data_bindings={}, session_calendar=short_cal, pit_enabled=False)
    f_short.WARMUP_SESSIONS = 25
    resolved_short = _resolve_warmup_start_date(f_short)
    assert resolved_short == "2024-02-06" and resolved_short <= f_short.start_date

    # Non-legacy declarative slot with short calendar also falls back cleanly.
    decl_slot, _ = _build_dense_declarative_slot(tmp_path / "decl", days=("2024-02-12", "2024-02-23"), frequency="1d", instruments=("BTC-USD",))
    f_decl = _DummyWarmup(None, "cal_decl", "2024-02-19", "2024-02-23", stock_pool=["BTC-USD"], slot=decl_slot, data_frequency="1d", analysis_mode="cross_sectional", pit_enabled=False)
    f_decl.WARMUP_SESSIONS = 25
    assert _resolve_warmup_start_date(f_decl) == str(decl_slot.calendar.sessions()[0].date())


@pytest.mark.parametrize("pool_mode", ["factor", "raw"])
def test_warmup_dynamic_pool_no_backward_leak_c5(pool_mode: str) -> None:
    """C5 (I4): Dynamic pool masks output without leaking future pool membership back into warmup."""
    dates = SessionCalendar("XSHG", "2024-01-15", "2024-03-20").sessions()
    mar_dates = dates[dates >= pd.Timestamp("2024-03-01")][:10]
    all_dates = dates[dates <= mar_dates[-1]]
    stocks = ["000001.XSHE", "000002.XSHE"]
    win_start, win_end = str(mar_dates[0].date()), str(mar_dates[-1].date())

    class _DynWarmupFactor(FactorBase):
        CAUSAL_VECTORIZED = True
        WARMUP_SESSIONS = 20
        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close"], table_name="price_data")
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            return c / c.rolling(20, min_periods=20).mean()

    with duckdb.connect(":memory:") as conn:
        _seed_warmup_ashare_db(conn, all_dates, stocks)
        pools = {win_start: [stocks[0]], str(mar_dates[3].date()): [stocks[1]], str(mar_dates[6].date()): [stocks[0]]}
        fac = _DynWarmupFactor(
            conn, f"dyn_{pool_mode}", win_start, win_end,
            use_dynamic_pool=True, monthly_stock_pools=pools, dynamic_pool_mode=pool_mode, pit_enabled=False,
        )
        if pool_mode == "raw":
            raw = fac._get_raw_data_for_factor()
            raw_dates = pd.to_datetime(raw["date"])
            assert not raw.empty and raw_dates.min() >= pd.Timestamp(win_start)
            assert set(raw.loc[raw_dates < mar_dates[3], "code"].unique()) == {stocks[0]}
            assert set(raw.loc[(raw_dates >= mar_dates[3]) & (raw_dates < mar_dates[6]), "code"].unique()) == {stocks[1]}
            assert set(raw.loc[raw_dates >= mar_dates[6], "code"].unique()) == {stocks[0]}
        else:
            assert verify_factor_causality(fac, n_truncations=2, n_pit_samples=3, seed=42).ok
            out = fac.get_factor_values(force_recalculate=True)
            assert out.index.min() == mar_dates[0] and out.index.max() == mar_dates[-1]
            wide = conn.execute("SELECT date, stock_code, close FROM price_data_daily").df().pivot(index="date", columns="stock_code", values="close").sort_index()
            expected = (wide / wide.rolling(20, min_periods=20).mean()).loc[mar_dates]
            expected.loc[mar_dates[3:6], stocks[0]] = np.nan
            expected.loc[mar_dates[:3].append(mar_dates[6:]), stocks[1]] = np.nan
            assert np.isfinite(expected.loc[mar_dates[6], stocks[0]])
            pd.testing.assert_frame_equal(out.rename_axis(index=None, columns="stock_code").sort_index(axis=1), expected.sort_index(axis=1), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("bad_val", [-1, -100, True, False, "5", 2.5, None])
def test_warmup_sessions_validation_rejects_invalid_values_c6(bad_val: object) -> None:
    """C6: get_warmup_sessions() fails closed on bool, negative, and non-integer values."""
    class _BadWarmup(FactorBase):
        WARMUP_SESSIONS = bad_val
        def _get_raw_data_for_factor(self) -> pd.DataFrame: return pd.DataFrame()
        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame: return pd.DataFrame()

    fac = _BadWarmup(None, "bad_w", "2024-01-02", "2024-01-10", stock_pool=["000001.XSHE"], data_bindings={}, pit_enabled=False)
    with pytest.raises(ValueError, match="WARMUP_SESSIONS"):
        fac.get_warmup_sessions()


def test_warmup_i7_scale_invariance_and_cache_isolation_c6(tmp_path: Path) -> None:
    """C6 (I7): Price*k / Volume/k invariance and cache key isolation for WARMUP_SESSIONS."""
    from backtest_and_analysis.evaluation.causal_gate_cache import build_causal_gate_cache_key
    from backtest_and_analysis.factor_loader import FactorLoader
    from market_db_samples import declare_market_db
    from utils.data_revision import advance_revision

    dates = SessionCalendar("XSHG", "2024-01-02", "2024-04-01").sessions()[:30]
    stocks = ["000001.XSHE", "000002.XSHE"]
    win_start, win_end = str(dates[20].date()), str(dates[-1].date())
    f_py = tmp_path / "warmup_i7_factor.py"
    f_py.write_text(
        "import pandas as pd\n"
        "from utils.factor_base import FactorBase\n"
        "class WarmupI7Factor(FactorBase):\n"
        "    CAUSAL_VECTORIZED = True\n"
        "    WARMUP_SESSIONS = 20\n"
        "    def _get_cache_inputs(self):\n"
        "        return {'window': 10}\n"
        "    def _get_raw_data_for_factor(self):\n"
        "        return self._fetch_raw_data(['close', 'volume'], table_name='price_data')\n"
        "    def calculate_factor(self, data):\n"
        "        c = data.pivot(index='date', columns='code', values='close').sort_index()\n"
        "        v = data.pivot(index='date', columns='code', values='volume').sort_index()\n"
        "        return (c / c.rolling(10, min_periods=10).mean()) + (c * v) / 1e6\n",
        encoding="utf-8",
    )
    cls = FactorLoader.load_factor_class_from_file(str(f_py))[0]

    db_base = tmp_path / "i7_base.duckdb"
    with duckdb.connect(str(db_base)) as conn:
        declare_market_db(conn, "cn_equity")
        _seed_warmup_ashare_db(conn, dates, stocks, scale=1.0, split_idx=15)
        advance_revision(conn)

    cache_dir = tmp_path / "cache"
    f_base = cls(None, "i7_b", win_start, win_end, stock_pool=stocks, duckdb_path=str(db_base), cache_dir=str(cache_dir), pit_enabled=True)
    with duckdb.connect(":memory:") as mem_scaled:
        _seed_warmup_ashare_db(mem_scaled, dates, stocks, scale=3.7, split_idx=15)
        f_scaled = cls(mem_scaled, "i7_s", win_start, win_end, stock_pool=stocks, pit_enabled=True)
        f_scaled.CAUSAL_VECTORIZED = None
        try:
            gate = verify_factor_causality(f_base, n_truncations=1, n_pit_samples=2, seed=42, use_cache=False)
            assert gate.ok is True and gate.price_scale_invariant is True

            out_base = f_base.get_factor_values(force_recalculate=True)
            out_scaled = f_scaled.get_factor_values(force_recalculate=True)
            assert not out_base.empty and np.isfinite(out_base.to_numpy()).any()
            pd.testing.assert_frame_equal(out_base, out_scaled, check_exact=False, rtol=1e-12, atol=1e-12)

            raw = f_base._get_raw_data_for_factor()
            key_kw = dict(
                schema_version=CAUSAL_GATE_SCHEMA_VERSION, requested_mode="auto", candidate_mode="one_pass",
                n_truncations=1, n_pit_samples=2, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
                chunk_size=None, has_pit_fallback=False, has_rev=True, rev_reason="test",
            )
            res_k20 = f_base._get_cache_key(raw)
            gate_k20 = build_causal_gate_cache_key(f_base, **key_kw)
            assert res_k20 is not None and gate_k20 is not None

            f_base.WARMUP_SESSIONS = 25
            res_k25 = f_base._get_cache_key(raw)
            gate_k25 = build_causal_gate_cache_key(f_base, **key_kw)
            assert res_k25 is not None and res_k25 != res_k20
            assert gate_k25 is not None and gate_k25 != gate_k20
        finally:
            f_base.close()


@pytest.mark.parametrize(("warmup", "variant"), [(0, "output_bfill"), (40, "output_bfill"), (40, "rolling35_full_bfill")])
def test_warmup_declarative_panel_bfill_anti_dilution(tmp_path: Path, warmup: int, variant: str) -> None:
    """CB-1 (I1): Non-legacy declarative panel warmup never dilutes bfill_nan_probe."""
    slot, _ = _build_dense_declarative_slot(
        tmp_path, days=("2024-01-02", "2024-02-20"), frequency="1d", instruments=("BTC-USD",),
    )
    sessions = slot.calendar.sessions()
    win_start, win_end = str(sessions[40].date()), str(sessions[49].date())
    start_ts = pd.Timestamp(win_start)

    class _DeclOutputBfill(FactorBase):
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, warmup

        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close"], table_name="price_data")

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            c = data.pivot(index="date", columns="code", values="close").sort_index()
            if variant == "rolling35_full_bfill":
                cb = c.bfill()
                return cb / cb.rolling(35, min_periods=35).mean()
            out = c / c.rolling(3, min_periods=3).mean()
            mask = out.index >= start_ts
            out.loc[mask] = (c.bfill() / c.bfill().rolling(3, min_periods=3).mean()).loc[mask]
            return out

    fac = _DeclOutputBfill(
        None, f"decl_bfill_{warmup}_{variant}", win_start, win_end,
        stock_pool=["BTC-USD"], slot=slot, data_frequency="1d", analysis_mode=None, pit_enabled=False,
    )
    gate = verify_factor_causality(fac, n_truncations=2, n_pit_samples=3, seed=42, use_cache=False)
    assert not gate.ok and not gate.causal_passed and gate.failure_reason == "lookahead_bfill_nan_probe_mismatch"


def test_warmup_declarative_dynamic_pit_future_factor_probe_anti_dilution(tmp_path: Path) -> None:
    """CB-1 (I1): Dynamic PIT declarative slot runs future_factor_probe in output window when warmup=40."""
    slot, _, _, pool = _make_dyn_5m_gate_slot(tmp_path, n_days=50, const_factor=True)
    sessions = slot.calendar.sessions()
    win_start, win_end = str(sessions[40].date()), str(sessions[49].date())
    start_ts = pd.Timestamp(win_start)

    class _DynWarmupFutureRatio(FactorBase):
        CAUSAL_VECTORIZED, WARMUP_SESSIONS = True, 40

        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close", "factor"], table_name="price_data")

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            y = data.sort_values(["code", "date"])
            ratio = y.groupby("code").factor.transform("last") / y.groupby("code").factor.transform("first")
            d_naive = pd.to_datetime(y["date"]).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
            out = y.assign(v=np.where(d_naive >= start_ts, ratio, 1.0))
            return out.pivot(index="date", columns="code", values="v")

    fac = _DynWarmupFutureRatio(
        None, "dyn_w40_future", win_start, win_end,
        stock_pool=pool, slot=slot, data_frequency="5m", session_view="RTH", pit_enabled=True,
    )
    gate = verify_factor_causality(fac, n_truncations=2, n_pit_samples=3, seed=42, use_cache=False, on_failure="reject")
    assert not gate.ok and not gate.causal_passed and gate.failure_reason == "lookahead_future_factor_probe_mismatch"


@pytest.mark.parametrize(
    "bad_spec",
    [
        {"window_bars": 10, "hook": lambda df: df},
        {"window_bars": 10, "unknown_key": 1},
        {"rebalance_only": False},
        {"window_bars": 0},
        {"window_bars": -1},
        {"window_bars": True},
        {"window_bars": 5, "warmup_calendar_days": -5},
        {"window_bars": 5, "warmup_calendar_days": True},
        {"window_bars": np.timedelta64(1, "D")},
        {"window_bars": 1, "warmup_calendar_days": np.timedelta64(2, "ns")},
        {"window_bars": 5, "rebalance_only": 1},
        {"window_bars": 5, "use_last_available": "yes"},
        {"window_bars": 5, "combine_duplicate_dates": None},
        [10, False],
        (10, False),
        "bad",
        "__non_callable__",
        "__raises__",
        "__assertion__",
    ],
)
def test_rebalance_pool_spec_invalid_fails_closed_ce1(bad_spec: object) -> None:
    """CE-1: malformed, unknown-key, bool-as-int, callable, or raising _get_rebalance_pool_spec fails closed."""
    dates = pd.bdate_range("2024-01-02", periods=8)
    raw = pd.DataFrame({
        "date": list(dates) * 2,
        "code": ["000001.XSHE"] * 8 + ["000002.XSHE"] * 8,
        "close": [10.0 + i for i in range(8)] + [20.0 + i for i in range(8)],
        "factor": 1.0,
    })

    class _BadSpecFactor(FactorBase):
        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return raw.copy()

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data.pivot(index="date", columns="code", values="close").sort_index()

        def _get_rebalance_pool_spec(self):
            if isinstance(bad_spec, str) and bad_spec == "__raises__":
                raise RuntimeError("spec_boom")
            if isinstance(bad_spec, str) and bad_spec == "__assertion__":
                raise AssertionError("invalid configuration")
            return bad_spec

    if isinstance(bad_spec, str) and bad_spec == "__non_callable__":
        _BadSpecFactor._get_rebalance_pool_spec = None  # type: ignore[assignment]

    pools = {str(dates[4].date()): ["000001.XSHE", "000002.XSHE"]}
    fac = _BadSpecFactor(
        None, "ce1", str(dates[4].date()), str(dates[-1].date()),
        use_dynamic_pool=True, stock_pools_by_period=pools, data_bindings={}, pit_enabled=False,
    )
    gate = verify_factor_causality(fac, n_truncations=2, seed=42, use_cache=False)
    assert (gate.ok, gate.causal_passed, gate.status, gate.resolved_mode, gate.failure_reason) == (
        False, False, "failed_rejected", "rejected", "unverifiable_invalid_rebalance_pool_spec",
    )
    validate_causal_gate_evidence(gate.to_dict())
    fac_exec = _BadSpecFactor(
        None, "ce1_exec", str(dates[4].date()), str(dates[-1].date()),
        use_dynamic_pool=True, stock_pools_by_period=pools, data_bindings={}, pit_enabled=False,
    )
    with pytest.raises(ValueError):
        fac_exec.get_factor_values_unfiltered()


@pytest.mark.parametrize("use_cache", [False, True])
def test_rebalance_pool_spec_side_channel_db_and_override_ce2_ce3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_cache: bool,
) -> None:
    """CE-2/CE-3: reject side-channel DB reads in _get_rebalance_pool_spec and keep blocked override rejection."""
    monkeypatch.delenv("QUANT_DATA_BINDINGS", raising=False)
    db_path, cache_dir = tmp_path / "rebal_sc.duckdb", tmp_path / "gate_cache"
    _create_side_channel_test_db(db_path)

    class _SideDbSpecFactor(FactorBase):
        CAUSAL_VECTORIZED = True

        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._fetch_raw_data(["close"], table_name="price_data_daily")

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data.pivot(index="date", columns="code", values="close").sort_index()

        def _get_rebalance_pool_spec(self):
            _probe_side_db(self, db_path, bare=True)
            return {"window_bars": 2, "rebalance_only": False}

    fac = _SideDbSpecFactor(
        None, "ce2", "2024-01-02", "2024-01-16",
        stock_pool=["000001.XSHE", "600000.XSHG"], duckdb_path=str(db_path),
        data_bindings={}, use_duckdb_cache=False, cache_dir=str(cache_dir), pit_enabled=True,
    )
    try:
        res = verify_factor_causality(fac, n_truncations=2, use_cache=use_cache)
    finally:
        fac.close()
    _assert_side_channel_rejected(res)
    assert not any(cache_dir.rglob("*.json"))

    class _OverriddenWithSpecFactor(FactorBase):
        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return pd.DataFrame({"date": pd.bdate_range("2024-01-02", periods=6), "code": "000001.XSHE", "close": np.arange(6, dtype=float) + 10.0})

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            return data.pivot(index="date", columns="code", values="close").sort_index()

        def _get_rebalance_pool_spec(self):
            return {"window_bars": 2, "rebalance_only": False}

        def get_factor_values_unfiltered(self, force_recalculate: bool = False) -> pd.DataFrame:
            return super().get_factor_values_unfiltered(force_recalculate=force_recalculate)

    ov_fac = _OverriddenWithSpecFactor(
        None, "ce3", "2024-01-02", "2024-01-09", stock_pool=["000001.XSHE"], data_bindings={}, pit_enabled=False,
    )
    ov_res = verify_factor_causality(ov_fac, n_truncations=2, use_cache=False)
    assert (ov_res.ok, ov_res.causal_passed, ov_res.failure_reason) == (False, False, "unverifiable_overridden_execution_path")


def test_rebalance_pool_spec_cache_invalidation_ce4(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CE-4: editing _get_rebalance_pool_spec invalidates causal_gate_v2 cache key without touching calculate_factor."""
    from backtest_and_analysis.evaluation.causal_gate_cache import build_causal_gate_cache_key

    cold_runs, env = _track_cold_gates(monkeypatch), _setup_managed_gate(tmp_path)
    fpy = tmp_path / "rebal_cached_factor.py"
    src_10 = _factor_src(
        f"        return {_PIV}.pct_change(fill_method=None)",
        extra="def _get_rebalance_pool_spec(self): return {'window_bars': 10, 'rebalance_only': False}",
        cols="['close', 'volume']",
    )
    fpy.write_text(src_10, encoding="utf-8")
    g1, f1 = _gate_call((fpy, src_10), "ce4", env, close=False)
    g1_hit, f1_hit = _gate_call(type(f1), "ce4", env, close=False)
    assert g1.ok and g1_hit.ok and cold_runs[0] == 1 and "rebalance_pool_spec" in g1.checks_performed
    key_kw = dict(
        schema_version=CAUSAL_GATE_SCHEMA_VERSION, requested_mode="auto", candidate_mode="one_pass",
        n_truncations=2, n_pit_samples=4, seed=42, rtol=1e-10, atol=1e-12, on_failure="reject",
        chunk_size=None, has_pit_fallback=False, has_rev=True, rev_reason="test",
    )
    key_10 = build_causal_gate_cache_key(f1, **key_kw)
    f1.close()
    f1_hit.close()

    src_20 = src_10.replace("'window_bars': 10", "'window_bars': 20")
    g2, f2 = _gate_call((fpy, src_20), "ce4", env, close=False)
    key_20 = build_causal_gate_cache_key(f2, **key_kw)
    f2.close()
    assert key_10 is not None and key_20 is not None and key_10 != key_20
    assert g2.ok and cold_runs[0] == 2


@pytest.mark.parametrize("leaky", [False, True])
def test_rebalance_pool_spec_prefix_and_future_invariance_ce5_i1(leaky: bool) -> None:
    """CE-5 (I1): declarative rebalance factor preserves prefix under truncation & +1e6 future mutation; leaky fails."""
    dates = pd.bdate_range("2024-01-02", periods=12)
    stocks = ["000001.XSHE", "000002.XSHE", "000003.XSHE"]
    rows = [(d, s, 10.0 + i * (1.2 if j == 0 else 0.7) + j * 3.0, 1.0) for i, d in enumerate(dates) for j, s in enumerate(stocks)]
    base_raw = pd.DataFrame(rows, columns=["date", "code", "close", "factor"])
    t1 = dates[8]
    mut_raw = base_raw.copy()
    mut_raw.loc[mut_raw["date"] > t1, "close"] = 1e6

    class _PrefixProbeFactor(FactorBase):
        def __init__(self, frame: pd.DataFrame, *args, **kwargs):
            self._frame = frame
            super().__init__(*args, **kwargs)

        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return self._frame[self._frame["code"].isin(self.all_stocks)].copy()

        def _get_rebalance_pool_spec(self):
            return {"window_bars": 3, "rebalance_only": False}

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            p = data.pivot(index="date", columns="code", values="close").sort_index()
            return (p.shift(-1) / p - 1.0) if leaky else p.pct_change(2, fill_method=None)

    pools = {str(dates[4].date()): stocks, str(dates[7].date()): stocks[:2], str(dates[9].date()): stocks}
    kw = dict(start_date=str(dates[4].date()), end_date=str(dates[-1].date()), use_dynamic_pool=True, stock_pools_by_period=pools, data_bindings={}, pit_enabled=False)
    f_full = _PrefixProbeFactor(base_raw, None, "ce5_full", **kw)
    gate = verify_factor_causality(f_full, n_truncations=2, seed=42, use_cache=False)
    assert gate.ok is (not leaky) and gate.causal_passed is (not leaky)
    if leaky:
        assert gate.failure_reason == "lookahead_truncation_mismatch"
        return

    f_trunc = _PrefixProbeFactor(base_raw.loc[base_raw["date"] <= t1].copy(), None, "ce5_trunc", **{**kw, "end_date": str(t1.date())})
    f_mut = _PrefixProbeFactor(mut_raw, None, "ce5_mut", **kw)
    out_full = f_full.get_factor_values_unfiltered()
    out_trunc = f_trunc.get_factor_values_unfiltered()
    out_mut = f_mut.get_factor_values_unfiltered()
    pd.testing.assert_frame_equal(out_full.loc[:t1].dropna(how="all"), out_trunc.dropna(how="all"), check_exact=True, check_freq=False)
    pd.testing.assert_frame_equal(out_full.loc[:t1].dropna(how="all"), out_mut.loc[:t1].dropna(how="all"), check_exact=True, check_freq=False)


def test_rebalance_pool_spec_reentry_and_dual_path_parity_ce6_i4_i5() -> None:
    """CE-6 (I4+I5): pool entry->exit->empty->reentry matches direct _get_factor_values_by_rebalance_pool and keeps fixed fallback."""
    dates = pd.bdate_range("2024-01-02", periods=12)
    stocks = ["000001.XSHE", "000002.XSHE", "000003.XSHE"]
    raw = pd.DataFrame(
        [(d, s, 10.0 + i * (1.0 + j) + (100.0 if s == "000002.XSHE" and i >= 5 else 0.0), 1.0)
         for i, d in enumerate(dates) for j, s in enumerate(stocks)],
        columns=["date", "code", "close", "factor"],
    )

    class _ZScoreRebalFactor(FactorBase):
        def _get_raw_data_for_factor(self) -> pd.DataFrame:
            return raw[raw["code"].isin(self.all_stocks)].copy()

        def _get_rebalance_pool_spec(self):
            return {"window_bars": 3, "rebalance_only": False}

        def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
            p = data.pivot(index="date", columns="code", values="close").sort_index()
            mu = p.mean(axis=1)
            sd = p.std(axis=1).replace(0.0, np.nan)
            return p.sub(mu, axis=0).div(sd, axis=0)

    pools = {
        str(dates[4].date()): stocks,
        str(dates[6].date()): ["000001.XSHE", "000003.XSHE"],
        str(dates[8].date()): [],
        str(dates[10].date()): ["000002.XSHE", "000003.XSHE"],
    }
    kw = dict(start_date=str(dates[4].date()), end_date=str(dates[-1].date()), use_dynamic_pool=True, stock_pools_by_period=pools, data_bindings={}, pit_enabled=False)
    f_new = _ZScoreRebalFactor(None, "ce6_new", **kw)
    f_old = _ZScoreRebalFactor(None, "ce6_old", **kw)
    assert verify_factor_causality(f_new, n_truncations=2, seed=42, use_cache=False).ok
    assert verify_factor_causality(f_old, n_truncations=2, seed=42, use_cache=False).ok

    out_new = f_new.get_factor_values_unfiltered()
    out_old = f_old._get_factor_values_by_rebalance_pool(window_bars=3, rebalance_only=False)
    pd.testing.assert_frame_equal(out_new, out_old, check_exact=True)
    # Out-of-pool stock must be absent/NaN during exit (dates[6..7]), empty pool (dates[8..9]) omitted, and reentry exact.
    assert pd.isna(out_new.loc[dates[6], "000002.XSHE"])
    assert out_new.loc[dates[6], "000001.XSHE"] == pytest.approx(-out_new.loc[dates[6], "000003.XSHE"])
    assert not any(d in out_new.index for d in dates[8:10])
    assert np.isfinite(out_new.loc[dates[10], "000002.XSHE"])

    # Exact-key forwarding contract (test_human_review_factor_repairs compatibility).
    f_spy = object.__new__(_ZScoreRebalFactor)
    f_spy.use_dynamic_pool = True
    f_spy.monthly_stock_pools = {"2024-01-01": ["000001.XSHE"]}
    f_spy._get_factor_values_by_rebalance_pool = lambda **kwargs: kwargs  # type: ignore[assignment]
    assert f_spy.get_factor_values_unfiltered() == {"window_bars": 3, "rebalance_only": False}

    # Fixed pool or spec=None keeps run_prefetched_panel_slot behavior intact.
    f_fixed = _ZScoreRebalFactor(None, "ce6_fixed", start_date=str(dates[4].date()), end_date=str(dates[-1].date()), stock_pool=stocks, use_dynamic_pool=False, data_bindings={}, pit_enabled=False)
    assert verify_factor_causality(f_fixed, n_truncations=2, seed=42, use_cache=False).ok
    out_fixed = f_fixed.get_factor_values_unfiltered()
    assert dates[8] in out_fixed.index and np.isfinite(out_fixed.loc[dates[6], "000002.XSHE"])


def test_rebalance_pool_sparse_prefix() -> None:
    """B1 (I1): future-pool-only bar must not shift prior period window; gate verifies actual replay."""
    d = pd.bdate_range("2024-01-02", periods=10)
    a, b, c = "000001.XSHE", "000002.XSHE", "000003.XSHE"
    raw = pd.DataFrame(
        [(t, s, float(i + 1), 1.0) for i, t in enumerate(d) for s in (a, b, c) if i != 2 or s == c],
        columns=["date", "code", "close", "factor"],
    )

    class F(FactorBase):
        def _get_rebalance_pool_spec(self):
            return dict(window_bars=3, warmup_calendar_days=15, rebalance_only=False)

        def _get_raw_data_for_factor(self):
            return raw.loc[
                raw.code.isin(self.all_stocks)
                & raw.date.between(pd.Timestamp(self.start_date), pd.Timestamp(self.end_date))
            ].copy()

        def calculate_factor(self, data):
            return data.pivot(index="date", columns="code", values="close").rolling(4, min_periods=1).mean()

    pools = {str(d[4].date()): [a, b], str(d[7].date()): [a, b, c]}

    def make(end):
        return F(
            None, "sparse", str(d[4].date()), str(end.date()),
            use_dynamic_pool=True, stock_pools_by_period=pools, data_bindings={}, pit_enabled=False,
        )

    full, short = make(d[-1]), make(d[6])
    gate = verify_factor_causality(full, n_truncations=3, use_cache=False)
    assert gate.ok and "rebalance_pool_replay" in gate.checks_performed
    x, y = full.get_factor_values_unfiltered(), short.get_factor_values_unfiltered()
    assert x.loc[d[4], a] == pytest.approx(3.0)
    pd.testing.assert_frame_equal(x.loc[:d[6], [a, b]], y.loc[:, [a, b]], check_exact=True, check_freq=False)

    # Replay-specific leak (only visible when use_dynamic_pool=True triggers warmup/pool replay) must fail gate.
    class _ReplayOnlyLeaky(F):
        def calculate_factor(self, data):
            p = data.pivot(index="date", columns="code", values="close").sort_index()
            if d[0] in p.index and d[6] in p.index:
                p.loc[d[4]] = p.loc[d[6]]
            return p

    leaky_gate = verify_factor_causality(
        _ReplayOnlyLeaky(
            None, "sparse_leak", str(d[4].date()), str(d[-1].date()),
            use_dynamic_pool=True, stock_pools_by_period=pools, data_bindings={}, pit_enabled=False,
        ),
        n_truncations=3, use_cache=False,
    )
    assert not leaky_gate.ok and leaky_gate.failure_reason == "lookahead_truncation_mismatch"


@pytest.mark.parametrize("attack", ["property_db", "dict_items_db", "slot_non_none_spec", "slot_none_spec"])
def test_rebalance_pool_spec_guard_and_slot_domain_b3(tmp_path: Path, attack: str) -> None:
    """B3: guard wraps property/validation; slot routes preserve spec=None fallback and reject non-None spec."""
    slot, _ = _build_dense_declarative_slot(
        tmp_path, days=("2024-01-02", "2024-01-09"), frequency="1d", instruments=("BTC-USD",),
    )

    class _LeakyDict(dict):
        def items(self):
            duckdb.connect(":memory:").close()
            return super().items()

    class _B3SlotFactor(FactorBase):
        def _get_raw_data_for_factor(self):
            return self._fetch_raw_data(["close"], table_name="price_data")

        def calculate_factor(self, data):
            return data

        if attack == "property_db":
            @property
            def _get_rebalance_pool_spec(self):
                duckdb.connect(":memory:").close()
                return lambda: {"window_bars": 2}
        elif attack == "dict_items_db":
            def _get_rebalance_pool_spec(self):
                return _LeakyDict({"window_bars": 2})
        elif attack == "slot_non_none_spec":
            def _get_rebalance_pool_spec(self):
                return {"window_bars": 2, "rebalance_only": False}

    fac = _B3SlotFactor(
        None, f"b3_{attack}", "2024-01-02", "2024-01-09",
        stock_pool=["BTC-USD"], slot=slot, data_frequency="1d", analysis_mode=None, pit_enabled=False,
        use_dynamic_pool=True, stock_pools_by_period={"2024-01-02": ["BTC-USD"]},
    )
    gate = verify_factor_causality(fac, n_truncations=2, use_cache=False)
    if attack in ("property_db", "dict_items_db"):
        _assert_side_channel_rejected(gate)
    elif attack == "slot_non_none_spec":
        assert (gate.ok, gate.causal_passed, gate.failure_reason) == (
            False, False, "unverifiable_invalid_rebalance_pool_spec",
        )
        with pytest.raises(ValueError, match="panel"):
            fac.get_factor_values_unfiltered()
    else:
        assert gate.ok and gate.status == "skipped_not_requested"


def test_declarative_rebalance_only_gate() -> None:
    """B1a (I1/I5): default rebalance_only=True honors T-day decision / T-1 output and catches >= T_k leaks."""
    d = pd.bdate_range("2024-01-02", periods=14)
    a, b = "000001.XSHE", "000002.XSHE"
    raw = pd.DataFrame(
        [(t, s, float(i + j + 1), 1.0) for i, t in enumerate(d) for j, s in enumerate([a, b])],
        columns=["date", "code", "close", "factor"],
    )

    class F(FactorBase):
        def _get_rebalance_pool_spec(self):
            return dict(window_bars=2, warmup_calendar_days=10)

        def _get_raw_data_for_factor(self):
            return raw.loc[raw.code.isin(self.all_stocks) & raw.date.between(pd.Timestamp(self.start_date), pd.Timestamp(self.end_date))].copy()

        def calculate_factor(self, data):
            return data.pivot(index="date", columns="code", values="close").rolling(2, min_periods=1).mean()

    pools = {str(d[i].date()): [a, b] for i in (4, 8, 12)}
    make = lambda end, cls=F: cls(None, "default", str(d[0].date()), str(end.date()), use_dynamic_pool=True, stock_pools_by_period=pools, data_bindings={}, pit_enabled=False)

    f = make(d[-1])
    x, y = f.get_factor_values_unfiltered(), make(d[4]).get_factor_values_unfiltered()
    pd.testing.assert_frame_equal(x.loc[:d[4]], y, check_exact=True, check_freq=False)
    g = verify_factor_causality(f, n_truncations=3, use_cache=False)
    assert g.ok and "rebalance_pool_replay" in g.checks_performed

    class _EndDateLeak(F):
        def calculate_factor(self, data):
            return super().calculate_factor(data) + (100.0 if pd.Timestamp(self.end_date) > d[4] else 0.0)

    class _FutureDateLeak(F):
        def calculate_factor(self, data):
            p = super().calculate_factor(data)
            return p.shift(-1) if p.index.max() >= d[4] else p

    for leaky_cls in (_EndDateLeak, _FutureDateLeak):
        lg = verify_factor_causality(make(d[-1], leaky_cls), n_truncations=3, use_cache=False)
        assert not lg.ok and lg.failure_reason in ("lookahead_truncation_mismatch", "lookahead_future_factor_probe_mismatch")


def test_b1b_sparse_rebalance_only_prefix() -> None:
    """B1b (I1/I5): period_bars scoped to current pool_stocks keeps sparse rebalance_only prefix invariant."""
    d = pd.bdate_range("2024-01-02", periods=12)
    a, b = "000001.XSHE", "000002.XSHE"
    raw = pd.DataFrame([(t, s, float(i + 1), 1.0) for i, t in enumerate(d) for s in (a, b) if s != a or i != 3], columns=["date", "code", "close", "factor"])

    class F(FactorBase):
        def _get_rebalance_pool_spec(self): return dict(window_bars=1, use_last_available=False)
        def _get_raw_data_for_factor(self):
            return raw.loc[raw.code.isin(self.all_stocks) & raw.date.between(pd.Timestamp(self.start_date), pd.Timestamp(self.end_date))].copy()
        def calculate_factor(self, data): return data.pivot(index="date", columns="code", values="close").sort_index()

    pools = {str(d[4].date()): [a], str(d[8].date()): [b]}
    full = F(None, "b1b", str(d[0].date()), str(d[-1].date()), use_dynamic_pool=True, stock_pools_by_period=pools, data_bindings={}, pit_enabled=False)
    short = F(None, "b1b_s", str(d[0].date()), str(d[5].date()), use_dynamic_pool=True, stock_pools_by_period=pools, data_bindings={}, pit_enabled=False)
    assert verify_factor_causality(full, n_truncations=3, use_cache=False).ok
    out_full, out_short = full.get_factor_values_unfiltered(), short.get_factor_values_unfiltered()
    assert list(out_full.index) == [d[2], d[7]] and out_full.loc[d[2], a] == 3.0 and out_full.loc[d[7], b] == 8.0
    pd.testing.assert_frame_equal(out_full.loc[:d[5], [a]], out_short[[a]], check_exact=True, check_freq=False)
    pd.testing.assert_frame_equal(out_full, full._get_factor_values_by_rebalance_pool(window_bars=1, use_last_available=False), check_exact=True, check_freq=False)


def test_rebalance_only_t_minus_one_anchor_and_future_isolation() -> None:
    """B1 (I1/I4): causal carry-in stocks anchor T-1 skip without future-pool-only leakage."""
    d = pd.bdate_range("2024-01-02", periods=12)
    a, b, c = "000001.XSHE", "000002.XSHE", "000003.XSHE"
    raw = pd.DataFrame(
        [(t, s, float(i + 1), 1.0) for i, t in enumerate(d) for s in (a, b, c) if not (s == b and i == 5)],
        columns=["date", "code", "close", "factor"],
    )

    seen_all_stocks: list[list[str]] = []

    def _make_cls(use_last: bool, record: bool = False):
        class F(FactorBase):
            def _get_rebalance_pool_spec(self): return dict(window_bars=1, use_last_available=use_last)
            def _get_raw_data_for_factor(self):
                return raw.loc[raw.code.isin(self.all_stocks) & raw.date.between(pd.Timestamp(self.start_date), pd.Timestamp(self.end_date))].copy()
            def calculate_factor(self, data):
                if record:
                    seen_all_stocks.append(list(self.all_stocks))
                return data.pivot(index="date", columns="code", values="close").sort_index()
        return F

    # Case 1: older carry-in `a` (with empty latest carry-in at d[3]) anchors T-1=d[5] skip without polluting self.all_stocks.
    pools_hist = {str(d[1].date()): [a], str(d[3].date()): [], str(d[6].date()): [b], str(d[9].date()): [b]}
    f_strict = _make_cls(False, record=True)(None, "strict", str(d[3].date()), str(d[-1].date()), use_dynamic_pool=True, stock_pools_by_period=pools_hist, data_bindings={}, pit_enabled=False)
    f_trunc = _make_cls(False)(None, "trunc", str(d[3].date()), str(d[7].date()), use_dynamic_pool=True, stock_pools_by_period=pools_hist, data_bindings={}, pit_enabled=False)
    out_strict = f_strict.get_factor_values_unfiltered()
    assert out_strict.index.tolist() == [d[8]] and f_trunc.get_factor_values_unfiltered().empty
    assert seen_all_stocks and all(a not in stocks for stocks in seen_all_stocks)
    strict_gate = verify_factor_causality(f_strict, n_truncations=2, use_cache=False)
    assert (strict_gate.ok, strict_gate.failure_reason) == (False, "insufficient_observed_cutoffs")
    pools_hist_multi = {**pools_hist, str(d[11].date()): [b]}
    f_strict_multi = _make_cls(False)(None, "strict_multi", str(d[3].date()), str(d[-1].date()), use_dynamic_pool=True, stock_pools_by_period=pools_hist_multi, data_bindings={}, pit_enabled=False)
    assert verify_factor_causality(f_strict_multi, n_truncations=2, use_cache=False).ok
    out_last = _make_cls(True)(None, "last", str(d[3].date()), str(d[-1].date()), use_dynamic_pool=True, stock_pools_by_period=pools_hist, data_bindings={}, pit_enabled=False).get_factor_values_unfiltered()
    assert list(out_last.index) == [d[4], d[8]] and out_last.loc[d[4], b] == 5.0

    # Case 2: future-pool-only stock `c` (enters at d[9]) having d[5] bar must NOT block d[6]'s `[b]` output.
    pools_fut = {str(d[6].date()): [b], str(d[9].date()): [b, c]}
    f_fut = _make_cls(False)(None, "fut", str(d[0].date()), str(d[-1].date()), use_dynamic_pool=True, stock_pools_by_period=pools_fut, data_bindings={}, pit_enabled=False)
    out_fut = f_fut.get_factor_values_unfiltered()
    assert list(out_fut.index) == [d[4], d[8]] and out_fut.loc[d[4], b] == 5.0
    assert verify_factor_causality(f_fut, n_truncations=2, use_cache=False).ok


@pytest.mark.parametrize("scenario", ["empty_replay", "single_period_zero_cutoffs"])
def test_rebalance_pool_probe_fails_closed_on_zero_comparisons_ce3_ce4(scenario: str) -> None:
    """CE-3/CE-4 (I1+I4): empty replay or zero cutoffs fails closed; multi-period passes with replay check."""
    d = pd.bdate_range("2024-01-02", periods=6)
    codes = ["000001.XSHE", "000002.XSHE"]
    raw = pd.DataFrame(
        [(t, s, float(i + 1), 1.0) for i, t in enumerate(d) for s in codes],
        columns=["date", "code", "close", "factor"],
    )

    window_bars = 20 if scenario == "empty_replay" else 1
    pools = (
        {str(d[0].date()): codes, str(d[3].date()): codes}
        if scenario == "empty_replay"
        else {str(d[-1].date()): codes}
    )

    class _ProbeFactor(FactorBase):
        def _get_rebalance_pool_spec(self):
            return {"window_bars": window_bars, "rebalance_only": False}

        def _get_raw_data_for_factor(self):
            return raw.loc[raw["code"].isin(self.all_stocks)].copy()

        def calculate_factor(self, data):
            return data.pivot(index="date", columns="code", values="close").sort_index()

    fac = _ProbeFactor(
        None, f"ce3_{scenario}", str(d[0].date()), str(d[-1].date()),
        use_dynamic_pool=True, stock_pools_by_period=pools, data_bindings={}, pit_enabled=False,
    )
    gate = verify_factor_causality(fac, n_truncations=2, use_cache=False)
    assert (gate.ok, gate.causal_passed, gate.failure_reason) == (False, False, "insufficient_observed_cutoffs")
    assert "rebalance_pool_replay" not in gate.checks_performed
    assert "rebalance_pool_replay_insufficient_cutoffs" in gate.checks_performed

    if scenario == "single_period_zero_cutoffs":
        ok_fac = _ProbeFactor(
            None, "ce4_multi", str(d[0].date()), str(d[-1].date()),
            use_dynamic_pool=True, stock_pools_by_period={str(d[0].date()): codes, str(d[3].date()): codes},
            data_bindings={}, pit_enabled=False,
        )
        ok_gate = verify_factor_causality(ok_fac, n_truncations=2, use_cache=False)
        assert (ok_gate.ok, ok_gate.causal_passed, ok_gate.failure_reason) == (True, True, None)
        assert "rebalance_pool_replay" in ok_gate.checks_performed
        assert any(c.startswith("rebalance_pool_replay_comparisons:") for c in ok_gate.checks_performed)


def test_rebalance_pool_probe_requires_observed_prefix() -> None:
    """B1 (I1+I4): empty-vs-empty prefix slices never count as valid comparisons; observed suffix cutoffs preferred."""
    d = pd.bdate_range("2024-01-02", periods=8)
    a, b = "000001.XSHE", "000002.XSHE"
    raw = pd.DataFrame(
        [(t, s, float(i + 1), 1.0) for i, t in enumerate(d) for s in (a, b)],
        columns=["date", "code", "close", "factor"],
    )

    class Probe(FactorBase):
        def _get_rebalance_pool_spec(self):
            return {"window_bars": 3, "rebalance_only": True}

        def _get_raw_data_for_factor(self):
            return raw.loc[raw.code.isin(self.all_stocks)].copy()

        def calculate_factor(self, data):
            return data.pivot(index="date", columns="code", values="close").sort_index()

    f = Probe(
        None, "empty_prefix", str(d[0].date()), str(d[-1].date()),
        use_dynamic_pool=True, pit_enabled=False, data_bindings={},
        stock_pools_by_period={str(d[1].date()): [a], str(d[5].date()): [b]},
    )
    assert f.get_factor_values_unfiltered().index.tolist() == [d[4]]
    g = verify_factor_causality(f, n_truncations=2, use_cache=False)
    assert (g.ok, g.causal_passed, g.failure_reason) == (False, False, "insufficient_observed_cutoffs")
    assert "rebalance_pool_replay" not in g.checks_performed
    assert "rebalance_pool_replay_insufficient_cutoffs" in g.checks_performed

    # When a later decision date adds observed prefix rows, prioritize that cutoff and pass with real comparisons.
    f_obs = Probe(
        None, "observed_suffix", str(d[0].date()), str(d[-1].date()),
        use_dynamic_pool=True, pit_enabled=False, data_bindings={},
        stock_pools_by_period={str(d[1].date()): [a], str(d[5].date()): [b], str(d[7].date()): [b]},
    )
    g_obs = verify_factor_causality(f_obs, n_truncations=1, use_cache=False)
    assert (g_obs.ok, g_obs.causal_passed, g_obs.failure_reason) == (True, True, None)
    assert "rebalance_pool_replay" in g_obs.checks_performed
    assert "rebalance_pool_replay_comparisons:2" in g_obs.checks_performed

    # Single-sided non-empty leak on an otherwise empty prefix must still be rejected as lookahead.
    class _PrefixLeakyProbe(Probe):
        def calculate_factor(self, data):
            p = super().calculate_factor(data)
            if pd.Timestamp(self.end_date) > d[3] and set(data["code"].unique()) == {a}:
                return pd.DataFrame()
            return p

    f_leak = _PrefixLeakyProbe(
        None, "empty_prefix_leak", str(d[0].date()), str(d[-1].date()),
        use_dynamic_pool=True, pit_enabled=False, data_bindings={},
        stock_pools_by_period={str(d[3].date()): [a], str(d[5].date()): [b]},
    )
    g_leak = verify_factor_causality(f_leak, n_truncations=2, use_cache=False)
    assert not g_leak.causal_passed and g_leak.failure_reason == "lookahead_truncation_mismatch"

    # B3: keeping empty-prefix candidates in budget catches early single-sided leaks even when later periods have observations.
    pools_mixed = {str(d[3].date()): [a], str(d[5].date()): [b], str(d[7].date()): [b]}

    def mixed(end):
        return _PrefixLeakyProbe(
            None, "mixed_early_leak", str(d[0].date()), str(end.date()),
            use_dynamic_pool=True, pit_enabled=False, data_bindings={},
            stock_pools_by_period=pools_mixed,
        )

    full = mixed(d[-1])
    assert full.get_factor_values_unfiltered().index.tolist() == [d[4], d[6]]
    assert mixed(d[3]).get_factor_values_unfiltered().loc[d[2], a] == 3.0
    g_mixed = verify_factor_causality(full, n_truncations=2, use_cache=False)
    assert (g_mixed.ok, g_mixed.causal_passed, g_mixed.failure_reason) == (
        False, False, "lookahead_truncation_mismatch"
    )

    pools_multi = {
        str(d[3].date()): [a], str(d[4].date()): [b],
        str(d[5].date()): [a, b], str(d[7].date()): [b],
    }

    def mixed_multi(end):
        return _PrefixLeakyProbe(
            None, "mixed_multi_change", str(d[0].date()), str(end.date()),
            use_dynamic_pool=True, pit_enabled=False, data_bindings={},
            stock_pools_by_period=pools_multi,
        )

    full_multi = mixed_multi(d[-1])
    assert full_multi.get_factor_values_unfiltered().index.tolist() == [d[3], d[4], d[6]]
    assert mixed_multi(d[3]).get_factor_values_unfiltered().loc[d[2], a] == 3.0
    g_multi = verify_factor_causality(full_multi, n_truncations=2, use_cache=False)
    assert (g_multi.ok, g_multi.causal_passed, g_multi.failure_reason) == (
        False, False, "lookahead_truncation_mismatch"
    )
