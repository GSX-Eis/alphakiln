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
    assert rejected_pit.failure_reason == "pit_replay_unsupported_on_ashare_panel"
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
    assert causal_gate.fast_path_allowed is True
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
        ("c5_pit_replay_none", None, "pit_replay", False, "failed_rejected", "rejected", "pit_replay_unsupported_on_ashare_panel"),
        ("c5_pit_replay_true", True, "pit_replay", False, "failed_rejected", "rejected", "pit_replay_unsupported_on_ashare_panel"),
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
