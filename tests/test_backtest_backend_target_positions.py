"""Tests for opt-in futures concrete-contract target_positions export."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from backtest_and_analysis.execution_record.metrics import resolve_session_date
from factor_synthesis.orchestration.backtest_bridge import run_vectorbt_backtest
from factor_synthesis.vectorbt_adapter.equity_runner import artifacts as art_mod
from factor_synthesis.vectorbt_adapter.portfolio_policy import SharedPortfolioPolicy
from targets import signal_export as se_mod
from tests import test_backtest_backend_vectorbt_record as rec_test
from tests import test_deploy_target_contracts_and_signal_export as se_test
from utils.contracts.execution_record import read_execution_record
from utils.contracts.execution_result import config_sha256
from utils.session_calendar import SessionCalendar
from utils.time_axis import BarSchedule
from utils.trading_calendar import TradingCalendar


def _shfe_slot(dates: pd.DatetimeIndex, *, delta: float = 0.0, roll_idx: int = 4):
    slot, cal, prices = rec_test._build_roll_slot(dates, delta=delta, roll_idx=roll_idx)
    orig_read = slot.bar_feed.read_execution_bars
    orig_resolve = slot.universe.resolve_active_contract

    def _sfx(cid: str) -> str:
        return cid if cid == "RB" or "." in cid else f"{cid}.SHFE"

    def _read(insts, *a, **kw):
        df = orig_read([str(x).split(".", 1)[0] for x in insts], *a, **kw)
        df["instrument_id"] = df["instrument_id"].map(_sfx)
        df["concrete_instrument_id"] = df["concrete_instrument_id"].map(_sfx)
        return df

    slot.slot_id = "cn_futures"
    slot.bar_feed.read_execution_bars = _read
    slot.universe.resolve_active_contract = lambda i, **kw: _sfx(orig_resolve(i, **kw))
    return slot, cal, prices


def _run_fut(
    root: Path, dates: pd.DatetimeIndex, prices: pd.DataFrame, slot: Any,
    *, emit: bool, audit: bool = False, name: str = "fut_demo", synth: Any = None,
) -> tuple[dict[str, Any], Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    tk: dict[str, Any] = {
        "top_k": 1, "cost_rate": 0.0, "slippage": 0.0, "init_cash": 1_000_000.0,
        "score_source": "input_factor", "enable_tday_filter": False,
        "rebalance_freq": "weekly", "execution_mode": "futures_contract",
        "futures_execution": {"margin_rate": 0.1, "roll_sizing": "same_lots"},
        **({"enable_portfolio_audit": True} if audit else {}),
    }
    cfg: dict[str, Any] = {
        "analysis_period": {"start_date": dates[0].strftime("%Y-%m-%d"), "end_date": dates[-1].strftime("%Y-%m-%d")},
        "synthesis_methods": {name: {"method": "size_conditional_elasticnet"}},
        "performance_evaluation": {"top_k_strategy": tk},
        **({"output_settings": {"diagnostics_output_dir": str(root / "diag")}} if audit else {}),
    }
    cfg_path = root / "cfg.json"
    cfg_path.write_text(json.dumps(cfg, sort_keys=True), encoding="utf-8")
    ret_dir = root / "ret"
    if synth is None:
        synth = rec_test._make_bridge_synth(root, cfg, ret_dir=ret_dir, prices=prices, slot=slot)
        synth.config_path = str(cfg_path)
    synth.emit_target_positions = emit
    scores = pd.DataFrame({"RB": [1.0] * len(dates)}, index=dates)
    run_vectorbt_backtest(synth, scores, "fut_factor", prices.stack().rename_axis(["date", "asset"]), synthesis_name=name)
    return synth._vectorbt_result_summaries[-1], ret_dir, cfg_path


def _clean_row(row: dict[str, Any], drop: set[str]) -> dict[str, Any]:
    out = {k: v for k, v in row.items() if k not in drop}
    out["return_series_artifact"] = {
        k: v for k, v in row["return_series_artifact"].items()
        if k not in {"path", "metadata_path", "data_refs"}
    }
    return out


def test_ce1_ce2_default_off_and_on_off_invariance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CE1 & CE2: off matches golden; on preserves hashes/record_key and old fields."""
    eq_d = pd.bdate_range("2024-01-02", periods=10)
    cal_stub = TradingCalendar(eq_d, "2024-01-01", "2024-01-21", annual_sessions_basis=252.0)
    monkeypatch.setattr("utils.trading_calendar.load_trading_calendar", lambda *a, **k: cal_stub)
    stocks = ["A", "B", "C", "D"]
    eq_s = pd.DataFrame([[4., 3., 2., 1.]] * 5 + [[1., 2., 3., 4.]] * 5, index=eq_d, columns=stocks)
    eq_p = pd.DataFrame({s: np.linspace(b, b + 1.8, 10) for s, b in zip(stocks, [10., 20., 15., 12.])}, index=eq_d)
    eq_cfg = {
        "analysis_period": {"start_date": "2024-01-02", "end_date": "2024-01-15"},
        "synthesis_methods": {"eq_demo": {"method": "size_conditional_elasticnet"}},
        "performance_evaluation": {"top_k_strategy": {"top_k": 2, "cost_rate": 0.001, "slippage": 0.0005, "init_cash": 100_000.0, "score_source": "input_factor", "enable_tday_filter": False, "rebalance_freq": "weekly", "weighting": {"scheme": "signal"}}},
    }
    for flag, tag in ((False, "eq_off"), (True, "eq_on")):
        s = rec_test._make_bridge_synth(tmp_path / tag, eq_cfg, ret_dir=tmp_path / tag / "ret", prices=eq_p)
        s.emit_target_positions = flag
        run_vectorbt_backtest(s, eq_s, "eq_factor", eq_p.stack().rename_axis(["date", "asset"]), synthesis_name="eq_demo")
        row = s._vectorbt_result_summaries[0]
        assert not (tmp_path / tag / "ret/target_positions").exists()
        assert ("target_positions_error" in row) is flag and "target_positions_path" not in row
        if not flag:
            rec_test._assert_nested_equal(_clean_row(row, {"execution_record_path", "record_metrics"}), rec_test._EQ_GOLDEN_ROW)

    dates = pd.bdate_range("2025-01-06", periods=8)
    slot, _, prices = rec_test._build_roll_slot(dates, delta=0.0, roll_idx=4)
    r_off, ret_off, cfg_off = _run_fut(tmp_path / "off", dates, prices, slot, emit=False)
    r_on, _, cfg_on = _run_fut(tmp_path / "on", dates, prices, slot, emit=True)
    assert not (ret_off / "target_positions").exists()
    assert "target_positions_path" not in r_off and "target_positions_error" not in r_off
    assert Path(r_on["target_positions_path"]).is_file() and "target_positions_error" not in r_on
    assert config_sha256(cfg_off) == config_sha256(cfg_on)
    rec_off = read_execution_record(r_off["execution_record_path"])
    rec_on = read_execution_record(r_on["execution_record_path"])
    assert rec_off.metadata.bundle_hash == rec_on.metadata.bundle_hash
    assert rec_off.metadata.backend_config_sha256 == rec_on.metadata.backend_config_sha256
    assert Path(r_off["execution_record_path"]).name == Path(r_on["execution_record_path"]).name
    base_drop = {"execution_record_path", "record_metrics"}
    rec_test._assert_nested_equal(_clean_row(r_off, base_drop), rec_test._FUT_GOLDEN_ROW)
    rec_test._assert_nested_equal(_clean_row(r_on, base_drop | {"target_positions_path"}), rec_test._FUT_GOLDEN_ROW)


def test_ce3_ce4_roll_and_audit_parity(tmp_path: Path) -> None:
    """CE3 (I3/I5) & CE4 (I5): roll snapshot and audit decision_target_weight parity."""
    dates = pd.bdate_range("2025-01-06", periods=8)
    slot, cal, prices = _shfe_slot(dates, delta=50.0, roll_idx=4)
    row, ret_dir, _ = _run_fut(tmp_path, dates, prices, slot, emit=True, audit=True)
    tp = pd.read_parquet(row["target_positions_path"])
    assert list(tp.columns) == ["timestamp_utc", "session_id", "instrument_id", "target_weight"]
    assert "RB" not in set(tp["instrument_id"])
    assert Path(row["target_positions_path"]).parent == ret_dir.resolve() / "target_positions"

    roll_sid = dates[4].strftime("%Y-%m-%d")
    pre_w = float(tp.loc[tp["session_id"] < roll_sid, "target_weight"].iloc[-1])
    roll_map = tp.loc[tp["session_id"] == roll_sid].set_index("instrument_id")["target_weight"].to_dict()
    assert roll_map == {"RB2505.SHFE": 0.0, "RB2510.SHFE": pre_w} and pre_w > 0.0
    fills = read_execution_record(row["execution_record_path"]).fills.to_pandas()
    for ts, grp in fills.groupby("timestamp_utc"):
        sid = resolve_session_date(cal, pd.Timestamp(ts), bar_frequency="1d")
        assert set(grp["instrument_id"]).issubset(set(tp.loc[tp["session_id"] == sid, "instrument_id"]))

    audit = pd.read_csv(tmp_path / "diag/portfolio_audit/fut_demo_top_k.target_instructions.csv")
    audit["sid"] = pd.to_datetime(audit["date"]).dt.strftime("%Y-%m-%d")
    for _, arow in audit.iterrows():
        cid = "RB2505.SHFE" if arow["sid"] < roll_sid else "RB2510.SHFE"
        got = tp.loc[(tp["session_id"] == arow["sid"]) & (tp["instrument_id"] == cid), "target_weight"].iloc[0]
        assert got == pytest.approx(float(arow["decision_target_weight"]), rel=0.0, abs=1e-12)


def test_ce6_signal_export_v2_handoff(tmp_path: Path) -> None:
    """CE6: exported parquet produces verified signal_export.v2 with matching weights."""
    dates = pd.bdate_range("2025-01-06", periods=8)
    slot, cal, prices = _shfe_slot(dates, delta=50.0, roll_idx=4)
    row, _, _ = _run_fut(tmp_path, dates, prices, slot, emit=True)
    tp = pd.read_parquet(row["target_positions_path"])
    db_path, _ = se_test._make_synthetic_cn_futures_db(tmp_path)
    bundle, sources = se_test._make_bundle(tmp_path, slot_id="cn_futures", frequency="1d", allow_short=True, benchmark_instrument=None, strategy_id="nere2826_ce6")
    bundle = dataclasses.replace(bundle, calendar_hash=cal.calendar_hash, bundle_hash="")
    bdir, out_dir = tmp_path / "bundle", tmp_path / "v2"
    se_test.write_strategy_bundle(bundle, bdir, source_files=sources)
    manifest = se_mod.export_signal_artifacts(bdir, out_dir, target_positions=tp, market_db=db_path, slot=slot)
    assert manifest.metadata["schema_version"] == se_mod.SIGNAL_EXPORT_SCHEMA_VERSION_V2
    assert se_mod.SignalExportTarget().verify_alignment(bdir, out_dir, market_db=db_path, slot=slot).passed is True
    exp = pd.read_parquet(out_dir / "target_positions.parquet")
    pd.testing.assert_series_equal(exp["target_weight"].reset_index(drop=True), tp["target_weight"].reset_index(drop=True), check_names=False)


def test_ce5_prefix_invariance_i1(tmp_path: Path) -> None:
    """CE5 (I1): truncating or perturbing future prices preserves rows <= T1."""
    dates = pd.bdate_range("2025-01-06", periods=10)
    cut_sid = dates[5].strftime("%Y-%m-%d")
    s_full, _, p_full = _shfe_slot(dates, delta=20.0, roll_idx=4)
    tp_full = pd.read_parquet(_run_fut(tmp_path / "full", dates, p_full, s_full, emit=True)[0]["target_positions_path"])
    s_tr, _, p_tr = _shfe_slot(dates[:6], delta=20.0, roll_idx=4)
    tp_tr = pd.read_parquet(_run_fut(tmp_path / "trunc", dates[:6], p_tr, s_tr, emit=True)[0]["target_positions_path"])
    pd.testing.assert_frame_equal(tp_full.loc[tp_full["session_id"] <= cut_sid].reset_index(drop=True), tp_tr.reset_index(drop=True))
    s_pt, _, p_pt = _shfe_slot(dates, delta=20.0, roll_idx=4)
    p_pt.iloc[6:, 0] *= 3.0
    tp_pt = pd.read_parquet(_run_fut(tmp_path / "pert", dates, p_pt, s_pt, emit=True)[0]["target_positions_path"])
    pd.testing.assert_frame_equal(tp_full.loc[tp_full["session_id"] <= cut_sid].reset_index(drop=True), tp_pt.loc[tp_pt["session_id"] <= cut_sid].reset_index(drop=True))


def test_ce7_ce8_multi_trial_and_error_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CE7 & CE8: multi-trial isolation; missing NAV / active_contract fail explicitly."""
    dates = pd.bdate_range("2025-01-06", periods=8)
    slot, _, prices = _shfe_slot(dates, delta=0.0, roll_idx=4)
    mt_root = tmp_path / "mt"
    mt_root.mkdir()
    _run_fut(mt_root / "seed", dates, prices, slot, emit=False, name="t1")
    cfg = json.loads((mt_root / "seed/cfg.json").read_text(encoding="utf-8"))
    cfg["synthesis_methods"] = {
        "t1": {"method": "size_conditional_elasticnet"},
        "t2": {"method": "size_conditional_elasticnet"},
    }
    synth = rec_test._make_bridge_synth(mt_root, cfg, ret_dir=mt_root / "ret", prices=prices, slot=slot)
    r1, _, _ = _run_fut(mt_root, dates, prices, slot, emit=True, name="t1", synth=synth)
    p1 = Path(r1["target_positions_path"])
    h1 = hashlib.sha256(p1.read_bytes()).hexdigest()
    _run_fut(mt_root, dates, prices, slot, emit=True, name="t2", synth=synth)
    by_id = {r["trial_id"]: r for r in synth._vectorbt_result_summaries}
    assert set(by_id) == {"t1_top_k", "t2_top_k"}
    p2 = Path(by_id["t2_top_k"]["target_positions_path"])
    assert p1 != p2 and p1.is_file() and p2.is_file()
    assert hashlib.sha256(p1.read_bytes()).hexdigest() == h1
    assert not pd.read_parquet(p1).empty and not pd.read_parquet(p2).empty

    orig_prepare = SharedPortfolioPolicy.prepare
    monkeypatch.setattr(SharedPortfolioPolicy, "prepare", lambda self, *a, **k: dataclasses.replace(orig_prepare(self, *a, **k), capture_decisions=False))
    r_err, ret_err, _ = _run_fut(tmp_path / "nocap", dates, prices, slot, emit=True)
    assert "decision_portfolio_values" in r_err.get("target_positions_error", "")
    assert "target_positions_path" not in r_err and not (ret_err / "target_positions").exists()
    rec_test._assert_nested_equal(_clean_row(r_err, {"execution_record_path", "record_metrics", "target_positions_error"}), rec_test._FUT_GOLDEN_ROW)

    stub = SimpleNamespace(execution_mode="futures_contract", return_series_output_dir=tmp_path / "miss", return_series_trial_id="m1", slot=slot, frequency="1d")
    tw = pd.DataFrame({"RB": [100_000.0]}, index=dates[:1])
    tw.attrs["decision_portfolio_values"] = {dates[0]: 1_000_000.0}
    path, err = art_mod.write_futures_target_positions_artifact(stub, target_values=tw, active_contract={})
    assert path is None and err is not None and "active_contract" in err


def test_target_positions_stay_out_of_bundle_provenance(tmp_path, monkeypatch):
    from factor_synthesis.orchestration import synthesizer as mod

    dates = pd.bdate_range("2025-01-06", periods=8)
    slot, _, prices = _shfe_slot(dates, delta=50.0)
    _run_fut(tmp_path, dates, prices, slot, emit=False)
    cfg = json.loads((tmp_path / "cfg.json").read_text())
    synth = rec_test._make_bridge_synth(
        tmp_path, cfg, ret_dir=tmp_path / "ret", prices=prices, slot=slot
    )
    synth._run_local_reranker_profile = synth._clear_run_factor_panel_cache = lambda: None
    synth._validate_synthesis_backtest_outcomes = lambda *args, **kwargs: None
    synth.rolling_window_synthesis = lambda name, _: _run_fut(
        tmp_path, dates, prices, slot, emit=True, name=name, synth=synth
    )
    synth._emit_strategy_bundle = lambda **kw: mod.FactorSynthesizer._emit_strategy_bundle(synth, **kw)

    def check_bundle_input(_synth, *, execution, metrics):
        row = metrics["backtest_runs"][0]
        assert {"target_positions_path", "target_positions_error"}.isdisjoint(row)

    monkeypatch.setattr(mod._bundle_emitter, "emit_strategy_bundle", check_bundle_input)
    metrics = {}
    mod.FactorSynthesizer.run_synthesis(synth, metrics=metrics)
    assert Path(metrics["backtest_runs"][0]["target_positions_path"]).is_file()


def test_target_positions_io_error_preserves_backtest(tmp_path, monkeypatch):
    dates = pd.bdate_range("2025-01-06", periods=8)
    slot, _, prices = _shfe_slot(dates, delta=50.0)
    plain, _, _ = _run_fut(tmp_path / "off", dates, prices, slot, emit=False)
    mkstemp = art_mod.tempfile.mkstemp

    def denied(*args, **kwargs):
        if Path(kwargs.get("dir") or ".").name == "target_positions":
            raise PermissionError("target positions directory is not writable")
        return mkstemp(*args, **kwargs)

    monkeypatch.setattr(art_mod.tempfile, "mkstemp", denied)
    row, ret_dir, _ = _run_fut(tmp_path / "on", dates, prices, slot, emit=True)
    assert row["annual_return"] == plain["annual_return"]
    assert "error" not in row and "target_positions_path" not in row
    assert "not writable" in row["target_positions_error"]
    assert not list((ret_dir / "target_positions").glob("*.parquet"))
    assert not list((ret_dir / "target_positions").glob("*.tmp"))


def test_unresolved_first_bar_reports_target_positions_error(tmp_path):
    dates = pd.bdate_range("2025-01-06", periods=8)
    slot, _, prices = _shfe_slot(dates, delta=50.0)
    _run_fut(tmp_path, dates, prices, slot, emit=False)
    cfg = json.loads((tmp_path / "cfg.json").read_text())
    futures = cfg["performance_evaluation"]["top_k_strategy"]["futures_execution"]
    futures["missing_execution_bar_policy"] = "hold"
    original = slot.universe.resolve_active_contract

    def resolve(inst, *, as_of_utc, session_date=None):
        if str(session_date or as_of_utc)[:10] == "2025-01-06":
            raise ValueError("no roll binding on first bar")
        return original(inst, as_of_utc=as_of_utc, session_date=session_date)

    slot.universe.resolve_active_contract = resolve
    ret_dir = tmp_path / "hold"
    synth = rec_test._make_bridge_synth(tmp_path, cfg, ret_dir=ret_dir, prices=prices, slot=slot)
    row, _, _ = _run_fut(tmp_path, dates, prices, slot, emit=True, synth=synth)
    assert "error" not in row and "target_positions_path" not in row
    assert "RB" in row["target_positions_error"]
    assert not list((ret_dir / "target_positions").glob("*.parquet"))


def test_no_target_instructions_is_explicit_error(tmp_path):
    dates = pd.bdate_range("2025-01-06", periods=8)
    slot, _, _ = _shfe_slot(dates, delta=50.0)
    runner = SimpleNamespace(
        execution_mode="futures_contract", return_series_output_dir=tmp_path,
        return_series_trial_id="no_signal", frequency="1d", slot=slot,
    )
    weights = pd.DataFrame({"RB": [np.nan]}, index=dates[:1])
    weights.attrs["decision_portfolio_values"] = {}
    path, err = art_mod.write_futures_target_positions_artifact(
        runner, target_values=weights, active_contract={(0, "RB"): "RB2505.SHFE"}
    )
    assert path is None and err
    assert not list(tmp_path.rglob("*.parquet"))


def test_real_bundle_hash_unchanged_with_emit_toggle(tmp_path: Path) -> None:
    """CE2 (real StrategyBundle): fixed config/run_id/execution_id yields identical bundle_hash."""
    from factor_synthesis.orchestration import bundle_emitter as be
    from factor_synthesis.orchestration.synthesizer import FactorSynthesizer

    dates = pd.bdate_range("2025-01-06", periods=8)
    slot, _, prices = _shfe_slot(dates, delta=50.0)
    slot.slot_config_hash, slot.slot_data_fingerprint = "0" * 64, None
    slot.aux_features = SimpleNamespace(universe_filter_plugin=None)
    _run_fut(tmp_path / "seed", dates, prices, slot, emit=False)
    cfg_path = tmp_path / "seed/cfg.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    synth_cfg = {"method": "lasso", "preprocess": {"ALL": "zscore"}}
    cfg["synthesis_methods"] = {"fut_demo": synth_cfg}
    cfg["performance_evaluation"]["top_k_strategy"]["enabled"] = False
    cfg["output_settings"] = {"weights_output_dir": str(tmp_path)}
    cfg_path.write_text(json.dumps(cfg, sort_keys=True), encoding="utf-8")
    model = be.build_lasso_bundle_model(
        train_end="2025-01-03", weights={"f1": 1.0},
        model_info={"selected_blend_ratio": 0.0}, synthesis_config=synth_cfg, parent_baseline={},
    )
    mfile = tmp_path / "lasso_model_bundle_fut_demo.json"
    mfile.write_text(json.dumps({"index": {"models": [model]}}), encoding="utf-8")
    fdf = pd.DataFrame({"f1": [1.0] * len(dates)}, index=pd.MultiIndex.from_product([dates, ["RB"]], names=["date", "stock_code"]))
    shared_ret = tmp_path / "shared_ret"

    def _emit(tag: str, emit: bool) -> dict[str, Any]:
        bridge = rec_test._make_bridge_synth(tmp_path, cfg, ret_dir=shared_ret, prices=prices, slot=slot)
        bridge.config_path, bridge.run_id = str(cfg_path), "fixed_run"
        bridge._resolve_universe_filter_snapshot = lambda *a, **k: {"quality_filter_enabled": False}
        bridge._resolve_effective_execution_profile = lambda **k: dataclasses.asdict(slot.microstructure.execution_profile)
        bridge._compute_execution_bars_fingerprint = lambda **k: {"execution_bars_sha256": "0" * 64}
        row, _, _ = _run_fut(tmp_path / tag, dates, prices, slot, emit=emit, synth=bridge)
        s = object.__new__(FactorSynthesizer)
        s.config, s.config_path, s.run_id, s.frequency = cfg, str(cfg_path), "fixed_run", "1d"
        s.execution_dir = tmp_path / tag / "exec_1"
        s.execution_dir.mkdir(parents=True, exist_ok=True)
        s.factor_values_store, s.factor_duckdb_path, s.factor_identities = None, None, {"f1": "1" * 64}
        s._slot_id, s._slot_config_obj, s._bundle_syntheses = "cn_futures", None, {}
        s._get_slot, s._execution_artifacts = (lambda: slot), None
        s._record_bundle_synthesis(
            synthesis_name="fut_demo", method="lasso", synthesis_config=synth_cfg,
            training_factor_names=["f1"], factor_df=fdf,
            model_artifact_files=[("model_bundle", str(mfile))], model_infos=[{"feature_names": ["f1"]}],
        )
        s._bundle_backtests = bridge._bundle_backtests
        metrics: dict[str, Any] = {"backtest_runs": [row]}
        s._emit_strategy_bundle(execution={"expected": 1, "completed": 1, "failed": 0, "errors": []}, metrics=metrics)
        return metrics

    m_off, m_on = _emit("off", False), _emit("on", True)
    h_off, h_on = m_off["strategy_bundle"]["bundle_hash"], m_on["strategy_bundle"]["bundle_hash"]
    assert len(h_off) == 64 and h_off == h_on
    assert Path(m_on["backtest_runs"][0]["target_positions_path"]).is_file()
    prov = json.loads((Path(m_on["strategy_bundle"]["bundle_dir"]) / "provenance/execution_result.json").read_text())
    assert {"target_positions_path", "target_positions_error"}.isdisjoint(prov["metrics"]["backtest_runs"][0])


def test_night_session_i2_shfe_rb_5min(tmp_path: Path) -> None:
    """I2: SHFE_RB 5min night bar 2025-12-29T13:00Z maps to session 2025-12-30 and aligns with fills."""
    cal = SessionCalendar("SHFE_RB", "2025-12-29", "2025-12-30", rth_reference_calendar="SHFE_Day")
    ts = pd.Timestamp("2025-12-29T13:00:00Z")
    idx = pd.DatetimeIndex([ts])
    runner = SimpleNamespace(
        execution_mode="futures_contract", return_series_output_dir=tmp_path,
        return_series_trial_id="night_rb", frequency="5min", slot=SimpleNamespace(calendar=cal),
    )
    tw = pd.DataFrame({"RB": [200_000.0]}, index=idx)
    tw.attrs["decision_portfolio_values"] = {ts: 1_000_000.0}
    tp_path, err = art_mod.write_futures_target_positions_artifact(
        runner, target_values=tw, active_contract={(0, "RB"): "RB2505.SHFE"}
    )
    assert err is None and tp_path is not None
    tp = pd.read_parquet(tp_path)
    assert len(tp) == 1 and tp["session_id"].iloc[0] == "2025-12-30"
    assert tp["instrument_id"].iloc[0] == "RB2505.SHFE"
    assert tp["target_weight"].iloc[0] == pytest.approx(0.2, rel=0.0, abs=1e-12)
    orders = pd.DataFrame([{
        "Timestamp": ts, "Column": "RB", "Side": "Buy", "Size": 1.0, "Price": 3000.0,
        "Fees": 0.0, "Lots": 1.0, "Contract Multiplier": 10.0, "Concrete Instrument": "RB2505.SHFE",
    }])
    pf = SimpleNamespace(
        _init_cash=1_000_000.0, lots_history=pd.DataFrame({"RB": [1.0]}, index=idx),
        value=lambda: pd.Series([1_000_000.0], index=idx),
    )
    rec_path, _ = art_mod.write_execution_record_artifact(runner, pf, orders_frame=orders)
    assert rec_path is not None
    rec = read_execution_record(rec_path)
    assert rec.fills.to_pandas()["timestamp_utc"].iloc[0] == tp["timestamp_utc"].iloc[0]


def test_target_positions_path_stat_error_preserves_backtest(tmp_path, monkeypatch):
    dates = pd.bdate_range("2025-01-06", periods=8)
    slot, _, prices = _shfe_slot(dates, delta=50.0)
    plain, _, _ = _run_fut(tmp_path / "off", dates, prices, slot, emit=False)
    is_symlink = Path.is_symlink

    def denied(path):
        if path.parent.name == "target_positions" and path.suffix == ".parquet":
            raise PermissionError("target positions path is not accessible")
        return is_symlink(path)

    monkeypatch.setattr(Path, "is_symlink", denied)
    row, ret_dir, _ = _run_fut(tmp_path / "on", dates, prices, slot, emit=True)
    assert "error" not in row
    assert row["annual_return"] == plain["annual_return"]
    assert "target_positions_path" not in row
    assert "not accessible" in row["target_positions_error"]
    assert not list((ret_dir / "target_positions").glob("*.parquet"))


def test_shfe_rb_daily_target_positions_bar_start_and_signal_validation_nere2827(tmp_path: Path) -> None:
    """CE4, CE5 & CE6 (I2/I5): daily target_positions uses BarSchedule start_utc while execution_record stays 07:00Z."""
    from tools.agent_harness.handlers._backtest_executors import _load_snapshot_bars_and_validate_signals

    dates = pd.DatetimeIndex(["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09"])
    slot, _, prices = _shfe_slot(dates, delta=0.0, roll_idx=3)
    shfe_cal = SessionCalendar("SHFE_RB", "2026-01-05", "2026-01-09")
    slot.calendar = shfe_cal
    r_off, ret_off, _ = _run_fut(tmp_path / "off", dates, prices, slot, emit=False)
    r_on, _, _ = _run_fut(tmp_path / "on", dates, prices, slot, emit=True)

    # CE5: emit=False omits target_positions and preserves default execution_record outputs.
    assert not (ret_off / "target_positions").exists()
    assert "target_positions_path" not in r_off
    rec_off = read_execution_record(r_off["execution_record_path"])
    rec_on = read_execution_record(r_on["execution_record_path"])
    assert rec_off.metadata.bundle_hash == rec_on.metadata.bundle_hash
    pd.testing.assert_frame_equal(rec_off.equity.to_pandas(), rec_on.equity.to_pandas())

    # CE4: target_positions 2026-01-05 uses bar start (01:00Z); execution_record equity stays 07:00Z.
    tp = pd.read_parquet(r_on["target_positions_path"])
    row_0105 = tp.loc[tp["session_id"] == "2026-01-05"]
    assert not row_0105.empty
    sched = BarSchedule(shfe_cal, "1d", view="ETH", bucket_strategy="session")
    expected_start = pd.Timestamp(sched.for_session("2026-01-05")["start_utc"].iloc[0]).tz_convert("UTC")
    assert expected_start == pd.Timestamp("2026-01-05T01:00:00Z")
    assert pd.Timestamp(row_0105["timestamp_utc"].iloc[0]).tz_convert("UTC") == expected_start
    eq_df = rec_on.equity.to_pandas()
    eq_0105 = eq_df.loc[eq_df["session_date"] == "2026-01-05"]
    assert pd.Timestamp(eq_0105["timestamp_utc"].iloc[0]).tz_convert("UTC") == pd.Timestamp("2026-01-05T07:00:00Z")

    # CE6: exported signal_export.v2 passes backtest handler signal timestamp validation.
    db_path, _ = se_test._make_synthetic_cn_futures_db(tmp_path)
    bundle, sources = se_test._make_bundle(
        tmp_path, slot_id="cn_futures", frequency="1d", allow_short=True,
        benchmark_instrument=None, strategy_id="nere2827_ce6",
    )
    bundle = dataclasses.replace(bundle, calendar_hash=shfe_cal.calendar_hash, bundle_hash="")
    bdir, v2_dir = tmp_path / "bundle", tmp_path / "v2"
    se_test.write_strategy_bundle(bundle, bdir, source_files=sources)
    manifest = se_mod.export_signal_artifacts(bdir, v2_dir, target_positions=tp, market_db=db_path, slot=slot)
    assert manifest.metadata["schema_version"] == se_mod.SIGNAL_EXPORT_SCHEMA_VERSION_V2
    sig_df = pd.read_parquet(v2_dir / "target_positions.parquet")

    snap_dir = tmp_path / "snap"
    snap_dir.mkdir()
    bar_rows = []
    for day in sorted(set(tp["session_id"])):
        bar = sched.for_session(day).iloc[0]
        for inst in sorted(set(tp["instrument_id"])):
            bar_rows.append({"instrument_id": inst, "timestamp_utc": bar.start_utc, "end_utc": bar.end_utc, "open": 3000.0, "high": 3010.0, "low": 2990.0, "close": 3005.0, "volume": 100.0})
    pd.DataFrame(bar_rows).to_parquet(snap_dir / "bars.parquet", index=False)
    snap = SimpleNamespace(
        snapshot_dir=snap_dir,
        date_window={"start": "2026-01-05", "label_end": "2026-01-09"},
        manifest=SimpleNamespace(pit_metadata={"view": "ETH", "bucket_strategy": "session"}, tables={"bars": {"relpath": "bars.parquet"}}),
    )
    bars_df, bar_sids, exact_bars = _load_snapshot_bars_and_validate_signals(snap, sig_df, slot, "1d")
    assert len(bars_df) == len(bar_rows) and len(bar_sids) == len(bar_rows) and exact_bars
