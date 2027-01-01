from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import run_factor_synthesis
from factor_synthesis.core.factor_ops import apply_feature_preprocessing
from factor_synthesis.pipeline.lightgbm_method import run_lightgbm_synthesis
from factor_synthesis.vectorbt_adapter.backtest_runner import VectorBTBacktestRunner


def test_prediction_window_stops_at_analysis_end() -> None:
    start, end, days = run_factor_synthesis._bounded_prediction_window(
        "2023-12-01", 179, "2023-12-31"
    )

    assert start == pd.Timestamp("2023-12-02")
    assert end == pd.Timestamp("2023-12-31")
    assert days == 29


def test_build_lasso_selection_record_marks_grid_boundaries() -> None:
    record = run_factor_synthesis._build_lasso_selection_record(
        {
            "train_start": "2023-01-01",
            "train_end": "2024-01-01",
            "validation_start": "2024-01-02",
            "alpha": 0.0005,
            "l1_ratio": 0.9,
            "cv_score": 0.12,
            "cv_metric": "deflated_sharpe",
            "cv_candidate_count": 200,
            "cv_folds": 5,
            "alpha_grid_min": 0.0005,
            "alpha_grid_max": 0.005,
            "l1_ratio_grid": [0.3, 0.5, 0.7, 0.9],
        },
        {
            "model_type": "elasticnet",
            "sample_weight_decay": 0.998,
            "neutralization": "none",
            "target_period": 5,
        },
    )

    assert record["alpha_at_lower_bound"] is True
    assert record["alpha_at_upper_bound"] is False
    assert record["alpha_in_grid"] is True
    assert record["alpha_invalid"] is False
    assert record["l1_at_upper_bound"] is True
    assert record["cv_score"] == 0.12
    assert record["cv_candidate_count"] == 200


def test_lasso_selection_record_keeps_pre_blend_residual_sleeve() -> None:
    record = run_factor_synthesis._build_lasso_selection_record(
        {
            "alpha": 0.01,
            "l1_ratio": 0.9,
            "residual_sleeve_n_selected": 1,
            "residual_sleeve_selected_features": ["ResidualA"],
            "residual_sleeve_coefficients": {"ResidualA": 0.2},
        },
        {"lasso_alpha_range": [0.01], "l1_ratio_range": [0.9]},
    )

    assert record["residual_sleeve_n_selected"] == 1
    assert record["residual_sleeve_selected_features"] == ["ResidualA"]
    assert record["residual_sleeve_coefficients"] == {"ResidualA": 0.2}


def test_build_lightgbm_bundle_payload_derives_model_file_from_model_path(tmp_path) -> None:
    model_path = tmp_path / "lgb_model_2024-01-31.txt"
    model_path.write_text("tree\nleaf\n", encoding="utf-8")

    model_info = {
        "train_start": "2023-01-01",
        "train_end": "2024-01-31",
        "predict_start": "2024-02-01",
        "predict_end": "2024-02-29",
        "model_path": str(model_path),
        "feature_names": ["alpha_1", "alpha_2"],
    }

    index_models, index_data, bundle_data = run_factor_synthesis._build_lightgbm_bundle_payload(
        [model_info],
        synthesis_name="lightgbm_demo",
        factor_group="demo_group",
        experiment="LightGBM",
        created_at="2026-04-22 10:00:00",
    )

    assert index_models[0]["model_file"] == model_path.name
    assert model_info["model_file"] == model_path.name
    assert index_data["models"][0]["model_file"] == model_path.name
    assert bundle_data["models"] == {model_path.name: "tree\nleaf\n"}


def test_build_lightgbm_bundle_payload_raises_for_missing_model_file(tmp_path) -> None:
    missing_model_path = tmp_path / "missing_model.txt"

    with pytest.raises(FileNotFoundError, match="缺少模型文件"):
        run_factor_synthesis._build_lightgbm_bundle_payload(
            [{"model_path": str(missing_model_path)}],
            synthesis_name="lightgbm_demo",
            factor_group="demo_group",
            experiment="LightGBM",
            created_at="2026-04-22 10:00:00",
        )


def test_build_algorithm_model_evidence_keeps_linear_window_details() -> None:
    evidence = run_factor_synthesis._build_algorithm_model_evidence(
        method="lasso",
        synthesis_name="elasticnet_demo",
        model_infos=[
            {
                "train_start": "2022-01-01",
                "train_end": "2022-12-31",
                "validation_start": "2023-01-01",
                "validation_end": "2023-03-31",
                "predict_start": "2023-01-01",
                "predict_end": "2023-03-31",
                "coefficients": {"alpha_1": 0.4, "alpha_2": -0.1},
                "r2_score": 0.12,
                "validation_r2": -0.03,
                "alpha": 0.001,
                "l1_ratio": 0.7,
                "cv_score": 0.21,
                "cv_metric": "deflated_sharpe",
                "cv_candidate_count": 20,
                "n_selected": 2,
                "n_features": 2,
                "training_window_audit": {
                    "missing_rate_by_factor": {"alpha_1": 0.0, "alpha_2": 0.02},
                    "removed_factors": [],
                    "survival_ratio": 1.0,
                },
            }
        ],
        diagnostics={
            "outer_folds": [
                {
                    "fold": 1,
                    "start": "2023-01-01",
                    "end": "2023-03-31",
                    "observations": 60,
                    "annual_return": 0.1,
                    "sharpe_ratio": 1.2,
                    "max_drawdown": -0.04,
                }
            ],
            "annual_turnover": 4.0,
        },
    )

    window = evidence["windows"][0]
    assert window["fit"]["train_r2"] == 0.12
    assert window["fit"]["validation_r2"] == -0.03
    assert window["factors"][0] == {
        "factor_id": "alpha_1",
        "attribution": 0.4,
        "abs_rank": 1,
        "selected": True,
        "sign": 1,
        "missing_rate": 0.0,
        "removed": False,
    }
    assert window["outer_fold"]["observations"] == 60
    assert window["outer_fold"]["turnover"] is None
    assert window["outer_fold"]["realized_cost"] is None
    assert evidence["summary"]["factors"]["alpha_1"]["selection_frequency"] == 1.0


def test_build_algorithm_model_evidence_uses_importance_without_fake_r2() -> None:
    evidence = run_factor_synthesis._build_algorithm_model_evidence(
        method="lightgbm",
        synthesis_name="lgb_demo",
        model_infos=[
            {
                "train_start": "2022-01-01",
                "train_end": "2022-12-31",
                "predict_start": "2023-01-01",
                "predict_end": "2023-03-31",
                "feature_importance": {"alpha_1": 7.0, "alpha_2": 0.0},
                "best_iteration": 12,
                "objective": "lambdarank",
            }
        ],
        diagnostics={},
    )

    window = evidence["windows"][0]
    assert window["attribution_kind"] == "feature_importance"
    assert window["fit"]["train_r2"] is None
    assert window["fit"]["validation_r2"] is None
    assert window["factors"][0]["sign"] is None
    assert window["factors"][0]["factor_id"] == "alpha_1"
    assert window["factors"][0]["attribution"] == 7.0


def test_build_algorithm_model_evidence_keeps_removed_factor_without_coefficient() -> None:
    evidence = run_factor_synthesis._build_algorithm_model_evidence(
        method="lasso",
        synthesis_name="removed",
        model_infos=[
            {
                "coefficients": {"F1": 0.2},
                "training_window_audit": {
                    "missing_rate_by_factor": {"F1": 0.0, "F2": 0.9},
                    "removed_factors": ["F2"],
                },
            }
        ],
        diagnostics={},
    )

    removed = next(item for item in evidence["windows"][0]["factors"] if item["factor_id"] == "F2")
    assert removed["attribution"] is None
    assert removed["sign"] is None
    assert removed["removed"] is True


@pytest.mark.parametrize("search", [False, True])
def test_lightgbm_bundle_export_and_vectorbt_replay_parity(
    tmp_path, monkeypatch, search
) -> None:
    """[I5] Bundle payload carries postprocess/preprocess metadata for exact VectorBT replay."""
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("QUANT_EXECUTION_DIR", str(tmp_path / "model-tracking"))
    try:
        _run_lightgbm_bundle_export_and_vectorbt_replay_parity(tmp_path, search)
    finally:
        from factor_synthesis.qlib_adapter.qlib_lgb_model import QLIB_LGB_AVAILABLE, _QLIB_INITIALIZED

        if QLIB_LGB_AVAILABLE and _QLIB_INITIALIZED:
            from qlib.workflow import R

            R.end_exp()


def _run_lightgbm_bundle_export_and_vectorbt_replay_parity(tmp_path, search) -> None:
    rng = np.random.default_rng(31)
    dates = pd.bdate_range("2025-02-03", periods=28)
    stocks = [f"S{i:02d}" for i in range(10)]
    idx = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock_code"])
    panel = pd.DataFrame(
        {
            "alpha": rng.normal(0.0, 1.0, size=len(idx)),
            "prior": np.exp(rng.normal(0.0, 1.2, size=len(idx))),
        },
        index=idx,
    )
    labels = pd.Series(
        0.01 * np.tanh(panel["alpha"].to_numpy()) + rng.normal(0.0, 0.002, size=len(idx)),
        index=idx,
        name="fwd_ret",
    )
    labels = labels.loc[labels.index.get_level_values("date") < dates[-1]].copy()
    labels.attrs["label_exit_dates"] = {
        dates[i]: dates[i + 1] for i in range(len(dates) - 1)
    }

    synth = SimpleNamespace(
        logger=logging.getLogger("test_lgb_bundle_parity"),
        config={
            "rolling_window": {"predict_window_days": 8, "min_train_samples": 20},
            "factor_groups": {"all": {"factors": ["alpha", "prior"]}},
        },
        _apply_feature_preprocessing=apply_feature_preprocessing,
    )
    train_start = dates[0].strftime("%Y-%m-%d")
    train_end = dates[-5].strftime("%Y-%m-%d")
    pred_dates = dates[-4:]
    daily_pools = {
        day.strftime("%Y-%m-%d"): [s for s in stocks if not (i in (1, 2) and s == "S00")]
        for i, day in enumerate(pred_dates)
    }
    panel.loc[(pred_dates[2], "S01"), "prior"] = np.nan

    cfg = {
        "objective": "regression",
        "target_period": 1,
        "target_cs_demean": True,
        "preprocess": {"ALL": "rank_zscore"},
        "_training_factor_names": ["alpha"],
        "blend_with_original_ratio": 0.5,
        "blend_weights": {"prior": 1.0},
        "lgb_n_estimators": 8,
        "lgb_min_child_samples": 4,
        "lgb_n_jobs": 1,
        "lgb_random_state": 42,
    }
    if search:
        cfg.update(lgb_enable_param_search=True, lgb_param_search_metric="ic", lgb_search_n_candidates=1)
    scores, model_info = run_lightgbm_synthesis(
        synth, panel, labels, train_start, train_end, cfg, output_dir=str(tmp_path), daily_pools=daily_pools
    )
    assert [(d, "S00") in scores.index for d in pred_dates] == [True, False, False, True]

    index_models, _, bundle_data = run_factor_synthesis._build_lightgbm_bundle_payload(
        [model_info],
        synthesis_name="lgb_blend_parity",
        factor_group="all",
        experiment="LightGBM",
        created_at="2026-11-29 17:00:00",
    )
    assert index_models[0]["postprocess_cs_standardize"] is True
    assert index_models[0]["standardization_method"] == {"ALL": "rank_zscore"}
    assert index_models[0]["blend_with_original_ratio"] == pytest.approx(0.5)
    if search:
        selection = index_models[0]["selection"]
        assert selection["cv_metric"] == "ic"
        assert selection["cv_score"] == model_info["param_search_info"]["best_final_score"]
        assert selection["effective_periods_per_year"] is None

    bundle_path = tmp_path / "lgb_bundle.json"
    import json

    bundle_path.write_text(json.dumps(bundle_data), encoding="utf-8")

    class _PanelLoader:
        def load_factors(self, date_str: str, req_stocks: list[str], factors: list[str]) -> pd.DataFrame:
            return panel.loc[pd.Timestamp(date_str)].reindex(index=req_stocks, columns=factors)

    runner = VectorBTBacktestRunner(
        {"top_k_strategy": {}, "calendar_filters": {}},
        bundle_path=str(bundle_path),
    )
    runner._factor_loader = _PanelLoader()
    replayed_days = {
        day: runner._compute_lgb_prediction(
            day.strftime("%Y-%m-%d"), daily_pools[day.strftime("%Y-%m-%d")]
        )[0]
        for day in pred_dates
    }
    replayed = pd.concat(replayed_days, names=["date", "stock_code"])
    pd.testing.assert_index_equal(scores.index, replayed.index)
    pd.testing.assert_series_equal(scores, replayed, check_names=False, rtol=0, atol=1e-12)


@pytest.mark.parametrize("mode", ["lasso", "lightgbm", "blend"])
def test_orchestration_bundle_emitter_parity_2b2_ce1(tmp_path, mode: str) -> None:
    """[I5 2B2-CE1] Delegated StrategyBundle emission locks manifest, weights, and bars digest."""
    import hashlib
    import json
    from dataclasses import asdict
    from pathlib import Path
    from factor_synthesis.orchestration.bundle_emitter import build_lasso_bundle_model, build_lightgbm_bundle_payload
    from utils.data_revision import frame_digest
    from utils.slots.contracts import ExecutionProfile

    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text("{}", encoding="utf-8")
    exec_dir, model_dir = tmp_path / "exec", tmp_path / "models"
    exec_dir.mkdir(), model_dir.mkdir()
    dates = pd.to_datetime(["2024-01-02", "2024-01-03"])
    factor_df = pd.DataFrame(
        {"f1": [0.1, 0.2, -0.3, 0.4], "f2": [-0.1, 0.3, 0.2, -0.4]},
        index=pd.MultiIndex.from_product([dates, ["A", "B"]], names=["date", "stock_code"]),
    )
    px = pd.DataFrame({"A": [10.0, 10.5], "B": [20.0, 19.5]}, index=dates)

    if mode in ("lasso", "blend"):
        is_blend = mode == "blend"
        synth_cfg = {"method": "lasso", "preprocess": {"ALL": "zscore"}, "blend_with_original_ratio": 1.0 if is_blend else 0.0, "blend_weights": {"f2": 1.0} if is_blend else {}}
        model = build_lasso_bundle_model(train_end="2023-12-29", weights={} if is_blend else {"f1": 0.6, "f2": -0.4}, model_info={"selected_blend_ratio": 1.0 if is_blend else 0.0}, synthesis_config=synth_cfg, parent_baseline={})
        bundle_file = model_dir / f"lasso_model_bundle_{mode}.json"
        bundle_file.write_text(json.dumps({"index": {"models": [model]}}), encoding="utf-8")
        method_name, model_infos = "lasso", [{"feature_names": ["f1"]}]
    else:
        import lightgbm as lgb
        txt_path = model_dir / "lgb_2023-12-29.txt"
        ds = lgb.Dataset(np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [0.2, 0.8]]), label=np.array([0.0, 1.0, 0.5, 0.3]), feature_name=["f1", "f2"])
        lgb.train({"objective": "regression", "min_data_in_leaf": 1, "min_data_in_bin": 1, "verbose": -1}, ds, num_boost_round=1).save_model(str(txt_path))
        _, _, payload = build_lightgbm_bundle_payload([{"train_end": "2023-12-29", "model_path": str(txt_path), "feature_names": ["f1", "f2"]}], synthesis_name="lgb", factor_group="g", experiment="LightGBM", created_at="2026-01-01 00:00:00")
        bundle_file = model_dir / "lgb_model_bundle_lgb.json"
        bundle_file.write_text(json.dumps(payload), encoding="utf-8")
        method_name, synth_cfg, model_infos = "lightgbm", {"method": "lightgbm", "random_state": 999, "preprocess": {"ALL": "zscore"}}, [{"feature_names": ["f1", "f2"]}]

    synth = object.__new__(run_factor_synthesis.FactorSynthesizer)
    synth.config_path, synth.execution_dir, synth.run_id, synth.frequency = str(cfg_path), exec_dir, f"ce1_{mode}", "1d"
    synth.config = {"analysis_period": {"start_date": "2024-01-02", "end_date": "2024-01-03"}, "synthesis_methods": {mode: synth_cfg}, "performance_evaluation": {"top_k_strategy": {"enabled": False}}}
    synth.factor_values_store, synth.factor_duckdb_path, synth.factor_identities = None, None, {"f1": "1" * 64, "f2": "2" * 64}
    synth._slot_id, synth._slot_config_obj, synth._bundle_syntheses, synth._bundle_backtests = "jq_ashare_local", None, {}, []
    synth._get_slot = lambda: SimpleNamespace(slot_id="jq_ashare_local", slot_config_hash="0" * 64, slot_data_fingerprint=None, calendar=SimpleNamespace(calendar_hash="c" * 64), aux_features=SimpleNamespace(universe_filter_plugin=None))

    exp_digest = frame_digest(px)
    exp_fp_sha = hashlib.sha256(json.dumps({"close_frame_sha256": exp_digest, "open_frame_sha256": exp_digest, "factor_ratio_sha256": None}, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()
    bars_fp = synth._compute_execution_bars_fingerprint(price_wide=px, open_wide=px, factor_ratio_df=None, slot=None, price_conn=None)
    synth._record_bundle_synthesis(synthesis_name=mode, method=method_name, synthesis_config=synth_cfg, training_factor_names=["f1"], factor_df=factor_df, model_artifact_files=[("model_bundle", str(bundle_file))], model_infos=model_infos)
    synth._bundle_backtests = [{"synthesis_name": mode, "trial_id": f"{mode}_trial", "summary": {"annual_return": 0.1, "sharpe_ratio": 1.2, "max_drawdown": -0.05, "annual_turnover": 1.0, "trade_count": 2}, "returns_series": pd.Series([0.01, 0.02], index=dates), "return_series_artifact": None, "rebalance_config": {"rebalance_freq": "weekly"}, "allow_short": False, "benchmark_instrument": None, "execution_profile": asdict(ExecutionProfile("open", "open", 1, 0, "decimal", "endpoints_only", "cross_session")), "universe_filter": {"quality_filter_enabled": False}, "execution_bars_fingerprint": bars_fp}]
    metrics: dict = {}
    synth._emit_strategy_bundle(execution={"expected": 1, "completed": 1, "failed": 0, "errors": []}, metrics=metrics)

    bundle_dir = Path(metrics["strategy_bundle"]["bundle_dir"])
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["performance_summary"]["annual_return"] == 0.1
    assert manifest["performance_summary"]["max_drawdown"] == -0.05
    assert manifest["slot_data_fingerprint"]["close_frame_sha256"] == exp_digest
    assert manifest["slot_data_fingerprint"]["execution_bars_sha256"] == exp_fp_sha
    assert {f["factor_id"]: f["factor_identity_hash"] for f in manifest["factors"]} == {"f1": "1" * 64, "f2": "2" * 64}
    ref = manifest["model_artifacts"][0]
    assert ref["path"] == f"models/{bundle_file.name}"
    model_doc = json.loads((bundle_dir / ref["path"]).read_text(encoding="utf-8"))
    if mode == "lasso":
        assert model_doc["index"]["models"][0]["weights"] == {"f1": 0.6, "f2": -0.4}
    elif mode == "blend":
        assert model_doc["index"]["models"][0]["blend_only"] is True
        assert model_doc["index"]["models"][0]["blend_weights"] == {"f2": 1.0}
    else:
        assert manifest["random_seed"] == 999
        assert model_doc["index"]["models"][0]["model_file"] == "lgb_2023-12-29.txt"
    assert pd.read_csv(bundle_dir / manifest["backtest_nav"]["path"])["nav"].tolist() == pytest.approx([1.01, 1.0302])

    if mode == "lasso":
        from factor_synthesis.strategy_bundle import load_strategy_bundle

        synth.execution_dir = tmp_path / "one_bar"
        synth.execution_dir.mkdir()
        trial = synth._bundle_backtests[0]
        trial["returns_series"] = trial["returns_series"].iloc[:1]
        detail = {"status": "insufficient_sample", "reason": "too_few_returns", "n_obs": 1,
                  "basis": {"freq": "1D", "year_freq": "252D"}}
        trial["summary"].update(sharpe_ratio=None, metric_status={"sharpe_ratio": detail})
        short_metrics = {"backtest_runs": [trial["summary"]]}
        synth._emit_strategy_bundle(execution={"expected": 1, "completed": 1, "failed": 0, "errors": []}, metrics=short_metrics)
        stored = load_strategy_bundle(short_metrics["strategy_bundle"]["bundle_dir"])
        assert stored.performance_summary["sharpe_ratio"] is None
        assert stored.performance_summary["metric_status"]["sharpe_ratio"] == detail


def test_orchestration_backtest_bridge_monkeypatch_and_side_effects_2b2_ce2(tmp_path, monkeypatch) -> None:
    """[I5 2B2-CE2] Thin delegates preserve module monkeypatches, self side effects, and exact signature."""
    import json

    cfg_path, weights_dir = tmp_path / "cfg.json", tmp_path / "weights"
    cfg_path.write_text("{}", encoding="utf-8")
    weights_dir.mkdir()
    (weights_dir / "weighted_sum_bundle_ws.json").write_text(json.dumps({"index": {"models": []}}), encoding="utf-8")
    dates = pd.to_datetime(["2024-01-02", "2024-01-03"])
    wide = pd.DataFrame({"A": [10.0, 11.0], "B": [20.0, 19.0]}, index=dates)
    pricing = wide.rename_axis(index="date", columns="asset").stack().swaplevel()

    synth = object.__new__(run_factor_synthesis.FactorSynthesizer)
    synth.config_path, synth.logger, synth.frequency, synth.run_id, synth.return_series_output_dir = str(cfg_path), logging.getLogger("test_ce2"), "1d", "ce2", ""
    synth.config = {"analysis_period": {"start_date": "2024-01-02", "end_date": "2024-01-03"}, "synthesis_methods": {"ws": {"method": "weighted_sum"}}, "output_settings": {"weights_output_dir": str(weights_dir)}, "performance_evaluation": {"top_k_strategy": {"enabled": True, "top_k": 1}}}
    synth.factor_duckdb_path = synth.price_duckdb_path = synth._last_bundle_backtest = None
    synth._vectorbt_result_summaries, synth._bundle_backtests = [], []
    synth._get_price_conn, synth._use_slot_feeds = (lambda: None), (lambda: False)
    synth._get_complete_price_data_for_vectorbt, synth._get_open_price_data = (lambda *a, **kw: (wide, None)), (lambda *a, **kw: wide)
    synth._compute_dynamic_pools_for_topk, synth._compute_execution_bars_fingerprint = (lambda *a, **kw: {}), (lambda **kw: {"execution_bars_sha256": "fp_ce2"})

    calls: list = []

    class _FakeRunner:
        allow_short, benchmark_instrument, buy_cost_rate, sell_cost_rate, slippage, holding_period, effective_entry_price_field = False, None, 0.001, 0.001, 0.0, 5, "open"

        def __init__(self, runner_cfg, **_kw):
            calls.append(runner_cfg)

        def run_backtest(self, **_kw):
            return {"annual_return": 0.15, "sharpe_ratio": 1.4, "max_drawdown": -0.03, "total_return": 0.01, "annual_returns": {"2024": 0.15}, "portfolio": SimpleNamespace(returns=lambda: pd.Series([0.02, -0.01], index=dates))}

        format_results = staticmethod(lambda _res: "ok")
        close = staticmethod(lambda: None)

    monkeypatch.setattr(run_factor_synthesis, "VectorBTBacktestRunner", _FakeRunner)
    synth._run_vectorbt_backtest(wide, "ws", pricing, synthesis_name="ws")

    assert len(calls) == 1 and len(synth._vectorbt_result_summaries) == 1 and len(synth._bundle_backtests) == 1
    assert synth._last_bundle_backtest["returns_series"].tolist() == [0.02, -0.01]
    assert synth._last_bundle_backtest["execution_bars_fingerprint"] == {"execution_bars_sha256": "fp_ce2"}
    assert run_factor_synthesis._build_backtest_signature(synth._vectorbt_result_summaries[0]) == {
        "annual_return": 0.15, "total_return": 0.01, "max_drawdown": -0.03, "sharpe_ratio": 1.4, "sortino_ratio": None, "top_pct": None, "yearly_returns": {"2024": 0.15},
    }


@pytest.mark.parametrize("method", ["lasso", "pca"])
def test_rolling_runner_prefix_invariance_2b3_ce2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """[I1 2B3-CE2] Truncating or tampering future windows never alters prior window fits or scores."""
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("QUANT_EXECUTION_DIR", str(tmp_path / "tracking"))

    dates = pd.bdate_range("2024-01-02", periods=22)
    stocks = ["S1", "S2", "S3", "S4"]
    rng = np.random.default_rng(1757)
    idx = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock_code"])
    f1 = rng.normal(size=len(idx))
    f2 = rng.normal(size=len(idx))
    panel = pd.DataFrame({"f1": f1, "f2": f2}, index=idx)
    panel.attrs["panel_date_alignment"] = "trade_date_aligned"
    fwd = pd.Series(0.6 * f1 - 0.3 * f2 + 0.05 * rng.normal(size=len(idx)), index=idx, name="forward_return")
    exit_dates = {
        dates[i].strftime("%Y-%m-%d"): (dates[i] + pd.offsets.BDay(1)).strftime("%Y-%m-%d")
        for i in range(len(dates))
    }

    w1_start, w1_end, full_end = dates[10], dates[14], dates[-1]
    method_cfg: dict = {
        "method": method,
        "factor_group": "fg",
        "standardize": False,
        "preprocess": {"ALL": "none"},
    }
    if method == "lasso":
        method_cfg.update(
            model_type="lasso",
            lasso_cv_folds=2,
            lasso_alpha_range=[0.01, 0.05],
            blend_with_original_ratio=0.0,
        )
    else:
        method_cfg["n_components"] = 2

    def _run_case(case_name: str, case_panel: pd.DataFrame, case_fwd: pd.Series, end_dt: pd.Timestamp):
        out_dir = tmp_path / case_name
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg = {
            "analysis_period": {"start_date": str(w1_start.date()), "end_date": str(end_dt.date())},
            "rolling_window": {"train_window_days": 14, "predict_window_days": 4, "step_size_days": 5, "min_train_samples": 8},
            "factor_groups": {"fg": {"factors": ["f1", "f2"]}},
            "synthesis_methods": {"m": dict(method_cfg)},
            "output_settings": {
                "composite_factor_prefix": "SYN",
                "weights_output_dir": str(out_dir / "weights"),
                "diagnostics_output_dir": str(out_dir / "diag"),
            },
        }
        analyzed: dict[str, pd.Series] = {}
        synth = object.__new__(run_factor_synthesis.FactorSynthesizer)
        synth.config_path = str(out_dir / "cfg.json")
        synth.config = cfg
        synth.logger = logging.getLogger(f"test_2b3_ce2_{method}_{case_name}")
        synth.frequency, synth._slot_id = "1d", "jq_ashare_local"
        synth.factor_values_store = synth.factor_duckdb_path = synth.price_duckdb_path = None
        synth.factor_identities = {}
        synth._use_slot_feeds = lambda: False
        synth._get_slot = lambda: None
        synth._get_price_conn = lambda: None
        synth._run_local_reranker_profile = lambda: None
        synth._emit_strategy_bundle = lambda **kw: None
        synth._record_bundle_synthesis = lambda **kw: None
        synth._compute_predict_period_dynamic_pools = lambda *a, **kw: None
        synth._apply_dynamic_stock_pool_filter = lambda df, **kw: df
        synth.load_factor_data = lambda *a, **kw: case_panel.copy()

        def _fwd(frame, _period=5):
            aligned = case_fwd.reindex(frame.index)
            aligned.attrs["label_exit_dates"] = {
                k: v for k, v in exit_dates.items() if pd.Timestamp(k) <= end_dt
            }
            return aligned

        def _capture(series, name, **_kw):
            analyzed[name] = series.copy()
            synth._execution_metrics["ic_summaries"].append(
                {"synthesis_name": "m", "factor_name": name, "status": "succeeded", "overall_ic": 0.1}
            )

        synth.calculate_forward_returns = _fwd
        synth.direct_analyze_composite_factor = _capture
        execution: dict = {}
        metrics: dict = {}
        synth.run_synthesis(execution=execution, metrics=metrics)
        return analyzed, metrics["model_evidence"]["m"]

    base_scores, base_ev = _run_case("base", panel, fwd, full_end)

    cutoff_mask = panel.index.get_level_values("date") <= w1_end
    trunc_panel = panel.loc[cutoff_mask].copy()
    trunc_panel.attrs["panel_date_alignment"] = "trade_date_aligned"
    trunc_scores, trunc_ev = _run_case("trunc", trunc_panel, fwd.loc[cutoff_mask], w1_end)

    tampered_panel = panel.copy()
    tampered_fwd = fwd.copy()
    future_mask = tampered_panel.index.get_level_values("date") > w1_end
    tampered_panel.loc[future_mask, "f1"] = 1e6
    tampered_panel.loc[future_mask, "f2"] = -1e6
    tampered_fwd.loc[future_mask] = -1e6
    tamp_scores, tamp_ev = _run_case("tampered", tampered_panel, tampered_fwd, full_end)

    assert len(base_ev["windows"]) >= 2
    assert base_ev["windows"][0]["factors"] == trunc_ev["windows"][0]["factors"] == tamp_ev["windows"][0]["factors"]
    for key, base_series in base_scores.items():
        prefix_base = base_series.loc[:w1_end]
        assert not prefix_base.empty
        pd.testing.assert_series_equal(prefix_base, trunc_scores[key].loc[:w1_end], check_exact=True)
        pd.testing.assert_series_equal(prefix_base, tamp_scores[key].loc[:w1_end], check_exact=True)


def test_run_factor_synthesis_cli_wrapper_contract_2b3_ce3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """[I5 2B3-CE3] Root run_factor_synthesis.py stays <300L and preserves imports & CLI flags."""
    import inspect
    from pathlib import Path
    from factor_synthesis.orchestration.synthesizer import FactorSynthesizer as BaseFactorSynthesizer
    from run_factor_synthesis import FactorSynthesizer, main

    root_file = Path(__file__).resolve().parents[1] / "run_factor_synthesis.py"
    line_count = len(root_file.read_text(encoding="utf-8").splitlines())
    assert line_count < 300, f"run_factor_synthesis.py must stay <300 lines, got {line_count}"
    assert issubclass(FactorSynthesizer, BaseFactorSynthesizer)
    assert inspect.signature(FactorSynthesizer.__init__) == inspect.signature(BaseFactorSynthesizer.__init__)

    cfg = tmp_path / "cfg.json"
    cfg.write_text("{}", encoding="utf-8")
    out_result = tmp_path / "exec" / "result.json"
    captured: list[tuple[str, dict]] = []

    class _StubSynth:
        def __init__(self, config_path: str, **kwargs):
            captured.append((config_path, kwargs))

        def run_synthesis(self, *, execution, metrics):
            execution.update(expected=1, completed=1, failed=0, errors=[])
            metrics.update(ic_summaries=[{"synthesis_name": "s", "factor_name": "s", "status": "succeeded", "overall_ic": 0.1}])

    monkeypatch.setenv("ALPHAKILN_ROOT", str(tmp_path))
    monkeypatch.setenv("ALPHAKILN_OUTPUTS_DIR", str(tmp_path / "outputs"))
    monkeypatch.setattr(run_factor_synthesis, "FactorSynthesizer", _StubSynth)
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_factor_synthesis.py",
            "--config", str(cfg),
            "--return-series-output-dir", str(tmp_path / "ret"),
            "--run-id", "r1",
            "--slot-config", "jq_ashare_local",
            "--slot-id", "jq_ashare_local",
            "--factor-values-store", str(tmp_path / "store"),
            "--frequency", "1d",
            "--result-out", str(out_result),
            "--execution-id", "e1",
        ],
    )
    main()
    assert len(captured) == 1
    assert captured[0][0] == str(cfg)
    assert captured[0][1]["slot_config"] == "jq_ashare_local"
    assert captured[0][1]["slot_id"] == "jq_ashare_local"
    assert captured[0][1]["frequency"] == "1d"


def test_experiment_semantics_on_model_artifacts(tmp_path):
    import json
    from factor_synthesis.orchestration import rolling_runner as runner

    old = tmp_path / "lgb_model_bundle_old.json"
    original = b'{"index":{"models": [{"train_end": "2024-01-31"}]}}\n'
    old.write_bytes(original)
    synth = SimpleNamespace(config={"output_settings": {"weights_output_dir": str(tmp_path)}},
                            logger=logging.getLogger(__name__))
    plan = SimpleNamespace(synthesis_name="m", factor_group="f", method="lasso", synthesis_config={},
                           model_output_dir=tmp_path, training_factor_names=["a"])
    info = {"validation_start": "2025-01-02", "coefficients": {"a": .2}, "alpha": .01}
    state = runner.RollingFitState(model_infos=[info],
                                   lasso_weight_rows=[pd.Series({"a": .2}, name="2025-01-02")],
                                   lasso_selection_records=[{"alpha": .01}])
    runner._persist_lasso_outputs(synth, plan, state)
    evidence = runner._build_algorithm_model_evidence(
        method="lasso", synthesis_name="m", model_infos=[info], diagnostics={},
    )
    runner._write_algorithm_model_evidence(tmp_path, evidence)
    model = tmp_path / "model.txt"
    model.write_text("tree\nleaf\n")
    state.model_infos = [{"model_path": str(model), "feature_names": ["a"], "train_end": "2025-01-01"}]
    runner._preemit_lightgbm_bundle(synth, plan, state)
    bundle = tmp_path / "lgb_model_bundle_m.json"
    initial = json.loads(bundle.read_bytes())["index"]
    assert initial["experiment_semantics_version"] == 3
    runner._persist_lightgbm_index_and_bundle(synth, plan, state)

    def read(name):
        return json.loads((tmp_path / name).read_bytes())

    evidence_file = read("algorithm_model_evidence.json")
    selection = read("lasso_model_selection_m.json")
    index = read("model_index_m.json")
    assert evidence_file["version"] == selection["version"] == "1.0"
    assert selection["windows"] == [{"alpha": .01}]
    assert index["models"][0]["model_file"] == model.name
    for payload in [evidence_file, evidence_file["syntheses"]["m"], selection, index]:
        assert payload["experiment_semantics_version"] == 3
    from factor_synthesis.vectorbt_adapter.equity_runner.target_weights import load_bundle

    assert read(bundle.name)["index"] == index
    assert initial["models"] == index["models"]
    previous = tmp_path / "lgb_model_bundle_previous.json"
    v2 = original.replace(b'"models"', b'"experiment_semantics_version":2,"models"')
    previous.write_bytes(v2)
    for path, expected in [(old, 1), (previous, 2), (bundle, 3)]:
        reader = SimpleNamespace(_bundle_data=None, bundle_path=path, logger=synth.logger)
        loaded = load_bundle(reader)["index"]
        assert loaded.get("experiment_semantics_version", 1) == expected
        assert reader._bundle_models[0]["train_end"] == ("2024-01-31" if expected < 3 else "2025-01-01")
    assert old.read_bytes() == original and previous.read_bytes() == v2


def test_experiment_semantics_on_return_metadata(tmp_path):
    import json
    from factor_synthesis.vectorbt_adapter.equity_runner.artifacts import write_return_series_artifact_body

    runner = SimpleNamespace(
        return_series_output_dir=tmp_path, return_series_trial_id="new",
        return_series_metadata={"experiment_semantics_version": 1, "run_id": "test"},
        frequency="1d", slot=None, top_pct=None, top_k=3,
        _slot_provider=SimpleNamespace(market_db_identity={}), logger=logging.getLogger(__name__),
    )
    returns = pd.Series([-.1, .2], index=pd.date_range("2025-01-01", periods=2))
    result = write_return_series_artifact_body(runner, SimpleNamespace(returns=lambda: returns))
    assert result["trial_id"] == "new"
    metadata = json.loads((tmp_path / "new.metadata.json").read_bytes())
    assert metadata["schema_version"] == "1.0" and metadata["row_count"] == 2
    assert metadata["experiment_semantics_version"] == 3


def test_model_evidence_preserves_legacy_bytes_on_collision(tmp_path):
    from factor_synthesis.orchestration.rolling_runner import _write_algorithm_model_evidence

    old = tmp_path / "algorithm_model_evidence.json"
    original = b'{"version":"1.0","syntheses":{"old":{}}}\n'
    old.write_bytes(original)
    evidence = {"synthesis_name": "new", "experiment_semantics_version": 3}
    with pytest.raises(FileExistsError, match=old.name):
        _write_algorithm_model_evidence(tmp_path, evidence)
    assert old.read_bytes() == original


@pytest.mark.parametrize("original", [
    b'{"experiment_semantics_version":1}', b'{"experiment_semantics_version":2}', b'[]', b'{',
    b'{"experiment_semantics_version":3.0}', b'{"experiment_semantics_version":"3"}',
    b'{"experiment_semantics_version":2,"experiment_semantics_version":3}',
    b'{"experiment_semantics_version":3,"invalid":NaN}',
    b'{"experiment_semantics_version":4}', b'{"experiment_semantics_version":3,"syntheses":[]}',
    b'{"experiment_semantics_version":3,"syntheses":{"old":{}}}',
    b'{"experiment_semantics_version":3,"syntheses":{"old":{"experiment_semantics_version":2}}}',
])
def test_evidence_collision_rejects_before_accumulation(tmp_path, original):
    from factor_synthesis.orchestration.rolling_runner import _write_algorithm_model_evidence

    path = tmp_path / "algorithm_model_evidence.json"
    path.write_bytes(original)
    methods = {}
    with pytest.raises(FileExistsError, match=path.name):
        _write_algorithm_model_evidence(tmp_path, {"synthesis_name": "m", "experiment_semantics_version": 3},
                                        syntheses=methods)
    assert path.read_bytes() == original and not methods


@pytest.mark.parametrize("incoming,accumulated", [(2, 3), (3, 2)])
def test_evidence_rejects_mixed_versions_in_memory(tmp_path, incoming, accumulated):
    from factor_synthesis.orchestration.rolling_runner import _write_algorithm_model_evidence

    methods = {"old": {"experiment_semantics_version": accumulated}}
    with pytest.raises(ValueError, match="experiment_semantics_version"):
        _write_algorithm_model_evidence(
            tmp_path, {"synthesis_name": "m", "experiment_semantics_version": incoming},
            syntheses=methods,
        )
    assert methods == {"old": {"experiment_semantics_version": accumulated}}
    assert not list(tmp_path.iterdir())


def test_current_evidence_accumulates_methods(tmp_path):
    import json
    from factor_synthesis.orchestration.rolling_runner import _write_algorithm_model_evidence

    methods = {}
    for name in ("lasso", "lightgbm"):
        evidence = {"synthesis_name": name, "experiment_semantics_version": 3}
        path = _write_algorithm_model_evidence(tmp_path, evidence, syntheses=methods)
    assert set(json.loads(path.read_bytes())["syntheses"]) == {"lasso", "lightgbm"}


@pytest.mark.parametrize("writer,metadata,companions", [
    ("_persist_lasso_outputs", "lasso_model_selection_m.json",
     ["lasso_weights_m.csv", "lasso_model_bundle_m.json"]),
    ("_preemit_lightgbm_bundle", "model_index_m.json", ["lgb_model_bundle_m.json"]),
    ("_persist_lightgbm_index_and_bundle", "model_index_m.json", ["lgb_model_bundle_m.json"]),
])
@pytest.mark.parametrize("existing", [b'{"version":"1.0"}', b'{"experiment_semantics_version":2}', b'{'])
def test_model_collision_preserves_companions(tmp_path, writer, metadata, companions, existing):
    from factor_synthesis.orchestration import rolling_runner as runner

    synth = SimpleNamespace(config={"output_settings": {"weights_output_dir": str(tmp_path)}},
                            logger=logging.getLogger(__name__))
    plan = SimpleNamespace(synthesis_name="m", model_output_dir=tmp_path, training_factor_names=["a"],
                           method="lasso", factor_group="f", synthesis_config={})
    model = tmp_path / "model.txt"
    state = runner.RollingFitState(model_infos=[{"model_path": str(model), "feature_names": ["a"]}],
                                   lasso_weight_rows=[pd.Series({"a": .2}, name="2025-01-02")],
                                   lasso_selection_records=[{"alpha": .01}])
    original = {metadata: existing, model.name: b"tree", **dict.fromkeys(companions, b"original\n")}
    for name, content in original.items():
        (tmp_path / name).write_bytes(content)
    with pytest.raises(FileExistsError, match=metadata):
        getattr(runner, writer)(synth, plan, state)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == original


@pytest.mark.parametrize("writer", ["_preemit_lightgbm_bundle", "_persist_lightgbm_index_and_bundle"])
@pytest.mark.parametrize("existing", [
    b'{"index":{}}', b'{"index":{"experiment_semantics_version":2}}', b'{',
])
def test_embedded_index_checked_before_writing(tmp_path, writer, existing):
    from factor_synthesis.orchestration import rolling_runner as runner

    bundle = tmp_path / "lgb_model_bundle_m.json"
    bundle.write_bytes(existing)
    synth = SimpleNamespace(config={}, logger=logging.getLogger(__name__))
    plan = SimpleNamespace(synthesis_name="m", model_output_dir=tmp_path, factor_group="f")
    model = tmp_path / "model.txt"
    model.write_text("tree")
    state = runner.RollingFitState(model_infos=[{"model_path": str(model), "feature_names": ["a"]}])
    with pytest.raises(FileExistsError, match=bundle.name):
        getattr(runner, writer)(synth, plan, state)
    assert bundle.read_bytes() == existing and not (tmp_path / "model_index_m.json").exists()


@pytest.mark.parametrize("existing", [None, b'{"schema_version":"1.0"}', b'{"experiment_semantics_version":2}', b'{'])
def test_return_collision_preserves_csv(tmp_path, existing):
    from factor_synthesis.vectorbt_adapter.equity_runner.artifacts import (
        extract_results, write_return_series_artifact_body,
    )

    runner = SimpleNamespace(return_series_output_dir=tmp_path, return_series_trial_id="old/trial",
                             frequency="1d", slot=None, top_pct=None, top_k=3, return_series_metadata={},
                             _slot_provider=SimpleNamespace(market_db_identity={}),
                             logger=logging.getLogger(__name__), _vbt_freq_and_year_freq=lambda _: ("1d", "252d"))
    runner._write_return_series_artifact = lambda portfolio: write_return_series_artifact_body(runner, portfolio)
    returns = pd.Series([-.1], index=pd.date_range("2025-01-01", periods=1))
    portfolio = SimpleNamespace(wrapper=returns, returns=lambda: returns, total_return=lambda: -.1,
                                annualized_return=lambda year_freq: .9 ** 252 - 1)
    metadata = tmp_path / "old_trial.metadata.json"
    csv = tmp_path / "old_trial.csv"
    if existing is not None:
        metadata.write_bytes(existing)
    csv.write_bytes(b"original\n")
    with pytest.raises(FileExistsError, match=metadata.name):
        extract_results(runner, portfolio)
    assert (metadata.read_bytes() if metadata.exists() else None) == existing
    assert csv.read_bytes() == b"original\n"


@pytest.mark.parametrize("embedded,version,fields", [
    (False, 2, ("model_file", "model_path")),
    (False, None, ("model_path",)),
    (True, 2, ("model_file",)),
])
def test_lightgbm_preflight_protects_other_legacy_index(tmp_path, monkeypatch, embedded, version, fields):
    import json
    from factor_synthesis.orchestration import rolling_runner as runner

    day = "2025-01-02"
    model = tmp_path / f"lgb_model_{day}.txt"
    model.write_bytes(b"legacy model")
    references = {"model_file": model.name, "model_path": str(model)}
    index = {"models": [{key: references[key] for key in fields}]}
    if version is not None:
        index["experiment_semantics_version"] = version
    path = tmp_path / ("lgb_model_bundle_old.json" if embedded else "model_index_old.json")
    path.write_text(json.dumps({"index": index} if embedded else index))
    # An additional current index cannot release another experiment's reference.
    current = tmp_path / "model_index_new.json"
    current.write_text(json.dumps({"experiment_semantics_version": 3, "models": [references]}))
    plan = SimpleNamespace(synthesis_name="new", method="lightgbm", diagnostics_output_dir=None,
                           model_output_dir=tmp_path, windows=[SimpleNamespace(train_end_str=day)])
    monkeypatch.setattr(runner, "prepare_rolling_execution", lambda *args: plan)
    monkeypatch.setattr(runner, "dispatch_rolling_windows",
                        lambda *args: pytest.fail("legacy collision reached fit"))
    with pytest.raises(FileExistsError, match=path.name):
        runner.run_rolling_window_synthesis(SimpleNamespace(), "new", {})
    assert model.read_bytes() == b"legacy model"
    plan.windows[0].train_end_str = "2025-01-03"
    runner._check_lightgbm_model_writes(plan)
    plan.windows[0].train_end_str = day
    path.unlink()
    runner._check_lightgbm_model_writes(plan)


@pytest.mark.parametrize("existing", [None, b'{}', b'{"experiment_semantics_version":2}', b'{'])
def test_lasso_collision_leaves_replay_cache(tmp_path, existing):
    from factor_synthesis.orchestration import rolling_runner as runner

    cache = tmp_path / "composite_cache_m.parquet"
    cache.write_bytes(b"legacy cache")
    if existing is not None:
        (tmp_path / "lasso_model_selection_m.json").write_bytes(existing)
    (tmp_path / "lasso_model_bundle_m.json").write_bytes(b"legacy bundle")
    (tmp_path / "lasso_weights_m.csv").write_bytes(b"legacy weights")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    synth = SimpleNamespace(logger=logging.getLogger(__name__), config={"output_settings": {
        "weights_output_dir": str(tmp_path), "composite_factor_prefix": "x"}},
        _save_composite_cache=lambda *args: cache.write_bytes(b"new cache"))
    plan = SimpleNamespace(diagnostics_output_dir=tmp_path, method="lasso", synthesis_name="m",
                           training_factor_names=["a"])
    state = runner.RollingFitState(all_composite_factors=[pd.Series([1.0])],
                                   lasso_weight_rows=[pd.Series({"a": 1.0})])
    with pytest.raises(FileExistsError, match="lasso_model_selection_m"):
        runner.aggregate_rolling_results(synth, plan, state)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize("existing", [None, b'{}', b'{"experiment_semantics_version":2}', b'{'])
def test_cross_directory_reuse_preserves_legacy_selection(tmp_path, existing):
    from factor_synthesis.orchestration.bundle_emitter import collect_lasso_model_artifacts
    from factor_synthesis.orchestration.synthesizer import FactorSynthesizer

    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    bundle = "lasso_model_bundle_m.json"
    selection = "lasso_model_selection_m.json"
    (src / bundle).write_text('{"run":3,"index":{"models":[]}}')
    (src / selection).write_text('{"experiment_semantics_version":3}')
    (src / "lasso_weights_m.csv").write_bytes(b"new weights")
    (src / "composite_cache_m.parquet").write_bytes(b"cache")
    (dst / bundle).write_text('{"run":2,"index":{"models":[]}}')
    (dst / "lasso_weights_m.csv").write_bytes(b"legacy weights")
    if existing is not None:
        (dst / selection).write_bytes(existing)
    before = {p.name: p.read_bytes() for p in dst.iterdir()}
    with pytest.raises(FileExistsError, match=selection):
        collect_lasso_model_artifacts("m", source_dir=src, dest_dir=dst)
    synth = object.__new__(FactorSynthesizer)
    synth.logger = logging.getLogger(__name__)
    synth.config = {"synthesis_reuse": {"enabled": True, "source_dir": str(src)},
                    "output_settings": {"weights_output_dir": str(dst)}}
    with pytest.raises(FileExistsError, match=selection):
        synth._maybe_reuse_synthesis("m", {}, "lasso")
    assert {p.name: p.read_bytes() for p in dst.iterdir()} == before


@pytest.mark.parametrize("version", [1, 2, 3])
def test_lasso_reuse_reads_legacy_in_place_and_copies_current(tmp_path, version):
    from factor_synthesis.orchestration.bundle_emitter import collect_lasso_model_artifacts

    (tmp_path / "lasso_model_bundle_m.json").write_text('{"index":{"models":[{"train_end":"2025-01-02"}]}}')
    (tmp_path / "lasso_model_selection_m.json").write_text(
        '{}' if version == 1 else f'{{"experiment_semantics_version":{version}}}'
    )
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    dest = tmp_path / "copy" if version == 3 else tmp_path
    files, models = collect_lasso_model_artifacts("m", source_dir=tmp_path, dest_dir=dest)
    assert models == [{"train_end": "2025-01-02"}]
    assert {role for role, _ in files} == {"model_bundle", "model_selection"}
    assert {p.name: p.read_bytes() for p in dest.iterdir()} == before


@pytest.mark.parametrize("gap, winners", [(.1, [0, 1]), (.08, [0, 1]), (0., [1, 1])])
def test_hourly_selection_evidence(tmp_path, monkeypatch, gap, winners):
    import json
    from factor_synthesis.orchestration import rolling_runner as runner
    from factor_synthesis.qlib_adapter.qlib_lgb_model import QlibLGBWrapper

    # Two deterministic rankings, each buying four instruments. Control only
    # predictions so selection, penalty, aggregation and both writers are real.
    dates = pd.date_range("2026-01-01", periods=40, freq="h", tz="UTC")
    keys = pd.MultiIndex.from_product([dates, list("ABCDEFGH")], names=["datetime", "instrument"])
    x = pd.DataFrame(np.tile(np.repeat(np.eye(2), 4, axis=0), (40, 1)), index=keys)
    noise = np.tile([.01, -.01], 20)
    means = np.column_stack([np.repeat([1.11, 1.02], 20), np.ones(40)]) * noise[:20].std(ddof=1) / np.sqrt(252)
    raw = pd.Series(np.repeat(means + noise[:, None], 4, axis=1).ravel(), index=keys)
    fold = (x.iloc[:160], raw.iloc[:160], x.iloc[160:], raw.iloc[160:], raw, raw)

    def fit(self, *args, params):
        self.model = SimpleNamespace(predict=lambda features: features[:, params["column"]])

    monkeypatch.setattr(QlibLGBWrapper, "_fit_with_native", fit)
    model = tmp_path / "model.txt"
    model.write_text("tree\nleaf\n")
    synth = SimpleNamespace(config={"output_settings": {"weights_output_dir": str(tmp_path)}},
                            logger=logging.getLogger(__name__))
    for p, winner in zip((252, 8760), winners):
        cfg = dict(lgb_enable_param_search=True, lgb_param_search_metric="topk_sharpe",
                   lgb_param_search_top_k=4, lgb_max_overfitting_gap=gap, periods_per_year=p, target_period=1)
        wrapper = QlibLGBWrapper(cfg)
        wrapper.feature_names = list(x.columns)
        wrapper._generate_param_grid = lambda *_: [{"column": 0}, {"column": 1}]
        params, search = wrapper._run_param_search([fold], len(x), None)
        assert params["column"] == winner
        scale = np.sqrt(p / 252)
        first = next(row for row in search["top3_results"] if row["params"]["column"] == 0)
        assert first["final_score"] == pytest.approx(1.02 * scale - .5 * max(0, .09 * scale - gap))
        best = search["top3_results"][0]
        assert search["best_final_score"] == best["final_score"]
        if gap == .08 and p == 252:
            assert best["final_score"] == pytest.approx(1.015)
            assert best["val_score"] == pytest.approx(1.02)
        info = dict(model_path=str(model), feature_names=["a"], param_search_info=search)
        name = f"m{p}"
        plan = SimpleNamespace(synthesis_name=name, factor_group="f", method="lightgbm", synthesis_config=cfg,
                               model_output_dir=tmp_path, training_factor_names=["a"])
        runner._persist_lightgbm_index_and_bundle(synth, plan, runner.RollingFitState(model_infos=[info]))
        evidence = runner._build_algorithm_model_evidence(
            method="lightgbm", synthesis_name=name, model_infos=[info], diagnostics={})
        runner._write_algorithm_model_evidence(tmp_path, evidence)
        saved = json.loads((tmp_path / "algorithm_model_evidence.json").read_bytes())["syntheses"][name]
        index = json.loads((tmp_path / f"model_index_{name}.json").read_bytes())
        selection = saved["windows"][0]["selection"]
        assert index["experiment_semantics_version"] == saved["experiment_semantics_version"] == 3
        assert selection == index["models"][0]["selection"]
        expected = dict(cv_metric="topk_sharpe", cv_folds=1, cv_candidate_count=2, top_k_size=4,
                        cv_score=best["final_score"], final_score=best["final_score"], val_score=best["val_score"],
                        periods_per_year=p, target_period=1, effective_periods_per_year=p,
                        lgb_max_overfitting_gap=gap, top3_results=search["top3_results"])
        assert {key: selection[key] for key in expected} == expected


@pytest.fixture
def lgb_search_panel():
    days = pd.bdate_range("2026-03-02", periods=40)
    index = pd.MultiIndex.from_product([days, list("ABCDEF")], names=["date", "stock_code"])
    rng = np.random.default_rng(3846)
    panel = pd.DataFrame({"alpha": rng.normal(size=len(index))}, index=index)
    labels = .01 * (panel.alpha + rng.normal(size=len(index)))
    cfg = dict(lgb_enable_param_search=True, lgb_search_n_candidates=1, top_k_size=2,
               lgb_n_jobs=1, lgb_n_estimators=5, lgb_min_child_samples=2, target_period=1,
               _label_exit_dates=dict(zip(days, days[1:])))
    return days, panel, labels, cfg


@pytest.mark.parametrize("metric", [
    "mse", "rmse", "ic", "top_k", "topk_return", "deflated_sharpe", "net_topk_dsr",
])
def test_lgb_non_annualized_param_search_requires_no_periods_per_year(lgb_search_panel, metric):
    from factor_synthesis.qlib_adapter import DataConverter, QlibLGBWrapper

    days, panel, labels, cfg = lgb_search_panel
    dataset = DataConverter.create_dataset_from_factors(
        panel, labels, days[0], days[24], days[26], days[34], days[35], days[-1],
    )
    dataset.raw_returns = dataset.label_df.iloc[:, 0]
    cfg.update(lgb_param_search_metric=metric)
    info = QlibLGBWrapper(cfg).fit(dataset)
    search = info["param_search_info"]
    assert search["metric"] == metric and np.isfinite(search["best_final_score"])
    assert search.get("effective_periods_per_year") is None
    explicit = QlibLGBWrapper(dict(cfg, periods_per_year=8760)).fit(dataset)["param_search_info"]
    assert explicit.get("effective_periods_per_year") is None
    assert explicit["top3_results"] == search["top3_results"]


@pytest.mark.parametrize("metric", ["ic", "net_topk_dsr", "sharpe", "topk_sharpe", "gt_score", None])
def test_lgb_skip_windows_require_annualization_only_for_sharpe(lgb_search_panel, metric):
    days, panel, labels, cfg = lgb_search_panel
    synth = SimpleNamespace(
        config=dict(rolling_window=dict(predict_window_days=10, min_train_samples=10),
                    label_definition={"mode": "next_rebalance_open"}, calendar_filters={"skip_months": [2]}),
        logger=logging.getLogger(__name__), _apply_feature_preprocessing=apply_feature_preprocessing,
        frequency="1d",
    )
    if metric is None:
        cfg.update(lgb_enable_param_search=False, lgb_custom_objective="sharpe_surrogate")
    else:
        cfg.update(lgb_param_search_metric=metric)
    window = str(days[0].date()), str(days[31].date())
    if metric not in {"ic", "net_topk_dsr"}:
        with pytest.raises(ValueError, match="skip windows"):
            run_lightgbm_synthesis(synth, panel, labels, *window, cfg)
        return

    prefix, first = run_lightgbm_synthesis(synth, panel.loc[:days[35]], labels.loc[:days[35]], *window, cfg)
    panel.loc[days[36]:] *= -1e6
    labels.loc[days[36]:] *= 1e6
    scores, info = run_lightgbm_synthesis(synth, panel, labels, *window, cfg)
    assert len(scores) > len(prefix) > 0 and np.isfinite(scores).all()
    pd.testing.assert_series_equal(prefix, scores.loc[prefix.index], check_exact=True)
    assert first["param_search_info"] == info["param_search_info"]
    assert info["param_search_info"]["metric"] == metric
    assert info["param_search_info"].get("periods_per_year") is None


@pytest.mark.parametrize("metric", ["ic", "net_topk_dsr"])
@pytest.mark.parametrize("rate", [{"frequency": "1d"}, {"periods_per_year": 252}])
def test_lgb_with_scheduled_labels_and_explicit_rate(lgb_search_panel, rate, metric):
    from factor_synthesis.qlib_adapter import DataConverter, QlibLGBWrapper

    days, panel, labels, cfg = lgb_search_panel
    definition = {"mode": "next_rebalance_open"}
    synth = SimpleNamespace(
        config=dict(rolling_window=dict(predict_window_days=10, min_train_samples=10),
                    label_definition=definition, calendar_filters={"skip_months": [2]}),
        logger=logging.getLogger(__name__), frequency="1d",
        _apply_feature_preprocessing=apply_feature_preprocessing,
    )
    cfg = dict(cfg, lgb_param_search_metric=metric, _effective_label_definition=definition, **rate)
    args = synth, panel, labels, str(days[0].date()), str(days[31].date())
    scores, info = run_lightgbm_synthesis(*args, cfg)
    assert len(scores) == 48 and np.isfinite(scores).all()
    assert info["param_search_info"]["metric"] == metric
    assert info["param_search_info"].get("effective_periods_per_year") is None
    with pytest.raises(ValueError, match="skip windows"):
        run_lightgbm_synthesis(*args, dict(cfg, lgb_param_search_metric="topk_sharpe"))

    dataset = DataConverter.create_dataset_from_factors(
        panel, labels, days[0], days[24], days[26], days[34], days[35], days[-1],
    )
    dataset.raw_returns = dataset.label_df.iloc[:, 0]
    direct = QlibLGBWrapper(cfg).fit(dataset)["param_search_info"]
    assert direct["metric"] == metric and np.isfinite(direct["best_final_score"])
    assert direct.get("effective_periods_per_year") is None
    with pytest.raises(ValueError, match="resolved annualization horizon"):
        QlibLGBWrapper(dict(cfg, lgb_param_search_metric="topk_sharpe")).fit(dataset)
