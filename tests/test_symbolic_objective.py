import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import factor_mining.symbolic.pipeline as pipeline_mod
import factor_mining.symbolic.reranker as reranker_mod
import factor_mining.symbolic.search_random as search_random_mod
from factor_mining.symbolic.data_loader import (
    _CAUSAL_PREFIX_ATTR,
    split_train_valid_holdout_with_metadata,
)
from factor_mining.symbolic.expression import (
    ExpressionNode,
    evaluate_expression,
    expression_complexity,
    serialize_expression,
)
from factor_mining.symbolic.feature_space import build_feature_space
from factor_mining.symbolic.objective import rank_ic_by_date
from factor_mining.symbolic.operator_runtime import runtime_namespace
from factor_mining.symbolic.search_base import SearchCandidate
from utils.trading_calendar import TradingCalendar


def test_rank_ic_by_date_accepts_object_numeric_predictions():
    dates = pd.Series(pd.to_datetime(["2021-01-01"] * 4))
    pred = pd.Series([0, 1, 0, 1], dtype=object)
    label = pd.Series([1.0, 2.0, 3.0, 4.0])

    result = rank_ic_by_date(pred, label, dates)

    assert len(result) == 1
    assert np.isfinite(result.iloc[0])


def test_numeric_negation_accepts_boolean_expression_output():
    values = pd.Series([True, False], dtype=object)

    result = runtime_namespace({}, pd.Series([0, 0]), pd.Series(["a", "b"]))[
        "neg"
    ](values)

    assert result.tolist() == [-1.0, 0.0]


def _op(name: str, *children: ExpressionNode) -> ExpressionNode:
    return ExpressionNode(kind="operator", value=name, children=children)


def _feat(name: str) -> ExpressionNode:
    return ExpressionNode(kind="feature", value=name)


def _win(value: int) -> ExpressionNode:
    return ExpressionNode(kind="window", value=value)


def _const(value: float) -> ExpressionNode:
    return ExpressionNode(kind="constant", value=value)


def _build_warmup_panel(n_dates: int = 65) -> tuple[pd.DataFrame, pd.DatetimeIndex, TradingCalendar]:
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    cal = TradingCalendar(dates, dates[0], dates[-1], "WARMUP_CAL")
    rows = []
    for di, day in enumerate(dates):
        for ci, code in enumerate(("a", "b", "c", "d")):
            close = 20.0 + di * (0.4 + 0.1 * ci) + 0.3 * ((di + ci) % 3)
            vol_rank = (1, 3, 0, 2)[ci]
            ret = 0.01 * ((ci + 1) if di % 2 == 0 else (4 - ci))
            rows.append(
                {
                    "date": day,
                    "code": code,
                    "daily_close": close,
                    "daily_volume": 1000.0 + di * 10.0 + vol_rank * 50.0,
                    "label": ret,
                    "label__ret_2_2": ret,
                    "in_pool": True,
                    "label_valid": True,
                }
            )
    panel = pd.DataFrame(rows)
    panel.attrs["trading_calendar"] = cal
    panel.attrs["label_targets"] = [{"name": "ret_2_2", "start": 2, "end": 2}]
    panel.attrs["label_max_horizon"] = 2
    return panel, dates, cal


def _warmup_expr(kind: str) -> ExpressionNode:
    if kind == "ts_mean_20":
        return _op("ts_mean", _feat("daily_close"), _win(20))
    if kind == "ema_10":
        return _op("ema", _feat("daily_close"), _win(10))
    return _op("ts_mean", _op("cs_zscore", _feat("daily_close")), _win(20))


@pytest.mark.parametrize("expr_kind", ["ts_mean_20", "ema_10", "ts_mean_cs_zscore_20"])
def test_valid_and_holdout_preserve_causal_warmup_and_prefix_invariance(
    expr_kind: str,
) -> None:
    """C2 (I1/I5): search, sharpness, rerank & holdout confirm warm up causally."""
    panel, dates, cal = _build_warmup_panel(65)
    valid_end = str(dates[50].date())
    holdout_start = str(dates[54].date())
    train, valid, holdout, _ = split_train_valid_holdout_with_metadata(
        panel,
        0.5,
        embargo_days=2,
        valid_end_date=valid_end,
        holdout_start_date=holdout_start,
        holdout_embargo_days=2,
        calendar=cal,
    )

    assert _CAUSAL_PREFIX_ATTR in valid.attrs and _CAUSAL_PREFIX_ATTR in holdout.attrs
    assert not valid.attrs[_CAUSAL_PREFIX_ATTR]["label_valid"].any()
    assert not holdout.attrs[_CAUSAL_PREFIX_ATTR]["label_valid"].any()
    assert pd.to_datetime(valid.attrs[_CAUSAL_PREFIX_ATTR]["date"]).max() < pd.Timestamp(
        valid["date"].min()
    )
    assert pd.to_datetime(holdout.attrs[_CAUSAL_PREFIX_ATTR]["date"]).max() < pd.Timestamp(
        holdout["date"].min()
    )

    expr = _warmup_expr(expr_kind)
    full_pred = evaluate_expression(expr, panel)
    valid_oracle = full_pred.loc[valid.index].to_numpy(dtype=float)
    holdout_oracle = full_pred.loc[holdout.index].to_numpy(dtype=float)
    assert np.isfinite(valid_oracle[:4]).all()
    assert np.isfinite(holdout_oracle[:4]).all()

    # 1. Search path (cached and uncached)
    search_cfg: dict = {"objective": {"complexity_penalty": 0.0}}
    valid_pred_cached = search_random_mod._evaluate_expression_for_search(
        expr, valid, search_cfg
    )
    valid_pred_uncached = search_random_mod._evaluate_expression_for_search(
        expr, valid, {"_disable_expression_cache": True}
    )
    np.testing.assert_allclose(valid_pred_cached.to_numpy(), valid_oracle, atol=1e-12, equal_nan=False)
    np.testing.assert_allclose(valid_pred_uncached.to_numpy(), valid_oracle, atol=1e-12, equal_nan=False)

    # 2. Constant perturbation sharpness path
    const_expr = _op("add", expr, _const(0.5))
    sharpness = search_random_mod._constant_perturbation_sharpness(
        const_expr, valid, {"perturb_sigma": 0.1, "n_perturb": 2}, search_cfg
    )
    assert sharpness is not None and np.isfinite(sharpness)

    # 3. Rerank lightweight + correlation gate + PBO + ensemble paths
    rerank_cfg: dict = {
        "periods": [1],
        "validation_start": str(pd.Timestamp(valid["date"].min()).date()),
        "validation_end": valid_end,
    }
    narrow_cfg: dict = {
        "periods": [1],
        "validation_start": str(dates[40].date()),
        "validation_end": valid_end,
    }
    narrow_panel, _ = reranker_mod._validation_panel_for_lightweight(valid, narrow_cfg)
    narrow_pred = reranker_mod._evaluate_expression_for_rerank(expr, narrow_panel, narrow_cfg)
    narrow_oracle = full_pred.loc[
        panel["date"].isin(narrow_panel["date"]) & (panel["date"] >= dates[40])
    ].to_numpy(dtype=float)
    np.testing.assert_allclose(narrow_pred.to_numpy(), narrow_oracle, atol=1e-12, equal_nan=False)

    lw = reranker_mod._evaluate_candidate_lightweight(
        SearchCandidate(expr, {}, {}, 0.0, expression_complexity(expr)),
        valid,
        rerank_cfg,
    )
    assert lw["ok"] is True and np.isfinite(lw["period_metrics"]["1"]["rank_ic_mean"])

    pbo_ic = reranker_mod._pool_residualized_ic(
        SearchCandidate(expr, {}, {}, 0.0, expression_complexity(expr)),
        valid,
        rerank_cfg,
        1,
    )
    assert pbo_ic is not None and len(pbo_ic) == pd.Series(valid["date"]).nunique()

    # 4. Holdout confirm path (including confirm window sub-slicing)
    confirm_start = str(dates[57].date())
    confirm_end = str(dates[61].date())
    ho_confirm = reranker_mod._evaluate_holdout_confirm(
        SearchCandidate(expr, {}, {}, 0.0, expression_complexity(expr)),
        holdout,
        {
            "periods": [1],
            "gate_period": 1,
            "holdout_confirm_start": confirm_start,
            "holdout_confirm_end": confirm_end,
        },
        dual_gate_passed=True,
        gate_period=1,
    )
    assert ho_confirm["evaluated"] is True
    assert ho_confirm["window"]["start"] == confirm_start
    assert ho_confirm["window"]["end"] == confirm_end

    # 5. I1 future tampering invariance (> valid_end and > confirm_end)
    tampered = panel.copy()
    tampered.loc[tampered["date"] > pd.Timestamp(valid_end), ["daily_close", "label", "label__ret_2_2"]] = [
        1e6,
        -1e6,
        -1e6,
    ]
    _, valid_tampered, _, _ = split_train_valid_holdout_with_metadata(
        tampered,
        0.5,
        embargo_days=2,
        valid_end_date=valid_end,
        holdout_start_date=holdout_start,
        holdout_embargo_days=2,
        calendar=cal,
    )
    tampered_pred = search_random_mod._evaluate_expression_for_search(
        expr, valid_tampered, {"_disable_expression_cache": True}
    )
    np.testing.assert_allclose(tampered_pred.to_numpy(), valid_oracle, atol=1e-12, equal_nan=False)

    tampered_ho = holdout.copy()
    tampered_ho.loc[tampered_ho["date"] > pd.Timestamp(confirm_end), ["daily_close", "label", "label__ret_2_2"]] = [
        1e6,
        -1e6,
        -1e6,
    ]
    ho_confirm_tampered = reranker_mod._evaluate_holdout_confirm(
        SearchCandidate(expr, {}, {}, 0.0, expression_complexity(expr)),
        tampered_ho,
        {
            "periods": [1],
            "gate_period": 1,
            "holdout_confirm_start": confirm_start,
            "holdout_confirm_end": confirm_end,
        },
        dual_gate_passed=True,
        gate_period=1,
    )
    assert ho_confirm_tampered["rank_ic_mean"] == pytest.approx(ho_confirm["rank_ic_mean"], abs=1e-12)


def test_pipeline_and_ensemble_preserve_causal_warmup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C2: pipeline search + post_rerank ensemble + holdout confirm use causal prefix."""
    panel, dates, _ = _build_warmup_panel(60)
    analysis_p = tmp_path / "analysis.json"
    novelty_p = tmp_path / "novelty.json"
    mining_p = tmp_path / "mining.json"
    analysis_p.write_text(
        json.dumps(
            {
                "start_date": str(dates[0].date()),
                "end_date": str(dates[-1].date()),
                "duckdb_path": str(tmp_path / "data.duckdb"),
                "results_duckdb_path": str(tmp_path / "results.duckdb"),
                "pit_adjustment": {"enabled": False},
            }
        ),
        encoding="utf-8",
    )
    novelty_p.write_text(json.dumps({"existing_expression_hashes": []}), encoding="utf-8")
    mining_cfg = {
        "analysis_config": str(analysis_p),
        "search": {
            "backend": "random_v0",
            "n_candidates": 4,
            "max_depth": 2,
            "seed": 3,
            "train_ratio": 0.5,
            "embargo_days": 2,
            "holdout_embargo_days": 2,
            "valid_end_date": str(dates[45].date()),
            "holdout_start_date": str(dates[50].date()),
            "train_date_sampling": "monthly",
            "windows": [20],
        },
        "features": {
            "daily_price_fields": ["close"],
            "operators": ["ts_mean"],
            "windows": [20],
        },
        "objective": {"complexity_penalty": 0.0},
        "post_rerank": {"enabled": False},
        "output": {
            "run_dir": str(tmp_path / "runs"),
            "factor_dir": str(tmp_path / "factors"),
        },
    }
    mining_p.write_text(json.dumps(mining_cfg), encoding="utf-8")

    captured: dict[str, pd.DataFrame] = {}
    orig_builder = pipeline_mod._build_search_backend

    def _wrap_backend(cfg):
        inner = orig_builder(cfg)
        orig_search = inner.search

        def wrapped(tr, va, fs, c):
            captured["valid"] = va
            return orig_search(tr, va, fs, c)

        inner.search = wrapped
        return inner

    monkeypatch.setattr(pipeline_mod, "run_data_preflight", lambda _ctx: {"checks": []})
    monkeypatch.setattr(pipeline_mod, "build_training_panel", lambda *_a, **_kw: panel.copy())
    monkeypatch.setattr(pipeline_mod, "_build_search_backend", _wrap_backend)

    summary = pipeline_mod.run_symbolic_mining_pipeline(
        str(mining_p),
        run_id="warmup_pipe",
        skip_validation=True,
        novelty_context_path=str(novelty_p),
    )
    assert summary["ok"] is True
    assert "_causal_eval_frames" not in mining_cfg
    assert _CAUSAL_PREFIX_ATTR in captured["valid"].attrs

    # Ensemble selection_panel evaluation also sees causal warmup prefix.
    expr = _op("ts_mean", _feat("daily_close"), _win(20))
    valid_panel = captured["valid"]

    seen_preds: list[tuple[np.ndarray, np.ndarray]] = []

    def _spy_build_row(rank, candidate, opt_info, *, source, duplicate_seed, **_kw):
        got = reranker_mod._evaluate_expression_for_rerank(
            candidate.expression, valid_panel, {"_disable_expression_cache": True}
        ).to_numpy(dtype=float)
        expected = (
            evaluate_expression(candidate.expression, panel)
            .loc[valid_panel.index]
            .to_numpy(dtype=float)
        )
        seen_preds.append((got, expected))
        return {"rank": rank, "source": source, "duplicate_seed": duplicate_seed}, False, (0.0, 0.0, 0.0, 0.0)

    reranker_mod._maybe_add_ensemble_candidate(
        candidate_rows=[
            {
                "rank": 1,
                "source": "search_hall",
                "duplicate_seed": False,
                "candidate": {
                    "score": 1.0,
                    "expression_ast": serialize_expression(expr),
                },
                "valid_period_metrics": {
                    "1": {"rank_ic_mean": 0.1, "long_short_return_mean": 0.01}
                },
            },
            {
                "rank": 2,
                "source": "search_hall",
                "duplicate_seed": False,
                "candidate": {
                    "score": 0.9,
                    "expression_ast": serialize_expression(
                        _op("ts_mean", _feat("daily_volume"), _win(20))
                    ),
                },
                "valid_period_metrics": {
                    "1": {"rank_ic_mean": 0.08, "long_short_return_mean": 0.01}
                },
            },
        ],
        qd_archive={},
        oos_panel=valid_panel,
        valid_panel=valid_panel,
        valid_rerank_config={"periods": [1]},
        rerank_config={
            "periods": [1],
            "gate_period": 1,
            "ensemble": {"enabled": True, "min_members": 2, "min_member_ic": 0.01},
        },
        feature_space=build_feature_space(mining_cfg),
        build_row=_spy_build_row,
        ensemble_rank=3,
    )
    assert seen_preds
    got_pred, expected_pred = seen_preds[0]
    assert np.isfinite(got_pred[:4]).all()
    np.testing.assert_allclose(got_pred, expected_pred, atol=1e-12, equal_nan=False)
