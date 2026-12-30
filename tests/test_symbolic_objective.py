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


# ---------------------------------------------------------------------------
# Three-layer mask separation in symbolic objective return proxy
# ---------------------------------------------------------------------------


def _b1_panel(*, with_anchors: bool = False) -> pd.DataFrame:
    labels = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.30, -0.05, np.nan]
    data: dict[str, object] = {
        "date": [pd.Timestamp("2024-01-02")] * 10,
        "code": [f"s{i:02d}" for i in range(10)],
        "daily_close": np.arange(1.0, 11.0),
        "label": labels,
        "in_pool": [True] * 10,
        "label_valid": [True] * 9 + [False],
    }
    if with_anchors:
        data["anchor__size"] = np.array([1.2, -0.5, 0.8, 1.9, -1.1, 0.3, -0.7, 2.1, -0.2, 0.6])
    return pd.DataFrame(data)


def _proxy_cfg(mode: str = "top_excess") -> dict:
    return {
        "objective": {
            "complexity_penalty": 0.0,
            "return_proxy": {
                "enabled": True, "mode": mode, "quantiles": 5, "min_group_size": 1,
                "weight": 1.0, "mean_weight": 1.0, "ir_weight": 0.0, "win_rate_weight": 0.0, "monotonicity_weight": 0.0,
            },
        }
    }


def test_objective_return_proxy_b1_b2_signal_grouping_and_i1_invariance() -> None:
    """B1/B2 (I1): fix signal buckets before label_mask; future label edits keep buckets fixed."""
    import factor_mining.symbolic.objective as obj

    panel = _b1_panel()
    pred, label, dates, expr = panel["daily_close"], panel["label"], panel["date"], _feat("daily_close")
    sig_mask, lbl_mask = obj.panel_signal_mask(panel), obj.panel_scoring_mask(panel)
    expected_ls, expected_te = -0.05, -0.05 - 0.25 / 9.0

    # B1: direct calls with valid_mask=signal_mask only (no label_mask passed)
    assert obj.long_short_return_by_date(pred, label, dates, quantiles=5, min_group_size=1, valid_mask=sig_mask).iloc[0] == pytest.approx(expected_ls, abs=1e-12)
    assert obj.top_excess_return_by_date(pred, label, dates, quantiles=5, min_group_size=1, valid_mask=sig_mask)[0].iloc[0] == pytest.approx(expected_te, abs=1e-12)

    for mode, expected in (("long_short", expected_ls), ("top_excess", expected_te)):
        cfg = _proxy_cfg(mode)
        slow = obj.score_expression(pred, label, dates, expr, cfg, signal_mask=sig_mask, label_mask=lbl_mask)
        ctx = obj.ScoringContext.from_panel(panel)
        fast = obj.score_expression_fast(pred, ctx, expr, cfg)
        assert slow["return_proxy_mean"] == pytest.approx(expected, abs=1e-12)
        assert fast["return_proxy_mean"] == pytest.approx(expected, abs=1e-12)
        assert fast["score"] == pytest.approx(slow["score"], abs=1e-12)

    # B2 (I1): mutating 3rd stock (bucket 1) to NaN or +100.0 & 10th to NaN preserves bucket assignment
    mut_nan, mut_ext = panel.copy(), panel.copy()
    mut_nan.loc[[2, 9], "label"], mut_nan.loc[[2, 9], "label_valid"] = np.nan, False
    mut_ext.loc[2, "label"], mut_ext.loc[9, "label"], mut_ext.loc[9, "label_valid"] = 100.0, np.nan, False
    for df in (mut_nan, mut_ext):
        ls = obj.long_short_return_by_date(df["daily_close"], df["label"], df["date"], quantiles=5, min_group_size=1, signal_mask=obj.panel_signal_mask(df), label_mask=obj.panel_scoring_mask(df))
        assert ls.iloc[0] == pytest.approx(expected_ls, abs=1e-12)
    expected_te_mut = -0.05 - 0.25 / 8.0
    assert obj.top_excess_return_by_date(mut_nan["daily_close"], mut_nan["label"], mut_nan["date"], quantiles=5, min_group_size=1, signal_mask=obj.panel_signal_mask(mut_nan), label_mask=obj.panel_scoring_mask(mut_nan))[0].iloc[0] == pytest.approx(expected_te_mut, abs=1e-12)
    assert obj.prepare_score(mut_nan["daily_close"], obj.ScoringContext.from_panel(mut_nan), _proxy_cfg("top_excess")).labels[0].returns[0] == pytest.approx(expected_te_mut, abs=1e-12)


@pytest.mark.parametrize("mode", ["top_excess", "long_short"])
@pytest.mark.parametrize("with_anchors", [False, True])
def test_objective_return_proxy_b3_include_negated_matches_neg_pred(mode: str, with_anchors: bool) -> None:
    """B3: prepare_score(..., include_negated=True) matches score_expression(-pred)."""
    import factor_mining.symbolic.objective as obj

    panel = _b1_panel(with_anchors=with_anchors)
    day2 = panel.copy()
    day2["date"] = pd.Timestamp("2024-01-03")
    day2["daily_close"] = np.array([10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    day2["label"] = np.array([0.12, -0.04, 0.01, 0.0, 0.02, -0.01, 0.03, 0.05, -0.02, np.nan])
    day2["label_valid"] = [True] * 9 + [False]
    full = pd.concat([panel, day2], ignore_index=True)

    expr, neg_expr, cfg = _feat("daily_close"), _op("neg", _feat("daily_close")), _proxy_cfg(mode)
    prep = obj.prepare_score(full["daily_close"], obj.ScoringContext.from_panel(full), cfg, include_negated=True)
    fast_neg = obj.summarize_prepared_score(prep, neg_expr, cfg, sign=-1)
    slow_neg = obj.score_expression(
        -full["daily_close"], full["label"], full["date"], neg_expr, cfg,
        anchors=obj.anchor_matrix_from_panel(full), signal_mask=obj.panel_signal_mask(full), label_mask=obj.panel_scoring_mask(full),
    )
    assert fast_neg.keys() == slow_neg.keys()
    for key, val in slow_neg.items():
        assert fast_neg[key] == pytest.approx(val, abs=1e-12)


def test_objective_return_proxy_b4_b5_b6_anchors_horizons_and_empty_buckets() -> None:
    """B4/B5/B6: signal-only OLS residualization, multi-horizon/unsampled dates, empty bucket skip."""
    import factor_mining.symbolic.objective as obj

    # B4: anchors + missing future label on stock 9
    p_b4 = _b1_panel(with_anchors=True)
    pred, anchors = p_b4["daily_close"].to_numpy(dtype=float), obj.anchor_matrix_from_panel(p_b4)
    sig_mask, lbl_mask = obj.panel_signal_mask(p_b4), obj.panel_scoring_mask(p_b4)
    res_sig = obj.residualize_by_date(pred, p_b4["date"], anchors, valid_mask=sig_mask)
    res_lbl = obj.residualize_by_date(pred, p_b4["date"], anchors, valid_mask=lbl_mask & np.isfinite(p_b4["label"]))
    assert not np.allclose(res_sig.iloc[:9].to_numpy(), res_lbl.iloc[:9].to_numpy(), atol=1e-9)

    cfg, expr = _proxy_cfg("top_excess"), _feat("daily_close")
    slow = obj.score_expression(pred, p_b4["label"], p_b4["date"], expr, cfg, anchors=anchors, signal_mask=sig_mask, label_mask=lbl_mask)
    ctx = obj.ScoringContext.from_panel(p_b4)
    for fast in (
        obj.score_expression_fast(pred, ctx, expr, cfg),
        obj.score_expression_fast(pred, ctx, expr, {**cfg, "_disable_anchor_projection_cache": True}),
    ):
        for k, v in slow.items():
            assert fast[k] == pytest.approx(v, abs=1e-12)
    assert slow["return_proxy_mean"] == pytest.approx(float(obj.top_excess_return_by_date(res_sig, p_b4["label"], p_b4["date"], quantiles=5, min_group_size=1, signal_mask=sig_mask, label_mask=lbl_mask)[0].iloc[0]), abs=1e-12)
    assert slow["rank_ic_mean"] == pytest.approx(float(obj.rank_ic_by_date(res_lbl, p_b4["label"], p_b4["date"], valid_mask=lbl_mask).iloc[0]), abs=1e-12)

    # Missing anchor coverage contract: both slow and fast report finite post-residual coverage (8/9).
    p_cov = p_b4.copy()
    p_cov.loc[0, "anchor__size"] = np.nan
    slow_cov = obj.score_expression(p_cov["daily_close"], p_cov["label"], p_cov["date"], expr, {}, anchors=obj.anchor_matrix_from_panel(p_cov), signal_mask=obj.panel_signal_mask(p_cov), label_mask=obj.panel_scoring_mask(p_cov))
    fast_cov = obj.score_expression_fast(p_cov["daily_close"], obj.ScoringContext.from_panel(p_cov), expr, {})
    assert slow_cov["prediction_coverage"] == pytest.approx(8.0 / 9.0, abs=1e-12)
    assert fast_cov["prediction_coverage"] == pytest.approx(8.0 / 9.0, abs=1e-12)

    # B5: multi-horizon (h5 valid, h20 partially NaN) + unsampled date (label_valid=False)
    p1 = _b1_panel()
    p1["label__h5"], p1["label__h20"] = p1["label"], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, np.nan, -0.05, np.nan]
    p2 = p1.copy()
    p2["date"], p2["label_valid"], p2["label__h5"], p2["label__h20"] = pd.Timestamp("2024-01-03"), False, 999.0, -999.0
    p_b5 = pd.concat([p1, p2], ignore_index=True)
    cfg_mh = {**cfg, "label": {"horizon_std_penalty": 0.1}}
    slow_mh = obj.score_expression(p_b5["daily_close"], p_b5[["label__h5", "label__h20"]], p_b5["date"], expr, cfg_mh, signal_mask=obj.panel_signal_mask(p_b5), label_mask=obj.panel_scoring_mask(p_b5))
    fast_mh = obj.score_expression_fast(p_b5["daily_close"], obj.ScoringContext.from_panel(p_b5), expr, cfg_mh)
    assert slow_mh["h5_return_proxy_n_dates"] == 1.0 and slow_mh["h20_return_proxy_n_dates"] == 1.0
    assert slow_mh["h5_return_proxy_mean"] == pytest.approx(-0.05 - 0.25 / 9.0, abs=1e-12)
    assert slow_mh["h20_return_proxy_mean"] == pytest.approx(-0.05 - (-0.05 / 8.0), abs=1e-12)
    for k, v in slow_mh.items():
        assert fast_mh[k] == pytest.approx(v, abs=1e-12)

    # B6: empty top/bottom bucket skips date gracefully without ZeroDivisionError or inf/nan
    d1, d2, d3 = _b1_panel(), _b1_panel(), _b1_panel()
    d1.loc[[8, 9], "label"], d1.loc[[8, 9], "label_valid"] = np.nan, False
    d2["date"], d2["label"], d2["label_valid"] = pd.Timestamp("2024-01-03"), [0.0] * 8 + [0.10, 0.20], True
    d3["date"], d3["label"], d3["label_valid"] = pd.Timestamp("2024-01-04"), [np.nan, np.nan] + [0.0] * 6 + [0.10, 0.20], [False, False] + [True] * 8
    p_b6 = pd.concat([d1, d2, d3], ignore_index=True)
    s_b6, l_b6 = obj.panel_signal_mask(p_b6), obj.panel_scoring_mask(p_b6)
    ls_b6 = obj.long_short_return_by_date(p_b6["daily_close"], p_b6["label"], p_b6["date"], quantiles=5, min_group_size=1, signal_mask=s_b6, label_mask=l_b6)
    te_b6, mono_b6 = obj.top_excess_return_by_date(p_b6["daily_close"], p_b6["label"], p_b6["date"], quantiles=5, min_group_size=1, signal_mask=s_b6, label_mask=l_b6)
    assert list(ls_b6.index) == [pd.Timestamp("2024-01-03")] and ls_b6.iloc[0] == pytest.approx(0.15, abs=1e-12)
    assert list(te_b6.index) == [pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-04")]
    assert np.all(np.isfinite(te_b6.to_numpy())) and np.all(np.isfinite(mono_b6.to_numpy()))
    # Negated top_excess targets the original bottom bucket, so d3 (bottom all-NaN) skips while d1 & d2 score.
    prep_b6_neg = obj.prepare_score(p_b6["daily_close"], obj.ScoringContext.from_panel(p_b6), cfg, include_negated=True)
    neg_summary = obj.summarize_prepared_score(prep_b6_neg, _op("neg", expr), cfg, sign=-1)
    slow_b6_neg = obj.score_expression(-p_b6["daily_close"], p_b6["label"], p_b6["date"], _op("neg", expr), cfg, signal_mask=s_b6, label_mask=l_b6)
    assert neg_summary["return_proxy_n_dates"] == slow_b6_neg["return_proxy_n_dates"] == 2.0
    assert neg_summary["return_proxy_mean"] == pytest.approx(slow_b6_neg["return_proxy_mean"], abs=1e-12)
    assert prep_b6_neg.labels[0].neg_returns.size == 2


def test_objective_return_proxy_randomized_i1_and_dual_path_parity() -> None:
    """20-case randomized parity (normal vs fast vs negated) & I1 future tampering."""
    import factor_mining.symbolic.objective as obj

    rng = np.random.default_rng(20261207)
    expr, neg_expr = _feat("daily_close"), _op("neg", _feat("daily_close"))
    for case_idx in range(20):
        n_dates, n_stocks = 3 + (case_idx % 2), 10 + (case_idx % 4)
        dates = pd.bdate_range("2024-03-01", periods=n_dates)
        cfg = _proxy_cfg("top_excess" if case_idx % 2 == 0 else "long_short")
        with_anchors = case_idx % 3 == 0
        rows = [
            {
                "date": day, "code": f"s{ci:02d}",
                "daily_close": float(rng.normal(10.0, 2.0)) if rng.random() > 0.05 else np.nan,
                "label": (float(rng.normal(0.0, 0.05)) if (di < n_dates - 1 and rng.random() > 0.15) else np.nan),
                "in_pool": bool(rng.random() > 0.1),
                "label_valid": False,
                **({"anchor__size": float(rng.normal())} if with_anchors else {}),
            }
            for di, day in enumerate(dates) for ci in range(n_stocks)
        ]
        panel = pd.DataFrame(rows)
        panel["label_valid"] = panel["label"].notna()
        pred, sig_mask, lbl_mask, anchors = panel["daily_close"], obj.panel_signal_mask(panel), obj.panel_scoring_mask(panel), obj.anchor_matrix_from_panel(panel)
        slow = obj.score_expression(pred, panel["label"], panel["date"], expr, cfg, anchors=anchors, signal_mask=sig_mask, label_mask=lbl_mask)
        ctx = obj.ScoringContext.from_panel(panel)
        fast = obj.score_expression_fast(pred, ctx, expr, cfg)
        for k, v in slow.items():
            assert fast[k] == pytest.approx(v, abs=1e-12)
        fast_neg = obj.summarize_prepared_score(obj.prepare_score(pred, ctx, cfg, include_negated=True), neg_expr, cfg, sign=-1)
        slow_neg = obj.score_expression(-pred, panel["label"], panel["date"], neg_expr, cfg, anchors=anchors, signal_mask=sig_mask, label_mask=lbl_mask)
        for k, v in slow_neg.items():
            assert fast_neg[k] == pytest.approx(v, abs=1e-12)

        cutoff = dates[-2]
        prefix, tampered = panel[panel["date"] <= cutoff].reset_index(drop=True), panel.copy()
        tampered.loc[tampered["date"] > cutoff, ["daily_close", "label"]], tampered.loc[tampered["date"] > cutoff, "label_valid"] = [1e6, -1e6], False
        s_prefix = obj.score_expression(prefix["daily_close"], prefix["label"], prefix["date"], expr, cfg, anchors=obj.anchor_matrix_from_panel(prefix), signal_mask=obj.panel_signal_mask(prefix), label_mask=obj.panel_scoring_mask(prefix))
        s_tampered = obj.score_expression(tampered["daily_close"], tampered["label"], tampered["date"], expr, cfg, anchors=obj.anchor_matrix_from_panel(tampered), signal_mask=obj.panel_signal_mask(tampered), label_mask=obj.panel_scoring_mask(tampered))
        assert s_tampered["return_proxy_mean"] == pytest.approx(s_prefix["return_proxy_mean"], abs=1e-12)


def test_symbolic_callers_wire_separated_masks() -> None:
    """search_random, reranker.pipeline, and reranker.gates pass separated masks."""
    panel = _b1_panel()
    panel["label__ret_2_2"] = panel["label"]
    valid_panel = panel.copy()
    valid_panel["date"] = pd.Timestamp("2024-01-03")
    expr, expected_te = _feat("daily_close"), -0.05 - 0.25 / 9.0

    for disable_fast in (False, True):
        cand = search_random_mod.score_candidate(expr, panel, valid_panel, {**_proxy_cfg("top_excess"), "_disable_fast_scoring": disable_fast})
        assert cand is not None
        assert cand.train_metrics["ret_2_2_return_proxy_mean"] == pytest.approx(expected_te, abs=1e-12)
        assert cand.valid_metrics["ret_2_2_return_proxy_mean"] == pytest.approx(expected_te, abs=1e-12)

    lw = reranker_mod._evaluate_candidate_lightweight(
        SearchCandidate(expr, {}, {}, 0.0, expression_complexity(expr)), panel,
        {"periods": [1], "quantiles": 5, "min_group_size": 1, "tstat_method": "simple", "_disable_panel_cache": True, "_disable_scoring_context_cache": True},
    )
    assert lw["ok"] is True
    assert lw["period_metrics"]["1"]["top_quantile_excess_return_mean"] == pytest.approx(expected_te, abs=1e-12)
    assert lw["period_metrics"]["1"]["long_short_return_mean"] == pytest.approx(-0.05, abs=1e-12)

    const_expr = _op("add", expr, _const(0.5))
    opt_cand, opt_info = reranker_mod._optimize_constants_for_train(
        SearchCandidate(const_expr, {}, {}, 0.0, expression_complexity(const_expr)), panel, valid_panel,
        {**_proxy_cfg("top_excess"), "post_rerank": {"constant_optimization": "top_k_constants_only"}, "search": {"constants": {"optimize": {"maxiter": 1}}}},
    )
    assert opt_info["attempted"] is True
    assert opt_cand.train_metrics["ret_2_2_return_proxy_mean"] == pytest.approx(expected_te, abs=1e-12)


def test_search_dso_wires_separated_masks(monkeypatch: pytest.MonkeyPatch) -> None:
    """search_dso passes separated masks when optional torch dependency is available."""
    pytest.importorskip("torch")
    import factor_mining.symbolic.search_dso as dso_mod

    panel = _b1_panel()
    const_expr, seen_dso = _op("add", _feat("daily_close"), _const(0.5)), []
    orig_dso_score = dso_mod.score_expression
    monkeypatch.setattr(dso_mod, "score_expression", lambda *a, **kw: (seen_dso.append((kw.get("signal_mask"), kw.get("label_mask"))), orig_dso_score(*a, **kw))[1])
    dso_mod._constant_optimized_expression(const_expr, panel, {**_proxy_cfg("top_excess"), "search": {"constants": {"optimize": {"enabled": True, "maxiter": 1}}}})
    assert seen_dso and seen_dso[0][0] is not None and seen_dso[0][0].all() and not seen_dso[0][1][-1]


def test_gate_without_in_pool() -> None:
    """Gate1 #1: reranker lightweight gate falls back to full universe when in_pool is absent."""
    panel = _b1_panel().drop(columns="in_pool")
    panel["label__ret_2_2"] = panel["label"]
    expr = _feat("daily_close")
    result = reranker_mod._evaluate_candidate_lightweight(
        SearchCandidate(expr, {}, {}, 0.0, expression_complexity(expr)),
        panel,
        {"periods": [1], "quantiles": 5, "min_group_size": 1, "tstat_method": "simple", "_disable_panel_cache": True},
    )
    assert result["ok"]
    metrics = result["period_metrics"]["1"]
    assert metrics["long_short_return_mean"] == pytest.approx(-0.05, abs=1e-12)
    assert metrics["top_quantile_excess_return_mean"] == pytest.approx(-0.05 - 0.25 / 9.0, abs=1e-12)


def test_rank_ic_legacy_with_missing_label() -> None:
    """Gate1 #2 (Leader A1): Rank IC keeps label_mask & isfinite(label) OLS contract."""
    import factor_mining.symbolic.objective as obj

    p = np.array([0.0, 2.0, 1.0, 9.0, 20.0, -1000.0])
    y = pd.Series([0.0, 1.0, 2.0, 3.0, 4.0, np.nan])
    d = pd.Series(pd.to_datetime(["2024-01-02"] * 6))
    a = np.arange(6.0)[:, None]
    kw = dict(anchors=a, signal_mask=np.ones(6, dtype=bool), label_mask=np.isfinite(y))
    expr = _feat("daily_close")
    slow = obj.score_expression(p, y, d, expr, {}, **kw)
    fast = obj.score_expression_fast(p, obj.ScoringContext(d, y, **kw), expr, {})
    assert slow["rank_ic_mean"] == pytest.approx(0.1, abs=1e-12)
    assert fast["rank_ic_mean"] == pytest.approx(0.1, abs=1e-12)


def test_signal_projection_cache_degenerate_anchor() -> None:
    """Gate1 #3: degenerate anchor-spanned prediction aligns across slow and fast (cached/uncached)."""
    import factor_mining.symbolic.objective as obj

    panel = _b1_panel()
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 1.0])
    panel["anchor__size"] = a
    p, d, y = a - 2.0, panel["date"], panel["label"]
    cfg, expr = _proxy_cfg(), _feat("daily_close")
    slow = obj.score_expression(
        p, y, d, expr, cfg, anchors=a[:, None], signal_mask=obj.panel_signal_mask(panel), label_mask=obj.panel_scoring_mask(panel)
    )
    ctx = obj.ScoringContext.from_panel(panel)
    for disable in (False, True):
        fast = obj.score_expression_fast(p, ctx, expr, {**cfg, "_disable_anchor_projection_cache": disable})
        assert fast["return_proxy_mean"] == pytest.approx(slow["return_proxy_mean"], abs=1e-12)
        assert fast["score"] == pytest.approx(slow["score"], abs=1e-12)


def test_proxy_monotonicity_empty_inner_bucket() -> None:
    """Gate1 #4: monotonicity ranks finite bucket indices when an inner bucket is all NaN."""
    import factor_mining.symbolic.objective as obj

    p = np.arange(1.0, 11.0)
    y = np.array([0.0, 0.0, 1.0, 1.0, np.nan, np.nan, 3.0, 3.0, 4.0, 4.0])
    d = pd.Series(pd.to_datetime(["2024-01-02"] * 10))
    _, mono = obj.top_excess_return_by_date(p, y, d, quantiles=5)
    assert mono.iloc[0] == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# CSCV PBO neighbor-aware embargo clamping (NERE-3608)
# ---------------------------------------------------------------------------


def _pbo_reference_oracle(
    values: np.ndarray,
    *,
    n_blocks: int,
    embargo: int,
) -> tuple[bool, float | None, int]:
    """Explicit index-membership oracle for CSCV PBO embargo exclusion."""
    from itertools import combinations
    import math

    s_blocks = n_blocks - (n_blocks % 2)
    n_dates, n_candidates = values.shape
    blocks = [
        np.asarray(part, dtype=np.int64)
        for part in np.array_split(np.arange(n_dates), s_blocks)
    ]
    embargo_rows = max(0, int(embargo))
    logits: list[float] = []
    for is_blocks in combinations(range(s_blocks), s_blocks // 2):
        is_set = set(is_blocks)
        is_rows = np.concatenate([blocks[i] for i in is_set])
        oos_rows_list: list[int] = []
        for j, block in enumerate(blocks):
            if j in is_set:
                continue
            block_len = int(block.size)
            for local_idx, row_idx in enumerate(block.tolist()):
                if (j - 1) in is_set and local_idx < embargo_rows:
                    continue
                if (j + 1) in is_set and local_idx >= block_len - embargo_rows:
                    continue
                oos_rows_list.append(row_idx)
        if not oos_rows_list:
            continue
        oos_rows = np.asarray(oos_rows_list, dtype=np.int64)
        is_perf = np.nanmean(values[is_rows, :], axis=0)
        oos_perf = np.nanmean(values[oos_rows, :], axis=0)
        if not np.any(np.isfinite(is_perf)) or not np.any(np.isfinite(oos_perf)):
            continue
        best = int(np.nanargmax(is_perf))
        ranks = pd.Series(oos_perf).rank(method="average").to_numpy()
        rel = min(max(float(ranks[best] / (n_candidates + 1)), 1e-6), 1.0 - 1e-6)
        logits.append(math.log(rel / (1.0 - rel)))
    if not logits:
        return False, None, 0
    arr = np.asarray(logits, dtype=float)
    return True, float(np.mean(arr <= 0.0)), int(arr.size)


@pytest.mark.parametrize(
    ("embargo", "expected_available", "expected_reason", "expected_combos"),
    [
        (0, True, "ok", 2),
        (1, True, "ok", 2),
        (2, False, "no_valid_splits", 0),
        (3, False, "no_valid_splits", 0),
        (4, False, "no_valid_splits", 0),
    ],
)
def test_estimate_pbo_embargo_clamps_right_and_critical_lengths(
    embargo: int,
    expected_available: bool,
    expected_reason: str,
    expected_combos: int,
) -> None:
    """NERE-3608 C1/C2: right-edge embargo >= block_len must never wrap via negative stop."""
    dates = pd.bdate_range("2024-01-02", periods=4)
    ic_by_candidate = {
        1: pd.Series([0.9, 0.8, 0.7, 0.6], index=dates),
        2: pd.Series([0.1, 0.2, 0.3, 0.4], index=dates),
    }
    res = reranker_mod._estimate_pbo(
        ic_by_candidate,
        n_blocks=2,
        embargo=embargo,
        min_candidates=2,
        sign_by_candidate={1: 1.0, 2: 1.0},
    )

    assert res["available"] is expected_available
    assert res["reason"] == expected_reason
    assert res["n_combos"] == expected_combos
    assert res["embargo"] == embargo
    assert res["sign_source"] == "pre_window"
    assert res["sign_fallback_count"] == 0
    if expected_available:
        assert res["blocks_used"] == 2
        assert res["n_dates"] == 4
        assert res["value"] == pytest.approx(0.0, abs=1e-12)
    else:
        assert res["value"] is None


@pytest.mark.parametrize(
    ("n_dates", "n_blocks", "embargo"),
    [
        (12, 4, 1),  # C3: 4 blocks x 3 rows, dual-sided keeps only middle row
        (12, 4, 2),  # C3: 4 blocks x 3 rows, dual-sided start=2 > 3-2=1 -> empty
        (12, 4, 3),  # C3: embargo == block_len on 4-block layout
        (12, 4, 4),  # C3: embargo > block_len on 4-block layout
        (20, 4, 3),  # C3: dual-sided e < L < 2e (old code leaked rows[3:][:-1])
        (10, 4, 2),  # uneven array_split [3, 3, 2, 2] with dual-sided embargo
        (10, 4, 3),  # uneven array_split [3, 3, 2, 2] with embargo > shorter blocks
    ],
)
def test_estimate_pbo_dual_sided_embargo_matches_oracle(
    n_dates: int, n_blocks: int, embargo: int
) -> None:
    """NERE-3608 C3: dual-sided and uneven-block embargo matches exact index-exclusion oracle."""
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    c1 = np.full(n_dates, 1.0, dtype=float)
    c2 = np.full(n_dates, 2.0, dtype=float)
    # Plant extreme spikes inside dual-sided embargo interiors (e.g. block 1 & 2)
    # so any leaked row flips OOS ranking against the reference oracle.
    if n_dates == 12:
        # Block 1 = [3, 4, 5], Block 2 = [6, 7, 8]; middle rows are 4 & 7, edges 3,5,6,8.
        # Under embargo=1, dual-sided OOS blocks keep ONLY rows 4 & 7 (-100 vs +100 -> PBO=2/6);
        # leaking edges (+1e6) or dropping rows 4 & 7 flips PBO to 0.0.
        # Under embargo=2, dual-sided OOS blocks are empty -> PBO=0.0.
        c1[:] = 10.0
        c2[:] = 0.0
        c1[[3, 5, 6, 8]] = 1e6
        c2[[3, 5, 6, 8]] = 0.0
        c1[[4, 7]] = -100.0
        c2[[4, 7]] = 100.0
    elif n_dates == 20:
        # Block 1 = [5..9], Block 2 = [10..14]; row 8 & 13 leaked under old rows[3:][:2-3].
        c1[[8, 13]] = 1e6
        c2[[8, 13]] = 0.0
    else:
        rng = np.random.default_rng(3608 + n_dates * 10 + embargo)
        c1 = rng.normal(0.1, 0.5, size=n_dates)
        c2 = rng.normal(0.05, 0.5, size=n_dates)

    ic_by_candidate = {
        1: pd.Series(c1, index=dates),
        2: pd.Series(c2, index=dates),
    }
    res = reranker_mod._estimate_pbo(
        ic_by_candidate,
        n_blocks=n_blocks,
        embargo=embargo,
        min_candidates=2,
        sign_by_candidate={1: 1.0, 2: 1.0},
    )
    expected_avail, expected_val, expected_combos = _pbo_reference_oracle(
        np.column_stack([c1, c2]),
        n_blocks=n_blocks,
        embargo=embargo,
    )

    assert res["available"] is expected_avail
    assert res["n_combos"] == expected_combos
    if expected_avail:
        assert res["reason"] == "ok"
        assert res["value"] == pytest.approx(expected_val, abs=1e-12)
        if (n_dates, n_blocks, embargo) == (12, 4, 1):
            assert res["value"] == pytest.approx(2.0 / 6.0, abs=1e-12)
        elif (n_dates, n_blocks, embargo) == (12, 4, 2):
            assert res["value"] == pytest.approx(0.0, abs=1e-12)
    else:
        assert res["reason"] == "no_valid_splits"
        assert res["value"] is None


@pytest.mark.parametrize("perturbation", [1e6, -1e6])
def test_estimate_pbo_i1_embargoed_zone_perturbation_invariance(
    monkeypatch: pytest.MonkeyPatch,
    perturbation: float,
) -> None:
    """NERE-3608 C4 (I1): +/-1e6 edits in embargoed rows preserve per-fold oos_perf and PBO."""
    dates = pd.bdate_range("2025-01-02", periods=8)
    values = np.array(
        [
            [1.0, 4.0],
            [2.0, 5.0],
            [12.0, 0.0],
            [12.0, 0.0],
            [12.0, 0.0],
            [12.0, 0.0],
            [3.0, 6.0],
            [4.0, 7.0],
        ],
        dtype=float,
    )
    perturbed = values.copy()
    perturbed[2:6, int(perturbation < 0)] = perturbation

    seen: list[np.ndarray] = []
    orig_rank = pd.Series.rank

    def capture_oos(series: pd.Series, *args: object, **kwargs: object) -> pd.Series:
        seen.append(series.to_numpy(copy=True))
        return orig_rank(series, *args, **kwargs)

    monkeypatch.setattr(pd.Series, "rank", capture_oos)
    for rows in (values, perturbed):
        seen.clear()
        result = reranker_mod._estimate_pbo(
            {i + 1: pd.Series(rows[:, i], index=dates) for i in range(2)},
            n_blocks=2,
            embargo=2,
            min_candidates=2,
            sign_by_candidate={1: 1.0, 2: 1.0},
        )
        np.testing.assert_array_equal(seen, [[3.5, 6.5], [1.5, 4.5]])
        assert result["available"] is True
        assert result["n_combos"] == 2
        assert result["value"] == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(
    ("ics", "expected_weights"),
    [
        ([0.4, -0.4, 0.4, 0.00004], [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
        ([0.4, -0.4, 0.4], [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
        ([0.5, -0.3, 0.2, 0.00001], [0.5, 0.3, 0.2]),
    ],
    ids=["dropped_small_weight_equal_ties", "no_drop_repeating_thirds", "dropped_small_weight_5_3_2"],
)
def test_build_ensemble_expression_renormalizes_weights_and_matches_compiled_i5(
    tmp_path: Path,
    ics: list[float],
    expected_weights: list[float],
) -> None:
    """NERE-3721 P1-8 (I5): post-filter weights sum to 1.0, preserve exact ties/ratios, and match compiled replay."""
    import math
    import sys
    from backtest_and_analysis.factor_loader import FactorLoader
    from factor_mining.symbolic.compiler import compile_factor_file
    from factor_mining.symbolic.ensemble import EnsembleMember, build_ensemble_expression
    from factor_mining.symbolic.expression import (
        deserialize_expression,
        iter_constants,
        serialize_expression,
    )

    feature_names = ["daily_close", "daily_open", "daily_high", "daily_low"]
    members = [
        EnsembleMember(
            rank=idx + 1,
            expression=_feat(feature_names[idx]),
            ic=ic,
            family=f"fam_{idx}",
        )
        for idx, ic in enumerate(ics)
    ]
    expr = build_ensemble_expression(members)
    assert expr is not None

    weights = list(iter_constants(expr))
    assert len(weights) == len(expected_weights)
    assert math.isclose(math.fsum(weights), 1.0, rel_tol=0.0, abs_tol=1e-12)
    np.testing.assert_allclose(weights, expected_weights, rtol=0.0, atol=1e-12)
    if expected_weights[0] == expected_weights[1] == expected_weights[2]:
        assert weights[0] == weights[1] == weights[2]

    # Serialization round-trip preserves exact float64 constants and sum == 1.0.
    rt_expr = deserialize_expression(json.loads(json.dumps(serialize_expression(expr))))
    rt_weights = list(iter_constants(rt_expr))
    assert rt_weights == weights
    assert math.isclose(math.fsum(rt_weights), 1.0, rel_tol=0.0, abs_tol=1e-12)

    # I5 mining vs compiled replay parity on a deterministic multi-asset panel.
    days = pd.bdate_range("2024-01-02", periods=6)
    rng = np.random.default_rng(3721)
    rows = []
    for day in days:
        for code in ("A", "B", "C", "D"):
            close = float(rng.uniform(10.0, 50.0))
            rows.append(
                {
                    "date": day,
                    "code": code,
                    "open": close * float(rng.uniform(0.95, 1.05)),
                    "high": close * float(rng.uniform(1.01, 1.08)),
                    "low": close * float(rng.uniform(0.92, 0.99)),
                    "close": close,
                    "factor": 1.0,
                }
            )
    raw = pd.DataFrame(rows)
    panel = raw.rename(
        columns={
            "open": "daily_open",
            "high": "daily_high",
            "low": "daily_low",
            "close": "daily_close",
        }
    )
    mined = evaluate_expression(expr, panel)
    rt_mined = evaluate_expression(rt_expr, panel)
    pd.testing.assert_series_equal(mined, rt_mined, atol=1e-12, rtol=0.0)

    cfg = {
        "search": {"enable_full_dsl": True},
        "features": {"daily_price_fields": ["open", "high", "low", "close"]},
    }
    out_file = compile_factor_file(
        SearchCandidate(expr, {}, {}, 0.1, expression_complexity(expr)),
        cfg,
        build_feature_space(cfg),
        tmp_path / f"ens_{len(ics)}.py",
    )
    compiled_cls = FactorLoader.load_factor_class_from_file(str(out_file))[0]
    try:
        compiled_df = compiled_cls(
            None, "ens_i5", str(days[0].date()), str(days[-1].date()), ["A", "B", "C", "D"], pit_enabled=False
        ).calculate_factor(raw)
    finally:
        sys.modules.pop(FactorLoader._module_name_for_path(out_file), None)
    mined_df = (
        panel[["date", "code"]]
        .assign(factor=mined)
        .pivot(index="date", columns="code", values="factor")
        .sort_index()
    )
    pd.testing.assert_frame_equal(compiled_df, mined_df, atol=1e-12, rtol=0.0)


def test_build_ensemble_expression_preserves_original_rounded_member_set() -> None:
    """NERE-3721 R1 P1-4: Stage-1 member screening keeps original float(sum(...)) denominator."""
    import math
    from factor_mining.symbolic.ensemble import EnsembleMember, build_ensemble_expression
    from factor_mining.symbolic.expression import iter_constants

    ics = [0.2, 0.199975, 0.1, 0.000025]
    members = [
        EnsembleMember(i, _feat(f"f{i}"), ic, f"g{i}")
        for i, ic in enumerate(ics)
    ]
    old_total = float(sum(abs(ic) for ic in ics))
    kept = sum(round(abs(ic) / old_total, 4) > 0 for ic in ics)
    tree = build_ensemble_expression(members)
    assert tree is not None
    weights = list(iter_constants(tree))
    assert len(weights) == kept
    assert math.isclose(math.fsum(weights), 1.0, rel_tol=0.0, abs_tol=1e-12)
    assert (build_ensemble_expression(members, min_members=4) is None) == (kept < 4)
