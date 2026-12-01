"""Regression and Synthesis-Replay Parity tests for (P1-02, P2-03)."""
from __future__ import annotations

import ast
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
import pytest

from calendar_test_support import seed_calendar
from factor_synthesis.core.factor_data_loader import load_factor_data
from factor_synthesis.core.factor_ops import apply_feature_preprocessing
from factor_synthesis.core.feature_preprocessor import (
    TIME_SERIES_METHODS as PREPROC_TS_METHODS,
    time_series_standardize as preproc_ts_standardize,
)
from factor_synthesis.pipeline.weighted_sum_method import run_weighted_sum_synthesis
from factor_synthesis.vectorbt_adapter.backtest_runner import VectorBTBacktestRunner
from factor_synthesis.vectorbt_adapter.equity_runner import required_ts_window
from market_db_samples import declare_market_db
from run_factor_synthesis import FactorSynthesizer
from slots.jq_ashare_local import build_jq_ashare_local
from utils import strategy_kernel as kernel
from utils.market_db.identity import bind_market_db_fingerprint, slot_market_db_identity
from utils.market_factor import (
    MarketFactorValueStore,
    build_identity_record,
    compute_factor_identity_hash,
)

LOG = logging.getLogger(__name__)
NO_CACHE = {"data_bindings": {}, "cache_settings": {"use_parquet_cache": False}}


def _seed_store_and_db(
    tmp_path: Path,
    *,
    start: str,
    end: str,
    stocks: list[str],
    factors: list[str],
    raw_values: pd.DataFrame,
):
    db_path = tmp_path / "parity.duckdb"
    store_root = tmp_path / "store"
    with duckdb.connect(str(db_path), config={"threads": 1}) as conn:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, start, end)
        slot = build_jq_ashare_local(conn, start=start, end=end)
        sessions = slot.calendar.sessions(start, end)
        index = pd.MultiIndex.from_product([sessions, stocks], names=["date", "stock_code"])
        raw = raw_values.reindex(index)

        px_rows = pd.DataFrame(index=index).reset_index()
        px_rows["day_idx"] = px_rows.groupby("stock_code").cumcount()
        px_rows["stock_idx"] = px_rows["stock_code"].map({s: k for k, s in enumerate(stocks)})
        px_rows["close"] = 10.0 + 0.1 * px_rows["day_idx"] + 0.05 * px_rows["stock_idx"]
        px_rows["open"] = px_rows["close"] - 0.02
        px_rows["high"] = px_rows["close"] + 0.05
        px_rows["low"] = px_rows["close"] - 0.05
        px_rows["volume"] = 1000.0
        px_rows["factor"] = 1.0
        conn.execute(
            "CREATE TABLE price_data_daily AS "
            "SELECT date::DATE AS date, stock_code, open, high, low, close, volume, factor FROM px_rows"
        )
        legacy = (
            raw.rename_axis(columns="factor_name")
            .stack(future_stack=True)
            .rename("factor_value")
            .reset_index()
        )
        conn.execute(
            "CREATE TABLE factor_values AS "
            "SELECT date::DATE AS date, stock_code, factor_name, factor_value FROM legacy"
        )
        conn.execute(
            "CREATE TABLE factor_data AS "
            "SELECT date::DATE AS date, stock_code, 20.0 AS natural_log_of_market_cap FROM px_rows"
        )

    store = MarketFactorValueStore(store_root)
    grid = slot.calendar.bar_grid("1d", start, end)
    rows = grid.merge(pd.DataFrame({"instrument_id": stocks}), how="cross")
    keys = pd.MultiIndex.from_arrays(
        [pd.to_datetime(rows.session_id), rows.instrument_id], names=["date", "stock_code"]
    )
    identities: dict[str, str] = {}
    for factor_id in factors:
        identity, payload = compute_factor_identity_hash(
            factor_id=factor_id,
            factor_class="tests.ParityFactor",
            source_sha256="c" * 64,
            params={},
            frequency="1d",
            session_view="ETH",
            analysis_mode="cross_sectional",
            bucket_strategy="session",
            calendar_hash=slot.calendar.calendar_hash,
            slot_id=slot.slot_id,
            slot_config_hash="d" * 64,
            adjustment_policy="none",
            slot_data_fingerprint=bind_market_db_fingerprint(
                {"fixture": "nere1429"}, slot_market_db_identity(slot)
            ),
            code_version="synthetic",
        )
        record = build_identity_record(
            factor_identity_hash=identity, payload=payload, code_version_source="test"
        )
        batch = rows.assign(
            factor_id=factor_id,
            factor_identity_hash=identity,
            frequency="1d",
            session_view="ETH",
            factor_value=raw[factor_id].reindex(keys).to_numpy(),
            source_build_id="fixture",
            calendar_hash=slot.calendar.calendar_hash,
            code_version="synthetic",
            created_at=pd.Timestamp("2026-02-01", tz="UTC"),
            batch_id="fixture",
        )
        store.append_factor_values(batch, identity_record=record, calendar=slot.calendar)
        identities[factor_id] = identity

    return db_path, store_root, slot, sessions, raw, identities


def _make_stub_synth(tmp_path: Path, factors: list[str], *, analysis_period: dict | None = None):
    captured: dict[str, pd.Series] = {}
    cfg: dict = {
        **NO_CACHE,
        "factor_groups": {"all": {"factors": factors}},
        "output_settings": {
            "composite_factor_prefix": "composite",
            "weights_output_dir": str(tmp_path / "weights"),
        },
    }
    if analysis_period is not None:
        cfg["analysis_period"] = analysis_period
    synth = SimpleNamespace(
        logger=LOG,
        config=cfg,
        _apply_feature_preprocessing=apply_feature_preprocessing,
        direct_analyze_composite_factor=lambda s, n, **kw: captured.update({n: s}),
    )
    return synth, captured


def test_strategy_kernel_py36_and_ssot_exports() -> None:
    source = Path(kernel.__file__).read_text(encoding="utf-8")
    ast.parse(source, feature_version=(3, 6))
    assert kernel.TIME_SERIES_METHODS == PREPROC_TS_METHODS
    assert kernel.time_series_standardize is preproc_ts_standardize


@pytest.mark.parametrize("standardize", [False, True])
@pytest.mark.parametrize("postprocess_cs_standardize", [False, True])
def test_p1_02_all_missing_stock_excluded_from_score_and_topk(
    standardize: bool, postprocess_cs_standardize: bool
) -> None:
    """[P1-02] A=-4, B=-3, C=-2, D=NaN: D must never receive 0.0 or win Top-1."""
    raw = pd.DataFrame({"f": [-4.0, -3.0, -2.0, np.nan]}, index=["A", "B", "C", "D"])
    model = {
        "weights": {"f": 1.0},
        "standardize": standardize,
        "standardization_method": {"ALL": "zscore"} if standardize else {"ALL": "none"},
        "postprocess_cs_standardize": postprocess_cs_standardize,
    }
    score, processed = kernel.linear_signal(raw, model)

    assert "D" not in score.index
    assert list(score.index) == ["A", "B", "C"]
    assert pd.isna(processed.loc["D", "f"])
    ranked = kernel.rank_scores(score)
    assert ranked == ["C", "B", "A"]
    assert ranked[0] == "C"

    if not standardize and not postprocess_cs_standardize:
        np.testing.assert_allclose(score.reindex(["A", "B", "C"]), [-4.0, -3.0, -2.0], atol=1e-12)
    elif postprocess_cs_standardize:
        # Mean and std must be computed strictly on {A, B, C}, excluding D.
        assert score.mean() == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "method",
    ["zscore", "winsorize_zscore", "raw_zscore", "rank_zscore", "rank", "gauss_rank", "binning"],
)
def test_p1_02_degenerate_cross_section_preserves_nan_and_excludes_missing_rows(
    method: str,
) -> None:
    """[P1-02] Degenerate std==0 or all-NaN cross-sections never turn NaN into 0.0."""
    partial = pd.Series([1.0, 1.0, np.nan], index=["A", "B", "D"])
    out_partial = kernel.preprocess_cross_section_series(partial, method)
    assert pd.isna(out_partial.loc["D"])
    assert pd.notna(out_partial.loc["A"]) and pd.notna(out_partial.loc["B"])

    all_nan = pd.Series([np.nan, np.nan, np.nan], index=["A", "B", "D"])
    out_all_nan = kernel.preprocess_cross_section_series(all_nan, method)
    assert out_all_nan.isna().all()

    raw_df = pd.DataFrame({"f": partial})
    score, processed = kernel.linear_signal(
        raw_df,
        {
            "weights": {"f": 1.0},
            "standardize": True,
            "standardization_method": {"ALL": method},
            "postprocess_cs_standardize": True,
        },
    )
    assert list(score.index) == ["A", "B"]
    assert pd.isna(processed.loc["D", "f"])

    # Single valid stock + NaNs must not become NaN under postprocess_cs_standardize.
    single_valid = pd.DataFrame({"f": [-4.0, np.nan]}, index=["A", "D"])
    score_single, _ = kernel.linear_signal(
        single_valid,
        {
            "weights": {"f": 1.0},
            "standardize": False,
            "standardization_method": {"ALL": "none"},
            "postprocess_cs_standardize": True,
        },
    )
    assert list(score_single.index) == ["A"]
    assert score_single.loc["A"] == pytest.approx(-4.0)


def test_p1_02_multifactor_partial_missing_vs_all_missing_and_blend_only() -> None:
    """Valid rows fill single missing factors with 0.0; all-missing rows stay excluded."""
    raw = pd.DataFrame(
        {
            "f1": [2.0, 4.0, np.nan, np.nan],
            "f2": [6.0, np.nan, 8.0, np.nan],
        },
        index=["A", "B", "C", "D"],
    )
    model = {
        "weights": {"f1": 0.5, "f2": 0.5},
        "standardize": False,
        "standardization_method": {"ALL": "none"},
        "postprocess_cs_standardize": False,
    }
    score, processed = kernel.linear_signal(raw, model)
    assert list(score.index) == ["A", "B", "C"]
    np.testing.assert_allclose(score.loc[["A", "B", "C"]], [4.0, 2.0, 4.0], atol=1e-12)
    assert processed.loc["B", "f2"] == pytest.approx(0.0)
    assert processed.loc["C", "f1"] == pytest.approx(0.0)
    assert processed.loc["D"].isna().all()

    blend_only_model = {
        "weights": {},
        "blend_only": True,
        "blend_weights": {"f1": 0.5, "f2": 0.5},
        "blend_with_original_ratio": 0.8,
        "standardize": False,
        "standardization_method": {"ALL": "none"},
        "postprocess_cs_standardize": False,
    }
    blend_score, _ = kernel.linear_signal(raw, blend_only_model)
    assert list(blend_score.index) == ["A", "B", "C"]
    np.testing.assert_allclose(blend_score.loc[["A", "B", "C"]], [3.2, 1.6, 3.2], atol=1e-12)


@pytest.mark.parametrize("ts_method", ["time_series_zscore", "time_series_rank"])
def test_p2_03_linear_signal_requires_history_and_is_strictly_causal(ts_method: str) -> None:
    """[P2-03] time_series_* fails closed without history and ignores future > asof."""
    dates = pd.bdate_range("2026-01-05", periods=8)
    stocks = ["S1", "S2", "S3"]
    idx = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock_code"])
    panel = pd.DataFrame(
        {
            "f_ts": np.arange(len(idx), dtype=float) + np.sin(np.arange(len(idx))),
            "f_cs": np.cos(np.arange(len(idx), dtype=float)) * 10.0,
        },
        index=idx,
    )
    model = {
        "weights": {"f_ts": 0.6, "f_cs": 0.4},
        "standardize": True,
        "standardization_method": {
            "ALL": "none",
            "f_ts": ts_method,
            "f_cs": "zscore",
            "_ts_window": 4,
            "_ts_min_periods": 3,
        },
        "postprocess_cs_standardize": False,
    }
    asof = dates[5]
    raw_asof = panel.loc[asof]

    with pytest.raises(ValueError, match="time_series_history_required"):
        kernel.linear_signal(raw_asof, model)

    # MultiIndex causal history vs mutated future (> asof) must agree identically.
    mutated = panel.copy()
    mutated.loc[mutated.index.get_level_values("date") > asof, "f_ts"] = 999999.0
    score_clean, proc_clean = kernel.linear_signal(
        raw_asof,
        model,
        history=panel.loc[panel.index.get_level_values("date") <= asof],
        asof=asof,
    )
    score_mutated, proc_mutated = kernel.linear_signal(
        raw_asof, model, history=mutated, asof=asof
    )
    pd.testing.assert_series_equal(score_clean, score_mutated)
    pd.testing.assert_frame_equal(proc_clean, proc_mutated)

    # Wide {factor: DataFrame} history format must produce identical scores.
    wide_history = {
        "f_ts": panel["f_ts"].unstack("stock_code"),
        "f_cs": panel["f_cs"].unstack("stock_code"),
    }
    score_wide, _ = kernel.linear_signal(raw_asof, model, history=wide_history, asof=asof)
    pd.testing.assert_series_equal(score_clean, score_wide)


@pytest.mark.parametrize(
    ("preprocess_cfg", "extra_cfg"),
    [
        ({"ALL": "none"}, {}),
        ({"ALL": "zscore"}, {}),
        ({"ALL": "time_series_zscore"}, {}),
        ({"ALL": "time_series_rank", "_ts_window": 4, "_ts_min_periods": 3}, {}),
        (
            {
                "ALL": "none",
                "f_a": "time_series_zscore",
                "f_b": "zscore",
                "_ts_window": 4,
                "_ts_min_periods": 3,
            },
            {"postprocess_cs_standardize": True},
        ),
    ],
)
def test_p2_03_and_synthesis_replay_daily_parity_with_warmup_and_missing(
    tmp_path: Path, preprocess_cfg: dict, extra_cfg: dict
) -> None:
    """[Synthesis-Replay Parity] Daily parity of valid stocks, scores, and Top-K with warmup & NaNs."""
    cal_start, cal_end = "2026-01-05", "2026-02-20"
    analysis_start, analysis_end = "2026-02-04", "2026-02-18"
    stocks = ["000001.XSHE", "000002.XSHE", "000003.XSHE", "000004.XSHE"]
    factors = ["f_a", "f_b"]

    full_sessions = pd.bdate_range(cal_start, cal_end)
    rng = np.random.default_rng(1429)
    idx = pd.MultiIndex.from_product([full_sessions, stocks], names=["date", "stock_code"])
    raw_df = pd.DataFrame(
        {
            "f_a": np.linspace(-3.0, 5.0, len(idx)) + rng.normal(0.0, 0.4, len(idx)),
            "f_b": np.sin(np.arange(len(idx), dtype=float)) * 4.0 + rng.normal(0.0, 0.2, len(idx)),
        },
        index=idx,
    )
    # Inject partial missing and all-missing observations in both warmup and evaluation window.
    raw_df.loc[(full_sessions[5], stocks[3]), "f_a"] = np.nan
    raw_df.loc[(full_sessions[10], stocks[3]), :] = np.nan
    raw_df.loc[(full_sessions[23], stocks[3]), :] = np.nan
    raw_df.loc[(full_sessions[25], stocks[2]), "f_b"] = np.nan

    db_path, store_root, slot, sessions, _, identities = _seed_store_and_db(
        tmp_path,
        start=cal_start,
        end=cal_end,
        stocks=stocks,
        factors=factors,
        raw_values=raw_df,
    )

    cfg = {
        "database": {
            "factor_db": {"duckdb_path": str(db_path), "factor_values_table": "factor_values"},
            "price_db": {
                "duckdb_path": str(db_path),
                "price_table": "price_data_daily",
                "factor_data_table": "factor_data",
            },
            "local_db": {
                "duckdb_path": str(tmp_path / "local.duckdb"),
                "results_table": "factor_analysis_results",
            },
            "price_table": "price_data_daily",
        },
        "factor_values_store": str(store_root),
        "analysis_period": {"start_date": analysis_start, "end_date": analysis_end},
        "factor_groups": {"all": {"factors": factors}},
        "synthesis_methods": {
            "ws": {
                "method": "weighted_sum",
                "factor_group": "all",
                "weights": {"f_a": 0.7, "f_b": -0.3},
                "preprocess": preprocess_cfg,
                **extra_cfg,
            }
        },
        "performance_evaluation": {
            "quantiles": 2,
            "ic_periods": [1],
            "skip_alphalens_analysis": True,
            "top_k_strategy": {"enabled": False},
        },
        "output_settings": {
            "composite_factor_prefix": "PARITY",
            "weights_output_dir": str(tmp_path / "weights"),
        },
        "cache_settings": {"use_parquet_cache": False},
        "logging": {"level": "INFO"},
    }
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    captured: dict[str, pd.Series] = {}
    synth = FactorSynthesizer(str(cfg_path))
    synth.direct_analyze_composite_factor = lambda s, n, **kw: captured.update({n: s.copy()})
    try:
        synth.rolling_window_synthesis("ws", cfg["synthesis_methods"]["ws"])
    finally:
        synth._close_conn_attr("price_conn")

    local_scores = captured["PARITY_ws"]
    eval_dates = pd.DatetimeIndex(local_scores.index.get_level_values("date").unique()).sort_values()
    assert eval_dates.min() == pd.Timestamp(analysis_start)
    assert eval_dates.max() <= pd.Timestamp(analysis_end)

    bundle_path = tmp_path / "weights" / "weighted_sum_bundle_ws.json"
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    model_std = bundle["index"]["models"][0]["standardization_method"]
    if any(
        v in kernel.TIME_SERIES_METHODS
        for k, v in model_std.items()
        if k in ("ALL", *factors)
    ):
        expected_win = preprocess_cfg.get("_ts_window", 20)
        expected_min = preprocess_cfg.get("_ts_min_periods", expected_win)
        expected_max_stale = kernel.resolve_ts_max_staleness(preprocess_cfg)
        assert model_std["_ts_window"] == expected_win
        assert model_std["_ts_min_periods"] == expected_min
        assert model_std["_ts_max_staleness"] == expected_max_stale

    # Replay through VectorBTBacktestRunner over evaluation window only (warmup resides in store).
    with duckdb.connect(str(db_path), read_only=True, config={"threads": 1}) as conn:
        eval_slot = build_jq_ashare_local(conn, start=cal_start, end=cal_end)
        prices = conn.execute(
            "SELECT date, stock_code, open, close FROM price_data_daily ORDER BY date, stock_code"
        ).fetchdf()
        prices["date"] = pd.to_datetime(prices["date"])
        eval_sessions = sessions[(sessions >= pd.Timestamp(analysis_start)) & (sessions <= pd.Timestamp(analysis_end))]
        close_df = prices.pivot(index="date", columns="stock_code", values="close").reindex(
            index=eval_sessions, columns=stocks
        )
        open_df = prices.pivot(index="date", columns="stock_code", values="open").reindex(
            index=eval_sessions, columns=stocks
        )

        runner = VectorBTBacktestRunner(
            {"top_k_strategy": {"top_k": 2, "holding_period": 1, "rebalance_freq": "daily", "enable_tday_filter": False}},
            slot=eval_slot,
            frequency="1d",
            bundle_path=str(bundle_path),
            factor_values_store=store_root,
            factor_identities=identities,
        )
        try:
            score_wide = local_scores.unstack("stock_code").reindex(index=eval_sessions, columns=stocks)
            res = runner.run_backtest(score_wide, close_df, open_df=open_df, rebalance_freq="daily")
            assert "error" not in res, res

            # Also verify day 1 of evaluation window (uses pre-start_date warmup strictly <= T-1).
            for trade_day in eval_dates:
                t_key = trade_day.strftime("%Y-%m-%d")
                prev_key = runner._backtest_previous_dates.get(t_key) or runner._get_previous_trading_day(t_key)
                assert prev_key is not None
                replayed, _, _ = runner._get_synthesis_score(prev_key, stocks)
                local_day = local_scores.loc[trade_day].dropna()

                assert set(replayed.dropna().index) == set(local_day.index)
                np.testing.assert_allclose(
                    replayed.reindex(local_day.index), local_day, rtol=0, atol=1e-10
                )
                local_rank = kernel.rank_scores(local_day)
                replay_rank = kernel.rank_scores(replayed)
                assert replay_rank == local_rank
                k = kernel.selection_count(len(local_rank), top_k=2)
                assert replay_rank[:k] == local_rank[:k]
        finally:
            runner.close()


def test_p2_03_backtest_runner_ts_replay_blocks_future_leakage(tmp_path: Path) -> None:
    """Mutating factor values after date_str must not change VectorBT TS replay score at date_str."""
    start, end = "2026-01-05", "2026-01-23"
    stocks = ["000001.XSHE", "000002.XSHE", "000003.XSHE", "000004.XSHE"]
    factors = ["f_a"]
    sessions = pd.bdate_range(start, end)
    idx = pd.MultiIndex.from_product([sessions, stocks], names=["date", "stock_code"])
    raw_df = pd.DataFrame({"f_a": np.arange(len(idx), dtype=float)}, index=idx)

    anchor_date = sessions[8]
    mutated_df = raw_df.copy()
    mutated_df.loc[mutated_df.index.get_level_values("date") > anchor_date, "f_a"] = 1e9

    outputs = []
    for sub_name, frame in (("clean", raw_df), ("future_mutated", mutated_df)):
        sub_dir = tmp_path / sub_name
        sub_dir.mkdir()
        db_path, store_root, slot, _, _, identities = _seed_store_and_db(
            sub_dir,
            start=start,
            end=end,
            stocks=stocks,
            factors=factors,
            raw_values=frame,
        )
        bundle_path = sub_dir / "ws_ts_bundle.json"
        bundle_path.write_text(
            json.dumps(
                {
                    "index": {
                        "models": [
                            {
                                "train_end": "1900-01-01",
                                "weights": {"f_a": 1.0},
                                "feature_names": ["f_a"],
                                "blend_only": False,
                                "blend_with_original_ratio": 0.0,
                                "blend_weights": {},
                                "standardize": True,
                                "standardization_method": {
                                    "ALL": "time_series_zscore",
                                    "f_a": "time_series_zscore",
                                    "_ts_window": 4,
                                    "_ts_min_periods": 3,
                                },
                                "postprocess_cs_standardize": False,
                            }
                        ]
                    }
                }
            ),
            encoding="utf-8",
        )
        runner = VectorBTBacktestRunner(
            {"top_k_strategy": {"top_k": 2}},
            slot=slot,
            frequency="1d",
            bundle_path=str(bundle_path),
            factor_values_store=store_root,
            factor_identities=identities,
        )
        try:
            score, _, _ = runner._compute_synthesis_score(anchor_date.strftime("%Y-%m-%d"), stocks)
            outputs.append(score)
        finally:
            runner.close()

    pd.testing.assert_series_equal(outputs[0], outputs[1])


def test_lgb_prediction_preprocessing_respects_none_all_and_ts_methods() -> None:
    """LGB prediction honors 'none', 'ALL' in blend_weights, and time_series_* methods."""
    dates = pd.bdate_range("2026-01-05", periods=6)
    stocks = ["S1", "S2", "S3"]
    panel_ts = pd.DataFrame(
        [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 9.0], [4.0, 8.0, 12.0], [5.0, 10.0, 15.0], [9.0, 1.0, 2.0]],
        index=dates,
        columns=stocks,
    )
    panel_none = pd.DataFrame(
        np.tile([10.0, 20.0, 30.0], (len(dates), 1)),
        index=dates,
        columns=stocks,
    )

    class _PanelLoader:
        def load_factors(self, date_str, req_stocks, factors):
            ts = pd.Timestamp(date_str)
            data = {}
            for f in factors:
                src = panel_ts if f == "f_ts" else panel_none
                data[f] = src.loc[ts, req_stocks]
            return pd.DataFrame(data, index=req_stocks)

        def load_factor_panel(self, _start, end, req_stocks, factors):
            end_ts = pd.Timestamp(end)
            out = {}
            for f in factors:
                src = panel_ts if f == "f_ts" else panel_none
                out[f] = src.loc[src.index <= end_ts, req_stocks]
            return out

    class _IdentityBooster:
        def predict(self, values):
            return values[:, 0] + values[:, 1]

    runner = VectorBTBacktestRunner({"top_k_strategy": {}, "calendar_filters": {}})
    runner._factor_loader = _PanelLoader()
    runner._load_lgb_booster_for_date = lambda _d: _IdentityBooster()
    runner._get_model_for_date = lambda _d: {
        "feature_names": ["f_none", "f_ts"],
        "standardization_method": {
            "ALL": "none",
            "f_ts": "time_series_zscore",
            "_ts_window": 4,
            "_ts_min_periods": 3,
        },
        "blend_with_original_ratio": 0.5,
        "blend_weights": {"f_none": 1.0},
        "postprocess_cs_standardize": False,
    }

    asof_str = dates[-1].strftime("%Y-%m-%d")
    score, processed, _ = runner._compute_lgb_prediction(asof_str, stocks, return_raw_factors=True)
    # f_none must remain raw [10, 20, 30] (not z-scored), both in features and blend.
    np.testing.assert_allclose(processed["f_none"].reindex(stocks), [10.0, 20.0, 30.0], atol=1e-12)
    expected_ts = kernel.time_series_standardize_at_asof(
        panel_ts.loc[dates[-1], stocks],
        "f_ts",
        "time_series_zscore",
        {"_ts_window": 4, "_ts_min_periods": 3},
        history={"f_ts": panel_ts},
        asof=dates[-1],
    )
    np.testing.assert_allclose(processed["f_ts"].reindex(stocks), expected_ts, atol=1e-12)
    expected_score = (processed["f_none"] + processed["f_ts"]) * 0.5 + pd.Series([10.0, 20.0, 30.0], index=stocks) * 0.5
    np.testing.assert_allclose(score.reindex(stocks), expected_score, atol=1e-12)


def _assert_rolling_long_gap_parity(
    work_dir: Path,
    *,
    db_path: Path,
    store_root: Path,
    price_table: str,
    expect_slot: bool,
    factors: list[str],
    preprocess_cfg: dict,
    analysis_period: dict,
    local_direct: pd.Series,
) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    method_cfg = {
        "method": "weighted_sum",
        "factor_group": "all",
        "weights": {"f": 1.0},
        "preprocess": preprocess_cfg,
        "postprocess_cs_standardize": False,
    }
    synth_cfg = {
        "database": {
            "factor_db": {"duckdb_path": str(db_path), "factor_values_table": "factor_values"},
            "price_db": {
                "duckdb_path": str(db_path),
                "price_table": price_table,
                "factor_data_table": "factor_data",
            },
            "local_db": {
                "duckdb_path": str(work_dir / "local.duckdb"),
                "results_table": "factor_analysis_results",
            },
            "price_table": price_table,
        },
        "factor_values_store": str(store_root),
        "analysis_period": analysis_period,
        "factor_groups": {"all": {"factors": factors}},
        "synthesis_methods": {"gap_ws": method_cfg},
        "performance_evaluation": {
            "quantiles": 2,
            "ic_periods": [1],
            "skip_alphalens_analysis": True,
            "top_k_strategy": {"enabled": False},
        },
        "output_settings": {
            "composite_factor_prefix": "GAP",
            "weights_output_dir": str(work_dir / "synth_weights"),
        },
        "cache_settings": {"use_parquet_cache": False},
        "logging": {"level": "INFO"},
    }
    cfg_path = work_dir / "gap_cfg.json"
    cfg_path.write_text(json.dumps(synth_cfg), encoding="utf-8")
    cap_rolling: dict[str, pd.Series] = {}
    synth = FactorSynthesizer(str(cfg_path))
    assert synth._use_slot_feeds() is expect_slot
    synth.direct_analyze_composite_factor = lambda s, n, **kw: cap_rolling.update({n: s.copy()})
    try:
        synth.rolling_window_synthesis("gap_ws", method_cfg)
    finally:
        synth._close_conn_attr("price_conn")
    local_rolling = cap_rolling["GAP_gap_ws"]
    for day in local_direct.index.get_level_values("date").unique():
        expected = local_direct.loc[day].dropna()
        actual = local_rolling.loc[day].dropna()
        assert set(actual.index) == set(expected.index), (price_table, day)
        np.testing.assert_allclose(actual.reindex(expected.index), expected, rtol=0, atol=1e-12)
        assert kernel.rank_scores(actual) == kernel.rank_scores(expected), (price_table, day)
    pd.testing.assert_series_equal(local_rolling, local_direct, check_names=False, atol=1e-12)


@pytest.mark.parametrize("ts_method", ["time_series_zscore", "time_series_rank"])
def test_p2_03_long_gap_exceeding_lookback_matches_local_replay_and_both_history_shapes(
    tmp_path: Path, ts_method: str
) -> None:
    """Long missing-data gaps exceeding fixed lookback preserve valid set, scores, and Top-K across all paths."""
    cal_start, cal_end = "2026-01-05", "2026-04-10"
    analysis_start, analysis_end = "2026-04-08", "2026-04-09"
    stocks = ["A", "B", "C"]
    factors = ["f"]
    # Build values strictly on the actual seeded calendar sessions (matching store & DB).
    probe_db = tmp_path / "probe_cal.duckdb"
    with duckdb.connect(str(probe_db), config={"threads": 1}) as conn:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, cal_start, cal_end)
        cal_sessions = build_jq_ashare_local(conn, start=cal_start, end=cal_end).calendar.sessions(
            cal_start, cal_end
        )

    idx = pd.MultiIndex.from_product([cal_sessions, stocks], names=["date", "stock_code"])
    raw_df = pd.DataFrame(np.nan, index=idx, columns=factors, dtype=float)

    # Stock A: 2026-01-06 -> 1, 2026-01-07 -> 3, missing > 50 trading days, 2026-04-07 -> 5, 2026-04-08 -> 7.
    # For window=2, min_periods=2, on trade day 2026-04-08 (asof 2026-04-07):
    #   zscore = (5 - mean([1, 3])) / std([1, 3], ddof=0) = (5 - 2) / 1 = 3.0
    #   rank   = 2 / 2 = 1.0
    raw_df.loc[(pd.Timestamp("2026-01-06"), "A"), "f"] = 1.0
    raw_df.loc[(pd.Timestamp("2026-01-07"), "A"), "f"] = 3.0
    raw_df.loc[(pd.Timestamp("2026-04-07"), "A"), "f"] = 5.0
    raw_df.loc[(pd.Timestamp("2026-04-08"), "A"), "f"] = 7.0

    # Stocks B and C: dense daily series designed so their zscore/rank on 2026-04-07..08 stay below A.
    for day_i, day in enumerate(cal_sessions):
        raw_df.loc[(day, "B"), "f"] = 10.0 + float(day_i % 3)
        raw_df.loc[(day, "C"), "f"] = 20.0 - 0.1 * float(day_i)
    apr07_pos = int(cal_sessions.get_loc(pd.Timestamp("2026-04-07")))
    raw_df.loc[(cal_sessions[apr07_pos - 2], "B"), "f"] = 10.0
    raw_df.loc[(cal_sessions[apr07_pos - 1], "B"), "f"] = 12.0
    raw_df.loc[(cal_sessions[apr07_pos], "B"), "f"] = 11.0
    raw_df.loc[(cal_sessions[apr07_pos + 1], "B"), "f"] = 11.5
    raw_df.loc[(cal_sessions[apr07_pos - 2], "C"), "f"] = 20.0
    raw_df.loc[(cal_sessions[apr07_pos - 1], "C"), "f"] = 22.0
    raw_df.loc[(cal_sessions[apr07_pos], "C"), "f"] = 19.0
    raw_df.loc[(cal_sessions[apr07_pos + 1], "C"), "f"] = 18.0

    gap_days = apr07_pos - int(cal_sessions.get_loc(pd.Timestamp("2026-01-07"))) - 1
    assert gap_days >= 50

    db_path, store_root, slot, _, seeded_raw, identities = _seed_store_and_db(
        tmp_path,
        start=cal_start,
        end=cal_end,
        stocks=stocks,
        factors=factors,
        raw_values=raw_df,
    )

    preprocess_cfg = {"ALL": ts_method, "_ts_window": 2, "_ts_min_periods": 2, "_ts_max_staleness": "unbounded"}
    # Path 1: Direct run_weighted_sum_synthesis on full panel (exports bundle).
    direct_dir = tmp_path / "direct"
    synth_direct, cap_direct = _make_stub_synth(
        direct_dir, factors, analysis_period={"start_date": analysis_start, "end_date": analysis_end}
    )
    direct_panel = seeded_raw.copy()
    direct_panel.attrs["panel_date_alignment"] = "raw_signal"
    run_weighted_sum_synthesis(
        synth_direct,
        "gap_ws",
        {
            "factor_group": "all",
            "weights": {"f": 1.0},
            "preprocess": preprocess_cfg,
            "postprocess_cs_standardize": False,
        },
        direct_panel,
        slot=slot,
    )
    local_direct = cap_direct["composite_gap_ws"]
    bundle_path = direct_dir / "weights" / "weighted_sum_bundle_gap_ws.json"
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    model = bundle["index"]["models"][0]

    expected_a_apr08 = 3.0 if ts_method == "time_series_zscore" else 1.0
    apr08_local = local_direct.loc[pd.Timestamp("2026-04-08")].dropna()
    assert "A" in apr08_local.index
    assert apr08_local.loc["A"] == pytest.approx(expected_a_apr08, abs=1e-12)
    assert kernel.rank_scores(apr08_local)[0] == "A"

    # Path 2: FactorSynthesizer.rolling_window_synthesis with analysis_period starting 2026-04-08
    # (default 30-day buffer only reaches ~2026-03-09, so per-instrument backfill must activate).
    # A custom price view disables slot feeds and exercises the verified-calendar backfill branch.
    with duckdb.connect(str(db_path), config={"threads": 1}) as conn:
        conn.execute("CREATE VIEW review_price_data AS SELECT * FROM price_data_daily")
    for price_table, expect_slot in (("price_data_daily", True), ("review_price_data", False)):
        _assert_rolling_long_gap_parity(
            tmp_path / f"rolling_{price_table}",
            db_path=db_path,
            store_root=store_root,
            price_table=price_table,
            expect_slot=expect_slot,
            factors=factors,
            preprocess_cfg=preprocess_cfg,
            analysis_period={"start_date": analysis_start, "end_date": analysis_end},
            local_direct=local_direct,
        )

    # Path 3: VectorBTBacktestRunner bundle replay (initial lookback starts around 2026-02-25,
    # well after A's Jan 6-7 observations; per-instrument backfill must recover A strictly <= asof).
    runner = VectorBTBacktestRunner(
        {"top_k_strategy": {"top_k": 1, "holding_period": 1, "rebalance_freq": "daily", "enable_tday_filter": False}},
        slot=slot,
        frequency="1d",
        bundle_path=str(bundle_path),
        factor_values_store=store_root,
        factor_identities=identities,
    )
    sparse_history = seeded_raw.dropna(how="all")
    wide_history = {"f": sparse_history["f"].unstack("stock_code")}
    try:
        assert runner._resolve_ts_lookback_start("2026-04-07", 2) > "2026-01-07"
        for trade_day_str, prev_day_str in (("2026-04-08", "2026-04-07"), ("2026-04-09", "2026-04-08")):
            local_day = local_direct.loc[pd.Timestamp(trade_day_str)].dropna()
            replayed, _, _ = runner._get_synthesis_score(prev_day_str, stocks)
            raw_asof = seeded_raw.loc[pd.Timestamp(prev_day_str)].reindex(stocks)

            # Path 4a & 4b: linear_signal with sparse MultiIndex vs wide dict history.
            score_mi, _ = kernel.linear_signal(raw_asof, model, history=sparse_history, asof=prev_day_str)
            score_wide, _ = kernel.linear_signal(raw_asof, model, history=wide_history, asof=prev_day_str)

            for candidate in (replayed, score_mi, score_wide):
                assert set(candidate.dropna().index) == set(local_day.index)
                np.testing.assert_allclose(
                    candidate.reindex(local_day.index), local_day, rtol=0, atol=1e-10
                )
                assert kernel.rank_scores(candidate) == kernel.rank_scores(local_day)
                assert kernel.rank_scores(candidate)[:1] == kernel.rank_scores(local_day)[:1]
    finally:
        runner.close()

    # Path 5: Legacy DuckDB FactorLoader backfill path also recovers A strictly <= asof.
    with duckdb.connect(str(db_path), read_only=True, config={"threads": 1}) as legacy_conn:
        legacy_runner = VectorBTBacktestRunner(
            {"top_k_strategy": {"top_k": 1}},
            slot=slot,
            frequency="1d",
            bundle_path=str(bundle_path),
            factor_db_conn=legacy_conn,
        )
        try:
            legacy_score, _, _ = legacy_runner._compute_synthesis_score("2026-04-07", stocks)
            assert set(legacy_score.dropna().index) == set(apr08_local.index)
            np.testing.assert_allclose(
                legacy_score.reindex(apr08_local.index), apr08_local, rtol=0, atol=1e-10
            )
            assert kernel.rank_scores(legacy_score)[:1] == ["A"]
        finally:
            legacy_runner.close()

    # Causality check on the backfill path: mutating observations strictly after 2026-04-07
    # must not change the backfilled replay score at 2026-04-07.
    mutated_dir = tmp_path / "mutated_future"
    mutated_dir.mkdir()
    mutated_raw = seeded_raw.copy()
    mutated_raw.loc[mutated_raw.index.get_level_values("date") > pd.Timestamp("2026-04-07"), "f"] = 1e9
    _, mut_store_root, mut_slot, _, _, mut_identities = _seed_store_and_db(
        mutated_dir,
        start=cal_start,
        end=cal_end,
        stocks=stocks,
        factors=factors,
        raw_values=mutated_raw,
    )
    mut_runner = VectorBTBacktestRunner(
        {"top_k_strategy": {"top_k": 1}},
        slot=mut_slot,
        frequency="1d",
        bundle_path=str(bundle_path),
        factor_values_store=mut_store_root,
        factor_identities=mut_identities,
    )
    try:
        mut_score, _, _ = mut_runner._compute_synthesis_score("2026-04-07", stocks)
        np.testing.assert_allclose(
            mut_score.reindex(apr08_local.index), apr08_local, rtol=0, atol=1e-12
        )
    finally:
        mut_runner.close()


def test_p2_03_multifactor_sparse_vs_wide_history_parity_with_partial_and_full_gaps() -> None:
    """MultiIndex and wide-dict history agree on both full-row gaps and single-factor NaN rows."""
    dates = pd.bdate_range("2026-01-05", periods=10)
    stocks = ["A", "B", "C"]
    idx = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock_code"])
    raw_df = pd.DataFrame(
        {
            "f_ts": np.arange(len(idx), dtype=float) + 1.0,
            "f_cs": np.linspace(1.0, 10.0, len(idx)),
        },
        index=idx,
    )
    # Full gap (both factors NaN) for A on dates[2..5]: dropped from sparse history.
    for d in dates[2:6]:
        raw_df.loc[(d, "A"), :] = np.nan
    # Partial gap (only f_ts NaN, f_cs finite) for B on dates[6]: row stays alive in both shapes.
    raw_df.loc[(dates[6], "B"), "f_ts"] = np.nan

    sparse_panel = raw_df.dropna(how="all")
    wide_history = {col: sparse_panel[col].unstack("stock_code") for col in ("f_ts", "f_cs")}
    model = {
        "weights": {"f_ts": 0.7, "f_cs": 0.3},
        "standardize": True,
        "standardization_method": {
            "ALL": "none",
            "f_ts": "time_series_zscore",
            "f_cs": "zscore",
            "_ts_window": 2,
            "_ts_min_periods": 2,
        },
        "postprocess_cs_standardize": False,
    }
    for asof in dates[6:]:
        raw_asof = raw_df.loc[asof].reindex(stocks)
        score_mi, proc_mi = kernel.linear_signal(raw_asof, model, history=sparse_panel, asof=asof)
        score_wide, proc_wide = kernel.linear_signal(raw_asof, model, history=wide_history, asof=asof)
        pd.testing.assert_series_equal(score_mi, score_wide, atol=1e-12)
        pd.testing.assert_frame_equal(proc_mi, proc_wide, atol=1e-12)
        assert kernel.rank_scores(score_mi) == kernel.rank_scores(score_wide)


@pytest.mark.parametrize(
    ("preprocess_cfg", "expected_g"),
    [
        ({"ALL": None}, [100.0, 200.0, 300.0]),
        ({"ALL": ""}, [100.0, 200.0, 300.0]),
        ({"ALL": "rank", "f": None}, [1.0 / 3.0, 2.0 / 3.0, 1.0]),
        ({"ALL": "rank", "f": ""}, [1.0 / 3.0, 2.0 / 3.0, 1.0]),
    ],
)
def test_lgb_and_kernel_preserve_explicit_null_and_empty_preprocess_pass_through(
    preprocess_cfg: dict, expected_g: list[float]
) -> None:
    """Explicit None/'' disables preprocessing for features, blend factors, and linear_signal."""
    stocks = ["S1", "S2", "S3"]
    asof = pd.Timestamp("2026-01-06")
    raw_frame = pd.DataFrame(
        {"f": [10.0, 20.0, 30.0], "g": [100.0, 200.0, 300.0]},
        index=stocks,
    )
    local_panel = raw_frame.copy()
    local_panel.index = pd.MultiIndex.from_arrays(
        [pd.DatetimeIndex([asof] * len(stocks)), stocks], names=["date", "stock_code"]
    )
    local_proc = apply_feature_preprocessing(local_panel, preprocess_cfg).xs(asof, level="date")
    np.testing.assert_allclose(local_proc["f"].reindex(stocks), [10.0, 20.0, 30.0], atol=1e-12)
    np.testing.assert_allclose(local_proc["g"].reindex(stocks), expected_g, atol=1e-12)

    class _StaticLoader:
        def load_factors(self, _date_str, req_stocks, factors):
            return raw_frame.reindex(index=req_stocks, columns=factors)

    class _IdentityBooster:
        def predict(self, values):
            return values[:, 0] + values[:, 1]

    runner = VectorBTBacktestRunner({"top_k_strategy": {}, "calendar_filters": {}})
    runner._factor_loader = _StaticLoader()
    runner._load_lgb_booster_for_date = lambda _d: _IdentityBooster()
    runner._get_model_for_date = lambda _d: {
        "feature_names": ["f", "g"],
        "standardization_method": preprocess_cfg,
        "blend_with_original_ratio": 0.5,
        "blend_weights": {"f": 1.0, "g": 2.0},
        "postprocess_cs_standardize": False,
    }

    score, processed, _ = runner._compute_lgb_prediction("2026-01-06", stocks, return_raw_factors=True)
    np.testing.assert_allclose(processed["f"].reindex(stocks), [10.0, 20.0, 30.0], atol=1e-12)
    np.testing.assert_allclose(processed["g"].reindex(stocks), expected_g, atol=1e-12)
    expected_pred = np.array([10.0, 20.0, 30.0]) + np.array(expected_g)
    expected_blend = np.array([10.0, 20.0, 30.0]) * 1.0 + np.array(expected_g) * 2.0
    np.testing.assert_allclose(
        score.reindex(stocks),
        expected_pred * 0.5 + expected_blend * 0.5,
        atol=1e-12,
    )

    # linear_signal must also preserve explicit None / "" pass-through.
    lin_score, lin_proc = kernel.linear_signal(
        raw_frame,
        {
            "weights": {"f": 1.0, "g": 1.0},
            "standardize": True,
            "standardization_method": preprocess_cfg,
            "postprocess_cs_standardize": False,
        },
    )
    np.testing.assert_allclose(lin_proc["f"].reindex(stocks), [10.0, 20.0, 30.0], atol=1e-12)
    np.testing.assert_allclose(lin_proc["g"].reindex(stocks), expected_g, atol=1e-12)
    np.testing.assert_allclose(lin_score.reindex(stocks), expected_pred, atol=1e-12)


def test_lgb_absent_preprocess_keys_retain_defaults() -> None:
    """Only omitted keys (absent from standardization_method and ALL) use default fallbacks."""
    stocks = ["S1", "S2", "S3"]
    raw_frame = pd.DataFrame({"f": [10.0, 20.0, 30.0]}, index=stocks)

    class _StaticLoader:
        def load_factors(self, _date_str, req_stocks, factors):
            return raw_frame.reindex(index=req_stocks, columns=factors)

    class _IdentityBooster:
        def predict(self, values):
            return values[:, 0]

    runner = VectorBTBacktestRunner({"top_k_strategy": {}, "calendar_filters": {}})
    runner._factor_loader = _StaticLoader()
    runner._load_lgb_booster_for_date = lambda _d: _IdentityBooster()
    runner._get_model_for_date = lambda _d: {
        "feature_names": ["f"],
        "standardization_method": {},
        "blend_with_original_ratio": 0.5,
        "blend_weights": {"f": 1.0},
        "postprocess_cs_standardize": False,
    }

    score, processed, _ = runner._compute_lgb_prediction("2026-01-06", stocks, return_raw_factors=True)
    expected_feat = kernel.preprocess_series(raw_frame["f"], "rank_zscore")
    expected_blend = kernel.preprocess_series(raw_frame["f"], "zscore")
    np.testing.assert_allclose(processed["f"].reindex(stocks), expected_feat, atol=1e-12)
    np.testing.assert_allclose(
        score.reindex(stocks),
        expected_feat * 0.5 + expected_blend * 0.5,
        atol=1e-12,
    )


@pytest.mark.parametrize("ts_method", ["time_series_zscore", "time_series_rank"])
def test_i5_ts_standardize_single_column_nan_parity_and_cross_col_isolation(
    ts_method: str,
) -> None:
    """[C2/I5] Single-column TS standardization matches across factor_ops & strategy_kernel with zero cross-column contamination."""
    dates = pd.bdate_range("2026-01-05", periods=5)
    stocks = ["S1", "S2"]
    idx = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock_code"])

    # F1=[10, 20, NaN, 30] on Day1..4 for both S1/S2; Day5: S1=24, S2=25 (and S1=15 for rank separation).
    s1_day5 = 24.0 if ts_method == "time_series_zscore" else 15.0
    s2_day5 = 25.0
    f1_vals = [10.0, 10.0, 20.0, 20.0, np.nan, np.nan, 30.0, 30.0, s1_day5, s2_day5]
    # Unrelated columns F2/F3 deliberately differ on Day3 (S1: F2=NaN, F3=1; S2: F2=99, F3=NaN).
    f2_vals = [1.0, 2.0, 3.0, 4.0, np.nan, 99.0, 5.0, 6.0, 7.0, 8.0]
    f3_vals = [5.0, 6.0, 7.0, 8.0, 1.0, np.nan, 9.0, 10.0, 11.0, 12.0]

    full_panel = pd.DataFrame({"F1": f1_vals, "F2": f2_vals, "F3": f3_vals}, index=idx)
    f1_only_panel = full_panel[["F1"]].copy()
    # F2-present sparse vs F1-only sparse (Day3 disappears completely for S1/S2 when F2/F3 removed).
    sparse_multi = full_panel.dropna(how="all")
    sparse_f1_only = f1_only_panel.dropna(how="all")
    wide_multi = {c: sparse_multi[c].unstack("stock_code") for c in ("F1", "F2", "F3")}
    wide_f1_only = {"F1": sparse_f1_only["F1"].unstack("stock_code")}

    cfg = {"ALL": "none", "F1": ts_method, "_ts_window": 3, "_ts_min_periods": 2}
    asof = dates[-1]

    # 1. factor_ops.apply_feature_preprocessing (full vs F1-only vs history split)
    ops_full = apply_feature_preprocessing(full_panel, cfg).loc[asof, "F1"].reindex(stocks)
    ops_f1_only = apply_feature_preprocessing(f1_only_panel, cfg).loc[asof, "F1"].reindex(stocks)
    ops_split = apply_feature_preprocessing(
        full_panel.loc[[asof]],
        cfg,
        history=full_panel.loc[full_panel.index.get_level_values("date") < asof],
    ).loc[asof, "F1"].reindex(stocks)

    # 2. strategy_kernel.time_series_standardize_at_asof (active_columns present vs absent, dense/sparse/wide, asof explicit vs None)
    raw_asof = full_panel.loc[asof].reindex(stocks)
    ts_multi = kernel.time_series_standardize_at_asof(
        raw_asof["F1"], "F1", ts_method, cfg, history=sparse_multi, asof=asof, active_columns=["F1", "F2", "F3"]
    )
    ts_f1_only = kernel.time_series_standardize_at_asof(
        raw_asof["F1"], "F1", ts_method, cfg, history=sparse_f1_only, asof=asof, active_columns=["F1"]
    )
    ts_wide_multi = kernel.time_series_standardize_at_asof(
        raw_asof["F1"], "F1", ts_method, cfg, history=wide_multi, asof=asof, active_columns=["F1", "F2", "F3"]
    )
    ts_wide_f1 = kernel.time_series_standardize_at_asof(
        raw_asof["F1"], "F1", ts_method, cfg, history=wide_f1_only, asof=asof, active_columns=["F1"]
    )

    # 3. strategy_kernel.linear_signal (with/without F2/F3, and asof=None when F2 extends to Day6)
    model_multi = {
        "weights": {"F1": 1.0, "F2": 0.0},
        "standardize": True,
        "standardization_method": cfg,
        "postprocess_cs_standardize": False,
    }
    model_f1_only = {**model_multi, "weights": {"F1": 1.0}}
    score_multi, proc_multi = kernel.linear_signal(raw_asof, model_multi, history=sparse_multi, asof=asof)
    score_f1, proc_f1 = kernel.linear_signal(raw_asof[["F1"]], model_f1_only, history=sparse_f1_only, asof=asof)

    day6 = asof + pd.offsets.BDay(1)
    wide_extended_f2 = {
        "F1": wide_f1_only["F1"],
        "F2": pd.concat(
            [
                wide_multi["F2"],
                pd.DataFrame([[500.0, 600.0]], index=pd.DatetimeIndex([day6]), columns=stocks),
            ]
        ),
    }
    score_asof_none, _ = kernel.linear_signal(raw_asof, model_multi, history=wide_extended_f2, asof=None)

    # Analytic values over single-column valid observations [10, 20, 30]
    if ts_method == "time_series_zscore":
        std_val = np.std([10.0, 20.0, 30.0], ddof=0)
        expected = pd.Series(
            [(24.0 - 20.0) / std_val, (25.0 - 20.0) / std_val],
            index=pd.Index(stocks, name="stock_code"),
        )
    else:
        expected = pd.Series([1.0 / 3.0, 2.0 / 3.0], index=pd.Index(stocks, name="stock_code"))

    for cand in (
        ops_full,
        ops_f1_only,
        ops_split,
        ts_multi,
        ts_f1_only,
        ts_wide_multi,
        ts_wide_f1,
        score_multi,
        score_f1,
        proc_multi["F1"],
        proc_f1["F1"],
        score_asof_none,
    ):
        np.testing.assert_allclose(cand.reindex(stocks), expected, rtol=0, atol=1e-12, equal_nan=True)
        assert kernel.rank_scores(cand) == ["S2", "S1"]

    # Prefix invariance (I1) with NaN gap: mutating future > Day4 must not alter Day4 standardized F1.
    day4 = dates[3]
    tampered_panel = full_panel.copy()
    tampered_panel.loc[tampered_panel.index.get_level_values("date") > day4, "F1"] = 1e6
    ops_day4 = apply_feature_preprocessing(full_panel.loc[full_panel.index.get_level_values("date") <= day4], cfg)
    ops_day4_tamp = apply_feature_preprocessing(tampered_panel, cfg).loc[ops_day4.index]
    pd.testing.assert_frame_equal(ops_day4, ops_day4_tamp)


@pytest.mark.parametrize("ts_method,expected", [("time_series_zscore", 3.0), ("time_series_rank", 1.0)])
@pytest.mark.parametrize("tail", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("history_shape", ["wide", "multiindex"])
def test_i4_i5_asof_none_ignores_trailing_nonfinite_across_shapes(
    ts_method: str, expected: float, tail: float, history_shape: str
) -> None:
    """[B1] Trailing NaN/+inf/-inf must not advance inferred asof=None across wide or MultiIndex history."""
    d = pd.date_range("2026-01-01", periods=4)
    raw = pd.Series({"A": 3.0})
    cfg = {"_ts_window": 2, "_ts_min_periods": 2}
    wide = pd.DataFrame({"A": [1.0, 2.0, 3.0, tail]}, index=d)
    mi = pd.DataFrame(
        {"F1": wide["A"].to_numpy()},
        index=pd.MultiIndex.from_product([d, ["A"]], names=["date", "stock_code"]),
    )
    history = {"F1": wide} if history_shape == "wide" else mi

    out = kernel.time_series_standardize_at_asof(raw, "F1", ts_method, cfg, history=history)
    assert out["A"] == pytest.approx(expected, abs=1e-12)

    score, processed = kernel.linear_signal(
        raw.to_frame("F1"),
        {
            "weights": {"F1": 1.0},
            "standardize": True,
            "standardization_method": {"ALL": ts_method, **cfg},
            "postprocess_cs_standardize": False,
        },
        history=history,
    )
    assert score["A"] == pytest.approx(expected, abs=1e-12)
    assert processed.loc["A", "F1"] == pytest.approx(expected, abs=1e-12)


class _PanelWindowLoader:
    """In-memory FactorLoader stand-in mirroring causal start/end/start=None panel slicing."""

    def __init__(self, wide_panels: dict[str, pd.DataFrame]):
        self.wide_panels = wide_panels
        self.panel_calls: list[tuple[object, object, tuple[str, ...], tuple[str, ...]]] = []

    def load_factors(self, date_str: str, stocks: list[str], factors: list[str]) -> pd.DataFrame:
        ts = pd.Timestamp(date_str)
        return pd.DataFrame(
            {f: self.wide_panels[f].loc[ts].reindex(stocks) for f in factors},
            index=pd.Index(stocks, name="stock_code"),
        )

    def load_factor_panel(
        self, start, end, stocks: list[str], factors: list[str]
    ) -> dict[str, pd.DataFrame]:
        self.panel_calls.append((start, end, tuple(stocks), tuple(factors)))
        end_ts = pd.Timestamp(end)
        mask = self.wide_panels[factors[0]].index <= end_ts
        if start is not None:
            mask &= self.wide_panels[factors[0]].index >= pd.Timestamp(start)
        return {f: self.wide_panels[f].loc[mask, stocks] for f in factors}


@pytest.mark.parametrize("ts_method", ["time_series_zscore", "time_series_rank"])
@pytest.mark.parametrize("panel_days", [10, 80])
def test_i4_i5_load_ts_history_panel_per_column_finite_backfill(
    ts_method: str, panel_days: int
) -> None:
    """[CB-1] Per-column finite prior counts trigger backfill even when co-loaded F2 is dense."""
    dates = pd.bdate_range("2024-01-02", periods=panel_days)
    stocks = ["S1", "S2", "S3"]
    s1_f1 = (
        [1.0, 2.0, 3.0, 4.0, 5.0, np.nan, np.nan, np.nan, np.nan, 10.0]
        if panel_days == 10
        else [1.0, 2.0, 3.0] + [np.nan] * (panel_days - 4) + [5.0]
    )
    lookback_start = str((dates[6] if panel_days == 10 else dates[-20]).date())
    f1_wide = pd.DataFrame(
        {"S1": s1_f1, "S2": 1.0 + 0.25 * np.arange(panel_days), "S3": 30.0 - 0.25 * np.arange(panel_days)},
        index=dates,
    )
    f2_wide = pd.DataFrame(
        {s: np.arange(panel_days, dtype=float) + (i + 1) * 10.0 for i, s in enumerate(stocks)},
        index=dates,
    )
    asof = dates[-1]
    cfg = {"ALL": "none", "F1": ts_method, "F2": ts_method, "_ts_window": 3, "_ts_min_periods": 3, "_ts_max_staleness": "unbounded"}
    batch_f1 = kernel.time_series_standardize(f1_wide, ts_method, window=3, min_periods=3, max_staleness="unbounded").loc[asof]

    outputs: dict[tuple[str, ...], pd.Series] = {}
    for factor_set in ({"F1"}, {"F1", "F2"}):
        loader = _PanelWindowLoader({"F1": f1_wide, "F2": f2_wide})
        runner = VectorBTBacktestRunner({"top_k_strategy": {}, "calendar_filters": {}})
        runner._factor_loader = loader
        runner._resolve_ts_lookback_start = lambda _d, _w, s=lookback_start: s
        runner._resolve_ts_earliest_start = lambda _d: str(dates[0].date())
        hist = runner._load_ts_history_panel(
            str(asof.date()), stocks, factor_set, ts_window=3, max_staleness="unbounded"
        )
        backfill_calls = [c for c in loader.panel_calls if c[0] is None]
        assert len(backfill_calls) == 1 and backfill_calls[0][2] == ("S1",)
        replay = kernel.time_series_standardize_at_asof(
            f1_wide.loc[asof], "F1", ts_method, cfg, history=hist, asof=asof
        ).reindex(stocks)
        np.testing.assert_allclose(replay, batch_f1.reindex(stocks), rtol=0, atol=1e-12)
        outputs[tuple(sorted(factor_set))] = replay

    pd.testing.assert_series_equal(outputs[("F1",)], outputs[("F1", "F2")], atol=1e-12)
    assert kernel.rank_scores(outputs[("F1",)]) == kernel.rank_scores(outputs[("F1", "F2")])

    # Under default max_staleness=30, panel_days=80 must use bounded backfill (start != None) and emit NaN for stale S1.
    if panel_days == 80:
        loader_b = _PanelWindowLoader({"F1": f1_wide, "F2": f2_wide})
        runner_b = VectorBTBacktestRunner({"top_k_strategy": {}, "calendar_filters": {}})
        runner_b._factor_loader = loader_b
        runner_b._resolve_ts_lookback_start = lambda _d, _w, s=lookback_start: s
        runner_b._resolve_ts_earliest_start = lambda _d: str(dates[0].date())
        hist_b = runner_b._load_ts_history_panel(str(asof.date()), stocks, {"F1"}, ts_window=3)
        assert not any(c[0] is None for c in loader_b.panel_calls)
        replay_b = kernel.time_series_standardize_at_asof(
            f1_wide.loc[asof], "F1", ts_method, {"_ts_window": 3, "_ts_min_periods": 3}, history=hist_b, asof=asof
        )
        assert pd.isna(replay_b["S1"]) and replay_b[["S2", "S3"]].notna().all()


@pytest.mark.parametrize("ts_method", ["time_series_zscore", "time_series_rank"])
def test_i4_i5_replay_entrypoints_per_column_ts_backfill_and_non_ts_isolation(
    ts_method: str,
) -> None:
    """[CB-1] Both linear & LGB replay trigger per-column TS backfill and isolate non-TS columns."""
    dates = pd.bdate_range("2024-01-02", periods=80)
    stocks = ["S1", "S2", "S3"]
    asof, lookback_start = dates[-1], str(dates[-20].date())
    asof_str = str(asof.date())
    # S1 has long NaN gap (plus +inf that must not count as finite) in F1; F2 is dense.
    s1_f1 = [1.0, 2.0, 3.0] + [np.nan] * 60 + [np.inf] + [np.nan] * 15 + [5.0]
    f1_wide = pd.DataFrame(
        {"S1": s1_f1, "S2": 1.0 + 0.25 * np.arange(80), "S3": 25.0 - 0.25 * np.arange(80)},
        index=dates,
    )
    f2_wide = pd.DataFrame(
        {s: np.arange(80, dtype=float) + i + 1.0 for i, s in enumerate(stocks)}, index=dates
    )
    expected_f1 = kernel.time_series_standardize(
        f1_wide, ts_method, window=3, min_periods=3, max_staleness="unbounded"
    ).loc[asof]

    def _run(panels: dict[str, pd.DataFrame], model_info: dict, *, lgb: bool = False):
        loader = _PanelWindowLoader(panels)
        runner = VectorBTBacktestRunner({"top_k_strategy": {}, "calendar_filters": {}})
        runner.factor_db_path = "in_memory"
        runner._factor_loader = loader
        runner._resolve_ts_lookback_start = lambda _d, _w: lookback_start
        runner._resolve_ts_earliest_start = lambda _d: str(dates[0].date())
        runner._get_model_for_date = lambda _d: model_info
        if lgb:
            runner._is_lightgbm_bundle = lambda: True
            runner._load_lgb_booster_for_date = lambda _d: SimpleNamespace(predict=lambda x: x[:, 0])
            score, proc, _ = runner._compute_lgb_prediction(asof_str, stocks, return_raw_factors=True)
        else:
            score, proc, _ = runner._compute_synthesis_score(asof_str, stocks, return_raw_factors=True)
        return loader.panel_calls, score.reindex(stocks), proc

    ts_cfg = {"ALL": "none", "F1": ts_method, "F2": ts_method, "_ts_window": 3, "_ts_min_periods": 3, "_ts_max_staleness": "unbounded"}
    # 1 & 2. Linear & LGB replay: F1 alone vs F1 + dense TS F2.
    for lgb, variants in (
        (False, [{"weights": {"F1": 1.0}}, {"weights": {"F1": 1.0, "F2": 0.0}}]),
        (True, [{"feature_names": ["F1"]}, {"feature_names": ["F1", "F2"]}]),
    ):
        scores = []
        for spec in variants:
            calls, score, proc = _run(
                {"F1": f1_wide, "F2": f2_wide},
                {**spec, "standardize": True, "standardization_method": ts_cfg, "postprocess_cs_standardize": False},
                lgb=lgb,
            )
            backfills = [c for c in calls if c[0] is None]
            assert len(backfills) == 1 and backfills[0][2] == ("S1",)
            np.testing.assert_allclose(proc["F1"].reindex(stocks), expected_f1.reindex(stocks), rtol=0, atol=1e-12)
            scores.append(score)
        pd.testing.assert_series_equal(scores[0], scores[1], atol=1e-12)
        assert kernel.rank_scores(scores[0]) == kernel.rank_scores(scores[1])

    # 3. Non-TS isolation: dense TS F1 + sparse prior CS F2 must NOT load/backfill F2.
    dense_f1 = pd.DataFrame({s: np.arange(80, dtype=float) + i for i, s in enumerate(stocks)}, index=dates)
    sparse_cs_f2 = pd.DataFrame(np.nan, index=dates, columns=stocks, dtype=float)
    sparse_cs_f2.loc[asof, :] = [1.0, 2.0, 3.0]
    for lgb, spec, default_cs in (
        (False, {"weights": {"F1": 0.5, "F2": 0.5}}, "zscore"),
        (True, {"feature_names": ["F1", "F2"]}, "rank_zscore"),
    ):
        calls, _, _ = _run(
            {"F1": dense_f1, "F2": sparse_cs_f2},
            {
                **spec,
                "standardize": True,
                "standardization_method": {"ALL": default_cs, "F1": ts_method, "_ts_window": 3, "_ts_min_periods": 3},
                "postprocess_cs_standardize": False,
            },
            lgb=lgb,
        )
        assert all(c[3] == ("F1",) for c in calls)
        assert not any(c[0] is None for c in calls)


@pytest.mark.parametrize("ts_method", ["time_series_zscore", "time_series_rank"])
def test_i4_ts_max_staleness_default_30_boundary_and_long_suspension(ts_method: str) -> None:
    """[CE-1/CE-4] Enforce default max_staleness=30 trading-day distance across batch & asof replay."""
    assert kernel.DEFAULT_TS_MAX_STALENESS == 30
    dates = pd.bdate_range("2025-01-02", periods=130)
    stocks = ["SHORT_SUSP", "EXACT_30_31", "LONG_60", "LONG_120"]
    panel = pd.DataFrame(np.nan, index=dates, columns=stocks, dtype=float)
    panel.loc[dates[:35], "SHORT_SUSP"] = np.arange(35, dtype=float) + 1.0
    panel.loc[dates[40:], "SHORT_SUSP"] = 50.0
    panel.loc[dates[[9, 10, 11, 12, 40]], "EXACT_30_31"] = [999.0, 10.0, 20.0, 30.0, 25.0]
    panel.loc[dates[:5], "LONG_60"] = [1.0, 2.0, 3.0, 4.0, 5.0]
    panel.loc[dates[65:], "LONG_60"] = 10.0 + np.arange(len(dates) - 65, dtype=float)
    panel.loc[dates[:5], "LONG_120"] = [1.0, 2.0, 3.0, 4.0, 5.0]
    panel.loc[dates[125:], "LONG_120"] = [10.0, 20.0, 30.0, 40.0, 50.0]
    out_df = kernel.time_series_standardize(panel, ts_method, window=5, min_periods=3)
    mi = panel.stack(future_stack=True); mi.index = mi.index.set_names(["date", "stock_code"])
    pd.testing.assert_frame_equal(out_df, kernel.time_series_standardize(mi, ts_method, window=5, min_periods=3).unstack("stock_code").reindex(index=dates, columns=stocks).rename_axis(columns=None), atol=1e-12)
    exp_short = (50.0 - 33.0) / np.std([31.0, 32.0, 33.0, 34.0, 35.0], ddof=0) if ts_method == "time_series_zscore" else 1.0
    exp_exact = (25.0 - 20.0) / np.std([10.0, 20.0, 30.0], ddof=0) if ts_method == "time_series_zscore" else 2.0 / 3.0
    assert out_df.loc[dates[40], "SHORT_SUSP"] == pytest.approx(exp_short, abs=1e-12)
    assert out_df.loc[dates[40], "EXACT_30_31"] == pytest.approx(exp_exact, abs=1e-12)
    assert kernel.time_series_standardize_at_asof(panel.loc[dates[40], ["EXACT_30_31"]], "EXACT_30_31", ts_method, {"_ts_window": 5, "_ts_min_periods": 3}, history={"EXACT_30_31": panel[["EXACT_30_31"]]}, asof=dates[40])["EXACT_30_31"] == pytest.approx(exp_exact, abs=1e-12)
    assert out_df.loc[dates[65:68], "LONG_60"].isna().all() and pd.notna(out_df.loc[dates[68], "LONG_60"]) and out_df.loc[dates[125:128], "LONG_120"].isna().all()
    exp_l120 = (40.0 - 20.0) / np.std([10.0, 20.0, 30.0], ddof=0) if ts_method == "time_series_zscore" else 1.0
    assert out_df.loc[dates[128], "LONG_120"] == pytest.approx(exp_l120, abs=1e-12)
    trailing = panel[["EXACT_30_31"]].iloc[:41].copy(); trailing.loc[dates[41], "EXACT_30_31"] = np.inf
    assert kernel.time_series_standardize_at_asof(panel.loc[dates[40], ["EXACT_30_31"]], "EXACT_30_31", ts_method, {"_ts_window": 5, "_ts_min_periods": 3}, history={"EXACT_30_31": trailing})["EXACT_30_31"] == pytest.approx(exp_exact, abs=1e-12)


@pytest.mark.parametrize(("cfg_key", "cfg_val"), [("_ts_max_staleness", 10), ("max_staleness", 60)])
def test_i5_ts_max_staleness_config_override_full_pipeline_parity(
    tmp_path: Path, cfg_key: str, cfg_val: int
) -> None:
    """[CE-2] Config override propagates across rolling_runner, weighted_sum, bundle, and VectorBT replay."""
    cal_start, cal_end = "2026-01-05", "2026-04-17"
    analysis_start, analysis_end = "2026-04-14", "2026-04-16"
    stocks = ["A", "B", "C"]
    with duckdb.connect(str(tmp_path / "cal.duckdb"), config={"threads": 1}) as conn:
        declare_market_db(conn, "cn_equity")
        seed_calendar(conn, cal_start, cal_end)
        sessions = build_jq_ashare_local(conn, start=cal_start, end=cal_end).calendar.sessions(cal_start, cal_end)

    raw_df = pd.DataFrame(np.nan, index=pd.MultiIndex.from_product([sessions, stocks], names=["date", "stock_code"]), columns=["f"], dtype=float)
    eval_pos = int(sessions.get_loc(pd.Timestamp(analysis_start)))
    raw_df.loc[(sessions[eval_pos - 41], "A"), "f"] = 1.0
    raw_df.loc[(sessions[eval_pos - 40], "A"), "f"] = 2.0
    raw_df.loc[(sessions[eval_pos - 39], "A"), "f"] = 3.0
    raw_df.loc[pd.IndexSlice[sessions[eval_pos - 1] :, "A"], "f"] = 5.0
    for s_i, stock in enumerate(("B", "C")):
        raw_df.loc[pd.IndexSlice[:, stock], "f"] = (s_i + 1) * 10.0 + np.arange(len(sessions), dtype=float) * 0.5
    db_path, store_root, slot, _, _, identities = _seed_store_and_db(tmp_path, start=cal_start, end=cal_end, stocks=stocks, factors=["f"], raw_values=raw_df)
    preprocess_cfg = {"ALL": "time_series_zscore", "_ts_window": 3, "_ts_min_periods": 3, cfg_key: cfg_val}
    synth_d, cap_d = _make_stub_synth(tmp_path / "direct", ["f"], analysis_period={"start_date": analysis_start, "end_date": analysis_end})
    panel_d = raw_df.copy(); panel_d.attrs["panel_date_alignment"] = "raw_signal"
    run_weighted_sum_synthesis(synth_d, "ws_stale", {"factor_group": "all", "weights": {"f": 1.0}, "preprocess": preprocess_cfg, "postprocess_cs_standardize": False}, panel_d, slot=slot)
    local_scores = cap_d["composite_ws_stale"]
    bundle_path = tmp_path / "direct" / "weights" / "weighted_sum_bundle_ws_stale.json"
    assert json.loads(bundle_path.read_text(encoding="utf-8"))["index"]["models"][0]["standardization_method"]["_ts_max_staleness"] == cfg_val
    day0_scores = local_scores.loc[pd.Timestamp(analysis_start)].dropna()
    assert ("A" in day0_scores.index) is (cfg_val == 60)
    _assert_rolling_long_gap_parity(tmp_path / "rolling", db_path=db_path, store_root=store_root, price_table="price_data_daily", expect_slot=True, factors=["f"], preprocess_cfg=preprocess_cfg, analysis_period={"start_date": analysis_start, "end_date": analysis_end}, local_direct=local_scores)
    runner = VectorBTBacktestRunner({"top_k_strategy": {"top_k": 2}}, slot=slot, frequency="1d", bundle_path=str(bundle_path), factor_values_store=store_root, factor_identities=identities)
    try:
        replayed, _, _ = runner._get_synthesis_score(sessions[eval_pos - 1].strftime("%Y-%m-%d"), stocks)
        assert set(replayed.dropna().index) == set(day0_scores.index)
        np.testing.assert_allclose(replayed.reindex(day0_scores.index), day0_scores, rtol=0, atol=1e-10)
    finally:
        runner.close()


@pytest.mark.parametrize("bad_cfg", [{"_ts_window": 10, "_ts_min_periods": 8, "_ts_max_staleness": 5}, {"_ts_window": 40, "_ts_min_periods": None}, {"_ts_window": 4, "_ts_min_periods": 2, "_ts_max_staleness": 0}, {"_ts_window": 4, "_ts_min_periods": 2, "_ts_max_staleness": -1}, {"_ts_window": 4, "_ts_min_periods": 2, "max_staleness": True}, {"_ts_window": 4, "_ts_min_periods": 2, "max_staleness": 12.5}, {"_ts_window": 4, "_ts_min_periods": 2, "ts_max_staleness": "invalid"}, {"_ts_window": 4, "_ts_min_periods": 2, "_ts_max_staleness": 10, "max_staleness": 20}])
def test_ts_max_staleness_fail_closed_invalid_configs(bad_cfg: dict) -> None:
    """[CE-3] Reject invalid or conflicting max_staleness fail-closed."""
    dates = pd.bdate_range("2026-01-05", periods=5)
    raw = pd.Series([1.0, 2.0], index=["S1", "S2"])
    wide = pd.DataFrame({"S1": np.arange(5, dtype=float), "S2": np.arange(5, dtype=float)}, index=dates)
    methods = {"ALL": "time_series_zscore", **bad_cfg}
    with pytest.raises(ValueError):
        kernel.time_series_standardize_at_asof(raw, "f", "time_series_zscore", methods, history={"f": wide}, asof=dates[-1])
    with pytest.raises(ValueError):
        required_ts_window({"standardize": True, "standardization_method": methods}, {"f"})


def test_i1_staleness_future_gap_and_sessions_and_none_validation(tmp_path: Path, monkeypatch) -> None:
    d = pd.bdate_range("2025-01-01", periods=45)
    x = pd.Series(np.nan, index=d); x.iloc[:5] = 1e12 + np.array([.1, .7, .3, .2, .4])
    y = x.copy(); y.iloc[-1] = 1e12 + 5
    f = lambda v: kernel.time_series_standardize(v, "time_series_zscore", 3, 2)
    for full in (x, y):
        np.testing.assert_allclose(f(x.iloc[:5]), f(full).iloc[:5], rtol=0, atol=1e-10, equal_nan=True)
    dates_h = pd.date_range("2025-01-01", periods=49, freq="h", tz="UTC")
    sh = pd.Series(np.nan, index=dates_h); sh.iloc[:3] = [1., 2., 3.]; sh.iloc[-1] = 4.
    assert kernel.time_series_standardize(sh, "time_series_zscore", 3, 3, trading_dates=dates_h).iloc[-1] == pytest.approx(2.449489742783178)
    with pytest.raises(ValueError, match="max_staleness"):
        kernel.time_series_standardize(pd.Series(range(42), dtype=float), "time_series_zscore", window=40, max_staleness=None)
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("QUANT_EXECUTION_DIR", str(tmp_path / "qlib_runs"))
    from factor_synthesis.pipeline.lightgbm_method import run_lightgbm_synthesis
    from factor_synthesis.pipeline.preprocessing import bind_synthesis_panel
    from factor_synthesis.qlib_adapter.qlib_lgb_model import QLIB_LGB_AVAILABLE, _QLIB_INITIALIZED
    from utils.session_calendar import SessionCalendar

    days = pd.bdate_range("2025-01-02", periods=75); cal = SessionCalendar.from_sessions(days, days[0], days[-1])
    stocks = [f"S{i:02d}" for i in range(6)]; idx = pd.MultiIndex.from_product([days, stocks], names=["date", "stock_code"])
    rng = np.random.default_rng(7); df = pd.DataFrame({"f": rng.normal(size=len(idx)), "g": rng.normal(size=len(idx))}, index=idx)
    df.loc[(df.index.get_level_values("stock_code") == "S00") & df.index.get_level_values("date").isin(days[20:65]), :] = np.nan; df = df.dropna(how="all")
    y = pd.Series(rng.normal(scale=0.02, size=len(df)), index=df.index)
    y.attrs["label_exit_dates"] = {d: days[i + 1] if i + 1 < len(days) else days[-1] + pd.Timedelta(days=1) for i, d in enumerate(days)}
    base_cfg = {"blend_weights": {"f": 1.0}, "blend_with_original_ratio": 0.5, "postprocess_cs_standardize": False, "prediction_horizon": 1, "n_folds": 2, "lgb_params": {"n_estimators": 5, "num_leaves": 4, "min_child_samples": 2, "verbose": -1}, "data_quality": {"max_factor_missing_rate": 0.99}}
    synth = SimpleNamespace(config={"rolling_window": {"predict_window_days": 5, "min_train_samples": 10}, "analysis_period": {"end_date": str(days[-1].date())}}, trading_calendar=cal, _use_slot_feeds=lambda: False, logger=__import__("logging").getLogger(), _apply_feature_preprocessing=lambda f, c: f)
    try:
        s30, _ = run_lightgbm_synthesis(synth, df.copy(), y.copy(), str(days[0].date()), str(days[65].date()), {**base_cfg, "preprocess": {"ALL": "zscore", "f": "time_series_zscore", "_ts_window": 4, "_ts_min_periods": 3, "max_staleness": 30}}, output_dir=str(tmp_path / "m30"))
        s50, i50 = run_lightgbm_synthesis(synth, df.copy(), y.copy(), str(days[0].date()), str(days[65].date()), {**base_cfg, "preprocess": {"ALL": "zscore", "f": "time_series_zscore", "_ts_window": 4, "_ts_min_periods": 3, "max_staleness": 50}}, output_dir=str(tmp_path / "m50"))
    finally:
        if QLIB_LGB_AVAILABLE and _QLIB_INITIALIZED:
            from qlib.workflow import R; R.end_exp()
    assert i50["standardization_method"]["_ts_max_staleness"] == 50 and s30.loc[(days[66], "S01")] == pytest.approx(s50.loc[(days[66], "S01")], abs=1e-12) and s30.loc[(days[66], "S00")] != pytest.approx(s50.loc[(days[66], "S00")], abs=1e-6)
    single_df = pd.DataFrame({"f": [1.0, 2.0, 3.0, 4.0]}, index=pd.MultiIndex.from_product([days[[0, 1, 2, 64]], ["A"]], names=["date", "stock_code"]))
    bound, _ = bind_synthesis_panel(synth, single_df, {"preprocess": {"ALL": "time_series_zscore", "_ts_window": 3}}, {})
    replay_empty, _ = kernel.linear_signal(bound.loc[[days[64]]].droplevel("date"), {"weights": {"f": 1.0}, "standardization_method": {"ALL": "time_series_zscore", "_ts_window": 3, "_ts_max_staleness": 30}, "postprocess_cs_standardize": False}, history=bound, asof=days[64])
    assert replay_empty.empty


@pytest.mark.parametrize("implicit_asof,future", [(False, 99.), (True, float("inf"))])
def test_i1_future_sparse_date_cannot_break_past(implicit_asof: bool, future: float) -> None:
    days = pd.bdate_range("2025-01-01", periods=65)
    h = pd.DataFrame({"A": [1., 2., 3., 4.]}, index=days[:4])
    full = pd.concat([h, pd.DataFrame({"A": [future]}, index=days[-1:])])
    kwargs = dict(methods={"_ts_window": 3}, asof=None if implicit_asof else days[3])
    raw = pd.Series({"A": 4.})
    prev = kernel.time_series_standardize_at_asof(raw, "f", "time_series_zscore", history={"f": h}, **kwargs)
    now = kernel.time_series_standardize_at_asof(raw, "f", "time_series_zscore", history={"f": full}, **kwargs)
    assert prev["A"] == pytest.approx(2.449489742783178)
    pd.testing.assert_series_equal(prev, now)


def test_i4_history_gap_to_separate_asof_needs_calendar() -> None:
    from factor_synthesis.vectorbt_adapter.equity_runner.target_weights import _collect_ts_trading_dates

    days = pd.bdate_range("2025-01-01", periods=65)
    h = pd.DataFrame({"A": [1., 2., 3.]}, index=days[:3])
    raw = pd.Series({"A": 4.})
    kw = dict(methods={"_ts_window": 3}, history={"f": h}, asof=days[-1])
    assert pd.isna(kernel.time_series_standardize_at_asof(raw, "f", "time_series_zscore", trading_dates=days, **kw)["A"])
    with pytest.raises(ValueError, match="trading_dates"):
        kernel.time_series_standardize_at_asof(raw, "f", "time_series_zscore", **kw)
    h5 = pd.DataFrame({"A": np.nan}, index=days[::5]); h5.iloc[:3, 0] = [1., 2., 3.]
    kw5 = dict(methods={"_ts_window": 3}, history={"f": h5}, asof=days[-1])
    assert pd.isna(kernel.time_series_standardize_at_asof(raw, "f", "time_series_zscore", trading_dates=days, **kw5)["A"])
    with pytest.raises(ValueError, match="trading_dates"):
        kernel.time_series_standardize_at_asof(raw, "f", "time_series_zscore", **kw5)
    no_cal_runner = SimpleNamespace(frequency="1d", _trading_calendar=lambda: None)
    assert _collect_ts_trading_dates(no_cal_runner, str(days[-1].date()), None, [{"f": h5}]) is None


def test_ts_staleness_backfill_uses_declared_futures_grid() -> None:
    from factor_synthesis.vectorbt_adapter.equity_runner.target_weights import _resolve_ts_staleness_start
    from utils.session_calendar import SessionCalendar

    cal = SessionCalendar("SHFE_CU", "2026-01-05", "2026-01-09")
    slot = SimpleNamespace(calendar=cal, bar_feed=SimpleNamespace(view="ETH", bucket_strategy="segment_anchored"))
    runner = SimpleNamespace(frequency="1h", slot=slot, _trading_calendar=lambda: cal, _resolve_ts_earliest_start=lambda _: None)
    grid = cal.bar_grid("1h", "2026-01-09", "2026-01-09", bucket_strategy="segment_anchored")
    asof = grid.timestamp_utc.iloc[-1].isoformat()
    assert pd.Timestamp(_resolve_ts_staleness_start(runner, asof, 2)) == pd.Timestamp("2026-01-06T13:00:00Z")


def test_i1_insufficient_prefix_is_not_invalidated_by_future() -> None:
    d = pd.bdate_range("2025-01-01", periods=83)
    prefix = pd.Series([1., 2., 3.], index=d[[0, 40, 41]])
    tail = pd.Series(np.nan, index=d[42:])
    tail.iloc[-1] = 4.
    full = pd.concat([prefix, tail])
    expected = kernel.time_series_standardize(prefix, "time_series_zscore", window=3)
    assert expected.isna().all()
    pd.testing.assert_series_equal(kernel.time_series_standardize(full, "time_series_zscore", window=3).loc[prefix.index], expected)


def test_i5_no_calendar_backfill_preserves_unconfirmed_raw_axis() -> None:
    from factor_synthesis.vectorbt_adapter.equity_runner.target_weights import load_ts_history_panel, panels_to_ts_history_frame

    d = pd.bdate_range("2025-01-01", periods=65)
    w = pd.DataFrame(np.nan, index=d, columns=["A", "B"])
    w.loc[d[:3], "A"] = [1., 2., 3.]
    w.loc[d[-1], "A"] = 4.
    w.loc[d[-4:], "B"] = [1., 2., 3., 4.]

    def load(start, end, stocks, factors):
        return {"f": w.loc[pd.Timestamp(start).tz_localize(None):pd.Timestamp(end), stocks]}

    r = SimpleNamespace(
        frequency="1d",
        _factor_loader=SimpleNamespace(load_factor_panel=load),
        _trading_calendar=lambda: None,
        _resolve_ts_lookback_start=lambda *a: str(d[-4].date()),
        _resolve_ts_earliest_start=lambda _: None,
        _panels_to_ts_history_frame=panels_to_ts_history_frame,
    )
    raw = w.iloc[-1]
    args = dict(asof=d[-1], methods={"_ts_window": 3})
    h = load_ts_history_panel(r, str(d[-1].date()), ["A", "B"], {"f"}, 3, current_raw=pd.DataFrame({"f": raw}))
    assert "_ts_trading_dates" not in h.attrs
    expected = kernel.time_series_standardize_at_asof(raw, "f", "time_series_zscore", history={"f": w}, **args)
    assert pd.isna(expected["A"]) and abs(expected["B"] - 2.449489742783178) < 1e-10
    pd.testing.assert_series_equal(kernel.time_series_standardize_at_asof(raw, "f", "time_series_zscore", history=h, **args), expected)
