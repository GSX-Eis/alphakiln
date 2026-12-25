from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from factor_mining.symbolic.compiler import compile_factor_file
from factor_mining.symbolic.config import AnalysisContext, load_analysis_context
from factor_mining.symbolic.data_loader import build_training_panel
from factor_mining.symbolic.expression import (
    ExpressionNode,
    evaluate_expression,
    expression_complexity,
    serialize_expression,
)
from factor_mining.symbolic.feature_space import (
    FeatureSpec,
    build_feature_space,
    build_operator_registry,
)
from factor_mining.symbolic.quanta_alpha import (
    QuantaAlphaEvidenceError,
    calibrate_funnel_top_k,
    realize_proposals,
)
from factor_mining.symbolic.structural import structural_gate
from factor_mining.symbolic.search_base import SearchCandidate
from tools.agent_harness.cli import main as harness_main


def _feature(name: str) -> ExpressionNode:
    return ExpressionNode("feature", name)


def _window(value: int) -> ExpressionNode:
    return ExpressionNode("window", value)


def _op(name: str, *children: ExpressionNode) -> ExpressionNode:
    return ExpressionNode("operator", name, children)


def _config() -> dict:
    return {
        "search": {
            "dsl": "full_alpha",
            "windows": [2, 5, 10, 20, 60],
            "constants": {"enabled": True, "values": [-1, 0.5, 1, 2]},
        },
        "features": {
            "daily_price_fields": ["close", "volume"],
            "intraday_5m_fields": [],
            "factor_data_fields": [],
        },
        "label": {"targets": [{"name": "ret_lag1_5", "start": 2, "end": 6}]},
        "objective": {"primary": "rank_ic_stability"},
        "pit_adjustment": {"enabled": False},
        "output": {},
    }


def _panel() -> pd.DataFrame:
    rows = []
    dates = list(pd.date_range("2018-01-02", periods=8, freq="D")) + list(
        pd.date_range("2023-01-03", periods=6, freq="D")
    )
    for date_index, date in enumerate(dates):
        for code_index, code in enumerate(("a", "b", "c", "d")):
            rows.append(
                {
                    "date": date,
                    "code": code,
                    "label": float(code_index - 1.5),
                    "daily_close": 10.0 + date_index + code_index,
                    "daily_volume": 100.0
                    + date_index * (code_index + 1)
                    + (3 - code_index) * 4,
                }
            )
    return pd.DataFrame(rows)


def test_campaign_panel_hash_ignores_requested_feature_subset() -> None:
    import factor_mining.symbolic.quanta_alpha as realization

    base = _panel().assign(
        label__ret_1_5=lambda frame: frame["label"],
        anchor__existing=lambda frame: frame["daily_close"],
    )
    first = base.assign(intraday_feature_a=1.0)
    second = base.assign(intraday_feature_b=2.0)

    assert realization._panel_hash(first, None) == realization._panel_hash(second, None)
    changed = second.copy()
    changed.loc[0, "label"] += 0.01
    assert realization._panel_hash(first, None) != realization._panel_hash(
        changed, None
    )


def test_where_treats_missing_condition_as_false() -> None:
    from factor_mining.symbolic.operator_runtime import runtime_namespace

    condition = pd.Series([True, pd.NA, False], dtype="boolean")
    runtime = runtime_namespace({}, pd.Series(range(3)), pd.Series(["a"] * 3))
    result = runtime["where"](condition, pd.Series([1.0, 1.0, 1.0]), 0.0)

    assert result.tolist() == [1.0, 0.0, 0.0]


def _large_panel() -> pd.DataFrame:
    rows = []
    dates = list(pd.bdate_range("2021-01-04", periods=300)) + list(
        pd.bdate_range("2023-01-03", periods=150)
    )
    for date_index, date in enumerate(dates):
        for code_index, code in enumerate(("a", "b", "c", "d")):
            rows.append(
                {
                    "date": date,
                    "code": code,
                    "label": float(code_index - 1.5),
                    "daily_close": 10.0 + date_index + code_index,
                    "daily_volume": 100.0
                    + date_index * (code_index + 1)
                    + (3 - code_index) * 4,
                }
            )
    return pd.DataFrame(rows)


def _proposal(proposal_id: str, expression: ExpressionNode) -> dict:
    hypothesis = f"hypothesis {proposal_id}"
    semantic = f"semantic {proposal_id}"
    expression_payload = serialize_expression(expression)

    def hash_payload(value):
        return hashlib.sha256(
            json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

    return {
        "proposal_id": proposal_id,
        "trajectory_id": "trajectory-1",
        "hypothesis": hypothesis,
        "semantic_description": semantic,
        "expression": expression_payload,
        "expression_hash": hash_payload(expression_payload),
        "consistency_report": {
            "reviewer": "independent-test-reviewer",
            "severity": "pass",
            "hypothesis_hash": hash_payload(hypothesis),
            "semantic_hash": hash_payload(semantic),
            "expression_hash": hash_payload(expression_payload),
            "rewrite_count": 0,
        },
    }


def _frozen_campaign_assets(tmp_path: Path) -> dict:
    snapshot = tmp_path / "pool_snapshot.json"
    snapshot.write_text(json.dumps({"pools": {"wind_micro": {
        "2018-01-01": ["a", "b", "c", "d"]}}}), encoding="utf-8")
    settings = {
        "factor_history_start_date": "2018-01-01",
        "pool_snapshot_path": str(snapshot),
        "pool_snapshot_read_only": True,
        "pool_snapshot_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
    }
    analysis = {
        "dynamic_pools": {"wind_micro": {"enabled": True}},
        "analysis_period": {"start_date": "2018-01-01", "end_date": "2023-12-31"},
        "analysis_settings": settings,
    }
    paths = {}
    for key in ("analysis_config", "production_analysis_config"):
        path = tmp_path / f"{key}.json"
        path.write_text(json.dumps(analysis), encoding="utf-8")
        paths[key] = str(path)
    return {**paths, "data_snapshot_hash": "d" * 64, "research_start": "2018-01-01"}


def _write_input(
    tmp_path: Path, *, profile: str, top_k: int | None = None
) -> tuple[Path, Path]:
    panel_path = tmp_path / "panel.pkl"
    _panel().to_pickle(panel_path)
    proposals = [
        _proposal("close_rank", _op("cs_rank", _feature("daily_close"))),
        _proposal("close_z", _op("cs_zscore", _feature("daily_close"))),
        _proposal("close_mean", _op("ts_mean", _feature("daily_close"), _window(2))),
    ]
    payload = {
        **_frozen_campaign_assets(tmp_path),
        "profile": profile,
        "symbolic_config": _config(),
        "panel_path": str(panel_path),
        "windows": {
            "train": {"start": "2018-01-01", "end": "2022-12-31", "sample_dates": 2},
            "validation": {
                "start": "2023-01-01",
                "end": "2023-12-31",
                "sample_dates": 2,
            },
        },
        "proposals": proposals,
        "zoo_expressions": [
            {
                "proposal_id": "prior-volume-mean",
                "expression": serialize_expression(
                    _op("ts_mean", _feature("daily_volume"), _window(2))
                ),
            }
        ],
        "output_dir": str(tmp_path / "compiled"),
    }
    if top_k is not None:
        payload["top_k"] = top_k
    input_path = tmp_path / f"{profile}.json"
    output_path = tmp_path / f"{profile}_result.json"
    input_path.write_text(json.dumps(payload), encoding="utf-8")
    return input_path, output_path


def test_table7_registry_is_exportable_and_has_lookback_metadata() -> None:
    registry = build_operator_registry(_config())
    expected = {
        "cs_mean",
        "ts_quantile",
        "ts_covariance",
        "ts_pctchange",
        "ts_var",
        "ts_product",
        "prod",
        "sma",
        "wma",
        "count",
        "sum_if",
        "regbeta",
        "regresi",
        "decaylinear",
        "rsi",
        "macd",
        "bb_upper",
        "where",
    }
    assert expected <= set(registry)
    assert registry["delay"].lookback == "lag"
    assert registry["macd"].lookback == "rolling"
    assert registry["macd"].nan_behavior == "full_window"
    assert registry["cs_rank"].nan_behavior == "ignore_within_group"
    assert registry["where"].nan_behavior == "numpy_boolean"
    assert all(spec.nan_behavior for spec in registry.values())


def test_structural_gate_rejects_free_args_bad_types_and_large_subtree() -> None:
    feature_space = build_feature_space(_config())
    free_args = _op(
        "add",
        ExpressionNode("constant", 1.0),
        ExpressionNode("constant", 2.0),
    )
    assert (
        "free_argument_ratio_exceeded"
        in structural_gate(free_args, feature_space)["reasons"]
    )

    bad_condition = _op(
        "where",
        _feature("daily_close"),
        _feature("daily_close"),
        _feature("daily_volume"),
    )
    assert any(
        reason.startswith("invalid_ast:")
        for reason in structural_gate(bad_condition, feature_space)["reasons"]
    )

    shared = _feature("daily_close")
    for _ in range(5):
        shared = _op("cs_rank", shared)
    candidate = _op("add", shared, _feature("daily_volume"))
    report = structural_gate(
        candidate, feature_space, factor_zoo=[shared], max_common_subtree=4
    )
    assert "largest_common_subtree_exceeded" in report["reasons"]


def test_realize_profiles_use_full_parity_and_sampled_funnel(tmp_path: Path) -> None:
    parity_input, parity_output = _write_input(tmp_path, profile="paper_v3_parity")
    parity = realize_proposals(parity_input, parity_output)
    assert parity["windows"]["train"]["sample_dates"] == 8
    assert parity["windows"]["validation"]["sample_dates"] == 6
    assert len(parity["selected_proposal_ids"]) == 3
    assert all(row["source"]["sha256"] for row in parity["proposals"])
    assert all(row["funnel_metrics"]["train_dates"] == 8 for row in parity["proposals"])
    assert all(
        row["funnel_metrics"]["validation_dates"] == 6 for row in parity["proposals"]
    )
    proposal_ids = {row["proposal_id"] for row in parity["proposals"]}
    assert all(
        set(row["output_correlations"])
        == proposal_ids.union({"prior-volume-mean"}) - {row["proposal_id"]}
        for row in parity["proposals"]
    )
    assert (
        parity["output_hash"]
        == hashlib.sha256(
            json.dumps(
                {key: value for key, value in parity.items() if key != "output_hash"},
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
    )

    funnel_input, funnel_output = _write_input(
        tmp_path, profile="paper_v3_funnel", top_k=2
    )
    funnel = realize_proposals(funnel_input, funnel_output)
    assert funnel["windows"]["train"]["sample_dates"] == 2
    assert funnel["windows"]["validation"]["sample_dates"] == 2
    assert len(funnel["selected_proposal_ids"]) == 2


def test_parity_emits_prospective_funnel_metrics_and_ranks_by_them(
    tmp_path: Path,
) -> None:
    input_path, output_path = _write_input(tmp_path, profile="paper_v3_parity")
    _large_panel().to_pickle(tmp_path / "panel.pkl")
    result = realize_proposals(input_path, output_path)

    assert result["windows"]["train"]["sample_dates"] == 300
    assert result["windows"]["validation"]["sample_dates"] == 150
    assert all(
        row["funnel_metrics"]["train_dates"] == 252
        and row["funnel_metrics"]["validation_dates"] == 126
        for row in result["proposals"]
    )


def test_parity_allows_explicit_smaller_shadow_funnel(tmp_path: Path) -> None:
    import factor_mining.symbolic.quanta_alpha as realization

    input_path, output_path = _write_input(tmp_path, profile="paper_v3_parity")
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    payload["shadow_funnel"] = {"train_sample_dates": 3, "validation_sample_dates": 2}
    input_path.write_text(json.dumps(payload), encoding="utf-8")

    result = realize_proposals(input_path, output_path)

    assert result["windows"]["shadow_funnel"] == {
        "train_sample_dates": 3,
        "validation_sample_dates": 2,
    }
    assert all(
        row["funnel_metrics"]["train_dates"] == 3
        and row["funnel_metrics"]["validation_dates"] == 2
        for row in result["proposals"]
    )
    assert all(
        row["fast_metrics"]["max_abs_output_correlation"]
        == max(abs(value) for value in row["output_correlations"].values())
        for row in result["proposals"]
    )

    full_winner = {
        "expression_hash": "a",
        "funnel_gate": {"passed": True},
        "fast_metrics": {"sampled_marginal_rank_ic": 0.9},
        "funnel_metrics": {
            "sampled_marginal_rank_ic": 0.1,
            "validation_rank_ic": 0.1,
            "max_abs_output_correlation": 0.1,
            "complexity": 1,
        },
    }
    funnel_winner = {
        "expression_hash": "b",
        "funnel_gate": {"passed": True},
        "fast_metrics": {"sampled_marginal_rank_ic": 0.2},
        "funnel_metrics": {
            "sampled_marginal_rank_ic": 0.8,
            "validation_rank_ic": 0.8,
            "max_abs_output_correlation": 0.1,
            "complexity": 1,
        },
    }
    ranked = sorted(
        [full_winner, funnel_winner],
        key=realization._prospective_rank_key,
    )
    assert ranked[0] is funnel_winner


def test_fast_gate_freezes_train_direction_and_rejects_only_sign_mismatch(
    tmp_path: Path,
) -> None:
    rows = []
    dates = list(pd.date_range("2018-01-02", periods=6, freq="D")) + list(
        pd.date_range("2023-01-03", periods=6, freq="D")
    )
    high_pattern = (20.0, 40.0, 10.0, 30.0)
    for date_index, date in enumerate(dates):
        is_valid = date.year >= 2023
        for code_index, code in enumerate(("a", "b", "c", "d")):
            rows.append(
                {
                    "date": date,
                    "code": code,
                    "label": float(code_index - 1.5),
                    "daily_close": float(4 - code_index) + 0.1 * date_index,
                    "daily_open": (
                        float(code_index + 1) if is_valid else float(4 - code_index)
                    )
                    + 0.1 * date_index,
                    "daily_volume": float((code_index + 1) * 10) + date_index * 2.0,
                    "daily_high": high_pattern[code_index] + date_index,
                }
            )
    panel_path = tmp_path / "panel.pkl"
    pd.DataFrame(rows).to_pickle(panel_path)

    symbolic_config = {
        **_config(),
        "features": {
            "daily_price_fields": ["close", "open", "volume", "high"],
            "intraday_5m_fields": [],
            "factor_data_fields": [],
        },
    }
    payload = {
        **_frozen_campaign_assets(tmp_path),
        "profile": "paper_v3_parity",
        "symbolic_config": symbolic_config,
        "panel_path": str(panel_path),
        "windows": {
            "train": {"start": "2018-01-01", "end": "2022-12-31", "sample_dates": 6},
            "validation": {
                "start": "2023-01-01",
                "end": "2023-12-31",
                "sample_dates": 6,
            },
        },
        "proposals": [
            _proposal("close_rank", _op("cs_rank", _feature("daily_close"))),
            _proposal("open_z", _op("cs_zscore", _feature("daily_open"))),
            _proposal(
                "volume_mean",
                _op("ts_mean", _feature("daily_volume"), _window(2)),
            ),
        ],
        "zoo_expressions": [
            {
                "proposal_id": "prior-high-mean",
                "expression": serialize_expression(
                    _op("ts_mean", _feature("daily_high"), _window(2))
                ),
            }
        ],
        "output_dir": str(tmp_path / "compiled"),
    }
    input_path = tmp_path / "fast_gate_input.json"
    output_path = tmp_path / "fast_gate_output.json"
    input_path.write_text(json.dumps(payload), encoding="utf-8")

    result = realize_proposals(input_path, output_path)
    by_id = {row["proposal_id"]: row for row in result["proposals"]}

    assert by_id["close_rank"]["eligible"] is True
    assert by_id["close_rank"]["fast_metrics"]["train_rank_ic"] == pytest.approx(-1.0)
    assert by_id["close_rank"]["fast_metrics"]["frozen_direction"] == -1
    assert (
        by_id["close_rank"]["fast_metrics"]["direction_adjusted_validation_rank_ic"]
        == pytest.approx(1.0)
    )
    assert by_id["open_z"]["eligible"] is False
    assert by_id["open_z"]["fast_metrics"]["frozen_direction"] == -1
    assert by_id["open_z"]["fast_gate"]["reasons"] == [
        "train_validation_direction_mismatch"
    ]
    assert by_id["volume_mean"]["eligible"] is True
    assert by_id["volume_mean"]["fast_metrics"]["frozen_direction"] == 1
    assert (
        by_id["volume_mean"]["fast_metrics"]["direction_adjusted_validation_rank_ic"]
        == pytest.approx(1.0)
    )


def test_funnel_calibration_requires_recall_and_thirty_percent_reduction() -> None:
    rows = (
        [
            {"proposal_id": f"a{rank}", "rank": rank, "production_pass": rank == 1}
            for rank in (1, 2, 3)
        ]
        + [
            {"proposal_id": f"b{rank}", "rank": rank, "production_pass": rank == 2}
            for rank in (1, 2, 3)
        ]
        + [
            {
                "proposal_id": "structural-reject",
                "rank": 1,
                "eligible": False,
                "production_pass": False,
            }
        ]
    )
    calibrated = calibrate_funnel_top_k(rows)
    assert calibrated == {
        "enabled": True,
        "top_k": 2,
        "pass_recall": 1.0,
        "reduction": 1 / 3,
        "eligible_count": 6,
        "reason": "calibrated",
    }

    rows[5]["production_pass"] = True
    disabled = calibrate_funnel_top_k(rows)
    assert disabled["enabled"] is False
    assert disabled["best_top_k"] == 3
    assert disabled["pass_recall"] == 1.0
    assert disabled["reduction"] == 0.0


def test_quanta_alpha_realize_harness_writes_frozen_artifact(tmp_path: Path) -> None:
    input_path, output_path = _write_input(tmp_path, profile="paper_v3_parity")
    exit_code = harness_main(
        [
            "quanta-alpha-realize",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--output-root",
            str(tmp_path / "harness"),
            "--run-id",
            "realize-test",
        ]
    )
    assert exit_code == 0
    assert (
        json.loads(output_path.read_text(encoding="utf-8"))["schema_version"]
        == "quanta_alpha_realization_v1"
    )
    assert (
        tmp_path / "harness/quanta-alpha-realize/realize-test/summary.json"
    ).is_file()


def _write_duckdb(db_path: Path, tables: dict[str, pd.DataFrame]) -> Path:
    """Materialize minimal DuckDB tables for contract and PIT tests."""
    conn = duckdb.connect(str(db_path))
    try:
        for name, frame in tables.items():
            conn.register("_tmp_df", frame)
            conn.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _tmp_df")
            conn.unregister("_tmp_df")
        if "price_data_daily" in tables and "trading_calendar" not in tables:
            dates = pd.to_datetime(tables["price_data_daily"]["date"]).dt.normalize()
            days = pd.date_range(dates.min(), dates.max())
            cal_df = pd.DataFrame({"calendar_id": "LOCAL_A_SHARE_XSHG_CROSSCHECKED", "date": days, "is_open": True})
            conn.register("_tmp_cal", cal_df)
            conn.execute("CREATE OR REPLACE TABLE trading_calendar AS SELECT calendar_id, CAST(date AS DATE) AS date, is_open FROM _tmp_cal")
            conn.execute("COMMENT ON TABLE trading_calendar IS 'synthetic_test_fixture'")
            conn.unregister("_tmp_cal")
    finally:
        conn.close()
    return db_path


def _write_analysis_config(
    config_path: Path,
    duckdb_path: Path,
    *,
    start_date: str,
    end_date: str,
    code_list: list[str],
    cache_dir: Path | None = None,
    intraday_cache_dir: Path | None = None,
    pit_enabled: bool = True,
) -> Path:
    """Write a minimal isolated analysis_config.json backed by a local DuckDB."""
    settings: dict = {
        "code_list": list(code_list),
        "cache_dir": str(cache_dir) if cache_dir is not None else None,
    }
    if intraday_cache_dir is not None:
        settings["intraday_cache_dir"] = str(intraday_cache_dir)
    payload = {
        "database": {
            "db_backend": "duckdb",
            "duckdb_path": str(duckdb_path),
            "price_table": "price_data_daily",
            "fundamental_table": "factor_data",
        },
        "analysis_period": {"start_date": start_date, "end_date": end_date},
        "analysis_settings": settings,
        "pit_adjustment": {"enabled": pit_enabled},
    }
    config_path.write_text(json.dumps(payload), encoding="utf-8")
    return config_path


def test_factor_data_override_reaches_feature_space_and_panel_builder(
    tmp_path: Path,
) -> None:
    import factor_mining.symbolic.quanta_alpha as realization

    dates = pd.date_range("2023-01-02", periods=8, freq="D")
    daily = pd.DataFrame(
        [
            {
                "date": date,
                "stock_code": code,
                "close": 10.0 + day + stock_idx,
                "volume": 100.0 + day * (stock_idx + 1),
                "factor": 1.0,
            }
            for day, date in enumerate(dates)
            for stock_idx, code in enumerate(("a", "b"))
        ]
    )
    factor_data = pd.DataFrame(
        [
            {
                "date": date,
                "stock_code": code,
                "roe_ttm": 1.25 + stock_idx,
                "roic_ttm": 2.5 + stock_idx,
            }
            for date in dates
            for stock_idx, code in enumerate(("a", "b"))
        ]
    )
    db_path = _write_duckdb(
        tmp_path / "market.duckdb",
        {"price_data_daily": daily, "factor_data": factor_data},
    )
    analysis_cfg = _write_analysis_config(
        tmp_path / "analysis.json",
        db_path,
        start_date="2023-01-02",
        end_date="2023-01-09",
        code_list=["a", "b"],
        cache_dir=tmp_path / "cache",
    )

    config, panel, panel_source = realization._load_config_and_panel(
        {
            "symbolic_config": _config(),
            "analysis_config": str(analysis_cfg),
            "factor_data_fields": ["roe_ttm", "roic_ttm", "roe_ttm"],
            "research_start": "2023-01-02",
            "research_end": "2023-01-09",
        },
        tmp_path / "input.json",
    )

    assert config["features"]["factor_data_fields"] == ["roe_ttm", "roic_ttm"]
    assert {"fd_roe_ttm", "fd_roic_ttm"} <= set(build_feature_space(config).features)
    assert {"fd_roe_ttm", "fd_roic_ttm"} <= set(panel.columns)
    assert len(panel) == len(daily)
    # _load_config_and_panel passes drop_missing_labels=False, preserving tail rows.
    assert panel["label"].isna().any()
    assert panel_source is None


def test_realization_loads_only_features_referenced_by_the_trajectory(
    tmp_path: Path,
) -> None:
    import factor_mining.symbolic.quanta_alpha as realization

    dates = pd.date_range("2023-01-02", periods=4, freq="D")
    daily = pd.DataFrame(
        [
            {
                "date": date,
                "stock_code": code,
                "close": 10.0 + day + stock_idx,
                "volume": 50.0 + day * (stock_idx + 1),
                "factor": 1.0,
            }
            for day, date in enumerate(dates)
            for stock_idx, code in enumerate(("a", "b"))
        ]
    )
    db_path = _write_duckdb(tmp_path / "daily_only.duckdb", {"price_data_daily": daily})
    analysis_cfg = _write_analysis_config(
        tmp_path / "analysis.json",
        db_path,
        start_date="2023-01-02",
        end_date="2023-01-05",
        code_list=["a", "b"],
        cache_dir=tmp_path / "cache",
    )
    symbolic_config = {
        **_config(),
        "features": {
            "daily_price_fields": ["close", "volume"],
            "intraday_5m_fields": ["close"],
            "factor_data_fields": ["roe_ttm"],
        },
    }

    for feature, expected_field, excluded_col in (
        ("daily_close", "close", "daily_volume"),
        ("daily_volume", "volume", "daily_close"),
    ):
        config, panel, _ = realization._load_config_and_panel(
            {
                "symbolic_config": symbolic_config,
                "analysis_config": str(analysis_cfg),
                "proposals": [{"expression": serialize_expression(_feature(feature))}],
                "research_start": "2023-01-02",
                "research_end": "2023-01-05",
            },
            tmp_path / "input.json",
        )
        assert config["features"]["daily_price_fields"] == [expected_field]
        assert config["features"]["factor_data_fields"] == []
        assert config["features"]["intraday_5m_fields"] == []
        assert feature in panel.columns
        assert excluded_col not in panel.columns


def test_intraday_feature_cache_computes_only_missing_specs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import factor_mining.symbolic.data_loader as loader

    intraday = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2023-01-02 09:35", "2023-01-02 14:55", "2023-01-03 09:35"]
            ),
            "stock_code": ["a", "a", "a"],
            "volume": [1.0, 2.0, 3.0],
            "money": [10.0, 30.0, 20.0],
            "factor": [1.0, 1.0, 1.0],
        }
    )
    db_path = _write_duckdb(tmp_path / "prices.duckdb", {"price_data_5m": intraday})
    analysis_cfg = _write_analysis_config(
        tmp_path / "analysis.json",
        db_path,
        start_date="2023-01-01",
        end_date="2023-01-04",
        code_list=["a"],
        cache_dir=tmp_path / "cache",
        intraday_cache_dir=tmp_path / "shared-intraday-cache",
        pit_enabled=False,
    )
    context = load_analysis_context(str(analysis_cfg))
    context.runtime_config["data_snapshot_hash"] = "frozen-source-hash"

    # Pass-through spy at the outermost DuckDB read boundary only; all SQL,
    # PIT, aggregation, and parquet cache paths execute against real artifacts.
    real_connect = loader._connect_data_read_only
    connect_count = 0
    executed_sql: list[str] = []
    queried_fields: list[list[str]] = []

    class _CountingConn:
        def __init__(self, conn):
            self._conn = conn

        def execute(self, sql: str, *args, **kwargs):
            executed_sql.append(sql)
            if "FROM price_data_5m" in sql:
                select_clause = sql.split("FROM", 1)[0]
                queried_fields.append(
                    [
                        field
                        for field in ("volume", "money")
                        if f'"{field}"' in select_clause
                    ]
                )
            return self._conn.execute(sql, *args, **kwargs)

        def __getattr__(self, name: str):
            return getattr(self._conn, name)

    def _counting_connect(path: str):
        nonlocal connect_count
        connect_count += 1
        return _CountingConn(real_connect(path))

    monkeypatch.setattr(loader, "_connect_data_read_only", _counting_connect)

    volume = FeatureSpec("intraday_sum_volume", "price_5m", "volume", "5m", "sum")
    money = FeatureSpec("intraday_range_money", "price_5m", "money", "5m", "range")

    first = loader._load_cached_intraday_feature_panel(
        context, {volume.name: volume}, ["a"]
    )
    second = loader._load_cached_intraday_feature_panel(
        context, {volume.name: volume, money.name: money}, ["a"]
    )
    reads_before_third = (connect_count, len(executed_sql))
    third = loader._load_cached_intraday_feature_panel(
        context, {volume.name: volume, money.name: money}, ["a"]
    )

    assert queried_fields == [["volume"], ["money"]]
    assert (connect_count, len(executed_sql)) == reads_before_third
    expected_dates = list(pd.to_datetime(["2023-01-02", "2023-01-03"]))
    assert first["date"].tolist() == expected_dates
    assert first["code"].tolist() == ["a", "a"]
    assert first["intraday_sum_volume"].tolist() == [3.0, 3.0]
    for full_panel in (second, third):
        assert {"date", "code", "intraday_sum_volume", "intraday_range_money"} <= set(
            full_panel.columns
        )
        assert full_panel["date"].tolist() == expected_dates
        assert full_panel["code"].tolist() == ["a", "a"]
        assert full_panel["intraday_sum_volume"].tolist() == [3.0, 3.0]
        assert full_panel["intraday_range_money"].tolist() == [20.0, 0.0]
    pd.testing.assert_frame_equal(third, second)
    assert (
        len(
            list(
                (tmp_path / "shared-intraday-cache/intraday_features").glob("*.parquet")
            )
        )
        == 2
    )
    assert not (tmp_path / "cache/intraday_features").exists()


def test_requested_anchor_evidence_must_be_present(tmp_path: Path) -> None:
    import factor_mining.symbolic.quanta_alpha as realization

    panel_path = tmp_path / "panel.pkl"
    _panel().to_pickle(panel_path)
    with pytest.raises(
        QuantaAlphaEvidenceError, match="missing requested anchor evidence"
    ):
        realization._load_config_and_panel(
            {
                "symbolic_config": _config(),
                "panel_path": str(panel_path),
                "anchors": ["ExistingFactor_wind_micro"],
            },
            tmp_path / "input.json",
        )

    dates = pd.date_range("2023-01-02", periods=2, freq="D")
    daily = pd.DataFrame(
        [
            {
                "date": date,
                "stock_code": code,
                "close": 10.0 + day,
                "volume": 100.0,
                "factor": 1.0,
            }
            for day, date in enumerate(dates)
            for code in ("a", "b")
        ]
    )
    db_path = _write_duckdb(tmp_path / "market.duckdb", {"price_data_daily": daily})
    anchor_db = _write_duckdb(
        tmp_path / "anchors.duckdb",
        {
            "factor_values": pd.DataFrame(
                {
                    "date": [dates[0]],
                    "stock_code": ["a"],
                    "factor_name": ["OtherFactor"],
                    "factor_value": [1.0],
                }
            )
        },
    )
    analysis_cfg = _write_analysis_config(
        tmp_path / "analysis.json",
        db_path,
        start_date="2023-01-02",
        end_date="2023-01-03",
        code_list=["a", "b"],
        cache_dir=tmp_path / "cache",
    )
    # data_loader.py:733 validates missing_anchor_columns with ValueError before
    # quanta_alpha.py:550 require_anchor_evidence can execute.
    with pytest.raises(ValueError, match="missing requested anchor columns"):
        realization._load_config_and_panel(
            {
                "symbolic_config": _config(),
                "analysis_config": str(analysis_cfg),
                "anchors": ["ExistingFactor_wind_micro"],
                "anchor_db_path": str(anchor_db),
                "research_start": "2023-01-02",
                "research_end": "2023-01-03",
            },
            tmp_path / "input.json",
        )


def test_compiler_matches_ast_evaluator_on_same_daily_fixture(tmp_path: Path) -> None:
    config = _config()
    feature_space = build_feature_space(config)
    expression = _op("ts_mean", _feature("daily_close"), _window(2))
    candidate = SearchCandidate(
        expression=expression,
        train_metrics={},
        valid_metrics={},
        score=0.0,
        complexity=expression_complexity(expression),
    )
    factor_path = compile_factor_file(
        candidate,
        config,
        feature_space,
        tmp_path / "compiler_parity.py",
        factor_value_cache_dir=tmp_path / "factor_value_cache",
    )
    spec = importlib.util.spec_from_file_location(
        "compiler_parity_fixture", factor_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    factor_cls = module.CompilerParity
    assert factor_cls.FACTOR_VALUE_CACHE_DIR == "factor_value_cache"
    assert not Path(factor_cls.FACTOR_VALUE_CACHE_DIR).is_absolute()

    panel = _panel().loc[lambda frame: frame["date"].dt.year == 2023].copy()
    raw = panel[["date", "code"]].copy()
    raw["close"] = panel["daily_close"]
    raw["factor"] = 1.0
    expected = evaluate_expression(expression, panel).rename("factor")
    expected_frame = pd.DataFrame(
        {"date": panel["date"], "code": panel["code"], "factor": expected}
    ).pivot(index="date", columns="code", values="factor")

    factor = factor_cls(
        None,
        "compiler_parity",
        "2023-01-01",
        "2023-12-31",
        sorted(panel["code"].unique()),
        pit_enabled=False,
    )
    actual = factor.calculate_factor(raw)
    pd.testing.assert_frame_equal(actual, expected_frame, check_names=False)


def test_panel_contract_keeps_pit_and_intraday_features_point_in_time(
    tmp_path: Path,
) -> None:
    dates = pd.date_range("2023-01-02", periods=3, freq="D")
    daily = pd.DataFrame(
        {
            "date": dates,
            "stock_code": ["a"] * 3,
            "close": [10.0, 11.0, 13.0],
            "factor": [1.0, 1.0, 1.0],
        }
    )
    # factor_data is an upstream-materialized daily PIT snapshot: the value is
    # absent before its release date and present from release onward.
    pit = pd.DataFrame(
        {
            "date": dates,
            "stock_code": ["a"] * 3,
            "metric": [float("nan"), 7.0, 7.0],
        }
    )
    intraday = pd.DataFrame(
        [
            {
                "date": pd.Timestamp(f"{date.date()} {minute}"),
                "stock_code": "a",
                "close": value,
                "factor": 1.0,
            }
            for day_index, date in enumerate(dates)
            for minute, value in (
                ("09:35", 100.0 + day_index),
                ("14:55", 200.0 + day_index),
            )
        ]
    )
    db_path = _write_duckdb(
        tmp_path / "pit_intraday.duckdb",
        {
            "price_data_daily": daily,
            "factor_data": pit,
            "price_data_5m": intraday,
        },
    )
    analysis_cfg = _write_analysis_config(
        tmp_path / "analysis.json",
        db_path,
        start_date="2023-01-02",
        end_date="2023-01-04",
        code_list=["a"],
        cache_dir=tmp_path / "cache",
    )
    config = {
        **_config(),
        "features": {
            "daily_price_fields": ["close"],
            "factor_data_fields": ["metric"],
            "intraday_5m_fields": ["close"],
            "intraday_aggregators": ["last"],
        },
        "label": {"target_period": 1},
    }
    context = load_analysis_context(str(analysis_cfg))
    panel = build_training_panel(config, context)

    assert pd.isna(panel.loc[panel["date"] == dates[0], "fd_metric"]).all()
    assert panel.loc[panel["date"] == dates[1], "fd_metric"].item() == 7.0
    assert panel.loc[panel["date"] == dates[0], "intraday_last_close"].item() == 200.0
    assert panel.loc[panel["date"] == dates[1], "intraday_last_close"].item() == 201.0
    assert panel.loc[panel["date"] == dates[0], "daily_close"].item() == 10.0
    assert panel.loc[panel["date"] == dates[0], "label"].item() == pytest.approx(
        13.0 / 11.0 - 1.0
    )
    assert panel.attrs["label_targets"] == [{"name": "ret_2_2", "start": 2, "end": 2}]
    assert "label__ret_2_2" in panel.columns


def test_symbolic_universe_prefers_frozen_pool_snapshot(tmp_path: Path) -> None:
    import factor_mining.symbolic.data_loader as loader

    snapshot = tmp_path / "pool_snapshot.json"
    snapshot.write_text(
        json.dumps(
            {
                "pools": {
                    "wind_micro": {
                        "2023-01-02": ["a", "b"],
                        "2023-01-09": ["b", "c"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    context = AnalysisContext(
        config_path="fixture.json",
        raw_config={},
        database_config={},
        analysis_config={},
        pool_configs={"wind_micro": {}},
        runtime_config={
            "pool_snapshot_path": str(snapshot),
            "code_list": ["fixture-only"],
        },
    )

    assert loader.resolve_universe(context) == ["a", "b", "c"]


def test_future_label_availability_does_not_select_ast_rows(tmp_path: Path) -> None:
    import factor_mining.symbolic.data_loader as loader
    import factor_mining.symbolic.quanta_alpha as realization

    dates = pd.date_range("2023-01-02", periods=5, freq="D")
    daily = pd.DataFrame(
        [
            {
                "date": date,
                "stock_code": code,
                "close": 10.0 + day + stock,
                "volume": volume + day * (stock + 1),
                "factor": 1.0,
            }
            for day, date in enumerate(dates)
            for stock, (code, volume) in enumerate(
                (("a", 10.0), ("b", 30.0), ("c", 100.0))
            )
        ]
    )
    daily_after = daily.copy()
    # Tamper future close (missing label) AND future evaluated volume after dates[1].
    daily_after.loc[
        (daily_after["date"] == dates[2]) & (daily_after["stock_code"] == "b"),
        "close",
    ] = float("nan")
    future_mask = daily_after["date"] > dates[1]
    daily_after.loc[future_mask & (daily_after["stock_code"] == "a"), "volume"] = 1e6
    daily_after.loc[future_mask & (daily_after["stock_code"] == "b"), "volume"] = 0.0
    daily_after.loc[future_mask & (daily_after["stock_code"] == "c"), "volume"] = 5e5

    cutoff = str(dates[1].date())
    daily_truncated = daily.loc[daily["date"] <= dates[1]].copy()

    before_db = _write_duckdb(tmp_path / "before.duckdb", {"price_data_daily": daily})
    truncated_db = _write_duckdb(
        tmp_path / "truncated.duckdb", {"price_data_daily": daily_truncated}
    )
    after_db = _write_duckdb(tmp_path / "after.duckdb", {"price_data_daily": daily_after})
    before_cfg = _write_analysis_config(
        tmp_path / "before_analysis.json",
        before_db,
        start_date="2023-01-02",
        end_date="2023-01-06",
        code_list=["a", "b", "c"],
        cache_dir=None,
    )
    truncated_cfg = _write_analysis_config(
        tmp_path / "truncated_analysis.json",
        truncated_db,
        start_date="2023-01-02",
        end_date=cutoff,
        code_list=["a", "b", "c"],
        cache_dir=None,
    )
    after_cfg = _write_analysis_config(
        tmp_path / "after_analysis.json",
        after_db,
        start_date="2023-01-02",
        end_date="2023-01-06",
        code_list=["a", "b", "c"],
        cache_dir=None,
    )

    config = {**_config(), "label": {"target_period": 1}}
    _, before, _ = realization._load_config_and_panel(
        {
            "symbolic_config": config,
            "analysis_config": str(before_cfg),
            "research_start": "2023-01-02",
            "research_end": "2023-01-06",
        },
        tmp_path / "input.json",
    )
    _, truncated, _ = realization._load_config_and_panel(
        {
            "symbolic_config": config,
            "analysis_config": str(truncated_cfg),
            "research_start": "2023-01-02",
            "research_end": cutoff,
        },
        tmp_path / "input.json",
    )
    _, after, _ = realization._load_config_and_panel(
        {
            "symbolic_config": config,
            "analysis_config": str(after_cfg),
            "research_start": "2023-01-02",
            "research_end": "2023-01-06",
        },
        tmp_path / "input.json",
    )
    assert (
        before.loc[(before["date"] == dates[0]) & (before["code"] == "b"), "label"]
        .notna()
        .all()
    )
    assert (
        after.loc[(after["date"] == dates[0]) & (after["code"] == "b"), "label"]
        .isna()
        .all()
    )
    for expression in (
        _op("cs_demean", _feature("daily_volume")),
        _op("ts_mean", _feature("daily_volume"), _window(2)),
    ):

        def historical_values(panel):
            values = panel[["date", "code"]].copy()
            values["factor"] = evaluate_expression(expression, panel)
            return values.loc[values["date"] <= dates[1]].set_index(["date", "code"])[
                "factor"
            ]

        expected_hist = historical_values(before)
        truncated_hist = historical_values(truncated)
        tampered_hist = historical_values(after)
        pd.testing.assert_series_equal(expected_hist, truncated_hist)
        pd.testing.assert_series_equal(expected_hist, tampered_hist)
    assert len(after) == len(daily)
    # Default build_training_panel preserves missing-label rows for continuous TS;
    # explicit drop_missing_labels=True retains the legacy filtered view and separate cache.
    after_context = load_analysis_context(str(after_cfg))
    default_panel = loader.build_training_panel(config, after_context)
    assert len(default_panel) == len(after)
    assert (~default_panel["label_valid"]).any()
    legacy = loader.build_training_panel(config, after_context, drop_missing_labels=True)
    assert legacy["label"].notna().all()
    assert len(legacy) < len(after)
    after_context.runtime_config["cache_dir"] = str(tmp_path / "cache")
    assert loader._panel_cache_path(
        config, after_context, ["a", "b", "c"], []
    ) != loader._panel_cache_path(
        config, after_context, ["a", "b", "c"], [], drop_missing_labels=True
    )


def test_realize_proposals_and_sealed_returns_mask_continuous_panel(tmp_path: Path) -> None:
    """C3: realize_proposals & _write_sealed_returns support full continuous panels with in_pool/label_valid."""
    from utils.dynamic_stock_pool import date_level_pool_mask_for_long_df

    dates, codes = pd.bdate_range("2023-02-01", periods=20), ["a", "b", "c", "d"]
    pools = {str(dates[0].date()): codes, str(dates[4].date()): ["a", "c", "d"], str(dates[7].date()): codes}
    panel = pd.DataFrame([
        {"date": d, "code": c, "daily_close": 20.0 + di * (1.0 + 0.3 * ci + 0.15 * ((ci + 1) % 3)) + 0.02 * ((di + ci) % 3),
         "daily_volume": 100.0 + di * 5.0 + ci * 20.0 + 3.0 * ((di * ci) % 3), "label": (0.04 * (ci + 1) + 0.03 * ((ci + 1) % 3) - 0.005 * di) if di < 18 else float("nan"), "anchor__size": float(ci + 1) + 0.05 * di}
        for di, d in enumerate(dates) for ci, c in enumerate(codes)])
    panel["in_pool"], panel["label_valid"] = date_level_pool_mask_for_long_df(panel["date"], panel["code"], pools), panel["label"].notna()

    def write_case(case_dir: Path, df: pd.DataFrame) -> Path:
        case_dir.mkdir(parents=True, exist_ok=True); panel_path, assets = case_dir / "panel.pkl", _frozen_campaign_assets(case_dir); df.to_pickle(panel_path)
        snap = case_dir / "pool_snapshot.json"; snap.write_text(json.dumps({"pools": {"wind_micro": pools}}), encoding="utf-8"); sha = hashlib.sha256(snap.read_bytes()).hexdigest()
        for key in ("analysis_config", "production_analysis_config"):
            c = json.loads(Path(assets[key]).read_text(encoding="utf-8"))
            c["analysis_period"] = {"start_date": str(dates[0].date()), "end_date": str(dates[-1].date())}
            c["analysis_settings"].update({"factor_history_start_date": str(dates[0].date()), "pool_snapshot_sha256": sha}); Path(assets[key]).write_text(json.dumps(c), encoding="utf-8")
        payload = {**assets, "profile": "paper_v3_parity", "symbolic_config": _config(), "panel_path": str(panel_path), "anchors": ["size"],
                   "research_start": str(dates[0].date()), "research_end": str(dates[-1].date()),
                   "windows": {"train": {"start": str(dates[0].date()), "end": str(dates[13].date()), "sample_dates": 20}, "validation": {"start": str(dates[14].date()), "end": str(dates[-1].date()), "sample_dates": 20}},
                   "shadow_funnel": {"train_sample_dates": 3, "validation_sample_dates": 2}, "output_dir": str(case_dir / "compiled"),
                   "proposals": [_proposal("close_delta", _op("delta", _feature("daily_close"), _window(2))), _proposal("close_rank", _op("cs_rank", _feature("daily_close"))), _proposal("close_mean", _op("ts_mean", _feature("daily_close"), _window(2)))],
                   "zoo_expressions": [{"proposal_id": "zoo_vol", "expression": serialize_expression(_op("ts_mean", _feature("daily_volume"), _window(2)))}]}
        inp = case_dir / "input.json"; inp.write_text(json.dumps(payload), encoding="utf-8"); return inp

    res = realize_proposals(write_case(tmp_path / "base", panel), output_path=tmp_path / "base_res.json"); sealed = pd.read_parquet(res["sealed_returns"]["path"])
    assert list(sealed.columns) == ["date", "code", "label"] and len(sealed) == int((panel["in_pool"] & panel["label_valid"]).sum()) and date_level_pool_mask_for_long_df(sealed["date"], sealed["code"], pools).all()
    src_info = res["proposals"][0]["source"]; assert "apply_date_level_pool_filter_to_long_df" not in Path(src_info["path"]).read_text(encoding="utf-8")
    spec = importlib.util.spec_from_file_location(src_info["module_name"], src_info["path"]); mod = importlib.util.module_from_spec(spec); assert spec and spec.loader; spec.loader.exec_module(mod)
    cls_name = "".join(part.capitalize() for part in src_info["module_name"].split("_"))
    compiled_wide = getattr(mod, cls_name)(None, "qa_c3", str(dates[0].date()), str(dates[-1].date()), codes, monthly_stock_pools=pools, pit_enabled=False).calculate_factor(panel[["date", "code", "daily_close"]].rename(columns={"daily_close": "close"}).assign(factor=1.0))
    assert compiled_wide.loc[dates[4:7], "b"].isna().all()
    assert compiled_wide.loc[dates[7], "b"] == pytest.approx(float(panel.loc[(panel["date"] == dates[7]) & (panel["code"] == "b"), "daily_close"].item() - panel.loc[(panel["date"] == dates[5]) & (panel["code"] == "b"), "daily_close"].item()), abs=1e-12)
    tampered = panel.copy(); tampered.loc[~(tampered["in_pool"] & tampered["label_valid"]), ["label", "anchor__size"]] = 1e9
    res_tamp = realize_proposals(write_case(tmp_path / "tamp", tampered), output_path=tmp_path / "tamp_res.json")
    for sec in ("fast_metrics", "funnel_metrics"):
        for k in ("train_rank_ic", "validation_rank_ic", "sampled_marginal_rank_ic", "coverage", "variance"):
            assert res_tamp["proposals"][0][sec][k] == pytest.approx(res["proposals"][0][sec][k], abs=1e-12)
    bad_pool = panel.copy(); bad_pool["in_pool"] = True
    with pytest.raises(QuantaAlphaEvidenceError, match="mismatched pool"):
        realize_proposals(write_case(tmp_path / "bad", bad_pool), output_path=tmp_path / "bad_res.json")


def _adjacent_boundary_panel() -> tuple[pd.DataFrame, list[pd.Timestamp], list[pd.Timestamp]]:
    from utils.trading_calendar import TradingCalendar

    cal = TradingCalendar.from_pmc("2022-12-01", "2023-01-20")
    sessions = cal.sessions()
    train_dates = [
        d for d in sessions if pd.Timestamp("2022-12-05") <= d <= pd.Timestamp("2022-12-30")
    ]
    valid_dates = [
        d for d in sessions if pd.Timestamp("2023-01-03") <= d <= pd.Timestamp("2023-01-16")
    ]
    rows = []
    for di, d in enumerate(train_dates + valid_dates):
        for ci, code in enumerate(("a", "b", "c", "d")):
            rows.append(
                {
                    "date": d,
                    "code": code,
                    "label": float(ci - 1.5),
                    "daily_close": 10.0 + di + ci,
                    "daily_volume": 100.0 + di * (ci + 1) + (3 - ci) * 4,
                }
            )
    return pd.DataFrame(rows), train_dates, valid_dates


def _adjacent_realize_input(
    case_dir: Path,
    panel: pd.DataFrame,
    *,
    profile: str = "paper_v3_parity",
    train_start: str = "2022-12-05",
    train_end: str = "2022-12-30",
    valid_start: str = "2023-01-03",
    valid_end: str = "2023-01-16",
    embargo_days: int | None = None,
) -> Path:
    case_dir.mkdir(parents=True, exist_ok=True)
    panel_path = case_dir / "panel.pkl"
    panel.to_pickle(panel_path)
    assets = _frozen_campaign_assets(case_dir)
    for key in ("analysis_config", "production_analysis_config"):
        cfg = json.loads(Path(assets[key]).read_text(encoding="utf-8"))
        cfg["analysis_period"] = {"start_date": train_start, "end_date": valid_end}
        cfg["analysis_settings"]["factor_history_start_date"] = train_start
        Path(assets[key]).write_text(json.dumps(cfg), encoding="utf-8")
    payload = {
        **assets,
        "profile": profile,
        "symbolic_config": _config(),
        "panel_path": str(panel_path),
        "research_start": train_start,
        "research_end": valid_end,
        "windows": {
            "train": {"start": train_start, "end": train_end, "sample_dates": 5},
            "validation": {"start": valid_start, "end": valid_end, "sample_dates": 4},
        },
        "shadow_funnel": {"train_sample_dates": 3, "validation_sample_dates": 2},
        "proposals": [
            _proposal("close_rank", _op("cs_rank", _feature("daily_close"))),
            _proposal("close_z", _op("cs_zscore", _feature("daily_close"))),
            _proposal("close_mean", _op("ts_mean", _feature("daily_close"), _window(2))),
        ],
        "zoo_expressions": [
            {
                "proposal_id": "prior-volume-mean",
                "expression": serialize_expression(
                    _op("ts_mean", _feature("daily_volume"), _window(2))
                ),
            }
        ],
        "output_dir": str(case_dir / "compiled"),
    }
    if profile == "paper_v3_funnel":
        payload["top_k"] = 2
    if embargo_days is not None:
        payload["embargo_days"] = embargo_days
    input_path = case_dir / "input.json"
    input_path.write_text(json.dumps(payload), encoding="utf-8")
    return input_path


@pytest.mark.parametrize("profile", ["paper_v3_parity", "paper_v3_funnel"])
def test_realize_proposals_enforces_embargo_across_adjacent_boundary(
    tmp_path: Path, profile: str
) -> None:
    """C1 (I1): adjacent train_end/valid_start purges horizon=6 dates from both parity and funnel train."""
    panel, train_dates, _ = _adjacent_boundary_panel()
    base_res = realize_proposals(
        _adjacent_realize_input(tmp_path / "base", panel, profile=profile),
        tmp_path / "base_out.json",
    )
    assert base_res["split_metadata"]["effective_embargo_days"] == 6
    assert base_res["split_metadata"]["effective_train_end_date"] == "2022-12-22"
    assert base_res["split_metadata"]["train_end_auto_adjusted"] is True
    assert base_res["split_metadata"]["dropped_train_dates"] == 6
    assert base_res["windows"]["train"]["effective_end"] == "2022-12-22"
    assert base_res["windows"]["train"]["embargo_days"] == 6
    assert base_res["windows"]["train"]["purged_dates"] == 6
    expected_train_samples = len(train_dates) - 6 if profile == "paper_v3_parity" else 5
    assert base_res["windows"]["train"]["sample_dates"] == expected_train_samples

    purged_tampered = panel.copy()
    purged_mask = purged_tampered["date"].between(
        pd.Timestamp("2022-12-23"), pd.Timestamp("2022-12-30")
    )
    purged_tampered.loc[purged_mask, "label"] = -1e3 * purged_tampered.loc[purged_mask, "label"]
    tampered_res = realize_proposals(
        _adjacent_realize_input(tmp_path / "purged", purged_tampered, profile=profile),
        tmp_path / "purged_out.json",
    )
    for row_base, row_tamp in zip(base_res["proposals"], tampered_res["proposals"], strict=True):
        for sec in ("fast_metrics", "funnel_metrics"):
            assert row_tamp[sec]["train_rank_ic"] == pytest.approx(
                row_base[sec]["train_rank_ic"], abs=1e-12
            )
            assert row_tamp[sec]["frozen_direction"] == row_base[sec]["frozen_direction"]


@pytest.mark.parametrize(
    "tamper_mode",
    ["valid_label_extreme", "valid_label_partial_nan", "valid_feature_extreme_nan"],
)
def test_realize_proposals_prefix_invariance_under_validation_tampering(
    tmp_path: Path, tamper_mode: str
) -> None:
    """C2 (I1): tampering validation labels/features does not alter train split or train IC."""
    panel, _, valid_dates = _adjacent_boundary_panel()
    base_res = realize_proposals(
        _adjacent_realize_input(tmp_path / "base", panel),
        tmp_path / "base_out.json",
    )

    tampered = panel.copy()
    valid_mask = tampered["date"] >= pd.Timestamp("2023-01-03")
    half_valid = tampered["date"].isin(valid_dates[: len(valid_dates) // 2])
    code_rank = tampered["code"].map({"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0})
    if tamper_mode == "valid_label_extreme":
        tampered.loc[valid_mask, "label"] = 1e6 * code_rank[valid_mask]
    elif tamper_mode == "valid_label_partial_nan":
        tampered.loc[valid_mask, "label"] = 1e6 * code_rank[valid_mask]
        tampered.loc[half_valid, "label"] = float("nan")
    else:
        tampered.loc[valid_mask, "daily_close"] = 1e6 + code_rank[valid_mask]
        tampered.loc[valid_mask, "daily_volume"] = 1e6 * code_rank[valid_mask]
        tampered.loc[half_valid, "daily_close"] = float("nan")

    tamp_res = realize_proposals(
        _adjacent_realize_input(tmp_path / "tamp", tampered),
        tmp_path / "tamp_out.json",
    )
    assert tamp_res["windows"]["train"] == base_res["windows"]["train"]
    assert (
        tamp_res["split_metadata"]["effective_train_end_date"]
        == base_res["split_metadata"]["effective_train_end_date"]
    )
    assert (
        tamp_res["split_metadata"]["dropped_train_dates"]
        == base_res["split_metadata"]["dropped_train_dates"]
    )
    for row_base, row_tamp in zip(base_res["proposals"], tamp_res["proposals"], strict=True):
        for sec in ("fast_metrics", "funnel_metrics"):
            assert row_tamp[sec]["train_rank_ic"] == pytest.approx(
                row_base[sec]["train_rank_ic"], abs=1e-12
            )
            assert row_tamp[sec]["frozen_direction"] == row_base[sec]["frozen_direction"]


@pytest.mark.parametrize(
    "case,match",
    [
        ("short_train", "embargo"),
        ("zero_embargo", "max label horizon"),
        ("empty_valid", "validation"),
    ],
)
def test_realize_proposals_fails_closed_on_invalid_embargo_or_empty_split(
    tmp_path: Path, case: str, match: str
) -> None:
    """C3 (I1): insufficient window or sub-horizon embargo fails closed with ValueError."""
    panel, _, _ = _adjacent_boundary_panel()
    kwargs: dict = {}
    if case == "short_train":
        panel = panel[panel["date"] >= pd.Timestamp("2022-12-23")].copy()
        kwargs["train_start"] = "2022-12-23"
    elif case == "zero_embargo":
        kwargs["embargo_days"] = 0
    else:
        panel = panel.copy()
        panel.loc[panel["date"] >= pd.Timestamp("2023-01-03"), "label"] = float("nan")

    with pytest.raises(ValueError, match=match):
        realize_proposals(
            _adjacent_realize_input(tmp_path / case, panel, **kwargs),
            tmp_path / f"{case}_out.json",
        )


def test_realize_yaml_analysis_preserves_pit(tmp_path: Path) -> None:
    import yaml

    src, out = _write_input(tmp_path, profile="paper_v3_parity")
    payload = json.loads(src.read_text())
    analysis = Path(payload["analysis_config"])
    raw = json.loads(analysis.read_text())
    raw["pit_adjustment"] = {"enabled": False}
    analysis.write_text(json.dumps(raw))
    expected = realize_proposals(src, out)["proposals"]

    yaml_path = analysis.with_suffix(".yaml")
    yaml_path.write_text(yaml.safe_dump(raw))
    payload["analysis_config"] = str(yaml_path)
    src.write_text(json.dumps(payload))
    actual = realize_proposals(src, out)["proposals"]
    assert len(actual) == 3
    assert [r["eligible"] for r in actual] == [True] * 3
    assert [r["pit_guardrail"] for r in actual] == [
        r["pit_guardrail"] for r in expected
    ]


def test_quanta_alpha_max_research_date_override_and_default(tmp_path: Path) -> None:
    """NERE-3268: MAX_RESEARCH_DATE can be overridden via parameter, payload, or config while keeping 2023-12-31 default."""
    import factor_mining.symbolic.quanta_alpha as qa

    assert qa.MAX_RESEARCH_DATE == pd.Timestamp("2023-12-31")

    # Default rejects post-2023 dates.
    with pytest.raises(ValueError, match="2023-12-31"):
        qa._window(
            {"validation": {"start": "2024-01-02", "end": "2024-06-28"}},
            "validation",
            "2023-01-01",
            "2023-12-31",
        )

    # Parameter override, payload override, and config override with precedence param > payload > config > default.
    assert qa._resolve_max_research_date(
        payload={"max_research_date": "2024-06-30"},
        config={"max_research_date": "2024-03-31"},
        override="2025-12-31",
    ) == pd.Timestamp("2025-12-31")
    assert qa._resolve_max_research_date(
        payload={"max_research_date": "2024-06-30"},
        config={"max_research_date": "2024-03-31"},
    ) == pd.Timestamp("2024-06-30")
    assert qa._resolve_max_research_date(
        payload={},
        config={"max_research_date": "2024-03-31"},
    ) == pd.Timestamp("2024-03-31")
    # Unquoted YAML dates parse to datetime.date; must be accepted cleanly.
    from datetime import date as _date
    assert qa._resolve_max_research_date(
        config={"max_research_date": _date(2024, 9, 30)},
    ) == pd.Timestamp("2024-09-30")

    for bad_value in (True, "", "not-a-date", 20241231):
        with pytest.raises(ValueError, match="Invalid max_research_date"):
            qa._resolve_max_research_date(override=bad_value)  # type: ignore[arg-type]

    # End-to-end realize_proposals with 2024 data: fails on default, succeeds with payload/param/config override.
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    src, out = _write_input(base_dir, profile="paper_v3_parity")
    base_payload = json.loads(src.read_text(encoding="utf-8"))
    base_panel = pd.read_pickle(base_payload["panel_path"])
    shifted_panel = base_panel.copy()
    shifted_panel["date"] = pd.to_datetime(shifted_panel["date"]) + pd.DateOffset(years=1)
    shifted_path = tmp_path / "panel_2024.pkl"
    shifted_panel.to_pickle(shifted_path)

    # Shift analysis_config & production_analysis_config dates to match the 2019..2024 IS window.
    shifted_analysis = tmp_path / "analysis_2024.json"
    a_cfg = json.loads(Path(base_payload["analysis_config"]).read_text(encoding="utf-8"))
    a_cfg["analysis_period"] = {"start_date": "2019-01-01", "end_date": "2024-12-31"}
    a_cfg["analysis_settings"]["factor_history_start_date"] = "2019-01-01"
    shifted_analysis.write_text(json.dumps(a_cfg), encoding="utf-8")

    shifted_payload = {
        **base_payload,
        "panel_path": str(shifted_path),
        "analysis_config": str(shifted_analysis),
        "production_analysis_config": str(shifted_analysis),
        "research_start": "2019-01-01",
        "research_end": "2024-12-31",
        "windows": {
            "train": {"start": "2019-01-01", "end": "2023-12-31", "sample_dates": 2},
            "validation": {"start": "2024-01-01", "end": "2024-12-31", "sample_dates": 2},
        },
    }
    shifted_input = tmp_path / "input_2024.json"
    shifted_input.write_text(json.dumps(shifted_payload), encoding="utf-8")

    # 1. Default 2023-12-31 rejects 2024 validation window.
    with pytest.raises(ValueError, match="2023-12-31"):
        realize_proposals(shifted_input, tmp_path / "out_default.json")

    # 2. Explicit parameter override succeeds.
    res_param = realize_proposals(
        shifted_input, tmp_path / "out_param.json", max_research_date="2024-12-31"
    )
    assert res_param["windows"]["validation"]["end"] == "2024-12-31"
    assert len(res_param["proposals"]) == 3

    # 3. Payload config override succeeds without explicit parameter.
    payload_override_in = tmp_path / "input_2024_payload.json"
    payload_override_in.write_text(
        json.dumps({**shifted_payload, "max_research_date": "2024-12-31"}),
        encoding="utf-8",
    )
    res_payload = realize_proposals(payload_override_in, tmp_path / "out_payload.json")
    assert res_payload["windows"]["validation"]["end"] == "2024-12-31"

    # 4. Symbolic config override succeeds when payload omits max_research_date.
    cfg_override_in = tmp_path / "input_2024_cfg.json"
    cfg_override_in.write_text(
        json.dumps({
            **shifted_payload,
            "symbolic_config": {**(shifted_payload.get("symbolic_config") or _config()), "max_research_date": "2024-12-31"},
        }),
        encoding="utf-8",
    )
    res_cfg = realize_proposals(cfg_override_in, tmp_path / "out_cfg.json")
    assert res_cfg["windows"]["validation"]["end"] == "2024-12-31"


@pytest.mark.parametrize("raw_line", ["max_research_date: 2024-06-30", 'max_research_date: "2024-06-30"'])
def test_quanta_alpha_max_research_date_from_yaml_file(tmp_path: Path, raw_line: str) -> None:
    """NERE-3268 Gate1-R1 P1-3: mining YAML schema accepts and validates max_research_date from real YAML files."""
    from pydantic import ValidationError
    from factor_mining.symbolic import quanta_alpha as qa

    template = qa.REPO_ROOT / "config/factors/mining/dso_default.yaml"
    config = tmp_path / "research.yaml"
    config.write_text(
        template.read_text(encoding="utf-8") + f"\n{raw_line}\n",
        encoding="utf-8",
    )
    loaded = qa._load_symbolic_config({"config": config.name}, tmp_path / "input.json")
    assert qa._resolve_max_research_date(config=loaded) == pd.Timestamp("2024-06-30")

    # Invalid YAML values (null, int, malformed/nonexistent date) must still fail closed.
    for bad_line in (
        "max_research_date: null",
        "max_research_date: 20240630",
        "max_research_date: 2024-02-30",
        'max_research_date: "not-a-date"',
    ):
        bad_cfg = tmp_path / "bad_research.yaml"
        bad_cfg.write_text(
            template.read_text(encoding="utf-8") + f"\n{bad_line}\n",
            encoding="utf-8",
        )
        with pytest.raises(ValidationError):
            qa._load_symbolic_config({"config": bad_cfg.name}, tmp_path / "input.json")


@pytest.mark.parametrize("suffix", ["json", "yaml"])
def test_symbolic_analysis_rejects_numeric_results_path(tmp_path: Path, suffix: str) -> None:
    """NERE-3271 R1 P1-2: JSON and YAML symbolic analysis configs share results_database validation."""
    target = tmp_path / f"analysis.{suffix}"
    target.write_text(
        json.dumps({
            "database": {"duckdb_path": "market.duckdb"},
            "results_database": {"duckdb_path": 42},
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duckdb_path"):
        load_analysis_context(str(target))

