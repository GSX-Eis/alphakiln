from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

VectorBTBacktestRunner = importlib.import_module(
    "factor_synthesis.vectorbt_adapter.backtest_runner"
).VectorBTBacktestRunner


class _Orders:
    records_readable = pd.DataFrame(
        [
            {
                "Order Id": 1,
                "Column": ("AAA", "AAA"),
                "Timestamp": pd.Timestamp("2024-01-02"),
                "Size": 10.0,
                "Price": 10.0,
                "Fees": 0.2,
                "Side": "Buy",
            }
        ]
    )


class _Logs:
    records_readable = pd.DataFrame(
        [
            {
                "Result Status": "Filled",
                "Request Size": 100.0,
                "Position": 10.0,
                "Val Price": 10.0,
            },
            {
                "Result Status": "Rejected",
                "Request Size": 120.0,
                "Position": 10.0,
                "Val Price": 10.0,
            },
        ]
    )


class _Portfolio:
    orders = _Orders()
    logs = _Logs()

    def value(self) -> pd.Series:
        return pd.Series([100.0, 105.0], index=pd.to_datetime(["2024-01-02", "2024-01-03"]))

    def asset_value(self, group_by: bool = False) -> pd.DataFrame:
        assert group_by is False
        return pd.DataFrame(
            [[100.0], [105.0]],
            index=pd.to_datetime(["2024-01-02", "2024-01-03"]),
            columns=pd.MultiIndex.from_tuples([("AAA", "AAA")]),
        )


def test_vectorbt_runner_writes_portfolio_audit_artifacts(tmp_path: Path) -> None:
    runner = VectorBTBacktestRunner(
        {"top_k_strategy": {"top_k": 1, "slippage": 0.001, "enable_portfolio_audit": True}},
        diagnostics_output_dir=str(tmp_path),
        return_series_trial_id="trial/a",
    )
    targets = pd.DataFrame(
        [[100.0], [float("nan")]],
        index=pd.to_datetime(["2024-01-02", "2024-01-03"]),
        columns=["AAA"],
    )

    artifact = runner._write_portfolio_audit_artifacts(
        portfolio=_Portfolio(),
        target_values=targets,
    )

    assert runner.portfolio_audit_enabled is True
    assert artifact is not None
    manifest = json.loads(Path(artifact["manifest_path"]).read_text(encoding="utf-8"))
    orders = pd.read_csv(artifact["orders_path"])
    actual = pd.read_csv(artifact["actual_weights_path"])
    assert manifest["order_count"] == 1
    assert manifest["unfilled_order_count"] == 1
    assert manifest["unfilled_notional"] == 20.0
    assert orders.loc[0, "gross_notional"] == 100.0
    assert orders.loc[0, "modeled_price_impact"] == 0.1
    assert actual["actual_weight"].tolist() == [1.0, 1.0]


def test_portfolio_audit_disabled_by_default_even_with_dirs(tmp_path: Path) -> None:
    """CE-2 (A6): portfolio_audit stays OFF by default even when dirs/trial_id are provided."""
    runner = VectorBTBacktestRunner(
        {"top_k_strategy": {"top_k": 1, "slippage": 0.001}},
        diagnostics_output_dir=str(tmp_path),
        return_series_trial_id="trial/default_off",
    )
    targets = pd.DataFrame(
        [[100.0], [float("nan")]],
        index=pd.to_datetime(["2024-01-02", "2024-01-03"]),
        columns=["AAA"],
    )

    assert runner.portfolio_audit_enabled is False
    artifact = runner._write_portfolio_audit_artifacts(
        portfolio=_Portfolio(),
        target_values=targets,
    )
    assert artifact is None
    assert not (tmp_path / "portfolio_audit").exists()


@pytest.mark.parametrize("tz", [None, "UTC"])
def test_portfolio_audit_sparse_export_matches_dense_stack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tz: str | None
) -> None:
    """CE-3 (I5/I6): sparse NumPy export matches reference .stack() CSVs without calling .stack()."""
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    if tz is not None:
        dates = dates.tz_localize(tz)
    stocks = ["AAA", "BBB", "CCC", "DDD"]
    nav = pd.Series([100.0, 105.0, 110.0], index=dates)
    assets_df = pd.DataFrame(
        [
            [0.0, 1e-13, -20.0, float("nan")],
            [105.0, -1e-13, 0.0, 10.5],
            [0.0, 0.0, 0.0, float("nan")],
        ],
        index=dates,
        columns=pd.MultiIndex.from_tuples([(s, s) for s in stocks]),
    )
    targets_df = pd.DataFrame(
        [
            [100.0, float("nan"), 0.0, float("nan")],
            [float("nan"), -50.0, 1e-15, float("nan")],
            [0.0, 20.0, float("nan"), float("nan")],
        ],
        index=dates,
        columns=stocks,
    )
    targets_df.attrs["decision_portfolio_values"] = {
        dates[0]: 100.0,
        dates[1]: 105.0,
        dates[2]: 110.0,
    }

    sparse_orders_df = pd.DataFrame(
        [
            {
                "Order Id": 1,
                "Column": ("AAA", "AAA"),
                "Timestamp": dates[0],
                "Size": 10.0,
                "Price": 10.0,
                "Fees": 0.2,
                "Side": "Buy",
            },
            {
                "Order Id": 2,
                "Column": ("CCC", "CCC"),
                "Timestamp": dates[1],
                "Size": 2.0,
                "Price": 10.0,
                "Fees": 0.05,
                "Side": "Sell",
            },
        ]
    )
    sparse_logs_df = pd.DataFrame(
        [
            {
                "Result Status": "Filled",
                "Request Size": 100.0,
                "Position": 10.0,
                "Val Price": 10.0,
            },
            {
                "Result Status": "Rejected",
                "Request Size": 120.0,
                "Position": 10.0,
                "Val Price": 10.0,
            },
            {
                "Result Status": "Ignored",
                "Request Size": 50.0,
                "Position": 0.0,
                "Val Price": 10.0,
            },
        ]
    )

    class _SparseOrders:
        records_readable = sparse_orders_df

    class _SparseLogs:
        records_readable = sparse_logs_df

    class _SparsePortfolio:
        orders = _SparseOrders()
        logs = _SparseLogs()

        def value(self) -> pd.Series:
            return nav

        def asset_value(self, group_by: bool = False) -> pd.DataFrame:
            assert group_by is False
            return assets_df

    # Reference outputs using the exact legacy .stack(future_stack=True) semantics
    ref_req = targets_df.stack(future_stack=True).dropna().rename("target_value").reset_index()
    ref_req.columns = ["date", "stock_code", "target_value"]
    ref_req["date"] = pd.to_datetime(ref_req["date"])
    ref_req["portfolio_value"] = ref_req["date"].map(nav)
    ref_req["target_weight"] = ref_req["target_value"] / ref_req["portfolio_value"]
    dec_nav = ref_req["date"].map(targets_df.attrs["decision_portfolio_values"]).astype(float)
    ref_req["decision_portfolio_value"] = dec_nav
    ref_req["decision_target_weight"] = ref_req["target_value"] / dec_nav.where(
        np.isfinite(dec_nav) & dec_nav.gt(0)
    )

    ref_assets = assets_df.copy()
    ref_assets.index = pd.to_datetime(ref_assets.index)
    ref_assets.columns = [str(c[-1] if isinstance(c, tuple) else c) for c in ref_assets.columns]
    ref_actual = ref_assets.div(nav.reindex(ref_assets.index), axis=0)
    ref_actual.index.name = "date"
    ref_actual = ref_actual.stack(future_stack=True).dropna().rename("actual_weight").reset_index()
    ref_actual.columns = ["date", "stock_code", "actual_weight"]
    ref_actual = ref_actual[ref_actual["actual_weight"].abs() > 1e-12]

    slippage = 0.001
    ref_orders = sparse_orders_df.copy()
    ref_orders["stock_code"] = ref_orders["Column"].map(
        lambda column: str(column[-1] if isinstance(column, tuple) else column)
    )
    ref_orders["gross_notional"] = (
        pd.to_numeric(ref_orders["Size"], errors="coerce")
        * pd.to_numeric(ref_orders["Price"], errors="coerce")
    ).abs()
    ref_orders["modeled_price_impact"] = ref_orders["gross_notional"] * slippage
    ref_logs = sparse_logs_df[sparse_logs_df["Result Status"].isin(["Filled", "Rejected"])].copy()
    ref_rejected = ref_logs[ref_logs["Result Status"] == "Rejected"].copy()
    ref_rejected["unfilled_notional"] = (
        pd.to_numeric(ref_rejected["Request Size"], errors="coerce")
        - (
            pd.to_numeric(ref_rejected["Position"], errors="coerce")
            * pd.to_numeric(ref_rejected["Val Price"], errors="coerce")
        )
    ).abs()

    # Guard against accidental .stack() calls inside write_portfolio_audit_artifacts
    def _forbid_stack(*args, **kwargs):
        raise AssertionError("DataFrame.stack() must not be called during sparse audit export")

    monkeypatch.setattr(pd.DataFrame, "stack", _forbid_stack)
    runner = VectorBTBacktestRunner(
        {"top_k_strategy": {"top_k": 2, "slippage": slippage}},
        diagnostics_output_dir=str(tmp_path),
        return_series_trial_id="sparse_check",
        portfolio_audit_enabled=True,
    )
    artifact = runner._write_portfolio_audit_artifacts(
        portfolio=_SparsePortfolio(),
        target_values=targets_df,
    )

    assert artifact is not None
    assert Path(artifact["target_instructions_path"]).read_text(encoding="utf-8") == ref_req.to_csv(index=False)
    assert Path(artifact["actual_weights_path"]).read_text(encoding="utf-8") == ref_actual.to_csv(index=False)
    assert Path(artifact["orders_path"]).read_text(encoding="utf-8") == ref_orders.to_csv(index=False)
    assert Path(artifact["execution_logs_path"]).read_text(encoding="utf-8") == ref_logs.to_csv(index=False)
    # Verify negative short weight (-0.2) is kept and <= 1e-12 residual (1e-15) is filtered
    got_actual = pd.read_csv(artifact["actual_weights_path"])
    assert pytest.approx(-0.2) == got_actual.loc[got_actual["stock_code"] == "CCC", "actual_weight"].iloc[0]
    assert "BBB" not in got_actual["stock_code"].tolist()

    audit_dir = tmp_path / "portfolio_audit"
    expected_manifest = {
        "schema_version": "1.0",
        "target_semantics": "daily target-value instructions; NaN means hold",
        "actual_weight_semantics": "close-valued realized asset weight",
        "order_count": int(len(ref_orders)),
        "execution_log_count": int(len(ref_logs)),
        "unfilled_order_count": int(len(ref_rejected)),
        "unfilled_notional": float(ref_rejected["unfilled_notional"].sum()),
        "execution_status_counts": {"Filled": 1, "Rejected": 1},
        "blocked_exit_events": 0,
        "slippage_rate": slippage,
        "target_instructions_path": str(audit_dir / "sparse_check.target_instructions.csv"),
        "actual_weights_path": str(audit_dir / "sparse_check.actual_weights.csv"),
        "orders_path": str(audit_dir / "sparse_check.orders.csv"),
        "execution_logs_path": str(audit_dir / "sparse_check.execution_logs.csv"),
        "mvo_diagnostics_path": str(audit_dir / "sparse_check.mvo_diagnostics.json"),
        "decision_target_weight_semantics": (
            "target_value divided by the planner's pre-order NAV at execution prices"
        ),
        "decision_price_field": "close",
        "data_refs": {},
    }
    manifest_disk = json.loads(Path(artifact["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest_disk == expected_manifest


@pytest.mark.parametrize("loss,n", [(-1.2, 1), (-1., 2), (-1.2, 5), (1e12, 2)])
def test_active_metrics_undefined_compounding(loss, n):
    from factor_synthesis.vectorbt_adapter.benchmark_suite import _active_metrics

    active = pd.Series([loss] + [0.] * (n - 1))
    result = _active_metrics(active, active * 0., "baseline", periods_per_year=252)
    assert result["annual_active_return"] is None
    assert result["information_ratio"] is None
    if n > 1:
        assert result["tracking_error"] == pytest.approx(active.std() * np.sqrt(252))
    json.dumps(result, allow_nan=False)


def test_active_metrics_positive_compounding():
    from factor_synthesis.vectorbt_adapter.benchmark_suite import _active_metrics

    result = _active_metrics(pd.Series([0.1, -0.2]), pd.Series([0., 0.]), "baseline", periods_per_year=2.)
    assert result["annual_active_return"] == pytest.approx(-0.12)
    assert result["tracking_error"] == pytest.approx(0.3)
    assert result["information_ratio"] == pytest.approx(-0.4)
