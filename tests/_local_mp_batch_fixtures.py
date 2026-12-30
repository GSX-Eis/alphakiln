"""Minimal picklable worker fixtures for spawn multiprocessing tests (avoids pytest/calendar import overhead)."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd

from utils.factor_base import FactorBase


class SyntheticScaleFactor(FactorBase):
    """Top-level picklable daily factor for spawn multiprocessing tests."""

    CAUSAL_VECTORIZED = True

    def __init__(self, *args: Any, window: int = 2, scale: float = 1.0, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.window = int(window)
        self.scale = float(scale)

    def _get_cache_inputs(self) -> dict[str, Any]:
        return {"window": self.window, "scale": self.scale}

    def _get_raw_data_for_factor(self) -> pd.DataFrame:
        return self._fetch_raw_data(["close", "volume", "factor"], table_name="price_data_daily")

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        piv = data.pivot(index="date", columns="code", values="close").sort_index()
        return self.scale * (piv / piv.rolling(self.window, min_periods=1).mean() - 1.0)


def spawn_factor_factory(task: Any, db_conn: Any) -> FactorBase:
    p = task.payload
    fac = SyntheticScaleFactor(
        db_conn,
        task.factor_id,
        p["start_date"],
        p["end_date"],
        stock_pool=p["stocks"],
        pit_enabled=True,
        slot_execution_mode=p.get("slot_execution_mode", "auto"),
        cache_dir=p["cache_dir"],
        window=p["window"],
        scale=p["scale"],
    )
    if p.get("preverified"):
        fac._causal_gate_passed = True
    return fac


def preverified_batch_fn(factors: list[Any], **kwargs: Any) -> SimpleNamespace:
    for fac in factors:
        fac._causal_gate_passed = True
    return SimpleNamespace(results=[SimpleNamespace(ok=True, causal_passed=True) for _ in factors])


def injected_verify_batch(factors: list[Any], **kwargs: Any) -> SimpleNamespace:
    from backtest_and_analysis.evaluation.causal_gate import verify_factor_causality

    return SimpleNamespace(results=[verify_factor_causality(f, **kwargs) for f in factors])


def crash_once_factor_factory(task: Any, db_conn: Any) -> FactorBase:
    marker = Path(task.payload["crash_marker"])
    if task.payload.get("crash_first") and not marker.exists():
        marker.write_text("crashed-once", encoding="utf-8")
        os._exit(9)
    if task.payload.get("crash_always"):
        os._exit(9)
    return spawn_factor_factory(task, db_conn)


def abort_during_attempt_write(task: Any, conn: Any) -> FactorBase:
    from utils.market_factor import attempt_publisher as ap

    marker = Path(task.payload["marker"])
    if not marker.exists():
        original = ap.pq.write_table

        def interrupted(table: Any, path: Any, *args: Any, **kwargs: Any) -> Any:
            if Path(path).name.startswith(".values.parquet."):
                Path(path).write_bytes(b"incomplete")
                marker.touch()
                os._exit(9)
            return original(table, path, *args, **kwargs)

        ap.pq.write_table = interrupted
    return spawn_factor_factory(task, conn)
