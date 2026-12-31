"""Minimal picklable worker fixtures for spawn multiprocessing tests (avoids pytest/calendar import overhead)."""
from __future__ import annotations

import json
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


class SyntheticBar1dRatioFactor(FactorBase):
    """Top-level picklable 1d dynamic_pit Bar factor (bar_output=True, I7 scale-invariant)."""

    CAUSAL_VECTORIZED = True

    def __init__(self, *args: Any, window: int = 2, weight: float = 1.0, **kwargs: Any) -> None:
        self.window = int(window)
        self.weight = float(weight)
        super().__init__(*args, **kwargs)

    def _get_cache_inputs(self) -> dict[str, Any]:
        return {"window": self.window, "weight": self.weight}

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        wide = data.pivot(index="timestamp_utc", columns="instrument_id", values="close").sort_index()
        return (wide / wide.rolling(self.window, min_periods=1).mean() - 1.0) * self.weight


class SyntheticBar1dLookaheadFactor(FactorBase):
    """Intentional shift(-1) look-ahead 1d Bar factor for I1 causal gate rejection tests."""

    CAUSAL_VECTORIZED = True

    def _get_cache_inputs(self) -> dict[str, Any]:
        return {"lookahead": True}

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        wide = data.pivot(index="timestamp_utc", columns="instrument_id", values="close").sort_index()
        return wide.shift(-1) / wide - 1.0


class SyntheticTwoStage5MinFactor(FactorBase):
    """Top-level 5min->1d two-stage Bar factor for shared chunk-outer fast-path tests."""

    CAUSAL_VECTORIZED = True

    def __init__(
        self, *args: Any, chunk_sessions: int = 3, window_days: int = 2, weight: float = 1.0, **kwargs: Any,
    ) -> None:
        self.chunk_sessions = int(chunk_sessions)
        self.window_days = int(window_days)
        self.weight = float(weight)
        super().__init__(*args, **kwargs)

    def _get_cache_inputs(self) -> dict[str, Any]:
        return {"chunk_sessions": self.chunk_sessions, "window_days": self.window_days, "weight": self.weight}

    def reduce_intraday_session(self, bar_chunk: pd.DataFrame) -> pd.DataFrame:
        obs = bar_chunk.loc[bar_chunk["observed"]]
        if obs.empty:
            return pd.DataFrame({
                "session_id": pd.Series(dtype=str),
                "instrument_id": pd.Series(dtype=str),
                "intra_ret": pd.Series(dtype=float),
            })
        grp = obs.groupby(["session_id", "instrument_id"], sort=False)
        return (grp["close"].last() / grp["open"].first() - 1.0).rename("intra_ret").reset_index()

    def calculate_daily_from_reduced(self, daily_panel: pd.DataFrame) -> pd.DataFrame:
        ordered = daily_panel.sort_values(["instrument_id", "timestamp_utc"], kind="mergesort")
        rolled = ordered.groupby("instrument_id", sort=False)["intra_ret"].transform(
            lambda s: s.rolling(self.window_days, min_periods=1).sum()
        )
        return ordered[["timestamp_utc", "instrument_id"]].assign(factor_value=rolled.to_numpy() * self.weight)


_SPAWN_TRACE_STATE: dict[str, Any] = {"installed": False, "active_fid": None, "records": {}}
_SPAWN_SLOTS: dict[tuple[int, str], Any] = {}


def _ensure_spawn_stage_trace() -> None:
    if _SPAWN_TRACE_STATE["installed"]:
        return
    import backtest_and_analysis._local_mp_worker as wmod
    from utils.factor_core import bar_bridge

    orig_fetch = bar_bridge._fetch_market_bars
    orig_stage = wmod.stage_factor_values_attempt

    def _counted_fetch(self: Any) -> pd.DataFrame:
        fid = _SPAWN_TRACE_STATE["active_fid"]
        if fid is not None:
            rec = _SPAWN_TRACE_STATE["records"].setdefault(fid, {"stage_fetch_calls": 0, "grid_alive_in_stage": False})
            rec["stage_fetch_calls"] += 1
        return orig_fetch(self)

    def _traced_stage(fac: Any, *args: Any, **kwargs: Any) -> Any:
        fid = str(kwargs.get("factor_id") or getattr(fac, "factor_name", ""))
        rec = _SPAWN_TRACE_STATE["records"].setdefault(fid, {"stage_fetch_calls": 0, "grid_alive_in_stage": False})
        rec["grid_alive_in_stage"] = getattr(fac, "market_bar_grid", None) is not None
        prev = _SPAWN_TRACE_STATE["active_fid"]
        _SPAWN_TRACE_STATE["active_fid"] = fid
        try:
            return orig_stage(fac, *args, **kwargs)
        finally:
            _SPAWN_TRACE_STATE["active_fid"] = prev

    bar_bridge._fetch_market_bars = _counted_fetch
    wmod.stage_factor_values_attempt = _traced_stage
    _SPAWN_TRACE_STATE["installed"] = True


def bar_1d_dynamic_pit_factory(task: Any, db_conn: Any) -> FactorBase:
    """Picklable factory for F1-1: 1d dynamic_pit Bar factor with optional per-factor spawn trace."""
    from slots.cn_equity_bars import build_cn_equity_bars

    p = task.payload
    in_child = os.getpid() != p.get("parent_pid")
    if in_child and p.get("trace_dir"):
        _ensure_spawn_stage_trace()
    slot_key = (id(db_conn), "1d")
    slot = _SPAWN_SLOTS.get(slot_key) if in_child else None
    if slot is None:
        slot = build_cn_equity_bars(db_conn, frequency="1d")
        if in_child:
            _SPAWN_SLOTS[slot_key] = slot
    extra: dict[str, Any] = {}
    if p.get("stock_pools_by_period") is not None:
        extra.update(
            use_dynamic_pool=True,
            stock_pools_by_period=p["stock_pools_by_period"],
            dynamic_pool_mode=p.get("dynamic_pool_mode", "both"),
        )
    fac = SyntheticBar1dRatioFactor(
        None,
        task.factor_id,
        p["start_date"],
        p["end_date"],
        stock_pool=p["stocks"],
        slot=slot,
        data_frequency="1d",
        analysis_mode="cross_sectional",
        cache_dir=p["cache_dir"],
        window=p.get("window", 2),
        weight=p.get("weight", 1.0),
        **extra,
    )
    trace_dir = p.get("trace_dir")
    if trace_dir is not None and in_child:
        orig_close = fac.close
        fid = task.factor_id

        def _traced_close() -> None:
            rec = _SPAWN_TRACE_STATE["records"].get(fid, {"stage_fetch_calls": 0, "grid_alive_in_stage": False})
            payload = {
                "factor_id": fid,
                "pid": os.getpid(),
                "stage_fetch_calls": rec["stage_fetch_calls"],
                "grid_alive_in_stage": rec["grid_alive_in_stage"],
                "grid_after_batch_is_none": getattr(fac, "market_bar_grid", None) is None,
                "bars_after_batch_is_none": getattr(fac, "market_bars", None) is None,
            }
            (Path(trace_dir) / f"{fid}.json").write_text(json.dumps(payload), encoding="utf-8")
            orig_close()

        fac.close = _traced_close  # type: ignore[method-assign]
    return fac


def spawn_resource_probe_factory(task: Any, db_conn: Any) -> FactorBase:
    """Picklable factory recording live BLAS/OpenMP threadpool counts in spawn workers."""
    import numpy as np
    from threadpoolctl import threadpool_info

    p = task.payload
    pools = threadpool_info()
    blas_threads = [int(pool["num_threads"]) for pool in pools if pool.get("user_api") == "blas"]
    openmp_threads = [int(pool["num_threads"]) for pool in pools if pool.get("user_api") == "openmp"]
    info = {
        "factor_id": task.factor_id,
        "pid": os.getpid(),
        "blas": blas_threads,
        "openmp": openmp_threads,
        "allocated": False,
    }
    trace_path = Path(p["trace_dir"]) / f"{task.factor_id}.json"
    trace_path.write_text(json.dumps(info), encoding="utf-8")
    alloc_mb = int(p.get("alloc_mb", 0))
    if alloc_mb > 0:
        buf = np.full(alloc_mb * 1024 * 1024, 1, dtype=np.uint8)
        info["allocated"] = bool(buf.nbytes >= alloc_mb * 1024 * 1024)
        trace_path.write_text(json.dumps(info), encoding="utf-8")
        if p.get("probe_only"):
            raise ValueError("probe complete")
    return spawn_factor_factory(task, db_conn)
