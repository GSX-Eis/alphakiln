"""Independent multi-capital batch backtest orchestrator (no linear equity scaling)."""
from __future__ import annotations

import argparse, json, math, re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from tools.agent_harness import runner as harness_runner
from tools.agent_harness.handlers import backtest as backtest_handler
from utils.contracts.execution_record import (
    ExecutionRecordError,
    RetiredExecutionRecordError,
    read_execution_record,
)
from utils.slots.contracts import REJECT_BELOW_MIN_NOTIONAL

DEFAULT_CAPITAL_TIERS: tuple[float, ...] = (1000.0, 2000.0, 10000.0, 20000.0)
_SAFE_PREFIX_RE, _DIAG_FILENAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$"), "diagnostics.json"


@dataclass(frozen=True)
class CapitalTierResult:
    initial_capital: float; ok: bool; exit_code: int; run_id: str
    execution_record_path: str | None; backend: str | None; annual_trading_days: float | None
    sharpe: float | None; returns: float | None; drawdown: float | None; turnover: float | None
    fill_count: int | None; min_notional_rejected_count: int | None; error: str | None = None
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CapitalBatchResult:
    bundle: str; backend: str | None; capitals: tuple[float, ...]; tiers: tuple[CapitalTierResult, ...]
    @property
    def all_ok(self) -> bool: return all(t.ok for t in self.tiers)
    @property
    def summary_table(self) -> tuple[dict[str, Any], ...]: return tuple(t.to_dict() for t in self.tiers)
    def to_dataframe(self) -> pd.DataFrame: return pd.DataFrame(list(self.summary_table))
    def to_dict(self) -> dict[str, Any]:
        return {"bundle": self.bundle, "backend": self.backend, "capitals": list(self.capitals), "all_ok": self.all_ok, "summary_table": list(self.summary_table)}


def _read_json_map(path: Path) -> Mapping[str, Any] | None:
    if path.is_symlink() or not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return raw if isinstance(raw, Mapping) else None

def _extract_min_notional_rejects(metrics: Mapping[str, Any], record_path: Path | None) -> int | None:
    for src in (metrics.get("diagnostics"), _read_json_map(record_path.parent / _DIAG_FILENAME) if record_path else None):
        if not isinstance(src, Mapping):
            continue
        for key in ("min_notional_rejected_events", "min_notional_rejected_count", "below_min_notional_events"):
            if not isinstance(val := src.get(key), bool) and isinstance(val, int) and val >= 0:
                return val
        if isinstance(rej := src.get("rejected_orders"), list):
            return sum(1 for item in rej if isinstance(item, Mapping) and item.get("reason") == REJECT_BELOW_MIN_NOTIONAL)
    return None

def run_capital_batch(
    *, bundle: str | Path, output_root: str | Path, capitals: Sequence[float] = DEFAULT_CAPITAL_TIERS,
    backend: str | None = None, config: str | Path = "", slot: str = "", market_db: str | None = None,
    start_date: str | None = None, end_date: str | None = None, weight_tolerance: float | None = None,
    timeout_sec: float | None = None, env_root: str | None = None, execution_dir: str | Path = "",
    strategy_ref: str | None = None, strategy_params: str | None = None, run_id_prefix: str = "cap",
    backtest_runner: Callable[[argparse.Namespace], harness_runner.HarnessResult] | None = None,
) -> CapitalBatchResult:
    """Execute one independent backtest per capital tier and return a structured comparison table."""
    if not (cap_items := list(capitals)):
        raise ValueError("capitals must be a non-empty sequence of positive finite numbers")
    valid_capitals, seen = [], set()
    for raw in cap_items:
        if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, float, np.integer, np.floating)) or not math.isfinite(float(raw)) or float(raw) <= 0.0:
            raise ValueError(f"capital must be a positive finite number, got {raw!r}")
        if (val := float(raw)) in seen:
            raise ValueError(f"duplicate capital tier: {val}")
        seen.add(val)
        valid_capitals.append(val)
    if not isinstance(run_id_prefix, str) or not _SAFE_PREFIX_RE.fullmatch(run_id_prefix):
        raise ValueError(f"run_id_prefix must match {_SAFE_PREFIX_RE.pattern}, got {run_id_prefix!r}")
    runner_fn = backtest_handler._handle_backtest if backtest_runner is None else backtest_runner
    exec_root, tiers = (Path(execution_dir) if str(execution_dir) else None), []
    for idx, cap in enumerate(valid_capitals):
        tier_run_id = f"{run_id_prefix}_{idx}_{int(cap) if cap.is_integer() else f'{cap:g}'.replace('.', 'p')}"
        tier_args = argparse.Namespace(
            bundle=str(bundle), backend=backend, config=str(config), slot=slot, market_db=market_db,
            start_date=start_date, end_date=end_date, initial_capital=cap, book=cap, weight_tolerance=weight_tolerance,
            timeout_sec=timeout_sec, env_root=env_root, execution_dir=str(exec_root / tier_run_id) if exec_root else "",
            output_root=str(output_root), run_id=tier_run_id, json_out="", dry_run=False,
            strategy_ref=strategy_ref, strategy_params=strategy_params,
        )
        res = runner_fn(tier_args)
        metrics = res.metrics if isinstance(res.metrics, Mapping) else {}
        rm = metrics.get("record_metrics") if isinstance(metrics.get("record_metrics"), Mapping) else {}
        rec_path = next((Path(a["path"]) for a in res.artifacts if a.get("artifact_type") == "execution_record" and isinstance(a.get("path"), str)), None)
        fill_count: int | None = None
        rec_err: str | None = None
        if rec_path is not None:
            try:
                fill_count = int(read_execution_record(rec_path).fills.num_rows)
            except RetiredExecutionRecordError:
                raise
            except (ExecutionRecordError, OSError) as exc:
                rec_err = f"invalid execution record: {exc}"
        meta = _read_json_map(rec_path.parent / "run_meta.json") if rec_path else None
        ann_days = next((float(v) for v in (rm.get("annual_trading_days"), meta.get("periods_per_year") if meta else None) if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))), None)
        tier_ok = bool(res.ok) and rec_err is None
        tier_exit_code = int(res.exit_code) if (tier_ok or int(res.exit_code) != 0) else 1
        err_msg = (
            None if tier_ok else
            str(((res.error if isinstance(res.error, Mapping) else None) or {}).get("message") or res.reason or "backtest failed") if not res.ok else rec_err
        )
        tiers.append(CapitalTierResult(
            cap, tier_ok, tier_exit_code, tier_run_id, str(rec_path) if rec_path else None, res.backend, ann_days,
            rm.get("sharpe"), rm.get("returns"), rm.get("drawdown"), rm.get("turnover"), fill_count, _extract_min_notional_rejects(metrics, rec_path), err_msg,
        ))
    return CapitalBatchResult(str(bundle), backend, tuple(valid_capitals), tuple(tiers))


__all__ = ["CapitalBatchResult", "CapitalTierResult", "DEFAULT_CAPITAL_TIERS", "run_capital_batch"]
