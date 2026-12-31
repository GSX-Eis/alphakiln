"""Shared synthetic fixtures and helpers for split causal fast-path gate test modules."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest

from slots import build_slot_from_config
from slots.cn_futures import build_cn_futures_slot
from slots.global_futures import build_global_futures_slot
from test_slot_futures import _populate
from test_slot_pit_replay_fast_path import _build_minute_declarative_slot
from tools.agent_harness import cli as harness_cli
from backtest_and_analysis.evaluation.causal_gate import (
    CAUSAL_GATE_SCHEMA_VERSION,
    validate_causal_gate_evidence,
    verify_factor_causality,
)
from tools.agent_harness.run_result import execution_result, read_execution_result, validate_execution_result_payload
from utils.bars.futures_roll import build_roll_schedule
from utils.factor_base import FactorBase
from utils.factor_core.slot_execution_mode import (
    IncrementalRollingSpec,
    fast_path_request_status,
    resolve_slot_execution_mode,
    slot_has_historical_revision,
)
from utils.slots import ExecutionProfile, ProviderConfig, load_slot_config
from utils.time_axis import BarSchedule
from utils.session_calendar import SessionCalendar

import duckdb

from typing import Any


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "declarative_crypto"
REPO_ROOT = Path(__file__).resolve().parents[1]


def _build_dense_declarative_slot(
    tmp_path: Path,
    *,
    days: tuple[str, str] = ("2026-01-05", "2026-01-06"),
    frequency: str = "60min",
    instruments: tuple[str, ...] = ("BTC-USD", "ETH-USD"),
    with_aux: bool = False,
) -> tuple[object, Path]:
    config = load_slot_config(EXAMPLE / "slot.yaml")
    cal = SessionCalendar(
        "crypto_utc",
        days[0],
        days[1],
        custom_sessions=config.calendar.options["custom_sessions"],
    )
    sched = BarSchedule(cal, frequency, view="ETH", bucket_strategy="segment_anchored")
    rows = []
    for inst_idx, inst in enumerate(instruments):
        step = 0
        for day in cal.sessions():
            slots = sched.for_session(day.strftime("%Y-%m-%d"))
            for ts in slots["start_utc"]:
                step += 1
                base = 100.0 + 15.0 * inst_idx + 0.4 * step + np.sin(step * 0.25)
                rows.append(
                    {
                        "time": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "instrument_id": inst,
                        "open": base,
                        "high": base + 1.0,
                        "low": base - 1.0,
                        "close": base + 0.2,
                        "volume": 50.0 + (step % 7) * 5.0,
                    }
                )
    data_dir = tmp_path / "slot_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(data_dir / "bars.csv", index=False)
    if with_aux:
        pd.read_csv(EXAMPLE / "funding.csv").to_csv(data_dir / "funding.csv", index=False)

    universe_opts = dict(config.universe.options)
    universe_opts["instruments"] = {
        inst: {
            "asset_class": "crypto",
            "currency": "USD",
            "lot_size": 1,
            "contract_multiplier": 1.0,
        }
        for inst in instruments
    }
    universe_opts["universes"] = {"spot": list(instruments)}
    bar_opts = {
        **config.bar_feed.options,
        "frequency": frequency,
        "timestamp_anchor": "bar_start",
        "column_mapping": {
            "time": "timestamp",
            "instrument_id": "instrument_id",
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "volume": "volume",
        },
        "paths": ["bars.csv"],
    }
    bar_opts.pop("instrument_id", None)
    aux_cfg = (
        config.aux_features
        if with_aux
        else ProviderConfig("none", {})
    )
    new_cfg = replace(
        config,
        calendar=replace(
            config.calendar,
            options={**config.calendar.options, "start": days[0], "end": days[1]},
        ),
        bar_feed=ProviderConfig("csv_files", bar_opts),
        universe=ProviderConfig("static", universe_opts),
        aux_features=aux_cfg,
        execution_profile=ExecutionProfile(
            "open", "close", 1, -1, "decimal", "endpoints_only", "cross_session"
        ),
    )
    slot_yaml = data_dir / "slot.json"
    slot_yaml.write_text(json.dumps(new_cfg.as_dict(), indent=2), encoding="utf-8")
    slot = build_slot_from_config(new_cfg, base_dir=data_dir)
    slot = replace(slot, slot_data_fingerprint="dense-fp-v1")
    return slot, slot_yaml


class _BfillLookaheadFactor(FactorBase):
    CAUSAL_VECTORIZED = True

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        ordered = data.sort_values(["instrument_id", "timestamp_utc"])
        vals = ordered.groupby("instrument_id", sort=False)["close"].transform(
            lambda s: s.bfill()
        )
        return ordered[["timestamp_utc", "instrument_id"]].assign(
            factor_value=vals.reindex(data.index)
        )


def _write_factor_module(path: Path, body: str) -> Path:
    path.write_text(
        "import numpy as np\nimport pandas as pd\nfrom utils.factor_base import FactorBase\n\n" + body,
        encoding="utf-8",
    )
    return path


def _run_cli_inprocess(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    *argv: str,
) -> subprocess.CompletedProcess[str]:
    monkeypatch.chdir(REPO_ROOT)
    capsys.readouterr()
    try:
        returncode = int(harness_cli.main(list(argv)))
    except SystemExit as exc:
        returncode = int(exc.code) if isinstance(exc.code, int) else 1
    captured = capsys.readouterr()
    return subprocess.CompletedProcess(
        ["tools.agent_harness.cli", *argv], returncode, captured.out, captured.err
    )


_US_5M_SESS_SPEC = {
    "timezone": "America/New_York",
    "weekdays": [0, 1, 2, 3, 4],
    "segments": [{"open": "09:30", "close": "09:50"}],
}


def _make_dyn_5m_gate_slot(work: Path, *, n_days: int = 1, const_factor: bool = False):
    from data_pipeline.loaders.market_bar_importer import import_market_bars
    from utils.market_db import init_market_db, load_market_db_profile_yaml

    work.mkdir(parents=True, exist_ok=True)
    db_path = work / "us_5m.duckdb"
    profile = replace(
        load_market_db_profile_yaml(REPO_ROOT / "config/markets/us_equity/database.yaml"),
        frequencies=("1d", "5min"), calendar_source="custom_sessions", calendar_id="us_5m_short", profile_hash="",
    )
    init_market_db(db_path, profile)
    start = "2026-03-02"
    end = str(pd.bdate_range(start, periods=n_days)[-1].date())
    cal = SessionCalendar("us_5m_short", start, end, custom_sessions=_US_5M_SESS_SPEC)
    sched = BarSchedule(cal, "5m", view="RTH", bucket_strategy="segment_anchored")
    pool = ["AAPL.XNAS", "MSFT.XNAS"]
    ts_list = [ts for d in cal.sessions() for ts in sched.for_session(d.strftime("%Y-%m-%d")).start_utc]
    mid = max(1, len(ts_list) // 2)
    rows = [
        {
            "timestamp_utc": ts, "instrument_id": sym, "frequency": "5min",
            "open": (100.0 + idx + j * 10.0) / (fv := 1.0 if (const_factor or idx < mid) else 2.0),
            "high": (101.0 + idx + j * 10.0) / fv, "low": (99.0 + idx + j * 10.0) / fv,
            "close": (100.0 + idx + j * 10.0) / fv, "volume": 100.0 * fv, "factor": fv,
            "source": "syn", "data_version": "v1",
        }
        for j, sym in enumerate(pool) for idx, ts in enumerate(ts_list)
    ]
    meta = pd.DataFrame([
        {
            "instrument_id": s, "exchange": "XNAS", "asset_class": "equity",
            "calendar_id": "us_5m_short", "rth_reference_calendar": "XNYS",
            "custom_sessions": json.dumps(_US_5M_SESS_SPEC),
            "timezone": "America/New_York", "price_adjustment": "split_dividend_factor",
        }
        for s in pool
    ])
    with duckdb.connect(str(db_path)) as conn:
        import_market_bars(conn, pd.DataFrame(rows), meta)
        conn.execute(
            "CREATE VIEW us_5m_bars AS SELECT instrument_id, timestamp_utc, open, high, low, close, volume, factor FROM market_bars_5min"
        )
    slot = build_slot_from_config(
        replace(
            load_slot_config(REPO_ROOT / "examples/declarative_crypto/slot.yaml"),
            schema_version=1, slot_id=f"us_5m_gate_{n_days}_{int(const_factor)}",
            calendar=ProviderConfig("custom_sessions", {
                "calendar_id": "us_5m_short", "start": start, "end": end, "custom_sessions": _US_5M_SESS_SPEC,
            }),
            bar_feed=ProviderConfig("duckdb_table", {
                "path": str(db_path), "table": "us_5m_bars", "frequency": "5m", "timestamp_anchor": "bar_start",
                "source_timezone": "America/New_York", "volume_mode": "interval", "data_version": "v1",
                "column_mapping": {"timestamp_utc": "timestamp", **{k: k for k in ("instrument_id", "open", "high", "low", "close", "volume")}},
            }),
            universe=ProviderConfig("static", {"instruments": {s: {"asset_class": "equity", "currency": "USD"} for s in pool}}),
            aux_features=ProviderConfig("none"), microstructure=ProviderConfig("open"),
            execution_profile=ExecutionProfile("close", "close", 0, 0, "decimal", "endpoints_only", "cross_session"),
            market_domain="us_equity",
        ),
        base_dir=work,
    )
    return slot, start, end, pool


_PIV = "data.pivot(index='date', columns='code', values='close').sort_index()"


def _vc(fac: FactorBase, **kw: Any):
    return verify_factor_causality(fac, n_truncations=2, n_pit_samples=4, seed=42, **kw)


def _setup_managed_gate(tmp_path: Path, n_dates: int = 10, n_stocks: int = 2):
    from market_db_samples import declare_market_db
    from utils.db_transactions import import_transaction
    dates, stocks = pd.bdate_range("2024-01-02", periods=n_dates), [f"00000{i + 1}.XSHE" for i in range(n_stocks)]
    db_path = tmp_path / "prices.duckdb"
    rows = [(d.date(), s, (10.0 + si + 0.3 * di) / (fv := 1.0 if di < n_dates // 2 else 2.0), 100.0 * fv, fv)
            for si, s in enumerate(stocks) for di, d in enumerate(dates)]
    with duckdb.connect(str(db_path)) as conn, import_transaction(conn):
        declare_market_db(conn, "cn_equity")
        conn.execute("CREATE TABLE price_data_daily "
                     "(date DATE, stock_code VARCHAR, close DOUBLE, volume DOUBLE, factor DOUBLE)")
        conn.executemany("INSERT INTO price_data_daily VALUES (?, ?, ?, ?, ?)", rows)
    return dates, stocks, db_path, tmp_path / "cache"


def _factor_src(
    calc_body: str = f"        return {_PIV}", *, imports: str = "", extra: str = "", cols: str = "['close']",
) -> str:
    head, body = (f"{imports}\n" if imports else ""), (f"    {extra}\n" if extra else "")
    return (f"{head}import pandas as pd\nfrom utils.factor_base import FactorBase\nclass F(FactorBase):\n"
            f"    CAUSAL_VECTORIZED = True\n{body}    def _get_raw_data_for_factor(self): "
            f"return self._fetch_raw_data({cols}, table_name='price_data')\n"
            f"    def calculate_factor(self, data):\n{calc_body}\n")


def _write_and_load_factor(path: Path, code: str) -> tuple[type[FactorBase], Any]:
    from backtest_and_analysis.factor_loader import FactorLoader
    path.write_text(code, encoding="utf-8")
    cls = FactorLoader.load_factor_class_from_file(str(path))[0]
    return cls, sys.modules[cls.__module__]


def _gate_call(cls: type[FactorBase] | tuple[Path, str], name: str, env: Any, *, end_i: int = -1,
               n_trunc: int = 2, seed: int = 42, use_cache: bool = True, chunk_size: int | None = None,
               close: bool = True, with_db: bool = True, stock_pool: list[str] | None = None, **kw: Any):
    dates, stocks, db_path, cache_dir = env
    if isinstance(cls, tuple):
        cls = _write_and_load_factor(*cls)[0]
    fac = cls(None, name, str(dates[0].date()), str(dates[end_i].date()), stock_pool=stock_pool or stocks,
              cache_dir=(None if cache_dir is None else str(cache_dir)), pit_enabled=kw.pop("pit_enabled", True),
              **({"duckdb_path": str(db_path)} if with_db else {}), **kw)
    try:
        return verify_factor_causality(fac, n_truncations=n_trunc, n_pit_samples=4, seed=seed,
                                       use_cache=use_cache, chunk_size=chunk_size), fac
    finally:
        if close:
            fac.close()


def _track_cold_gates(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    from backtest_and_analysis.evaluation import causal_gate as cg_mod
    # Planning snapshots also run on cache hits. Only cold attempts apply a window.
    runs, orig = [0], cg_mod._apply_gate_window

    def track(factor, window):
        runs[0] += 1
        return orig(factor, window)

    monkeypatch.setattr(cg_mod, "_apply_gate_window", track)
    return runs


def _reload_clean(pkg_dir: Path, *mod_names: str) -> None:
    import importlib, shutil
    shutil.rmtree(pkg_dir / "__pycache__", ignore_errors=True)
    importlib.invalidate_caches()
    for mod_name in mod_names:
        importlib.reload(sys.modules[mod_name])
