"""Run offline demos or evaluate trusted factors against local market data."""
import argparse
from contextlib import ExitStack, contextmanager, redirect_stdout
import ctypes
from importlib import metadata
from importlib.util import find_spec
from collections.abc import Sequence
import json
import logging
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any

from utils.local_outputs import check_output_directory


INSTALL = "python3 -m pip install '.{extra}' (from a local checkout) or python3 -m pip install 'alphakiln{extra}'"
NEXT_ACTIONS = {
    "single-factor-analysis": "Inspect ic_observations and the evaluation CSVs.",
    "daily-demo": "Try single-factor-analysis with a local CSV and a trusted factor.",
    "bar-demo": "Pass metrics.results_db.path to read-bar-evaluations --results-db.",
    "import-demo": "Inspect db_path, frequencies, and quality_counts in output_dir.",
    "mining-demo": "Inspect compiled_factor_path and causal_gate, or evaluate it with single-factor-analysis.",
    "backtest-demo": "Inspect equity_curve.csv, positions.csv, and summary.json in output_dir.",
    "time-series-analysis": "Inspect calibration_status and diagnostics before drawing conclusions.",
    "read-bar-evaluations": "Use dashboard --results-db to inspect the results interactively.",
    "factor-synthesis-demo": "Inspect scores.csv and summary.json in output_dir.",
    "dashboard": "Open the local dashboard URL printed on stderr.",
}


class CommandError(Exception):
    def __init__(self, code: str, message: str, fix: str, exit_code: int = 2):
        super().__init__(message)
        self.code, self.fix, self.exit_code = code, fix, exit_code


class JsonArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise CommandError("invalid_arguments", message, f"Run {self.prog} --help.")


def _readable_file(path: Path) -> Path:
    path = path.expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Input file does not exist or is not a regular file: {path}")
    with path.open("rb"):
        pass
    return path.resolve()


def _require_extra(extra: str, *modules: str) -> None:
    missing = [module for module in modules if find_spec(module) is None]
    if missing:
        raise CommandError("missing_optional_dependency", f"Missing [{extra}] dependencies: {', '.join(missing)}",
                           INSTALL.format(extra=f"[{extra}]"), exit_code=1)


def _plan(**fields: Any) -> dict[str, Any]:
    return {"dry_run": True, "plan": fields}


def read_prices(path: Path):
    import numpy as np
    import pandas as pd

    frame = pd.read_csv(path, dtype={"stock_code": str})
    required = {"date", "stock_code", "close"}
    if not required <= set(frame.columns):
        raise ValueError("CSV requires date, stock_code, close")
    if frame.empty:
        raise ValueError("CSV is empty")
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    if frame["date"].isna().any() or frame["date"].dt.tz is not None:
        raise ValueError("Dates must be non-null and timezone-naive")
    if not frame["date"].eq(frame["date"].dt.normalize()).all():
        raise ValueError("Daily input requires dates at midnight")
    if not frame["stock_code"].str.fullmatch(r"[A-Za-z0-9_.-]+", na=False).all():
        raise ValueError("Invalid stock_code")
    if frame.duplicated(["date", "stock_code"]).any():
        raise ValueError("Duplicate date/stock_code")
    if "factor" not in frame:
        frame["factor"] = 1.0
    for column in ("close", "factor"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not (np.isfinite(frame[column]) & frame[column].gt(0)).all():
            raise ValueError(f"{column} must contain finite positive values")
    return frame.sort_values(["date", "stock_code"]).reset_index(drop=True)


def _opt_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool) or type(value).__name__ == "bool_":
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def _cross_section_horizons(
    ic: Any, periods: list[int], calendar: Any,
) -> list[dict[str, Any]]:
    import numpy as np
    from backtest_and_analysis.evaluation import evaluate_interval_usability
    from backtest_and_analysis.evaluation.calibration import adjust_pvalues
    from backtest_and_analysis.evaluation.cross_section import bartlett_hac, hac_p_value

    sessions = calendar.sessions()
    grid = sessions[(sessions >= ic.index.min()) & (sessions <= ic.index.max())]
    ic_on_grid = ic.reindex(grid) if not grid.empty else ic

    entries: list[dict[str, Any]] = []
    raw_p_values: list[float | None] = []
    for period in dict.fromkeys(periods):
        col = f"{period}D"
        series = (
            ic_on_grid[col].to_numpy(dtype=float)
            if col in ic_on_grid.columns
            else np.empty(0, dtype=float)
        )
        hac = bartlett_hac(series, lag="auto", min_lag=period - 1)
        ic_mean = _opt_float(ic[col].mean()) if col in ic.columns else None
        p_value, p_value_method = (
            hac_p_value(hac, ic_mean) if ic_mean is not None else (None, None)
        )
        usability = evaluate_interval_usability(
            hac,
            point_estimate=float("nan") if ic_mean is None else ic_mean,
            horizon=period,
            ic_method="spearman",
        )
        variance = _opt_float(hac.variance)
        t_stat = (
            ic_mean / math.sqrt(variance)
            if (hac.reason is None and ic_mean is not None and variance is not None and variance > 0.0)
            else None
        )
        raw_p_values.append(_opt_float(p_value))
        entries.append({
            "period": col,
            "horizon_bars": int(period),
            "valid_cross_sections": int(hac.n_valid),
            "mean_spearman_ic": ic_mean,
            "adaptive_hac": {
                "method_version": hac.method_version,
                "bandwidth_method": hac.bandwidth_method,
                "lag": int(hac.lag),
                "min_lag": None if hac.min_lag is None else int(hac.min_lag),
                "prewhitening_ar1": _opt_float(hac.prewhitening_ar1),
                "t_stat": _opt_float(t_stat),
                "p_value": _opt_float(p_value),
                "p_value_method": p_value_method,
                "effective_df": _opt_float(hac.effective_df),
                "ci_lower": _opt_float(hac.lower),
                "ci_upper": _opt_float(hac.upper),
                "reason": hac.reason,
            },
            "interval_usability": {
                "calibration_status": usability.calibration_status,
                "descriptive_stats_usable": usability.descriptive_stats_usable,
                "significance_interpretation_usable": usability.significance_interpretation_usable,
                "reason": usability.reason,
            },
        })

    if raw_p_values and all(p is not None for p in raw_p_values):
        adjusted = adjust_pvalues([float(p) for p in raw_p_values], method="holm").tolist()
    else:
        adjusted = [None] * len(entries)

    for entry, adj_p in zip(entries, adjusted, strict=True):
        calibrated_usable = bool(entry["interval_usability"]["significance_interpretation_usable"])
        adj_val = _opt_float(adj_p)
        entry["holm"] = {
            "method": "holm",
            "adjusted_p_value": adj_val,
            "inference_adjusted_p_value": adj_val if calibrated_usable else None,
            "significant": bool(calibrated_usable and adj_val is not None and adj_val <= 0.05),
        }
    return entries


def analyze(
    config_path: Path, output_dir: Path | None = None, *, overwrite: bool = False, dry_run: bool = False,
) -> dict[str, Any]:
    import duckdb
    import pandas as pd
    from backtest_and_analysis.alphalens_runner import AlphalensRunner, InsufficientCrossSectionAssets
    from backtest_and_analysis.factor_loader import FactorLoader
    from utils.local_outputs import new_run_directory, stage_demo_output, write_json

    config_path = _readable_file(Path(config_path))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("config must be a JSON object with input_csv, factor_file and factor_class")
    keys = ("input_csv", "factor_file", "factor_class")
    if output_dir is None and "output_dir" in config:
        keys += ("output_dir",)
    for key in keys:
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f"{key} must be a non-empty string; set it in the config")
    relative = lambda key: (config_path.parent / config[key]).resolve()
    periods = config.get("periods", [1, 5, 10])
    lag = config.get("execution_lag", 1)
    quantiles = config.get("n_quantiles", 5)
    if not isinstance(periods, list) or not periods or any(type(p) is not int or p < 1 for p in periods):
        raise ValueError("periods must be a non-empty list of positive integers, e.g. [1, 5]")
    if type(lag) is not int or lag < 0:
        raise ValueError("execution_lag must be a nonnegative integer")
    if type(quantiles) is not int or quantiles < 2:
        raise ValueError("n_quantiles must be an integer >= 2")
    target = Path(output_dir) if output_dir is not None else None
    if target is None and "output_dir" in config:
        target = config_path.parent / config["output_dir"]
    if target is not None:
        target = check_output_directory(target, overwrite=overwrite)
    from utils.trading_calendar import load_trading_calendar

    keys = [key for key in ("calendar_file", "calendar_duckdb_path") if config.get(key)]
    if len(keys) != 1:
        raise ValueError("Set exactly one of calendar_file or calendar_duckdb_path; prices do not define sessions")
    calendar_key = keys[0]
    if not isinstance(config[calendar_key], str) or not config[calendar_key].strip():
        raise ValueError(f"{calendar_key} must be a non-empty path")
    calendar_path = _readable_file(relative(calendar_key))
    calendar = (_load_calendar_file(calendar_path) if calendar_key == "calendar_file"
                else load_trading_calendar(duckdb_path=calendar_path))
    prices = _readable_file(relative("input_csv"))
    frame = read_prices(prices)
    assets = int(frame.stock_code.nunique())
    if assets < 2:
        raise InsufficientCrossSectionAssets()
    calendar.validate_coverage(frame.date.min(), frame.date.max())
    factor_path = _readable_file(relative("factor_file"))
    if dry_run:
        if factor_path.suffix != ".py" or not config["factor_class"].isidentifier():
            raise ValueError("factor_file must be a .py file and factor_class a Python class name")
        compile(factor_path.read_bytes(), str(factor_path), "exec")
        return _plan(config=str(config_path), input_csv=str(prices), factor_file=str(factor_path),
                     factor=config["factor_class"], rows=len(frame), assets=assets,
                     calendar_id=calendar.calendar_id, calendar_sha256=calendar.fingerprint,
                     periods=periods, execution_lag=lag, n_quantiles=quantiles,
                     **_output_plan(target, Path("outputs/daily"), overwrite))
    from tools.agent_harness.causal_gate import CausalFastPathGateError, verify_factor_causality
    from utils.factor_base import FactorBase

    classes = FactorLoader._load_classes_from_file(str(factor_path), config["factor_class"])
    if len(classes) != 1:
        raise ValueError("Select exactly one factor class")
    # A source CSV and isolated in-memory DuckDB keep the demo self-contained.
    with duckdb.connect(":memory:") as connection:
        stored = frame.copy()
        connection.register("input_prices", stored)
        connection.execute("CREATE TABLE price_data_daily AS SELECT * FROM input_prices")
        connection.unregister("input_prices")
        factor = classes[0](
            connection, config["factor_class"],
            frame.date.min().strftime("%Y-%m-%d"), frame.date.max().strftime("%Y-%m-%d"),
            stock_pool=sorted(frame.stock_code.unique()), db_backend="duckdb", pit_enabled=True,
        )
        factor._require_causal_verification = True
        gate_report: dict[str, Any] | None = None
        if isinstance(factor, FactorBase):
            gate = verify_factor_causality(factor, on_failure="reject", apply_to_factor=True)
            gate_dict = gate.to_dict()
            if not gate.ok:
                raise CausalFastPathGateError(
                    f"Causal fast-path gate rejected {gate.factor_name}: {gate.failure_reason}",
                    gate_result=gate_dict,
                )
            gate_report = {key: val for key, val in gate_dict.items() if key != "elapsed_sec"}
        values = factor.get_factor_values(force_recalculate=True)
    pricing = frame.assign(adjusted_close=frame.close * frame.factor).set_index(
        ["stock_code", "date"]
    )["adjusted_close"]
    pricing.index.names = ["asset", "date"]
    pricing.attrs["trading_calendar"] = calendar
    results = AlphalensRunner(
        n_quantiles=quantiles, periods=tuple(periods), execution_lag=lag,
    ).run(values, pricing)
    ic = results["ic"]
    if ic.empty or not isinstance(ic.index, pd.DatetimeIndex) or ic.dropna(how="all").empty:
        raise RuntimeError("Factor evaluation failed or returned no usable IC observations")
    isolated = target is None
    if target is None:
        target = new_run_directory(Path("outputs/daily"))
    summary = {
        "factor": config["factor_class"], "rows": len(frame),
        "assets": assets, "periods": periods, "output_dir": str(target),
        "execution_lag": lag, "ic_mean": ic.mean().to_dict(),
        "calendar_id": calendar.calendar_id, "calendar_sha256": calendar.fingerprint,
        "ic_observations": ic.count().to_dict(),
        "return_definition": "price[t + lag + period] / price[t + lag] - 1",
        "causal_gate": gate_report,
        "horizons": _cross_section_horizons(ic, periods, calendar),
    }
    with stage_demo_output(target, overwrite=overwrite or isolated) as staging:
        values.to_csv(staging / "factor_values.csv")
        for name, value in results.items():
            if isinstance(value, (pd.Series, pd.DataFrame)):
                value.to_csv(staging / f"{name}.csv")
        write_json(staging / "summary.json", summary)
    return summary


def _load_calendar_file(path: Path):
    from utils.trading_calendar import TradingCalendar

    spec = json.loads(path.read_text(encoding="utf-8"))
    return TradingCalendar(spec["sessions"], spec["start_date"], spec["end_date"], spec["calendar_id"])


def _output_plan(target: Path | None, root: Path, overwrite: bool) -> dict[str, Any]:
    if target is None:
        return {"output_root": str(check_output_directory(root, overwrite=True)), "overwrite": overwrite}
    return {"output_dir": str(target), "overwrite": overwrite}


def _daily_demo(output_dir: Path | None, *, overwrite: bool, dry_run: bool) -> dict[str, Any]:
    from examples.generate_data import make_prices

    root = Path(__file__).resolve().parents[1]
    calendar_file = root / "config/demo_calendar.json"
    factor_file = _readable_file(root / "examples/momentum.py")
    target = check_output_directory(output_dir, overwrite=overwrite) if output_dir is not None else None
    output = _output_plan(target, Path("outputs/daily"), overwrite)
    frame = make_prices()
    if dry_run:
        calendar = _load_calendar_file(calendar_file)
        calendar.validate_coverage(frame.date.min(), frame.date.max())
        return _plan(data="synthetic", factor="DemoMomentum", calendar_id=calendar.calendar_id,
                     rows=len(frame), assets=int(frame.stock_code.nunique()), **output)
    with TemporaryDirectory(prefix="alphakiln-daily-") as directory:
        input_dir = Path(directory)
        frame.to_csv(input_dir / "prices.csv", index=False)
        config = input_dir / "config.json"
        config.write_text(json.dumps({
            "input_csv": "prices.csv", "factor_file": str(factor_file),
            "factor_class": "DemoMomentum", "calendar_file": str(calendar_file),
        }), encoding="utf-8")
        return analyze(config, target, overwrite=overwrite)


def _bar_command(argv: list[str]) -> dict[str, Any]:
    from tools.agent_harness.parser import build_parser
    from tools.agent_harness.handlers.time_series import (
        _handle_read_bar_evaluations, _handle_time_series_analysis,
    )

    args = build_parser(public_bar_cli=True, parser_class=JsonArgumentParser).parse_args(argv)
    if args.command == "time-series-analysis":
        with ExitStack() as output:
            result = _handle_time_series_analysis(args, public_output=output, write_dry_run=False)
    else:
        result = _handle_read_bar_evaluations(args, public_read=True)

    if args.dry_run and result.ok:
        return _plan(**result.metrics)
    return result.to_dict()


def _bar_demo(output_dir: Path | None, *, overwrite: bool, dry_run: bool) -> dict[str, Any]:
    from examples.synthetic_bars import demo_bar_config, write_demo_bars
    from utils.local_outputs import new_run_directory, write_json

    root = Path("outputs/bar-demo")
    target = check_output_directory(output_dir, overwrite=overwrite) if output_dir is not None else None
    run_root = check_output_directory(root, overwrite=True)
    if target is not None and run_root.is_relative_to(target) and not overwrite:
        raise ValueError("Bar demo creates its scratch under this output directory; choose another --output-dir or pass --overwrite")
    if dry_run:
        from utils.session_calendar import SessionCalendar

        config = demo_bar_config()
        calendar = SessionCalendar(config["calendar"], config["start_date"], config["end_date"])
        if calendar.sessions().empty:
            raise ValueError("Demo calendar has no sessions in the demo window")
        return _plan(data="synthetic", calendar_id=calendar.calendar_id,
                     results_db="evaluations.duckdb (inside the isolated run)", **_output_plan(target, run_root, overwrite),
                     run_root=str(run_root))
    run = new_run_directory(run_root)
    config = run / "config.json"
    write_json(config, write_demo_bars(run / "bars.csv"))
    argv = [
        "time-series-analysis", "--config", str(config), "--diagnostics-report",
        "--output-root", str(run / "harness"), "--results-db", str(run / "evaluations.duckdb"),
    ]
    if target is not None:
        argv.extend(["--output-dir", str(target)])
    if overwrite:
        argv.append("--overwrite")
    return _bar_command(argv)


def _resolve_demo_target(
    output_dir: Path | None, root: Path, *, overwrite: bool, dry_run: bool,
) -> tuple[Path | None, dict[str, Any]]:
    target = check_output_directory(output_dir, overwrite=overwrite) if output_dir is not None else None
    if dry_run:
        return target, _output_plan(target, root, overwrite)
    from utils.local_outputs import new_run_directory

    return (target if target is not None else new_run_directory(root)), {"isolated": target is None}


def _write_demo_crypto_bars(directory: Path) -> dict[str, Any]:
    from datetime import datetime, timedelta, timezone
    import pandas as pd

    rows = []
    specs = (
        ("BTC-USD.SPOT", 100.0, 2.0, set()),
        ("ETH-USD.SPOT", 50.0, 1.0, {("2026-01-05", 13), ("2026-01-05", 14)}),
    )
    for symbol, base, step, missing_hours in specs:
        for day_offset, day_str in enumerate(("2026-01-03", "2026-01-04", "2026-01-05")):
            day_start = datetime.fromisoformat(f"{day_str}T00:00:00+00:00")
            for hour in range(1, 25):
                if (day_str, hour) in missing_hours:
                    continue
                bar_end = (day_start + timedelta(hours=hour)).astimezone(timezone.utc)
                open_px = base + day_offset * 5.0 + (hour - 1) * step
                close_px = open_px + step
                rows.append({
                    "symbol": symbol,
                    "time": bar_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "open": open_px,
                    "high": close_px + 1.0,
                    "low": max(0.5, open_px - 1.0),
                    "close": close_px,
                    "volume": 10.0 + hour,
                })
    pd.DataFrame(rows).to_csv(directory / "bars_spot.csv", index=False)
    return {
        "schema_version": 1,
        "slot_id": "crypto_example_import",
        "market_domain": "custom:crypto",
        "calendar": {
            "provider": "custom_sessions",
            "options": {
                "calendar_id": "crypto_utc",
                "start": "2026-01-03",
                "end": "2026-01-05",
                "custom_sessions": {
                    "timezone": "UTC",
                    "weekdays": [0, 1, 2, 3, 4, 5, 6],
                    "segments": [{"open": "00:00", "close": "00:00", "open_day_offset": 0, "close_day_offset": 1}],
                },
            },
        },
        "bar_feed": {
            "provider": "csv_files",
            "options": {
                "paths": ["bars_spot.csv"],
                "exchange": "SPOT",
                "frequency": "1h",
                "timestamp_anchor": "bar_end",
                "source_timezone": "UTC",
                "volume_mode": "interval",
                "data_version": "example-v1",
                "column_mapping": {
                    "symbol": "instrument_id", "time": "timestamp",
                    "open": "open", "high": "high", "low": "low",
                    "close": "close", "volume": "volume",
                },
            },
        },
        "universe": {
            "provider": "static",
            "options": {
                "instruments": {
                    "BTC-USD.SPOT": {"asset_class": "crypto", "currency": "USD"},
                    "ETH-USD.SPOT": {"asset_class": "crypto", "currency": "USD"},
                },
                "universes": {"spot": ["BTC-USD.SPOT", "ETH-USD.SPOT"]},
            },
        },
        "aux_features": {"provider": "none"},
        "microstructure": {"provider": "open"},
        "execution_profile": {
            "entry_price_field": "open", "exit_price_field": "close",
            "min_entry_offset_bars": 1, "exit_adjustment": 0,
            "return_unit": "decimal", "gap_rule": "endpoints_only",
            "boundary_policy": "cross_session",
        },
    }


def _import_demo(output_dir: Path | None, *, overwrite: bool, dry_run: bool) -> dict[str, Any]:
    from utils.market_db import load_market_db_profile_yaml
    from utils.slots import SlotConfig

    example_dir = Path(__file__).resolve().parents[1] / "examples" / "declarative_crypto"
    profile_path = _readable_file(example_dir / "market_db.yaml")
    profile = load_market_db_profile_yaml(profile_path)
    target, meta = _resolve_demo_target(
        output_dir, Path("outputs/import-demo"), overwrite=overwrite, dry_run=dry_run,
    )
    if dry_run:
        return _plan(
            data="declarative_crypto",
            db_id=profile.db_id,
            calendar_id=profile.calendar_id,
            instruments=["BTC-USD.SPOT", "ETH-USD.SPOT"],
            derive=["2h"],
            **meta,
        )

    from data_pipeline.loaders._transactions import import_transaction
    from data_pipeline.loaders.market_bar_importer import import_market_bars
    from slots import build_slot_from_config
    from utils.bars.builder import audit_bars
    from utils.local_outputs import stage_demo_output, write_json
    from utils.market_db import init_market_db, open_market_db

    with TemporaryDirectory(prefix="alphakiln-import-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        slot_config = SlotConfig.from_mapping(_write_demo_crypto_bars(tmp_path))
        slot = build_slot_from_config(slot_config, base_dir=tmp_path)
        feed = slot.bar_feed
        bars = feed.load(bucket_strategy=feed.bucket_strategy)
        instruments = sorted(bars.instrument_id.unique())
        metadata = feed.metadata.loc[feed.metadata.instrument_id.isin(instruments)]
        with stage_demo_output(target, overwrite=overwrite or meta["isolated"]) as staging:
            staged_db = staging / "market.duckdb"
            init_market_db(staged_db, profile)
            with open_market_db(staged_db, read_only=False) as (connection, _, _):
                with import_transaction(connection):
                    imported_rows = import_market_bars(
                        connection, bars, metadata, bucket_strategy=feed.bucket_strategy,
                        derive=("2h",), legacy_compatibility=False,
                        slot_provider=slot_config.bar_feed.provider, _transaction_open=True,
                    )
                    audit = audit_bars(connection, instruments=instruments, _transaction_open=True)
                    placeholders = ",".join("?" for _ in instruments)
                    rows = connection.execute(
                        f"""SELECT frequency, status, count(*), sum(n_expected_bars), sum(n_actual_bars),
                                   sum(incomplete_buckets)
                            FROM bar_quality WHERE instrument_id IN ({placeholders})
                            GROUP BY frequency, status ORDER BY frequency, status""",
                        instruments,
                    ).fetchall()
            quality_counts: dict[str, dict[str, dict[str, int]]] = {}
            for freq, status, sessions, exp_bars, act_bars, incomplete in rows:
                quality_counts.setdefault(str(freq), {})[str(status)] = {
                    "sessions": int(sessions), "expected_bars": int(exp_bars),
                    "actual_bars": int(act_bars), "incomplete_buckets": int(incomplete),
                }
            summary = {
                "data": "declarative_crypto",
                "db_id": profile.db_id,
                "db_path": str(target / "market.duckdb"),
                "instruments": instruments,
                "imported_rows": int(imported_rows),
                "frequencies": sorted(quality_counts),
                "quality_counts": quality_counts,
                "audited_sessions": int(audit.get("audited_sessions", 0)),
                "output_dir": str(target),
            }
            write_json(staging / "summary.json", summary)
    return summary


def _synthetic_ohlcv_panel(*, seed: int = 42, sessions: int = 60, assets: int = 12):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=sessions)
    codes = [f"DEMO{i:03d}" for i in range(assets)]
    open_mat = np.zeros((sessions, assets), dtype=float)
    close_mat = np.zeros((sessions, assets), dtype=float)
    open_mat[0] = 100.0 + np.arange(assets, dtype=float)
    intraday = rng.normal(0.0, 0.012, size=(sessions, assets))
    close_mat[0] = open_mat[0] * (1.0 + intraday[0])
    for t in range(1, sessions):
        overnight = -0.40 * intraday[t - 1] + rng.normal(0.0002, 0.004, size=assets)
        open_mat[t] = close_mat[t - 1] * (1.0 + overnight)
        close_mat[t] = open_mat[t] * (1.0 + intraday[t])
    high_mat = np.maximum(open_mat, close_mat) * 1.004
    low_mat = np.minimum(open_mat, close_mat) * 0.996
    volume_mat = 10_000.0 * (1.0 + np.abs(intraday) * 20.0 + rng.uniform(0.0, 0.2, size=(sessions, assets)))

    rows = []
    for t, day in enumerate(dates):
        for j, code in enumerate(codes):
            o_px, c_px = float(open_mat[t, j]), float(close_mat[t, j])
            vol = float(volume_mat[t, j])
            rows.append({
                "date": day, "code": code, "stock_code": code,
                "open": o_px, "high": float(high_mat[t, j]), "low": float(low_mat[t, j]),
                "close": c_px, "volume": vol, "money": c_px * vol, "factor": 1.0,
            })
    return pd.DataFrame(rows)


def _mining_demo(output_dir: Path | None, *, overwrite: bool, dry_run: bool) -> dict[str, Any]:
    target, meta = _resolve_demo_target(
        output_dir, Path("outputs/mining-demo"), overwrite=overwrite, dry_run=dry_run,
    )
    extras_note = (
        "Runs deterministic random_v0 search in Core; install '.[mining]' "
        "(or 'alphakiln[mining]') to unlock PyTorch DSO + DEAP GP."
    )
    if dry_run:
        return _plan(
            data="synthetic", backend="random_v0", sessions=60, assets=12,
            features=["daily_open", "daily_close", "daily_volume"],
            causal_gate=True, extras_note=extras_note, **meta,
        )

    import duckdb
    import numpy as np
    import pandas as pd
    from backtest_and_analysis.factor_loader import FactorLoader
    from factor_mining.symbolic.compiler import compile_factor_file
    from factor_mining.symbolic.feature_space import build_feature_space
    from factor_mining.symbolic.objective import rank_ic_by_date
    from factor_mining.symbolic.search_random import RandomSearchBackend
    from tools.agent_harness.causal_gate import CausalFastPathGateError, verify_factor_causality
    from utils.local_outputs import stage_demo_output, write_json

    raw = _synthetic_ohlcv_panel(seed=42, sessions=60, assets=12)
    panel = raw[["date", "code", "open", "close", "volume"]].rename(
        columns={"open": "daily_open", "close": "daily_close", "volume": "daily_volume"}
    )
    panel = panel.sort_values(["code", "date"]).reset_index(drop=True)
    panel["label"] = panel.groupby("code")["daily_close"].shift(-1) / panel["daily_close"] - 1.0
    search_panel = panel.dropna(subset=["label"]).sort_values(["date", "code"]).reset_index(drop=True)
    unique_dates = sorted(search_panel["date"].unique())
    cutoff = unique_dates[int(len(unique_dates) * 0.6)]
    train_panel = search_panel[search_panel["date"] < cutoff].reset_index(drop=True)
    valid_panel = search_panel[search_panel["date"] > cutoff].reset_index(drop=True)

    mining_config = {
        "features": {"daily_price_fields": ["open", "close", "volume"]},
        "search": {
            "backend": "random_v0", "seed": 42, "n_candidates": 16,
            "max_depth": 2, "hall_top_k": 5, "enable_full_dsl": True, "windows": [3, 5],
        },
        "objective": {"type": "rank_ic_stability", "auto_negate_negative_ic": True},
    }
    feature_space = build_feature_space(mining_config)
    search_result = RandomSearchBackend().search(train_panel, valid_panel, feature_space, mining_config)
    best = search_result.best

    with stage_demo_output(target, overwrite=overwrite or meta["isolated"]) as staging:
        staged_factor = staging / "mined_factor.py"
        compile_factor_file(best, mining_config, feature_space, staged_factor)
        factor_source = staged_factor.read_text(encoding="utf-8")
        staged_factor.write_text(
            factor_source.replace("    EXPRESSION_CODE =", "    CAUSAL_VECTORIZED = True\n    EXPRESSION_CODE =", 1),
            encoding="utf-8",
        )
        factor_cls = FactorLoader._load_classes_from_file(str(staged_factor), "MinedFactor")[0]
        assets = sorted(raw["stock_code"].unique())
        start_str = raw["date"].min().strftime("%Y-%m-%d")
        end_str = raw["date"].max().strftime("%Y-%m-%d")
        cal_days = pd.date_range(raw["date"].min(), raw["date"].max())
        session_dates = set(pd.DatetimeIndex(raw["date"]).normalize())
        cal_frame = pd.DataFrame({
            "calendar_id": "LOCAL_A_SHARE_XSHG_CROSSCHECKED",
            "date": cal_days,
            "is_open": cal_days.isin(session_dates),
        })
        with duckdb.connect(":memory:") as connection:
            connection.register("input_prices", raw[["date", "stock_code", "open", "high", "low", "close", "volume", "money", "factor"]])
            connection.execute("CREATE TABLE price_data_daily AS SELECT * FROM input_prices")
            connection.unregister("input_prices")
            connection.register("input_calendar", cal_frame)
            connection.execute("CREATE TABLE trading_calendar AS SELECT calendar_id, CAST(date AS DATE) date, is_open FROM input_calendar")
            connection.execute("COMMENT ON TABLE trading_calendar IS 'synthetic_test_fixture'")
            connection.unregister("input_calendar")
            factor = factor_cls(
                connection, "MinedFactor", start_str, end_str,
                stock_pool=assets, db_backend="duckdb", pit_enabled=True,
            )
            gate = verify_factor_causality(
                factor, requested_mode="vectorized", on_failure="reject", apply_to_factor=True,
            )
            if not gate.ok:
                raise CausalFastPathGateError(
                    f"Causal fast-path gate rejected {gate.factor_name}: {gate.failure_reason}",
                    gate_result=gate.to_dict(),
                )
            values = factor.get_factor_values(force_recalculate=True)

        fwd = (
            raw.pivot(index="date", columns="stock_code", values="close").sort_index().pct_change().shift(-1)
        )
        aligned = pd.DataFrame({
            "pred": values.stack(),
            "label": fwd.stack(),
        }).dropna()
        ic_dates = pd.Series(aligned.index.get_level_values(0))
        aligned = aligned.reset_index(drop=True)
        ic_series = rank_ic_by_date(aligned["pred"], aligned["label"], ic_dates)
        ic_mean = float(ic_series.mean()) if not ic_series.empty else 0.0
        ic_std = float(ic_series.std(ddof=1)) if len(ic_series) > 1 else 0.0
        ic_ir = float(ic_mean / ic_std) if ic_std > 1e-12 else 0.0
        summary = {
            "data": "synthetic",
            "backend": "random_v0",
            "expression": best.expression.to_string(),
            "factor_class": "MinedFactor",
            "compiled_factor_path": str(target / "mined_factor.py"),
            "causal_gate": gate.to_dict(),
            "ic_preview": {
                "mean_spearman_ic": ic_mean,
                "ic_ir": ic_ir,
                "sample_dates": int(len(ic_series)),
                "valid_search_rank_ic": float(best.valid_metrics.get("rank_ic_mean", 0.0)),
            },
            "extras_note": extras_note,
            "output_dir": str(target),
        }
        write_json(staging / "summary.json", summary)
    return summary


def _backtest_demo(output_dir: Path | None, *, overwrite: bool, dry_run: bool) -> dict[str, Any]:
    _require_extra("backtest", "vectorbt")
    target, meta = _resolve_demo_target(
        output_dir, Path("outputs/backtest-demo"), overwrite=overwrite, dry_run=dry_run,
    )
    sessions, assets_count, top_k, holding_period = 24, 4, 2, 3
    if dry_run:
        return _plan(
            data="synthetic", engine="vectorbt", assets=assets_count, sessions=sessions,
            top_k=top_k, holding_period=holding_period, **meta,
        )

    import numpy as np
    import pandas as pd
    from factor_synthesis.vectorbt_adapter.backtest_runner import VectorBTBacktestRunner
    from slots.declarative import build_declarative_slot
    from utils.local_outputs import stage_demo_output, write_json
    from utils.slots import SlotConfig
    from utils.time_axis import Frequency

    raw = _synthetic_ohlcv_panel(seed=42, sessions=sessions, assets=assets_count)
    symbols = sorted(raw["stock_code"].unique())
    start_str = raw["date"].min().strftime("%Y-%m-%d")
    end_str = raw["date"].max().strftime("%Y-%m-%d")
    with TemporaryDirectory(prefix="alphakiln-backtest-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        bars_frame = raw[["stock_code", "date", "open", "high", "low", "close", "volume"]].copy()
        bars_frame["time"] = bars_frame["date"].dt.strftime("%Y-%m-%dT16:00:00Z")
        bars_frame = bars_frame.rename(columns={"stock_code": "symbol"})[
            ["symbol", "time", "open", "high", "low", "close", "volume"]
        ]
        bars_frame.to_csv(tmp_path / "bars.csv", index=False)
        slot_cfg = SlotConfig.from_mapping({
            "schema_version": 1,
            "slot_id": "synthetic_daily_backtest",
            "calendar": {
                "provider": "custom_sessions",
                "options": {
                    "calendar_id": "synthetic_weekdays",
                    "start": start_str,
                    "end": end_str,
                    "custom_sessions": {
                        "timezone": "UTC",
                        "weekdays": [0, 1, 2, 3, 4],
                        "segments": [{"open": "09:30", "close": "16:00"}],
                    },
                },
            },
            "bar_feed": {
                "provider": "csv_files",
                "options": {
                    "paths": ["bars.csv"],
                    "frequency": "1d",
                    "timestamp_anchor": "bar_end",
                    "source_timezone": "UTC",
                    "volume_mode": "interval",
                    "data_version": "demo-v1",
                    "column_mapping": {
                        "symbol": "instrument_id", "time": "timestamp",
                        "open": "open", "high": "high", "low": "low",
                        "close": "close", "volume": "volume",
                    },
                },
            },
            "universe": {
                "provider": "static",
                "options": {
                    "instruments": {sym: {"asset_class": "equity", "currency": "USD"} for sym in symbols},
                    "universes": {"all": symbols},
                },
            },
            "aux_features": {"provider": "none"},
            "microstructure": {"provider": "open"},
            "execution_profile": {
                "entry_price_field": "open", "exit_price_field": "open",
                "min_entry_offset_bars": 1, "exit_adjustment": 0,
                "return_unit": "decimal", "gap_rule": "endpoints_only",
                "boundary_policy": "cross_session", "allow_short": False,
                "commission_bps": 5.0, "sell_tax_bps": 0.0, "slippage_bps": 1.0,
                "benchmark_instrument": None,
            },
        })
        slot = build_declarative_slot(slot_cfg, base_dir=tmp_path)
        grid = slot.calendar.bar_grid("1d")
        exec_bars = slot.bar_feed.read_execution_bars(
            symbols, Frequency.parse("1d"),
            start_utc=grid["timestamp_utc"].min(), end_utc=grid["timestamp_utc"].max(),
        )
        close_wide = exec_bars.pivot(index="timestamp_utc", columns="instrument_id", values="close").sort_index()
        open_wide = exec_bars.pivot(index="timestamp_utc", columns="instrument_id", values="open").sort_index()
        score_wide = -close_wide.pct_change(3, fill_method=None)
        runner = VectorBTBacktestRunner(
            {"top_k_strategy": {"top_k": top_k, "holding_period": holding_period, "score_source": "input_factor"}},
            slot=slot, frequency="1d",
        )
        try:
            res = runner.run_backtest(score_wide, close_wide, open_df=open_wide)
        finally:
            runner.close()

    if "error" in res:
        raise RuntimeError(f"Backtest failed: {res['error']}")
    portfolio = res["portfolio"]
    equity = pd.Series(portfolio.value()).astype(float)
    cash = pd.Series(portfolio.cash(), index=equity.index).astype(float)
    returns = pd.Series(portfolio.returns(), index=equity.index).astype(float)
    asset_vals = portfolio.asset_value(group_by=False)
    if isinstance(asset_vals, pd.Series):
        asset_vals = asset_vals.to_frame()
    asset_vals = asset_vals.copy()
    asset_vals.columns = [str(col[-1] if isinstance(col, tuple) else col) for col in asset_vals.columns]

    with stage_demo_output(target, overwrite=overwrite or meta["isolated"]) as staging:
        pd.DataFrame({
            "timestamp": equity.index.astype(str),
            "equity": equity.to_numpy(),
            "cash": cash.to_numpy(),
            "asset_value": asset_vals.sum(axis=1).to_numpy(),
            "return": returns.to_numpy(),
        }).to_csv(staging / "equity_curve.csv", index=False)
        weights = asset_vals.div(equity.replace(0.0, np.nan), axis=0)
        pos_frame = asset_vals.stack(future_stack=True).rename("asset_value").to_frame()
        pos_frame["weight"] = weights.stack(future_stack=True)
        pos_frame.index.names = ["timestamp", "instrument_id"]
        pos_frame.reset_index().to_csv(staging / "positions.csv", index=False)
        summary = {
            "data": "synthetic",
            "engine": "vectorbt",
            "assets": len(symbols),
            "sessions": int(len(equity)),
            "top_k": top_k,
            "holding_period": holding_period,
            "total_return": float(res["total_return"]),
            "sharpe": float(res["sharpe_ratio"]),
            "max_drawdown": float(res["max_drawdown"]),
            "trades": int(res["trade_count"]),
            "output_dir": str(target),
            "disclaimer": (
                "Synthetic OHLCV demonstration only; return, Sharpe, and drawdown metrics "
                "verify pipeline execution and do not represent real strategies or live performance."
            ),
        }
        write_json(staging / "summary.json", summary)
    return summary


def _dashboard(results_db: str | None, port: int, *, dry_run: bool) -> dict[str, Any]:
    if not 1 <= port <= 65535:
        raise ValueError("--port must be between 1 and 65535")
    _require_extra("viz", "streamlit")
    from utils import bar_evaluation_app

    db_args = ["--results-db", results_db] if results_db is not None else []
    path = _readable_file(bar_evaluation_app.resolve_results_db_path(db_args))
    command = [sys.executable, "-m", "streamlit", "run", str(Path(bar_evaluation_app.__file__).resolve()),
               "--server.port", str(port), "--server.address", "127.0.0.1", "--server.headless", "true",
               "--browser.gatherUsageStats", "false", "--", "--results-db", str(path)]
    plan = {"command": command, "results_db": str(path), "port": port, "read_only": True}
    if dry_run:
        return _plan(**plan)
    try:
        subprocess.run(command, check=True, stdout=sys.stderr)
    except subprocess.CalledProcessError as exc:
        raise CommandError("dashboard_failed", f"Dashboard exited with status {exc.returncode}",
                           "Check the Streamlit logs or choose a different --port.", exit_code=1) from exc
    return plan


def _package_version() -> str:
    try:
        return metadata.version("alphakiln")
    except metadata.PackageNotFoundError:
        return "0.3.0"


def _parse_args(argv: list[str]) -> argparse.Namespace:
    from examples.synthesis_demo import METHODS

    parser = JsonArgumentParser(prog="alphakiln", description=__doc__)
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {_package_version()}")
    parser.add_argument("--compact", action="store_true", help="Print single-line JSON (also accepted after the command)")
    commands = parser.add_subparsers(dest="command", required=True)
    single = commands.add_parser("single-factor-analysis", help="Evaluate a daily multi-asset CSV")
    single.add_argument("--config", type=Path, required=True)
    daily = commands.add_parser("daily-demo", help="Evaluate fictional daily prices across multiple assets")
    bar = commands.add_parser("bar-demo", help="Evaluate synthetic minute Bars for one instrument")
    import_cmd = commands.add_parser("import-demo", help="Import declarative crypto sample bars into DuckDB")
    mining = commands.add_parser("mining-demo", help="Run offline symbolic factor search and compile FactorBase")
    backtest = commands.add_parser("backtest-demo", help="Run a local VectorBT portfolio backtest demo")
    commands.add_parser("time-series-analysis", help="Evaluate local Bar data using the Harness")
    commands.add_parser("read-bar-evaluations", help="Read a Bar evaluation DuckDB")
    synthesis = commands.add_parser("factor-synthesis-demo", help="Run a synthetic factor synthesis example")
    synthesis.add_argument("--method", choices=METHODS, default="weighted_sum",
                           help="Synthesis method to run on synthetic price-backed panels and forward-label exits (see docs/SYNTHESIS.md)")
    dashboard = commands.add_parser("dashboard", help="Launch the read-only Bar results dashboard")
    dashboard.add_argument("--results-db", help="Results DuckDB (default: QUANT_BAR_RESULTS_DB)")
    dashboard.add_argument("--port", type=int, default=8501)
    for command in (single, daily, bar, import_cmd, mining, backtest, synthesis, dashboard):
        command.add_argument("--dry-run", action="store_true", help="Validate inputs and print a plan")
    for command in (single, daily, bar, import_cmd, mining, backtest, synthesis):
        command.add_argument("--output-dir", type=Path, help="Explicit directory (default: a new isolated run or the configured path)")
        command.add_argument("--overwrite", action="store_true", help="Update generated files in an existing output directory")
    return parser.parse_args(argv)


def _dispatch(argv: list[str]) -> tuple[str, dict[str, Any]]:
    if argv and argv[0] in {"time-series-analysis", "read-bar-evaluations"}:
        return argv[0], _bar_command(argv)

    args = _parse_args(argv)
    if args.command == "dashboard":
        return args.command, _dashboard(args.results_db, args.port, dry_run=args.dry_run)
    options = {"overwrite": args.overwrite, "dry_run": args.dry_run}
    if args.command == "bar-demo":
        result = _bar_demo(args.output_dir, **options)
    elif args.command == "daily-demo":
        result = _daily_demo(args.output_dir, **options)
    elif args.command == "import-demo":
        result = _import_demo(args.output_dir, **options)
    elif args.command == "mining-demo":
        result = _mining_demo(args.output_dir, **options)
    elif args.command == "backtest-demo":
        result = _backtest_demo(args.output_dir, **options)
    elif args.command == "factor-synthesis-demo":
        from examples.synthesis_demo import run_demo

        try:
            if args.dry_run:
                modules = ["sklearn", "dcor", "joblib", "threadpoolctl"]
                if args.method == "lightgbm":
                    modules.append("lightgbm")
                _require_extra("synthesis", *modules)
            if args.output_dir is not None:
                args.output_dir = check_output_directory(args.output_dir, overwrite=args.overwrite)
            result = run_demo(args.method, args.output_dir, **options)
            if args.dry_run:
                result["plan"].update(_output_plan(args.output_dir, Path("outputs/synthesis"), args.overwrite))
        except ModuleNotFoundError as exc:
            if exc.name not in {"sklearn", "dcor", "joblib", "threadpoolctl", "lightgbm", "matplotlib", "seaborn"}:
                raise
            raise CommandError("missing_optional_dependency", str(exc),
                               INSTALL.format(extra="[synthesis]"), exit_code=1) from exc
    else:
        result = analyze(args.config, args.output_dir, **options)
    return args.command, result


@contextmanager
def _logs_to_stderr():
    sys.stdout.flush()
    saved = os.dup(1)
    try:
        os.dup2(2, 1)
        with redirect_stdout(sys.stderr):
            try:
                yield
            finally:
                # Flush C stdio while fd 1 still points at the log stream.
                ctypes.CDLL(None).fflush(None)
    finally:
        os.dup2(saved, 1)
        os.close(saved)


def _causal_gate_error_payload(gate_result: dict[str, Any]) -> dict[str, Any]:
    payload = dict(gate_result)
    if "violating_dates" not in payload:
        seen: list[str] = []
        for sample in payload.get("mismatched_samples") or ():
            if isinstance(sample, dict):
                val = sample.get("date") or sample.get("timestamp_utc") or sample.get("cutoff")
                if val is not None:
                    text = str(val)
                    if text not in seen:
                        seen.append(text)
        if not seen and not payload.get("ok", True):
            seen = [str(ts) for ts in (payload.get("truncation_cutoffs") or ())]
        payload["violating_dates"] = seen
    return payload


def _error_result(exit_code: int, code: str, message: str, fix: str) -> dict[str, Any]:
    return {"ok": False, "exit_code": exit_code, "error": {
        "code": code, "message": message, "fix": fix, "retryable": False,
    }}


def _silence_broken_pipe() -> None:
    """Redirect stdout to os.devnull so interpreter-exit flush stays quiet after SIGPIPE."""
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, sys.stdout.fileno())
        finally:
            os.close(devnull)
        sys.stdout.flush()
    except (AttributeError, BrokenPipeError, OSError, ValueError):
        pass


def main(argv: Sequence[str] | None = None) -> int:
    from utils.local_outputs import json_compatible

    argv = list(sys.argv[1:] if argv is None else argv)
    end = argv.index("--") if "--" in argv else len(argv)
    compact = "--compact" in argv[:end]
    # argparse prints help/version directly. Operational commands reserve stdout for JSON.
    help_requested = any(arg in {"-h", "--help"} for arg in argv[:end])
    version_requested = any(arg in {"-V", "--version"} for arg in argv[:end])
    passthrough_requested = help_requested or version_requested
    argv = [arg for arg in argv[:end] if arg != "--compact"] + argv[end:]
    logging.basicConfig(level=logging.WARNING)
    fix = "Check input paths, configuration and permissions, then run the command again."
    try:
        if passthrough_requested:
            # Both parsers stop at --help / --version before any handler runs.
            name, result = _dispatch(argv)
        else:
            with _logs_to_stderr():
                name, result = _dispatch(argv)
        if result.get("ok") is False:
            error = result["error"]
            error.setdefault("fix", fix)
            error.setdefault("retryable", False)
            result["exit_code"] = result["exit_code"] if result.get("exit_code") in (2, 4) else 1
            details = error.get("details")
            if isinstance(details, dict) and isinstance(details.get("causal_gate"), dict):
                causal_gate_payload = _causal_gate_error_payload(details["causal_gate"])
                details["causal_gate"] = causal_gate_payload
                result.setdefault("causal_gate", causal_gate_payload)
        else:
            next_action = ("Run again without --dry-run to execute this plan."
                           if result.get("dry_run") else NEXT_ACTIONS[name])
            result.update(ok=True, exit_code=0, next_actions=[next_action])
    except BrokenPipeError:
        _silence_broken_pipe()
        return 0
    except CommandError as exc:
        result = _error_result(exc.exit_code, exc.code, str(exc), exc.fix)
    except KeyboardInterrupt:
        result = _error_result(1, "interrupted", "Command interrupted.", "Run the command again when ready.")
    except SystemExit as exc:
        if passthrough_requested and exc.code == 0:
            try:
                sys.stdout.flush()
            except BrokenPipeError:
                _silence_broken_pipe()
            return 0
        result = _error_result(1, "analysis_failed", f"Analysis exited early ({exc.code}).", fix)
    except ImportError as exc:
        result = _error_result(1, "missing_dependency", str(exc), INSTALL.format(extra=""))
    except Exception as exc:
        with _logs_to_stderr():
            from backtest_and_analysis.alphalens_runner import InsufficientCrossSectionAssets, MaxLossExceededError
            from tools.agent_harness.causal_gate import CausalFastPathGateError

        if isinstance(exc, InsufficientCrossSectionAssets):
            exit_code, code = 1, exc.code
            fix = "Supply two or more assets or use time-series-analysis."
        elif isinstance(exc, CausalFastPathGateError):
            exit_code, code = 4, exc.code
            fix = "Remove future/lookahead references from calculate_factor() so it uses only data available at the evaluation timestamp."
        elif isinstance(exc, MaxLossExceededError):
            exit_code, code = 1, "analysis_failed"
        elif isinstance(exc, (ValueError, TypeError, KeyError, FileNotFoundError, FileExistsError, PermissionError, SyntaxError)):
            exit_code, code = 2, "invalid_input"
        else:
            exit_code, code = 1, "analysis_failed"
        result = _error_result(exit_code, code, str(exc) or type(exc).__name__, fix)
        if isinstance(exc, CausalFastPathGateError):
            causal_gate_payload = _causal_gate_error_payload(getattr(exc, "gate_result", {}) or {})
            result["causal_gate"] = causal_gate_payload
            result["error"]["details"] = {"causal_gate": causal_gate_payload}
    if not result["ok"]:
        error = result["error"]
        lines = error["message"].partition("Traceback (most recent call last):")[0].strip().splitlines()
        message = lines[0] if lines else "Command failed."
        print(f"Error: {message} {error['fix']}", file=sys.stderr)
    if compact:
        for key in ("stdout_tail", "stderr_tail"):
            result.pop(key, None)
    try:
        print(json.dumps(json_compatible(result), ensure_ascii=False, allow_nan=False,
                         default=str, indent=None if compact else 2, separators=(",", ":") if compact else None))
        sys.stdout.flush()
    except BrokenPipeError:
        _silence_broken_pipe()
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
