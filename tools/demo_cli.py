"""Run offline demos or evaluate trusted factors against local market data."""
import argparse
from contextlib import ExitStack, contextmanager, redirect_stdout
import csv
import ctypes
from datetime import datetime, timezone
import errno
from importlib import metadata
from importlib.util import find_spec
from collections.abc import Mapping, Sequence
import json
import logging
import math
import os
from pathlib import Path, PurePath
import shutil
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any
import uuid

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
    "remote status": "Inspect status and run remote collect once complete.",
    "remote collect": "Inspect imported artifacts in output_dir.",
    "remote cancel": "Inspect cancelled status or re-submit a new remote job.",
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


def _validate_prices_frame(frame: Any):
    import numpy as np
    import pandas as pd

    required = {"date", "stock_code", "close"}
    if not required <= set(frame.columns):
        raise ValueError("CSV requires date, stock_code, close")
    if frame.empty:
        raise ValueError("CSV is empty")
    frame = frame.copy()
    if frame["stock_code"].isna().any():
        raise ValueError("Invalid stock_code")
    frame["stock_code"] = frame["stock_code"].astype(str)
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
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype("float64")
        if not (np.isfinite(frame[column]) & frame[column].gt(0)).all():
            raise ValueError(f"{column} must contain finite positive values")
    return frame.sort_values(["date", "stock_code"]).reset_index(drop=True)


def read_prices(path: Path):
    import pandas as pd

    return _validate_prices_frame(pd.read_csv(path, dtype={"stock_code": str}))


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
    ic_on_grid = ic.reindex(grid)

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
        ic_mean = _opt_float(series[np.isfinite(series)].mean()) if hac.n_valid else None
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

    if any(p is not None for p in raw_p_values):
        conservative_p = [1.0 if p is None else float(p) for p in raw_p_values]
        adjusted = [
            None if raw_p is None else adj_p
            for raw_p, adj_p in zip(
                raw_p_values,
                adjust_pvalues(conservative_p, method="holm").tolist(),
                strict=True,
            )
        ]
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


def _reject_workspace_output_path(value: Any, *, field_name: str) -> None:
    if value is None:
        return
    raw = value.as_posix() if isinstance(value, PurePath) else str(value)
    normalized = raw.strip().replace("\\", "/")
    if normalized == "@workspace" or normalized.startswith("@workspace/"):
        raise ValueError(
            f"@workspace/ prefix is read-only and disallowed for output field {field_name}: {value!r}"
        )


def _validate_bar_output_workspace_fields(args: argparse.Namespace) -> None:
    _reject_workspace_output_path(getattr(args, "output_dir", None), field_name="--output-dir")
    _reject_workspace_output_path(getattr(args, "output_root", None), field_name="--output-root")
    _reject_workspace_output_path(getattr(args, "results_db", None), field_name="--results-db")
    raw_cfg = getattr(args, "config", None)
    if isinstance(raw_cfg, (str, Path)) and str(raw_cfg).strip():
        cfg_path = Path(str(raw_cfg)).expanduser()
        if cfg_path.is_file():
            try:
                loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                loaded = None
            if isinstance(loaded, Mapping):
                ts_block = loaded.get("time_series_analysis")
                sections = (loaded, ts_block) if isinstance(ts_block, Mapping) else (loaded,)
                for section in sections:
                    for key in ("output_dir", "output_root", "results_db"):
                        _reject_workspace_output_path(section.get(key), field_name=key)


def _prepare_single_factor_inputs(
    config_path: Path, output_dir: Path | None, *, overwrite: bool,
    causal_gate_window_years: float | str | None = None,
) -> tuple[Path, dict[str, Any], list[int], int, int, Path | None, Any, Path, Any, Path]:
    from backtest_and_analysis.alphalens_runner import InsufficientCrossSectionAssets
    from utils.trading_calendar import load_trading_calendar

    config_path = _readable_file(Path(config_path))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("config must be a JSON object with input_csv, factor_file and factor_class")
    from utils.causal_gate_window import resolve_gate_window

    if (years := resolve_gate_window(config, causal_gate_window_years)) is not None:
        config["causal_gate_window_years"] = years
    keys = ("input_csv", "factor_file", "factor_class")
    if output_dir is None and "output_dir" in config:
        keys += ("output_dir",)
    for key in keys:
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f"{key} must be a non-empty string; set it in the config")
    relative = lambda key: (
        _resolve_workspace_ref(config[key])
        if str(config[key]) == "@workspace" or str(config[key]).startswith("@workspace/")
        else (config_path.parent / Path(config[key]).expanduser()).resolve()
    )
    periods = config.get("periods", [1, 5, 10])
    lag = config.get("execution_lag", 1)
    quantiles = config.get("n_quantiles", 5)
    if not isinstance(periods, list) or not periods or any(type(p) is not int or p < 1 for p in periods):
        raise ValueError("periods must be a non-empty list of positive integers, e.g. [1, 5]")
    if type(lag) is not int or lag < 0:
        raise ValueError("execution_lag must be a nonnegative integer")
    if type(quantiles) is not int or quantiles < 2:
        raise ValueError("n_quantiles must be an integer >= 2")
    _reject_workspace_output_path(output_dir, field_name="--output-dir")
    if "output_dir" in config:
        _reject_workspace_output_path(config.get("output_dir"), field_name="output_dir")
    target = Path(output_dir) if output_dir is not None else (
        (config_path.parent / Path(config["output_dir"]).expanduser()) if "output_dir" in config else None
    )
    if target is not None:
        target = check_output_directory(target, overwrite=overwrite)
    cal_keys = [key for key in ("calendar_file", "calendar_duckdb_path") if config.get(key)]
    if len(cal_keys) != 1:
        raise ValueError("Set exactly one of calendar_file or calendar_duckdb_path; prices do not define sessions")
    cal_key = cal_keys[0]
    if not isinstance(config[cal_key], str) or not config[cal_key].strip():
        raise ValueError(f"{cal_key} must be a non-empty path")
    cal_path = _readable_file(relative(cal_key))
    calendar = _load_calendar_file(cal_path) if cal_key == "calendar_file" else load_trading_calendar(duckdb_path=cal_path)
    if str(config["input_csv"]).startswith("@snapshot"):
        tbl = config["input_csv"].split(":", 1)[1] if ":" in config["input_csv"] else "price_data_daily"
        frame = _validate_prices_frame(_read_snapshot_table(tbl))
        prices = _snapshot_root_from_env() or Path(config["input_csv"])
    else:
        prices = _readable_file(relative("input_csv"))
        frame = read_prices(prices)
    if int(frame.stock_code.nunique()) < 2:
        raise InsufficientCrossSectionAssets()
    calendar.validate_coverage(frame.date.min(), frame.date.max())
    factor_path = _readable_file(relative("factor_file"))
    return config_path, config, periods, lag, quantiles, target, calendar, prices, frame, factor_path


def analyze(
    config_path: Path, output_dir: Path | None = None, *, overwrite: bool = False, dry_run: bool = False,
    causal_gate_window_years: float | str | None = None,
) -> dict[str, Any]:
    import inspect

    import duckdb
    import pandas as pd
    from backtest_and_analysis.alphalens_runner import AlphalensRunner
    from backtest_and_analysis.factor_loader import FactorLoader
    from utils.local_outputs import new_run_directory, stage_demo_output, write_json

    _restore_public_config_in_worker()
    config_path, config, periods, lag, quantiles, target, calendar, prices, frame, factor_path = (
        _prepare_single_factor_inputs(config_path, output_dir, overwrite=overwrite,
                                      causal_gate_window_years=causal_gate_window_years)
    )
    assets = int(frame.stock_code.nunique())
    if dry_run:
        if factor_path.suffix != ".py" or not config["factor_class"].isidentifier():
            raise ValueError("factor_file must be a .py file and factor_class a Python class name")
        compile(factor_path.read_bytes(), str(factor_path), "exec")
        return _plan(config=str(config_path), input_csv=str(prices), factor_file=str(factor_path),
                     factor=config["factor_class"], rows=len(frame), assets=assets,
                     calendar_id=calendar.calendar_id, calendar_sha256=calendar.fingerprint,
                     periods=periods, execution_lag=lag, n_quantiles=quantiles,
                     **({"causal_gate_window_years": config["causal_gate_window_years"]}
                        if config.get("causal_gate_window_years") is not None else {}),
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
        factor_kwargs: dict[str, Any] = {
            "stock_pool": sorted(frame.stock_code.unique()),
            "db_backend": "duckdb",
            "pit_enabled": True,
        }
        parameters = inspect.signature(classes[0].__init__).parameters
        if "session_calendar" in parameters:
            factor_kwargs["session_calendar"] = calendar
        if str(config["input_csv"]).startswith("@snapshot") and "data_bindings" in parameters:
            factor_kwargs["data_bindings"] = {}
        factor = classes[0](
            connection, config["factor_class"],
            frame.date.min().strftime("%Y-%m-%d"), frame.date.max().strftime("%Y-%m-%d"),
            **factor_kwargs,
        )
        factor._require_causal_verification = True
        gate_report: dict[str, Any] | None = None
        if isinstance(factor, FactorBase):
            gate = verify_factor_causality(
                factor, on_failure="reject", apply_to_factor=True,
                causal_gate_window_years=config.get("causal_gate_window_years"),
            )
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
    horizons = (
        _cross_section_horizons(ic, periods, calendar)
        if isinstance(ic.index, pd.DatetimeIndex) and not ic.empty else []
    )
    if not any(row["valid_cross_sections"] for row in horizons):
        raise RuntimeError("Factor evaluation failed or returned no usable IC observations")
    isolated = target is None
    if target is None:
        target = new_run_directory(Path("outputs/daily"))
    metrics = {
        "factor": config["factor_class"],
        "rows": len(frame),
        "assets": assets,
        "periods": periods,
        "execution_lag": lag,
        "ic_mean": {row["period"]: row["mean_spearman_ic"] for row in horizons},
        "ic_observations": {row["period"]: row["valid_cross_sections"] for row in horizons},
        "calendar_id": calendar.calendar_id,
        "calendar_sha256": calendar.fingerprint,
        "return_definition": "price[t + lag + period] / price[t + lag] - 1",
        "causal_gate": gate_report,
        "horizons": horizons,
    }
    artifacts = {
        "output_dir": str(target),
        "summary_json": str(target / "summary.json"),
        "factor_values_csv": str(target / "factor_values.csv"),
    }
    summary = {
        **metrics,
        "output_dir": str(target),
        "metrics": metrics,
        "artifacts": artifacts,
    }
    with stage_demo_output(target, overwrite=overwrite or isolated) as staging:
        # PIT replay returns observed dates only. Show missing sessions in the daily export.
        sessions = calendar.sessions(frame.date.min(), frame.date.max()).rename("date")
        values.reindex(sessions).to_csv(staging / "factor_values.csv")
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


_REMOTE_NON_TEMPORAL: tuple[str, ...] = (
    "summary.json", "ir.csv", "mean_return_by_quantile.csv",
    "quantile_stats.csv", "ic_by_horizon.csv", "diagnostics_report.csv", "diagnostics_report.md",
    "output_bindings.json", "config/resolved.json", "run.json",
)
_REMOTE_ARTIFACT_SCHEMAS: dict[str, dict[str, list[str]]] = {
    "per_bar_labels.csv": {"date_columns": ["signal_timestamp", "signal_available_at"]},
}


def _snapshot_root_from_env() -> Path | None:
    raw = os.environ.get("QUANT_DATA_BINDINGS", "").strip()
    data = json.loads(raw) if raw else None
    if isinstance(data, dict) and data.get("input_backend") == "parquet_snapshot" and data.get("snapshot_root"):
        return Path(str(data["snapshot_root"]))
    return None


def _resolve_workspace_ref(value: str, *, resolve_leaf: bool = True) -> Path:
    ws_root = Path(__file__).resolve().parents[1].resolve()
    if value == "@workspace":
        return ws_root
    rel = value[len("@workspace/"):] if value.startswith("@workspace/") else value
    if "\x00" in rel or "\\" in rel or Path(rel).is_absolute() or rel.startswith("~") or ".." in rel.split("/"):
        raise ValueError(f"Path traversal rejected for @workspace/ reference: {value!r}")
    candidate = (ws_root / rel) if rel else ws_root
    resolved = candidate.resolve()
    if not resolved.is_relative_to(ws_root):
        raise ValueError(f"Path escapes workspace root: {value!r}")
    return resolved if resolve_leaf else candidate


def _read_snapshot_table(table_name: str):
    import pandas as pd

    snap_root = _snapshot_root_from_env()
    if snap_root is None:
        raise ValueError("Snapshot input requested without QUANT_DATA_BINDINGS parquet_snapshot configuration")
    manifest = json.loads((snap_root / "manifest.json").read_text(encoding="utf-8"))
    parts = [snap_root / entry["relpath"] for entry in manifest.get("files", ()) if entry.get("table") == table_name]
    if not parts:
        raise FileNotFoundError(f"Snapshot table {table_name!r} not found in {snap_root}")
    return pd.concat([pd.read_parquet(part) for part in parts], ignore_index=True)


_REMOTE_INPUT_DIR = "tools/_remote_inputs"
_BAR_INGEST_ARTIFACTS = {
    "summary.json": "summary", "per_bar_labels.csv": "per_bar_labels",
    "ic_by_horizon.csv": "ic_by_horizon", "quantile_stats.csv": "quantile_stats",
}


def _bundle_ingest_hashes(bundle: Any) -> dict[str, str]:
    arts = getattr(bundle, "artifacts", ()) if bundle is not None else ()
    return {kind: e.sha256 for e in arts if (kind := _BAR_INGEST_ARTIFACTS.get(getattr(e, "relpath", "")))}


def _ingest_bundle_results_db(db_path: Path, target_dir: Path, bundle: Any, job_id: str) -> dict[str, Any]:
    from backtest_and_analysis.bar_evaluation import ingest_evaluation

    rc = ingest_evaluation(db_path, evaluation_dir=target_dir, expected_hashes=_bundle_ingest_hashes(bundle), run_id=job_id)
    return {"path": str(rc.db_path), "identity_hash": rc.identity_hash, "status": rc.status}


def _ensure_remote_enabled_for_cli(config_path: Path | str | None = None) -> None:
    from tools.agent_harness.handlers.remote import _audit_explicit_input_file
    from tools.remote.backend import ensure_remote_enabled
    from tools.remote.contracts import RemoteDisabledError, RemoteExecutionError, SecurityAuditError

    fix = "Unset ALPHAKILN_DISABLE_REMOTE (or remove remote.disabled / disable_remote from configuration) or use --executor local."
    cfg_fix = "Fix or remove the invalid ALPHAKILN_DISABLE_REMOTE / ALPHAKILN_CONFIG / remote configuration."
    try:
        ensure_remote_enabled()
        if config_path is not None:
            audited_cfg = _audit_explicit_input_file(
                config_path, allowed_exts={".json", ".yaml", ".yml"}, label="config", base_dirs=(Path.cwd(),),
            )
            ensure_remote_enabled(config=audited_cfg)
    except RemoteDisabledError as exc:
        raise CommandError(exc.code, str(exc), fix, exit_code=2) from exc
    except SecurityAuditError:
        raise
    except (RemoteExecutionError, ValueError, OSError) as exc:
        raise CommandError("remote_config_invalid", str(exc), cfg_fix, exit_code=2) from exc


def _colab_backend(remote_dir: str | None):
    from tools.remote.backend import ColabDriveBackend, ensure_remote_enabled
    from tools.remote.bundle_import import RemoteBundleImporter
    from tools.remote.manifest import read_result_bundle

    ensure_remote_enabled()

    class _PublicBundleImporter(RemoteBundleImporter):
        """Stateless adapter injecting public temporal schemas and optional results_db ingestion."""

        @staticmethod
        def _opts(kwargs: dict[str, Any]) -> dict[str, Any]:
            out = dict(kwargs)
            ctx = out.get("expected_output_context")
            if not isinstance(ctx, Mapping):
                job = out.get("expected_job")
                ctx = getattr(job, "output_context", None) if job is not None else None
            is_ts = isinstance(ctx, Mapping) and ctx.get("command") == "time-series-analysis"
            base_nt = tuple(p for p in _REMOTE_NON_TEMPORAL if not (is_ts and p == "summary.json"))
            base_sc = {**_REMOTE_ARTIFACT_SCHEMAS, **({"summary.json": {"date_columns": ["end_date"]}} if is_ts else {})}
            out["non_temporal_artifacts"] = (*base_nt, *tuple(out.get("non_temporal_artifacts") or ()))
            out["artifact_schemas"] = {**base_sc, **dict(out.get("artifact_schemas") or {})}
            return out

        def verify_bundle(self, bundle_dir: Path, **kwargs: Any):
            return super().verify_bundle(bundle_dir, **self._opts(kwargs))

        def import_bundle(self, bundle_dir: Path, target_dir: Path, **kwargs: Any) -> dict[str, Any]:
            kw = dict(kwargs)
            db_path = kw.pop("results_db", None)
            run_id = kw.pop("ingest_run_id", "")
            out = super().import_bundle(bundle_dir, target_dir, **self._opts(kw))
            if db_path is not None:
                bpath = next((Path(bundle_dir) / n for n in ("bundle.json", "result_bundle.json") if (Path(bundle_dir) / n).is_file()), None)
                bundle = read_result_bundle(bpath, verify_hash=False) if bpath is not None else None
                out["results_db"] = _ingest_bundle_results_db(Path(db_path), target_dir, bundle, run_id)
            return out

    return ColabDriveBackend(remote_dir=remote_dir, importer=_PublicBundleImporter())


def _stage_runtime_source(stage_root: Path) -> list[str]:
    from tools.remote.manifest import is_allowed_source_path
    from tools.remote.pack import resolve_runtime_include_paths

    package_root = Path(__file__).resolve().parents[1]
    include_paths = list(resolve_runtime_include_paths(package_root))
    for rel in include_paths:
        src = package_root / rel
        candidates = [Path(rel)] if src.is_file() else [
            Path(dp).relative_to(package_root) / fn
            for dp, dns, fns in os.walk(src, topdown=True, followlinks=False)
            for _ in [dns.__setitem__(slice(None), [d for d in sorted(dns) if d != "__pycache__" and not (Path(dp) / d).is_symlink()])]
            for fn in sorted(fns)
        ]
        for item in candidates:
            item_rel = item.as_posix()
            if is_allowed_source_path(item_rel, root_dir=package_root, mode="general"):
                dst = stage_root / item_rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(package_root / item_rel, dst)
    return include_paths


def _effective_wait_sec(wait: bool, wait_sec: float | None) -> float:
    if wait_sec is not None:
        if wait_sec < 0 or not math.isfinite(wait_sec):
            raise ValueError("--wait-sec must be a finite number >= 0")
        return float(wait_sec)
    return 300.0 if wait else 0.0


def _remote_next_actions(job_id: str, state: str) -> list[str]:
    actions = {
        "submitted": f"Wait for a Colab worker to process {job_id}, then run alphakiln remote status {job_id} or alphakiln remote collect {job_id}.",
        "running": f"Wait for a Colab worker to process {job_id}, then run alphakiln remote status {job_id} or alphakiln remote collect {job_id}.",
        "collected": f"Run alphakiln remote collect {job_id} to verify and import artifacts.",
        "imported": "Inspect summary.json and imported artifacts in output_dir.",
        "expired": f"Lease expired for {job_id}; re-submit the job or check worker logs.",
    }
    return [actions.get(state, f"Inspect error details for {job_id} and re-submit after fixing any issues.")]


def _add_remote_arguments(parser: argparse.ArgumentParser) -> None:
    specs = (
        ("--executor", {"choices": ("local", "colab"), "default": "local", "help": "Execution backend: local (default) or colab"}),
        ("--remote-dir", {"default": None, "help": "Remote Drive sync directory (default: ALPHAKILN_REMOTE_DIR / QUANT_REMOTE_DIR)"}),
        ("--wait", {"action": argparse.BooleanOptionalAction, "default": False, "help": "Wait for remote completion and collect outputs"}),
        ("--wait-sec", {"type": float, "default": None, "help": "Maximum seconds to poll when waiting for a remote job"}),
    )
    for flag, opts in specs:
        if flag not in parser._option_string_actions:
            parser.add_argument(flag, **opts)


def _collect_payload(
    backend: Any, job_id: str, target_dir: Path, *, results_db: str | None = None, allow_overwrite: bool = False,
) -> dict[str, Any]:
    req_target = Path(target_dir).expanduser().resolve()
    entry = backend.ledger.get(job_id) if hasattr(backend, "ledger") else None
    rec_raw = (
        entry.metadata.get("target_dir")
        if (entry is not None and entry.state.value == "imported" and isinstance(entry.metadata, Mapping))
        else None
    )
    rec_target = Path(rec_raw).expanduser().resolve() if isinstance(rec_raw, str) and rec_raw.strip() else None
    if rec_target is not None and req_target != rec_target:
        raise CommandError(
            "remote_collect_target_mismatch",
            f"Job {job_id!r} was already imported at {rec_target}; cannot re-collect to {req_target}.",
            f"Re-run alphakiln remote collect {job_id} without --output-dir or with --output-dir {rec_target}.",
            exit_code=2,
        )
    db_path: Path | None = None
    if results_db:
        from tools.agent_harness.handlers.time_series import _validate_bar_output_paths
        from backtest_and_analysis.bar_evaluation.validation import _validate_db_target_path

        db_path = _validate_db_target_path(Path(results_db).expanduser().resolve())
        _validate_bar_output_paths(db_path, req_target, None, req_target)
    import_kw: dict[str, Any] = {"allow_overwrite": bool(allow_overwrite)}
    if db_path is not None:
        import_kw.update(results_db=str(db_path), ingest_run_id=job_id)
    try:
        res = backend.collect(job_id, req_target, import_kwargs=import_kw)
    except ValueError as exc:
        if "already imported" in str(exc):
            hint = (
                f"Re-run alphakiln remote collect {job_id} without --output-dir or with --output-dir {rec_target}."
                if rec_target is not None else f"Omit --output-dir when re-collecting {job_id}."
            )
            raise CommandError("remote_collect_target_mismatch", str(exc), hint, exit_code=2) from exc
        raise
    if not res.ok:
        code = "remote_job_not_ready" if res.state in {"submitted", "running"} else "remote_job_failed"
        raise CommandError(code, res.error or f"Remote job {job_id!r} is in state {res.state!r}.",
                           f"Run alphakiln remote status {job_id} and wait for completion before collecting.", exit_code=1)
    auth_raw = res.payload.get("target_dir") if isinstance(res.payload, Mapping) else None
    auth_dir = Path(str(auth_raw)).expanduser().resolve() if isinstance(auth_raw, str) and auth_raw.strip() else (rec_target or req_target)
    payload: dict[str, Any] = {
        "job_id": res.job_id, "executor": res.executor, "status": res.state, "remote_dir": str(backend.remote_dir),
        "output_dir": str(auth_dir), "artifacts": list(res.artifacts), "already_imported": res.already_imported,
        "bundle_id": res.bundle.bundle_id if res.bundle else None, "next_actions": _remote_next_actions(res.job_id, res.state),
    }
    if (summary_path := auth_dir / "summary.json").is_file():
        payload["summary"] = json.loads(summary_path.read_text(encoding="utf-8"))
    if isinstance(res.payload.get("results_db"), dict) and not res.already_imported:
        payload["results_db"] = res.payload["results_db"]
    elif db_path is not None:
        payload["results_db"] = _ingest_bundle_results_db(db_path, auth_dir, res.bundle, res.job_id)
    return payload


def _status_payload(backend: Any, st: Any) -> dict[str, Any]:
    return {
        "job_id": st.job_id, "executor": st.executor, "status": st.state, "remote_dir": str(backend.remote_dir),
        "worker_id": st.worker_id, "lease_expires_at": st.lease_expires_at, "bundle_id": st.bundle_id,
        "error": st.error, "updated_at": st.updated_at, "next_actions": _remote_next_actions(st.job_id, st.state),
    }


_CALENDAR_OVERRIDES_REL = "markets/_shared/calendar_overrides.yaml"


def _approved_public_remote_config_rels() -> tuple[str, ...]:
    from slots import approved_public_remote_configs

    return (f"config/{_CALENDAR_OVERRIDES_REL}", *approved_public_remote_configs())


def _load_approved_public_remote_configs(repo_root: Path) -> dict[str, bytes]:
    from tools.remote.contracts import SecurityAuditError, validate_relative_path
    from tools.remote.manifest import _check_symlink_chain
    from tools.remote.pack import _validate_approved_config_bytes

    cfg_dir = repo_root / "config"
    if cfg_dir.is_symlink():
        raise SecurityAuditError("Approved config root must not be a symlink: config")
    try:
        st_cfg = cfg_dir.lstat()
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise SecurityAuditError(f"Approved config root unreadable: config ({type(exc).__name__})") from None
    if not stat.S_ISDIR(st_cfg.st_mode):
        raise SecurityAuditError("Approved config root must be a directory: config")

    root_resolved = repo_root.resolve()
    approved: dict[str, bytes] = {}
    for cfg_rel in _approved_public_remote_config_rels():
        norm = validate_relative_path(cfg_rel, error_cls=SecurityAuditError)
        if (sym_reason := _check_symlink_chain(repo_root, norm)) is not None:
            raise SecurityAuditError(f"Approved config asset failed symlink check: {norm} ({sym_reason})")
        cand = repo_root / norm
        try:
            st = cand.lstat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise SecurityAuditError(f"Approved config asset unreadable: {norm} ({type(exc).__name__})") from None
        if not stat.S_ISREG(st.st_mode):
            raise SecurityAuditError(f"Approved config asset must be a regular file: {norm}")
        if not cand.resolve(strict=True).is_relative_to(root_resolved):
            raise SecurityAuditError(f"Approved config asset escapes repo root: {norm}")
        raw_bytes = cand.read_bytes()
        _validate_approved_config_bytes(norm, raw_bytes)
        approved[f"public_config/{norm.removeprefix('config/')}"] = raw_bytes
    return approved


def _restore_public_config_in_worker() -> None:
    if _snapshot_root_from_env() is None:
        return
    ws_root = Path(__file__).resolve().parents[1]
    pub_cfg = ws_root / _REMOTE_INPUT_DIR / "public_config"
    if pub_cfg.is_dir():
        (ws_root / "config").mkdir(exist_ok=True)
        for src in sorted(p for p in pub_cfg.rglob("*") if p.is_file()):
            dst = ws_root / "config" / src.relative_to(pub_cfg)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)


def _submit_colab_job(
    *, command: str, job_prefix: str, remote_dir: str | None, dry_run: bool, wait_sec: float,
    remote_argv: Sequence[str], date_window: dict[str, str],
    export_kwargs: dict[str, Any] | None = None,
    prepare_snapshot: Any = None,
    input_files: dict[str, str | bytes], target_dir: Path | None,
    output_root: Path | None = None, results_db: str | None = None, overwrite: bool = False,
) -> dict[str, Any]:
    from tools.remote.contracts import JobSpec
    from utils.code_version import resolve_code_version

    all_inputs = dict(input_files)
    repo_root = Path(__file__).resolve().parents[1]
    code_version = resolve_code_version(repo_root)[0]
    for cfg_key, cfg_bytes in _load_approved_public_remote_configs(repo_root).items():
        all_inputs.setdefault(cfg_key, cfg_bytes)

    job_id = f"{job_prefix}-{uuid.uuid4().hex[:12]}"
    resolved_target = target_dir or (output_root / job_id if output_root is not None else None)
    backend = _colab_backend(remote_dir)
    with TemporaryDirectory(prefix=f"alphakiln-{job_prefix}-") as tmp_dir:
        base_tmp = Path(tmp_dir)
        src_root, snap_dir = base_tmp / "ws", base_tmp / "snap"
        src_root.mkdir(parents=True, exist_ok=True)
        binding_hash: str | None = None
        profile_hash: str | None = None
        if prepare_snapshot is not None:
            binding_hash, profile_hash = prepare_snapshot(snap_dir, all_inputs)
        include_paths = _stage_runtime_source(src_root)
        inputs_dir = src_root / _REMOTE_INPUT_DIR
        inputs_dir.mkdir(parents=True, exist_ok=True)
        authorized: list[str] = []
        from tools.remote.contracts import SecurityAuditError, validate_relative_path
        from tools.remote.manifest import classify_source_path

        for rel, content in all_inputs.items():
            auth_rel = f"{_REMOTE_INPUT_DIR}/{rel}"
            validate_relative_path(auth_rel, error_cls=SecurityAuditError)
            ok, reason, _ = classify_source_path(auth_rel, mode="general", authorized_files=(auth_rel,))
            if not ok:
                raise SecurityAuditError(f"Disallowed staged input {auth_rel!r}: {reason}")
            dest = inputs_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content) if isinstance(content, bytes) else dest.write_text(content, encoding="utf-8")
            authorized.append(auth_rel)
        out_ctx = {"command": command, "overwrite": bool(overwrite),
                   "quantation_code_version": code_version,
                   **({"target_dir": str(resolved_target)} if resolved_target is not None else {}),
                   **({"results_db": str(results_db)} if results_db else {})}
        spec = JobSpec(
            job_id=job_id, command="tools.demo_cli", argv=tuple(remote_argv), executor="colab",
            source_hash="pending", binding_hash=binding_hash, profile_hash=profile_hash, output_context=out_ctx,
            date_window=date_window, created_at=datetime.now(timezone.utc).isoformat(),
        )
        submit_kw: dict[str, Any] = {"snapshot_dir": snap_dir} if prepare_snapshot is not None else {"export_kwargs": export_kwargs or {}}
        submission = backend.submit(
            spec, dry_run=dry_run, source_root=src_root,
            pack_kwargs={"authorized_files": authorized, "include_paths": [*include_paths, _REMOTE_INPUT_DIR]},
            **submit_kw,
        )
    if dry_run:
        return _plan(
            executor="colab", remote_dir=str(backend.remote_dir), job_id=submission.job_id, state=submission.state,
            command=command, audit_summary=submission.audit_summary,
            snapshot_manifest=submission.snapshot_manifest.to_dict() if submission.snapshot_manifest else None,
        )
    status = backend.poll(submission.job_id, wait_sec=wait_sec)
    if status.state in {"collected", "imported"}:
        return _collect_payload(
            backend, submission.job_id, resolved_target or (Path("outputs/remote") / submission.job_id),
            results_db=results_db, allow_overwrite=overwrite,
        )
    if status.state in {"failed", "expired", "cancelled"}:
        raise CommandError("remote_job_failed", status.error or f"Remote job {submission.job_id!r} ended in state {status.state!r}.",
                           f"Run alphakiln remote status {submission.job_id} to inspect failure details.", exit_code=1)
    return {
        "executor": "colab", "status": status.state, "job_id": submission.job_id, "remote_dir": str(backend.remote_dir),
        "remote_job_dir": submission.remote_job_dir, "worker_id": status.worker_id, "lease_expires_at": status.lease_expires_at,
        "snapshot_id": submission.snapshot_manifest.snapshot_id if submission.snapshot_manifest else None,
        "next_actions": _remote_next_actions(submission.job_id, status.state),
    }


def _audit_single_factor_colab_inputs(raw_config_path: Path) -> Path | None:
    from tools.agent_harness.handlers.remote import _audit_explicit_input_file
    from tools.remote.contracts import SecurityAuditError
    from tools.remote.manifest import DEFAULT_MAX_SOURCE_FILE_BYTES

    cfg_path = _audit_explicit_input_file(
        raw_config_path, allowed_exts={".json", ".yaml", ".yml"}, label="config", base_dirs=(Path.cwd(),),
    )
    try:
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(raw_cfg, Mapping):
        return None
    pkg_root = Path(__file__).resolve().parents[1]

    def _raw_cand(raw_val: str) -> tuple[str | Path, tuple[Path, ...]]:
        if raw_val == "@workspace" or raw_val.startswith("@workspace/"):
            return _resolve_workspace_ref(raw_val, resolve_leaf=False), ()
        return raw_val, (cfg_path.parent,)

    audited_factor: Path | None = None
    for key, exts, limit in (
        ("factor_file", {".py"}, DEFAULT_MAX_SOURCE_FILE_BYTES),
        ("calendar_file", {".json"}, DEFAULT_MAX_SOURCE_FILE_BYTES),
    ):
        if isinstance(rv := raw_cfg.get(key), str) and rv.strip():
            cand, bases = _raw_cand(rv)
            res = _audit_explicit_input_file(cand, allowed_exts=exts, label=key, max_bytes=limit, base_dirs=bases)
            if key == "factor_file":
                audited_factor = res
    if isinstance(rv := raw_cfg.get("input_csv"), str) and rv.strip() and not rv.startswith("@snapshot"):
        cand, bases = _raw_cand(rv)
        _audit_explicit_input_file(cand, allowed_exts={".csv"}, label="input_csv", max_bytes=256 * 1024 * 1024, base_dirs=bases)
    if isinstance(rv := raw_cfg.get("calendar_duckdb_path"), str) and rv.strip():
        cand, bases = _raw_cand(rv)
        p = Path(str(cand)).expanduser()
        raw_p = p if p.is_absolute() else (bases[0] / p)
        if any(anc.is_symlink() for anc in (raw_p, *raw_p.parents) if str(anc) not in {"/var", "/tmp", "/etc"}):
            raise SecurityAuditError(f"Symlink rejected for calendar_duckdb_path: {raw_p}")
    return audited_factor


def _preflight_audit_public_ts_inputs(args: argparse.Namespace) -> dict[str, Path]:
    from tools.agent_harness.handlers.remote import _audit_explicit_input_file
    from tools.remote.manifest import DEFAULT_MAX_SOURCE_FILE_BYTES

    audited: dict[str, Path] = {}
    raw_cfg_map: Mapping[str, Any] = {}
    cwd = Path.cwd()
    cfg_p: Path | None = None
    if raw_cfg_arg := str(getattr(args, "config", "") or "").strip():
        cfg_p = _audit_explicit_input_file(raw_cfg_arg, allowed_exts={".json", ".yaml", ".yml"}, label="config", base_dirs=(cwd,))
        audited["cli:config"] = cfg_p
        try:
            loaded = json.loads(cfg_p.read_text(encoding="utf-8"))
            if isinstance(loaded, Mapping):
                ts_blk = loaded.get("time_series_analysis")
                raw_cfg_map = {**loaded, **(ts_blk if isinstance(ts_blk, Mapping) else {})}
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            raw_cfg_map = {}
    pkg_root = Path(__file__).resolve().parents[1]
    ts_cfg_bases = (*((cfg_p.parent,) if cfg_p is not None else ()), cwd)
    slot_cfg_bases = (*ts_cfg_bases, pkg_root)
    cwd_bases = (cwd,)
    cli_bases = {"factor": cwd_bases, "bars_csv": cwd_bases, "factors_csv": cwd_bases, "slot": cwd_bases}
    cfg_bases = {
        "factor_file": ts_cfg_bases, "bars_csv": ts_cfg_bases, "factors_csv": ts_cfg_bases,
        "calendar_overrides_path": ts_cfg_bases, "slot": slot_cfg_bases, "slot_config": slot_cfg_bases,
    }
    rules = (
        ("factor", {".py"}, DEFAULT_MAX_SOURCE_FILE_BYTES, False),
        ("factor_file", {".py"}, DEFAULT_MAX_SOURCE_FILE_BYTES, False),
        ("bars_csv", {".csv", ".parquet"}, 256 * 1024 * 1024, False),
        ("factors_csv", {".csv", ".parquet"}, 256 * 1024 * 1024, False),
        ("calendar_overrides_path", {".json", ".yaml", ".yml"}, DEFAULT_MAX_SOURCE_FILE_BYTES, False),
        ("slot", {".json", ".yaml", ".yml"}, DEFAULT_MAX_SOURCE_FILE_BYTES, True),
        ("slot_config", {".json", ".yaml", ".yml"}, DEFAULT_MAX_SOURCE_FILE_BYTES, True),
    )
    cli_map = vars(args)
    for key, exts, limit, allow_jq in rules:
        for src_name, src_map, base_map in (("cli", cli_map, cli_bases), ("cfg", raw_cfg_map, cfg_bases)):
            if key not in base_map:
                continue
            val = src_map.get(key)
            if isinstance(val, str) and val.strip() and not (allow_jq and val.strip() == "jq_ashare_local"):
                raw_target: str | Path = val
                if src_name == "cfg" and (val.strip() == "@workspace" or val.strip().startswith("@workspace/")):
                    raw_target = _resolve_workspace_ref(val.strip(), resolve_leaf=False)
                audited[f"{src_name}:{key}"] = _audit_explicit_input_file(
                    raw_target, allowed_exts=exts, label=key, max_bytes=limit, base_dirs=base_map[key],
                )
    return audited


def _flat_calendar_overrides_yaml(path: Path) -> bytes:
    """Resolve and schema-validate YAML calendar overrides into the bytes staged for the worker."""
    from pydantic import ValidationError
    from tools.agent_harness.handlers.remote import _dump_yaml_bytes, _load_structured_mapping
    from tools.remote.contracts import SecurityAuditError
    from utils.config.lint import _format_validation_errors
    from utils.config.schemas.markets import CalendarOverridesConfig

    data = _load_structured_mapping(path, label="calendar_overrides_path")
    try:
        CalendarOverridesConfig.model_validate(data)
    except ValidationError as exc:
        raise SecurityAuditError(
            f"calendar_overrides_path failed validation (SCHEMA_VALIDATION_ERROR: {_format_validation_errors(exc)})"
        ) from None
    return _dump_yaml_bytes(data)


def _submit_single_factor_colab(args: argparse.Namespace) -> dict[str, Any]:
    from tools.agent_harness.handlers.remote import _assert_audited

    _ensure_remote_enabled_for_cli(getattr(args, "config", None))
    audited_factor = _audit_single_factor_colab_inputs(args.config)
    wait_sec = _effective_wait_sec(args.wait, args.wait_sec)
    _, config, periods, lag, quantiles, target, calendar, prices, frame, factor_path = (
        _prepare_single_factor_inputs(args.config, args.output_dir, overwrite=args.overwrite,
                                      causal_gate_window_years=getattr(args, "causal_gate_window_years", None))
    )
    factor_path = _assert_audited(factor_path, audited_factor, "factor_file")
    if factor_path.suffix != ".py" or not config["factor_class"].isidentifier():
        raise ValueError("factor_file must be a .py file and factor_class a Python class name")
    compile(factor_path.read_bytes(), str(factor_path), "exec")
    start_str, end_str = frame["date"].min().strftime("%Y-%m-%d"), frame["date"].max().strftime("%Y-%m-%d")
    remote_cfg = {
        "input_csv": "@snapshot:price_data_daily", "factor_file": "factor.py",
        "factor_class": config["factor_class"], "calendar_file": "calendar.json",
        "periods": periods, "execution_lag": lag, "n_quantiles": quantiles,
    }
    if config.get("causal_gate_window_years") is not None:
        remote_cfg["causal_gate_window_years"] = config["causal_gate_window_years"]
    cal_sessions = calendar.sessions()
    cal_start = calendar.start.strftime("%Y-%m-%d") if getattr(calendar, "start", None) is not None else start_str
    cal_end = calendar.end.strftime("%Y-%m-%d") if getattr(calendar, "end", None) is not None else end_str
    calendar_json = json.dumps({
        "calendar_id": calendar.calendar_id, "start_date": cal_start, "end_date": cal_end,
        "sessions": [ts.strftime("%Y-%m-%d") for ts in cal_sessions],
    })
    return _submit_colab_job(
        command="single-factor-analysis", job_prefix="sfa", remote_dir=args.remote_dir,
        dry_run=args.dry_run, wait_sec=wait_sec,
        remote_argv=("single-factor-analysis", "--config", f"@workspace/{_REMOTE_INPUT_DIR}/config.json", "--output-dir", "@output", "--overwrite"),
        date_window={"start": start_str, "feature_end": end_str, "label_end": end_str},
        export_kwargs={"frames": {"price_data_daily": frame}},
        input_files={"config.json": json.dumps(remote_cfg), "factor.py": factor_path.read_bytes(), "calendar.json": calendar_json},
        target_dir=target, overwrite=bool(args.overwrite),
    )


def _submit_time_series_colab(args: argparse.Namespace) -> dict[str, Any]:
    _ensure_remote_enabled_for_cli(getattr(args, "config", None))
    import pandas as pd
    from tools.agent_harness.handlers import remote as remote_handler, time_series as ts_handler
    from tools.agent_harness.handlers.remote import _assert_audited
    from tools.agent_harness.time_series_analysis import resolve_slot_request
    from utils.market_db import market_db_sidecar_path
    from utils.market_db.research import same_database

    audited = _preflight_audit_public_ts_inputs(args)
    wait_sec = _effective_wait_sec(args.wait, args.wait_sec)
    preflight_args = argparse.Namespace(**vars(args))
    preflight_args.dry_run, preflight_args.json_out = True, ""
    with ExitStack() as output:
        dry_res = ts_handler._handle_time_series_analysis(preflight_args, public_output=output, write_dry_run=False)
    if not dry_res.ok:
        return dry_res.to_dict()

    with ExitStack() as output:
        cfg_path, cfg, cfg_err, guard_cfg = ts_handler._build_ts_effective_config(args, public_output=output)
        if cfg_err is not None:
            raise cfg_err
        ts_handler._resolve_public_config_paths(
            cfg, config_dir=cfg_path.parent if cfg_path is not None else None,
        )
        target, guarded_dest = ts_handler._resolve_ts_explicit_destination(
            args, guard_cfg, Path("."), set(), public_output=output, enforce_overwrite=True,
        )
        diag_ov = getattr(args, "diagnostics_report", None)
        diag = bool(guard_cfg.get("diagnostics_report") is True if diag_ov is None else diag_ov)
        raw_db, cli_db, guarded_db = ts_handler._resolve_ts_results_db(
            args, guard_cfg, Path("."), guarded_dest, diagnostics_requested=diag, public_output=output,
        )
        results_db_path = ts_handler._finalize_ts_config_and_results_db(args, cfg, raw_db, cli_db, guarded_db)
        if diag_ov is not None:
            cfg["diagnostics_report"] = bool(diag_ov)
    raw_root = getattr(args, "output_root", None) or cfg.get("output_root")
    out_root = Path(raw_root).expanduser().resolve() if raw_root else None
    results_db = str(results_db_path) if results_db_path is not None else None
    for k in ("output_dir", "output_root", "results_db"):
        cfg.pop(k, None)

    from backtest_and_analysis.time_series import sha256_file

    logical_cfg = json.loads(json.dumps(cfg))
    input_files: dict[str, str | bytes] = {}
    if isinstance(cfg.get("factor_file"), str) and cfg["factor_file"].strip():
        factor_src = _assert_audited(
            Path(cfg["factor_file"]).expanduser().resolve(),
            audited.get("cli:factor") or audited.get("cfg:factor_file"),
            "factor_file",
        )
        input_files["factor.py"] = factor_src.read_bytes()
        cfg["factor_file"] = f"@workspace/{_REMOTE_INPUT_DIR}/factor.py"

    export_kw, prepare_snap = None, None
    id_override: dict[str, Any] = {"remove_keys": ["_remote_slot_meta"]}
    if cfg.get("bars_csv"):
        csv_sources, date_columns, bounds, logical_hashes = {}, {}, [], {}
        date_candidates = ("date", "trade_date", "session_date", "session_id", "timestamp_utc", "datetime", "timestamp", "time")
        for key, tbl in (("bars_csv", "bars"), ("factors_csv", "factors")):
            if isinstance(cfg.get(key), str) and cfg[key].strip():
                csv_path = _assert_audited(
                    Path(cfg[key]).expanduser().resolve(),
                    audited.get(f"cli:{key}") or audited.get(f"cfg:{key}"),
                    key,
                )
                csv_sources[tbl], logical_hashes[str(csv_path)] = csv_path, sha256_file(csv_path)
                with csv_path.open("r", encoding="utf-8", newline="") as fh:
                    header = next(csv.reader(fh), [])
                if (dcol := next((c for c in date_candidates if c in header), None)) is not None:
                    if dcol not in date_candidates[:-1]:
                        date_columns[tbl] = dcol
                    series = pd.to_datetime(pd.read_csv(csv_path, usecols=[dcol])[dcol], errors="raise")
                    bounds.append((series.min().strftime("%Y-%m-%d"), series.max().strftime("%Y-%m-%d")))
                cfg[key] = f"@snapshot:{tbl}"

        cal_name, cbi = cfg.get("calendar"), cfg.get("calendar_by_instrument")
        ov_path = audited.get("cfg:calendar_overrides_path")
        ov_yaml: bytes | None = None
        if ov_path is not None and ov_path.suffix.lower() in (".yaml", ".yml"):
            ov_yaml = _flat_calendar_overrides_yaml(ov_path)
            input_files["calendar_overrides.yaml"] = ov_yaml
            cfg["calendar_overrides_path"] = f"{_REMOTE_INPUT_DIR}/calendar_overrides.yaml"
        elif ov_path is not None:
            input_files["calendar_overrides.json"] = ov_path.read_bytes()
            cfg["calendar_overrides_path"] = f"{_REMOTE_INPUT_DIR}/calendar_overrides.json"
        else:
            pkg_ov = Path(__file__).resolve().parents[1] / "config" / _CALENDAR_OVERRIDES_REL
            ov_path = pkg_ov if pkg_ov.is_file() else None
        s, e = cfg.get("start_date"), cfg.get("end_date")
        cal_obj: Any = None
        cal_kw: dict[str, Any] = {
            k: str(v).strip()[:10]
            for k, v in (("start_date", s), ("end_date", e))
            if isinstance(v, str) and v.strip()
        }
        with ExitStack() as ov_stage:
            if ov_yaml is not None:
                # Build the client calendar from the staged bytes so its calendar_hash matches the worker.
                ov_path = Path(ov_stage.enter_context(TemporaryDirectory())) / "calendar_overrides.yaml"
                ov_path.write_bytes(ov_yaml)
            if ov_path is not None:
                cal_kw["overrides_path"] = ov_path
            if "calendar_by_instrument" in cfg:
                if not isinstance(cbi, Mapping) or not cbi or any(not isinstance(v, str) or not v.strip() for v in cbi.values()):
                    raise ValueError("calendar_by_instrument must be a nonempty mapping of nonempty calendar names")
                from utils.session_calendar import SessionCalendar

                cal_obj = {str(inst): SessionCalendar(cname.strip(), **cal_kw) for inst, cname in cbi.items()}
            elif isinstance(cal_name, str) and cal_name.strip():
                from utils.session_calendar import SessionCalendar

                cal_obj = SessionCalendar(cal_name.strip(), **cal_kw)

        if not (isinstance(s, str) and s.strip() and isinstance(e, str) and e.strip()):
            bars_path = csv_sources["bars"]
            if cal_obj is not None and (isinstance(cal_obj, Mapping) or hasattr(cal_obj, "session_at")):
                from backtest_and_analysis.time_series import read_bar_csv

                bars_df = read_bar_csv(bars_path)
                if isinstance(cal_obj, Mapping):
                    sess_vals = [
                        owner.session_date
                        for inst, ts in zip(bars_df["instrument_id"], bars_df["timestamp_utc"])
                        if (cal_i := cal_obj.get(str(inst).strip())) is not None
                        and (owner := cal_i.session_at(ts, "ETH")) is not None
                    ]
                else:
                    sess_vals = [
                        owner.session_date
                        for ts in bars_df["timestamp_utc"]
                        if (owner := cal_obj.session_at(ts, "ETH")) is not None
                    ]
                if sess_vals:
                    s = s if (isinstance(s, str) and s.strip()) else min(sess_vals)
                    e = e if (isinstance(e, str) and e.strip()) else max(sess_vals)
            start_d = str(s.strip()[:10] if isinstance(s, str) and s.strip() else min(b[0] for b in bounds))
            end_d = str(e.strip()[:10] if isinstance(e, str) and e.strip() else max(b[1] for b in bounds))
        else:
            start_d, end_d = str(s).strip()[:10], str(e).strip()[:10]

        cal_tz = getattr(cal_obj, "timezone", None) if (cal_obj is not None and not isinstance(cal_obj, Mapping)) else None
        export_kw = {
            "csv_sources": csv_sources,
            **({"date_columns": date_columns} if date_columns else {}),
            **({"calendar": cal_obj} if cal_obj is not None else {}),
            **({"timezone_name": cal_tz} if cal_tz else {}),
            "view": "ETH",  # Window on full ETH sessions to preserve raw_coverage; worker applies cfg['view'].
        }
        id_override.update(logical_config=logical_cfg, input_file_hashes=logical_hashes)
    else:
        for sk in ("slot", "slot_config"):
            if isinstance(sv := cfg.get(sk), str) and sv.strip() and sv != "jq_ashare_local":
                _assert_audited(Path(sv).expanduser().resolve(), audited.get(f"cli:{sk}") or audited.get(f"cfg:{sk}"), sk)
        start_d, end_d = str(cfg.get("start_date") or "")[:10], str(cfg.get("end_date") or "")[:10]
        if not start_d or not end_d:
            raise ValueError("Remote time-series slot execution requires start_date and end_date")
        frozen, base_dir = resolve_slot_request(cfg)
        cfg.pop("slot", None)
        id_override["slot_overrides"] = {
            "slot_base_dir": str(base_dir),
            **{k: logical_cfg[k] for k in ("slot_base_dir", "slot_db", "duckdb_path", "factor_store_root", "factor_file") if k in logical_cfg},
        }

        def _check_ts(_: Any, source_db: Path) -> None:
            for prot in (source_db, market_db_sidecar_path(source_db)):
                ts_handler._validate_bar_output_paths(prot, Path("."), getattr(args, "json_out", ""), guarded_dest,
                                                      diagnostics_report=diag, database_label="market_db")
                if guarded_db is not None and same_database(prot, guarded_db):
                    raise ValueError("results_db must differ from the market database and its profile")

        def prepare_snap(snap_dir: Path, staged_inputs: dict[str, str | bytes]) -> tuple[str | None, str | None]:
            snap_m, slot_meta, mdb_id = remote_handler._export_slot_snapshot(
                snap_dir, {"start": start_d, "feature_end": end_d, "label_end": end_d}, frozen, base_dir,
                market_db=cfg.get("market_db"), db_decl=cfg.get("slot_db", cfg.get("duckdb_path")),
                store_root=cfg.get("factor_store_root"), instruments=cfg.get("instruments"),
                frequency=cfg.get("frequency"), extra_check=_check_ts,
                factor_id=(None if "factor.py" in input_files else cfg.get("factor_id")),
                factor_id_hash=cfg.get("factor_identity_hash"),
            )
            if mdb_id is not None:
                cfg["market_db_identity"] = mdb_id
            if slot_meta.get("profile") is None and frozen.bar_feed.provider == "duckdb_table" and (raw_p := frozen.bar_feed.options.get("path")):
                from utils.market_db import open_market_db

                p_db = Path(str(raw_p)) if Path(str(raw_p)).is_absolute() else (base_dir / str(raw_p))
                with open_market_db(p_db.resolve(), read_only=True) as (_, prof_obj, _):
                    slot_meta["profile"] = prof_obj.as_dict()
            slot_dict = frozen.as_dict()
            if cfg.get("market_db") is None and frozen.bar_feed.provider == "duckdb_table":
                # Without market_db, snapshot_export normalizes via bar_feed.load() to timestamp_utc/canonical cols.
                slot_dict["bar_feed"]["options"]["column_mapping"] = {
                    "timestamp_utc": "timestamp",
                    **{c: c for c in ("instrument_id", "open", "high", "low", "close", "volume")},
                }
            cfg["slot_config"], cfg["_remote_slot_meta"] = slot_dict, f"{_REMOTE_INPUT_DIR}/slot_meta.json"
            staged_inputs["slot_meta.json"] = json.dumps(slot_meta, indent=2, sort_keys=True)
            staged_inputs["config.json"] = json.dumps(cfg)
            return snap_m.binding_hash, snap_m.market_db_profile_hash

    cfg["_remote_identity_override"] = f"{_REMOTE_INPUT_DIR}/identity_override.json"
    input_files["identity_override.json"] = json.dumps(id_override, indent=2, sort_keys=True)
    input_files["config.json"] = json.dumps(cfg)
    diag_flags = (("--diagnostics-report",) if diag_ov is True else (("--no-diagnostics-report",) if diag_ov is False else ()))
    return _submit_colab_job(
        command="time-series-analysis", job_prefix="ts", remote_dir=args.remote_dir, dry_run=args.dry_run, wait_sec=wait_sec,
        remote_argv=("time-series-analysis", "--config", f"@workspace/{_REMOTE_INPUT_DIR}/config.json",
                     "--output-dir", "@output", "--output-root", "@workspace/.harness_out", "--overwrite", *diag_flags),
        date_window={"start": start_d, "feature_end": end_d, "label_end": end_d},
        export_kwargs=export_kw, prepare_snapshot=prepare_snap,
        input_files=input_files, target_dir=target, output_root=out_root, results_db=results_db,
        overwrite=bool(getattr(args, "overwrite", False)),
    )


def _materialize_remote_bar_config(args: argparse.Namespace, tmp_dir: Path) -> None:
    if not getattr(args, "config", "") or (snap_root := _snapshot_root_from_env()) is None:
        return
    _restore_public_config_in_worker()
    cfg = json.loads(Path(args.config).expanduser().resolve().read_text(encoding="utf-8"))
    manifest = json.loads((snap_root / "manifest.json").read_text(encoding="utf-8"))
    changed = False
    for key in ("bars_csv", "factors_csv"):
        if isinstance(val := cfg.get(key), str) and val.startswith("@snapshot:"):
            tbl = val.split(":", 1)[1]
            rel = (manifest.get("tables", {}).get(tbl) or {}).get("relpath")
            if not rel:
                rel = next((e["relpath"] for e in manifest.get("files", ()) if e.get("table") == tbl), "")
            cfg[key], changed = str((snap_root / rel).resolve()), True
    for key in ("factor_file", "calendar_overrides_path", "_remote_slot_meta", "_remote_identity_override"):
        if isinstance(cfg.get(key), str) and (
            cfg[key] == "@workspace" or cfg[key].startswith("@workspace/") or cfg[key].startswith(f"{_REMOTE_INPUT_DIR}/")
        ):
            cfg[key], changed = str(_resolve_workspace_ref(cfg[key])), True
    if changed:
        (mat_cfg := tmp_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        args.config = str(mat_cfg)


def _remote_command(args: argparse.Namespace) -> dict[str, Any]:
    _ensure_remote_enabled_for_cli()
    backend = _colab_backend(args.remote_dir)
    if args.remote_action == "status":
        return _status_payload(backend, backend.status(args.job_id))
    if args.remote_action == "cancel":
        return _status_payload(backend, backend.cancel(args.job_id))
    entry = backend.ledger.get(args.job_id)
    ctx = (entry.metadata.get("job_spec") or {}).get("output_context", {}) if entry is not None else {}
    rec_td = (
        entry.metadata.get("target_dir")
        if (entry is not None and entry.state.value == "imported" and isinstance(entry.metadata, Mapping))
        else None
    )
    if args.output_dir is not None:
        target_dir = Path(args.output_dir)
    elif isinstance(rec_td, str) and rec_td.strip():
        target_dir = Path(rec_td)
    elif isinstance(ctx, dict) and ctx.get("target_dir"):
        target_dir = Path(ctx["target_dir"])
    else:
        target_dir = Path("outputs/remote") / args.job_id
    results_db = args.results_db or (ctx.get("results_db") if isinstance(ctx, dict) else None)
    allow_overwrite = bool(ctx.get("overwrite")) if isinstance(ctx, dict) else False
    return _collect_payload(backend, args.job_id, target_dir, results_db=results_db, allow_overwrite=allow_overwrite)


def _bar_output_dir(payload: Mapping[str, Any]) -> str | None:
    for item in payload.get("artifacts") or ():
        if isinstance(item, Mapping) and item.get("artifact_type") == "evaluation_summary" and item.get("path"):
            return str(Path(str(item["path"])).parent)
    return None


def _bar_command(argv: list[str]) -> dict[str, Any]:
    from tools.agent_harness.parser import build_parser
    from tools.agent_harness.handlers.time_series import (
        _handle_read_bar_evaluations, _handle_time_series_analysis,
    )

    parser = build_parser(public_bar_cli=True, parser_class=JsonArgumentParser)
    sub_action = next((a for a in parser._actions if isinstance(a, argparse._SubParsersAction)), None)
    if sub_action and "time-series-analysis" in sub_action.choices:
        _add_remote_arguments(sub_action.choices["time-series-analysis"])
    args = parser.parse_args(argv)
    _validate_bar_output_workspace_fields(args)
    if args.command == "time-series-analysis":
        if getattr(args, "executor", "local") == "colab":
            return _submit_time_series_colab(args)
        _effective_wait_sec(args.wait, args.wait_sec)
        with TemporaryDirectory(prefix="alphakiln-ts-mat-") as mat_dir, ExitStack() as output:
            _materialize_remote_bar_config(args, Path(mat_dir))
            result = _handle_time_series_analysis(args, public_output=output, write_dry_run=False)
    else:
        result = _handle_read_bar_evaluations(args, public_read=True)

    if args.dry_run and result.ok:
        return _plan(**result.metrics)
    payload = result.to_dict()
    if args.command == "time-series-analysis" and not args.dry_run and result.ok:
        out_dir = _bar_output_dir(payload)
        if out_dir is not None:
            payload["output_dir"] = out_dir
    return payload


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


def _dashboard(
    results_db: str | None,
    port: int,
    *,
    dry_run: bool,
    host: str = "127.0.0.1",
    no_open: bool = False,
    check_only: bool = False,
    static_dir: str | None = None,
    synthesis_dir: str | None = None,
    backtest_dir: str | None = None,
) -> dict[str, Any]:
    if not 1 <= port <= 65535:
        raise ValueError("--port must be between 1 and 65535")
    _require_extra("viz", "fastapi", "uvicorn")
    from tools.dashboard import cli as dashboard_cli

    path = _readable_file(dashboard_cli.resolve_results_db_path(results_db))
    command = [sys.executable, "-m", "tools.dashboard", "--host", host, "--port", str(port)]
    if no_open:
        command.append("--no-open")
    if static_dir:
        command.extend(["--static-dir", static_dir])
    if synthesis_dir:
        command.extend(["--synthesis-dir", synthesis_dir])
    if backtest_dir:
        command.extend(["--backtest-dir", backtest_dir])
    if check_only:
        command.append("--check-only")
    command.extend(["--results-db", str(path)])
    plan = {"command": command, "results_db": str(path), "host": host, "port": port, "read_only": True, "check_only": check_only}
    if dry_run:
        return _plan(**plan)
    if check_only:
        preflight_kwargs = {
            "host": host,
            "port": port,
            "static_dir": Path(static_dir) if static_dir else None,
            "synthesis_dir": Path(synthesis_dir) if synthesis_dir else None,
            "backtest_dir": Path(backtest_dir) if backtest_dir else None,
        }
        previous_root = os.environ.get("ALPHAKILN_ROOT")
        if previous_root:
            summary = dashboard_cli.run_preflight(path, **preflight_kwargs)
        else:
            # Isolate DuckDB spill dirs when caller has no ALPHAKILN_ROOT so --check-only leaves cwd clean.
            with TemporaryDirectory(prefix="alphakiln-dashboard-preflight-") as tmp_root:
                os.environ["ALPHAKILN_ROOT"] = tmp_root
                try:
                    summary = dashboard_cli.run_preflight(path, **preflight_kwargs)
                finally:
                    if previous_root is None:
                        os.environ.pop("ALPHAKILN_ROOT", None)
                    else:
                        os.environ["ALPHAKILN_ROOT"] = previous_root
        return {**summary, "read_only": True, "check_only": True}
    try:
        subprocess.run(command, check=True, stdout=sys.stderr)
    except subprocess.CalledProcessError as exc:
        raise CommandError("dashboard_failed", f"Dashboard exited with status {exc.returncode}",
                           "Check the dashboard logs or choose a different --port.", exit_code=1) from exc
    return plan


def _package_version() -> str:
    try:
        return metadata.version("alphakiln")
    except metadata.PackageNotFoundError:
        return "0.7.0"


def _parse_args(argv: list[str]) -> argparse.Namespace:
    try:
        from examples.synthesis_demo import METHODS
    except ImportError:
        METHODS = ("weighted_sum", "pca", "lasso", "ridge", "elasticnet", "quantile_elasticnet", "lightgbm")

    parser = JsonArgumentParser(prog="alphakiln", description=__doc__)
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {_package_version()}")
    parser.add_argument("--compact", action="store_true", help="Print single-line JSON (also accepted after the command)")
    commands = parser.add_subparsers(dest="command", required=True)
    single = commands.add_parser("single-factor-analysis", help="Evaluate a daily multi-asset CSV")
    single.add_argument("--config", type=Path, required=True)
    single.add_argument("--causal-gate-window-years", help="Positive number of years (default 2) or 'full'")
    _add_remote_arguments(single)
    remote = commands.add_parser("remote", help="Inspect, collect, or cancel remote Colab jobs")
    remote_actions = remote.add_subparsers(dest="remote_action", required=True)
    for action in ("status", "collect", "cancel"):
        sub = remote_actions.add_parser(action, help=f"{action.capitalize()} a remote Colab job")
        sub.add_argument("job_id", help="Remote job identifier")
        sub.add_argument("--remote-dir", default=None, help="Remote Drive sync directory (default: ALPHAKILN_REMOTE_DIR / QUANT_REMOTE_DIR)")
        if action == "collect":
            sub.add_argument("--output-dir", type=Path, default=None, help="Local directory to receive imported artifacts")
            sub.add_argument("--results-db", default=None, help="Optional local DuckDB path for bar evaluation ingestion")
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
    dashboard = commands.add_parser("dashboard", help="Launch the read-only AlphaKiln research dashboard")
    dashboard.add_argument("--results-db", help="Results DuckDB (default: QUANT_BAR_RESULTS_DB)")
    dashboard.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    dashboard.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    dashboard.add_argument("--no-open", action="store_true", help="Do not open a browser window on startup")
    dashboard.add_argument("--check-only", action="store_true", help="Run read-only preflight checks and return JSON")
    dashboard.add_argument("--static-dir", default=None, help="Optional override directory for built SPA static assets")
    dashboard.add_argument("--synthesis-dir", default=None, help="Optional read-only directory containing Factor Synthesis runs")
    dashboard.add_argument("--backtest-dir", default=None, help="Optional read-only directory containing backtest runs")
    for command in (single, daily, bar, import_cmd, mining, backtest, synthesis, dashboard):
        command.add_argument("--dry-run", action="store_true", help="Validate inputs and print a plan")
    for command in (single, daily, bar, import_cmd, mining, backtest, synthesis):
        command.add_argument("--output-dir", type=Path, help="Explicit directory (default: a new isolated run or the configured path)")
        command.add_argument("--overwrite", action="store_true", help="Update generated files in an existing output directory")
    return parser.parse_args(argv)


_SYNTHESIS_DEMO_BASE_DEPS: tuple[str, ...] = ("sklearn", "joblib", "threadpoolctl")
_SYNTHESIS_DEMO_DEPS_BY_METHOD: dict[str, tuple[str, ...]] = {
    "weighted_sum": _SYNTHESIS_DEMO_BASE_DEPS,
    "pca": _SYNTHESIS_DEMO_BASE_DEPS,
    "lasso": _SYNTHESIS_DEMO_BASE_DEPS,
    "ridge": _SYNTHESIS_DEMO_BASE_DEPS,
    "elasticnet": _SYNTHESIS_DEMO_BASE_DEPS,
    "quantile_elasticnet": _SYNTHESIS_DEMO_BASE_DEPS,
    "lightgbm": (*_SYNTHESIS_DEMO_BASE_DEPS, "lightgbm"),
}


def _dispatch(argv: list[str]) -> tuple[str, dict[str, Any]]:
    if argv and argv[0] in {"time-series-analysis", "read-bar-evaluations"}:
        return argv[0], _bar_command(argv)

    args = _parse_args(argv)
    if args.command != "dashboard":
        _reject_workspace_output_path(getattr(args, "output_dir", None), field_name="--output-dir")
        _reject_workspace_output_path(getattr(args, "results_db", None), field_name="--results-db")
    if args.command == "remote":
        return f"remote {args.remote_action}", _remote_command(args)
    if args.command == "dashboard":
        return args.command, _dashboard(
            args.results_db,
            args.port,
            dry_run=args.dry_run,
            host=args.host,
            no_open=args.no_open,
            check_only=args.check_only,
            static_dir=args.static_dir,
            synthesis_dir=args.synthesis_dir,
            backtest_dir=args.backtest_dir,
        )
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
            required = _SYNTHESIS_DEMO_DEPS_BY_METHOD.get(args.method, _SYNTHESIS_DEMO_BASE_DEPS)
            _require_extra("synthesis", *required)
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
    elif args.executor == "colab":
        result = _submit_single_factor_colab(args)
    else:
        _effective_wait_sec(args.wait, args.wait_sec)
        result = analyze(args.config, args.output_dir, causal_gate_window_years=args.causal_gate_window_years, **options)
    return args.command, result


def _flush_c_stdio() -> None:
    """Flush the C runtime stdout buffer (POSIX dlopen(NULL) or Windows CRT)."""
    try:
        if os.name == "nt":
            ctypes.CDLL("ucrtbase").fflush(None)
        else:
            ctypes.CDLL(None).fflush(None)
    except (OSError, AttributeError, TypeError):  # pragma: no cover - platform specific
        pass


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
                _flush_c_stdio()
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


def _is_broken_pipe_error(exc: OSError) -> bool:
    return isinstance(exc, BrokenPipeError) or exc.errno == errno.EPIPE or (os.name == "nt" and exc.errno == errno.EINVAL)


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


def _is_utf8_stream(stream: Any) -> bool:
    encoding = getattr(stream, "encoding", None) or ""
    return encoding.lower().replace("-", "") == "utf8"


def _ensure_utf8_stream(stream: Any) -> None:
    if not _is_utf8_stream(stream) and callable(getattr(stream, "reconfigure", None)):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, OSError, ValueError, TypeError):
            pass


def _emit_json(payload: Mapping[str, Any], *, compact: bool) -> None:
    from utils.local_outputs import json_compatible

    _ensure_utf8_stream(sys.stdout)
    compatible = json_compatible(payload)
    dump_kwargs: dict[str, Any] = {
        "allow_nan": False,
        "default": str,
        "indent": None if compact else 2,
        "separators": (",", ":") if compact else None,
    }
    raw_non_ascii_safe = _is_utf8_stream(sys.stdout) or getattr(sys.stdout, "encoding", None) is None
    if not raw_non_ascii_safe:
        print(json.dumps(compatible, ensure_ascii=True, **dump_kwargs))
    else:
        try:
            print(json.dumps(compatible, ensure_ascii=False, **dump_kwargs))
        except UnicodeEncodeError:
            print(json.dumps(compatible, ensure_ascii=True, **dump_kwargs))
    sys.stdout.flush()


def main(argv: Sequence[str] | None = None) -> int:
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
            raw_exit_code = result.get("exit_code")
            result["exit_code"] = (
                raw_exit_code
                if type(raw_exit_code) is int and raw_exit_code in (1, 2, 3, 4, 5)
                else 1
            )
            details = error.get("details")
            if isinstance(details, dict) and isinstance(details.get("causal_gate"), dict):
                causal_gate_payload = _causal_gate_error_payload(details["causal_gate"])
                details["causal_gate"] = causal_gate_payload
                result.setdefault("causal_gate", causal_gate_payload)
        else:
            next_actions = result.get("next_actions") or [
                "Run again without --dry-run to execute this plan."
                if result.get("dry_run") else NEXT_ACTIONS[name]
            ]
            result.update(ok=True, exit_code=0, next_actions=next_actions)
            if name in {"daily-demo", "single-factor-analysis"} and not result.get("dry_run"):
                result.setdefault("command", name)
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
            except OSError as flush_exc:
                if not _is_broken_pipe_error(flush_exc):
                    raise
                _silence_broken_pipe()
            return 0
        result = _error_result(1, "analysis_failed", f"Analysis exited early ({exc.code}).", fix)
    except ImportError as exc:
        result = _error_result(1, "missing_dependency", str(exc), INSTALL.format(extra=""))
    except Exception as exc:
        with _logs_to_stderr():
            from backtest_and_analysis.alphalens_runner import InsufficientCrossSectionAssets, MaxLossExceededError
            from tools.agent_harness.causal_gate import CausalFastPathGateError
            from tools.remote.contracts import (
                BundleVerificationError, LedgerTransitionError, RemoteDisabledError, RemoteExecutionError, SecurityAuditError,
            )

        if isinstance(exc, InsufficientCrossSectionAssets):
            exit_code, code = 1, exc.code
            fix = "Supply two or more assets or use time-series-analysis."
        elif isinstance(exc, CausalFastPathGateError):
            exit_code, code = 4, exc.code
            fix = "Remove future/lookahead references from calculate_factor() so it uses only data available at the evaluation timestamp."
        elif isinstance(exc, RemoteDisabledError):
            exit_code, code = 2, exc.code
            fix = "Unset ALPHAKILN_DISABLE_REMOTE (or remove remote.disabled / disable_remote from configuration) or use --executor local."
        elif isinstance(exc, BundleVerificationError):
            exit_code, code = 1, "bundle_verification_failed"
            fix = "Inspect the remote job outputs and re-run the remote job."
        elif isinstance(exc, SecurityAuditError):
            exit_code, code = 2, "security_audit_failed"
            fix = "Remove disallowed or sensitive files from the source workspace before submitting."
        elif isinstance(exc, LedgerTransitionError):
            exit_code = 2
            code = "remote_job_not_found" if "Unknown job_id" in str(exc) else "remote_job_invalid_state"
            fix = "Check job_id and ALPHAKILN_REMOTE_DIR with alphakiln remote status <job_id>."
        elif isinstance(exc, RemoteExecutionError):
            exit_code, code = 2, "remote_config_invalid"
            fix = "Fix or remove the invalid ALPHAKILN_DISABLE_REMOTE / ALPHAKILN_CONFIG / remote configuration."
        elif isinstance(exc, MaxLossExceededError):
            exit_code, code = 1, "analysis_failed"
        elif isinstance(exc, (ValueError, TypeError, KeyError, FileNotFoundError, FileExistsError, PermissionError, SyntaxError)):
            exit_code, code = 2, "invalid_input"
            if "remote_dir" in str(exc).lower() or "remote directory" in str(exc).lower():
                fix = "Pass --remote-dir <path> or set ALPHAKILN_REMOTE_DIR / QUANT_REMOTE_DIR."
        else:
            exit_code, code = 1, "analysis_failed"
        result = _error_result(exit_code, code, str(exc) or type(exc).__name__, fix)
        if isinstance(exc, CausalFastPathGateError):
            causal_gate_payload = _causal_gate_error_payload(getattr(exc, "gate_result", {}) or {})
            result["causal_gate"] = causal_gate_payload
            result["error"]["details"] = {"causal_gate": causal_gate_payload}
    if not result["ok"]:
        error = result["error"]
        if (error.get("code", "").startswith("remote_")
                or error.get("code") in {"bundle_verification_failed", "security_audit_failed"}
                or (argv and (argv[0] == "remote" or "--executor" in argv or any(a.startswith("--executor=colab") for a in argv)))):
            result.setdefault("next_actions", [error["fix"]])
        lines = error["message"].partition("Traceback (most recent call last):")[0].strip().splitlines()
        message = lines[0] if lines else "Command failed."
        _ensure_utf8_stream(sys.stderr)
        err_line = f"Error: {message} {error['fix']}"
        if _is_utf8_stream(sys.stderr) or getattr(sys.stderr, "encoding", None) is None:
            try:
                print(err_line, file=sys.stderr)
            except UnicodeEncodeError:
                print(err_line.encode("ascii", errors="replace").decode("ascii"), file=sys.stderr)
        else:
            print(err_line.encode("ascii", errors="replace").decode("ascii"), file=sys.stderr)
    if compact:
        for key in ("stdout_tail", "stderr_tail"):
            result.pop(key, None)
    try:
        _emit_json(result, compact=compact)
    except OSError as exc:
        if not _is_broken_pipe_error(exc):
            raise
        _silence_broken_pipe()
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
