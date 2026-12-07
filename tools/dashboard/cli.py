"""Read-only CLI launcher for the AlphaKiln FastAPI dashboard."""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import sys
import threading
from typing import Any
import webbrowser

from utils.bar_evaluation.schema import BarEvaluationPreconditionError

from . import data_adapter as adapter

RESULTS_DB_ENV_VAR = "QUANT_BAR_RESULTS_DB"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765


def resolve_results_db_path(
    results_db: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Resolve explicit results DuckDB path from CLI argument or environment variable."""
    env = os.environ if environ is None else environ
    raw_path = results_db if results_db is not None else env.get(RESULTS_DB_ENV_VAR)
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(
            f"Explicit results DB is required: pass --results-db <path> or set {RESULTS_DB_ENV_VAR}"
        )
    return Path(raw_path).expanduser().resolve()


def build_parser() -> argparse.ArgumentParser:
    """Construct argument parser for `python -m tools.dashboard`."""
    parser = argparse.ArgumentParser(
        prog="python -m tools.dashboard",
        description="Launch the read-only AlphaKiln research dashboard.",
    )
    parser.add_argument("--results-db", default=None, help=f"Path to results DuckDB (or set {RESULTS_DB_ENV_VAR}).")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Bind host (default: {DEFAULT_HOST}).")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Bind port (default: {DEFAULT_PORT}).")
    parser.add_argument("--no-open", action="store_true", help="Do not open a browser window on startup.")
    parser.add_argument("--check-only", action="store_true", help="Run read-only preflight checks and print JSON.")
    parser.add_argument("--static-dir", default=None, help="Optional override directory for built SPA static assets.")
    parser.add_argument("--synthesis-dir", default=None, help="Optional read-only directory containing Factor Synthesis runs.")
    parser.add_argument("--backtest-dir", default=None, help="Optional read-only directory containing VectorBT/local backtest runs.")
    parser.add_argument("--harness-root", default=None, help="Optional read-only task_manager root for factor lineage and harness ops.")
    return parser


def run_preflight(
    db_path: Path,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    static_dir: Path | None = None,
    synthesis_dir: Path | str | None = None,
    backtest_dir: Path | str | None = None,
    harness_root: Path | str | None = None,
) -> dict[str, Any]:
    """Inspect database capabilities and static bundle readiness without starting uvicorn."""
    static_root = (
        Path(static_dir) if static_dir is not None else Path(__file__).resolve().parent / "static"
    ).expanduser().resolve()
    caps = adapter.inspect_database_capabilities(db_path)
    if (synthesis_dir is not None and str(synthesis_dir).strip()) or (
        backtest_dir is not None and str(backtest_dir).strip()
    ):
        from . import portfolio_adapter

        mounts = portfolio_adapter.inspect_portfolio_mounts(
            synthesis_dir=synthesis_dir,
            backtest_dir=backtest_dir,
        )
    else:
        mounts = {
            "synthesis_mounted": False,
            "synthesis_dir": None,
            "synthesis_run_count": 0,
            "backtest_mounted": False,
            "backtest_dir": None,
            "backtest_run_count": 0,
        }
    if harness_root is not None and str(harness_root).strip():
        from . import harness_plugin

        harness = harness_plugin.inspect_harness_root(harness_root)
    else:
        harness = {
            "harness_attached": False,
            "harness_root": None,
            "harness_db_found": False,
            "harness_db_kind": None,
            "harness_degraded": False,
            "harness_contract_mode": "unavailable",
            "harness_contract_version": None,
            "harness_warnings": [],
        }
    return {
        "status": "ok" if caps["db_exists"] else "missing_db",
        "db_path": str(db_path),
        "host": host,
        "port": port,
        "static_dir": str(static_root),
        "static_ready": (static_root / "index.html").is_file(),
        **caps,
        **mounts,
        **harness,
    }


def main(
    argv: Sequence[str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> int:
    """CLI entrypoint for read-only preflight or uvicorn dashboard serving."""
    args = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    if not (1 <= args.port <= 65535):
        print(f"Invalid port {args.port}: expected 1..65535", file=sys.stderr)
        return 2
    try:
        db_path = resolve_results_db_path(args.results_db, environ=environ)
        static_dir = Path(args.static_dir) if args.static_dir else None
        synthesis_dir = Path(args.synthesis_dir) if args.synthesis_dir else None
        backtest_dir = Path(args.backtest_dir) if args.backtest_dir else None
        harness_root = args.harness_root if args.harness_root and args.harness_root.strip() else None
        if args.check_only:
            summary = run_preflight(
                db_path, host=args.host, port=args.port, static_dir=static_dir,
                synthesis_dir=synthesis_dir, backtest_dir=backtest_dir, harness_root=harness_root,
            )
            print(json.dumps(summary, ensure_ascii=False))
            return 0 if summary["db_exists"] else 1
    except (ValueError, BarEvaluationPreconditionError) as exc:
        print(f"Dashboard preflight failed: {exc}", file=sys.stderr)
        return 2

    import uvicorn
    from .app import create_app

    app = create_app(
        db_path, static_dir=static_dir,
        synthesis_dir=synthesis_dir, backtest_dir=backtest_dir, harness_root=harness_root,
    )
    if not args.no_open:
        browser_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
        timer = threading.Timer(0.4, webbrowser.open, args=(f"http://{browser_host}:{args.port}/",))
        timer.daemon = True
        timer.start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0
