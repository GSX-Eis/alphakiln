"""Define the agent Harness command-line arguments."""
from __future__ import annotations

import argparse
from pathlib import Path

from tools.agent_harness import runner
from tools.agent_harness.handlers.remote import add_remote_executor_arguments


def build_parser(
    *,
    public_bar_cli: bool = False,
    load_remote_defaults: bool = True,
    parser_class: type[argparse.ArgumentParser] = argparse.ArgumentParser,
) -> argparse.ArgumentParser:
    parser = parser_class(
        prog="alphakiln" if public_bar_cli else None,
        description="Agent-native harness wrappers for AlphaKiln"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    gc = subparsers.add_parser("outputs-gc", help="Collect expired owned tmp/cache outputs")
    gc.add_argument("--task-root", default=str(runner._default_task_root()), help="Owner root to collect")
    gc.add_argument("--scope", choices=("temporary", "cache", "local"), default="local")
    mode = gc.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    gc.add_argument("--completed-hours", type=float, default=24)
    gc.add_argument("--failed-days", type=float, default=7)
    gc.add_argument("--cache-days", type=float, default=30)
    gc.add_argument("--cache-purpose", default=None, help="Select one owned cache directory; requires --scope cache")
    gc.add_argument(
        "--cache-max-bytes",
        type=int,
        default=None,
        help="Evict least-recently-used cache files to this logical-byte limit; requires --cache-purpose",
    )
    gc.add_argument(
        "--cache-file-days",
        type=float,
        default=None,
        help="Remove cache files unused for this many days; requires --cache-purpose",
    )
    gc.add_argument(
        "--wait-seconds",
        type=float,
        default=0,
        help="Wait up to this many seconds for each local lease (default: 0)",
    )


    def add_common(subparser: argparse.ArgumentParser, *, subprocess_options: bool = True) -> None:
        subparser.add_argument(
            "--run-id", default="", help="Stable run identifier for output colocation"
        )
        subparser.add_argument(
            "--output-root", default="", help="Override output root for summaries"
        )
        subparser.add_argument(
            "--json-out",
            default="",
            help="Optional path to write the final JSON payload",
        )
        subparser.add_argument(
            "--dry-run",
            action="store_true",
            help="Plan the command and emit structured JSON only",
        )
        if not subprocess_options:
            return
        subparser.add_argument(
            "--fake-result",
            choices=("success", "failure", "degraded", "alignment_failed"),
            default="",
            help="Bypass heavy execution and emit a deterministic fake result",
        )
        subparser.add_argument(
            "--timeout-sec",
            type=int,
            default=1800,
            help="Subprocess timeout in seconds",
        )

    market_db = subparsers.add_parser("market-db", help="Manage a local market database profile")
    market_actions = market_db.add_subparsers(dest="market_db_action", required=True)
    for name in ("init", "adopt", "show", "migrate-profile"):
        market_action = market_actions.add_parser(name)
        add_common(market_action, subprocess_options=False)
        if name == "show":
            selection = market_action.add_mutually_exclusive_group(required=True)
            selection.add_argument("--db", help="Local DuckDB file")
            selection.add_argument("--market-db", help="db_id from QUANT_DATA_BINDINGS")
        else:
            market_action.add_argument("--db", required=True, help="Local DuckDB file")
            market_action.add_argument("--profile", required=True, help="Market database YAML or JSON declaration")
        if name == "adopt":
            adopt_mode = market_action.add_mutually_exclusive_group(required=True)
            adopt_mode.add_argument("--sidecar", action="store_true", help="Attach a read-only companion sidecar JSON")
            adopt_mode.add_argument("--embed", action="store_true", help="Embed main.market_db_profile directly in the DuckDB file")

    for name in ('build-bars', 'audit-bars', 'import-bars', 'build-roll-schedule'):
        storage = subparsers.add_parser(name, help='Explicit local Bar storage operation')
        add_common(storage)
        storage.add_argument('--db', required=True, help='Explicit owned DuckDB destination')
        if name != 'build-roll-schedule':
            storage.add_argument('--bucket-strategy', choices=('segment_anchored', 'session_clock', 'session'))
        if name != 'import-bars':
            if name != 'build-roll-schedule':
                storage.add_argument('--instruments', required=name == 'build-bars', help='Comma-separated concrete IDs')
            storage.add_argument('--start', required=name in ('build-bars', 'build-roll-schedule'))
            storage.add_argument('--end', required=name in ('build-bars', 'build-roll-schedule'))
        else:
            storage.set_defaults(instruments=None)
            source = storage.add_mutually_exclusive_group(required=True)
            source.add_argument('--bars', help='Canonical UTC Bar CSV (requires --metadata)')
            source.add_argument('--manifest', help='Declarative slot YAML or JSON')
            storage.add_argument('--metadata', help='Instrument metadata JSON array for --bars')
            storage.add_argument('--derive', default='', help='Optional comma-separated target frequencies')
        if name == 'build-bars':
            storage.add_argument('--source', required=True)
            storage.add_argument('--targets', required=True)
            storage.add_argument('--check-only', action='store_true')
        if name == 'build-roll-schedule':
            storage.add_argument('--product-roots', required=True, help='Comma-separated futures product roots')
            storage.add_argument('--rule', choices=('max_oi', 'max_volume', 'days_before_expiry'), default='max_oi')
            storage.add_argument('--confirm-days', type=int, default=1)
            storage.add_argument('--forward-only', action=argparse.BooleanOptionalAction, default=True)

    write_fv = subparsers.add_parser('write-factor-values', help='Append market factor values to MarketFactorValueStore')
    add_common(write_fv)
    write_fv.add_argument('--factor-values-store', required=True, help='Explicit MarketFactorValueStore directory')
    write_fv.add_argument('--input', required=True, help='Factor values CSV or Parquet file')
    write_fv.add_argument('--factor-id', default=None)
    write_fv.add_argument('--frequency', default=None)
    write_fv.add_argument('--session-view', choices=('ETH', 'RTH'), default='ETH')
    write_fv.add_argument('--analysis-mode', choices=('time_series', 'cross_sectional'), default=None)
    write_fv.add_argument('--bucket-strategy', choices=('segment_anchored', 'session_clock', 'session'), default=None)
    write_fv.add_argument('--calendar', default=None)
    write_fv.add_argument('--calendar-start', default=None)
    write_fv.add_argument('--calendar-end', default=None)
    write_fv.add_argument('--rth-reference-calendar', default=None)
    write_fv.add_argument('--slot-config', help='SlotConfig YAML or JSON with its calendar declaration')
    write_fv.add_argument('--slot-db', help='Read-only DuckDB source for a native futures slot calendar')
    write_fv.add_argument('--market-db', default=None, help='Database ID in QUANT_DATA_BINDINGS.market_dbs')
    write_fv.add_argument('--slot-id')
    write_fv.add_argument('--slot-config-hash')
    write_fv.add_argument('--source-build-id', default=None)
    write_fv.add_argument('--slot-data-fingerprint', help='Source version string or JSON object')
    write_fv.add_argument('--data-version', default=None)
    write_fv.add_argument('--params-json', default='{}')
    write_fv.add_argument('--factor-class', default='external_cli')
    write_fv.add_argument('--factor-source-sha256', help='Stable SHA-256 of the factor definition for slot imports')
    policy = write_fv.add_mutually_exclusive_group()
    policy.add_argument('--adjust', choices=('none', 'ratio_back_adjust', 'diff_back_adjust'), default=None)
    policy.add_argument('--adjustment-policy')

    read_fv = subparsers.add_parser('read-factor-values', help='Read-only query over committed MarketFactorValueStore')
    add_common(read_fv)
    read_fv.add_argument('--factor-values-store', required=True, help='Explicit MarketFactorValueStore directory')
    read_fv.add_argument('--session-view', choices=('ETH', 'RTH'), default=None)
    read_fv.add_argument('--instruments', default=None, help='Comma-separated instrument IDs')
    read_fv.add_argument('--start-utc', default=None)
    read_fv.add_argument('--end-utc', default=None)
    read_fv.add_argument('--session-start', default=None)
    read_fv.add_argument('--session-end', default=None)
    read_fv.add_argument('--list-identities', action='store_true')
    read_fv.add_argument('--out', default=None, help='Optional CSV or Parquet export path')
    read_fv.add_argument('--limit', type=int, default=0, help='Optional preview row count in JSON metrics')

    verify_fv = subparsers.add_parser('verify-factor-values', help='Read-only integrity check on MarketFactorValueStore')
    add_common(verify_fv)
    verify_fv.add_argument('--factor-values-store', required=True, help='Explicit MarketFactorValueStore directory')
    for command in (read_fv, verify_fv):
        command.add_argument('--factor-id')
        command.add_argument('--factor-identity-hash')
        command.add_argument('--frequency', help='Stored output frequency')
        command.add_argument('--slot-id')
    for command in (write_fv, read_fv, verify_fv):
        command.add_argument('--json', action='store_true', help='Emit JSON to stdout (default)')

    export = subparsers.add_parser("export-strategy", help="Export an offline deployment candidate")
    verify = subparsers.add_parser("verify-target-alignment", help="Verify an offline deployment candidate")
    for deploy in (export, verify):
        deploy.add_argument("--bundle-dir", required=True)
        deploy.add_argument("--target", required=True, choices=("jq_cloud", "signal_export"))
        deploy.add_argument("--market-db", default=None, help="Database ID in QUANT_DATA_BINDINGS.market_dbs")
        deploy.add_argument(
            "--slot", "--slot-config", dest="slot", default=None,
            help="SlotConfig YAML/JSON path or jq_ashare_local",
        )
    export.add_argument("--output-dir", required=True)
    export.add_argument("--factor-file", action="append", help="JoinQuant factor source file, repeatable")
    export.add_argument("--requirements", help="JoinQuant factor requirements JSON")
    export.add_argument("--target-positions", help="Signal export target positions in Parquet or JSONL")
    export.add_argument("--current-positions", help="Signal export current weights as an instrument-to-weight JSON object")
    export.add_argument("--dry-run", action="store_true", help="Validate inputs and compatibility without writing deployment artifacts")
    verify.add_argument("--artifact-dir", required=True)
    verify.add_argument("--reference-positions", help="JoinQuant weights JSON or signal export positions in Parquet or JSONL")
    verify.add_argument("--require-reference", action="store_true", default=None, help="Fail signal_export verification if no position reference is available")
    verify.add_argument("--reference-factors", help="JoinQuant factor values in Parquet, indexed by stock code")
    verify.add_argument("--trusted-manifest-hash", help="Manifest hash recorded separately from a trusted JoinQuant export")
    verify.add_argument("--replay-inputs", help="JoinQuant offline replay JSON with stocks, asof and bars_by_frequency")

    alignment = subparsers.add_parser(
        "alignment-run",
        help="Build, replay and compare factor or frozen-strategy alignment",
    )
    add_common(alignment)
    target = alignment.add_mutually_exclusive_group(required=True)
    target.add_argument("--factor")
    target.add_argument("--strategy-config")
    alignment.add_argument("--factor-class")
    alignment.add_argument("--requirements", default=None, help="Optional export factor requirements YAML/JSON path")
    alignment.add_argument("--output-dir", required=True)
    alignment.add_argument("--real-cloud", action="store_true")
    alignment.add_argument("--resume", action="store_true")
    alignment.add_argument("--iteration", type=int, default=1)
    alignment.add_argument("--max-iterations", type=int, default=1)
    alignment.add_argument("--result-file")
    alignment.add_argument("--work-log")

    compare_revs = subparsers.add_parser(
        "compare-factor-revisions",
        help="Recompute and compare factor values between old and new source revisions",
    )
    add_common(compare_revs, subprocess_options=False)
    compare_revs.add_argument("--old-factor", default="", help="Old factor module .py path")
    compare_revs.add_argument("--new-factor", default="", help="New factor module .py path")
    compare_revs.add_argument("--old-factor-class", default=None, help="Optional factor class name in --old-factor")
    compare_revs.add_argument("--new-factor-class", default=None, help="Optional factor class name in --new-factor")
    compare_revs.add_argument("--config", default=None, help="Optional daily or Slot JSON config path")
    compare_revs.add_argument("--market-db", default=None, help="Database ID in QUANT_DATA_BINDINGS.market_dbs")
    compare_revs.add_argument("--slot", "--slot-config", dest="slot", default=None, help="SlotConfig YAML/JSON path or jq_ashare_local")
    compare_revs.add_argument("--slot-id", default=None, help="Configured MarketSlot identity")
    compare_revs.add_argument("--slot-db", default=None, help="Read-only DuckDB path for native slots")
    compare_revs.add_argument("--pool", action="append", default=[], help="Dynamic pool name filter (repeatable)")
    compare_revs.add_argument("--start-date", default=None, help="Evaluation start date YYYY-MM-DD")
    compare_revs.add_argument("--end-date", default=None, help="Evaluation end date YYYY-MM-DD")
    compare_revs.add_argument("--frequency", default=None, help="Slot frequency (e.g. 60min, 1d)")
    compare_revs.add_argument("--analysis-mode", choices=("time_series", "cross_sectional"), default=None)
    compare_revs.add_argument("--view", choices=("ETH", "RTH"), default=None)
    compare_revs.add_argument("--instruments", default=None, help="Comma-separated instrument IDs")
    compare_revs.add_argument(
        "--slot-execution-mode",
        choices=("auto", "vectorized", "incremental", "pit_replay"),
        default=None,
    )
    compare_revs.add_argument("--rtol", type=float, default=1e-7, help="Relative tolerance (default: 1e-7)")
    compare_revs.add_argument("--atol", type=float, default=1e-9, help="Absolute tolerance (default: 1e-9)")
    compare_revs.add_argument(
        "--max-mismatch-samples",
        type=int,
        default=20,
        help="Maximum mismatch samples to include in output (default: 20)",
    )

    analyze = subparsers.add_parser(
        "single-factor-analysis", help="Wrap run_analysis_main.py"
    )
    add_common(analyze)
    add_remote_executor_arguments(analyze, load_defaults=load_remote_defaults)
    analyze.add_argument(
        "--config",
        default=None,
        help="Optional JSON config path passed to run_analysis_main.py",
    )
    analyze.add_argument("--factor", default="", help="Optional factor module path")
    analyze.add_argument(
        "--use-dynamic", action="store_true", help="Forward --use-dynamic"
    )
    analyze.add_argument(
        "--materialize-only",
        action="store_true",
        help="Forward --materialize-only",
    )
    analyze.add_argument(
        "--mining-only",
        action="store_true",
        help="Forward --mining-only",
    )
    analyze.add_argument(
        "--pool", action="append", default=[], help="Append a dynamic pool name"
    )
    analyze.add_argument(
        "--causal-gate-policy",
        choices=("reject", "fallback"),
        default=None,
        help="Policy when CAUSAL_VECTORIZED fast-path verification fails",
    )
    analyze.add_argument(
        "--neutralization-modes",
        default=None,
        help="Comma-separated neutralization modes (raw,industry,market_cap,both)",
    )

    bar_analysis = subparsers.add_parser("time-series-analysis", help="Evaluate CSV or MarketSlot factors in an explicit mode")
    add_common(bar_analysis)
    add_remote_executor_arguments(bar_analysis, load_defaults=load_remote_defaults)
    bar_analysis.add_argument("--config", default=None, help="Bar analysis JSON config")
    bar_analysis.add_argument("--diagnostics-report", action=argparse.BooleanOptionalAction,
                              help="Publish time-series diagnostics in JSON, CSV and Markdown")
    bar_analysis.add_argument("--factor", default="", help="Optional factor module path for Slot evaluation")
    bar_analysis.add_argument("--factor-class", default=None, help="Optional factor class name in --factor")
    bar_analysis.add_argument(
        "--causal-gate-policy",
        choices=("reject", "fallback"),
        default=None,
        help="Policy when CAUSAL_VECTORIZED fast-path verification fails",
    )

    verify_causal = subparsers.add_parser(
        "verify-factor-causality",
        help="Run automatic causal verification gate for fast-path Slot/FactorBase factors",
    )
    add_common(verify_causal)
    for entry in (analyze, bar_analysis, verify_causal):
        entry.add_argument("--causal-gate-window-years", help="Positive number of years (default 2) or 'full'")
    verify_causal.add_argument("--factor", default="", help="Factor module .py path")
    verify_causal.add_argument("--factor-class", default=None, help="Optional factor class name")
    verify_causal.add_argument("--slot", "--slot-config", dest="slot", default=None, help="SlotConfig YAML/JSON path or jq_ashare_local")
    verify_causal.add_argument("--slot-id", default=None, help="Configured MarketSlot identity")
    verify_causal.add_argument("--slot-db", default=None, help="Read-only DuckDB path for native slots")
    verify_causal.add_argument("--market-db", default=None, help="Database ID in QUANT_DATA_BINDINGS.market_dbs")
    verify_causal.add_argument("--start-date", default=None, help="Evaluation start date YYYY-MM-DD")
    verify_causal.add_argument("--end-date", default=None, help="Evaluation end date YYYY-MM-DD")
    verify_causal.add_argument("--frequency", default=None, help="Slot frequency (e.g. 60min, 1d)")
    verify_causal.add_argument("--analysis-mode", choices=("time_series", "cross_sectional"), default=None)
    verify_causal.add_argument("--view", choices=("ETH", "RTH"), default="ETH")
    verify_pool = verify_causal.add_mutually_exclusive_group()
    verify_pool.add_argument("--instruments", default=None, help="Comma-separated instrument IDs")
    verify_pool.add_argument(
        "--period-pools-json",
        default=None,
        help="Dynamic period pools JSON path or object mapping period_key to instrument IDs",
    )
    verify_causal.add_argument("--slot-execution-mode", choices=("auto", "vectorized", "incremental", "pit_replay"), default=None)
    verify_causal.add_argument("--n-truncations", type=int, default=3)
    verify_causal.add_argument("--no-cache", action="store_true", help="Bypass causal gate and factor caches.")
    verify_causal.add_argument("--n-pit-samples", type=int, default=5)
    verify_causal.add_argument("--seed", type=int, default=42)
    verify_causal.add_argument("--on-failure", choices=("reject", "fallback"), default="reject")
    verify_causal.add_argument(
        "--db-snapshot-mode",
        choices=("full_sha256", "frozen_readonly_profile"),
        default="full_sha256",
        help="Read-only database snapshot verification mode (default: full_sha256)",
    )
    for subparser in (bar_analysis, analyze):
        subparser.add_argument("--slot", "--slot-config", dest="slot", help="SlotConfig YAML/JSON path or jq_ashare_local")
        subparser.add_argument("--market-db", help="Database ID in QUANT_DATA_BINDINGS.market_dbs")
        subparser.add_argument("--slot-id", help="Configured MarketSlot identity")
        subparser.add_argument("--bars-csv")
        subparser.add_argument("--factors-csv")
        subparser.add_argument("--analysis-mode", help="time_series or cross_sectional (required for Bars)")
        subparser.add_argument("--view", help="ETH or RTH")
        subparser.add_argument("--calendar", help="Session calendar name, e.g. NQ or XSHG")
        subparser.add_argument("--horizons", help="Comma-separated positive Bar counts")
        subparser.add_argument("--entry-offset-bars", type=int)
        subparser.add_argument("--n-quantiles", type=int)
        subparser.add_argument("--output-dir", help="Evaluation artifact directory")
        subparser.add_argument("--results-db", default=None, help="Explicit DuckDB results database path")

    read_bar_eval = subparsers.add_parser(
        "read-bar-evaluations",
        help="Read-only query over ingested Bar evaluation results",
    )
    add_common(read_bar_eval)
    read_bar_eval.add_argument("--results-db", required=True, help="Explicit DuckDB results database path")
    read_bar_eval.add_argument("--identity-hash", default=None)
    read_bar_eval.add_argument("--analysis-mode", choices=("time_series", "cross_sectional"), default=None)
    read_bar_eval.add_argument("--frequency", default=None)
    read_bar_eval.add_argument("--calendar-id", default=None)
    read_bar_eval.add_argument("--slot-id", default=None)
    read_bar_eval.add_argument("--start-utc", default=None, help="Inclusive UTC start timestamp or YYYY-MM-DD")
    read_bar_eval.add_argument("--end-utc", default=None, help="Inclusive UTC end timestamp or YYYY-MM-DD")
    read_bar_eval.add_argument("--split", choices=("full", "train", "oos"), help="Filter split metrics and matching runs")
    read_bar_eval.add_argument("--calibration-status", choices=("uncalibrated", "calibrated_pass", "calibrated_fail"))
    read_bar_eval.add_argument("--descriptive-stats-usable", action=argparse.BooleanOptionalAction)
    read_bar_eval.add_argument("--significance-interpretation-usable", action=argparse.BooleanOptionalAction)
    read_bar_eval.add_argument("--has-trial-ledger", action=argparse.BooleanOptionalAction)
    read_bar_eval.add_argument("--factor-name", help="Recorded factor ID")
    read_bar_eval.add_argument("--limit", type=int, help="Maximum latest matching runs")
    read_bar_eval.add_argument("--offset", type=int, default=0, help="Number of matching runs to skip")
    if public_bar_cli:
        output_root = str(Path("outputs/agent_harness").resolve())
        read_bar_eval.set_defaults(output_root=output_root)
        bar_analysis.set_defaults(_default_public_output_root=output_root)
        bar_analysis.add_argument("--overwrite", action="store_true",
                                  help="Allow updating the evaluation files in an existing output directory")

    symbolic = subparsers.add_parser(
        "symbolic-factor-mining", help="Wrap run_symbolic_factor_mining.py"
    )
    add_common(symbolic)
    symbolic.add_argument(
        "--config",
        default=str(runner.REPO_ROOT / "config" / "factors" / "mining" / "dso_default.yaml"),
        help="Path to symbolic mining YAML/JSON config (pass --config explicitly when the default config is absent)",
    )

    quanta_alpha = subparsers.add_parser(
        "quanta-alpha-realize",
        help="Compile and fast-screen one three-expression QuantaAlpha proposal",
    )
    add_common(quanta_alpha)
    quanta_alpha.add_argument("--input", required=True, help="Frozen proposal JSON")
    quanta_alpha.add_argument(
        "--output", default="", help="Frozen realization JSON output path"
    )
    symbolic.add_argument(
        "--novelty-context", default="", help="Run-local symbolic novelty context JSON"
    )
    symbolic.add_argument(
        "--marginal-context",
        default="",
        help="Run-local symbolic marginal-aware search context JSON",
    )
    symbolic.add_argument(
        "--skip-validation", action="store_true", help="Forward --skip-validation"
    )
    symbolic.add_argument(
        "--materialize-candidate-rank",
        type=int,
        default=0,
        help="Materialize and validate a rerank candidate rank from an existing symbolic run",
    )
    symbolic.add_argument(
        "--factor-path",
        default="",
        help="Override final factor path for candidate materialization",
    )

    synthesis = subparsers.add_parser(
        "factor-synthesis", help="Wrap run_factor_synthesis.py"
    )
    add_common(synthesis)
    add_remote_executor_arguments(synthesis, load_defaults=load_remote_defaults)
    synthesis.add_argument("--market-db", help="Database ID in QUANT_DATA_BINDINGS.market_dbs")
    synthesis.add_argument(
        "--config",
        default=str(runner.REPO_ROOT / "config" / "synthesis" / "presets" / "lasso.yaml"),
        help="Path to factor synthesis YAML/JSON config (pass --config explicitly when the default config is absent)",
    )
    synthesis.add_argument(
        "--return-series-output-dir",
        default="",
        help="Override output directory for per-candidate return CSV artifacts",
    )
    synthesis.add_argument(
        "--slot-config",
        default="",
        help="Optional SlotConfig YAML/JSON path or jq_ashare_local",
    )
    synthesis.add_argument(
        "--slot-id",
        default="",
        help="Optional MarketSlot identity override",
    )
    synthesis.add_argument(
        "--factor-values-store",
        default="",
        help="Optional MarketFactorValueStore root directory",
    )
    synthesis.add_argument(
        "--frequency",
        default="",
        help="Optional synthesis and backtest frequency (e.g. 1d, 5min, 1h)",
    )
    synthesis.add_argument(
        "--confirm-backend",
        choices=("nautilus",),
        default=None,
        help="Run one confirmation backtest on the selected trial using the specified backend",
    )
    synthesis.add_argument(
        "--confirm-trial",
        default=None,
        help="Trial ID to confirm with --confirm-backend (required when multiple strategy_bundles are emitted)",
    )

    parent_screen = subparsers.add_parser(
        "parent-factor-screen",
        help="Rank eligible factors by residual RankIC against one exact parent",
    )
    add_common(parent_screen)
    add_remote_executor_arguments(parent_screen, load_defaults=load_remote_defaults)
    parent_screen.add_argument("--job", required=True, help="Frozen parent screen job JSON")
    parent_screen.add_argument("--output", required=True, help="Evidence JSON output path")

    monitor = subparsers.add_parser(
        "monitor-refresh", help="Build a structured monitor readiness summary"
    )
    add_common(monitor)
    monitor.add_argument("--database-path", default=str(runner._default_monitor_db()))

    gate_eval = subparsers.add_parser(
        "gate-evaluate",
        help="Evaluate a gate_request.v1 or gate_request.v2 JSON against read-only evaluation evidence",
    )
    add_common(gate_eval, subprocess_options=False)
    gate_eval.add_argument("--request", required=True, help="Gate request JSON path (gate_request.v1 or gate_request.v2)")

    trial_adjust = subparsers.add_parser(
        "trial-ledger-adjust",
        help="Run TrialLedger multiple-testing adjustment on a persisted trial_family.v1 JSON",
    )
    add_common(trial_adjust, subprocess_options=False)
    trial_adjust.add_argument("--family", required=True, help="Trial family JSON path (trial_family.v1)")
    trial_adjust.add_argument("--method", choices=("holm", "bh"), default=None, help="Override correction method (holm or bh)")
    trial_adjust.add_argument("--alpha", type=float, default=None, help="Override family significance level in (0, 1)")

    remote_actions = subparsers.add_parser("remote", help="Manage asynchronous Colab remote jobs").add_subparsers(dest="remote_action", required=True)
    for r_act in ("status", "collect", "cancel"):
        r_sub = remote_actions.add_parser(r_act)
        add_common(r_sub, subprocess_options=False)
        r_sub.add_argument("job_id")
        r_sub.add_argument("--remote-dir", default=None)
        if r_act == "collect":
            for f in ("--target-dir", "--target-output-db"):
                r_sub.add_argument(f, default="")
            for f in ("--expected-source-hash", "--expected-binding-hash", "--expected-profile-hash", "--max-feature-end"):
                r_sub.add_argument(f, default=None)

    snap_exp = subparsers.add_parser("remote-snapshot", help="Export Parquet snapshots for remote execution").add_subparsers(dest="remote_snapshot_action", required=True).add_parser("export")
    add_common(snap_exp, subprocess_options=False)
    for f in ("--output-dir", "--start", "--feature-end"):
        snap_exp.add_argument(f, required=True)
    for f in ("--label-end", "--bars-csv", "--factors-csv", "--csv-dir", "--market-db", "--slot-config"):
        snap_exp.add_argument(f, default=None)
    snap_exp.add_argument("--mode", choices=("general", "private_bindings"), default="general")
    for f in ("--table", "--label-table", "--static-table"):
        snap_exp.add_argument(f, action="append", default=[])

    rjob_actions = subparsers.add_parser("remote-job", help="Pack or run remote job payloads").add_subparsers(dest="remote_job_action", required=True)
    rjob_pack = rjob_actions.add_parser("pack")
    add_common(rjob_pack, subprocess_options=False)
    for f in ("--source-root", "--output-dir"):
        rjob_pack.add_argument(f, required=True)
    for f, d in (("--job-id", "remote-job"), ("--job-command", "single-factor-analysis"), ("--start", "2024-01-01"), ("--feature-end", "2024-06-30"), ("--label-end", None), ("--snapshot-id", None), ("--snapshot-dir", None), ("--binding-hash", None), ("--profile-hash", None), ("--output-context", None), ("--argv-json", None)):
        rjob_pack.add_argument(f, default=d)
    rjob_pack.add_argument("--arg", dest="job_argv", action="append", default=[])
    rjob_pack.add_argument("--include", dest="include_paths", action="append", default=None)
    rjob_pack.add_argument("--mode", choices=("general", "private_bindings"), default="general")
    rjob_pack.add_argument("--authorized-file", action="append", default=[])
    rjob_pack.add_argument("--runtime-scope", action="store_true")
    rjob_run = rjob_actions.add_parser("run")
    add_common(rjob_run, subprocess_options=False)
    for f in ("--job-dir", "--claim-remote-dir", "--work-root", "--result-dir"):
        rjob_run.add_argument(f, default=None)
    rjob_run.add_argument("--local", action="store_true")
    rjob_run.add_argument("--worker-id", default="worker-local")
    rjob_run.add_argument("--lease-ttl-sec", type=float, default=1800.0)

    rbundle_actions = subparsers.add_parser("remote-bundle", help="Verify or import remote ResultBundle payloads").add_subparsers(dest="remote_bundle_action", required=True)
    for b_act in ("verify", "import"):
        b_sub = rbundle_actions.add_parser(b_act)
        add_common(b_sub, subprocess_options=False)
        b_sub.add_argument("--bundle-dir", required=True)
        for f in ("--expected-source-hash", "--expected-binding-hash", "--expected-profile-hash", "--max-feature-end"):
            b_sub.add_argument(f, default=None)
        if b_act == "import":
            b_sub.add_argument("--target-dir", required=True)
            b_sub.add_argument("--target-output-db", default=None)

    bt = subparsers.add_parser("backtest", help="Run backtest on a v2 signal pack via a configured backend")
    add_common(bt, subprocess_options=False)
    bt.add_argument("--bundle", required=True, help="v2 signal pack directory (or StrategyBundle containing one)")
    bt.add_argument(
        "--backend",
        choices=("vectorbt_native", "nautilus", "vnpy", "crypto_perp_native"),
        default=None,
        help="Backtest backend (CLI overrides config backtest.backend; defaults to declarative rules routing)",
    )
    bt.add_argument("--config", default="", help="Optional JSON/YAML config file (reads backtest.*)")
    bt.add_argument("--slot", default="", help="SlotConfig path or slot_id")
    bt.add_argument("--market-db", default=None, help="Override market_db db_id or path")
    bt.add_argument("--start-date", default=None, help="Optional snapshot start date YYYY-MM-DD")
    bt.add_argument("--end-date", default=None, help="Optional snapshot end date YYYY-MM-DD")
    bt.add_argument("--initial-capital", type=float, default=None, help="Initial capital (default 1000000.0)")
    bt.add_argument("--book", type=float, default=None, help="Book size for unified metrics (default initial_capital)")
    bt.add_argument("--weight-tolerance", type=float, default=None, help="I5 weight deviation tolerance (default 0.01)")
    bt.add_argument("--timeout-sec", type=float, default=None, help="External backend subprocess timeout in seconds (default 600.0)")
    bt.add_argument("--env-root", default=None, help="Override isolated backend environment root")
    bt.add_argument("--execution-dir", default="", help="Optional stable execution directory for cache/reuse")
    bt.add_argument("--strategy-ref", default=None, help="Native strategy '<module>:<Class>' (or whitelisted path) for --backend nautilus or --backend crypto_perp_native")
    bt.add_argument("--strategy-params", default=None, help="Optional JSON parameter file for --strategy-ref")

    benv = subparsers.add_parser("backend-env", help="Manage isolated external backtest backend environments")
    benv_actions = benv.add_subparsers(dest="backend_env_action", required=True)
    benv_sync = benv_actions.add_parser("sync", help="Sync isolated backend environment from its lockfile")
    add_common(benv_sync, subprocess_options=False)
    benv_sync.add_argument("backend", help="External backtest backend identifier (e.g. nautilus, vnpy)")
    benv_sync.add_argument("--env-root", default=None, help="Override isolated backend environment root")
    benv_sync.add_argument("--task-root", default=None, help="Override managed output task root")

    backfill = subparsers.add_parser(
        "backfill-bar-neutralization",
        help="Backfill 4-mode bar_evaluation_* runs directly from stored raw factor values",
    )
    add_common(backfill, subprocess_options=False)
    backfill.add_argument("--market-db", required=True, help="Read-only market DuckDB path")
    backfill.add_argument("--results-db", required=True, help="Target results DuckDB path")
    backfill.add_argument("--factor-store-root", default=None, help="Explicit MarketFactorValueStore root")
    backfill.add_argument("--factor-id", action="append", dest="factor_ids", default=None, help="Factor ID filter (repeatable)")
    backfill.add_argument(
        "--factor-identity-hash",
        action="append",
        dest="factor_identity_hashes",
        default=None,
        help="Factor identity hash filter (repeatable)",
    )
    backfill.add_argument("--pool-name", default="static", help="Pool name (default: static)")
    backfill.add_argument(
        "--pool-config",
        default=None,
        help="Optional dynamic pool YAML/JSON config path for named PIT pools",
    )
    backfill.add_argument("--frequency", default="1d", help="Factor frequency (daily backfill only supports 1d)")
    backfill.add_argument("--slot-id", default=None, help="Optional slot ID filter")
    backfill.add_argument("--start-date", default=None, help="Inclusive start date YYYY-MM-DD")
    backfill.add_argument("--end-date", default=None, help="Inclusive end date YYYY-MM-DD")
    backfill.add_argument(
        "--neutralization-modes",
        default=None,
        help="Comma-separated neutralization modes (default: all 4 modes)",
    )
    backfill.add_argument("--horizons", default="1,5,10", help="Comma-separated positive Bar counts")
    backfill.add_argument("--entry-offset-bars", type=int, default=1)
    backfill.add_argument("--n-quantiles", type=int, default=5)
    backfill.add_argument("--min-cross-section-size", type=int, default=3)
    backfill.add_argument("--max-loss", type=float, default=0.35)
    backfill.add_argument("--winsorize-method", default="quantile")
    backfill.add_argument("--winsorize-percentile", type=float, default=0.025)
    backfill.add_argument("--mad-n", type=float, default=3.0)
    backfill.add_argument("--min-group", type=int, default=5)
    backfill.add_argument("--min-stocks", type=int, default=100)
    backfill.add_argument("--price-table", default="price_data_daily")
    backfill.add_argument("--fundamental-table", default="factor_data")
    backfill.add_argument("--industry-table", default="industry_membership")

    return parser
