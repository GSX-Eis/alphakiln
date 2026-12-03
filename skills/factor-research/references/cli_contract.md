# Public CLI and MCP contract

Use Python 3.11–3.12 and the `alphakiln` console entry point. For a source checkout, install it with `python3 -m pip install '.[synthesis,viz,mcp]'` from the repository root.

| Task | CLI command | stdio MCP tool |
| --- | --- | --- |
| Declarative bar import demo | `alphakiln import-demo` | `run_import_demo` |
| Offline symbolic mining demo | `alphakiln mining-demo` | `run_mining_demo` |
| Synthetic daily evaluation | `alphakiln daily-demo` | `run_daily_demo` |
| Synthetic Bar evaluation and DuckDB write | `alphakiln bar-demo` | `run_bar_demo` |
| Trusted daily factor and price CSV | `alphakiln single-factor-analysis --config daily.json` | `run_single_factor_analysis(config_path)` |
| Bar CSV evaluation | `alphakiln time-series-analysis --config bars.json --diagnostics-report --results-db evaluation.duckdb` | `run_time_series_analysis(config_path, results_db)` |
| Bar evaluation lookup | `alphakiln read-bar-evaluations --results-db evaluation.duckdb --limit 20` | `read_bar_evaluations(results_db, factor_name, limit)` |
| Fixed-weight synthesis demo | `alphakiln factor-synthesis-demo --method weighted_sum` | `run_factor_synthesis_demo` |
| Local VectorBT backtest demo with `[backtest]` | `alphakiln backtest-demo` | `run_backtest_demo` |
| Local Streamlit dashboard with `[viz]` | `alphakiln dashboard --results-db evaluation.duckdb` | CLI |
| Remote Colab job status | `alphakiln remote status <job_id>` | `get_remote_job_status(job_id, remote_dir)` |
| Remote Colab job collect | `alphakiln remote collect <job_id>` | `collect_remote_job(job_id, remote_dir)` |
| Remote Colab job cancel | `alphakiln remote cancel <job_id>` | `cancel_remote_job(job_id, remote_dir)` |

`--dry-run` returns `dry_run: true` and a `plan`. Add it to any demo, evaluation, synthesis, read-back or dashboard CLI command before execution. The MCP read tools (`read_bar_evaluations`, `get_remote_job_status`) are already read-only. Omit diagnostics or pass `--no-diagnostics-report` for cross-sectional Bar analysis. In MCP, set `diagnostics_report: false` for that mode because the tool defaults to `true`. MCP uses `alphakiln-mcp` as the primary entry point (legacy compatibility aliases remain available in `pyproject.toml`). Use absolute MCP input paths, since the client controls the server's working directory.

`single-factor-analysis` and `time-series-analysis` also accept optional `--executor {local,colab}` (default `local`, unchanged behavior), `--remote-dir <path>` (fallback `ALPHAKILN_REMOTE_DIR` / `QUANT_REMOTE_DIR`), `--wait` / `--no-wait` (default `--no-wait`), and `--wait-sec <seconds>`. Over MCP, `run_single_factor_analysis` and `run_time_series_analysis` accept `executor`, `remote_dir`, and `wait_sec` (default `0`): when `executor="colab"` and `wait_sec=0` or polling times out, the tool returns immediately with `ok: true`, `status: "submitted" | "running"`, `job_id`, and `next_actions` without blocking stdio. Run `tools/remote/colab_worker.ipynb` on Colab against the shared Drive directory to execute pending jobs.

Each operational CLI command prints one strict JSON object. Human logs go to stderr and help is plain text. Use `--compact` for compact stdout without child log tails. A success has `ok: true`, `exit_code: 0` and `next_actions`. Import results include `db_path`, `imported_rows`, `frequencies` and `quality_counts`. Mining results include `expression`, `compiled_factor_path`, `causal_gate` and `ic_preview`. Daily results (`single-factor-analysis` and `daily-demo`) include top-level `output_dir`, `ic_mean`, `ic_observations`, `causal_gate`, and per-period `horizons` entries with cross-sectional `adaptive_hac` (`nw94_prewhitened`), `holm` adjusted p values, and `interval_usability` (`calibration_status`). Bar analyses include `metrics` and `artifacts`. Backtest results include `engine`, `total_return`, `sharpe`, `max_drawdown` and `trades`. A cold `backtest-demo` run compiles VectorBT/Numba caches (~20–25s once); warm-cache execution finishes in under 1s. Errors have `ok: false` and an `error` object with `code`, `message`, `fix` and `retryable` (and `causal_gate` diagnostics on exit code `4`). Undefined numbers are JSON `null`. Over MCP, failing tool calls (`ok: false`) return `isError: true` while preserving the full JSON error payload, and all 12 tools carry `destructiveHint: false` (`read_bar_evaluations` and `get_remote_job_status` have `readOnlyHint: true`). For exit codes and statistical evidence, see [statistical gates](statistical_gates.md).

Relative daily config paths resolve from the config file. Bar paths and CLI path overrides resolve from the caller's working directory. Use writable paths outside the installed wheel, with the DuckDB outside the artifact directory. Use `--overwrite` only when intentionally replacing generated artifacts. For a working example and read-back procedure, see the [synthetic workflow](https://github.com/GSX-Eis/alphakiln/blob/main/docs/AI_WORKFLOW_SHOWCASE.md).
