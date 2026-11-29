# single-factor-analysis Configuration Reference

English · [简体中文](CONFIG.zh-CN.md)

Command:

```bash
jq-factor-lab single-factor-analysis --config config/demo.json --output-dir outputs/my-analysis
```

The configuration is a UTF-8 JSON object. A relative `--config` path is resolved from the current working directory; all paths inside the config file are resolved relative to the directory containing that config file. Absolute paths retain their meaning.

## Required Keys

| Key | Type and Meaning |
| --- | --- |
| `input_csv` | Non-empty string, daily price CSV; must contain `date`, `stock_code`, `close` |
| `factor_file` | Non-empty string, path to a trusted Python factor file |
| `factor_class` | Non-empty string, selects one factor class |
| `calendar_file` or `calendar_duckdb_path` | Exactly one valid path must be set. The former is a calendar JSON containing `sessions`, `start_date`, `end_date`, and `calendar_id`; the latter is an imported trading calendar DuckDB |

## Optional Keys and Defaults

| Key | Default | Validation |
| --- | --- | --- |
| `output_dir` | `outputs/daily/run-*/` | Non-empty string. When omitted, a dedicated directory is allocated each run. CLI `--output-dir` takes precedence |
| `periods` | `[1, 5, 10]` | Non-empty list; each item must be a positive integer; booleans are rejected |
| `execution_lag` | `1` | Non-negative integer; booleans are rejected |
| `n_quantiles` | `5` | Integer of at least 2; booleans are rejected |

Unlisted keys are not used by this CLI, and unknown keys are not strictly rejected; check your spelling. This config does not accept arbitrary training parameters for research orchestrators.

CLI `--output-dir` takes precedence over config `output_dir` and resolves relative to the **current working directory**; config `output_dir` resolves relative to the **config file directory**. Existing output directories are rejected, even if empty. Pass `--overwrite` to update result files while preserving other files in the directory. When both config and CLI omit the output directory, the CLI allocates a dedicated directory under the current working directory.

## Validation and Execution Order

1. Parse CLI arguments, read the config file, parse JSON, and require a top-level object.
2. Check `input_csv`, `factor_file`, and `factor_class`. If `output_dir` is specified in the config, validate it as well unless a CLI output path is already provided.
3. Validate types and values for `periods`, `execution_lag`, and `n_quantiles` in order.
4. Resolve explicit output paths, rejecting existing paths by default.
5. Require exactly one calendar source, load, and validate the calendar (prices themselves cannot define trading days). Example calendars represent fictional markets only.
6. Read prices and sequentially validate required columns, non-null values, dates (no nulls, timezone-naive, midnight), stock keys, duplicate keys, and finite positive `close`/`factor` (default `factor=1`). Then verify at least two instruments and validate calendar coverage.
7. Load the trusted factor file and select exactly one class. Compute the factor in an in-memory DuckDB, then evaluate forward returns `price[t + lag + period] / price[t + lag] - 1`.
8. Require valid IC results, then publish outputs with `summary.json` written as the completion marker.

Common configuration, file, and computation errors cause the CLI to output `Analysis failed: ...` and exit non-zero; the JSON success summary is written to stdout. Single-instrument inputs also return `error.code = insufficient_cross_section_assets` on stdout, with stderr advising either multi-instrument prices or running `time-series-analysis --analysis-mode time_series` on Bar data. See [JoinQuant Build](JOINQUANT.md) and [Canonical Data Reads](CANONICAL_DATA_READS.md) for the error contracts of the builder and versioned read example.
