# JoinQuant Runtime Toolchain

English · [简体中文](JOINQUANT.zh-CN.md)

The public release provides `JQFactorAdapter`, shared factor execution modules, and a single-file builder, allowing users to package their own factors for JoinQuant execution. Local builds do not access the network; generated files request JoinQuant data at runtime.

```bash
python3 -m targets.jq_cloud.build_strategy \
  --factor-files examples/momentum.py \
  --requirements config/factors/requirements.yaml \
  --cloud-api-mapping config/targets/jq_cloud/api_mapping.yaml \
  --single-file --index 000300.XSHG \
  --out outputs/demo_jq_strategy.py
```

`python3 -m targets.jq_cloud` invokes the same CLI entrypoint (`scripts/build_jq_strategy.py` has been moved into `targets/jq_cloud/` and `scripts/` is excluded from the built wheel). Public mode is enabled by default, or pass `--public` explicitly. `--factor-files` is required; `--requirements` is optional (required for export bundles such as `export-strategy --target jq_cloud` or explicit overrides, whereas omitting `--requirements` derives windows and fields from each factor class's `FACTOR_CONTRACT` / `WARMUP_SESSIONS` / `REQUIRED_HISTORY_WINDOW` declarations without reading `config/factors/requirements.yaml`). All paths resolve relative to the current working directory. `--factors` can specify class names; when omitted, all factor classes found in the listed modules are included. Top-level helpers and constants of the entire module are also inlined—review module contents first.

Default factor directories are not scanned. Recursive `from factors...` dependencies must also be explicitly listed in `--factor-files` and resolve relative to the repository root where the builder is installed; external single-file factors may be specified by absolute path. Duplicate class names, unknown specified classes, and missing files reject the build. Arbitrary third-party libraries are not auto-bundled; third-party dependencies must be provided by the JoinQuant environment itself.

When `--cloud-api-mapping` is omitted, the mapping is empty. The included base mapping supports market cap, valuation, and raw money flow; `get_factor_values` defaults to an empty list, to which users can add needed JoinQuant field names. Personal field selections, rolling money-flow parameters, and original experiment configs are not included. Industries support `sw_l1_code` and `sw_l1_name`.

History windows are derived from each factor's `min_days` (daily) or `min_bars` (minute frequencies) in `requirements` plus `slack_ratio`, taking the maximum across the current frequency group. Edit the corresponding `requirements` to adjust windows. The previously ineffective `--window` argument has been removed; passing it now fails with an unknown-argument error (exit code 2) rather than being silently ignored. All three output paths follow the same window calculation rules.

`--freq daily/1m/5m` selects a single-frequency output; `--single-file` merges frequencies; omitting both writes suffixed files per frequency. Although the legacy builder still classifies 15/30/60-minute declarations into the 5-minute group, those frequencies are not supported by the public build examples. Minute mode fetches and trims by complete trading day and is primarily intended for completed trading days.

By default, the generated entry point computes the first factor on the previous trading day's index constituents and logs the output; `--index` changes the index. It places no orders, performs no rebalancing, and auto-publishes no strategy; for multi-factor calls, use `compute_factor_batch` in the generated module. Callers must supply the actual trading strategy entry point.

The adapter unifies market and non-market fields, checks for empty data, missing fields, and duplicate keys, and supports price PIT adjustment. Backtest mode calls JoinQuant forward adjustment; research mode combines raw prices with adjustment factors. PIT price adjustment does not guarantee alignment with all financial-event timestamps or real trading ledgers.

API injection hooks are preserved for offline testing. Live runs require an existing JoinQuant environment and corresponding data permissions; local JQData SDK, login, bulk data downloads, remote file transfer, and automated backtest submission are not included. Local CSV-to-DuckDB import remains a standalone offline feature. Legacy online adjustment classes are not restored.

Generation, loading, calculation, missing-input, and recursive-dependency boundaries have been tested with synthetic inputs. Acceptance has not been run against live JoinQuant. The bundler targets the project's local Python version; compatibility rewrites do not constitute a guarantee for arbitrary cloud Python or third-party dependency versions.

## Pre-Build Checks

The bundler isolates top-level helper functions and assignments (including `lambda`s) per factor module while preserving scopes for function parameters, local variables, and default arguments. Bindings inside module-level `if`/`try`/`for` control flow, as well as class-body bindings sharing names with module globals (such as `offset = offset`), are currently rejected explicitly. When encountering `factor_namespace_isolation_failed`, move such helper definitions to an explicit top level or rename explicit class attributes so they do not collide with module globals; do not bypass the check before uploading.

The cloud API mapping must be a JSON object. `get_price` and `get_factor_values` take lists of strings, `get_valuation` takes a string-to-string mapping, and each entry in `get_money_flow` must contain a string `field`; when configuring `rolling_days`, also supply a positive integer `min_periods` not exceeding the window. Unused keys may be omitted, but `null` cannot substitute for a list or object. Type errors in the config report the offending field path before generating files.

## Input Selection Errors

If explicit files contain duplicate factor class names, `duplicate_factor_class_in_explicit_files` is returned; if `--factors` requests an undiscovered class, `requested_factor_class_missing` is returned. Both failures write JSON (`ok: false`, `error.code/message/details`) to stderr with exit code 1 and stop before writing build outputs. `details.classes` lists the conflicting or missing class names; rename or fix your selection and rebuild.
