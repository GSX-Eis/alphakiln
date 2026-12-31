# single-factor-analysis Configuration Reference

English · [简体中文](CONFIG.zh-CN.md)

Command:

```bash
alphakiln single-factor-analysis --config config/demo.json --output-dir outputs/my-analysis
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

Set `causal_gate_window_years` to a finite positive number (default `2.0`) or `"full"` for all history. The CLI option `--causal-gate-window-years 3.5` overrides the configured value. The gate can expand the window when evidence is insufficient. Cache entries are isolated by requested window and actual verification dates. Factor materialization still covers the entire requested period.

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

---

# Market Package & Execution Rules Configuration (`config/markets/`)

Hand-maintained market packages live under `config/markets/<market>/` in strict YAML validated by Pydantic v2 (`extra="forbid"`, `frozen=True`) via `utils/config/schemas/markets.py` and `utils/contracts/execution_rules.py` (see also [Configuration Layout](../config/README.md)).

## `execution_rules.v1` and the 5 Orthogonal Capability Axes

`utils/contracts/execution_rules.py` (`ExecutionRulesConfig` / `ExecutionRuleSet`) replaces the removed `slots/cn_futures/rules.py` module and expresses market execution rules across 5 orthogonal capability axes:

| Axis | Field | Allowed Values / Constraints |
| --- | --- | --- |
| Fee | `fee_model` | `kind ∈ {"offset_schedule", "maker_taker", "flat_bps"}` (default `"offset_schedule"`), `supports_close_today` (bool), `stamp_duty_sell_rate` (`>= 0`) |
| Margin | `margin_model` | `kind ∈ {"none", "portfolio_margin", "futures_margin", "isolated_cross_mmr"}` (default `"futures_margin"`), `liquidation_price_source ∈ {"bar_close", "mark_price"}` (default `"bar_close"`) |
| Carry | `carry_model` | `kind ∈ {"none", "funding_rate", "borrow_dividend"}` (default `"none"`), `settlement_hours` (optional tuple of ints in `[1, 24]`) |
| Price Limit | `price_limit_model` | `enabled` (bool, default `true`), `limit_reference ∈ {"prev_close", "none"}`. When `enabled=true`, `limit_pct ∈ (0, 1)` is required on `products`/`defaults`; when `enabled=false`, `limit_reference` defaults to `"none"` and `limit_pct` is forbidden |
| Fill | `fill_model` | `kind ∈ {"bar_open", "bar_close", "l2_orderbook"}` (default `"bar_open"`), `t_plus` (int `>= 0`, default `0`) |

Additional contract rules:

- **4-level deterministic resolution (`ExecutionRuleSet.resolve()`)**: (1) explicit `contracts[contract_id]`, (2) explicit `product_root` lookup in `products`, (3) `instrument_kind` lookup in `defaults` (`spot`, `dated_futures`, `linear_perp`, `inverse_perp`, `option`, `equity`, `futures`), and (4) `prefix_alpha` regex inference **only** when `product_root_inference: prefix_alpha` is explicitly opted in (default is `"none"`).
- **Per-entry fields**: `fee_mode ∈ {"per_lot", "notional_rate"}`, `fee_open`, `fee_close`, `fee_close_today`, `margin_rate ∈ (0, 1]`, optional `maintenance_margin_rate` (must satisfy `maintenance_margin_rate <= margin_rate`), `tick_size > 0`, optional `point_value > 0`, and conditional `limit_pct`.
- **Legacy `cn_futures_rules.v1` retired (fail-closed)**: `parse_execution_rules()` accepts only `schema_version: execution_rules.v1` and rejects legacy `cn_futures_rules.v1` payloads fail-closed (including `config/markets/cn_futures/rules.yaml`, which now declares `schema_version: execution_rules.v1` directly).

## `MarketDbProfile` Currency Extension & Built-in 24/7 UTC Calendars

- **Currency codes (`utils/market_db/profile.py`, `utils/config/schemas/markets.py`)**: `MarketDbProfile.currency` accepts 3-to-8-letter uppercase codes matching `^[A-Z]{3,8}$`, enabling native crypto quote/settlement symbols (`USDT`, `USDC`, `BUSD`, etc.) alongside 3-letter fiat ISO codes (`CNY`, `USD`) and legacy `XUT`.
- **Built-in 24/7 UTC calendars (`utils/session_calendar.py`)**: `BUILTIN_CALENDAR_IDS` provides `UTC_24X7` and `BINANCE_UTC` with exact 7-day UTC half-open `[00:00, next 00:00)` sessions (`weekdays: 0..6`, `timezone: UTC`). Market `database.yaml` files can declare `calendar_source: builtin` with `calendar_id: UTC_24X7` (or `BINANCE_UTC`) without repeating `custom_sessions` blocks or external calendar dependencies.

## Synthetic Market Configuration Templates (`config/markets/`)

All market templates under `config/markets/` use synthetic identifiers and synthetic parameters (no real exchange feeds or private parameters):

| Package Directory | `db_id` | Calendar (`source`) | Currency | Rules Schema / Highlights |
| --- | --- | --- | --- | --- |
| `config/markets/cn_equity/` | `cn_equity_jq_v1` | `XSHG` (`local_crosschecked`) | `CNY` | `calendar.yaml`, `data_access.yaml`, `database.yaml`, `universes.yaml` |
| `config/markets/us_equity/` | `us_equity_fixture_v1` | `XNYS` (`pmc`) | `USD` | `database.yaml` (`XNYS`/`XNAS`, T+0) |
| `config/markets/cn_futures/` | `cn_futures_v1` | `CN_FUTURES` (`instrument_metadata`) | `CNY` | `calendar.yaml`, `database.yaml`, `rules.yaml` (`execution_rules.v1`, `product_root_inference: prefix_alpha`, `supports_close_today: true`) |
| `config/markets/cme_futures/` | `cme_futures_v1` | `CMEGlobex_Equity` (`pmc`) | `USD` | `database.yaml`, `rules.yaml` (`execution_rules.v1`, `dated_futures`, `per_lot` + `notional_rate`) |
| `config/markets/global_futures/` | `global_futures_v1` | `CMEGlobex_Equity` (`pmc`) | `USD` | `database.yaml` (`CME`/`CBOT`/`NYMEX`/`COMEX`) |
| `config/markets/crypto_binance_spot_v1/` | `crypto_binance_spot_v1` | `BINANCE_UTC` (`custom_sessions`) | `XUT` | `database.yaml` (spot bars) |
| `config/markets/crypto_binance_um_perp/` | `crypto_binance_um_perp_v1` | `UTC_24X7` (`builtin`) | `USDT` | `database.yaml`, `rules.yaml` (`execution_rules.v1`, `linear_perp`, `isolated_cross_mmr`, `mark_price`, 8h `funding_rate`) |
| `config/markets/crypto_multi_venue/` | `crypto_multi_venue_v1` | `UTC_24X7` (`builtin`) | `USDT` | `database.yaml`, `rules.yaml` (`execution_rules.v1`, multi-venue `BINANCE` + `SYNVENUE` with per-venue fee overrides) |

Shared calendar overrides live in `config/markets/_shared/calendar_overrides.yaml`, and public index/academic database profiles live in `config/markets/cn_index_akshare_v1/` and `config/markets/kf_us_portfolios_v1/`.

## Backtest Backend Configuration Keys & Environment Variables (`backtest` Harness)

When invoking `python3 -m tools.agent_harness.cli backtest --config <file>`, the `backtest` mapping supports the following backend execution and security keys:

| Key / Env Var | Scope & Default | Contract / Validation |
| --- | --- | --- |
| `backtest.l2_reference_price` | `crypto_perp_native` + `l2_orderbook`, default `"bbo_directional"` | Allowed values: `"bbo_directional"` or `"mid"`. Determines the causal pre-sweep L2 reference price used for declarative order sizing (never falls back to `bars.open`). Hashed into `run_key`. |
| `backtest.slippage_overrides` | `crypto_perp_native` only, default `None` | Optional mapping of `contract_id -> rate`, `(contract_id, side) -> rate`, or `contract_id -> {"BUY", "SELL", "DEFAULT"}`. Resolution precedence: `(contract_id, side) > contract_id > backtest.slippage_rate`. Rates must be finite and `>= 0` (and `< 1.0` for `SELL` or contract-level defaults). Applied **only to regular strategy fills** (stacked on top of L2 VWAP); **exempt on `liq-close-*` liquidation fills**. Hashed into `run_key`. |
| `backtest.venue_capitals` | `nautilus` / `crypto_perp_native`, default `None` | Mapping of `{venue: positive_capital}` whose sum must equal `initial_capital`. Isolates per-venue wallets so liquidation on one venue never spills into another. Invoke via standalone `backtest` runs (not `run_capital_batch`, which overrides `initial_capital` per tier). |
| `backtest.allowed_strategy_roots` | `nautilus` / `crypto_perp_native` with `--strategy-ref`, default `None` | Optional list of external strategy directories that **only narrows** operator-authorized `ALPHAKILN_STRATEGY_ROOTS` (fail-closed if any entry lies outside `ALPHAKILN_STRATEGY_ROOTS` or if the env var is unset). |
| `backtest.gate.max_abs_weight_deviation` | Declarative mode only | Fail-closed at preflight (`EXIT_PRECONDITION = 2`) when combined with `--backend crypto_perp_native --strategy-ref`, where target-weight I5 reconciliation is explicitly `status="not_applicable"`. |
| `ALPHAKILN_STRATEGY_ROOTS` | Operator env var, default empty | OS path-separator (`os.pathsep`) list of operator-authorized external strategy root directories for trusted local CLI runs. Empty = built-in strategy directories only. Hard-disabled in low-trust MCP entrypoints (`tools/_mcp_worker.py`). |
| `QUANT_PROTECTED_READONLY_ROOTS` / `QUANT_PROTECTED_ROOTS` | Operator env vars, default empty | OS path-separator lists of additional read-only root directories protected from writes and recursive cleanup (`QUANT_PROTECTED_ROOTS` kept for backward compatibility). Combined with exact-root protection on `/` and external volume mount roots (`/Volumes` and top-level volume mounts, while allowing writable subdirectories underneath), `QUANT_DATA_BINDINGS` DBs + sidecars, repository read-only assets, and per-run inputs (`utils/protected_paths.py`). |
