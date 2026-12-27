# Custom Market `slot.yaml` Onboarding and `DeployTarget` Export Guide

English · [简体中文](CUSTOM_MARKET_AND_DEPLOY_GUIDE.md)

## Declare and Import Market Data

Start from the [Crypto 24/7 example](../examples/declarative_crypto/slot.yaml) (when importing into MarketDB, see also [import_slot.yaml](../examples/declarative_crypto/import_slot.yaml) and [market_db.yaml](../examples/declarative_crypto/market_db.yaml)).
Relative paths resolve from the directory of the configuration file. Configurations must cover all sessions and instruments required by the study and declare timestamp semantics and data versions.

~~~yaml
schema_version: 1
slot_id: crypto_example
market_domain: custom:crypto
calendar:
  provider: custom_sessions
  options:
    calendar_id: crypto_utc
    start: "2026-01-03"
    end: "2026-01-31"
    custom_sessions:
      timezone: UTC
      weekdays: [0, 1, 2, 3, 4, 5, 6]
      segments:
        - {open: "00:00", close: "00:00", open_day_offset: 0, close_day_offset: 1}
bar_feed:
  provider: csv_files
  options:
    paths: [bars.csv]
    exchange: SPOT
    frequency: 1h
    timestamp_anchor: bar_end
    source_timezone: UTC
    volume_mode: interval
    data_version: sample-v1
    column_mapping: {symbol: instrument_id, time: timestamp, open: open, high: high, low: low, close: close, volume: volume}
universe:
  provider: static
  options:
    instruments:
      BTC-USD.SPOT: {asset_class: crypto, currency: USD}
      ETH-USD.SPOT: {asset_class: crypto, currency: USD}
    universes:
      spot: [BTC-USD.SPOT, ETH-USD.SPOT]
aux_features: {provider: none}
microstructure: {provider: open}
execution_profile:
  entry_price_field: open
  exit_price_field: close
  min_entry_offset_bars: 1
  exit_adjustment: 0
  return_unit: decimal
  gap_rule: endpoints_only
  boundary_policy: cross_session
  allow_short: true
~~~

Prepare a local `bars.csv` containing the configured column names (using exchange-suffixed identifiers such as `BTC-USD.SPOT`). Below is a three-step workflow using the built-in example that can be copied and run directly from the repository root (initialize MarketDB → import and derive `2h` Bars → read the Slot in Python):

~~~sh
mkdir -p work
python3 -m tools.agent_harness.cli market-db init \
  --profile examples/declarative_crypto/market_db.yaml --db work/crypto-bars.duckdb
python3 -m tools.agent_harness.cli import-bars \
  --manifest examples/declarative_crypto/import_slot.yaml \
  --db work/crypto-bars.duckdb --derive 2h
~~~

~~~python
import pandas as pd
from slots import build_slot_from_config
from utils.time_axis import Frequency

slot = build_slot_from_config("examples/declarative_crypto/import_slot.yaml")
bars = slot.bar_feed.read_execution_bars(
    ["BTC-USD.SPOT"], Frequency.parse("1h"),
    start_utc=pd.Timestamp("2026-01-03T00:00:00Z"),
    end_utc=pd.Timestamp("2026-01-03T03:00:00Z"),
)
~~~

If using the custom template above instead, save the configuration and bars as `work/my_crypto/slot.yaml` and `work/my_crypto/bars.csv` (full evaluation and synthesis require bars spanning multiple sessions and valid factor values), then point `--manifest` to `work/my_crypto/slot.yaml` and call `build_slot_from_config("work/my_crypto/slot.yaml")`.

Check the coverage and gap counts returned by the import. A declarative Slot reads inputs through its own `bar_feed`. The imported DuckDB can be used for auditing. To make the Slot read from DuckDB, explicitly select the `duckdb_table` data source in the configuration and declare the path and table.

## Computation, Evaluation, and Synthesis

Bind existing `FactorBase` subclasses to the same Slot, then write to Scheme B storage. `Momentum` and `Reversal` in the example represent two factor classes already implemented in the project.

~~~python
from slots import build_slot_from_config
from utils.market_factor import MarketFactorValueStore

slot = build_slot_from_config("work/my_crypto/slot.yaml")
store = MarketFactorValueStore("work/crypto-factors")
for factor_type, name in [(Momentum, "momentum"), (Reversal, "reversal")]:
    factor = factor_type(
        None, name, "2026-01-03", "2026-01-31", slot=slot,
        stock_pool=["BTC-USD.SPOT", "ETH-USD.SPOT"], data_frequency="1h",
        analysis_mode="time_series",
    )
    print(factor.save_bar_factor_values(store).factor_identity_hash)
~~~

Set the same Slot, dates, and factor identity in `evaluation.json`. Time-series mode evaluates per instrument. Cross-sectional mode requires sufficient available instruments at every signal timestamp.

~~~json
{
  "slot_config": "work/my_crypto/slot.yaml",
  "slot_id": "crypto_example",
  "factor_store_root": "work/crypto-factors",
  "factor_id": "momentum",
  "start_date": "2026-01-03",
  "end_date": "2026-01-31",
  "frequency": "1h",
  "analysis_mode": "time_series",
  "horizons": [1, 6],
  "n_quantiles": 2
}
~~~

~~~sh
python3 -m tools.agent_harness.cli time-series-analysis \
  --config evaluation.json --output-dir work/crypto-evaluation
~~~

When multiple registered identities exist, fix the selection with `factor_identity_hash` during evaluation. Inspect valid counts, exclusion reasons, and statistics in `bar_evaluation.v2` before configuring synthesis. The following `synthesis.json` uses the same date range and both factors.

~~~json
{
  "analysis_period": {"start_date": "2026-01-03", "end_date": "2026-01-31"},
  "factor_groups": {"all": {"factors": ["momentum", "reversal"]}},
  "synthesis_methods": {
    "mix": {"method": "weighted_sum", "factor_group": "all",
            "weights": {"momentum": 0.7, "reversal": 0.3},
            "preprocess": {"ALL": "raw_zscore"}}
  },
  "performance_evaluation": {
    "top_k_strategy": {"enabled": true, "top_k": 1, "holding_period": 6, "rebalance_freq": "bar"}
  },
  "output_settings": {"composite_factor_prefix": "crypto"}
}
~~~

~~~sh
python3 -m tools.agent_harness.cli factor-synthesis \
  --config synthesis.json --slot-config work/my_crypto/slot.yaml --slot-id crypto_example \
  --factor-values-store work/crypto-factors --frequency 1h --run-id crypto
~~~

Retrieve the bundle path from `metrics.strategy_bundle.bundle_dir` in the success output. If the config generates multiple candidates, select from `metrics.strategy_bundles` by evaluation and trial identity. Inspect VectorBT trade counts, equity curve, and backtest returns, as well as the factor identities and execution config locked in the bundle.

## Export Signals

`target_positions` contains rebalance decision timestamps `timestamp_utc`, corresponding `session_id`, `instrument_id`, and `target_weight`, supplied as Parquet or JSONL. When initial order deltas need to be computed from current positions, pass `--current-positions` as a JSON object mapping instruments to current weights. If the bundle already binds a target-positions file, `--target-positions` may be omitted.

When generating opening positions from VectorBT rebalance audits, use `decision_target_weight` from `target_instructions.csv`. This field divides instruction dollar amount by the simulated portfolio equity marked to open prices before execution, and stays empty when an open price for a held instrument is missing or equity is invalid. The legacy field `target_weight` is for close-mark diagnostics. Export timestamps use the execution Bar's UTC open time, or for overnight futures, the owning session's open time.

~~~sh
python3 -m tools.agent_harness.cli export-strategy --target signal_export \
  --bundle-dir "$BUNDLE" --output-dir work/signal-candidate --target-positions positions.parquet

python3 -m tools.agent_harness.cli verify-target-alignment --target signal_export \
  --bundle-dir "$BUNDLE" --artifact-dir work/signal-candidate --reference-positions positions.parquet
~~~

Verify the SHA-256 digests of the Parquet, JSONL, and `trade_orders.jsonl` outputs using `deploy_manifest.json`. Supplying reference positions additionally compares target weights. Both Harness commands emit `execution_result.v1`. Inspect the export manifest in `metrics.deploy_manifest` and the verification checks and diffs in `metrics.alignment_report`.

### `signal_export.v2` MarketDB Identity Export

When exporting and verifying `signal_export.v2` (including the 4-field `market_identity`: `db_id`, `profile_hash`, `calendar_hash`, `slot_id`), pass both `--market-db <db_id>` (from `QUANT_DATA_BINDINGS.market_dbs`) and `--slot` / `--slot-config`:

~~~sh
python3 -m tools.agent_harness.cli export-strategy --target signal_export \
  --bundle-dir "$BUNDLE" --output-dir work/signal-candidate \
  --target-positions positions.parquet --market-db cn_futures_v1 --slot path/to/slot.yaml

python3 -m tools.agent_harness.cli verify-target-alignment --target signal_export \
  --bundle-dir "$BUNDLE" --artifact-dir work/signal-candidate \
  --market-db cn_futures_v1 --slot path/to/slot.yaml
~~~

Providing only one of the two arguments, referencing an unknown `db_id`, or failing to load the slot configuration fails closed without falling back to v1. Omitting both arguments preserves the legacy `signal_export.v1` default; the external backtest entrypoint `backtest` accepts only `signal_export.v2`, so v1 packs must be re-exported with the arguments above.

## Export JoinQuant Candidates

Use a standalone `weighted_sum` bundle on A-shares `jq_ashare_local` with a long-only execution profile. Factor sources and features must map cleanly to the current JoinQuant offline compilation contract. When needed, repeat `--factor-file` for export and pass `--requirements` JSON.

~~~sh
python3 -m tools.agent_harness.cli export-strategy --target jq_cloud \
  --bundle-dir "$ASHARE_BUNDLE" --output-dir work/jq-candidate

python3 -m tools.agent_harness.cli verify-target-alignment --target jq_cloud \
  --bundle-dir "$ASHARE_BUNDLE" --artifact-dir work/jq-candidate \
  --trusted-manifest-hash "$TRUSTED_MANIFEST_HASH" \
  --replay-inputs replay.json --reference-factors factors.parquet --reference-positions weights.json
~~~

`replay.json` contains `stocks`, ISO `asof`, and `bars_by_frequency` keyed by JoinQuant frequency codes (for example, `daily` mapping to an array of records with `date`, `code`, and required market columns). Reference factors Parquet is indexed by instrument code with one column per factor.
`TRUSTED_MANIFEST_HASH` comes from `metrics.deploy_manifest.manifest_hash` produced by a locally trusted compile/export run. Store that value separately in a trusted run record, then use it to verify the received candidate directory. The copy inside the candidate directory is only for checking file integrity.
Virtual replay executes the verified candidate Python code, so include only trusted factor sources at compile time.
`weights.json` is an object mapping instrument codes to target weights. The result reports candidate syntax, loading, runtime budget, and virtual cloud factor/position checks. Hand off for human review after verification.

## Scheme A1 Dual-Track Backtest Backend Selection Guide

When running formal backtests from a `signal_export.v2` pack (`python3 -m tools.agent_harness.cli backtest`), AlphaKiln uses the **Scheme A1 dual-track architecture**, validating capabilities fail-closed across backends without silent fallback:

| Backend (`--backend`) | Role & Runtime | Supported Markets & Capability Boundaries | Typical Config / Entrypoint |
| --- | --- | --- | --- |
| `vectorbt_native` | Built-in vectorized engine (no isolated environment required) | Standard daily/Bar portfolio research and fast backtests (CN A-shares, US equities/ETFs, etc.) | Default for non-futures without explicit rule routing |
| `nautilus` | `nautilus_trader==1.231.0` (isolated Python 3.12 lockfile subprocess, see `tools/backtest_backends/nautilus/pyproject.toml`; adapter uses `NETTING` + `MARGIN` account semantics) | CN domestic futures (`FuturesContract`, `close_today`, price limits, margin), CME futures, crypto spot (`CurrencyPair` fractional `qty_step`), crypto dated delivery futures (`CryptoFuture` fractional `qty_step`), equities (`Equity`), multi-venue isolation (`venue_capitals`), and streaming L2 matching; supports `--strategy-ref` and `--strategy-params` (does not support linear perpetual funding, isolated wallets, or mark-price MMR liquidation) | Run `backend-env sync nautilus`, then `backtest --backend nautilus` |
| `crypto_perp_native` | AlphaKiln native deterministic linear perpetual engine (`tools/backtest_backends/crypto_perp_native/`) | USDT-margined linear perpetuals (`linear_perp`) in two modes: (1) **Declarative target-weight mode**: 1h/4h/8h mark-price funding (`funding_rates`), isolated/cross mark-price MMR liquidation (requires `mark_and_index_bars`), causal L2 sizing (`l2_reference_price`, never reading `bars.open`), stress slippage on regular fills (`slippage_overrides`), and per-venue capital isolation (`venue_capitals`); (2) **`--strategy-ref` event-driven mode**: read-only causal `PerpContext`, `pit_events`, `schedule_timer`, optional IOC `limit_price`, and `on_liquidation` callback (ships synthetic reference strategy `multi_event_hedge:MultiEventHedgeStrategy`) | Declare `backtest.rules_path` in `--config` and run `backtest --backend crypto_perp_native --config ...` (for event-driven mode add `--strategy-ref multi_event_hedge:MultiEventHedgeStrategy --strategy-params ...`) |
| External `execution_record.v2` import | Custom simulator or pure on-chain DeFi executor emitting the 5-table ledger directly | Any external matching engine or pure on-chain strategy (e.g., logging gas fees in `cashflows(kind="gas")`), verified via `tools.backtest_backends.importer.import_execution_record` for provenance hashes, fill price/L2 VWAP bounds, position continuity, cash conservation, and I5 target-weight alignment given matching `signal_export.v2`, snapshot, readable MarketDB, and positive `initial_capital` | `write_execution_record(...)` + `import_execution_record(..., signal_pack=..., snapshot_manifest=..., market_db=..., options=ImportVerificationOptions(initial_capital=...))` |
| `vnpy` | Static registration placeholder (`implemented=False`) | Raises `BackendNotImplementedError` fail-closed on invocation without falling back to another engine | — |

For IOC orders, `crypto_perp_native` checks `limit_price` against the raw executable quote before applying slippage. Slippage can push the final buy price above the limit or the final sell price below it.

### 3-Level Deterministic Backend Routing & Fail-Closed Boundaries

The `backtest` subcommand resolves the backend in this precedence order (`tools/agent_harness/handlers/backtest.py`):

1. **Explicit selection**: CLI `--backend` (or config `backtest.backend`) takes priority, then validates compatibility against the Slot, instruments, and `execution_rules.v1` fail-closed;
2. **Declarative rule routing**: When `--backend` is omitted and `backtest.rules_path` (`execution_rules.v1`) is supplied, `linear_perp` configs enabling `funding_rate` / `isolated_cross_mmr` / `mark_price` route to `crypto_perp_native`; otherwise validated configs route to `nautilus`;
3. **Default fallback**: Without explicit rules, CN domestic futures slots route to `nautilus`, and all other slots default to `vectorbt_native`.

**3 Fail-Closed Contract Reservations**: Coin-margined inverse perpetuals (`instrument_kind="inverse_perp"` / `pnl_model="inverse"`) and options (`instrument_kind="option"`) are explicitly rejected in `utils/slots/contracts.py` and across all backtest engines; pure on-chain DeFi integrates exclusively via external `execution_record.v2` import.

~~~yaml
# work/my_perp/backtest.yaml (explicitly bind execution rules and required auxiliary snapshot tables)
backtest:
  rules_path: config/markets/crypto_binance_um_perp/rules.yaml
  aux_tables:
    mark_and_index_bars: mark_and_index_bars
    funding_rates: funding_rates
~~~

> Note: Pass a config file containing `backtest.rules_path` via `--config`; omitting `--config` causes `_load_explicit_rules` to return `None`, falling back to default zero fees and skipping `settlement_hours` funding filtering. In addition, `crypto_perp_native` strictly requires `mark_and_index_bars` in the snapshot (auto-discovered when `backtest.aux_tables` is omitted and the matching MarketDB has the table; prepare `funding_rates` / `orderbook_l2` as well when funding or `fill_model.kind="l2_orderbook"` is enabled).

~~~sh
# 1. Sync the isolated Python 3.12 lockfile environment before first use of Nautilus
python3 -m tools.agent_harness.cli backend-env sync nautilus

# 2. Run a declarative perpetual backtest on a v2 signal pack (passing --config for rules_path and aux tables)
python3 -m tools.agent_harness.cli backtest \
  --bundle work/signal-candidate \
  --backend crypto_perp_native \
  --config work/my_perp/backtest.yaml \
  --slot work/my_perp/slot.yaml \
  --initial-capital 10000

# 3. Run crypto_perp_native in event-driven mode using the built-in synthetic reference strategy (requires fill_model=l2_orderbook)
python3 -m tools.agent_harness.cli backtest \
  --bundle work/signal-candidate \
  --backend crypto_perp_native \
  --strategy-ref multi_event_hedge:MultiEventHedgeStrategy \
  --strategy-params work/my_perp/strategy_params.json \
  --config work/my_perp/backtest.yaml \
  --slot work/my_perp/slot.yaml \
  --initial-capital 12000
~~~

### External Strategy Allowlist, L2 Slippage Semantics & External Volume Protection

- **Shared cross-engine strategy loader & privilege containment (`tools/backtest_backends/strategy_loader.py`)**:
  - Defaults to built-in repository strategy directories only (`tools/backtest_backends/nautilus/strategies/` and `tools/backtest_backends/crypto_perp_native/strategies/`);
  - External strategy root directories may **only be authorized by the operator env var `ALPHAKILN_STRATEGY_ROOTS`** (separated by `os.pathsep`); task config `backtest.allowed_strategy_roots` can **only narrow** that set and never widen it (any entry outside `ALPHAKILN_STRATEGY_ROOTS` is rejected fail-closed);
  - Low-trust entrypoints (`tools/_mcp_worker.py` / MCP Server) hard-disable external strategy loading (built-in strategies only);
  - Lexical normalization plus `dir_fd` (`O_DIRECTORY | O_NOFOLLOW`) prevents symlink escapes, executes only the exact SHA-256 bytes bound to `run_key` / `record.json`, and redacts external strategy paths/diagnostics from public outputs.
- **`l2_reference_price`, `slippage_overrides`, and event-driven I5 policy**:
  - `backtest.l2_reference_price` (`"bbo_directional"` default or `"mid"`) selects the causal pre-sweep L2 reference price for `crypto_perp_native` + `l2_orderbook` order sizing (never reading `bars.open`);
  - `backtest.slippage_overrides` (`crypto_perp_native` only) stacks additional stress slippage per contract or `(contract_id, side)` with precedence **`(contract_id, side) > contract_id > global slippage_rate`**; applied **only to regular strategy fills and exempt on `liq-close-*` liquidation fills** (liquidations charge `liquidation_fee_rate` separately), while `costs.slippage` stays an informational memo column never deducted twice;
  - `crypto_perp_native --strategy-ref` event-driven mode requires `fill_model="l2_orderbook"` and full `orderbook_l2` / `mark_and_index_bars` coverage; target-weight I5 reconciliation is explicitly reported as `status="not_applicable"` (`max_abs_deviation=None`, never fabricated `0.0`), and configuring `backtest.gate.max_abs_weight_deviation` fails closed at preflight (all five structural/ledger conservation checks and CB-5 liquidation checks remain 100% enforced).
- **Scoped external volume protection (`utils/protected_paths.py`)**:
  - Blocks direct writes or recursive cleanup against the filesystem root (`/`) and external volume mount roots (such as `/Volumes` and top-level volume mounts), while **allowing writable subdirectories underneath external volumes**;
  - Enforces bidirectional overlap checks and `dir_fd`-anchored write protection on repository read-only assets, `QUANT_DATA_BINDINGS` DBs + sidecars (`.wal`/`.shm`/`.tmp`/`.journal`), per-run inputs (`--market-db`/`--bundle`/configs/rules/strategy sources & params), and operator env var **`QUANT_PROTECTED_READONLY_ROOTS`** (backward-compatible alias **`QUANT_PROTECTED_ROOTS`**).

To evaluate nonlinear `qty_step` quantization, `min_notional` rejections, and L2 depth impact across capital tiers under a single wallet, invoke `tools.agent_harness.handlers.backtest_batch.run_capital_batch(...)` to run one independent backtest per tier (never linearly scale equity curves; because `run_capital_batch` overrides `initial_capital` per tier, explicit multi-venue `venue_capitals` configs should be validated with standalone `backtest` invocations).

## `execution_record.v1 -> v2` Migration Guide

### 1. `v1` Retirement Policy (Fail-Closed, No Backward Compatibility)

`execution_record.v1` is retired. `utils/contracts/execution_record.py` immediately raises `RetiredExecutionRecordError` (a subclass of `ExecutionRecordError`) when reading or validating any `schema_version: "execution_record.v1"` directory or any directory missing `cashflows.parquet`. Legacy `v1` artifacts are not auto-upgraded and must be regenerated as `execution_record.v2`.

### 2. `record.json` & 5-Table PyArrow Schema

An `execution_record.v2` directory contains `record.json` and **5 required Parquet tables** (even when a strategy has no funding/dividend/liquidation cashflows, a valid 0-row `cashflows.parquet` must be written via `utils.contracts.execution_record.empty_cashflows_table()`):

- **`record.json`**: fixed `schema_version: "execution_record.v2"`; required `bundle_hash`, `signal_file_sha256`, `snapshot_manifest_sha256`, `backend_id` (`vectorbt_native` / `nautilus` / `vnpy` / `crypto_perp_native`), `backend_version`, `backend_config_sha256`, and `tables` (each of the 5 tables with relative `file` and 64-char `sha256`); optional `strategy_source_sha256`, `strategy_params_sha256`, `periods_per_year` (positive finite float such as `252.0` / `365.0`), and `calendar_id`.

| Table | Primary Key / Ordering | Required Columns & Types (PyArrow) |
| --- | --- | --- |
| `fills.parquet` | Unique non-empty `fill_id`; monotonic non-decreasing `timestamp_utc` | `fill_id: string`, `timestamp_utc: timestamp[ns, tz=UTC]`, `instrument_id: string`, `side: string` (`BUY`/`SELL`), `qty: float64`, `price: float64`, `multiplier: float64 (>0)`, `fee: float64`, nullable `leg_id: string`, `spread_group_id: string` |
| `daily_positions.parquet` | Unique `(session_date, instrument_id)`; monotonic non-decreasing `session_date` | `session_date: string (YYYY-MM-DD)`, `instrument_id: string`, `qty: float64` (same unit as `fills.qty`) |
| `equity.parquet` | Strictly increasing unique `timestamp_utc`; monotonic non-decreasing `session_date` | `timestamp_utc: timestamp[ns, tz=UTC]`, `session_date: string`, `equity: float64`, `pnl: float64` |
| `costs.parquet` | Unique monotonic non-decreasing `session_date` | `session_date: string`, `commission: float64`, `slippage: float64` (attribution memo only), `other: float64` (strictly mutually exclusive with `cashflows` on the same session) |
| `cashflows.parquet` | Unique non-empty `cashflow_id`; monotonic non-decreasing `timestamp_utc` / `session_date` | `cashflow_id: string`, `timestamp_utc: timestamp[ns, tz=UTC]`, `session_date: string`, nullable `instrument_id: string`, nullable `venue: string`, `kind: string ∈ {funding, dividend, borrow_fee, gas, liquidation, interest, other}`, `amount: float64`, `currency: string`, `fx_rate_to_base: float64 (>0)` |

### 3. Cash Conservation Formulas & Importer Verification (`tools/backtest_backends/importer.py`)

In `_check_equity_mtm`, `import_execution_record` independently recomputes gross PnL, net PnL, and end-of-session equity for every trading session $s$:

$$\text{gross\_pnl}_s = \sum_{i \in \text{held}} q_{i, s-1}\,(P_{i,s} - P_{i,s-1})\,M_i + \sum_{f \in \text{fills}_s} q_f^{\text{signed}}\,(P_{f,s} - P_f)\,M_f$$

$$\text{net\_pnl}_s = \text{gross\_pnl}_s - \sum_{f \in \text{fills}_s} \text{fee}_f - \text{costs.other}_s + \sum_{c \in \text{cashflows}_s} \text{amount}_c \cdot \text{fx\_rate\_to\_base}_c$$

$$E_s = E_0 + \sum_{k \le s} \text{net\_pnl}_k$$

Key contract changes and anti-drift guardrails:

1. **No double-deduction of slippage**: The recorded fill price $P_f$ already embeds slippage; `costs.slippage` is an informational memo column only and is **never deducted a second time** from $\text{net\_pnl}_s$.
2. **Strict mutual exclusion between `costs.other` and `cashflows`**: Any `session_date` carrying both non-zero `costs.other` and `cashflows` rows is rejected fail-closed; new writers must record funding, dividends, borrow fees, liquidation fees, gas, etc. in `cashflows` and set `costs.other = 0.0`.
3. **Single-currency fail-closed & lossless summation**: The current importer fails closed on `cashflows.currency != base_currency` or `fx_rate_to_base != 1.0`, and accumulates cumulative equity from $E_0$ with `math.fsum` to avoid floating-point ULP drift on large capitals.
4. **Separate tolerances**: Equity balance tolerance is strictly ULP-based: $\text{bal\_tol} = \max(\text{equity\_atol},\; 4 \cdot \max(\text{ulp}(E_{s-1}), \text{ulp}(E_s)))$ (never coarse `rel_tol * equity`); daily `pnl` and `costs.commission` apply `equity_rtol` only against the increment/fee scale itself.
5. **Bidirectional completeness & causal clock**: Funding (`funding_rates`) and liquidation fees (`liq-*` fills paired with `cashflows(kind="liquidation")`) undergo bidirectional 1-to-1 completeness and amount verification, and every fill plus I5 target-weight alignment is checked against `bar_open` / `bar_close` / `l2_orderbook` causal clocks and midnight half-open session ownership.

### 4. Checklist for Migrating `v1 -> v2` & External Import Verification

1. Prepare all required verification inputs: matching `signal_export.v2` pack (`signal_pack`), read-only Parquet snapshot exported from that pack and matching Slot (`snapshot_manifest`, via `export_backtest_snapshot`), read-only resolvable matching `MarketDB` (pass the DuckDB path directly via `market_db` or bind `market_db` / the `signal_pack`'s `db_id` in `data_bindings["market_dbs"]`; `slot` supplies calendar and identity validation only and **cannot replace** the MarketDB path or binding), and a trusted positive finite **`initial_capital`** (omitting `initial_capital` fails closed with `equity_mismatch`);
2. Switch writers to `utils.contracts.execution_record.write_execution_record(...)`, supplying `cashflows` (or `None` / `empty_cashflows_table()` when empty) and optional `periods_per_year` and `calendar_id`;
3. Ensure slippage is reflected solely in `fills.price` and memo column `costs.slippage` without double-deduction in `equity` / `pnl`, and migrate dividends, funding, liquidation fees, gas, etc. from `costs.other` into `cashflows.parquet` (setting `costs.other = 0.0` on those dates);
4. Run `import_execution_record(..., options=ImportVerificationOptions(...))` and verify all five checks pass (`record_schema`, `provenance_mismatch`, `fill_outside_bar_range`, `position_continuity`, `equity_mismatch`). Pass all verification parameters through the frozen `ImportVerificationOptions` dataclass; for L2 matching or mark-price valuation, explicitly specify matching `fill_model` (`"bar"` / `"bar_open"` / `"bar_close"` / `"l2_orderbook"`) and `valuation_price_source` (`"bar_close"` / `"mark_price"`) (plus `carry_model_kind`, `funding_settlement_hours`, `liquidation_fee_rate`, `venue_capitals` as needed):

~~~python
from tools.backtest_backends.importer import ImportVerificationOptions, import_execution_record

result = import_execution_record(
    "work/external_record_v2",
    signal_pack="work/signal-candidate",
    snapshot_manifest="work/snapshot_run/job/snapshot/manifest.json",
    market_db="crypto_binance_um_perp_v1",
    data_bindings={"market_dbs": {"crypto_binance_um_perp_v1": "work/perp.duckdb"}},
    slot=slot,
    options=ImportVerificationOptions(
        initial_capital=10_000.0,
        fill_model="bar_open",               # pass "l2_orderbook" for L2 ledgers, "bar_close" for close fills
        valuation_price_source="mark_price",  # pass "bar_close" for standard bar valuation
    ),
)
assert result.ok, (result.failed_check_id, result.error)
~~~
