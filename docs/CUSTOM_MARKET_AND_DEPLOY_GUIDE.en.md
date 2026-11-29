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
