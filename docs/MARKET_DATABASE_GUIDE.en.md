# Adding a Market Database

English · [简体中文](MARKET_DATABASE_GUIDE.md)

## 1. Write the YAML Declaration

Copy a configuration template from the repository. Choose a unique `db_id` for each physical database and select `market_domain` according to trading rules and calendars. Fill in allowed Slot providers, asset classes, exchanges and aliases, exchange-suffixed instrument formats, timezone, calendar source and local date overrides, currency, frequencies, session views, and market rules.
The config file is a versioned input of that database, and `profile_hash` is computed from its canonicalized contents.

- Templates for A-shares, domestic futures, global futures, and US equities live in [config/market_databases](../config/market_databases/).
- Standalone configs and rebuild commands for French, Binance, and AKShare are in [Public Market Databases](PUBLIC_MARKET_DATABASES.en.md).
- The example below uses `us_equity_fixture_v1`, `XNYS`, `America/New_York`, and `USD` from the US equities template.

## 2. Initialize a New Database or Adopt an Existing Database

Run commands from the repository root. Choose a directory that supports atomic exclusive rename for a new database and reserve a unique filename.

```bash
mkdir -p work/market-db-example
db=work/market-db-example/us_equity.duckdb
profile=config/market_databases/us_equity.yaml
python3 -m tools.agent_harness.cli market-db init --profile "$profile" --db "$db" --dry-run
python3 -m tools.agent_harness.cli market-db init --profile "$profile" --db "$db"
```

Existing A-share primary databases use read-only adoption. Record the original database file's SHA-256, size, and modification time first, then run the commands below. Let `existing_db` be the path to the existing DuckDB, and re-verify the same fingerprint afterward.

```bash
python3 -m tools.agent_harness.cli market-db adopt --sidecar --db "$existing_db" \
  --profile config/market_databases/cn_equity.yaml
python3 -m tools.agent_harness.cli market-db show --db "$existing_db"
```

Adoption only creates `<database>.market_profile.json` in the same directory, so the directory must allow writing the sidecar.
The legacy database is used read-only. Reads fail if the source database fingerprint changes, the profile is missing, or the two declarations disagree.

## 3. Bind the Database ID

Set the JSON binding for the current shell. If bindings for other databases already exist, add an entry to the existing `market_dbs` object.

```bash
export QUANT_DATA_BINDINGS='{"market_dbs":{"us_equity_fixture_v1":"work/market-db-example/us_equity.duckdb"}}'
python3 -m tools.agent_harness.cli market-db show --market-db us_equity_fixture_v1
```

Use stable absolute paths when running across working directories. Verify the returned `db_id`, `market_domain`, `profile_hash`, and `source_kind`.

## 4. Import Bars

CSVs use UTC Bar start times, canonical frequencies, and suffixed instrument IDs. The metadata JSON array declares per instrument: `instrument_id`, `asset_class`, `exchange`, `timezone`, `calendar_id`, `rth_reference_calendar`, and `price_adjustment`. For example, `AAPL.XNAS` uses the `XNAS` exchange and `XNYS` calendar. Futures must declare contract-specific attributes, and CME instruments must explicitly provide `calendar_id`.

```bash
python3 -m tools.agent_harness.cli import-bars --db "$db" \
  --bars work/market-db-example/bars.csv \
  --metadata work/market-db-example/instruments.json --dry-run
python3 -m tools.agent_harness.cli import-bars --db "$db" \
  --bars work/market-db-example/bars.csv \
  --metadata work/market-db-example/instruments.json
```

Import validates the database profile, instruments, and trading grid first, then writes metadata, Bars, and catalog records within a single transaction.
When contract-compliant declarative inputs already exist, you can also use `import-bars --manifest <slot.yaml>` targeting a fresh isolated database.

## 5. Bind a Slot and Run Research

At read time, verify that `st_filter`, `price_limit`, and `t_plus` in `market_rules` match the execution capabilities of the selected provider. On mismatch, `MARKET_DB_PROFILE_INVALID` lists the field, profile-declared value, and implementation value. A-shares use `{true, true, 1}`, and domestic/global futures use `{false, false, 0}` in that order. Declarative Slots have `price_limit: false` and `t_plus: 0`. If `aux_features` provides `is_st` via column mapping, declare `st_filter: true`, otherwise `false`. If auxiliary tables or files are configured, their column schemas must be readable at bind time. When there is no auxiliary source, use `aux_features: {provider: none}` (as in the XNYS base example, matching `st_filter: false` in the default template).
`price_limit: false` in futures templates indicates the execution layer does not currently enforce futures limit-up/limit-down constraints.
These three checks validate declarations. VectorBT intraday annualization reads `bars_per_session` from the database profile.
[MarketDB calendar, rules, and availability contract](time_series_contract/bar_data_and_storage.en.md#market-database-calendars-and-data-availability)

The native A-share Slot can use `jq_ashare_local` directly. US daily equities use the declarative Slot below. Set `start` and `end` to the imported trading date range, and match static instruments to the imported file. Create a read view over `market_bars_1d` inside the new database; the declarative adapter uses this column projection while the canonical Bar table continues serving storage and auditing.

```sql
CREATE VIEW us_daily_inputs AS
SELECT instrument_id, timestamp_utc, open, high, low, close, volume FROM market_bars_1d;
```

`--market-db` populates the bar feed's `path` from bindings. Save the config below as `work/market-db-example/slot.yaml`.

```yaml
schema_version: 1
slot_id: us_daily
market_domain: us_equity
calendar:
  provider: pmc
  options: {calendar_id: XNYS, start: "2026-03-05", end: "2026-03-13"}
bar_feed:
  provider: duckdb_table
  options:
    table: us_daily_inputs
    frequency: 1d
    timestamp_anchor: bar_start
    source_timezone: America/New_York
    volume_mode: interval
    data_version: sample-v1
    column_mapping: {timestamp_utc: timestamp, instrument_id: instrument_id, open: open, high: high, low: low, close: close, volume: volume}
universe:
  provider: static
  options:
    instruments:
      AAPL.XNAS: {asset_class: equity, currency: USD}
      MSFT.XNAS: {asset_class: equity, currency: USD}
      JPM.XNYS: {asset_class: equity, currency: USD}
aux_features: {provider: none}
microstructure: {provider: open}
execution_profile:
  entry_price_field: close
  exit_price_field: close
  min_entry_offset_bars: 0
  exit_adjustment: 0
  return_unit: decimal
  gap_rule: endpoints_only
  boundary_policy: cross_session
```

Python factor computation obtains the database's Slot via `open_research_slot(db_id, slot_config, base_dir)`.
Construct the factor in its context, passing `slot`, dates, and instrument list to `FactorBase`. After calling `get_factor_values()`, persist via `save_bar_factor_values(store)` into a separate `MarketFactorValueStore`. In the research config, fill in the same store's `factor_store_root`, factor ID, frequency, date range, evaluation mode, and horizons. Computed factors can be evaluated with the entry point below.

```bash
python3 -m tools.agent_harness.cli single-factor-analysis \
  --config work/market-db-example/evaluation.json \
  --slot-config work/market-db-example/slot.yaml --market-db us_equity_fixture_v1 \
  --results-db work/market-db-example/evaluations.duckdb
```

`time-series-analysis` accepts the same database-selection arguments. `factor-synthesis` adds the synthesis config, `--factor-values-store`, `--frequency`, and the same `--market-db`. Inspect the run summary, Scheme B factor identity, and `db_id` and `profile_hash` inside the evaluation artifacts.
[Reproducible XNYS import, factor computation, and evaluation example](../tests/test_stage7_us_equity_e2e.py)

## 6. Migration and Auditing

For self-managed databases with an embedded profile table, dry-run before committing profile migrations after editing the YAML.

```bash
python3 -m tools.agent_harness.cli market-db migrate-profile \
  --db "$db" --profile work/market-db-example/profile-next.yaml --dry-run
python3 -m tools.agent_harness.cli market-db migrate-profile \
  --db "$db" --profile work/market-db-example/profile-next.yaml
python3 -m tools.agent_harness.cli market-db show --db "$db"
```

Migration preserves `db_id` and `market_domain`, writes the old config and old hash into `market_db_profile_history` within the same transaction, and registers the new config. The summary reports `previous_profile_hash`, current `profile_hash`, and `profile_changed`; re-running with the same hash is idempotent. The new hash applies to subsequent research while historical factors and evaluations preserve the old version. Sidecar-adopted databases are managed under the read-only adoption workflow.
