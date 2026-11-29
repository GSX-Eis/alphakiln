# Minimal Verification of Explicit Versioned Reads

English · [简体中文](CANONICAL_DATA_READS.zh-CN.md)

When you already have versioned input/output databases, you can use `examples.canonical_data_reads` to verify three read paths: the current price version, a frozen price version, and a frozen factor artifact. Neither copying the entire database nor legacy database path aliases is required.

This is not a required step for ordinary CSV/DuckDB imports. The input database requires a `meta.datasets` version catalog, and the output database requires published factor artifacts; version references must come from your own catalog or run receipts rather than guessing version identifiers.

The configuration shape is as follows (replace paths, versions, factor name, and stocks before use):

```json
{
  "input_db": "/absolute/path/input.duckdb",
  "output_db": "/absolute/path/output.duckdb",
  "price_versions": {
    "current": {"role": "input", "table": "main.price_data_daily", "version": "CURRENT_VERSION_HASH"},
    "frozen": {"role": "input", "table": "main.price_data_daily", "version": "FROZEN_VERSION_HASH"}
  },
  "factor_version": {"role": "output", "table": "main.factor_values", "version": "FACTOR_ARTIFACT_ID"},
  "factor_name": "MyFactor",
  "stocks": ["000001.XSHE", "000002.XSHE"],
  "start_date": "2019-01-02",
  "end_date": "2019-01-10"
}
```

```bash
python3 -m examples.canonical_data_reads --config config.json --receipt receipt.json
```

Choose a short date range, a small set of stocks, and an existing factor. `current` is an explicitly selected version label; the runtime does not automatically track the latest version. The two price versions are read over separate connections so versions of same-named tables do not overwrite each other. All connections are read-only and ignore `QUANT_DATA_BINDINGS` in the environment; this entry point rejects `sources` and external `data_bindings` configuration.

What is verified:

- Read samples using `DuckDBAdapter` and `FactorReader`, then compare value-for-value against the specified version from `read_reference`.
- Check that connections only attach the input/output databases specified in the configuration.
- Align one-day price changes from frozen prices with the existing factor by date/stock, compute the cross-sectional rank mean, and verify that the minimal data processing pipeline completes.
- Output the selected references, sample row counts, content hashes, and pipeline result hashes without exporting raw sample data.

Missing versions, empty samples, or no valid overlapping samples all fail; an existing receipt also refuses overwrite. This is not a full experiment reproduction, strategy backtest, or trading verification—it trains no models, publishes no factors, and generates no trades. An original experiment may only be marked as verified reproducible after passing its corresponding full replay acceptance.

The configuration must be a JSON object containing `input_db`, `output_db`, `price_versions` (containing exact `current`/`frozen` DataRefs), `factor_version`, `factor_name`, a non-empty unique string list `stocks`, `start_date`, and `end_date`. All DataRefs must be objects; database paths, dates, and the factor name must be non-empty strings. Configuration errors are returned on stderr as JSON in the CLI with error code `canonical_data_reads_config_error` and exit code 2 without generating a success receipt; library functions still raise exceptions to the caller. Existing receipts refuse overwrite.
