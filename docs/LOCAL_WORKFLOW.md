# From Local Prices to a JoinQuant File

English · [简体中文](LOCAL_WORKFLOW.zh-CN.md)

Run the full teaching workflow:

```bash
python3 -m pip install '.[synthesis]'
python3 -m examples.local_factor_workflow
```

Use a fresh directory each run. The workflow generates only fictional prices and never accesses accounts, downloads data, or submits trades. It requires the project's base dependencies; the JSON summary is written to stdout and progress logs to stderr.

| Step | Artifact | How It Is Used Next |
| --- | --- | --- |
| Generate CSVs matching the price import contract | `csv/daily/DEMO*.csv` | Passed to `DuckDBPriceImporter` |
| Run the official importer | `price_data_daily` in `market.duckdb` | Factors read via explicit read-only `duckdb_path` |
| Load factor file, compute, and save | `user_factors.py`, `factors.duckdb`, `features.csv` | Read by `FactorReader` and aligned on `(date, stock_code)` |
| Run the fixed-weight synthesis pipeline | `weights/`, `scores.csv` | Equal 0.5 weight on the two teaching factors; no model training |
| Generate genuinely defined forward returns from prices | `labels.csv`, `evaluation_rows.csv` | Labels indexed by signal date; joinable with features on the same keys |
| Bundle the composite factor | `requirements.json`, `joinquant_strategy.py` | Inspect and separately verify in the JoinQuant environment |

`examples/local_factor_workflow.py` demonstrates the actual calls for every step, including writing to and reading back from storage rather than stitching results purely in memory. The deployed class uses the previous trading day's cross section to align with the local pipeline's one-period-lagged output; tests also run the generated file over local simulated prices to check this timing boundary and perform Python compilation checks on the generated file. Cloud backtesting on JoinQuant has not been executed.

## Substituting Your Own Data and Factors

In a copy of the script, replace the CSV generation step and pass your own `daily/` directory to the same importer, or point directly to an existing `market.duckdb` and skip generation and import. Update the start/end dates and stock pool accordingly; do not leave the teaching dates and fictional codes in place.

Replace the input to `FactorLoader.load_factor_class_from_file()` with your own `.py` file and list the class names in `names`. Classes follow the [Factor Interface](FACTOR_INTERFACE.md). Explicitly configure fields and history windows in `requirements.json` and pass the file per [JoinQuant Packaging](JOINQUANT.md); no automatic scanning of private directories is used.

This example uses fixed weights: the deployed class `TutorialComposite` implements the unshifted formula, while the generated strategy queries the previous trading day's cross section via `context.previous_date`, matching the local pipeline's one-period lag. When changing factors, preprocessing, or weights, update the deployed class accordingly and keep value-by-value checks; arbitrary trained models do not automatically become executable JoinQuant strategies.

## Labels and Timing Boundaries

In this example, the label is `adjusted_close[t + period] / adjusted_close[t] - 1` where adjusted price is `close * factor`, `period` counts rows along the unified sorted date panel, and missing stock prices remain `NaN`. When data is complete, `1D` and `5D` correspond to 1 and 5 trading observations respectively; clarify calendar alignment and missing-value rules before using your own data.

The local fixed-weight pipeline already lags input signals by one period, so `execution_lag=0` is used here to avoid double-lagging. The JoinQuant deployed class does not call `shift(1)` internally; on execution day `t`, the generated strategy queries `previous_date=t-1`, using the same historical cross section. Labels remain indexed at the signal date—do not shift the label index again. `evaluation_rows.csv` keeps only dates with both complete factors and forward prices without zero-filling trailing missing returns.

To replace the synthetic response in the algorithm demo, join `features.csv` and `labels.csv` on identical keys and use the `1D` or `5D` column. Training samples' return exit dates must not exceed the training cutoff date; training, validation, and prediction dates must be isolated, and preprocessing may fit only within the allowed data scope. This example trains no models, and outputs on synthetic prices must not be interpreted as investment performance.
