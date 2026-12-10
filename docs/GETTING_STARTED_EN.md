# Getting Started (English)

English · [简体中文](GETTING_STARTED.zh-CN.md)

A concise one-page guide to installing **AlphaKiln**, connecting your own CSV or DuckDB data, writing a custom `FactorBase` factor, running the causal lookahead gate, and interpreting evaluation output.

## 1. Environment & fast install (~4s with `uv`)

- **Supported Python**: **3.11–3.13** on macOS, Linux, or Windows (optional `[qlib]` extra requires `<3.13`).
- Install into a dedicated virtual environment from a local clone (`--seed` ensures `pip` is available if you use `python3 -m pip`):

```bash
git clone https://github.com/GSX-Eis/alphakiln.git
cd alphakiln

uv venv --python 3.12 --seed
source .venv/bin/activate
uv pip install '.[markets,synthesis,viz]'
```

Standard `pip` also works: `python3 -m venv .venv && source .venv/bin/activate && python3 -m pip install '.[markets,synthesis,viz]'`. Add `[backtest]` for VectorBT strategy backtests or `[mcp]` for the stdio MCP server.

## 2. Connect your own data (CSV or DuckDB)

### Option A: Quick daily CSV (`single-factor-analysis`)

Prepare a CSV with **at least 2 assets** (`stock_code`) and columns `date` (`YYYY-MM-DD`, timezone-naive), `stock_code`, `close` (finite `> 0`), and optional `factor` (defaults to `1.0`).

You also need a **session calendar JSON covering every date in your CSV** (`calendar_id`, `start_date`, `end_date`, `sessions` list — see [demo_calendar.json](../config/demo_calendar.json) for schema; note that `demo_calendar.json` itself only covers synthetic `2020-01-02`..`2020-09-09` dates). Relative paths in `my_config.json` resolve from **the config file's parent directory**, so place `my_config.json`, `my_prices.csv`, `my_factor.py`, and `my_calendar.json` in the same folder:

```json
{
  "input_csv": "my_prices.csv",
  "factor_file": "my_factor.py",
  "factor_class": "MyMomentum",
  "calendar_file": "my_calendar.json",
  "periods": [1, 5, 10],
  "execution_lag": 1,
  "n_quantiles": 5
}
```

Preflight and run from a writable working directory:

```bash
alphakiln single-factor-analysis --config my_work/my_config.json --dry-run
alphakiln single-factor-analysis --config my_work/my_config.json > result.json
```

### Option B: Persistent DuckDB or custom markets

- **Import daily/5m CSVs into DuckDB**:
  ```bash
  python3 -m data_pipeline.loaders.price_data_to_duckdb \
    --data-dir ./data/import/price_data --db-path ./data/market.duckdb
  ```
- **Read your DuckDB directly in Python** (pass `data_bindings={}` so `QUANT_DATA_BINDINGS` does not override your path):
  ```python
  from utils.duckdb_adapter import get_data_adapter

  adapter = get_data_adapter(duckdb_path="data/market.duckdb", data_bindings={})
  try:
      prices = adapter.fetch_price_data(["000001.XSHE"], "2026-01-05", "2026-01-09", ["close"])
  finally:
      adapter.close()
  ```
- **US equities, crypto, or arbitrary calendars**: declare a versioned `slot.yaml` + `market-db init` + `import-bars` (see [DATA_IMPORT.md](DATA_IMPORT.md), [MARKET_DATABASE_GUIDE.en.md](MARKET_DATABASE_GUIDE.en.md), and [CUSTOM_MARKET_AND_DEPLOY_GUIDE.en.md](CUSTOM_MARKET_AND_DEPLOY_GUIDE.en.md)).
- **Public academic datasets**: build Kenneth French 49-industry portfolios via [PUBLIC_MARKET_DATABASES.en.md](PUBLIC_MARKET_DATABASES.en.md) and the [French quickstart notebook](../examples/french_quickstart.ipynb).

## 3. Write a custom `FactorBase` factor

Subclass `utils.factor_base.FactorBase` and implement `_get_raw_data_for_factor` and `calculate_factor` (see [momentum.py](../examples/momentum.py), [FACTOR_INTERFACE.md](FACTOR_INTERFACE.md), and [FACTOR_TEMPLATE.md](FACTOR_TEMPLATE.md)):

```python
import pandas as pd
from utils.factor_base import FactorBase


class MyMomentum(FactorBase):
    CAUSAL_VECTORIZED = True

    def _get_cache_inputs(self):
        return {"lookback": 10}

    def _get_raw_data_for_factor(self) -> pd.DataFrame:
        return self._fetch_raw_data(["close"], table_name="price_data_daily")

    def calculate_factor(self, data: pd.DataFrame) -> pd.DataFrame:
        time_col = "date" if "date" in data else "timestamp_utc"
        inst_col = "code" if "code" in data else "instrument_id"
        prices = data.pivot(index=time_col, columns=inst_col, values="close").sort_index()
        return prices.pct_change(periods=10, fill_method=None)
```

> **Performance tip on long-history datasets (e.g. Kenneth French):** When running a custom factor on a long-history database, call `verify_factor_causality(factor, on_failure="reject", apply_to_factor=True)` first to enable `vectorized` mode and bound your date window (for example `2022-01-03..2026-09-30`). Otherwise execution falls back to full `pit_replay` across all 15,918 trading days since 1963, turning an ~15-second run into several minutes.

## 4. Run the causal gate & read evaluation output

`alphakiln single-factor-analysis` runs `verify_factor_causality(..., on_failure="reject")` automatically. `time-series-analysis` runs the causal gate automatically **only when given a `factor_file`** (precomputed `factors_csv` or stored `factor_values` cannot be proven causal by evaluation alone).

To invoke the gate standalone in Python or via the harness CLI against a `MarketDB` (build the DB first per [PUBLIC_MARKET_DATABASES.en.md](PUBLIC_MARKET_DATABASES.en.md), bind `QUANT_DATA_BINDINGS` on the command line, and pass the extractor-emitted frozen slot JSON):

```python
from tools.agent_harness.causal_gate import verify_factor_causality

gate = verify_factor_causality(factor, on_failure="reject", apply_to_factor=True)
assert gate.ok  # gate.resolved_mode == "vectorized"
```

```bash
python3 -m data_pipeline.extractors.public_markets.french \
  --work-dir work/french --db work/french/market.duckdb

QUANT_DATA_BINDINGS='{"market_dbs":{"kf_us_portfolios_v1":"work/french/market.duckdb"}}' \
  python3 -m tools.agent_harness.cli verify-factor-causality \
    --factor my_work/my_factor.py --factor-class MyMomentum \
    --slot "$PWD/work/french/slots/kf_us_portfolios_v1_1d.json" \
    --market-db kf_us_portfolios_v1 --start-date 2022-01-03 --end-date 2026-09-30 \
    --frequency 1d --analysis-mode cross_sectional
```

> Note: Run from the repository root and pass an absolute `--slot` path (`"$PWD/..."`) because `verify-factor-causality` resolves relative `--slot` paths against the parent directory of `--factor` (`my_work/`).

### Reading key output fields

| Field | Meaning |
| --- | --- |
| `ok` | Boolean success flag (`true` / `false`) |
| `exit_code` | Integer status: `0` succeeded, `1` execution or dependency failure, `2` input or precondition error, `4` quality or causal gate rejection |
| `causal_gate.status` / `resolved_mode` | `"passed"` (`"vectorized"`) vs `"failed_rejected"` (lookahead/truncation violation) |
| `ic_mean` / `mean_spearman_ic` | In `single-factor-analysis`, `ic_mean` is a per-horizon mapping (e.g. `{"1": ..., "5": ...}`); in `time-series-analysis`, `mean_spearman_ic` / `ic.mean` is reported per asset (time-series) or per horizon (cross-sectional) |
| `ic_observations` / `sample_count` | Valid observation count per horizon (`ic_observations`) or per horizon/asset (`sample_count`) |
| `calibration_status` | `"calibrated_pass"`, `"calibrated_fail"`, or `"uncalibrated"` (see [EVAL_POLICY.md](EVAL_POLICY.md)); a non-null raw `p_value` does **not** imply `"calibrated_pass"` |
| `adaptive_hac` / `trial_ledger` | Cross-sectional runs report Adaptive HAC `t_stat` & raw `p_value` plus Holm correction; single-asset time-series bootstrap returns intervals with `p_value: null` by design ([AI_WORKFLOW_SHOWCASE.md](AI_WORKFLOW_SHOWCASE.md)) |
| `output_dir` | Directory containing `summary.json`, `ic.csv`, and `factor_values.csv` |

Next steps: [README.md](../README.md) · [LOCAL_WORKFLOW.md](LOCAL_WORKFLOW.md) · [EVALUATION_ENGINE.en.md](EVALUATION_ENGINE.en.md)
