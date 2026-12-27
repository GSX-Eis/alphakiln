<div align="center">

# AlphaKiln

**A local, end-to-end research framework for quant builders and AI agents — discover signals, stress-test them against luck and lookahead, combine what survives, and backtest on one consistent clock.**

**100% Local & Offline · Zero Telemetry, Zero Data Upload · Every result is auditable and reproducible** *(network access occurs only when you opt in to download optional `[markets]` public datasets)*

English · [简体中文](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/README.zh-CN.md)

[![CI](https://img.shields.io/github/actions/workflow/status/GSX-Eis/alphakiln/ci.yml?branch=main&label=CI)](https://github.com/GSX-Eis/alphakiln/actions/workflows/ci.yml?query=branch%3Amain)
[![PyPI](https://img.shields.io/pypi/v/alphakiln?color=blue)](https://pypi.org/project/alphakiln/)
![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
[![Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/LICENSE)

</div>

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://github.com/GSX-Eis/alphakiln/raw/v0.7.0/docs/assets/architecture-dark.svg">
    <img src="https://github.com/GSX-Eis/alphakiln/raw/v0.7.0/docs/assets/architecture-light.svg" width="100%" alt="AlphaKiln architecture from AI agents through the CLI and quantitative core to local evidence and a read-only dashboard">
  </picture>
</div>

## Filter Lucky Backtests First, Talk Real Money Later

Making a backtest look great is easy — tweak enough parameters on historical data and something always looks like a goldmine. AlphaKiln catches hidden lookahead bugs and accounts for logged trial families, letting only candidates that pass causal checks and multiple-testing adjustments move to the next step.

<div align="center">
  <img src="https://github.com/GSX-Eis/alphakiln/raw/v0.7.0/docs/assets/screening-proof.png" width="100%" alt="AlphaKiln Gate screening comparison (2022–2026): checked strategy ($16.0k, +67.1% OOS) versus losing uncalibrated backtest-ahead candidates ($9.7k and $7.2k below $10k principal)">
</div>

> Backtest demo on public Binance historical data. Not investment advice.

### Four Steps From Idea to Verifiable Strategy

1. **Discover Signals**: Explore candidate ideas automatically instead of hand-tuning brittle scripts, exporting clean standalone factor code (`FactorBase` modules).
2. **Stress-Test Against Luck**: Automatically catch hidden lookahead bugs and account for every trial logged in `TrialLedger` before trusting a result.
3. **Combine What Survives**: Drop redundant signals and blend passing factors into a versioned, reproducible strategy bundle (`StrategyBundle`).
4. **Backtest on One Clock**: Research and portfolio simulation share the exact same timestamps and execution rules — no silent drift.

### Why AlphaKiln?

- **Built to keep you honest, not to flatter a backtest**: Built-in **Causal Gate**, **Purged OOS**, **Adaptive HAC**, **Moving-Block Bootstrap v2**, **TrialLedger (Holm / BH)**, and explicit `calibration_status` gates account for every logged trial and flag unadjusted or uncalibrated candidates before synthesis.
- **What you test is what you execute**: One shared `ExecutionScheduler` clock and local DuckDB contracts align daily cross-sections and intraday Bars — signals, fills, fees, and calendars follow one standard end to end.
- **Made for AI agents, auditable by humans**: Every command exposes strict JSON output, `--dry-run` preflight plans, deterministic exit codes, and a local stdio MCP server so autonomous agents iterate fast without breaking rigor.

<details>
<summary>Under the hood: statistical engine, CLI entries &amp; docs</summary>

- **1. Factor Mining (`[mining]`: `torch`, `deap`)**: **PyTorch DSO** (policy search with structural priors) + **DEAP GP** (genetic programming meld) + **QuantaAlpha** proposal gate → compiles passing candidates into standalone, auditable `FactorBase` modules. Entry: `symbolic-factor-mining` · [run_symbolic_factor_mining.py](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/run_symbolic_factor_mining.py)
- **2. Factor Evaluation & Anti-Overfitting (`Core`)**: Unified daily cross-section & minute-Bar evaluation (**Rank IC / ICIR**, quantile long-short, directional hit rate), **Causal Gate** (lookahead rejection) + **Purged OOS** + **Adaptive HAC** + **Moving-Block Bootstrap v2** + **TrialLedger (Holm / BH)** + `calibration_status`. Entry: `single-factor-analysis` / `time-series-analysis` · [Evaluation policy](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/docs/EVAL_POLICY.md) · [Evaluation engine](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/docs/EVALUATION_ENGINE.en.md)
- **3. Factor Synthesis (`[synthesis]`)**: **Weighted Sum · LASSO · ElasticNet · LightGBM** (plus Ridge / PCA / Dynamic Blend / Size-Conditional) with purged rolling splits + approximate DSR / correlation pre-screening → immutable SHA-256 `StrategyBundle`. Entry: `factor-synthesis` · [Synthesis guide](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/docs/SYNTHESIS.md)
- **4. Local Backtest (`[backtest]`)**: **VectorBT + DuckDB** local backtest engine sharing the unified `ExecutionScheduler` clock, supporting equity cross-sections and single-account futures (session rolls, margin caps, lot rounding), with cross-market `signal_export` / `jq_cloud` export & offline alignment verification. Entry: `export-strategy` / `verify-target-alignment` · [Custom market & deploy guide](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/docs/CUSTOM_MARKET_AND_DEPLOY_GUIDE.en.md) · [JoinQuant adapter](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/docs/JOINQUANT.md)

</details>

### How AlphaKiln Fits the Ecosystem

AlphaKiln is built to **complement** existing open-source quant tools rather than replace them — supplying the shared execution clock, causal and calibration-aware evaluation engine, and deterministic CLI/MCP layer around them.

| Ecosystem Tool | Integration | How They Work Together |
| --- | --- | --- |
| [VectorBT](https://github.com/polakowo/vectorbt) | **Built-in (`[backtest]`)** | Runs underneath our local backtester on one `ExecutionScheduler` clock and DuckDB contract |
| [Alphalens](https://github.com/quantopian/alphalens) | **Aligned & extended** | Keeps daily tear-sheet semantics while adding lookahead, bootstrap, and multiple-testing gates |
| [Qlib](https://github.com/microsoft/qlib) | **Adapter (`[qlib]`)** | Connects Qlib models and datasets to our causal and calibration-aware evaluation gates |
| [RD-Agent](https://github.com/microsoft/RD-Agent) | **Paired harness** | RD-Agent drives hypothesis evolution; AlphaKiln executes deterministic JSON CLI & MCP checks |
| [TradingAgents](https://github.com/TauricResearch/TradingAgents) | **Orthogonal signals** | Pairs LLM textual/fundamental signals with local PIT numerical factor pipelines |

## Factor Pack Download

The current factor pack includes **100 factors** and is free for everyone. It contains factor code and definitions, not factor value data.

**[Download the latest factor pack](https://github.com/GSX-Eis/alphakiln/releases/latest)**

If you find it useful, please give the project a ⭐ Star (top-right). New versions are published under Releases — click Watch → Custom → Releases to get notified.

## 60-Second Quickstart

> **Environment & platforms:** **Python 3.11–3.13** (`[qlib]` requires Python `<3.13` due to upstream `pyqlib` wheel limits). Linux CI covers Python 3.11–3.13 and macOS works locally; Windows provides cross-platform file locking (`utils/file_lock.py`) and native Windows CI coverage, while **WSL2** or Linux is recommended for heavy extras. See the [Getting Started guide](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/docs/GETTING_STARTED_EN.md) for connecting your own CSV/DuckDB data and custom factors.

Install from PyPI inside an isolated virtual environment using `uv` (recommended, ~4s install):

```bash
uv venv --python 3.12 --seed && source .venv/bin/activate
uv pip install 'alphakiln[synthesis,backtest,viz]'
```

With `pip` or from a source checkout:

```bash
# pip
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install 'alphakiln[synthesis,backtest,viz]'

# source checkout
git clone https://github.com/GSX-Eis/alphakiln.git && cd alphakiln
uv pip install '.[synthesis,backtest,viz]'
```

<details>
<summary>Optional extras reference</summary>

Install only the extras your workflow needs (`python3 -m pip install 'alphakiln[<extra>]'`, or `'.[<extra>]'` from a source checkout):

| Extra | Enables | Install command |
| --- | --- | --- |
| `Core` | Daily & minute-Bar evaluation, Causal Gate, `import-demo`, `mining-demo`, `read-bar-evaluations`, DuckDB store | `python3 -m pip install 'alphakiln'` |
| `[mining]` | PyTorch DSO policy search & DEAP GP symbolic mining (`symbolic-factor-mining`) | `python3 -m pip install 'alphakiln[mining]'` |
| `[synthesis]` | LASSO, ElasticNet, LightGBM, PCA, Dynamic Blend & `factor-synthesis-demo` | `python3 -m pip install 'alphakiln[synthesis]'` |
| `[backtest]` | VectorBT local portfolio backtest engine & `backtest-demo` | `python3 -m pip install 'alphakiln[backtest]'` |
| `[markets]` | Public market extractors (Kenneth French, Binance Vision, AKShare) | `python3 -m pip install 'alphakiln[markets]'` |
| `[viz,mcp]` | FastAPI + uvicorn read-only research dashboard (`dashboard`, `tools/dashboard/`) & stdio MCP server (`alphakiln-mcp`) | `python3 -m pip install 'alphakiln[viz,mcp]'` |
| `[qlib]` | Qlib adapter (`pyqlib`, `filelock`) | `python3 -m pip install 'alphakiln[qlib]'` |
| `[acceleration]` | Numba kernel acceleration | `python3 -m pip install 'alphakiln[acceleration]'` |
| `[dev]` | Pytest suite (`pytest`, `pytest-xdist`, `alphalens-reloaded`) | `python3 -m pip install 'alphakiln[dev]'` |
| `[all]` | All optional extras (subject to platform Torch/Qlib wheel availability) | `python3 -m pip install 'alphakiln[all]'` |

</details>

Run these independent synthetic demos across all 5 workflow stages (data import, mining, evaluation, synthesis, and local backtest) from a writable directory. Each demo runs on self-contained synthetic fixtures (only `read-bar-evaluations` and `dashboard` consume `bar-demo`'s DuckDB); `backtest-demo` compiles VectorBT/Numba caches once on its first cold run (~20–25s), while warm-cache core execution finishes in <1s:

```bash
alphakiln import-demo > import.json
alphakiln mining-demo > mining.json
alphakiln daily-demo > daily.json
alphakiln bar-demo > bar.json
alphakiln factor-synthesis-demo --method weighted_sum > synthesis.json
alphakiln backtest-demo > backtest.json
db="$(python3 -c 'import json; print(json.load(open("bar.json"))["metrics"]["results_db"]["path"])')"
alphakiln read-bar-evaluations --results-db "$db" > bar-read.json
alphakiln dashboard --results-db "$db" --dry-run
# Drop --dry-run to open the read-only dashboard at http://127.0.0.1:8765
```

<details>
<summary>Sample 1-Bar diagnostic JSON output from bar-demo</summary>

```json
{
  "ok": true,
  "exit_code": 0,
  "metrics": {
    "diagnostics_report": {
      "schema": "time_series_diagnostics.v1",
      "horizons": [
        {
          "horizon_bars": 1,
          "ic": {"sample_count": 239, "spearman_ic": 0.5012956647093985, "reason": null},
          "bootstrap": {
            "block_length": 27,
            "n_boot": 999,
            "valid_replicates": 999,
            "lower": 0.46960199268106917,
            "upper": 0.5448401913479641,
            "reason": null
          },
          "interval_usability": {"descriptive_stats_usable": true}
        }
      ]
    }
  },
  "next_actions": ["Pass metrics.results_db.path to read-bar-evaluations --results-db."]
}
```

</details>

The [AI workflow showcase](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/docs/AI_WORKFLOW_SHOWCASE.md) follows several candidates through preflight, calibration and trial gates, synthesis, a toy backtest, and DuckDB read-back.

## AlphaKiln Dashboard

![AlphaKiln Factor Space with the quick-overview drawer open](https://github.com/GSX-Eis/alphakiln/raw/v0.7.0/docs/assets/dashboard-factor-space.png)

*Factor Space with the quick-overview drawer open. Synthetic sample data.*

Factor Space summarizes evaluation results for the selected pool. The cards at the top count results by calibration outcome, and clicking a bar in the Rank IC histogram filters the table to that range. Each row shows Rank IC, ICIR, the confidence interval, the multiple-testing-adjusted inference p-value where significance can be interpreted, OOS retention, coverage, and the calibration status. When Holm and BH results appear on the same page, the column header stays generic and the cell tooltip names the method. Show filters opens saved views and facets for `analysis_mode`, `calibration_status`, and frequency.

Clicking a row opens the quick-overview drawer. It shows the inference metrics and IC decay across horizons. Cross-sectional results show Train and OOS rows when the data exists. Time-series results show per-instrument IC for the split in use. The other tabs show exclusions, the TrialLedger summary, portfolio metrics, and provenance. Double-click opens the full Tear Sheet. Review marks (Shortlist, Watch, Suspect, Archive) stay in the browser and are not written to TrialLedger.

The dashboard is read-only and requires the `[viz]` extra. Launch it on any evaluation DuckDB with `alphakiln dashboard --results-db "$db"` (see [60-Second Quickstart](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/README.md#60-second-quickstart) for a synthetic run).

## AI Agent & CLI Interface

### Agent Skill & Claude Code Plugin

Copy the entire [Factor Research Skill](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/skills/factor-research/SKILL.md) directory, including its references, into your client's skills directory. With Claude Code, run `claude --plugin-dir .` from the checkout to load the [plugin manifest](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/.claude-plugin/plugin.json) and invoke `/alphakiln:factor-research`. See [AGENTS.md](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/AGENTS.md) or [CLAUDE.md](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/CLAUDE.md) for project instructions.

### Stdio MCP Server

With `uvx` on the MCP client's PATH, add this entry to `mcpServers` in Claude Desktop, Cursor, Claude Code, or Windsurf to launch directly from PyPI (for a source checkout, replace only `alphakiln` with `/path/to/alphakiln` and keep `[mcp,synthesis,backtest]`):

```json
{
  "mcpServers": {
    "alphakiln": {
      "command": "uvx",
      "args": ["--python", "3.12", "--from", "alphakiln[mcp,synthesis,backtest]", "alphakiln-mcp"]
    }
  }
}
```

The server runs locally with **17 stdio MCP tools** (`destructiveHint: false`, absolute-path inputs). See the [CLI and MCP mapping](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/skills/factor-research/references/cli_contract.md).

### Two-Tier CLI (`alphakiln` & Full Harness)

All commands emit strict JSON and support `--dry-run` preflight:

- **Public agent CLI (`alphakiln`)**: 11 focused commands covering end-to-end demos (`import-demo`, `mining-demo`, `daily-demo`, `bar-demo`, `factor-synthesis-demo`, `backtest-demo`), local evaluation (`single-factor-analysis`, `time-series-analysis`), DuckDB read-back (`read-bar-evaluations`), remote Colab lifecycle (`remote` `status` / `collect` / `cancel`), and the local viewer (`dashboard`), with `--compact` single-line JSON output. See the [CLI and MCP mapping](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/skills/factor-research/references/cli_contract.md).
- **Full research harness (`python3 -m tools.agent_harness.cli`)**: 31 subcommands for external orchestrators and multi-market pipelines, alongside standalone research entry points ([run_analysis_main.py](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/run_analysis_main.py), [run_factor_synthesis.py](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/run_factor_synthesis.py), [run_symbolic_factor_mining.py](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/run_symbolic_factor_mining.py)). See [public scope](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/docs/PUBLIC_SCOPE.md).

<details>
<summary>Full Harness CLI command reference (31 commands), export verification &amp; remote disable guard</summary>

| Group | Commands |
| --- | --- |
| **Market DB & bar governance** | `market-db` (`init` / `adopt` / `show` / `migrate-profile`), `import-bars`, `build-bars`, `audit-bars`, `build-roll-schedule` |
| **Factor value store** | `write-factor-values`, `read-factor-values`, `verify-factor-values` |
| **Evaluation, causal gate & queries** | `single-factor-analysis`, `time-series-analysis`, `verify-factor-causality`, `compare-factor-revisions`, `gate-evaluate`, `trial-ledger-adjust`, `read-bar-evaluations`, `backfill-bar-neutralization` |
| **Symbolic mining & screening** | `symbolic-factor-mining`, `quanta-alpha-realize`, `parent-factor-screen` |
| **Synthesis, backtest & deployment alignment** | `factor-synthesis`, `export-strategy`, `verify-target-alignment`, `alignment-run`, `backtest`, `backend-env` |
| **Remote Colab execution** | `remote` (`status` / `collect` / `cancel`), `remote-snapshot`, `remote-job`, `remote-bundle` |
| **Monitoring & cleanup** | `monitor-refresh`, `outputs-gc` |

Software-level disable guard for remote entry points: set `ALPHAKILN_DISABLE_REMOTE=1` or `[remote] disabled = true` in `alphakiln.toml` / `ALPHAKILN_CONFIG` to reject `--executor colab`, `remote*` commands, and MCP remote jobs (`remote_execution_disabled`) without touching `remote_dir`. Local daily and time-series analyses accept unused remote options but reject negative or non-finite wait times.

```bash
# Export and verify portable cross-market target positions and orders from a StrategyBundle
python3 -m tools.agent_harness.cli export-strategy --target signal_export \
  --bundle-dir "$BUNDLE_DIR" --output-dir work/signal-candidate
python3 -m tools.agent_harness.cli verify-target-alignment --target signal_export \
  --bundle-dir "$BUNDLE_DIR" --artifact-dir work/signal-candidate
```

</details>

<details>
<summary>Copy a research prompt</summary>

```text
Use the Factor Research Skill and run the AI workflow showcase in a fresh
writable directory. Freeze the hypothesis, candidates, split and screening
rule. Use only synthetic data. Preflight each evaluation, capture stdout and
stderr, and report the IC and sample count, null reasons, calibration status
and complete trial family. Combine only the candidates eligible for the
synthetic backtest. Verify the DuckDB and dashboard plan. Report rejected
candidates, artifact paths, and whether the evidence permits a significance claim.
```

</details>

## Multi-Market Data & Public Benchmarks

### Declarative Multi-Market Adapters (`slot.yaml`)

Connect local [CSV, Parquet, or DuckDB](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/docs/DATA_IMPORT.md) feeds without writing a custom Python adapter by declaring a versioned `slot.yaml`, or use built-in native market slots:

| Market | Coverage | Adapter | Guide |
| --- | --- | --- | --- |
| **China A-shares (daily / minute)** | XSHG / XSHE with point-in-time adjustment and microstructure rules | Native `jq_ashare_local` or CSV / DuckDB | [Local workflow](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/docs/LOCAL_WORKFLOW.md) · [Stock pools](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/docs/STOCK_POOLS.en.md) |
| **US equities & global indices** | XNYS / XNAS with verified PMC calendars and DST handling | Declarative `slot.yaml` + MarketDB profile | [Market database guide](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/docs/MARKET_DATABASE_GUIDE.en.md) · [Config reference](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/docs/CONFIG.md) |
| **Domestic & global futures** | CME / SHFE / INE / DCE / CZCE / CFFEX / GFEX (ETH/RTH & session rolls) | Native `cn_futures` / `global_futures` or declarative `slot.yaml` | [NQ 1min ETH/RTH example](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/examples/nq_intraday_futures/README.md) · [Trading calendar](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/docs/TRADING_CALENDAR.en.md) |
| **24/7 crypto & custom markets** | Arbitrary timezones, 24/7 sessions, and auxiliary series such as funding rates | Zero-code declarative `slot.yaml` | [Crypto example](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/examples/declarative_crypto/README.md) · [Custom market & deploy guide](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/docs/CUSTOM_MARKET_AND_DEPLOY_GUIDE.en.md) |

<details>
<summary>Source checkout examples: NQ 1min ETH/RTH futures evaluation &amp; full multi-session report</summary>

From the root of a cloned source checkout, run the self-contained `NQZ26` `1m` intraday futures fixture (`CMEGlobex_Equity` `ETH` / `RTH` views; passing `--output-dir` without `--output-root` isolates sidecar metadata beside your output directory). See [NQ 1min ETH/RTH example](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/examples/nq_intraday_futures/README.md):

```bash
alphakiln time-series-analysis --config examples/nq_intraday_futures/eval_eth.json --output-dir /tmp/nq-eth-eval
alphakiln time-series-analysis --config examples/nq_intraday_futures/eval_rth.json --output-dir /tmp/nq-rth-eval

# Full multi-session end-to-end report (Train/OOS, PIT 5m/15m -> 1m alignment, Bootstrap, Holm & DuckDB readback):
python3 examples/nq_intraday_futures/run_full_report_example.py --output-dir /tmp/nq-full-report
```

</details>

### Reproducible Public Benchmark (`[markets]`, No AI Assistant Required)

Install `alphakiln[markets]` to download, SHA-256 freeze, and build three reproducible public market DuckDBs with versioned `MarketDB` profiles (enforcing single-market isolation):

- **Kenneth R. French**: 49 industry portfolios + FF3 daily series (since 1963)
- **Binance Vision**: 10 USDT spot pairs at `1min` and derived `1d` bars
- **AKShare**: China broad-based indices and Shenwan Level-1 industry daily indices

Run the end-to-end 49-industry 12–1 month momentum evaluation directly from the CLI (~4 min; also available as a [Notebook](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/examples/french_quickstart.ipynb)):

```bash
python3 -m pip install 'alphakiln[markets,synthesis]'
python3 -m data_pipeline.extractors.public_markets.french \
  --work-dir work/french --db work/french/market.duckdb
python3 -m examples.french_industry_momentum \
  --work-dir work/french --plot-out work/french/evaluation-result.png
```

![Kenneth French 49 US Industry Portfolios 12-1 Month Momentum Evaluation](https://github.com/GSX-Eis/alphakiln/raw/v0.7.0/docs/assets/evaluation-result.png)

> Per [evaluation policy](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/docs/EVAL_POLICY.md), `causal_gate.ok` establishes non-lookahead compliance rather than statistical significance. Because the 49-industry cross-section sits outside the pre-registered calibration grid, the gate conservatively outputs `calibration_status: "uncalibrated"` and suppresses `significant: true` (intentional conservatism, not a p-value error); the quintile curves are descriptive close-only uncosted buckets.

<details>
<summary>Real exploratory JSON diagnostics for 49-industry momentum (1d / 5d / 20d)</summary>

```json
{
  "ok": true,
  "dataset": "kf_us_portfolios_v1",
  "evaluation_scope": "exploratory_diagnostic_uncalibrated",
  "factor": "industry_momentum_252_21",
  "start_date": "2022-01-03",
  "end_date": "2026-09-30",
  "instruments": 49,
  "causal_gate": {"ok": true, "status": "passed", "resolved_mode": "vectorized"},
  "horizons": [
    {
      "horizon_bars": 1,
      "valid_cross_sections": 1189,
      "mean_spearman_ic": 0.031506513858631645,
      "adaptive_hac": {"lag": 16, "t_stat": 4.3228540587243085, "p_value": 3.52900069524004e-05},
      "holm": {"method": "holm", "adjusted_p_value": 0.00010587002085720121, "significant": false},
      "interval_usability": {"calibration_status": "uncalibrated", "descriptive_stats_usable": true, "significance_interpretation_usable": false}
    },
    {
      "horizon_bars": 5,
      "valid_cross_sections": 1185,
      "mean_spearman_ic": 0.039823043141307156,
      "adaptive_hac": {"lag": 49, "t_stat": 2.8490549593115566, "p_value": 0.00728710591904723},
      "holm": {"method": "holm", "adjusted_p_value": 0.01457421183809446, "significant": false},
      "interval_usability": {"calibration_status": "uncalibrated", "descriptive_stats_usable": true, "significance_interpretation_usable": false}
    },
    {
      "horizon_bars": 20,
      "valid_cross_sections": 1170,
      "mean_spearman_ic": 0.03989647653933368,
      "adaptive_hac": {"lag": 33, "t_stat": 1.2695351729658155, "p_value": 0.21002508753263233},
      "holm": {"method": "holm", "adjusted_p_value": 0.21002508753263233, "significant": false},
      "interval_usability": {"calibration_status": "uncalibrated", "descriptive_stats_usable": true, "significance_interpretation_usable": false}
    }
  ]
}
```

</details>

See [public market databases](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/docs/PUBLIC_MARKET_DATABASES.en.md) for Binance / AKShare rebuild commands, snapshot verification, and upstream data terms. Behind a corporate self-signed CA proxy, set `export REQUESTS_CA_BUNDLE=/path/to/ca.pem` before downloading `[markets]` datasets.

### Persistent Bar & Factor Storage

When scaling beyond single CSV runs, store validated bars and futures roll schedules in profile-checked DuckDB, and persist cross-frequency factor values in `MarketFactorValueStore` (Hive-partitioned Parquet + append-only JSONL ledgers + read-only DuckDB views). See the [Bar and storage contract](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/docs/TIME_SERIES_CONTRACT.en.md), [factor interface](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/docs/FACTOR_INTERFACE.md), [factor template](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/docs/FACTOR_TEMPLATE.md), [data semantics](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/docs/SEMANTICS.md), [cache invalidation](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/docs/CACHE_INVALIDATION.md), and [canonical data reads](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/docs/CANONICAL_DATA_READS.md).

## Feedback & Community

[Open an issue](https://github.com/GSX-Eis/alphakiln/issues/new/choose) to report a bug, request a market calendar or data contract, or share an AI workflow (synthetic or sanitized examples only). See [contributing](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/CONTRIBUTING.md), [security](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/SECURITY.md), and the [changelog](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/CHANGELOG.md).

Licensed under the [Apache License 2.0](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/LICENSE). See [NOTICE](https://github.com/GSX-Eis/alphakiln/blob/v0.7.0/NOTICE) for attribution.
