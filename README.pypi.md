<div align="center">

# JQ Factor Lab

**An AI-native, end-to-end quantitative research harness — one closed loop from Factor Mining → Factor Evaluation → Factor Synthesis → Local Backtest via CLI and MCP.**

English · [简体中文](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/README.zh-CN.md)

[![CI](https://img.shields.io/github/actions/workflow/status/GSX-Eis/jq-factor-lab/ci.yml?branch=main&label=CI)](https://github.com/GSX-Eis/jq-factor-lab/actions/workflows/ci.yml?query=branch%3Amain)
[![Version](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2FGSX-Eis%2Fjq-factor-lab%2Fmain%2Fpyproject.toml&query=%24.project.version&label=version&prefix=v&color=blue)](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/CHANGELOG.md)
![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
[![Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/LICENSE)

</div>

<div align="center">
  <picture>
    <img src="https://github.com/GSX-Eis/jq-factor-lab/raw/v0.2.0/docs/assets/architecture-light.svg" width="100%" alt="JQ Factor Lab architecture from AI agents through the CLI and quantitative core to local evidence and a read-only dashboard">
  </picture>
</div>

<table>
  <tr>
    <td width="50%" valign="top">

**01 · Factor Mining** — *Automated search without brittle manual formulas*

- **PyTorch DSO** (policy search with structural priors) + **DEAP GP** (genetic programming meld) + **QuantaAlpha** proposal gate
- Compiles passing candidates into standalone, auditable `FactorBase` modules
- Extra: `[mining]` (`torch`, `deap`) · Entry: `symbolic-factor-mining` · [run_symbolic_factor_mining.py](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/run_symbolic_factor_mining.py)

</td>
    <td width="50%" valign="top">

**02 · Factor Evaluation & Anti-Overfitting** — *Blocks lookahead & lucky-trial inflation*

- Unified daily cross-section & minute-Bar evaluation: **Rank IC / ICIR**, quantile long-short, directional hit rate
- **Causal Gate** (lookahead rejection) + **Purged OOS** + **Rank IC / ICIR** + **Adaptive HAC** + **Moving-Block Bootstrap v2** + **TrialLedger (Holm / BH)** + `calibration_status`
- Extra: `Core` · Entry: `single-factor-analysis` / `time-series-analysis` · [Evaluation policy](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/docs/EVAL_POLICY.md)

</td>
  </tr>
  <tr>
    <td width="50%" valign="top">

**03 · Factor Synthesis** — *Controls collinearity & signal-to-execution drift*

- **Weighted Sum · LASSO · ElasticNet · LightGBM** (plus Ridge / PCA / Dynamic Blend / Size-Conditional)
- Purged rolling splits + approximate DSR / correlation pre-screening → immutable SHA-256 `StrategyBundle`
- Extra: `[synthesis]` · Entry: `factor-synthesis` · [Synthesis guide](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/docs/SYNTHESIS.md) [ZH]

</td>
    <td width="50%" valign="top">

**04 · Local Backtest** — *Bridges factor metrics to local portfolio execution*

- **VectorBT + DuckDB** local backtest engine sharing the unified `ExecutionScheduler` clock
- Supports equity cross-sections and single-account futures (session rolls, margin caps, lot rounding), with cross-market `signal_export` / `jq_cloud` export & offline alignment verification
- Extra: `[backtest]` · Entry: `export-strategy` / `verify-target-alignment` · [Custom market & deploy guide](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/docs/CUSTOM_MARKET_AND_DEPLOY_GUIDE.md) [ZH]

</td>
  </tr>
</table>

## Why this exists

JQ Factor Lab connects the full quantitative workflow — **multi-market data → factor mining → evaluation → synthesis & backtesting → strategy export** — in one local, DuckDB-backed CLI and MCP pipeline. Run daily cross-sections or minute-Bar series yourself or hand the loop to an AI agent, while built-in causal and statistical safeguards quietly filter out lookahead bias and fragile signals along the way.

| Project | Primary workflow | Where JQ Factor Lab fits |
| --- | --- | --- |
| [Qlib](https://github.com/microsoft/qlib) | ML-based quantitative research and investment workflows | A local DuckDB workflow for evaluating daily cross-sections and minute Bars under one contract |
| [RD-Agent](https://github.com/microsoft/RD-Agent) | Agent-driven research and development | An execution surface with deterministic inputs and output contracts, JSON, dry-run plans and exit codes |
| [VectorBT](https://github.com/polakowo/vectorbt) | Vectorized portfolio backtesting | Factor evaluation with Adaptive HAC, Bootstrap v2, TrialLedger and a `calibration_status` gate, with VectorBT available for strategy backtests |
| [TradingAgents](https://github.com/TauricResearch/TradingAgents) | Multi-agent trading analysis and decisions | Reproducible quantitative factor experiments with point-in-time timing, purged splits and auditable evidence |

## 60-second quickstart

> **Environment:** **Python 3.11–3.12** (Python 3.13 is not yet supported). Install inside an isolated virtual environment — **`uv venv --python 3.12 --seed` is recommended (~4s install)**. See the [English Getting Started guide](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/docs/GETTING_STARTED_EN.md) for connecting your own CSV/DuckDB data and custom factors.

Clone the repository on macOS or Linux, then choose `uv` (recommended) or `pip`.

```bash
git clone https://github.com/GSX-Eis/jq-factor-lab.git
cd jq-factor-lab
```

**uv (recommended, ~4s install)**

```bash
uv venv --python 3.12 --seed
source .venv/bin/activate
uv pip install '.[synthesis,viz]'
```

**pip**

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install '.[synthesis,viz]'
```

When the distribution is available on PyPI, use `python3 -m pip install 'jq-factor-lab[synthesis,viz]'` or `uv pip install 'jq-factor-lab[synthesis,viz]'`. Core includes daily and Bar evaluation. Add `[synthesis]` for synthesis methods, `[viz]` for the dashboard, `[mcp]` for the stdio server, or install additional research extras listed in [End-to-end capabilities & optional extras](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/README.md#end-to-end-capabilities--optional-extras). `[all]` installs every extra including Qlib and Torch, subject to platform wheel availability.

Run these commands from a writable directory. All demos use synthetic data and allocate fresh run directories.

```bash
jq-factor-lab daily-demo > daily.json
jq-factor-lab bar-demo > bar.json
jq-factor-lab factor-synthesis-demo --method weighted_sum > synthesis.json
db="$(python3 -c 'import json; print(json.load(open("bar.json"))["metrics"]["results_db"]["path"])')"
jq-factor-lab read-bar-evaluations --results-db "$db" > bar-read.json
jq-factor-lab dashboard --results-db "$db" --dry-run
# Drop --dry-run to open the read-only dashboard at http://127.0.0.1:8501.
```

The Bar response includes this diagnostic for the 1-Bar horizon, excerpted from a synthetic run.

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

The [AI workflow showcase](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/docs/AI_WORKFLOW_SHOWCASE.md) follows several candidates through preflight, calibration and trial gates, synthesis, a toy backtest and DuckDB read-back.

For a self-contained intraday futures fixture (single-contract `NQZ26` `1m` bars on `CMEGlobex_Equity` with `ETH` / `RTH` session views), see the [NQ 1min ETH/RTH example](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/examples/nq_intraday_futures/README.md):

```bash
python3 -m tools.agent_harness.cli time-series-analysis --config examples/nq_intraday_futures/eval_eth.json --output-dir work/nq-eth-eval
python3 -m tools.agent_harness.cli time-series-analysis --config examples/nq_intraday_futures/eval_rth.json --output-dir work/nq-rth-eval
```

## Plug into your AI agent

### Agent Skill or Claude Code plugin

Copy the entire [Factor Research Skill](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/skills/factor-research/SKILL.md) directory, including its references, into your client's skills directory. With Claude Code, run `claude --plugin-dir .` from the checkout to load the [plugin manifest](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/.claude-plugin/plugin.json) and invoke `/jq-factor-lab:factor-research`. See [AGENTS.md](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/AGENTS.md) or [CLAUDE.md](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/CLAUDE.md) for project instructions.

### Stdio MCP server

With `uvx` on the MCP client's PATH, add this entry to `mcpServers` in Claude Desktop, Cursor, Claude Code or Windsurf, and replace `/path/to/jq-factor-lab` with your local checkout path (once published on PyPI, replace it with `jq-factor-lab[mcp,synthesis]`). The synthesis extra lets the server run `run_factor_synthesis_demo`.

```json
{
  "mcpServers": {
    "jq-factor-lab": {
      "command": "uvx",
      "args": ["--python", "3.12", "--from", "/path/to/jq-factor-lab[mcp,synthesis]", "jq-factor-lab-mcp"]
    }
  }
}
```

The server runs locally. Use absolute paths for tool inputs. See the [CLI and MCP mapping](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/skills/factor-research/references/cli_contract.md).

### Copy a research prompt

```text
Use the Factor Research Skill and run the AI workflow showcase in a fresh
writable directory. Freeze the hypothesis, candidates, split and screening
rule. Use only synthetic data. Preflight each evaluation, capture stdout and
stderr, and report the IC and sample count, null reasons, calibration status
and complete trial family. Combine only the candidates eligible for the
synthetic backtest. Verify the DuckDB and dashboard plan. Report rejected
candidates, artifact paths, and whether the evidence permits a significance claim.
```

## Multi-market data & public benchmarks

### Declarative multi-market adapters (`slot.yaml`)

Connect local [CSV, Parquet or DuckDB](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/docs/DATA_IMPORT.md) [ZH] feeds without writing a custom Python adapter by declaring a versioned `slot.yaml`, or use built-in native market slots:

| Market | Coverage | Adapter | Guide |
| --- | --- | --- | --- |
| **China A-shares (daily / minute)** | XSHG / XSHE with point-in-time adjustment and microstructure rules | Native `jq_ashare_local` or CSV / DuckDB | [Local workflow](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/docs/LOCAL_WORKFLOW.md) [ZH] |
| **US equities & global indices** | XNYS / XNAS with verified PMC calendars and DST handling | Declarative `slot.yaml` + MarketDB profile | [Market database guide](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/docs/MARKET_DATABASE_GUIDE.md) [ZH] |
| **Domestic & global futures** | CME / SHFE / INE / DCE / CZCE / CFFEX / GFEX (ETH/RTH & session rolls) | Native `cn_futures` / `global_futures` or declarative `slot.yaml` | [NQ 1min ETH/RTH example](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/examples/nq_intraday_futures/README.md) · [Trading calendar](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/docs/TRADING_CALENDAR.md) [ZH] |
| **24/7 crypto & custom markets** | Arbitrary timezones, 24/7 sessions, and auxiliary series such as funding rates | Zero-code declarative `slot.yaml` | [Crypto example](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/examples/declarative_crypto/README.md) · [Custom market & deploy guide](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/docs/CUSTOM_MARKET_AND_DEPLOY_GUIDE.md) [ZH] |

### 10-minute reproducible public benchmark (`[markets]`, no AI assistant required)

Install `.[markets]` to download, SHA-256 freeze, and build three reproducible public market DuckDBs with versioned `MarketDB` profiles (enforcing single-market isolation against accidental cross-database mixing) — add `[synthesis]` (`python3 -m pip install '.[markets,synthesis]'`) if you also want to render the evaluation plot with `--plot-out`:

- **Kenneth R. French**: 49 industry portfolios + FF3 daily series (since 1963)
- **Binance Vision**: 10 USDT spot pairs at `1min` and derived `1d` bars
- **AKShare**: China broad-based indices and Shenwan Level-1 industry daily indices

Run the end-to-end Kenneth French 49-industry 12–1 month momentum evaluation directly from the CLI (~3 min to download & build DuckDB + ~15s for Causal Gate & cross-sectional evaluation), or open the step-by-step [French quickstart notebook](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/examples/french_quickstart.ipynb) (also see [Getting Started (EN)](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/docs/GETTING_STARTED_EN.md)):

```bash
python3 -m pip install '.[markets,synthesis]'
python3 -m data_pipeline.extractors.public_markets.french \
  --work-dir work/french --db work/french/market.duckdb
python3 -m examples.french_industry_momentum \
  --work-dir work/french --plot-out work/french/evaluation-result.png
```

Real exploratory output from [french_industry_momentum.py](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/examples/french_industry_momentum.py) across default horizons (`1d`, `5d`, `20d`) on Kenneth R. French 49 US value-weighted industry portfolios (`2022-01-03` to `2026-09-30`; Causal Gate `passed`, `trial_selection={"method": "holm"}` family complete). Per [evaluation policy](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/docs/EVAL_POLICY.md), `causal_gate.ok` establishes non-lookahead compliance rather than statistical significance: raw `nw94_prewhitened` Adaptive HAC `p_value` and Holm `adjusted_p_value` below are diagnostic (`calibration_status: "uncalibrated"`, `significance_interpretation_usable: false`, `significant: false`, not `calibrated_pass`), and quintile curves in the chart are descriptive close-only uncosted buckets rather than a tradable backtest:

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

![Kenneth French 49 US Industry Portfolios 12-1 Month Momentum Evaluation](https://github.com/GSX-Eis/jq-factor-lab/raw/v0.2.0/docs/assets/evaluation-result.png)

See [public market databases](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/docs/PUBLIC_MARKET_DATABASES.md) [ZH] for Binance / AKShare rebuild commands, snapshot verification, and upstream data terms.

### Persistent bar & factor storage

When scaling beyond single CSV runs, store validated bars and futures roll schedules in profile-checked DuckDB (`import-bars`, `build-bars`, `audit-bars`, `build-roll-schedule`), and persist cross-frequency factor values in `MarketFactorValueStore` (Hive-partitioned Parquet + append-only JSONL ledgers + read-only DuckDB views via `write-factor-values` / `read-factor-values` / `verify-factor-values`). See the [Bar and storage contract](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/docs/TIME_SERIES_CONTRACT.md) [ZH] and [factor interface](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/docs/FACTOR_INTERFACE.md) [ZH].

## End-to-end capabilities & optional extras

Keep the core install lean and add only the extras your workflow needs (`python3 -m pip install '.[<extra>]'`, or `'jq-factor-lab[<extra>]'` once published on PyPI):

| Stage | Capabilities | Extra | Guide / entry |
| --- | --- | --- | --- |
| **Single-factor evaluation** | Daily cross-sections and minute Bars, causal gate, DuckDB persistence | Core | [Evaluation engine](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/docs/EVALUATION_ENGINE.md) [ZH] · [Evaluation policy](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/docs/EVAL_POLICY.md) |
| **Symbolic factor mining** | PyTorch DSO policy search with structural priors, DEAP GP meld, and QuantaAlpha proposal gates compiled into standalone `FactorBase` modules | `[mining]` | [run_symbolic_factor_mining.py](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/run_symbolic_factor_mining.py) |
| **Multi-factor synthesis & backtesting** | LASSO, ElasticNet, PCA, LightGBM, dynamic blend, and size-conditional synthesis paired with VectorBT (equity and single-account futures contracts) | `[synthesis,backtest]` | [Synthesis guide](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/docs/SYNTHESIS.md) [ZH] |
| **Strategy bundles & cross-market export** | Immutable SHA-256 `StrategyBundle` contracts exported as cross-market positions and `trade_orders.jsonl` (`signal_export`) or offline JoinQuant single-file strategies (`jq_cloud`) with offline alignment verification | Core / `[synthesis]` | [Custom market & deploy guide](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/docs/CUSTOM_MARKET_AND_DEPLOY_GUIDE.md) [ZH] · [JoinQuant adapter](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/docs/JOINQUANT.md) [ZH] |
| **Public benchmark datasets** | Reproducible French, Binance Vision, and AKShare extractors | `[markets]` | [Public market databases](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/docs/PUBLIC_MARKET_DATABASES.md) [ZH] |
| **Dashboard & agent integration** | Read-only local Streamlit dashboard and stdio MCP server | `[viz,mcp]` | [CLI and MCP mapping](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/skills/factor-research/references/cli_contract.md) |

> Additional extras: `[qlib]` (Qlib adapter), `[acceleration]` (Numba), `[dev]` (test suite), and `[all]` (every extra).

```bash
# Export and verify portable cross-market target positions and orders from a StrategyBundle
python3 -m tools.agent_harness.cli export-strategy --target signal_export \
  --bundle-dir "$BUNDLE_DIR" --output-dir work/signal-candidate
python3 -m tools.agent_harness.cli verify-target-alignment --target signal_export \
  --bundle-dir "$BUNDLE_DIR" --artifact-dir work/signal-candidate
```

## CLI surface

JQ Factor Lab exposes a **two-tier CLI**, with strict JSON output and `--dry-run` preflight across commands:

- **Public agent CLI (`jq-factor-lab`)**: 7 focused commands for demos (`daily-demo`, `bar-demo`, `factor-synthesis-demo`), local evaluation (`single-factor-analysis`, `time-series-analysis`), DuckDB read-back (`read-bar-evaluations`), and the local viewer (`dashboard`), with `--compact` single-line JSON output.
- **Full research harness (`python3 -m tools.agent_harness.cli`)**: 20 subcommands for external orchestrators and multi-market pipelines, alongside standalone research entry points ([run_analysis_main.py](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/run_analysis_main.py), [run_factor_synthesis.py](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/run_factor_synthesis.py), [run_symbolic_factor_mining.py](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/run_symbolic_factor_mining.py)). See [public scope](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/docs/PUBLIC_SCOPE.md) [ZH].

<details>
<summary>Full Harness CLI command reference (20 commands)</summary>

| Group | Commands |
| --- | --- |
| **Market DB & bar governance** | `market-db` (`init` / `adopt` / `show` / `migrate-profile`), `import-bars`, `build-bars`, `audit-bars`, `build-roll-schedule` |
| **Factor value store** | `write-factor-values`, `read-factor-values`, `verify-factor-values` |
| **Evaluation, causal gate & queries** | `single-factor-analysis`, `time-series-analysis`, `verify-factor-causality`, `read-bar-evaluations` |
| **Symbolic mining & screening** | `symbolic-factor-mining`, `quanta-alpha-realize`, `parent-factor-screen` |
| **Synthesis & deployment alignment** | `factor-synthesis`, `export-strategy`, `verify-target-alignment`, `alignment-run` |
| **Monitoring & cleanup** | `monitor-refresh`, `outputs-gc` |

</details>

## Feedback & Community

[Open an issue](https://github.com/GSX-Eis/jq-factor-lab/issues/new/choose) to report a bug, request a market calendar or data contract, or share an AI workflow. Share synthetic or sanitized examples. See [contributing](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/CONTRIBUTING.md), [security](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/SECURITY.md), and the [changelog](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/CHANGELOG.md).

Licensed under the [Apache License 2.0](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/LICENSE). See [NOTICE](https://github.com/GSX-Eis/jq-factor-lab/blob/v0.2.0/NOTICE) for attribution.
