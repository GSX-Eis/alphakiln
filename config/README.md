# Configuration Layout (`config/`)

Hand-maintained configuration under the domain directories is strict `.yaml`, validated by Pydantic v2 schemas (`extra="forbid"`, `frozen=True`) through `utils/config/`.

## Domains

| Directory | Owner Modules | Responsibility |
| --- | --- | --- |
| `markets/` | `utils/market_db/`, `utils/time_axis/`, `slots/` | Self-contained market packages (`database.yaml`, `calendar.yaml`, `universes.yaml` / `rules.yaml`, `data_access.yaml`, `slots/*.yaml`) plus `_shared/calendar_overrides.yaml`. |
| `factors/` | `utils/factor_core/`, `factor_mining/` | Barra style groups (`barra_groups.yaml`), export-bundle factor data requirements (`requirements.yaml`, used by `export-strategy --target jq_cloud` and explicit `--requirements` only; single-factor analysis and `alignment-run` read factor-class contracts), and symbolic mining templates under `mining/`. |
| `evaluation/` | `backtest_and_analysis/evaluation/` | Evaluation defaults (`defaults.yaml`) and gate profiles (`gates/*.yaml`). |
| `synthesis/` | `factor_synthesis/` | Reusable synthesis presets (`presets/*.yaml`). |
| `targets/` | `targets/` | JoinQuant cloud API mapping (`jq_cloud/api_mapping.yaml`) and signal export contract defaults (`signal_export/defaults.yaml`). |
| `runtime/` | `tools/agent_harness/` | Remote sync list and Harness defaults (`harness.yaml`), plus `local.example.yaml`. |

The JSON files at the root of `config/` (`demo.json`, `demo_calendar.json`) back the offline demos; `targets/jq_cloud/api_mapping.yaml` maps JoinQuant cloud API fields for the build example.

## Conventions

- **Strict YAML**: Files load through `utils.config`, a `SafeLoader` subclass that rejects duplicate keys, non-finite floats, timestamp coercion, and non-mapping roots.
- **Composition (`extends`)**: Relative POSIX paths within `config_root` only (`max_depth=8`, cycle-checked). Dictionaries deep-merge; lists and scalars replace wholesale. `extends` is stripped before schema validation.
- **Identity (`canonical_hash`)**: Deterministic lowercase SHA-256 over sorted, compact UTF-8 JSON (`allow_nan=False`).
- **Local overrides**: `config/runtime/local.yaml` is a gitignored local override modeled on `config/runtime/local.example.yaml`. Never commit absolute local paths or credentials.
