# AlphaKiln Dashboard Correlation Methodology

## Definition (`daily_cross_sectional_spearman`)
- **Cross-sectional key $t$**: `date` for `factor_values(date, stock_code, factor_name)`; `timestamp_utc` for `factor_values(timestamp_utc, instrument_id, factor_id)`, `market_factor_values`, and `MarketFactorValueStore` Parquet sidecar.
- **Thresholds** (`tools/dashboard/analytics.py`): `DEFAULT_MIN_COMMON_ENTITIES = 10` ($N_{\min}$), `DEFAULT_MIN_VALID_PERIODS = 20` ($T_{\min}$).
- **Per-period rank correlation**: For pair $(i, j)$ at $t$, take strictly same-period joint finite entities $S_t(i, j) = \{s : \mathrm{isfinite}(x_{t,s,i}) \land \mathrm{isfinite}(x_{t,s,j})\}$ (no cross-period fill, no zero fill). Skip $t$ if $|S_t(i, j)| < N_{\min}$ or either factor is constant on $S_t(i, j)$; otherwise compute exact average-rank (`method="average"`) Spearman $\rho_t(i, j)$ on $S_t(i, j)$.
- **Aggregation**: Equal-weight mean $\bar{\rho}(i, j)$ over valid periods $T_{\text{valid}}(i, j)$; `NaN` when $|T_{\text{valid}}(i, j)| < T_{\min}$. Diagonal $\bar{\rho}(i, i) = 1.0$, `overlap_counts[i, i]` counts periods with $\ge N_{\min}$ finite entities; distinct runs sharing one stored identity additionally enforce non-zero variance and $T_{\min}$.
- **Hybrid exact acceleration**: Pre-compute centered unit rank vectors per active factor; use matrix dot product when individual finite masks match, and re-rank strictly on $S_t(i, j)$ when masks differ (`atol=1e-12` vs `scipy.stats.spearmanr`).

## Single-Methodology Exclusion vs. Full Degradation
1. Unbound or zero-row factors are excluded (`reason="missing_factor_values"`, `missing_pairs=len(candidates)-1`).
2. Stored factors with $|T_{\text{valid}}(i, j)| < 20$ are pruned iteratively (`reason="insufficient_pairwise_overlap"`).
3. If $\ge 2$ factors remain: `mode="daily_cross_sectional_spearman"`, `degraded_reason=None`, 1:1 aligned `factor_ids`/`labels`/`matrix`/`overlap_counts`/`cluster_ids`, `excluded_factors` in top-level & `pca_meta`, `{x: null, y: null, cluster_id: null}` in `pca_points`, and `methodology={"min_common_entities": 10, "min_valid_periods": 20, "aggregation": "equal_weight_mean_daily_spearman"}`.
4. If $< 2$ stored or pruned factors remain, or on DuckDB/Arrow OOM/read failure (`duckdb.Error`, `pyarrow.ArrowException`), the whole matrix falls back to `cross_section_ic_spearman` (or `horizon_profile_fallback`/`insufficient`) without mixing.

## Path Parity & 256 MB Streaming Architecture
- **Connection**: `_open_dashboard_db` caps `memory_limit='256MB'`, `threads=2`, `temp_directory=<spill dir>`, plus `SET preserve_insertion_order=false` during correlation streaming.
- **Deterministic deduplication**: When `created_at` exists, SQL runs two scalar stages: `dedup` collapses identical `(time_col, entity_col, factor_col, created_at)` ties via `MAX(factor_value)`, then `COALESCE(arg_max(v, created_at), MAX(v))` picks the latest non-null `created_at` (or `MAX(v)` when all `created_at` are `NULL`). Without `created_at`, SQL uses `MAX(factor_value)`. Non-finite/NULL values and NULL keys are filtered.
- **Parquet sidecar & Arrow streaming**: `MarketFactorValueStore.plan_read(...)` (`SET TimeZone = 'UTC'`) is wrapped into the same SQL and streamed via `to_arrow_reader(batch_size=131_072)` ordered by time, slicing complete cross-sections across batch boundaries without `fetchall()` or `df.pivot()`.
