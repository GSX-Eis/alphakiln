# Data Import and Cache Invalidation

English · [简体中文](CACHE_INVALIDATION.zh-CN.md)

## Contract

On a successful committed import, a random revision token in `meta.cache_revision` is updated within the same DuckDB transaction.
The token identifies cache validity only and is independent of the input data's content version, experiment bindings, or model versions.
Readers fetch the token before checking a cache hit; if it changes, they discard the relevant cache and recompute.
After a query or stock-pool computation finishes, the token is checked again; if an in-flight update is detected, the cache is cleared and an error is raised requesting a retry.
When an import fails or rolls back, both the data and the token roll back together; there is no gap where data is committed while cache invalidation fails.
Existing databases require no migration: when no token exists, the legacy source identity is used, and the first supported import automatically creates the token.

## Responsibilities and Harness Boundaries

| Layer | Responsible For | Not Responsible For |
| --- | --- | --- |
| Local importers | Validating files, writing rows, updating the token before transaction commit | Clearing another process's memory, deleting research files |
| Input store publisher | Validating staging, checking parent versions, atomically publishing data and token | Rewriting frozen experiment bindings |
| Readers and cache components | Checking before hit, discarding stale in-memory results, keying disk cache by token | Bypassing database locks, automatically rerunning the entire study |
| Harness | Orchestrating commands, preflight checks, freezing inputs, verifying results, recording receipts and recovery state | Guaranteeing invalidation notifications for arbitrary custom SQL, treating exit code zero as research validity |
| Output cleaner | Reclaiming regenerable caches under existing ownership and lease rules | Cleaning up models, reports, frozen inputs, or reproducibility evidence |

In this repository, `tools/agent_harness/cli.py` is the execution wrapper for analysis and synthesis.
Local file imports can still call `data_pipeline.loaders` directly; cache correctness does not depend on the harness.
External orchestrators can run an importer to produce staging first and then call `utils.input_store.publish_input_batch()` to publish the official input database.
The staging database's own token does not mean the official database has been updated; the official database is invalidated only when the publish transaction commits.
The token in `meta` is not a business table to be published.

Writes must respect DuckDB's connection and process locking rules. Research processes holding long-lived read-only connections should close their read sessions first, and orchestrators should wait until the database is writable before importing. The cache protocol is not a cross-process mechanism for forcibly closing connections.
Borrowed connections are not closed, committed, or rolled back by cache components; the caller's transactions remain managed by the caller.
This protocol detects token changes within a single read or stock-pool call and does not replace the frozen-input protocol for an entire study.

## Integrated Write Boundaries

- Market bars, factor CSVs, index constituents, and general auxiliary data imports: share `atomic_import`.
- Raw financial statement imports: update the token at existing commit points.
- Input version migrations, input batch publishing, and trading calendar publishing: share the `write_store` commit path.

Some CLIs execute multiple independent import transactions; the token is updated per successful commit rather than misrepresenting the entire command as a single atomic operation. Partitions that have already committed are not rolled back if a subsequent partition fails.

## Cache Scope

- Market, factor, and general panel caches in `DuckDBAdapter`.
- Stock pool fields, index constituents, and monthly/weekly/specific-date results, including reused manager instances.
- `FactorBase` calculation caches. Return caches also derive identity from actual price contents and the trading calendar.
- Synthesized raw/processed factor caches and preprocessed panel caches.

Disk caches incorporate the token into their identity; stale files immediately stop hitting, while physical reclamation still follows the existing managed cleanup workflow.
Explicitly read-only, hash-verified frozen snapshots are research inputs and are not automatically deleted or version-switched.

## Parquet

Built-in market, factor, and index exports use `.cache-revision.json` at the root directory: it is marked `pending` before export, marked `ready` with the new token upon success, and guarded by a file lock to prevent interleaved writes from multiple publishers in the same directory.
A full export clears old Parquet partitions for the target dataset first so deleted months cannot still be read back; if export fails, the source DuckDB remains intact for re-export.
If export fails, an error is raised and `pending` remains, causing readers to reject half-finished output as valid data; rerun the export after fixing the issue.
DuckDB import and Parquet export are separate operations; failure of the latter does not roll back data already committed by the former.
The dual-source policy also checks Parquet status so an empty database does not fall back to an incomplete export.
External directories without a publish marker remain readable, but cross-call application caching and derived factor disk caching are disabled; no guarantee is made to detect concurrent file edits that bypass the publish protocol.

## Custom Writes and Maintenance

Call `advance_revision(conn)` inside your own write transaction, or reuse `data_pipeline.loaders._transactions.import_transaction(conn)` directly. Do not nest transactions.
After maintenance completes, you can also invalidate explicitly:

```bash
python3 -m utils.data_revision --database ./data/market.duckdb
```

This command only updates the token; it does not delete data or migrate versions automatically. Manual SQL, direct database file replacement, or modifying marked Parquet files without updating the marker are outside the automatic notification contract.
Before such maintenance operations, stop read sessions first, and invalidate or create new readers afterward.
