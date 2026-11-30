# Public Market Databases

English · [简体中文](PUBLIC_MARKET_DATABASES.md)

Each of the three databases holds an S7 profile, with paths bound by `db_id` under `QUANT_DATA_BINDINGS.market_dbs`.
This snapshot set is used for statistical inference studies. Dataset schemas are defined in [`config/market_databases/`](../config/market_databases/kf_us_portfolios_v1.yaml), and reproducible DuckDB snapshots can be rebuilt locally using the separate extractor commands in [Download, Freezing, and Rebuilding](#download-freezing-and-rebuilding) (per-run version identifiers, `raw/sha256.json`, and `import_report.json` are written to your local working directory; `reports/` is only a local runtime output directory and is not committed to the public repository).

| `db_id` | Source and Sample | Frequency | Trading Calendar |
| --- | --- | --- | --- |
| `kf_us_portfolios_v1` | Kenneth French 49-industry value-weighted and equal-weighted portfolios plus 4 FF3 series, starting 1963-07-01 | `1d` | PMC `XNYS`, US/Eastern |
| `crypto_binance_spot_v1` | Binance Vision 10 USDT spot pairs: 2024-11 to 2026-10 for BTC/ETH, 2026-10 for the remaining pairs | `1min`, derived `1d` | Continuous 24h sessions starting UTC 00:00 |
| `cn_index_akshare_v1` | Sina broad-based price indexes and Shenwan 2021 Level-1 industry price indexes, from each launch date through 2026-10-31 | `1d` | PMC `XSHG`, Asia/Shanghai |

## Sources and Terms of Use

- The two daily French archives come from the Kenneth R. French Data Library. Raw files retain Fama and French copyright notices, and the public download page does not list a general open license. Store snapshots for research use and cite dataset, CRSP version, and download date. [Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/Ken.french/data_library.html)
- Binance Vision monthly packages are publicly downloadable with matching `.CHECKSUM` files provided by the publisher. Raw and derived data are subject to the Binance Vision Dataset Terms. [Format and Verification Notes](https://github.com/binance/binance-public-data/blob/master/README.md) [Dataset Terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md)
- AKShare library code is MIT-licensed. AKShare states its API data is for academic research; Sina and Shenwan quotes follow their respective source terms. Snapshots store raw tables returned by AKShare along with the actual library version; broad-based indexes use `stock_zh_index_daily`, and industry catalogs and quotes use `index_realtime_sw` and `index_hist_sw`. [AKShare License](https://github.com/akfamily/akshare/blob/main/LICENSE) [Data Usage Notice](https://github.com/akfamily/akshare/blob/main/docs/special.md) [Index APIs](https://github.com/akfamily/akshare/blob/main/docs/data/index/index.md)

## Download, Freezing, and Rebuilding

Run from the repository root. Each source uses a separate, writable working directory with at most one process per working directory at a time.
Existing snapshots are verified against `raw/sha256.json`, which records per-file source, UTC download date, and SHA-256.
Incomplete downloads can be retried in the same directory. Keep raw files and manifests together long-term. To rebuild with the same dependency version, copy the complete `raw/` directory to a new working directory and run the same command. Upstream providers may revise or withdraw data, so re-downloading over the network produces a new snapshot. When an update is truly needed, use a new working directory and record the new version.

```bash
root=work
python3 -m data_pipeline.extractors.public_markets.french \
  --work-dir "$root/french" --db "$root/french/market.duckdb"
python3 -m data_pipeline.extractors.public_markets.binance \
  --work-dir "$root/binance" --db "$root/binance/market.duckdb"
python3 -m data_pipeline.extractors.public_markets.akshare_indices \
  --work-dir "$root/akshare" --db "$root/akshare/market.duckdb"
```

`--prepare-only` fetches the snapshot first, generates UTC Bar CSVs and instrument JSON under `normalized/`, and writes a preflight report.
The import scripts dry-run and create the new database via the Harness, check the profile hash, and run `import-bars --bars --metadata` along with its `--dry-run` for each batch. Binance daily Bars are derived via `build-bars --source 1min --targets 1d`. After a batch commits, retrying the same snapshot resumes from the imported version and row counts already in the database. S7 has no Harness command for creating views, so the scripts create read-only column projections `public_bars_1d` or `public_bars_1min` in self-managed databases. Next, `market-db show` is invoked by `db_id`, the database's `profile_hash` is compared against YAML, and all corresponding Slots are opened. Step evidence is saved in `harness/`, with the summary in `import_report.json`.

In a new research session, add these mappings to the existing `market_dbs` object. When using relative paths, run from the repository root.

```bash
QUANT_DATA_BINDINGS='{"market_dbs":{"kf_us_portfolios_v1":"work/french/market.duckdb","crypto_binance_spot_v1":"work/binance/market.duckdb","cn_index_akshare_v1":"work/akshare/market.duckdb"}}' python3 -m tools.agent_harness.cli market-db show --market-db kf_us_portfolios_v1
```

YAML files in the repository are path-independent Slot declarations, where `bar_feed.options.data_version` defaults to the configuration generation.
Each import writes `slots/*.json` containing the raw input version and pointing to a read view carrying `database_snapshot_id`.
This identifier derives from the raw input version and the instruments, UTC timestamps, OHLCV values, and completeness flags actually ingested per frequency, and is recorded in `import_report.json`.
Research commands should pass this snapshot config to `--slot-config` together with `--market-db`.
Sample and full databases from the same raw version have distinct content identifiers; cross-binding fails because the corresponding view is missing.
The script drops published research views before initiating write imports or daily derivation, while read-only dry-runs and skipped already-committed batches keep existing views intact.
If writing or publishing is interrupted, research reads halt. On retry, resume from already-committed physical Bars and use the newly generated Slot after publishing finishes.
Regenerating Slots in the same database removes stale versioned views, including older views named solely by raw input version. Always use the latest generated Slot for that database.

## Series Definitions and Gaps

### French

Daily percentages in the source files are divided by 100 and compounded as `∏(1+r)` starting from index level `1`.
`-99.99` and `-999` are read as missing, omitting that day's Bar. The next observation continues from the last known index level, applying only that day's daily return. All four OHLC fields store the same index close, and volume is set to zero.
The Slot is declared close-to-close with `require_complete_bars` so evaluation does not treat returns across gaps as continuous complete intervals.
`Mkt-RF` is market excess return, `SMB` and `HML` are long-short factor returns, and `RF` is the daily risk-free rate.
All four index levels are simply encodings of the original series.

| Source Column | Instrument ID |
| --- | --- |
| Industry columns, e.g. `Agric` | `AGRIC_VW.KFDL`, `AGRIC_EW.KFDL`; other columns likewise use uppercase name plus weight suffix |
| `Mkt-RF` | `MKT_RF.KFDL` |
| `SMB` | `SMB.KFDL` |
| `HML` | `HML.KFDL` |
| `RF` | `RF.KFDL` |

Each Bar's `data_version` also encodes the download date and full SHA-256 of its source ZIP archive.

### Binance

Originally, retaining all data from each pair's first complete month was considered. At roughly 36 million minutes times 220 bytes per row, normalized CSVs alone exceeded 5 GB, so the task window was shortened. BTC and ETH keep 24 consecutive months, while BNB, XRP, SOL, ADA, DOGE, LINK, LTC, and AVAX keep the latest complete month `2026-10`. Reserve 1,200 bytes per row for ZIPs, CSVs, DuckDB, and temporary import space, and check budget before running.

Each K-line timestamp distinguishes milliseconds vs. microseconds by digit count. Provider downtime or missing minutes remain missing, and aggregation timezone is pinned to UTC.
The S7 profile currency field is restricted to three uppercase letters: this database uses internal code `XUT` for USDT, while Slot instrument currencies keep `USDT`.
Daily Bars in the database use the day's first open, high, low, last close, and sum of minute volumes. S7 retains `is_complete` on the physical daily table. Research views return complete days only, while the physical table and reconciliation report preserve incomplete days. Official `1d` packages are used only to cross-check complete days in `2026-10`, with missing and incomplete days listed separately in the report.

### AKShare

Both Shenwan catalogs and historical responses use numeric codes such as `801010`. The repository assigns `801010.SW` with provider venue `SW`.
Sina broad-based indexes use `.XSHG` or `.XSHE` suffixes. Industry coverage is fixed to the 31 Level-1 industries of the 2021 classification, starting `2021-12-13`.
Broad-based indexes start from their launch dates; pre-launch backfilled provider records remain in raw snapshots and do not enter canonical Bars.
[SSE Index Launch Date](https://www.sse.com.cn/aboutus/publication/factbook/documents/c/10170564/files/300a2dcef0f0452794683bd1bfbf65b0.pdf) [CSI 300](https://www.szse.cn/aboutus/trends/news/t20110119_517266.html) [ChiNext Index](https://www.szse.cn/disclosure/notice/general/t20100531_500454.html) [CSI Size Index Dates](https://github.com/akfamily/akshare/blob/main/docs/data/index/index.md)

The calendar uses the repository's pinned PMC `XSHG`. The import report records per-instrument differences between raw history span and post-launch `XSHG` span.
Trading days present in the calendar but absent from prices remain gaps. If post-launch dates exist in the source but not in `XSHG`, import pauses and lists those dates.
