# Local Trading Calendar

English · [简体中文](TRADING_CALENDAR.md)

## Stage 6.4a: Session-Boundary Contract Rolls

`build-roll-schedule` makes decisions and activates rolls by session label rather than calendar date: decided at `t-1` close, effective at the open of `t`'s first trading segment. Friday's `21:00` night session belongs to the next trading session (typically Monday), so an OI decision at Friday's day close can take effect in Friday night's session; night sessions crossing midnight remain on the same contract.
There is no night session before long holidays; the decision day for the first post-holiday session is the previous trading session in the calendar, and confirmation day counts exclude weekends and market holidays. When the first post-holiday trading segment is a day session, the roll likewise takes effect at that day session's open.
Date arguments for continuous reads select segments by session, while UTC arguments slice by actual Bar start timestamp; neither infers calendar-day ownership or changes existing equity/daily `calendar_hash`. Default minute-bucketing policies are verified separately under 6.4b.

Daily and intraday levels share the PMC calendar core in `utils/session_calendar.py`, pinned to `pandas-market-calendars==5.6.0` layered with versioned `config/markets/_shared/calendar_overrides.yaml`. Trading sessions are never inferred from market observations, price-table dates, or Monday–Friday heuristics. Calendar queries never call JoinQuant or access the network.

## Unified Calendar and Trading Sessions

In Stage 6.3, legacy equity config windows are derived by `utils.time_axis.stock_requirements` from XSHG's full session grid on `2026-01-05`, keeping `1m`/`5m`/`15m` at `240`/`48`/`16`.
This reference day defines only the unit of legacy `min_bars`/`min_days`; domestic futures continue requiring explicit bucketing strategies.

```python
import pandas as pd
from utils.session_calendar import SessionCalendar
from utils.trading_calendar import TradingCalendar

calendar = SessionCalendar('NQ', '2026-01-01', '2026-12-31')
session = calendar.session_at(pd.Timestamp('2026-12-01T23:00Z'))
assert session.session_date == '2026-12-02'
grid = calendar.expected_bar_opens(session, '5min', view='RTH')
daily = TradingCalendar.from_pmc()  # XSHG, 2016-01-04..2026-09-30
```

`NQ`/`ES` default to PMC's `CME Globex Equity` (`CMEGlobex_Equity` is also accepted) with cash benchmark calendar `NYSE`; `CME_Equity` or an overridden `rth_reference_calendar` may also be specified explicitly. Historical halts and early-close definitions may differ across the two CME calendars, and the intersection always obeys the chosen underlying calendar.

ETH uses the instrument's full trading hours minus lunch breaks and trading interruptions declared by PMC. RTH is strictly defined as **ETH ∩ `rth_reference_calendar` regular hours** without hardcoding open/close times. NYSE DST/standard-time shifts, holidays, and `13:00` ET half-days automatically apply to the intersection. CME daily maintenance halts fall in the gap between two trading segments; an evening open on the prior calendar day belongs to the next trading day under the PMC session label. XSHG's morning `09:30–11:30` and afternoon `13:00–15:00` (Asia/Shanghai) are two segments, with ETH equal to RTH.

`session_at` accepts only UTC / `Etc/UTC` tz-aware `datetime` or `Timestamp` objects. It evaluates Bar start time against half-open intervals `[open, close)`, returning `None` when closed. `expected_bar_opens(session_date_or_Session, frequency, view)` returns a strictly increasing UTC `DatetimeIndex`; frequency is parsed by `Frequency`, and bucketing plus short trailing-segment rules are detailed in 6.1 below without requiring segment lengths to divide frequency evenly. The range API `expected_bar_opens_in_range(start_utc, end_utc, frequency, view)` filters start timestamps within `[start, end)` using the same bucketing policy so grids never drift with query start time.

Coverage ranges are declared by trading-day labels; out-of-range queries raise `CalendarCoverageError` from the same source as daily mode. Night sessions prior to the first covered date remain queryable as long as they belong to a covered trading day; evening hours on the final covered date that already belong to the next uncovered trading day raise an error. Other closed timestamps check coverage against exchange-local dates. Non-XSHG calendars must explicitly pass a coverage range, and the caller is responsible for confirming its applicability; PMC rule snapshots are not an independent audit of exchange notices.

The overrides file contains `schema_version` plus `add_sessions`, `remove_sessions`, and `special_sessions` keyed by PMC calendar name. Each entry uses `session_date` and a non-empty `source` verification note; added and special sessions also require explicit UTC `segments`. Special sessions replace all segments on that day, and holiday removals delete the entire day. Overrides apply symmetrically to both instrument and benchmark calendars. Currently `XSHG` matches the verified CSV across all 2,611 days verbatim with all three override arrays empty and the verification source retained in the file. Future discrepancies must be registered entry by entry; unsourced day patching is forbidden.

`calendar_hash` is a pure semantic SHA-256 digest covering calendar/reference config, declared coverage range, timezone, actual UTC segments, the raw byte hash of the overrides file (plus non-default `daily_anchor` / `custom_sessions`), and excludes volatile third-party calendar package versions; it can be passed to `ResultIdentity`. Any change to the overrides file (including source notes) changes this hash; already-constructed objects keep their snapshot and must be reconstructed after file updates.

Daily `TradingCalendar.from_pmc()` uses the same core to supply trading days; explicit `sessions` construction, all public daily methods, and legacy DuckDB load paths remain compatible. The original `fingerprint` formula is preserved, using only `calendar_id`, coverage bounds, and the trading-day list rather than substituting the intraday `calendar_hash`. The default 2,611-day `LOCAL_A_SHARE_XSHG_CROSSCHECKED` snapshot therefore retains bit-identical historical fingerprints. The `table`/`calendar_id` layout of `config/markets/cn_equity/calendar.yaml` is unchanged.

## Storage and Import

`config/markets/cn_equity/calendar.yaml` declares table name and `calendar_id`. The table schema is `calendar_id VARCHAR, date DATE, is_open BOOLEAN` with primary key `(calendar_id, date)`. On import, every calendar day inside the coverage range declared by the verification receipt writes one row, keeping closed days as well.

On read, coverage spans from the earliest to latest existing row for the selected calendar, and interior missing rows raise an error. Readers do not cross-check original receipt boundaries: if leading or trailing rows are deleted, loading may succeed with a narrowed coverage range. Queries beyond the narrowed range still raise rather than treating unknown dates as market holidays. This structural check does not prove original boundary rows are intact.

Cross-check local rebuild results against an external calendar first, save a single-column `date` CSV and verification JSON, and then run:

```bash
python3 -m scripts.import_trading_calendar \
  --database /data/input.duckdb \
  --csv /data/calendar/trading_days.csv \
  --verification /data/calendar/verification.json \
  --receipt /data/calendar/import_receipt.json
```

The verification JSON must include at least `status: "verified"`, `calendar_id`, `start_date`, `end_date`, `trading_days`, `differences: {"local_only": [], "online_only": []}`, and `files: {"trading_days.csv": "<SHA256>"}`. Real imports should retain rebuild data versions, external source URL/commit/hash, and verification method. The tool verifies file integrity and contracts; it does not perform cross-market calendar verification for the user.

Import uses existing input-store staging, transactions, input versions, and head checks. Re-running the same batch is repeatable while preserving old versions. Disjoint coverage ranges cannot be stitched into a single range where intermediate dates appear closed. Extensions must supply a contiguous, verified date range.

New Harness runs freeze the calendar version from the catalog. Legacy frozen configs lacking calendar bindings fail and require regenerating input bindings for new runs; never directly modify old evidence or its hashes.

## Read Contract

```python
from utils.trading_calendar import load_trading_calendar

calendar = load_trading_calendar(duckdb_path="/data/input.duckdb")
calendar.sessions("2025-01-01", "2025-01-31")  # inclusive of start and end dates
calendar.previous_sessions("2025-02-05", 5)   # excludes anchor by default
calendar.next_sessions("2025-01-27", 5)
```

When no existing connection is passed, the function resolves explicit `bindings`, or reads environment bindings when omitted, creating a connection via `connect_input()`. When valid version bindings exist, it strictly reads the bound version without falling back to live head and closes self-created connections on completion or failure.

When an existing DuckDB connection is passed, the function borrows it directly without re-resolving environment bindings or using extra `duckdb_path` or `bindings` arguments. The connection creator is responsible for binding the proper version beforehand, and the caller is responsible for closing it; passing `bindings` alongside an unbound existing connection will not auto-bind a version.

Out-of-bounds queries, insufficient prior/subsequent trading days, empty calendars, and missing calendar-day rows inside the existing coverage range all raise errors. See above for detection boundaries when edge rows are missing.

Parquet-only price reads can explicitly specify an independent calendar database via `calendar_duckdb_path` on `DuckDBAdapter` / `FactorBase`. This parameter supplies no extra price source. Standard DuckDB mode reads the calendar from the same connection by default.

Pure in-memory simulations or unit tests can explicitly construct `TradingCalendar(sessions, coverage_start, coverage_end)`. This indicates a caller-declared calendar and must not treat observed price dates directly as verified trading days. The return calculator accepts `trading_calendar=`, and `Series` returned by `PriceFetcher` carry that snapshot in `attrs`; retain it or pass it explicitly when manually reconstructing `Series`.

## Unified Public Execution Paths

- Dynamic stock pools: month-end and intra-week rebalance dates come from the standalone calendar. Fundamental "most recent available data date" remains a data-availability query rather than the exchange's previous trading day.
- Synthesis: align to exchange trading days before performing `T-1` shifting; calendar failures never fall back to naive per-stock shifting. Processed caches include the calendar fingerprint.
- Prices and returns: extend exact forward trading days; both training and evaluation shift by market session rows. Market-wide missing price dates remain `NaN`, and pre-listing/halted single-stock missingness is never fabricated. Return caches include both calendar and price content fingerprints.
- Local mixed-frequency warm-up, time chunking, and analysis entry points: use the true prior `N` trading days. Minute Bar counts convert to days via ceiling rounding; the market calendar itself does not guarantee every stock has sufficient valid Bars.
- Qlib: calendar files come from the standalone calendar; binary columns reindex along the calendar, writing `float32` start positions and missing values. Format follows [Qlib official dump_bin implementation](https://github.com/microsoft/qlib/blob/main/scripts/dump_bin.py). Legacy binary directories must be regenerated.
- Private VectorBT entry points and local alignment: rebalance/`T-1` use the calendar; missing backtest prices on a full market day raise an error instead of silently shortening the holding period.

## Boundaries

The calendar defines whether the market is open; it does not prove that every stock has complete price data, is tradable, or has complete minute-level sessions. PIT adjustment formulas are unchanged, and the calendar does not perform price imputation.

JoinQuant cloud execution continues following platform data APIs without carrying local DuckDB to the cloud. Calendar-day windows retain calendar-day semantics. The legacy private factor estimation helper `trading_days_to_calendar_days` remains for legacy formulas; public mixed-frequency fetching has switched to `history_start`. Dedicated timelines in standalone historical research scripts were not batch-rewritten; this is neither a rerun of old experiments nor a migration of all research scripts.

`include_anchor` in `previous_sessions` / `next_sessions` accepts only boolean `True` or `False`; strings, numbers, `None`, etc. raise an error, even when the requested count is `0`. Default anchor exclusion and date results for valid calls remain unchanged.

`TradingCalendar.align()` validates the date index and reindexes to it, supporting parseable string dates, Python dates, and `DatetimeIndex`. Existing values are kept and missing market trading days are filled with `NaN` without mutating the caller's object. Duplicate dates, non-trading days, `NaT`, tz-aware dates, and non-midnight dates still raise errors. Empty inputs keep the existing behavior of returning a copy directly.


## Stage 6.1: Time Axis and Domestic Futures

The single frequency parsing entry point is `utils.time_axis.Frequency.parse(value)`. `1m`/`1min`, `5m`/`5min`, `15m`/`15min`, `30m`/`30min`, and `60m`/`60min`/`1h` map to `kind='intraday'` and minute counts; `daily`/`1d` map to `kind='session'`.
`canonical` returns `Nmin`/`1d`, and `joinquant` returns `Nm`/`1d`.
`spelling` classifies `Nm`, `daily`, and **`1h`** as legacy, and `Nmin`/`1d` as canonical.
Invalid inputs keep `raw` with `is_valid=False` without raising inside parsing itself; consumers decide when to reject.

PMC's `open_close_map` defines all internal close/reopen paired boundaries along with an `interruption` column.
`night_close→day_open`, `pause_start→pause_end`, and lunch breaks are deducted from the session.
XSHG, CME, and NYSE session hours remain consistent (`calendar_hash` uses pure semantic hashing without third-party calendar package versions).
Domestic futures ETH includes both night and day sessions, while RTH intersects with the corresponding `*_Day` benchmark calendar;
CFFEX equity index futures and day-only GFEX both have `ETH=RTH`; GFEX uses its own calendar, as no `GFEX_Day` exists.
GFEX product roots `LC`/`PS`/`PT`/`SI` bind to `GFEX_<ROOT>` with RTH benchmark `GFEX`.
Friday night sessions belong to Monday, pre-holiday evenings have no night sessions, and AU/SC night sessions cross midnight to `02:30`;
session dates come from PMC and cannot be replaced by a Bar's calendar date.
Product-root bindings live in `config/markets/cn_futures/calendar.yaml`; missing products or calendars must raise errors.

`BarSchedule(calendar, frequency, view='ETH', bucket_strategy=...)`'s `for_session(date)` returns an ordered DataFrame: `session_id`, `slot` (0-based), `start_utc`, `end_utc`, `available_at_utc`, and `is_partial`. The three timestamp columns are UTC, `available_at` equals the actual bucket end, and half-open intervals represent the bucket's wall-clock envelope without counting breaks as trading time.

- `segment_anchored`: buckets each segment independently from its open, allowing a final short bucket marked `partial`; default for equities.
- `session_clock`: buckets cumulative trading time across intra-session breaks, lunch breaks, or even weekend gaps within the same session. A bucket that fills exactly at a break closes there, and the next bucket starts at reopen.
- `session`: one bucket per session, requiring `daily`/`1d` frequency; daily frequency also unifies to this bucket under the first two strategies.

**All domestic futures frequencies must explicitly specify a strategy**; Stage 6.4b confirmed managing this by project convention (Option A), keeping the error when unspecified and recording the project-wide recommendation in `utils.time_axis`: `RECOMMENDED_DOMESTIC_FUTURES_BUCKET_STRATEGY = 'segment_anchored'` (`recommended_bucket_strategy()`) for callers to pass explicitly.
`expected_bar_opens(..., bucket_strategy=...)` and range entry points delegate to this grid.
`60m` no longer requires segment length divisibility: for instance, `CU 09:00–10:15` splits into `60m+15m` with the latter marked `partial`.
`BarReturnLabeler` and `factor_bridge.session_grid` accept the same strategy names.

`Lookback(sessions=N).to_bars(schedule, end_session=...)` counts backward from and including the anchor's day to accumulate actual slots, raising when calendar coverage is insufficient; `Lookback(bars=N)` returns the specified Bar count. `N` must be a positive integer, and the two forms are mutually exclusive.
For example, `CU` on `2026-01-05` without a night session has 225 Bars and on `01-06` has 465 Bars, totaling 690 Bars across the two sessions.
Stage 6.1 includes no fetching or auto-resampling; Stage 6.2 adds explicit offline building only, as described below.

## Stage 6.4b: Domestic Futures Local Verification and Bucketing Recommendations

Domestic futures `15m`/`60m` Bars are built offline via `build-bars` from the finest local frequency, with bucketing rules governed by project conventions:

- **Recommended strategy `segment_anchored`**: buckets never span intra-session breaks (`10:15`), lunch breaks, or night→day session gaps, preventing market-closed price jumps from merging into one Bar; consistent with equities and easy to reason about `available_at_utc`.
- **Optional strategy `session_clock`**: retained for studies explicitly requiring equal-duration buckets (only the trailing bucket can be short).
- **Third external convention (TQSDK natural clock hours)**: read-only external TQSDK `3600.parquet` slices on natural clock hours (e.g. TA/M day session `09:00/10:00/11:00/13:00/14:00`, where the `13:00` bucket covers only `13:30–14:00`), and is not used as a production bucketing algorithm. Additionally, that TQSDK cache's `3600.parquet` records Friday night sessions under Saturday's calendar `trading_day`, whereas both its `86400.parquet` and local PMC `session_id` use Monday's trading day.

Read-only verification samples on external local storage covered `2025-04-02 .. 2025-05-09` (24 sessions per product, covering pre-Qingming/Labor Day no-night sessions, post-holiday day-only sessions, 3 Friday night→Monday transitions, AU/SC crossing midnight to `02:30`, and `M`/`TA` roll dates):
- JoinQuant `1m` (`*9999` continuous, `CU/AU/M/TA/IF/SC`): verified `datetime` is `Asia/Shanghai` **Bar end time** (0 off-grid after subtracting 1 minute and converting to UTC); 144/144 session 1m counts match `expected_bar_opens` exactly; 32/32 weekend/pre-holiday/cross-midnight attribution cases pass; `build-bars` smoke runs for both `segment_anchored` and `session_clock` achieved `1.0` completeness across 48/48 cases with all `bar_quality` equal to `complete`.
- TQSDK `TA`/`M` cross-check: on 45/45 non-roll days, `1d` built from `1m` matched TQSDK `86400.parquet` 100% identically on `high/low/close/volume/open_interest` (TQSDK lacks a `money` column so it was skipped; `TA` had only a 2–12 RMB call-auction convention difference on `open` across 16 days, while `M` matched active contract `DCE.m2509` across all fields); `CU/AU/IF/SC` had no second data source and underwent only the self-consistency checks above.
- **Alignment boundary**: if domestic futures signals are later deployed to JoinQuant or aligned with JoinQuant backtests, external Bar conventions must be verified separately via `quantation-alignment`.

## Stage 6.2: Offline Slot Mapping

For each instrument and session, `build-bars` generates source and target `BarSchedule`s from the same calendar, verifies that target starts and ends fall on source boundaries, and delegates slot mapping to DuckDB SQL aggregation.
Breaks contribute no source slots; `session_clock` buckets may span breaks, but may never split a source bucket.
A bucket shorter than nominal duration at the end of a segment is a valid calendar-defined bucket; data completeness is judged against actual expected source slots.
Domestic futures import, cumulative-volume conversion, availability checks, building, and auditing all accept an explicit `bucket_strategy`.
The calendar supplies only expected slots and never fabricates missing sessions or prices from observed data.
