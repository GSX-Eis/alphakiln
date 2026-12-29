# CN Equity 20-Year Gap-Fill Contract (Phase 0 Frozen Specification)

> **Status**: Frozen Phase 0 Contract (`NERE-3649` / Parent `NERE-3292`)  
> **Scope**: Option A (Single DuckDB, 4 Schemas: `main`, `flow`, `corp`, `alt`), **30 canonical physical tables** (Tier 1–4 + precomputed JoinQuant `factor_data`).  
> **Explicitly Excluded**: `style_factor_exposure` (not ingested), external regulatory/announcement compliance table `alt.event_compliance_and_discipline` (deferred to a separate backlog issue).  
> **Data Paths**: All local paths are parameterized as `<TARGET_DUCKDB>`, `<LEGACY_DUCKDB>`, and `<STAGING_DIR>`.

---

## 1. Architecture, Schema Layout, and Hard Invariants

### 1.1 Option A Physical Storage Layout (Single DuckDB, Multi-Schema)

`<TARGET_DUCKDB>` (`cn_equity_jq_20y_v1`) already holds **15 finalized core tables** in `main` (verified read-only) plus `main.market_db_profile`, `main.ref_trading_calendar` (3-column legacy shape), and `meta.*` audit tables. Gap-fill expands the same database across four namespaces without duplicating tables or creating strategy-specific mirrors:

| Schema | Role | New / Upgraded Tables | Count |
| --- | --- | --- | :-: |
| `main` | Core prices/fundamentals (15 protected) + Tier 1 base reference & universe filters | `ref_security_master`, `ref_trading_calendar` (lossless 3→6 col upgrade), `equity_st_status_1d`, `equity_industry_membership_1d` | 4 |
| `flow` | Tier 2 capital flow, margin, northbound, and billboard structure | `equity_money_flow_1d`, `equity_margin_trading_1d`, `equity_northbound_holding_1d`, `event_billboard_daily` | 4 |
| `corp` | Tier 3 corporate actions, shareholders, and mutual fund holdings/shares | `corporate_dividend_events`, `corporate_capital_change_events`, `corporate_rights_issue_events`, `corporate_unlock_events`, `corporate_pledge_events`, `corporate_freeze_events`, `shareholder_count_events`, `shareholder_top10_events`, `shareholder_change_events`, `fund_holding_events`, `fund_share_1d` | 11 |
| `alt` | Tier 4 analyst consensus/reports, governance/events, macro, derivatives + Tier 5 precomputed JQ factors | `equity_analyst_consensus_1d`, `event_analyst_reports`, `event_earnings_forecast`, `event_audit_opinion`, `event_management_appointment`, `event_employee_info`, `event_restructuring`, `macro_indicator_events`, `derivatives_index_futures_1d`, `derivatives_option_daily_1d`, `equity_jq_factor_data_1d` | 11 |
| **Total** | **Canonical Gap-Fill Tables** | | **30** |

### 1.2 Protected 15 Core Tables (Read-Only Write Lock)

Any gap-fill loader MUST reject writes (`DROP` / `TRUNCATE` / `DELETE` / `INSERT` / `UPDATE`) targeting the 15 finalized core tables declared in `slots/cn_equity_bars/native_schema.py::CORE_TABLES`:
- `main.market_bars_{5min,15min,30min,60min,1d,1w}` (6)
- `main.equity_adjustment_factors_1d`, `main.equity_daily_limits_and_halt`, `main.equity_valuation_1d` (3)
- `main.fundamental_{balance,income,cashflow,indicator}_events` (4)
- `main.index_bars_1d`, `main.index_constituents_daily` (2)

### 1.3 Cross-Cutting Design & Quantitative Invariants

1. **Canonical Identifiers**:
   - Equities: `instrument_id VARCHAR NOT NULL` (`^\d{6}\.(XSHG|XSHE|XBEJ)$`, normalized from JoinQuant `code` / `sec_code` / 6-digit `symbol`).
   - Funds: `fund_code VARCHAR NOT NULL`; Macro: `indicator_id VARCHAR NOT NULL`; Derivatives: `contract_id VARCHAR NOT NULL`.
2. **Daily Cross-Section Sort & Zone-Map Pruning**:
   - Primary key `(instrument_id, trade_date)` (or `(fund_code, trade_date)` / `(contract_id, trade_date)`), physically inserted sorted by `(trade_date, <entity_id>)` for DuckDB Zone Map pruning.
3. **Bitemporal PIT Visibility (`I1` Prefix Invariance)**:
   - Every event table MUST enforce `pub_date DATE NOT NULL` (plus optional `announced_at_utc TIMESTAMPTZ` when source carries sub-day precision) as the sole causal visibility clock.
   - Multi-version revisions for the same `(instrument_id, report_date/event_date)` coexist via `(source_record_id, pub_date)` without overwriting history.
   - Sentinel dates (`pub_date < DATE '1990-01-01'`, e.g., `1900-01-01` observed in `finance.STK_EMPLOYEE_INFO`) and `NULL` `pub_date` rows MUST be quarantined/rejected fail-closed prior to ingestion.
4. **Calendar Continuity (`I2` Calendar Consistency)**:
   - `main.ref_trading_calendar` covers every natural calendar day in `[2005-01-01, 2026-12-31+]` with zero gaps and strict monotonicity `prev_trade_date < trade_date < next_trade_date` (NULL allowed at endpoints).
5. **Lineage & Idempotency**:
   - Every table (except 6-column `main.ref_trading_calendar` aligned with `tools/factor_audit/native_capability.yaml`) carries `source VARCHAR NOT NULL` and `data_version VARCHAR NOT NULL`.
   - All chunk loads register in `meta.imported_chunks`; replaying an identical chunk yields `inserted_rows == 0`, while SHA-256 drift fails closed.

---

## 2. Empirical JoinQuant Research API Truth Probe (2026-12-29)

All probes were executed read-only in a single JoinQuant Research kernel over `DIRECT` egress, within the `<= 4` remote-file limit, followed by full remote cleanup (`0` task files and `0` running kernels remaining).

### 2.1 Global ORM & API Findings

- **Namespace Row Caps**: All four ORM namespaces (`finance`, `macro`, `opt`, `jy`) expose `_Database__result_rows_limit = 5000`. Live `limit(15000)` queries against `finance.*`, `macro.*`, and `opt.*` silently truncate at **5,000 rows**.
- **Non-Monotonic PK Warning**: In `finance.STK_HOLDER_NUM`, `finance.STK_SHAREHOLDER_FLOATING_TOP10`, `finance.STK_MANAGEMENT_INFO`, `finance.STK_EMPLOYEE_INFO`, and `finance.FUND_PORTFOLIO_STOCK`, `id` is **not** monotonic with `pub_date`. Extractors MUST paginate with `WHERE <date_col> BETWEEN :start AND :end AND id > :last_id ORDER BY id ASC LIMIT 5000` (never assume `id` order equals date order).
- **Function APIs Without 5,000-Row Cap**:
  - `get_money_flow`: returned `8,493` rows (`500 stocks × 17d`) in `0.84s`; earliest data **`2010-01-04`** (2007–2009 return `0` rows). Do **NOT** use `finance.STK_MONEY_FLOW` (only starts `2017-12-21`).
  - `get_mtss`: returned `11,383` rows (`1,000 stocks × 17d`) in `0.73s`; earliest data **`2010-03-31`** (A-share margin launch).
  - `get_billboard_list(stock_list=None, ...)`: returned `44,904` rows (`2026 Q1`) in `6.13s`; earliest data **`2005-01-04`**. Preferred over `finance.STK_ABNORMAL` (capped at 5,000 rows/call).
  - `get_extras('is_st', ...)`: returned `5 × 5,223` matrix in `0.25s`; 100% non-null `bool` from `2005-01-04`.
  - `get_industry(active_stocks, date=...)`: `0.11s–0.59s` per full cross-section; 100% coverage from `2005-01-04`.
- **Live Upstream Outage Finding (`jy` Namespace)**:
  - During the 2026-12-29 probe, JoinQuant's `jy` (Juyuan) MySQL backend returned `OperationalError(2006, errno 110 ETIMEDOUT)`.
  - Catalog audit of `finance` (`109` tables), `macro` (`117` tables), and `opt` (`7` tables) confirmed:
    - **26 / 30 tables** are 100% served by native `jqdata` / `finance` / `macro` / `opt` / `jqfactor` APIs with live verified data through `2026-12`. Specifically, derivatives (`alt.derivatives_index_futures_1d`, `alt.derivatives_option_daily_1d`) switch cleanly from legacy `jy` to native `get_price(futures)` and `opt.OPT_DAILY_PRICE` + `opt.OPT_CONTRACT_INFO`.
    - **4 / 30 tables** have no native `finance`/`macro`/`opt` equivalent and strictly require `jy`: `corp.corporate_rights_issue_events` (`jy.LC_ASharePlacement`), `alt.equity_analyst_consensus_1d` (`jy` consensus table), `alt.event_analyst_reports` (`jy.C_RR_ProfitForecast` + `jy.C_RR_GoalPriceRate`), and `alt.event_restructuring` (`jy.LC_PurchaseAndSale` + `jy.LC_Merger` + `jy.LC_AnnouncementInfo`).
  - **Contractual Mitigation**: Stage 2/3 decouples these 4 tables into gated sub-batches (`Tier 3B`, `Tier 4B`) guarded by a 1-row `jy` connectivity pre-flight check, using conservative cursor pagination (`ID > :last_id ORDER BY ID ASC LIMIT 3000`), so upstream `jy` outages never block the 26 native tables.

### 2.2 Critical Granularity Change Points & Anomalies Verified Live

1. **Shenwan Industry Version Switch (`sw_version` in `main.equity_industry_membership_1d`)**:
   - `2005-01-04 .. 2014-02-20`: **23** distinct `sw_l1` codes (`sw_version = 'sw_2008'`).
   - **`2014-02-21` .. `2021-12-10`**: **28** distinct `sw_l1` codes (`sw_version = 'sw_2014'`; `801020` 采掘 present, `801950` absent).
   - **`2021-12-13` (Monday) onward**: **31** distinct `sw_l1` codes (`sw_version = 'sw_2021'`; e.g., `601088.XSHG` switches `801020 -> 801950`, `601857.XSHG` switches `801020 -> 801960`).
   - **Rule**: Derive `sw_version` deterministically by `trade_date` (`< 2014-02-21` → `'sw_2008'`, `2014-02-21..2021-12-10` → `'sw_2014'`, `>= 2021-12-13` → `'sw_2021'`) and assert cross-section distinct `sw_l1_code` count matches (`<=23`, `<=28`, `<=31`).
2. **Northbound Holding Granularity Switch (`disclosure_freq` in `flow.equity_northbound_holding_1d`)**:
   - Upstream: `finance.STK_HK_HOLD_INFO` (`2017-03-17 .. 2026-12-28`; `finance.STK_HK_HOLD_INFO2` froze on `2022-12-22` and MUST NOT be used).
   - Filter strictly `link_id IN (310001, 310002)` (`310001` = SH Northbound, `310002` = SZ Northbound; excludes `310005` Southbound).
   - Observed disclosure schedule for `600519.XSHG` and `000001.XSHE`: daily through `2024-08-16` (`3,337` rows on `2024-08-16`), one transition snapshot on `2024-08-17`, then strictly quarter-end dates (`2024-09-30`, `2024-12-31`, `2025-03-31`, `2025-06-30`, `2025-09-30`, `2025-12-31`, `2026-03-31`, `2026-06-30`, `2026-09-30`, `3,952` rows on `2026-09-30`).
   - **Rule**: `trade_date <= DATE '2024-08-17'` → `disclosure_freq = 'daily'`; `trade_date > DATE '2024-08-17'` → `disclosure_freq = 'quarterly'`. **Forward-filling quarterly snapshots onto non-disclosure trading days is strictly forbidden.**
3. **PIT `pub_date` Anomalies & Normalization**:
   - `finance.STK_XR_XD`: Ex-dividend column is named `a_xr_date` (mapped to `ex_dividend_date`). `board_plan_pub_date` null rate = `0.0%` (recent 1,000 & early 300), `shareholders_plan_pub_date` null = `84.2%`, `implementation_pub_date` null = `72.8%`, all-null = `0.0%`. Lifecycle stages emit separate PIT rows or canonical `pub_date` = stage publication date (`board_plan_pub_date` / `shareholders_plan_pub_date` / `implementation_pub_date` / `bonus_cancel_pub_date`), never using future `implementation_pub_date` before it occurs.
   - `finance.STK_HOLDER_NUM`: Recent null rate = `0.0%`, early (pre-2007) `pub_date` null rate = **`9.0%`**. Rows with `pub_date IS NULL` MUST be dropped/quarantined at extract time (never imputed from `end_date`).
   - `finance.STK_EMPLOYEE_INFO`: Contains **2** historical rows with sentinel `pub_date < DATE '1990-01-01'` (`1900-01-01`). Extractor MUST quarantine `pub_date < DATE '1990-01-01'`.
   - `finance.STK_LIMITED_SHARES_LIST` vs `STK_LIMITED_SHARES_UNLIMIT` vs `STK_LOCK_SHARES`: `STK_LIMITED_SHARES_LIST` (`2008-12-31..2026-12-30`, `pub_date` null = `0.0%`) carries both `expected_unlimited_*` and `actual_unlimited_*` columns and is the primary PIT source; `STK_LIMITED_SHARES_UNLIMIT` (`2007-09-12..2026-12-29`, `pub_date` null = `0.0%`) provides supplementary `actual_trade_number`. `STK_LOCK_SHARES` / `get_locked_shares` has no `pub_date` and MUST NOT be mixed into PIT unlock events.
   - `finance.FUND_PORTFOLIO_STOCK`: `symbol` is a bare 6-digit string (`002128`, `300750`, `600919`, plus non-A-share HK/US codes for QDII/HK-connect funds). Extractor MUST map A-share 6-digit codes via `main.ref_security_master` (`6* -> .XSHG`, `0*/3* -> .XSHE`, `4*/8*/92* -> .XBEJ`) and retain non-A-share holdings with explicit raw ticker or filter to A-share universe per `is_a_share` flag.
   - `opt.OPT_DAILY_PRICE` / `opt.OPT_CONTRACT_INFO`: Unfiltered single-day query (`2026-12-14`) hits the 5,000-row cap because it includes commodity options (`XDCE`, `GFEX`, `XSGE`, `XZCE`, `XINE`). Filtering `exchange_code IN ('XSHG', 'XSHE', 'CCFX')` returns `2,196` equity/index option rows (`XSHG: 772`, `CCFX: 764`, `XSHE: 660`) cleanly below the 5,000-row cap.
   - `macro.*` Monthly Indicators: `MAC_CPI_MONTH`, `MAC_MONEY_SUPPLY_MONTH`, `MAC_FIXED_INVESTMENT`, `MAC_INDUSTRY_ESTATE_INVEST_MONTH`, and `MAC_SOCIAL_SCALE_FINANCE_MONTH` carry `stat_month` (`YYYY-MM`) without a native `pub_date` column. Extractor MUST resolve `pub_date` by matching `macro.MAC_STATS_REPORT_CALENDAR` (`3,027` rows, `2007-01-09..2026-12-31`, includes `09:30:00` timestamp → `announced_at_utc`) and fall back conservatively to `last_day_of(stat_month) + INTERVAL 20 DAYS` (`pub_date_source = 'conservative_lag_20d'`) when unmatched.

### 2.3 Per-Table Live Probe Truth Matrix (All 30 Tables)

| # | Target Table | Verified JQ API / Table | Live Status | Earliest Date | Latest Date | Row Cap / Call | Pagination Cursor | PIT `pub_date` Null Rate (Recent / Early) |
| :-: | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `main.ref_security_master` | `get_all_securities(['stock'], date=None)` | LIVE OK | `1990-12-01` (`start_date`) | `2026-12-25` (5,546 rows, 321 delisted) | Uncapped | Single call | N/A (dim; `delist_date` sentinel `>=2100` → `NULL`) |
| 2 | `main.ref_trading_calendar` | `get_all_trade_days()` | LIVE OK | `2005-01-04` | `2028-12-28` (5,829 open days) | Uncapped | Single call | N/A (calendar dim) |
| 3 | `main.equity_st_status_1d` | `get_extras('is_st', ...)` | LIVE OK | `2005-01-04` | `2026-12-29` | Uncapped | Year × active stocks | N/A (daily `trade_date`, 0% null) |
| 4 | `main.equity_industry_membership_1d` | `get_industry(stocks, date=d)` | LIVE OK | `2005-01-04` | `2026-12-29` | 1 date/call | Trade-day loop (active stocks) | N/A (daily; SW switches `2014-02-21`, `2021-12-13`) |
| 5 | `flow.equity_money_flow_1d` | `get_money_flow(...)` | LIVE OK | `2010-01-04` | `2026-12-29` | Uncapped (8,493 tested) | Quarter × 500-stock batch | N/A (daily `trade_date`) |
| 6 | `flow.equity_margin_trading_1d` | `get_mtss(...)` | LIVE OK | `2010-03-31` | `2026-12-28` | Uncapped (11,383 tested) | Quarter × 1,000-stock batch | N/A (daily `trade_date`) |
| 7 | `flow.equity_northbound_holding_1d` | `finance.STK_HK_HOLD_INFO` (`link_id IN (310001,310002)`) | LIVE OK | `2017-03-17` | `2026-12-28` | **5,000** | `(day window, id > last_id)` | N/A (`day`; daily `<=2024-08-17`, quarterly `>=2024-09-30`) |
| 8 | `flow.event_billboard_daily` | `get_billboard_list(None, start, end)` | LIVE OK | `2005-01-04` | `2026-12-29` | Uncapped (44,904 tested) | Monthly / quarterly date window | N/A (EOD `trade_date`) |
| 9 | `corp.corporate_dividend_events` | `finance.STK_XR_XD` | LIVE OK | `1990-12-31` | `2026-12-30` | **5,000** | `(board_plan_pub_date window, id > last_id)` | `board_plan_pub_date`: `0.0% / 0.0%` |
| 10 | `corp.corporate_capital_change_events` | `finance.STK_CAPITAL_CHANGE` | LIVE OK | `1992-02-28` | `2026-12-30` | **5,000** | `(pub_date window, id > last_id)` | `pub_date`: `0.0% / 0.0%` |
| 11 | `corp.corporate_rights_issue_events` | `jy.LC_ASharePlacement` | **JY DOWN (2006/110)** | `2016-01-16` (legacy ref) | `2021-04-30` (legacy ref) | **5,000** (use 3,000) | `(InitialInfoPublDate window, ID > last_id)` | `InitialInfoPublDate` (verify on `jy` recovery) |
| 12 | `corp.corporate_unlock_events` | `finance.STK_LIMITED_SHARES_LIST` (+ `STK_LIMITED_SHARES_UNLIMIT`) | LIVE OK | `2007-09-12` (`UNLIMIT`) / `2008-12-31` (`LIST`) | `2026-12-30` | **5,000** | `(pub_date window, id > last_id)` | `pub_date`: `0.0% / 0.0%` |
| 13 | `corp.corporate_pledge_events` | `finance.STK_SHARES_PLEDGE` | LIVE OK | `2000-06-23` | `2026-12-29` | **5,000** | `(pub_date window, id > last_id)` | `pub_date`: `0.0% / 0.0%` |
| 14 | `corp.corporate_freeze_events` | `finance.STK_SHARES_FROZEN` | LIVE OK | `1998-07-16` | `2026-12-29` | **5,000** | `(pub_date window, id > last_id)` | `pub_date`: `0.0% / 0.0%` |
| 15 | `corp.shareholder_count_events` | `finance.STK_HOLDER_NUM` | LIVE OK | `2001-04-14` | `2026-12-24` | **5,000** | `(pub_date window, id > last_id)` | `pub_date`: `0.0% / 9.0%` (quarantine NULLs) |
| 16 | `corp.shareholder_top10_events` | `finance.STK_SHAREHOLDER_TOP10` + `STK_SHAREHOLDER_FLOATING_TOP10` | LIVE OK | `1998-02-21` / `2005-04-27` | `2026-12-30` | **5,000** | `(pub_date window, id > last_id)` per scope | `pub_date`: `0.0% / 0.0%` (both tables) |
| 17 | `corp.shareholder_change_events` | `finance.STK_SHAREHOLDERS_SHARE_CHANGE` | LIVE OK | `2009-09-05` | `2026-12-29` | **5,000** | `(pub_date window, id > last_id)` | `pub_date`: `0.0% / 0.0%` |
| 18 | `corp.fund_holding_events` | `finance.FUND_PORTFOLIO_STOCK` | LIVE OK | `2005-01-20` | `2026-10-27` | **5,000** | `(pub_date window, id > last_id)` | `pub_date`: `0.0% / 0.0%` (`symbol` bare 6-digit) |
| 19 | `corp.fund_share_1d` | `finance.FUND_SHARE_DAILY` | LIVE OK | `2007-08-20` | `2026-12-28` | **5,000** | `(date window, id > last_id)` | N/A (`date`, `0.0%` null) |
| 20 | `alt.equity_analyst_consensus_1d` | `jy` consensus table (`C_RR_*`) | **JY DOWN (2006/110)** | `2016-01-01` (legacy ref; check pre-2016 on recovery) | `2026-09-30` (legacy ref) | **5,000** (use 3,000) | `(asof_date window, ID > last_id)` | N/A (`asof_date` + `report_writing_date`) |
| 21 | `alt.event_analyst_reports` | `jy.C_RR_ProfitForecast` + `jy.C_RR_GoalPriceRate` | **JY DOWN (2006/110)** | `2016-01-04` (legacy ref) | `2026-09-30` (legacy ref) | **5,000** (use 3,000) | `(ReleaseTime/WritingDate window, ID > last_id)` | `ReleaseTime` → `announced_at_utc` + `pub_date` |
| 22 | `alt.event_earnings_forecast` | `finance.STK_FIN_FORCAST` | LIVE OK | `2001-06-20` | `2026-10-30` | **5,000** | `(pub_date window, id > last_id)` | `pub_date`: `0.0% / 0.0%` |
| 23 | `alt.event_audit_opinion` | `finance.STK_AUDIT_OPINION` | LIVE OK | `1992-03-08` | `2026-12-16` | **5,000** | `(pub_date window, id > last_id)` | `pub_date`: `0.0% / 0.0%` |
| 24 | `alt.event_management_appointment` | `finance.STK_MANAGEMENT_INFO` | LIVE OK | `2005-09-16` | `2026-12-29` | **5,000** | `(pub_date window, id > last_id)` | `pub_date`: `0.0% / 0.0%` |
| 25 | `alt.event_employee_info` | `finance.STK_EMPLOYEE_INFO` | LIVE OK | `2006-06-23` | `2026-11-27` | **5,000** | `(pub_date window, id > last_id)` | `pub_date`: `0.0% / 0.0%` (2 rows `1900-01-01` quarantined) |
| 26 | `alt.event_restructuring` | `jy.LC_PurchaseAndSale` + `jy.LC_Merger` + `jy.LC_AnnouncementInfo` | **JY DOWN (2006/110)** | `2016-01-04` (legacy ref) | `2025-07-24` (legacy ref) | **5,000** (use 3,000) | `(InitialInfoPublDate/InfoPublDate window, ID > last_id)` | `InitialInfoPublDate` / `InfoPublDate` |
| 27 | `alt.macro_indicator_events` | `macro.MAC_{LEND_RATE,STATS_REPORT_CALENDAR,CPI_MONTH,MONEY_SUPPLY_MONTH,FIXED_INVESTMENT,INDUSTRY_ESTATE_INVEST_MONTH,SOCIAL_SCALE_FINANCE_MONTH}` | LIVE OK | `1986-01-01` (lend) / `2007-01-09` (cal) | `2026-12-31` | **5,000** (5 monthly tables `<700` rows each) | `(day/stat_month window, id > last_id)` | `MAC_LEND_RATE`: `day` `0%`; monthly paired w/ `MAC_STATS_REPORT_CALENDAR` or +20d lag |
| 28 | `alt.derivatives_index_futures_1d` | `get_all_securities(['futures'])` + `get_price(..., fields=[..., 'open_interest'])` (CFFEX `IF/IH/IC/IM`) | LIVE OK | `2010-04-16` (`IF` launch; `561` contracts) | `2026-12-31` | Uncapped | Contract-year batch | N/A (daily `trade_date`, native JQ replaces `jy.SIF_*`) |
| 29 | `alt.derivatives_option_daily_1d` | `opt.OPT_DAILY_PRICE` + `opt.OPT_CONTRACT_INFO` (`exchange_code IN ('XSHG','XSHE','CCFX')`) | LIVE OK | `2015-02-09` (50ETF option launch) | `2026-12-29` | **5,000** | `(date window, exchange_code IN ..., id > last_id)` | N/A (daily `date` `0%` null; native `opt.*` replaces `jy.Opt_*`) |
| 30 | `alt.equity_jq_factor_data_1d` | `jqfactor.get_all_factors()` + `get_factor_values()` (56 canonical factors) | LIVE OK | `2007-01-04` (`54/56` in 2007; `56/56` from 2010) | `2026-12-14+` | Uncapped (500×5d×56 in 4.27s) | Month × 500-stock batch × 56 factors | N/A (daily `trade_date`) |

---

## 3. Target Database Read-Only Audit & Upgrade Compatibility

### 3.1 Existing `<TARGET_DUCKDB>` Snapshot (Read-Only Verified)

- `main.ref_trading_calendar`: `7,302` rows covering `2007-01-04 .. 2026-12-31` (`4,860` open sessions, `0` missing natural dates, `calendar_id = 'XSHG'`). Exact 3-column schema: `(calendar_id VARCHAR NOT NULL, trade_date DATE NOT NULL, is_open BOOLEAN NOT NULL)` with `PRIMARY KEY (trade_date)`. Overlap with `<LEGACY_DUCKDB>.main.trading_calendar` (`2016-01-04 .. 2026-09-30`, `3,923` days): **0 mismatches**.
- `main.market_db_profile`: singleton row (`db_id = 'cn_equity_jq_20y_v1'`, `calendar_id = 'XSHG'`, `calendar_coverage = '2007-01-04..2026-12-31'`, `profile_hash = '984830104f004cfb3b13116b4b3e4f545bb89a26a3d99711fa67b6e95fc0b69b'`).
- `meta.imported_chunks`: `2,923` existing rows; schema `(dataset VARCHAR NOT NULL, chunk_id VARCHAR NOT NULL, sha256 VARCHAR NOT NULL, row_count BIGINT NOT NULL, repair_input_sha256 VARCHAR)` with `PRIMARY KEY (dataset, chunk_id)`. Existing `dataset` values use bare names for the 15 core tables (e.g., `equity_valuation_1d`, `market_bars_5min`) and `repair_input_sha256 = ''` for non-repaired datasets.
- `meta.dataset_meta`: `2` existing rows (`equity_adjustment_factors_1d`, `market_bars_5min`); schema `(dataset VARCHAR NOT NULL PRIMARY KEY, reference_date DATE, open_repair_mode VARCHAR, open_repair_version VARCHAR)`.

### 3.2 `main.ref_trading_calendar` Lossless 3-Col → 6-Col Upgrade Contract

Because DuckDB cannot alter `PRIMARY KEY (trade_date)` to `PRIMARY KEY (calendar_id, trade_date)` in place via `ALTER TABLE ADD COLUMN`, the loader (`NERE-3651`) MUST execute an atomic transactional swap:

1. **Pre-Validation (Fail-Closed)**:
   - Read all existing `(calendar_id, trade_date, is_open)` rows from `main.ref_trading_calendar`.
   - Incoming dataset (`2005-01-01 .. 2026-12-31+`, sourced from `get_all_trade_days()`) MUST:
     - Cover every natural calendar day in `[min_date, max_date]` with **0 missing days** (satisfies `slots/cn_equity_bars/calendar.py::load_cn_equity_calendar`);
     - Satisfy `prev_trade_date < trade_date < next_trade_date` for all rows (NULL allowed only on earliest/latest boundary when no prior/next open session exists);
     - Match `is_open` **100% bit-for-bit** on every overlapping `(calendar_id, trade_date)` with the existing 7,302-row table (any flip raises `ValueError` and aborts before DDL!).
2. **Atomic Swap Inside Single Transaction**:
   ```sql
   CREATE TABLE main._ref_trading_calendar_new (
       calendar_id VARCHAR NOT NULL,
       trade_date DATE NOT NULL,
       is_open BOOLEAN NOT NULL,
       prev_trade_date DATE,
       next_trade_date DATE,
       source VARCHAR NOT NULL,
       PRIMARY KEY (calendar_id, trade_date)
   );
   INSERT INTO main._ref_trading_calendar_new
   SELECT calendar_id, trade_date, is_open, prev_trade_date, next_trade_date, source
   FROM incoming_calendar
   ORDER BY calendar_id, trade_date;
   DROP TABLE main.ref_trading_calendar;
   ALTER TABLE main._ref_trading_calendar_new RENAME TO ref_trading_calendar;
   ```
3. **Contract & Profile Alignment**:
   - Column list `[calendar_id, trade_date, is_open, prev_trade_date, next_trade_date, source]` matches `tools/factor_audit/native_capability.yaml` 100%.
   - `slots/cn_equity_bars/calendar.py` reads `trade_date`, `is_open`, `calendar_id` and validates contiguous calendar coverage — passes with zero code changes.
   - `main.market_db_profile` keeps `calendar_coverage = '2007-01-04..2026-12-31'` (which reflects 5m/1d bar coverage and preserves `profile_hash`); do **not** mutate `main.market_db_profile` during gap-fill unless an explicit profile-versioning issue approves recomputing `profile_hash`.

### 3.3 `meta.imported_chunks` & `meta.dataset_meta` Compatibility Contract

- **`meta.imported_chunks`**:
  - Zero schema alterations required.
  - Aligned with `data_pipeline/loaders/cn_equity_gapfill_specs.py` (`NERE-3651`): Tier 1 `main` datasets register with bare `dataset` keys (`ref_security_master`, `ref_trading_calendar`, `equity_st_status_1d`, `equity_industry_membership_1d`, non-overlapping with the 15 finalized core tables), and Tier 2–5 non-`main` tables register with `<schema>.<table>` (e.g., `flow.equity_money_flow_1d`, `corp.fund_holding_events`, `alt.equity_jq_factor_data_1d`), guaranteeing zero key collision with existing rows in `meta.imported_chunks`.
  - `repair_input_sha256` stores `''` (empty string, matching existing non-repaired core tables).
  - Idempotency: `(dataset, chunk_id)` present with equal `sha256` → skip (`inserted_rows == 0`); present with different `sha256` → fail-closed `ValueError`.
- **`meta.dataset_meta`**:
  - Zero schema alterations required.
  - Optional `INSERT OR REPLACE` per gap-fill dataset recording `dataset = '<schema>.<table>'`, `reference_date = <snapshot_cutoff_date>`, `open_repair_mode = NULL`, `open_repair_version = NULL`.

---

## 4. Final Frozen DDL Specification (All 30 Tables)

> **Conventions**:
> - Common lineage columns `source VARCHAR NOT NULL, data_version VARCHAR NOT NULL` are included in all tables except `main.ref_trading_calendar` (6 columns per `native_capability.yaml`).
> - `Sort Key` = physical `ORDER BY` during `INSERT` to optimize DuckDB Zone Maps.
> - `PIT Key` = causal visibility truncation column (`N/A` for reference dims; `trade_date` for EOD cross-sections; `pub_date` for event streams).

### 4.1 Tier 1 — `main` Schema (4 Tables)

| Table | Exact Columns & DuckDB Types | Primary Key | Sort Key | PIT Key | Pagination Cursor |
| --- | --- | --- | --- | --- | --- |
| `main.ref_security_master` | `instrument_id VARCHAR NOT NULL`, `display_name VARCHAR`, `short_name VARCHAR`, `list_date DATE NOT NULL`, `delist_date DATE` (`NULL` when active; JQ `>=2100-01-01` → `NULL`), `exchange VARCHAR NOT NULL` (`XSHG`/`XSHE`/`XBEJ`), `board VARCHAR NOT NULL` (`main_sh`/`star`/`main_sz`/`chinext`/`bse`), `security_type VARCHAR NOT NULL` (`stock`), `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id)` | `(instrument_id)` | `list_date` (`delist_date` internal survival only per `I1`) | Single call |
| `main.ref_trading_calendar` | `calendar_id VARCHAR NOT NULL`, `trade_date DATE NOT NULL`, `is_open BOOLEAN NOT NULL`, `prev_trade_date DATE`, `next_trade_date DATE`, `source VARCHAR NOT NULL` | `(calendar_id, trade_date)` | `(calendar_id, trade_date)` | N/A | Single call (`get_all_trade_days()`) |
| `main.equity_st_status_1d` | `instrument_id VARCHAR NOT NULL`, `trade_date DATE NOT NULL`, `is_st BOOLEAN NOT NULL`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, trade_date)` | `(trade_date, instrument_id)` | `trade_date` (open-visible) | Year × active stock list |
| `main.equity_industry_membership_1d` | `instrument_id VARCHAR NOT NULL`, `trade_date DATE NOT NULL`, `sw_l1_code VARCHAR`, `sw_l1_name VARCHAR`, `sw_l2_code VARCHAR`, `sw_l2_name VARCHAR`, `zjw_code VARCHAR`, `zjw_name VARCHAR`, `sw_version VARCHAR NOT NULL` (`sw_2008`/`sw_2014`/`sw_2021`), `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, trade_date)` | `(trade_date, instrument_id)` | `trade_date` (open-visible) | Trade-day loop (active stocks) |

### 4.2 Tier 2 — `flow` Schema (4 Tables)

| Table | Exact Columns & DuckDB Types | Primary Key | Sort Key | PIT Key | Pagination Cursor |
| --- | --- | --- | --- | --- | --- |
| `flow.equity_money_flow_1d` | `instrument_id VARCHAR NOT NULL`, `trade_date DATE NOT NULL`, `change_pct DOUBLE`, `net_amount_main DOUBLE`, `net_pct_main DOUBLE`, `net_amount_xl DOUBLE`, `net_pct_xl DOUBLE`, `net_amount_l DOUBLE`, `net_pct_l DOUBLE`, `net_amount_m DOUBLE`, `net_pct_m DOUBLE`, `net_amount_s DOUBLE`, `net_pct_s DOUBLE`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, trade_date)` | `(trade_date, instrument_id)` | `trade_date` (EOD) | Quarter × 500 stocks |
| `flow.equity_margin_trading_1d` | `instrument_id VARCHAR NOT NULL`, `trade_date DATE NOT NULL`, `fin_value DOUBLE`, `fin_buy_value DOUBLE`, `fin_refund_value DOUBLE`, `sec_value DOUBLE`, `sec_sell_value DOUBLE`, `sec_refund_value DOUBLE`, `fin_sec_value DOUBLE`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, trade_date)` | `(trade_date, instrument_id)` | `trade_date` (EOD / T+1 pre-open) | Quarter × 1,000 stocks |
| `flow.equity_northbound_holding_1d` | `instrument_id VARCHAR NOT NULL`, `trade_date DATE NOT NULL`, `link_id INTEGER NOT NULL` (`310001`/`310002`), `share_number DOUBLE`, `share_ratio DOUBLE`, `market_cap DOUBLE`, `change_shares DOUBLE`, `change_ratio DOUBLE`, `disclosure_freq VARCHAR NOT NULL` (`daily` if `<=2024-08-17` else `quarterly`), `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, trade_date)` | `(trade_date, instrument_id)` | `trade_date` (post-close / quarter-end) | `(day window, id > last_id)` LIMIT 5000 |
| `flow.event_billboard_daily` | `trade_date DATE NOT NULL`, `instrument_id VARCHAR NOT NULL`, `abnormal_code VARCHAR NOT NULL`, `direction VARCHAR NOT NULL`, `rank INTEGER NOT NULL`, `sales_depart_name VARCHAR NOT NULL`, `abnormal_name VARCHAR`, `buy_value DOUBLE`, `buy_rate DOUBLE`, `sell_value DOUBLE`, `sell_rate DOUBLE`, `total_value DOUBLE`, `net_value DOUBLE`, `amount DOUBLE`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(trade_date, instrument_id, abnormal_code, direction, rank, sales_depart_name)` | `(trade_date, instrument_id)` | `trade_date` (EOD) | Monthly/quarterly `get_billboard_list(None, ...)` |

### 4.3 Tier 3 — `corp` Schema (11 Tables)

| Table | Exact Columns & DuckDB Types | Primary Key | Sort Key | PIT Key | Pagination Cursor |
| --- | --- | --- | --- | --- | --- |
| `corp.corporate_dividend_events` | `instrument_id VARCHAR NOT NULL`, `source_record_id BIGINT NOT NULL`, `pub_date DATE NOT NULL` (lifecycle node pub date), `lifecycle_stage VARCHAR NOT NULL` (`board_plan`/`shareholders_plan`/`implementation`/`cancel`), `report_date DATE`, `bonus_type VARCHAR`, `plan_progress_code VARCHAR`, `plan_progress VARCHAR`, `cash_dividend_per_10 DOUBLE` (`bonus_ratio_rmb`), `bonus_share_per_10 DOUBLE` (`dividend_ratio`), `transfer_share_per_10 DOUBLE` (`transfer_ratio`), `bonus_amount_rmb DOUBLE`, `board_plan_pub_date DATE`, `shareholders_plan_pub_date DATE`, `implementation_pub_date DATE`, `bonus_cancel_pub_date DATE`, `registration_date DATE` (`a_registration_date`), `ex_dividend_date DATE` (`a_xr_date`), `bonus_date DATE` (`a_bonus_date`), `extra_json VARCHAR`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, source_record_id, pub_date, lifecycle_stage)` | `(pub_date, instrument_id)` | `pub_date` | `(board_plan_pub_date window, id > last_id)` LIMIT 5000 |
| `corp.corporate_capital_change_events` | `instrument_id VARCHAR NOT NULL`, `source_record_id BIGINT NOT NULL`, `pub_date DATE NOT NULL`, `change_date DATE`, `change_reason_id VARCHAR`, `change_reason VARCHAR`, `share_total DOUBLE`, `share_non_trade DOUBLE`, `share_limited DOUBLE`, `share_trade DOUBLE` (`share_trade_total`), `share_rmb DOUBLE`, `share_b DOUBLE`, `share_h DOUBLE`, `share_management DOUBLE`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, source_record_id, pub_date)` | `(pub_date, instrument_id)` | `pub_date` | `(pub_date window, id > last_id)` LIMIT 5000 |
| `corp.corporate_rights_issue_events` | `instrument_id VARCHAR NOT NULL`, `source_record_id BIGINT NOT NULL`, `pub_date DATE NOT NULL` (`InitialInfoPublDate`), `plan_year DATE`, `advance_date DATE`, `shareholder_meeting_pub_date DATE`, `decision_pub_date DATE`, `prospectus_pub_date DATE`, `planned_ratio DOUBLE`, `actual_ratio DOUBLE`, `price DOUBLE`, `base_shares DOUBLE`, `planned_volume DOUBLE`, `actual_volume DOUBLE`, `proceeds DOUBLE`, `right_registration_date DATE`, `ex_right_date DATE`, `pay_start_date DATE`, `pay_end_date DATE`, `list_date DATE`, `event_procedure_code VARCHAR`, `extra_json VARCHAR`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, source_record_id, pub_date)` | `(pub_date, instrument_id)` | `pub_date` | `(InitialInfoPublDate window, ID > last_id)` LIMIT 3000 (`jy`) |
| `corp.corporate_unlock_events` | `instrument_id VARCHAR NOT NULL`, `source_record_id BIGINT NOT NULL`, `pub_date DATE NOT NULL`, `record_kind VARCHAR NOT NULL` (`list`/`unlimit`), `shareholder_name VARCHAR`, `expected_unlock_date DATE`, `expected_num DOUBLE`, `expected_ratio DOUBLE`, `actual_unlock_date DATE`, `actual_num DOUBLE`, `actual_ratio DOUBLE`, `actual_trade_num DOUBLE`, `limited_reason_id VARCHAR`, `limited_reason VARCHAR`, `trade_condition VARCHAR`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, source_record_id, pub_date, record_kind)` | `(pub_date, instrument_id)` | `pub_date` | `(pub_date window, id > last_id)` LIMIT 5000 |
| `corp.corporate_pledge_events` | `instrument_id VARCHAR NOT NULL`, `source_record_id BIGINT NOT NULL`, `pub_date DATE NOT NULL`, `pledgor VARCHAR`, `pledgee VARCHAR`, `pledge_item VARCHAR`, `pledge_nature VARCHAR`, `pledge_number DOUBLE`, `pledge_total_ratio DOUBLE`, `start_date DATE`, `end_date DATE`, `unpledged_date DATE`, `unpledged_number DOUBLE`, `is_buy_back VARCHAR`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, source_record_id, pub_date)` | `(pub_date, instrument_id)` | `pub_date` | `(pub_date window, id > last_id)` LIMIT 5000 |
| `corp.corporate_freeze_events` | `instrument_id VARCHAR NOT NULL`, `source_record_id BIGINT NOT NULL`, `pub_date DATE NOT NULL`, `frozen_person VARCHAR`, `frozen_reason VARCHAR`, `frozen_share_nature VARCHAR`, `frozen_number DOUBLE`, `frozen_total_ratio DOUBLE`, `freeze_applicant VARCHAR`, `freeze_executor VARCHAR`, `start_date DATE`, `end_date DATE`, `unfrozen_date DATE`, `unfrozen_number DOUBLE`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, source_record_id, pub_date)` | `(pub_date, instrument_id)` | `pub_date` | `(pub_date window, id > last_id)` LIMIT 5000 |
| `corp.shareholder_count_events` | `instrument_id VARCHAR NOT NULL`, `source_record_id BIGINT NOT NULL`, `pub_date DATE NOT NULL`, `end_date DATE`, `share_holders DOUBLE`, `a_share_holders DOUBLE`, `b_share_holders DOUBLE`, `h_share_holders DOUBLE`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, source_record_id, pub_date)` | `(pub_date, instrument_id)` | `pub_date` | `(pub_date window, id > last_id)` LIMIT 5000 |
| `corp.shareholder_top10_events` | `instrument_id VARCHAR NOT NULL`, `source_record_id BIGINT NOT NULL`, `pub_date DATE NOT NULL`, `holder_scope VARCHAR NOT NULL` (`total`/`floating`), `holder_rank INTEGER NOT NULL`, `end_date DATE`, `change_reason_id VARCHAR`, `change_reason VARCHAR`, `shareholder_name VARCHAR`, `shareholder_class_id INTEGER`, `shareholder_class VARCHAR`, `share_number DOUBLE`, `share_ratio DOUBLE`, `sharesnature VARCHAR`, `share_pledge DOUBLE`, `share_freeze DOUBLE`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, source_record_id, pub_date, holder_scope, holder_rank)` | `(pub_date, instrument_id, holder_scope)` | `pub_date` | `(pub_date window, id > last_id)` LIMIT 5000 per scope |
| `corp.shareholder_change_events` | `instrument_id VARCHAR NOT NULL`, `source_record_id BIGINT NOT NULL`, `pub_date DATE NOT NULL`, `end_date DATE`, `change_type INTEGER` (`type`), `shareholder_name VARCHAR`, `change_number DOUBLE`, `change_ratio DOUBLE`, `price_ceiling DOUBLE`, `after_change_ratio DOUBLE`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, source_record_id, pub_date)` | `(pub_date, instrument_id)` | `pub_date` | `(pub_date window, id > last_id)` LIMIT 5000 |
| `corp.fund_holding_events` | `fund_code VARCHAR NOT NULL`, `instrument_id VARCHAR NOT NULL` (normalized from 6-digit `symbol`), `raw_symbol VARCHAR NOT NULL`, `is_a_share BOOLEAN NOT NULL`, `source_record_id BIGINT NOT NULL`, `report_end_date DATE NOT NULL` (`period_end`), `pub_date DATE NOT NULL`, `report_type_id INTEGER NOT NULL`, `report_type VARCHAR`, `rank INTEGER`, `shares DOUBLE`, `market_cap DOUBLE`, `proportion DOUBLE`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(fund_code, instrument_id, report_end_date, pub_date, report_type_id, source_record_id)` | `(pub_date, instrument_id, fund_code)` | `pub_date` | `(pub_date window, id > last_id)` LIMIT 5000 |
| `corp.fund_share_1d` | `fund_code VARCHAR NOT NULL`, `trade_date DATE NOT NULL`, `fund_name VARCHAR`, `exchange_code VARCHAR`, `shares DOUBLE`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(fund_code, trade_date)` | `(trade_date, fund_code)` | `trade_date` | `(date window, id > last_id)` LIMIT 5000 |

### 4.4 Tier 4 & Tier 5 — `alt` Schema (11 Tables)

| Table | Exact Columns & DuckDB Types | Primary Key | Sort Key | PIT Key | Pagination Cursor |
| --- | --- | --- | --- | --- | --- |
| `alt.equity_analyst_consensus_1d` | `instrument_id VARCHAR NOT NULL`, `asof_date DATE NOT NULL`, `forecast_year_level VARCHAR NOT NULL` (`t+0`/`t+1`/`t+2`...), `source_record_id BIGINT NOT NULL`, `report_writing_date DATE`, `forecast_year DATE`, `eps_avg DOUBLE`, `eps_median DOUBLE`, `eps_min DOUBLE`, `eps_max DOUBLE`, `eps_sd DOUBLE`, `eps_inst_count DOUBLE`, `np_avg DOUBLE`, `np_median DOUBLE`, `np_min DOUBLE`, `np_max DOUBLE`, `np_sd DOUBLE`, `np_inst_count DOUBLE`, `roe_avg DOUBLE`, `roe_median DOUBLE`, `roe_sd DOUBLE`, `roe_inst_count DOUBLE`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, asof_date, forecast_year_level)` | `(asof_date, instrument_id)` | `asof_date` | `(asof_date window, ID > last_id)` LIMIT 3000 (`jy`) |
| `alt.event_analyst_reports` | `instrument_id VARCHAR NOT NULL`, `source_table VARCHAR NOT NULL` (`jy.C_RR_ProfitForecast`/`jy.C_RR_GoalPriceRate`), `source_record_id BIGINT NOT NULL`, `pub_date DATE NOT NULL`, `announced_at_utc TIMESTAMPTZ`, `writing_date DATE`, `forecast_year INTEGER`, `org_code VARCHAR`, `org_name VARCHAR`, `title VARCHAR`, `eps DOUBLE`, `bps DOUBLE`, `ocfps DOUBLE`, `net_profit DOUBLE`, `p_net_profit DOUBLE`, `roe DOUBLE`, `roa DOUBLE`, `pe DOUBLE`, `pb DOUBLE`, `ps DOUBLE`, `yoy_np DOUBLE`, `yoy_op_income DOUBLE`, `target_price DOUBLE`, `rating_code VARCHAR`, `rating_name VARCHAR`, `extra_json VARCHAR`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, source_table, source_record_id, pub_date)` | `(pub_date, instrument_id)` | `pub_date` (`announced_at_utc` if present) | `(ReleaseTime/WritingDate window, ID > last_id)` LIMIT 3000 (`jy`) |
| `alt.event_earnings_forecast` | `instrument_id VARCHAR NOT NULL`, `source_record_id BIGINT NOT NULL`, `pub_date DATE NOT NULL`, `report_date DATE` (`end_date`), `report_type_id INTEGER`, `report_type VARCHAR`, `forecast_type_id INTEGER` (`type_id`), `forecast_type VARCHAR` (`type`), `profit_min DOUBLE`, `profit_max DOUBLE`, `profit_last DOUBLE`, `change_min DOUBLE` (`profit_ratio_min`), `change_max DOUBLE` (`profit_ratio_max`), `content VARCHAR`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, source_record_id, pub_date)` | `(pub_date, instrument_id)` | `pub_date` | `(pub_date window, id > last_id)` LIMIT 5000 |
| `alt.event_audit_opinion` | `instrument_id VARCHAR NOT NULL`, `source_record_id BIGINT NOT NULL`, `pub_date DATE NOT NULL`, `report_date DATE` (`end_date`), `report_type INTEGER`, `opinion_type_id INTEGER`, `opinion_type VARCHAR`, `accounting_firm VARCHAR`, `accountant VARCHAR`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, source_record_id, pub_date)` | `(pub_date, instrument_id)` | `pub_date` | `(pub_date window, id > last_id)` LIMIT 5000 |
| `alt.event_management_appointment` | `instrument_id VARCHAR NOT NULL`, `source_record_id BIGINT NOT NULL`, `pub_date DATE NOT NULL`, `person_id VARCHAR`, `person_name VARCHAR` (`name`), `title_class_id VARCHAR`, `title_class VARCHAR`, `title VARCHAR`, `start_date DATE`, `leave_date DATE`, `leave_reason VARCHAR`, `on_job VARCHAR`, `extra_json VARCHAR`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, source_record_id, pub_date)` | `(pub_date, instrument_id)` | `pub_date` | `(pub_date window, id > last_id)` LIMIT 5000 |
| `alt.event_employee_info` | `instrument_id VARCHAR NOT NULL`, `source_record_id BIGINT NOT NULL`, `pub_date DATE NOT NULL`, `end_date DATE`, `employee DOUBLE`, `retirement DOUBLE`, `graduate_rate DOUBLE`, `college_rate DOUBLE`, `middle_rate DOUBLE`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, source_record_id, pub_date)` | `(pub_date, instrument_id)` | `pub_date` (quarantine `<1990-01-01`) | `(pub_date window, id > last_id)` LIMIT 5000 |
| `alt.event_restructuring` | `instrument_id VARCHAR NOT NULL`, `source_table VARCHAR NOT NULL` (`jy.LC_PurchaseAndSale`/`jy.LC_Merger`/`jy.LC_AnnouncementInfo`), `source_record_id BIGINT NOT NULL`, `pub_date DATE NOT NULL`, `event_date DATE`, `event_type VARCHAR`, `title VARCHAR`, `initial_amount DOUBLE`, `final_amount DOUBLE`, `extra_json VARCHAR`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, source_table, source_record_id, pub_date)` | `(pub_date, instrument_id)` | `pub_date` | `(pub_date window, ID > last_id)` LIMIT 3000 (`jy`) |
| `alt.macro_indicator_events` | `indicator_id VARCHAR NOT NULL` (`macro.MAC_*` + metric key), `source_table VARCHAR NOT NULL`, `source_record_id BIGINT NOT NULL`, `pub_date DATE NOT NULL`, `announced_at_utc TIMESTAMPTZ`, `pub_date_source VARCHAR NOT NULL` (`native_day`/`calendar`/`conservative_lag_20d`), `event_date DATE NOT NULL`, `area_code VARCHAR`, `term_id VARCHAR`, `currency_id VARCHAR`, `value DOUBLE`, `yoy DOUBLE`, `mom DOUBLE`, `extra_json VARCHAR`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(source_table, source_record_id, indicator_id, pub_date)` | `(pub_date, indicator_id)` | `pub_date` | `(day/stat_month window, id > last_id)` LIMIT 5000 |
| `alt.derivatives_index_futures_1d` | `contract_id VARCHAR NOT NULL` (e.g., `IF2606.CCFX`, `IF9999.CCFX`), `trade_date DATE NOT NULL`, `product_root VARCHAR NOT NULL` (`IF`/`IH`/`IC`/`IM`), `exchange_code VARCHAR NOT NULL` (`CCFX`), `is_continuous BOOLEAN NOT NULL`, `open DOUBLE`, `high DOUBLE`, `low DOUBLE`, `close DOUBLE`, `volume DOUBLE`, `money DOUBLE`, `open_interest DOUBLE`, `list_date DATE`, `expire_date DATE`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(contract_id, trade_date)` | `(trade_date, contract_id)` | `trade_date` | Contract-year batch via `get_price` |
| `alt.derivatives_option_daily_1d` | `contract_id VARCHAR NOT NULL` (`opt.code`), `trade_date DATE NOT NULL`, `exchange_code VARCHAR NOT NULL` (`XSHG`/`XSHE`/`CCFX`), `underlying_symbol VARCHAR`, `contract_type VARCHAR` (`CO`/`PO`), `exercise_price DOUBLE`, `contract_unit DOUBLE`, `list_date DATE`, `expire_date DATE`, `pre_settle DOUBLE`, `pre_close DOUBLE`, `open DOUBLE`, `high DOUBLE`, `low DOUBLE`, `close DOUBLE`, `settle_price DOUBLE`, `volume DOUBLE`, `money DOUBLE`, `open_interest DOUBLE` (`position`), `is_adjust INTEGER`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(contract_id, trade_date)` | `(trade_date, contract_id)` | `trade_date` | `(date window, exchange_code IN ('XSHG','XSHE','CCFX'), id > last_id)` LIMIT 5000 |
| `alt.equity_jq_factor_data_1d` | `instrument_id VARCHAR NOT NULL`, `trade_date DATE NOT NULL`, **56 canonical `DOUBLE` JoinQuant factor columns** (enumerated in Section 5.1), `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, trade_date)` | `(trade_date, instrument_id)` | `trade_date` (EOD) | Month × 500 stocks × 56 factors |

---

## 5. Legacy `factor_data` 100-Column Audit & `alt.equity_jq_factor_data_1d` Mapping

Read-only audit of `<LEGACY_DUCKDB>.main.factor_data` (`8,351,994` rows, `2016-01-04 .. 2026-09-30`, `102` columns = `stock_code`, `date` + `100` feature columns) cross-referenced live against `jqfactor.get_all_factors()` (`260` catalog factors) reveals:

### 5.1 56 Authentic JoinQuant Precomputed Factors (Frozen into `alt.equity_jq_factor_data_1d`)

All **56** columns below match `jqfactor.get_all_factors()` **1-to-1 by exact name** (0 deprecated, 0 renamed, 0 case-insensitive mismatches). Live `get_factor_values()` verification confirms **54/56** populated in `2007-06` (`roic_ttm` and `margin_stability` are all-NaN in 2007 due to multi-year warmup and populate by `2010`) and **56/56** live populated across `2010`, `2016`, and `2026`.

| # | Column Name (`DOUBLE`) | JQ Category | 2007-06 | 2010+ | # | Column Name (`DOUBLE`) | JQ Category | 2007-06 | 2010+ |
| :-: | --- | --- | :-: | :-: | :-: | --- | --- | :-: | :-: |
| 1 | `ACCA` | quality | OK | OK | 29 | `net_operate_cash_flow_per_share` | pershare | OK | OK |
| 2 | `DEGM` | quality | OK | OK | 30 | `net_operate_cash_flow_to_asset` | quality | OK | OK |
| 3 | `DSRI` | quality | OK | OK | 31 | `net_operate_cash_flow_to_total_liability` | quality | OK | OK |
| 4 | `GMI` | quality | OK | OK | 32 | `net_operate_cash_flow_ttm` | basics | OK | OK |
| 5 | `LVGI` | quality | OK | OK | 33 | `net_operate_cashflow_growth_rate` | growth | OK | OK |
| 6 | `MAC120` | technical | OK | OK | 34 | `net_operating_cash_flow_coverage` | quality | OK | OK |
| 7 | `OperatingCycle` | quality | OK | OK | 35 | `net_profit_growth_rate` | growth | OK | OK |
| 8 | `PEG` | growth | OK | OK | 36 | `net_profit_ratio` | quality | OK | OK |
| 9 | `SGI` | quality | OK | OK | 37 | `net_profit_to_total_operate_revenue_ttm` | quality | OK | OK |
| 10 | `VOL10` | emotion | OK | OK | 38 | `np_parent_company_owners_growth_rate` | growth | OK | OK |
| 11 | `book_to_price_ratio` | style | OK | OK | 39 | `operating_profit_growth_rate` | quality | OK | OK |
| 12 | `cash_earnings_to_price_ratio` | style | OK | OK | 40 | `operating_profit_to_operating_revenue` | quality | OK | OK |
| 13 | `cash_flow_to_price_ratio` | basics | OK | OK | 41 | `operating_revenue_growth_rate` | growth | OK | OK |
| 14 | `cash_rate_of_sales` | quality | OK | OK | 42 | `operating_revenue_per_share_ttm` | pershare | OK | OK |
| 15 | `cfo_to_ev` | quality | OK | OK | 43 | `predicted_earnings_to_price_ratio` | style | OK | OK |
| 16 | `cube_of_size` | style | OK | OK | 44 | `quick_ratio` | quality | OK | OK |
| 17 | `current_ratio` | quality | OK | OK | 45 | `roa_ttm` | quality | OK | OK |
| 18 | `debt_to_asset_ratio` | quality | OK | OK | 46 | `roe_ttm` | quality | OK | OK |
| 19 | `earnings_to_price_ratio` | style | OK | OK | 47 | `roic_ttm` | quality | Warmup NaN | OK |
| 20 | `earnings_yield` | style | OK | OK | 48 | `sales_to_price_ratio` | basics | OK | OK |
| 21 | `eps_ttm` | pershare | OK | OK | 49 | `sharpe_ratio_120` | risk | OK | OK |
| 22 | `equity_to_asset_ratio` | quality | OK | OK | 50 | `sharpe_ratio_20` | risk | OK | OK |
| 23 | `financing_cash_growth_rate` | growth | OK | OK | 51 | `sharpe_ratio_60` | risk | OK | OK |
| 24 | `fixed_asset_ratio` | quality | OK | OK | 52 | `total_asset_growth_rate` | growth | OK | OK |
| 25 | `goods_service_cash_to_operating_revenue_ttm` | quality | OK | OK | 53 | `total_asset_turnover_rate` | quality | OK | OK |
| 26 | `gross_income_ratio` | quality | OK | OK | 54 | `total_profit_growth_rate` | growth | OK | OK |
| 27 | `margin_stability` | quality | Warmup NaN | OK | 55 | `natural_log_of_market_cap` | style | OK | OK |
| 28 | `net_asset_per_share` | pershare | OK | OK | 56 | `net_asset_growth_rate` | growth | OK | OK |

- **Batching Rule**: All 56 factors can be requested in **one factor list** (no split needed); live probe of `500 stocks × 5 trade days × 56 factors` completed in `4.27s`. Production extraction uses `500 stocks × 1 month (~21 trade days) × 56 factors` (~`10,500` rows × `56` cols ≈ `4.7 MB` in-memory float64), well within the JoinQuant Research ~1.0 GB RAM envelope.

### 5.2 44 Non-`jqfactor` Legacy Columns (Eliminated — Single Source of Truth Mapping)

Per NERE-3292 Section 1.1 (no shadow copies), these 44 legacy merge-artifact columns are **NOT** duplicated into `alt.equity_jq_factor_data_1d`:

| Category | Count | Legacy Columns | Canonical Target in `<TARGET_DUCKDB>` |
| --- | :-: | --- | --- |
| Valuation (`val_*`) | 6 | `val_market_cap`, `val_pb_ratio`, `val_pcf_ratio`, `val_pe_ratio`, `val_ps_ratio`, `val_turnover_ratio` | `main.equity_valuation_1d` (existing finalized core table) |
| Legacy `valuation_*` financial merges | 16 | `valuation_cash_equivalent_increase`, `valuation_gross_profit_margin`, `valuation_net_invest_cash_flow`, `valuation_net_operate_cash_flow`, `valuation_net_profit`, `valuation_net_profit_margin`, `valuation_np_parent_company_owners`, `valuation_operating_profit`, `valuation_operating_revenue`, `valuation_roa`, `valuation_roe`, `valuation_total_assets`, `valuation_total_current_assets`, `valuation_total_current_liability`, `valuation_total_liability`, `valuation_total_profit` | `main.fundamental_{balance,income,cashflow,indicator}_events` |
| Legacy `balance_*` / `cashflow_*` / `income_*` / `indicator_*` | 16 | `balance_{total_assets,total_current_assets,total_current_liability,total_liability}` (4), `cashflow_{cash_equivalent_increase,net_invest_cash_flow,net_operate_cash_flow}` (3), `income_{net_profit,net_profit_margin,np_parent_company_owners,operating_profit,operating_revenue,total_profit}` (6), `indicator_{gross_profit_margin,roa,roe}` (3) | `main.fundamental_{balance,income,cashflow,indicator}_events` |
| Universe flags | 2 | `is_st`, `is_new_stock` | `main.equity_st_status_1d` (`is_st`) & `main.ref_security_master` (`list_date` → `is_new_stock`) |
| Duplicate merge keys | 4 | `code`, `val_code.1`, `valuation_code.1`, `fin_code.1` | Dropped (legacy pandas merge suffix garbage) |

*(Exact accounting: `56` JQ factors + `6` `val_*` + `16` `valuation_*` + `16` statement/indicator cols + `2` flags + `4` merge keys = `100` legacy feature columns.)*

---

## 6. Chunking Strategy, Quota/Duration/Disk Budget & Batch Pull Order

### 6.1 Recommended Batch Execution Order

1. **Batch 1 — Tier 1 (`main`, 4 tables)**: Unblocks immediate native `cn_equity_bars` switchover (`list_date`, calendar, ST filter, SW industry neutralization).
2. **Batch 2 — Tier 2 (`flow`, 4 tables)**: Capital flow, margin, northbound, billboard.
3. **Batch 3 — Tier 3A (`corp` native `finance.*`, 10 tables)**: Corporate actions, shareholders, mutual funds (excludes `jy`-gated rights issue).
4. **Batch 4 — Tier 4A (`alt` native `finance`/`macro`/`opt`/`futures`, 7 tables)**: Earnings forecast, audit opinion, management, employee, macro, index futures, equity/index options.
5. **Batch 5 — Tier 5 (`alt.equity_jq_factor_data_1d`, 1 table)**: 56 precomputed JQ factors (`2007-01-04..2026-12-14`, ~15.9M rows).
6. **Batch 6 — Tier 3B & Tier 4B (`jy`-gated, 4 tables)**: `corp.corporate_rights_issue_events`, `alt.equity_analyst_consensus_1d`, `alt.event_analyst_reports`, `alt.event_restructuring`. Triggered ONLY after 1-row `jy` connectivity pre-flight succeeds.

### 6.2 Per-Table Quota, Runtime & Disk Peak Estimation (`2007-01-04 .. 2026-12-14`, Calendar `2005+`)

| Batch | Target Table | Pull Window | Chunking Unit | Est. `api_calls` | Est. `api_raw_rows` | Est. Wall Time | Est. Parquet Peak | Est. DuckDB Delta |
| --- | --- | --- | --- | --: | --: | --: | --: | --: |
| B1 | `main.ref_security_master` | Full history | 1 chunk | 1 | 5,600 | 0.1 min | 0.3 MB | 0.5 MB |
| B1 | `main.ref_trading_calendar` | `2005-01-01..2026-12-31` | 1 chunk | 1 | 8,035 | 0.1 min | 0.2 MB | 0.4 MB |
| B1 | `main.equity_st_status_1d` | `2007-01-04..2026-12-14` | 1 yr / chunk (20 chunks) | 20 | 15,900,000 | 2 min | 45 MB | 120 MB |
| B1 | `main.equity_industry_membership_1d` | `2007-01-04..2026-12-14` | 1 qtr / chunk (80 chunks) | 4,860 | 15,900,000 | 35 min | 220 MB | 450 MB |
| B2 | `flow.equity_money_flow_1d` | `2010-01-04..2026-12-14` | 1 qtr × 500 stocks | ~520 | 14,200,000 | 15 min | 1.1 GB | 1.6 GB |
| B2 | `flow.equity_margin_trading_1d` | `2010-03-31..2026-12-14` | 1 qtr × 1,000 stocks | ~270 | 6,800,000 | 8 min | 380 MB | 580 MB |
| B2 | `flow.equity_northbound_holding_1d` | `2017-03-17..2026-12-14` | 1 qtr / chunk (`id` cursor) | ~900 | 3,800,000 | 6 min | 140 MB | 240 MB |
| B2 | `flow.event_billboard_daily` | `2007-01-04..2026-12-14` | 1 qtr / chunk (80 chunks) | 80 | 2,800,000 | 8 min | 180 MB | 310 MB |
| B3 | `corp.corporate_dividend_events` | `2005-01-01..2026-12-14` | 2 yr / chunk (`id` cursor) | ~80 | 360,000 | 1.5 min | 40 MB | 70 MB |
| B3 | `corp.corporate_capital_change_events` | `2005-01-01..2026-12-14` | 2 yr / chunk (`id` cursor) | ~60 | 260,000 | 1 min | 25 MB | 45 MB |
| B3 | `corp.corporate_unlock_events` | `2007-01-01..2026-12-14` | 2 yr / chunk (`id` cursor) | ~25 | 100,000 | 0.5 min | 12 MB | 20 MB |
| B3 | `corp.corporate_pledge_events` | `2005-01-01..2026-12-14` | 2 yr / chunk (`id` cursor) | ~50 | 220,000 | 1 min | 25 MB | 45 MB |
| B3 | `corp.corporate_freeze_events` | `2005-01-01..2026-12-14` | 5 yr / chunk (`id` cursor) | ~10 | 24,000 | 0.3 min | 4 MB | 8 MB |
| B3 | `corp.shareholder_count_events` | `2005-01-01..2026-12-14` | 2 yr / chunk (`id` cursor) | ~110 | 520,000 | 1.5 min | 20 MB | 35 MB |
| B3 | `corp.shareholder_top10_events` | `2005-01-01..2026-12-14` | 1 yr / scope (`id` cursor) | ~2,600 | 11,500,000 | 18 min | 650 MB | 1.1 GB |
| B3 | `corp.shareholder_change_events` | `2009-01-01..2026-12-14` | 2 yr / chunk (`id` cursor) | ~115 | 550,000 | 1.5 min | 40 MB | 70 MB |
| B3 | `corp.fund_holding_events` | `2005-01-01..2026-12-14` | 1 qtr / chunk (`id` cursor) | ~5,500 | 25,000,000 | 35 min | 1.4 GB | 2.2 GB |
| B3 | `corp.fund_share_1d` | `2007-08-20..2026-12-14` | 1 yr / chunk (`id` cursor) | ~700 | 3,400,000 | 6 min | 110 MB | 190 MB |
| B4 | `alt.event_earnings_forecast` | `2005-01-01..2026-12-14` | 2 yr / chunk (`id` cursor) | ~40 | 160,000 | 1 min | 35 MB | 60 MB |
| B4 | `alt.event_audit_opinion` | `2005-01-01..2026-12-14` | 2 yr / chunk (`id` cursor) | ~75 | 350,000 | 1.5 min | 25 MB | 45 MB |
| B4 | `alt.event_management_appointment` | `2005-01-01..2026-12-14` | 1 yr / chunk (`id` cursor) | ~230 | 1,100,000 | 4 min | 180 MB | 300 MB |
| B4 | `alt.event_employee_info` | `2006-01-01..2026-12-14` | 2 yr / chunk (`id` cursor) | ~40 | 150,000 | 1 min | 10 MB | 20 MB |
| B4 | `alt.macro_indicator_events` | `2005-01-01..2026-12-14` | 1 yr / table (`id` cursor) | ~60 | 220,000 | 1 min | 15 MB | 25 MB |
| B4 | `alt.derivatives_index_futures_1d` | `2010-04-16..2026-12-14` | 1 yr / product (`get_price`) | ~70 | 220,000 | 2 min | 15 MB | 25 MB |
| B4 | `alt.derivatives_option_daily_1d` | `2015-02-09..2026-12-14` | 1 mo / chunk (`id` cursor) | ~1,100 | 4,800,000 | 12 min | 350 MB | 580 MB |
| B5 | `alt.equity_jq_factor_data_1d` | `2007-01-04..2026-12-14` | 1 mo × 500 stocks × 56 factors | ~2,100 | 15,900,000 | 150 min | 4.8 GB | 6.8 GB |
| B6 | `corp.corporate_rights_issue_events` | `2005-01-01..2026-12-14` | 5 yr / chunk (`jy` `ID`) | ~5 | ~600 | 0.5 min | 0.5 MB | 1 MB |
| B6 | `alt.equity_analyst_consensus_1d` | `2007-01-01..2026-12-14` | 1 mo / chunk (`jy` `ID`) | ~12,000 | ~35,000,000 | 90 min | 2.6 GB | 4.2 GB |
| B6 | `alt.event_analyst_reports` | `2007-01-01..2026-12-14` | 1 qtr / chunk (`jy` `ID`) | ~2,200 | ~6,500,000 | 25 min | 850 MB | 1.4 GB |
| B6 | `alt.event_restructuring` | `2007-01-01..2026-12-14` | 1 yr / source (`jy` `ID`) | ~100 | ~250,000 | 3 min | 60 MB | 100 MB |
| **Total (B1–B5 Native, 26 tables)** | | | | **~19,617** | **~124.3M** | **~5.2 hr** | **~9.8 GB** | **~14.9 GB** |
| **Total (All 30 tables incl. B6 `jy`)** | | | | **~33,922** | **~166.0M** | **~7.2 hr** | **~13.3 GB** | **~20.6 GB** |

### 6.3 Operational Execution Guardrails

- **Orchestration**: Single-kernel rolling notebook via `NERE-3650` (`<= 4` task-owned remote files, verify Parquet SHA-256 + row count locally before deleting remote files, stop window immediately on HTTP 429 / quota keyword or 2 consecutive failures, zero-residue `audit_remote` at window close).
- **Disk Floor**: Maintain `>= 15 GiB` free on local host and `>= 40 GiB` free on `<TARGET_DUCKDB>` volume before launching B5/B6 (`~21 GB` DuckDB delta + `~13 GB` staging Parquet peak, reclaimable after verified DuckDB load + overlap check).
- **Egress**: Verify `joinquant.com -> DIRECT` before every extraction window.

---

## 7. Overlap Reconciliation Baseline Plan (`<LEGACY_DUCKDB>` Read-Only)

Reconciliation compares `<TARGET_DUCKDB>` against read-only `<LEGACY_DUCKDB>` across each table's natural overlap window (typically `2016-01-04 .. 2026-09-30`), writing machine-readable JSON reports outside the tracked repository.

| Target Table | Legacy Reference Table | Overlap Window | Join Key | Field Mapping & Tolerance | Documented Legitimate Divergence |
| --- | --- | --- | --- | --- | --- |
| `main.ref_security_master` | `main.security_master` | Full stock set | `instrument_id = stock_code` | `list_date = start_date` exact (`0` diff); `delist_date = end_date` (`NULL` ↔ `2200-01-01`) | New IPOs / delistings after `2026-09-30` |
| `main.ref_trading_calendar` | `main.trading_calendar` | `2016-01-04..2026-09-30` | `(calendar_id, trade_date = date)` | `is_open` exact (`0` mismatches; verified `0/3,923`) | Target extends to `2005-01-01..2026-12-31+` |
| `main.equity_st_status_1d` | `main.historical_st_daily` | `2016-01-04..2026-09-30` | `(instrument_id, trade_date)` | `is_st` exact match `>= 99.99%` | Delisted edge-day filtering only |
| `main.equity_industry_membership_1d` | `main.industry_membership` | `2016-01-04..2021-12-10` (strict) & `2021-12-13..2026-09-30` (version-aware) | `(instrument_id, trade_date)` | Pre-`2021-12-13`: `sw_l1_code`/`sw_l2_code`/`zjw_code` match `>= 99.5%`; post-`2021-12-13`: `zjw_code` match `>= 99.5%` | **Verified**: Legacy froze 28-code `sw_2014` past `2021-12-13`, whereas live JQ switches to 31-code `sw_2021` on `2021-12-13` |
| `flow.equity_money_flow_1d` | `main.money_flow_daily` | `2016-01-04..2026-09-30` | `(instrument_id, trade_date)` | All 11 numeric cols `rtol=1e-5, atol=1e-4`, key coverage `>= 99.9%` | Provider retrospective revisions `< 0.1%` |
| `flow.equity_margin_trading_1d` | `main.margin_trading_daily` | `2016-01-04..2026-09-29` | `(instrument_id, trade_date)` | All 7 value cols `rtol=1e-5, atol=1e-2`, key coverage `>= 99.9%` | Minor vendor corrections `< 0.1%` |
| `flow.equity_northbound_holding_1d` | `main.northbound_holding_daily` | `2019-01-02..2026-06-30` | `(instrument_id, trade_date)` | `share_number`, `share_ratio` `rtol=1e-5, atol=1e-4`; verify 0 non-quarter-end rows after `2024-08-17` | `market_cap`/`change_*` NULL when not derived |
| `flow.event_billboard_daily` | `main.billboard_events` | `2016-01-04..2026-09-30` | 6-col PK | `buy_value`, `sell_value`, `total_value`, `net_value`, `amount` `rtol=1e-5`, row recall `>= 99.5%` | Minor historical string normalization in `sales_depart_name` |
| `corp.*` (11 event/share tables) | Legacy Tier 3 tables (`dividend_events`, `capital_change_events`, `rights_issue_events`, `limited_share_unlock_events`, `shares_pledge_events`, `shares_frozen_events`, `holder_num`, `shareholder_top10_events`, `shareholder_share_change_events`, `fund_portfolio_stock_events`, `regime_all_a_fund_share_daily_events`) | `2016-01-01..2026-09-30` (table-specific min/max) | `(instrument_id/fund_code, pub_date/trade_date, business_key)` | Key recall `>= 99.0%`, core numeric cols `rtol=1e-4`, zero `pub_date IS NULL` in target | Target adds `source_record_id` revisions, unifies `STK_XR_XD` lifecycle stages, normalizes `FUND_PORTFOLIO_STOCK` 6-digit `symbol`, and drops legacy `pub_date IS NULL` rows |
| `alt.*` (Tier 4, 10 tables) | Legacy Tier 4 tables (`regime_all_a_analyst_*`, `earnings_forecast_events`, `audit_opinion_events`, `management_appointment_events`, `employee_info_events`, `corporate_restructuring_events`, `regime_factor1_*`) | `2016-01-04..2026-09-30` | Entity + `pub_date`/`asof_date`/`trade_date` | Event recall `>= 99.0%`, numeric cols `rtol=1e-4`; `derivatives_*` OHLC/volume/OI `rtol=1e-4` | Macro target enforces non-null PIT `pub_date` (legacy had NULL `availability_date`); derivatives switch from `jy` to native `get_price` + `opt.*` (higher coverage & live through `2026-12`) |
| `alt.equity_jq_factor_data_1d` | `main.factor_data` | `2016-01-04..2026-09-30` | `(instrument_id, trade_date)` | All **56** matched `jqfactor` columns: `rtol=1e-4, atol=1e-6`, non-null overlap `>= 99.5%` (sample 10 dates × all stocks + full 50-stock time series) | Remaining 44 legacy columns verified against `main.equity_valuation_1d` / `main.fundamental_*` / `main.equity_st_status_1d` rather than duplicated |
