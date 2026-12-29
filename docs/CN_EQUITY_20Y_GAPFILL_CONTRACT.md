# CN Equity 20-Year Gap-Fill Contract (Phase 0 Specification)

> **Status**: Phase 0 Contract (`NERE-3649` / Parent `NERE-3292`) — **26 / 30 native tables live-verified**; **4 / 30 `jy`-exclusive tables marked `PENDING_JY_RECOVERY`** pending upstream recovery or Leader scope decision (see Section 2.1).  
> **Scope**: Option A (Single DuckDB, 4 Schemas: `main`, `flow`, `corp`, `alt`), **30 canonical physical tables** (Tier 1–4 + precomputed JoinQuant `factor_data`).  
> **Explicitly Excluded**: `style_factor_exposure` (not ingested), external regulatory/announcement compliance table `alt.event_compliance_and_discipline` (deferred to a separate backlog issue).  
> **Data Paths & Instances**: All local paths and live database instance hashes are parameterized as `<TARGET_DUCKDB>`, `<LEGACY_DUCKDB>`, `<STAGING_DIR>`, `<DB_ID>`, and `<PROFILE_HASH>`.

---

## 1. Architecture, Schema Layout, and Hard Invariants

### 1.1 Option A Physical Storage Layout (Single DuckDB, Multi-Schema)

`<TARGET_DUCKDB>` holds **15 finalized core tables** in `main` plus `main.market_db_profile`, `main.ref_trading_calendar`, and `meta.*` audit tables. Gap-fill expands the same database across four namespaces without shadow copies or strategy-specific mirrors:

| Schema | Role | New / Upgraded Tables | Count |
| --- | --- | --- | :-: |
| `main` | Core prices/fundamentals (15 protected) + Tier 1 base reference & universe filters | `ref_security_master`, `ref_trading_calendar` (lossless 3→6 col upgrade), `equity_st_status_1d`, `equity_industry_membership_1d` | 4 |
| `flow` | Tier 2 capital flow, margin, northbound, and billboard structure | `equity_money_flow_1d`, `equity_margin_trading_1d`, `equity_northbound_holding_1d`, `event_billboard_daily` | 4 |
| `corp` | Tier 3 corporate actions, shareholders, and mutual fund holdings/shares | `corporate_dividend_events`, `corporate_capital_change_events`, `corporate_rights_issue_events`, `corporate_unlock_events`, `corporate_pledge_events`, `corporate_freeze_events`, `shareholder_count_events`, `shareholder_top10_events`, `shareholder_change_events`, `fund_holding_events`, `fund_share_1d` | 11 |
| `alt` | Tier 4 analyst consensus/reports, governance/events, macro, derivatives + Tier 5 precomputed JQ factors | `equity_analyst_consensus_1d`, `event_analyst_reports`, `event_earnings_forecast`, `event_audit_opinion`, `event_management_appointment`, `event_employee_info`, `event_restructuring`, `macro_indicator_events`, `derivatives_index_futures_1d`, `derivatives_option_daily_1d`, `equity_jq_factor_data_1d` | 11 |
| **Total** | **Canonical Gap-Fill Tables** | | **30** |

### 1.2 Protected 15 Core Tables (Read-Only Write Lock)

Any gap-fill loader MUST fail closed (`ValueError`) on any write targeting the 15 finalized core tables in `slots/cn_equity_bars/native_schema.py::CORE_TABLES` (enforced in `data_pipeline/loaders/cn_equity_gapfill_specs.py::PROTECTED_CORE_TABLES`):
- `main.market_bars_{5min,15min,30min,60min,1d,1w}` (6)
- `main.equity_adjustment_factors_1d`, `main.equity_daily_limits_and_halt`, `main.equity_valuation_1d` (3)
- `main.fundamental_{balance,income,cashflow,indicator}_events` (4)
- `main.index_bars_1d`, `main.index_constituents_daily` (2)

### 1.3 Cross-Cutting Design & Quantitative Invariants

1. **Canonical Identifiers**:
   - Equities: `instrument_id VARCHAR NOT NULL` (`^\d{6}\.(XSHG|XSHE|XBEJ)$`).
   - Funds: `fund_code VARCHAR NOT NULL`; Macro: `indicator_id VARCHAR NOT NULL`; Derivatives: `contract_id VARCHAR NOT NULL`.
2. **Daily Cross-Section Sort & Zone-Map Pruning**:
   - Primary key `(instrument_id, trade_date)` (or `(fund_code, trade_date)` / `(contract_id, trade_date)`), physically inserted sorted by `(trade_date, <entity_id>)`.
3. **Bitemporal PIT Visibility (`I1` Prefix Invariance)**:
   - Every event and delayed-disclosure table MUST store business date (`trade_date` / `report_date` / `event_date`) **separately** from causal disclosure time **`pub_date DATE NOT NULL`** (plus `announced_at_utc TIMESTAMPTZ` when source carries sub-day precision).
   - Readers truncate strictly on `pub_date` (or `announced_at_utc`). **Any record lacking a verifiable disclosure date, containing sentinel `pub_date < DATE '1990-01-01'`, or exposing unversioned post-hoc revisions without release history MUST be quarantined fail-closed** — heuristic lag guessing (e.g., `+20d`) is forbidden.
   - Multi-stage lifecycle tables (`corporate_dividend_events`, `corporate_rights_issue_events`) MUST query across all lifecycle publication date columns, emit one immutable row per lifecycle stage with stage-specific `pub_date`, and project **only fields visible at that stage** (NULLing all future-stage outcomes).
4. **Calendar Continuity (`I2` Calendar Consistency)**:
   - `main.ref_trading_calendar` covers every natural calendar day in `[2005-01-01, 2026-12-31+]` with zero gaps and strict monotonicity `prev_trade_date < trade_date < next_trade_date` (NULL allowed at endpoints).
5. **Lineage & Idempotency**:
   - Every table (except 6-column `main.ref_trading_calendar` matching `tools/factor_audit/native_capability.yaml`) carries `source VARCHAR NOT NULL` and `data_version VARCHAR NOT NULL`.
   - All chunk loads register in `meta.imported_chunks`; replaying an identical chunk yields `inserted_rows == 0`, while SHA-256 drift fails closed.

---

## 2. Empirical JoinQuant Research API Truth Probe (2026-12-29)

All probes executed read-only in a single JoinQuant Research kernel over verified `DIRECT` egress, within the `<= 4` remote-file limit, followed by complete remote cleanup (`0` task files and `0` running kernels remaining).

### 2.1 Global ORM, Function API, Truncation & Upstream Findings

- **ORM Namespace Row Caps**: All four ORM namespaces (`finance`, `macro`, `opt`, `jy`) declare `_Database__result_rows_limit = 5000`. Live `limit(15000)` queries on `finance.*`, `macro.*`, and `opt.*` silently truncate at **5,000 rows**.
- **Non-Monotonic PK Warning**: In `finance.STK_HOLDER_NUM`, `finance.STK_SHAREHOLDER_FLOATING_TOP10`, `finance.STK_MANAGEMENT_INFO`, `finance.STK_EMPLOYEE_INFO`, and `finance.FUND_PORTFOLIO_STOCK`, `id` is **not** monotonic with `pub_date`. Extractors MUST paginate with `WHERE <date_col> BETWEEN :start AND :end AND id > :last_id ORDER BY id ASC LIMIT 5000`.
- **Production-Window vs. Stitched Short-Window Truncation Verification (Live)**:
  Every function API used in production was verified at its **exact production chunk size** against stitched sub-windows (checking row counts, entity/date keys, matrix axes, factor keys, NaN masks, and exact values):

| API | Tested Production Window | Stitched Sub-Windows | Live Result | Verified Safe Rule & Split-on-Failure Policy |
| --- | --- | --- | --- | --- |
| `get_extras('is_st')` | `2025` full year × `5,182` active stocks (`1,259,226` cells) | H1 + H2 | `exact_match=True` (`1.95s`) | 1 yr × all active stocks safe; on error or axis mismatch, bisect date range recursively to `1 month` min. |
| `get_money_flow` | `2025-Q4` × `500` stocks (`29,824` rows) | 3 monthly calls | `keys_match=True`, `vals_match=True` (`5.67s`) | 1 qtr × 500 stocks safe (earliest `2010-01-04`; do NOT use `finance.STK_MONEY_FLOW` which starts `2017-12-21`); bisect date/stock batch on error or round-cap anomaly. |
| `get_mtss` | `2025-Q4` × `1,000` stocks (`39,519` rows) | 3 monthly calls | `keys_match=True`, `vals_match=True` (`4.38s`) | 1 qtr × 1,000 stocks safe (earliest `2010-03-31`); bisect date/stock batch on error or anomaly. |
| `get_billboard_list` | `2025-Q4` full market (`45,737` rows) | 3 monthly calls | `keys_match=True`, `vals_match=True` (`12.81s`) | 1 qtr full market safe (earliest `2005-01-04`; preferred over 5,000-row-capped `finance.STK_ABNORMAL`); bisect to 1 month / 1 week on error. |
| `get_factor_values` | Tested `500×23d×56f` (`644k`), `500×10d×56f` (`280k`), `200×23d×56f` (`257.6k`) → **REJECTED** (`"请求的数据量过大"`); tested **`150×23d×56f` (`193,200` cells)** & **`500×5d×56f` (`140,000` cells)** | 2 half-month / 2+3 day chunks | **`exact_match=True`** (`keys_exact=True`, `axes_bad=[]`, `nan_bad=[]`, `val_bad=[]`, `11.13s` / `9.34s`) | **Hard 200,000-cell ceiling** (`n_stocks × n_days × n_factors <= 200,000`). Freeze production window at **`150 stocks × 1 month (<= 23 trade days) × 56 factors <= 193,200 cells`**. If any call errors (`"请求的数据量过大"` / timeout) or misses expected `(trade_days, securities)` axes, recursively bisect stock batch or date span down to min `50 stocks × 1 trade day` and fail closed on mismatch. |

- **Live Upstream Outage (`jy` Namespace — Requires Leader Scope Decision)**:
  - Two independent live probes (`2026-12-29T15:07Z` MySQL connect `OperationalError 2006 / errno 110 ETIMEDOUT` and `2026-12-29T15:28:12Z` direct 5s TCP probe `timeout`) confirmed JoinQuant's `jy` (Juyuan) MySQL backend is currently unreachable.
  - Full catalog audit of `finance` (`109` tables), `macro` (`117` tables), and `opt` (`7` tables) confirmed:
    - **26 / 30 tables** are 100% live-verified via native `jqdata` / `finance` / `macro` / `opt` / `jqfactor` APIs (including derivatives switched to native `get_price(futures)` and `opt.OPT_DAILY_PRICE` + `opt.OPT_CONTRACT_INFO`).
    - **4 / 30 tables** have no native non-`jy` equivalent and remain **`PENDING_JY_RECOVERY`** (live API signature, exact earliest/latest coverage, single-call row cap, and PIT null rates **cannot** be marked frozen until `jy` recovers):
      1. `corp.corporate_rights_issue_events` (`jy.LC_ASharePlacement`)
      2. `alt.equity_analyst_consensus_1d` (`jy` consensus table — exact table name to be confirmed on recovery)
      3. `alt.event_analyst_reports` (`jy.C_RR_ProfitForecast` + `jy.C_RR_GoalPriceRate`)
      4. `alt.event_restructuring` (`jy.LC_PurchaseAndSale` + `jy.LC_Merger` + `jy.LC_AnnouncementInfo`)
  - **Scope Governance**: Dev does **not** unilaterally narrow the 30-table scope or reorder `factor_data` ahead of Tier 3/4. Section 6 retains the parent-approved order (`Tier 1 → Tier 2 → Tier 3 → Tier 4 → factor_data`) and escalates to Leader whether to (a) freeze & execute the 26 native tables first while splitting the 4 `jy` tables into a follow-up Spike upon recovery, or (b) hold full freeze until `jy` recovers.

### 2.2 Critical Granularity Switches, PIT Visibility Rules & Source Anomalies

1. **Shenwan Industry Version Switch (`sw_version` in `main.equity_industry_membership_1d`)**:
   - `2005-01-04 .. 2014-02-20`: **23** distinct `sw_l1` codes (`sw_version = 'sw_2008'`).
   - `2014-02-21 .. 2021-12-10`: **28** distinct `sw_l1` codes (`sw_version = 'sw_2014'`; `801020` present, `801950` absent).
   - `2021-12-13` (Monday) onward: **31** distinct `sw_l1` codes (`sw_version = 'sw_2021'`; `601088.XSHG` switches `801020 -> 801950`, `601857.XSHG` switches `801020 -> 801960`).
2. **Northbound Holding Disclosure Clock (`pub_date` vs `trade_date` in `flow.equity_northbound_holding_1d`, `I1`)**:
   - Upstream: `finance.STK_HK_HOLD_INFO` filtered strictly to `link_id IN (310001, 310002)` (`310001` SH Northbound, `310002` SZ Northbound; excludes `310005` Southbound; `STK_HK_HOLD_INFO2` froze on `2022-12-22`).
   - Source date distinction: table `max(day)` across all `link_id` is `2026-12-28` (driven by `310005` Southbound), whereas Northbound (`310001`/`310002`) snapshot `trade_date` runs daily `2017-03-17 .. 2024-08-16` (`3,337` rows on `2024-08-16`), one transition snapshot on `2024-08-17`, then strictly quarter-ends (`2024-09-30 .. 2026-09-30`, `3,952` rows on `2026-09-30`).
   - **Strict PIT Rule**: Store both snapshot date `trade_date` and disclosure date **`pub_date DATE NOT NULL`** (`PIT Key = pub_date`):
     - `trade_date <= DATE '2024-08-17'` (`disclosure_freq = 'daily'`): `pub_date = trade_date` (post-close EOD visibility, `pub_date_source = 'daily_eod'`).
     - `trade_date > DATE '2024-08-17'` (`disclosure_freq = 'quarterly'`): per SSE/SZSE HKEX Stock Connect rules (effective 2024-08-19), quarter-end holdings are published on the **5th Shanghai/Shenzhen-Hong Kong Stock Connect open trading day of the following quarter** (e.g., `2024-09-30` snapshot is NOT visible on `2024-09-30`). Compute `pub_date` deterministically from `finance.STK_EXCHANGE_LINK_CALENDAR` (5th northbound trading day strictly after `trade_date`, `pub_date_source = 'exchange_link_5th_open_day'`); **if `pub_date` cannot be verified from the link calendar, quarantine the row fail-closed**. Forward-filling quarterly snapshots onto non-disclosure trading days is strictly forbidden.
3. **Macro Indicator PIT Visibility (`alt.macro_indicator_events`, `I1`)**:
   - `macro.MAC_LEND_RATE`: interbank daily rate, `pub_date = day` (`pub_date_source = 'native_day'`).
   - `macro.MAC_STATS_REPORT_CALENDAR` (`3,027` rows, `2007-01-09..2026-12-31`): `pub_date = CAST(report_date AS DATE)`, `announced_at_utc` converted from `Asia/Shanghai` (`09:30:00`) to UTC (`pub_date_source = 'official_calendar'`).
   - Monthly NBS/PBOC series (`MAC_CPI_MONTH`, `MAC_MONEY_SUPPLY_MONTH`, `MAC_FIXED_INVESTMENT`, `MAC_INDUSTRY_ESTATE_INVEST_MONTH`, `MAC_SOCIAL_SCALE_FINANCE_MONTH`): carry `stat_month` (`YYYY-MM`) without a native `pub_date` or revision history. Join strictly to a **verifiable** release timestamp in `MAC_STATS_REPORT_CALENDAR` (matching indicator family + following release month; e.g., Sep 2022 fixed-asset investment released `2022-10-24`). **Heuristic lag fallbacks (such as `+20d`) are strictly forbidden**: any row without a verifiable release date or affected by unversioned historical revision MUST be quarantined fail-closed (`quarantine_reason = 'unverifiable_pub_date'`) and excluded from `alt.macro_indicator_events`.
4. **Dividend & Rights Issue Multi-Node Lifecycle Extraction & Stage Projection (`I1`)**:
   - **`corp.corporate_dividend_events` (`finance.STK_XR_XD`)**:
     - **Window Selection**: For pull window `[start, end]`, execute four bounded queries — one per lifecycle publication date column (`board_plan_pub_date`, `shareholders_plan_pub_date`, `implementation_pub_date`, `bonus_cancel_pub_date`, each `BETWEEN :start AND :end AND id > :last_id ORDER BY id ASC LIMIT 5000`). A 2004-12-27 board plan implemented on 2005-01-10 is therefore captured cleanly in the `2005` window when querying `implementation_pub_date`.
     - **Stage-Projected Visibility**: Emit one immutable row per realized stage (`lifecycle_stage IN ('board_plan', 'shareholders_plan', 'implementation', 'cancel')`) with `pub_date` set to that stage's exact publication date, and **NULL out every downstream field not yet known at that stage**:
       - `board_plan`: retains `board_plan_pub_date`, board-proposed ratios/note; sets `shareholders_plan_pub_date`, `implementation_pub_date`, `bonus_cancel_pub_date`, `registration_date`, `ex_dividend_date`, `bonus_date`, final `bonus_amount_rmb` to `NULL` (`stage_progress = 'board_plan'`).
       - `shareholders_plan`: retains board + `shareholders_plan_pub_date` & approved ratios; sets `implementation_pub_date`, `bonus_cancel_pub_date`, `registration_date`, `ex_dividend_date`, `bonus_date` to `NULL` (`stage_progress = 'shareholders_approved'`).
       - `implementation`: populates `implementation_pub_date`, `registration_date` (`a_registration_date`), `ex_dividend_date` (`a_xr_date`), `bonus_date` (`a_bonus_date`), `bonus_amount_rmb`, and final ratios (`stage_progress = 'implemented'`).
       - `cancel`: `pub_date = bonus_cancel_pub_date`, `stage_progress = 'cancelled'`, execution dates `NULL`.
     - **Stable Deduplication & Cross-Window Resume**: Primary Key `(instrument_id, source_record_id, lifecycle_stage)`. Each stage row is assigned exclusively to the chunk containing that stage's `pub_date`, making cross-window chunks strictly PK-disjoint on resume.
   - **`corp.corporate_rights_issue_events` (`jy.LC_ASharePlacement`, `PENDING_JY_RECOVERY`)**:
     - Applies the identical multi-node window selection & stage-projection rule across `initial_plan` (`InitialInfoPublDate`), `shareholder_meeting` (`ShareholderMeetingPubDate`), `regulatory_decision` (`DecisionPubDate`), `prospectus` (`ProspectusPubDate`), and `implementation_result` (verifiable result/listing announcement date; quarantined if unverifiable). Earlier stages MUST keep `actual_ratio`, `actual_volume`, `price`, `proceeds`, `right_registration_date`, `ex_right_date`, `pay_start_date`, `pay_end_date`, `list_date` strictly `NULL` until the stage where each field is disclosed. Primary Key `(instrument_id, source_record_id, lifecycle_stage)`.
5. **Other Source Anomalies Verified Live**:
   - `finance.STK_HOLDER_NUM`: `0.0%` recent `pub_date` null rate, `9.0%` early null rate → quarantine `pub_date IS NULL` fail-closed.
   - `finance.STK_EMPLOYEE_INFO`: `2` rows with sentinel `pub_date < DATE '1990-01-01'` (`1900-01-01`) → quarantine fail-closed.
   - `finance.STK_LIMITED_SHARES_LIST` (`2008-12-31..2026-12-30`, `pub_date` null `0.0%`) is the primary PIT unlock table (`expected_unlimited_*` + `actual_unlimited_*`); `finance.STK_LIMITED_SHARES_UNLIMIT` (`2007-09-12..2026-12-29`, `pub_date` null `0.0%`) adds `actual_trade_number`. `STK_LOCK_SHARES` / `get_locked_shares` has no `pub_date` and is excluded from PIT event streams.
   - `finance.FUND_PORTFOLIO_STOCK`: `symbol` is a bare 6-digit string (`002128`, `300750`, `600919`, plus non-A-share codes); normalize A-share codes via `main.ref_security_master` (`6* -> .XSHG`, `0*/3* -> .XSHE`, `4*/8*/92* -> .XBEJ`) and flag `is_a_share`.
   - `opt.OPT_DAILY_PRICE`: unfiltered single day hits 5,000-row cap due to commodity options; filter `exchange_code IN ('XSHG', 'XSHE', 'CCFX')` (`2,196` rows on `2026-12-14`).

### 2.3 Per-Table Live Probe Truth Matrix (All 30 Tables)

| # | Target Table | Verified JQ API / Table | Live Status | Earliest Date | Latest Date (Source vs Snapshot / Disclosure) | Row Cap / Call | Pagination Cursor | PIT `pub_date` Null Rate (Recent / Early) |
| :-: | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `main.ref_security_master` | `get_all_securities(['stock'], date=None)` | LIVE OK | `1990-12-01` (`start_date`) | `2026-12-25` (`5,546` rows, `321` delisted) | Uncapped | Single call | N/A (dim; `delist_date >= 2100-01-01` → `NULL`) |
| 2 | `main.ref_trading_calendar` | `get_all_trade_days()` | LIVE OK | `2005-01-04` | `2028-12-28` (`5,829` open days) | Uncapped | Single call | N/A (calendar dim) |
| 3 | `main.equity_st_status_1d` | `get_extras('is_st', ...)` | LIVE OK | `2005-01-04` | `2026-12-29` | Uncapped (`1.26M` cells verified) | 1 yr × active stocks | N/A (`trade_date`, `0.0%` null) |
| 4 | `main.equity_industry_membership_1d` | `get_industry(stocks, date=d)` | LIVE OK | `2005-01-04` | `2026-12-29` | 1 date/call | Trade-day loop (active stocks) | N/A (`trade_date`; SW switches `2014-02-21`, `2021-12-13`) |
| 5 | `flow.equity_money_flow_1d` | `get_money_flow(...)` | LIVE OK | `2010-01-04` | `2026-12-29` | Uncapped (`29,824` rows verified) | 1 qtr × 500 stocks | N/A (`trade_date` EOD) |
| 6 | `flow.equity_margin_trading_1d` | `get_mtss(...)` | LIVE OK | `2010-03-31` | `2026-12-28` | Uncapped (`39,519` rows verified) | 1 qtr × 1,000 stocks | N/A (`trade_date` EOD / T+1 pre-open) |
| 7 | `flow.equity_northbound_holding_1d` | `finance.STK_HK_HOLD_INFO` (`link_id IN (310001,310002)`) + `finance.STK_EXCHANGE_LINK_CALENDAR` | LIVE OK | `2017-03-17` | Table max `2026-12-28` (incl. `310005`); NB snapshot max `2026-09-30`; Q3 disclosure `pub_date` = 5th link open day of Q4 | **5,000** | `(day window, id > last_id)` | `pub_date` = `day` (`<=2024-08-17`) / 5th link open day of next qtr (`>2024-08-17`); unverifiable quarantined |
| 8 | `flow.event_billboard_daily` | `get_billboard_list(None, start, end)` | LIVE OK | `2005-01-04` | `2026-12-29` | Uncapped (`45,737` rows verified) | 1 qtr full market | N/A (`trade_date` EOD) |
| 9 | `corp.corporate_dividend_events` | `finance.STK_XR_XD` | LIVE OK | `1990-12-31` | `2026-12-30` | **5,000** | Union of 4 stage pub-date cols × `(id > last_id)` | `board_plan_pub_date` `0.0% / 0.0%`; per-stage projection |
| 10 | `corp.corporate_capital_change_events` | `finance.STK_CAPITAL_CHANGE` | LIVE OK | `1992-02-28` | `2026-12-30` | **5,000** | `(pub_date window, id > last_id)` | `pub_date`: `0.0% / 0.0%` |
| 11 | `corp.corporate_rights_issue_events` | `jy.LC_ASharePlacement` | **`PENDING_JY_RECOVERY`** (`2006/110` & TCP timeout) | TBD on `jy` recovery (legacy ref `2016-01-16`) | TBD on `jy` recovery (legacy ref `2021-04-30`) | **5,000** declared (verify on recovery) | Union of stage pub-date cols × `(ID > last_id)` | TBD on `jy` recovery (multi-stage projection required) |
| 12 | `corp.corporate_unlock_events` | `finance.STK_LIMITED_SHARES_LIST` + `STK_LIMITED_SHARES_UNLIMIT` | LIVE OK | `2007-09-12` (`UNLIMIT`) / `2008-12-31` (`LIST`) | `2026-12-30` | **5,000** | `(pub_date window, id > last_id)` | `pub_date`: `0.0% / 0.0%` |
| 13 | `corp.corporate_pledge_events` | `finance.STK_SHARES_PLEDGE` | LIVE OK | `2000-06-23` | `2026-12-29` | **5,000** | `(pub_date window, id > last_id)` | `pub_date`: `0.0% / 0.0%` |
| 14 | `corp.corporate_freeze_events` | `finance.STK_SHARES_FROZEN` | LIVE OK | `1998-07-16` | `2026-12-29` | **5,000** | `(pub_date window, id > last_id)` | `pub_date`: `0.0% / 0.0%` |
| 15 | `corp.shareholder_count_events` | `finance.STK_HOLDER_NUM` | LIVE OK | `2001-04-14` | `2026-12-24` | **5,000** | `(pub_date window, id > last_id)` | `pub_date`: `0.0% / 9.0%` (NULLs quarantined) |
| 16 | `corp.shareholder_top10_events` | `finance.STK_SHAREHOLDER_TOP10` + `STK_SHAREHOLDER_FLOATING_TOP10` | LIVE OK | `1998-02-21` / `2005-04-27` | `2026-12-30` | **5,000** | `(pub_date window, id > last_id)` per scope | `pub_date`: `0.0% / 0.0%` |
| 17 | `corp.shareholder_change_events` | `finance.STK_SHAREHOLDERS_SHARE_CHANGE` | LIVE OK | `2009-09-05` | `2026-12-29` | **5,000** | `(pub_date window, id > last_id)` | `pub_date`: `0.0% / 0.0%` |
| 18 | `corp.fund_holding_events` | `finance.FUND_PORTFOLIO_STOCK` | LIVE OK | `2005-01-20` | `2026-10-27` | **5,000** | `(pub_date window, id > last_id)` | `pub_date`: `0.0% / 0.0%` |
| 19 | `corp.fund_share_1d` | `finance.FUND_SHARE_DAILY` | LIVE OK | `2007-08-20` | `2026-12-28` | **5,000** | `(date window, id > last_id)` | N/A (`date`, `0.0%` null) |
| 20 | `alt.equity_analyst_consensus_1d` | `jy` consensus table (exact name TBD on recovery) | **`PENDING_JY_RECOVERY`** (`2006/110` & TCP timeout) | TBD on `jy` recovery (legacy ref `2016-01-01`) | TBD on `jy` recovery (legacy ref `2026-09-30`) | **5,000** declared (verify on recovery) | `(asof_date window, ID > last_id)` | TBD on `jy` recovery |
| 21 | `alt.event_analyst_reports` | `jy.C_RR_ProfitForecast` + `jy.C_RR_GoalPriceRate` | **`PENDING_JY_RECOVERY`** (`2006/110` & TCP timeout) | TBD on `jy` recovery (legacy ref `2016-01-04`) | TBD on `jy` recovery (legacy ref `2026-09-30`) | **5,000** declared (verify on recovery) | `(ReleaseTime/WritingDate window, ID > last_id)` | TBD on `jy` recovery |
| 22 | `alt.event_earnings_forecast` | `finance.STK_FIN_FORCAST` | LIVE OK | `2001-06-20` | `2026-10-30` | **5,000** | `(pub_date window, id > last_id)` | `pub_date`: `0.0% / 0.0%` |
| 23 | `alt.event_audit_opinion` | `finance.STK_AUDIT_OPINION` | LIVE OK | `1992-03-08` | `2026-12-16` | **5,000** | `(pub_date window, id > last_id)` | `pub_date`: `0.0% / 0.0%` |
| 24 | `alt.event_management_appointment` | `finance.STK_MANAGEMENT_INFO` | LIVE OK | `2005-09-16` | `2026-12-29` | **5,000** | `(pub_date window, id > last_id)` | `pub_date`: `0.0% / 0.0%` |
| 25 | `alt.event_employee_info` | `finance.STK_EMPLOYEE_INFO` | LIVE OK | `2006-06-23` | `2026-11-27` | **5,000** | `(pub_date window, id > last_id)` | `pub_date`: `0.0% / 0.0%` (`2` sentinel `<1990-01-01` quarantined) |
| 26 | `alt.event_restructuring` | `jy.LC_PurchaseAndSale` + `jy.LC_Merger` + `jy.LC_AnnouncementInfo` | **`PENDING_JY_RECOVERY`** (`2006/110` & TCP timeout) | TBD on `jy` recovery (legacy ref `2016-01-04`) | TBD on `jy` recovery (legacy ref `2025-07-24`) | **5,000** declared (verify on recovery) | `(InitialInfoPublDate/InfoPublDate window, ID > last_id)` | TBD on `jy` recovery |
| 27 | `alt.macro_indicator_events` | `macro.MAC_{LEND_RATE,STATS_REPORT_CALENDAR,CPI_MONTH,MONEY_SUPPLY_MONTH,FIXED_INVESTMENT,INDUSTRY_ESTATE_INVEST_MONTH,SOCIAL_SCALE_FINANCE_MONTH}` | LIVE OK | `1986-01-01` (`MAC_LEND_RATE`) / `2007-01-09` (calendar) | `2026-12-31` (calendar) / `2026-12-28` (`MAC_LEND_RATE`) | **5,000** (5 monthly tables `<700` rows each) | `(day/stat_month window, id > last_id)` | `MAC_LEND_RATE` `0.0%`; monthly strictly matched to `MAC_STATS_REPORT_CALENDAR` (unmatched quarantined) |
| 28 | `alt.derivatives_index_futures_1d` | `get_all_securities(['futures'])` + `get_price(..., fields=[..., 'open_interest'])` (CFFEX `IF/IH/IC/IM`) | LIVE OK | `2010-04-16` (`561` contracts) | `2026-12-31` | Uncapped | 1 yr / product | N/A (`trade_date` EOD) |
| 29 | `alt.derivatives_option_daily_1d` | `opt.OPT_DAILY_PRICE` + `opt.OPT_CONTRACT_INFO` (`exchange_code IN ('XSHG','XSHE','CCFX')`) | LIVE OK | `2015-02-09` | `2026-12-29` | **5,000** | `(date window, exchange_code IN ..., id > last_id)` | N/A (`date` `0.0%` null) |
| 30 | `alt.equity_jq_factor_data_1d` | `jqfactor.get_all_factors()` + `get_factor_values()` (56 factors) | LIVE OK | `2007-01-04` (`54/56` in 2007; `56/56` from 2010) | `2026-12-14+` | **200,000 cells/call** (`150×23d×56f` verified) | 1 mo × 150 stocks × 56 factors | N/A (`trade_date` EOD) |

---

## 3. Target Database Read-Only Audit & Loader Compatibility Contract

### 3.1 Existing `<TARGET_DUCKDB>` Structural Contract (Read-Only Verified)

- `main.ref_trading_calendar`: current 3-column shape `(calendar_id VARCHAR NOT NULL, trade_date DATE NOT NULL, is_open BOOLEAN NOT NULL)` with `PRIMARY KEY (trade_date)`, continuous natural-day coverage `2007-01-04 .. 2026-12-31` (`7,302` rows, `4,860` open sessions, `0` gaps; `0` mismatches across `3,923` overlap days with `<LEGACY_DUCKDB>.main.trading_calendar`).
- `main.market_db_profile`: singleton profile table (`singleton_guard = 1`, `db_id = '<DB_ID>'`, `calendar_id = 'XSHG'`, `calendar_coverage = '<CALENDAR_COVERAGE>'`, `profile_hash = '<PROFILE_HASH>'`). Gap-fill MUST NOT mutate `main.market_db_profile` or alter `<PROFILE_HASH>` without a dedicated profile-versioning issue.
- `meta.imported_chunks`: existing schema `(dataset VARCHAR NOT NULL, chunk_id VARCHAR NOT NULL, sha256 VARCHAR NOT NULL, row_count BIGINT NOT NULL, repair_input_sha256 VARCHAR)` with `PRIMARY KEY (dataset, chunk_id)`.
- `meta.dataset_meta`: existing rebuild database shape `(dataset VARCHAR NOT NULL PRIMARY KEY, reference_date DATE, open_repair_mode VARCHAR, open_repair_version VARCHAR)`.

### 3.2 `main.ref_trading_calendar` Lossless 3-Col → 6-Col Upgrade Contract

Implemented in `data_pipeline/loaders/cn_equity_gapfill_loader.py::upgrade_trading_calendar` (`NERE-3651`):
1. **Fail-Closed Pre-Validation (`I2`)**: Incoming range (`2005-01-01 .. 2026-12-31+`) MUST have zero missing natural calendar dates, exact `prev_trade_date` / `next_trade_date` open-session neighbor pointers (`prev_trade_date < trade_date < next_trade_date`, NULL only at endpoints), and **zero `is_open` flips** on any overlapping `(calendar_id, trade_date)` with the existing table.
2. **Atomic Transactional Swap**: Inside one DuckDB transaction, stage the 6-column table with `PRIMARY KEY (calendar_id, trade_date)`, populate ordered by `(calendar_id, trade_date)`, drop the legacy 3-column table, rename the upgraded table to `main.ref_trading_calendar`, and record the chunk in `meta.imported_chunks`.
3. **Downstream Compatibility**: Matches `tools/factor_audit/native_capability.yaml` 6-column list and passes `slots/cn_equity_bars/calendar.py::load_cn_equity_calendar` with zero code changes.

### 3.3 `meta.imported_chunks` & `meta.dataset_meta` Compatibility (Aligned with Merged `NERE-3651`)

- **`meta.imported_chunks`**:
  - Zero schema alterations required.
  - Per `data_pipeline/loaders/cn_equity_gapfill_specs.py` (`NERE-3651`), Tier 1 `main` datasets register with bare keys (`ref_security_master`, `ref_trading_calendar`, `equity_st_status_1d`, `equity_industry_membership_1d`), while Tier 2–5 non-`main` tables register with `<schema>.<table>` (`flow.*`, `corp.*`, `alt.*`).
  - Idempotency: `(dataset, chunk_id)` with matching `sha256` → skip (`inserted_rows == 0`); differing `sha256` → fail-closed `ValueError`.
- **`meta.dataset_meta` (Exact Three-Shape Runtime Contract from `cn_equity_gapfill_loader.py:96-101,149-166`)**:
  - **Shape A — Fresh DuckDB** (created by `_ensure_meta_tables`): `(dataset VARCHAR PRIMARY KEY, schema_name VARCHAR NOT NULL, table_name VARCHAR NOT NULL, row_count BIGINT NOT NULL, chunk_count BIGINT NOT NULL, updated_at TIMESTAMPTZ DEFAULT current_timestamp)`. `_record_chunk_and_meta` upserts `(dataset, schema_name, table_name, row_count, chunk_count)` and `_assert_dataset_target_binding` enforces target-table immutability.
  - **Shape B — Key-Value `meta.dataset_meta`** (`key`, `value`): `_record_chunk_and_meta` upserts `('gapfill:<dataset>', json({dataset, table, row_count, chunk_count}))`.
  - **Shape C — Pre-Existing `<TARGET_DUCKDB>` Rebuild Shape** (`dataset, reference_date, open_repair_mode, open_repair_version`): `_record_chunk_and_meta` detects neither Shape A nor Shape B column sets and performs a **safe no-op** on `meta.dataset_meta` (preserving existing rebuild rows without error), while writing full chunk lineage to `meta.imported_chunks`. Extractors/loaders MUST NOT issue raw SQL assuming `reference_date` exists on fresh databases.

---

## 4. Final Frozen DDL Specification (All 30 Tables)

> **Conventions**:
> - Lineage columns `source VARCHAR NOT NULL, data_version VARCHAR NOT NULL` are present on all tables except 6-column `main.ref_trading_calendar`.
> - `Sort Key` = physical `ORDER BY` during `INSERT` for DuckDB Zone Map pruning.
> - **Tier 1 Loader Nullability Handoff Note (`NERE-3651` Alignment)**: In the currently merged `data_pipeline/loaders/cn_equity_gapfill_specs.py::TIER1_TABLE_SPECS` (`lines 93-117`), `ref_security_master` declares `not_null_columns=("source", "data_version")` and `equity_industry_membership_1d` declares `not_null_columns=("source", "data_version")`. Stage 2 Tier-1 PR MUST tighten `not_null_columns` to include `("list_date", "exchange", "board", "security_type")` on `ref_security_master` and `("sw_version",)` on `equity_industry_membership_1d` so database-level DDL enforces the contract below before Tier-1 production ingestion.

### 4.1 Tier 1 — `main` Schema (4 Tables)

| Table | Exact Columns & DuckDB Types | Primary Key | Sort Key | PIT Key | Pagination Cursor |
| --- | --- | --- | --- | --- | --- |
| `main.ref_security_master` | `instrument_id VARCHAR NOT NULL`, `display_name VARCHAR`, `short_name VARCHAR`, `list_date DATE NOT NULL` *(tighten in Stage 2 `TIER1_TABLE_SPECS`)*, `delist_date DATE` (`NULL` when active; JQ `>=2100-01-01` → `NULL`), `exchange VARCHAR NOT NULL` *(tighten Stage 2)*, `board VARCHAR NOT NULL` *(tighten Stage 2)*, `security_type VARCHAR NOT NULL` *(tighten Stage 2)*, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id)` | `(instrument_id)` | `list_date` (`delist_date` internal survival only per `I1`) | Single call |
| `main.ref_trading_calendar` | `calendar_id VARCHAR NOT NULL`, `trade_date DATE NOT NULL`, `is_open BOOLEAN NOT NULL`, `prev_trade_date DATE`, `next_trade_date DATE`, `source VARCHAR NOT NULL` | `(calendar_id, trade_date)` | `(calendar_id, trade_date)` | N/A | Single call (`get_all_trade_days()`) |
| `main.equity_st_status_1d` | `instrument_id VARCHAR NOT NULL`, `trade_date DATE NOT NULL`, `is_st BOOLEAN NOT NULL`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, trade_date)` | `(trade_date, instrument_id)` | `trade_date` (open-visible) | 1 yr × active stocks |
| `main.equity_industry_membership_1d` | `instrument_id VARCHAR NOT NULL`, `trade_date DATE NOT NULL`, `sw_l1_code VARCHAR`, `sw_l1_name VARCHAR`, `sw_l2_code VARCHAR`, `sw_l2_name VARCHAR`, `zjw_code VARCHAR`, `zjw_name VARCHAR`, `sw_version VARCHAR NOT NULL` *(tighten in Stage 2 `TIER1_TABLE_SPECS`: `sw_2008`/`sw_2014`/`sw_2021`)*, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, trade_date)` | `(trade_date, instrument_id)` | `trade_date` (open-visible) | Trade-day loop (active stocks) |

### 4.2 Tier 2 — `flow` Schema (4 Tables)

| Table | Exact Columns & DuckDB Types | Primary Key | Sort Key | PIT Key | Pagination Cursor |
| --- | --- | --- | --- | --- | --- |
| `flow.equity_money_flow_1d` | `instrument_id VARCHAR NOT NULL`, `trade_date DATE NOT NULL`, `change_pct DOUBLE`, `net_amount_main DOUBLE`, `net_pct_main DOUBLE`, `net_amount_xl DOUBLE`, `net_pct_xl DOUBLE`, `net_amount_l DOUBLE`, `net_pct_l DOUBLE`, `net_amount_m DOUBLE`, `net_pct_m DOUBLE`, `net_amount_s DOUBLE`, `net_pct_s DOUBLE`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, trade_date)` | `(trade_date, instrument_id)` | `trade_date` (EOD) | 1 qtr × 500 stocks |
| `flow.equity_margin_trading_1d` | `instrument_id VARCHAR NOT NULL`, `trade_date DATE NOT NULL`, `fin_value DOUBLE`, `fin_buy_value DOUBLE`, `fin_refund_value DOUBLE`, `sec_value DOUBLE`, `sec_sell_value DOUBLE`, `sec_refund_value DOUBLE`, `fin_sec_value DOUBLE`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, trade_date)` | `(trade_date, instrument_id)` | `trade_date` (EOD / T+1 pre-open) | 1 qtr × 1,000 stocks |
| `flow.equity_northbound_holding_1d` | `instrument_id VARCHAR NOT NULL`, `trade_date DATE NOT NULL` (holding snapshot date), `pub_date DATE NOT NULL` (actual disclosure date: `trade_date` if `<=2024-08-17`, else 5th Stock Connect open day of next quarter), `pub_date_source VARCHAR NOT NULL` (`daily_eod`/`exchange_link_5th_open_day`), `link_id INTEGER NOT NULL` (`310001`/`310002`), `share_number DOUBLE`, `share_ratio DOUBLE`, `market_cap DOUBLE`, `change_shares DOUBLE`, `change_ratio DOUBLE`, `disclosure_freq VARCHAR NOT NULL` (`daily`/`quarterly`), `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, trade_date)` | `(pub_date, trade_date, instrument_id)` | **`pub_date`** (never `trade_date` for quarterly rows!) | `(day window, id > last_id)` LIMIT 5000 |
| `flow.event_billboard_daily` | `trade_date DATE NOT NULL`, `instrument_id VARCHAR NOT NULL`, `abnormal_code VARCHAR NOT NULL`, `direction VARCHAR NOT NULL`, `rank INTEGER NOT NULL`, `sales_depart_name VARCHAR NOT NULL`, `abnormal_name VARCHAR`, `buy_value DOUBLE`, `buy_rate DOUBLE`, `sell_value DOUBLE`, `sell_rate DOUBLE`, `total_value DOUBLE`, `net_value DOUBLE`, `amount DOUBLE`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(trade_date, instrument_id, abnormal_code, direction, rank, sales_depart_name)` | `(trade_date, instrument_id)` | `trade_date` (EOD) | 1 qtr `get_billboard_list(None, ...)` |

### 4.3 Tier 3 — `corp` Schema (11 Tables)

| Table | Exact Columns & DuckDB Types | Primary Key | Sort Key | PIT Key | Pagination Cursor |
| --- | --- | --- | --- | --- | --- |
| `corp.corporate_dividend_events` | `instrument_id VARCHAR NOT NULL`, `source_record_id BIGINT NOT NULL`, `lifecycle_stage VARCHAR NOT NULL` (`board_plan`/`shareholders_plan`/`implementation`/`cancel`), `pub_date DATE NOT NULL` (exact stage publication date), `report_date DATE`, `bonus_type VARCHAR`, `stage_progress VARCHAR NOT NULL`, `cash_dividend_per_10 DOUBLE`, `bonus_share_per_10 DOUBLE`, `transfer_share_per_10 DOUBLE`, `bonus_amount_rmb DOUBLE` (`NULL` pre-implementation), `board_plan_pub_date DATE`, `shareholders_plan_pub_date DATE` (`NULL` at `board_plan`), `implementation_pub_date DATE` (`NULL` pre-implementation), `bonus_cancel_pub_date DATE` (`NULL` unless `cancel`), `registration_date DATE` (`NULL` pre-implementation), `ex_dividend_date DATE` (`NULL` pre-implementation), `bonus_date DATE` (`NULL` pre-implementation), `extra_json VARCHAR`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, source_record_id, lifecycle_stage)` | `(pub_date, instrument_id)` | `pub_date` (stage-projected) | Union of 4 stage pub-date cols × `(id > last_id)` LIMIT 5000 |
| `corp.corporate_capital_change_events` | `instrument_id VARCHAR NOT NULL`, `source_record_id BIGINT NOT NULL`, `pub_date DATE NOT NULL`, `change_date DATE`, `change_reason_id VARCHAR`, `change_reason VARCHAR`, `share_total DOUBLE`, `share_non_trade DOUBLE`, `share_limited DOUBLE`, `share_trade DOUBLE` (`share_trade_total`), `share_rmb DOUBLE`, `share_b DOUBLE`, `share_h DOUBLE`, `share_management DOUBLE`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, source_record_id, pub_date)` | `(pub_date, instrument_id)` | `pub_date` | `(pub_date window, id > last_id)` LIMIT 5000 |
| `corp.corporate_rights_issue_events` | *(Provisional — `PENDING_JY_RECOVERY`)* `instrument_id VARCHAR NOT NULL`, `source_record_id BIGINT NOT NULL`, `lifecycle_stage VARCHAR NOT NULL` (`initial_plan`/`shareholder_meeting`/`regulatory_decision`/`prospectus`/`implementation_result`), `pub_date DATE NOT NULL` (stage pub date), `plan_year DATE`, `advance_date DATE`, `shareholder_meeting_pub_date DATE`, `decision_pub_date DATE`, `prospectus_pub_date DATE`, `planned_ratio DOUBLE`, `actual_ratio DOUBLE` (`NULL` pre-result), `price DOUBLE` (`NULL` pre-prospectus), `base_shares DOUBLE`, `planned_volume DOUBLE`, `actual_volume DOUBLE` (`NULL` pre-result), `proceeds DOUBLE` (`NULL` pre-result), `right_registration_date DATE` (`NULL` pre-prospectus), `ex_right_date DATE` (`NULL` pre-prospectus), `pay_start_date DATE` (`NULL` pre-prospectus), `pay_end_date DATE` (`NULL` pre-prospectus), `list_date DATE` (`NULL` pre-result), `event_procedure_code VARCHAR`, `extra_json VARCHAR`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, source_record_id, lifecycle_stage)` | `(pub_date, instrument_id)` | `pub_date` (stage-projected) | Union of stage pub-date cols × `(ID > last_id)` (`jy`) |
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
| `alt.equity_analyst_consensus_1d` | *(Provisional — `PENDING_JY_RECOVERY`)* `instrument_id VARCHAR NOT NULL`, `asof_date DATE NOT NULL`, `forecast_year_level VARCHAR NOT NULL`, `source_record_id BIGINT NOT NULL`, `report_writing_date DATE`, `forecast_year DATE`, `eps_avg DOUBLE`, `eps_median DOUBLE`, `eps_min DOUBLE`, `eps_max DOUBLE`, `eps_sd DOUBLE`, `eps_inst_count DOUBLE`, `np_avg DOUBLE`, `np_median DOUBLE`, `np_min DOUBLE`, `np_max DOUBLE`, `np_sd DOUBLE`, `np_inst_count DOUBLE`, `roe_avg DOUBLE`, `roe_median DOUBLE`, `roe_sd DOUBLE`, `roe_inst_count DOUBLE`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, asof_date, forecast_year_level)` | `(asof_date, instrument_id)` | `asof_date` | `(asof_date window, ID > last_id)` (`jy`) |
| `alt.event_analyst_reports` | *(Provisional — `PENDING_JY_RECOVERY`)* `instrument_id VARCHAR NOT NULL`, `source_table VARCHAR NOT NULL`, `source_record_id BIGINT NOT NULL`, `pub_date DATE NOT NULL`, `announced_at_utc TIMESTAMPTZ`, `writing_date DATE`, `forecast_year INTEGER`, `org_code VARCHAR`, `org_name VARCHAR`, `title VARCHAR`, `eps DOUBLE`, `bps DOUBLE`, `ocfps DOUBLE`, `net_profit DOUBLE`, `p_net_profit DOUBLE`, `roe DOUBLE`, `roa DOUBLE`, `pe DOUBLE`, `pb DOUBLE`, `ps DOUBLE`, `yoy_np DOUBLE`, `yoy_op_income DOUBLE`, `target_price DOUBLE`, `rating_code VARCHAR`, `rating_name VARCHAR`, `extra_json VARCHAR`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, source_table, source_record_id, pub_date)` | `(pub_date, instrument_id)` | `pub_date` (`announced_at_utc` if present) | `(ReleaseTime/WritingDate window, ID > last_id)` (`jy`) |
| `alt.event_earnings_forecast` | `instrument_id VARCHAR NOT NULL`, `source_record_id BIGINT NOT NULL`, `pub_date DATE NOT NULL`, `report_date DATE` (`end_date`), `report_type_id INTEGER`, `report_type VARCHAR`, `forecast_type_id INTEGER` (`type_id`), `forecast_type VARCHAR` (`type`), `profit_min DOUBLE`, `profit_max DOUBLE`, `profit_last DOUBLE`, `change_min DOUBLE` (`profit_ratio_min`), `change_max DOUBLE` (`profit_ratio_max`), `content VARCHAR`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, source_record_id, pub_date)` | `(pub_date, instrument_id)` | `pub_date` | `(pub_date window, id > last_id)` LIMIT 5000 |
| `alt.event_audit_opinion` | `instrument_id VARCHAR NOT NULL`, `source_record_id BIGINT NOT NULL`, `pub_date DATE NOT NULL`, `report_date DATE` (`end_date`), `report_type INTEGER`, `opinion_type_id INTEGER`, `opinion_type VARCHAR`, `accounting_firm VARCHAR`, `accountant VARCHAR`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, source_record_id, pub_date)` | `(pub_date, instrument_id)` | `pub_date` | `(pub_date window, id > last_id)` LIMIT 5000 |
| `alt.event_management_appointment` | `instrument_id VARCHAR NOT NULL`, `source_record_id BIGINT NOT NULL`, `pub_date DATE NOT NULL`, `person_id VARCHAR`, `person_name VARCHAR` (`name`), `title_class_id VARCHAR`, `title_class VARCHAR`, `title VARCHAR`, `start_date DATE`, `leave_date DATE`, `leave_reason VARCHAR`, `on_job VARCHAR`, `extra_json VARCHAR`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, source_record_id, pub_date)` | `(pub_date, instrument_id)` | `pub_date` | `(pub_date window, id > last_id)` LIMIT 5000 |
| `alt.event_employee_info` | `instrument_id VARCHAR NOT NULL`, `source_record_id BIGINT NOT NULL`, `pub_date DATE NOT NULL`, `end_date DATE`, `employee DOUBLE`, `retirement DOUBLE`, `graduate_rate DOUBLE`, `college_rate DOUBLE`, `middle_rate DOUBLE`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, source_record_id, pub_date)` | `(pub_date, instrument_id)` | `pub_date` (quarantine `<1990-01-01`) | `(pub_date window, id > last_id)` LIMIT 5000 |
| `alt.event_restructuring` | *(Provisional — `PENDING_JY_RECOVERY`)* `instrument_id VARCHAR NOT NULL`, `source_table VARCHAR NOT NULL`, `source_record_id BIGINT NOT NULL`, `pub_date DATE NOT NULL`, `event_date DATE`, `event_type VARCHAR`, `title VARCHAR`, `initial_amount DOUBLE`, `final_amount DOUBLE`, `extra_json VARCHAR`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, source_table, source_record_id, pub_date)` | `(pub_date, instrument_id)` | `pub_date` | `(pub_date window, ID > last_id)` (`jy`) |
| `alt.macro_indicator_events` | `indicator_id VARCHAR NOT NULL`, `source_table VARCHAR NOT NULL`, `source_record_id BIGINT NOT NULL`, `event_date DATE NOT NULL` (observation day or `stat_month` end), `pub_date DATE NOT NULL` (verifiable release date ONLY; unmatched quarantined fail-closed), `announced_at_utc TIMESTAMPTZ`, `pub_date_source VARCHAR NOT NULL` (`native_day`/`official_calendar`), `area_code VARCHAR`, `term_id VARCHAR`, `currency_id VARCHAR`, `value DOUBLE`, `yoy DOUBLE`, `mom DOUBLE`, `extra_json VARCHAR`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(source_table, source_record_id, indicator_id, pub_date)` | `(pub_date, indicator_id)` | **`pub_date`** (strict verifiable only; zero heuristic lag) | `(day/stat_month window, id > last_id)` LIMIT 5000 |
| `alt.derivatives_index_futures_1d` | `contract_id VARCHAR NOT NULL`, `trade_date DATE NOT NULL`, `product_root VARCHAR NOT NULL` (`IF`/`IH`/`IC`/`IM`), `exchange_code VARCHAR NOT NULL` (`CCFX`), `is_continuous BOOLEAN NOT NULL`, `open DOUBLE`, `high DOUBLE`, `low DOUBLE`, `close DOUBLE`, `volume DOUBLE`, `money DOUBLE`, `open_interest DOUBLE`, `list_date DATE`, `expire_date DATE`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(contract_id, trade_date)` | `(trade_date, contract_id)` | `trade_date` | 1 yr / product via `get_price` |
| `alt.derivatives_option_daily_1d` | `contract_id VARCHAR NOT NULL` (`opt.code`), `trade_date DATE NOT NULL`, `exchange_code VARCHAR NOT NULL` (`XSHG`/`XSHE`/`CCFX`), `underlying_symbol VARCHAR`, `contract_type VARCHAR` (`CO`/`PO`), `exercise_price DOUBLE`, `contract_unit DOUBLE`, `list_date DATE`, `expire_date DATE`, `pre_settle DOUBLE`, `pre_close DOUBLE`, `open DOUBLE`, `high DOUBLE`, `low DOUBLE`, `close DOUBLE`, `settle_price DOUBLE`, `volume DOUBLE`, `money DOUBLE`, `open_interest DOUBLE` (`position`), `is_adjust INTEGER`, `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(contract_id, trade_date)` | `(trade_date, contract_id)` | `trade_date` | `(date window, exchange_code IN ('XSHG','XSHE','CCFX'), id > last_id)` LIMIT 5000 |
| `alt.equity_jq_factor_data_1d` | `instrument_id VARCHAR NOT NULL`, `trade_date DATE NOT NULL`, **56 canonical `DOUBLE` JoinQuant factor columns** (Section 5.1), `source VARCHAR NOT NULL`, `data_version VARCHAR NOT NULL` | `(instrument_id, trade_date)` | `(trade_date, instrument_id)` | `trade_date` (EOD) | 1 mo × 150 stocks × 56 factors (`<=193.2k` cells) |

---

## 5. Legacy `factor_data` 100-Column Audit & Exact Column Derivation Map

Read-only audit of `<LEGACY_DUCKDB>.main.factor_data` (`8,351,994` rows, `2016-01-04 .. 2026-09-30`, `102` columns = `stock_code`, `date` + `100` feature columns) cross-referenced live against `jqfactor.get_all_factors()` (`260` catalog factors):

### 5.1 56 Authentic JoinQuant Precomputed Factors (Frozen into `alt.equity_jq_factor_data_1d`)

All **56** columns match `jqfactor.get_all_factors()` **1-to-1 by exact name** (0 deprecated, 0 renamed). Live `get_factor_values()` verification confirms **54/56** populated in `2007-06` (`roic_ttm`, `margin_stability` warm up by `2010`) and **56/56** populated in `2010`, `2016`, and `2026`.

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

### 5.2 44 Non-`jqfactor` Legacy Columns — Exact 1-to-1 Source & Derivation Rules

Per NERE-3292 Section 1.1 (no shadow copies), these 44 columns are **not** duplicated into `alt.equity_jq_factor_data_1d`; every column resolves unambiguously to its single source of truth:

| Legacy Column (Count = 44) | Canonical Table & Exact Column / Derivation Rule | Reconciliation Tolerance |
| --- | --- | --- |
| `val_market_cap`, `val_pb_ratio`, `val_pcf_ratio`, `val_pe_ratio`, `val_ps_ratio`, `val_turnover_ratio` (6) | `main.equity_valuation_1d.{market_cap, pb_ratio, pcf_ratio, pe_ratio, ps_ratio, turnover_ratio}` (exact 1-to-1 strip `val_` prefix) | `rtol=1e-4, atol=1e-6` |
| `balance_total_assets`, `balance_total_current_assets`, `balance_total_current_liability`, `balance_total_liability` (4) | `main.fundamental_balance_events.{total_assets, total_current_assets, total_current_liability, total_liability}` (latest PIT `pub_date <= trade_date`, consolidated scope) | `rtol=1e-4` |
| `cashflow_cash_equivalent_increase`, `cashflow_net_invest_cash_flow`, `cashflow_net_operate_cash_flow` (3) | `main.fundamental_cashflow_events.{cash_equivalent_increase, net_invest_cash_flow, net_operate_cash_flow}` (latest PIT `pub_date <= trade_date`, consolidated scope) | `rtol=1e-4` |
| `income_net_profit`, `income_np_parent_company_owners`, `income_operating_profit`, `income_operating_revenue`, `income_total_profit` (5) | `main.fundamental_income_events.{net_profit, np_parent_company_owners, operating_profit, operating_revenue, total_profit}` (latest PIT `pub_date <= trade_date`) | `rtol=1e-4` |
| `income_net_profit_margin` (1) | `main.fundamental_indicator_events.net_profit_margin` (or `net_profit / NULLIF(operating_revenue, 0) * 100` from `fundamental_income_events`; latest PIT `pub_date <= trade_date`) | `rtol=1e-3` |
| `indicator_gross_profit_margin`, `indicator_roa`, `indicator_roe` (3) | `main.fundamental_indicator_events.{gross_profit_margin, roa, roe}` (latest PIT `pub_date <= trade_date`) | `rtol=1e-4` |
| `valuation_{total_assets, total_current_assets, total_current_liability, total_liability}` (4) | Legacy alias of `balance_*` → `main.fundamental_balance_events.{total_assets, total_current_assets, total_current_liability, total_liability}` (only populated on 13.4% of legacy rows) | `rtol=1e-4` on non-null overlap |
| `valuation_{cash_equivalent_increase, net_invest_cash_flow, net_operate_cash_flow}` (3) | Legacy alias of `cashflow_*` → `main.fundamental_cashflow_events.{cash_equivalent_increase, net_invest_cash_flow, net_operate_cash_flow}` | `rtol=1e-4` on non-null overlap |
| `valuation_{net_profit, np_parent_company_owners, operating_profit, operating_revenue, total_profit}` (5) | Legacy alias of `income_*` → `main.fundamental_income_events.{net_profit, np_parent_company_owners, operating_profit, operating_revenue, total_profit}` | `rtol=1e-4` on non-null overlap |
| `valuation_{gross_profit_margin, net_profit_margin, roa, roe}` (4) | Legacy alias of `indicator_*` → `main.fundamental_indicator_events.{gross_profit_margin, net_profit_margin, roa, roe}` | `rtol=1e-4` on non-null overlap |
| `is_st` (1) | `main.equity_st_status_1d.is_st` (`BOOLEAN`; legacy stored lowercase string `'true'`/`'false'`) | Exact boolean match `>= 99.99%` |
| `is_new_stock` (1) | Derived from `main.ref_security_master.list_date`: **(a) Native runtime** (`slots/cn_equity_bars/universe.py`): `(open_date - list_date).days < min_listing_days` (default `60` calendar days); **(b) Legacy `factor_data` reconciliation rule** (empirically verified on 2025 full-year panel): `0 <= (trade_date - list_date).days <= 374` calendar days (`'true'` for `0..374` days, `'false'` for `>= 375` days) | Exact match `>= 99.9%` under legacy 374-day rule |
| `code`, `val_code.1`, `valuation_code.1`, `fin_code.1` (4) | Dropped — legacy pandas merge duplicate key artifacts (identical to `instrument_id` where non-null) | N/A (eliminated) |

---

## 6. Chunking Strategy, Quota/Duration/Disk Budget & Batch Pull Order

### 6.1 Canonical Batch Execution Order (`Tier 1 → Tier 2 → Tier 3 → Tier 4 → factor_data`)

Retains the parent NERE-3292 / NERE-3649 execution order strictly:
1. **Tier 1 (`main`, 4 tables)**: `ref_security_master`, `ref_trading_calendar`, `equity_st_status_1d`, `equity_industry_membership_1d` (all LIVE OK).
2. **Tier 2 (`flow`, 4 tables)**: `equity_money_flow_1d`, `equity_margin_trading_1d`, `equity_northbound_holding_1d`, `event_billboard_daily` (all LIVE OK).
3. **Tier 3 (`corp`, 11 tables)**: 10 native `finance.*` tables (LIVE OK) + `corporate_rights_issue_events` (`PENDING_JY_RECOVERY`).
4. **Tier 4 (`alt`, 10 tables)**: 7 native `finance`/`macro`/`opt`/`futures` tables (LIVE OK) + 3 `jy`-only tables (`equity_analyst_consensus_1d`, `event_analyst_reports`, `event_restructuring` — `PENDING_JY_RECOVERY`).
5. **Tier 5 (`alt.equity_jq_factor_data_1d`, 1 table)**: 56 canonical `jqfactor` columns (LIVE OK; verified `150 stocks × 1 mo × 56 factors`).

> **Leader Escalation Point (`jy` Outage)**: Advancing Tier 3–5 for the 26 live-verified tables before `jy` recovers requires explicit Leader scope sign-off splitting the 4 `PENDING_JY_RECOVERY` tables into a follow-up Spike + pull issue.

### 6.2 Per-Table Quota, Runtime & Disk Peak Estimation (`2007-01-04 .. 2026-12-14`, Calendar `2005+`)

| Tier | Target Table | Status | Pull Window | Verified Chunking Unit | Est. `api_calls` | Est. `api_raw_rows` | Est. Wall Time | Est. Parquet Peak | Est. DuckDB Delta |
| --- | --- | --- | --- | --- | --: | --: | --: | --: | --: |
| T1 | `main.ref_security_master` | LIVE | Full history | 1 chunk | 1 | 5,600 | 0.1 min | 0.3 MB | 0.5 MB |
| T1 | `main.ref_trading_calendar` | LIVE | `2005-01-01..2026-12-31` | 1 chunk | 1 | 8,035 | 0.1 min | 0.2 MB | 0.4 MB |
| T1 | `main.equity_st_status_1d` | LIVE | `2007-01-04..2026-12-14` | 1 yr × active stocks (verified) | 20 | 15,900,000 | 2 min | 45 MB | 120 MB |
| T1 | `main.equity_industry_membership_1d` | LIVE | `2007-01-04..2026-12-14` | 1 qtr / chunk (trade-day loop) | 4,860 | 15,900,000 | 35 min | 220 MB | 450 MB |
| T2 | `flow.equity_money_flow_1d` | LIVE | `2010-01-04..2026-12-14` | 1 qtr × 500 stocks (verified) | ~520 | 14,200,000 | 15 min | 1.1 GB | 1.6 GB |
| T2 | `flow.equity_margin_trading_1d` | LIVE | `2010-03-31..2026-12-14` | 1 qtr × 1,000 stocks (verified) | ~270 | 6,800,000 | 8 min | 380 MB | 580 MB |
| T2 | `flow.equity_northbound_holding_1d` | LIVE | `2017-03-17..2026-12-14` | 1 qtr / chunk (`id` cursor) | ~900 | 3,800,000 | 6 min | 140 MB | 240 MB |
| T2 | `flow.event_billboard_daily` | LIVE | `2007-01-04..2026-12-14` | 1 qtr full market (verified) | 80 | 2,800,000 | 8 min | 180 MB | 310 MB |
| T3 | `corp.corporate_dividend_events` | LIVE | `2005-01-01..2026-12-14` | 2 yr × 4 stage pub-date cols (`id` cursor) | ~160 | 550,000 | 2.5 min | 50 MB | 90 MB |
| T3 | `corp.corporate_capital_change_events` | LIVE | `2005-01-01..2026-12-14` | 2 yr / chunk (`id` cursor) | ~60 | 260,000 | 1 min | 25 MB | 45 MB |
| T3 | `corp.corporate_rights_issue_events` | `PENDING_JY` | `2005-01-01..2026-12-14` | 5 yr × stage pub-date cols (`jy` `ID`) | ~15 | ~1,200 | 0.5 min | 0.5 MB | 1 MB |
| T3 | `corp.corporate_unlock_events` | LIVE | `2007-01-01..2026-12-14` | 2 yr / chunk (`id` cursor) | ~25 | 100,000 | 0.5 min | 12 MB | 20 MB |
| T3 | `corp.corporate_pledge_events` | LIVE | `2005-01-01..2026-12-14` | 2 yr / chunk (`id` cursor) | ~50 | 220,000 | 1 min | 25 MB | 45 MB |
| T3 | `corp.corporate_freeze_events` | LIVE | `2005-01-01..2026-12-14` | 5 yr / chunk (`id` cursor) | ~10 | 24,000 | 0.3 min | 4 MB | 8 MB |
| T3 | `corp.shareholder_count_events` | LIVE | `2005-01-01..2026-12-14` | 2 yr / chunk (`id` cursor) | ~110 | 520,000 | 1.5 min | 20 MB | 35 MB |
| T3 | `corp.shareholder_top10_events` | LIVE | `2005-01-01..2026-12-14` | 1 yr / scope (`id` cursor) | ~2,600 | 11,500,000 | 18 min | 650 MB | 1.1 GB |
| T3 | `corp.shareholder_change_events` | LIVE | `2009-01-01..2026-12-14` | 2 yr / chunk (`id` cursor) | ~115 | 550,000 | 1.5 min | 40 MB | 70 MB |
| T3 | `corp.fund_holding_events` | LIVE | `2005-01-01..2026-12-14` | 1 qtr / chunk (`id` cursor) | ~5,500 | 25,000,000 | 35 min | 1.4 GB | 2.2 GB |
| T3 | `corp.fund_share_1d` | LIVE | `2007-08-20..2026-12-14` | 1 yr / chunk (`id` cursor) | ~700 | 3,400,000 | 6 min | 110 MB | 190 MB |
| T4 | `alt.equity_analyst_consensus_1d` | `PENDING_JY` | `2007-01-01..2026-12-14` | 1 mo / chunk (`jy` `ID`) | ~12,000 | ~35,000,000 | 90 min | 2.6 GB | 4.2 GB |
| T4 | `alt.event_analyst_reports` | `PENDING_JY` | `2007-01-01..2026-12-14` | 1 qtr / chunk (`jy` `ID`) | ~2,200 | ~6,500,000 | 25 min | 850 MB | 1.4 GB |
| T4 | `alt.event_earnings_forecast` | LIVE | `2005-01-01..2026-12-14` | 2 yr / chunk (`id` cursor) | ~40 | 160,000 | 1 min | 35 MB | 60 MB |
| T4 | `alt.event_audit_opinion` | LIVE | `2005-01-01..2026-12-14` | 2 yr / chunk (`id` cursor) | ~75 | 350,000 | 1.5 min | 25 MB | 45 MB |
| T4 | `alt.event_management_appointment` | LIVE | `2005-01-01..2026-12-14` | 1 yr / chunk (`id` cursor) | ~230 | 1,100,000 | 4 min | 180 MB | 300 MB |
| T4 | `alt.event_employee_info` | LIVE | `2006-01-01..2026-12-14` | 2 yr / chunk (`id` cursor) | ~40 | 150,000 | 1 min | 10 MB | 20 MB |
| T4 | `alt.event_restructuring` | `PENDING_JY` | `2007-01-01..2026-12-14` | 1 yr / source (`jy` `ID`) | ~100 | ~250,000 | 3 min | 60 MB | 100 MB |
| T4 | `alt.macro_indicator_events` | LIVE | `2005-01-01..2026-12-14` | 1 yr / table (`id` cursor) | ~60 | 220,000 | 1 min | 15 MB | 25 MB |
| T4 | `alt.derivatives_index_futures_1d` | LIVE | `2010-04-16..2026-12-14` | 1 yr / product (`get_price`) | ~70 | 220,000 | 2 min | 15 MB | 25 MB |
| T4 | `alt.derivatives_option_daily_1d` | LIVE | `2015-02-09..2026-12-14` | 1 mo / chunk (`id` cursor) | ~1,100 | 4,800,000 | 12 min | 350 MB | 580 MB |
| T5 | `alt.equity_jq_factor_data_1d` | LIVE | `2007-01-04..2026-12-14` | **1 mo × 150 stocks × 56 factors** (verified `<=193.2k` cells) | ~6,500 | 15,900,000 | 220 min | 4.8 GB | 6.8 GB |
| **Subtotal (26 LIVE Native Tables)** | | | | | **~24,097** | **~124.4M** | **~6.4 hr** | **~9.8 GB** | **~14.9 GB** |
| **Total (All 30 Tables incl. 4 `PENDING_JY`)** | | | | | **~38,412** | **~166.2M** | **~8.4 hr** | **~13.3 GB** | **~20.6 GB** |

### 6.3 Operational Execution Guardrails

- **Orchestration**: Single-kernel rolling notebook via `NERE-3650` (`<= 4` task-owned remote files, verify Parquet SHA-256 + row count locally before deleting remote files, stop window immediately on HTTP 429 / quota keyword or 2 consecutive failures, zero-residue `audit_remote` at window close).
- **Disk Floor**: Maintain `>= 15 GiB` free on local host and `>= 40 GiB` free on `<TARGET_DUCKDB>` volume (`~20.6 GB` DuckDB delta + `~13.3 GB` staging Parquet peak, reclaimable after verified DuckDB load + overlap reconciliation).
- **Egress**: Verify `joinquant.com -> DIRECT` before every extraction window.

---

## 7. Overlap Reconciliation Baseline Plan (All 30 Tables Individually vs. `<LEGACY_DUCKDB>`)

Reconciliation compares `<TARGET_DUCKDB>` against read-only `<LEGACY_DUCKDB>` across each table's exact overlap window. Unless noted otherwise, **coverage denominator** = distinct keys in `<LEGACY_DUCKDB>` within the overlap window (after excluding documented quarantine/divergence rows), and every numeric check runs on the inner-joined non-null key intersection.

| Target Table | Legacy Source Table(s) | Overlap Window | Exact Join Key | Compared Columns | Pass Threshold & Denominator | Legitimate Excluded Divergences |
| --- | --- | --- | --- | --- | --- | --- |
| `main.ref_security_master` | `main.security_master` | Full stock set (`<= 2026-09-30` IPOs) | `instrument_id = stock_code` | `list_date = start_date`, `delist_date = end_date` (`NULL` ↔ `2200-01-01`), `display_name` | `100%` key recall on legacy stocks; `0` `list_date` diffs | Post-`2026-09-30` IPOs / delistings & ticker renames |
| `main.ref_trading_calendar` | `main.trading_calendar` | `2016-01-04..2026-09-30` | `(calendar_id, trade_date = date)` | `is_open` | `0` mismatches over `3,923` overlap days (already verified `0/3,923`) | Target extends to `2005-01-01..2026-12-31+` |
| `main.equity_st_status_1d` | `main.historical_st_daily` | `2016-01-04..2026-09-30` | `(instrument_id = stock_code, trade_date = date)` | `is_st` | Key recall `>= 99.9%` of legacy rows; exact boolean match `>= 99.99%` | Delisted post-final-day edge rows |
| `main.equity_industry_membership_1d` | `main.industry_membership` | `2016-01-04..2021-12-10` (strict SW) & `2021-12-13..2026-09-30` (`zjw` only) | `(instrument_id = stock_code, trade_date = date)` | `sw_l1_code`, `sw_l2_code`, `zjw_code` | Pre-`2021-12-13`: all 3 codes `>= 99.5%` match; post-`2021-12-13`: `zjw_code >= 99.5%` | Legacy froze 28-code `sw_2014` after `2021-12-13`; live JQ switches to 31-code `sw_2021` on `2021-12-13` |
| `flow.equity_money_flow_1d` | `main.money_flow_daily` | `2016-01-04..2026-09-30` | `(instrument_id = stock_code, trade_date = date)` | `change_pct`, `net_amount_{main,xl,l,m,s}`, `net_pct_{main,xl,l,m,s}` (11 cols) | Key recall `>= 99.9%` of legacy rows; `rtol=1e-5, atol=1e-4` on `>= 99.9%` cells | Provider retrospective revisions `< 0.1%` |
| `flow.equity_margin_trading_1d` | `main.margin_trading_daily` | `2016-01-04..2026-09-29` | `(instrument_id = stock_code, trade_date = date)` | `fin_value`, `fin_buy_value`, `fin_refund_value`, `sec_value`, `sec_sell_value`, `sec_refund_value`, `fin_sec_value` | Key recall `>= 99.9%` of legacy rows; `rtol=1e-5, atol=1e-2` | Vendor corrections `< 0.1%` |
| `flow.equity_northbound_holding_1d` | `main.northbound_holding_daily` | `2019-01-02..2026-06-30` | `(instrument_id = stock_code, trade_date = date)` | `share_number`, `share_ratio` | Key recall `>= 99.5%`; `rtol=1e-5, atol=1e-4`; assert `0` non-quarter-end `trade_date` after `2024-08-17` and `pub_date > trade_date` for all quarterly rows | `market_cap`/`change_*` nullable; legacy lacked `pub_date` separation |
| `flow.event_billboard_daily` | `main.billboard_events` | `2016-01-04..2026-09-30` | `(trade_date = date, instrument_id = stock_code, abnormal_code, direction, rank, sales_depart_name)` | `buy_value`, `sell_value`, `total_value`, `net_value`, `amount` | Key recall `>= 99.5%` of legacy rows; `rtol=1e-5, atol=1e-2` | Minor whitespace/encoding normalization in `sales_depart_name` |
| `corp.corporate_dividend_events` | `main.dividend_events` + `main.dividend_plan_lifecycle_events` | `2016-01-01..2026-06-30` (`report_date` / `pub_date`) | `(instrument_id = stock_code, report_date, lifecycle_stage)` (projected against legacy `implementation_pub_date` / `board_plan_pub_date`) | `cash_dividend_per_10 = bonus_ratio_rmb`, `bonus_share_per_10 = dividend_ratio`, `transfer_share_per_10 = transfer_ratio`, `ex_dividend_date = a_ex_dividend_date` (on `implementation` rows) | `>= 99.0%` key recall on implemented plans; `rtol=1e-4`; `0` future-stage fields non-null on `board_plan` rows | Multi-stage split eliminates legacy single-row future-field look-ahead |
| `corp.corporate_capital_change_events` | `main.capital_change_events` | `2016-01-01..2026-09-30` (`pub_date`) | `(instrument_id = stock_code, pub_date, change_date)` | `share_total`, `share_non_trade`, `share_limited`, `share_trade = share_trade_total` | Key recall `>= 99.0%` of legacy rows; `rtol=1e-4` | Target adds `source_record_id` to preserve same-day revisions |
| `corp.corporate_rights_issue_events` | `main.rights_issue_events` | `2016-01-16..2021-04-30` (`initial_info_pub_date`; extend on `jy` recovery) | `(instrument_id = stock_code, source_record_id = CAST(source_id AS BIGINT))` | `planned_ratio`, `actual_ratio`, `price`, `proceeds`, `ex_right_date`, `list_date` (on respective stage rows) | `>= 99.0%` recall of `102` legacy events; `rtol=1e-4`; `0` actual values leaked onto `initial_plan` rows | Multi-stage split separates planned vs actual fields; `PENDING_JY_RECOVERY` |
| `corp.corporate_unlock_events` | `main.limited_share_unlock_events` | `2016-01-04..2026-09-30` (`pub_date`) | `(instrument_id = stock_code, pub_date, shareholder_name, expected_unlock_date = expected_unlimited_date)` | `expected_num = expected_unlimited_number`, `actual_num = actual_unlimited_number`, `actual_ratio = actual_unlimited_ratio` | Key recall `>= 99.0%` of `limited_share_unlock_events`; `rtol=1e-4` | `locked_shares_events` lacks `pub_date` and is excluded from PIT event stream |
| `corp.corporate_pledge_events` | `main.shares_pledge_events` | `2016-01-04..2026-09-30` (`pub_date`) | `(instrument_id = stock_code, pub_date, pledgor, start_date)` | `pledge_number`, `pledge_total_ratio`, `unpledged_number` | Key recall `>= 99.0%` of legacy rows; `rtol=1e-4` | Target preserves `source_record_id` for multiple same-day pledges |
| `corp.corporate_freeze_events` | `main.shares_frozen_events` | `2016-01-04..2026-09-30` (`pub_date`) | `(instrument_id = stock_code, pub_date, frozen_person, start_date)` | `frozen_number`, `frozen_total_ratio`, `unfrozen_number` | Key recall `>= 99.0%` of legacy rows; `rtol=1e-4` | Target preserves `source_record_id` |
| `corp.shareholder_count_events` | `main.holder_num` | `2016-01-04..2026-09-29` (`pub_date`) | `(instrument_id = stock_code, pub_date, end_date)` | `share_holders`, `a_share_holders`, `b_share_holders`, `h_share_holders` | Key recall `>= 99.5%` of legacy non-null-`pub_date` rows; `rtol=1e-5` | Legacy rows with `pub_date IS NULL` quarantined in target |
| `corp.shareholder_top10_events` | `main.shareholder_top10_events` + `main.shareholder_provider_revisions` | `2016-01-01..2026-09-30` (`pub_date`) | `(instrument_id = stock_code, pub_date, end_date, holder_scope, holder_rank)` | `shareholder_name`, `share_number`, `share_ratio` | Key recall `>= 99.0%` of legacy rows; `rtol=1e-4` | Legacy `shareholder_structure` aggregates are derivable from detail rows |
| `corp.shareholder_change_events` | `main.shareholder_share_change_events` | `2019-01-02..2026-09-30` (`pub_date`) | `(instrument_id = stock_code, pub_date, end_date, shareholder_name)` | `change_type = type`, `change_number`, `change_ratio`, `price_ceiling`, `after_change_ratio` | Key recall `>= 99.0%` of legacy rows; `rtol=1e-4` | Target adds `source_record_id` |
| `corp.fund_holding_events` | `main.fund_portfolio_stock_events` | `2016-01-20..2026-08-31` (`pub_date`) | `(fund_code, instrument_id = stock_code, report_end_date, pub_date, report_type_id)` | `rank`, `shares`, `market_cap`, `proportion` | Key recall `>= 99.0%` of legacy A-share rows (`is_a_share=TRUE`); `rtol=1e-4` | Target also stores normalized `raw_symbol` + `is_a_share` flag |
| `corp.fund_share_1d` | `main.regime_all_a_fund_share_daily_events` | `2016-01-04..2026-09-30` (`trade_date = observation_date`) | `(fund_code, trade_date = observation_date)` | `shares`, `exchange_code` | Key recall `>= 99.5%` of legacy rows; `rtol=1e-5` | Minor post-`2026-09-30` extension |
| `alt.equity_analyst_consensus_1d` | `main.regime_all_a_analyst_consensus_daily` | `2016-01-01..2026-09-30` (`asof_date`) | `(instrument_id = stock_code, asof_date, forecast_year_level)` | `eps_{avg,median,min,max,sd,inst_count}`, `np_{avg,median,min,max,sd,inst_count}`, `roe_{avg,median,sd,inst_count}` | Key recall `>= 99.0%` of legacy rows; `rtol=1e-4` | `PENDING_JY_RECOVERY` |
| `alt.event_analyst_reports` | `main.regime_all_a_analyst_events` | `2016-01-04..2026-09-30` (`pub_date = availability_date`) | `(instrument_id = stock_code, source_table, source_record_id = CAST(json_extract_string(details_json,'$.ID') AS BIGINT))` | `eps`, `net_profit`, `roe`, `target_price`, `rating_code` (extracted from legacy `details_json`) | Key recall `>= 99.0%` of legacy rows; `rtol=1e-4` | `PENDING_JY_RECOVERY`; structured columns promoted out of `details_json` |
| `alt.event_earnings_forecast` | `main.earnings_forecast_events` | `2016-01-01..2026-09-29` (`pub_date`) | `(instrument_id = stock_code, pub_date, report_date)` | `forecast_type_id = forecast_type`, `profit_min`, `profit_max`, `profit_last`, `change_min`, `change_max` | Key recall `>= 99.0%` of legacy rows; `rtol=1e-4` | Target adds `source_record_id` & `report_type_id` |
| `alt.event_audit_opinion` | `main.audit_opinion_events` | `2016-01-04..2026-08-31` (`pub_date`) | `(instrument_id = stock_code, pub_date, report_date, report_type)` | `opinion_type_id`, `opinion_type`, `accounting_firm` | Key recall `>= 99.5%` of legacy rows; exact `opinion_type_id` match `>= 99.9%` | Target uses `finance.STK_AUDIT_OPINION` canonical IDs |
| `alt.event_management_appointment` | `main.management_appointment_events` | `2016-02-24..2026-09-30` (`pub_date`) | `(instrument_id = stock_code, pub_date, person_id, title)` | `person_name`, `title_class_id`, `start_date`, `leave_date`, `on_job` | Key recall `>= 99.0%` of legacy rows; exact date match `>= 99.5%` | Extra biographical fields folded into `extra_json` |
| `alt.event_employee_info` | `main.employee_info_events` | `2016-01-16..2026-09-24` (`pub_date`) | `(instrument_id = stock_code, pub_date, end_date)` | `employee`, `retirement`, `graduate_rate`, `college_rate`, `middle_rate` | Key recall `>= 99.5%` of legacy valid-`pub_date` rows; `rtol=1e-4` | 2 sentinel `pub_date < 1990-01-01` rows quarantined in target |
| `alt.event_restructuring` | `main.corporate_restructuring_events` + `main.regime_all_a_restructuring_announcement_events` | `2016-01-04..2025-07-24` (`pub_date` / `availability_date`) | `(instrument_id = stock_code, source_table, source_record_id)` | `pub_date`, `event_date`, `initial_amount`, `final_amount`, `title` | Key recall `>= 99.0%` of legacy rows; `rtol=1e-4` | `PENDING_JY_RECOVERY`; unified 3 `jy` tables into 1 schema |
| `alt.macro_indicator_events` | `main.regime_factor1_macro_events` | `2016-01-09..2026-09-30` | `(source_table, source_record_id = CAST(json_extract_string(details_json,'$.id') AS BIGINT))` | `event_date`, `value`, `yoy`, `mom` (vs legacy `details_json`); `pub_date = availability_date` on `MAC_STATS_REPORT_CALENDAR` | `>= 99.5%` match on `MAC_LEND_RATE` & `MAC_STATS_REPORT_CALENDAR`; `>= 99.0%` on calendar-matched monthly rows; `rtol=1e-5` | Legacy had `availability_date IS NULL` on monthly series; target quarantines any row without verifiable `pub_date` |
| `alt.derivatives_index_futures_1d` | `main.regime_factor1_index_futures_daily` + `main.regime_factor1_derivatives_daily` (`jy.SIF_FinancefutureQuote`) | `2016-01-04..2026-09-30` (`trade_date = event_date`) | `(contract_id, trade_date)` | `open`, `high`, `low`, `close`, `volume`, `money`, `open_interest` | Key recall `>= 99.5%` on CFFEX `IF/IH/IC/IM` contracts; OHLC `rtol=1e-4`, volume/OI `rtol=1e-3` | Native `get_price(futures)` replaces `jy.SIF_FinancefutureQuote` (includes continuous `9999` series) |
| `alt.derivatives_option_daily_1d` | `main.regime_factor1_derivatives_daily` (`jy.Opt_DailyQuote`) + `main.regime_factor1_option_contract_events` | `2016-01-04..2026-09-30` (`trade_date = event_date`) | `(contract_id, trade_date)` (mapped via `trading_code` / `code`) | `open`, `high`, `low`, `close`, `settle_price`, `volume`, `open_interest`, `exercise_price` | Key recall `>= 99.0%` on `XSHG/XSHE/CCFX` equity & index options; price `rtol=1e-4` | Native `opt.OPT_DAILY_PRICE` + `opt.OPT_CONTRACT_INFO` replaces `jy.Opt_*`; commodity options excluded |
| `alt.equity_jq_factor_data_1d` | `main.factor_data` | `2016-01-04..2026-09-30` | `(instrument_id = stock_code, trade_date = CAST(date AS DATE))` | All **56** matched `jqfactor` columns (Section 5.1) | Key recall `>= 99.5%` of legacy rows; `rtol=1e-4, atol=1e-6` on `>= 99.5%` non-null cells (10 cross-section dates × all stocks + 50-stock full time series) | Remaining 44 legacy columns verified against Section 5.2 canonical tables (`equity_valuation_1d`, `fundamental_*`, `equity_st_status_1d`, `ref_security_master`) |
