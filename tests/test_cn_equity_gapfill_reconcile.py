"""Unit tests for the 25-table CN equity gap-fill read-only overlap reconciler (NERE-3669)."""
from __future__ import annotations

import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from typing import Any
import warnings

import duckdb
import numpy as np
import pandas as pd
import pytest

from data_pipeline.loaders import cn_equity_gapfill_reconcile as rec


# ---- 1. CE4: Pre-join 1-to-1 primary key uniqueness fail-closed ----


@pytest.mark.parametrize("dup_side", ["target", "legacy", "both"])
def test_ce4_duplicate_join_keys_fail_closed(dup_side: str) -> None:
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE TABLE main.t_events (source_table VARCHAR, source_record_id BIGINT, "
            "indicator_id VARCHAR, pub_date DATE, value DOUBLE)"
        )
        l_conn.execute(
            "CREATE TABLE main.l_events (source_table VARCHAR, source_record_id BIGINT, "
            "indicator_id VARCHAR, availability_date DATE, value DOUBLE)"
        )
        t_rows = [("SERIES_A", 1, "m1", "2024-02-09", 101.2)]
        l_rows = [("SERIES_A", 1, "m1", "2024-02-09", 101.2)]
        if dup_side in ("target", "both"):
            t_rows.append(("SERIES_A", 1, "m1", "2024-02-09", 101.2))
        if dup_side in ("legacy", "both"):
            l_rows.append(("SERIES_A", 1, "m1", "2024-02-09", 101.2))
        t_conn.executemany("INSERT INTO main.t_events VALUES (?,?,?,?,?)", t_rows)
        l_conn.executemany("INSERT INTO main.l_events VALUES (?,?,?,?,?)", l_rows)
        spec = rec.ReconcileSpec(
            "main.t_events",
            "main.l_events",
            "2024-01-01",
            "2024-12-31",
            ("source_table", "source_record_id", "indicator_id", ("pub_date", "availability_date")),
            value_columns=("value",),
            require_unique_keys=True,
        )
        report = rec.reconcile_table(t_conn, l_conn, spec)
    assert report.passed is False
    assert "duplicate_join_keys" in report.reasons
    assert (report.special_metrics["target_duplicate_rows"] > 0) == (dup_side in ("target", "both"))
    assert (report.special_metrics["legacy_duplicate_rows"] > 0) == (dup_side in ("legacy", "both"))


# ---- 2. P1-2: SQL uniqueness and pandas merge use identical ASCII whitespace normalization ----


@pytest.mark.parametrize("suffix", [" ", "\t", "\n", "\r", "\x0b", "\x0c"])
def test_p1_2_uniqueness_checks_same_normalized_keys_as_join(suffix: str) -> None:
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute("CREATE TABLE main.t (k VARCHAR)")
        t_conn.executemany("INSERT INTO main.t VALUES (?)", [("A",), ("A" + suffix,)])
        l_conn.execute("CREATE TABLE main.l (k VARCHAR); INSERT INTO main.l VALUES ('A')")
        spec = rec.ReconcileSpec("main.t", "main.l", None, None, ("k",))
        report = rec.reconcile_table(t_conn, l_conn, spec)
    assert report.passed is False
    assert "duplicate_join_keys" in report.reasons
    assert report.special_metrics["target_duplicate_rows"] == 1


def test_p1_2_non_ascii_whitespace_never_diverges_between_sql_and_merge() -> None:
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute("CREATE TABLE main.t (k VARCHAR)")
        t_conn.executemany("INSERT INTO main.t VALUES (?)", [("A",), ("A\u00a0",)])
        l_conn.execute("CREATE TABLE main.l (k VARCHAR); INSERT INTO main.l VALUES ('A')")
        spec = rec.ReconcileSpec("main.t", "main.l", None, None, ("k",))
        report = rec.reconcile_table(t_conn, l_conn, spec)
    assert report.passed is True
    assert report.target_distinct_keys == 2
    assert report.matched_keys == 1
    assert report.key_recall == pytest.approx(1.0)


# ---- 3. P0-6: Dividend I1 independent pub_date window scan & dual legacy merge ----


@pytest.mark.parametrize(
    "stage,report_date,leak_col,leak_val,expect_reason",
    [
        ("board_plan", None, "ex_dividend_date", "2025-06-10", "dividend_board_plan_future_field_leak"),
        ("board_plan", "2024-12-31", "ex_dividend_date", "2025-06-10", "dividend_board_plan_future_field_leak"),
        ("shareholders_plan", None, "registration_date", "2025-06-05", "dividend_shareholders_plan_future_field_leak"),
        ("cancel", None, "ex_dividend_date", "2025-06-10", "dividend_cancel_execution_field_leak"),
    ],
)
def test_p0_6_dividend_i1_scans_by_pub_date_even_with_null_report_date(
    stage: str,
    report_date: str | None,
    leak_col: str,
    leak_val: str,
    expect_reason: str,
) -> None:
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA corp; CREATE TABLE corp.corporate_dividend_events("
            "instrument_id VARCHAR, source_record_id BIGINT, report_date DATE, lifecycle_stage VARCHAR, pub_date DATE, "
            "cash_dividend_per_10 DOUBLE, bonus_share_per_10 DOUBLE, transfer_share_per_10 DOUBLE, "
            "ex_dividend_date DATE, shareholders_plan_pub_date DATE, implementation_pub_date DATE, "
            "bonus_cancel_pub_date DATE, registration_date DATE, bonus_date DATE, bonus_amount_rmb DOUBLE)"
        )
        t_conn.execute(
            "INSERT INTO corp.corporate_dividend_events(instrument_id, source_record_id, report_date, lifecycle_stage, pub_date, "
            "cash_dividend_per_10, bonus_share_per_10, transfer_share_per_10, ex_dividend_date) VALUES "
            "('000001.XSHE', 1, '2024-12-31', 'implementation', '2025-06-01', 1.0, 0.0, 0.0, '2025-06-10')"
        )
        t_conn.execute(
            f"INSERT INTO corp.corporate_dividend_events(instrument_id, source_record_id, report_date, lifecycle_stage, pub_date, {leak_col}) "
            "VALUES (?, 2, ?, ?, '2024-03-20', ?)",
            ["000001.XSHE", report_date, stage, leak_val],
        )
        l_conn.execute(
            "CREATE TABLE main.dividend_plan_lifecycle_events(stock_code VARCHAR, source_id BIGINT, report_date DATE, "
            "implementation_pub_date DATE, bonus_ratio_rmb DOUBLE, dividend_ratio DOUBLE, transfer_ratio DOUBLE, ex_dividend_date DATE)"
        )
        l_conn.execute("INSERT INTO main.dividend_plan_lifecycle_events VALUES ('000001.XSHE', 1, '2024-12-31', '2025-06-01', 1.0, 0.0, 0.0, '2025-06-10')")
        report = rec.reconcile_table(t_conn, l_conn, rec.select_specs(["corp.corporate_dividend_events"])[0])
    assert report.passed is False
    assert expect_reason in report.reasons


def test_p0_6_dividend_dual_legacy_normalizes_missing_optional_columns() -> None:
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA corp; CREATE TABLE corp.corporate_dividend_events("
            "instrument_id VARCHAR, report_date DATE, lifecycle_stage VARCHAR, pub_date DATE, "
            "cash_dividend_per_10 DOUBLE, bonus_share_per_10 DOUBLE, transfer_share_per_10 DOUBLE, "
            "ex_dividend_date DATE, shareholders_plan_pub_date DATE, implementation_pub_date DATE, "
            "bonus_cancel_pub_date DATE, registration_date DATE, bonus_date DATE, bonus_amount_rmb DOUBLE)"
        )
        t_conn.execute(
            "INSERT INTO corp.corporate_dividend_events(instrument_id, report_date, lifecycle_stage, pub_date, "
            "cash_dividend_per_10, bonus_share_per_10, transfer_share_per_10, ex_dividend_date) VALUES "
            "('000001.XSHE', '2024-12-31', 'implementation', '2025-06-01', 1.0, 0.0, 0.0, '2025-06-10'),"
            "('000002.XSHE', '2024-12-31', 'implementation', '2025-06-02', 2.0, 0.5, 0.0, '2025-06-12'),"
            "('000001.XSHE', NULL, 'board_plan', '2024-03-20', 1.0, 0.0, 0.0, NULL)"
        )
        # Primary lacks lifecycle_stage; secondary has lifecycle_stage (including board_plan) but lacks a_ex_dividend_date.
        l_conn.execute(
            "CREATE TABLE main.dividend_events(stock_code VARCHAR, report_date DATE, "
            "bonus_ratio_rmb DOUBLE, dividend_ratio DOUBLE, transfer_ratio DOUBLE, a_ex_dividend_date DATE)"
        )
        l_conn.execute("INSERT INTO main.dividend_events VALUES ('000001.XSHE', '2024-12-31', 1.0, 0.0, 0.0, '2025-06-10')")
        l_conn.execute(
            "CREATE TABLE main.dividend_plan_lifecycle_events(stock_code VARCHAR, report_date DATE, "
            "lifecycle_stage VARCHAR, bonus_ratio_rmb DOUBLE, dividend_ratio DOUBLE, transfer_ratio DOUBLE)"
        )
        l_conn.execute(
            "INSERT INTO main.dividend_plan_lifecycle_events VALUES "
            "('000002.XSHE', '2024-12-31', 'implementation', 2.0, 0.5, 0.0),"
            "('000002.XSHE', '2024-12-31', 'board_plan', 2.0, 0.5, 0.0)"
        )
        dual_spec = rec.ReconcileSpec(
            "corp.corporate_dividend_events", "main.dividend_events", "2016-01-01", "2026-06-30",
            (("instrument_id", "stock_code"), "report_date", "lifecycle_stage"),
            value_columns=(("cash_dividend_per_10", "bonus_ratio_rmb"), ("bonus_share_per_10", "dividend_ratio"), ("transfer_share_per_10", "transfer_ratio")),
            exact_columns=(("ex_dividend_date", "a_ex_dividend_date"),),
            min_recall=0.99, special_check="dividend_i1", secondary_legacy_table="main.dividend_plan_lifecycle_events",
        )
        report = rec.reconcile_table(t_conn, l_conn, dual_spec)
    assert report.passed is True
    assert report.legacy_distinct_keys == 2
    assert report.matched_keys == 2
    assert report.exact_metrics["ex_dividend_date"]["match_ratio"] == pytest.approx(1.0)


# ---- 4. P1-1: Option metadata enrichment, dedup, source_table & exchange filtering ----


def test_p1_1_option_metadata_enriches_daily_quotes_even_with_contract_id() -> None:
    cols = (
        "1.0::DOUBLE AS open, 1.0::DOUBLE AS high, 1.0::DOUBLE AS low, 1.0::DOUBLE AS \"close\", "
        "1.0::DOUBLE AS settle_price, 1.0::DOUBLE AS volume, 1.0::DOUBLE AS open_interest"
    )
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        l_conn.execute(
            f"CREATE TABLE main.regime_factor1_derivatives_daily AS "
            f"SELECT 'O1' contract_id, 'LEG1' code, 'XSHG' exchange_code, DATE '2024-01-02' event_date, {cols}"
        )
        l_conn.execute(
            "CREATE TABLE main.regime_factor1_option_contract_events AS "
            "SELECT 'LEG1' code, 'O1' trading_code, 2.5::DOUBLE exercise_price"
        )
        t_conn.execute(
            f"CREATE SCHEMA alt; CREATE TABLE alt.derivatives_option_daily_1d AS "
            f"SELECT 'O1' contract_id, 'XSHG' exchange_code, DATE '2024-01-02' trade_date, "
            f"2.5::DOUBLE exercise_price, {cols}"
        )
        report = rec.reconcile_table(t_conn, l_conn, rec.select_specs(["alt.derivatives_option_daily_1d"])[0])
    assert report.passed is True
    assert report.value_metrics["exercise_price"]["within_tol_ratio"] == pytest.approx(1.0)


def test_p1_1_option_enrichment_dedups_meta_filters_source_and_exchange() -> None:
    cols = (
        "1.0::DOUBLE AS open, 1.2::DOUBLE AS high, 0.9::DOUBLE AS low, 1.1::DOUBLE AS \"close\", "
        "1.1::DOUBLE AS settle_price, 100.0::DOUBLE AS volume, 500.0::DOUBLE AS open_interest"
    )
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        # Primary lacks contract_id, exchange_code, exercise_price; mixes option + future rows and commodity option.
        l_conn.execute(
            f"CREATE TABLE main.regime_factor1_derivatives_daily AS "
            f"SELECT 'jy.Opt_DailyQuote' source_table, 'LEG1' code, DATE '2024-01-02' event_date, {cols} "
            f"UNION ALL SELECT 'jy.Opt_DailyQuote', 'COMM1', DATE '2024-01-02', {cols} "
            f"UNION ALL SELECT 'jy.SIF_FinancefutureQuote', 'IF2406', DATE '2024-01-02', {cols}"
        )
        # Secondary has 2 rows for LEG1 (must deduplicate to avoid 1-to-N fan-out) + commodity XSGE row.
        l_conn.execute(
            "CREATE TABLE main.regime_factor1_option_contract_events AS "
            "SELECT 'LEG1' code, '10006001.XSHG' trading_code, 'XSHG' exchange_code, 2.5::DOUBLE exercise_price "
            "UNION ALL SELECT 'LEG1', '10006001.XSHG', 'XSHG', 2.5::DOUBLE "
            "UNION ALL SELECT 'COMM1', 'CU2406C', 'XSGE', 70000.0::DOUBLE"
        )
        t_conn.execute(
            f"CREATE SCHEMA alt; CREATE TABLE alt.derivatives_option_daily_1d AS "
            f"SELECT '10006001.XSHG' contract_id, 'XSHG' exchange_code, DATE '2024-01-02' trade_date, "
            f"2.5::DOUBLE exercise_price, {cols}"
        )
        report = rec.reconcile_table(t_conn, l_conn, rec.select_specs(["alt.derivatives_option_daily_1d"])[0])
    assert report.passed is True
    assert report.legacy_rows == 1
    assert report.legacy_distinct_keys == 1
    assert report.value_metrics["exercise_price"]["within_tol_ratio"] == pytest.approx(1.0)


def test_p1_1_option_enrichment_falls_back_to_contract_id_trading_code_join() -> None:
    cols = (
        "1.0::DOUBLE AS open, 1.0::DOUBLE AS high, 1.0::DOUBLE AS low, 1.0::DOUBLE AS \"close\", "
        "1.0::DOUBLE AS settle_price, 10.0::DOUBLE AS volume, 20.0::DOUBLE AS open_interest"
    )
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        l_conn.execute(
            f"CREATE TABLE main.regime_factor1_derivatives_daily AS "
            f"SELECT 'IO2406-C-3500' contract_id, 'CCFX' exchange_code, DATE '2024-01-02' event_date, {cols}"
        )
        l_conn.execute(
            "CREATE TABLE main.regime_factor1_option_contract_events AS "
            "SELECT 'IO2406-C-3500' trading_code, 3500.0::DOUBLE exercise_price"
        )
        t_conn.execute(
            f"CREATE SCHEMA alt; CREATE TABLE alt.derivatives_option_daily_1d AS "
            f"SELECT 'IO2406-C-3500' contract_id, 'CCFX' exchange_code, DATE '2024-01-02' trade_date, "
            f"3500.0::DOUBLE exercise_price, {cols}"
        )
        report = rec.reconcile_table(t_conn, l_conn, rec.select_specs(["alt.derivatives_option_daily_1d"])[0])
    assert report.passed is True
    assert report.value_metrics["exercise_price"]["within_tol_ratio"] == pytest.approx(1.0)


# ---- 5. P1-1: Index futures dual legacy + per-col rtol, top10 dual legacy, fund A-share, security master ----


def test_p1_1_index_futures_dual_legacy_column_subset_and_per_col_rtol() -> None:
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA alt; CREATE TABLE alt.derivatives_index_futures_1d ("
            "contract_id VARCHAR, trade_date DATE, open DOUBLE, high DOUBLE, low DOUBLE, "
            "close DOUBLE, volume DOUBLE, money DOUBLE, open_interest DOUBLE)"
        )
        l_conn.execute(
            "CREATE TABLE main.regime_factor1_index_futures_daily ("
            "contract_id VARCHAR, event_date DATE, open DOUBLE, high DOUBLE, low DOUBLE, "
            "close DOUBLE, volume DOUBLE, money DOUBLE, open_interest DOUBLE)"
        )
        # Secondary omits optional `money`, includes mixed source_table + non-CFFEX-index contract T2406.
        l_conn.execute(
            "CREATE TABLE main.regime_factor1_derivatives_daily ("
            "source_table VARCHAR, contract_id VARCHAR, event_date DATE, open DOUBLE, high DOUBLE, "
            "low DOUBLE, close DOUBLE, volume DOUBLE, open_interest DOUBLE)"
        )
        l_conn.execute(
            "INSERT INTO main.regime_factor1_index_futures_daily VALUES "
            "('IF2406', '2024-01-02', 3500.0, 3510.0, 3490.0, 3500.0, 1000.0, 1e8, 5000.0)"
        )
        l_conn.execute(
            "INSERT INTO main.regime_factor1_derivatives_daily VALUES "
            "('jy.SIF_FinancefutureQuote', 'IC2406', '2024-01-02', 5000.0, 5020.0, 4980.0, 5010.0, 800.0, 4000.0),"
            "('jy.SIF_FinancefutureQuote', 'T2406', '2024-01-02', 102.0, 103.0, 101.0, 102.5, 500.0, 3000.0),"
            "('jy.Opt_DailyQuote', 'IF2406_OPT', '2024-01-02', 10.0, 11.0, 9.0, 10.5, 10.0, 20.0)"
        )
        # Target: close drifts by 2/3500 (> 1e-4), while volume drifts by 0.5/1000 (<= 1e-3).
        t_conn.execute(
            "INSERT INTO alt.derivatives_index_futures_1d VALUES "
            "('IF2406', '2024-01-02', 3500.0, 3510.0, 3490.0, 3502.0, 1000.5, 1e8, 5000.0),"
            "('IC2406', '2024-01-02', 5000.0, 5020.0, 4980.0, 5010.0, 800.4, 2e8, 4000.0)"
        )
        spec = rec.select_specs(["alt.derivatives_index_futures_1d"])[0]
        report = rec.reconcile_table(t_conn, l_conn, spec)
    assert report.legacy_distinct_keys == 2
    assert report.matched_keys == 2
    assert report.passed is False
    assert "value_drift:close" in report.reasons
    assert report.value_metrics["volume"]["within_tol_ratio"] == pytest.approx(1.0)
    assert report.value_metrics["money"]["compared"] == 1


def test_p1_1_shareholder_top10_dual_legacy_normalizes_missing_optional_columns() -> None:
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA corp; CREATE TABLE corp.shareholder_top10_events ("
            "instrument_id VARCHAR, pub_date DATE, end_date DATE, holder_scope VARCHAR, "
            "holder_rank INTEGER, shareholder_name VARCHAR, share_number DOUBLE, share_ratio DOUBLE)"
        )
        t_conn.execute(
            "INSERT INTO corp.shareholder_top10_events VALUES "
            "('000001.XSHE', '2024-04-20', '2024-03-31', 'total', 1, 'HolderA', 1000.0, 10.0),"
            "('000001.XSHE', '2024-04-20', '2024-03-31', 'floating', 1, 'HolderB', 800.0, 8.0)"
        )
        l_conn.execute(
            "CREATE TABLE main.shareholder_top10_events ("
            "stock_code VARCHAR, pub_date DATE, end_date DATE, holder_scope VARCHAR, "
            "holder_rank INTEGER, shareholder_name VARCHAR, share_number DOUBLE, share_ratio DOUBLE)"
        )
        l_conn.execute(
            "INSERT INTO main.shareholder_top10_events VALUES "
            "('000001.XSHE', '2024-04-20', '2024-03-31', 'total', 1, 'HolderA', 1000.0, 10.0)"
        )
        # Secondary revision table omits optional shareholder_name.
        l_conn.execute(
            "CREATE TABLE main.shareholder_provider_revisions ("
            "stock_code VARCHAR, pub_date DATE, end_date DATE, holder_scope VARCHAR, "
            "holder_rank INTEGER, share_number DOUBLE, share_ratio DOUBLE)"
        )
        l_conn.execute(
            "INSERT INTO main.shareholder_provider_revisions VALUES "
            "('000001.XSHE', '2024-04-20', '2024-03-31', 'floating', 1, 800.0, 8.0)"
        )
        dual_top10_spec = rec.ReconcileSpec(
            "corp.shareholder_top10_events", "main.shareholder_top10_events", "2016-01-01", "2026-09-30",
            (("instrument_id", "stock_code"), "pub_date", "end_date", "holder_scope", "holder_rank"),
            value_columns=("share_number", "share_ratio"), exact_columns=("shareholder_name",),
            min_recall=0.99, date_column="pub_date", secondary_legacy_table="main.shareholder_provider_revisions",
        )
        report = rec.reconcile_table(t_conn, l_conn, dual_top10_spec)
    assert report.passed is True
    assert report.legacy_distinct_keys == 2
    assert report.matched_keys == 2


def test_p1_1_fund_holding_a_share_denominator_and_security_master_sentinel() -> None:
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA corp; CREATE TABLE corp.fund_holding_events AS "
            "SELECT 'F1' fund_code, '000001.XSHE' instrument_id, DATE '2024-03-31' report_end_date, "
            "DATE '2024-04-20' pub_date, 1 report_type_id, 1001::BIGINT source_record_id, 1 rank, 100.0 shares, 1000.0 market_cap, "
            "5.0 proportion, true is_a_share"
        )
        l_conn.execute(
            "CREATE TABLE main.fund_portfolio_stock_events AS "
            "SELECT 'F1' fund_code, unnest(['000001.XSHE', '00700.HK']) stock_code, "
            "DATE '2024-03-31' report_end_date, DATE '2024-04-20' pub_date, 1 report_type_id, "
            "unnest([1001::BIGINT, 1002::BIGINT]) source_record_id, 1 rank, 100.0 shares, 1000.0 market_cap, 5.0 proportion, unnest([true, false]) is_a_share"
        )
        fund_rep = rec.reconcile_table(t_conn, l_conn, rec.select_specs(["corp.fund_holding_events"])[0])
        assert fund_rep.passed is True
        assert fund_rep.legacy_distinct_keys == 1
        assert fund_rep.key_recall == pytest.approx(1.0)

        t_conn.execute(
            "CREATE TABLE main.ref_security_master ("
            "instrument_id VARCHAR, list_date DATE, delist_date DATE, display_name VARCHAR)"
        )
        l_conn.execute(
            "CREATE TABLE main.security_master ("
            "stock_code VARCHAR, start_date DATE, end_date DATE, display_name VARCHAR)"
        )
        t_conn.execute(
            "INSERT INTO main.ref_security_master VALUES "
            "('000001.XSHE', '1991-04-03', NULL, 'PingAnNew'),"
            "('609999.XSHG', '2026-10-15', NULL, 'PostCutoffIPO')"
        )
        l_conn.execute(
            "INSERT INTO main.security_master VALUES "
            "('000001.XSHE', '1991-04-03', '2200-01-01', 'PingAnOld')"
        )
        sec_rep = rec.reconcile_table(t_conn, l_conn, rec.select_specs(["main.ref_security_master"])[0])
        assert sec_rep.passed is True
        assert sec_rep.exact_metrics["list_date"]["match_ratio"] == pytest.approx(1.0)
        assert sec_rep.exact_metrics["delist_date"]["match_ratio"] == pytest.approx(1.0)
        assert sec_rep.exact_metrics["display_name"]["compared"] == 1
        assert sec_rep.exact_metrics["display_name"]["match_ratio"] == pytest.approx(0.0)

        # Any list_date mismatch must fail (min_ratio == 1.0).
        t_conn.execute("UPDATE main.ref_security_master SET list_date = '1991-04-04' WHERE instrument_id = '000001.XSHE'")
        bad_sec = rec.reconcile_table(t_conn, l_conn, rec.select_specs(["main.ref_security_master"])[0])
        assert bad_sec.passed is False and "exact_mismatch:list_date" in bad_sec.reasons


# ---- 6. CE5/CE6/P0-8/P1-3/P1-4/P1-5 + Preset Inventory + Read-Only CLI ----


@pytest.mark.parametrize(
    "scenario,expect_pass,expect_reason",
    [
        ("full_match", True, None),
        ("missing_5pct", False, "recall_below_threshold"),
        ("empty_target", False, "recall_below_threshold"),
        ("value_drift", False, "value_drift:val"),
        ("empty_overlap", False, "empty_overlap"),
    ],
)
def test_ce5_reconcile_tolerance_recall_and_empty_overlap(
    scenario: str, expect_pass: bool, expect_reason: str | None
) -> None:
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute("CREATE TABLE main.t_tbl (instrument_id VARCHAR, trade_date DATE, val DOUBLE, flag BOOLEAN)")
        l_conn.execute("CREATE TABLE main.l_tbl (stock_code VARCHAR, date DATE, val DOUBLE, flag VARCHAR)")
        if scenario != "empty_overlap":
            for i in range(20):
                code, l_val = f"{i:06d}.XSHE", 100.0 + i
                l_conn.execute("INSERT INTO main.l_tbl VALUES (?,?,?,?)", [code, "2025-01-02", l_val, "true" if i % 2 == 0 else "false"])
                if scenario == "empty_target" or (scenario == "missing_5pct" and i == 0):
                    continue
                t_val = l_val + 5.0 if (scenario == "value_drift" and i == 0) else l_val + 1e-6
                t_conn.execute("INSERT INTO main.t_tbl VALUES (?,?,?,?)", [code, "2025-01-02", t_val, i % 2 == 0])
        spec = rec.ReconcileSpec(
            "main.t_tbl", "main.l_tbl", "2025-01-01", "2025-01-31",
            (("instrument_id", "stock_code"), ("trade_date", "date")),
            value_columns=("val",), bool_columns=("flag",),
            min_recall=0.99, rtol=1e-4, atol=1e-5, min_within_tol_ratio=0.99,
        )
        report = rec.reconcile_table(t_conn, l_conn, spec)
    assert report.passed is expect_pass
    if expect_reason is not None:
        assert expect_reason in report.reasons
    else:
        assert report.key_recall == pytest.approx(1.0)
        assert report.value_metrics["val"]["within_tol_ratio"] == pytest.approx(1.0)
        assert report.bool_metrics["flag"]["match_ratio"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "extra_row,expect_pass,expect_reason",
    [
        (None, True, None),
        (("000001.XSHE", "2024-09-15", "2024-10-14", 1000.0, 0.01, "quarterly"), False, "northbound_non_quarter_end_after_20240817"),
        (("000001.XSHE", "2024-09-30", "2024-09-30", 1000.0, 0.01, "quarterly"), False, "northbound_quarterly_pub_date_not_after_trade_date"),
        (("000001.XSHE", "2024-09-30", "2024-09-29", 1000.0, 0.01, "quarterly"), False, "northbound_quarterly_pub_date_not_after_trade_date"),
    ],
)
def test_ce6_northbound_quarterly_invariants(
    extra_row: tuple[Any, ...] | None, expect_pass: bool, expect_reason: str | None
) -> None:
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA flow; CREATE TABLE flow.equity_northbound_holding_1d ("
            "instrument_id VARCHAR, trade_date DATE, pub_date DATE, share_number DOUBLE, "
            "share_ratio DOUBLE, disclosure_freq VARCHAR)"
        )
        l_conn.execute(
            "CREATE TABLE main.northbound_holding_daily ("
            "stock_code VARCHAR, date DATE, share_number DOUBLE, share_ratio DOUBLE)"
        )
        t_conn.execute("INSERT INTO flow.equity_northbound_holding_1d VALUES ('000001.XSHE','2024-08-16','2024-08-16',1000.0,0.01,'daily')")
        l_conn.execute("INSERT INTO main.northbound_holding_daily VALUES ('000001.XSHE','2024-08-16',1000.0,0.01)")
        if extra_row is None:
            t_conn.execute("INSERT INTO flow.equity_northbound_holding_1d VALUES ('000001.XSHE','2024-09-30','2024-10-15',1200.0,0.012,'quarterly')")
            l_conn.execute("INSERT INTO main.northbound_holding_daily VALUES ('000001.XSHE','2024-09-30',1200.0,0.012)")
        else:
            t_conn.execute("INSERT INTO flow.equity_northbound_holding_1d VALUES (?,?,?,?,?,?)", list(extra_row))
            l_conn.execute("INSERT INTO main.northbound_holding_daily VALUES (?,?,?,?)", [extra_row[0], extra_row[1], extra_row[3], extra_row[4]])
        report = rec.reconcile_table(t_conn, l_conn, rec.select_specs(["flow.equity_northbound_holding_1d"])[0])
    assert report.passed is expect_pass
    if expect_reason is not None:
        assert expect_reason in report.reasons


@pytest.mark.parametrize("extra,expect_reason", [(False, "bool_mismatch:is_open"), (True, "extra_target_keys")])
def test_p1_3_calendar_zero_difference_rejects_unpaired_values_and_extra_dates(
    extra: bool, expect_reason: str
) -> None:
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE TABLE main.ref_trading_calendar(calendar_id VARCHAR, trade_date DATE, is_open BOOLEAN); "
            "INSERT INTO main.ref_trading_calendar VALUES ('XSHG','2024-01-02',true),('XSHG','2024-01-03',true)"
        )
        l_conn.execute(
            "CREATE TABLE main.trading_calendar(calendar_id VARCHAR, date DATE, is_open BOOLEAN); "
            "INSERT INTO main.trading_calendar VALUES ('XSHG','2024-01-02',true)"
        )
        if not extra:
            l_conn.execute("INSERT INTO main.trading_calendar VALUES ('XSHG','2024-01-03',NULL)")
        report = rec.reconcile_table(t_conn, l_conn, rec.select_specs(["main.ref_trading_calendar"])[0])
    assert report.passed is False
    assert expect_reason in report.reasons


def test_p1_4_factor_value_sampling_preserves_full_window_recall_denominator() -> None:
    cols = ", ".join(f'"{c}"' for c in rec.JQ_FACTOR_56_COLUMNS)
    values = ", ".join(f"1.0::DOUBLE {col}" for col in cols.split(", "))
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        l_conn.execute(
            f"CREATE TABLE main.factor_data AS SELECT 'A' || i AS stock_code, "
            f"DATE '2024-01-01' + j::INTEGER AS date, {values} FROM range(100) a(i), range(11) b(j)"
        )
        t_conn.execute(
            f"CREATE SCHEMA alt; CREATE TABLE alt.equity_jq_factor_data_1d AS SELECT 'A' || i AS instrument_id, "
            f"DATE '2024-01-01' + j::INTEGER AS trade_date, {values} "
            "FROM range(100) a(i), range(11) b(j) WHERE i <> 99 OR j <> 9"
        )
        report = rec.reconcile_table(t_conn, l_conn, rec.select_specs(["alt.equity_jq_factor_data_1d"])[0])
    assert report.passed is True
    assert report.legacy_distinct_keys == 1100
    assert report.matched_keys == 1099
    assert report.key_recall == pytest.approx(1099 / 1100)
    assert len(report.value_metrics) == 56


def test_presets_inventory_industry_split_p1_5_and_p0_8_readonly_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Exact 26 finalized native tables -> 27 preset specs (industry split pre/post 2021-12-13; macro Option A).
    target_tables = {s.target_table for s in rec.DEFAULT_RECONCILE_SPECS}
    assert len(rec.DEFAULT_RECONCILE_SPECS) == 27
    assert len(target_tables) == 26
    assert "alt.macro_indicator_events" in target_tables
    assert len(rec.JQ_FACTOR_56_COLUMNS) == 56 and len(set(rec.JQ_FACTOR_56_COLUMNS)) == 56

    # P1-5: unknown or blank table alongside valid preset raises KeyError.
    with pytest.raises(KeyError):
        rec.select_specs(["main.ref_trading_calendar", "main.ref_trading_calender"])
    with pytest.raises(KeyError):
        rec.select_specs(["main.ref_trading_calendar", "   "])

    # Industry 2021-12-13 pre/post split.
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute("CREATE TABLE main.equity_industry_membership_1d (instrument_id VARCHAR, trade_date DATE, sw_l1_code VARCHAR, sw_l2_code VARCHAR, zjw_code VARCHAR)")
        l_conn.execute("CREATE TABLE main.industry_membership (stock_code VARCHAR, date DATE, sw_l1_code VARCHAR, sw_l2_code VARCHAR, zjw_code VARCHAR)")
        t_conn.execute("INSERT INTO main.equity_industry_membership_1d VALUES ('601088.XSHG','2021-12-10','801020','801021','B06'),('601088.XSHG','2021-12-13','801950','801951','B06')")
        l_conn.execute("INSERT INTO main.industry_membership VALUES ('601088.XSHG','2021-12-10','801020','801021','B06'),('601088.XSHG','2021-12-13','801020','801021','B06')")
        pre_spec, post_spec = rec.select_specs(["main.equity_industry_membership_1d"])
        assert rec.reconcile_table(t_conn, l_conn, pre_spec).passed is True
        assert rec.reconcile_table(t_conn, l_conn, post_spec).passed is True

    # CLI read-only + P0-8 (--output-json colliding with input DB or symlink) + P1-5 exit code 2.
    t_db, l_db = tmp_path / "target.duckdb", tmp_path / "legacy.duckdb"
    with duckdb.connect(str(t_db)) as conn:
        conn.execute("CREATE TABLE main.ref_trading_calendar (calendar_id VARCHAR, trade_date DATE, is_open BOOLEAN); INSERT INTO main.ref_trading_calendar VALUES ('XSHG','2024-01-02',true),('XSHG','2024-01-03',false)")
    with duckdb.connect(str(l_db)) as conn:
        conn.execute("CREATE TABLE main.trading_calendar (calendar_id VARCHAR, date DATE, is_open BOOLEAN); INSERT INTO main.trading_calendar VALUES ('XSHG','2024-01-02',true),('XSHG','2024-01-03',false)")
    orig_bytes = t_db.read_bytes()
    link_to_legacy = tmp_path / "legacy_link.duckdb"
    link_to_legacy.symlink_to(l_db)

    for bad_out in (t_db, link_to_legacy):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = rec.main(["--target-db", str(t_db), "--legacy-db", str(l_db), "--table", "main.ref_trading_calendar", "--output-json", str(bad_out)])
        assert rc == 2 and json.loads(buf.getvalue())["passed"] is False
    assert t_db.read_bytes() == orig_bytes

    buf_typo = io.StringIO()
    with redirect_stdout(buf_typo):
        rc_typo = rec.main(["--target-db", str(t_db), "--legacy-db", str(l_db), "--table", "main.ref_trading_calendar", "--table", "main.nonexistent"])
    assert rc_typo == 2 and json.loads(buf_typo.getvalue())["passed"] is False

    seen_paths: list[Path] = []
    real_ro = rec.connect_read_only
    monkeypatch.setattr(rec, "connect_read_only", lambda p, **kw: (seen_paths.append(Path(p)) or real_ro(p, **kw)))
    out_json = tmp_path / "report.json"
    buf_ok = io.StringIO()
    with redirect_stdout(buf_ok):
        rc_ok = rec.main(["--target-db", str(t_db), "--legacy-db", str(l_db), "--table", "main.ref_trading_calendar", "--output-json", str(out_json)])
    assert rc_ok == 0
    assert seen_paths == [t_db, l_db]
    assert json.loads(out_json.read_text(encoding="utf-8"))["passed"] is True


# ---- 7. Gate 1 R1 Regressions (P0-1, P0-2, P1-1, P1-2) ----


@pytest.mark.parametrize("stage", ["shareholders_plan", "cancel"])
def test_final_dividend_amount_is_implementation_only(stage: str) -> None:
    with duckdb.connect(":memory:") as t, duckdb.connect(":memory:") as l:
        t.execute(
            """CREATE SCHEMA corp;
            CREATE TABLE corp.corporate_dividend_events (
                instrument_id VARCHAR, source_record_id BIGINT, report_date DATE, lifecycle_stage VARCHAR, pub_date DATE,
                cash_dividend_per_10 DOUBLE, bonus_share_per_10 DOUBLE, transfer_share_per_10 DOUBLE,
                ex_dividend_date DATE, bonus_amount_rmb DOUBLE
            );
            INSERT INTO corp.corporate_dividend_events VALUES
                ('A',1,'2023-12-31','implementation','2024-05-01',1,0,0,'2024-05-03',100),
                ('A',2,NULL,?,'2024-03-20',NULL,NULL,NULL,NULL,100)""",
            [stage],
        )
        l.execute(
            """CREATE TABLE main.dividend_plan_lifecycle_events AS SELECT 'A' stock_code, 1::BIGINT source_id,
            DATE '2023-12-31' report_date, DATE '2024-05-01' implementation_pub_date, 1.0 bonus_ratio_rmb,
            0.0 dividend_ratio, 0.0 transfer_ratio, DATE '2024-05-03' ex_dividend_date"""
        )
        report = rec.reconcile_table(t, l, rec.select_specs(["corp.corporate_dividend_events"])[0])
    assert report.passed is False
    assert report.special_metrics[f"{stage}_future_leaks"] == 1


def test_dual_legacy_union_cannot_hide_duplicate_source_keys() -> None:
    values = '1.0 AS open, 1.0 AS high, 1.0 AS low, 1.0 AS "close", 1.0 volume, 1.0 money, 1.0 open_interest'
    with duckdb.connect(":memory:") as t, duckdb.connect(":memory:") as l:
        t.execute(
            f"""CREATE SCHEMA alt; CREATE TABLE alt.derivatives_index_futures_1d AS
            SELECT 'IF2406.CCFX' contract_id, DATE '2024-01-02' trade_date, {values}"""
        )
        l.execute(
            f"""CREATE TABLE main.regime_factor1_index_futures_daily AS
            SELECT 'IF2406.CCFX' contract_id, DATE '2024-01-02' event_date, {values}"""
        )
        l.execute(
            """CREATE TABLE main.regime_factor1_derivatives_daily AS
            SELECT * FROM main.regime_factor1_index_futures_daily WHERE FALSE"""
        )
        l.execute(
            """INSERT INTO main.regime_factor1_index_futures_daily
            SELECT * FROM main.regime_factor1_index_futures_daily"""
        )
        spec = rec.select_specs(["alt.derivatives_index_futures_1d"])[0]
        report = rec.reconcile_table(t, l, spec)
    assert report.passed is False
    assert "duplicate_join_keys" in report.reasons
    assert report.special_metrics["legacy_duplicate_rows"] >= 1


def test_nullable_capital_change_key_cannot_match() -> None:
    fields = "10.0 share_total, 0.0 share_non_trade, 0.0 share_limited"
    with duckdb.connect(":memory:") as t, duckdb.connect(":memory:") as l:
        t.execute(
            f"""CREATE SCHEMA corp; CREATE TABLE corp.corporate_capital_change_events AS
            SELECT 'A' instrument_id, DATE '2024-01-02' pub_date, NULL::DATE change_date,
            {fields}, 10.0 share_trade"""
        )
        l.execute(
            f"""CREATE TABLE main.capital_change_events AS
            SELECT 'A' stock_code, DATE '2024-01-02' pub_date, NULL::DATE change_date,
            {fields}, 10.0 share_trade_total"""
        )
        spec = rec.select_specs(["corp.corporate_capital_change_events"])[0]
        report = rec.reconcile_table(t, l, spec)
    assert report.passed is False
    assert report.matched_keys == 0
    assert report.value_metrics["share_total"]["compared"] == 0


@pytest.mark.parametrize(
    "code,quote_id,exchange",
    [
        ("'C1'", "'O1'", "''"),
        ("NULL::VARCHAR", "'O1'", "NULL::VARCHAR"),
        ("'C1'", "''", "'XSHG'"),
    ],
)
def test_option_meta_fallback_uses_nonempty_row_values(code: str, quote_id: str, exchange: str) -> None:
    values = (
        '1.0 AS open, 1.0 AS high, 1.0 AS low, 1.0 AS "close", '
        "1.0 AS settle_price, 1.0 volume, 1.0 open_interest"
    )
    with duckdb.connect(":memory:") as t, duckdb.connect(":memory:") as l:
        t.execute(
            f"""CREATE SCHEMA alt; CREATE TABLE alt.derivatives_option_daily_1d AS
            SELECT 'O1' contract_id, 'XSHG' exchange_code, DATE '2024-01-02' trade_date,
            2.5 exercise_price, {values}"""
        )
        l.execute(
            f"""CREATE TABLE main.regime_factor1_derivatives_daily AS
            SELECT {code} code, {quote_id} contract_id, {exchange} exchange_code,
            DATE '2024-01-02' event_date, {values}"""
        )
        l.execute(
            """CREATE TABLE main.regime_factor1_option_contract_events AS
            SELECT 'C1' code, 'O1' trading_code, 'XSHG' exchange_code, 2.5 exercise_price"""
        )
        report = rec.reconcile_table(t, l, rec.select_specs(["alt.derivatives_option_daily_1d"])[0])
    assert report.passed is True
    assert report.legacy_distinct_keys == report.matched_keys == 1
    assert report.value_metrics["exercise_price"]["compared"] == 1
    assert report.value_metrics["exercise_price"]["within_tol_ratio"] == 1.0


# ---- 8. NERE-3680 Tier 1 Preset Fixes (C1–C3) ----


@pytest.mark.parametrize("dup_side", [None, "target", "legacy"])
def test_nere3680_c1_calendar_reconciles_across_calendar_id_and_rejects_dup_dates(
    dup_side: str | None,
) -> None:
    """NERE-3680 C1: calendar reconciles on trade_date=date across calendar_id, and still rejects duplicate dates."""
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE TABLE main.ref_trading_calendar(calendar_id VARCHAR, trade_date DATE, is_open BOOLEAN); "
            "INSERT INTO main.ref_trading_calendar VALUES ('XSHG','2024-01-02',true),('XSHG','2024-01-03',false)"
        )
        l_conn.execute(
            "CREATE TABLE main.trading_calendar(calendar_id VARCHAR, date DATE, is_open BOOLEAN); "
            "INSERT INTO main.trading_calendar VALUES "
            "('LOCAL_A_SHARE_XSHG_CROSSCHECKED','2024-01-02',true),"
            "('LOCAL_A_SHARE_XSHG_CROSSCHECKED','2024-01-03',false)"
        )
        if dup_side == "target":
            t_conn.execute("INSERT INTO main.ref_trading_calendar VALUES ('XSHE','2024-01-02',true)")
        elif dup_side == "legacy":
            l_conn.execute("INSERT INTO main.trading_calendar VALUES ('ALT_CAL','2024-01-02',true)")
        report = rec.reconcile_table(t_conn, l_conn, rec.select_specs(["main.ref_trading_calendar"])[0])
    if dup_side is None:
        assert report.passed is True
        assert report.key_recall == pytest.approx(1.0)
        assert report.bool_metrics["is_open"]["match_ratio"] == pytest.approx(1.0)
    else:
        assert report.passed is False
        assert "duplicate_join_keys" in report.reasons


@pytest.mark.parametrize(
    "spec_name,active_date,pre_ipo_date,post_delist_date",
    [
        ("main.equity_st_status_1d", "2020-03-02", "2020-01-02", "2020-06-02"),
        ("main.equity_industry_membership_1d:pre_20211213", "2020-03-02", "2020-01-02", "2020-06-02"),
        ("main.equity_industry_membership_1d:post_20211213", "2022-03-02", "2022-01-04", "2022-06-02"),
    ],
)
def test_nere3680_c2_tier1_legacy_lifecycle_filter_excludes_ghosts_and_catches_real_gaps(
    spec_name: str, active_date: str, pre_ipo_date: str, post_delist_date: str
) -> None:
    """NERE-3680 C2: filter pre-IPO/post-delist legacy ghost rows, keep 2200-01-01 sentinel, and still catch real gaps."""
    is_st = spec_name == "main.equity_st_status_1d"
    spec = rec.select_specs([spec_name])[0]
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        l_conn.execute(
            "CREATE TABLE main.security_master(stock_code VARCHAR, start_date DATE, end_date DATE); "
            "INSERT INTO main.security_master VALUES "
            "(?, ?, '2200-01-01'), (?, '2010-01-04', ?), (?, '2010-01-04', NULL)",
            ["000001.XSHE", active_date, "000002.XSHE", active_date, "000003.XSHE"],
        )
        if is_st:
            t_conn.execute("CREATE TABLE main.equity_st_status_1d(instrument_id VARCHAR, trade_date DATE, is_st BOOLEAN)")
            l_conn.execute("CREATE TABLE main.historical_st_daily(stock_code VARCHAR, date DATE, is_st BOOLEAN)")
            t_rows = [("000001.XSHE", active_date, False), ("000002.XSHE", active_date, True), ("000003.XSHE", active_date, False)]
            l_rows = [
                *t_rows,
                ("000001.XSHE", pre_ipo_date, False),   # pre-IPO ghost
                ("000002.XSHE", post_delist_date, True),  # post-delist ghost
            ]
            t_conn.executemany("INSERT INTO main.equity_st_status_1d VALUES (?,?,?)", t_rows)
            l_conn.executemany("INSERT INTO main.historical_st_daily VALUES (?,?,?)", l_rows)
        else:
            t_conn.execute(
                "CREATE TABLE main.equity_industry_membership_1d("
                "instrument_id VARCHAR, trade_date DATE, sw_l1_code VARCHAR, sw_l2_code VARCHAR, zjw_code VARCHAR)"
            )
            l_conn.execute(
                "CREATE TABLE main.industry_membership("
                "stock_code VARCHAR, date DATE, sw_l1_code VARCHAR, sw_l2_code VARCHAR, zjw_code VARCHAR)"
            )
            t_rows_ind = [
                ("000001.XSHE", active_date, "801010", "801011", "A01"),
                ("000002.XSHE", active_date, "801020", "801021", "B06"),
                ("000003.XSHE", active_date, "801030", "801031", "C39"),
            ]
            l_rows_ind = [
                *t_rows_ind,
                ("000001.XSHE", pre_ipo_date, "801010", "801011", "A01"),
                ("000002.XSHE", post_delist_date, "801020", "801021", "B06"),
            ]
            t_conn.executemany("INSERT INTO main.equity_industry_membership_1d VALUES (?,?,?,?,?)", t_rows_ind)
            l_conn.executemany("INSERT INTO main.industry_membership VALUES (?,?,?,?,?)", l_rows_ind)

        ok_rep = rec.reconcile_table(t_conn, l_conn, spec)
        assert ok_rep.passed is True
        assert ok_rep.legacy_distinct_keys == 3
        assert ok_rep.matched_keys == 3
        assert ok_rep.key_recall == pytest.approx(1.0)
        assert ok_rep.special_metrics["legacy_lifecycle_filtered"] is True
        assert ok_rep.special_metrics["legacy_excluded_out_of_lifecycle_rows"] == 2

        # Removing a genuine in-lifecycle row must still fail recall_below_threshold.
        t_tbl = "main.equity_st_status_1d" if is_st else "main.equity_industry_membership_1d"
        t_conn.execute(f"DELETE FROM {t_tbl} WHERE instrument_id = '000001.XSHE'")
        gap_rep = rec.reconcile_table(t_conn, l_conn, spec)
        assert gap_rep.passed is False
        assert "recall_below_threshold" in gap_rep.reasons
        assert gap_rep.special_metrics["legacy_lifecycle_filtered"] is True
        assert gap_rep.special_metrics["legacy_excluded_out_of_lifecycle_rows"] == 2


@pytest.mark.parametrize(
    "spec_name,trade_date",
    [
        ("main.equity_st_status_1d", "2020-03-02"),
        ("main.equity_industry_membership_1d:pre_20211213", "2020-03-02"),
        ("main.equity_industry_membership_1d:post_20211213", "2022-03-02"),
    ],
)
def test_nere3680_c3_legacy_without_security_master_stays_unfiltered(spec_name: str, trade_date: str) -> None:
    """NERE-3680 C3: single-table synthetic legacy DB without main.security_master passes unfiltered."""
    is_st = spec_name == "main.equity_st_status_1d"
    spec = rec.select_specs([spec_name])[0]
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        if is_st:
            t_conn.execute("CREATE TABLE main.equity_st_status_1d(instrument_id VARCHAR, trade_date DATE, is_st BOOLEAN)")
            l_conn.execute("CREATE TABLE main.historical_st_daily(stock_code VARCHAR, date DATE, is_st BOOLEAN)")
            t_conn.execute("INSERT INTO main.equity_st_status_1d VALUES ('000001.XSHE', ?, false)", [trade_date])
            l_conn.execute("INSERT INTO main.historical_st_daily VALUES ('000001.XSHE', ?, false)", [trade_date])
        else:
            t_conn.execute(
                "CREATE TABLE main.equity_industry_membership_1d("
                "instrument_id VARCHAR, trade_date DATE, sw_l1_code VARCHAR, sw_l2_code VARCHAR, zjw_code VARCHAR)"
            )
            l_conn.execute(
                "CREATE TABLE main.industry_membership("
                "stock_code VARCHAR, date DATE, sw_l1_code VARCHAR, sw_l2_code VARCHAR, zjw_code VARCHAR)"
            )
            t_conn.execute(
                "INSERT INTO main.equity_industry_membership_1d VALUES ('000001.XSHE', ?, '801010', '801011', 'A01')",
                [trade_date],
            )
            l_conn.execute(
                "INSERT INTO main.industry_membership VALUES ('000001.XSHE', ?, '801010', '801011', 'A01')",
                [trade_date],
            )
        report = rec.reconcile_table(t_conn, l_conn, spec)
    assert report.passed is True
    assert report.special_metrics["legacy_lifecycle_filtered"] is False
    assert report.special_metrics["legacy_excluded_out_of_lifecycle_rows"] == 0


# ---- 9. NERE-3695 C4–C6: Billboard NULL/full-width space & Northbound I1 Calendar Guard ----


def test_nere3695_c4_billboard_coalesce_empty_key_and_fullwidth_space_reconcile() -> None:
    """NERE-3695 C4: billboard NULL->'' opt-in, \\u3000 trim, duplicate fail-closed, and non-opt-in strict NULL."""
    bb_spec = rec.select_specs(["flow.event_billboard_daily"])[0]

    # Invalid coalesce_empty_key_columns must fail closed in ReconcileSpec.__post_init__.
    with pytest.raises(ValueError, match="coalesce_empty_key_columns"):
        rec.ReconcileSpec("main.t", "main.l", None, None, ("k",), coalesce_empty_key_columns=("other",))

    # 1) Legacy direction='ALL', rank=0, sales_depart_name IS NULL matches target '';
    #    legacy BUY/SELL sales_depart_name with trailing \u3000 matches trimmed target.
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA flow; CREATE TABLE flow.event_billboard_daily ("
            "trade_date DATE, instrument_id VARCHAR, abnormal_code VARCHAR, direction VARCHAR, "
            "rank INTEGER, sales_depart_name VARCHAR, buy_value DOUBLE, sell_value DOUBLE, "
            "total_value DOUBLE, net_value DOUBLE, amount DOUBLE)"
        )
        l_conn.execute(
            "CREATE TABLE main.billboard_events ("
            "date DATE, stock_code VARCHAR, abnormal_code VARCHAR, direction VARCHAR, "
            "rank INTEGER, sales_depart_name VARCHAR, buy_value DOUBLE, sell_value DOUBLE, "
            "total_value DOUBLE, net_value DOUBLE, amount DOUBLE)"
        )
        t_conn.executemany(
            "INSERT INTO flow.event_billboard_daily VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [
                ("2024-08-16", "000001.XSHE", "106001", "ALL", 0, "", 100.0, 50.0, 150.0, 50.0, 1000.0),
                ("2024-08-16", "000001.XSHE", "106001", "BUY", 1, "机构专用", 80.0, 10.0, 90.0, 70.0, 1000.0),
            ],
        )
        l_conn.executemany(
            "INSERT INTO main.billboard_events VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [
                ("2024-08-16", "000001.XSHE", "106001", "ALL", 0, None, 100.0, 50.0, 150.0, 50.0, 1000.0),
                ("2024-08-16", "000001.XSHE", "106001", "BUY", 1, "机构专用\u3000", 80.0, 10.0, 90.0, 70.0, 1000.0),
            ],
        )
        rep = rec.reconcile_table(t_conn, l_conn, bb_spec)
    assert rep.passed is True
    assert rep.key_recall == pytest.approx(1.0)
    assert rep.matched_keys == 2
    assert all(m["max_abs_diff"] == pytest.approx(0.0) for m in rep.value_metrics.values())

    # 2) Same-side NULL + '' duplicate and plain + trailing \u3000 duplicate both trigger duplicate_join_keys.
    for dup_pair in ((None, ""), ("机构专用", "机构专用\u3000")):
        with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
            t_conn.execute(
                "CREATE SCHEMA flow; CREATE TABLE flow.event_billboard_daily ("
                "trade_date DATE, instrument_id VARCHAR, abnormal_code VARCHAR, direction VARCHAR, "
                "rank INTEGER, sales_depart_name VARCHAR, buy_value DOUBLE, sell_value DOUBLE, "
                "total_value DOUBLE, net_value DOUBLE, amount DOUBLE)"
            )
            l_conn.execute(
                "CREATE TABLE main.billboard_events ("
                "date DATE, stock_code VARCHAR, abnormal_code VARCHAR, direction VARCHAR, "
                "rank INTEGER, sales_depart_name VARCHAR, buy_value DOUBLE, sell_value DOUBLE, "
                "total_value DOUBLE, net_value DOUBLE, amount DOUBLE)"
            )
            t_conn.execute(
                "INSERT INTO flow.event_billboard_daily VALUES ('2024-08-16','000001.XSHE','106001','ALL',0,?,1,1,2,0,10)",
                [dup_pair[1].strip("\u3000")],
            )
            l_conn.executemany(
                "INSERT INTO main.billboard_events VALUES ('2024-08-16','000001.XSHE','106001','ALL',0,?,1,1,2,0,10)",
                [(dup_pair[0],), (dup_pair[1],)],
            )
            dup_rep = rec.reconcile_table(t_conn, l_conn, bb_spec)
        assert dup_rep.passed is False
        assert "duplicate_join_keys" in dup_rep.reasons

    # 3) Key column NOT in coalesce_empty_key_columns must keep strict NULL semantics (NULL != '').
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute("CREATE TABLE main.t (k VARCHAR, v DOUBLE); INSERT INTO main.t VALUES ('', 1.0)")
        l_conn.execute("CREATE TABLE main.l (k VARCHAR, v DOUBLE); INSERT INTO main.l VALUES (NULL, 1.0)")
        strict_spec = rec.ReconcileSpec("main.t", "main.l", None, None, ("k",), value_columns=("v",))
        strict_rep = rec.reconcile_table(t_conn, l_conn, strict_spec)
    assert strict_rep.passed is False
    assert strict_rep.matched_keys == 0


@pytest.mark.parametrize(
    ("rows", "extra_cal_rows", "expect_pass", "expect_reasons", "expect_not_open", "expect_lt5"),
    [
        (
            [("000001.XSHE", "2024-09-30", "2024-10-07", "quarterly")],
            [],
            False,
            {
                "northbound_quarterly_pub_date_not_a_share_open_day",
                "northbound_quarterly_pub_date_fewer_than_5_open_days",
                "northbound_quarterly_pub_date_mismatch_verified_calendar",
            },
            1,
            1,
        ),
        (
            [("000001.XSHE", "2024-09-30", "2024-10-07", "quarterly")],
            [("OTHER", f"2024-10-0{d}", True) for d in range(1, 8)],
            False,
            {
                "northbound_quarterly_pub_date_not_a_share_open_day",
                "northbound_quarterly_pub_date_fewer_than_5_open_days",
                "northbound_quarterly_pub_date_mismatch_verified_calendar",
            },
            1,
            1,
        ),
        (
            [("000001.XSHE", "2024-09-30", "2024-10-11", "quarterly")],
            [("OTHER", "2024-10-07", True)],
            False,
            {
                "northbound_quarterly_pub_date_fewer_than_5_open_days",
                "northbound_quarterly_pub_date_mismatch_verified_calendar",
            },
            0,
            1,
        ),
        (
            [
                ("000001.XSHE", "2024-09-30", "2024-10-15", "quarterly"),
                ("000001.XSHE", "2025-06-30", "2025-07-08", "quarterly"),
            ],
            [("OTHER", f"2024-10-0{d}", True) for d in range(1, 8)],
            True,
            set(),
            0,
            0,
        ),
    ],
    ids=[
        "oct07_closed_0_open_days",
        "oct07_closed_with_other_calendar_open",
        "oct11_open_only_4_days",
        "valid_verified_q3_2024_and_q2_2025",
    ],
)
def test_nere3695_c5_northbound_invariants_with_ref_trading_calendar(
    rows: list[tuple[str, str, str, str]],
    extra_cal_rows: list[tuple[str, str, bool]],
    expect_pass: bool,
    expect_reasons: set[str],
    expect_not_open: int,
    expect_lt5: int,
) -> None:
    """NERE-3695 C5 + R1 P1 + NERE-3696: XSHG calendar guard + verified quarterly pub_date guard."""
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE TABLE main.ref_trading_calendar ("
            "calendar_id VARCHAR, trade_date DATE, is_open BOOLEAN, PRIMARY KEY (calendar_id, trade_date))"
        )
        cal_rows = [
            ("XSHG", "2024-09-30", True),
            *[("XSHG", f"2024-10-0{d}", False) for d in range(1, 8)],
            ("XSHG", "2024-10-08", True),
            ("XSHG", "2024-10-09", True),
            ("XSHG", "2024-10-10", True),
            ("XSHG", "2024-10-11", True),
            ("XSHG", "2024-10-12", False),
            ("XSHG", "2024-10-13", False),
            ("XSHG", "2024-10-14", True),
            ("XSHG", "2024-10-15", True),
            ("XSHG", "2025-06-30", True),
            ("XSHG", "2025-07-01", True),
            ("XSHG", "2025-07-02", True),
            ("XSHG", "2025-07-03", True),
            ("XSHG", "2025-07-04", True),
            ("XSHG", "2025-07-05", False),
            ("XSHG", "2025-07-06", False),
            ("XSHG", "2025-07-07", True),
            ("XSHG", "2025-07-08", True),
            *extra_cal_rows,
        ]
        t_conn.executemany("INSERT INTO main.ref_trading_calendar VALUES (?,?,?)", cal_rows)
        t_conn.execute(
            "CREATE SCHEMA flow; CREATE TABLE flow.equity_northbound_holding_1d ("
            "instrument_id VARCHAR, trade_date DATE, pub_date DATE, disclosure_freq VARCHAR, "
            "share_number DOUBLE, share_ratio DOUBLE)"
        )
        l_conn.execute(
            "CREATE TABLE main.northbound_holding_daily ("
            "stock_code VARCHAR, date DATE, share_number DOUBLE, share_ratio DOUBLE)"
        )
        t_conn.executemany(
            "INSERT INTO flow.equity_northbound_holding_1d VALUES (?,?,?,?,2.0,0.01)",
            rows,
        )
        l_conn.executemany(
            "INSERT INTO main.northbound_holding_daily VALUES (?,?,2.0,0.01)",
            [(inst, td) for inst, td, _, _ in rows],
        )

        reasons, metrics = rec.check_northbound_quarterly_invariants(t_conn)
        report = rec.reconcile_table(t_conn, l_conn, rec.select_specs(["flow.equity_northbound_holding_1d"])[0])
    assert (not reasons) is expect_pass
    assert set(reasons) == expect_reasons
    assert metrics["calendar_checked"] is True
    assert metrics["quarterly_pub_date_not_a_share_open_day"] == expect_not_open
    assert metrics["quarterly_pub_date_fewer_than_5_open_days"] == expect_lt5
    assert report.passed is expect_pass
    assert set(report.reasons) == expect_reasons
    assert report.special_metrics["calendar_checked"] is True


def test_nere3695_c6_northbound_reconcile_without_ref_trading_calendar() -> None:
    """NERE-3695 C6: single-table synthetic northbound reconcile without main.ref_trading_calendar passes cleanly."""
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA flow; CREATE TABLE flow.equity_northbound_holding_1d ("
            "instrument_id VARCHAR, trade_date DATE, pub_date DATE, share_number DOUBLE, "
            "share_ratio DOUBLE, disclosure_freq VARCHAR)"
        )
        l_conn.execute(
            "CREATE TABLE main.northbound_holding_daily ("
            "stock_code VARCHAR, date DATE, share_number DOUBLE, share_ratio DOUBLE)"
        )
        t_conn.execute("INSERT INTO flow.equity_northbound_holding_1d VALUES ('000001.XSHE','2024-09-30','2024-10-15',1200.0,0.012,'quarterly')")
        l_conn.execute("INSERT INTO main.northbound_holding_daily VALUES ('000001.XSHE','2024-09-30',1200.0,0.012)")
        report = rec.reconcile_table(t_conn, l_conn, rec.select_specs(["flow.equity_northbound_holding_1d"])[0])
    assert report.passed is True
    assert report.special_metrics["calendar_checked"] is False
    assert report.special_metrics["quarterly_pub_date_mismatch_verified_calendar"] == 0


# ---- 10. NERE-3696 C4–C5: Verified 9-Quarter Northbound Official Pub Date Guard ----


@pytest.mark.parametrize("with_calendar", [True, False], ids=["with_ref_calendar", "without_ref_calendar"])
def test_nere3696_c4_northbound_2024q3_oct14_rejected_by_verified_calendar(with_calendar: bool) -> None:
    """NERE-3696 C4: 2024-09-30 -> 2024-10-14 fails verified calendar guard with or without ref_trading_calendar."""
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        if with_calendar:
            t_conn.execute(
                "CREATE TABLE main.ref_trading_calendar ("
                "calendar_id VARCHAR, trade_date DATE, is_open BOOLEAN)"
            )
            t_conn.executemany(
                "INSERT INTO main.ref_trading_calendar VALUES ('XSHG', ?, ?)",
                [
                    ("2024-09-30", True),
                    *[(f"2024-10-0{d}", False) for d in range(1, 8)],
                    ("2024-10-08", True),
                    ("2024-10-09", True),
                    ("2024-10-10", True),
                    ("2024-10-11", True),
                    ("2024-10-14", True),
                    ("2024-10-15", True),
                ],
            )
        t_conn.execute(
            "CREATE SCHEMA flow; CREATE TABLE flow.equity_northbound_holding_1d ("
            "instrument_id VARCHAR, trade_date DATE, pub_date DATE, disclosure_freq VARCHAR, "
            "share_number DOUBLE, share_ratio DOUBLE)"
        )
        l_conn.execute(
            "CREATE TABLE main.northbound_holding_daily ("
            "stock_code VARCHAR, date DATE, share_number DOUBLE, share_ratio DOUBLE)"
        )
        t_conn.execute(
            "INSERT INTO flow.equity_northbound_holding_1d VALUES "
            "('000001.XSHE', '2024-09-30', '2024-10-14', 'quarterly', 1200.0, 0.012)"
        )
        l_conn.execute(
            "INSERT INTO main.northbound_holding_daily VALUES ('000001.XSHE', '2024-09-30', 1200.0, 0.012)"
        )

        reasons, metrics = rec.check_northbound_quarterly_invariants(t_conn)
        report = rec.reconcile_table(t_conn, l_conn, rec.select_specs(["flow.equity_northbound_holding_1d"])[0])
    assert "northbound_quarterly_pub_date_mismatch_verified_calendar" in reasons
    assert metrics["quarterly_pub_date_mismatch_verified_calendar"] == 1
    assert metrics["calendar_checked"] is with_calendar
    assert report.passed is False
    assert "northbound_quarterly_pub_date_mismatch_verified_calendar" in report.reasons
    assert report.special_metrics["quarterly_pub_date_mismatch_verified_calendar"] == 1


@pytest.mark.parametrize(
    ("future_pub_date", "expect_pass", "expect_reasons"),
    [
        ("2027-01-08", True, set()),
        ("2027-01-07", False, {"northbound_quarterly_pub_date_fewer_than_5_open_days"}),
        ("2027-01-09", False, {"northbound_quarterly_pub_date_not_a_share_open_day"}),
    ],
    ids=["future_valid_5th_open_day", "future_lt5_open_days", "future_non_open_day"],
)
def test_nere3696_c5_all_9_verified_quarters_and_future_quarter_calendar_fallback(
    future_pub_date: str,
    expect_pass: bool,
    expect_reasons: set[str],
) -> None:
    """NERE-3696 C5: all 9 official quarterly pub_dates pass; unlisted future quarters still use XSHG calendar."""
    expected_9 = {
        "2024-09-30": "2024-10-15",
        "2024-12-31": "2025-01-08",
        "2025-03-31": "2025-04-08",
        "2025-06-30": "2025-07-08",
        "2025-09-30": "2025-10-15",
        "2025-12-31": "2026-01-09",
        "2026-03-31": "2026-04-10",
        "2026-06-30": "2026-07-08",
        "2026-09-30": "2026-10-14",
    }
    assert dict(rec.NORTHBOUND_VERIFIED_QUARTERLY_PUB_DATES) == expected_9
    with duckdb.connect(":memory:") as t_conn:
        t_conn.execute(
            "CREATE TABLE main.ref_trading_calendar ("
            "calendar_id VARCHAR, trade_date DATE, is_open BOOLEAN)"
        )
        # Provide >= 5 XSHG open days after each of the 9 verified quarters + future 2026-12-31.
        cal_open_days = [
            "2024-10-08", "2024-10-09", "2024-10-10", "2024-10-11", "2024-10-14", "2024-10-15",
            "2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08",
            "2025-04-01", "2025-04-02", "2025-04-03", "2025-04-07", "2025-04-08",
            "2025-07-01", "2025-07-02", "2025-07-03", "2025-07-04", "2025-07-07", "2025-07-08",
            "2025-10-09", "2025-10-10", "2025-10-13", "2025-10-14", "2025-10-15",
            "2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09",
            "2026-04-01", "2026-04-02", "2026-04-03", "2026-04-07", "2026-04-08", "2026-04-09", "2026-04-10",
            "2026-07-01", "2026-07-02", "2026-07-03", "2026-07-06", "2026-07-07", "2026-07-08",
            "2026-10-08", "2026-10-09", "2026-10-12", "2026-10-13", "2026-10-14",
            "2027-01-04", "2027-01-05", "2027-01-06", "2027-01-07", "2027-01-08",
        ]
        t_conn.executemany(
            "INSERT INTO main.ref_trading_calendar VALUES ('XSHG', ?, TRUE)",
            [(d,) for d in cal_open_days],
        )
        t_conn.execute("INSERT INTO main.ref_trading_calendar VALUES ('XSHG', '2027-01-09', FALSE)")
        t_conn.execute(
            "CREATE SCHEMA flow; CREATE TABLE flow.equity_northbound_holding_1d ("
            "instrument_id VARCHAR, trade_date DATE, pub_date DATE, disclosure_freq VARCHAR)"
        )
        nb_rows = [
            ("000001.XSHE", td, pd_, "quarterly") for td, pd_ in expected_9.items()
        ]
        nb_rows.append(("000001.XSHE", "2026-12-31", future_pub_date, "quarterly"))
        t_conn.executemany("INSERT INTO flow.equity_northbound_holding_1d VALUES (?,?,?,?)", nb_rows)

        reasons, metrics = rec.check_northbound_quarterly_invariants(t_conn)
    assert (not reasons) is expect_pass
    assert set(reasons) == expect_reasons
    assert metrics["quarterly_pub_date_mismatch_verified_calendar"] == 0
    assert metrics["calendar_checked"] is True


# ---- 11. NERE-3697 C4–C6: Tier 3 Presets, Declarative Filters & Deterministic Dedup ----


@pytest.mark.parametrize(
    ("leak_stage", "leak_col", "leak_val", "expect_reason"),
    [
        (None, None, None, None),
        ("board_plan", "ex_dividend_date", "2025-06-10", "dividend_board_plan_future_field_leak"),
        ("shareholders_plan", "registration_date", "2025-06-05", "dividend_shareholders_plan_future_field_leak"),
        ("cancel", "bonus_amount_rmb", 100.0, "dividend_cancel_execution_field_leak"),
    ],
    ids=["clean_dual_plan", "board_plan_leak", "shareholders_plan_leak", "cancel_leak"],
)
def test_nere3697_c4_dividend_dual_plan_source_id_legacy_impl_filter_and_i1(
    leak_stage: str | None, leak_col: str | None, leak_val: Any, expect_reason: str | None
) -> None:
    """NERE-3697 C4: same (instrument_id, report_date) dual plans match by source_record_id, NULL impl excluded, I1 leaks blocked."""
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA corp; CREATE TABLE corp.corporate_dividend_events("
            "instrument_id VARCHAR, source_record_id BIGINT, report_date DATE, lifecycle_stage VARCHAR, pub_date DATE, "
            "cash_dividend_per_10 DOUBLE, bonus_share_per_10 DOUBLE, transfer_share_per_10 DOUBLE, "
            "ex_dividend_date DATE, shareholders_plan_pub_date DATE, implementation_pub_date DATE, "
            "bonus_cancel_pub_date DATE, registration_date DATE, bonus_date DATE, bonus_amount_rmb DOUBLE)"
        )
        t_conn.execute(
            "INSERT INTO corp.corporate_dividend_events(instrument_id, source_record_id, report_date, lifecycle_stage, pub_date, "
            "cash_dividend_per_10, bonus_share_per_10, transfer_share_per_10, ex_dividend_date) VALUES "
            "('000001.XSHE', 101, '2024-12-31', 'implementation', '2025-05-10', 1.0, 0.0, 0.0, '2025-05-20'),"
            "('000001.XSHE', 102, '2024-12-31', 'implementation', '2025-06-01', 2.0, 0.5, 0.0, '2025-06-10'),"
            "('000001.XSHE', 103, '2024-12-31', 'board_plan', '2025-03-20', 1.0, 0.0, 0.0, NULL)"
        )
        if leak_stage is not None and leak_col is not None:
            t_conn.execute(
                f"INSERT INTO corp.corporate_dividend_events(instrument_id, source_record_id, report_date, lifecycle_stage, pub_date, {leak_col}) "
                "VALUES ('000001.XSHE', 999, '2024-12-31', ?, '2025-03-25', ?)",
                [leak_stage, leak_val],
            )
        l_conn.execute(
            "CREATE TABLE main.dividend_plan_lifecycle_events("
            "stock_code VARCHAR, source_id BIGINT, report_date DATE, implementation_pub_date DATE, "
            "bonus_ratio_rmb DOUBLE, dividend_ratio DOUBLE, transfer_ratio DOUBLE, ex_dividend_date DATE)"
        )
        l_conn.execute(
            "INSERT INTO main.dividend_plan_lifecycle_events VALUES "
            "('000001.XSHE', 101, '2024-12-31', '2025-05-10', 1.0, 0.0, 0.0, '2025-05-20'),"
            "('000001.XSHE', 102, '2024-12-31', '2025-06-01', 2.0, 0.5, 0.0, '2025-06-10'),"
            "('000001.XSHE', 103, '2024-12-31', NULL, 1.0, 0.0, 0.0, NULL)"
        )
        report = rec.reconcile_table(t_conn, l_conn, rec.select_specs(["corp.corporate_dividend_events"])[0])
    assert report.legacy_distinct_keys == 2
    assert report.matched_keys == 2
    assert report.key_recall == pytest.approx(1.0)
    if expect_reason is None:
        assert report.passed is True
        assert report.exact_metrics["ex_dividend_date"]["match_ratio"] == pytest.approx(1.0)
    else:
        assert report.passed is False
        assert expect_reason in report.reasons


def test_nere3697_c5_declarative_filters_and_fund_holding_6key() -> None:
    """NERE-3697 C5: target_eq_filters, legacy_not_null_filters (unlock/pledge/top10), and fund_holding 6-key guard."""
    # Invalid filter identifiers must fail closed.
    with pytest.raises(ValueError):
        rec.ReconcileSpec("main.t", "main.l", None, None, ("k",), target_eq_filters=(("bad col; --", "x"),))
    with pytest.raises(ValueError):
        rec.ReconcileSpec("main.t", "main.l", None, None, ("k",), legacy_not_null_filters=("bad col; --",))

    # 1) corporate_unlock_events: target_eq_filters=(('record_kind', 'list'),) excludes 'unlimit' rows.
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA corp; CREATE TABLE corp.corporate_unlock_events("
            "instrument_id VARCHAR, source_record_id BIGINT, pub_date DATE, record_kind VARCHAR, "
            "expected_num DOUBLE, actual_num DOUBLE, actual_ratio DOUBLE)"
        )
        t_conn.execute(
            "INSERT INTO corp.corporate_unlock_events VALUES "
            "('000001.XSHE', 1, '2024-03-01', 'list', 1000.0, 900.0, 0.05),"
            "('000001.XSHE', 1, '2024-03-01', 'unlimit', 9999.0, 9999.0, 0.99)"
        )
        l_conn.execute(
            "CREATE TABLE main.limited_share_unlock_events("
            "stock_code VARCHAR, source_id BIGINT, pub_date DATE, "
            "expected_unlimited_number DOUBLE, actual_unlimited_number DOUBLE, actual_unlimited_ratio DOUBLE)"
        )
        l_conn.execute("INSERT INTO main.limited_share_unlock_events VALUES ('000001.XSHE', 1, '2024-03-01', 1000.0, 900.0, 0.05)")
        unlock_rep = rec.reconcile_table(t_conn, l_conn, rec.select_specs(["corp.corporate_unlock_events"])[0])
    assert unlock_rep.passed is True
    assert unlock_rep.target_rows == 1 and unlock_rep.matched_keys == 1

    # 2) corporate_pledge_events: legacy_not_null_filters=('source_id',) excludes NULL source_id rows.
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA corp; CREATE TABLE corp.corporate_pledge_events("
            "instrument_id VARCHAR, source_record_id BIGINT, pub_date DATE, "
            "pledge_number DOUBLE, pledge_total_ratio DOUBLE, unpledged_number DOUBLE)"
        )
        t_conn.execute("INSERT INTO corp.corporate_pledge_events VALUES ('000001.XSHE', 77, '2024-04-01', 500.0, 1.2, 0.0)")
        l_conn.execute(
            "CREATE TABLE main.shares_pledge_events("
            "stock_code VARCHAR, source_id BIGINT, pub_date DATE, "
            "pledge_number DOUBLE, pledge_total_ratio DOUBLE, unpledged_number DOUBLE)"
        )
        l_conn.execute(
            "INSERT INTO main.shares_pledge_events VALUES "
            "('000001.XSHE', 77, '2024-04-01', 500.0, 1.2, 0.0),"
            "('000001.XSHE', NULL, '2024-04-01', 800.0, 2.0, 0.0)"
        )
        pledge_rep = rec.reconcile_table(t_conn, l_conn, rec.select_specs(["corp.corporate_pledge_events"])[0])
    assert pledge_rep.passed is True
    assert pledge_rep.legacy_distinct_keys == 1 and pledge_rep.key_recall == pytest.approx(1.0)

    # 3) shareholder_top10_events: legacy holder_rank IS NULL excluded + tied-share rank swap matches via shareholder_name.
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA corp; CREATE TABLE corp.shareholder_top10_events("
            "instrument_id VARCHAR, pub_date DATE, end_date DATE, holder_scope VARCHAR, "
            "holder_rank INTEGER, shareholder_name VARCHAR, share_number DOUBLE, share_ratio DOUBLE)"
        )
        t_conn.execute(
            "INSERT INTO corp.shareholder_top10_events VALUES "
            "('000001.XSHE', '2024-04-20', '2024-03-31', 'total', 1, 'HolderA', 1000.0, 5.0),"
            "('000001.XSHE', '2024-04-20', '2024-03-31', 'total', 2, 'HolderB', 1000.0, 5.0)"
        )
        l_conn.execute(
            "CREATE TABLE main.shareholder_top10_events("
            "stock_code VARCHAR, pub_date DATE, end_date DATE, holder_scope VARCHAR, "
            "holder_rank INTEGER, shareholder_name VARCHAR, share_number DOUBLE, share_ratio DOUBLE)"
        )
        l_conn.execute(
            "INSERT INTO main.shareholder_top10_events VALUES "
            "('000001.XSHE', '2024-04-20', '2024-03-31', 'total', 2, 'HolderA', 1000.0, 5.0),"
            "('000001.XSHE', '2024-04-20', '2024-03-31', 'total', 1, 'HolderB', 1000.0, 5.0),"
            "('000001.XSHE', '2024-04-20', '2024-03-31', 'total', NULL, 'IncompleteRow', 500.0, 2.5)"
        )
        top10_rep = rec.reconcile_table(t_conn, l_conn, rec.select_specs(["corp.shareholder_top10_events"])[0])
    assert top10_rep.passed is True
    assert top10_rep.legacy_distinct_keys == 2 and top10_rep.matched_keys == 2

    # 4) fund_holding_events: 6-key match with distinct source_record_id passes; duplicate 6-key fails closed.
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA corp; CREATE TABLE corp.fund_holding_events("
            "fund_code VARCHAR, instrument_id VARCHAR, report_end_date DATE, pub_date DATE, "
            "report_type_id INTEGER, source_record_id BIGINT, rank INTEGER, shares DOUBLE, "
            "market_cap DOUBLE, proportion DOUBLE, is_a_share BOOLEAN)"
        )
        l_conn.execute(
            "CREATE TABLE main.fund_portfolio_stock_events("
            "fund_code VARCHAR, stock_code VARCHAR, report_end_date DATE, pub_date DATE, "
            "report_type_id INTEGER, source_record_id BIGINT, rank INTEGER, shares DOUBLE, "
            "market_cap DOUBLE, proportion DOUBLE, is_a_share BOOLEAN)"
        )
        two_rows = [
            ("F1", "000001.XSHE", "2024-03-31", "2024-04-20", 403001, 1001, 1, 100.0, 1000.0, 5.0, True),
            ("F1", "000001.XSHE", "2024-03-31", "2024-04-20", 403001, 1002, 2, 200.0, 2000.0, 8.0, True),
        ]
        t_conn.executemany("INSERT INTO corp.fund_holding_events VALUES (?,?,?,?,?,?,?,?,?,?,?)", two_rows)
        l_conn.executemany("INSERT INTO main.fund_portfolio_stock_events VALUES (?,?,?,?,?,?,?,?,?,?,?)", two_rows)
        fh_spec = rec.select_specs(["corp.fund_holding_events"])[0]
        fh_ok = rec.reconcile_table(t_conn, l_conn, fh_spec)
        assert fh_ok.passed is True and fh_ok.matched_keys == 2
        # Duplicate 6-key (same source_record_id) must still fail closed.
        t_conn.execute("INSERT INTO corp.fund_holding_events VALUES ('F1','000001.XSHE','2024-03-31','2024-04-20',403001,1001,1,100.0,1000.0,5.0,true)")
        fh_dup = rec.reconcile_table(t_conn, l_conn, fh_spec)
        assert fh_dup.passed is False and "duplicate_join_keys" in fh_dup.reasons


@pytest.mark.parametrize("reverse_target", [False, True], ids=["target_asc_legacy_desc", "target_desc_legacy_asc"])
def test_nere3697_c6_non_unique_deterministic_dedup_order_and_type_invariant(reverse_target: bool) -> None:
    """NERE-3697 C6: require_unique_keys=False dedup is invariant to opposite DuckDB scan orders and str/DOUBLE mixing."""
    # 1) corporate_freeze_events (DOUBLE target vs VARCHAR numeric legacy, opposite insertion order)
    freeze_rows = [
        ("000001.XSHE", "2024-05-10", "HolderX", "2024-05-01", None, None, None),
        ("000001.XSHE", "2024-05-10", "HolderX", "2024-05-01", 200.0, 0.2, 0.0),
        ("000001.XSHE", "2024-05-10", "HolderX", "2024-05-01", 1000.0, 1.0, 50.0),
    ]
    t_freeze = list(reversed(freeze_rows)) if reverse_target else list(freeze_rows)
    l_freeze = [
        (r[0], r[1], r[2], r[3], None if r[4] is None else str(r[4]), None if r[5] is None else str(r[5]), None if r[6] is None else str(r[6]))
        for r in (freeze_rows if reverse_target else reversed(freeze_rows))
    ]
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA corp; CREATE TABLE corp.corporate_freeze_events("
            "instrument_id VARCHAR, pub_date DATE, frozen_person VARCHAR, start_date DATE, "
            "frozen_number DOUBLE, frozen_total_ratio DOUBLE, unfrozen_number DOUBLE)"
        )
        l_conn.execute(
            "CREATE TABLE main.shares_frozen_events("
            "stock_code VARCHAR, pub_date DATE, frozen_person VARCHAR, start_date DATE, "
            "frozen_number VARCHAR, frozen_total_ratio VARCHAR, unfrozen_number VARCHAR)"
        )
        t_conn.executemany("INSERT INTO corp.corporate_freeze_events VALUES (?,?,?,?,?,?,?)", t_freeze)
        l_conn.executemany("INSERT INTO main.shares_frozen_events VALUES (?,?,?,?,?,?,?)", l_freeze)
        f_rep = rec.reconcile_table(t_conn, l_conn, rec.select_specs(["corp.corporate_freeze_events"])[0])
    assert f_rep.passed is True
    assert f_rep.key_recall == pytest.approx(1.0)
    assert all(m["within_tol_ratio"] == pytest.approx(1.0) for m in f_rep.value_metrics.values())

    # 2) shareholder_change_events (opposite insertion order + VARCHAR numeric & type mixing)
    chg_rows = [
        ("600519.XSHG", "2024-06-01", "2024-05-31", "HolderY", 150.0, 0.01, 10.0, 5.1, 0),
        ("600519.XSHG", "2024-06-01", "2024-05-31", "HolderY", 900.0, 0.09, 12.5, 5.9, 1),
    ]
    t_chg = list(reversed(chg_rows)) if reverse_target else list(chg_rows)
    l_chg = [
        (r[0], r[1], r[2], r[3], str(r[4]), str(r[5]), str(r[6]), str(r[7]), str(r[8]))
        for r in (chg_rows if reverse_target else reversed(chg_rows))
    ]
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA corp; CREATE TABLE corp.shareholder_change_events("
            "instrument_id VARCHAR, pub_date DATE, end_date DATE, shareholder_name VARCHAR, "
            "change_number DOUBLE, change_ratio DOUBLE, price_ceiling DOUBLE, after_change_ratio DOUBLE, change_type INTEGER)"
        )
        l_conn.execute(
            "CREATE TABLE main.shareholder_share_change_events("
            "stock_code VARCHAR, pub_date DATE, end_date DATE, shareholder_name VARCHAR, "
            "change_number VARCHAR, change_ratio VARCHAR, price_ceiling VARCHAR, after_change_ratio VARCHAR, type VARCHAR)"
        )
        t_conn.executemany("INSERT INTO corp.shareholder_change_events VALUES (?,?,?,?,?,?,?,?,?)", t_chg)
        l_conn.executemany("INSERT INTO main.shareholder_share_change_events VALUES (?,?,?,?,?,?,?,?,?)", l_chg)
        c_rep = rec.reconcile_table(t_conn, l_conn, rec.select_specs(["corp.shareholder_change_events"])[0])
    assert c_rep.passed is True
    assert c_rep.key_recall == pytest.approx(1.0)
    assert all(m["within_tol_ratio"] == pytest.approx(1.0) for m in c_rep.value_metrics.values())
    assert c_rep.exact_metrics["change_type"]["match_ratio"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("target_unfrozen", "legacy_pair", "expect_pass"),
    [
        (None, (None, "NaN"), True),
        (None, (None, ""), True),
        (None, ("NaN", ""), True),
        (100.0, (None, "NaN"), False),
    ],
    ids=["target_null_null_vs_nan", "target_null_null_vs_empty", "target_null_nan_vs_empty", "target_finite_null_vs_nan"],
)
def test_nere3697_r1_p1_1_freeze_missing_value_tie_is_order_invariant(
    target_unfrozen: float | None, legacy_pair: tuple[str | None, str | None], expect_pass: bool
) -> None:
    """Gate 1 R1 P1-1: mixed SQL NULL / VARCHAR 'NaN' / '' ties produce identical verdict and metrics in either scan order."""

    def _compare(values: tuple[str | None, str | None]) -> tuple[bool, list[str], dict[str, dict[str, Any]]]:
        with duckdb.connect(":memory:") as target, duckdb.connect(":memory:") as legacy:
            target.execute(
                "CREATE SCHEMA corp; CREATE TABLE corp.corporate_freeze_events("
                "instrument_id VARCHAR, pub_date DATE, frozen_person VARCHAR, start_date DATE, "
                "frozen_number DOUBLE, frozen_total_ratio DOUBLE, unfrozen_number DOUBLE)"
            )
            legacy.execute(
                "CREATE TABLE main.shares_frozen_events("
                "stock_code VARCHAR, pub_date DATE, frozen_person VARCHAR, start_date DATE, "
                "frozen_number VARCHAR, frozen_total_ratio VARCHAR, unfrozen_number VARCHAR)"
            )
            key = ("000001.XSHE", "2024-05-10", "Holder", "2024-05-01")
            target.execute("INSERT INTO corp.corporate_freeze_events VALUES (?,?,?,?,1000,1,?)", [*key, target_unfrozen])
            legacy.executemany(
                "INSERT INTO main.shares_frozen_events VALUES (?,?,?,?,'1000','1',?)",
                [(*key, value) for value in values],
            )
            spec = rec.select_specs(["corp.corporate_freeze_events"])[0]
            report = rec.reconcile_table(target, legacy, spec)
            assert report.key_recall == pytest.approx(1.0)
            return report.passed, report.reasons, report.value_metrics

    fwd = _compare(legacy_pair)
    rev = _compare((legacy_pair[1], legacy_pair[0]))
    assert fwd == rev
    assert fwd[0] is expect_pass
    if expect_pass:
        assert fwd[2]["unfrozen_number"]["within_tol_ratio"] == pytest.approx(1.0)
    else:
        assert "value_drift:unfrozen_number" in fwd[1]
        assert fwd[2]["unfrozen_number"]["within_tol_ratio"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("require_unique_keys", "target_val", "legacy_val"),
    [
        (False, 100.0, "bad-number"),
        (False, None, "bad-number"),
        (True, 100.0, "bad-number"),
    ],
    ids=["non_unique_finite_vs_bad", "non_unique_null_vs_bad", "unique_finite_vs_bad"],
)
def test_nere3697_r2_p1_2_invalid_numeric_value_fails_closed(
    require_unique_keys: bool, target_val: float | None, legacy_val: str
) -> None:
    """Gate 1 R2 P1-2: unparseable numeric strings fail closed instead of silently dropping out of compared denominator."""
    with duckdb.connect(":memory:") as target, duckdb.connect(":memory:") as legacy:
        target.execute(
            "CREATE SCHEMA corp; CREATE TABLE corp.corporate_freeze_events("
            "instrument_id VARCHAR, pub_date DATE, frozen_person VARCHAR, start_date DATE, "
            "frozen_number DOUBLE, frozen_total_ratio DOUBLE, unfrozen_number DOUBLE)"
        )
        legacy.execute(
            "CREATE TABLE main.shares_frozen_events("
            "stock_code VARCHAR, pub_date DATE, frozen_person VARCHAR, start_date DATE, "
            "frozen_number VARCHAR, frozen_total_ratio VARCHAR, unfrozen_number VARCHAR)"
        )
        rows = [("A", 100.0, "100"), ("B", target_val, legacy_val)]
        for holder, t_v, l_v in rows:
            key = ("000001.XSHE", "2024-05-10", holder, "2024-05-01")
            target.execute("INSERT INTO corp.corporate_freeze_events VALUES (?,?,?,?,1000,1,?)", [*key, t_v])
            legacy.execute("INSERT INTO main.shares_frozen_events VALUES (?,?,?,?,'1000','1',?)", [*key, l_v])
        base_spec = rec.select_specs(["corp.corporate_freeze_events"])[0]
        spec = (
            base_spec
            if not require_unique_keys
            else rec.ReconcileSpec(
                base_spec.target_table, base_spec.legacy_table, base_spec.overlap_start, base_spec.overlap_end,
                base_spec.join_keys, value_columns=base_spec.value_columns, require_unique_keys=True,
                date_column=base_spec.date_column,
            )
        )
        with pytest.raises(ValueError, match="bad-number"):
            rec.reconcile_table(target, legacy, spec)


# ---- 10. NERE-3668 C8: alt.macro_indicator_events Option-A reconcile & macro_i1 ----


def test_nere3668_c8_macro_reconcile_option_a_multi_run_id_and_ignores_monthly() -> None:
    """NERE-3668 C8: latest run_id wins, legacy monthly tables ignored, allowed 2 tables match cleanly."""
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA alt; CREATE TABLE alt.macro_indicator_events("
            "indicator_id VARCHAR, source_table VARCHAR, source_record_id BIGINT, "
            "event_date DATE, pub_date DATE, announced_at_utc TIMESTAMPTZ, "
            "pub_date_source VARCHAR, value DOUBLE)"
        )
        t_conn.execute(
            "INSERT INTO alt.macro_indicator_events VALUES "
            "('interest_rate', 'macro.MAC_LEND_RATE', 101, '2024-01-02', '2024-01-02', NULL, 'native_day', 1.85),"
            "('report_calendar', 'macro.MAC_STATS_REPORT_CALENDAR', 9693, '2022-10-18', '2022-10-18', TIMESTAMPTZ '2022-10-18 02:00:00+00', 'official_calendar', NULL)"
        )
        l_conn.execute(
            "CREATE TABLE main.regime_factor1_macro_events("
            "run_id VARCHAR, source_table VARCHAR, event_date DATE, availability_date DATE, details_json VARCHAR)"
        )
        l_conn.executemany(
            "INSERT INTO main.regime_factor1_macro_events VALUES (?,?,?,?,?)",
            [
                # Stale run_id (wrong rate 9.99) superseded by latest run_id '2026-09-30_02' (1.85).
                ("2026-09-30_01", "MAC_LEND_RATE", "2024-01-02", "2024-01-02", json.dumps({"id": 101, "day": "2024-01-02", "interest_rate": 9.99})),
                ("2026-09-30_02", "macro.MAC_LEND_RATE", "2024-01-02", "2024-01-02", json.dumps({"id": 101, "day": "2024-01-02", "interest_rate": 1.85})),
                ("2026-09-30_02", "MAC_STATS_REPORT_CALENDAR", "2022-10-18", "2022-10-18", json.dumps({"id": 9693, "report_date": "2022-10-18 10:00:00", "content": "FAI"})),
                # All 5 quarantined monthly tables present in legacy must be ignored automatically.
                ("2026-09-30_02", "macro.MAC_CPI_MONTH", "2024-01-31", None, json.dumps({"id": 1, "stat_month": "2024-01", "cpi_month": "100.8"})),
                ("2026-09-30_02", "MAC_MONEY_SUPPLY_MONTH", "2024-01-31", None, json.dumps({"id": 2, "stat_month": "2024-01", "m2": 297.0})),
                ("2026-09-30_02", "macro.MAC_FIXED_INVESTMENT", "2024-01-31", None, json.dumps({"id": 3, "stat_month": "2024-01", "fixed_assets_investment": 50.0})),
                ("2026-09-30_02", "MAC_INDUSTRY_ESTATE_INVEST_MONTH", "2024-01-31", None, json.dumps({"id": 4, "stat_month": "2024-01", "invest": 10.0})),
                ("2026-09-30_02", "macro.MAC_SOCIAL_SCALE_FINANCE_MONTH", "2024-01-31", None, json.dumps({"id": 5, "stat_month": "2024-01", "social_finance_scale": 60.0})),
            ],
        )
        spec = rec.select_specs(["alt.macro_indicator_events"])[0]
        report = rec.reconcile_table(t_conn, l_conn, spec)
    assert report.passed is True
    assert report.legacy_distinct_keys == 2 and report.matched_keys == 2
    assert report.key_recall == pytest.approx(1.0)
    assert report.value_metrics["value"]["within_tol_ratio"] == pytest.approx(1.0)
    assert report.exact_metrics["event_date"]["match_ratio"] == pytest.approx(1.0)
    assert report.exact_metrics["pub_date"]["match_ratio"] == pytest.approx(1.0)
    assert report.special_metrics["disallowed_source_table_rows"] == 0
    assert report.special_metrics["calendar_missing_utc_rows"] == 0
    assert report.special_metrics["native_day_nonnull_utc_rows"] == 0
    assert report.special_metrics["sentinel_or_null_pub_date_rows"] == 0


@pytest.mark.parametrize(
    ("bad_row", "expect_reason"),
    [
        (
            ("cpi_month", "macro.MAC_CPI_MONTH", 555, "2024-01-31", "2024-02-09", "2024-02-09 01:30:00+00", "official_calendar", 100.8),
            "macro_disallowed_source_table",
        ),
        (
            ("report_calendar", "macro.MAC_STATS_REPORT_CALENDAR", 9694, "2024-02-09", "2024-02-09", None, "official_calendar", None),
            "macro_calendar_missing_announced_at_utc",
        ),
        (
            ("interest_rate", "macro.MAC_LEND_RATE", 102, "2024-01-03", "2024-01-03", "2024-01-03 07:00:00+00", "native_day", 1.80),
            "macro_native_day_unexpected_announced_at_utc",
        ),
        (
            ("interest_rate", "macro.MAC_LEND_RATE", 103, "1989-12-31", "1989-12-31", None, "native_day", 1.50),
            "macro_sentinel_or_null_pub_date",
        ),
    ],
    ids=["disallowed_monthly_table", "calendar_null_utc", "native_day_nonnull_utc", "sentinel_pub_date"],
)
def test_nere3668_c8_macro_i1_target_violations_fail_closed(
    bad_row: tuple[Any, ...], expect_reason: str
) -> None:
    """NERE-3668 C8: macro_i1 rejects disallowed tables, missing/unexpected UTC, and sentinel pub_date."""
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA alt; CREATE TABLE alt.macro_indicator_events("
            "indicator_id VARCHAR, source_table VARCHAR, source_record_id BIGINT, "
            "event_date DATE, pub_date DATE, announced_at_utc TIMESTAMPTZ, "
            "pub_date_source VARCHAR, value DOUBLE)"
        )
        t_conn.execute(
            "INSERT INTO alt.macro_indicator_events VALUES "
            "('interest_rate', 'macro.MAC_LEND_RATE', 101, '2024-01-02', '2024-01-02', NULL, 'native_day', 1.85)"
        )
        t_conn.execute(
            "INSERT INTO alt.macro_indicator_events VALUES (?,?,?,?,?,CAST(? AS TIMESTAMPTZ),?,?)",
            list(bad_row),
        )
        l_conn.execute(
            "CREATE TABLE main.regime_factor1_macro_events("
            "run_id VARCHAR, source_table VARCHAR, event_date DATE, availability_date DATE, details_json VARCHAR)"
        )
        l_conn.execute(
            "INSERT INTO main.regime_factor1_macro_events VALUES (?,?,?,?,?)",
            ["2026-09-30_01", "macro.MAC_LEND_RATE", "2024-01-02", "2024-01-02", json.dumps({"id": 101, "day": "2024-01-02", "interest_rate": 1.85})],
        )
        report = rec.reconcile_table(t_conn, l_conn, rec.select_specs(["alt.macro_indicator_events"])[0])
    assert report.passed is False
    assert expect_reason in report.reasons


def test_nere3668_c8_macro_same_run_id_duplicate_and_value_drift_fail_closed() -> None:
    """NERE-3668 C8: duplicate key within the same latest run_id still fails closed; rate drift fails value_drift:value."""
    spec = rec.select_specs(["alt.macro_indicator_events"])[0]
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA alt; CREATE TABLE alt.macro_indicator_events("
            "indicator_id VARCHAR, source_table VARCHAR, source_record_id BIGINT, "
            "event_date DATE, pub_date DATE, announced_at_utc TIMESTAMPTZ, "
            "pub_date_source VARCHAR, value DOUBLE)"
        )
        t_conn.execute(
            "INSERT INTO alt.macro_indicator_events VALUES "
            "('interest_rate', 'macro.MAC_LEND_RATE', 101, '2024-01-02', '2024-01-02', NULL, 'native_day', 1.85)"
        )
        l_conn.execute(
            "CREATE TABLE main.regime_factor1_macro_events("
            "run_id VARCHAR, source_table VARCHAR, event_date DATE, availability_date DATE, details_json VARCHAR)"
        )
        l_conn.executemany(
            "INSERT INTO main.regime_factor1_macro_events VALUES (?,?,?,?,?)",
            [
                ("r2", "macro.MAC_LEND_RATE", "2024-01-02", "2024-01-02", json.dumps({"id": 101, "day": "2024-01-02", "interest_rate": 1.85})),
                ("r2", "macro.MAC_LEND_RATE", "2024-01-02", "2024-01-02", json.dumps({"id": 101, "day": "2024-01-02", "interest_rate": 1.85})),
            ],
        )
        dup_rep = rec.reconcile_table(t_conn, l_conn, spec)
        assert dup_rep.passed is False and "duplicate_join_keys" in dup_rep.reasons

    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA alt; CREATE TABLE alt.macro_indicator_events("
            "indicator_id VARCHAR, source_table VARCHAR, source_record_id BIGINT, "
            "event_date DATE, pub_date DATE, announced_at_utc TIMESTAMPTZ, "
            "pub_date_source VARCHAR, value DOUBLE)"
        )
        t_conn.execute(
            "INSERT INTO alt.macro_indicator_events VALUES "
            "('interest_rate', 'macro.MAC_LEND_RATE', 101, '2024-01-02', '2024-01-02', NULL, 'native_day', 2.50)"
        )
        l_conn.execute(
            "CREATE TABLE main.regime_factor1_macro_events("
            "run_id VARCHAR, source_table VARCHAR, event_date DATE, availability_date DATE, details_json VARCHAR)"
        )
        l_conn.execute(
            "INSERT INTO main.regime_factor1_macro_events VALUES (?,?,?,?,?)",
            ["r2", "macro.MAC_LEND_RATE", "2024-01-02", "2024-01-02", json.dumps({"id": 101, "day": "2024-01-02", "interest_rate": 1.85})],
        )
        drift_rep = rec.reconcile_table(t_conn, l_conn, spec)
        assert drift_rep.passed is False and "value_drift:value" in drift_rep.reasons


@pytest.mark.parametrize(
    ("raw_report_date", "expected_day", "expected_utc"),
    [
        ("2024-05-01 00:30:00", "2024-05-01", "2024-04-30 16:30:00+00"),
        ("2024-04-30T16:30:00Z", "2024-05-01", "2024-04-30 16:30:00+00"),
    ],
    ids=["shanghai_naive", "utc_z_cross_day"],
)
def test_nere3668_r1_p1_1_macro_reconcile_uses_eligible_native_calendar_dates(
    raw_report_date: str, expected_day: str, expected_utc: str
) -> None:
    """Gate 1 R1 P1-1: calendar reconcile excludes timeless report_date rows and projects Shanghai date from details_json."""
    with duckdb.connect() as target, duckdb.connect() as legacy:
        target.execute(
            "CREATE SCHEMA alt;"
            "CREATE TABLE alt.macro_indicator_events(indicator_id VARCHAR, "
            "source_table VARCHAR, source_record_id BIGINT, event_date DATE, "
            "pub_date DATE, announced_at_utc TIMESTAMPTZ, pub_date_source VARCHAR, value DOUBLE);"
            "INSERT INTO alt.macro_indicator_events VALUES ('report_calendar', "
            "'macro.MAC_STATS_REPORT_CALENDAR', 1, ?, ?, CAST(? AS TIMESTAMPTZ), 'official_calendar', NULL)",
            [expected_day, expected_day, expected_utc],
        )
        legacy.execute(
            "CREATE TABLE main.regime_factor1_macro_events(run_id VARCHAR, "
            "source_table VARCHAR, event_date DATE, availability_date DATE, details_json VARCHAR)"
        )
        legacy.executemany(
            "INSERT INTO main.regime_factor1_macro_events VALUES (?,?,?,?,?)",
            [
                ("r1", "MAC_STATS_REPORT_CALENDAR", "2024-05-01", "2024-05-02", json.dumps({"id": 1, "report_date": raw_report_date, "content": "scheduled"})),
                ("r1", "MAC_STATS_REPORT_CALENDAR", "2024-05-01", "2024-05-01", json.dumps({"id": 2, "report_date": "2024-05-01", "content": "timeless"})),
            ],
        )
        spec, = rec.select_specs(["alt.macro_indicator_events"])
        report = rec.reconcile_table(target, legacy, spec)
    assert report.passed, report.reasons
    assert report.legacy_distinct_keys == report.matched_keys == 1


@pytest.mark.parametrize("case", ["missing_calendar", "null_lend_rate", "calendar_date_mismatch_masked"])
def test_nere3668_r1_p1_2_macro_reconcile_rejects_masked_losses(case: str) -> None:
    """Gate 1 R1 P1-2: enforce per-source recall/date thresholds and one-sided NULL parity on lend-rate value."""
    with duckdb.connect() as target, duckdb.connect() as legacy:
        target.execute(
            "CREATE SCHEMA alt;"
            "CREATE TABLE alt.macro_indicator_events(indicator_id VARCHAR, "
            "source_table VARCHAR, source_record_id BIGINT, event_date DATE, "
            "pub_date DATE, announced_at_utc TIMESTAMPTZ, pub_date_source VARCHAR, value DOUBLE)"
        )
        legacy.execute(
            "CREATE TABLE main.regime_factor1_macro_events(run_id VARCHAR, source_table VARCHAR, details_json VARCHAR)"
        )
        stop = 201 if case != "null_lend_rate" else 3
        target.execute(
            "INSERT INTO alt.macro_indicator_events "
            "SELECT 'interest_rate','macro.MAC_LEND_RATE',i,'2024-05-01','2024-05-01',"
            "NULL,'native_day', CASE WHEN ? AND i=1 THEN NULL ELSE 1.5 END "
            "FROM range(1, ?) r(i)",
            [case == "null_lend_rate", stop],
        )
        legacy.execute(
            "INSERT INTO main.regime_factor1_macro_events SELECT 'r1', "
            "'MAC_LEND_RATE',json_object('id',i,'day','2024-05-01','interest_rate',1.5) "
            "FROM range(1, ?) r(i)",
            [stop],
        )
        if case in ("missing_calendar", "calendar_date_mismatch_masked"):
            legacy.execute(
                "INSERT INTO main.regime_factor1_macro_events VALUES "
                "('r1','MAC_STATS_REPORT_CALENDAR',?)",
                [json.dumps({"id": 1, "report_date": "2024-05-01 09:30:00", "content": "scheduled"})],
            )
        if case == "calendar_date_mismatch_masked":
            target.execute(
                "INSERT INTO alt.macro_indicator_events VALUES ('report_calendar', "
                "'macro.MAC_STATS_REPORT_CALENDAR', 1, '2024-05-02', '2024-05-02', "
                "TIMESTAMPTZ '2024-05-02 01:30:00+00', 'official_calendar', NULL)"
            )
        spec, = rec.select_specs(["alt.macro_indicator_events"])
        report = rec.reconcile_table(target, legacy, spec)
    assert report.passed is False


# ---- 12. NERE-3703 C1–C2: DATE/TIMESTAMP coalesce_empty & corporate_freeze_events NULL start_date ----


@pytest.mark.parametrize("reverse_target", [False, True], ids=["target_asc_legacy_desc", "target_desc_legacy_asc"])
def test_nere3703_c1_freeze_null_start_date_multidup_reverse_order_reconciles(reverse_target: bool) -> None:
    """NERE-3703 C1: corporate_freeze_events reconciles NULL start_date (with multi-row ties in opposite order) + non-null rows."""
    spec = rec.select_specs(["corp.corporate_freeze_events"])[0]
    assert spec.coalesce_empty_key_columns == ("start_date",)
    rows = [
        ("000001.XSHE", "2024-05-10", "HolderNull", None, 200.0, 0.2, 0.0),
        ("000001.XSHE", "2024-05-10", "HolderNull", None, 1000.0, 1.0, 50.0),
        ("000001.XSHE", "2024-05-10", "HolderDated", "2024-05-01", 500.0, 0.5, 10.0),
    ]
    t_rows = list(reversed(rows)) if reverse_target else list(rows)
    l_rows = list(rows) if reverse_target else list(reversed(rows))
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA corp; CREATE TABLE corp.corporate_freeze_events("
            "instrument_id VARCHAR, pub_date DATE, frozen_person VARCHAR, start_date DATE, "
            "frozen_number DOUBLE, frozen_total_ratio DOUBLE, unfrozen_number DOUBLE)"
        )
        l_conn.execute(
            "CREATE TABLE main.shares_frozen_events("
            "stock_code VARCHAR, pub_date DATE, frozen_person VARCHAR, start_date DATE, "
            "frozen_number DOUBLE, frozen_total_ratio DOUBLE, unfrozen_number DOUBLE)"
        )
        t_conn.executemany("INSERT INTO corp.corporate_freeze_events VALUES (?,?,?,?,?,?,?)", t_rows)
        l_conn.executemany("INSERT INTO main.shares_frozen_events VALUES (?,?,?,?,?,?,?)", l_rows)
        report = rec.reconcile_table(t_conn, l_conn, spec)
    assert report.passed is True, report.reasons
    assert report.legacy_distinct_keys == 2
    assert report.matched_keys == 2
    assert report.key_recall == pytest.approx(1.0)
    for col in ("frozen_number", "frozen_total_ratio", "unfrozen_number"):
        assert report.value_metrics[col]["compared"] == 2
        assert report.value_metrics[col]["within_tol_ratio"] == pytest.approx(1.0)
        assert report.value_metrics[col]["max_abs_diff"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("col_type", "date_col", "coalesce_empty", "expected_sql"),
    [
        ("DATE", None, False, 'CAST("start_date" AS DATE)'),
        ("DATE", None, True, 'COALESCE(CAST(CAST("start_date" AS DATE) AS VARCHAR), \'\')'),
        ("TIMESTAMP", None, False, 'CAST("start_date" AS DATE)'),
        ("TIMESTAMP", None, True, 'COALESCE(CAST(CAST("start_date" AS DATE) AS VARCHAR), \'\')'),
        ("TIMESTAMP WITH TIME ZONE", None, True, 'COALESCE(CAST(CAST("start_date" AS DATE) AS VARCHAR), \'\')'),
        ("VARCHAR", "start_date", False, 'CAST("start_date" AS DATE)'),
        ("VARCHAR", "start_date", True, 'COALESCE(CAST(CAST("start_date" AS DATE) AS VARCHAR), \'\')'),
    ],
    ids=[
        "date_false",
        "date_true",
        "timestamp_false",
        "timestamp_true",
        "timestamptz_true",
        "date_col_false",
        "date_col_true",
    ],
)
def test_nere3703_c2_key_sql_date_timestamp_coalesce_contract(
    col_type: str, date_col: str | None, coalesce_empty: bool, expected_sql: str
) -> None:
    """NERE-3703 C2: _key_sql preserves CAST AS DATE when coalesce_empty=False and normalizes to YYYY-MM-DD/'' when True."""
    assert rec._key_sql("start_date", date_col, {"start_date": col_type}, coalesce_empty=coalesce_empty) == expected_sql


@pytest.mark.parametrize("coalesce_enabled", [False, True], ids=["coalesce_false", "coalesce_true"])
def test_nere3703_c2_timestamp_vs_date_coalesce_and_missing_null_key_recall(coalesce_enabled: bool) -> None:
    """NERE-3703 C2: TIMESTAMP vs DATE normalizes to YYYY-MM-DD and '' under coalesce_empty=True, keeps NULL non-match when False, and penalizes missing NULL keys."""
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute("CREATE TABLE main.t_dt (id VARCHAR, start_date DATE, val DOUBLE)")
        l_conn.execute("CREATE TABLE main.l_dt (id VARCHAR, start_date TIMESTAMP, val DOUBLE)")
        t_conn.executemany(
            "INSERT INTO main.t_dt VALUES (?,?,?)",
            [("A", "2024-05-01", 10.0), ("B", None, 20.0)],
        )
        l_conn.executemany(
            "INSERT INTO main.l_dt VALUES (?,?,?)",
            [("A", "2024-05-01 15:30:00", 10.0), ("B", None, 20.0)],
        )
        spec = rec.ReconcileSpec(
            "main.t_dt",
            "main.l_dt",
            None,
            None,
            ("id", "start_date"),
            value_columns=("val",),
            min_recall=1.0,
            coalesce_empty_key_columns=("start_date",) if coalesce_enabled else (),
        )
        report = rec.reconcile_table(t_conn, l_conn, spec)
    if coalesce_enabled:
        assert report.passed is True, report.reasons
        assert report.matched_keys == 2
        assert report.key_recall == pytest.approx(1.0)
    else:
        assert report.passed is False
        assert "recall_below_threshold" in report.reasons
        assert report.matched_keys == 1
        assert report.key_recall == pytest.approx(0.5)


def test_nere3703_c2_freeze_missing_null_start_date_drops_recall_and_unique_dup_fails_closed() -> None:
    """NERE-3703 C2: missing NULL start_date key lowers recall (never skipped); unique-key duplicate NULLs fail closed."""
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA corp; CREATE TABLE corp.corporate_freeze_events("
            "instrument_id VARCHAR, pub_date DATE, frozen_person VARCHAR, start_date DATE, "
            "frozen_number DOUBLE, frozen_total_ratio DOUBLE, unfrozen_number DOUBLE)"
        )
        l_conn.execute(
            "CREATE TABLE main.shares_frozen_events("
            "stock_code VARCHAR, pub_date DATE, frozen_person VARCHAR, start_date DATE, "
            "frozen_number DOUBLE, frozen_total_ratio DOUBLE, unfrozen_number DOUBLE)"
        )
        t_conn.execute(
            "INSERT INTO corp.corporate_freeze_events VALUES ('000001.XSHE','2024-05-10','HolderDated','2024-05-01',500.0,0.5,10.0)"
        )
        l_conn.executemany(
            "INSERT INTO main.shares_frozen_events VALUES (?,?,?,?,?,?,?)",
            [
                ("000001.XSHE", "2024-05-10", "HolderDated", "2024-05-01", 500.0, 0.5, 10.0),
                ("000001.XSHE", "2024-05-10", "HolderNull", None, 200.0, 0.2, 0.0),
            ],
        )
        miss_rep = rec.reconcile_table(t_conn, l_conn, rec.select_specs(["corp.corporate_freeze_events"])[0])
    assert miss_rep.passed is False
    assert "recall_below_threshold" in miss_rep.reasons
    assert miss_rep.legacy_distinct_keys == 2
    assert miss_rep.matched_keys == 1
    assert miss_rep.key_recall == pytest.approx(0.5)

    # With require_unique_keys=True + coalesce_empty_key_columns=('start_date',), two NULL DATE keys collapse to '' and trigger duplicate_join_keys.
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute("CREATE TABLE main.t_dt (id VARCHAR, start_date DATE); INSERT INTO main.t_dt VALUES ('B', NULL), ('B', NULL)")
        l_conn.execute("CREATE TABLE main.l_dt (id VARCHAR, start_date TIMESTAMP); INSERT INTO main.l_dt VALUES ('B', NULL)")
        dup_spec = rec.ReconcileSpec(
            "main.t_dt", "main.l_dt", None, None, ("id", "start_date"),
            require_unique_keys=True, coalesce_empty_key_columns=("start_date",),
        )
        dup_rep = rec.reconcile_table(t_conn, l_conn, dup_spec)
    assert dup_rep.passed is False
    assert "duplicate_join_keys" in dup_rep.reasons
    assert dup_rep.special_metrics["target_duplicate_rows"] == 1


# ---- 13. NERE-3711 C1–C5: Tier 4 4-Table Preset & details_json Projection Fixes ----


@pytest.mark.parametrize(
    ("case", "expect_pass", "expect_reason"),
    [
        ("dual_source_record_id_pass", True, None),
        ("dup_same_source_record_id", False, "duplicate_join_keys"),
        ("tamper_report_date", False, "exact_mismatch:report_date"),
        ("tamper_report_type", False, "exact_mismatch:report_type"),
    ],
)
def test_nere3711_c1_audit_opinion_source_record_id_key_and_tamper_guards(
    case: str, expect_pass: bool, expect_reason: str | None
) -> None:
    """NERE-3711 C1: audit_opinion reconciles via source_record_id while catching duplicate IDs and report_date/type tampering."""
    spec = rec.select_specs(["alt.event_audit_opinion"])[0]
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA alt; CREATE TABLE alt.event_audit_opinion("
            "instrument_id VARCHAR, source_record_id BIGINT, pub_date DATE, report_date DATE, "
            "report_type VARCHAR, opinion_type_id INTEGER, opinion_type VARCHAR, accounting_firm VARCHAR)"
        )
        l_conn.execute(
            "CREATE TABLE main.audit_opinion_events("
            "stock_code VARCHAR, source_record_id BIGINT, pub_date DATE, report_date DATE, "
            "report_type VARCHAR, opinion_type_id INTEGER, opinion_type VARCHAR, accounting_firm VARCHAR)"
        )
        base_rows = [
            ("000001.XSHE", 1001, "2024-04-20", "2023-12-31", "annual", 1, "standard_unqualified", "FirmA"),
            ("000001.XSHE", 1002, "2024-04-20", "2023-12-31", "annual", 2, "unqualified_with_emphasis", "FirmA"),
        ]
        t_rows = list(base_rows)
        l_rows = list(base_rows)
        if case == "dup_same_source_record_id":
            l_rows.append(base_rows[0])
        elif case == "tamper_report_date":
            t_rows[1] = ("000001.XSHE", 1002, "2024-04-20", "2024-03-31", "annual", 2, "unqualified_with_emphasis", "FirmA")
        elif case == "tamper_report_type":
            t_rows[1] = ("000001.XSHE", 1002, "2024-04-20", "2023-12-31", "interim", 2, "unqualified_with_emphasis", "FirmA")
        t_conn.executemany("INSERT INTO alt.event_audit_opinion VALUES (?,?,?,?,?,?,?,?)", t_rows)
        l_conn.executemany("INSERT INTO main.audit_opinion_events VALUES (?,?,?,?,?,?,?,?)", l_rows)
        report = rec.reconcile_table(t_conn, l_conn, spec)
    assert report.passed is expect_pass, report.reasons
    if expect_pass:
        assert report.legacy_distinct_keys == 2
        assert report.matched_keys == 2
        assert report.key_recall == pytest.approx(1.0)
        for col in ("report_date", "report_type", "opinion_type_id", "opinion_type", "accounting_firm"):
            assert report.exact_metrics[col]["match_ratio"] == pytest.approx(1.0)
    else:
        assert expect_reason in report.reasons


@pytest.mark.parametrize(
    ("case", "expect_pass", "expect_reason"),
    [
        ("clean_2025_off_job", True, None),
        ("missing_2025_off_job_target", False, "recall_below_threshold"),
        ("dup_2025_off_job_key", False, "duplicate_join_keys"),
    ],
)
def test_nere3711_c2_management_appointment_on_job_filter_and_guards(
    case: str, expect_pass: bool, expect_reason: str | None
) -> None:
    """NERE-3711 C2: management_appointment filters on_job='0' in 2025-01-01..2026-09-30 and catches target gaps/dups."""
    spec = rec.select_specs(["alt.event_management_appointment"])[0]
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA alt; CREATE TABLE alt.event_management_appointment("
            "instrument_id VARCHAR, source_record_id VARCHAR, pub_date DATE, person_id VARCHAR, "
            "person_name VARCHAR, title_class_id VARCHAR, title VARCHAR, start_date DATE, leave_date DATE, on_job VARCHAR)"
        )
        l_conn.execute(
            "CREATE TABLE main.management_appointment_events("
            "stock_code VARCHAR, source_id VARCHAR, pub_date DATE, person_id VARCHAR, "
            "person_name VARCHAR, title_class_id VARCHAR, title VARCHAR, start_date DATE, leave_date DATE, on_job VARCHAR)"
        )
        valid_off_job = [
            ("000001.XSHE", "s1", "2025-03-15", "p1", "Alice", "c1", "CFO", "2022-01-01", "2025-03-14", "0"),
            ("000002.XSHE", "s2", "2026-06-20", "p2", "Bob", "c2", "CTO", "2023-05-01", "2026-06-19", "0"),
        ]
        # Target has an active on_job='1' row whose pub_date drifted later; legacy has original on_job='1' + expired 2024-08-01 on_job='0'.
        t_rows = [
            *valid_off_job,
            ("000001.XSHE", "s_active", "2026-02-01", "p3", "Carol", "c3", "CEO", "2024-01-01", None, "1"),
        ]
        l_rows = [
            *valid_off_job,
            ("000001.XSHE", "s_active", "2025-06-01", "p3", "Carol", "c3", "CEO", "2024-01-01", None, "1"),
            ("000003.XSHE", "s_old", "2024-08-01", "p4", "Dave", "c4", "Director", "2021-01-01", "2024-07-31", "0"),
        ]
        if case == "missing_2025_off_job_target":
            t_rows = [r for r in t_rows if r[1] != "s2"]
        elif case == "dup_2025_off_job_key":
            l_rows.append(valid_off_job[0])
        t_conn.executemany("INSERT INTO alt.event_management_appointment VALUES (?,?,?,?,?,?,?,?,?,?)", t_rows)
        l_conn.executemany("INSERT INTO main.management_appointment_events VALUES (?,?,?,?,?,?,?,?,?,?)", l_rows)
        report = rec.reconcile_table(t_conn, l_conn, spec)
    assert report.passed is expect_pass, report.reasons
    if expect_pass:
        assert report.target_distinct_keys == 2
        assert report.legacy_distinct_keys == 2
        assert report.matched_keys == 2
        assert report.key_recall == pytest.approx(1.0)
        for col in ("person_id", "person_name", "title_class_id", "title", "start_date", "leave_date", "on_job"):
            assert report.exact_metrics[col]["match_ratio"] == pytest.approx(1.0)
    else:
        assert expect_reason in report.reasons


def test_nere3711_c2_legacy_eq_filters_with_active_lifecycle_carries_params() -> None:
    """NERE-3711 R1: legacy_eq_filters combines cleanly with legacy_active_lifecycle base_where/base_params."""
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        l_conn.execute(
            "CREATE TABLE main.security_master(stock_code VARCHAR, start_date DATE, end_date DATE); "
            "INSERT INTO main.security_master VALUES ('000001.XSHE', '2020-01-01', '2200-01-01')"
        )
        t_conn.execute(
            "CREATE TABLE main.t_lc(instrument_id VARCHAR, trade_date DATE, tag VARCHAR, flag BOOLEAN); "
            "INSERT INTO main.t_lc VALUES ('000001.XSHE', '2025-01-02', 'keep', true)"
        )
        l_conn.execute(
            "CREATE TABLE main.l_lc(stock_code VARCHAR, date DATE, tag VARCHAR, flag BOOLEAN); "
            "INSERT INTO main.l_lc VALUES "
            "('000001.XSHE', '2025-01-02', 'keep', true),"
            "('000001.XSHE', '2019-06-01', 'keep', true),"
            "('000001.XSHE', '2025-01-02', 'drop', false)"
        )
        spec = rec.ReconcileSpec(
            "main.t_lc", "main.l_lc", "2019-01-01", "2025-12-31",
            (("instrument_id", "stock_code"), ("trade_date", "date")),
            bool_columns=("flag",),
            special_check="legacy_active_lifecycle",
            target_eq_filters=(("tag", "keep"),),
            legacy_eq_filters=(("tag", "keep"),),
        )
        report = rec.reconcile_table(t_conn, l_conn, spec)
    assert report.passed is True, report.reasons
    assert report.legacy_distinct_keys == 1
    assert report.special_metrics["legacy_lifecycle_filtered"] is True
    assert report.special_metrics["legacy_excluded_out_of_lifecycle_rows"] == 1


@pytest.mark.parametrize(
    ("case", "expect_pass", "expect_reason"),
    [
        ("clean_cross_run_id", True, None),
        ("same_run_id_duplicate", False, "duplicate_join_keys"),
        ("legacy_has_oi_target_null_fails", False, "value_drift:open_interest"),
    ],
)
def test_nere3711_c3_index_futures_details_json_projection_and_run_id_dedup(
    case: str, expect_pass: bool, expect_reason: str | None
) -> None:
    """NERE-3711 C3: index_futures details_json mode dedups cross-run_id, skips secondary table, and fails closed on same-run_id dups."""
    spec = rec.select_specs(["alt.derivatives_index_futures_1d"])[0]
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA alt; CREATE TABLE alt.derivatives_index_futures_1d("
            "contract_id VARCHAR, trade_date DATE, open DOUBLE, high DOUBLE, low DOUBLE, "
            "close DOUBLE, volume DOUBLE, money DOUBLE, open_interest DOUBLE)"
        )
        t_oi = None if case == "legacy_has_oi_target_null_fails" else 50000.0
        t_conn.executemany(
            "INSERT INTO alt.derivatives_index_futures_1d VALUES (?,?,?,?,?,?,?,?,?)",
            [
                ("IF9999.CCFX", "2024-05-10", 3600.0, 3650.0, 3580.0, 3620.0, 80000.0, 8.6e10, t_oi),
                ("IM9999.CCFX", "2024-05-10", 5400.0, 5450.0, 5360.0, 5420.0, 60000.0, 6.5e10, t_oi),
            ],
        )
        l_conn.execute(
            "CREATE TABLE main.regime_factor1_index_futures_daily("
            "run_id VARCHAR, event_date DATE, details_json VARCHAR)"
        )
        l_conn.execute(
            "CREATE TABLE main.regime_factor1_derivatives_daily("
            "run_id VARCHAR, source_table VARCHAR, event_date DATE, details_json VARCHAR)"
        )
        if_payload: dict[str, Any] = {
            "code": "IF9999.CCFX", "open": 3600.0, "high": 3650.0, "low": 3580.0,
            "close": 3620.0, "volume": 80000.0, "money": 8.6e10,
        }
        im_payload: dict[str, Any] = {
            "code": "IM9999.CCFX", "open": 5400.0, "high": 5450.0, "low": 5360.0,
            "close": 5420.0, "volume": 60000.0, "money": 6.5e10,
        }
        if case == "legacy_has_oi_target_null_fails":
            if_payload["open_interest"] = 50000.0
            im_payload["open_interest"] = 30000.0
        l_rows = [
            ("r1", "2024-05-10", json.dumps({"code": "IF9999.CCFX", "open": 1.0, "high": 1.0, "low": 1.0, "close": 9999.0, "volume": 1.0, "money": 1.0})),
            ("r2", "2024-05-10", json.dumps(if_payload)),
            ("r2", "2024-05-10", json.dumps(im_payload)),
            ("r2", "2024-05-10", json.dumps({"code": "T2406.CCFX", "open": 104.0, "high": 105.0, "low": 103.5, "close": 104.5, "volume": 100.0, "money": 1e8})),
        ]
        if case == "same_run_id_duplicate":
            l_rows.append(("r2", "2024-05-10", json.dumps(if_payload)))
        l_conn.executemany("INSERT INTO main.regime_factor1_index_futures_daily VALUES (?,?,?)", l_rows)
        # Unrelated secondary table rows must not be unioned in details_json mode.
        l_conn.execute(
            "INSERT INTO main.regime_factor1_derivatives_daily VALUES ('r2', 'jy.SIF_FinancefutureQuote', '2024-05-10', ?)",
            [json.dumps({"code": "IF2406.CCFX", "ClosePrice": 3620.0})],
        )
        report = rec.reconcile_table(t_conn, l_conn, spec)
    assert report.passed is expect_pass, report.reasons
    if expect_pass:
        assert report.legacy_distinct_keys == 2
        assert report.matched_keys == 2
        assert report.key_recall == pytest.approx(1.0)
        for col in ("open", "high", "low", "close", "volume", "money"):
            assert report.value_metrics[col]["within_tol_ratio"] == pytest.approx(1.0)
        assert report.value_metrics["open_interest"]["compared"] == 0
    else:
        assert expect_reason in report.reasons


@pytest.mark.parametrize(
    ("case", "expect_pass", "expect_reason"),
    [
        ("clean_all_3_exchanges", True, None),
        ("same_run_id_quote_duplicate", False, "duplicate_join_keys"),
    ],
)
def test_nere3711_c4_option_daily_details_json_projection_and_exchange_map(
    case: str, expect_pass: bool, expect_reason: str | None
) -> None:
    """NERE-3711 C4: option_daily details_json mode joins via InnerCode, maps 83/90/51 exchanges, drops commodity, and fails closed on same-run_id quote dups."""
    spec = rec.select_specs(["alt.derivatives_option_daily_1d"])[0]
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA alt; CREATE TABLE alt.derivatives_option_daily_1d("
            "contract_id VARCHAR, exchange_code VARCHAR, trade_date DATE, open DOUBLE, high DOUBLE, "
            "low DOUBLE, close DOUBLE, settle_price DOUBLE, volume DOUBLE, open_interest DOUBLE, exercise_price DOUBLE)"
        )
        t_conn.executemany(
            "INSERT INTO alt.derivatives_option_daily_1d VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [
                ("10006001.XSHG", "XSHG", "2024-05-10", 0.12, 0.15, 0.10, 0.14, 0.14, 1200.0, 5000.0, 2.5),
                ("90001001.XSHE", "XSHE", "2024-05-10", 0.22, 0.25, 0.20, 0.24, 0.24, 800.0, 3000.0, 3.0),
                ("IO2406-C-3500.CCFX", "CCFX", "2024-05-10", 120.0, 130.0, 115.0, 125.0, 126.0, 400.0, 2000.0, 3500.0),
            ],
        )
        l_conn.execute(
            "CREATE TABLE main.regime_factor1_derivatives_daily("
            "run_id VARCHAR, source_table VARCHAR, event_date DATE, details_json VARCHAR)"
        )
        l_conn.execute(
            "CREATE TABLE main.regime_factor1_option_contract_events("
            "run_id VARCHAR, source_table VARCHAR, details_json VARCHAR)"
        )
        q101 = {"InnerCode": 101, "OpenPrice": 0.12, "HighPrice": 0.15, "LowPrice": 0.10, "ClosePrice": 0.14, "SettlePrice": 0.14, "Volume": 1200, "OpenInterest": 5000}
        q_rows = [
            ("r1", "jy.Opt_DailyQuote", "2024-05-10", json.dumps({**q101, "ClosePrice": 9.99})),
            ("r2", "jy.Opt_DailyQuote", "2024-05-10", json.dumps(q101)),
            ("r2", "jy.Opt_DailyQuote", "2024-05-10", json.dumps({"InnerCode": 102, "OpenPrice": 0.22, "HighPrice": 0.25, "LowPrice": 0.20, "ClosePrice": 0.24, "SettlePrice": 0.24, "Volume": 800, "OpenInterest": 3000})),
            ("r2", "jy.Opt_DailyQuote", "2024-05-10", json.dumps({"InnerCode": 103, "OpenPrice": 120.0, "HighPrice": 130.0, "LowPrice": 115.0, "ClosePrice": 125.0, "SettlePrice": 126.0, "Volume": 400, "OpenInterest": 2000})),
            ("r2", "jy.Opt_DailyQuote", "2024-05-10", json.dumps({"InnerCode": 104, "OpenPrice": 50.0, "HighPrice": 55.0, "LowPrice": 45.0, "ClosePrice": 52.0, "SettlePrice": 52.0, "Volume": 10, "OpenInterest": 20})),
            ("r2", "jy.Opt_OptionContract", "2024-05-10", json.dumps({"InnerCode": 101, "StrikePrice": 2.5})),
            ("r2", "jy.SIF_FinancefutureQuote", "2024-05-10", json.dumps({"InnerCode": 101, "ClosePrice": 999.0})),
        ]
        if case == "same_run_id_quote_duplicate":
            q_rows.append(("r2", "jy.Opt_DailyQuote", "2024-05-10", json.dumps(q101)))
        l_conn.executemany("INSERT INTO main.regime_factor1_derivatives_daily VALUES (?,?,?,?)", q_rows)
        l_conn.executemany(
            "INSERT INTO main.regime_factor1_option_contract_events VALUES (?,?,?)",
            [
                ("r1", "jy.Opt_OptionContract", json.dumps({"InnerCode": 101, "Exchange": "83", "ContractCode": "10006001", "TradingCode": "510050C2406M02500", "StrikePrice": 99.0})),
                ("r2", "jy.Opt_OptionContract", json.dumps({"InnerCode": 101, "Exchange": "83", "ContractCode": "10006001", "TradingCode": "510050C2406M02500", "StrikePrice": 2.5})),
                ("r2", "jy.Opt_OptionContract", json.dumps({"InnerCode": 101, "Exchange": "83", "ContractCode": "10006001", "TradingCode": "510050C2406M02500", "StrikePrice": 2.5})),
                ("r2", "jy.Opt_OptionContract", json.dumps({"InnerCode": 102, "Exchange": "90", "ContractCode": "90001001", "TradingCode": "159919C2406M03000", "StrikePrice": 3.0})),
                ("r2", "jy.Opt_OptionContract", json.dumps({"InnerCode": 103, "Exchange": "51", "ContractCode": "IO2406C3500", "TradingCode": "IO2406-C-3500", "StrikePrice": 3500.0})),
                ("r2", "jy.Opt_OptionContract", json.dumps({"InnerCode": 104, "Exchange": "13", "ContractCode": "CU2406C70000", "TradingCode": "CU2406C70000", "StrikePrice": 70000.0})),
            ],
        )
        report = rec.reconcile_table(t_conn, l_conn, spec)
    assert report.passed is expect_pass, report.reasons
    if expect_pass:
        assert report.legacy_distinct_keys == 3
        assert report.matched_keys == 3
        assert report.key_recall == pytest.approx(1.0)
        for col in ("open", "high", "low", "close", "settle_price", "volume", "open_interest", "exercise_price"):
            assert report.value_metrics[col]["within_tol_ratio"] == pytest.approx(1.0)
    else:
        assert expect_reason in report.reasons


@pytest.mark.parametrize(
    "bad_filters",
    [
        (("bad col; --", "0"),),
        (("on_job",),),
        (("on_job", "0", "extra"),),
        (("on_job", 0),),
        ("on_job", "0"),
    ],
    ids=["invalid_identifier", "single_elem_tuple", "triple_elem_tuple", "non_str_value", "flat_str_tuple"],
)
def test_nere3711_c5_legacy_eq_filters_validation_fails_closed(bad_filters: Any) -> None:
    """NERE-3711 C5: invalid legacy_eq_filters identifiers or non-2-tuple entries raise ValueError in __post_init__."""
    with pytest.raises(ValueError):
        rec.ReconcileSpec("main.t", "main.l", None, None, ("k",), legacy_eq_filters=bad_filters)


def test_nere3711_c5_reconcile_spec_retains_legacy_not_null_positional_slot() -> None:
    """Gate 1 R1 P1-2: adding legacy_eq_filters keeps legacy_not_null_filters at its 28th positional slot."""
    spec = rec.ReconcileSpec(
        "main.t", "main.l", None, None, ("k",), (), (), 0.995, 1e-4, 1e-6, True,
        (), None, 0.995, 0.9999, 0.995, None, None, None, None, None, False, False,
        (), (), (), (), ("flag",),
    )
    assert spec.legacy_not_null_filters == ("flag",)
    assert spec.legacy_eq_filters == ()


# ---- 10. NERE-3728 CE-5: alt.equity_jq_factor_data_1d legacy_active_lifecycle filter ----


def test_nere3728_ce5_factor_data_legacy_active_lifecycle_filter() -> None:
    """NERE-3728 CE-5: alt.equity_jq_factor_data_1d excludes pre-IPO/post-delist legacy rows when main.security_master exists."""
    spec = rec.select_specs(["alt.equity_jq_factor_data_1d"])[0]
    assert spec.special_check == "legacy_active_lifecycle"
    col_defs = ", ".join(f'"{c}" DOUBLE' for c in rec.JQ_FACTOR_56_COLUMNS)
    placeholders = ", ".join("?" for _ in range(2 + len(rec.JQ_FACTOR_56_COLUMNS)))
    vals = tuple(float(i + 1) * 0.1 for i in range(len(rec.JQ_FACTOR_56_COLUMNS)))

    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        l_conn.execute(
            "CREATE TABLE main.security_master(stock_code VARCHAR, start_date DATE, end_date DATE); "
            "INSERT INTO main.security_master VALUES "
            "('000001.XSHE', '2020-03-02', '2200-01-01'), "
            "('000002.XSHE', '2010-01-04', '2020-03-02'), "
            "('000003.XSHE', '2010-01-04', NULL)"
        )
        t_conn.execute(f"CREATE SCHEMA alt; CREATE TABLE alt.equity_jq_factor_data_1d(instrument_id VARCHAR, trade_date DATE, {col_defs})")
        l_conn.execute(f"CREATE TABLE main.factor_data(stock_code VARCHAR, date DATE, {col_defs})")

        active_rows = [
            ("000001.XSHE", "2020-03-02", *vals),
            ("000002.XSHE", "2020-03-02", *vals),
            ("000003.XSHE", "2020-03-02", *vals),
        ]
        ghost_rows = [
            ("000001.XSHE", "2020-01-02", *vals),  # pre-IPO ghost
            ("000002.XSHE", "2020-06-02", *vals),  # post-delist ghost
        ]
        t_conn.executemany(f"INSERT INTO alt.equity_jq_factor_data_1d VALUES ({placeholders})", active_rows)
        l_conn.executemany(f"INSERT INTO main.factor_data VALUES ({placeholders})", [*active_rows, *ghost_rows])

        ok_rep = rec.reconcile_table(t_conn, l_conn, spec)
        assert ok_rep.passed is True, ok_rep.reasons
        assert ok_rep.special_metrics["legacy_lifecycle_filtered"] is True
        assert ok_rep.special_metrics["legacy_excluded_out_of_lifecycle_rows"] == 2
        assert ok_rep.legacy_distinct_keys == 3
        assert ok_rep.matched_keys == 3
        assert ok_rep.key_recall == pytest.approx(1.0)
        assert len(ok_rep.value_metrics) == 56
        assert all(m["within_tol_ratio"] == pytest.approx(1.0) for m in ok_rep.value_metrics.values())

        # Genuine missing in-lifecycle row must still fail recall_below_threshold.
        t_conn.execute("DELETE FROM alt.equity_jq_factor_data_1d WHERE instrument_id = '000001.XSHE'")
        gap_rep = rec.reconcile_table(t_conn, l_conn, spec)
        assert gap_rep.passed is False
        assert "recall_below_threshold" in gap_rep.reasons
        assert gap_rep.special_metrics["legacy_lifecycle_filtered"] is True
        assert gap_rep.special_metrics["legacy_excluded_out_of_lifecycle_rows"] == 2


# ---- 11. NERE-3734 C1/C3/C4/C5: Py3.11 syntax, non-finite diff, float bool, numeric bool rejection ----


def test_nere3734_c1_py311_syntax_and_option_legacy_join_sql() -> None:
    """NERE-3734 C1: module parses under Python 3.11 grammar and option legacy JOIN SQL preserves all 3 paths."""
    src_path = Path(rec.__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path), feature_version=(3, 11))
    assert isinstance(tree, ast.Module)

    l_cols = ("contract_id", "event_date", "exercise_price")
    code_sql, _ = rec._build_option_legacy_from(
        '"main"."prim"',
        {"code": "VARCHAR", "event_date": "DATE"},
        '"main"."sec"',
        {"code": "VARCHAR", "trading_code": "VARCHAR", "exercise_price": "DOUBLE"},
        l_cols,
    )
    assert 'LEFT JOIN (SELECT' in code_sql and 'mc ON' in code_sql and 'mt ON' not in code_sql

    cid_sql, _ = rec._build_option_legacy_from(
        '"main"."prim"',
        {"contract_id": "VARCHAR", "event_date": "DATE"},
        '"main"."sec"',
        {"trading_code": "VARCHAR", "exercise_price": "DOUBLE"},
        l_cols,
    )
    assert 'mt ON' in cid_sql and 'mc ON' not in cid_sql and 'mc."_m_key" IS NULL' not in cid_sql

    dual_sql, dual_types = rec._build_option_legacy_from(
        '"main"."prim"',
        {"code": "VARCHAR", "contract_id": "VARCHAR", "event_date": "DATE"},
        '"main"."sec"',
        {"code": "VARCHAR", "trading_code": "VARCHAR", "exercise_price": "DOUBLE"},
        l_cols,
    )
    assert 'mc ON' in dual_sql and 'mt ON' in dual_sql and 'AND mc."_m_key" IS NULL' in dual_sql
    assert dual_types["contract_id"] == "VARCHAR"

    with duckdb.connect(":memory:") as conn:
        conn.execute(
            "CREATE TABLE main.prim AS "
            "SELECT 'C1' code, 'T1' contract_id, DATE '2024-01-02' event_date "
            "UNION ALL SELECT '' code, 'T2' contract_id, DATE '2024-01-02' event_date"
        )
        conn.execute(
            "CREATE TABLE main.sec AS "
            "SELECT 'C1' code, 'T1' trading_code, 10.0::DOUBLE exercise_price "
            "UNION ALL SELECT 'C2' code, 'T2' trading_code, 20.0::DOUBLE exercise_price"
        )
        rows = conn.execute(f'SELECT "contract_id", "exercise_price" FROM {dual_sql} ORDER BY 1').fetchall()
    assert rows == [("T1", 10.0), ("T2", 20.0)]


@pytest.mark.parametrize(
    ("left", "right", "exp_ratio", "exp_diff"),
    [
        ([1.0, np.inf], [1.0, 1.0], 0.5, float("inf")),
        ([-np.inf], [np.inf], 0.0, float("inf")),
        ([np.inf], [np.inf], 1.0, 0.0),
        ([-np.inf], [-np.inf], 1.0, 0.0),
        ([1.0, np.inf], [2.0, 1.0], 0.0, float("inf")),
        ([1.0, np.inf], [2.0, np.inf], 0.5, 1.0),
    ],
    ids=["finite_match_plus_inf_vs_finite", "neg_inf_vs_pos_inf", "pos_inf_eq", "neg_inf_eq", "finite_diff_plus_inf_mismatch", "finite_diff_plus_inf_eq"],
)
def test_nere3734_c3_compare_numeric_nonfinite_max_abs_diff_and_no_warning(
    left: list[float], right: list[float], exp_ratio: float, exp_diff: float
) -> None:
    """NERE-3734 C3: non-finite mismatches yield max_abs_diff=inf and identical infs emit zero RuntimeWarning."""
    with np.errstate(invalid="raise"), warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res = rec._compare_numeric(pd.Series(left), pd.Series(right), rtol=1e-4, atol=1e-6, strict_null=False)
    assert res["within_tol_ratio"] == pytest.approx(exp_ratio)
    assert res["max_abs_diff"] == exp_diff


def test_nere3734_c3_reconcile_table_inf_conflict_reports_inf_max_abs_diff() -> None:
    """NERE-3734 C3: end-to-end reconcile_table reports value_drift with max_abs_diff=inf on inf vs finite."""
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute("CREATE TABLE main.t AS SELECT 'A' k, 1.0::DOUBLE v UNION ALL SELECT 'B', 'inf'::DOUBLE")
        l_conn.execute("CREATE TABLE main.l AS SELECT 'A' k, 1.0::DOUBLE v UNION ALL SELECT 'B', 1.0::DOUBLE")
        spec = rec.ReconcileSpec("main.t", "main.l", None, None, ("k",), value_columns=("v",))
        with np.errstate(invalid="raise"), warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            rep = rec.reconcile_table(t_conn, l_conn, spec)
    assert rep.passed is False
    assert "value_drift:v" in rep.reasons
    assert rep.value_metrics["v"]["within_tol_ratio"] == pytest.approx(0.5)
    assert rep.value_metrics["v"]["max_abs_diff"] == float("inf")


def test_nere3734_c4_parse_bool_float_boundaries_and_duckdb_reconcile() -> None:
    """NERE-3734 C4: _parse_bool accepts exact 0.0/-0.0/1.0 floats, rejects non-0/1/NaN/inf/'1.0', and passes DuckDB DOUBLE vs BOOLEAN."""
    discrete = rec._compare_discrete(
        pd.Series([1.0, 0.0]), pd.Series([True, False]), is_bool=True, strict_null=True
    )
    assert discrete == {"compared": 2, "match_ratio": 1.0}

    for scalar in (float, np.float32, np.float64):
        assert rec._parse_bool(scalar(1.0)) is True
        assert rec._parse_bool(scalar(0.0)) is False
        assert rec._parse_bool(scalar(-0.0)) is False
        for bad in (np.nan, np.inf, -np.inf, 1.5, -1.0):
            assert rec._parse_bool(scalar(bad)) is None
    assert rec._parse_bool("1.0") is None

    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE TABLE main.ref_trading_calendar(calendar_id VARCHAR, trade_date DATE, is_open BOOLEAN); "
            "INSERT INTO main.ref_trading_calendar VALUES "
            "('XSHG', '2024-01-02', TRUE), ('XSHG', '2024-01-03', FALSE), ('XSHG', '2024-01-04', FALSE)"
        )
        l_conn.execute(
            "CREATE TABLE main.trading_calendar(calendar_id VARCHAR, date DATE, is_open DOUBLE); "
            "INSERT INTO main.trading_calendar VALUES "
            "('XSHG', '2024-01-02', 1.0), ('XSHG', '2024-01-03', 0.0), ('XSHG', '2024-01-04', -0.0)"
        )
        spec = rec.select_specs(["main.ref_trading_calendar"])[0]
        ok_rep = rec.reconcile_table(t_conn, l_conn, spec)
        assert ok_rep.passed is True, ok_rep.reasons
        assert ok_rep.bool_metrics["is_open"] == {"compared": 3, "match_ratio": 1.0}

        l_conn.execute("UPDATE main.trading_calendar SET is_open = 1.5 WHERE date = DATE '2024-01-02'")
        bad_rep = rec.reconcile_table(t_conn, l_conn, spec)
        assert bad_rep.passed is False
        assert "bool_mismatch:is_open" in bad_rep.reasons
        assert bad_rep.bool_metrics["is_open"]["match_ratio"] == pytest.approx(2.0 / 3.0)


@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        ("object", [True, 2.0]),
        ("object", [np.bool_(True), 2.0]),
        ("object", [True, None]),
        ("bool", [True, False]),
        ("boolean", [True, pd.NA]),
    ],
    ids=["object_py_bool", "object_np_bool", "object_bool_none", "numpy_bool_dtype", "nullable_boolean_dtype"],
)
def test_nere3734_c5_numeric_reconcile_and_dedup_reject_all_booleans(dtype: str, values: list[Any]) -> None:
    """NERE-3734 C5: _compare_numeric and _dedup_deterministic reject pure bool, nullable boolean, and mixed object bools."""
    bad = pd.Series(values, dtype=dtype)
    good = pd.Series([1.0, 2.0], dtype="float64")
    with pytest.raises(ValueError, match="Boolean"):
        rec._compare_numeric(bad, good, rtol=1e-4, atol=1e-6, strict_null=False)
    with pytest.raises(ValueError, match="Boolean"):
        rec._compare_numeric(good, bad, rtol=1e-4, atol=1e-6, strict_null=False)

    dup_df = pd.DataFrame({"k": ["A", "A"], "v": bad})
    with pytest.raises(ValueError, match="Boolean"):
        rec._dedup_deterministic(dup_df, ["k"], ["v"], {"v"}, set())


@pytest.mark.parametrize("require_unique_keys", [True, False], ids=["unique_keys", "dedup_keys"])
def test_nere3734_c5_duckdb_boolean_as_value_column_raises_value_error(require_unique_keys: bool) -> None:
    """NERE-3734 C5: DuckDB BOOLEAN column configured as value_columns fails closed with ValueError."""
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute("CREATE TABLE main.t AS SELECT 'A' k, TRUE v UNION ALL SELECT 'A', FALSE")
        l_conn.execute("CREATE TABLE main.l AS SELECT 'A' k, 1.0::DOUBLE v")
        if require_unique_keys:
            t_conn.execute("DELETE FROM main.t WHERE v = FALSE")
        spec = rec.ReconcileSpec(
            "main.t", "main.l", None, None, ("k",), value_columns=("v",), require_unique_keys=require_unique_keys
        )
        with pytest.raises(ValueError, match="Boolean"):
            rec.reconcile_table(t_conn, l_conn, spec)


@pytest.mark.parametrize(
    "branch",
    ["legacy_union", "legacy_union_secondary", "macro_cast", "option_coalesce"],
)
def test_nere3734_c5_rejects_legacy_bool_before_projection(branch: str) -> None:
    """NERE-3734 R1 P1: physical BOOLEAN value columns fail closed before UNION/TRY_CAST/COALESCE SQL widening."""
    with duckdb.connect(":memory:") as target, duckdb.connect(":memory:") as legacy:
        if branch == "macro_cast":
            target.execute(
                "CREATE SCHEMA alt; CREATE TABLE alt.macro_indicator_events AS "
                "SELECT 'macro.MAC_LEND_RATE' source_table, 101::BIGINT source_record_id, "
                "'interest_rate' indicator_id, DATE '2024-01-02' event_date, "
                "DATE '2024-01-02' pub_date, NULL::TIMESTAMPTZ announced_at_utc, "
                "'native_day' pub_date_source, 1.0::DOUBLE AS value"
            )
            legacy.execute(
                "CREATE TABLE main.regime_factor1_macro_events AS SELECT 'MAC_LEND_RATE' source_table, "
                "101::BIGINT source_record_id, DATE '2024-01-02' event_date, TRUE AS value"
            )
            spec = rec.select_specs(["alt.macro_indicator_events"])[0]
        elif branch == "option_coalesce":
            cols = (
                "1.0::DOUBLE AS open, 1.0::DOUBLE AS high, 1.0::DOUBLE AS low, 1.0::DOUBLE AS \"close\", "
                "1.0::DOUBLE AS settle_price, 1.0::DOUBLE AS volume, 1.0::DOUBLE AS open_interest"
            )
            legacy.execute(
                f"CREATE TABLE main.regime_factor1_derivatives_daily AS "
                f"SELECT 'O1' contract_id, 'LEG1' code, 'XSHG' exchange_code, DATE '2024-01-02' event_date, "
                f"TRUE AS exercise_price, {cols}"
            )
            legacy.execute(
                "CREATE TABLE main.regime_factor1_option_contract_events AS "
                "SELECT 'LEG1' code, 'O1' trading_code, 1.0::DOUBLE exercise_price"
            )
            target.execute(
                f"CREATE SCHEMA alt; CREATE TABLE alt.derivatives_option_daily_1d AS "
                f"SELECT 'O1' contract_id, 'XSHG' exchange_code, DATE '2024-01-02' trade_date, "
                f"1.0::DOUBLE exercise_price, {cols}"
            )
            spec = rec.select_specs(["alt.derivatives_option_daily_1d"])[0]
        elif branch == "legacy_union_secondary":
            target.execute("CREATE TABLE t AS SELECT 'A' k, 1.0::DOUBLE v UNION ALL SELECT 'B', 2.0")
            legacy.execute("CREATE TABLE l AS SELECT 'A' k, 1.0::DOUBLE v; CREATE TABLE s AS SELECT 'B' k, TRUE v")
            spec = rec.ReconcileSpec(
                "main.t", "main.l", None, None, ("k",), value_columns=("v",), secondary_legacy_table="main.s"
            )
        else:
            target.execute("CREATE TABLE t AS SELECT 'A' k, 1.0::DOUBLE v UNION ALL SELECT 'B', 2.0")
            legacy.execute("CREATE TABLE l AS SELECT 'A' k, TRUE v; CREATE TABLE s AS SELECT 'B' k, 2.0::DOUBLE v")
            spec = rec.ReconcileSpec(
                "main.t", "main.l", None, None, ("k",), value_columns=("v",), secondary_legacy_table="main.s"
            )
        with pytest.raises(ValueError, match="Boolean"):
            rec.reconcile_table(target, legacy, spec)


# ---- 12. NERE-3742 R1-R4: Option physical BOOLEAN precheck scoped to projected columns ----


def test_nere3742_r1_r2_option_unjoined_secondary_bool_ignored() -> None:
    """NERE-3742 R1/R2: unjoined secondary option table with same-named BOOLEAN column does not abort reconciliation."""
    # R1: default option_daily preset with empty unjoined secondary containing `"open" BOOLEAN`.
    preset = rec.select_specs(["alt.derivatives_option_daily_1d"])[0]
    cols = ", ".join(f'1.0::DOUBLE AS "{c}"' for c in preset.value_columns)
    keys = "'O1' contract_id, 'XSHG' exchange_code, DATE '2024-01-02'"
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(f"CREATE SCHEMA alt; CREATE TABLE alt.derivatives_option_daily_1d AS SELECT {keys} trade_date, {cols}")
        l_conn.execute(f"CREATE TABLE main.regime_factor1_derivatives_daily AS SELECT {keys} event_date, {cols}")
        l_conn.execute('CREATE TABLE main.regime_factor1_option_contract_events (unrelated VARCHAR, "open" BOOLEAN)')
        r1 = rec.reconcile_table(t_conn, l_conn, preset)
    assert r1.passed is True, r1.reasons
    assert r1.matched_keys == 1
    assert r1.value_metrics["open"]["within_tol_ratio"] == pytest.approx(1.0)

    # R2: custom option_daily spec with populated unjoined secondary containing `TRUE exercise_price`.
    spec = rec.ReconcileSpec(
        "main.t", "main.l", None, None, ("contract_id",),
        value_columns=("exercise_price",), secondary_legacy_table="main.s", special_check="option_daily",
    )
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute("CREATE TABLE main.t AS SELECT 'O1' contract_id, 10::DOUBLE exercise_price")
        l_conn.execute("CREATE TABLE main.l AS SELECT 'O1' contract_id, 10::DOUBLE exercise_price")
        l_conn.execute("CREATE TABLE main.s AS SELECT TRUE exercise_price")
        r2 = rec.reconcile_table(t_conn, l_conn, spec)
    assert r2.passed is True, r2.reasons
    assert r2.value_metrics["exercise_price"]["within_tol_ratio"] == pytest.approx(1.0)
    assert r2.value_metrics["exercise_price"]["max_abs_diff"] == pytest.approx(0.0)


@pytest.mark.parametrize("bool_side", ["primary", "secondary", "both"])
def test_nere3742_r3_option_json_path_ignores_unreferenced_physical_bool(bool_side: str) -> None:
    """NERE-3742 R3: option details_json path ignores unreferenced physical BOOLEAN columns on primary/secondary."""
    spec = rec.select_specs(["alt.derivatives_option_daily_1d"])[0]
    quote_json = json.dumps({
        "InnerCode": 101, "OpenPrice": 0.12, "HighPrice": 0.15, "LowPrice": 0.10,
        "ClosePrice": 0.14, "SettlePrice": 0.14, "Volume": 1200, "OpenInterest": 5000,
    })
    contract_json = json.dumps({
        "InnerCode": 101, "Exchange": "83", "ContractCode": "10006001",
        "TradingCode": "510050C2406M02500", "StrikePrice": 2.5,
    })
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA alt; CREATE TABLE alt.derivatives_option_daily_1d AS "
            "SELECT '10006001.XSHG' contract_id, 'XSHG' exchange_code, DATE '2024-05-10' trade_date, "
            '0.12::DOUBLE "open", 0.15::DOUBLE high, 0.10::DOUBLE low, 0.14::DOUBLE "close", '
            "0.14::DOUBLE settle_price, 1200.0::DOUBLE volume, 5000.0::DOUBLE open_interest, 2.5::DOUBLE exercise_price"
        )
        p_extra_col = ', "open" BOOLEAN' if bool_side in ("primary", "both") else ""
        p_extra_val = ", TRUE" if bool_side in ("primary", "both") else ""
        l_conn.execute(
            f"CREATE TABLE main.regime_factor1_derivatives_daily ("
            f"run_id VARCHAR, source_table VARCHAR, event_date DATE, details_json VARCHAR{p_extra_col})"
        )
        l_conn.execute(
            f"INSERT INTO main.regime_factor1_derivatives_daily VALUES ('r1', 'jy.Opt_DailyQuote', '2024-05-10', ?{p_extra_val})",
            [quote_json],
        )
        s_extra_col = ', "open" BOOLEAN, exercise_price BOOLEAN' if bool_side in ("secondary", "both") else ""
        s_extra_val = ", FALSE, TRUE" if bool_side in ("secondary", "both") else ""
        l_conn.execute(
            f"CREATE TABLE main.regime_factor1_option_contract_events ("
            f"run_id VARCHAR, source_table VARCHAR, details_json VARCHAR{s_extra_col})"
        )
        l_conn.execute(
            f"INSERT INTO main.regime_factor1_option_contract_events VALUES ('r1', 'jy.Opt_OptionContract', ?{s_extra_val})",
            [contract_json],
        )
        report = rec.reconcile_table(t_conn, l_conn, spec)
    assert report.passed is True, report.reasons
    assert report.matched_keys == 1
    assert report.value_metrics["open"]["within_tol_ratio"] == pytest.approx(1.0)
    assert report.value_metrics["exercise_price"]["within_tol_ratio"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "case",
    ["joined_code_secondary_bool", "joined_cid_primary_bool", "joined_cid_secondary_bool", "standalone_primary_bool"],
)
def test_nere3742_r4_option_projected_bool_still_rejected(case: str) -> None:
    """NERE-3742 R4: physical BOOLEAN columns that actually participate in JOIN/COALESCE or standalone fallback raise ValueError."""
    spec = rec.ReconcileSpec(
        "main.t", "main.l", None, None, ("contract_id",),
        value_columns=("exercise_price",), secondary_legacy_table="main.s", special_check="option_daily",
    )
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute("CREATE TABLE main.t AS SELECT 'O1' contract_id, 10.0::DOUBLE exercise_price")
        if case == "joined_code_secondary_bool":
            l_conn.execute("CREATE TABLE main.l AS SELECT 'C1' code, 'O1' contract_id, 10.0::DOUBLE exercise_price")
            l_conn.execute("CREATE TABLE main.s AS SELECT 'C1' code, 'O1' trading_code, TRUE exercise_price")
        elif case == "joined_cid_primary_bool":
            l_conn.execute("CREATE TABLE main.l AS SELECT 'O1' contract_id, TRUE exercise_price")
            l_conn.execute("CREATE TABLE main.s AS SELECT 'O1' trading_code, 10.0::DOUBLE exercise_price")
        elif case == "joined_cid_secondary_bool":
            l_conn.execute("CREATE TABLE main.l AS SELECT 'O1' contract_id, 10.0::DOUBLE exercise_price")
            l_conn.execute("CREATE TABLE main.s AS SELECT 'O1' contract_id, TRUE exercise_price")
        else:
            l_conn.execute("CREATE TABLE main.l AS SELECT 'O1' contract_id, TRUE exercise_price")
            l_conn.execute("CREATE TABLE main.s AS SELECT 'X' unrelated")
        with pytest.raises(ValueError, match="Boolean dtype not allowed in numeric column: 'exercise_price'"):
            rec.reconcile_table(t_conn, l_conn, spec)


# ---- 13. NERE-3755 Gate 2 fixes: CB2 money-flow asymmetric target-NULL & CB8 full-table dividend_i1 ----


@pytest.mark.parametrize(
    ("scenario", "target_col_vals", "legacy_col_vals", "expect_pass", "expect_ratio", "expect_compared", "exp_l_nn_t_null", "exp_l_null_t_nn"),
    [
        ("half_legacy_non_null_target_null", [10.0, None], [10.0, 10.0], False, 0.5, 2, 1, 0),
        ("all_legacy_non_null_target_null", [None, None], [10.0, 20.0], False, 0.0, 2, 2, 0),
        ("half_legacy_null_target_non_null", [10.0, 20.0], [10.0, None], True, 1.0, 1, 0, 1),
        ("all_legacy_null_target_non_null", [10.0, 20.0], [None, None], True, 1.0, 0, 0, 2),
        ("both_null_neutral", [10.0, None], [10.0, None], True, 1.0, 1, 0, 0),
    ],
    ids=[
        "half_legacy_non_null_target_null",
        "all_legacy_non_null_target_null",
        "half_legacy_null_target_non_null",
        "all_legacy_null_target_non_null",
        "both_null_neutral",
    ],
)
def test_nere3755_cb2_money_flow_asymmetric_target_null_penalty(
    scenario: str,
    target_col_vals: list[float | None],
    legacy_col_vals: list[float | None],
    expect_pass: bool,
    expect_ratio: float,
    expect_compared: int,
    exp_l_nn_t_null: int,
    exp_l_null_t_nn: int,
) -> None:
    """NERE-3755 CB2: money_flow penalizes legacy!=NULL & target==NULL, allows legacy==NULL & target!=NULL with diagnostic counts."""
    spec = rec.select_specs(["flow.equity_money_flow_1d"])[0]
    assert spec.strict_null_parity is False
    assert spec.penalize_target_null_when_legacy_non_null is True
    other_cols = [c for c in spec.value_columns if c != "net_amount_main"]
    other_expr = ", ".join(f"10.0::DOUBLE AS {c}" for c in other_cols)
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute("CREATE SCHEMA flow")
        t_conn.execute(
            "CREATE TABLE flow.equity_money_flow_1d (instrument_id VARCHAR, trade_date DATE, net_amount_main DOUBLE, "
            + ", ".join(f"{c} DOUBLE" for c in other_cols)
            + ")"
        )
        l_conn.execute(
            "CREATE TABLE main.money_flow_daily (stock_code VARCHAR, date DATE, net_amount_main DOUBLE, "
            + ", ".join(f"{c} DOUBLE" for c in other_cols)
            + ")"
        )
        for idx, (tv, lv) in enumerate(zip(target_col_vals, legacy_col_vals, strict=True)):
            code = f"{idx:06d}.XSHE"
            t_conn.execute(
                f"INSERT INTO flow.equity_money_flow_1d SELECT ?, DATE '2025-01-02', ?::DOUBLE, {other_expr}",
                [code, tv],
            )
            l_conn.execute(
                f"INSERT INTO main.money_flow_daily SELECT ?, DATE '2025-01-02', ?::DOUBLE, {other_expr}",
                [code, lv],
            )
        report = rec.reconcile_table(t_conn, l_conn, spec)
    assert report.passed is expect_pass, (scenario, report.reasons)
    m = report.value_metrics["net_amount_main"]
    assert m["within_tol_ratio"] == pytest.approx(expect_ratio)
    assert m["compared"] == expect_compared
    assert m["legacy_non_null_target_null_count"] == exp_l_nn_t_null
    assert m["legacy_null_target_non_null_count"] == exp_l_null_t_nn
    if not expect_pass:
        assert "value_drift:net_amount_main" in report.reasons
    else:
        assert report.reasons == []


def test_nere3755_cb2_macro_retains_symmetric_strict_null_parity() -> None:
    """NERE-3755 CB2: alt.macro_indicator_events keeps symmetric strict_null_parity=True."""
    macro_spec = rec.select_specs(["alt.macro_indicator_events"])[0]
    assert macro_spec.strict_null_parity is True
    assert macro_spec.penalize_target_null_when_legacy_non_null is False


@pytest.mark.parametrize(
    ("stage", "pub_date", "leak_col", "leak_val", "expect_pass", "expect_reason"),
    [
        ("board_plan", "2010-03-01", "ex_dividend_date", "2010-06-01", False, "dividend_board_plan_future_field_leak"),
        ("shareholders_plan", "2026-10-15", "registration_date", "2026-11-01", False, "dividend_shareholders_plan_future_field_leak"),
        ("cancel", "2008-05-10", "bonus_amount_rmb", 50.0, False, "dividend_cancel_execution_field_leak"),
        ("board_plan", "2010-03-01", "ex_dividend_date", None, True, None),
    ],
    ids=["pre_2016_board_plan_leak", "post_2026_shareholders_leak", "pre_2016_cancel_leak", "pre_2016_board_plan_clean"],
)
def test_nere3755_cb8_dividend_i1_scans_full_target_table_outside_overlap_window(
    stage: str,
    pub_date: str,
    leak_col: str,
    leak_val: Any,
    expect_pass: bool,
    expect_reason: str | None,
) -> None:
    """NERE-3755 CB8: dividend_i1 scans all corp.corporate_dividend_events rows, including pre-2016 and post-2026."""
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_conn.execute(
            "CREATE SCHEMA corp; CREATE TABLE corp.corporate_dividend_events("
            "instrument_id VARCHAR, source_record_id BIGINT, report_date DATE, lifecycle_stage VARCHAR, pub_date DATE, "
            "cash_dividend_per_10 DOUBLE, bonus_share_per_10 DOUBLE, transfer_share_per_10 DOUBLE, "
            "ex_dividend_date DATE, registration_date DATE, bonus_amount_rmb DOUBLE)"
        )
        t_conn.execute(
            "INSERT INTO corp.corporate_dividend_events(instrument_id, source_record_id, report_date, lifecycle_stage, pub_date, "
            "cash_dividend_per_10, bonus_share_per_10, transfer_share_per_10, ex_dividend_date) VALUES "
            "('000001.XSHE', 1, '2024-12-31', 'implementation', '2025-06-01', 1.0, 0.0, 0.0, '2025-06-10')"
        )
        t_conn.execute(
            f"INSERT INTO corp.corporate_dividend_events(instrument_id, source_record_id, report_date, lifecycle_stage, pub_date, {leak_col}) "
            "VALUES ('000001.XSHE', 2, '2009-12-31', ?, ?, ?)",
            [stage, pub_date, leak_val],
        )
        l_conn.execute(
            "CREATE TABLE main.dividend_plan_lifecycle_events("
            "stock_code VARCHAR, source_id BIGINT, report_date DATE, implementation_pub_date DATE, "
            "bonus_ratio_rmb DOUBLE, dividend_ratio DOUBLE, transfer_ratio DOUBLE, ex_dividend_date DATE)"
        )
        l_conn.execute(
            "INSERT INTO main.dividend_plan_lifecycle_events VALUES "
            "('000001.XSHE', 1, '2024-12-31', '2025-06-01', 1.0, 0.0, 0.0, '2025-06-10')"
        )
        report = rec.reconcile_table(t_conn, l_conn, rec.select_specs(["corp.corporate_dividend_events"])[0])
    assert report.passed is expect_pass
    if expect_reason is None:
        assert report.reasons == []
        assert report.special_metrics[f"{stage}_future_leaks"] == 0
    else:
        assert expect_reason in report.reasons
        assert report.special_metrics[f"{stage}_future_leaks"] == 1


def test_numeric_quality_by_source_before_join() -> None:
    spec = rec.ReconcileSpec(
        "main.t", "main.l", "2025-01-03", "2025-01-06", ("k", "trade_date"),
        value_columns=(("amount", "cash"),), strict_null_parity=True,
    )
    with duckdb.connect() as target, duckdb.connect() as legacy:
        for conn, table, col, values in (
            (target, "t", "amount", "NULL, 'NaN', 'inf', '-inf', NULL, 'inf'"),
            (legacy, "l", "cash", "'NaN', NULL, 'inf', '-inf', 'NaN'"),
        ):
            conn.execute(f"""
                CREATE TABLE {table} AS SELECT ord AS k, DATE '2025-01-03' AS trade_date, x::DOUBLE AS {col}
                FROM unnest([{values}]) WITH ORDINALITY AS u(x, ord)
            """)
        before = rec.reconcile_table(target, legacy, spec)
        target.execute("INSERT INTO t VALUES (7, '2025-01-07', '-inf')")
        legacy.execute("INSERT INTO l VALUES (7, '2025-01-07', 1e30)")
        report = rec.reconcile_table(target, legacy, spec)
        assert report == before
    assert report.passed and report.matched_keys == 5
    assert report.value_metrics["amount"]["compared"] == 2
    assert report.value_metrics["amount"]["within_tol_ratio"] == 1.0
    assert report.value_metrics["amount"]["max_abs_diff"] == 0.0
    assert report.to_dict()["special_metrics"]["numeric_quality"] == {
        "target": {"amount": {"sql_null": 2, "nan": 1, "pos_inf": 2, "neg_inf": 1}},
        "legacy": {"cash": {"sql_null": 1, "nan": 2, "pos_inf": 1, "neg_inf": 1}},
    }


def test_numeric_quality_uses_legacy_numeric_whitespace():
    spec = rec.ReconcileSpec(
        "main.t", "main.l", None, None, ("k",), value_columns=(("amount", "cash"),),
    )
    with duckdb.connect() as target, duckdb.connect() as legacy:
        target.execute("CREATE TABLE t AS SELECT 1 AS k, 'inf'::DOUBLE AS amount")
        legacy.execute("CREATE TABLE l (k INTEGER, cash VARCHAR)")
        legacy.execute("INSERT INTO l VALUES (1, ?)", ["\u3000+inf\u3000"])
        report = rec.reconcile_table(target, legacy, spec)
    assert report.value_metrics["amount"]["within_tol_ratio"] == 1.0
    assert report.special_metrics["numeric_quality"]["legacy"]["cash"]["pos_inf"] == 1


@pytest.mark.parametrize("duplicate", [False, True])
def test_quality_scan_preserves_prejoin_verdict(duplicate):
    spec = rec.ReconcileSpec(
        "main.t", "main.l", None, None, ("k",), value_columns=(("amount", "cash"),),
    )
    with duckdb.connect() as target, duckdb.connect() as legacy:
        target.execute("CREATE TABLE t AS SELECT 1 AS k, 1.0 AS amount")
        legacy.execute("CREATE TABLE l (k INTEGER)")
        if duplicate:
            legacy.execute("INSERT INTO l VALUES (1), (1)")
        report = rec.reconcile_table(target, legacy, spec)
    assert report.passed is False
    assert report.reasons == (["duplicate_join_keys"] if duplicate else ["empty_overlap"])


@pytest.mark.parametrize("bool_side", ["legacy", "target"])
@pytest.mark.parametrize("early_exit", ["normal", "empty_overlap", "duplicate_join_keys"])
def test_nere3881_single_table_and_target_physical_bool_rejected_upfront(
    bool_side: str, early_exit: str
) -> None:
    """NERE-3881 #23: physical BOOLEAN value columns fail closed before _numeric_quality or early exits."""
    spec = rec.ReconcileSpec(
        "main.t", "main.l", None, None, ("k",), value_columns=(("amount", "cash"),),
    )
    with duckdb.connect(":memory:") as t_conn, duckdb.connect(":memory:") as l_conn:
        t_type = "BOOLEAN" if bool_side == "target" else "DOUBLE"
        l_type = "BOOLEAN" if bool_side == "legacy" else "DOUBLE"
        t_val = "TRUE" if bool_side == "target" else "1.0"
        l_val = "TRUE" if bool_side == "legacy" else "1.0"
        t_conn.execute(f"CREATE TABLE main.t (k VARCHAR, amount {t_type})")
        l_conn.execute(f"CREATE TABLE main.l (k VARCHAR, cash {l_type})")
        if early_exit == "normal":
            t_conn.execute(f"INSERT INTO main.t VALUES ('A', {t_val})")
            l_conn.execute(f"INSERT INTO main.l VALUES ('A', {l_val})")
        elif early_exit == "empty_overlap":
            t_conn.execute(f"INSERT INTO main.t VALUES ('A', {t_val})")
        else:
            t_conn.execute(f"INSERT INTO main.t VALUES ('A', {t_val}), ('A', {t_val})")
            l_conn.execute(f"INSERT INTO main.l VALUES ('A', {l_val}), ('A', {l_val})")
        expected_col = "amount" if bool_side == "target" else "cash"
        with pytest.raises(ValueError, match=f"Boolean dtype not allowed in numeric column: '{expected_col}'"):
            rec.reconcile_table(t_conn, l_conn, spec)
