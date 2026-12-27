"""Dividend disclosures become visible on the day after publication.

A dated payout is keyed by stock, report and ex-date. An undated plan
shares the first dated event's identity for that report in disclosure order.
Combined records hide the ex-date before the implementation disclosure.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import duckdb
import pandas as pd

from .panel import table_columns


@dataclass(frozen=True)
class DividendHistoryResult:
    frame: pd.DataFrame
    source_table: str
    history_coverage: str


_STAGE_FIELDS = {
    "board_plan_pub_date": ("board_plan_bonusnote",),
    "shareholders_plan_pub_date": ("shareholders_plan_bonusnote",),
    "implementation_pub_date": ("implementation_bonusnote", "a_registration_date", "a_bonus_date"),
    "bonus_cancel_pub_date": (),
}


def dividend_timeline(
    connection: duckdb.DuckDBPyConnection, end_date: date, stocks: list[str] | None = None,
) -> DividendHistoryResult:
    """Read changes with publication bounds (effective_pub_date, next_pub_date]."""
    source = "dividend_events_history"
    try:
        columns = table_columns(connection, source)
    except duckdb.CatalogException:
        source = "dividend_events"
        columns = table_columns(connection, source)
        coverage = "snapshot_fallback"
    else:
        try:
            gap = connection.execute("SELECT legacy_history_gap FROM meta.dividend_plan_migration").fetchone()
        except duckdb.CatalogException:
            gap = None
        coverage = "recorded_versions" if gap and not gap[0] else "legacy_history_gap"

    # Legacy snapshots may omit optional clocks or even the event key.
    defaults = {name: "DATE" for name in _STAGE_FIELDS}
    defaults.update(source_record_id="BIGINT", version_key="VARCHAR", report_date="DATE",
                    a_ex_dividend_date="DATE", dividend_ratio="DOUBLE", transfer_ratio="DOUBLE")
    extra = "".join(f", NULL::{dtype} AS {name}" for name, dtype in defaults.items() if name not in columns)
    clocks = ", ".join(_STAGE_FIELDS)
    mask = []
    for clock, fields in _STAGE_FIELDS.items():
        for field in (clock, *fields):
            if field == clock or field in columns:
                mask.append(f"IF({clock} <= effective_pub_date, {field}, NULL) AS {field}")
    for field in ("source_record_id", "version_key", "plan_progress"):
        if field in columns:
            mask.append(f"IF(last_pub = effective_pub_date, {field}, NULL) AS {field}")
    mask.append("visible_ex AS a_ex_dividend_date")

    # A cancellation carrying only a zeroed payout is not evidence of a prior payment.
    zeroed = ""
    if "bonus_amount_rmb" in columns:
        zeroed = """AND NOT coalesce(bonus_cancel_pub_date > effective_pub_date
                                    AND bonus_amount_rmb = 0 AND board_plan_pub_date IS NULL
                                    AND shareholders_plan_pub_date IS NULL, false)"""

    params = [end_date]
    where = ""
    if stocks is not None:
        where = "WHERE stock_code IN (SELECT unnest(?))"
        params.insert(0, stocks)
    # Each compatibility snapshot row already represents one event.
    event = "stock_code, report_date, event_ex" if source == "dividend_events_history" else "snapshot_row"
    payout = "stock_code, report_date, a_ex_dividend_date" if source == "dividend_events_history" else event
    # Resolve repeated clocks before any candidate can claim the provisional key.
    # Prefer a standalone disclosure, then the earliest version of each later stage.
    freeze = "" if source == "dividend_events" else f"""
        QUALIFY (last_pub = effective_pub_date OR NOT bool_or(
            last_pub = effective_pub_date AND a_ex_dividend_date IS NULL
        ) OVER (PARTITION BY stock_code, report_date, stage_id, effective_pub_date))
        AND row_number() OVER (
            PARTITION BY {payout}, stage_id, effective_pub_date
            ORDER BY (last_pub = effective_pub_date) DESC,
                     IF(shareholders_plan_pub_date > effective_pub_date,
                        shareholders_plan_pub_date, NULL) ASC NULLS FIRST,
                     IF(implementation_pub_date > effective_pub_date,
                        implementation_pub_date, NULL) ASC NULLS FIRST,
                     bonus_cancel_pub_date ASC NULLS FIRST,
                     source_record_id DESC NULLS LAST, version_key DESC
        ) = 1
    """
    frame = connection.execute(f"""
        WITH raw AS (
            SELECT *{extra}, row_number() OVER () AS snapshot_row FROM {source} {where}
        ), stages AS (
            SELECT *, greatest({clocks}) AS last_pub, unnest([{clocks}]) AS effective_pub_date,
                   generate_subscripts([{clocks}], 1) AS stage_id
            FROM raw
        ), visible AS (
            SELECT *, IF(implementation_pub_date > effective_pub_date, NULL, a_ex_dividend_date) AS visible_ex
            FROM stages
            WHERE effective_pub_date < ?::DATE {zeroed}
            {freeze}
        ), versions AS (
            -- Only a disclosed date can take over the provisional key.
            SELECT *, nullif(a_ex_dividend_date, first_value(visible_ex IGNORE NULLS) OVER (
                       PARTITION BY stock_code, report_date
                       ORDER BY effective_pub_date, visible_ex NULLS LAST
                       ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                   )) AS event_ex
            FROM visible
        ), disclosures AS (
            SELECT * FROM versions
            QUALIFY row_number() OVER (
                PARTITION BY {event}, effective_pub_date
                ORDER BY coalesce(bonus_cancel_pub_date <= effective_pub_date, false) DESC,
                         (last_pub = effective_pub_date) DESC,
                         source_record_id DESC NULLS LAST, version_key DESC
            ) = 1
        )
        SELECT * EXCLUDE (snapshot_row, visible_ex, event_ex, last_pub, stage_id)
               REPLACE ({", ".join(mask)}),
               last_pub > effective_pub_date AS combined_stage,
               -- Publication can close both a masked proposal and the provisional plan.
               least(
                   lead(effective_pub_date) OVER (PARTITION BY {event} ORDER BY effective_pub_date),
                   lead(effective_pub_date) OVER (PARTITION BY {payout} ORDER BY effective_pub_date)
               ) AS next_pub_date
        FROM disclosures
        ORDER BY stock_code, report_date, visible_ex, effective_pub_date, event_ex
    """, params).fetchdf()
    if frame.pop("combined_stage").any() and coverage == "recorded_versions":
        coverage = "combined_stage_gap"
    return DividendHistoryResult(frame, source, coverage)


def read_dividend_events_asof(
    connection: duckdb.DuckDBPyConnection, asof_date: date,
) -> DividendHistoryResult:
    """Return one visible state per event on signal day D (publication date < D)."""
    result = dividend_timeline(connection, asof_date)
    frame = result.frame
    visible = frame.loc[frame.next_pub_date.isna()].drop(columns="next_pub_date").reset_index(drop=True)
    return DividendHistoryResult(visible, result.source_table, result.history_coverage)
