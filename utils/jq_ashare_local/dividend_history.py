"""Point-in-time reads of implemented and cancelled dividends."""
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


def read_dividend_events_asof(
    connection: duckdb.DuckDBPyConnection, asof_date: date,
) -> DividendHistoryResult:
    """Return one recorded implementation or cancellation per event through asof_date.

    This is an inclusive disclosure-date cutoff. For DATE-only announcements
    available the next day (+1 day), signals on D must pass asof_date = D - 1 day.
    The snapshot fallback cannot reconstruct superseded versions.
    """
    source = "dividend_events_history"
    coverage = "recorded_versions"
    extra = ""
    try:
        # Resolve the same unqualified name as the read, ignoring unrelated attached catalogs.
        table_columns(connection, source)
    except duckdb.CatalogException:
        source = "dividend_events"
        coverage = "snapshot_fallback"
        extra = ", NULL::BIGINT AS source_record_id, NULL::VARCHAR AS version_key"
        if "bonus_cancel_pub_date" not in table_columns(connection, source):
            extra += ", NULL::DATE AS bonus_cancel_pub_date"

    frame = connection.execute(f"""
        WITH versions AS (SELECT *{extra} FROM {source}),
        disclosed AS (
            SELECT *, greatest(implementation_pub_date, bonus_cancel_pub_date) AS effective_pub_date
            FROM versions
        )
        SELECT * FROM disclosed
        WHERE effective_pub_date <= ?::DATE
        QUALIFY row_number() OVER (
            PARTITION BY stock_code, report_date, a_ex_dividend_date
            ORDER BY effective_pub_date DESC, (bonus_cancel_pub_date IS NOT NULL) DESC,
                     implementation_pub_date DESC NULLS LAST, bonus_cancel_pub_date DESC NULLS LAST,
                     source_record_id DESC NULLS LAST, version_key DESC
        ) = 1
        ORDER BY stock_code, report_date, a_ex_dividend_date
    """, [asof_date]).fetchdf()
    return DividendHistoryResult(frame, source, coverage)
