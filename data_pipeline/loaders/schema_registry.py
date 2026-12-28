"""Canonical DuckDB DDL registry for core data_pipeline loader tables."""

from __future__ import annotations

from collections.abc import Mapping

VALUATION_FIELDS = (
    "capitalization",
    "circulating_cap",
    "market_cap",
    "circulating_market_cap",
    "turnover_ratio",
    "pe_ratio",
    "pb_ratio",
    "ps_ratio",
    "pcf_ratio",
)

STYLE_FACTORS = (
    "size",
    "beta",
    "momentum",
    "residual_volatility",
    "non_linear_size",
    "book_to_price_ratio",
    "liquidity",
    "earnings_yield",
    "growth",
    "leverage",
)


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def build_factor_data_ddl(schema: Mapping[str, str] | None = None) -> str:
    """Return CREATE TABLE IF NOT EXISTS DDL for factor_data with optional extra columns."""
    columns = [
        f"{_quote_ident(col)} {dtype}"
        for col, dtype in (schema or {}).items()
        if col not in ("stock_code", "date")
    ]
    extra = ",\n        ".join(columns)
    if extra:
        extra = f"\n        {extra},"
    return (
        "CREATE TABLE IF NOT EXISTS factor_data (\n"
        "        stock_code VARCHAR,\n"
        "        date VARCHAR,"
        f"{extra}\n"
        "        PRIMARY KEY (stock_code, date)\n"
        "    )"
    )


DIVIDEND_COLUMNS = {
    "stock_code": "VARCHAR",
    "company_name": "VARCHAR",
    "report_date": "DATE",
    "bonus_type": "VARCHAR",
    "plan_progress": "VARCHAR",
    "board_plan_pub_date": "DATE",
    "board_plan_bonusnote": "VARCHAR",
    "shareholders_plan_pub_date": "DATE",
    "shareholders_plan_bonusnote": "VARCHAR",
    "a_registration_date": "DATE",
    "a_ex_dividend_date": "DATE",
    "a_bonus_date": "DATE",
    "bonus_ratio_rmb": "DOUBLE",
    "dividend_ratio": "DOUBLE",
    "transfer_ratio": "DOUBLE",
    "bonus_amount_rmb": "DOUBLE",
    "implementation_pub_date": "DATE",
    "implementation_bonusnote": "VARCHAR",
    "bonus_cancel_pub_date": "DATE",
}
DIVIDEND_REQUIRED_COLUMNS: frozenset[str] = frozenset({"stock_code", "report_date"})
DIVIDEND_CLOCK_COLUMNS: frozenset[str] = frozenset({
    "a_ex_dividend_date",
    "board_plan_pub_date",
    "shareholders_plan_pub_date",
    "implementation_pub_date",
    "bonus_cancel_pub_date",
})
_DIVIDEND_DDL = ",\n            ".join(f"{name} {dtype}" for name, dtype in DIVIDEND_COLUMNS.items())

CORE_TABLE_DDLS: dict[str, str] = {
    "price_data_5m": """
        CREATE TABLE IF NOT EXISTS price_data_5m (
            stock_code VARCHAR,
            date TIMESTAMP,
            open DOUBLE,
            close DOUBLE,
            high DOUBLE,
            low DOUBLE,
            volume BIGINT,
            money DOUBLE,
            factor DOUBLE,
            PRIMARY KEY (stock_code, date)
        )
    """.strip(),
    "price_data_daily": """
        CREATE TABLE IF NOT EXISTS price_data_daily (
            stock_code VARCHAR,
            date DATE,
            open DOUBLE,
            close DOUBLE,
            high DOUBLE,
            low DOUBLE,
            volume DOUBLE,
            money DOUBLE,
            paused INTEGER,
            high_limit DOUBLE,
            low_limit DOUBLE,
            pre_close DOUBLE,
            factor DOUBLE,
            PRIMARY KEY (stock_code, date)
        )
    """.strip(),
    "import_progress": """
        CREATE TABLE IF NOT EXISTS import_progress (
            file_name VARCHAR PRIMARY KEY,
            imported INTEGER,
            record_count INTEGER,
            import_date TIMESTAMP
        )
    """.strip(),
    "factor_data": build_factor_data_ddl(),
    "index_constituents": """
        CREATE TABLE IF NOT EXISTS index_constituents (
            date VARCHAR NOT NULL,
            stock_code VARCHAR NOT NULL,
            index_code VARCHAR NOT NULL,
            PRIMARY KEY (date, stock_code, index_code)
        )
    """.strip(),
    "industry_membership": """
        CREATE TABLE IF NOT EXISTS industry_membership (
            date DATE NOT NULL,
            stock_code VARCHAR NOT NULL,
            sw_l1_code VARCHAR,
            sw_l1_name VARCHAR,
            sw_l2_code VARCHAR,
            sw_l2_name VARCHAR,
            zjw_code VARCHAR,
            zjw_name VARCHAR,
            PRIMARY KEY (date, stock_code)
        )
    """.strip(),
    "dividend_events": f"""
        CREATE TABLE IF NOT EXISTS dividend_events (
            {_DIVIDEND_DDL},
            PRIMARY KEY (stock_code, report_date, a_ex_dividend_date)
        )
    """.strip(),
    "dividend_events_history": f"""
        CREATE TABLE IF NOT EXISTS dividend_events_history (
            {_DIVIDEND_DDL},
            source_record_id BIGINT,
            version_key VARCHAR NOT NULL PRIMARY KEY
        )
    """.strip(),
    "regime_all_a_paused_daily_v1": """
        CREATE TABLE IF NOT EXISTS regime_all_a_paused_daily_v1 (
            run_id VARCHAR,
            partition_year INTEGER,
            date DATE,
            stock_code VARCHAR,
            paused UTINYINT,
            source_snapshot_date DATE,
            PRIMARY KEY (date, stock_code)
        )
    """.strip(),
    "security_master": """
        CREATE TABLE IF NOT EXISTS security_master (
            stock_code VARCHAR PRIMARY KEY,
            display_name VARCHAR,
            name VARCHAR,
            start_date DATE,
            end_date DATE,
            security_type VARCHAR
        )
    """.strip(),
    "historical_st_daily": """
        CREATE TABLE IF NOT EXISTS historical_st_daily (
            stock_code VARCHAR NOT NULL,
            date DATE NOT NULL,
            is_st BOOLEAN,
            PRIMARY KEY (stock_code, date)
        )
    """.strip(),
    "valuation_daily": (
        "CREATE TABLE IF NOT EXISTS valuation_daily (\n"
        "            stock_code VARCHAR NOT NULL,\n"
        "            date DATE NOT NULL,\n"
        + ",\n".join(f"            {col} DOUBLE" for col in VALUATION_FIELDS)
        + ",\n            PRIMARY KEY (stock_code, date)\n        )"
    ),
    "style_factor_exposure": (
        "CREATE TABLE IF NOT EXISTS style_factor_exposure (\n"
        "            stock_code VARCHAR NOT NULL,\n"
        "            date DATE NOT NULL,\n"
        + ",\n".join(f"            {col} DOUBLE" for col in STYLE_FACTORS)
        + ",\n            PRIMARY KEY (stock_code, date)\n        )"
    ),
    "market_bars": """
        CREATE TABLE IF NOT EXISTS market_bars (
            instrument_id VARCHAR NOT NULL,
            timestamp_utc TIMESTAMPTZ NOT NULL,
            frequency VARCHAR NOT NULL,
            open DOUBLE NOT NULL,
            high DOUBLE NOT NULL,
            low DOUBLE NOT NULL,
            close DOUBLE NOT NULL,
            volume DOUBLE NOT NULL,
            source VARCHAR NOT NULL,
            data_version VARCHAR NOT NULL,
            money DOUBLE,
            factor DOUBLE,
            PRIMARY KEY (instrument_id, timestamp_utc, frequency)
        )
    """.strip(),
}


def get_table_ddl(table_name: str) -> str:
    """Return the canonical CREATE TABLE IF NOT EXISTS DDL for a core loader table."""
    try:
        return CORE_TABLE_DDLS[table_name]
    except KeyError as exc:
        raise KeyError(f"Unknown core loader table schema: {table_name!r}") from exc
