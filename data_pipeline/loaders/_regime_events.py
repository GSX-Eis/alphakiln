"""Table-driven DuckDB importer for frozen PIT regime event datasets."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from data_pipeline.loaders._path_defaults import (
    guarded_write_session, resolve_loader_memory_limit, resolve_loader_write_db_path,
)
from data_pipeline.loaders._transactions import import_transaction


@dataclass(frozen=True)
class RegimeEventSpec:
    """Declarative schema, projection, and validation spec for one event table."""

    key: str
    table_name: str
    csv_filename: str
    stage_table: str
    columns_ddl: str
    stage_select_sql: str
    invalid_where_sql: str
    pk_columns: tuple[str, ...]
    error_label: str
    dup_label: str
    pit_timestamp_column: str
    invalid_source_sql: str = "false"


def _cninfo_spec(
    key: str, table_name: str, stage_table: str, extra_ddl: str, extra_select: str, extra_invalid: str, label: str,
) -> RegimeEventSpec:
    return RegimeEventSpec(
        key, table_name, "events.csv", stage_table,
        f"announcement_id VARCHAR PRIMARY KEY, issuer_stock_code VARCHAR, announcement_timestamp TIMESTAMP, title VARCHAR, {extra_ddl}, official_url VARCHAR, content_path VARCHAR, content_sha256 VARCHAR",
        f"announcement_id, issuer_stock_code, TRY(CAST(to_timestamp(TRY_CAST(announcement_timestamp_ms AS DOUBLE)/1000) AS TIMESTAMP)) AS announcement_timestamp, title, {extra_select}, official_url, content_path, content_sha256",
        f"announcement_id IS NULL OR TRIM(announcement_id) = '' OR announcement_timestamp IS NULL OR NOT isfinite(announcement_timestamp) OR issuer_stock_code IS NULL OR issuer_stock_code NOT LIKE '______.%' OR {extra_invalid} OR official_url IS NULL OR official_url NOT LIKE 'https://static.cninfo.com.cn/%' OR content_sha256 IS NULL OR length(content_sha256) != 64",
        ("announcement_id",), label, "duplicate_ids", "announcement_timestamp",
    )


REGIME_EVENT_SPECS: dict[str, RegimeEventSpec] = {
    spec.key: spec
    for spec in (
        _cninfo_spec(
            "cninfo_equity_incentive_drafts", "regime_cninfo_equity_incentive_plan_draft_events_v1", "_cninfo_incentive_stage",
            "initial_plan_flag BOOLEAN, board_approval_verified BOOLEAN, board_approval_excerpt_sha256 VARCHAR",
            "TRY_CAST(initial_plan_flag AS BOOLEAN) initial_plan_flag, TRY_CAST(board_approval_verified AS BOOLEAN) board_approval_verified, board_approval_excerpt_sha256",
            "initial_plan_flag IS NOT TRUE OR board_approval_verified IS NOT TRUE OR board_approval_excerpt_sha256 IS NULL OR length(board_approval_excerpt_sha256) != 64",
            "invalid CNINFO incentive rows",
        ),
        _cninfo_spec(
            "cninfo_financial_controller_appointments", "regime_cninfo_financial_controller_appointment_events_v1", "_cninfo_controller_stage",
            "appointment_verified BOOLEAN, appointment_excerpt_sha256 VARCHAR",
            "TRY_CAST(appointment_verified AS BOOLEAN) appointment_verified, appointment_excerpt_sha256",
            "appointment_verified IS NOT TRUE OR appointment_excerpt_sha256 IS NULL OR length(appointment_excerpt_sha256) != 64",
            "invalid CNINFO controller rows",
        ),
        _cninfo_spec(
            "cninfo_material_litigation", "regime_cninfo_material_litigation_initial_events_v1", "_cninfo_litigation_stage",
            "case_id VARCHAR, initial_case_flag BOOLEAN",
            "case_id, TRY_CAST(initial_case_flag AS BOOLEAN) initial_case_flag",
            "initial_case_flag IS NOT TRUE OR case_id IS NULL OR TRIM(case_id) = ''",
            "invalid CNINFO litigation rows",
        ),
        RegimeEventSpec(
            "csrc_issuer_penalty", "regime_csrc_issuer_penalty_events_v1", "issuer_penalty_events.csv", "_csrc_penalty_stage",
            "publication_timestamp TIMESTAMP, publication_date DATE, decision_document_date DATE, decision_number VARCHAR, issuer_stock_code VARCHAR, issuer_alias VARCHAR, subject_role VARCHAR, final_decision_category VARCHAR, title VARCHAR, official_url VARCHAR, content_sha256 VARCHAR, PRIMARY KEY (publication_timestamp, issuer_stock_code)",
            "TRY_CAST(publication_timestamp AS TIMESTAMP) publication_timestamp, TRY_CAST(publication_date AS DATE) publication_date, TRY_CAST(decision_document_date AS DATE) decision_document_date, CAST(decision_number AS VARCHAR) decision_number, CAST(issuer_stock_code AS VARCHAR) issuer_stock_code, CAST(issuer_alias AS VARCHAR) issuer_alias, CAST(subject_role AS VARCHAR) subject_role, CAST(final_decision_category AS VARCHAR) final_decision_category, CAST(title AS VARCHAR) title, CAST(official_url AS VARCHAR) official_url, CAST(content_sha256 AS VARCHAR) content_sha256",
            "publication_timestamp IS NULL OR NOT isfinite(publication_timestamp) OR publication_date IS NULL OR NOT isfinite(publication_date) OR NOT isfinite(decision_document_date) OR issuer_stock_code IS NULL OR issuer_stock_code NOT LIKE '______.%' OR subject_role IS DISTINCT FROM 'listed_issuer' OR content_sha256 IS NULL OR length(content_sha256) != 64 OR official_url IS NULL OR official_url NOT LIKE 'https://www.csrc.gov.cn/%'",
            ("publication_timestamp", "issuer_stock_code"), "invalid CSRC event rows", "duplicate_keys", "publication_timestamp",
            # A numeric infinity such as +Inf becomes NULL in the optional DATE cast.
            invalid_source_sql="NOT isfinite(TRY_CAST(decision_document_date AS DOUBLE))",
        ),
        RegimeEventSpec(
            "exchange_final_discipline", "regime_exchange_final_discipline_events_v1", "events.csv", "_exchange_discipline_stage",
            "exchange VARCHAR, decision_id VARCHAR, issuer_stock_code VARCHAR, issuer_role VARCHAR, sanction_type VARCHAR, publication_timestamp TIMESTAMP, publication_precision VARCHAR, title VARCHAR, official_url VARCHAR, content_path VARCHAR, content_sha256 VARCHAR, PRIMARY KEY (exchange, decision_id, issuer_stock_code)",
            "exchange, decision_id, issuer_stock_code, issuer_role, sanction_type, TRY_CAST(publication_timestamp AS TIMESTAMP) publication_timestamp, publication_precision, title, official_url, content_path, content_sha256",
            "exchange IS NULL OR exchange NOT IN ('SSE','SZSE') OR decision_id IS NULL OR TRIM(decision_id) = '' OR issuer_role IS DISTINCT FROM 'listed_issuer' OR sanction_type IS NULL OR sanction_type NOT IN ('公开谴责','通报批评') OR publication_timestamp IS NULL OR NOT isfinite(publication_timestamp) OR issuer_stock_code IS NULL OR issuer_stock_code NOT LIKE '______.%' OR content_sha256 IS NULL OR length(content_sha256) != 64",
            ("exchange", "decision_id", "issuer_stock_code"), "invalid exchange event rows", "duplicate_keys", "publication_timestamp",
        ),
    )
}


def import_regime_events(
    spec_or_key: RegimeEventSpec | str, source_dir: str | Path,
    db_path: str | Path | None = None, *, memory_limit: str | None = None,
) -> dict[str, int]:
    """Validate and upsert one frozen regime event dataset into DuckDB."""
    spec = REGIME_EVENT_SPECS[spec_or_key] if isinstance(spec_or_key, str) else spec_or_key
    source = Path(source_dir) / spec.csv_filename
    if not source.is_file():
        raise SystemExit(f"missing {source}")
    resolved_db = db_path or resolve_loader_write_db_path()
    resolved_limit = resolve_loader_memory_limit(memory_limit)
    pattern = str(source).replace("'", "''")
    pk_cols = ", ".join(spec.pk_columns)
    group_pos = ", ".join(str(i) for i in range(1, len(spec.pk_columns) + 1))

    with guarded_write_session(resolved_db) as session, import_transaction(session.conn):
        conn = session.conn
        conn.execute("SET memory_limit = ?", [resolved_limit])
        conn.execute(f"CREATE TABLE IF NOT EXISTS {spec.table_name} ({spec.columns_ddl})")
        conn.execute(f"CREATE OR REPLACE TEMP TABLE {spec.stage_table} AS SELECT {spec.stage_select_sql}, ({spec.invalid_source_sql}) AS _bad_source FROM read_csv_auto('{pattern}', header=true, all_varchar=true)")
        bad = conn.execute(f"SELECT count(*) FROM {spec.stage_table} WHERE _bad_source OR {spec.invalid_where_sql}").fetchone()[0]
        duplicates = conn.execute(f"SELECT count(*) FROM (SELECT {pk_cols} FROM {spec.stage_table} GROUP BY {group_pos} HAVING count(*)!=1)").fetchone()[0]
        if bad or duplicates:
            raise ValueError(f"{spec.error_label}: bad={bad} {spec.dup_label}={duplicates}")
        before = conn.execute(f"SELECT count(*) FROM {spec.table_name}").fetchone()[0]
        staged = conn.execute(f"SELECT count(*) FROM {spec.stage_table}").fetchone()[0]
        conn.execute(f"INSERT OR REPLACE INTO {spec.table_name} SELECT * EXCLUDE (_bad_source) FROM {spec.stage_table}")
        after = conn.execute(f"SELECT count(*) FROM {spec.table_name}").fetchone()[0]
    return {"staged": staged, "before": before, "after": after}


def run_regime_event_cli(spec_key: str, argv: Sequence[str] | None = None) -> int:
    """Shared CLI entry point for all frozen regime event DuckDB loaders."""
    spec = REGIME_EVENT_SPECS[spec_key]
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--db", default=None)
    parser.add_argument("--memory-limit", default=None)
    args = parser.parse_args(argv)
    counts = import_regime_events(spec, args.source, args.db, memory_limit=args.memory_limit)
    print(f"[OK] {spec.table_name}: staged={counts['staged']} before={counts['before']} after={counts['after']}")
    return 0
