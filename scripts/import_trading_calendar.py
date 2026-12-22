"""Publish a locally verified daily calendar using the versioned input-store protocol."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from utils.local_outputs import managed_output

import duckdb
import pandas as pd

from utils.session_calendar import VERIFIED_XSHG, _load_mapping_file
from utils.trading_calendar import TradingCalendar, DEFAULT_CONFIG
from utils.input_store import publish_input_batch
from utils.data_store import digest as input_digest, table_name


def _existing_snapshot(database: Path, spec: dict, target: str):
    if not database.exists():
        return None, None, None, None, None, set()
    short_name = spec['table'].split('.')[-1]
    schema_name = spec['table'].split('.')[0] if '.' in spec['table'] else 'main'
    with duckdb.connect(str(database), read_only=True) as conn:
        has_table = conn.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_schema=? AND table_name=?",
            [schema_name, short_name],
        ).fetchone()[0]
        existing_rows = (
            conn.execute(
                f'SELECT date, is_open FROM {table_name(spec["table"])} WHERE calendar_id = ? ORDER BY date',
                [spec['calendar_id']],
            ).fetchdf()
            if has_table
            else None
        )
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema='meta' AND table_name IN ('input_heads', 'datasets', 'input_batches')"
            ).fetchall()
        }
        parent = existing_hash = head_batch_id = head_metadata = None
        batch_ids: set[str] = set()
        if 'input_heads' in tables:
            head = conn.execute('SELECT version FROM meta.input_heads WHERE target_table=?', [target]).fetchone()
            if head:
                parent = {'role': 'input', 'table': target, 'version': head[0]}
                if {'datasets', 'input_batches'} <= tables:
                    row = conn.execute(
                        "SELECT b.batch_id, b.metadata_json FROM meta.datasets d "
                        "JOIN meta.input_batches b ON b.batch_id = d.dataset_id AND b.target_table = d.target_table "
                        "WHERE d.target_table = ? AND d.version = ?",
                        [target, head[0]],
                    ).fetchone()
                    if row and row[1]:
                        head_batch_id = row[0]
                        head_metadata = json.loads(row[1])
                        existing_hash = head_metadata.get('calendar_hash')
        if 'input_batches' in tables:
            batch_ids = {
                row[0]
                for row in conn.execute(
                    "SELECT batch_id FROM meta.input_batches WHERE target_table = ?", [target]
                ).fetchall()
            }
        return existing_rows, parent, existing_hash, head_batch_id, head_metadata, batch_ids


def import_calendar(database, csv_path, verification_path, *, config_path=None, overrides_path=None):
    csv_path, verification_path = Path(csv_path), Path(verification_path)
    receipt = json.loads(verification_path.read_text())
    spec = _load_mapping_file(config_path or DEFAULT_CONFIG)
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    if receipt.get('status') != 'verified' or receipt.get('differences') != {'local_only': [], 'online_only': []}:
        raise ValueError('Calendar requires successful local/external verification with zero differences')
    if receipt.get('files', {}).get(csv_path.name) != digest:
        raise ValueError('Calendar CSV hash differs from verification receipt')
    if receipt.get('calendar_id') != spec['calendar_id']:
        raise ValueError('Calendar ID differs from configuration')
    frame = pd.read_csv(csv_path)
    if list(frame.columns) != ['date'] or len(frame) != receipt['trading_days']:
        raise ValueError('Calendar CSV schema/count differs from receipt')
    calendar = TradingCalendar(frame.date, receipt['start_date'], receipt['end_date'], spec['calendar_id'])
    if spec['calendar_id'] in (VERIFIED_XSHG, 'XSHG'):
        calendar.verify_pmc_consistency(
            overrides_path=overrides_path,
            expected_calendar_hash=receipt.get('calendar_hash'),
        )
    incoming_dates = pd.date_range(calendar.start, calendar.end)
    incoming_open = set(pd.DatetimeIndex(calendar.sessions()).normalize())
    target = spec['table'] if '.' in spec['table'] else 'main.' + spec['table']
    existing_rows, parent_ref, existing_hash, head_batch_id, head_metadata, batch_ids = _existing_snapshot(
        Path(database), spec, target,
    )
    parents = {spec['table']: parent_ref} if parent_ref else {}
    full_calendar = calendar
    dense = pd.DataFrame({
        'calendar_id': spec['calendar_id'],
        'date': incoming_dates,
        'is_open': [day in incoming_open for day in incoming_dates],
    })
    rows_unchanged = False
    if existing_rows is not None and not existing_rows.empty:
        existing_dates = pd.DatetimeIndex(pd.to_datetime(existing_rows.date)).normalize()
        existing_map = dict(zip(existing_dates, existing_rows.is_open.astype(bool)))
        merged_map = dict(existing_map)
        for day in incoming_dates:
            merged_map[day] = day in incoming_open
        merged_dates = pd.DatetimeIndex(sorted(merged_map))
        if not merged_dates.equals(pd.date_range(merged_dates.min(), merged_dates.max())):
            raise ValueError('Merged trading_calendar must cover a contiguous range of natural dates')
        open_dates = pd.DatetimeIndex([day for day in merged_dates if merged_map[day]])
        full_calendar = TradingCalendar(open_dates, merged_dates.min(), merged_dates.max(), spec['calendar_id'])
        if spec['calendar_id'] in (VERIFIED_XSHG, 'XSHG'):
            full_calendar.verify_pmc_consistency(overrides_path=overrides_path)
        dense = pd.DataFrame({
            'calendar_id': spec['calendar_id'],
            'date': merged_dates,
            'is_open': [merged_map[day] for day in merged_dates],
        })
        rows_unchanged = merged_map == existing_map

    metadata = {'source': 'local_database_crosschecked_external_calendar', 'source_hash': digest,
                'loader_hash': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'verification': receipt,
                'verification_hash': hashlib.sha256(verification_path.read_bytes()).hexdigest()}
    if hasattr(full_calendar, '_calendar_hash'):
        metadata['calendar_hash'] = full_calendar.calendar_hash
    clock_changed = parent_ref is not None and rows_unchanged and existing_hash != metadata.get('calendar_hash')
    is_head_retry = (
        parent_ref is not None
        and rows_unchanged
        and existing_hash == metadata.get('calendar_hash')
        and head_metadata is not None
        and {k: v for k, v in head_metadata.items() if k != 'parent_version'} == metadata
    )
    if is_head_retry:
        metadata = head_metadata
        replace = input_digest({'metadata': metadata, 'table': target, 'replace': True}) == head_batch_id
    else:
        replace = clock_changed
        candidate_batch = input_digest({'metadata': metadata, 'table': target, 'replace': replace})
        if parent_ref is not None and (clock_changed or candidate_batch in batch_ids):
            metadata['parent_version'] = parent_ref['version']
    # Disposable staging, never the only copy of either source or verification.
    with managed_output(None, 'verified-calendar-import') as (directory, _lease):
        staging = Path(directory) / 'calendar.duckdb'
        with duckdb.connect(str(staging)) as conn:
            conn.execute(f'CREATE TABLE {table_name(spec["table"])} '
                         '(calendar_id VARCHAR NOT NULL, date DATE NOT NULL, is_open BOOLEAN NOT NULL, '
                         'PRIMARY KEY(calendar_id,date))')
            conn.register('calendar_rows', dense)
            conn.execute(f'INSERT INTO {table_name(spec["table"])} SELECT * FROM calendar_rows')
        return publish_input_batch(database, staging, tables=[spec['table']], metadata=metadata,
                                   parents=parents, replace=replace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', required=True)
    parser.add_argument('--csv', required=True)
    parser.add_argument('--verification', required=True)
    parser.add_argument('--config')
    parser.add_argument('--overrides')
    parser.add_argument('--receipt', required=True)
    args = parser.parse_args()
    result = import_calendar(args.database, args.csv, args.verification,
                             config_path=args.config, overrides_path=args.overrides)
    Path(args.receipt).write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
