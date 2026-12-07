"""Build Binance Vision spot minutes and derive daily bars from the same observations."""
from __future__ import annotations

import argparse
import re
import shutil
from collections.abc import Iterable, Sequence
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from utils.market_db import load_market_db_profile_yaml
from utils.market_db.bindings import open_market_db
from utils.market_db.validation import market_db_calendar_bounds

from .common import PRICES, ROOT, PublicMarket, Snapshot, arguments, canonical, download, instrument, sha256

DB_ID = 'crypto_binance_spot_v1'
BASE = 'https://data.binance.vision/data/spot/monthly/klines'
CALENDAR_ID = 'BINANCE_UTC'
SESSIONS = {'timezone': 'UTC', 'weekdays': list(range(7)), 'segments': [
    {'open': '00:00', 'close': '00:00', 'open_day_offset': 0, 'close_day_offset': 1},
]}
PAIRS = ('BTCUSDT', 'ETHUSDT', 'BNBUSDT', 'XRPUSDT', 'SOLUSDT', 'ADAUSDT', 'DOGEUSDT',
         'LINKUSDT', 'LTCUSDT', 'AVAXUSDT')
START, LAST_MONTH = '2024-11', '2026-10'
BUDGET = 5_000_000_000
DISK_RESERVE_MIN_BYTES = 512 * 1024**2
DISK_RESERVE_MAX_BYTES = 15 * 1024**3
_MONTH_RE = re.compile(r'[0-9]{4}-(0[1-9]|1[0-2])')


def _disk_reserve_bytes(estimate_bytes: int, *, is_clipped: bool) -> int:
    """Return required free disk reserve; full unclipped runs keep the 15 GiB floor."""
    if estimate_bytes < 0:
        raise ValueError(f'estimate_bytes must be non-negative (got {estimate_bytes})')
    if not is_clipped:
        return DISK_RESERVE_MAX_BYTES
    return min(DISK_RESERVE_MAX_BYTES, max(DISK_RESERVE_MIN_BYTES, 2 * estimate_bytes))


def _format_bytes(num_bytes: int) -> str:
    for unit, suffix in ((1024**3, 'GiB'), (1024**2, 'MiB')):
        if num_bytes >= unit:
            formatted = f'{num_bytes / unit:.2f}'.rstrip('0').rstrip('.')
            return f'{formatted} {suffix}'
    return f'{num_bytes} B'


def _parse_month(value: str, flag: str) -> pd.Period:
    if not isinstance(value, str) or not _MONTH_RE.fullmatch(value):
        raise ValueError(f'{flag} must match YYYY-MM (got {value!r})')
    return pd.Period(value, freq='M')


def _parse_symbols(symbols: str | Iterable[str]) -> tuple[str, ...]:
    if isinstance(symbols, str):
        raw_items: list[object] = symbols.split(',')
    elif isinstance(symbols, Iterable):
        raw_items = list(symbols)
    else:
        raise ValueError('--symbols must be a comma-separated string or iterable of symbol names')
    if not raw_items:
        raise ValueError('--symbols must select at least one Binance pair')
    resolved: list[str] = []
    for item in raw_items:
        if not isinstance(item, str):
            raise ValueError(f'Invalid Binance symbol entry {item!r}')
        pair = item.strip().upper()
        if not pair:
            raise ValueError('--symbols must not contain empty items')
        if pair not in PAIRS:
            raise ValueError(f'Unsupported Binance symbol {pair!r}; expected one of {PAIRS}')
        if pair not in resolved:
            resolved.append(pair)
    return tuple(resolved)


def _resolve_selection(
    symbols: str | Iterable[str] | None,
    start_month: str | None,
    end_month: str | None,
) -> tuple[tuple[str, ...], dict[str, pd.PeriodIndex], pd.Period, bool, str, str]:
    is_clipped = any(value is not None for value in (symbols, start_month, end_month))
    selected_pairs = _parse_symbols(symbols) if symbols is not None else PAIRS
    resolved_start_str = START if start_month is None else start_month
    resolved_end_str = LAST_MONTH if end_month is None else end_month
    start_period = _parse_month(resolved_start_str, '--start-month')
    end_period = _parse_month(resolved_end_str, '--end-month')
    if start_period > end_period:
        raise ValueError(
            f'--start-month ({resolved_start_str}) must not be after --end-month ({resolved_end_str})'
        )
    profile = load_market_db_profile_yaml(ROOT / 'config/market_databases' / f'{DB_ID}.yaml')
    try:
        start_day = start_period.start_time.normalize()
        end_day = end_period.end_time.normalize()
    except (pd.errors.OutOfBoundsDatetime, OverflowError) as exc:
        raise ValueError(
            f'Binance month range {resolved_start_str}..{resolved_end_str} '
            f'exceeds {DB_ID} profile coverage {profile.calendar_coverage}'
        ) from exc
    market_db_calendar_bounds(profile, start_day, end_day)
    if is_clipped:
        uniform_range = pd.period_range(start_period, end_period, freq='M')
        month_ranges = {pair: uniform_range for pair in selected_pairs}
    else:
        month_ranges = {
            pair: pd.period_range(START if pair in PAIRS[:2] else LAST_MONTH, LAST_MONTH, freq='M')
            for pair in PAIRS
        }
    return selected_pairs, month_ranges, end_period, is_clipped, resolved_start_str, resolved_end_str


def _add_cli_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--symbols', default=None, help='Comma-separated Binance pairs to extract (default: all PAIRS)')
    parser.add_argument('--start-month', default=None, help=f'Inclusive start month YYYY-MM (default: {START})')
    parser.add_argument('--end-month', default=None, help=f'Inclusive end month YYYY-MM (default: {LAST_MONTH})')


def _validate_cli_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    try:
        selected_pairs = _resolve_selection(args.symbols, args.start_month, args.end_month)[0]
    except ValueError as exc:
        parser.error(str(exc))
    if args.symbols is not None:
        args.symbols = selected_pairs


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate Binance extractor CLI arguments."""
    return arguments(DB_ID, argv=argv, extra_args=_add_cli_args, validate=_validate_cli_args)


def verify_checksum(path: Path, checksum: Path, name: str) -> None:
    record = checksum.read_text(encoding='ascii').strip().split()
    if (len(record) != 2 or not re.fullmatch(r'[0-9a-fA-F]{64}', record[0])
            or record[1].lstrip('*') != name or sha256(path) != record[0].lower()):
        raise ValueError(f'Binance checksum failed for {name}')


def read_klines(path: Path) -> pd.DataFrame:
    with ZipFile(path) as archive:
        members = archive.namelist()
        if len(members) != 1 or not members[0].endswith('.csv'):
            raise ValueError(f'Expected one Binance K-line CSV in {path.name}')
        with archive.open(members[0]) as source:
            rows = pd.read_csv(source, header=None, dtype={0: str})
    if rows.shape[1] != 12:
        raise ValueError(f'Expected 12 Binance K-line columns in {path.name}')
    if rows.iloc[0, 0] == 'open_time':
        rows = rows.iloc[1:]
    if rows.empty or not rows[0].str.fullmatch(r'\d{13}|\d{16}').fillna(False).all():
        raise ValueError(f'Invalid Binance open timestamps in {path.name}')
    epochs = rows[0].astype('int64')
    micros = epochs.where(epochs >= 10**14, epochs * 1000)
    fields = rows.iloc[:, 1:6].apply(pd.to_numeric)
    fields.columns = PRICES
    fields.insert(0, 'timestamp_utc', pd.to_datetime(micros, unit='us', utc=True))
    if fields.timestamp_utc.duplicated().any() or not np.isfinite(fields[PRICES]).all().all():
        raise ValueError(f'Duplicate or non-finite Binance data in {path.name}')
    return fields


def capture_archive(snapshot: Snapshot, pair: str, interval: str, month: pd.Period) -> Path:
    name = f'{pair}-{interval}-{month}.zip'
    url = f'{BASE}/{pair}/{interval}/{name}'
    checksum = snapshot.http(name + '.CHECKSUM', url + '.CHECKSUM')

    def fetch(path: Path) -> None:
        download(url, path)
        verify_checksum(path, checksum, name)

    path = snapshot.capture(name, url, fetch)
    verify_checksum(path, checksum, name)
    return path


def read_month(path: Path, month: pd.Period, interval: str) -> pd.DataFrame:
    frame = read_klines(path)
    start = month.start_time.tz_localize('UTC')
    end = (month + 1).start_time.tz_localize('UTC')
    ts = frame.timestamp_utc
    if not (ts.ge(start) & ts.lt(end) & ts.eq(ts.dt.floor(interval))).all():
        raise ValueError(f'Binance timestamps are outside the declared month or grid in {path.name}')
    return frame


def reconcile_daily(db: Path, symbol: str, official: pd.DataFrame) -> dict:
    expected = official.set_index('timestamp_utc').sort_index()
    with open_market_db(db, read_only=True) as (connection, _, _):
        connection.execute("SET TimeZone='UTC'")
        actual = connection.execute('''
            SELECT timestamp_utc, open, high, low, close, volume, is_complete
            FROM market_bars_1d WHERE instrument_id=? AND timestamp_utc BETWEEN ? AND ?
        ''', [symbol, expected.index.min(), expected.index.max()]).fetchdf().set_index('timestamp_utc')
    missing = expected.index.difference(actual.index)
    partial = actual.index[~actual.is_complete]
    common = expected.index.intersection(actual.index[actual.is_complete])
    matches = np.isclose(actual.loc[common, PRICES], expected.loc[common, PRICES], rtol=1e-10, atol=1e-8).all(axis=1)
    return {
        'official_rows': len(expected), 'complete_days_compared': len(common), 'matched_days': int(matches.sum()),
        'different_days': common[~matches].strftime('%Y-%m-%d').tolist(),
        'missing_derived_days': missing.strftime('%Y-%m-%d').tolist(),
        'incomplete_derived_days': partial.strftime('%Y-%m-%d').tolist(),
    }


def run(
    workspace: Path,
    database: Path,
    *,
    prepare_only: bool = False,
    symbols: str | Iterable[str] | None = None,
    start_month: str | None = None,
    end_month: str | None = None,
) -> None:
    """Download/resume Binance spot archives and optionally import into DuckDB."""
    selected_pairs, month_ranges, daily_month, is_clipped, resolved_start, resolved_end = _resolve_selection(
        symbols, start_month, end_month,
    )
    estimated_rows = sum(month.days_in_month * 1440 for months in month_ranges.values() for month in months)
    estimate_bytes = estimated_rows * 1200
    if estimate_bytes > BUDGET:
        raise ValueError('Binance coverage estimate exceeds the 5 GB disk limit')
    snapshot = Snapshot(workspace)
    reserve_bytes = _disk_reserve_bytes(estimate_bytes, is_clipped=is_clipped)
    free_bytes = shutil.disk_usage(workspace).free
    if free_bytes < estimate_bytes + reserve_bytes:
        raise ValueError(
            f'Insufficient free disk for Binance estimate ({_format_bytes(estimate_bytes)}) '
            f'and {_format_bytes(reserve_bytes)} reserve '
            f'(need {_format_bytes(estimate_bytes + reserve_bytes)}, available {_format_bytes(free_bytes)})'
        )
    archives = {pair: {month: capture_archive(snapshot, pair, '1m', month) for month in months}
                for pair, months in month_ranges.items()}
    daily = {pair: capture_archive(snapshot, pair, '1d', daily_month) for pair in selected_pairs}
    market = PublicMarket(DB_ID, workspace, database, snapshot, snapshot.version('binance-spot-v1'))
    report_meta: dict[str, object] = {
        'estimated_disk_bytes': estimate_bytes,
        'disk_budget_bytes': BUDGET,
        'official_daily_sample_month': str(daily_month),
        'snapshot': snapshot.entries,
    }
    if is_clipped:
        report_meta['subset_selection'] = {
            'symbols': list(selected_pairs),
            'start_month': resolved_start,
            'end_month': resolved_end,
        }
    market.report.update(report_meta)
    imports = []
    for pair, files in archives.items():
        symbol = f'{pair}.BINANCE'
        months = month_ranges[pair]
        fields = pd.concat([read_month(path, month, 'min') for month, path in files.items()], ignore_index=True)
        start = months[0].start_time.date().isoformat()
        end = months[-1].end_time.date().isoformat()
        rows = len(fields)
        market.report['instruments'][symbol] = {
            'requested_first_date': start, 'requested_last_date': end,
            'first_date': fields.timestamp_utc.min().date().isoformat(),
            'last_date': fields.timestamp_utc.max().date().isoformat(), 'rows': rows,
            'missing_bars': sum(month.days_in_month * 1440 for month in months) - rows,
        }
        metadata = [instrument(symbol, 'crypto', 'UTC', CALENDAR_ID, SESSIONS)]
        paths = market.prepare(pair, [canonical(fields, symbol, '1min', 'binance_vision', market.data_version)], metadata)
        imports.append((paths, symbol, rows))
    market.prepared()
    if prepare_only:
        return
    market.initialize()
    for paths, symbol, rows in imports:
        market.import_bars(paths, [symbol], rows, '1min')

    reconciliation = {}
    for pair in selected_pairs:
        symbol = f'{pair}.BINANCE'
        stats = market.report['instruments'][symbol]
        args = ('build-bars', '--db', database, '--source', '1min', '--targets', '1d', '--instruments', symbol,
                '--start', stats['requested_first_date'], '--end', stats['requested_last_date'])
        market.harness(*args, '--dry-run')
        market.harness(*args)
        reconciliation[symbol] = reconcile_daily(database, symbol, read_month(daily[pair], daily_month, 'D'))
    mismatches = sum(len(item['different_days']) for item in reconciliation.values())
    if mismatches:
        market.report.update(status='daily_reconciliation_failed', derived=reconciliation)
        market.write_report()
        raise ValueError(f'Binance daily reconciliation found {mismatches} complete days with mismatches')
    selected_symbols = [f'{pair}.BINANCE' for pair in selected_pairs]
    with open_market_db(database, read_only=True) as (connection, _, _):
        daily_stats = connection.execute('''
            SELECT instrument_id, count(*), count(*) FILTER (WHERE NOT is_complete),
                   min(timezone('UTC', timestamp_utc))::DATE, max(timezone('UTC', timestamp_utc))::DATE
            FROM market_bars_1d
            WHERE instrument_id IN (SELECT unnest(?))
            GROUP BY instrument_id
        ''', [selected_symbols]).fetchall()
    for symbol, rows, incomplete, first, last in daily_stats:
        reconciliation[symbol].update(rows=rows, incomplete_rows=incomplete,
                                      first_date=first.isoformat(), last_date=last.isoformat())
    market.finish(derived=reconciliation)


if __name__ == '__main__':
    args = parse_args()
    run(
        args.work_dir,
        args.db,
        prepare_only=args.prepare_only,
        symbols=args.symbols,
        start_month=args.start_month,
        end_month=args.end_month,
    )
