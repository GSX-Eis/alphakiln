"""Explicit product calendars; an unknown root must never become a day-only exchange."""
from __future__ import annotations

import json
from pathlib import Path

_MARKETS_DIR = Path(__file__).resolve().parents[2] / 'config' / 'markets'
DEFAULT_FUTURES_MAP = _MARKETS_DIR / 'cn_futures' / 'calendar.yaml'
RECOMMENDED_DOMESTIC_FUTURES_BUCKET_STRATEGY = 'segment_anchored'


def _load_calendar_map(target: Path) -> dict[str, dict[str, str]]:
    if target.suffix.lower() in ('.yaml', '.yml'):
        from utils.config.schemas.markets import FuturesCalendarMapConfig, load_market_yaml
        return FuturesCalendarMapConfig.model_validate(load_market_yaml(target)).model_dump()
    return json.loads(target.read_text(encoding='utf-8'))


def _discover_product_calendar_maps(markets_dir: Path | None = None) -> tuple[Path, ...]:
    base = _MARKETS_DIR if markets_dir is None else markets_dir
    if not base.is_dir():
        return ()
    from utils.config.schemas.markets import load_market_yaml

    return tuple(
        cand for entry in sorted(base.iterdir())
        if entry.is_dir() and entry.name != '_shared' and (cand := entry / 'calendar.yaml').is_file()
        and isinstance(raw := load_market_yaml(cand), dict) and raw and all(isinstance(v, dict) for v in raw.values())
    )


def _entry_matches_exchange(target: Path, entry: dict[str, str], exchange: str) -> bool:
    ex = exchange.strip().upper()
    db_path = target.parent / 'database.yaml'
    if db_path.is_file():
        from utils.config.schemas.markets import load_market_yaml
        db_raw = load_market_yaml(db_path)
        if isinstance(db_raw, dict) and isinstance(exchanges := db_raw.get('exchanges'), list):
            return ex in {str(item).upper() for item in exchanges}
    cal_id = str(entry.get('calendar_id') or '').upper()
    rth_ref = str(entry.get('rth_reference_calendar') or '').upper()
    return cal_id == ex or cal_id.startswith(f'{ex}_') or rth_ref == ex or rth_ref.startswith(f'{ex}_')


def futures_calendar(
    product_root: str, *, path: str | Path | None = None, market_id: str | None = None, exchange: str | None = None,
) -> dict[str, str]:
    if not isinstance(product_root, str) or not product_root.strip():
        raise ValueError(f'Missing futures calendar for product_root {product_root!r}')
    key = product_root.upper()
    if path is not None:
        targets = (Path(path),)
    elif market_id is not None:
        if any(tok in market_id for tok in ('/', '\\', '..')) or not market_id.strip():
            raise ValueError(f'Invalid market_id: {market_id!r}')
        cand = _MARKETS_DIR / market_id / 'calendar.yaml'
        if not cand.is_file():
            raise ValueError(f'Missing futures calendar for market_id {market_id!r}')
        targets = (cand,)
    else:
        targets = _discover_product_calendar_maps()
    matches = [(t, m[key]) for t in targets if key in (m := _load_calendar_map(t))]
    if exchange is not None and isinstance(exchange, str) and exchange.strip():
        matches = [m for m in matches if isinstance(m[1], dict) and _entry_matches_exchange(m[0], m[1], exchange)]
    if not matches:
        raise ValueError(f'Missing futures calendar for product_root {product_root!r}')
    if len({tuple(sorted(e.items())) for _, e in matches if isinstance(e, dict)}) > 1:
        raise ValueError(f'Ambiguous futures calendar for product_root {product_root!r}; pass market_id or path')
    entry = matches[0][1]
    if not isinstance(entry, dict) or any(not isinstance(entry.get(k), str) or not entry[k] for k in ('calendar_id', 'rth_reference_calendar')):
        raise ValueError(f'Invalid futures calendar mapping for {product_root!r}')
    return dict(entry)


def recommended_bucket_strategy(
    product_root: str | None = None, *, path: str | Path | None = None, market_id: str | None = None, exchange: str | None = None,
) -> str:
    """Return the project-recommended explicit bucket_strategy for domestic futures."""
    if product_root is not None:
        futures_calendar(product_root, path=path, market_id=market_id, exchange=exchange)
    return RECOMMENDED_DOMESTIC_FUTURES_BUCKET_STRATEGY
