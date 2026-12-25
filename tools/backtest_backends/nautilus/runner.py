"""Isolated Nautilus Trader subprocess runner (stdlib + nautilus_trader + pyarrow only)."""

from __future__ import annotations

import argparse
import bisect
from datetime import date, datetime, timezone
from decimal import Decimal, ROUND_FLOOR
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import types
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import nautilus_trader
from nautilus_trader.accounting.margin_models import StandardMarginModel
from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
from nautilus_trader.backtest.models import FeeModel
from nautilus_trader.config import LoggingConfig
from nautilus_trader.model import enums as ne
from nautilus_trader.model.data import Bar, BarSpecification, BarType, BookOrder, OrderBookDelta, OrderBookDeltas, TradeTick
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import (
    InstrumentId,
    Symbol,
    TradeId,
    Venue,
    generic_spread_id_to_list,
    new_generic_spread_id,
)
from nautilus_trader.model.instruments import CryptoFuture, CryptoPerpetual, CurrencyPair, Equity, FuturesContract, FuturesSpread
from nautilus_trader.model.objects import Currency, Money, Price, Quantity
from nautilus_trader.trading.strategy import Strategy, StrategyConfig
import pyarrow as pa
import pyarrow.parquet as pq

EXIT_SUCCESS, EXIT_CONFIG_ERROR, EXIT_RUNTIME_ERROR = 0, 2, 3
RUNNER_CONTRACT_VERSION = 2
_OPEN_TICK_QTY = 10_000_000
_FREQ_RE = re.compile(r"^(\d+)\s*([a-zA-Z]+)$")
_UTC_TS_RE = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d{1,9}))?(?:Z|\+00:00)", re.ASCII)
_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)
_QTY_EPS = 1e-9
_RECORD_TABLES = ("fills", "daily_positions", "equity", "costs", "cashflows")
_SNAPSHOT_AUX_ROLES = frozenset({"funding_rates", "mark_and_index_bars", "orderbook_l2", "pit_events"})
_SNAPSHOT_ALL_ROLES = frozenset({"bars", *_SNAPSHOT_AUX_ROLES})
_CRYPTO_QUOTE_CCYS = frozenset({"USDT", "USDC", "BUSD", "FDUSD", "TUSD", "DAI", "BTC", "ETH", "SOL", "BNB"})
_EQUITY_CLASSES = frozenset({"equity", "stock", "etf", "a_share", "us_equity"})
_UNSUPPORTED_KINDS = frozenset({"inverse_perp", "option"})
_L2_SEQ_COLS, _L2_BATCH_ROWS = ("sequence", "seq", "update_id"), 4096
_FILL_KEYS = tuple("fill_id timestamp_utc instrument_id side qty price multiplier fee leg_id spread_group_id fill_kind".split())
_UNIT_MAP = {
    "s": ne.BarAggregation.SECOND,
    "m": ne.BarAggregation.MINUTE,
    "h": ne.BarAggregation.HOUR,
    "d": ne.BarAggregation.DAY,
}


class _ConfigError(ValueError):
    """Raised on invalid job specification, signal alignment, or missing inputs."""


def _job_path(job_dir: Path, relpath: str, label: str, *, is_file: bool = False) -> Path:
    if not isinstance(relpath, str) or not relpath.strip() or "\x00" in relpath:
        raise _ConfigError(f"Invalid {label} relative path: {relpath!r}")
    rel = Path(relpath)
    if rel.is_absolute() or ".." in rel.parts:
        raise _ConfigError(f"{label} escapes job_dir: {relpath!r}")
    cur = job_dir
    for part in rel.parts:
        if (cur := cur / part).is_symlink():
            raise _ConfigError(f"{label} contains symlink: {cur}")
    if not (resolved := cur.resolve(strict=False)).is_relative_to(job_dir):
        raise _ConfigError(f"{label} resolves outside job_dir: {relpath!r}")
    if is_file and not resolved.is_file():
        raise _ConfigError(f"{label} must be a regular file: {resolved}")
    return resolved


def _validate_output_dir(job_dir: Path, raw_out: Any) -> Path:
    if not isinstance(raw_out, str) or not raw_out.strip() or "\x00" in raw_out:
        raise _ConfigError(f"Invalid output_record_dir path: {raw_out!r}")
    out_dir = Path(os.path.abspath(raw_out))
    expected = Path(os.path.abspath(job_dir.parent / "execution_record"))
    if expected.parent.is_symlink():
        raise _ConfigError(f"output_record_dir parent path must not be a symlink: {expected.parent}")
    if out_dir != expected:
        raise _ConfigError(f"output_record_dir path must equal {str(expected)!r}, got {raw_out!r}")
    if expected.is_symlink():
        raise _ConfigError(f"output_record_dir path must not be a symlink: {expected}")
    if expected.exists() and not expected.is_dir():
        raise _ConfigError(f"output_record_dir path must be a regular directory: {expected}")
    return expected


def _validate_log_path(job_dir: Path) -> Path:
    log_p = _job_path(job_dir, "runner.log", "runner.log")
    if log_p.is_symlink():
        raise _ConfigError(f"runner.log path must not be a symlink: {log_p}")
    if log_p.exists() and not log_p.is_file():
        raise _ConfigError(f"runner.log path must be a regular file: {log_p}")
    return log_p


def _validate_diagnostics_path(out_dir: Path) -> Path:
    parent = out_dir.parent
    if parent.is_symlink():
        raise _ConfigError(f"diagnostics.json parent path must not be a symlink: {parent}")
    diag_p = parent / "diagnostics.json"
    if diag_p.is_symlink():
        raise _ConfigError(f"diagnostics.json path must not be a symlink: {diag_p}")
    if diag_p.exists() and not diag_p.is_file():
        raise _ConfigError(f"diagnostics.json path must be a regular file: {diag_p}")
    return diag_p


def _write_diagnostics_atomic(out_dir: Path, payload: dict[str, Any]) -> None:
    diag_p = _validate_diagnostics_path(out_dir)
    fd, tmp_name = tempfile.mkstemp(prefix=".nautilus_diag_", dir=diag_p.parent)
    tmp_p = Path(tmp_name)
    succeeded = False
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
        os.replace(tmp_p, diag_p)
        succeeded = True
    finally:
        if not succeeded:
            tmp_p.unlink(missing_ok=True)


def _write_log(job_dir: Path, payload: dict[str, Any]) -> None:
    _validate_log_path(job_dir).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _ts_to_ns(val: Any, *, contract: str | None = None) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    ctx = f" for {contract!r}" if contract else ""
    if isinstance(val, str):
        m = _UTC_TS_RE.fullmatch(val)
        if not m:
            raise _ConfigError(
                f"Invalid UTC timestamp {val!r}{ctx}: expected YYYY-MM-DDTHH:MM:SS[.f{{1..9}}](Z|+00:00)"
            )
        try:
            dt = datetime.fromisoformat(m.group(1)).replace(tzinfo=timezone.utc)
        except ValueError as exc:
            raise _ConfigError(f"Invalid UTC timestamp {val!r}{ctx}: {exc}") from exc
        delta = dt - _EPOCH_UTC
        return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + int((m.group(2) or "").ljust(9, "0"))
    if isinstance(val, datetime):
        dt = (val if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)
        delta = dt - _EPOCH_UTC
        return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + dt.microsecond * 1_000
    raise _ConfigError(f"Unsupported timestamp value {val!r}{ctx}")


def _read_parquet_rows_ns(path: Path, ts_cols: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    tbl = pq.read_table(path)
    for col in ts_cols:
        if col in tbl.column_names:
            idx = tbl.schema.get_field_index(col)
            if pa.types.is_timestamp(tbl.schema.field(idx).type):
                tbl = tbl.set_column(idx, col, tbl.column(idx).cast(pa.timestamp("ns", tz="UTC")).cast(pa.int64()))
    return tbl.to_pylist()


def _expiry_to_ns(expiry_date: str | None, fallback_end_ns: int, *, tz: ZoneInfo = ZoneInfo("UTC")) -> tuple[int, bool]:
    if not isinstance(expiry_date, str) or not expiry_date.strip():
        return fallback_end_ns, True
    try:
        d = date.fromisoformat(expiry_date.strip()[:10])
    except ValueError as exc:
        raise _ConfigError(f"Invalid expiry_date {expiry_date!r}: {exc}") from exc
    dt_utc = datetime(d.year, d.month, d.day, 23, 59, 59, tzinfo=tz).astimezone(timezone.utc)
    return int(dt_utc.timestamp()) * 1_000_000_000, False


def _price_precision(tick_size: float) -> int:
    text = f"{tick_size:.10f}".rstrip("0").rstrip(".")
    return len(text.split(".", 1)[1]) if "." in text else 0


def _size_precision(qty_step: float) -> int:
    exp = Decimal(str(float(qty_step))).normalize().as_tuple().exponent
    return max(0, -int(exp)) if isinstance(exp, int) else 0


def _make_qty(val: float | Decimal, prec: int) -> Quantity:
    d = abs(val if isinstance(val, Decimal) else Decimal(str(float(val))))
    return Quantity.from_str(f"{d:.{prec}f}")


def _make_currency(code: str, *, crypto_hint: bool = False) -> Currency:
    clean = str(code).strip().upper()
    if not clean:
        raise _ConfigError(f"Invalid currency code: {code!r}")
    try:
        return Currency.from_str(clean)
    except ValueError:
        return Currency(clean, 8 if crypto_hint else 2, 0, clean, ne.CurrencyType.CRYPTO if crypto_hint else ne.CurrencyType.FIAT)


def _base_currency_code(cid: str, quote_code: str, product_root: str | None = None) -> str:
    sym = cid.split(".", 1)[0].strip().upper()
    for sep in ("-", "_", "/"):
        if sep in sym:
            sym = sym.split(sep, 1)[0]
            break
    if quote_code and sym.endswith(quote_code) and len(sym) > len(quote_code):
        sym = sym[: -len(quote_code)]
    root = str(product_root or "").strip().upper()
    return sym if (sym and sym != quote_code) else (root if (root and root != quote_code) else "BASE")


def _parse_frequency(frequency: str) -> BarSpecification:
    m = _FREQ_RE.fullmatch(frequency.strip())
    u = m.group(2).lower() if m else ""
    if not m or u not in {"s", "sec", "m", "min", "h", "hr", "d", "day"} or (step := int(m.group(1))) <= 0:
        raise _ConfigError(f"Unsupported frequency string: {frequency!r}")
    agg = _UNIT_MAP[u[0]]
    for src, div, dst in (
        (ne.BarAggregation.SECOND, 60, ne.BarAggregation.MINUTE),
        (ne.BarAggregation.MINUTE, 60, ne.BarAggregation.HOUR),
        (ne.BarAggregation.HOUR, 24, ne.BarAggregation.DAY),
    ):
        if agg == src and step % div == 0:
            step, agg = step // div, dst
    return BarSpecification(step, agg, ne.PriceType.LAST)


def _checked_price(val: Any, prec: int, cid: str, ts_raw: Any, field: str) -> tuple[float, Price]:
    if val is None or isinstance(val, bool) or not math.isfinite(fval := float(val)):
        raise _ConfigError(f"Non-finite {field} price {val!r} for {cid!r} at {ts_raw!r}")
    px = Price(fval, prec)
    if not math.isclose(float(px.as_double()), fval, rel_tol=0.0, abs_tol=1e-12):
        raise _ConfigError(f"Unrepresentable {field} price {fval!r} (prec={prec}) for {cid!r} at {ts_raw!r}")
    return fval, px


def _finite_opt(val: Any) -> float | None:
    if val is None or isinstance(val, bool) or not math.isfinite(fval := float(val)):
        return None
    return fval


def _req_float(val: Any, field: str, *, positive: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise _ConfigError(f"Invalid {field}: {val!r}")
    try:
        fval = float(val)
    except OverflowError as exc:
        raise _ConfigError(f"Invalid {field}: {val!r}") from exc
    if not math.isfinite(fval) or (fval <= 0.0 if positive else fval < 0.0):
        raise _ConfigError(f"Invalid {field}: {val!r}")
    return fval


def _round_lots(raw_lots: float, mode: str, lot_size: int | float = 1) -> int | float:
    if mode != "floor":
        raise _ConfigError(f"Unsupported lot_rounding {mode!r}; expected 'floor'")
    step_f = _req_float(lot_size, "qty_step", positive=True)
    is_int = isinstance(lot_size, int) and not isinstance(lot_size, bool)
    if not math.isfinite(raw_lots) or abs(raw_lots) == 0.0:
        return 0 if is_int else 0.0
    step = Decimal(str(step_f))
    n = int((abs(Decimal(str(float(raw_lots)))) / step + Decimal("1e-12")).to_integral_value(rounding=ROUND_FLOOR))
    val = (Decimal(1) if raw_lots >= 0.0 else Decimal(-1)) * (Decimal(n) * step)
    return int(val) if is_int else float(val)


def _quantize_target_qty(
    raw_tgt: float, *, cur_qty: float, qty_step: float, min_qty: float, min_notional: float,
    px: float, mult: float, mode: str = "floor",
) -> tuple[float, bool]:
    if not math.isfinite(raw_tgt) or abs(raw_tgt) <= 1e-12:
        return 0.0, False
    q_f = float(_round_lots(raw_tgt, mode, float(qty_step)))
    if abs(q_f) <= _QTY_EPS:
        return 0.0, abs(cur_qty) <= _QTY_EPS
    cur, q_d = Decimal(str(float(cur_qty))), Decimal(str(q_f))
    if q_d == cur:
        return q_f, False
    min_q, min_n = Decimal(str(float(min_qty))), Decimal(str(float(min_notional)))
    px_m = Decimal(str(float(px))) * Decimal(str(float(mult)))
    _below = lambda q: abs(q) < min_q or (min_n > 0 and abs(q) * px_m < min_n)
    if cur != 0 and q_d * cur > 0:
        if abs(q_d) < abs(cur) and _below(q_d):
            return 0.0, False
        if _below(q_d - cur):
            return float(cur), True
    elif _below(q_d):
        return 0.0, True
    return q_f, False


def _resolve_venues_and_symbols(
    contracts: list[str], cmeta: dict[str, dict[str, Any]], default_venue: str | None = None
) -> tuple[list[str], dict[str, str], dict[str, InstrumentId], dict[InstrumentId, str]]:
    venue_by_cid: dict[str, str] = {}
    c2id: dict[str, InstrumentId] = {}
    for c in contracts:
        raw_v = cmeta.get(c, {}).get("venue") or (c.rsplit(".", 1)[1] if "." in c else None) or default_venue
        if not isinstance(raw_v, str) or not raw_v.strip():
            raise _ConfigError(f"Missing venue for contract {c!r}")
        vname = raw_v.strip()
        sym = c[: -(len(vname) + 1)] if c.endswith(f".{vname}") else c.replace(".", "_")
        if not sym:
            raise _ConfigError(f"Empty symbol for contract {c!r} on venue {vname!r}")
        iid = InstrumentId(Symbol(sym), Venue(vname))
        if iid in c2id.values():
            raise _ConfigError(f"Duplicate Nautilus InstrumentId {iid} for contract {c!r}")
        venue_by_cid[c], c2id[c] = vname, iid
    return sorted(set(venue_by_cid.values())), venue_by_cid, c2id, {iid: c for c, iid in c2id.items()}


def _build_instrument(
    cid: str, iid: InstrumentId, meta: dict[str, Any], fr: dict[str, Any], mr: dict[str, Any],
    mult: float, tick: float, prec: int, qty_step: float, min_qty: float, min_notional: float,
    size_prec: int, exp_ns: int, settle_ccy: Currency,
) -> tuple[Any, str]:
    kind, pnl_model = str(meta.get("instrument_kind") or "dated_futures").strip(), str(meta.get("pnl_model") or "linear").strip()
    asset_cls = str(meta.get("asset_class") or "").strip().lower()
    if pnl_model == "inverse" or kind in _UNSUPPORTED_KINDS:
        raise _ConfigError(f"Unsupported instrument_kind={kind!r} / pnl_model={pnl_model!r} for {cid!r}: fail-closed")
    m_rate = Decimal(str(mr["margin_rate"]))
    mm_rate = Decimal(str(mr.get("maintenance_margin_rate", mr["margin_rate"])))
    px_inc, mult_q = Price(tick, prec), Quantity.from_str(f"{mult:.6f}".rstrip("0").rstrip("."))
    step_q, min_q = _make_qty(qty_step, size_prec), _make_qty(min_qty, size_prec)
    min_not_m = Money(min_notional, settle_ccy) if min_notional > 0.0 else None
    is_crypto = asset_cls == "crypto" or size_prec > 0 or settle_ccy.code in _CRYPTO_QUOTE_CCYS
    kw = dict(multiplier=mult_q, lot_size=step_q, min_quantity=min_q, min_notional=min_not_m, margin_init=m_rate, margin_maint=mm_rate)
    if kind == "dated_futures":
        if is_crypto:
            base = _make_currency(_base_currency_code(cid, settle_ccy.code, fr.get("product_root")), crypto_hint=True)
            inst = CryptoFuture(iid, iid.symbol, base, settle_ccy, settle_ccy, False, 0, exp_ns, prec, size_prec, px_inc, step_q, 0, 0, **kw)
        else:
            inst = FuturesContract(iid, iid.symbol, ne.AssetClass.COMMODITY, settle_ccy, prec, px_inc, mult_q, step_q, str(fr["product_root"]), 0, exp_ns, 0, 0, margin_init=m_rate, margin_maint=mm_rate)
    elif kind == "spot":
        if asset_cls in _EQUITY_CLASSES or not is_crypto:
            if size_prec > 0:
                raise _ConfigError(f"Equity {cid!r} requires integer qty_step, got {qty_step!r}")
            inst = Equity(iid, iid.symbol, settle_ccy, prec, px_inc, step_q, 0, 0, min_quantity=min_q, margin_init=m_rate, margin_maint=mm_rate)
        else:
            base = _make_currency(_base_currency_code(cid, settle_ccy.code, fr.get("product_root")), crypto_hint=True)
            inst = CurrencyPair(iid, iid.symbol, base, settle_ccy, prec, size_prec, px_inc, step_q, 0, 0, **kw)
    elif kind == "linear_perp":
        base = _make_currency(_base_currency_code(cid, settle_ccy.code, fr.get("product_root")), crypto_hint=True)
        inst = CryptoPerpetual(iid, iid.symbol, base, settle_ccy, settle_ccy, False, prec, size_prec, px_inc, step_q, 0, 0, **kw)
    else:
        raise _ConfigError(f"Unsupported instrument_kind={kind!r} for {cid!r}: fail-closed")
    return inst, type(inst).__name__


def _build_l2_deltas(
    iid: InstrumentId, ts_ns: int, avail_ns: int, seq: int, bids: list[tuple[float, float]], asks: list[tuple[float, float]], prec: int, size_prec: int
) -> OrderBookDeltas:
    orders = [(ne.OrderSide.SELL, p, s) for p, s in sorted(asks) if s > 0.0] + [(ne.OrderSide.BUY, p, s) for p, s in sorted(bids, reverse=True) if s > 0.0]
    if not orders:
        return OrderBookDeltas(iid, [OrderBookDelta(iid, ne.BookAction.CLEAR, None, ne.RecordFlag.F_LAST, seq, ts_ns, avail_ns)])
    deltas = [OrderBookDelta.clear(iid, seq, ts_ns, avail_ns)]
    for i, (side, p, s) in enumerate(orders):
        deltas.append(OrderBookDelta(iid, ne.BookAction.ADD, BookOrder(side, Price(p, prec), _make_qty(s, size_prec), i + 1), ne.RecordFlag.F_LAST if i == len(orders) - 1 else 0, seq, ts_ns, avail_ns))
    return OrderBookDeltas(iid, deltas)


def _stream_l2_to_engine(
    engine: BacktestEngine, l2_path: Path, *, c2id: dict[str, InstrumentId],
    prec_by_c: dict[str, int], size_prec_by_c: dict[str, int], target_ts_by_c: dict[str, list[int]] | None,
    window_bounds: tuple[int, int] | None = None,
) -> int:
    """Stream orderbook_l2.parquet in bounded batches with PIT available_at_utc visibility and window bounds."""
    pf = pq.ParquetFile(l2_path)
    cols = set(pf.schema_arrow.names)
    seq_col = next((c for c in _L2_SEQ_COLS if c in cols), None)
    wide, long_fmt = {"bid_prices", "bid_sizes", "ask_prices", "ask_sizes"}.issubset(cols), {"side", "price", "size"}.issubset(cols)
    if not ({"instrument_id", "timestamp_utc"}.issubset(cols) and seq_col and (wide or long_fmt)):
        raise _ConfigError("orderbook_l2 missing required columns (instrument_id, timestamp_utc, sequence, and wide/long book levels)")
    has_avail = "available_at_utc" in cols
    read_cols = ["instrument_id", "timestamp_utc", seq_col] + (["available_at_utc"] if has_avail else []) + (["bid_prices", "bid_sizes", "ask_prices", "ask_sizes"] if wide else ["side", "price", "size"])
    seq_st: dict[str, list[Any]] = {}
    max_vis_seq: dict[str, int] = {}
    last_avail_ns: int | None = None
    win_stack: dict[str, list[tuple[int, tuple[int, int, int, list[tuple[float, float]], list[tuple[float, float]]]]]] = {c: [] for c in c2id}
    emitted, chunk, count = set(), [], 0

    def _emit(cid: str, snap: tuple[int, int, int, list[tuple[float, float]], list[tuple[float, float]]]) -> None:
        nonlocal count
        if (cid, snap[0], snap[1]) in emitted:
            return
        emitted.add((cid, snap[0], snap[1]))
        chunk.append(_build_l2_deltas(c2id[cid], snap[0], snap[1], snap[2], snap[3], snap[4], prec_by_c[cid], size_prec_by_c[cid]))
        count += 1
        if len(chunk) >= 512:
            chunk.sort(key=lambda d: (d.ts_init, d.ts_event, str(d.instrument_id)))
            engine.add_data(chunk); chunk.clear()

    def _on_snap(cid: str, ts_ns: int, avail_ns: int, seq: int, bids: list[tuple[float, float]], asks: list[tuple[float, float]]) -> None:
        nonlocal last_avail_ns
        if cid not in c2id:
            return
        if last_avail_ns is not None and avail_ns < last_avail_ns:
            raise _ConfigError(f"orderbook_l2 unsorted available_at_utc for {cid!r}: {avail_ns} < {last_avail_ns}")
        last_avail_ns = avail_ns
        if (st_seq := seq_st.get(cid)) is None:
            seq_st[cid] = [seq, seq, ts_ns, ts_ns, {}]
        else:
            lo_s, hi_s, lo_t, hi_t, ooo = st_seq
            if (lo_s <= seq <= hi_s) or (seq in ooo):
                raise _ConfigError(f"orderbook_l2 duplicate sequence for {cid!r}: ({ts_ns}, {seq})")
            if seq == hi_s + 1:
                succ = min((k for k in ooo if k > seq), default=None)
                if ts_ns <= hi_t or (succ is not None and ts_ns >= ooo[succ]):
                    raise _ConfigError(f"orderbook_l2 non-monotonic ts for {cid!r}: ({ts_ns}, {seq})")
                hi_s, hi_t = seq, ts_ns
                while (hi_s + 1) in ooo:
                    nxt_t = ooo.pop(hi_s + 1)
                    if nxt_t <= hi_t:
                        raise _ConfigError(f"orderbook_l2 non-monotonic ts for {cid!r}: ({nxt_t}, {hi_s + 1})")
                    hi_s, hi_t = hi_s + 1, nxt_t
            elif seq == lo_s - 1:
                pred = max((k for k in ooo if k < seq), default=None)
                if ts_ns >= lo_t or (pred is not None and ts_ns <= ooo[pred]):
                    raise _ConfigError(f"orderbook_l2 non-monotonic ts for {cid!r}: ({ts_ns}, {seq})")
                lo_s, lo_t = seq, ts_ns
                while (lo_s - 1) in ooo:
                    prv_t = ooo.pop(lo_s - 1)
                    if prv_t >= lo_t:
                        raise _ConfigError(f"orderbook_l2 non-monotonic ts for {cid!r}: ({prv_t}, {lo_s - 1})")
                    lo_s, lo_t = lo_s - 1, prv_t
            elif seq > hi_s + 1:
                pred = max((k for k in ooo if hi_s < k < seq), default=None)
                succ = min((k for k in ooo if k > seq), default=None)
                if ts_ns <= (hi_t if pred is None else ooo[pred]) or (succ is not None and ts_ns >= ooo[succ]):
                    raise _ConfigError(f"orderbook_l2 non-monotonic ts for {cid!r}: ({ts_ns}, {seq})")
                ooo[seq] = ts_ns
            else:
                pred = max((k for k in ooo if k < seq), default=None)
                succ = min((k for k in ooo if seq < k < lo_s), default=None)
                if ts_ns >= (lo_t if succ is None else ooo[succ]) or (pred is not None and ts_ns <= ooo[pred]):
                    raise _ConfigError(f"orderbook_l2 non-monotonic ts for {cid!r}: ({ts_ns}, {seq})")
                ooo[seq] = ts_ns
            st_seq[0], st_seq[1], st_seq[2], st_seq[3] = lo_s, hi_s, lo_t, hi_t
        if cid in max_vis_seq and seq < max_vis_seq[cid]:
            return
        max_vis_seq[cid] = seq
        snap = (ts_ns, avail_ns, seq, bids, asks)
        if target_ts_by_c is None:
            if window_bounds is not None and not (window_bounds[0] <= avail_ns <= window_bounds[1]):
                return
            _emit(cid, snap); return
        targets = target_ts_by_c.get(cid, ())
        k = bisect.bisect_left(targets, avail_ns)
        if k >= len(targets):
            return
        st = win_stack[cid]
        while st and st[-1][0] >= k:
            st.pop()
        st.append((k, snap))

    def _ts_list(col_arr: pa.Array) -> list[int]:
        if pa.types.is_timestamp(col_arr.type):
            vals = col_arr.cast(pa.timestamp("ns", tz="UTC")).cast(pa.int64()).to_pylist()
            if any(v is None for v in vals):
                raise _ConfigError("orderbook_l2 contains null timestamp")
            return [int(v) for v in vals]
        return [_ts_to_ns(v) for v in col_arr.to_pylist()]

    active: dict[str, tuple[int, int, int, list[tuple[float, float]], list[tuple[float, float]]]] = {}
    for batch in pf.iter_batches(batch_size=_L2_BATCH_ROWS, columns=read_cols):
        ts_vals = _ts_list(batch.column("timestamp_utc"))
        av_vals = [max(t, a) for t, a in zip(ts_vals, _ts_list(batch.column("available_at_utc")))] if has_avail else ts_vals
        c_col, s_col = batch.column("instrument_id").to_pylist(), batch.column(seq_col).to_pylist()
        if wide:
            for c_raw, t_ns, av_ns, sq, bp, bs, ap, ask_s in zip(c_col, ts_vals, av_vals, s_col, *(batch.column(k).to_pylist() for k in ("bid_prices", "bid_sizes", "ask_prices", "ask_sizes"))):
                if (cid := str(c_raw).strip()) not in c2id:
                    continue
                if sq is None or isinstance(sq, bool):
                    raise _ConfigError(f"orderbook_l2 invalid sequence {sq!r} for {cid!r}")
                _on_snap(cid, t_ns, av_ns, int(sq), [(_req_float(p, "l2.bid_price", positive=True), _req_float(s, "l2.bid_size")) for p, s in zip(bp or (), bs or ())], [(_req_float(p, "l2.ask_price", positive=True), _req_float(s, "l2.ask_size")) for p, s in zip(ap or (), ask_s or ())])
        else:
            for c_raw, t_ns, av_ns, sq, sd, px, sz in zip(c_col, ts_vals, av_vals, s_col, *(batch.column(k).to_pylist() for k in ("side", "price", "size"))):
                if (cid := str(c_raw).strip()) not in c2id:
                    continue
                if sq is None or isinstance(sq, bool) or (side_s := str(sd).strip().lower()) not in ("bid", "ask"):
                    raise _ConfigError(f"orderbook_l2 invalid row for {cid!r}")
                sq_i, lvl = int(sq), (_req_float(px, "l2.price", positive=True), _req_float(sz, "l2.size"))
                for old_c in sorted((k for k, v in active.items() if k != cid and (v[1], v[0], k) < (av_ns, t_ns, cid)), key=lambda k: (active[k][1], active[k][0], k)):
                    _on_snap(old_c, *active.pop(old_c))
                if (cur := active.get(cid)) is not None and cur[0] != t_ns:
                    _on_snap(cid, *cur); cur = None
                if cur is None:
                    active[cid] = cur = (t_ns, av_ns, sq_i, [], [])
                elif cur[2] != sq_i:
                    raise _ConfigError(f"orderbook_l2 conflicting sequence for {cid!r} at {t_ns}")
                else:
                    active[cid] = (cur[0], max(cur[1], av_ns), cur[2], cur[3], cur[4])
                    cur = active[cid]
                (cur[3] if side_s == "bid" else cur[4]).append(lvl)
    for cid, cur in sorted(active.items(), key=lambda kv: (kv[1][1], kv[1][0], kv[0])):
        _on_snap(cid, *cur)
    for cid, st_seq in seq_st.items():
        if st_seq[4]:
            raise _ConfigError(f"orderbook_l2 sequence gap for {cid!r}: unclosed {sorted(st_seq[4])} outside [{st_seq[0]}, {st_seq[1]}]")
    if target_ts_by_c is not None:
        for cid, st in sorted(win_stack.items()):
            for _, snap in st:
                _emit(cid, snap)
    if chunk:
        chunk.sort(key=lambda d: (d.ts_init, d.ts_event, str(d.instrument_id)))
        engine.add_data(chunk)
    return count


def _s_venue(s: Any, cid: str) -> str:
    return getattr(s, "_venue_by_cid", {}).get(cid, (getattr(s, "_venues", None) or ("_DEFAULT",))[0])


def _s_step(s: Any, cid: str) -> float:
    return float(s._ctx.get("qty_steps", {}).get(cid, s._ctx.get("lot_sizes", {}).get(cid, 1)))


def _s_prec(s: Any, cid: str) -> int:
    return int(s._ctx.get("size_precisions", {}).get(cid, _size_precision(_s_step(s, cid))))


def _s_fmt(s: Any, cid: str, q: float) -> int | float:
    return round(q) if (p := _s_prec(s, cid)) == 0 else round(float(q), p)


def _apply_slippage(raw_px: float, side_str: str, slippage_rate: float) -> float:
    """Step 2 of the unified 3-step slippage contract: raw_px -> recorded settlement price."""
    if slippage_rate == 0.0:
        return raw_px
    return raw_px * (1.0 + slippage_rate) if side_str == "BUY" else raw_px * (1.0 - slippage_rate)


def _calc_fee(
    rule: dict[str, Any], pos: float, today: float, signed: float, lots: float, px: float, mult: float
) -> tuple[float, float]:
    """Compute (pure_commission, close_today_lots) on settled price using CN futures offset split."""
    close_today = close_prev = 0.0
    open_lots = lots
    if pos != 0.0 and (pos * signed < 0.0):
        closing = min(abs(pos), lots)
        open_lots = lots - closing
        close_today = min(closing, abs(today) if (today * pos > 0.0) else 0.0)
        close_prev = closing - close_today
    w = open_lots * float(rule["fee_open"]) + close_prev * float(rule["fee_close"]) + close_today * float(rule["fee_close_today"])
    return (w if rule["fee_mode"] == "per_lot" else w * px * mult), close_today


class _RuleTableFeeModel(FeeModel):
    """Translates S3 fees.parquet rows into pure commission and 3-step slippage settlement."""

    def __init__(
        self,
        rules: dict[str, Any],
        mults: dict[str, float],
        id2c: dict[InstrumentId, str],
        state: dict[str, Any],
        on_fill_session: Any = None,
        slippage_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self._rules, self._mults, self._id2c, self._state = rules, mults, id2c, state
        self._on_fill_session, self._cur_sess = on_fill_session, None
        self._slippage_rate = slippage_rate
        self._exact_fills: dict[str, list[tuple[float, float, float, float]]] = {}
        self._override_px: dict[str, float] = {}
        self._zero_slip_oids: set[str] = set()

    def set_override_price(self, oid: str, px: float) -> None:
        self._override_px[oid] = float(px)
        self._zero_slip_oids.add(oid)

    def set_zero_slippage(self, oid: str) -> None:
        self._zero_slip_oids.add(oid)

    def clear_override_price(self, oid: str) -> None:
        self._override_px.pop(oid, None)
        self._zero_slip_oids.discard(oid)

    def consume_fill(self, oid: str) -> tuple[float, float, float, float]:
        q = self._exact_fills.get(oid)
        if not q:
            raise RuntimeError(f"missing exact fill record for order {oid!r}")
        return q.pop(0)

    def get_commission(self, order: Any, fill_qty: Quantity, fill_px: Price, instrument: Any) -> Money:
        oid = str(order.client_order_id)
        cid = self._id2c[instrument.id]
        if self._on_fill_session is not None and (sess := self._on_fill_session(cid)) is not None and sess != self._cur_sess:
            self._cur_sess = sess
            for entry in self._state.values():
                entry["today_pos"] = 0.0
        rule, lots = self._rules[cid], float(fill_qty.as_double())
        side_str = "BUY" if order.side == ne.OrderSide.BUY else "SELL"
        is_override = oid in self._override_px
        raw_px = self._override_px[oid] if is_override else float(fill_px.as_double())
        zero_slip = is_override or (oid in self._zero_slip_oids) or oid.startswith("EXPIRATION-")
        eff_slip = 0.0 if zero_slip else self._slippage_rate
        rec_px = _apply_slippage(raw_px, side_str, eff_slip)
        signed = lots if side_str == "BUY" else -lots
        st = self._state.setdefault(cid, {"pos": 0.0, "today_pos": 0.0})
        pos, today = st["pos"], st["today_pos"]
        comm, close_today = _calc_fee(rule, pos, today, signed, lots, rec_px, self._mults[cid])
        slip_memo = abs(rec_px - raw_px) * lots * self._mults[cid]
        self._exact_fills.setdefault(oid, []).append((comm, raw_px, rec_px, slip_memo))
        new_pos = pos + signed
        if pos == 0.0 or (pos * signed > 0.0):
            new_today = today + signed
        elif abs(signed) <= abs(pos):
            rem = max(0.0, abs(today) - close_today) if (today * pos > 0.0) else 0.0
            new_today = math.copysign(rem, today) if rem > 0.0 else 0.0
        else:
            new_today = new_pos
        st["pos"], st["today_pos"] = new_pos, new_today
        return Money(comm, instrument.quote_currency)


def _resolve_fill_settlement(
    fee_model: _RuleTableFeeModel | None,
    oid: str,
    raw_px: float,
    side_str: str,
    qty: float,
    mult: float,
    commission_fallback: float,
    slippage_rate: float,
    *,
    zero_slippage: bool = False,
) -> tuple[float, float, float, float]:
    """Return (pure_fee, raw_px, recorded_px, slip_memo) consistently across both fill paths."""
    if fee_model is not None:
        return fee_model.consume_fill(oid)
    eff_slip = 0.0 if zero_slippage else slippage_rate
    rec_px = _apply_slippage(raw_px, side_str, eff_slip)
    return commission_fallback, raw_px, rec_px, abs(rec_px - raw_px) * qty * mult


class _SignalTargetConfig(StrategyConfig, frozen=True):
    lot_rounding: str = "floor"
    initial_capital: float = 1_000_000.0
    leverage: float = 1.0
    target_weight_basis: str = "notional"
    insufficient_margin_policy: str = "clip"
    liquidation_policy: str = "liquidate"
    missing_execution_bar_policy: str = "raise"
    roll_close_fallback_policy: str = "raise"
    slippage_rate: float = 0.0


class _SignalTargetStrategy(Strategy):
    """Causal open-price target-weight execution strategy with margin precheck and liquidation."""

    def __init__(self, config: _SignalTargetConfig, ctx: dict[str, Any]) -> None:
        super().__init__(config)
        self._ctx, self._pos, self._last_close, self._avg_cost = ctx, {}, {}, {}
        self._venues: list[str] = list(ctx.get("venues") or ("_DEFAULT",))
        self._venue_by_cid: dict[str, str] = dict(ctx.get("venue_by_cid") or {c: self._venues[0] for c in ctx.get("c2id", {})})
        self._venue_init: dict[str, float] = dict(ctx.get("venue_capitals") or {self._venues[0]: float(config.initial_capital)})
        self._venue_cash_pnl: dict[str, float] = {v: 0.0 for v in self._venues}
        self._venue_fees: dict[str, float] = {v: 0.0 for v in self._venues}
        self._cash_pnl, self._total_fees, self._cur_sess = 0.0, 0.0, None
        self._l2_fill_buf: dict[str, list[tuple[Any, ...]]] = {}
        self._batch_ts: int | None = None
        self._batch_opens: dict[str, float] = {}
        self._close_ts: int | None = None
        self._batch_closes: dict[str, float] = {}
        self._pending_meta: dict[str, tuple[str | None, str | None, int, str, str | None]] = {}
        self._order_remaining: dict[str, float] = {}
        self._settled_oids: set[str] = set()
        self._pending_wave: tuple[int, dict[str, float], list[dict[str, Any]], set[str]] | None = None
        self._pending_liq_info: dict[str, dict[str, Any]] = {}
        self._staged_liq_info: dict[str, Any] | None = None
        self._pending_roll_info: dict[str, dict[str, Any]] = {}
        self._staged_roll_info: dict[str, Any] | None = None
        self._wave_require_flat: set[str] = set()
        self._handled_sig_ts: set[int] = set()
        self._pending_liquidations: set[str] = set()
        self._liq_attempted_bars: set[tuple[str, int]] = set()
        self.fills: list[dict[str, Any]] = []
        self.fill_sessions: dict[str, str] = {}
        self.fill_slippages: dict[str, float] = {}
        self.rejected_orders: list[dict[str, Any]] = []
        self.margin_clipped_events: list[dict[str, Any]] = []
        self.liquidation_events: list[dict[str, Any]] = []
        self.missing_execution_bar_count: int = 0
        self.missing_execution_bar_events: list[dict[str, Any]] = []
        self.roll_close_fallback_count: int = 0
        self.fallback_fill_ids: set[str] = set()
        self.pending_rolls: list[dict[str, Any]] = []
        self.open_deferred_rolls: set[str] = set()
        self.lot_floored_to_zero_events: int = 0
        self.runtime_error: str | None = None
        self.window_close_settlements_ignored = 0

    def on_start(self) -> None:
        for bt in self._ctx["bar_types"].values():
            self.subscribe_bars(bt)
        for iid in self._ctx["id2c"]:
            self.subscribe_trade_ticks(iid)
            if self._ctx.get("l2_enabled"):
                self.subscribe_order_book_deltas(iid, ne.BookType.L2_MBP)
        for s_ts in sorted(self._ctx["signals"]):
            if s_ts not in self._ctx["open_counts"] and s_ts not in self._ctx.get("close_counts", ()) and s_ts > int(self.clock.timestamp_ns()):
                self.clock.set_time_alert_ns(
                    f"sig-{s_ts}", s_ts, callback=lambda _ev, t=s_ts: self._rebalance(t, {}, set()),
                )

    def _drain_due_signals(self, up_to_ts: int, *, inclusive: bool = False) -> None:
        for s_ts in sorted(self._ctx.get("signals", ())):
            if s_ts not in self._ctx["open_counts"] and s_ts not in self._handled_sig_ts and (s_ts <= up_to_ts if inclusive else s_ts < up_to_ts):
                self._rebalance(s_ts, {}, set())

    def on_stop(self) -> None:
        for s_ts in sorted(self._ctx["signals"]):
            if s_ts not in self._ctx["open_counts"] and s_ts not in self._handled_sig_ts:
                self._rebalance(s_ts, {}, set())

    def _venue_mtm_equity(self, venue: str, px_map: dict[str, float]) -> float:
        mults = self._ctx["multipliers"]
        unreal = sum(
            q * (px_map.get(c, self._last_close.get(c, self._avg_cost.get(c, 0.0))) - self._avg_cost.get(c, 0.0)) * mults[c]
            for c, q in self._pos.items() if abs(q) > _QTY_EPS and _s_venue(self, c) == venue
        )
        return self._venue_init[venue] + self._venue_cash_pnl[venue] + unreal - self._venue_fees[venue]

    def _mtm_equity(self, px_map: dict[str, float]) -> float:
        return sum(self._venue_mtm_equity(v, px_map) for v in self._venues)

    def _check_limit(self, cid: str, limit_ts_ns: int, event_ts_ns: int, is_buy: bool, px: float, *, sess: str | None = None) -> bool:
        if not self._ctx.get("price_limits_enabled", True):
            return True
        lim = self._ctx["price_limits"].get((cid, limit_ts_ns))
        if lim is None and sess is not None:
            lim = self._ctx.get("session_price_limits", {}).get((cid, sess))
        upper, lower = lim if lim is not None else (None, None)
        limit_px = upper if is_buy else lower
        if limit_px is None or (px >= limit_px if is_buy else px <= limit_px):
            self.rejected_orders.append(dict(
                contract_id=cid, timestamp_ns=event_ts_ns, side="BUY" if is_buy else "SELL",
                open_price=px, limit_price=limit_px, reason="price_limit",
            ))
            return False
        return True

    def _submit_market(
        self, cid: str, delta: float, ts_ns: int, sess: str,
        leg_id: str | None = None, sg_id: str | None = None, liq_kind: str | None = None,
    ) -> str:
        if abs(delta) > _OPEN_TICK_QTY:
            self.runtime_error = f"Order qty {abs(delta)} exceeds _OPEN_TICK_QTY ({_OPEN_TICK_QTY}) for {cid!r}"
            raise RuntimeError(self.runtime_error)
        side = ne.OrderSide.BUY if delta > 0 else ne.OrderSide.SELL
        order = self.order_factory.market(self._ctx["c2id"][cid], side, _make_qty(abs(delta), _s_prec(self, cid)), ne.TimeInForce.IOC)
        oid = str(order.client_order_id)
        self._pending_meta[oid] = (leg_id, sg_id, ts_ns, sess, liq_kind)
        self._order_remaining[oid] = float(abs(delta))
        if liq_kind is not None and (fm := self._ctx.get("fee_model")) is not None:
            fm.set_zero_slippage(oid)
        if (staged := getattr(self, "_staged_liq_info", None)) is not None:
            self._staged_liq_info = None
            self._pending_liq_info[oid] = staged
        if (rstaged := getattr(self, "_staged_roll_info", None)) is not None:
            self._staged_roll_info = None
            self._pending_roll_info[oid] = rstaged
            if (fb_px := rstaged.get("fallback_px")) is not None and (fm := self._ctx.get("fee_model")) is not None:
                fm.set_override_price(oid, fb_px)
        submitted = False
        try:
            self.submit_order(order)
            submitted = True
        finally:
            if not submitted and (fm := self._ctx.get("fee_model")) is not None:
                fm.clear_override_price(oid)
        return oid

    def _add_cost_rate(self, cid: str, px: float, mult: float, *, is_buy: bool = True) -> float:
        r = self._ctx["fee_rules"][cid]
        slip = float(self.config.slippage_rate)
        if r["fee_mode"] == "per_lot":
            comm_rate = float(r["fee_open"]) / (px * mult)
        else:
            rec_px = _apply_slippage(px, "BUY" if is_buy else "SELL", slip)
            comm_rate = float(r["fee_open"]) * (rec_px / px)
        return comm_rate + slip

    def _sync_session(self, sess: str | None) -> None:
        if sess is not None and sess != self._cur_sess:
            self._cur_sess = sess
            for st in self._ctx["offset_state"].values():
                st["today_pos"] = 0.0

    def on_bar(self, bar: Bar) -> None:
        cid = self._ctx["id2c"][bar.bar_type.instrument_id]
        self._last_close[cid] = self._ctx["raw_close"].get((cid, int(bar.ts_event)), float(bar.close.as_double()))

    def _retry_deferred_liquidations(self, ts_ns: int, opens: dict[str, float]) -> set[str]:
        attempted: set[str] = set()
        for c_id in sorted(list(self._pending_liquidations)):
            cur_q = self._pos.get(c_id, 0.0)
            if abs(cur_q) <= _QTY_EPS:
                self._pending_liquidations.discard(c_id)
                continue
            if c_id not in opens:
                continue
            attempted.add(c_id)
            if (end_ns := self._ctx["bar_end_by_start"].get((c_id, ts_ns))) is not None:
                self._liq_attempted_bars.add((c_id, end_ns))
            px, cur_lots = opens[c_id], _s_fmt(self, c_id, cur_q)
            if self._check_limit(c_id, ts_ns, ts_ns, cur_q < 0.0, px):
                # Keep c_id in _pending_liquidations until on_order_filled confirms flat.
                eq_before = self._venue_mtm_equity(_s_venue(self, c_id), opens) if hasattr(self, "_venue_mtm_equity") else self._mtm_equity(opens)
                ev: dict[str, Any] = dict(
                    timestamp_ns=ts_ns, equity_before_action=float(eq_before),
                    maintenance_margin_required=None, action="liquidate", status="pending",
                    blocked_instruments=[], positions={c_id: {"lots": cur_lots, "mark_price": float(px)}},
                    filled_lots={}, remaining_lots={c_id: cur_lots},
                )
                self.liquidation_events.append(ev)
                if hasattr(self, "_pending_liq_info"):
                    self._staged_liq_info = {"event": ev, "cids": (c_id,), "final_status": "deferred_executed"}
                try:
                    self._submit_market(c_id, -cur_lots, ts_ns, self._ctx["bar_sess"][(c_id, ts_ns)], None, None, "deferred_executed")
                finally:
                    if hasattr(self, "_staged_liq_info"):
                        self._staged_liq_info = None
        return attempted

    def _apply_margin_precheck(self, ts_ns: int, increases: list[dict[str, Any]], used_margin: float, equity: float) -> None:
        def _totals(items: list[dict[str, Any]]) -> tuple[float, float]:
            add_m = add_c = 0.0
            for it in items:
                if (added := abs(it["tgt_lots"]) - abs(it["cur_lots"])) > 0:
                    unit_n = it["px"] * it["mult"]
                    add_m += float(added) * unit_n * it["mr"]
                    add_c += float(added) * unit_n * it["fee_rate"]
            return add_m, add_c

        add_m, add_c = _totals(increases)
        total_req, avail_eq = used_margin + add_m, equity - add_c
        if total_req <= avail_eq + 1e-9:
            return
        if self.config.insufficient_margin_policy == "raise":
            cids = ",".join(it["cid"] for it in increases)
            self.runtime_error = f"Insufficient margin for [{cids}] at {ts_ns}: required={total_req:.2f}, available_after_costs={avail_eq:.2f}"
            raise RuntimeError(self.runtime_error)
        req_before = {it["cid"]: _s_fmt(self, it["cid"], it["tgt_lots"]) for it in increases}
        scale = max(0.0, equity - used_margin) / max(add_m + add_c, 1e-12)
        for it in increases:
            sign, cur_abs, step = (1.0 if it["tgt_lots"] >= 0 else -1.0), abs(it["cur_lots"]), float(it.get("qty_step", it.get("lot_size", 1)))
            scaled = float(Decimal(max(0, math.floor(((abs(it["tgt_lots"]) - cur_abs) * scale) / step + 1e-12))) * Decimal(str(step)))
            it["tgt_lots"] = sign * (cur_abs + scaled)
        while True:
            add_m, add_c = _totals(increases)
            if used_margin + add_m <= (equity - add_c) + 1e-9:
                break
            reducible = [it for it in increases if abs(it["tgt_lots"]) - abs(it["cur_lots"]) >= float(it.get("qty_step", it.get("lot_size", 1))) - _QTY_EPS]
            if not reducible:
                for it in increases:
                    it["tgt_lots"] = it["cur_lots"]
                break
            v = max(reducible, key=lambda it: it["px"] * it["mult"] * it["mr"] * float(it.get("qty_step", it.get("lot_size", 1))))
            step_d = Decimal(str(float(v.get("qty_step", v.get("lot_size", 1)))))
            v["tgt_lots"] = (1.0 if v["tgt_lots"] >= 0 else -1.0) * max(abs(v["cur_lots"]), float(Decimal(str(abs(v["tgt_lots"]))) - step_d))
        self.margin_clipped_events.append(dict(
            timestamp_ns=ts_ns, required_margin=float(total_req), available_after_costs=float(avail_eq),
            requested_lots=req_before, clipped_lots={it["cid"]: _s_fmt(self, it["cid"], it["tgt_lots"]) for it in increases},
        ))

    def _refresh_liq_event(self, ev: dict[str, Any], cids: tuple[str, ...], final_status: str, *, terminal: bool = False) -> None:
        still_open = [c for c in cids if abs(self._pos.get(c, 0.0)) > _QTY_EPS]
        has_fill = any(v > 0 for v in ev["filled_lots"].values())
        has_blocked = bool(ev.get("blocked_instruments"))
        if not still_open and not has_blocked:
            ev["status"] = final_status
            ev["equity_after_action"] = float(self._mtm_equity({}))
        elif has_fill:
            ev["status"] = "partial_deferred" if has_blocked else "partial"
        elif terminal:
            ev["status"] = "deferred"

    def _settle_oid(self, oid: str) -> None:
        self._settled_oids.add(oid)
        if self._pending_wave is not None:
            self._pending_wave[3].discard(oid)
            if not self._pending_wave[3]:
                self._flush_pending_increases()

    def _product_root(self, cid: str) -> str | None:
        return (self._ctx.get("fee_rules") or {}).get(cid, {}).get("product_root")

    def _has_same_root_entry(self, cid: str, ts_sigs: dict[str, tuple[float, str | None, str | None]]) -> bool:
        v_cid, root = _s_venue(self, cid), self._product_root(cid)
        return any(
            other != cid and _s_venue(self, other) == v_cid and abs(w) > 1e-12
            and (root is None or self._product_root(other) in (None, root))
            for other, (w, _, _) in ts_sigs.items()
        )

    def _is_explicit_roll_exit(self, cid: str, is_zero_target: bool, cur_lots: int, ts_sigs: dict[str, tuple[float, str | None, str | None]]) -> bool:
        return abs(cur_lots) > _QTY_EPS and is_zero_target and self._has_same_root_entry(cid, ts_sigs)

    def _filter_blocked_roots(self, increases: list[dict[str, Any]], blocked_cids: set[str]) -> list[dict[str, Any]]:
        if not blocked_cids:
            return increases
        blocked_all_v = {_s_venue(self, c) for c in blocked_cids if self._product_root(c) is None}
        blocked_vr = {(_s_venue(self, c), self._product_root(c)) for c in blocked_cids if self._product_root(c) is not None}
        return [
            it for it in increases
            if _s_venue(self, it["cid"]) not in blocked_all_v
            and (_s_venue(self, it["cid"]), self._product_root(it["cid"])) not in blocked_vr
        ]

    def _flush_pending_increases(self) -> None:
        if self._pending_wave is None:
            return
        ts_ns, opens, increases, _ = self._pending_wave
        req_flat = getattr(self, "_wave_require_flat", set())
        self._pending_wave = None
        if hasattr(self, "_wave_require_flat"):
            self._wave_require_flat = set()
        still_open = {c for c in req_flat if abs(self._pos.get(c, 0.0)) > _QTY_EPS}
        if still_open:
            increases = self._filter_blocked_roots(increases, still_open)
        valid = [it for it in increases if not (it.get("is_reverse") and abs(self._pos.get(it["cid"], 0.0)) > _QTY_EPS)]
        if not valid:
            return
        mults, mrs = self._ctx["multipliers"], self._ctx["margin_rates"]
        by_venue: dict[str, list[dict[str, Any]]] = {}
        for it in valid:
            by_venue.setdefault(_s_venue(self, it["cid"]), []).append(it)
        for v_name, v_items in sorted(by_venue.items()):
            used_margin = sum(
                abs(q) * opens.get(c, self._last_close.get(c, self._avg_cost.get(c, 0.0))) * mults[c] * mrs[c]
                for c, q in self._pos.items() if abs(q) > _QTY_EPS and _s_venue(self, c) == v_name
            )
            equity = self._venue_mtm_equity(v_name, opens) if hasattr(self, "_venue_mtm_equity") else self._mtm_equity(opens)
            self._apply_margin_precheck(ts_ns, v_items, used_margin, equity)
            for it in v_items:
                if abs(delta := float(it["tgt_lots"]) - float(it["orig_cur"])) > _QTY_EPS:
                    self._submit_market(it["cid"], delta, ts_ns, it["sess"], it["leg_id"], it["sg_id"])

    def _handle_close_tick(self, tick: TradeTick) -> None:
        cid, end_ns, px = self._ctx["id2c"][tick.instrument_id], int(tick.ts_event), float(tick.price.as_double())
        if hasattr(self, "_drain_due_signals"):
            self._drain_due_signals(end_ns, inclusive=False)
        self._sync_session(self._ctx["close_sess"].get((cid, end_ns)))
        if end_ns != self._close_ts:
            self._close_ts, self._batch_closes, self._pending_wave = end_ns, {}, None
        self._batch_closes[cid] = px
        if len(self._batch_closes) < self._ctx["close_counts"].get(end_ns, 1):
            return
        closes = dict(self._batch_closes)
        self._last_close.update(closes)
        self._check_close_liquidation(end_ns, closes)
        if hasattr(self, "_drain_due_signals"):
            self._drain_due_signals(end_ns, inclusive=True)

    def _check_close_liquidation(self, end_ns: int, closes: dict[str, float]) -> None:
        mults, mm_rates, pol = self._ctx["multipliers"], self._ctx["maintenance_margin_rates"], self.config.liquidation_policy
        for v_name in self._venues:
            v_pos = {c: q for c, q in self._pos.items() if abs(q) > _QTY_EPS and _s_venue(self, c) == v_name}
            if not v_pos:
                continue
            equity = self._venue_mtm_equity(v_name, closes)
            maint_req = sum(abs(q) * closes.get(c, self._last_close.get(c, self._avg_cost.get(c, 0.0))) * mults[c] * mm_rates[c] for c, q in v_pos.items())
            if equity >= maint_req:
                continue
            pos_snap = {c: {"lots": _s_fmt(self, c, q), "mark_price": float(closes.get(c, self._last_close.get(c, self._avg_cost.get(c, 0.0))))} for c, q in sorted(v_pos.items())}
            if pol == "raise":
                self.runtime_error = f"Maintenance margin breached on {v_name} for [{','.join(pos_snap)}] at {end_ns}: equity={equity:.2f} < maintenance_required={maint_req:.2f}"
                raise RuntimeError(self.runtime_error)
            event: dict[str, Any] = dict(venue=v_name, timestamp_ns=end_ns, equity_before_action=float(equity), maintenance_margin_required=float(maint_req), action=pol, status=pol, blocked_instruments=[], positions=pos_snap, filled_lots={}, remaining_lots={c: pos_snap[c]["lots"] for c in pos_snap})
            if pol == "record":
                self.liquidation_events.append(event)
                continue
            blocked, submitted = [], []
            for c_id in sorted(pos_snap):
                if (c_id, end_ns) in self._liq_attempted_bars:
                    continue
                cur_q, c_px, start_ns = v_pos[c_id], closes.get(c_id), self._ctx["bar_start_by_end"].get((c_id, end_ns))
                self._pending_liquidations.add(c_id)
                if c_px is None or start_ns is None or not self._check_limit(c_id, start_ns, end_ns, cur_q < 0.0, c_px):
                    blocked.append(c_id)
                else:
                    submitted.append((c_id, cur_q))
            if not blocked and not submitted:
                continue
            event["blocked_instruments"], event["status"] = blocked, ("pending" if submitted else "deferred")
            self.liquidation_events.append(event)
            target_cids = tuple(c_id for c_id, _ in submitted)
            for c_id, cur_q in submitted:
                self._staged_liq_info = {"event": event, "cids": target_cids, "final_status": "liquidated"}
                try:
                    self._submit_market(c_id, -cur_q, end_ns, self._ctx["close_sess"][(c_id, end_ns)], None, None, "liquidated")
                finally:
                    self._staged_liq_info = None

    def _target_lots_for(
        self, cid: str, tw: float, px: float, equity: float, *, cur_qty: float = 0.0, count_floored: bool = False
    ) -> float:
        mult, mr = self._ctx["multipliers"][cid], self._ctx["margin_rates"][cid]
        tn = (tw * equity / mr if self.config.target_weight_basis == "margin" else tw * equity) * self.config.leverage
        raw_lots = 0.0 if abs(tn) <= 1e-12 else tn / (px * mult)
        step = _s_step(self, cid)
        qty, floored = _quantize_target_qty(
            raw_lots, cur_qty=cur_qty, qty_step=step, min_qty=float(self._ctx.get("min_qtys", {}).get(cid, step)),
            min_notional=float(self._ctx.get("min_notionals", {}).get(cid, 0.0)), px=px, mult=mult, mode=self.config.lot_rounding,
        )
        if count_floored and floored and abs(tn) > 1e-12:
            self.lot_floored_to_zero_events += 1
        return qty

    def _resolve_sess(self, cid: str, ts_ns: int) -> str:
        if (sess := self._ctx["bar_sess"].get((cid, ts_ns))) is not None:
            return sess
        if (sess := self._ctx.get("ts_sess", {}).get(ts_ns)) is not None:
            return sess
        raise RuntimeError(f"Missing session mapping for {cid!r} at {ts_ns}")

    def _handle_missing_open(
        self, c_id: str, ts_ns: int, sess: str, tw: float, cur_lots: int, in_sigs: bool,
        ts_sigs: dict[str, tuple[float, str | None, str | None]], equity: float,
        pending_reduce_oids: set[str], blocked_roll_cids: set[str], require_flat_cids: set[str],
    ) -> None:
        is_roll_exit = (not in_sigs) or self._is_explicit_roll_exit(c_id, abs(tw) <= 1e-12, cur_lots, ts_sigs)
        if is_roll_exit:
            if cur_lots == 0:
                return
            if self.config.roll_close_fallback_policy == "raise":
                self.runtime_error = (
                    f"Missing physical roll exit open bar for {c_id!r} at {ts_ns} "
                    f"(held={cur_lots}, policy='raise')"
                )
                raise RuntimeError(self.runtime_error)
            fallback_px = self._last_close.get(c_id)
            if fallback_px is None or not math.isfinite(fallback_px) or fallback_px <= 0.0:
                self.runtime_error = f"Missing valid last_close for roll exit {c_id!r} at {ts_ns}"
                raise RuntimeError(self.runtime_error)
            has_limit = self._ctx.get("price_limits_enabled", True) and (
                (c_id, ts_ns) in self._ctx["price_limits"]
                or (c_id, sess) in self._ctx.get("session_price_limits", {})
            )
            to_contracts = sorted(k for k in ts_sigs if k != c_id)
            if has_limit and not self._check_limit(c_id, ts_ns, ts_ns, cur_lots < 0, fallback_px, sess=sess):
                blocked_roll_cids.add(c_id)
                self.open_deferred_rolls.add(c_id)
                self.pending_rolls.append(dict(
                    from_contract=c_id, to_contracts=to_contracts, timestamp_ns=ts_ns, session_id=sess,
                    closed_lots=cur_lots, close_price=float(fallback_px), close_price_fallback=True,
                    status="deferred", reason="price_limit",
                ))
                return
            self.roll_close_fallback_count += 1
            ev: dict[str, Any] = dict(
                from_contract=c_id, to_contracts=to_contracts, timestamp_ns=ts_ns, session_id=sess,
                closed_lots=cur_lots, close_price=float(fallback_px), close_price_fallback=True, status="pending",
            )
            self.pending_rolls.append(ev)
            self._staged_roll_info = {"event": ev, "cid": c_id, "fallback_px": float(fallback_px)}
            try:
                oid = self._submit_market(c_id, -cur_lots, ts_ns, sess)
            finally:
                self._staged_roll_info = None
            require_flat_cids.add(c_id)
            if oid not in self._settled_oids:
                pending_reduce_oids.add(oid)
                self.open_deferred_rolls.add(c_id)
            elif abs(self._pos.get(c_id, 0.0)) > _QTY_EPS:
                blocked_roll_cids.add(c_id)
                self.open_deferred_rolls.add(c_id)
            return
        if abs(tw) <= 1e-12:
            if cur_lots == 0:
                return
        elif cur_lots != 0:
            ref_px = self._last_close.get(c_id, self._avg_cost.get(c_id, 0.0))
            if ref_px > 0.0 and self._target_lots_for(c_id, tw, ref_px, equity) == cur_lots:
                return
        self.missing_execution_bar_count += 1
        self.missing_execution_bar_events.append(dict(
            contract_id=c_id, timestamp_ns=ts_ns, session_id=sess,
            reason="missing_open_bar", target_weight=float(tw), held_lots=cur_lots,
        ))
        if self.config.missing_execution_bar_policy == "raise":
            self.runtime_error = (
                f"Missing physical execution open bar for {c_id!r} at {ts_ns} "
                f"(target_weight={tw}, held={cur_lots}, policy='raise')"
            )
            raise RuntimeError(self.runtime_error)

    def _rebalance(self, ts_ns: int, opens: dict[str, float], liq_attempted: set[str]) -> None:
        if ts_ns in self._handled_sig_ts:
            return
        if (ts_sigs := self._ctx["signals"].get(ts_ns)) is None:
            return
        venue_equities = {v: self._venue_mtm_equity(v, opens) for v in self._venues}
        if not any(eq > 0.0 for eq in venue_equities.values()):
            return
        self._handled_sig_ts.add(ts_ns)
        mults, mrs, eol_dates = self._ctx["multipliers"], self._ctx["margin_rates"], self._ctx.get("eol_dates", {})
        held_cids = {c for c, q in self._pos.items() if abs(q) > _QTY_EPS}
        pending_reduce_oids: set[str] = set()
        blocked_roll_cids: set[str] = set()
        require_flat_cids: set[str] = set()
        liq_gating_cids: set[str] = set()
        increases: list[dict[str, Any]] = []
        for c_id in sorted(set(opens) | set(ts_sigs) | held_cids):
            if c_id in self._pending_liquidations or c_id in liq_attempted:
                inflight = {
                    oid for oid, info in self._pending_liq_info.items()
                    if oid not in self._settled_oids and c_id in info["cids"]
                }
                if abs(self._pos.get(c_id, 0.0)) > _QTY_EPS or inflight:
                    if inflight:
                        pending_reduce_oids.update(inflight)
                        require_flat_cids.add(c_id)
                    else:
                        blocked_roll_cids.add(c_id)
                    liq_gating_cids.add(c_id)
                continue
            in_sigs = c_id in ts_sigs
            if in_sigs:
                tw, leg_id, sg_id = ts_sigs[c_id]
            elif c_id in held_cids:
                tw, leg_id, sg_id = 0.0, None, None
            else:
                continue
            cur_lots = _s_fmt(self, c_id, self._pos.get(c_id, 0.0))
            sess, v_eq = self._resolve_sess(c_id, ts_ns), venue_equities[_s_venue(self, c_id)]
            if (eol := eol_dates.get(c_id)) is not None and sess > eol:
                if abs(tw) > 1e-12 and abs(cur_lots) <= _QTY_EPS:
                    self.rejected_orders.append(dict(contract_id=c_id, timestamp_ns=ts_ns, side="BUY" if tw > 0 else "SELL", reason="delisted"))
                continue
            if c_id not in opens:
                self._sync_session(sess)
                self._handle_missing_open(
                    c_id, ts_ns, sess, tw, cur_lots, in_sigs, ts_sigs, v_eq,
                    pending_reduce_oids, blocked_roll_cids, require_flat_cids,
                )
                continue
            px, mult = opens[c_id], mults[c_id]
            if px <= 0.0 or mult <= 0.0 or (v_eq <= 0.0 and abs(cur_lots) <= _QTY_EPS):
                continue
            tgt_lots = 0.0 if v_eq <= 0.0 else self._target_lots_for(c_id, tw, px, v_eq, cur_qty=cur_lots, count_floored=True)
            if abs(tgt_lots - cur_lots) <= _QTY_EPS:
                continue
            inc = dict(cid=c_id, cur_lots=cur_lots, tgt_lots=tgt_lots, orig_cur=cur_lots, px=px, mult=mult,
                       qty_step=_s_step(self, c_id), mr=mrs[c_id],
                       fee_rate=self._add_cost_rate(c_id, px, mult, is_buy=(tgt_lots - cur_lots > 0)),
                       leg_id=leg_id, sg_id=sg_id, sess=sess)
            if abs(cur_lots) > _QTY_EPS and (tgt_lots * cur_lots < 0 or abs(tgt_lots) < abs(cur_lots)):
                is_roll_exit = (not in_sigs) or self._is_explicit_roll_exit(c_id, abs(tgt_lots) <= _QTY_EPS, cur_lots, ts_sigs)
                to_contracts = sorted(k for k in ts_sigs if k != c_id)
                if not self._check_limit(c_id, ts_ns, ts_ns, cur_lots < 0, px, sess=sess):
                    if is_roll_exit:
                        blocked_roll_cids.add(c_id)
                        self.open_deferred_rolls.add(c_id)
                        self.pending_rolls.append(dict(
                            from_contract=c_id, to_contracts=to_contracts, timestamp_ns=ts_ns, session_id=sess,
                            closed_lots=cur_lots, close_price=float(px), close_price_fallback=False,
                            status="deferred", reason="price_limit",
                        ))
                    continue
                is_rev = tgt_lots * cur_lots < 0
                if is_roll_exit:
                    ev = dict(
                        from_contract=c_id, to_contracts=to_contracts, timestamp_ns=ts_ns, session_id=sess,
                        closed_lots=cur_lots, close_price=float(px), close_price_fallback=False, status="pending",
                    )
                    self._staged_roll_info = {"event": ev, "cid": c_id}
                try:
                    oid = self._submit_market(c_id, -cur_lots if is_rev else tgt_lots - cur_lots, ts_ns, sess, leg_id, sg_id)
                finally:
                    self._staged_roll_info = None
                if is_roll_exit:
                    require_flat_cids.add(c_id)
                    if oid in self._settled_oids and abs(self._pos.get(c_id, 0.0)) > _QTY_EPS:
                        blocked_roll_cids.add(c_id)
                        self.open_deferred_rolls.add(c_id)
                        ev["status"] = "deferred"
                        self.pending_rolls.append(ev)
                    elif oid not in self._settled_oids:
                        self.open_deferred_rolls.add(c_id)
                        self.pending_rolls.append(ev)
                if oid not in self._settled_oids:
                    pending_reduce_oids.add(oid)
                if is_rev and self._check_limit(c_id, ts_ns, ts_ns, tgt_lots > 0, px, sess=sess):
                    increases.append({**inc, "cur_lots": 0, "orig_cur": 0, "is_reverse": True})
                continue
            if self._check_limit(c_id, ts_ns, ts_ns, tgt_lots - cur_lots > 0, px, sess=sess):
                increases.append(inc)
        if liq_gating_cids and increases:
            inc_vr = {(_s_venue(self, it["cid"]), self._product_root(it["cid"])) for it in increases}
            inc_v = {v for v, _ in inc_vr}
            for c_id in liq_gating_cids:
                vc, r = _s_venue(self, c_id), self._product_root(c_id)
                if (r is None and vc in inc_v) or (vc, r) in inc_vr:
                    self.open_deferred_rolls.add(c_id)
        increases = self._filter_blocked_roots(increases, blocked_roll_cids)
        if increases:
            self._pending_wave = (ts_ns, opens, increases, pending_reduce_oids)
            self._wave_require_flat = set(require_flat_cids)
            if not pending_reduce_oids:
                self._flush_pending_increases()

    def on_trade_tick(self, tick: TradeTick) -> None:
        if str(tick.trade_id).startswith("c-"):
            self._handle_close_tick(tick)
            return
        cid, ts_ns, open_px = self._ctx["id2c"][tick.instrument_id], int(tick.ts_event), float(tick.price.as_double())
        self._drain_due_signals(ts_ns, inclusive=False)
        self._sync_session(self._ctx["bar_sess"].get((cid, ts_ns)))
        if ts_ns != self._batch_ts:
            self._batch_ts, self._batch_opens, self._pending_wave = ts_ns, {}, None
        self._batch_opens[cid] = open_px
        if len(self._batch_opens) < self._ctx["open_counts"].get(ts_ns, 1):
            return
        opens = dict(self._batch_opens)
        liq_attempted = self._retry_deferred_liquidations(ts_ns, opens)
        self._rebalance(ts_ns, opens, liq_attempted)

    def on_order_filled(self, event: OrderFilled) -> None:
        oid, cid = str(event.client_order_id), self._ctx["id2c"][event.instrument_id]
        is_real_expiry = False
        if oid not in self._pending_meta:
            fb_ns = self._ctx["fallback_expiry_ns"].get(cid)
            if fb_ns is not None and int(event.ts_event) >= fb_ns:
                self.window_close_settlements_ignored += 1
                return
            exp_ns = self._ctx.get("real_crypto_expiry_ns", {}).get(cid)
            if exp_ns is not None and int(event.ts_event) >= exp_ns and oid.startswith("EXPIRATION-"):
                is_real_expiry = True
            else:
                self.runtime_error = f"unexpected_fill: contract={cid!r} ts_ns={int(event.ts_event)} order={oid}"
                raise RuntimeError(self.runtime_error)
        rinfo = self._pending_roll_info.get(oid)
        fb_px = rinfo.get("fallback_px") if rinfo is not None else None
        qty = float(event.last_qty.as_double())
        raw_px_in = float(fb_px) if fb_px is not None else float(event.last_px.as_double())
        side_str = "BUY" if event.order_side == ne.OrderSide.BUY else "SELL"
        signed, mult, v_name, prec = (qty if side_str == "BUY" else -qty), self._ctx["multipliers"][cid], _s_venue(self, cid), _s_prec(self, cid)
        zero_slip = is_real_expiry or (fb_px is not None) or (not is_real_expiry and self._pending_meta[oid][4] is not None)
        comm_fb = float(event.commission.as_double()) if event.commission is not None else 0.0
        fee, _raw_px, px, slip_memo = _resolve_fill_settlement(
            self._ctx.get("fee_model"), oid, raw_px_in, side_str, qty, mult, comm_fb,
            float(self.config.slippage_rate), zero_slippage=zero_slip,
        )
        prev_q, prev_avg = self._pos.get(cid, 0.0), self._avg_cost.get(cid, px)
        if prev_q == 0.0 or (prev_q * signed > 0.0):
            new_q = round(prev_q + signed, prec)
            self._avg_cost[cid], self._pos[cid] = (abs(prev_q) * prev_avg + qty * px) / abs(new_q), new_q
        else:
            realized = (1.0 if prev_q > 0.0 else -1.0) * min(abs(prev_q), qty) * (px - prev_avg) * mult
            self._venue_cash_pnl[v_name] += realized
            self._cash_pnl += realized
            new_q = round(prev_q + signed, prec)
            if abs(new_q) <= _QTY_EPS:
                self._pos.pop(cid, None)
                self._avg_cost.pop(cid, None)
                self.open_deferred_rolls.discard(cid)
            else:
                self._pos[cid] = new_q
                if new_q * prev_q < 0.0:
                    self._avg_cost[cid] = px
                    self.open_deferred_rolls.discard(cid)
        self._venue_fees[v_name] += fee
        self._total_fees += fee
        if is_real_expiry:
            ts_ns = int(event.ts_event)
            sess = _session_for_ts(cid, ts_ns, self._ctx["bar_sess"], self._ctx.get("segs_by_sess", {})) or self._ctx.get("eol_dates", {}).get(cid)
            if sess is None:
                self.runtime_error = f"expiry_fill_outside_session: contract={cid!r} ts_ns={ts_ns}"
                raise RuntimeError(self.runtime_error)
            fill_id = f"exp-{event.trade_id}-{len(self.fills)}"
            self.fill_sessions[fill_id] = sess
            self.fill_slippages[fill_id] = slip_memo
            self.fills.append(dict(zip(_FILL_KEYS, (fill_id, ts_ns, cid, side_str, qty, px, mult, fee, None, None, "expiry_settlement"))))
            return
        leg, sg, sig_ns, sess, liq_kind = self._pending_meta[oid]
        rem = self._order_remaining.get(oid, qty) - qty
        if liq_kind is not None and (info := self._pending_liq_info.get(oid)) is not None:
            ev = info["event"]
            ev["filled_lots"][cid] = _s_fmt(self, cid, float(ev["filled_lots"].get(cid, 0.0)) + qty)
            ev["remaining_lots"][cid] = _s_fmt(self, cid, self._pos.get(cid, 0.0))
            if abs(self._pos.get(cid, 0.0)) <= _QTY_EPS:
                self._pending_liquidations.discard(cid)
            self._refresh_liq_event(ev, info["cids"], info["final_status"])
        if (rinfo := self._pending_roll_info.get(oid)) is not None:
            rev = rinfo["event"]
            rev["close_price"] = float(px)
            if abs(self._pos.get(cid, 0.0)) <= _QTY_EPS:
                rev["status"] = "closed"
        if liq_kind == "liquidated":
            tid_p, fkind = f"liq-close-{event.trade_id}", "liquidation_close"
        elif liq_kind == "deferred_executed":
            tid_p, fkind = f"liq-open-{event.trade_id}", "liquidation_open"
        else:
            tid_p, fkind = str(event.trade_id), "regular"
        if self._ctx.get("l2_enabled"):
            self._l2_fill_buf.setdefault(oid, []).append((tid_p, sig_ns, cid, side_str, qty, px, mult, fee, leg, sg, sess, fb_px is not None, slip_memo, fkind))
        else:
            fill_id = f"{tid_p}-{len(self.fills)}"
            self.fill_sessions[fill_id] = sess
            self.fill_slippages[fill_id] = slip_memo
            if fb_px is not None:
                self.fallback_fill_ids.add(fill_id)
            self.fills.append(dict(zip(_FILL_KEYS, (fill_id, sig_ns, cid, side_str, qty, px, mult, fee, leg, sg, fkind))))
        if rem <= _QTY_EPS:
            self._flush_l2_fill(oid)
            self._pending_meta.pop(oid, None)
            self._order_remaining.pop(oid, None)
            self._pending_liq_info.pop(oid, None)
            self._pending_roll_info.pop(oid, None)
            if (fm := self._ctx.get("fee_model")) is not None:
                fm.clear_override_price(oid)
            self._settle_oid(oid)
        else:
            self._order_remaining[oid] = rem

    def _flush_l2_fill(self, oid: str) -> None:
        if not (parts := getattr(self, "_l2_fill_buf", {}).pop(oid, None)):
            return
        tid_p, sig_ns, cid, side_str, _, _, mult, _, leg, sg, sess, is_fb, _, fkind = parts[0]
        tot_q = math.fsum(p[4] for p in parts)
        fill_id = f"{tid_p}-{len(self.fills)}"
        self.fill_sessions[fill_id] = sess
        self.fill_slippages[fill_id] = math.fsum(p[12] for p in parts)
        if is_fb:
            self.fallback_fill_ids.add(fill_id)
        self.fills.append(dict(zip(_FILL_KEYS, (fill_id, sig_ns, cid, side_str, tot_q, math.fsum(p[4] * p[5] for p in parts) / tot_q, mult, math.fsum(p[7] for p in parts), leg, sg, fkind))))

    def _on_order_terminal(self, event: Any) -> None:
        oid = str(event.client_order_id)
        if hasattr(self, "_flush_l2_fill"):
            self._flush_l2_fill(oid)
        self._pending_meta.pop(oid, None)
        self._order_remaining.pop(oid, None)
        if (info := self._pending_liq_info.pop(oid, None)) is not None:
            self._refresh_liq_event(info["event"], info["cids"], info["final_status"], terminal=True)
        if (rinfo := getattr(self, "_pending_roll_info", {}).pop(oid, None)) is not None and rinfo["event"]["status"] == "pending":
            rinfo["event"]["status"] = "deferred"
            rcid = rinfo["cid"]
            if abs(self._pos.get(rcid, 0.0)) > _QTY_EPS:
                self.open_deferred_rolls.add(rcid)
        if (fm := self._ctx.get("fee_model")) is not None:
            fm.clear_override_price(oid)
        self._settle_oid(oid)

    def on_order_canceled(self, event: Any) -> None: self._on_order_terminal(event)
    def on_order_rejected(self, event: Any) -> None: self._on_order_terminal(event)
    def on_order_denied(self, event: Any) -> None: self._on_order_terminal(event)
    def on_order_expired(self, event: Any) -> None: self._on_order_terminal(event)


def _load_signals(
    signal_path: Path,
    bar_starts: dict[tuple[str, str], set[int]],
    *,
    valid_bar_starts: dict[str, set[int]] | None = None,
    out_sessions: dict[int, str] | None = None,
) -> dict[int, dict[str, tuple[float, str | None, str | None]]]:
    rows = (
        _read_parquet_rows_ns(signal_path, ("timestamp_utc",))
        if signal_path.suffix == ".parquet"
        else [json.loads(ln) for ln in signal_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    )
    out: dict[int, dict[str, tuple[float, str | None, str | None]]] = {}
    for row in rows:
        cid, sess = str(row["instrument_id"]).strip(), str(row["session_id"]).strip()
        sig_ns = _ts_to_ns(row["timestamp_utc"], contract=cid)
        allowed = valid_bar_starts.get(sess, set()) if valid_bar_starts is not None else bar_starts.get((cid, sess), set())
        if sig_ns not in allowed:
            raise _ConfigError(f"Signal timestamp {row['timestamp_utc']!r} for {cid!r} ({sess!r}) not a bar start")
        leg = str(row["leg_id"]).strip() if row.get("leg_id") not in (None, "") else None
        sg = str(row["spread_group_id"]).strip() if row.get("spread_group_id") not in (None, "") else None
        out.setdefault(sig_ns, {})[cid] = (float(row["target_weight"]), leg, sg)
        if out_sessions is not None:
            out_sessions[sig_ns] = sess
    return out


def _write_record_atomic(out_dir: Path, tables: dict[str, pa.Table], spec: dict[str, Any]) -> None:
    parent = out_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    staging = Path(tempfile.mkdtemp(prefix=".nautilus_rec_", dir=parent))
    published = False
    try:
        tmeta: dict[str, dict[str, str]] = {}
        for name, tbl in tables.items():
            path = staging / f"{name}.parquet"
            pq.write_table(tbl, path)
            tmeta[name] = {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        fields = ("bundle_hash", "signal_file_sha256", "snapshot_manifest_sha256", "backend_config_sha256")
        payload = {
            "schema_version": "execution_record.v2",
            "backend_id": "nautilus",
            "backend_version": str(nautilus_trader.__version__),
            "tables": tmeta,
            **{k: spec[k] for k in fields},
        }
        for opt_k in ("strategy_source_sha256", "strategy_params_sha256", "periods_per_year", "calendar_id"):
            if spec.get(opt_k) is not None:
                payload[opt_k] = spec[opt_k]
        (staging / "record.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
        os.rename(staging, out_dir)
        published = True
    finally:
        if not published:
            shutil.rmtree(staging, ignore_errors=True)


def _build_record_tables(
    fills: list[dict[str, Any]],
    sessions: list[tuple[str, int]],
    initial_capital: float,
    multipliers: dict[str, float],
    eod_close: dict[tuple[str, str], float],
    bar_sess: dict[tuple[str, int], str],
    schemas: dict[str, pa.Schema],
    slippage_rate: float = 0.0,
    fill_sessions: dict[str, str] | None = None,
    fallback_fill_ids: set[str] | None = None,
    fill_slippages: dict[str, float] | None = None,
) -> dict[str, pa.Table]:
    fills_sorted = sorted(
        fills,
        key=lambda r: (r["timestamp_utc"], 0 if r.get("fill_kind") in ("liquidation_close", "liquidation_open") else 1, r["fill_id"]),
    )
    by_sess: dict[str, list[dict[str, Any]]] = {}
    for fill in fills_sorted:
        sess_id = (
            fill_sessions[fill["fill_id"]]
            if (fill_sessions and fill["fill_id"] in fill_sessions)
            else bar_sess[(fill["instrument_id"], fill["timestamp_utc"])]
        )
        by_sess.setdefault(sess_id, []).append(fill)

    pos_rows, eq_rows, cost_rows = [], [], []
    prev_pos: dict[str, float] = {}
    prev_close: dict[str, float] = {}
    init_cap_f = float(initial_capital)
    cum_pnls: list[float] = []
    for sess_id, end_ns in sessions:
        s_fills = by_sess.get(sess_id, ())
        cur_pos = dict(prev_pos)
        fallback_px: dict[str, float] = {}
        for fill in s_fills:
            cid = fill["instrument_id"]
            signed = fill["qty"] if fill["side"] == "BUY" else -fill["qty"]
            cur_pos[cid] = cur_pos.get(cid, 0.0) + signed
            if fallback_fill_ids and fill["fill_id"] in fallback_fill_ids:
                fallback_px[cid] = fill["price"]

        def _mark(cid: str, kind: str) -> float:
            if (m := eod_close.get((cid, sess_id))) is not None and math.isfinite(m):
                return m
            if cid in fallback_px and abs(cur_pos.get(cid, 0.0)) <= _QTY_EPS:
                # Flat at EOD via verified last_close roll exit; pivot cancels MTM exactly.
                pivot = prev_close.get(cid, fallback_px[cid])
                if math.isfinite(pivot):
                    return pivot
            raise RuntimeError(f"missing_mark: {kind} contract {cid!r} has no valid close in session {sess_id!r}")

        gross_pnl = sum(
            qty * (_mark(cid, "held") - prev_close[cid]) * multipliers[cid] for cid, qty in prev_pos.items()
        )
        comm_sum, slip_sum = 0.0, 0.0
        for fill in s_fills:
            mark = _mark(fill["instrument_id"], "traded")
            signed = fill["qty"] if fill["side"] == "BUY" else -fill["qty"]
            gross_pnl += signed * (mark - fill["price"]) * fill["multiplier"]
            comm_sum += fill["fee"]
            fid = fill["fill_id"]
            if fill_slippages is not None and fid in fill_slippages:
                slip_sum += fill_slippages[fid]
            elif slippage_rate > 0.0 and not (
                (fallback_fill_ids and fid in fallback_fill_ids)
                or fill.get("fill_kind") in ("liquidation_close", "liquidation_open", "expiry_settlement")
            ):
                denom = (1.0 + slippage_rate) if fill["side"] == "BUY" else (1.0 - slippage_rate)
                raw_px = fill["price"] / denom
                slip_sum += abs(fill["price"] - raw_px) * abs(fill["qty"]) * fill["multiplier"]
        net_pnl = math.fsum((gross_pnl, -comm_sum))
        cum_pnls.append(net_pnl)
        running_eq = init_cap_f + math.fsum(cum_pnls)
        eq_rows.append((end_ns, sess_id, running_eq, net_pnl))
        cost_rows.append((sess_id, comm_sum, slip_sum, 0.0))
        prev_pos = {}
        for cid in sorted(cur_pos):
            if abs(qty := cur_pos[cid]) > _QTY_EPS:
                pos_rows.append((sess_id, cid, qty))
                prev_pos[cid], prev_close[cid] = qty, eod_close[(cid, sess_id)]

    def _tbl(rows: list[tuple[Any, ...]], schema: pa.Schema) -> pa.Table:
        return pa.table(
            {f.name: pa.array([r[i] for r in rows], type=f.type) for i, f in enumerate(schema)}, schema=schema
        )

    fs = schemas["fills"]
    return {
        "fills": pa.table(
            {k: pa.array([r.get(k) for r in fills_sorted], type=fs.field(k).type) for k in fs.names}, schema=fs
        ),
        "daily_positions": _tbl(pos_rows, schemas["daily_positions"]),
        "equity": _tbl(eq_rows, schemas["equity"]),
        "costs": _tbl(cost_rows, schemas["costs"]),
        "cashflows": _tbl([], schemas["cashflows"]),
    }


def _register_spreads(
    engine: BacktestEngine,
    spread_groups: dict[str, list[dict[str, Any]]],
    signals: dict[int, dict[str, tuple[float, str | None, str | None]]],
    c2id: dict[str, InstrumentId],
    cmeta: dict[str, dict[str, Any]],
    fee_rows: dict[str, Any],
    margin_rows: dict[str, Any],
    multipliers: dict[str, float],
    prec_by_contract: dict[str, int],
    exp_by_contract: dict[str, int],
    settle_ccy: Currency,
    qty_steps: dict[str, float],
    size_precisions: dict[str, int],
) -> dict[str, dict[str, Any]]:
    ordered_ts = sorted(signals)
    logged: dict[str, dict[str, Any]] = {}
    for sg_id, entries in sorted(spread_groups.items()):
        leg_cids = list(dict.fromkeys(str(item["contract_id"]).strip() for item in entries))
        if len(leg_cids) != 2 or any(c not in c2id for c in leg_cids):
            raise _ConfigError(f"Spread group {sg_id!r} must have exactly 2 known legs, got: {leg_cids!r}")
        if c2id[leg_cids[0]].venue != c2id[leg_cids[1]].venue:
            continue
        leg_ratios: list[tuple[InstrumentId, int]] = []
        signs: set[int] = set()
        for cid in leg_cids:
            ratio = 0
            for ts_ns in ordered_ts:
                if (sig := signals[ts_ns].get(cid)) is not None and sig[2] == sg_id:
                    if not math.isfinite(sig[0]):
                        raise _ConfigError(f"Spread group {sg_id!r} leg {cid!r} has non-finite weight: {sig[0]!r}")
                    if sig[0] != 0.0:
                        ratio = 1 if sig[0] > 0.0 else -1
                        break
            if ratio == 0:
                raise _ConfigError(f"Spread group {sg_id!r} leg {cid!r} has no non-zero target weight")
            leg_ratios.append((c2id[cid], ratio))
            signs.add(ratio)
        if len(signs) < 2:
            raise _ConfigError(f"Spread group {sg_id!r} legs have same-sign first non-zero weights: {leg_cids!r}")
        sid = new_generic_spread_id(leg_ratios)
        first_c = leg_cids[0]
        prec = max(prec_by_contract[c] for c in leg_cids)
        tick = min(float(cmeta[c]["tick_size"]) for c in leg_cids)
        mult_q = Quantity.from_str(f"{multipliers[first_c]:.6f}".rstrip("0").rstrip("."))
        m_rate = Decimal(str(margin_rows[first_c]["margin_rate"]))
        mm_raw = margin_rows[first_c].get("maintenance_margin_rate", margin_rows[first_c]["margin_rate"])
        mm_rate = Decimal(str(mm_raw))
        exp_ns = min(exp_by_contract[c] for c in leg_cids)
        head = (
            sid, sid.symbol, ne.AssetClass.COMMODITY, settle_ccy, prec, Price(tick, prec),
            mult_q, _make_qty(qty_steps[first_c], size_precisions[first_c]),
        )
        tail = (str(fee_rows[first_c]["product_root"]), "CALENDAR_SPREAD", 0, exp_ns, 0, 0)
        engine.add_instrument(FuturesSpread(*head, *tail, margin_init=m_rate, margin_maint=mm_rate))
        logged[sg_id] = {
            "instrument_id": str(sid),
            "legs": [[str(iid), int(r)] for iid, r in generic_spread_id_to_list(sid)],
        }
    return logged


def _session_for_ts(
    cid: str, ts_ns: int, bar_sess: dict[tuple[str, int], str], segs_by_sess: dict[str, list[tuple[int, int]]]
) -> str | None:
    if (sess := bar_sess.get((cid, ts_ns))) is not None:
        return sess
    for sess_id, segs in segs_by_sess.items():
        if any(s <= ts_ns <= e for s, e in segs):
            return sess_id
    return None


def _collect_native_fills(
    engine: BacktestEngine,
    id2c: dict[InstrumentId, str],
    multipliers: dict[str, float],
    fallback_expiry_ns: dict[str, int],
    attributions: dict[str, tuple[str | None, str | None]],
    bar_sess: dict[tuple[str, int], str],
    segs_by_sess: dict[str, list[tuple[int, int]]],
    fee_model: _RuleTableFeeModel | None = None,
    *,
    l2_enabled: bool = False,
    slippage_rate: float = 0.0,
    real_crypto_expiry_ns: dict[str, int] | None = None,
) -> tuple[list[dict[str, Any]], int, dict[tuple[str, int], str], dict[str, float]]:
    seen_trades: dict[str, tuple[int, int, OrderFilled]] = {}
    for order in engine.cache.orders():
        for ev_idx, ev in enumerate(order.events):
            if isinstance(ev, OrderFilled):
                seen_trades.setdefault(str(ev.trade_id), (int(ev.ts_event), ev_idx, ev))
    events = [item[2] for item in sorted(seen_trades.values(), key=lambda x: (x[0], str(x[2].client_order_id), x[1], str(x[2].trade_id)))]
    fills: list[dict[str, Any]] = []
    fill_slippages: dict[str, float] = {}
    l2_groups: dict[tuple[str, int], list[tuple[dict[str, Any], float]]] = {}
    fill_bar_sess = dict(bar_sess)
    matched_oids: set[str] = set()
    ignored = 0
    for ev in events:
        cid, oid, ts_ns = id2c[ev.instrument_id], str(ev.client_order_id), int(ev.ts_event)
        is_real_expiry = False
        if oid not in attributions:
            if (fb_ns := fallback_expiry_ns.get(cid)) is not None and ts_ns >= fb_ns:
                ignored += 1
                continue
            if real_crypto_expiry_ns and (exp_ns := real_crypto_expiry_ns.get(cid)) is not None and ts_ns >= exp_ns and oid.startswith("EXPIRATION-"):
                is_real_expiry = True
            leg_id, sg_id = None, None
        else:
            leg_id, sg_id = attributions[oid]
            matched_oids.add(oid)
        if (sess := _session_for_ts(cid, ts_ns, fill_bar_sess, segs_by_sess)) is None:
            raise RuntimeError(f"fill_outside_session: contract={cid!r} ts_ns={ts_ns}")
        fill_bar_sess[(cid, ts_ns)] = sess
        qty, raw_px_in = float(ev.last_qty.as_double()), float(ev.last_px.as_double())
        side_str = "BUY" if ev.order_side == ne.OrderSide.BUY else "SELL"
        comm_fb = float(ev.commission.as_double()) if ev.commission is not None else 0.0
        fee, _raw_px, px, slip_memo = _resolve_fill_settlement(
            fee_model, oid, raw_px_in, side_str, qty, multipliers[cid], comm_fb,
            slippage_rate, zero_slippage=is_real_expiry or oid.startswith("EXPIRATION-"),
        )
        tid_prefix, fkind = (f"exp-{ev.trade_id}", "expiry_settlement") if is_real_expiry else (str(ev.trade_id), "regular")
        fid = f"{tid_prefix}-{len(fills)}"
        row = dict(zip(_FILL_KEYS, (fid, ts_ns, cid, side_str, qty, px, multipliers[cid], fee, leg_id, sg_id, fkind)))
        if l2_enabled:
            l2_groups.setdefault((oid, ts_ns), []).append((row, slip_memo))
        else:
            fills.append(row)
            fill_slippages[fid] = slip_memo
    if l2_enabled:
        for grp in l2_groups.values():
            tot_q = math.fsum(r["qty"] for r, _ in grp)
            fid = f"{grp[0][0]['fill_id'].rsplit('-', 1)[0]}-{len(fills)}"
            fills.append({
                **grp[0][0],
                "fill_id": fid,
                "qty": tot_q,
                "price": math.fsum(r["qty"] * r["price"] for r, _ in grp) / tot_q,
                "fee": math.fsum(r["fee"] for r, _ in grp),
            })
            fill_slippages[fid] = math.fsum(sm for _, sm in grp)
    if unmatched := sorted(set(attributions) - matched_oids):
        raise RuntimeError(f"unmatched_fill_attribution: {unmatched}")
    return fills, ignored, fill_bar_sess, fill_slippages


def _load_native_strategy(
    job_dir: Path,
    spec: dict[str, Any],
    raw_ctx: dict[str, Any],
    clock: Any,
    attributions: dict[str, tuple[str | None, str | None]],
) -> tuple[Strategy, list[dict[str, Any]]]:
    strat_path = _job_path(job_dir, str(spec["strategy_file"]), "strategy_file", is_file=True)
    src_bytes = strat_path.read_bytes()
    src_sha = hashlib.sha256(src_bytes).hexdigest()
    if src_sha != spec.get("strategy_source_sha256"):
        raise _ConfigError(f"strategy_source_sha256 mismatch: {src_sha!r} != {spec.get('strategy_source_sha256')!r}")
    cls_name = str(spec.get("strategy_class") or "")
    if not cls_name.isidentifier():
        raise _ConfigError(f"Invalid strategy_class: {cls_name!r}")
    params: dict[str, Any] = {}
    if spec.get("strategy_params_file") is not None:
        p_path = _job_path(job_dir, str(spec["strategy_params_file"]), "strategy_params_file", is_file=True)
        p_bytes = p_path.read_bytes()
        p_sha = hashlib.sha256(p_bytes).hexdigest()
        if p_sha != spec.get("strategy_params_sha256"):
            raise _ConfigError(f"strategy_params_sha256 mismatch: {p_sha!r} != {spec.get('strategy_params_sha256')!r}")
        raw_params = json.loads(p_bytes.decode("utf-8"))
        if not isinstance(raw_params, dict):
            raise _ConfigError("strategy_params_file JSON root must be an object")
        params = raw_params
    elif spec.get("strategy_params_sha256") is not None:
        raise _ConfigError("strategy_params_sha256 provided without strategy_params_file")

    close_idx: dict[str, tuple[list[int], list[float]]] = {}
    for (cid, end_ns), px in sorted(raw_ctx["raw_close"].items()):
        ts_list, px_list = close_idx.setdefault(cid, ([], []))
        ts_list.append(int(end_ns))
        px_list.append(float(px))
    price_limits = raw_ctx["price_limits"]
    signals, open_counts, fb_map, id2c = raw_ctx["signals"], raw_ctx["open_counts"], raw_ctx["fallback_expiry_ns"], raw_ctx["id2c"]
    rejected: list[dict[str, Any]] = []
    now_ns = lambda: int(clock.timestamp_ns())

    def get_close(cid: str) -> float | None:
        if (pair := close_idx.get(cid)) is None or (i := bisect.bisect_right(pair[0], now_ns()) - 1) < 0:
            return None
        return pair[1][i]

    def get_signal(cid: str, ts_ns: int | None = None) -> tuple[float, str | None, str | None] | None:
        cur = now_ns()
        t = cur if ts_ns is None else int(ts_ns)
        return None if t > cur else signals.get(t, {}).get(cid)

    def get_price_limit(cid: str) -> tuple[float | None, float | None]:
        return price_limits.get((cid, now_ns()), (None, None))

    eol_dates = raw_ctx.get("eol_dates", {})
    bar_sess_map, segs_map = raw_ctx.get("bar_sess", {}), raw_ctx.get("segs_by_sess", {})

    def check_price_limit(cid: str, is_buy: bool, px: float) -> bool:
        t = now_ns()
        if (eol := eol_dates.get(cid)) is not None:
            sess = _session_for_ts(cid, t, bar_sess_map, segs_map)
            if sess is not None and sess > eol:
                rejected.append(dict(contract_id=cid, timestamp_ns=t, side="BUY" if is_buy else "SELL", open_price=px, reason="delisted"))
                return False
        if not raw_ctx.get("price_limits_enabled", True):
            return True
        upper, lower = get_price_limit(cid)
        limit_px = upper if is_buy else lower
        if limit_px is None or (px >= limit_px if is_buy else px <= limit_px):
            rejected.append(dict(contract_id=cid, timestamp_ns=t, side="BUY" if is_buy else "SELL", open_price=px, limit_price=limit_px, reason="price_limit"))
            return False
        return True

    def is_fallback_settlement(event: OrderFilled) -> bool:
        fb_ns = fb_map.get(id2c[event.instrument_id])
        return fb_ns is not None and int(event.ts_event) >= fb_ns

    def register_attribution(client_order_id: Any, leg_id: str | None = None, spread_group_id: str | None = None) -> None:
        attributions[str(client_order_id)] = (leg_id, spread_group_id)

    size_precs = dict(raw_ctx.get("size_precisions", {}))
    native_ctx = dict(
        bar_types=dict(raw_ctx["bar_types"]),
        c2id=dict(raw_ctx["c2id"]),
        id2c=dict(id2c),
        multipliers=dict(raw_ctx["multipliers"]),
        qty_steps=dict(raw_ctx.get("qty_steps", {})),
        size_precisions=size_precs,
        make_qty=lambda cid, q: _make_qty(q, size_precs.get(cid, 0)),
        venues=list(raw_ctx.get("venues", ())),
        venue_by_cid=dict(raw_ctx.get("venue_by_cid", {})),
        price_limits_enabled=bool(raw_ctx.get("price_limits_enabled", True)),
        l2_enabled=bool(raw_ctx.get("l2_enabled", False)),
        initial_capital=raw_ctx["initial_capital"],
        lot_rounding=raw_ctx["lot_rounding"],
        rejected_orders=rejected,
        now_ns=now_ns,
        open_count=lambda: int(open_counts.get(now_ns(), 0)),
        get_close=get_close,
        get_signal=get_signal,
        get_price_limit=get_price_limit,
        check_price_limit=check_price_limit,
        is_fallback_settlement=is_fallback_settlement,
        register_attribution=register_attribution,
    )
    module = types.ModuleType("_nautilus_native_strategy")
    module.__file__ = str(strat_path)
    sys.modules[module.__name__] = module
    try:
        exec(compile(src_bytes, str(strat_path), "exec", dont_inherit=True), module.__dict__)
    except (SyntaxError, ImportError, AttributeError, TypeError, ValueError) as exc:
        raise _ConfigError(f"Failed to import native strategy {cls_name!r}: {exc}") from exc
    cls = getattr(module, cls_name, None)
    if not isinstance(cls, type) or not issubclass(cls, Strategy) or cls is Strategy:
        raise _ConfigError(f"Native strategy {cls_name!r} must be a Nautilus Strategy subclass")
    try:
        return cls(ctx=native_ctx, params=params), rejected
    except (TypeError, ValueError) as exc:
        raise _ConfigError(f"Failed to instantiate native strategy {cls_name!r}: {exc}") from exc


def _select_snapshot_bar_tables(snap_manifest: dict[str, Any]) -> list[tuple[str, str]]:
    """Select only role=='bars' snapshot tables (frozen single-table legacy 'data' compat)."""
    tables = snap_manifest.get("tables")
    if not isinstance(tables, dict) or not tables:
        raise _ConfigError("Snapshot manifest contains no tables")
    entries = sorted(tables.items(), key=lambda kv: str(kv[0]))
    if len(entries) == 1 and isinstance(entries[0][1], dict) and isinstance(entries[0][1].get("relpath"), str) and entries[0][1]["relpath"].strip() and entries[0][1].get("role") == "data":
        return [(str(entries[0][0]), str(entries[0][1]["relpath"]))]
    bar_tables, seen_aux = [], set()
    for tname, info in entries:
        if not isinstance(info, dict) or not isinstance(info.get("relpath"), str) or not info["relpath"].strip():
            raise _ConfigError(f"Snapshot table {tname!r} missing valid relpath")
        if not isinstance(role := info.get("role"), str) or role not in _SNAPSHOT_ALL_ROLES:
            raise _ConfigError(f"Snapshot table {tname!r} has missing or unsupported role {role!r}")
        if role == "bars":
            bar_tables.append((str(tname), str(info["relpath"])))
        elif role in seen_aux:
            raise _ConfigError(f"Snapshot manifest contains duplicate auxiliary role {role!r}")
        else:
            seen_aux.add(role)
    if not bar_tables:
        raise _ConfigError("Snapshot manifest contains no tables with role='bars'")
    return bar_tables


def _run_job(job_dir: Path) -> None:
    if job_dir.is_symlink():
        raise _ConfigError(f"job directory path must not be a symlink: {job_dir}")
    _validate_log_path(job_dir)
    spec = json.loads(_job_path(job_dir, "run_spec.json", "run_spec.json", is_file=True).read_text(encoding="utf-8"))
    if spec.get("job_protocol_version") != 2:
        raise _ConfigError("Expected Nautilus job_protocol_version=2 with snapshot bar end_utc")
    out_dir = _validate_output_dir(job_dir, spec["output_record_dir"])
    _validate_diagnostics_path(out_dir)
    inner = spec.get("run_spec") or {}
    initial_capital = float(inner.get("initial_capital", 1_000_000.0))
    lot_rounding = str(spec.get("lot_rounding", "floor"))
    if lot_rounding != "floor":
        raise _ConfigError(f"Unsupported lot_rounding {lot_rounding!r}; expected 'floor'")
    leverage = _req_float(spec.get("leverage", 1.0), "leverage", positive=True)
    target_weight_basis = str(spec.get("target_weight_basis", "notional")).strip().lower()
    if target_weight_basis not in ("notional", "margin"):
        raise _ConfigError(f"Unsupported target_weight_basis {target_weight_basis!r}; expected 'notional' or 'margin'")
    slippage_rate = _req_float(spec.get("slippage_rate", 0.0), "slippage_rate", positive=False)
    if slippage_rate >= 1.0:
        raise _ConfigError(f"Invalid slippage_rate: must be < 1.0, got {slippage_rate!r}")
    insufficient_margin_policy = str(spec.get("insufficient_margin_policy", "clip")).strip().lower()
    if insufficient_margin_policy not in ("clip", "raise"):
        raise _ConfigError(
            f"Unsupported insufficient_margin_policy {insufficient_margin_policy!r}; expected 'clip' or 'raise'"
        )
    liquidation_policy = str(spec.get("liquidation_policy", "liquidate")).strip().lower()
    if liquidation_policy not in ("liquidate", "record", "raise"):
        raise _ConfigError(
            f"Unsupported liquidation_policy {liquidation_policy!r}; expected 'liquidate', 'record', or 'raise'"
        )
    missing_execution_bar_policy = str(spec.get("missing_execution_bar_policy", "raise")).strip().lower()
    if missing_execution_bar_policy not in ("raise", "hold"):
        raise _ConfigError(
            f"Unsupported missing_execution_bar_policy {missing_execution_bar_policy!r}; expected 'raise' or 'hold'"
        )
    roll_close_fallback_policy = str(spec.get("roll_close_fallback_policy", "raise")).strip().lower()
    if roll_close_fallback_policy not in ("raise", "last_close"):
        raise _ConfigError(
            f"Unsupported roll_close_fallback_policy {roll_close_fallback_policy!r}; expected 'raise' or 'last_close'"
        )
    if spec.get("carry_model_kind") == "funding_rate" or spec.get("margin_model_kind") == "isolated_cross_mmr" or spec.get("liquidation_price_source") == "mark_price":
        raise _ConfigError("nautilus backend does not natively support funding_rate or mark-price/isolated_cross_mmr liquidation; route to 'crypto_perp_native'")
    raw_tz = str(spec.get("calendar_timezone") or "UTC").strip()
    try:
        cal_tz = ZoneInfo(raw_tz)
    except ZoneInfoNotFoundError as exc:
        raise _ConfigError(f"Invalid calendar_timezone {raw_tz!r}: {exc}") from exc
    price_limits_enabled = bool(spec.get("price_limits_enabled", True))
    fill_model_kind = str(spec.get("fill_model_kind") or "bar_open").strip().lower()
    if fill_model_kind not in ("bar_open", "l2_orderbook"):
        raise _ConfigError(f"Unsupported fill_model_kind={fill_model_kind!r}; expected 'bar_open' or 'l2_orderbook'")
    aux_tables = spec.get("aux_tables") if isinstance(spec.get("aux_tables"), dict) else {}
    l2_info = aux_tables.get("orderbook_l2") if isinstance(aux_tables.get("orderbook_l2"), dict) else None
    l2_enabled = fill_model_kind == "l2_orderbook"
    if l2_enabled and l2_info is None:
        raise _ConfigError("fill_model_kind='l2_orderbook' requires orderbook_l2 table in aux_tables")
    l2_path = _job_path(job_dir, str(l2_info["path"]), "orderbook_l2", is_file=True) if (l2_enabled and l2_info is not None) else None

    raw_sessions, contract_entries = spec.get("sessions") or [], spec.get("contracts") or []
    if not raw_sessions or not contract_entries:
        raise _ConfigError("run_spec.json missing non-empty sessions or contracts")
    sessions = [(str(item["session_id"]), _ts_to_ns(item["end_utc"])) for item in raw_sessions]
    session_end_ns, last_end_ns = dict(sessions), sessions[-1][1]
    cmeta = {str(item["contract_id"]).strip(): item for item in contract_entries}
    contracts, multipliers = list(cmeta), {c: float(m["multiplier"]) for c, m in cmeta.items()}
    ccy_set = {str(m.get("settlement_currency") or spec.get("settlement_currency") or "").strip().upper() for m in cmeta.values()} - {""}
    if len(ccy_set) != 1:
        raise _ConfigError(f"run_spec.json requires a single shared settlement_currency, got {sorted(ccy_set)}")
    settle_ccy_code = next(iter(ccy_set))
    settle_ccy = _make_currency(settle_ccy_code, crypto_hint=settle_ccy_code in _CRYPTO_QUOTE_CCYS)

    rules_dir = _job_path(job_dir, str(spec["rules_dir"]), "rules_dir")
    snap_dir = _job_path(job_dir, str(spec["snapshot_dir"]), "snapshot_dir")
    schema_dir = _job_path(job_dir, str(spec["record_schema_dir"]), "record_schema_dir")
    schemas = {
        n: pq.read_schema(_job_path(schema_dir, f"{n}.parquet", f"record_schema/{n}", is_file=True))
        for n in _RECORD_TABLES
    }
    signal_path = _job_path(job_dir, str(spec["signal_file"]), "signal_file", is_file=True)
    snap_manifest_p = _job_path(job_dir, str(spec["snapshot_manifest_file"]), "snapshot_manifest_file", is_file=True)
    fees_p, margin_p, limits_p, sess_p = (
        _job_path(rules_dir, n, f"rules/{n}", is_file=True)
        for n in ("fees.parquet", "margin_rates.parquet", "price_limits.parquet", "trading_sessions.parquet")
    )
    fee_rows = {str(r["contract_id"]): r for r in pq.read_table(fees_p).to_pylist()}
    margin_rows = {str(r["contract_id"]): r for r in pq.read_table(margin_p).to_pylist()}
    bar_sess: dict[tuple[str, int], str] = {}
    price_limits: dict[tuple[str, int], tuple[float | None, float | None]] = {}
    session_price_limits: dict[tuple[str, str], tuple[float | None, float | None]] = {}
    for r in _read_parquet_rows_ns(limits_p, ("timestamp_utc",)):
        cid = str(r["contract_id"]).strip()
        sess = str(r["session_id"]).strip()
        ts_ns = _ts_to_ns(r["timestamp_utc"], contract=cid)
        lim = (_finite_opt(r.get("upper_limit")), _finite_opt(r.get("lower_limit")))
        bar_sess[(cid, ts_ns)], price_limits[(cid, ts_ns)], session_price_limits[(cid, sess)] = sess, lim, lim
    segs_by_sess: dict[str, list[tuple[int, int]]] = {}
    for r in _read_parquet_rows_ns(sess_p, ("start_utc", "end_utc")):
        segs_by_sess.setdefault(str(r["session_id"]).strip(), []).append(
            (_ts_to_ns(r["start_utc"]), _ts_to_ns(r["end_utc"]))
        )
    for segs in segs_by_sess.values():
        segs.sort()
    snap_manifest = json.loads(snap_manifest_p.read_text(encoding="utf-8"))
    raw_bars: list[dict[str, Any]] = []
    req_bar_cols = {"instrument_id", "timestamp_utc", "open", "high", "low", "close", "end_utc"}
    for tname, relpath in _select_snapshot_bar_tables(snap_manifest):
        tbl_p = _job_path(snap_dir, relpath, "snapshot table", is_file=True)
        names = set(pq.read_schema(tbl_p).names)
        if not req_bar_cols.issubset(names):
            raise _ConfigError(f"Snapshot bar table {tname!r} missing required columns: {sorted(req_bar_cols - names)}")
        raw_bars.extend(_read_parquet_rows_ns(tbl_p, ("timestamp_utc", "end_utc")))
    if not raw_bars:
        raise _ConfigError("Snapshot contains no OHLC bars")

    venues, venue_by_cid, c2id, id2c = _resolve_venues_and_symbols(contracts, cmeta, spec.get("default_venue"))
    if len(venues) > 1 and raw_tz not in ("UTC", "Etc/UTC"):
        raise _ConfigError(f"Multi-venue Nautilus job requires shared UTC calendar, got calendar_timezone={raw_tz!r}")
    raw_vc = spec.get("venue_capitals") or inner.get("venue_capitals")
    if raw_vc is not None:
        if not isinstance(raw_vc, dict) or set(raw_vc) != set(venues):
            raise _ConfigError(f"venue_capitals keys must match job venues {venues}, got {raw_vc!r}")
        venue_capitals = {v: _req_float(raw_vc[v], f"venue_capitals[{v!r}]", positive=True) for v in venues}
        if "initial_capital" in inner and inner["initial_capital"] is not None:
            if not math.isclose(sum(venue_capitals.values()), initial_capital, rel_tol=0.0, abs_tol=1e-6):
                raise _ConfigError(f"Sum of venue_capitals ({sum(venue_capitals.values())}) != initial_capital ({initial_capital})")
        else:
            initial_capital = sum(venue_capitals.values())
    else:
        venue_capitals = {v: initial_capital / len(venues) for v in venues}
    bar_spec = _parse_frequency(str(spec["frequency"]))
    bar_types = {cid: BarType(c2id[cid], bar_spec, ne.AggregationSource.EXTERNAL) for cid in contracts}
    offset_state: dict[str, dict[str, float]] = {}

    is_native = spec.get("strategy_file") is not None
    engine = BacktestEngine(config=BacktestEngineConfig(logging=LoggingConfig(log_level="ERROR")))
    on_fill_sess = (lambda cid: _session_for_ts(cid, int(engine.kernel.clock.timestamp_ns()), bar_sess, segs_by_sess)) if is_native else None
    fee_model = _RuleTableFeeModel(fee_rows, multipliers, id2c, offset_state, on_fill_sess, slippage_rate=slippage_rate)
    for v_name in venues:
        v_kw: dict[str, Any] = dict(venue=Venue(v_name), oms_type=ne.OmsType.NETTING, account_type=ne.AccountType.MARGIN, base_currency=settle_ccy, starting_balances=[Money(venue_capitals[v_name], settle_ccy)], margin_model=StandardMarginModel(), fee_model=fee_model, bar_execution=False)
        v_kw.update(dict(book_type=ne.BookType.L2_MBP, trade_execution=False, liquidity_consumption=True) if l2_enabled else dict(trade_execution=True))
        engine.add_venue(**v_kw)

    prec_by_contract, exp_by_contract, qty_steps, min_qtys, min_notionals, size_precisions = {}, {}, {}, {}, {}, {}
    margin_rates, maintenance_margin_rates, eol_dates, instrument_types, real_crypto_expiry_ns = {}, {}, {}, {}, {}
    expiry_fallbacks: list[str] = []
    fallback_expiry_ns: dict[str, int] = {}
    for cid in contracts:
        fr, mr, tick = fee_rows[cid], margin_rows[cid], float(cmeta[cid]["tick_size"])
        prec = prec_by_contract[cid] = _price_precision(tick)
        exp_str, delist_str = cmeta[cid].get("expiry_date"), cmeta[cid].get("delisting_date")
        if eol_cands := [s.strip()[:10] for s in (exp_str, delist_str) if isinstance(s, str) and s.strip()]:
            eol_dates[cid] = min(eol_cands)
        exp_ns, used_fb = _expiry_to_ns(exp_str, last_end_ns, tz=cal_tz)
        exp_by_contract[cid] = exp_ns
        if used_fb:
            expiry_fallbacks.append(cid)
            fallback_expiry_ns[cid] = exp_ns
        m_val = _req_float(mr["margin_rate"], f"margin_rates.parquet[{cid!r}].margin_rate", positive=True)
        if m_val > 1.0:
            raise _ConfigError(f"margin_rates.parquet[{cid!r}].margin_rate must be <= 1.0, got {m_val!r}")
        mm_raw = mr.get("maintenance_margin_rate", mr["margin_rate"])
        mm_val = _req_float(mm_raw, f"margin_rates.parquet[{cid!r}].maintenance_margin_rate", positive=True)
        if mm_val > m_val:
            raise _ConfigError(f"margin_rates.parquet[{cid!r}].maintenance_margin_rate ({mm_val!r}) must be <= margin_rate ({m_val!r})")
        margin_rates[cid], maintenance_margin_rates[cid] = m_val, mm_val
        raw_qs = cmeta[cid].get("qty_step") if cmeta[cid].get("qty_step") is not None else (fr.get("qty_step") if fr.get("qty_step") is not None else fr.get("lot_size"))
        qs = qty_steps[cid] = _req_float(raw_qs, f"fees.parquet[{cid!r}].qty_step", positive=True)
        raw_mq = cmeta[cid].get("min_qty") if cmeta[cid].get("min_qty") is not None else fr.get("min_qty")
        mq = min_qtys[cid] = qs if raw_mq is None else _req_float(raw_mq, f"fees.parquet[{cid!r}].min_qty", positive=True)
        raw_mn = cmeta[cid].get("min_notional") if cmeta[cid].get("min_notional") is not None else fr.get("min_notional", 0.0)
        mn = min_notionals[cid] = 0.0 if raw_mn is None else _req_float(raw_mn, f"fees.parquet[{cid!r}].min_notional", positive=False)
        sp = size_precisions[cid] = _size_precision(qs)
        inst, inst_type = _build_instrument(cid, c2id[cid], cmeta[cid], fr, mr, multipliers[cid], tick, prec, qs, mq, mn, sp, exp_ns, settle_ccy)
        instrument_types[cid] = inst_type
        if inst_type == "CryptoFuture" and not used_fb:
            real_crypto_expiry_ns[cid] = exp_ns
        engine.add_instrument(inst)

    grouped_bars: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = {}
    for row in raw_bars:
        cid = str(row["instrument_id"]).strip()
        if cid not in bar_types:
            continue
        ts_ns = _ts_to_ns(row["timestamp_utc"], contract=cid)
        sess = str(row.get("session_id") or row.get("session_date") or bar_sess.get((cid, ts_ns)) or "").strip()
        if not sess or sess not in session_end_ns:
            raise _ConfigError(f"Snapshot bar for {cid!r} at {row['timestamp_utc']!r} has unknown session {sess!r}")
        bar_sess[(cid, ts_ns)] = sess
        grouped_bars.setdefault((cid, sess), []).append((ts_ns, row))

    bar_starts: dict[tuple[str, str], set[int]] = {}
    open_counts: dict[int, int] = {}
    close_counts: dict[int, int] = {}
    close_sess: dict[tuple[str, int], str] = {}
    bar_start_by_end: dict[tuple[str, int], int] = {}
    bar_end_by_start: dict[tuple[str, int], int] = {}
    eod_close: dict[tuple[str, str], float] = {}
    raw_close: dict[tuple[str, int], float] = {}
    nautilus_bars, open_ticks, close_ticks = [], [], []
    for (cid, sess), entries in grouped_bars.items():
        entries.sort(key=lambda item: item[0])
        bar_starts[(cid, sess)] = {ts_ns for ts_ns, _ in entries}
        prec, s_prec, segs = prec_by_contract[cid], size_precisions[cid], segs_by_sess.get(sess, [])
        open_qty = _make_qty(_OPEN_TICK_QTY, s_prec)
        for ts_ns, row in entries:
            if not any(s <= ts_ns < e for s, e in segs):
                raise _ConfigError(
                    f"Bar start {row['timestamp_utc']!r} for {cid!r} ({sess!r}) outside session segments"
                )
            end_ns = _ts_to_ns(row["end_utc"], contract=cid)
            if end_ns <= ts_ns or not any(s < end_ns <= e for s, e in segs):
                raise _ConfigError(f"Invalid bar end_utc for {cid!r} at {row['timestamp_utc']!r} ({sess!r})")
            o_raw = row["open"]
            o_missing = not is_native and (
                o_raw is None
                or (isinstance(o_raw, (int, float)) and not isinstance(o_raw, bool) and math.isnan(float(o_raw)))
            )
            po = None if o_missing else _checked_price(o_raw, prec, cid, row["timestamp_utc"], "open")[1]
            c_raw = row["close"]
            if c_raw is not None and not isinstance(c_raw, bool) and math.isfinite(float(c_raw)):
                c_px, pc = _checked_price(c_raw, prec, cid, row["timestamp_utc"], "close")
                eod_close[(cid, sess)] = raw_close[(cid, end_ns)] = c_px
                close_counts[end_ns] = close_counts.get(end_ns, 0) + 1
                close_sess[(cid, end_ns)] = sess
                bar_start_by_end[(cid, end_ns)] = ts_ns
                bar_end_by_start[(cid, ts_ns)] = end_ns
                if po is not None:
                    _, ph = _checked_price(row["high"], prec, cid, row["timestamp_utc"], "high")
                    _, pl = _checked_price(row["low"], prec, cid, row["timestamp_utc"], "low")
                    nautilus_bars.append(Bar(bar_types[cid], po, ph, pl, pc, _make_qty(0.0, s_prec), end_ns, end_ns))
                ctid = TradeId(f"c-{hashlib.sha1(cid.encode('utf-8')).hexdigest()[:12]}-{end_ns}")
                close_ticks.append(TradeTick(c2id[cid], pc, open_qty, ne.AggressorSide.NO_AGGRESSOR, ctid, end_ns, end_ns))
            else:
                eod_close.pop((cid, sess), None)
            if po is not None:
                open_counts[ts_ns] = open_counts.get(ts_ns, 0) + 1
                tid = TradeId(f"o-{hashlib.sha1(cid.encode('utf-8')).hexdigest()[:12]}-{ts_ns}")
                open_ticks.append(TradeTick(c2id[cid], po, open_qty, ne.AggressorSide.NO_AGGRESSOR, tid, ts_ns, ts_ns))

    raw_vbs = spec.get("valid_bar_starts")
    valid_bar_starts = {str(k): {int(t) for t in v} for k, v in raw_vbs.items()} if (not is_native and isinstance(raw_vbs, dict)) else None
    sig_sess: dict[int, str] = {}
    signals = _load_signals(signal_path, bar_starts, valid_bar_starts=valid_bar_starts, out_sessions=sig_sess)
    ts_sess = {**sig_sess, **{ts_ns: sess for (_, ts_ns), sess in bar_sess.items()}}
    spreads_log = _register_spreads(
        engine,
        spec.get("spread_groups") or {},
        signals,
        c2id,
        cmeta,
        fee_rows,
        margin_rows,
        multipliers,
        prec_by_contract,
        exp_by_contract,
        settle_ccy,
        qty_steps,
        size_precisions,
    )
    l2_loaded = 0
    if l2_enabled and l2_path is not None:
        exp_ts = lambda c: {real_crypto_expiry_ns[c]} if c in real_crypto_expiry_ns else set()
        if is_native:
            win_segs = [seg for sid, _ in sessions for seg in segs_by_sess.get(sid, ())]
            if not win_segs:
                raise _ConfigError("run_spec.json sessions missing trading_sessions segments")
            raw_l2_hi = spec.get("l2_window_cutoff_ns")
            win_hi = int(raw_l2_hi) if isinstance(raw_l2_hi, int) and not isinstance(raw_l2_hi, bool) else last_end_ns
            win_bounds = (min(s for s, _ in win_segs), win_hi)
            l2_loaded = _stream_l2_to_engine(
                engine, l2_path, c2id=c2id, prec_by_c=prec_by_contract,
                size_prec_by_c=size_precisions, target_ts_by_c=None, window_bounds=win_bounds,
            )
        else:
            target_ts_by_c = {c: sorted(set(signals) | {e for (cc, e) in close_sess if cc == c} | exp_ts(c)) for c in contracts}
            l2_loaded = _stream_l2_to_engine(
                engine, l2_path, c2id=c2id, prec_by_c=prec_by_contract,
                size_prec_by_c=size_precisions, target_ts_by_c=target_ts_by_c,
            )
    if nautilus_bars:
        nautilus_bars.sort(key=lambda b: (b.ts_event, str(b.bar_type.instrument_id)))
        engine.add_data(nautilus_bars)
    all_ticks = open_ticks if is_native else [*open_ticks, *close_ticks]
    if all_ticks:
        all_ticks.sort(key=lambda t: (t.ts_event, 0 if str(t.trade_id).startswith("c-") else 1, str(t.instrument_id)))
        engine.add_data(all_ticks)

    ctx = dict(bar_types=bar_types, c2id=c2id, id2c=id2c, multipliers=multipliers, signals=signals)
    ctx.update(
        bar_sess=bar_sess,
        ts_sess=ts_sess,
        close_sess=close_sess,
        open_counts=open_counts,
        close_counts=close_counts,
        bar_start_by_end=bar_start_by_end,
        bar_end_by_start=bar_end_by_start,
        offset_state=offset_state,
        raw_close=raw_close,
        fallback_expiry_ns=fallback_expiry_ns,
        real_crypto_expiry_ns=real_crypto_expiry_ns,
        segs_by_sess=segs_by_sess,
        price_limits=price_limits,
        session_price_limits=session_price_limits,
        price_limits_enabled=price_limits_enabled,
        l2_enabled=l2_enabled,
        venues=venues,
        venue_by_cid=venue_by_cid,
        venue_capitals=venue_capitals,
        eol_dates=eol_dates,
        qty_steps=qty_steps,
        min_qtys=min_qtys,
        min_notionals=min_notionals,
        size_precisions=size_precisions,
        margin_rates=margin_rates,
        maintenance_margin_rates=maintenance_margin_rates,
        fee_rules=fee_rows,
        fee_model=fee_model,
    )
    attributions: dict[str, tuple[str | None, str | None]] = {}
    native_rejected: list[dict[str, Any]] = []
    if is_native:
        ctx.update(initial_capital=initial_capital, lot_rounding=lot_rounding)
        strategy, native_rejected = _load_native_strategy(job_dir, spec, ctx, engine.kernel.clock, attributions)
    else:
        strategy = _SignalTargetStrategy(
            _SignalTargetConfig(
                lot_rounding=lot_rounding,
                initial_capital=initial_capital,
                leverage=leverage,
                target_weight_basis=target_weight_basis,
                insufficient_margin_policy=insufficient_margin_policy,
                liquidation_policy=liquidation_policy,
                missing_execution_bar_policy=missing_execution_bar_policy,
                roll_close_fallback_policy=roll_close_fallback_policy,
                slippage_rate=slippage_rate,
            ),
            ctx,
        )
    engine.add_strategy(strategy)
    try:
        engine.run()
        if getattr(strategy, "runtime_error", None) is not None:
            raise RuntimeError(strategy.runtime_error)
        if is_native:
            fills_out, ignored, table_bar_sess, fill_slippages = _collect_native_fills(
                engine, id2c, multipliers, fallback_expiry_ns, attributions, bar_sess, segs_by_sess, fee_model,
                l2_enabled=l2_enabled, slippage_rate=slippage_rate, real_crypto_expiry_ns=real_crypto_expiry_ns,
            )
            rej_out, fill_sessions = native_rejected, None
        else:
            fills_out, ignored, table_bar_sess = strategy.fills, strategy.window_close_settlements_ignored, bar_sess
            rej_out, fill_sessions, fill_slippages = strategy.rejected_orders, strategy.fill_sessions, strategy.fill_slippages
        tables = _build_record_tables(
            fills_out, sessions, initial_capital, multipliers, eod_close, table_bar_sess, schemas,
            slippage_rate=slippage_rate, fill_sessions=fill_sessions,
            fallback_fill_ids=None if is_native else strategy.fallback_fill_ids,
            fill_slippages=fill_slippages,
        )
        _write_record_atomic(out_dir, tables, spec)
        diagnostics = {
            "initial_cash": float(initial_capital),
            "bar_frequency": str(spec["frequency"]),
            "rejected_orders": list(rej_out),
            "margin_clipped_events": 0 if is_native else len(strategy.margin_clipped_events),
            "liquidation_count": 0 if is_native else sum(
                1 for evt in strategy.liquidation_events if evt.get("status") != "deferred"
            ),
            "open_deferred_rolls_at_end": 0 if is_native else len(strategy.open_deferred_rolls),
            "lot_floored_to_zero_events": 0 if is_native else int(strategy.lot_floored_to_zero_events),
        }
        diag_p: Path | None = None
        diag_err: str | None = None
        try:
            diag_p = _validate_diagnostics_path(out_dir)
            diag_p.unlink(missing_ok=True)
            _write_diagnostics_atomic(out_dir, diagnostics)
        except OSError as exc:
            diag_err = f"{type(exc).__name__}: {exc}"
            print(f"nautilus runner warning: failed to write diagnostics.json: {diag_err}", file=sys.stderr)
            try:
                if diag_p is not None and diag_p.exists() and not diag_p.is_symlink():
                    diag_p.unlink(missing_ok=True)
            except OSError:
                pass
        log = dict(
            backend="nautilus", backend_version=str(nautilus_trader.__version__),
            runner_contract_version=RUNNER_CONTRACT_VERSION, bars=len(nautilus_bars),
        )
        log.update(
            open_ticks=len(open_ticks),
            fills=len(fills_out),
            settlement_currency=settle_ccy_code,
            venues=list(venues),
            venue_capitals={v: float(venue_capitals[v]) for v in venues},
            instrument_types=instrument_types,
            l2_enabled=l2_enabled,
            l2_snapshots_loaded=int(l2_loaded),
            expiry_fallbacks=expiry_fallbacks,
            window_close_settlements_ignored=int(ignored),
            rejected_orders=list(rej_out),
            spreads=spreads_log,
        )
        if not is_native:
            log["venue_final_equities"] = {v: float(strategy._venue_mtm_equity(v, {})) for v in venues}
        if diag_err is not None:
            log["diagnostics_write_error"] = diag_err
        for opt_k in ("strategy_ref", "strategy_source_sha256", "strategy_params_sha256"):
            if spec.get(opt_k) is not None:
                log[opt_k] = spec[opt_k]
        _write_log(job_dir, log)
    finally:
        if getattr(strategy, "runtime_error", None) is None:
            engine.dispose()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated Nautilus Trader execution runner.")
    parser.add_argument("--job", required=True, help="Path to parent-staged job/ directory.")
    raw_job = Path(os.path.abspath(parser.parse_args(argv).job))
    job_dir: Path | None = None
    try:
        if raw_job.parent.is_symlink():
            raise _ConfigError(f"output_record_dir parent path must not be a symlink: {raw_job.parent}")
        if raw_job.is_symlink():
            raise _ConfigError(f"job directory path must not be a symlink: {raw_job}")
        job_dir = raw_job.resolve()
        _run_job(job_dir)
    except (_ConfigError, KeyError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"nautilus runner config error: {exc}", file=sys.stderr)
        return EXIT_CONFIG_ERROR
    except Exception as exc:
        msg = f"nautilus runner runtime error: {exc}"
        print(msg, file=sys.stderr)
        if job_dir is not None and job_dir.is_dir():
            try:
                _write_log(job_dir, {"error": msg})
            except _ConfigError:
                pass
        return EXIT_RUNTIME_ERROR
    return EXIT_SUCCESS


if __name__ == "__main__":
    raise SystemExit(main())
