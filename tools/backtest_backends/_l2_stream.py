"""Neutral read-only streaming L2 orderbook cursor shared by engines and verifier."""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
import math
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from utils.slots.contracts import quantize_qty_to_step

_L2_SEQ_COLS = ("sequence", "seq", "update_id")


@dataclass(frozen=True)
class _L2BookSnapshot:
    ts_ns: int
    seq: int | None
    bids: tuple[tuple[float, float], ...]
    asks: tuple[tuple[float, float], ...]
    avail_ns: int | None = None


def _apply_book_state(
    latest: dict[str, list[Any]], inst: str, b_ts: int, seq: int | None, av_ns: int, bids: Any, asks: Any,
) -> bool:
    cur = latest.get(inst)
    is_newer = (
        cur is None
        or (seq is not None and cur[1] is not None and seq > cur[1])
        or ((seq is None or cur[1] is None) and b_ts > cur[0])
    )
    if is_newer:
        latest[inst] = [b_ts, seq, av_ns, [[p, s] for p, s in bids], [[p, s] for p, s in asks]]
    return is_newer


def _top_of_book_with_ts_state(
    latest: Mapping[str, list[Any]], inst: str, *, qty_eps: float = 1e-12,
) -> tuple[float | None, float | None, int | None]:
    if (book := latest.get(inst)) is None:
        return None, None, None
    best_bid = next((float(lv[0]) for lv in book[3] if lv[1] > qty_eps), None)
    best_ask = next((float(lv[0]) for lv in book[4] if lv[1] > qty_eps), None)
    return best_bid, best_ask, int(book[0])


def _sweep_book_state(
    latest: Mapping[str, list[Any]], inst: str, side: str, qty: float, *,
    commit: bool = True, allow_partial: bool = False, qty_step: float | None = None,
    qty_eps: float = 1e-12, limit_price: float | None = None, err_cls: Any = ValueError,
) -> tuple[float, float, float]:
    if limit_price is not None:
        if isinstance(limit_price, bool) or not isinstance(limit_price, Real) or not math.isfinite(float(limit_price)) or float(limit_price) <= 0.0:
            raise err_cls(f"Invalid limit_price: {limit_price!r}")
        lim = float(limit_price)
    else:
        lim = None
    if (book := latest.get(inst)) is None:
        raise err_cls(f"No causal orderbook_l2 snapshot for {inst}")
    if not (raw_levels := [lv for lv in (book[4] if side == "BUY" else book[3]) if lv[1] > qty_eps]):
        return 0.0, 0.0, 0.0
    ref_px = raw_levels[0][0]
    levels = raw_levels if lim is None else [lv for lv in raw_levels if (lv[0] <= lim if side == "BUY" else lv[0] >= lim)]
    if not levels:
        return 0.0, 0.0, ref_px
    avail, fill_q = math.fsum(lv[1] for lv in levels), float(qty)
    if fill_q <= qty_eps:
        return 0.0, 0.0, ref_px
    if fill_q > avail + qty_eps:
        if not allow_partial:
            return 0.0, 0.0, ref_px
        if (fill_q := float(quantize_qty_to_step(avail, qty_step, rounding="floor")) if qty_step is not None else avail) <= qty_eps:
            return 0.0, 0.0, ref_px
    rem, notional = fill_q, 0.0
    for lv in levels:
        take = min(rem, lv[1])
        notional += take * lv[0]
        rem -= take
        if commit:
            lv[1] = max(0.0, lv[1] - take)
        if rem <= qty_eps:
            break
    return fill_q, notional / fill_q, ref_px


class L2BookMirror:
    """Independent O(#instruments) L2 book state mirrored from a single ``L2OrderbookStream`` pass."""

    def __init__(self, *, err_cls: Any = ValueError) -> None:
        self._err = err_cls
        self._latest: dict[str, list[Any]] = {}

    def apply(self, inst: str, b_ts: int, seq: int | None, av_ns: int, bids: Any, asks: Any) -> bool:
        return _apply_book_state(self._latest, inst, b_ts, seq, av_ns, bids, asks)

    def has_snapshot(self, inst: str) -> bool:
        return inst in self._latest

    def top_of_book(self, inst: str, *, qty_eps: float = 1e-12) -> tuple[float | None, float | None]:
        return self.top_of_book_with_ts(inst, qty_eps=qty_eps)[:2]

    def top_of_book_with_ts(
        self, inst: str, *, qty_eps: float = 1e-12,
    ) -> tuple[float | None, float | None, int | None]:
        return _top_of_book_with_ts_state(self._latest, inst, qty_eps=qty_eps)

    def snapshot_tops(self, *, qty_eps: float = 1e-12) -> dict[str, tuple[float | None, float | None]]:
        return {inst: self.top_of_book(inst, qty_eps=qty_eps) for inst in self._latest}

    def sweep(
        self, inst: str, side: str, qty: float, *, commit: bool = True, allow_partial: bool = False,
        qty_step: float | None = None, qty_eps: float = 1e-12, limit_price: float | None = None,
    ) -> tuple[float, float, float]:
        return _sweep_book_state(
            self._latest, inst, side, qty, commit=commit, allow_partial=allow_partial,
            qty_step=qty_step, qty_eps=qty_eps, limit_price=limit_price, err_cls=self._err,
        )


class L2OrderbookStream:
    """O(#instruments)-memory streaming L2 cursor ordered by avail_ns with exact VWAP depth consumption."""

    def __init__(
        self,
        source: Path | Mapping[str, Sequence[_L2BookSnapshot]],
        *,
        err_cls: Any = ValueError,
        mirror: L2BookMirror | None = None,
    ) -> None:
        self._err = ValueError if err_cls is None else err_cls
        self._mirror = mirror
        self._latest: dict[str, list[Any]] = {}
        self._seen: dict[str, list[Any]] = {}
        self._last_avail_ns: int | None = None
        self._same_ts_ns: int | None = None
        self._same_ts_queue: dict[str, list[tuple[int, int | None, int, Any, Any]]] = {}
        self._same_ts_stepped: set[str] = set()
        self._it = self._iter_parquet(source) if isinstance(source, Path) else self._iter_mapping(source)
        self._pending = next(self._it, None)

    def _fval(self, raw: Any, label: str, *, pos: bool = False) -> float:
        if raw is None or isinstance(raw, bool) or not isinstance(raw, (Real, Decimal)) or not math.isfinite(float(raw)):
            raise self._err(f"orderbook_l2 {label}: invalid numeric {raw!r}")
        if (pos and (v := float(raw)) <= 0.0) or (not pos and (v := float(raw)) < 0.0):
            raise self._err(f"orderbook_l2 {label}: out of range {v!r}")
        return v

    def _ival(self, raw: Any, label: str, min_val: int | None = None) -> int:
        if raw is None or pd.isna(raw) or isinstance(raw, bool) or not isinstance(raw, Integral) or (min_val is not None and int(raw) < min_val):
            raise self._err(f"orderbook_l2 {label}: invalid integer {raw!r}")
        return int(raw)

    def _iter_mapping(self, books: Mapping[str, Sequence[_L2BookSnapshot]]) -> Iterator[tuple[str, int, int | None, int, Any, Any]]:
        for av_ns, ts_ns, inst, seq, bids, asks in sorted(
            ((max(b.ts_ns, b.avail_ns if b.avail_ns is not None else b.ts_ns), b.ts_ns, i, b.seq, b.bids, b.asks) for i, seqs in books.items() for b in seqs),
            key=lambda x: (x[0], x[1], x[2]),
        ):
            yield (inst, ts_ns, seq, av_ns, bids, asks)

    def _iter_parquet(self, path: Path) -> Iterator[tuple[str, int, int | None, int, Any, Any]]:
        pf = pq.ParquetFile(path)
        cols = set(pf.schema_arrow.names)
        seq_col = next((c for c in _L2_SEQ_COLS if c in cols), None)
        wide = {"bid_prices", "bid_sizes", "ask_prices", "ask_sizes"}.issubset(cols)
        long_fmt = {"side", "price", "size"}.issubset(cols)
        has_lvl, has_av = "level" in cols, "available_at_utc" in cols
        if not {"instrument_id", "timestamp_utc"}.issubset(cols) or seq_col is None or not (wide or long_fmt):
            raise self._err("orderbook_l2 missing required columns")

        def clock(batch: pa.RecordBatch, name: str) -> np.ndarray:
            col = batch.column(name)
            if pa.types.is_timestamp(col.type):
                if col.null_count:
                    raise self._err(f"orderbook_l2 invalid {name}")
                try:
                    ns = col.cast(pa.timestamp("ns", tz=col.type.tz)).cast(pa.int64()).to_numpy()
                except pa.ArrowInvalid:
                    # Preserve pandas' error for timestamps outside the nanosecond range.
                    return pd.DatetimeIndex(col.to_pandas()).as_unit("ns").asi8
                if (ns == pd.NaT.value).any():
                    raise self._err(f"orderbook_l2 invalid {name}")
                return ns
            # The legacy text parser infers a format per 1024 rows.
            chunks = []
            for offset in range(0, len(col), 1024):
                parsed = pd.to_datetime(col.slice(offset, 1024).to_pandas(), utc=True, errors="coerce")
                if parsed.isna().any():
                    raise self._err(f"orderbook_l2 invalid {name}")
                chunks.append(pd.DatetimeIndex(parsed).as_unit("ns").asi8)
            return np.concatenate(chunks)

        fields = ("bid_prices", "bid_sizes", "ask_prices", "ask_sizes") if wide else ("side", "price", "size")
        if has_lvl and not wide:
            fields += ("level",)
        active: dict[str, list[Any]] = {}
        for batch in pf.iter_batches(batch_size=65536):
            if not batch.num_rows:
                continue
            ts_arr = clock(batch, "timestamp_utc")
            av_arr = clock(batch, "available_at_utc") if has_av else None
            df = batch.select(["instrument_id", seq_col, *fields]).to_pandas()
            cols = {c: df[c].tolist() for c in df}
            for i, raw_inst in enumerate(cols["instrument_id"]):
                inst, ts_ns, seq = str(raw_inst).strip(), int(ts_arr[i]), self._ival(cols[seq_col][i], "sequence")
                av_ns = max(ts_ns, int(av_arr[i])) if av_arr is not None else ts_ns
                if wide:
                    bp, bs, ap, asz = (cols[c][i] for c in fields)
                    if not all(isinstance(x, (list, tuple, np.ndarray)) for x in (bp, bs, ap, asz)) or len(bp) != len(bs) or len(ap) != len(asz):
                        raise self._err(f"orderbook_l2 {inst}: expected equal-length level sequences")
                    yield (
                        inst, ts_ns, seq, av_ns,
                        tuple(sorted(((self._fval(p, f"{inst}.bp", pos=True), self._fval(s, f"{inst}.bs")) for p, s in zip(bp, bs)), reverse=True)),
                        tuple(sorted(((self._fval(p, f"{inst}.ap", pos=True), self._fval(s, f"{inst}.as")) for p, s in zip(ap, asz)))),
                    )
                    continue
                if (side := str(cols["side"][i]).strip().lower()) not in ("bid", "ask"):
                    raise self._err(f"orderbook_l2 {inst}: invalid side {side!r}")
                px, sz = self._fval(cols["price"][i], f"{inst}.price", pos=True), self._fval(cols["size"][i], f"{inst}.size")
                for old_i in sorted((k for k, v in active.items() if k != inst and (v[2], v[0], k) < (av_ns, ts_ns, inst)), key=lambda k: (active[k][2], active[k][0], k)):
                    oc = active.pop(old_i)
                    yield (old_i, oc[0], oc[1], oc[2], tuple(sorted(oc[3], reverse=True)), tuple(sorted(oc[4])))
                if (cur := active.get(inst)) is not None and cur[0] != ts_ns:
                    oc = active.pop(inst)
                    yield (inst, oc[0], oc[1], oc[2], tuple(sorted(oc[3], reverse=True)), tuple(sorted(oc[4])))
                    cur = None
                if cur is None:
                    active[inst] = cur = [ts_ns, seq, av_ns, [], [], set()]
                else:
                    if cur[1] != seq:
                        raise self._err(f"orderbook_l2 conflicting sequence for {inst} at {ts_ns}")
                    cur[2] = max(cur[2], av_ns)
                if has_lvl:
                    if (lk := (side, self._ival(cols["level"][i], f"{inst}.level", 0))) in cur[5]:
                        raise self._err(f"orderbook_l2 duplicate level {lk} for {inst}")
                    cur[5].add(lk)
                (cur[3] if side == "bid" else cur[4]).append((px, sz))
        for inst, cur in sorted(active.items(), key=lambda kv: (kv[1][2], kv[1][0], kv[0])):
            yield (inst, cur[0], cur[1], cur[2], tuple(sorted(cur[3], reverse=True)), tuple(sorted(cur[4])))

    def _record_monotonic(self, inst: str, b_ts: int, seq: int | None, av_ns: int) -> None:
        if self._last_avail_ns is not None and av_ns < self._last_avail_ns:
            raise self._err(f"orderbook_l2 unsorted available_at_utc for {inst}: {av_ns} < {self._last_avail_ns}")
        self._last_avail_ns = av_ns
        st = self._seen.get(inst)
        if seq is None:
            if st is not None and b_ts <= st[3]:
                raise self._err(f"orderbook_l2 out-of-order ts for {inst}: {b_ts} <= {st[3]}")
            self._seen[inst] = [0, 0, b_ts, b_ts, {}]
            return
        if st is None:
            self._seen[inst] = [seq, seq, b_ts, b_ts, {}]
            return
        lo_s, hi_s, lo_t, hi_t, ooo = st
        if (lo_s <= seq <= hi_s) or (seq in ooo):
            raise self._err(f"orderbook_l2 duplicate sequence for {inst}: ({b_ts}, {seq})")
        if seq == hi_s + 1:
            succ = min((k for k in ooo if k > seq), default=None)
            if b_ts <= hi_t or (succ is not None and b_ts >= ooo[succ]):
                raise self._err(f"orderbook_l2 out-of-order ts for {inst}: ({b_ts}, {seq})")
            hi_s, hi_t = seq, b_ts
            while (hi_s + 1) in ooo:
                nxt_t = ooo.pop(hi_s + 1)
                if nxt_t <= hi_t:
                    raise self._err(f"orderbook_l2 out-of-order ts for {inst}: ({nxt_t}, {hi_s + 1})")
                hi_s, hi_t = hi_s + 1, nxt_t
        elif seq == lo_s - 1:
            pred = max((k for k in ooo if k < seq), default=None)
            if b_ts >= lo_t or (pred is not None and b_ts <= ooo[pred]):
                raise self._err(f"orderbook_l2 out-of-order ts for {inst}: ({b_ts}, {seq})")
            lo_s, lo_t = seq, b_ts
            while (lo_s - 1) in ooo:
                prv_t = ooo.pop(lo_s - 1)
                if prv_t >= lo_t:
                    raise self._err(f"orderbook_l2 out-of-order ts for {inst}: ({prv_t}, {lo_s - 1})")
                lo_s, lo_t = lo_s - 1, prv_t
        elif seq > hi_s + 1:
            pred = max((k for k in ooo if hi_s < k < seq), default=None)
            succ = min((k for k in ooo if k > seq), default=None)
            if b_ts <= (hi_t if pred is None else ooo[pred]) or (succ is not None and b_ts >= ooo[succ]):
                raise self._err(f"orderbook_l2 out-of-order ts for {inst}: ({b_ts}, {seq})")
            ooo[seq] = b_ts
        else:
            pred = max((k for k in ooo if k < seq), default=None)
            succ = min((k for k in ooo if seq < k < lo_s), default=None)
            if b_ts >= (lo_t if succ is None else ooo[succ]) or (pred is not None and b_ts <= ooo[pred]):
                raise self._err(f"orderbook_l2 out-of-order ts for {inst}: ({b_ts}, {seq})")
            ooo[seq] = b_ts
        st[0], st[1], st[2], st[3] = lo_s, hi_s, lo_t, hi_t

    def _check_closed_sequences(self) -> None:
        for inst, st in self._seen.items():
            if st[4]:
                raise self._err(f"orderbook_l2 sequence gap for {inst}: unclosed {sorted(st[4])} outside [{st[0]}, {st[1]}]")

    def _apply_book(self, inst: str, b_ts: int, seq: int | None, av_ns: int, bids: Any, asks: Any) -> bool:
        return _apply_book_state(self._latest, inst, b_ts, seq, av_ns, bids, asks)

    def _flush_same_ts(self) -> None:
        if self._same_ts_ns is None:
            return
        for inst, items in self._same_ts_queue.items():
            for b_ts, seq, av_ns, bids, asks in items:
                self._apply_book(inst, b_ts, seq, av_ns, bids, asks)
        self._same_ts_queue.clear()
        self._same_ts_stepped.clear()
        self._same_ts_ns = None

    def advance_to(self, ts_ns: int) -> None:
        if self._same_ts_ns is not None:
            if self._same_ts_ns <= ts_ns:
                self._flush_same_ts()
            else:
                return
        while self._pending is not None and self._pending[3] <= ts_ns:
            inst, b_ts, seq, av_ns, bids, asks = self._pending
            self._record_monotonic(inst, b_ts, seq, av_ns)
            self._apply_book(inst, b_ts, seq, av_ns, bids, asks)
            if self._mirror is not None:
                self._mirror.apply(inst, b_ts, seq, av_ns, bids, asks)
            self._pending = next(self._it, None)

    def stage_same_ts(self, ts_ns: int) -> None:
        """Advance strictly before ``ts_ns`` and stage all snapshots with ``avail_ns == ts_ns`` per instrument."""
        if self._same_ts_ns == ts_ns:
            return
        self.advance_to(ts_ns - 1)
        self._same_ts_ns = ts_ns
        self._same_ts_queue.clear()
        self._same_ts_stepped.clear()
        while self._pending is not None and self._pending[3] == ts_ns:
            inst, b_ts, seq, av_ns, bids, asks = self._pending
            self._record_monotonic(inst, b_ts, seq, av_ns)
            self._same_ts_queue.setdefault(inst, []).append((b_ts, seq, av_ns, bids, asks))
            if self._mirror is not None:
                self._mirror.apply(inst, b_ts, seq, av_ns, bids, asks)
            self._pending = next(self._it, None)

    def step_same_ts(self, inst: str) -> bool:
        """Apply the next genuinely newer staged snapshot for ``inst`` at the staged ``avail_ns``."""
        q = self._same_ts_queue.get(inst)
        while q:
            b_ts, seq, av_ns, bids, asks = q.pop(0)
            if self._apply_book(inst, b_ts, seq, av_ns, bids, asks):
                self._same_ts_stepped.add(inst)
                return True
        return False

    def validate_remaining(self) -> None:
        self._flush_same_ts()
        while self._pending is not None:
            self._record_monotonic(self._pending[0], self._pending[1], self._pending[2], self._pending[3])
            self._pending = next(self._it, None)
        self._check_closed_sequences()

    def has_snapshot(self, inst: str) -> bool:
        return inst in self._latest

    def next_avail_ns(self) -> int | None:
        return self._pending[3] if self._pending is not None else None

    def top_of_book(self, inst: str, *, qty_eps: float = 1e-12) -> tuple[float | None, float | None]:
        """Return strictly causal (best_bid, best_ask) with positive remaining depth, or (None, None)."""
        return self.top_of_book_with_ts(inst, qty_eps=qty_eps)[:2]

    def top_of_book_with_ts(
        self, inst: str, *, qty_eps: float = 1e-12,
    ) -> tuple[float | None, float | None, int | None]:
        """Keep the latest visible snapshot's observation time even when both sides are exhausted."""
        return _top_of_book_with_ts_state(self._latest, inst, qty_eps=qty_eps)

    def sweep(
        self, inst: str, side: str, qty: float, *, commit: bool = True, allow_partial: bool = False,
        qty_step: float | None = None, qty_eps: float = 1e-12, limit_price: float | None = None,
    ) -> tuple[float, float, float]:
        return _sweep_book_state(
            self._latest, inst, side, qty, commit=commit, allow_partial=allow_partial,
            qty_step=qty_step, qty_eps=qty_eps, limit_price=limit_price, err_cls=self._err,
        )


__all__ = ["L2BookMirror", "L2OrderbookStream", "_L2BookSnapshot", "_L2_SEQ_COLS"]
