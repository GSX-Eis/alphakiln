"""Deterministic USDT-margined linear perpetual backtest engine."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR
import heapq
import json
import math
from numbers import Integral, Real
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from targets._contracts.manifest import verify_deploy_manifest
from targets.signal_export.exporter import TARGET_POSITIONS_JSONL_FILENAME, TARGET_POSITIONS_PARQUET_FILENAME
from tools.backtest_backends._l2_stream import L2OrderbookStream
from tools.backtest_backends._slippage import normalize_slippage_overrides, resolve_effective_slippage
from tools.backtest_backends.crypto_perp_native.strategy import (
    CryptoPerpStrategy, InstrumentView, LiquidationEvent, OrderResult, PerpContext, PitEvent, PositionView, freeze_value,
)
from tools.backtest_backends.registry import BacktestBackendError
from tools.backtest_backends.snapshot import (
    BacktestSnapshotResult, SNAPSHOT_ROLE_BARS, SNAPSHOT_ROLE_FUNDING_RATES,
    SNAPSHOT_ROLE_MARK_AND_INDEX_BARS, SNAPSHOT_ROLE_ORDERBOOK_L2, SNAPSHOT_ROLE_PIT_EVENTS,
    _complete_bars, read_backtest_snapshot_manifest, resolve_backtest_snapshot_tables,
)
from utils.contracts.execution_record import (
    BackendId, ISOLATED_INSURANCE_SHORTFALL_EPS, ISOLATED_LIQUIDATION_ACCOUNTING_V1, TABLE_SCHEMAS,
    write_execution_record,
)
from utils.contracts.execution_rules import ExecutionRuleSet, funding_settlement_hour_matches
from utils.local_outputs import write_json
from utils.session_calendar import calendar_annual_sessions
from utils.slots.contracts import (
    InstrumentSpec, UNSUPPORTED_INSTRUMENT_KINDS, UNSUPPORTED_PNL_MODELS, quantize_order_qty, quantize_qty_to_step, to_decimal,
)

ENGINE_VERSION = "0.1.0"
_QTY_EPS = Decimal("1e-12")
_BANKRUPT_EPS = 1e-12
_MARK_OHLC = frozenset({"open", "high", "low", "mark_open", "mark_high", "mark_low"})


@dataclass(frozen=True)
class CryptoPerpConfig:
    initial_capital: float = 1_000_000.0
    margin_mode: Literal["isolated", "cross"] = "isolated"
    leverage: float = 1.0
    target_weight_basis: Literal["notional", "margin"] = "notional"
    fee_rate: float = 0.0
    slippage_rate: float = 0.0
    liquidation_fee_rate: float = 0.005
    l2_insufficient_depth_policy: Literal["partial", "reject"] = "partial"
    l2_reference_price: Literal["bbo_directional", "mid"] = "bbo_directional"
    slippage_overrides: Mapping[Any, Any] | None = None
    venue_capitals: Mapping[str, float] | None = None
    default_margin_rate: float = 0.1
    default_maintenance_margin_rate: float = 0.05
    missing_execution_bar_policy: Literal["hold", "raise"] = "hold"


@dataclass(frozen=True)
class CryptoPerpRunResult:
    record_dir: Path
    diagnostics_path: Path | None
    diagnostics: dict[str, int]
    venue_equities: dict[str, float]
    backend_version: str = ENGINE_VERSION


@dataclass
class _Pos:
    qty: Decimal = Decimal("0")
    avg_entry: float = 0.0
    iso_margin: float = 0.0
    opened_ns: int = -1
    exposure_ns: int = -1
    exposure_at_close: bool = False


def _fin(raw: Any, label: str, *, pos: bool = False, nonneg: bool = False) -> float:
    if raw is None or isinstance(raw, bool) or not isinstance(raw, Real) or not math.isfinite(float(raw)):
        raise BacktestBackendError(f"{label}: expected finite number, got {raw!r}")
    v = float(raw)
    if (pos and v <= 0.0) or (nonneg and v < 0.0):
        raise BacktestBackendError(f"{label}: out of range ({v!r})")
    return v


def _ts_ns(series: pd.Series, label: str) -> np.ndarray:
    if (parsed := pd.to_datetime(series, utc=True, errors="coerce")).isna().any():
        raise BacktestBackendError(f"{label}: invalid or null UTC timestamp")
    return pd.DatetimeIndex(parsed).as_unit("ns").asi8


def _norm_cell(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, pd.Timestamp):
        return None if pd.isna(val) else val.isoformat()
    if isinstance(val, np.ndarray):
        return [_norm_cell(x) for x in val.tolist()]
    if isinstance(val, (list, tuple)):
        return [_norm_cell(x) for x in val]
    if isinstance(val, Mapping):
        return {str(k): _norm_cell(v) for k, v in val.items()}
    if isinstance(val, np.generic):
        val = val.item()
    if isinstance(val, float) and (math.isnan(val) or not math.isfinite(val)):
        return None if math.isnan(val) else val
    return val


def _load_pit_events(
    pe_df: pd.DataFrame, *, first_start: int, last_end: int, diag: dict[str, int],
) -> dict[int, tuple[PitEvent, ...]]:
    cols = set(pe_df.columns)
    if missing := {"event_ts_utc", "available_at_utc"} - cols:
        raise BacktestBackendError(f"pit_events missing required column(s): {sorted(missing)}")
    if pe_df.empty:
        return {}
    ev_arr, av_arr = _ts_ns(pe_df["event_ts_utc"], "pit_events.event_ts_utc"), _ts_ns(pe_df["available_at_utc"], "pit_events.available_at_utc")
    extra_cols = sorted(c for c in pe_df.columns if c not in ("event_ts_utc", "available_at_utc"))
    seen_ids: dict[tuple[int, int, str], tuple[str | None, str]] = {}
    records: list[tuple[int, int, int, str, int, PitEvent]] = []
    for i in range(len(pe_df)):
        ev_ns, av_ns = int(ev_arr[i]), int(av_arr[i])
        if av_ns < ev_ns:
            raise BacktestBackendError(f"pit_events row {i}: available_at_utc ({av_ns}) < event_ts_utc ({ev_ns})")
        eff_ns = max(ev_ns, av_ns)
        if not (first_start <= eff_ns < last_end):
            continue
        raw_inst = _norm_cell(pe_df["instrument_id"].iat[i]) if "instrument_id" in cols else None
        inst_id = str(raw_inst).strip() if raw_inst is not None and str(raw_inst).strip() else None
        raw_eid = _norm_cell(pe_df["event_id"].iat[i]) if "event_id" in cols else None
        event_id = str(raw_eid).strip() if raw_eid is not None and str(raw_eid).strip() else None
        raw_payload = {c: _norm_cell(pe_df[c].iat[i]) for c in extra_cols}
        if event_id is not None:
            payload_key = json.dumps(raw_payload, sort_keys=True, separators=(",", ":"), default=str)
            dkey = (eff_ns, ev_ns, event_id)
            if (prev := seen_ids.get(dkey)) is not None:
                if prev != (inst_id, payload_key):
                    raise BacktestBackendError(f"Conflicting duplicate pit_events for event_id={event_id!r} at eff_ns={eff_ns}")
                diag["duplicate_pit_events_skipped"] = diag.get("duplicate_pit_events_skipped", 0) + 1
                continue
            seen_ids[dkey] = (inst_id, payload_key)
        ev = PitEvent(ev_ns, av_ns, eff_ns, inst_id, event_id, freeze_value(raw_payload))
        records.append((eff_ns, ev_ns, 0 if event_id is not None else 1, event_id or "", 0 if event_id is not None else i, ev))
    records.sort(key=lambda r: r[:5])
    grouped: dict[int, list[PitEvent]] = {}
    for rec in records:
        grouped.setdefault(rec[0], []).append(rec[5])
    return {k: tuple(v) for k, v in grouped.items()}


def _build_arrow_table(rows: list[dict[str, Any]], name: str) -> pa.Table:
    schema = TABLE_SCHEMAS[name]
    if rows:
        return pa.Table.from_pylist(rows, schema=schema)
    return pa.table({f.name: pa.array([], type=f.type) for f in schema}, schema=schema)


class _CallbackGuard:
    """Scoped callback bridge enforcing PerpContext expiry outside active callbacks."""

    __slots__ = ("_sim", "_cur_s", "_ts_ns", "_allow_orders", "_active")

    def __init__(self, sim: _CryptoPerpSimulation, cur_s: str, ts_ns: int, *, allow_orders: bool) -> None:
        self._sim, self._cur_s, self._ts_ns, self._allow_orders, self._active = sim, cur_s, ts_ns, allow_orders, True

    def deactivate(self) -> None:
        self._active = False

    def _require_active(self) -> None:
        if not self._active:
            raise BacktestBackendError("Expired PerpContext context cannot be used outside its active callback")

    def wallet(self, venue: str | None = None) -> float:
        self._require_active()
        return self._sim._wallet[self._sim._resolve_venue_arg(venue)]

    def free_margin(self, venue: str | None = None) -> float:
        self._require_active()
        return self._sim._free_margin_at(venue, self._ts_ns)

    def position(self, cid: str) -> PositionView:
        self._require_active()
        c = str(cid).strip()
        if c not in self._sim._meta:
            raise KeyError(f"Unknown instrument {cid!r}")
        p = self._sim._pos[c]
        named = sorted((g, float(q)) for g, q in self._sim._group_pos[c].items() if g is not None and abs(q) > _QTY_EPS)
        return PositionView(c, float(p.qty), float(p.avg_entry), float(p.iso_margin), int(p.opened_ns), MappingProxyType(dict(named)))

    def spec(self, cid: str) -> InstrumentView:
        self._require_active()
        c = str(cid).strip()
        if c not in self._sim._inst_views:
            raise KeyError(f"Unknown instrument {cid!r}")
        return self._sim._inst_views[c]

    def tob(self, cid: str) -> tuple[float | None, float | None]:
        return self.tob_with_ts(cid)[:2]

    def tob_with_ts(self, cid: str) -> tuple[float | None, float | None, int | None]:
        self._require_active()
        c = str(cid).strip()
        if self._sim._l2 is not None and c in self._sim._meta:
            return self._sim._l2.top_of_book_with_ts(c)
        return None, None, None

    def mark(self, cid: str) -> float | None:
        self._require_active()
        c = str(cid).strip()
        return float(self._sim._last_mark[c][4]) if c in self._sim._last_mark else None

    def timer(self, target_ns: int) -> None:
        self._require_active()
        self._sim._schedule_timer(self._ts_ns, target_ns)

    def submit(
        self, cid: str, side: str, qty: float, *, leg_id: str | None = None,
        spread_group_id: str | None = None, reduce_only: bool = False, limit_price: float | None = None,
    ) -> OrderResult:
        self._require_active()
        return self._sim._submit_order(
            self._cur_s, self._ts_ns, self._allow_orders, cid, side, qty,
            leg_id=leg_id, spread_group_id=spread_group_id, reduce_only=reduce_only, limit_price=limit_price,
        )


class _CryptoPerpSimulation:
    """Deterministic USDT-margined linear perpetual simulator."""

    # --- 1. State & Ledger Initialization ---

    def __init__(
        self, *, record_dir: str | Path, snapshot_dir: str | Path | BacktestSnapshotResult, signal_pack: str | Path,
        slot: Any, contract_specs: Mapping[str, Any], rules: ExecutionRuleSet | None, config: CryptoPerpConfig | None,
        bundle_hash: str, signal_file_sha256: str, snapshot_manifest_sha256: str, backend_config_sha256: str,
        diagnostics_path: str | Path | None, strategy: CryptoPerpStrategy | None,
        strategy_source_sha256: str | None, strategy_params_sha256: str | None,
    ) -> None:
        self._record_dir, self._slot, self._rules = record_dir, slot, rules
        self._cfg, self._strategy, self._diagnostics_path = config or CryptoPerpConfig(), strategy, diagnostics_path
        self._record_meta: dict[str, Any] = {
            "bundle_hash": bundle_hash, "signal_file_sha256": signal_file_sha256,
            "snapshot_manifest_sha256": snapshot_manifest_sha256, "backend_config_sha256": backend_config_sha256,
            "strategy_source_sha256": strategy_source_sha256, "strategy_params_sha256": strategy_params_sha256,
        }
        self._ov_contract, self._ov_side = self._validate_config_and_rules()
        self._snap_path = snapshot_dir.snapshot_dir if isinstance(snapshot_dir, BacktestSnapshotResult) else Path(snapshot_dir)
        manifest = read_backtest_snapshot_manifest(self._snap_path)
        self._by_role = resolve_backtest_snapshot_tables(manifest.tables)
        if SNAPSHOT_ROLE_MARK_AND_INDEX_BARS not in self._by_role:
            raise BacktestBackendError("crypto_perp_native requires snapshot role='mark_and_index_bars'; refusing fallback to trade close")
        self._use_l2 = (rules.fill_model.kind == "l2_orderbook") if rules is not None else (SNAPSHOT_ROLE_ORDERBOOK_L2 in self._by_role)
        if strategy is not None and (not self._use_l2 or SNAPSHOT_ROLE_ORDERBOOK_L2 not in self._by_role):
            raise BacktestBackendError("crypto_perp_native event-driven --strategy-ref mode requires fill_model='l2_orderbook' and snapshot role='orderbook_l2'")
        if self._use_l2 and SNAPSHOT_ROLE_ORDERBOOK_L2 not in self._by_role:
            raise BacktestBackendError("fill_model='l2_orderbook' requires snapshot role='orderbook_l2'")
        self._use_close_px = rules is not None and rules.fill_model.kind == "bar_close"

        sig_df = self._load_signal_pack(Path(signal_pack))
        self._cids = sorted({str(v).strip() for v in sig_df["instrument_id"].tolist() if pd.notna(v) and str(v).strip()})
        if not self._cids:
            raise BacktestBackendError("Signal pack contains no instruments")

        self._cal = slot.calendar
        view = str(manifest.pit_metadata.get("view") or getattr(getattr(slot, "bar_feed", None), "view", "ETH"))
        self._sessions = [s.strftime("%Y-%m-%d") for s in self._cal.sessions(manifest.date_window["start"], manifest.date_window["label_end"])]
        self._sess_bounds = {
            s: (int(pd.Timestamp(so.segments[0][0]).tz_convert("UTC").value), int(pd.Timestamp(so.segments[-1][1]).tz_convert("UTC").value))
            for s in self._sessions if (so := self._cal.session_on(s, view)) is not None and so.segments
        }
        self._first_start, self._last_end = self._sess_bounds[self._sessions[0]][0], self._sess_bounds[self._sessions[-1]][1]
        self._base_ccy = str(getattr(getattr(slot, "market_db_profile", None), "currency", None) or "USDT").strip().upper()

        self._meta, self._venues, self._wallet = self._init_instruments_and_venues(contract_specs)
        self._diag = {
            k: 0 for k in (
                "liquidation_count", "margin_clipped_events", "below_min_qty_events", "below_min_notional_events",
                "step_rounded_to_zero_events", "l2_depth_rejected_events", "duplicate_funding_rows_skipped",
            )
        }
        self._bars_map, self._bars_by_end = self._load_bars()
        self._mark_ev, self._fund_ev = self._load_marks(), self._load_funding()
        self._sig_ev, self._pit_ev = self._index_signals(sig_df), self._load_pit()
        l2_path = (self._snap_path / self._by_role[SNAPSHOT_ROLE_ORDERBOOK_L2][0][1]["relpath"]) if self._use_l2 else None
        if self._strategy is not None:
            self._preflight_event_mode(l2_path)
        self._l2 = L2OrderbookStream(l2_path, err_cls=BacktestBackendError) if l2_path is not None else None

        self._pos: dict[str, _Pos] = {c: _Pos() for c in self._cids}
        self._group_pos: dict[str, dict[str | None, Decimal]] = {c: {} for c in self._cids}
        self._last_mark: dict[str, tuple[int, int, float, float, float]] = {}
        self._bankrupted: set[str] = set()
        self._inst_views = {
            c: InstrumentView(
                c, self._meta[c]["venue"], self._meta[c]["mult"], self._meta[c]["qty_step"],
                self._meta[c]["min_qty"], self._meta[c]["min_notional"], self._meta[c]["imr"], self._meta[c]["mmr"],
            )
            for c in self._cids
        }
        self._init_venue_caps = MappingProxyType({v: float(self._wallet[v]) for v in self._venues})
        self._fills_rows: list[dict[str, Any]] = []
        self._cf_rows: list[dict[str, Any]] = []
        self._dp_rows: list[dict[str, Any]] = []
        self._eq_rows: list[dict[str, Any]] = []
        self._cost_rows: list[dict[str, Any]] = []
        self._fill_seq, self._cf_seq, self._prev_eq = 0, 0, self._cfg.initial_capital
        self._sess_idx, self._s_comm, self._s_slip, self._s_fill, self._sess_mark = 0, [], [], set(), set()
        self._scheduled_ts: set[int] = {*self._mark_ev, *self._fund_ev, *self._sig_ev, *(eb for _, eb in self._sess_bounds.values()), *self._pit_ev}
        # Include bars of omitted instruments: an existing position has an implicit zero target.
        self._close_batches: dict[int, set[int]] = {}
        if self._use_close_px:
            for (_, start), bar in self._bars_map.items():
                if start in self._sig_ev:
                    self._close_batches.setdefault(bar[4], set()).add(start)
            self._scheduled_ts.update(self._close_batches)
        self._ts_heap: list[int] = sorted(self._scheduled_ts)
        heapq.heapify(self._ts_heap)

    def _validate_config_and_rules(self) -> tuple[dict[str, float], dict[tuple[str, str], float]]:
        cfg, rules = self._cfg, self._rules
        if cfg.missing_execution_bar_policy not in ("hold", "raise"):
            raise BacktestBackendError(f"Unsupported missing_execution_bar_policy: {cfg.missing_execution_bar_policy!r}")
        if self._strategy is not None and not isinstance(self._strategy, CryptoPerpStrategy):
            raise BacktestBackendError(f"strategy must inherit from CryptoPerpStrategy, got {type(self._strategy).__name__}")
        if (
            cfg.margin_mode not in ("isolated", "cross")
            or cfg.l2_insufficient_depth_policy not in ("partial", "reject")
            or cfg.l2_reference_price not in ("bbo_directional", "mid")
        ):
            raise BacktestBackendError(
                f"Unsupported crypto_perp_native config: {cfg.margin_mode!r}/{cfg.l2_insufficient_depth_policy!r}/{cfg.l2_reference_price!r}"
            )
        for key, pos_flag in (("initial_capital", True), ("leverage", True), ("fee_rate", False), ("slippage_rate", False), ("liquidation_fee_rate", False)):
            _fin(getattr(cfg, key), key, pos=pos_flag, nonneg=not pos_flag)
        if float(cfg.slippage_rate) >= 1.0:
            raise BacktestBackendError(f"slippage_rate must be < 1.0, got {cfg.slippage_rate!r}")
        ov_contract, ov_side = normalize_slippage_overrides(cfg.slippage_overrides, err_cls=BacktestBackendError)
        if rules is not None:
            bad_k = (set(rules.defaults) | {v.get("instrument_kind") for v in rules.contracts.values() if isinstance(v, Mapping)}) & UNSUPPORTED_INSTRUMENT_KINDS
            if bad_k:
                raise BacktestBackendError(f"crypto_perp_native rejects unsupported instrument_kind: {sorted(bad_k)}")
            if (
                rules.carry_model.kind == "borrow_dividend" or rules.margin_model.kind not in ("isolated_cross_mmr", "futures_margin")
                or rules.margin_model.liquidation_price_source != "mark_price" or rules.price_limit_model.enabled
                or rules.fill_model.t_plus != 0 or rules.fee_model.stamp_duty_sell_rate > 0.0
            ):
                raise BacktestBackendError(
                    f"crypto_perp_native rejects unsupported rule model: carry={rules.carry_model.kind!r}, "
                    f"margin={rules.margin_model.kind!r}/{rules.margin_model.liquidation_price_source!r}"
                )
        return ov_contract, ov_side

    @staticmethod
    def _load_signal_pack(pack_path: Path) -> pd.DataFrame:
        if TARGET_POSITIONS_PARQUET_FILENAME in {e.path for e in verify_deploy_manifest(pack_path).artifacts}:
            return pd.read_parquet(pack_path / TARGET_POSITIONS_PARQUET_FILENAME)
        lines = (pack_path / TARGET_POSITIONS_JSONL_FILENAME).read_text(encoding="utf-8").splitlines()
        return pd.DataFrame([json.loads(ln) for ln in lines if ln.strip()])

    def _init_instruments_and_venues(self, contract_specs: Mapping[str, Any]) -> tuple[dict[str, dict[str, Any]], list[str], dict[str, float]]:
        meta, missing_venue, slot, rules, cfg = {}, [], self._slot, self._rules, self._cfg
        for cid in self._cids:
            sp = contract_specs.get(cid) or (slot.universe.instrument_spec(cid) if hasattr(getattr(slot, "universe", None), "instrument_spec") else None)
            pnl_m, ikind = getattr(sp, "pnl_model", None) or "linear", getattr(sp, "instrument_kind", None)
            if pnl_m in UNSUPPORTED_PNL_MODELS or ikind in UNSUPPORTED_INSTRUMENT_KINDS or (ikind is not None and ikind != "linear_perp"):
                raise BacktestBackendError(f"crypto_perp_native fail-closed on {cid}: pnl_model={pnl_m!r}, instrument_kind={ikind!r}")
            if (sc := getattr(sp, "settlement_currency", None)) is not None and str(sc).strip() and str(sc).strip().upper() != self._base_ccy:
                raise BacktestBackendError(f"crypto_perp_native fail-closed on {cid}: settlement_currency={sc!r} != {self._base_ccy!r}")
            spec_v, id_v = str(getattr(sp, "venue", None) or "").strip(), (cid.rsplit(".", 1)[1].strip() if "." in cid else "")
            if spec_v and id_v and spec_v.upper() != id_v.upper():
                raise BacktestBackendError(f"{cid}: venue {spec_v!r} conflicts with instrument_id suffix {id_v!r}")
            if not spec_v and not id_v:
                raise BacktestBackendError(f"{cid}: unknown venue (missing contract_specs.venue and instrument_id suffix)")
            if not spec_v:
                missing_venue.append(cid)
            r = rules.resolve(cid, slot=slot, instrument_kind="linear_perp", product_root=getattr(sp, "product_root", None)) if rules is not None else None
            raw_ls = None if isinstance(sp, InstrumentSpec) else getattr(sp, "lot_size", None)
            raw_qs = getattr(sp, "qty_step", None)
            if raw_ls is not None and (isinstance(raw_ls, bool) or not isinstance(raw_ls, Integral) or int(raw_ls) < 1):
                raise BacktestBackendError(f"{cid}.lot_size: invalid lot_size {raw_ls!r}")
            if raw_qs is not None:
                qs = _fin(raw_qs, f"{cid}.qty_step", pos=True)
                if raw_ls is not None and to_decimal(qs) != Decimal(int(raw_ls)):
                    raise BacktestBackendError(f"{cid}: conflicting qty_step ({qs}) and lot_size ({int(raw_ls)})")
            elif raw_ls is not None:
                qs = float(int(raw_ls))
            else:
                raw_r_qs = r.qty_step if r is not None else None
                qs = _fin(1.0 if raw_r_qs is None else raw_r_qs, f"{cid}.qty_step", pos=True)
            imr = _fin(r.margin_rate if r is not None else cfg.default_margin_rate, f"{cid}.imr", pos=True)
            mmr = _fin((r.maintenance_margin_rate if r.maintenance_margin_rate is not None else r.margin_rate) if r is not None else cfg.default_maintenance_margin_rate, f"{cid}.mmr", pos=True)
            if mmr > imr or imr > 1.0:
                raise BacktestBackendError(f"{cid}: invalid margin rates imr={imr}, mmr={mmr}")
            raw_mult = getattr(sp, "multiplier", None)
            if raw_mult is None:
                raw_mult = getattr(sp, "contract_multiplier", None)
            if raw_mult is None and r is not None:
                raw_mult = r.point_value
            raw_mq = getattr(sp, "min_qty", None)
            if raw_mq is None and r is not None:
                raw_mq = r.min_qty
            raw_mn = getattr(sp, "min_notional", None)
            if raw_mn is None and r is not None:
                raw_mn = r.min_notional
            meta[cid] = {
                "venue": spec_v or id_v,
                "mult": _fin(1.0 if raw_mult is None else raw_mult, f"{cid}.mult", pos=True),
                "qty_step": qs,
                "min_qty": _fin(qs if raw_mq is None else raw_mq, f"{cid}.min_qty", pos=True),
                "min_notional": _fin(0.0 if raw_mn is None else raw_mn, f"{cid}.min_notional", nonneg=True),
                "imr": imr, "mmr": mmr, "rule": r,
            }
        active_venues = sorted({m["venue"] for m in meta.values()})
        if (cfg.venue_capitals is not None or len(active_venues) > 1) and missing_venue:
            raise BacktestBackendError(f"Multi-venue / venue_capitals mode requires explicit venue for: {missing_venue}")
        if cfg.venue_capitals is not None:
            if set(active_venues) - set(cfg.venue_capitals):
                raise BacktestBackendError(f"venue_capitals missing active venue(s): {sorted(set(active_venues) - set(cfg.venue_capitals))}")
            wallet = {str(v).strip(): _fin(cap, f"venue_capitals[{v!r}]", pos=True) for v, cap in cfg.venue_capitals.items()}
            if not math.isclose(math.fsum(wallet.values()), cfg.initial_capital, rel_tol=1e-9, abs_tol=1e-6):
                raise BacktestBackendError("sum(venue_capitals) must equal initial_capital")
            venues = sorted(wallet)
        else:
            if len(active_venues) > 1:
                raise BacktestBackendError(f"Multi-venue backtest ({active_venues}) requires explicit venue_capitals")
            venues, wallet = active_venues, {active_venues[0]: cfg.initial_capital}
        return meta, venues, wallet

    def _load_bars(self) -> tuple[dict[tuple[str, int], tuple[float, float, float, float, int]], dict[tuple[str, int], tuple[float, float, float, float, int]]]:
        bars_map, bars_by_end = {}, {}
        if self._use_l2:
            return bars_map, bars_by_end
        bars_df = pd.concat([
            _complete_bars(pq.read_table(self._snap_path / info["relpath"]).to_pandas())
            for _, info in self._by_role[SNAPSHOT_ROLE_BARS]
        ], ignore_index=True)
        b_ts = _ts_ns(bars_df["timestamp_utc"], "bars.timestamp_utc")
        b_end = _ts_ns(bars_df["end_utc"], "bars.end_utc") if "end_utc" in bars_df.columns else None
        if self._use_close_px and b_end is None:
            raise BacktestBackendError("fill_model='bar_close' requires bars.end_utc")
        for i, r in enumerate(bars_df.itertuples(index=False)):
            if (cid := str(r.instrument_id).strip()) not in self._meta:
                continue
            s_ns, e_ns = int(b_ts[i]), int(b_end[i]) if b_end is not None else int(b_ts[i])
            tup = (float(getattr(r, "open", r.close)), float(r.low), float(r.high), float(r.close), e_ns)
            bars_map[(cid, s_ns)] = tup
            if b_end is not None:
                bars_by_end[(cid, e_ns)] = tup
        return bars_map, bars_by_end

    def _load_marks(self) -> dict[int, list[tuple[int, int, str, float, float, float]]]:
        m_df = pq.read_table(self._snap_path / self._by_role[SNAPSHOT_ROLE_MARK_AND_INDEX_BARS][0][1]["relpath"]).to_pandas()
        m_df = _complete_bars(m_df)
        mcols, mc = set(m_df.columns), next((c for c in ("mark_close", "close") if c in m_df.columns), None)
        if not {"instrument_id", "timestamp_utc"}.issubset(mcols) or mc is None or ((_MARK_OHLC & mcols) and "end_utc" not in mcols):
            raise BacktestBackendError("mark_and_index_bars missing required columns or end_utc")
        ml, mh = next((c for c in ("mark_low", "low") if c in mcols), mc), next((c for c in ("mark_high", "high") if c in mcols), mc)
        ms = _ts_ns(m_df["timestamp_utc"], "mark.ts")
        me = _ts_ns(m_df["end_utc"], "mark.end") if "end_utc" in mcols else None
        ma = _ts_ns(m_df["available_at_utc"], "mark.avail") if "available_at_utc" in mcols else None
        mark_ev: dict[int, list[tuple[int, int, str, float, float, float]]] = {}
        prices = {c: m_df[c].tolist() for c in {mc, ml, mh}}
        for i, raw_inst in enumerate(m_df["instrument_id"].tolist()):
            if (cid := str(raw_inst).strip()) not in self._meta:
                continue
            s_ns, e_ns = int(ms[i]), (int(me[i]) if me is not None else int(ms[i]))
            if me is not None and e_ns <= s_ns:
                raise BacktestBackendError(f"mark_and_index_bars end_utc <= timestamp_utc for {cid}")
            if (eff_ns := max(e_ns, int(ma[i])) if ma is not None else e_ns) <= self._last_end:
                c_px = _fin(prices[mc][i], f"mark.{mc}", pos=True)
                lo_px = _fin(prices[ml][i], f"mark.{ml}", pos=True) if ml != mc and pd.notna(prices[ml][i]) else c_px
                hi_px = _fin(prices[mh][i], f"mark.{mh}", pos=True) if mh != mc and pd.notna(prices[mh][i]) else c_px
                mark_ev.setdefault(eff_ns, []).append((e_ns, s_ns, cid, lo_px, hi_px, c_px))
        return mark_ev

    def _load_funding(self) -> dict[int, dict[str, float]]:
        fund_ev: dict[int, dict[str, float]] = {}
        rules = self._rules
        if (rules is not None and rules.carry_model.kind == "none") or SNAPSHOT_ROLE_FUNDING_RATES not in self._by_role:
            return fund_ev
        f_df = pq.read_table(self._snap_path / self._by_role[SNAPSHOT_ROLE_FUNDING_RATES][0][1]["relpath"]).to_pandas()
        if f_df.empty:
            return fund_ev
        fts = _ts_ns(f_df["settlement_ts_utc" if "settlement_ts_utc" in f_df.columns else "timestamp_utc"], "funding_rates.ts")
        fav = _ts_ns(f_df["available_at_utc"], "funding_rates.avail") if "available_at_utc" in f_df.columns else None
        allowed_h = rules.carry_model.settlement_hours if (rules is not None and rules.carry_model.kind == "funding_rate") else None
        rates = f_df["funding_rate"].tolist()
        for i, raw_inst in enumerate(f_df["instrument_id"].tolist()):
            cid, ts_ns = str(raw_inst).strip(), int(fts[i])
            if cid not in self._meta or not funding_settlement_hour_matches(ts_ns, allowed_h) or not (self._first_start <= ts_ns < self._last_end):
                continue
            if fav is not None and int(fav[i]) > ts_ns:
                raise BacktestBackendError(f"funding_rates {cid}: available_at_utc ({int(fav[i])}) > settlement ({ts_ns})")
            rate, bkt = _fin(rates[i], f"funding_rate[{cid}]"), fund_ev.setdefault(ts_ns, {})
            if cid in bkt and not math.isclose(bkt[cid], rate, rel_tol=0.0, abs_tol=1e-15):
                raise BacktestBackendError(f"Conflicting duplicate funding_rate for ({cid}, {ts_ns})")
            self._diag["duplicate_funding_rows_skipped"] += int(cid in bkt)
            bkt[cid] = rate
        return fund_ev

    def _index_signals(self, sig_df: pd.DataFrame) -> dict[int, dict[str, tuple[float, str | None, str | None]]]:
        sig_ts, sig_ev = _ts_ns(sig_df["timestamp_utc"], "signals.timestamp_utc"), {}
        for i, r in enumerate(sig_df.itertuples(index=False)):
            cid, raw_ns = str(r.instrument_id).strip(), int(sig_ts[i])
            raw_leg, raw_sg = getattr(r, "leg_id", None), getattr(r, "spread_group_id", None)
            sig_ev.setdefault(raw_ns, {})[cid] = (
                float(r.target_weight),
                str(raw_leg) if raw_leg is not None and not pd.isna(raw_leg) else None,
                str(raw_sg) if raw_sg is not None and not pd.isna(raw_sg) else None,
            )
        return sig_ev

    def _load_pit(self) -> dict[int, tuple[PitEvent, ...]]:
        if self._strategy is None or SNAPSHOT_ROLE_PIT_EVENTS not in self._by_role:
            return {}
        pe_df = pq.read_table(self._snap_path / self._by_role[SNAPSHOT_ROLE_PIT_EVENTS][0][1]["relpath"]).to_pandas()
        return _load_pit_events(pe_df, first_start=self._first_start, last_end=self._last_end, diag=self._diag)

    def _preflight_event_mode(self, l2_path: Path | None) -> None:
        assert l2_path is not None
        if missing_m := sorted(set(self._cids) - {row[2] for rows in self._mark_ev.values() for row in rows}):
            raise BacktestBackendError(f"crypto_perp_native event-driven mode missing mark_and_index_bars coverage for: {missing_m}")
        l2_schema = set(pq.ParquetFile(l2_path).schema_arrow.names)
        l2_cols = ["instrument_id", "timestamp_utc", *(["available_at_utc"] if "available_at_utc" in l2_schema else [])]
        l2_cov_df, l2_cids = pq.read_table(l2_path, columns=l2_cols).to_pandas(), set()
        if not l2_cov_df.empty:
            l2_ts_arr = _ts_ns(l2_cov_df["timestamp_utc"], "orderbook_l2.timestamp_utc")
            l2_av_arr = _ts_ns(l2_cov_df["available_at_utc"], "orderbook_l2.available_at_utc") if "available_at_utc" in l2_cov_df.columns else l2_ts_arr
            l2_cids = {str(c).strip() for c, ok in zip(l2_cov_df["instrument_id"].tolist(), np.maximum(l2_ts_arr, l2_av_arr) < self._last_end) if ok and pd.notna(c)}
        if missing_l2 := sorted(set(self._cids) - l2_cids):
            raise BacktestBackendError(f"crypto_perp_native event-driven mode missing orderbook_l2 coverage for: {missing_l2}")

    # --- 2. L2 / Bar Execution, Slippage & Margin Clipping ---

    def _fee(self, cid: str, qty_abs: float, px: float, is_close: bool) -> float:
        m = self._meta[cid]
        if (rule := m["rule"]) is None:
            return qty_abs * px * m["mult"] * self._cfg.fee_rate
        return qty_abs * (rule.fee_close if is_close else rule.fee_open) * (1.0 if rule.fee_mode == "per_lot" else px * m["mult"])

    def _apply_slippage(self, base_px: float, cid: str, side: str) -> float:
        rate = resolve_effective_slippage(cid, side, float(self._cfg.slippage_rate), self._ov_contract, self._ov_side)
        if side == "SELL" and rate >= 1.0:
            raise BacktestBackendError(f"{cid}: SELL slippage rate must be < 1.0, got {rate!r}")
        return base_px * (1.0 + rate) if side == "BUY" else base_px * (1.0 - rate)

    def _valuation_price(self, cid: str, ts_ns: int, pre_tob: Mapping[str, tuple[float | None, float | None]] | None = None) -> float:
        if self._use_l2:
            if cid in self._last_mark:
                return self._last_mark[cid][4]
            assert self._l2 is not None
            b, a = pre_tob[cid] if (pre_tob is not None and cid in pre_tob) else self._l2.top_of_book(cid)
            if b is not None and a is not None:
                return 0.5 * (b + a)
            raise BacktestBackendError(f"Missing causal valuation price (mark or L2 mid) for {cid} at {ts_ns}")
        if self._use_close_px and (cid, ts_ns) in self._bars_by_end:
            return self._bars_by_end[(cid, ts_ns)][3]
        if not self._use_close_px and (cid, ts_ns) in self._bars_map:
            return self._bars_map[(cid, ts_ns)][0]
        if cid in self._last_mark:
            return self._last_mark[cid][4]
        raise BacktestBackendError(f"Missing causal mark/bar price for {cid} at {ts_ns}")

    def _apply_fill(
        self, cid: str, delta: Decimal, px: float, ref_px: float, ts_ns: int, s_str: str,
        *, liq: bool = False, leg: str | None = None, sg: str | None = None,
    ) -> tuple[str, float, float]:
        p, m, iso = self._pos[cid], self._meta[cid], self._cfg.margin_mode == "isolated"
        v, mult, old_q, new_q = m["venue"], m["mult"], p.qty, p.qty + delta
        wallet_before = self._wallet[v]
        pre_iso_margin = p.iso_margin
        cq = Decimal("0") if (old_q == 0 or old_q * delta > 0) else min(abs(old_q), abs(delta))
        realized = (1.0 if old_q > 0 else -1.0) * float(cq) * (px - p.avg_entry) * mult if cq > 0 else 0.0
        fv = (self._fee(cid, float(cq), px, True) if cq > 0 else 0.0) + (self._fee(cid, float(abs(delta) - cq), px, False) if abs(delta) > cq else 0.0)
        self._wallet[v] += realized - fv
        if new_q == 0:
            p.qty, p.avg_entry, p.iso_margin, p.opened_ns = Decimal("0"), 0.0, 0.0, -1
            p.exposure_ns, p.exposure_at_close = -1, False
        elif old_q == 0 or old_q * new_q < 0:
            p.qty, p.avg_entry, p.iso_margin, p.opened_ns = new_q, px, (abs(float(new_q)) * px * mult * m["imr"] if iso else 0.0), ts_ns
            p.exposure_ns = ts_ns
            p.exposure_at_close = ts_ns == self._sess_bounds[s_str][1]
        elif abs(new_q) > abs(old_q):
            # Preserve the strategy's opening time but reset risk for the enlarged position.
            p.exposure_ns = ts_ns
            p.exposure_at_close = ts_ns == self._sess_bounds[s_str][1]
            p.avg_entry = (abs(float(old_q)) * p.avg_entry + abs(float(delta)) * px) / abs(float(new_q))
            p.qty, p.iso_margin = new_q, (p.iso_margin + abs(float(delta)) * px * mult * m["imr"] if iso else 0.0)
        else:
            p.iso_margin, p.qty = (p.iso_margin * abs(float(new_q)) / abs(float(old_q)) if iso else 0.0), new_q
        self._fill_seq += 1
        self._s_fill.add(cid)
        self._s_comm.append(fv)
        self._s_slip.append(abs(px - ref_px) * abs(float(delta)) * mult)
        fid = f"{'liq-close-' if liq else 'f-'}{self._fill_seq:06d}"
        self._fills_rows.append({
            "fill_id": fid, "timestamp_utc": pd.Timestamp(ts_ns, unit="ns", tz="UTC"), "instrument_id": cid,
            "side": "BUY" if delta > 0 else "SELL", "qty": abs(float(delta)), "price": px, "multiplier": mult,
            "fee": fv, "leg_id": leg, "spread_group_id": sg, "fill_kind": "liquidation_close" if liq else "regular",
        })
        lf = 0.0
        if liq:
            lf = abs(float(delta)) * px * mult * self._cfg.liquidation_fee_rate
            self._cf_seq += 1
            self._diag["liquidation_count"] += 1
            self._cf_rows.append({
                "cashflow_id": f"cf-liq-{self._cf_seq:06d}", "timestamp_utc": pd.Timestamp(ts_ns, unit="ns", tz="UTC"),
                "session_date": s_str, "instrument_id": cid, "venue": v, "kind": "liquidation",
                "amount": -lf, "currency": self._base_ccy, "fx_rate_to_base": 1.0,
            })
            shortfall = -math.fsum((pre_iso_margin, realized, -fv, -lf)) if iso else 0.0
            if iso and shortfall > ISOLATED_INSURANCE_SHORTFALL_EPS:
                self._wallet[v] = math.fsum((wallet_before, realized, -fv, -lf, shortfall))
                self._cf_seq += 1
                self._cf_rows.append({
                    "cashflow_id": f"cf-ins-{self._cf_seq:06d}", "timestamp_utc": pd.Timestamp(ts_ns, unit="ns", tz="UTC"),
                    "session_date": s_str, "instrument_id": cid, "venue": v, "kind": "insurance_fund",
                    "amount": shortfall, "currency": self._base_ccy, "fx_rate_to_base": 1.0,
                })
            else:
                self._wallet[v] = math.fsum((wallet_before, realized, -fv, -lf))
        return fid, fv, lf

    def _eval_open_margin(
        self, cid: str, side: str, sign: Decimal, old_q: Decimal, is_flip: bool, close_q: Decimal, oq: Decimal,
        base_free: float, val_c: float, base_px: float, base_ref_px: float, limit_price: float | None,
    ) -> tuple[bool, float, float]:
        tq = close_q + oq
        if tq <= _QTY_EPS:
            return True, base_ref_px, base_ref_px
        m = self._meta[cid]
        if self._use_l2:
            assert self._l2 is not None
            sfq, evwap, rpx = self._l2.sweep(cid, side, float(tq), commit=False, allow_partial=False, limit_price=limit_price)
            if sfq + 1e-12 < float(tq) or evwap <= 0.0:
                return False, 0.0, 0.0
            epx = self._apply_slippage(evwap, cid, side)
        else:
            epx, rpx = base_px, base_ref_px
        avail_f = base_free + (((1.0 if old_q > 0 else -1.0) * float(close_q) * (epx - self._pos[cid].avg_entry) * m["mult"] - self._fee(cid, float(close_q), epx, True)) if is_flip else 0.0)
        open_fee = self._fee(cid, float(oq), epx, False)
        im_ok = float(oq) * epx * m["mult"] * m["imr"] + open_fee <= max(0.0, avail_f) + 1e-12
        if im_ok and self._use_l2 and self._cfg.margin_mode == "cross" and oq > _QTY_EPS:
            im_ok = avail_f + float(sign) * float(oq) * (val_c - epx) * m["mult"] - float(oq) * val_c * m["mult"] * m["imr"] - open_fee >= -1e-12
        return im_ok, epx, rpx

    def _clip_margin(
        self, cid: str, side: str, eff_delta: Decimal, ref_px: float, px: float, ts_ns: int,
        *, pre_tob: Mapping[str, tuple[float | None, float | None]] | None = None, limit_price: float | None = None,
    ) -> tuple[Decimal, float, float]:
        old_q, m, v = self._pos[cid].qty, self._meta[cid], self._meta[cid]["venue"]
        if old_q != 0 and old_q * eff_delta < 0 and abs(eff_delta) <= abs(old_q):
            return eff_delta, px, ref_px
        sign, step_d = (Decimal("1") if eff_delta > 0 else Decimal("-1")), Decimal(str(m["qty_step"]))
        is_flip = old_q != 0 and old_q * (old_q + eff_delta) < 0
        close_q, max_open = (abs(old_q) if is_flip else Decimal("0")), (abs(old_q + eff_delta) if (old_q == 0 or is_flip) else abs(eff_delta))
        if self._cfg.margin_mode == "isolated":
            base_free, val_c = self._wallet[v] - math.fsum(self._pos[c].iso_margin for c in self._cids if self._meta[c]["venue"] == v and (not is_flip or c != cid)), 0.0
        else:
            vm = {c: self._valuation_price(c, ts_ns, pre_tob) for c in self._cids if self._meta[c]["venue"] == v and self._pos[c].qty != 0}
            if self._use_l2:
                assert self._l2 is not None
                b_c, a_c = pre_tob[cid] if (pre_tob is not None and cid in pre_tob) else self._l2.top_of_book(cid)
                val_c = vm[cid] if cid in vm else (self._last_mark[cid][4] if cid in self._last_mark else (0.5 * (b_c + a_c) if (b_c is not None and a_c is not None) else ref_px))
            else:
                val_c = 0.0
            base_free = (
                self._wallet[v]
                + math.fsum(float(self._pos[c].qty) * (vm[c] - self._pos[c].avg_entry) * self._meta[c]["mult"] for c in vm if (not is_flip or c != cid))
                - math.fsum(abs(float(self._pos[c].qty)) * vm[c] * self._meta[c]["mult"] * self._meta[c]["imr"] for c in vm if (not is_flip or c != cid))
            )
        orig_px, orig_ref_px = px, ref_px
        ok, px, ref_px = self._eval_open_margin(cid, side, sign, old_q, is_flip, close_q, max_open, base_free, val_c, orig_px, orig_ref_px, limit_price)
        if not ok:
            self._diag["margin_clipped_events"] += 1
            lo, hi = 0, int((max_open / step_d).to_integral_value(rounding=ROUND_FLOOR))
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if self._eval_open_margin(cid, side, sign, old_q, is_flip, close_q, step_d * mid, base_free, val_c, orig_px, orig_ref_px, limit_price)[0]:
                    lo = mid
                else:
                    hi = mid - 1
            ok, px, ref_px = self._eval_open_margin(cid, side, sign, old_q, is_flip, close_q, step_d * lo, base_free, val_c, orig_px, orig_ref_px, limit_price)
            eff_delta = (close_q + (step_d * lo if ok else Decimal("0"))) * sign
        return eff_delta, px, ref_px

    def _raw_target_qty(self, tw: float, eq_v: float, rpx: float, m: Mapping[str, Any], cur_q: Decimal, v: str) -> Decimal:
        if self._cfg.margin_mode == "isolated" and eq_v <= 0.0:
            return cur_q if (tw != 0.0 and cur_q != 0 and (tw > 0.0) == (cur_q > 0)) else Decimal("0")
        if v in self._bankrupted or eq_v <= 0.0:
            return Decimal("0")
        return (to_decimal(tw) * to_decimal(eq_v) * to_decimal(self._cfg.leverage)) / (
            to_decimal(rpx) * to_decimal(m["mult"]) * (to_decimal(m["imr"]) if self._cfg.target_weight_basis == "margin" else Decimal("1"))
        )

    def _quantize_signal_delta(self, cid: str, tw: float, eq_v: float, ref_px: float) -> Decimal | None:
        m = self._meta[cid]
        raw_t = self._raw_target_qty(tw, eq_v, ref_px, m, self._pos[cid].qty, m["venue"])
        qr = quantize_order_qty(
            raw_t, current_qty=self._pos[cid].qty, qty_step=m["qty_step"], min_qty=m["min_qty"],
            min_notional=m["min_notional"], exec_price=ref_px, contract_multiplier=m["mult"],
        )
        if qr.rejected:
            self._diag[f"{qr.reject_reason}_events"] = self._diag.get(f"{qr.reject_reason}_events", 0) + 1
            return None
        return qr.qty - self._pos[cid].qty

    def _check_missing_bars(self, raw_ns: int) -> None:
        for cid in self._cids:
            if cid not in self._sig_ev[raw_ns] and self._pos[cid].qty == 0:
                continue
            if (cid, raw_ns) not in self._bars_map:
                if self._cfg.missing_execution_bar_policy == "raise":
                    raise BacktestBackendError(f"Missing execution bar for {cid} at {raw_ns}")
                self._diag["missing_execution_bar_events"] = self._diag.get("missing_execution_bar_events", 0) + 1

    def _fill_minimum_rejection(self, cid: str, delta: Decimal, px: float) -> str | None:
        """Check the executable change before consuming depth. A flip opens only its residual."""
        old_q, m = self._pos[cid].qty, self._meta[cid]
        final_q = old_q + delta
        if abs(final_q) <= _QTY_EPS:
            return None
        qty = float(abs(final_q) if old_q * final_q < 0 else abs(delta))
        if qty + 1e-12 < m["min_qty"]:
            reason = "below_min_qty"
        elif qty * px * m["mult"] + 1e-12 < m["min_notional"]:
            reason = "below_min_notional"
        else:
            return None
        self._diag[f"{reason}_events"] += 1
        return reason

    def _execute_signals(self, cur_s: str, ts_ns: int, raw_ns: int, liq_now: set[str]) -> None:
        sigs, plan = self._sig_ev[raw_ns], []
        pre_tob = {c: self._l2.top_of_book(c) for c in self._cids} if (self._use_l2 and self._l2 is not None) else {}
        for cid in self._cids:
            if cid in liq_now or (cid not in sigs and self._pos[cid].qty == 0):
                continue
            if self._use_l2:
                if cid not in sigs and pre_tob[cid] == (None, None):
                    continue
            else:
                bar = self._bars_map.get((cid, raw_ns))
                if bar is None or (self._use_close_px and bar[4] != ts_ns):
                    continue
            tw, leg, sg = sigs.get(cid, (0.0, None, None))
            m, v = self._meta[cid], self._meta[cid]["venue"]
            eq_v = self._venue_equity(v, {c: self._valuation_price(c, ts_ns, pre_tob) for c in self._cids if self._meta[c]["venue"] == v and self._pos[c].qty != 0})
            if self._use_l2:
                assert self._l2 is not None
                bid, ask = pre_tob[cid]
                if not self._l2.has_snapshot(cid) or (bid is None and ask is None):
                    raise BacktestBackendError(f"Missing visible causal orderbook_l2 for {cid} at {ts_ns}")
                if self._cfg.l2_reference_price == "mid":
                    if bid is None or ask is None:
                        raise BacktestBackendError(f"Missing two-sided orderbook_l2 for mid reference price on {cid} at {ts_ns}")
                    ref_px = 0.5 * (bid + ask)
                    if (delta := self._quantize_signal_delta(cid, tw, eq_v, ref_px)) is None:
                        continue
                else:
                    if bid is not None and ask is not None:
                        prelim_delta = self._raw_target_qty(tw, eq_v, 0.5 * (bid + ask), m, self._pos[cid].qty, v) - self._pos[cid].qty
                    elif cid in self._last_mark:
                        prelim_delta = self._raw_target_qty(tw, eq_v, self._last_mark[cid][4], m, self._pos[cid].qty, v) - self._pos[cid].qty
                    elif self._pos[cid].qty == 0:
                        prelim_delta = Decimal("0") if (v in self._bankrupted or eq_v <= 0.0 or tw == 0.0) else (Decimal("1") if tw > 0.0 else Decimal("-1"))
                    else:
                        raise BacktestBackendError(f"Missing causal anchor price (L2 mid or mark) for {cid} at {ts_ns}")
                    if abs(prelim_delta) <= _QTY_EPS:
                        continue
                    if (dir_px := ask if prelim_delta > 0 else bid) is None:
                        self._diag["l2_depth_rejected_events"] += 1
                        continue
                    ref_px = dir_px
                    if (delta := self._quantize_signal_delta(cid, tw, eq_v, ref_px)) is None or abs(delta) <= _QTY_EPS or (prelim_delta * delta < 0):
                        continue
            else:
                ref_px = bar[3] if self._use_close_px else bar[0]
                if (delta := self._quantize_signal_delta(cid, tw, eq_v, ref_px)) is None:
                    continue
            if abs(delta) > _QTY_EPS:
                plan.append((0 if (self._pos[cid].qty != 0 and self._pos[cid].qty * delta < 0 and abs(delta) <= abs(self._pos[cid].qty)) else 1, cid, delta, ref_px, leg, sg))
        for _, cid, delta, ref_px, leg, sg in sorted(plan, key=lambda x: (x[0], x[1])):
            m, side, eff_delta = self._meta[cid], ("BUY" if delta > 0 else "SELL"), delta
            sign = Decimal("1") if delta > 0 else Decimal("-1")
            if self._use_l2:
                assert self._l2 is not None
                fq, vwap, ref_px = self._l2.sweep(cid, side, float(abs(eff_delta)), commit=False, allow_partial=(self._cfg.l2_insufficient_depth_policy == "partial"), qty_step=m["qty_step"])
                if fq <= 1e-12:
                    self._diag["l2_depth_rejected_events"] += 1
                    continue
                eff_delta, px = quantize_qty_to_step(fq, m["qty_step"], rounding="floor") * sign, self._apply_slippage(vwap, cid, side)
            else:
                px = self._apply_slippage(ref_px, cid, side)
            eff_delta, px, ref_px = self._clip_margin(cid, side, eff_delta, ref_px, px, ts_ns, pre_tob=pre_tob)
            if abs(eff_delta) <= _QTY_EPS:
                continue
            if self._fill_minimum_rejection(cid, eff_delta, px):
                continue
            if self._use_l2:
                assert self._l2 is not None
                fq, vwap, _ = self._l2.sweep(cid, side, float(abs(eff_delta)), commit=True, allow_partial=False)
                if fq + 1e-12 < float(abs(eff_delta)):
                    self._diag["l2_depth_rejected_events"] += 1
                    continue
                ref_px = vwap
                px = self._apply_slippage(vwap, cid, side)
            self._apply_fill(cid, eff_delta, px, ref_px, ts_ns, cur_s, leg=leg, sg=sg)

    def _submit_order(
        self, cur_s: str, ts_ns: int, allow_orders: bool, cid: str, side: str, qty: float,
        *, leg_id: str | None = None, spread_group_id: str | None = None, reduce_only: bool = False, limit_price: float | None = None,
    ) -> OrderResult:
        if not allow_orders:
            return OrderResult(0.0, 0.0, 0.0, None, "session_closed")
        if (c := str(cid).strip()) not in self._meta:
            return OrderResult(0.0, 0.0, 0.0, None, "unknown_instrument")
        if (side_u := str(side).strip().upper()) not in ("BUY", "SELL"):
            return OrderResult(0.0, 0.0, 0.0, None, "invalid_side")
        if isinstance(qty, bool) or not isinstance(qty, Real) or not math.isfinite(float(qty)) or float(qty) <= 0.0:
            return OrderResult(0.0, 0.0, 0.0, None, "invalid_qty")
        lim: float | None = None
        if limit_price is not None:
            if isinstance(limit_price, bool) or not isinstance(limit_price, Real) or not math.isfinite(float(limit_price)) or float(limit_price) <= 0.0:
                return OrderResult(0.0, 0.0, 0.0, None, "invalid_limit_price")
            lim = float(limit_price)
        m, v = self._meta[c], self._meta[c]["venue"]
        req_q = quantize_qty_to_step(float(qty), m["qty_step"], rounding="floor")
        if req_q <= _QTY_EPS:
            self._diag["step_rounded_to_zero_events"] += 1
            return OrderResult(0.0, 0.0, 0.0, None, "step_rounded_to_zero")
        sign = Decimal("1") if side_u == "BUY" else Decimal("-1")
        delta = req_q * sign
        leg_s = str(leg_id).strip() if leg_id is not None and str(leg_id).strip() else None
        sg_s = str(spread_group_id).strip() if spread_group_id is not None and str(spread_group_id).strip() else None
        old_q, grp_map = self._pos[c].qty, self._group_pos[c]
        grp_q = grp_map.get(sg_s, Decimal("0"))
        other_qs = [q for g, q in grp_map.items() if g != sg_s and abs(q) > _QTY_EPS]
        if reduce_only:
            if old_q == 0 or old_q * delta > 0 or grp_q == 0 or grp_q * delta > 0:
                return OrderResult(0.0, 0.0, 0.0, None, "reduce_only_rejected")
            max_red = quantize_qty_to_step(min(abs(old_q), abs(grp_q)), m["qty_step"], rounding="floor")
            if max_red <= _QTY_EPS:
                return OrderResult(0.0, 0.0, 0.0, None, "reduce_only_rejected")
            if abs(delta) > max_red:
                delta = max_red * sign
        elif other_qs and abs(grp_q + delta) > _QTY_EPS and (other_qs[0] * (grp_q + delta) < 0):
            return OrderResult(0.0, 0.0, 0.0, None, "opposite_direction_shared_position")
        is_close_req = old_q != 0 and old_q * delta < 0 and abs(delta) <= abs(old_q)
        if v in self._bankrupted and not is_close_req:
            return OrderResult(0.0, 0.0, 0.0, None, "venue_bankrupted")
        if self._use_l2:
            assert self._l2 is not None
            if not self._l2.has_snapshot(c):
                self._diag["l2_depth_rejected_events"] += 1
                return OrderResult(0.0, 0.0, 0.0, None, "l2_depth_rejected")
            allow_p = (lim is not None) or (self._cfg.l2_insufficient_depth_policy == "partial")
            fq, vwap, ref_px = self._l2.sweep(c, side_u, float(abs(delta)), commit=False, allow_partial=allow_p, qty_step=m["qty_step"], limit_price=lim)
            if fq <= 1e-12:
                self._diag["l2_depth_rejected_events"] += 1
                has_unlim = lim is not None and self._l2.sweep(c, side_u, float(abs(delta)), commit=False, allow_partial=True, qty_step=m["qty_step"])[0] > 1e-12
                return OrderResult(0.0, 0.0, 0.0, None, "limit_price_no_fill" if has_unlim else "l2_depth_rejected")
            eff_delta, px = quantize_qty_to_step(fq, m["qty_step"], rounding="floor") * sign, self._apply_slippage(vwap, c, side_u)
        else:
            if (bar := (self._bars_by_end if self._use_close_px else self._bars_map).get((c, ts_ns))) is None:
                return OrderResult(0.0, 0.0, 0.0, None, "missing_bar")
            ref_px = bar[3] if self._use_close_px else bar[0]
            if lim is not None and ((side_u == "BUY" and ref_px > lim) or (side_u == "SELL" and ref_px < lim)):
                return OrderResult(0.0, 0.0, 0.0, None, "limit_price_no_fill")
            eff_delta, px = delta, self._apply_slippage(ref_px, c, side_u)
        eff_delta, px, ref_px = self._clip_margin(c, side_u, eff_delta, ref_px, px, ts_ns, limit_price=lim)
        if abs(eff_delta) <= _QTY_EPS:
            return OrderResult(0.0, 0.0, 0.0, None, "insufficient_margin")
        is_close = old_q != 0 and old_q * eff_delta < 0 and abs(eff_delta) <= abs(old_q)
        new_gq = grp_q + eff_delta
        if not (is_close and abs(new_gq) <= _QTY_EPS):
            if reason := self._fill_minimum_rejection(c, eff_delta, px):
                return OrderResult(0.0, 0.0, 0.0, None, reason)
        if self._use_l2:
            assert self._l2 is not None
            fq, vwap, _ = self._l2.sweep(c, side_u, float(abs(eff_delta)), commit=True, allow_partial=False, limit_price=lim)
            if fq + 1e-12 < float(abs(eff_delta)):
                self._diag["l2_depth_rejected_events"] += 1
                return OrderResult(0.0, 0.0, 0.0, None, "l2_depth_rejected")
            ref_px = vwap
            px = self._apply_slippage(vwap, c, side_u)
        fid, fv, _ = self._apply_fill(c, eff_delta, px, ref_px, ts_ns, cur_s, leg=leg_s, sg=sg_s)
        if abs(new_gq) <= _QTY_EPS:
            grp_map.pop(sg_s, None)
        else:
            grp_map[sg_s] = new_gq
        return OrderResult(float(abs(eff_delta)), px, fv, fid, None)

    # --- 3. Funding Settlement ---

    def _settle_funding(self, cur_s: str, ts_ns: int) -> tuple[set[str], set[str]]:
        f_cids, f_venues = set(), set()
        for cid, rate in sorted(self._fund_ev.get(ts_ns, {}).items()):
            if self._pos[cid].qty == 0:
                continue
            if cid not in self._last_mark:
                raise BacktestBackendError(f"Missing causal mark price for funding {cid} at {ts_ns}")
            m = self._meta[cid]
            amt = -float(self._pos[cid].qty) * self._last_mark[cid][4] * m["mult"] * rate
            self._wallet[m["venue"]] += amt
            if self._cfg.margin_mode == "isolated":
                self._pos[cid].iso_margin += amt
            self._cf_seq += 1
            f_cids.add(cid)
            f_venues.add(m["venue"])
            self._cf_rows.append({
                "cashflow_id": f"cf-fund-{self._cf_seq:06d}", "timestamp_utc": pd.Timestamp(ts_ns, unit="ns", tz="UTC"),
                "session_date": cur_s, "instrument_id": cid, "venue": m["venue"], "kind": "funding",
                "amount": amt, "currency": self._base_ccy, "fx_rate_to_base": 1.0,
            })
        return f_cids, f_venues

    # --- 4. Liquidation & Risk Control ---

    def _venue_equity(self, venue: str, marks: Mapping[str, float]) -> float:
        return self._wallet[venue] + math.fsum(
            float(self._pos[c].qty) * (marks[c] - self._pos[c].avg_entry) * self._meta[c]["mult"]
            for c in self._cids if self._meta[c]["venue"] == venue and self._pos[c].qty != 0
        )

    def _liquidation_prices(self, cid: str, active: set[str], ts_ns: int, funded: bool) -> tuple[float, float] | None:
        """Return the adverse trigger and executable close, independently of MTM."""
        mark, p = self._last_mark.get(cid), self._pos[cid]
        if mark is None:
            return None
        end, start, low, high, close = mark
        # The next session's point quote follows the closing fill at the same timestamp.
        if p.exposure_at_close and start == end == p.exposure_ns:
            return close, close
        if end <= p.exposure_ns:
            # A session-close fill can precede funding at the very same instant.
            if funded and p.exposure_at_close and ts_ns == p.exposure_ns == end:
                return close, close
            return None
        if cid in active and start >= p.exposure_ns:
            return (min(low, close) if p.qty > 0 else max(high, close)), close
        return close, close

    def _free_margin_at(self, venue: str | None, ts_ns: int) -> float:
        v = self._resolve_venue_arg(venue)
        if self._cfg.margin_mode == "isolated":
            return float(self._wallet[v] - math.fsum(self._pos[c].iso_margin for c in self._cids if self._meta[c]["venue"] == v))
        ov = [c for c in self._cids if self._meta[c]["venue"] == v and self._pos[c].qty != 0]
        vm = {c: self._valuation_price(c, ts_ns) for c in ov}
        return float(
            self._wallet[v]
            + math.fsum(float(self._pos[c].qty) * (vm[c] - self._pos[c].avg_entry) * self._meta[c]["mult"] for c in ov)
            - math.fsum(abs(float(self._pos[c].qty)) * vm[c] * self._meta[c]["mult"] * self._meta[c]["imr"] for c in ov)
        )

    def _liquidate_instrument(self, cid: str, lpx: float, cur_s: str, ts_ns: int, liq_now: set[str], liq_evs: list[LiquidationEvent]) -> float:
        p, m = self._pos[cid], self._meta[cid]
        sign = 1.0 if p.qty > 0 else -1.0
        l_side, l_qty = ("SELL" if p.qty > 0 else "BUY"), float(abs(p.qty))
        pre_iso, avg_entry, mult = p.iso_margin, p.avg_entry, m["mult"]
        cleared = tuple(sorted(g for g, q in self._group_pos[cid].items() if g is not None and abs(q) > _QTY_EPS))
        if self._use_l2:
            assert self._l2 is not None
            fq, lpx, _ = self._l2.sweep(cid, l_side, l_qty, commit=True, allow_partial=False)
            if fq + 1e-12 < l_qty:
                raise BacktestBackendError(f"Insufficient L2 depth to liquidate {cid}")
        cf_start = len(self._cf_rows)
        fid, fv, lf = self._apply_fill(cid, -p.qty, lpx, lpx, ts_ns, cur_s, liq=True)
        self._group_pos[cid].clear()
        liq_now.add(cid)
        liq_evs.append(LiquidationEvent(ts_ns, cur_s, cid, m["venue"], l_side, l_qty, lpx, fv, lf, fid, cleared))
        capped = any(r["kind"] == "insurance_fund" for r in self._cf_rows[cf_start:])
        return 0.0 if capped else math.fsum((pre_iso, sign * l_qty * (lpx - avg_entry) * mult, -fv, -lf))

    def _run_liquidations(self, cur_s: str, ts_ns: int, active: set[str], f_cids: set[str], f_venues: set[str]) -> tuple[set[str], list[LiquidationEvent]]:
        liq_now, liq_evs = set(), []
        if self._cfg.margin_mode == "isolated":
            free_terms: dict[str, list[float]] = {}
            for cid in self._cids:
                p, m = self._pos[cid], self._meta[cid]
                if p.qty == 0 or (cid not in active and cid not in f_cids):
                    continue
                prices = self._liquidation_prices(cid, active, ts_ns, cid in f_cids)
                if prices is None:
                    continue
                adv, close = prices
                if p.iso_margin + float(p.qty) * (adv - p.avg_entry) * m["mult"] < abs(float(p.qty)) * adv * m["mult"] * m["mmr"]:
                    v = m["venue"]
                    if v not in free_terms:
                        free_terms[v] = [self._wallet[v], *(-self._pos[c].iso_margin for c in self._cids if self._meta[c]["venue"] == v)]
                    free_terms[v].append(self._liquidate_instrument(cid, close, cur_s, ts_ns, liq_now, liq_evs))
            for v in sorted(free_terms):
                if math.fsum(free_terms[v]) <= _BANKRUPT_EPS and not any(self._pos[c].qty != 0 for c in self._cids if self._meta[c]["venue"] == v):
                    self._bankrupted.add(v)
        else:
            for v in self._venues:
                ov = [c for c in self._cids if self._meta[c]["venue"] == v and self._pos[c].qty != 0]
                if not ov or not (any(c in active for c in ov) or v in f_venues):
                    continue
                prices_by_cid = {c: pair for c in ov if (pair := self._liquidation_prices(c, active, ts_ns, v in f_venues)) is not None}
                if len(prices_by_cid) != len(ov):
                    continue
                adverse = {c: pair[0] for c, pair in prices_by_cid.items()}
                eq_adv = self._venue_equity(v, adverse)
                mm_req = math.fsum(abs(float(self._pos[c].qty)) * adverse[c] * self._meta[c]["mult"] * self._meta[c]["mmr"] for c in ov)
                if eq_adv < mm_req:
                    for c in ov:
                        self._liquidate_instrument(c, prices_by_cid[c][1], cur_s, ts_ns, liq_now, liq_evs)
                    if self._wallet[v] <= 0.0:
                        self._bankrupted.add(v)
        return liq_now, liq_evs

    # --- 5. Session Close-Out & 5-Table Archive Export ---

    def _apply_marks(self, rows: list[tuple[int, int, str, float, float, float]], s_start: int) -> set[str]:
        fresh: set[str] = set()
        for e_ns, s_ns, cid, lo, hi, cl in sorted(rows, key=lambda x: (x[0], x[1])):
            if cid not in self._last_mark or (e_ns, s_ns) >= (self._last_mark[cid][0], self._last_mark[cid][1]):
                self._last_mark[cid] = (e_ns, s_ns, lo, hi, cl)
                fresh.add(cid)
                if s_ns >= s_start:
                    self._sess_mark.add(cid)
        return fresh

    def _close_session(self) -> None:
        s_str, eod_marks = self._sessions[self._sess_idx], {}
        for cid in self._cids:
            if self._pos[cid].qty != 0 or cid in self._s_fill:
                if cid not in self._last_mark or cid not in self._sess_mark:
                    raise BacktestBackendError(f"Missing mark_and_index_bars on session {s_str} for {cid}")
                eod_marks[cid] = self._last_mark[cid][4]
                self._dp_rows.append({"session_date": s_str, "instrument_id": cid, "qty": float(self._pos[cid].qty)})
        cur_eq = math.fsum(self._venue_equity(v, eod_marks) for v in self._venues)
        self._eq_rows.append({"timestamp_utc": pd.Timestamp(self._sess_bounds[s_str][1], unit="ns", tz="UTC"), "session_date": s_str, "equity": cur_eq, "pnl": cur_eq - self._prev_eq})
        self._cost_rows.append({"session_date": s_str, "commission": math.fsum(self._s_comm), "slippage": math.fsum(self._s_slip), "other": 0.0})
        self._prev_eq, self._sess_idx = cur_eq, self._sess_idx + 1
        self._s_comm, self._s_slip, self._s_fill, self._sess_mark = [], [], set(), set()

    def _write_outputs(self) -> CryptoPerpRunResult:
        out_dir = write_execution_record(
            self._record_dir,
            fills=_build_arrow_table(self._fills_rows, "fills"), daily_positions=_build_arrow_table(self._dp_rows, "daily_positions"),
            equity=_build_arrow_table(self._eq_rows, "equity"), costs=_build_arrow_table(self._cost_rows, "costs"),
            cashflows=_build_arrow_table(self._cf_rows, "cashflows"), backend_id=BackendId.CRYPTO_PERP_NATIVE,
            backend_version=ENGINE_VERSION, periods_per_year=float(calendar_annual_sessions(self._cal)),
            calendar_id=self._cal.calendar_id,
            liquidation_accounting=(ISOLATED_LIQUIDATION_ACCOUNTING_V1 if self._cfg.margin_mode == "isolated" else None),
            **self._record_meta,
        )
        diag_path = Path(self._diagnostics_path) if self._diagnostics_path is not None else None
        if diag_path is not None:
            write_json(diag_path, self._diag)
        final_marks = {c: self._last_mark[c][4] for c in self._cids if self._pos[c].qty != 0}
        return CryptoPerpRunResult(out_dir, diag_path, self._diag, {v: self._venue_equity(v, final_marks) for v in self._venues})

    # --- 6. Strategy Event Dispatch & Clock ---

    def _resolve_venue_arg(self, venue: str | None) -> str:
        if venue is None:
            if len(self._venues) == 1:
                return self._venues[0]
            raise BacktestBackendError("venue is required in multi-venue mode")
        v_s = str(venue).strip()
        if v_s not in self._wallet:
            raise BacktestBackendError(f"Unknown venue: {venue!r}")
        return v_s

    def _schedule_timer(self, current_ts_ns: int, target_ns: int) -> None:
        if isinstance(target_ns, bool) or not isinstance(target_ns, Integral):
            raise BacktestBackendError(f"schedule_timer requires integer ts_ns, got {target_ns!r}")
        t_i = int(target_ns)
        if t_i <= current_ts_ns:
            raise BacktestBackendError(f"schedule_timer requires ts_ns ({t_i}) > current ts_ns ({current_ts_ns})")
        if t_i <= self._last_end and t_i not in self._scheduled_ts:
            self._scheduled_ts.add(t_i)
            heapq.heappush(self._ts_heap, t_i)

    def _schedule_next_l2(self) -> None:
        if self._strategy is not None and self._l2 is not None:
            nxt = self._l2.next_avail_ns()
            if nxt is not None and self._first_start <= nxt < self._last_end and nxt not in self._scheduled_ts:
                self._scheduled_ts.add(nxt)
                heapq.heappush(self._ts_heap, nxt)

    def _make_context(self, cur_s: str, ts_ns: int, events: tuple[PitEvent, ...], *, allow_orders: bool) -> tuple[PerpContext, _CallbackGuard]:
        guard = _CallbackGuard(self, cur_s, ts_ns, allow_orders=allow_orders)
        ctx = PerpContext(
            ts_ns=ts_ns, session_date=cur_s, initial_capital=self._cfg.initial_capital,
            venue_capitals=self._init_venue_caps, events=events, wallet_fn=guard.wallet,
            free_margin_fn=guard.free_margin, position_fn=guard.position, spec_fn=guard.spec,
            tob_fn=guard.tob, tob_ts_fn=guard.tob_with_ts, mark_fn=guard.mark,
            timer_fn=guard.timer, submit_fn=guard.submit,
        )
        return ctx, guard

    def _dispatch_strategy_events(
        self, cur_s: str, ts_ns: int, liq_evs_prev: list[LiquidationEvent], liq_evs_now: list[LiquidationEvent],
    ) -> None:
        assert self._strategy is not None
        in_sess = self._sess_bounds[cur_s][0] <= ts_ns < self._sess_bounds[cur_s][1]
        for lev in (*liq_evs_prev, *liq_evs_now):
            ctx_l, guard_l = self._make_context(cur_s, ts_ns, (), allow_orders=in_sess)
            try:
                self._strategy.on_liquidation(ctx_l, lev)
            finally:
                guard_l.deactivate()
        if in_sess:
            ctx_s, guard_s = self._make_context(cur_s, ts_ns, self._pit_ev.get(ts_ns, ()), allow_orders=True)
            try:
                self._strategy.on_step(ctx_s)
            finally:
                guard_s.deactivate()

    def run(self) -> CryptoPerpRunResult:
        if self._strategy is not None and self._l2 is not None:
            self._l2.advance_to(self._first_start - 1)
            self._schedule_next_l2()
        while self._ts_heap:
            ts_ns = heapq.heappop(self._ts_heap)
            if ts_ns > self._last_end or self._sess_idx >= len(self._sessions):
                break
            m_up, liq_evs_prev = self._mark_ev.get(ts_ns, []), []
            if self._sess_bounds[self._sessions[self._sess_idx]][1] == ts_ns:  # Prefix-invariant session D close-out before D+1 open
                if self._l2 is not None:
                    self._l2.advance_to(ts_ns - 1)
                cur_s = self._sessions[self._sess_idx]
                fresh_prev = self._apply_marks([r for r in m_up if r[1] < ts_ns], self._sess_bounds[cur_s][0])
                liq_prev, liq_evs_prev = self._run_liquidations(cur_s, ts_ns, fresh_prev, set(), set()) if fresh_prev else (set(), [])
                for raw_ns in sorted(self._close_batches.get(ts_ns, ())):
                    self._execute_signals(cur_s, ts_ns, raw_ns, liq_prev)
                self._close_session()
                if self._sess_idx >= len(self._sessions) or ts_ns < self._sess_bounds[self._sessions[self._sess_idx]][0]:
                    if self._strategy is not None and liq_evs_prev:
                        ctx_closed, guard_closed = self._make_context(cur_s, ts_ns, (), allow_orders=False)
                        try:
                            for lev in liq_evs_prev:
                                self._strategy.on_liquidation(ctx_closed, lev)
                        finally:
                            guard_closed.deactivate()
                    if self._sess_idx < len(self._sessions) and self._l2 is not None:
                        self._l2.advance_to(ts_ns)
                        self._schedule_next_l2()
                    continue
                m_up = [r for r in m_up if r[1] >= ts_ns]
            if self._l2 is not None:
                self._l2.advance_to(ts_ns)
                self._schedule_next_l2()
            cur_s = self._sessions[self._sess_idx]
            fresh = self._apply_marks(m_up, self._sess_bounds[cur_s][0])
            f_cids, f_venues = self._settle_funding(cur_s, ts_ns)
            liq_now, liq_evs_now = self._run_liquidations(cur_s, ts_ns, fresh, f_cids, f_venues) if (fresh or f_cids) else (set(), [])
            if self._strategy is not None:
                self._dispatch_strategy_events(cur_s, ts_ns, liq_evs_prev, liq_evs_now)
            else:
                if ts_ns != self._sess_bounds[cur_s][0]:
                    for raw_ns in sorted(self._close_batches.get(ts_ns, ())):
                        self._execute_signals(cur_s, ts_ns, raw_ns, liq_now)
                if ts_ns in self._sig_ev:
                    if not self._use_l2:
                        self._check_missing_bars(ts_ns)
                    if not self._use_close_px:
                        self._execute_signals(cur_s, ts_ns, ts_ns, liq_now)
        if self._l2 is not None:
            self._l2.validate_remaining()
        return self._write_outputs()


def run_crypto_perp_backtest(
    *, record_dir: str | Path, snapshot_dir: str | Path | BacktestSnapshotResult, signal_pack: str | Path,
    slot: Any, contract_specs: Mapping[str, Any], rules: ExecutionRuleSet | None = None,
    config: CryptoPerpConfig | None = None, bundle_hash: str, signal_file_sha256: str,
    snapshot_manifest_sha256: str, backend_config_sha256: str, diagnostics_path: str | Path | None = None,
    strategy: CryptoPerpStrategy | None = None,
    strategy_source_sha256: str | None = None, strategy_params_sha256: str | None = None,
) -> CryptoPerpRunResult:
    """Run deterministic linear-perpetual simulation and write 5-table execution_record.v2."""
    return _CryptoPerpSimulation(
        record_dir=record_dir, snapshot_dir=snapshot_dir, signal_pack=signal_pack, slot=slot,
        contract_specs=contract_specs, rules=rules, config=config, bundle_hash=bundle_hash,
        signal_file_sha256=signal_file_sha256, snapshot_manifest_sha256=snapshot_manifest_sha256,
        backend_config_sha256=backend_config_sha256, diagnostics_path=diagnostics_path,
        strategy=strategy, strategy_source_sha256=strategy_source_sha256, strategy_params_sha256=strategy_params_sha256,
    ).run()
