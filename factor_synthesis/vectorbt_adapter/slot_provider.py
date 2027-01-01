"""Slot-backed data and microstructure provider for VectorBTBacktestRunner.

Centralizes calendar alignment, bar-feed reads, directional tradability,
auxiliary style/industry/regime-index reads, and long-short allocation helpers
so ``backtest_runner.py`` stays free of market-specific SQL and hardcodes.
"""

from __future__ import annotations

from bisect import bisect_left
from datetime import date as _date, datetime as _datetime
import inspect
import itertools
import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union
import weakref

import duckdb
import numpy as np
import pandas as pd

from slots.jq_ashare_local import build_jq_ashare_local
from utils.jq_ashare_local.aux_features import read_legacy_daily_execution_rows
from utils.data_store import binding_contract
from utils.data_store import connect_read_only as _connect_data_read_only
from utils.market_db import MarketDbProfileError
from utils.market_db.validation import market_db_calendar_bounds, validate_market_db_calendar
from utils.market_factor import MarketFactorValueStore
from utils.market_db.identity import slot_market_db_identity
from utils.pit import PRICE_ADJUSTED_ATTR
from utils.session_calendar import calendar_annual_periods
from utils.slots.contracts import ExecutionProfile, MarketSlot
from utils.time_axis import BarSchedule, Frequency

from .factor_loader import FactorLoader
from .utils import intraday_rebalance_sessions
from factor_synthesis.core.pool_manager import call_bar_grid


_SESSION_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_CONN_UIDS: weakref.WeakKeyDictionary[Any, int] = weakref.WeakKeyDictionary()
_NEXT_CONN_UID = itertools.count(1)


def _is_duckdb_conn(conn: Any) -> bool:
    return isinstance(conn, duckdb.DuckDBPyConnection)


def _duckdb_cache_identity(conn: duckdb.DuckDBPyConnection) -> tuple[bool, tuple[Any, ...]]:
    try:
        uid = _CONN_UIDS.get(conn)
        if uid is None:
            uid = _CONN_UIDS[conn] = next(_NEXT_CONN_UID)
    except TypeError:
        uid = id(conn)
    is_ro = False
    try:
        row = conn.execute("SELECT value FROM duckdb_settings() WHERE name='access_mode'").fetchone()
        is_ro = bool(row and str(row[0]).lower() == "read_only")
        if is_ro:
            rows = conn.execute("PRAGMA database_list").fetchall()
            db_file = next((r[2] for r in rows if r and len(r) >= 3 and r[2]), None)
            if db_file:
                path = Path(str(db_file)).resolve()
                st = path.stat()
                return True, ("file_ro", str(path), int(st.st_mtime_ns), int(st.st_size))
    except Exception:
        pass
    return is_ro, ("conn", uid)


def _extract_session_strings(index: pd.DatetimeIndex, cal: Any) -> list[str]:
    clean = index.dropna() if index.hasnans else index
    if clean.empty:
        return []
    if clean.tz is None and clean.equals(clean.normalize()):
        return np.datetime_as_string(clean.to_numpy(dtype="datetime64[D]"), unit="D").tolist()
    utc_idx = (clean.tz_localize("UTC") if clean.tz is None else clean.tz_convert("UTC")).as_unit("ns")
    if cal is not None and hasattr(cal, "session_at"):
        return [
            str(s.session_date)
            for ts in utc_idx
            if (s := cal.session_at(ts, frequency="1d") or cal.session_at(ts)) is not None
        ]
    return np.datetime_as_string(utc_idx.tz_localize(None).to_numpy(dtype="datetime64[D]"), unit="D").tolist()


def _is_numpy_numeric_frame(frame: pd.DataFrame) -> bool:
    return all(isinstance(dt, np.dtype) and dt.kind in ("f", "i", "u", "b") for dt in frame.dtypes)


def _session_or_bar_index(
    frame: pd.DataFrame, *, daily_session: bool = True
) -> pd.DatetimeIndex:
    if daily_session and "session_id" in frame.columns and frame["session_id"].notna().all():
        return pd.DatetimeIndex(pd.to_datetime(frame["session_id"])).normalize()
    return pd.DatetimeIndex(pd.to_datetime(frame["timestamp_utc"], utc=True))


class SlotDataProvider:
    """Market-agnostic data and microstructure adapter for ``VectorBTBacktestRunner``."""

    def __init__(
        self,
        *,
        slot: Optional[MarketSlot] = None,
        frequency: str = "1d",
        logger: Optional[logging.Logger] = None,
        tradeability_cache: Optional[Dict[tuple, Any]] = None,
        factor_values_store: Optional[Union[str, Path, MarketFactorValueStore]] = None,
        factor_identities: Optional[Mapping[str, str]] = None,
        slot_id_override: Optional[str] = None,
    ) -> None:
        parsed_freq = Frequency.parse(frequency)
        if not parsed_freq.is_valid or parsed_freq.canonical is None:
            raise ValueError(f"Invalid frequency: {frequency!r}")
        self.slot = slot
        self.frequency = parsed_freq.canonical
        self._freq_obj = parsed_freq
        self.logger = logger or logging.getLogger(__name__)
        self.tradeability_cache: Dict[tuple, Any] = (
            {} if tradeability_cache is None else tradeability_cache
        )
        self.factor_values_store = factor_values_store
        self.factor_identities = dict(factor_identities or {})
        self.slot_id_override = slot_id_override

        self._owned_conn: Optional[duckdb.DuckDBPyConnection] = None
        self._auto_slot_key: Optional[int] = None
        self._auto_slot: Optional[MarketSlot] = None
        self._slot_scope_cache: Dict[tuple[tuple[Any, ...], Any], tuple[tuple[Any, ...], bool]] = {}
        self._intraday_grid: Optional[tuple[Any, str, str, pd.DataFrame]] = None
        self._session_ts_cache: Dict[tuple[int, str], pd.Timestamp] = {}
        self._bar_schedule_cache: Dict[tuple[int, int, str], BarSchedule] = {}
        self._adv_cache: Dict[tuple[str, int, bool], Dict[str, Optional[float]]] = {}
        self._abv_cache: Dict[tuple[str, int], Dict[str, Optional[float]]] = {}
        self._style_exposure_cache: Dict[str, Optional[pd.DataFrame]] = {}
        self._industry_cache: Dict[str, Dict[str, str]] = {}
        self._regime_z_cache: Optional[tuple[tuple[Any, ...], Optional[pd.Series]]] = None

    @property
    def market_db_identity(self) -> dict[str, str]:
        return slot_market_db_identity(self.slot or self._auto_slot)

    @property
    def execution_profile(self) -> Optional[ExecutionProfile]:
        return self.slot.microstructure.execution_profile if self.slot is not None else None

    def close(self) -> Optional[duckdb.DuckDBPyConnection]:
        """Close any internally opened read-only DuckDB connection and return it."""
        owned = self._owned_conn
        if owned is not None:
            try:
                owned.close()
            except Exception:
                pass
            self._owned_conn = None
        self._auto_slot = None
        self._auto_slot_key = None
        self._slot_scope_cache.clear()
        return owned

    @staticmethod
    def _is_legacy_jq_ashare_slot(slot: Optional[MarketSlot]) -> bool:
        """Return True only for the legacy ``jq_ashare_local`` provider (never native ``cn_equity_bars``)."""
        return bool(
            slot is not None
            and slot.slot_id == "jq_ashare_local"
            and getattr(slot, "provider_kind", None) in (None, "jq_ashare_local")
        )

    @classmethod
    def _uses_cn_equity_microstructure_contract(cls, slot: Optional[MarketSlot]) -> bool:
        """Return whether ``slot`` declares the shared A-share raw-price limit/halt/T+1 contract."""
        if slot is None:
            return False
        if cls._is_legacy_jq_ashare_slot(slot):
            return True
        micro = getattr(slot, "microstructure", None)
        if (
            getattr(micro, "enforces_price_limits", None) is False
            or getattr(micro, "enforces_t_plus_one", None) is False
        ):
            return False
        t_plus_days = getattr(micro, "t_plus_days", None)
        if (
            getattr(micro, "enforces_price_limits", False) is True
            and (
                getattr(micro, "enforces_t_plus_one", False) is True
                or (type(t_plus_days) is int and t_plus_days == 1)
            )
        ):
            return True
        profile = getattr(slot, "market_db_profile", None)
        rules = getattr(profile, "market_rules", None)
        rule_t_plus = rules.get("t_plus") if isinstance(rules, Mapping) else None
        return bool(
            getattr(profile, "market_domain", None) == "cn_equity"
            and isinstance(rules, Mapping)
            and rules.get("price_limit") is True
            and type(rule_t_plus) is int
            and rule_t_plus == 1
        )

    @classmethod
    def _is_native_cn_equity_slot(cls, slot: Optional[MarketSlot]) -> bool:
        """Return True for non-legacy A-share slots (e.g., ``cn_equity_bars``) enforcing native rules."""
        return bool(
            slot is not None
            and not cls._is_legacy_jq_ashare_slot(slot)
            and cls._uses_cn_equity_microstructure_contract(slot)
        )

    def resolve_cost_rates(self, top_k_cfg: Mapping[str, Any]) -> Tuple[float, float]:
        """Resolve ``(buy_cost_rate, sell_cost_rate)`` honoring config overrides and A-share defaults."""
        explicit = top_k_cfg.get("cost_rate")
        if explicit is not None:
            rate = float(explicit)
            return rate, rate
        profile = self.execution_profile
        if profile is not None:
            # Legacy 0.003 fallback applies only to unconfigured jq_ashare_local;
            # native slots (including cn_equity_bars) always honor their declared ExecutionProfile.
            if (
                self.slot is not None
                and self._is_legacy_jq_ashare_slot(self.slot)
                and not getattr(self.slot.microstructure, "has_explicit_fees", True)
            ):
                return 0.003, 0.003
            buy_rate = float(profile.commission_bps) / 10_000.0
            sell_rate = float(profile.commission_bps + profile.sell_tax_bps) / 10_000.0
            return buy_rate, sell_rate
        return 0.003, 0.003

    def resolve_cost_rate(self, top_k_cfg: Mapping[str, Any]) -> float:
        return self.resolve_cost_rates(top_k_cfg)[0]

    def resolve_slippage(self, top_k_cfg: Mapping[str, Any]) -> float:
        explicit = top_k_cfg.get("slippage")
        if explicit is not None:
            return float(explicit)
        profile = self.execution_profile
        if profile is not None:
            return float(profile.slippage_bps) / 10_000.0
        return 0.0

    def resolve_allow_short(self, top_k_cfg: Mapping[str, Any]) -> bool:
        explicit = top_k_cfg.get("allow_short")
        if explicit is not None:
            return bool(explicit)
        profile = self.execution_profile
        return bool(profile.allow_short) if profile is not None else False

    def resolve_benchmark_instrument(
        self, top_k_cfg: Optional[Mapping[str, Any]] = None
    ) -> Optional[str]:
        if top_k_cfg and top_k_cfg.get("benchmark_instrument"):
            return str(top_k_cfg["benchmark_instrument"])
        profile = self.execution_profile
        return profile.benchmark_instrument if profile is not None else None

    def resolve_calendar(
        self,
        price_db_conn: Optional[Any],
        price_db_path: Optional[str],
    ) -> Any:
        if self.slot is not None:
            return self.slot.calendar
        from utils.trading_calendar import load_trading_calendar

        if price_db_conn is None and not price_db_path and self._owned_conn is None:
            bindings = binding_contract()
            if input_path := bindings.get("input_db"):
                with _connect_data_read_only(input_path, bindings=bindings) as conn:
                    return self._calendar_for_slot(build_jq_ashare_local(conn), conn, require_frozen=True)
        slot, conn, _ = self._resolve_slot_and_conn(price_db_conn, price_db_path)
        if slot is None:
            b_arg = None if binding_contract().get("input_backend") == "parquet_snapshot" else {}
            return load_trading_calendar(conn, duckdb_path=price_db_path, bindings=b_arg)
        return self._calendar_for_slot(slot, conn)

    def _calendar_for_slot(self, slot: MarketSlot, conn: duckdb.DuckDBPyConnection, *,
                           require_frozen: bool = False) -> Any:
        from utils.trading_calendar import TradingCalendar, load_trading_calendar

        profile = slot.market_db_profile
        if self._freq_obj.kind != "session" or (not require_frozen and profile.calendar_source != "local_crosschecked"):
            return slot.calendar
        try:
            verified = load_trading_calendar(conn, require_bound_view=require_frozen)
        except duckdb.CatalogException:
            if require_frozen:
                raise
            return slot.calendar
        validate_market_db_calendar(profile, verified.calendar_id, slot.calendar.timezone)
        start, end = market_db_calendar_bounds(profile)
        start, end = max(start, verified.start), min(end, verified.end)
        verified.validate_coverage(start, end)
        if (start, end) == (verified.start, verified.end):
            return verified
        return TradingCalendar.from_calendar(verified, start=start, end=end)

    def is_daily_naive_index(self, index: pd.DatetimeIndex) -> bool:
        return bool(
            self.frequency == "1d"
            and index.tz is None
            and (index.empty or index.equals(index.normalize()))
        )

    @staticmethod
    def bar_key(ts: Any, *, daily_naive: bool) -> str:
        t = pd.Timestamp(ts)
        if daily_naive:
            return t.strftime("%Y-%m-%d")
        return (t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")).isoformat()

    @staticmethod
    def norm_bar_ts(ts: Any, *, daily_naive: bool) -> pd.Timestamp:
        t = pd.Timestamp(ts)
        if daily_naive:
            return t.normalize()
        return (t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")).as_unit("ns")

    @staticmethod
    def _is_date_only_key(key: Any) -> bool:
        if type(key) is _date:
            return True
        if isinstance(key, (_datetime, pd.Timestamp)):
            return False
        return bool(_SESSION_DATE_RE.fullmatch(str(key).strip()))

    def intraday_grid(self, calendar: Any, dates: pd.DatetimeIndex) -> pd.DataFrame:
        """Keep whole boundary sessions so a missing opening bar cannot move the anchor."""
        slot = self.slot or self._auto_slot
        view = getattr(getattr(slot, "bar_feed", None), "view", "ETH")
        bounds = [calendar.session_at(ts, view=view, frequency=self.frequency)
                  for ts in (dates.min(), dates.max())]
        if any(session is None for session in bounds):
            raise ValueError("Intraday window is outside the declared calendar sessions")
        start, end = bounds[0].session_date, bounds[1].session_date
        cached = self._intraday_grid
        if cached is not None and cached[0] is calendar and cached[1:3] == (start, end):
            return cached[3]
        grid = call_bar_grid(calendar, self.frequency, start, end, slot=slot, view=view)
        if grid.empty or "session_id" not in grid or grid.session_id.isna().any():
            raise ValueError("Intraday bar_grid requires declared session_id values")
        self._intraday_grid = (calendar, start, end, grid)
        return grid

    def intraday_rebalance_dates(
        self, calendar: Any, dates: pd.DatetimeIndex, frequency: str, nth: int,
    ) -> List[pd.Timestamp]:
        sessions = intraday_rebalance_sessions(calendar, frequency, nth)
        return self.session_open_bars(calendar, dates, sessions)

    def session_open_bars(
        self, calendar: Any, dates: pd.DatetimeIndex, sessions: Iterable[Any],
    ) -> List[pd.Timestamp]:
        """Bind session dates, including plugin dates, before clipping the bar window."""
        sessions = pd.DatetimeIndex(sessions).tz_localize(None)
        grid = self.intraday_grid(calendar, dates)
        first = grid.drop_duplicates("session_id")
        anchors = first.loc[pd.to_datetime(first.session_id).isin(sessions), "timestamp_utc"]
        return anchors[anchors.isin(dates)].tolist()

    def _session_bars_map(
        self,
        common_dates: pd.DatetimeIndex,
        cal: Any,
    ) -> Tuple[pd.DatetimeIndex, Dict[str, List[pd.Timestamp]]]:
        utc_dates = (
            common_dates.tz_localize("UTC")
            if common_dates.tz is None
            else common_dates.tz_convert("UTC")
        ).as_unit("ns")
        session_to_bars: Dict[str, List[pd.Timestamp]] = {}
        if self._freq_obj.kind == "intraday" and cal is not None:
            grid = self.intraday_grid(cal, utc_dates)
            selected = grid.loc[grid.timestamp_utc.isin(utc_dates)]
            return utc_dates, selected.groupby("session_id").timestamp_utc.agg(list).to_dict()
        for ts in utc_dates:
            ts_ns = pd.Timestamp(ts).as_unit("ns")
            day_str = ts_ns.strftime("%Y-%m-%d")
            if cal is not None and hasattr(cal, "session_at"):
                try:
                    sess = cal.session_at(ts_ns, frequency=self.frequency) or cal.session_at(ts_ns)
                    if sess is not None:
                        day_str = str(sess.session_date)
                except Exception:
                    pass
            session_to_bars.setdefault(day_str, []).append(ts_ns)
        return utc_dates, session_to_bars

    def session_date_for_bar(
        self,
        ts: Any,
        *,
        daily_naive: bool,
        cal: Any = None,
    ) -> pd.Timestamp:
        if daily_naive:
            return pd.Timestamp(ts).normalize()
        ts_utc = self.norm_bar_ts(ts, daily_naive=False)
        if cal is not None and hasattr(cal, "session_at"):
            try:
                sess = cal.session_at(ts_utc, frequency=self.frequency) or cal.session_at(ts_utc)
                if sess is not None:
                    return pd.Timestamp(sess.session_date).normalize()
            except Exception:
                pass
        return ts_utc.tz_convert("UTC").tz_localize(None).normalize()

    def resolve_pool_key_timestamp(
        self,
        key: Any,
        *,
        daily_naive: bool,
        cal: Any = None,
        session_to_bars: Optional[Mapping[str, List[pd.Timestamp]]] = None,
    ) -> pd.Timestamp:
        """Resolve a ``dynamic_pools`` key onto the unified backtest Bar time axis."""
        ts = pd.Timestamp(key)
        is_date_only = self._is_date_only_key(key)
        if daily_naive:
            if is_date_only:
                return ts.normalize()
            return (ts.tz_localize(None) if ts.tzinfo is None else ts.tz_convert("UTC").tz_localize(None)).as_unit("ns")

        if is_date_only:
            day_str = ts.strftime("%Y-%m-%d")
            if cal is not None and hasattr(cal, "bar_grid"):
                try:
                    grid = call_bar_grid(cal, self.frequency, day_str, day_str, slot=getattr(self, "slot", None) or getattr(self, "_auto_slot", None))
                    if not grid.empty:
                        return pd.Timestamp(grid["timestamp_utc"].iloc[0]).tz_convert("UTC").as_unit("ns")
                except Exception:
                    pass
            if session_to_bars and day_str in session_to_bars:
                return pd.Timestamp(session_to_bars[day_str][0]).as_unit("ns")
            if cal is not None and hasattr(cal, "timezone"):
                try:
                    return pd.Timestamp(day_str).tz_localize(cal.timezone).tz_convert("UTC").as_unit("ns")
                except Exception:
                    pass
            return pd.Timestamp(day_str).tz_localize("UTC").as_unit("ns")

        return (ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")).as_unit("ns")

    def resolve_dynamic_pools(
        self,
        common_dates: pd.DatetimeIndex,
        dynamic_pools: Mapping[Any, Iterable[str]],
        price_db_conn: Optional[Any] = None,
        price_db_path: Optional[str] = None,
    ) -> Tuple[List[pd.Timestamp], Dict[pd.Timestamp, set[str]]]:
        """Resolve ``dynamic_pools`` onto sorted Bar keys matching ``common_dates``."""
        if not dynamic_pools:
            return [], {}
        daily_naive = self.is_daily_naive_index(common_dates)
        cal = None
        session_to_bars: Dict[str, List[pd.Timestamp]] = {}
        if not daily_naive:
            try:
                cal = self.resolve_calendar(price_db_conn, price_db_path)
            except MarketDbProfileError:
                raise
            except Exception:
                cal = None
            _, session_to_bars = self._session_bars_map(common_dates, cal)

        resolved_pools: Dict[pd.Timestamp, set[str]] = {}
        for key, values in dynamic_pools.items():
            eff_ts = self.resolve_pool_key_timestamp(
                key, daily_naive=daily_naive, cal=cal, session_to_bars=session_to_bars
            )
            resolved_pools[eff_ts] = set(values)
        return sorted(resolved_pools), resolved_pools

    def resolve_pool_rebalance_dates(
        self,
        common_dates: pd.DatetimeIndex,
        pool_keys: Iterable[Any],
        price_db_conn: Optional[Any] = None,
        price_db_path: Optional[str] = None,
    ) -> List[Any]:
        """Map ``dynamic_pools`` keys onto actual backtest bar timestamps."""
        if common_dates.empty:
            return []
        daily_naive = self.is_daily_naive_index(common_dates)
        if daily_naive:
            sorted_keys = sorted(
                pool_keys,
                key=lambda d: self.resolve_pool_key_timestamp(d, daily_naive=True),
            )
            return [pd.to_datetime(d).to_pydatetime() for d in sorted_keys]

        try:
            cal = self.resolve_calendar(price_db_conn, price_db_path)
        except MarketDbProfileError:
            raise
        except Exception:
            cal = None
        bars = pd.to_datetime(common_dates, utc=True).as_unit("ns").sort_values()
        sessions = []
        resolved: set[pd.Timestamp] = set()
        for key in pool_keys:
            if self._is_date_only_key(key):
                sessions.append(pd.Timestamp(key))
                continue

            # Only explicit times may advance to the next available bar.
            ts = self.resolve_pool_key_timestamp(key, daily_naive=False)
            if bars[0] <= ts <= bars[-1]:
                resolved.add(bars[bars.searchsorted(ts)])

        if self._freq_obj.kind == "intraday":
            if cal is not None:
                resolved.update(self.session_open_bars(cal, bars, sessions))
            elif sessions:
                raise ValueError("Intraday pool dates require a declared calendar")
        elif sessions:
            _, session_to_bars = self._session_bars_map(common_dates, cal)
            for day in sessions:
                candidates = session_to_bars.get(day.strftime("%Y-%m-%d"))
                if candidates:
                    resolved.add(candidates[0])
        return [ts.to_pydatetime() for ts in sorted(resolved)]

    def read_execution_price_frame(
        self,
        all_dates: pd.DatetimeIndex,
        columns: Sequence[str],
    ) -> Optional[pd.DataFrame]:
        """Read the slot's ``entry_price_field`` execution panel when ``open_df`` is omitted."""
        if self.slot is None or all_dates.empty or not columns:
            return None
        field = self.slot.microstructure.execution_profile.entry_price_field
        if field != "open":
            return None
        daily_naive = self.is_daily_naive_index(all_dates)
        session_map: Optional[Dict[pd.Timestamp, pd.Timestamp]] = None
        if daily_naive:
            grid = self.slot.calendar.bar_grid(
                self.frequency,
                all_dates.min().strftime("%Y-%m-%d"),
                all_dates.max().strftime("%Y-%m-%d"),
            )
            if grid.empty:
                raise ValueError(
                    f"Slot requires entry_price_field={field!r}, but calendar bar_grid is empty"
                )
            start_utc = pd.Timestamp(grid["timestamp_utc"].min())
            end_utc = pd.Timestamp(grid["timestamp_utc"].max())
            session_map = {
                pd.Timestamp(row.timestamp_utc).tz_convert("UTC").as_unit("ns"): pd.Timestamp(row.session_id)
                for row in grid.itertuples(index=False)
            }
        else:
            utc_dates = (
                all_dates.tz_localize("UTC")
                if all_dates.tz is None
                else all_dates.tz_convert("UTC")
            ).as_unit("ns")
            start_utc = pd.Timestamp(utc_dates.min())
            end_utc = pd.Timestamp(utc_dates.max())
        try:
            bars = self.slot.bar_feed.read_execution_bars(
                list(columns),
                self._freq_obj,
                start_utc=start_utc.to_pydatetime(),
                end_utc=end_utc.to_pydatetime(),
            )
        except Exception as exc:
            raise ValueError(
                f"Slot requires entry_price_field={field!r}, but execution bar read failed: {exc}"
            ) from exc
        if bars is None or bars.empty or field not in bars.columns:
            raise ValueError(
                f"Slot requires entry_price_field={field!r}, but execution bars are missing {field!r}"
            )
        frame = bars.copy()
        if daily_naive:
            if "session_id" in frame.columns and frame["session_id"].notna().all():
                frame["_axis"] = pd.to_datetime(frame["session_id"]).dt.as_unit("ns")
            elif session_map is not None and "timestamp_utc" in frame.columns:
                ts_col = pd.to_datetime(frame["timestamp_utc"], utc=True).dt.as_unit("ns")
                frame["_axis"] = ts_col.map(session_map)
            else:
                raise ValueError(
                    f"Slot requires entry_price_field={field!r}, but execution bars cannot align to session dates"
                )
        else:
            frame["_axis"] = pd.to_datetime(frame["timestamp_utc"], utc=True).dt.as_unit("ns")
        frame = frame.dropna(subset=["_axis"])
        if frame.empty:
            raise ValueError(
                f"Slot requires entry_price_field={field!r}, but no execution bars align to backtest dates"
            )
        wide = frame.assign(**{field: pd.to_numeric(frame[field], errors="coerce")}).pivot_table(
            index="_axis",
            columns="instrument_id",
            values=field,
            aggfunc="last",
        )
        aligned = sanitize_execution_prices(
            wide.reindex(index=all_dates, columns=list(columns))
        )
        if not has_finite_positive_prices(aligned):
            raise ValueError(
                f"Slot requires entry_price_field={field!r}, but execution bars contain no finite positive {field!r} prices"
            )
        aligned.attrs = {
            **dict(getattr(aligned, "attrs", {})),
            PRICE_ADJUSTED_ATTR: bool(getattr(bars, "attrs", {}).get(PRICE_ADJUSTED_ATTR, False)),
            "execution_price_field": field,
        }
        return aligned

    def annualization_spec(
        self,
        price_db_conn: Optional[Any] = None,
        price_db_path: Optional[str] = None,
        *,
        calendar: Optional[Any] = None,
    ) -> Tuple[str, Union[str, pd.Timedelta], float]:
        """Resolve ``(vbt_freq, year_freq, bars_per_year)`` solely from slot calendar & frequency."""
        freq_map = {
            "1d": "1D",
            "1w": "1W",
            "1h": "1h",
            "4h": "4h",
            "5min": "5min",
            "15min": "15min",
            "30min": "30min",
            "1min": "1min",
        }
        vbt_freq = freq_map.get(self.frequency, self.frequency)
        cal = calendar
        if cal is None:
            try:
                cal = self.resolve_calendar(price_db_conn, price_db_path)
            except MarketDbProfileError:
                raise
            except Exception:
                cal = None

        if self._freq_obj.kind == "week":
            bars_per_year = calendar_annual_periods(cal, self._freq_obj)
            return vbt_freq, f"{int(round(bars_per_year))}W", bars_per_year

        sessions_per_year = calendar_annual_periods(cal, self._freq_obj, series_unit="session")
        if self._freq_obj.kind == "session":
            bars_per_year = float(sessions_per_year)
            if bars_per_year.is_integer():
                return vbt_freq, f"{int(bars_per_year)}D", bars_per_year
            return vbt_freq, pd.Timedelta(days=bars_per_year), bars_per_year

        bars_per_session = self.bars_per_session(
            price_db_conn, price_db_path, calendar=cal
        )
        bars_per_year = float(sessions_per_year * bars_per_session)
        total_minutes = max(1, int(round(bars_per_year * float(self._freq_obj.minutes))))
        return vbt_freq, pd.Timedelta(minutes=total_minutes), bars_per_year

    @staticmethod
    def _week_session_count(cal: Any, session_id: str) -> Optional[int]:
        """Return the number of trading sessions covered by the weekly bar at ``session_id``."""
        if cal is None:
            return None
        if hasattr(cal, "_week_on") and hasattr(cal, "_padded_sessions"):
            try:
                week = cal._week_on(session_id, "ETH")
                if week:
                    return len(week)
            except Exception:
                pass
        if hasattr(cal, "sessions"):
            try:
                day = pd.Timestamp(session_id).normalize()
                monday = day - pd.Timedelta(days=int(day.weekday()))
                sunday = monday + pd.Timedelta(days=6)
                start_bound = getattr(cal, "start", monday)
                end_bound = getattr(cal, "end", sunday)
                s0 = max(start_bound, monday)
                s1 = min(end_bound, sunday)
                if s0 <= s1:
                    n_sess = len(cal.sessions(s0, s1))
                    if n_sess > 0:
                        return int(n_sess)
            except Exception:
                pass
        return None

    def bars_per_session(
        self,
        price_db_conn: Optional[Any] = None,
        price_db_path: Optional[str] = None,
        *,
        calendar: Optional[Any] = None,
    ) -> float:
        """Resolve expected bar count per trading session for the runner's frequency."""
        if self._freq_obj.kind == "session":
            return 1.0
        cal = calendar
        if cal is None:
            try:
                cal = self.resolve_calendar(price_db_conn, price_db_path)
            except MarketDbProfileError:
                raise
            except Exception:
                cal = None
        if self._freq_obj.kind == "week":
            if cal is not None and hasattr(cal, "bar_grid"):
                try:
                    sess = cal.sessions()
                    if len(sess) > 0:
                        grid = cal.bar_grid("1w", sess[0], sess[-1])
                        if not grid.empty:
                            covered_sessions = 0
                            for sid in grid["session_id"].astype(str):
                                n_week_sess = self._week_session_count(cal, sid)
                                if n_week_sess is not None and n_week_sess > 0:
                                    covered_sessions += n_week_sess
                            if covered_sessions > 0:
                                return float(len(grid)) / float(covered_sessions)
                            return float(len(grid)) / float(len(sess))
                except Exception:
                    pass
            if cal is not None and hasattr(cal, "sessions"):
                try:
                    sess = cal.sessions()
                    if any(pd.Timestamp(d).weekday() >= 5 for d in sess):
                        return 1.0 / 7.0
                except Exception:
                    pass
            return 0.2

        bars_per_session: Optional[float] = None
        slot = self.slot or self._auto_slot
        profile = slot.market_db_profile if slot is not None else None
        if profile is not None:
            for frequency, count in profile.market_rules.get("bars_per_session", {}).items():
                if Frequency.parse(frequency).canonical == self.frequency:
                    bars_per_session = float(count)
                    break
        if bars_per_session is None and cal is not None and hasattr(cal, "bar_grid"):
            try:
                sess = cal.sessions()
                if len(sess) > 0:
                    sample_end = sess[min(4, len(sess) - 1)]
                    grid = call_bar_grid(cal, self.frequency, sess[0], sample_end, slot=getattr(self, "slot", None) or getattr(self, "_auto_slot", None))
                    if not grid.empty:
                        n_sess = max(1, int(grid["session_id"].nunique()))
                        bars_per_session = len(grid) / float(n_sess)
            except Exception:
                bars_per_session = None
        if bars_per_session is None or bars_per_session <= 0:
            raise ValueError(
                f"Cannot determine bars per session for {self.frequency} from the market calendar"
            )
        return float(bars_per_session)

    def align_price_index(self, price_df: pd.DataFrame, calendar: Any) -> pd.DatetimeIndex:
        """Align ``price_df`` index to ``calendar`` for both daily and UTC/intraday bars."""
        if price_df.empty:
            return pd.DatetimeIndex(price_df.index)
        idx = pd.DatetimeIndex(price_df.index)
        if (
            self.frequency == "1d"
            and idx.tz is None
            and not idx.hasnans
            and idx.equals(idx.normalize())
        ):
            return calendar.align(price_df).index

        if idx.hasnans or idx.has_duplicates or not idx.is_monotonic_increasing:
            raise ValueError(
                "Backtest prices must have strictly increasing, unique, non-null timestamps"
            )
        utc_idx = (
            idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
        ).as_unit("ns")
        if self._freq_obj.kind == "intraday":
            grid = self.intraday_grid(calendar, utc_idx)
        else:
            first_session = calendar.session_at(utc_idx[0], frequency=self.frequency) or calendar.session_at(utc_idx[0])
            last_session = calendar.session_at(utc_idx[-1], frequency=self.frequency) or calendar.session_at(utc_idx[-1])
            start_day = first_session.session_date if first_session is not None else calendar.start
            end_day = last_session.session_date if last_session is not None else calendar.end
            slot = getattr(self, "slot", None) or getattr(self, "_auto_slot", None)
            grid = call_bar_grid(calendar, self.frequency, start_day, end_day, slot=slot)
        expected = pd.DatetimeIndex(
            grid.loc[grid["timestamp_utc"].between(utc_idx[0], utc_idx[-1]), "timestamp_utc"]
        ).as_unit("ns")
        if not utc_idx.equals(expected):
            raise ValueError(
                "Backtest prices must cover every market session in order; import missing dates"
            )
        return expected

    def previous_trading_day(
        self,
        current_date_str: str,
        price_db_conn: Optional[Any],
        price_db_path: Optional[str],
    ) -> Optional[str]:
        cal = self.resolve_calendar(price_db_conn, price_db_path)
        if _SESSION_DATE_RE.fullmatch(current_date_str) and self.frequency == "1d":
            sessions = cal.sessions()
            if len(sessions) > 0 and current_date_str == sessions[0].strftime("%Y-%m-%d"):
                return None
            return cal.previous_sessions(current_date_str, 1)[0].strftime("%Y-%m-%d")
        ts = pd.Timestamp(current_date_str)
        ts_utc = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        session = cal.session_at(ts_utc, frequency=self.frequency) or cal.session_at(ts_utc)
        if session is None:
            return None
        start_day = max(cal.start, pd.Timestamp(session.session_date) - pd.Timedelta(days=14))
        grid = call_bar_grid(cal, self.frequency, start_day, session.session_date, slot=getattr(self, "slot", None) or getattr(self, "_auto_slot", None))
        prior = grid.loc[grid["timestamp_utc"] < ts_utc, "timestamp_utc"]
        if prior.empty:
            return None
        return pd.Timestamp(prior.iloc[-1]).isoformat()

    def _ensure_duckdb_conn(
        self,
        price_db_conn: Optional[Any],
        price_db_path: Optional[str],
    ) -> tuple[Optional[Any], bool]:
        if price_db_conn is not None:
            return price_db_conn, False
        if self._owned_conn is not None:
            return self._owned_conn, False
        if price_db_path:
            conn = _connect_data_read_only(price_db_path)
            self._owned_conn = conn
            return conn, True
        return None, False

    def _resolve_slot_and_conn(
        self,
        price_db_conn: Optional[Any],
        price_db_path: Optional[str],
    ) -> tuple[Optional[MarketSlot], Optional[Any], bool]:
        if self.slot is not None:
            return self.slot, price_db_conn, False
        conn, newly_opened = self._ensure_duckdb_conn(price_db_conn, price_db_path)
        if conn is None or not _is_duckdb_conn(conn):
            return None, conn, newly_opened

        if self._auto_slot is not None and self._auto_slot_key == id(conn):
            return self._auto_slot, conn, newly_opened

        built = build_jq_ashare_local(conn)
        self._auto_slot = built
        self._auto_slot_key = id(conn)
        return built, conn, newly_opened

    def _resolve_bar_anchor(
        self, slot: MarketSlot, date_str: str
    ) -> Optional[tuple[pd.Timestamp, str]]:
        key = (id(slot.calendar), date_str)
        cached = self._session_ts_cache.get(key)
        if _SESSION_DATE_RE.fullmatch(date_str) and self.frequency == "1d":
            if cached is not None:
                return cached, date_str
            try:
                grid = slot.calendar.bar_grid("1d", date_str, date_str)
            except Exception:
                return None
            if grid.empty:
                return None
            ts = pd.Timestamp(grid.iloc[0]["timestamp_utc"])
            self._session_ts_cache[key] = ts
            return ts, date_str

        ts = pd.Timestamp(date_str)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        try:
            session = slot.calendar.session_at(ts, frequency=self.frequency) or slot.calendar.session_at(ts)
        except Exception:
            return None
        if session is None:
            return None
        return ts, session.session_date

    def _window_utc_bounds(
        self,
        slot: MarketSlot,
        *,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Optional[tuple[pd.Timestamp, pd.Timestamp]]:
        cal = slot.calendar
        start_day = cal.start if start_date is None else max(pd.Timestamp(start_date).normalize(), cal.start)
        end_day = cal.end if end_date is None else min(pd.Timestamp(end_date).normalize(), cal.end)
        if start_day > end_day:
            return None
        grid = call_bar_grid(cal, self.frequency, start_day, end_day, slot=slot)
        if grid.empty:
            return None
        return pd.Timestamp(grid["timestamp_utc"].min()), pd.Timestamp(grid["timestamp_utc"].max())

    @staticmethod
    def _is_valid_price(val: Any) -> bool:
        if val is None or not pd.notna(val):
            return False
        px = float(val)
        return bool(np.isfinite(px) and px > 0)

    @staticmethod
    def _is_finite_number(val: Any) -> bool:
        if val is None or isinstance(val, (bool, np.bool_)) or not pd.notna(val):
            return False
        try:
            return bool(np.isfinite(float(val)))
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _freeze_cache_part(value: Any) -> Any:
        if isinstance(value, Mapping):
            return json.dumps(dict(value), sort_keys=True, default=str)
        if isinstance(value, (list, set, tuple)):
            return tuple(SlotDataProvider._freeze_cache_part(v) for v in value)
        return value

    def _slot_cache_scope_and_mutability(self, slot: MarketSlot) -> tuple[tuple[Any, ...], bool]:
        cal = getattr(slot, "calendar", None)
        micro = getattr(slot, "microstructure", None)
        fp = getattr(slot, "slot_data_fingerprint", None)
        fp_key = self._freeze_cache_part(fp)
        cal_hash = getattr(cal, "calendar_hash", None)
        cal_key = ("cal_hash", cal_hash) if isinstance(cal_hash, str) and cal_hash else ("cal_obj", id(slot), id(cal))
        micro_cfg = None
        cfg_fn = getattr(micro, "config_identity_payload", None)
        if callable(cfg_fn):
            try:
                micro_cfg = self._freeze_cache_part(cfg_fn())
            except TypeError:
                micro_cfg = None
        micro_identity = (
            getattr(getattr(micro, "execution_profile", None), "entry_price_field", None),
            getattr(micro, "view", None),
            self._freeze_cache_part(getattr(micro, "data_version", None)),
            self._freeze_cache_part(getattr(micro, "version", None)),
            self._freeze_cache_part(getattr(micro, "revision", None)),
            self._freeze_cache_part(getattr(micro, "cache_revision", None)),
            micro_cfg,
        )
        base_sig = (
            slot.slot_id,
            getattr(slot, "slot_config_hash", None),
            cal_key,
            (getattr(cal, "calendar_id", None), str(getattr(cal, "start", "")), str(getattr(cal, "end", ""))),
            micro_identity,
            fp_key,
        )
        conn = getattr(micro, "connection", None)
        if not _is_duckdb_conn(conn):
            return base_sig, False
        try:
            uid = _CONN_UIDS.get(conn)
            if uid is None:
                uid = _CONN_UIDS[conn] = next(_NEXT_CONN_UID)
        except TypeError:
            uid = id(conn)
        key = (base_sig, uid)
        if (cached := self._slot_scope_cache.get(key)) is None:
            is_ro, db_id = _duckdb_cache_identity(conn)
            cached = ((*base_sig, db_id), bool(is_ro))
            self._slot_scope_cache[key] = cached
        return cached

    def _is_ashare_daily_batch_eligible(self, slot: MarketSlot) -> bool:
        # Concrete-class 1d batch fast path is strictly gated to legacy jq_ashare_local;
        # cn_equity_bars and future native slots must never enter this branch.
        if self.frequency != "1d" or not self._is_legacy_jq_ashare_slot(slot):
            return False
        from utils.jq_ashare_local.aux_features import AShareAuxFeatures
        from slots.jq_ashare_local.feed import AShareBarFeed
        from utils.jq_ashare_local.microstructure import AShareMicrostructure

        feed, micro, aux = slot.bar_feed, slot.microstructure, slot.aux_features
        return (
            type(feed) is AShareBarFeed
            and "read_execution_bars" not in feed.__dict__
            and type(micro) is AShareMicrostructure
            and "tradability_mask" not in micro.__dict__
            and "is_st_on" not in micro.__dict__
            and "read_aux_features" not in slot.__dict__
            and (aux is None or (type(aux) is AShareAuxFeatures and "read_aux_features" not in aux.__dict__))
            and _is_duckdb_conn(micro.connection)
            and feed.connection is micro.connection
        )

    def prefetch_daily_tradability(
        self, dates: Sequence[Any], stocks: Sequence[str], *,
        execution_price_field: Optional[str] = None,
        price_db_conn: Optional[Any] = None, price_db_path: Optional[str] = None,
        on_conn_opened: Optional[Any] = None,
    ) -> Optional[Dict[str, Any]]:
        """Prefetch a (T, N) daily A-share tradability table into ``self.tradeability_cache``."""
        try:
            slot, conn, newly_opened = self._resolve_slot_and_conn(price_db_conn, price_db_path)
            if newly_opened and conn is not None and on_conn_opened is not None:
                on_conn_opened(conn)
        except MarketDbProfileError:
            raise
        except Exception:
            return None
        if slot is None or not self._is_ashare_daily_batch_eligible(slot):
            return None
        px_field = (execution_price_field.strip() if isinstance(execution_price_field, str) else execution_price_field) or "open"
        if px_field not in {"open", "close"}:
            raise ValueError(f"unsupported execution_price_field: {px_field!r}")
        date_strs = _extract_session_strings(pd.DatetimeIndex(dates), slot.calendar)
        slot_scope, cache_allowed = self._slot_cache_scope_and_mutability(slot)
        batch_key = ("ashare_daily_batch_v1", slot_scope, px_field)
        batch = slot.microstructure.daily_tradability_table(date_strs, [str(s) for s in stocks], execution_price_field=px_field)
        if batch is not None and cache_allowed:
            self.tradeability_cache[batch_key] = batch
        return batch

    def _get_or_prefetch_daily_batch(
        self, slot: MarketSlot, session_id: str,
        stock_list: List[str], *,
        exec_price_df: Optional[pd.DataFrame], resolved_exec_field: Optional[str],
        use_cache: bool, slot_scope: tuple[Any, ...],
    ) -> Optional[Dict[str, Any]]:
        if not self._is_ashare_daily_batch_eligible(slot):
            return None
        px_field = resolved_exec_field or "open"
        batch_key = ("ashare_daily_batch_v1", slot_scope, px_field)
        existing = self.tradeability_cache.get(batch_key) if use_cache else None
        if existing is not None and session_id in existing["date_to_idx"] and all(s in existing["stock_to_idx"] for s in stock_list):
            return existing
        if use_cache and exec_price_df is not None and not exec_price_df.empty:
            date_set = list(dict.fromkeys([*_extract_session_strings(pd.DatetimeIndex(exec_price_df.index), slot.calendar), session_id]))
            stock_set = list(dict.fromkeys([*(str(c) for c in exec_price_df.columns), *stock_list]))
        elif existing is not None:
            try:
                cal_sessions = np.datetime_as_string(slot.calendar.sessions().to_numpy(dtype="datetime64[D]"), unit="D").tolist()
            except Exception:
                cal_sessions = []
            date_set = list(dict.fromkeys([*existing["dates"], *cal_sessions, session_id]))
            stock_set = list(dict.fromkeys([*existing["stocks"], *stock_list]))
        else:
            date_set, stock_set = [session_id], list(dict.fromkeys(stock_list))
        try:
            batch = slot.microstructure.daily_tradability_table(date_set, stock_set, execution_price_field=px_field)
        except ValueError:
            return None
        if batch is not None and use_cache:
            self.tradeability_cache[batch_key] = batch
        return batch

    def _filter_from_daily_batch(
        self, batch: Dict[str, Any], session_id: str, date_str: str, stock_list: List[str], *,
        side: str, require_non_st: bool, exec_price_df: Optional[pd.DataFrame], resolved_exec_field: Optional[str],
    ) -> tuple[List[str], bool]:
        from utils.price_adjustment import PriceScale, resolve_price_scale

        t_idx = batch["date_to_idx"][session_id]
        stock_to_idx = batch["stock_to_idx"]
        side_row = batch[{"buy": "buy_ok", "sell": "sell_ok", "both": "both_ok", "hold": "hold_ok"}[side]][t_idx]
        non_st_row = batch["non_st"][t_idx]
        raw_px_valid_row = batch["raw_px_valid"][t_idx]

        all_raw_valid = all(raw_px_valid_row[stock_to_idx[s]] for s in stock_list)
        if exec_price_df is None or all_raw_valid:
            return [s for s in stock_list if side_row[stock_to_idx[s]] and (not require_non_st or non_st_row[stock_to_idx[s]])], all_raw_valid

        limits_ok_row, paused_known_row = batch["limits_ok"][t_idx], batch["paused_known"][t_idx]
        halted_row, st_hist_row = batch["halted"][t_idx], batch["st_hist"][t_idx]
        bar_present_mat = batch.get("bar_present")
        bar_present_row = bar_present_mat[t_idx] if bar_present_mat is not None else None
        fallback_limits = batch["fallback_limits"]
        df_scale = resolve_price_scale(exec_price_df)
        df_is_raw = df_scale is PriceScale.RAW
        df_is_adjusted = True if df_scale is None else df_scale.is_adjusted
        key_idx = pd.Timestamp(date_str)
        if exec_price_df.index.tz is not None and key_idx.tzinfo is None:
            key_idx = key_idx.tz_localize(exec_price_df.index.tz)
        elif exec_price_df.index.tz is None and key_idx.tzinfo is not None:
            key_idx = key_idx.tz_convert("UTC").tz_localize(None)
        row_pos = int(exec_price_df.index.get_indexer([key_idx])[0]) if exec_price_df.index.is_unique else -1
        has_row = row_pos >= 0 if exec_price_df.index.is_unique else (key_idx in exec_price_df.index)

        allowed_list: List[str] = []
        used_df_fallback = False
        for stock in stock_list:
            si = stock_to_idx[stock]
            if require_non_st and not non_st_row[si]:
                continue
            if raw_px_valid_row[si]:
                if side_row[si]:
                    allowed_list.append(stock)
                continue
            if not has_row or stock not in exec_price_df.columns:
                continue
            val = exec_price_df.iloc[row_pos][stock] if row_pos >= 0 else exec_price_df.loc[key_idx, stock]
            if not self._is_valid_price(val):
                continue
            used_df_fallback = True
            if df_is_adjusted and resolved_exec_field not in {"open", "close"}:
                continue
            row_bar_present = True if bar_present_row is None else bool(bar_present_row[si])
            if side == "hold":
                if limits_ok_row[si] or not row_bar_present:
                    allowed_list.append(stock)
                continue
            if not limits_ok_row[si] or not df_is_raw or not paused_known_row[si] or halted_row[si]:
                continue
            hi, lo = fallback_limits.get((t_idx, si), (np.nan, np.nan))
            if not (np.isfinite(hi) and np.isfinite(lo)):
                continue
            buy_ok, sell_ok = (not st_hist_row[si]) and (float(val) < hi), float(val) > lo
            if (side == "buy" and buy_ok) or (side == "sell" and sell_ok) or (side == "both" and buy_ok and sell_ok):
                allowed_list.append(stock)
        return allowed_list, False

    @staticmethod
    def _normalize_execution_price_field(
        execution_price_field: Optional[str],
        exec_price_df: Optional[pd.DataFrame],
    ) -> Optional[str]:
        raw_field = (
            (execution_price_field.strip() if isinstance(execution_price_field, str) else execution_price_field)
            or getattr(exec_price_df, "attrs", {}).get("execution_price_field")
        )
        if isinstance(raw_field, str):
            raw_field = raw_field.strip() or None
        if raw_field is not None and raw_field not in {"open", "close"}:
            raise ValueError(f"unsupported execution_price_field: {raw_field!r}")
        return raw_field

    def _read_unresolved_execution_bars(
        self,
        slot: MarketSlot,
        conn: Optional[Any],
        unresolved: List[str],
        ts_utc: pd.Timestamp,
        session_id: str,
        date_str: str,
    ) -> tuple[Dict[str, Mapping[str, Any]], bool, Optional[Any]]:
        from utils.price_adjustment import PriceScale, resolve_price_scale

        bars_by_id: Dict[str, Mapping[str, Any]] = {}
        has_limit_cols = False
        bars_scale: Optional[PriceScale] = None
        try:
            bars = slot.bar_feed.read_execution_bars(
                unresolved, self._freq_obj, start_utc=ts_utc, end_utc=ts_utc
            )
            has_limit_cols = "high_limit" in bars.columns and "low_limit" in bars.columns
            bars_scale = resolve_price_scale(bars)
            if not bars.empty:
                bars_by_id = {
                    str(row["instrument_id"]): row
                    for row in bars.to_dict(orient="records")
                }
        except ValueError as exc:
            # Fail-closed on native A-share bar/schema errors (e.g., NATIVE_FACTOR_INVALID);
            # never swallow and fall back to exec_price_df.
            if self._is_native_cn_equity_slot(slot):
                raise
            # Minimal legacy DuckDB fixtures may omit high/low/volume/factor.
            if self.slot is None and conn is not None and _is_duckdb_conn(conn):
                legacy = read_legacy_daily_execution_rows(conn, unresolved, session_id)
                has_limit_cols = "high_limit" in legacy.columns and "low_limit" in legacy.columns
                bars_scale = PriceScale.RAW
                if not legacy.empty:
                    bars_by_id = {
                        str(row["instrument_id"]): row
                        for row in legacy.to_dict(orient="records")
                    }
            else:
                self.logger.warning(f"[VectorBT] Bar feed read failed at {date_str}: {exc}")
        return bars_by_id, has_limit_cols, bars_scale

    def _resolve_non_st_stocks(
        self,
        slot: MarketSlot,
        unresolved: List[str],
        ts_utc: pd.Timestamp,
        session_id: str,
        date_str: str,
    ) -> set[str]:
        # Optional ST flag via AuxFeatureSlot (silently absent on non-A-share slots).
        non_st_set = set(unresolved)
        try:
            st_grid = pd.DataFrame(
                {
                    "instrument_id": unresolved,
                    "timestamp_utc": pd.DatetimeIndex([ts_utc] * len(unresolved), tz="UTC"),
                    "session_id": [session_id] * len(unresolved),
                }
            )
            st_df = slot.read_aux_features(st_grid, features=["is_st"])
            if not st_df.empty and "is_st" in st_df.columns:
                st_map = st_df.set_index("instrument_id")["is_st"].to_dict()
                for stock in unresolved:
                    val = st_map.get(stock)
                    if pd.notna(val):
                        norm = str(val).strip().lower()
                        if norm not in {"0", "false", "f", "no", "n", ""}:
                            non_st_set.discard(stock)
        except (ValueError, KeyError, NotImplementedError, LookupError):
            pass
        except Exception as exc:
            self.logger.debug(f"[VectorBT] ST aux query skipped at {date_str}: {exc}")

        is_st_fn = getattr(slot.microstructure, "is_st_on", None)
        if callable(is_st_fn):
            fail_closed_st = getattr(slot.microstructure, "enforces_st_filter", False) is True
            for stock in unresolved:
                if stock in non_st_set:
                    try:
                        st_flag = is_st_fn(session_id, stock)
                    except Exception:
                        st_flag = None
                    if st_flag is True or (st_flag is None and fail_closed_st):
                        non_st_set.discard(stock)
        return non_st_set

    def _resolve_stock_exec_price_and_grid(
        self,
        slot: MarketSlot,
        stock: str,
        bar: Optional[Mapping[str, Any]],
        *,
        is_ashare: bool,
        bars_scale: Optional[Any],
        resolved_exec_field: Optional[str],
        exec_price_df: Optional[pd.DataFrame],
        date_str: str,
        ts_utc: pd.Timestamp,
        session_id: str,
    ) -> tuple[pd.DataFrame, Optional[float], bool]:
        from utils.price_adjustment import PriceScale, resolve_price_scale, tag_price_scale

        exec_px: Optional[float] = None
        exec_px_scale: Optional[PriceScale] = None
        exec_px_adjusted = False
        exec_px_from_df = False
        if bar is not None:
            entry_field = slot.microstructure.execution_profile.entry_price_field
            if is_ashare:
                default_field = "open" if self._is_legacy_jq_ashare_slot(slot) else entry_field
                raw_px = bar.get(resolved_exec_field or default_field)
            else:
                raw_px = bar.get(entry_field)
                if (raw_px is None or not pd.notna(raw_px)) and entry_field != "open":
                    raw_px = bar.get("close")
            if self._is_valid_price(raw_px):
                exec_px = float(raw_px)
                exec_px_scale = bars_scale
                exec_px_adjusted = bars_scale is not None and bars_scale.is_adjusted
        if exec_px is None and exec_price_df is not None and stock in exec_price_df.columns:
            key_idx = pd.Timestamp(date_str)
            if exec_price_df.index.tz is not None and key_idx.tzinfo is None:
                key_idx = key_idx.tz_localize(exec_price_df.index.tz)
            elif exec_price_df.index.tz is None and key_idx.tzinfo is not None:
                key_idx = key_idx.tz_convert("UTC").tz_localize(None)
            if key_idx in exec_price_df.index:
                val = exec_price_df.loc[key_idx, stock]
                if self._is_valid_price(val):
                    exec_px = float(val)
                    exec_px_from_df = True
                    df_scale = resolve_price_scale(exec_price_df)
                    exec_px_scale = df_scale
                    exec_px_adjusted = True if df_scale is None else df_scale.is_adjusted

        row_grid = pd.DataFrame(
            {
                "instrument_id": [stock],
                "timestamp_utc": pd.DatetimeIndex([ts_utc], tz="UTC"),
                "session_id": [session_id],
            }
        )
        is_unverified_ashare_bar = is_ashare and not exec_px_from_df and exec_px_scale is not PriceScale.RAW
        if exec_px is not None and is_ashare and ((exec_px_from_df and exec_px_adjusted) or is_unverified_ashare_bar):
            if resolved_exec_field in {"open", "close"} and self._freq_obj.canonical in {"1d", "5min"}:
                # Native A-share microstructures reject adjusted close frames fail-closed; pass only raw lookup keys.
                if self._is_legacy_jq_ashare_slot(slot):
                    row_grid["close"] = exec_px
                    if exec_px_scale is not None:
                        tag_price_scale(row_grid, exec_px_scale)
                row_grid["execution_price_field"] = resolved_exec_field
                row_grid["bar_frequency"] = self._freq_obj.canonical
                row_grid["bar_timestamp_utc"] = pd.DatetimeIndex([ts_utc], tz="UTC")
            else:
                # Fail-closed when adjusted or scale-unverified fallback lacks explicit field/frequency.
                exec_px = None
        elif exec_px is not None:
            row_grid["close"] = exec_px
            if exec_px_scale is not None:
                tag_price_scale(row_grid, exec_px_scale)
        return row_grid, exec_px, exec_px_from_df

    @staticmethod
    def _evaluate_stock_tradability_state(
        slot: MarketSlot,
        stock: str,
        bar: Optional[Mapping[str, Any]],
        row_grid: pd.DataFrame,
        exec_px: Optional[float],
        *,
        is_ashare: bool,
        has_limit_cols: bool,
        is_non_st: bool,
        exec_px_from_df: bool = False,
    ) -> Dict[str, bool]:
        if is_ashare:
            resolve_status = getattr(slot.microstructure, "resolve_daily_status", None)
            if callable(resolve_status):
                session_id = str(row_grid["session_id"].iloc[0])
                limits_ok, paused_known, _halted, bar_present = resolve_status(session_id, stock)
                hold_limits_ok = bool(limits_ok or (exec_px_from_df and bar is None and not bar_present))
            else:
                limits_ok = True
                paused_known = True
                if bar is not None:
                    if has_limit_cols:
                        limits_ok = bool(
                            SlotDataProvider._is_finite_number(bar.get("high_limit"))
                            and SlotDataProvider._is_finite_number(bar.get("low_limit"))
                        )
                    if "paused" in bar:
                        p_val = bar.get("paused")
                        paused_known = bool(
                            isinstance(p_val, (bool, np.bool_))
                            or SlotDataProvider._is_finite_number(p_val)
                        )
                hold_limits_ok = limits_ok
            valid = bool(exec_px is not None and limits_ok)
            if not valid or not paused_known:
                buy_ok = False
                sell_ok = False
            else:
                buy_ok = bool(
                    slot.microstructure.tradability_mask(
                        row_grid.assign(side="buy"), instrument_id=stock
                    ).iloc[0]
                )
                try:
                    sell_ok = bool(
                        slot.microstructure.tradability_mask(
                            row_grid.assign(side="sell"),
                            instrument_id=stock,
                            exclude_st=False,
                        ).iloc[0]
                    )
                except TypeError:
                    sell_ok = bool(
                        slot.microstructure.tradability_mask(
                            row_grid.assign(side="sell"), instrument_id=stock
                        ).iloc[0]
                    )
            hold_ok = bool(exec_px is not None and hold_limits_ok)
        else:
            buy_ok = bool(
                slot.microstructure.tradability_mask(
                    row_grid.assign(side="buy"), instrument_id=stock
                ).iloc[0]
            )
            sell_ok = bool(
                slot.microstructure.tradability_mask(
                    row_grid.assign(side="sell"), instrument_id=stock
                ).iloc[0]
            )
            hold_ok = bool(
                slot.microstructure.tradability_mask(
                    row_grid, instrument_id=stock
                ).iloc[0]
            )
        return {
            "buy": buy_ok,
            "sell": sell_ok,
            "both": bool(buy_ok and sell_ok),
            "hold": hold_ok,
            "non_st": is_non_st,
        }

    def filter_tradeable_stocks(
        self,
        date_str: str,
        stock_list: List[str],
        *,
        side: str = "both",
        require_non_st: bool = True,
        price_db_conn: Optional[Any] = None,
        price_db_path: Optional[str] = None,
        exec_price_df: Optional[pd.DataFrame] = None,
        execution_price_field: Optional[str] = None,
        entry_session_ids: Optional[Mapping[str, str]] = None,
        on_conn_opened: Optional[Any] = None,
    ) -> List[str]:
        """Filter ``stock_list`` via ``slot.microstructure.tradability_mask``."""
        if not stock_list:
            return []
        if side not in {"buy", "sell", "both", "hold"}:
            raise ValueError(f"unsupported trade side: {side}")
        resolved_exec_field = self._normalize_execution_price_field(execution_price_field, exec_price_df)
        entry_sessions = (
            {str(k): str(v) for k, v in entry_session_ids.items() if v is not None}
            if entry_session_ids and side in {"sell", "both"}
            else {}
        )

        try:
            slot, conn, newly_opened = self._resolve_slot_and_conn(
                price_db_conn, price_db_path
            )
            if newly_opened and conn is not None and on_conn_opened is not None:
                on_conn_opened(conn)
        except MarketDbProfileError:
            raise
        except Exception as exc:
            self.logger.warning(f"[VectorBT] Cannot connect to market slot DB: {exc}")
            return []

        if slot is None:
            return stock_list

        anchor = self._resolve_bar_anchor(slot, date_str)
        if anchor is None:
            return []
        ts_utc, session_id = anchor
        exact_daily_anchor = True
        if self.frequency == "1d" and not _SESSION_DATE_RE.fullmatch(date_str):
            expected = self._resolve_bar_anchor(slot, session_id)
            exact_daily_anchor = bool(expected is not None and ts_utc == expected[0])

        slot_scope, cache_allowed = self._slot_cache_scope_and_mutability(slot)
        entry_key = tuple((s, entry_sessions.get(s)) for s in stock_list) if entry_sessions else None
        cache_key = (
            ("directional", self.frequency, slot_scope, exact_daily_anchor, date_str, tuple(stock_list), side, require_non_st, resolved_exec_field)
            if entry_key is None
            else ("directional", self.frequency, slot_scope, exact_daily_anchor, date_str, tuple(stock_list), side, require_non_st, resolved_exec_field, entry_key)
        )
        if cache_allowed and exact_daily_anchor and cache_key in self.tradeability_cache:
            return list(self.tradeability_cache[cache_key])

        batch = (
            self._get_or_prefetch_daily_batch(
                slot, session_id, stock_list,
                exec_price_df=exec_price_df, resolved_exec_field=resolved_exec_field,
                use_cache=cache_allowed, slot_scope=slot_scope,
            )
            if exact_daily_anchor and not entry_sessions
            else None
        )
        if batch is not None:
            allowed, cacheable = self._filter_from_daily_batch(
                batch, session_id, date_str, stock_list,
                side=side, require_non_st=require_non_st,
                exec_price_df=exec_price_df, resolved_exec_field=resolved_exec_field,
            )
            if cache_allowed and cacheable:
                self.tradeability_cache[cache_key] = list(allowed)
            return allowed

        row_cache = self.tradeability_cache if cache_allowed else None
        row_key_fn = lambda s: (
            ("directional_row", self.frequency, slot_scope, exact_daily_anchor, date_str, s, resolved_exec_field)
            if s not in entry_sessions
            else ("directional_row", self.frequency, slot_scope, exact_daily_anchor, date_str, s, resolved_exec_field, entry_sessions[s])
        )
        unresolved = [s for s in stock_list if row_cache is None or row_key_fn(s) not in row_cache]
        local_states: Dict[str, Dict[str, bool]] = {}
        any_df_dependent = False

        if unresolved:
            bars_by_id, has_limit_cols, bars_scale = self._read_unresolved_execution_bars(
                slot, conn, unresolved, ts_utc, session_id, date_str
            )
            non_st_set = self._resolve_non_st_stocks(slot, unresolved, ts_utc, session_id, date_str)
            is_ashare = self._uses_cn_equity_microstructure_contract(slot)
            for stock in unresolved:
                bar = bars_by_id.get(stock)
                row_grid, exec_px, exec_px_from_df = self._resolve_stock_exec_price_and_grid(
                    slot,
                    stock,
                    bar,
                    is_ashare=is_ashare,
                    bars_scale=bars_scale,
                    resolved_exec_field=resolved_exec_field,
                    exec_price_df=exec_price_df,
                    date_str=date_str,
                    ts_utc=ts_utc,
                    session_id=session_id,
                )
                if stock in entry_sessions:
                    row_grid["entry_session_id"] = entry_sessions[stock]
                is_df_dependent = exec_px is None or exec_px_from_df
                if is_df_dependent:
                    any_df_dependent = True
                state = self._evaluate_stock_tradability_state(
                    slot,
                    stock,
                    bar,
                    row_grid,
                    exec_px,
                    is_ashare=is_ashare,
                    has_limit_cols=has_limit_cols,
                    is_non_st=stock in non_st_set,
                    exec_px_from_df=exec_px_from_df,
                )
                local_states[stock] = state
                if row_cache is not None and not is_df_dependent:
                    row_cache[row_key_fn(stock)] = state

        allowed: List[str] = []
        for stock in stock_list:
            state = local_states.get(stock)
            if state is None and row_cache is not None:
                state = row_cache.get(row_key_fn(stock))
            if state is None:
                continue
            if state[side] and (not require_non_st or state["non_st"]):
                allowed.append(stock)

        if row_cache is not None and not any_df_dependent and exact_daily_anchor:
            row_cache[cache_key] = list(allowed)
        return allowed

    def _bar_schedule_for_slot(self, slot: MarketSlot) -> Optional[BarSchedule]:
        """Resolve a ``BarSchedule`` matching ``slot.calendar`` and ``self._freq_obj``."""
        feed_schedule = getattr(slot.bar_feed, "schedule", None)
        if (
            isinstance(feed_schedule, BarSchedule)
            and feed_schedule.frequency.canonical == self._freq_obj.canonical
        ):
            return feed_schedule
        cal = slot.calendar
        if cal is None or not hasattr(cal, "_intervals"):
            return None
        cache_key = (id(slot.bar_feed), id(cal), str(self.frequency))
        cached = self._bar_schedule_cache.get(cache_key)
        if cached is not None:
            return cached
        bucket_strategy = getattr(slot.bar_feed, "bucket_strategy", None)
        if (
            getattr(cal, "is_domestic_futures", False)
            and self._freq_obj.kind != "week"
            and bucket_strategy is None
        ):
            return None
        view = getattr(slot.bar_feed, "view", "ETH")
        schedule = BarSchedule(
            cal, self._freq_obj, view=view, bucket_strategy=bucket_strategy
        )
        self._bar_schedule_cache[cache_key] = schedule
        return schedule

    def _session_completed_at(
        self,
        slot: MarketSlot,
        session_id: str,
        schedule: Optional[BarSchedule],
    ) -> Optional[pd.Timestamp]:
        """Return the UTC completion timestamp (``available_at``) of ``session_id``."""
        if schedule is not None:
            slots = schedule.for_session(session_id)
            if not slots.empty:
                last_start = (
                    pd.Timestamp(slots["start_utc"].iloc[-1])
                    .tz_convert("UTC")
                    .as_unit("ns")
                )
                return schedule.available_at(last_start).tz_convert("UTC")
        cal = slot.calendar
        if cal is not None and hasattr(cal, "session_on") and hasattr(cal, "_intervals"):
            view = getattr(slot.bar_feed, "view", "ETH")
            sess = cal.session_on(session_id, view)
            if sess is not None and sess.segments:
                return pd.Timestamp(sess.segments[-1][1]).tz_convert("UTC")
        return None

    def _latest_started_session_day(
        self,
        slot: MarketSlot,
        as_of_utc: pd.Timestamp,
    ) -> Optional[pd.Timestamp]:
        """Return the latest session date in ``slot.calendar`` opened strictly before ``as_of_utc``."""
        cal = slot.calendar
        view = getattr(slot.bar_feed, "view", "ETH")
        opens = getattr(cal, "_opens", None)
        intervals = getattr(cal, "_intervals", None)
        if isinstance(opens, Mapping) and isinstance(intervals, Mapping) and view in opens:
            view_opens = opens[view]
            view_intervals = intervals[view]
            if not view_opens:
                return None
            pos = bisect_left(view_opens, as_of_utc) - 1
            if pos < 0:
                return None
            day = pd.Timestamp(view_intervals[pos][2].session_date).normalize()
            day = min(day, cal.end)
            return day if day >= cal.start else None
        return self.session_date_for_bar(as_of_utc, daily_naive=False, cal=cal)

    def liquidity_as_of_key(
        self,
        bar_key: str,
        price_db_conn: Optional[Any] = None,
        price_db_path: Optional[str] = None,
    ) -> str:
        """Resolve a signal bar key to its ``BarSchedule.available_at()`` publication key."""
        if self._is_date_only_key(bar_key):
            return bar_key
        slot, _, _ = self._resolve_slot_and_conn(price_db_conn, price_db_path)
        if slot is None:
            return bar_key
        ts = pd.Timestamp(bar_key)
        ts_utc = (
            ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        ).as_unit("ns")
        schedule = self._bar_schedule_for_slot(slot)
        if schedule is not None:
            try:
                return schedule.available_at(ts_utc).isoformat()
            except Exception:
                return bar_key
        cal = slot.calendar
        if (
            self._freq_obj.kind in ("session", "week")
            and cal is not None
            and hasattr(cal, "session_at")
            and hasattr(cal, "_intervals")
        ):
            view = getattr(slot.bar_feed, "view", "ETH")
            try:
                sess = cal.session_at(ts_utc, view, frequency=self._freq_obj)
                if sess is not None and sess.segments:
                    return pd.Timestamp(sess.segments[-1][1]).tz_convert("UTC").isoformat()
            except Exception:
                return bar_key
        return bar_key

    @staticmethod
    def _resolve_roll_schedule_contract(
        roll_schedule: Any,
        inst_id: str,
        session_id: Optional[str],
        ts_val: Any,
    ) -> Optional[str]:
        """Resolve a concrete contract ID from an optional ``slot.roll_schedule`` helper."""
        if roll_schedule is None:
            return None
        if callable(roll_schedule):
            try:
                res = roll_schedule(inst_id, session_id)
            except TypeError:
                if ts_val is None or pd.isna(ts_val):
                    return None
                res = roll_schedule(inst_id, ts_val)
            if res is not None and pd.notna(res):
                text = str(res).strip()
                return text or None
            return None
        if isinstance(roll_schedule, Mapping):
            if session_id is not None and (inst_id, session_id) in roll_schedule:
                val = roll_schedule[(inst_id, session_id)]
                if val is not None and pd.notna(val):
                    text = str(val).strip()
                    return text or None
            entry = roll_schedule.get(inst_id)
            if isinstance(entry, Mapping) and session_id is not None:
                val = entry.get(session_id)
                if val is not None and pd.notna(val):
                    text = str(val).strip()
                    return text or None
            elif isinstance(entry, str) and entry.strip():
                return entry.strip()
            return None
        if isinstance(roll_schedule, pd.DataFrame) and not roll_schedule.empty:
            mask = pd.Series(True, index=roll_schedule.index)
            if "product_root" in roll_schedule.columns:
                mask &= roll_schedule["product_root"].astype(str).eq(inst_id)
            elif "instrument_id" in roll_schedule.columns:
                mask &= roll_schedule["instrument_id"].astype(str).eq(inst_id)
            if session_id is not None:
                if "effective_session_id" in roll_schedule.columns:
                    mask &= roll_schedule["effective_session_id"].astype(str).eq(session_id)
                elif "session_id" in roll_schedule.columns:
                    mask &= roll_schedule["session_id"].astype(str).eq(session_id)
            matched = roll_schedule.loc[mask]
            if not matched.empty:
                for col in ("to_contract", "concrete_instrument_id", "contract_id"):
                    if col in matched.columns and pd.notna(matched[col].iloc[0]):
                        text = str(matched[col].iloc[0]).strip()
                        if text:
                            return text
        return None

    def _resolve_bar_contract_multipliers(
        self,
        slot: Optional[MarketSlot],
        bars: pd.DataFrame,
    ) -> pd.Series:
        """Resolve per-row ``contract_multiplier`` for OHLCV ``volume * close`` fallback."""
        if bars.empty:
            return pd.Series(dtype=float, index=bars.index)
        universe = getattr(slot, "universe", None) if slot is not None else None
        spec_fn = getattr(universe, "instrument_spec", None)
        if not callable(spec_fn):
            return pd.Series(1.0, index=bars.index, dtype=float)

        spec_mult_cache: Dict[str, Optional[float]] = {}

        def _spec_multiplier(target_id: str) -> Optional[float]:
            if target_id in spec_mult_cache:
                return spec_mult_cache[target_id]
            try:
                spec = spec_fn(target_id)
            except (KeyError, ValueError, LookupError):
                spec_mult_cache[target_id] = None
                return None
            raw_mult = getattr(spec, "contract_multiplier", 1.0)
            mult_val = float(raw_mult)
            if not np.isfinite(mult_val) or mult_val <= 0:
                raise ValueError(
                    f"Invalid contract_multiplier for {target_id!r}: {raw_mult!r}"
                )
            spec_mult_cache[target_id] = mult_val
            return mult_val

        roll_schedule = getattr(slot, "roll_schedule", None)
        resolve_active_fn = getattr(universe, "resolve_active_contract", None)
        concrete_col = (
            "concrete_instrument_id"
            if "concrete_instrument_id" in bars.columns
            else ("contract_id" if "contract_id" in bars.columns else None)
        )
        has_session_col = "session_id" in bars.columns
        has_ts_col = "timestamp_utc" in bars.columns

        inst_vals = (
            bars["instrument_id"].tolist()
            if "instrument_id" in bars.columns
            else [None] * len(bars)
        )
        concrete_vals = bars[concrete_col].tolist() if concrete_col else [None] * len(bars)
        session_vals = bars["session_id"].tolist() if has_session_col else [None] * len(bars)
        ts_vals = bars["timestamp_utc"].tolist() if has_ts_col else [None] * len(bars)

        row_cache: Dict[tuple[str, str, str], float] = {}
        multipliers: List[float] = []
        for inst_raw, concrete_raw, sid_raw, ts_raw in zip(
            inst_vals, concrete_vals, session_vals, ts_vals
        ):
            inst_id = (
                str(inst_raw).strip()
                if inst_raw is not None and pd.notna(inst_raw)
                else ""
            )
            concrete_id = (
                str(concrete_raw).strip()
                if concrete_raw is not None and pd.notna(concrete_raw)
                else ""
            )
            if not concrete_id and roll_schedule is None and inst_id:
                direct_mult = _spec_multiplier(inst_id)
                if direct_mult is not None:
                    multipliers.append(direct_mult)
                    continue

            sid_str: Optional[str] = (
                str(sid_raw).strip()
                if sid_raw is not None and pd.notna(sid_raw)
                else None
            )
            if (
                sid_str is None
                and roll_schedule is not None
                and ts_raw is not None
                and pd.notna(ts_raw)
                and slot is not None
                and slot.calendar is not None
            ):
                sid_str = self.session_date_for_bar(
                    ts_raw, daily_naive=False, cal=slot.calendar
                ).strftime("%Y-%m-%d")

            cache_key = (inst_id, concrete_id, sid_str or "")
            if (concrete_id or roll_schedule is not None) and cache_key in row_cache:
                multipliers.append(row_cache[cache_key])
                continue

            mult: Optional[float] = None
            if concrete_id:
                mult = _spec_multiplier(concrete_id)
            if mult is None and roll_schedule is not None and inst_id:
                sched_contract = self._resolve_roll_schedule_contract(
                    roll_schedule, inst_id, sid_str, ts_raw
                )
                if sched_contract:
                    mult = _spec_multiplier(sched_contract)
            if mult is None and inst_id:
                mult = _spec_multiplier(inst_id)
            if (
                mult is None
                and callable(resolve_active_fn)
                and inst_id
                and ts_raw is not None
                and pd.notna(ts_raw)
            ):
                ts_utc = pd.Timestamp(ts_raw)
                ts_utc = (
                    ts_utc.tz_localize("UTC")
                    if ts_utc.tzinfo is None
                    else ts_utc.tz_convert("UTC")
                )
                try:
                    active_id = resolve_active_fn(inst_id, as_of_utc=ts_utc.to_pydatetime())
                    if active_id is not None and pd.notna(active_id):
                        active_str = str(active_id).strip()
                        if active_str:
                            mult = _spec_multiplier(active_str)
                except (KeyError, ValueError, LookupError):
                    mult = None

            resolved = float(mult) if mult is not None else 1.0
            if concrete_id or roll_schedule is not None:
                row_cache[cache_key] = resolved
            multipliers.append(resolved)

        return pd.Series(multipliers, index=bars.index, dtype=float)

    def _resolve_traded_value_series(
        self,
        slot: Optional[MarketSlot],
        bars: pd.DataFrame,
    ) -> pd.Series:
        """Resolve per-bar traded value, falling back to ``volume * close * multiplier`` only when ``money`` is missing."""
        if bars.empty:
            return pd.Series(dtype=float)
        has_money_col = "money" in bars.columns
        has_vc = "volume" in bars.columns and "close" in bars.columns
        if not has_money_col and not has_vc:
            return pd.Series(dtype=float)

        if has_money_col:
            raw_money = bars["money"]
            money_num = pd.to_numeric(raw_money, errors="coerce").astype(float)
            money_missing = raw_money.isna() | (
                money_num.isna() & raw_money.astype(str).str.strip().eq("")
            )
            traded = money_num.copy()
        else:
            money_missing = pd.Series(True, index=bars.index, dtype=bool)
            traded = pd.Series(np.nan, index=bars.index, dtype=float)

        if bool(money_missing.any()) and has_vc:
            missing_bars = bars.loc[money_missing]
            vol = pd.to_numeric(missing_bars["volume"], errors="coerce").astype(float)
            close = pd.to_numeric(missing_bars["close"], errors="coerce").astype(float)
            valid_vc = (
                vol.notna()
                & np.isfinite(vol)
                & (vol >= 0)
                & close.notna()
                & np.isfinite(close)
                & (close > 0)
            )
            fallback = pd.Series(np.nan, index=missing_bars.index, dtype=float)
            if bool(valid_vc.any()):
                mult = self._resolve_bar_contract_multipliers(
                    slot, missing_bars.loc[valid_vc]
                )
                fallback.loc[valid_vc] = (
                    vol.loc[valid_vc] * close.loc[valid_vc] * mult
                )
            traded.loc[money_missing] = fallback

        return traded

    def _read_traded_value_bars(
        self,
        stocks: List[str],
        as_of_date_str: str,
        lookback_calendar_days: int,
        price_db_conn: Optional[Any],
        price_db_path: Optional[str],
    ) -> tuple[pd.DataFrame, Optional[MarketSlot], Optional[pd.Timestamp], Optional[pd.Timestamp]]:
        """Read causally truncated execution bars with valid non-negative finite traded value."""
        slot, _, _ = self._resolve_slot_and_conn(price_db_conn, price_db_path)
        if slot is None:
            return pd.DataFrame(), None, None, None
        as_of_ts = pd.Timestamp(as_of_date_str)
        if not self._is_date_only_key(as_of_date_str):
            as_of_utc: Optional[pd.Timestamp] = (
                as_of_ts.tz_localize("UTC")
                if as_of_ts.tzinfo is None
                else as_of_ts.tz_convert("UTC")
            )
            end_day = self._latest_started_session_day(slot, as_of_utc)
            if end_day is None:
                return pd.DataFrame(), slot, as_of_utc, None
        else:
            as_of_utc = None
            end_day = as_of_ts.normalize()
        start_day = max(
            slot.calendar.start,
            end_day - pd.Timedelta(days=int(lookback_calendar_days)),
        )
        bounds = self._window_utc_bounds(
            slot,
            start_date=start_day.strftime("%Y-%m-%d"),
            end_date=end_day.strftime("%Y-%m-%d"),
        )
        if bounds is None:
            return pd.DataFrame(), slot, as_of_utc, end_day
        bars = slot.bar_feed.read_execution_bars(
            stocks, self._freq_obj, start_utc=bounds[0], end_utc=bounds[1]
        )
        schedule = self._bar_schedule_for_slot(slot)
        if as_of_utc is not None and not bars.empty:
            if "available_at_utc" in bars.columns and bars["available_at_utc"].notna().all():
                avail_utc = pd.to_datetime(bars["available_at_utc"], utc=True)
            elif schedule is not None and "timestamp_utc" in bars.columns:
                ts_utc = pd.to_datetime(bars["timestamp_utc"], utc=True)
                avail_map = {
                    ts: schedule.available_at(
                        pd.Timestamp(ts).tz_convert("UTC").as_unit("ns")
                    )
                    for ts in ts_utc.unique()
                }
                avail_utc = pd.to_datetime(ts_utc.map(avail_map), utc=True)
            elif "timestamp_utc" in bars.columns:
                avail_utc = pd.to_datetime(bars["timestamp_utc"], utc=True)
            else:
                avail_utc = None
            if avail_utc is not None:
                bars = bars.loc[avail_utc <= as_of_utc]
        if bars.empty:
            return pd.DataFrame(), slot, as_of_utc, end_day
        traded = self._resolve_traded_value_series(slot, bars)
        valid = bars.assign(_traded=traded)
        valid = valid.loc[
            valid["_traded"].notna()
            & np.isfinite(valid["_traded"])
            & (valid["_traded"] >= 0)
        ]
        if valid.empty:
            return pd.DataFrame(), slot, as_of_utc, end_day
        if "session_id" in valid.columns and valid["session_id"].notna().all():
            session_ids = valid["session_id"].astype(str)
        else:
            session_ids = pd.to_datetime(valid["timestamp_utc"], utc=True).map(
                lambda ts: self.session_date_for_bar(
                    ts, daily_naive=False, cal=slot.calendar
                ).strftime("%Y-%m-%d")
            )
        return valid.assign(_session_id=session_ids), slot, as_of_utc, end_day

    def average_daily_traded_value(
        self,
        stocks: List[str],
        as_of_date_str: str,
        lookback_days: int,
        price_db_conn: Optional[Any],
        price_db_path: Optional[str],
        *,
        include_incomplete_session: bool = False,
    ) -> Dict[str, float]:
        """Trailing average daily traded value (ADV) per instrument up to ``as_of_date_str``.

        Execution bars are truncated causally at ``as_of_utc`` (when timestamped),
        summed by ``(instrument_id, session_id)`` to obtain each session's total
        traded value, and averaged over the trailing ``lookback_days`` sessions.

        Incomplete intraday session policy: when ``as_of_date_str`` specifies an
        intraday timestamp strictly earlier than ``end_day``'s final calendar bar,
        the in-progress session is excluded by default
        (``include_incomplete_session=False``) so partial-day volume does not
        understate ADV; pass ``include_incomplete_session=True`` to include the
        observed partial session sum up to ``as_of_utc``.

        Weekly bars (``1w``) carry the full week's traded value on the week's
        final session, so each weekly bar is normalized by the actual number of
        trading sessions in that week before averaging over the trailing
        ``lookback_days`` trading sessions.
        """
        if not stocks:
            return {}
        lookback = int(lookback_days)
        if lookback <= 0:
            raise ValueError(f"lookback_days must be positive, got {lookback_days!r}")

        cache_key = (as_of_date_str, lookback, bool(include_incomplete_session))
        cached = self._adv_cache.setdefault(cache_key, {})
        missing = [s for s in stocks if s not in cached]
        if missing:
            try:
                valid, slot, as_of_utc, end_day = self._read_traded_value_bars(
                    missing,
                    as_of_date_str,
                    max(lookback * 4, 90),
                    price_db_conn,
                    price_db_path,
                )
                if not valid.empty and slot is not None:
                    if (
                        not include_incomplete_session
                        and as_of_utc is not None
                        and self._freq_obj.kind == "intraday"
                    ):
                        schedule = self._bar_schedule_for_slot(slot)
                        incomplete_sessions = {
                            str(sid)
                            for sid in valid["_session_id"].unique()
                            if (
                                (
                                    completed_at := self._session_completed_at(
                                        slot, str(sid), schedule
                                    )
                                )
                                is not None
                                and as_of_utc < completed_at
                            )
                        }
                        if incomplete_sessions:
                            # Exclude unfinished sessions so partial-day sums are
                            # never averaged on the same footing as full days.
                            valid = valid.loc[
                                ~valid["_session_id"].astype(str).isin(incomplete_sessions)
                            ]
                    if not valid.empty:
                        daily_totals = (
                            valid.groupby(["instrument_id", "_session_id"], sort=False)[
                                "_traded"
                            ]
                            .sum()
                            .reset_index()
                            .sort_values("_session_id")
                        )
                        if self._freq_obj.kind == "week":
                            session_counts = {
                                str(sid): self._week_session_count(slot.calendar, str(sid))
                                for sid in daily_totals["_session_id"].unique()
                            }
                            for stock_code, grp in daily_totals.groupby(
                                "instrument_id", sort=False
                            ):
                                daily_series: List[float] = []
                                for sid, traded_val in zip(
                                    grp["_session_id"], grp["_traded"]
                                ):
                                    n_sess = session_counts.get(str(sid))
                                    if n_sess is None or n_sess <= 0:
                                        raise ValueError(
                                            f"Cannot determine session count for weekly bar {sid!r}"
                                        )
                                    daily_val = float(traded_val) / float(n_sess)
                                    daily_series.extend([daily_val] * int(n_sess))
                                if daily_series:
                                    cached[str(stock_code)] = float(
                                        np.mean(daily_series[-lookback:])
                                    )
                        else:
                            for stock_code, grp in daily_totals.groupby(
                                "instrument_id", sort=False
                            ):
                                cached[str(stock_code)] = float(
                                    grp["_traded"].tail(lookback).mean()
                                )
            except Exception as exc:
                self.logger.warning(f"[Overlay] ADV query failed at {as_of_date_str}: {exc}")
            for s in missing:
                cached.setdefault(s, None)
        return {s: cached[s] for s in stocks if cached.get(s) is not None}

    def average_daily_value(
        self,
        stocks: List[str],
        as_of_date_str: str,
        lookback_days: int,
        price_db_conn: Optional[Any],
        price_db_path: Optional[str],
        *,
        include_incomplete_session: bool = False,
    ) -> Dict[str, float]:
        """Backward-compatible alias forwarding to :meth:`average_daily_traded_value`."""
        return self.average_daily_traded_value(
            stocks,
            as_of_date_str,
            lookback_days,
            price_db_conn,
            price_db_path,
            include_incomplete_session=include_incomplete_session,
        )

    def average_bar_traded_value(
        self,
        stocks: List[str],
        as_of_date_str: str,
        lookback_bars: int,
        price_db_conn: Optional[Any],
        price_db_path: Optional[str],
    ) -> Dict[str, float]:
        """Trailing average single-bar traded value (ABV) per instrument up to ``as_of_date_str``."""
        if not stocks:
            return {}
        lookback = int(lookback_bars)
        if lookback <= 0:
            raise ValueError(f"lookback_bars must be positive, got {lookback_bars!r}")

        cache_key = (as_of_date_str, lookback)
        cached = self._abv_cache.setdefault(cache_key, {})
        missing = [s for s in stocks if s not in cached]
        if missing:
            try:
                if self._freq_obj.kind == "intraday":
                    bpd = self.bars_per_session(price_db_conn, price_db_path)
                    est_days = max(int(np.ceil(lookback / max(bpd, 1.0))) * 4, 90)
                elif self._freq_obj.kind == "week":
                    est_days = max(lookback * 14, 90)
                else:
                    est_days = max(lookback * 4, 90)
                valid, _, _, _ = self._read_traded_value_bars(
                    missing, as_of_date_str, est_days, price_db_conn, price_db_path
                )
                if not valid.empty:
                    valid = valid.sort_values("timestamp_utc")
                    for stock_code, grp in valid.groupby("instrument_id", sort=False):
                        cached[str(stock_code)] = float(
                            grp["_traded"].tail(lookback).mean()
                        )
            except Exception as exc:
                self.logger.warning(f"[Overlay] ABV query failed at {as_of_date_str}: {exc}")
            for s in missing:
                cached.setdefault(s, None)
        return {s: cached[s] for s in stocks if cached.get(s) is not None}

    def liquidity_weight_caps(
        self,
        stocks: List[str],
        as_of_date_str: str,
        *,
        liq_config: Mapping[str, Any],
        raw_liq_config: Optional[Mapping[str, Any]] = None,
        holding_period: Union[int, float],
        capital: float,
        price_db_conn: Optional[Any],
        price_db_path: Optional[str],
        adv_fetcher: Optional[Any] = None,
    ) -> Dict[str, float]:
        """Resolve liquidity basis/units and compute per-name absolute weight caps."""
        if not stocks or capital <= 0:
            return {}
        raw = raw_liq_config if isinstance(raw_liq_config, Mapping) else {}
        basis_raw = liq_config.get("liquidity_basis", raw.get("liquidity_basis", "adv"))
        unit_raw = liq_config.get(
            "holding_period_unit", raw.get("holding_period_unit", "bars")
        )
        basis = basis_raw.strip().lower() if isinstance(basis_raw, str) else ""
        if basis not in {"adv", "abv"}:
            raise ValueError(
                f"Unsupported liquidity_basis: {basis_raw!r}; expected 'adv' or 'abv'"
            )
        unit = unit_raw.strip().lower() if isinstance(unit_raw, str) else ""
        if unit not in {"bars", "days"}:
            raise ValueError(
                f"Unsupported holding_period_unit: {unit_raw!r}; expected 'bars' or 'days'"
            )

        if basis == "abv":
            raw_abv_lb = liq_config.get("abv_lookback_bars")
            if raw_abv_lb is None:
                raw_abv_lb = raw.get("abv_lookback_bars")
            if raw_abv_lb is not None:
                lookback = int(raw_abv_lb)
                if lookback <= 0:
                    raise ValueError(
                        f"abv_lookback_bars must be positive, got {raw_abv_lb!r}"
                    )
            else:
                lookback = int(liq_config["adv_lookback_days"])
            liq_values = self.average_bar_traded_value(
                stocks, as_of_date_str, lookback, price_db_conn, price_db_path
            )
        else:
            lookback = int(liq_config["adv_lookback_days"])
            if adv_fetcher is not None:
                liq_values = adv_fetcher(stocks, as_of_date_str, lookback)
            else:
                liq_values = self.average_daily_traded_value(
                    stocks, as_of_date_str, lookback, price_db_conn, price_db_path
                )

        bars_per_day = (
            self.bars_per_session(price_db_conn, price_db_path)
            if ((basis == "adv" and unit == "bars") or (basis == "abv" and unit == "days"))
            else None
        )
        return compute_liquidity_weight_caps(
            liq_values,
            stocks,
            max_participation=float(liq_config["max_participation"]),
            holding_period=holding_period,
            capital=capital,
            holding_period_unit=unit,
            bars_per_day=bars_per_day,
            liquidity_basis=basis,
        )

    def style_exposures_for(
        self,
        stocks: List[str],
        as_of_date_str: str,
        price_db_conn: Optional[Any],
        price_db_path: Optional[str],
    ) -> Optional[pd.DataFrame]:
        """Latest style exposures (<= ``as_of_date_str``) via ``slot.read_aux_features``."""
        if not stocks:
            return None

        if as_of_date_str not in self._style_exposure_cache:
            slot, _, _ = self._resolve_slot_and_conn(price_db_conn, price_db_path)
            if slot is None:
                self._style_exposure_cache[as_of_date_str] = None
                return None
            list_fn = getattr(slot.aux_features, "list_table_features", None)
            features = list_fn("style_factor_exposure") if callable(list_fn) else []
            if not features:
                self._style_exposure_cache[as_of_date_str] = None
                return None
            try:
                end_day = pd.Timestamp(as_of_date_str).normalize()
                start_day = max(slot.calendar.start, end_day - pd.Timedelta(days=365))
                cal_grid = slot.calendar.bar_grid("1d", start_day, end_day)
                if cal_grid.empty:
                    self._style_exposure_cache[as_of_date_str] = None
                    return None
                unique_stocks = sorted(set(stocks))
                grid = (
                    pd.MultiIndex.from_product(
                        [unique_stocks, range(len(cal_grid))],
                        names=["instrument_id", "_pos"],
                    )
                    .to_frame(index=False)
                )
                grid["timestamp_utc"] = cal_grid["timestamp_utc"].to_numpy()[grid["_pos"].to_numpy()]
                grid["session_id"] = cal_grid["session_id"].to_numpy()[grid["_pos"].to_numpy()]
                grid = grid.drop(columns=["_pos"])
                aux = slot.read_aux_features(grid, features=features)
                if aux.empty:
                    self._style_exposure_cache[as_of_date_str] = None
                else:
                    latest_day = str(aux["session_id"].max())
                    latest = aux.loc[aux["session_id"].eq(latest_day)].copy()
                    latest = latest.set_index("instrument_id")
                    rename_map = {col: col.split(".", 1)[-1] for col in features if col in latest.columns}
                    self._style_exposure_cache[as_of_date_str] = latest[list(rename_map)].rename(columns=rename_map)
            except Exception as exc:
                self.logger.debug(f"[Overlay] style exposure query failed at {as_of_date_str}: {exc}")
                self._style_exposure_cache[as_of_date_str] = None

        base = self._style_exposure_cache.get(as_of_date_str)
        if base is None:
            return None
        return base.reindex(stocks).fillna(0.0)

    def industry_groups_for(
        self,
        stocks: List[str],
        as_of_date_str: str,
        price_db_conn: Optional[Any],
        price_db_path: Optional[str],
    ) -> Dict[str, str]:
        """Latest industry membership (<= ``as_of_date_str``) via ``slot.read_aux_features``."""
        if not stocks:
            return {}

        if as_of_date_str not in self._industry_cache:
            slot, _, _ = self._resolve_slot_and_conn(price_db_conn, price_db_path)
            if slot is None:
                self._industry_cache[as_of_date_str] = {}
                return {}
            try:
                cal_grid = slot.calendar.bar_grid("1d", as_of_date_str, as_of_date_str)
                if cal_grid.empty:
                    self._industry_cache[as_of_date_str] = {}
                else:
                    ts = cal_grid.iloc[0]["timestamp_utc"]
                    sid = cal_grid.iloc[0]["session_id"]
                    unique_stocks = sorted(set(stocks))
                    grid = pd.DataFrame(
                        {
                            "instrument_id": unique_stocks,
                            "timestamp_utc": pd.DatetimeIndex([ts] * len(unique_stocks), tz="UTC"),
                            "session_id": [sid] * len(unique_stocks),
                        }
                    )
                    aux = slot.read_aux_features(grid, features=["industry_membership.sw_l1_code"])
                    col = "industry_membership.sw_l1_code"
                    if aux.empty or col not in aux.columns:
                        self._industry_cache[as_of_date_str] = {}
                    else:
                        self._industry_cache[as_of_date_str] = {
                            str(row.instrument_id): str(getattr(row, "sw_val"))
                            for row in aux.assign(sw_val=aux[col]).itertuples(index=False)
                            if getattr(row, "sw_val")
                        }
            except (ValueError, KeyError, NotImplementedError, LookupError):
                self._industry_cache[as_of_date_str] = {}
            except Exception as exc:
                self.logger.debug(f"[Overlay] industry query failed at {as_of_date_str}: {exc}")
                self._industry_cache[as_of_date_str] = {}
        cached = self._industry_cache[as_of_date_str]
        return {s: cached[s] for s in stocks if s in cached}

    def regime_spread_zscore(
        self,
        rf: Mapping[str, Any],
        price_db_conn: Optional[Any],
        price_db_path: Optional[str],
        *,
        benchmark_instrument: Optional[str] = None,
    ) -> Optional[pd.Series]:
        """Compute rolling z-score of micro-cap vs benchmark index spread via ``AuxFeatureSlot``."""
        micro_idx = rf.get("micro_index")
        bench_idx = (
            rf.get("benchmark_index")
            or benchmark_instrument
            or self.resolve_benchmark_instrument()
        )

        slot, _, _ = self._resolve_slot_and_conn(price_db_conn, price_db_path)
        if slot is None:
            self.logger.warning("[Overlay] regime_filter enabled but no slot/connection; skipping")
            return None

        default_fn = getattr(slot.aux_features, "default_regime_indices", None)
        if callable(default_fn):
            default_micro, default_bench = default_fn()
            micro_idx = micro_idx or default_micro
            bench_idx = bench_idx or default_bench

        if not micro_idx or not bench_idx:
            self.logger.info(
                "[Overlay] regime_filter skipped: no benchmark/micro index configured for slot=%s",
                slot.slot_id,
            )
            return None

        cache_key = (micro_idx, bench_idx, rf["spread_window_days"], rf["zscore_window_days"])
        if self._regime_z_cache is not None and self._regime_z_cache[0] == cache_key:
            return self._regime_z_cache[1]

        try:
            cal_grid = slot.calendar.bar_grid("1d")
            if cal_grid.empty:
                self._regime_z_cache = (cache_key, None)
                return None
            instruments = [str(micro_idx), str(bench_idx)]
            grid = (
                pd.MultiIndex.from_product(
                    [instruments, range(len(cal_grid))],
                    names=["instrument_id", "_pos"],
                )
                .to_frame(index=False)
            )
            grid["timestamp_utc"] = cal_grid["timestamp_utc"].to_numpy()[grid["_pos"].to_numpy()]
            grid["session_id"] = cal_grid["session_id"].to_numpy()[grid["_pos"].to_numpy()]
            grid = grid.drop(columns=["_pos"])
            aux = slot.read_aux_features(grid, features=["index_price_daily.close"])
        except (ValueError, KeyError, NotImplementedError, LookupError):
            self._regime_z_cache = (cache_key, None)
            return None
        except Exception as exc:
            self.logger.warning(f"[Overlay] regime_filter index query failed ({exc}); skipping")
            self._regime_z_cache = (cache_key, None)
            return None

        if aux.empty or "index_price_daily.close" not in aux.columns:
            self._regime_z_cache = (cache_key, None)
            return None
        frame = aux.rename(
            columns={
                "session_id": "date",
                "instrument_id": "index_code",
                "index_price_daily.close": "close",
            }
        )[["date", "index_code", "close"]]
        cal_sessions = pd.DatetimeIndex(pd.to_datetime(cal_grid["session_id"])).normalize().unique().sort_values()
        return self._compute_spread_z(frame, str(micro_idx), str(bench_idx), rf, cache_key, session_index=cal_sessions)

    @staticmethod
    def _reindex_interior_grid(
        obj: Any,
        grid: Optional[pd.DatetimeIndex],
        *,
        upper_bound: Optional[pd.Timestamp] = None,
    ) -> Any:
        if grid is None or len(grid) == 0 or obj.empty:
            return obj
        hi = obj.index.max() if upper_bound is None else max(obj.index.max(), upper_bound)
        in_range = grid[(grid >= obj.index.min()) & (grid <= hi)]
        return obj.reindex(in_range) if len(in_range) > 0 and obj.index.isin(in_range).all() else obj

    def _calendar_bar_grid_index(
        self,
        slot: Any,
        cal: Any,
        index: pd.DatetimeIndex,
    ) -> Optional[pd.DatetimeIndex]:
        if self._freq_obj.kind == "session":
            if self.is_daily_naive_index(index) and hasattr(cal, "sessions"):
                return pd.DatetimeIndex(pd.to_datetime(cal.sessions())).normalize().unique().sort_values()
            if index.tz is None:
                return None
            if hasattr(cal, "sessions") and index.equals(index.normalize()):
                return pd.DatetimeIndex(pd.to_datetime(cal.sessions())).normalize().tz_localize("UTC").tz_convert(index.tz).unique().sort_values()
        if not hasattr(cal, "bar_grid"):
            return None
        feed_view = getattr(getattr(slot, "bar_feed", None), "view", None)
        start_day = end_day = None
        if self._freq_obj.kind == "intraday" and hasattr(cal, "session_at"):
            utc_bounds = [
                ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
                for ts in (pd.Timestamp(index.min()), pd.Timestamp(index.max()))
            ]
            try:
                sess = [
                    (cal.session_at(ts, feed_view, frequency=self._freq_obj.canonical) or cal.session_at(ts, feed_view))
                    if feed_view is not None
                    else (cal.session_at(ts, frequency=self._freq_obj.canonical) or cal.session_at(ts))
                    for ts in utc_bounds
                ]
                start_day = sess[0].session_date if sess[0] is not None else getattr(cal, "start", None)
                end_day = sess[1].session_date if sess[1] is not None else getattr(cal, "end", None)
            except (ValueError, TypeError, NotImplementedError, LookupError):
                start_day = end_day = None
        try:
            try:
                cal_grid = call_bar_grid(cal, self._freq_obj.canonical, start_day, end_day, slot=slot, view=feed_view)
            except TypeError:
                cal_grid = cal.bar_grid(self._freq_obj.canonical)
        except (ValueError, NotImplementedError, LookupError):
            return None
        if cal_grid is None or cal_grid.empty or "timestamp_utc" not in cal_grid.columns:
            return None
        grid = pd.DatetimeIndex(pd.to_datetime(cal_grid["timestamp_utc"], utc=True))
        grid = grid.tz_convert(index.tz) if index.tz is not None else grid.tz_localize(None)
        idx_unit = getattr(index, "unit", None)
        if idx_unit is not None and getattr(grid, "unit", None) != idx_unit:
            grid = grid.as_unit(idx_unit)
        return grid.unique().sort_values()

    def _compute_spread_z(
        self,
        frame: pd.DataFrame,
        micro_idx: str,
        bench_idx: str,
        rf: Mapping[str, Any],
        cache_key: tuple[Any, ...],
        *,
        session_index: Optional[pd.DatetimeIndex] = None,
    ) -> Optional[pd.Series]:
        if frame.empty:
            self._regime_z_cache = (cache_key, None)
            return None
        wide = frame.pivot(index="date", columns="index_code", values="close").sort_index()
        wide.index = pd.to_datetime(wide.index)
        wide = self._reindex_interior_grid(wide, session_index)
        if micro_idx not in wide.columns or bench_idx not in wide.columns:
            self._regime_z_cache = (cache_key, None)
            return None
        window = int(rf["spread_window_days"])
        z_window = int(rf["zscore_window_days"])
        min_periods = max(20, z_window // 5)
        spread = (
            strict_returns_from_prices(wide[micro_idx], periods=window)
            - strict_returns_from_prices(wide[bench_idx], periods=window)
        )
        rolling_mean = spread.rolling(z_window, min_periods=min_periods).mean()
        rolling_std = spread.rolling(z_window, min_periods=min_periods).std()
        z = ((spread - rolling_mean) / rolling_std).replace([np.inf, -np.inf], np.nan)
        self._regime_z_cache = (cache_key, z)
        return z

    def pool_limit_down_fraction(
        self,
        pool_stocks: List[str],
        price_db_conn: Optional[Any],
        price_db_path: Optional[str],
        *,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Optional[pd.Series]:
        """Daily fraction of pool names closing at limit-down via ``slot.bar_feed``."""
        if not pool_stocks:
            return None
        slot, _, _ = self._resolve_slot_and_conn(price_db_conn, price_db_path)
        if slot is None:
            return None
        try:
            bounds = self._window_utc_bounds(slot, start_date=start_date, end_date=end_date)
            if bounds is None:
                return None
            bars = slot.bar_feed.read_execution_bars(
                pool_stocks, self._freq_obj, start_utc=bounds[0], end_utc=bounds[1]
            )
            if bars.empty or "low_limit" not in bars.columns or "close" not in bars.columns:
                return None
            close_num = pd.to_numeric(bars["close"], errors="coerce").astype(float)
            low_limit_num = pd.to_numeric(bars["low_limit"], errors="coerce").astype(float)
            valid = (
                np.isfinite(close_num)
                & (close_num > 0.0)
                & np.isfinite(low_limit_num)
                & (low_limit_num > 0.0)
            )
            if "paused" in bars.columns:
                valid = valid & (bars["paused"].isna() | (bars["paused"] == 0))
            if not bool(valid.any()):
                return None
            bar_idx = _session_or_bar_index(
                bars, daily_session=(self._freq_obj.kind == "session")
            )
            hit = (close_num <= low_limit_num * 1.0001).astype(float).where(valid, np.nan)
            grouped = hit.groupby(bar_idx).mean()
            return grouped.sort_index()
        except Exception as exc:
            self.logger.warning(f"[Overlay] crisis_guard limit_down query failed ({exc}); skipping")
            return None

    def pool_turnover_ratio(
        self,
        pool_stocks: List[str],
        short_window: int,
        long_window: int,
        price_db_conn: Optional[Any],
        price_db_path: Optional[str],
        *,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Optional[pd.Series]:
        """Short-MA / long-MA ratio of pool aggregate traded value via ``slot.bar_feed``."""
        if not pool_stocks:
            return None
        slot, _, _ = self._resolve_slot_and_conn(price_db_conn, price_db_path)
        if slot is None:
            return None
        try:
            bounds = self._window_utc_bounds(slot, start_date=start_date, end_date=end_date)
            if bounds is None:
                return None
            bars = slot.bar_feed.read_execution_bars(
                pool_stocks, self._freq_obj, start_utc=bounds[0], end_utc=bounds[1]
            )
            if bars.empty:
                return None
            bars = bars.reset_index(drop=True)
            bar_idx = _session_or_bar_index(
                bars, daily_session=(self._freq_obj.kind == "session")
            )
            unpaused_mask = (
                bars["paused"].isna() | (bars["paused"] == 0)
                if "paused" in bars.columns
                else pd.Series(True, index=bars.index, dtype=bool)
            )
            active_bars = bars.loc[unpaused_mask]
            if active_bars.empty:
                return None
            traded_active = self._resolve_traded_value_series(slot, active_bars)
            if traded_active.empty:
                return None
            valid_active = traded_active.notna() & np.isfinite(traded_active) & (traded_active >= 0)
            traded_full = pd.Series(np.nan, index=bars.index, dtype=float)
            if bool(valid_active.any()):
                traded_full.loc[traded_active.index[valid_active]] = traded_active.loc[valid_active].to_numpy(dtype=float)
            # min_count=1 keeps real 0.0 turnover days as 0.0 and all-missing/all-paused days as NaN.
            money = traded_full.groupby(bar_idx).sum(min_count=1).sort_index()
            cal = getattr(slot, "calendar", None)
            if cal is not None and not money.empty:
                cal_grid_idx = self._calendar_bar_grid_index(slot, cal, money.index)
                upper_bound = None
                if cal_grid_idx is not None and len(cal_grid_idx) > 0 and self._freq_obj.kind == "intraday":
                    upper_bound = cal_grid_idx.max()
                    if bounds is not None and len(bounds) == 2 and bounds[1] is not None:
                        bound_hi = pd.Timestamp(bounds[1])
                        bound_hi = bound_hi.tz_localize("UTC") if bound_hi.tzinfo is None else bound_hi.tz_convert("UTC")
                        bound_hi = bound_hi.tz_convert(money.index.tz) if money.index.tz is not None else bound_hi.tz_localize(None)
                        upper_bound = min(upper_bound, bound_hi)
                money = self._reindex_interior_grid(money, cal_grid_idx, upper_bound=upper_bound)
            short_ma = money.rolling(short_window, min_periods=short_window).mean()
            long_ma = money.rolling(long_window, min_periods=long_window).mean()
            return short_ma.div(long_ma.where(long_ma > 0.0, np.nan)).replace([np.inf, -np.inf], np.nan)
        except Exception as exc:
            self.logger.warning(f"[Overlay] crisis_guard turnover query failed ({exc}); skipping")
            return None

    def create_factor_loader(
        self,
        *,
        factor_db_path: Optional[str],
        factor_db_conn: Optional[Any],
        shared_cache: Optional[Dict[tuple, pd.DataFrame]],
        price_db_path: Optional[str] = None,
        price_db_conn: Optional[Any] = None,
        preloaded_factor_cache: Optional[Any] = None,
    ) -> Optional[FactorLoader]:
        """Instantiate ``FactorLoader`` bound to Scheme B store or explicit legacy DB."""
        if self.factor_values_store is None and factor_db_conn is None and not factor_db_path:
            return None
        resolved_slot: Optional[MarketSlot] = self.slot
        if resolved_slot is not None:
            slot_id: Optional[str] = resolved_slot.slot_id
            calendar: Optional[Any] = resolved_slot.calendar
        elif self.slot_id_override is not None:
            slot_id = self.slot_id_override
            calendar = None
        else:
            try:
                resolved_slot, _, _ = self._resolve_slot_and_conn(
                    price_db_conn, price_db_path
                )
            except MarketDbProfileError:
                raise
            except Exception:
                resolved_slot = None
            if resolved_slot is not None:
                slot_id = resolved_slot.slot_id
                calendar = resolved_slot.calendar
            else:
                # Legacy default applies only when neither a MarketSlot nor slot_id_override is bound.
                slot_id = "jq_ashare_local"
                calendar = None
        return FactorLoader(
            duckdb_path=factor_db_path,
            existing_conn=factor_db_conn,
            logger=self.logger,
            shared_cache=shared_cache,
            factor_values_store=self.factor_values_store,
            slot_id=slot_id,
            frequency=self.frequency,
            factor_identities=self.factor_identities,
            calendar=calendar,
            market_db=slot_market_db_identity(resolved_slot),
            preloaded_factor_cache=preloaded_factor_cache,
        )

    def build_futures_continuous_returns(self, price_df: pd.DataFrame) -> Optional[pd.DataFrame]:
        """Build causal same-contract daily return series for futures risk estimation."""
        if self.slot is None or price_df is None or price_df.empty or len(price_df.columns) == 0:
            return None
        read_fn = getattr(getattr(self.slot, "bar_feed", None), "read_execution_bars", None)
        if not callable(read_fn):
            return None

        all_dates = pd.DatetimeIndex(price_df.index)
        instruments = [str(c) for c in price_df.columns]
        daily_naive = self.is_daily_naive_index(all_dates)
        cal = getattr(self.slot, "calendar", None)
        bar_utc, session_to_utc = _build_futures_bar_utc_index(all_dates, cal, self, daily_naive)
        out = pd.DataFrame(np.nan, index=price_df.index, columns=price_df.columns, dtype=float)

        exec_bars = _fetch_futures_execution_bars(read_fn, self._freq_obj, instruments, bar_utc, self)
        if exec_bars is None or exec_bars.empty:
            return out

        utc_to_pos = {ts: i for i, ts in enumerate(bar_utc)}
        eb = exec_bars.copy()
        eb["_utc"] = _align_futures_bar_utc(eb, session_to_utc)
        has_concrete = "concrete_instrument_id" in eb.columns
        bar_row_lookup: Dict[Tuple[int, str], Dict[str, Any]] = {}
        for rec in eb.to_dict(orient="records"):
            pos, inst_key = utc_to_pos.get(rec.get("_utc")), str(rec.get("instrument_id", ""))
            if pos is not None and inst_key:
                bar_row_lookup[(pos, inst_key)] = rec

        active_contract, active_close, needs_concrete_cur, needed_positions = _resolve_futures_active_contracts(
            self.slot,
            all_dates,
            bar_utc,
            instruments,
            bar_row_lookup,
            has_concrete,
            daily_naive=daily_naive,
            freq_obj=self._freq_obj,
            cal=cal,
            provider=self,
        )
        contract_close_cache = _fetch_concrete_contract_closes(
            read_fn, self._freq_obj, bar_utc, utc_to_pos, session_to_utc, needed_positions, self
        )
        arr = _compute_futures_continuous_returns_array(
            out, instruments, len(bar_utc), active_contract, active_close, needs_concrete_cur, contract_close_cache
        )
        return pd.DataFrame(arr, index=price_df.index, columns=price_df.columns, dtype=float)


def _align_futures_bar_utc(
    df: pd.DataFrame, session_to_utc: Optional[Dict[pd.Timestamp, pd.Timestamp]]
) -> pd.Series:
    if session_to_utc is not None and "session_id" in df.columns and df["session_id"].notna().all():
        return pd.to_datetime(df["session_id"]).dt.normalize().map(session_to_utc)
    return pd.to_datetime(df["timestamp_utc"], utc=True).dt.as_unit("ns")


def _positive_futures_close(val: Any) -> Optional[float]:
    if val is None or pd.isna(val):
        return None
    px = float(val)
    return px if np.isfinite(px) and px > 0.0 else None


def _build_futures_bar_utc_index(
    all_dates: pd.DatetimeIndex, cal: Any, provider: Any, daily_naive: bool
) -> tuple[pd.DatetimeIndex, Optional[Dict[pd.Timestamp, pd.Timestamp]]]:
    if not daily_naive or cal is None or not hasattr(cal, "bar_grid"):
        bar_utc = (all_dates.tz_localize("UTC") if all_dates.tz is None else all_dates.tz_convert("UTC")).as_unit("ns")
        return bar_utc, None
    grid = cal.bar_grid(provider.frequency, all_dates.min().strftime("%Y-%m-%d"), all_dates.max().strftime("%Y-%m-%d"))
    session_to_utc = (
        {pd.Timestamp(r.session_id).normalize(): pd.Timestamp(r.timestamp_utc).tz_convert("UTC").as_unit("ns")
         for r in grid.itertuples(index=False)}
        if grid is not None and not grid.empty else {}
    )
    bar_utc = pd.DatetimeIndex(
        [session_to_utc.get(pd.Timestamp(d).normalize(), pd.Timestamp(d).normalize().tz_localize("UTC").as_unit("ns")) for d in all_dates],
        tz="UTC",
    ).as_unit("ns")
    return bar_utc, session_to_utc


def _bisect_read_execution_bars(
    read_fn: Any,
    freq_obj: Any,
    bar_utc: pd.DatetimeIndex,
    provider: Any,
    target_id: str,
    positions: Sequence[int],
) -> List[pd.DataFrame]:
    def _read_slice(lo: int, hi: int) -> List[pd.DataFrame]:
        if lo > hi:
            return []
        try:
            part = read_fn(
                [target_id],
                freq_obj,
                start_utc=bar_utc[positions[lo]].to_pydatetime(),
                end_utc=bar_utc[positions[hi]].to_pydatetime(),
            )
            return [part] if part is not None and not part.empty else []
        except Exception as exc:
            if lo == hi:
                provider.logger.debug(
                    f"[FuturesRisk] Execution bar read failed for {target_id} "
                    f"at {bar_utc[positions[lo]]}: {exc}"
                )
                return []
            mid = (lo + hi) // 2
            return _read_slice(lo, mid) + _read_slice(mid + 1, hi)

    return _read_slice(0, len(positions) - 1) if positions else []


def _fetch_futures_execution_bars(
    read_fn: Any,
    freq_obj: Any,
    instruments: List[str],
    bar_utc: pd.DatetimeIndex,
    provider: Any,
) -> pd.DataFrame:
    start_dt, end_dt = bar_utc.min().to_pydatetime(), bar_utc.max().to_pydatetime()
    try:
        return read_fn(instruments, freq_obj, start_utc=start_dt, end_utc=end_dt)
    except Exception as exc:
        provider.logger.warning(f"[FuturesRisk] Batch execution bar read failed ({exc}); isolating valid bars")
        seen_utc: set[pd.Timestamp] = set()
        sorted_positions = sorted(
            (i for i, ts in enumerate(bar_utc) if ts not in seen_utc and not seen_utc.add(ts)),
            key=lambda i: bar_utc[i],
        )
        frames: List[pd.DataFrame] = []
        for inst in instruments:
            frames.extend(_bisect_read_execution_bars(read_fn, freq_obj, bar_utc, provider, inst, sorted_positions))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _resolve_futures_session_id(
    dt: pd.Timestamp,
    bar_ts: pd.Timestamp,
    bar_py_dt: _datetime,
    daily_naive: bool,
    freq_kind: Any,
    cal: Any,
    freq_obj: Any,
) -> str:
    if daily_naive or (freq_kind == "session" and dt.tzinfo is None):
        return pd.Timestamp(dt).strftime("%Y-%m-%d")
    if cal is not None and hasattr(cal, "session_at"):
        try:
            sess_obj = cal.session_at(bar_py_dt, frequency=freq_obj) or cal.session_at(bar_py_dt)
        except Exception:
            sess_obj = None
        if sess_obj is not None and getattr(sess_obj, "session_date", None):
            return str(sess_obj.session_date)
    return pd.Timestamp(bar_ts).strftime("%Y-%m-%d")


def _resolve_contract_id_for_bar(
    inst: str,
    rec: Optional[Mapping[str, Any]],
    *,
    has_concrete: bool,
    has_resolver: bool,
    resolve_active_fn: Any,
    accepts_session_date: bool,
    roll_schedule: Any,
    provider: Any,
    session_id: str,
    bar_py_dt: _datetime,
) -> tuple[Optional[str], Optional[str]]:
    raw_cid = rec.get("concrete_instrument_id") if (rec is not None and has_concrete) else None
    rec_cid = (
        str(raw_cid).strip()
        if raw_cid is not None and pd.notna(raw_cid) and str(raw_cid).strip()
        else None
    )
    resolved_exec: Optional[str] = None
    if has_resolver:
        try:
            raw_res = (
                resolve_active_fn(inst, as_of_utc=bar_py_dt, session_date=session_id)
                if accepts_session_date
                else resolve_active_fn(inst, as_of_utc=bar_py_dt)
            )
        except Exception:
            raw_res = None
        if raw_res is not None and not pd.isna(raw_res) and str(raw_res).strip():
            resolved_exec = str(raw_res).strip()

    c_cur: Optional[str] = None
    if rec_cid is not None:
        if resolved_exec is not None and resolved_exec != inst and resolved_exec != rec_cid:
            c_cur = resolved_exec
        else:
            c_cur = rec_cid
    elif has_resolver:
        if resolved_exec is not None:
            if resolved_exec == inst and roll_schedule is not None:
                c_cur = (
                    provider._resolve_roll_schedule_contract(roll_schedule, inst, session_id, bar_py_dt)
                    or resolved_exec
                )
            else:
                c_cur = resolved_exec
    elif roll_schedule is not None:
        c_cur = provider._resolve_roll_schedule_contract(roll_schedule, inst, session_id, bar_py_dt)
    return c_cur, rec_cid


def _resolve_futures_active_contracts(
    slot: Any,
    all_dates: pd.DatetimeIndex,
    bar_utc: pd.DatetimeIndex,
    instruments: List[str],
    bar_row_lookup: Mapping[Tuple[int, str], Mapping[str, Any]],
    has_concrete: bool,
    *,
    daily_naive: bool,
    freq_obj: Any,
    cal: Any,
    provider: Any,
) -> tuple[
    Dict[Tuple[int, str], str],
    Dict[Tuple[int, str], float],
    set[Tuple[int, str]],
    Dict[str, set[int]],
]:
    universe = getattr(slot, "universe", None)
    resolve_active_fn = getattr(universe, "resolve_active_contract", None)
    has_resolver = callable(resolve_active_fn)
    accepts_session_date = False
    if has_resolver:
        try:
            params = inspect.signature(resolve_active_fn).parameters
            accepts_session_date = "session_date" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            accepts_session_date = False
    roll_schedule = getattr(slot, "roll_schedule", None)
    freq_kind = getattr(freq_obj, "kind", None)

    active_contract: Dict[Tuple[int, str], str] = {}
    active_close: Dict[Tuple[int, str], float] = {}
    needs_concrete_cur: set[Tuple[int, str]] = set()
    needed_positions: Dict[str, set[int]] = {}
    for pos, bar_ts in enumerate(bar_utc):
        dt = all_dates[pos]
        bar_py_dt = bar_ts.to_pydatetime()
        default_sid = _resolve_futures_session_id(
            dt, bar_ts, bar_py_dt, daily_naive, freq_kind, cal, freq_obj
        )
        for inst in instruments:
            rec = bar_row_lookup.get((pos, inst))
            sid_raw = rec.get("session_id") if rec is not None else None
            session_id = (
                str(sid_raw).strip()
                if sid_raw is not None and pd.notna(sid_raw) and str(sid_raw).strip()
                else default_sid
            )
            c_cur, rec_cid = _resolve_contract_id_for_bar(
                inst,
                rec,
                has_concrete=has_concrete,
                has_resolver=has_resolver,
                resolve_active_fn=resolve_active_fn,
                accepts_session_date=accepts_session_date,
                roll_schedule=roll_schedule,
                provider=provider,
                session_id=session_id,
                bar_py_dt=bar_py_dt,
            )
            if c_cur is None:
                continue
            active_contract[(pos, inst)] = c_cur
            if rec is not None and (rec_cid == c_cur or (rec_cid is None and c_cur == inst)):
                c_px = _positive_futures_close(rec.get("close"))
                if c_px is not None:
                    active_close[(pos, inst)] = c_px
            elif c_cur != inst:
                needs_concrete_cur.add((pos, inst))
                needed_positions.setdefault(c_cur, set()).add(pos)

            if pos >= 1 and active_contract.get((pos - 1, inst)) != c_cur and c_cur != inst:
                needed_positions.setdefault(c_cur, set()).add(pos - 1)
    return active_contract, active_close, needs_concrete_cur, needed_positions


def _fetch_concrete_contract_closes(
    read_fn: Any,
    freq_obj: Any,
    bar_utc: pd.DatetimeIndex,
    utc_to_pos: Mapping[pd.Timestamp, int],
    session_to_utc: Optional[Dict[pd.Timestamp, pd.Timestamp]],
    needed_positions: Mapping[str, set[int]],
    provider: Any,
) -> Dict[Tuple[int, str], Optional[float]]:
    contract_close_cache: Dict[Tuple[int, str], Optional[float]] = {}
    for cid, pos_set in needed_positions.items():
        sorted_pos = sorted(pos_set, key=lambda p: bar_utc[p])
        c_frames = _bisect_read_execution_bars(read_fn, freq_obj, bar_utc, provider, cid, sorted_pos)
        if not c_frames:
            continue
        bdf = pd.concat(c_frames, ignore_index=True)
        bdf["_utc"] = _align_futures_bar_utc(bdf, session_to_utc)
        if "instrument_id" in bdf.columns:
            im = bdf["instrument_id"].astype(str) == cid
            if not im.any() and "concrete_instrument_id" in bdf.columns:
                im = bdf["concrete_instrument_id"].astype(str) == cid
            bdf = bdf.loc[im]
        for row in bdf.to_dict(orient="records"):
            matched_pos = utc_to_pos.get(row.get("_utc"))
            if matched_pos in pos_set:
                contract_close_cache[(matched_pos, cid)] = _positive_futures_close(row.get("close"))
    return contract_close_cache


def _compute_futures_continuous_returns_array(
    out: pd.DataFrame,
    instruments: List[str],
    n_bars: int,
    active_contract: Mapping[Tuple[int, str], str],
    active_close: Mapping[Tuple[int, str], float],
    needs_concrete_cur: set[Tuple[int, str]],
    contract_close_cache: Mapping[Tuple[int, str], Optional[float]],
) -> np.ndarray:
    arr = out.to_numpy(dtype=float, copy=True)
    for col_idx, inst in enumerate(instruments):
        for pos in range(1, n_bars):
            c_cur = active_contract.get((pos, inst))
            if c_cur is None:
                continue
            c_px = (
                contract_close_cache.get((pos, c_cur))
                if (pos, inst) in needs_concrete_cur
                else active_close.get((pos, inst))
            )
            if c_px is None:
                continue
            if active_contract.get((pos - 1, inst)) == c_cur:
                prev_px = (
                    contract_close_cache.get((pos - 1, c_cur))
                    if (pos - 1, inst) in needs_concrete_cur
                    else active_close.get((pos - 1, inst))
                )
            elif c_cur == inst:
                prev_px = None
            else:
                prev_px = contract_close_cache.get((pos - 1, c_cur))
            if prev_px is not None:
                arr[pos, col_idx] = c_px / prev_px - 1.0
    return arr


def compute_long_short_target_weights(
    ranked: pd.Series,
    effective_top_k: int,
    *,
    strategy_weight_map: Optional[Mapping[Any, float]] = None,
) -> Dict[str, float]:
    """Build signed dollar-neutral target weight fractions when ``allow_short=True``."""
    if strategy_weight_map is not None:
        return {str(k): float(v) for k, v in strategy_weight_map.items()}
    ordered = list(ranked.index)
    n_valid = len(ordered)
    if n_valid == 0:
        return {}
    if n_valid == 1:
        sym = str(ordered[0])
        val = float(ranked.iloc[0])
        return {sym: 1.0 if val >= 0 else -1.0}
    leg_k = max(1, min(int(effective_top_k), n_valid // 2))
    longs = ordered[:leg_k]
    shorts = ordered[-leg_k:]
    weights: Dict[str, float] = {}
    for sym in longs:
        weights[str(sym)] = 0.5 / len(longs)
    for sym in shorts:
        weights[str(sym)] = -0.5 / len(shorts)
    return weights


def sanitize_execution_prices(frame: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Coerce ``frame`` to float and mask non-finite or non-positive prices as ``NaN``."""
    if frame is None:
        return None
    if _is_numpy_numeric_frame(frame):
        vals = frame.to_numpy(dtype=float, copy=True)
    else:
        numeric = frame.apply(pd.to_numeric, errors="coerce").astype(float)
        vals = numeric.to_numpy(dtype=float, copy=True)
    invalid = ~(np.isfinite(vals) & (vals > 0))
    if invalid.any():
        vals[invalid] = np.nan
    result = pd.DataFrame(vals, index=frame.index, columns=frame.columns, dtype=float)
    result.attrs = dict(getattr(frame, "attrs", {}))
    return result


def has_finite_positive_prices(frame: Optional[pd.DataFrame]) -> bool:
    """Return True when ``frame`` contains at least one finite strictly positive price."""
    if frame is None or frame.empty:
        return False
    if _is_numpy_numeric_frame(frame):
        vals = frame.to_numpy(dtype=float, copy=False)
    else:
        vals = frame.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float, copy=False)
    return bool(np.any(np.isfinite(vals) & (vals > 0)))


def validate_max_weight(value: Any) -> Optional[float]:
    """Validate optional max_weight cap: None disables, otherwise must be finite > 0."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"max_weight must be a positive finite number, got {value!r}")
    cap = float(value)
    if not math.isfinite(cap) or cap <= 0.0:
        raise ValueError(f"max_weight must be positive and finite, got {value!r}")
    return cap


def apply_magnitude_caps(
    values: Mapping[str, float],
    caps: Mapping[str, float],
    *,
    tol: float = 1e-12,
) -> Dict[str, float]:
    """Cap signed values at per-name magnitude limits via iterative water-filling.

    Capped names are permanently locked and same-sign excess is repeatedly
    redistributed proportionally to unlocked same-sign names with positive
    headroom until all excess is absorbed or no headroom remains.
    """
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError(f"apply_magnitude_caps tol must be finite and >= 0, got {tol!r}")
    result = {stock: float(val) for stock, val in values.items()}
    if not result or not caps:
        return result
    if any(not math.isfinite(v) for v in result.values()):
        raise ValueError("apply_magnitude_caps received non-finite values")
    for s, cap_val in caps.items():
        if s in result and math.isnan(float(cap_val)):
            raise ValueError(f"apply_magnitude_caps received NaN cap for {s!r}")

    locked: set[str] = set()
    for _ in range(len(result) + 1):
        over = {
            s: v
            for s, v in result.items()
            if s not in locked
            and s in caps
            and (
                abs(v) > max(0.0, float(caps[s])) + tol
                or (float(caps[s]) <= 0.0 and abs(v) > 0.0)
            )
        }
        if not over:
            break
        excess_by_sign = {1: 0.0, -1: 0.0}
        for s, v in over.items():
            sign = 1 if v >= 0.0 else -1
            cap = max(0.0, float(caps[s]))
            excess_by_sign[sign] += max(0.0, abs(v) - cap)
            result[s] = 0.0 if cap == 0.0 else sign * cap
            locked.add(s)
        for sign, excess in excess_by_sign.items():
            if excess <= tol:
                continue
            eligible = [
                s
                for s in result
                if s not in locked
                and result[s] * sign > 0.0
                and (s not in caps or abs(result[s]) < max(0.0, float(caps[s])) - tol)
            ]
            free_total = sum(abs(result[s]) for s in eligible)
            if not eligible or free_total <= 0.0:
                continue
            for s in eligible:
                result[s] += sign * excess * (abs(result[s]) / free_total)

    for s, cap_val in caps.items():
        if s in result:
            bound = max(0.0, float(cap_val))
            if abs(result[s]) > bound + tol:
                raise ValueError(
                    f"apply_magnitude_caps exceeded cap for {s!r}: {abs(result[s])} > {bound}"
                )
    return result


def compute_liquidity_weight_caps(
    adv: Mapping[str, float],
    stocks: Iterable[str],
    *,
    max_participation: float,
    holding_period: Union[int, float],
    capital: float,
    holding_period_unit: str = "bars",
    bars_per_day: Optional[float] = None,
    liquidity_basis: str = "adv",
) -> Dict[str, float]:
    """Compute per-name absolute weight caps with explicit ADV/ABV time-unit alignment.

    When ``liquidity_basis == "adv"`` (daily traded value), ``holding_period`` is
    converted to trading days (divided by ``bars_per_day`` when
    ``holding_period_unit == "bars"``). When ``liquidity_basis == "abv"``
    (per-bar traded value), ``holding_period`` is expressed in bars (multiplied by
    ``bars_per_day`` when ``holding_period_unit == "days"``).
    """
    basis = liquidity_basis.strip().lower() if isinstance(liquidity_basis, str) else ""
    if basis not in {"adv", "abv"}:
        raise ValueError(
            f"Unsupported liquidity_basis: {liquidity_basis!r}; expected 'adv' or 'abv'"
        )
    unit = holding_period_unit.strip().lower() if isinstance(holding_period_unit, str) else ""
    if unit not in {"bars", "days"}:
        raise ValueError(
            f"Unsupported holding_period_unit: {holding_period_unit!r}; expected 'bars' or 'days'"
        )
    try:
        hp = float(holding_period)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid holding_period: {holding_period!r}") from exc
    if not np.isfinite(hp) or hp <= 0:
        raise ValueError(f"holding_period must be finite and positive, got {holding_period!r}")
    try:
        participation = float(max_participation)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid max_participation: {max_participation!r}") from exc
    if not np.isfinite(participation) or participation <= 0:
        raise ValueError(
            f"max_participation must be finite and positive, got {max_participation!r}"
        )
    try:
        cap_val = float(capital)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid capital: {capital!r}") from exc
    if not np.isfinite(cap_val):
        raise ValueError(f"capital must be finite, got {capital!r}")
    if cap_val <= 0:
        return {}

    bpd: Optional[float] = None
    if bars_per_day is not None:
        try:
            bpd = float(bars_per_day)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid bars_per_day: {bars_per_day!r}") from exc
        if not np.isfinite(bpd) or bpd <= 0:
            raise ValueError(
                f"bars_per_day must be finite and positive, got {bars_per_day!r}"
            )

    if basis == "adv":
        if unit == "days":
            effective_horizon = hp
        else:
            if bpd is None:
                raise ValueError(
                    "bars_per_day is required when liquidity_basis='adv' and holding_period_unit='bars'"
                )
            effective_horizon = hp / bpd
    else:
        if unit == "bars":
            effective_horizon = hp
        else:
            if bpd is None:
                raise ValueError(
                    "bars_per_day is required when liquidity_basis='abv' and holding_period_unit='days'"
                )
            effective_horizon = hp * bpd

    caps: Dict[str, float] = {}
    for stock in sorted(set(stocks)):
        stock_val = adv.get(stock)
        if stock_val is not None:
            val = float(stock_val)
            if np.isfinite(val) and val >= 0:
                caps[stock] = participation * val * effective_horizon / cap_val
    return caps


def extract_risk_attrs(
    price_df: Optional[pd.DataFrame],
    returns_df: Optional[pd.DataFrame] = None,
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Read continuous returns and contract map before any DataFrame slicing drops attrs."""
    resolved_returns = returns_df if isinstance(returns_df, pd.DataFrame) else None
    attrs = getattr(price_df, "attrs", {}) if price_df is not None else {}
    if resolved_returns is None:
        attr_rets = attrs.get("continuous_returns")
        if isinstance(attr_rets, pd.DataFrame):
            resolved_returns = attr_rets
    attr_concrete = attrs.get("concrete_instrument_id")
    concrete_df = (
        attr_concrete
        if isinstance(attr_concrete, pd.DataFrame) and not attr_concrete.empty
        else None
    )
    return resolved_returns, concrete_df


def strict_returns_from_prices(
    prices: Union[pd.DataFrame, pd.Series],
    periods: int = 1,
) -> Union[pd.DataFrame, pd.Series]:
    """Compute simple returns without forward-filling gaps or accepting non-positive prices."""
    if isinstance(periods, bool):
        raise ValueError(f"periods must be a positive integer, got {periods!r}")
    step = int(periods)
    if step <= 0:
        raise ValueError(f"periods must be positive, got {periods!r}")
    if isinstance(prices, pd.Series):
        if prices.empty:
            return pd.Series(index=prices.index, dtype=float, name=prices.name)
        numeric = pd.to_numeric(prices, errors="coerce").astype(float)
    else:
        if prices.empty or len(prices.columns) == 0:
            return pd.DataFrame(index=prices.index, columns=prices.columns, dtype=float)
        numeric = prices.apply(pd.to_numeric, errors="coerce").astype(float)
    prev = numeric.shift(step)
    valid_px = np.isfinite(numeric) & (numeric > 0.0) & np.isfinite(prev) & (prev > 0.0)
    raw_rets = numeric.div(prev).sub(1.0)
    return raw_rets.where(valid_px & np.isfinite(raw_rets), np.nan)


def same_contract_returns_from_prices(
    prices: pd.DataFrame,
    concrete_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute returns from spliced prices while masking cross-contract rolls to NaN."""
    raw_rets = strict_returns_from_prices(prices, periods=1)
    if raw_rets.empty or len(raw_rets.columns) == 0:
        return raw_rets
    c_sub = concrete_df.reindex(index=prices.index, columns=prices.columns)
    same_contract = c_sub.notna() & c_sub.shift(1).notna() & c_sub.eq(c_sub.shift(1))
    return raw_rets.where(same_contract, np.nan)


def slice_causal_history(
    frame: Optional[pd.DataFrame],
    as_of_date: Any,
    *,
    logger: Optional[logging.Logger] = None,
) -> Optional[pd.DataFrame]:
    """Slice ``frame`` causally to ``<= as_of_date``; fail closed on ambiguous alignment."""
    log = logger or logging.getLogger(__name__)
    if frame is None or frame.empty:
        log.warning("[Overlay] Risk history frame is empty; failing closed")
        return None
    if as_of_date is None or isinstance(as_of_date, (bool, int, float, np.integer, np.floating)):
        log.warning(f"[Overlay] Invalid risk as_of_date {as_of_date!r}; failing closed")
        return None
    try:
        cutoff = pd.Timestamp(as_of_date)
    except (ValueError, TypeError):
        log.warning(f"[Overlay] Unparseable risk as_of_date {as_of_date!r}; failing closed")
        return None
    if pd.isna(cutoff):
        log.warning(f"[Overlay] NaT risk as_of_date {as_of_date!r}; failing closed")
        return None

    raw_index = frame.index
    if isinstance(raw_index, pd.DatetimeIndex):
        idx = raw_index
    elif pd.api.types.is_numeric_dtype(raw_index) or pd.api.types.is_bool_dtype(raw_index):
        log.warning("[Overlay] Non-datetime risk index; failing closed")
        return None
    else:
        try:
            parsed = pd.to_datetime(raw_index, errors="raise")
        except (ValueError, TypeError):
            log.warning("[Overlay] Unparseable risk index; failing closed")
            return None
        if not isinstance(parsed, pd.DatetimeIndex):
            log.warning("[Overlay] Mixed-timezone or non-DatetimeIndex risk index; failing closed")
            return None
        idx = parsed

    if idx.hasnans or not idx.is_monotonic_increasing:
        log.warning("[Overlay] Risk index has NaT or is not monotonic increasing; failing closed")
        return None

    idx_aware = idx.tz is not None
    cutoff_aware = cutoff.tzinfo is not None
    if idx_aware != cutoff_aware:
        log.warning(
            f"[Overlay] Timezone mismatch between risk index (tz={idx.tz}) "
            f"and as_of_date (tz={cutoff.tzinfo}); failing closed"
        )
        return None

    mask = idx.tz_convert("UTC") <= cutoff.tz_convert("UTC") if idx_aware else idx <= cutoff
    return frame.loc[mask]


def risk_breadth_returns(
    price_df: pd.DataFrame,
    pool_stocks: List[str],
    *,
    attr_rets: Optional[pd.DataFrame],
    concrete_df: Optional[pd.DataFrame],
) -> Optional[pd.DataFrame]:
    """Resolve daily returns matrix for pool breadth / crisis checks without cross-contract jumps."""
    if attr_rets is not None:
        pool_cols = [s for s in pool_stocks if s in attr_rets.columns]
        return attr_rets[pool_cols] if pool_cols else None
    pool_cols = [s for s in pool_stocks if s in price_df.columns]
    if not pool_cols:
        return None
    sub_prices = price_df[pool_cols]
    if concrete_df is not None:
        return same_contract_returns_from_prices(sub_prices, concrete_df)
    return strict_returns_from_prices(sub_prices)
