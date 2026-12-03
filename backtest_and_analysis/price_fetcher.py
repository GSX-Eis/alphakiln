"""DuckDB-only price loading for analysis and forward-return construction."""

from __future__ import annotations

from copy import copy
from dataclasses import replace
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional

import pandas as pd

from utils.duckdb_results_writer import connect_read_only_with_retry

if TYPE_CHECKING:
    from utils.slots import MarketSlot, SlotConfig

logger = logging.getLogger(__name__)


class PriceFetcher:
    """Read prices from DuckDB only; parquet_dir is retained but unused.

    duckdb_path is the sole database argument and accepts a filesystem path.
    data_config_path (or the bundled default) maps price aliases and key columns.
    Custom configs must declare price_aliases explicitly ({} for no aliases).
    Other table names select the matching configured dataset directly.
    """

    def __init__(
        self,
        duckdb_path: str | Path,
        price_table: str,
        *,
        parquet_dir: Optional[str] = None,
        data_config_path: Optional[str] = None,
    ) -> None:
        self._duckdb_conn = None
        self._cached_analysis_slot: tuple[tuple[str, int, int, str], MarketSlot] | None = None
        self._analysis_slot_is_synthetic = False
        self._analysis_slot_template = "XSHG"
        del parquet_dir  # Forward-return prices retain their DuckDB-only contract.
        if (not isinstance(duckdb_path, (str, Path))
                or not str(duckdb_path).strip() or '://' in str(duckdb_path)):
            raise ValueError("duckdb_path must be a nonempty filesystem path, not a connection URI")
        self.duckdb_path = str(duckdb_path)
        from utils.data_access_config import load_data_access_config
        config = load_data_access_config(data_config_path)
        dataset, frequency = config.resolve_price(price_table)
        price_table = dataset.table
        self.date_column, self.stock_column = dataset.date_column, dataset.stock_column
        self.is_daily_table = frequency == 'daily'
        self.price_table = price_table
        from utils.data_store import table_name
        conn = connect_read_only_with_retry(self.duckdb_path, allow_labels=True)
        try:
            conn.execute(f'SELECT 1 FROM {table_name(price_table)} LIMIT 0')
        except Exception as exc:
            conn.close()
            raise ValueError(f"DuckDB price table is not readable: {price_table}") from exc
        self._duckdb_conn = conn

    def close(self) -> None:
        self._cached_analysis_slot = None
        if getattr(self, "_duckdb_conn", None) is not None:
            self._duckdb_conn.close()
            self._duckdb_conn = None

    def __del__(self) -> None:
        self.close()

    @property
    def _analysis_slot(self) -> MarketSlot:
        from slots.jq_ashare_local import build_jq_ashare_local
        from utils.market_db.validation import (
            calendar_key, market_db_calendar_bounds, require_market_db_profile,
        )
        from utils.session_calendar import (
            CalendarCoverageError, SessionCalendar, load_trading_calendar, overrides_cache_key,
        )

        if self._duckdb_conn is None:
            raise RuntimeError("PriceFetcher is closed")
        for _ in range(2):
            overrides_key = overrides_cache_key()
            cached = getattr(self, "_cached_analysis_slot", None)
            if cached is not None and cached[0] == overrides_key:
                return cached[1]
            self._cached_analysis_slot = None
            overrides_path = overrides_key[0]
            profile = require_market_db_profile(self._duckdb_conn)
            verified = load_trading_calendar(self._duckdb_conn, overrides_path=overrides_path)
            first, last = market_db_calendar_bounds(profile)
            left, right = max(first, verified.start), min(last, verified.end)
            if left > right:
                raise CalendarCoverageError(
                    f"Trading calendar bounds {verified.start.date()}..{verified.end.date()} do not overlap "
                    f"profile coverage {profile.calendar_coverage}"
                )
            template_calendar = calendar_key(profile.calendar_id, market_domain=profile.market_domain)
            calendar = SessionCalendar.from_verified_sessions(
                verified.sessions(left, right),
                left,
                right,
                calendar_id=verified.calendar_id,
                template_calendar=template_calendar,
                overrides_path=overrides_path,
            )
            slot = build_jq_ashare_local(self._duckdb_conn, start=left, end=right, calendar=calendar)
            if overrides_cache_key() == overrides_key:
                self._cached_analysis_slot = (overrides_key, slot)
                self._analysis_slot_is_synthetic = bool(getattr(verified, "_is_synthetic_fixture", False))
                self._analysis_slot_template = template_calendar
                return slot
        raise ValueError("Calendar overrides changed during PriceFetcher calendar verification")

    @staticmethod
    def _rebind_slot_calendar(slot: MarketSlot, calendar: Any) -> MarketSlot:
        rebound = {}
        for field in ("bar_feed", "universe", "aux_features", "microstructure"):
            component = copy(getattr(slot, field))
            component.calendar = calendar
            rebound[field] = component
        return replace(slot, calendar=calendar, **rebound)

    def _validate_pricing_calendar_ssot(
        self,
        pricing_cal: Any,
        *,
        analysis_cal: Any,
        slot_cal: Any,
        market_domain: str,
        overrides_path: str,
    ) -> None:
        from utils.market_db.validation import calendar_key
        from utils.session_calendar import SessionCalendar

        pricing_cal.validate_coverage(slot_cal.start, slot_cal.end)
        if calendar_key(pricing_cal.calendar_id, market_domain=market_domain) != calendar_key(
            analysis_cal.calendar_id, market_domain=market_domain
        ):
            raise ValueError(
                f"Pricing trading_calendar {pricing_cal.calendar_id!r} disagrees with "
                f"verified PriceFetcher calendar {analysis_cal.calendar_id!r}"
            )
        cmp_start = max(pricing_cal.start, analysis_cal.start)
        cmp_end = min(pricing_cal.end, analysis_cal.end)
        if cmp_start > cmp_end:
            raise ValueError("Pricing trading_calendar coverage does not overlap verified PriceFetcher calendar")
        if not pricing_cal.sessions(cmp_start, cmp_end).equals(analysis_cal.sessions(cmp_start, cmp_end)):
            raise ValueError("Pricing trading_calendar sessions disagree with verified PriceFetcher calendar")
        if hasattr(pricing_cal, "_sessions") and hasattr(analysis_cal, "_sessions"):
            overlap_days = analysis_cal.sessions(cmp_start, cmp_end).strftime("%Y-%m-%d")
            for view in ("ETH", "RTH"):
                p_view = pricing_cal._sessions.get(view, {})
                a_view = analysis_cal._sessions.get(view, {})
                if any(p_view.get(day) != a_view.get(day) for day in overlap_days):
                    raise ValueError(
                        "Pricing trading_calendar clock segments disagree with verified PriceFetcher calendar"
                    )
        if hasattr(pricing_cal, "_calendar_hash"):
            if (
                pricing_cal.start == analysis_cal.start
                and pricing_cal.end == analysis_cal.end
                and pricing_cal.calendar_id == analysis_cal.calendar_id
            ):
                if pricing_cal.calendar_hash != analysis_cal.calendar_hash:
                    raise ValueError("Pricing trading_calendar hash disagrees with verified PriceFetcher calendar")
            else:
                expected_sessions = (
                    analysis_cal.sessions(pricing_cal.start, pricing_cal.end)
                    if cmp_start == pricing_cal.start and cmp_end == pricing_cal.end
                    else pricing_cal.sessions()
                )
                expected = SessionCalendar.from_verified_sessions(
                    expected_sessions,
                    pricing_cal.start,
                    pricing_cal.end,
                    calendar_id=pricing_cal.calendar_id,
                    template_calendar=self._analysis_slot_template,
                    overrides_path=overrides_path,
                )
                if pricing_cal.calendar_hash != expected.calendar_hash:
                    raise ValueError("Pricing trading_calendar hash disagrees with verified PriceFetcher calendar")

    def daily_evaluation_slot(self, pricing: pd.Series, config: SlotConfig) -> MarketSlot:
        from slots import build_slot_from_config
        from slots.jq_ashare_local.feed import AShareDailyEvaluationFeed
        from utils.session_calendar import SessionCalendar, overrides_cache_key

        if self._duckdb_conn is None:
            raise RuntimeError("PriceFetcher is closed")
        analysis_slot = self._analysis_slot
        overrides_key = self._cached_analysis_slot[0]
        analysis_cal = analysis_slot.calendar
        slot = build_slot_from_config(config, connection=self._duckdb_conn)
        if overrides_cache_key() != overrides_key:
            raise ValueError("Calendar overrides changed during daily evaluation slot construction")
        slot_cal = slot.calendar
        market_domain = slot.market_db_profile.market_domain if slot.market_db_profile is not None else "cn_equity"

        pricing_cal = pricing.attrs.get("trading_calendar")
        if pricing_cal is not None:
            self._validate_pricing_calendar_ssot(
                pricing_cal,
                analysis_cal=analysis_cal,
                slot_cal=slot_cal,
                market_domain=market_domain,
                overrides_path=overrides_key[0],
            )

        if not slot_cal.sessions().equals(analysis_cal.sessions(slot_cal.start, slot_cal.end)):
            if getattr(self, "_analysis_slot_is_synthetic", False):
                aligned_cal = SessionCalendar.from_verified_sessions(
                    analysis_cal.sessions(slot_cal.start, slot_cal.end),
                    slot_cal.start,
                    slot_cal.end,
                    calendar_id=slot_cal.calendar_id,
                    template_calendar=self._analysis_slot_template,
                    overrides_path=overrides_key[0],
                )
                slot = self._rebind_slot_calendar(slot, aligned_cal)
            else:
                raise ValueError("Daily evaluation Slot calendar disagrees with verified PriceFetcher calendar")

        if overrides_cache_key() != overrides_key:
            raise ValueError("Calendar overrides changed during daily evaluation slot verification")

        feed = AShareDailyEvaluationFeed(
            slot.bar_feed,
            pricing=pricing,
            source_table=self.price_table,
            date_column=self.date_column,
            instrument_column=self.stock_column,
        )
        return replace(slot, bar_feed=feed)

    def fetch(
        self,
        code_list: List[str],
        start_date: str,
        end_date: str,
        future_periods: int = 20,
    ) -> pd.Series:
        if not code_list:
            return pd.Series(dtype=float, name="close")
        if self._duckdb_conn is None:
            raise RuntimeError("PriceFetcher is closed")

        slot = self._analysis_slot
        calendar = slot.calendar
        query_start, _ = calendar.validate_coverage(start_date, end_date)
        future = calendar.next_sessions(end_date, future_periods)
        query_end = future[-1] if len(future) else pd.Timestamp(end_date).normalize()
        df = self._fetch_from_duckdb(code_list, query_start.date(), query_end.date())
        source_attrs = dict(df.attrs)
        from utils.pit import PRICE_ADJUSTED_ATTR, PRICE_ADJUSTMENT_MODE_ATTR

        if not df.empty:
            df["date"] = pd.to_datetime(df["date"], format="mixed")
            valid_sessions = calendar.sessions(query_start, query_end)
            df = df.loc[df["date"].dt.normalize().isin(valid_sessions)]
        if df.empty:
            raise ValueError("No price data found for the specified parameters")
        if self.is_daily_table:
            df["date"] = df["date"].dt.normalize()
            daily_prices = df.set_index(["stock_code", "date"])["close"]
        else:
            # Stable sort makes the last close deterministic if the source has duplicate timestamps.
            df = df.sort_values(["stock_code", "date"])
            daily_prices = df.groupby(["stock_code", df["date"].dt.normalize()])["close"].last()
        daily_prices.index = pd.MultiIndex.from_tuples(daily_prices.index.to_list(), names=["asset", "date"])
        daily_prices.attrs['trading_calendar'] = calendar
        daily_prices.attrs['execution_profile'] = slot.microstructure.execution_profile
        daily_prices.attrs[PRICE_ADJUSTED_ATTR] = bool(source_attrs.get(PRICE_ADJUSTED_ATTR, False))
        daily_prices.attrs[PRICE_ADJUSTMENT_MODE_ATTR] = source_attrs.get(
            PRICE_ADJUSTMENT_MODE_ATTR, "unadjusted"
        )
        if "price_scale" in source_attrs:
            daily_prices.attrs["price_scale"] = source_attrs["price_scale"]
        return daily_prices

    def _fetch_from_duckdb(self, code_list: List[str], start_date, end_date) -> pd.DataFrame:
        if self._duckdb_conn is None:
            raise RuntimeError("PriceFetcher is closed")
        from slots.jq_ashare_local.feed import read_analysis_price_rows

        return read_analysis_price_rows(
            self._duckdb_conn, code_list, start_date, end_date,
            table=self.price_table, date_column=self.date_column, instrument_column=self.stock_column,
        )
