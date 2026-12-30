"""Public append-only market factor store."""
from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from utils.slots import CalendarSlot

from . import ledger, reader, verifier, writer
from .schema import (
    FactorReadPlan,
    FactorWriteReceipt,
)


class MarketFactorValueStore:
    """Append-only Hive-partitioned Parquet + flock-protected JSONL ledger + DuckDB view."""

    def __init__(self, root: str | Path, *, write_owner: str | None = None) -> None:
        if root is None or (isinstance(root, str) and not root.strip()):
            raise ValueError("MarketFactorValueStore requires an explicit root directory")
        self.root = Path(root).expanduser().resolve()
        self.parquet_root = self.root / "parquet_data"
        self.identities_path = self.root / "identities.jsonl"
        self.batches_path = self.root / "batches.jsonl"
        self.revision_bindings_path = self.root / "revision_bindings.jsonl"
        self.attempts_root = self.root / "attempts"
        self.lock_path = self.root / ".ledger.lock"
        self.write_owner = write_owner
        self._last_read_plan: FactorReadPlan | None = None

    @classmethod
    def beside_results_database(cls, path: str | Path) -> MarketFactorValueStore:
        database = Path(path).expanduser()
        return cls(database.with_name(f"{database.name}.market-factors"))

    @property
    def last_read_plan(self) -> FactorReadPlan | None:
        return self._last_read_plan

    def _write_lock(self) -> AbstractContextManager[None]:
        return ledger._write_lock(self.root, self.parquet_root, self.lock_path)

    def _load_committed_state(self) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
        return ledger._load_committed_state(self.identities_path, self.batches_path)

    def append_factor_values(
        self,
        df: pd.DataFrame,
        *,
        identity_record: Mapping[str, Any] | None = None,
        calendar: CalendarSlot | Mapping[str, CalendarSlot] | None = None,
        strict_source_build_id: bool = False,
        write_owner: str | None = None,
        revision_id: str | None = None,
    ) -> FactorWriteReceipt:
        """Validate and idempotently append a single-identity batch; never updates or deletes."""
        return writer.append_factor_values(
            df,
            root=self.root,
            parquet_root=self.parquet_root,
            identities_path=self.identities_path,
            batches_path=self.batches_path,
            write_lock=self._write_lock,
            load_committed_state=self._load_committed_state,
            identity_record=identity_record,
            calendar=calendar,
            strict_source_build_id=strict_source_build_id,
            write_owner=(write_owner if write_owner is not None else self.write_owner),
            revision_id=revision_id,
        )

    def _append_compact_factor_values(
        self, values: pd.DataFrame | dict[str, Any], *, meta: Mapping[str, Any],
        identity_record: Mapping[str, Any] | None = None,
        calendar: CalendarSlot | Mapping[str, CalendarSlot] | None = None,
        strict_source_build_id: bool = False, write_owner: str | None = None,
        revision_id: str | None = None, values_owned: bool = False,
    ) -> FactorWriteReceipt:
        return writer.append_compact_factor_values(
            values, meta=meta, root=self.root, parquet_root=self.parquet_root,
            identities_path=self.identities_path, batches_path=self.batches_path,
            write_lock=self._write_lock, load_committed_state=self._load_committed_state,
            identity_record=identity_record, calendar=calendar, strict_source_build_id=strict_source_build_id,
            write_owner=(write_owner if write_owner is not None else self.write_owner),
            revision_id=revision_id, values_owned=values_owned,
        )

    def bind_batch_revision(
        self, *, factor_id: str, batch_id: str, factor_identity_hash: str, revision_id: str,
    ) -> dict[str, Any]:
        """Idempotently bind a committed batch in this store to a trusted revision_id."""
        return writer.bind_batch_revision(
            root=self.root,
            parquet_root=self.parquet_root,
            identities_path=self.identities_path,
            batches_path=self.batches_path,
            revision_bindings_path=self.revision_bindings_path,
            write_lock=self._write_lock,
            load_committed_state=self._load_committed_state,
            factor_id=factor_id,
            batch_id=batch_id,
            factor_identity_hash=factor_identity_hash,
            revision_id=revision_id,
        )

    def list_identities(
        self,
        factor_id: str | None = None,
        frequency: str | None = None,
        *,
        slot_id: str | None = None,
        factor_identity_hash: str | None = None,
    ) -> pd.DataFrame:
        """List registered factor_value_identities from the append-only ledger (lock-free)."""
        return reader.list_identities(
            self.identities_path, factor_id, frequency, slot_id=slot_id, factor_identity_hash=factor_identity_hash,
        )

    def _committed_shards(self) -> list[dict[str, Any]]:
        identities, batches = self._load_committed_state()
        return reader._committed_shards(identities, batches)

    def plan_read(
        self,
        *,
        factor_id: str | Sequence[str] | None = None,
        factor_identity_hash: str | Sequence[str] | None = None,
        frequency: str | Sequence[str] | None = None,
        slot_id: str | None = None,
        session_view: str | None = None,
        instruments: Sequence[str] | None = None,
        start_utc: dt.datetime | pd.Timestamp | str | None = None,
        end_utc: dt.datetime | pd.Timestamp | str | None = None,
        session_start: str | None = None,
        session_end: str | None = None,
        approved_manifest: Any = None,
        approved_batches_by_id: Mapping[str, Any] | None = None,
    ) -> FactorReadPlan:
        """Resolve target partitions and committed Parquet shard paths from the ledger."""
        return reader.plan_read(
            self.parquet_root, self._load_committed_state,
            store_root=self.root,
            factor_id=factor_id,
            factor_identity_hash=factor_identity_hash,
            frequency=frequency,
            slot_id=slot_id,
            session_view=session_view,
            instruments=instruments,
            start_utc=start_utc,
            end_utc=end_utc,
            session_start=session_start,
            session_end=session_end,
            approved_manifest=approved_manifest,
            approved_batches_by_id=approved_batches_by_id,
        )

    def view_sql(
        self, view_name: str = "market_factor_values", *,
        approved_manifest: Any = None, approved_batches_by_id: Mapping[str, Any] | None = None,
    ) -> str:
        """Build a committed-shard view with UTC values in DuckDB TIMESTAMP_NS columns."""
        return reader.view_sql(
            self.parquet_root, self._committed_shards, view_name,
            load_committed_state=self._load_committed_state, store_root=self.root,
            approved_manifest=approved_manifest, approved_batches_by_id=approved_batches_by_id,
        )

    def create_view(
        self, connection: duckdb.DuckDBPyConnection, view_name: str = "market_factor_values", *,
        approved_manifest: Any = None, approved_batches_by_id: Mapping[str, Any] | None = None,
    ) -> None:
        """Create or refresh a DuckDB view over committed shards only."""
        reader.create_view(
            connection, view_name,
            lambda name: self.view_sql(name, approved_manifest=approved_manifest, approved_batches_by_id=approved_batches_by_id),
        )

    def explain_read(self, **kwargs: Any) -> str:
        """Return DuckDB EXPLAIN output for a planned read query."""
        return reader.explain_read(self.plan_read(**kwargs))

    def read_factor_values(
        self,
        *,
        factor_id: str | Sequence[str] | None = None,
        factor_identity_hash: str | Sequence[str] | None = None,
        frequency: str | Sequence[str] | None = None,
        slot_id: str | None = None,
        session_view: str | None = None,
        instruments: Sequence[str] | None = None,
        start_utc: dt.datetime | pd.Timestamp | str | None = None,
        end_utc: dt.datetime | pd.Timestamp | str | None = None,
        session_start: str | None = None,
        session_end: str | None = None,
        approved_manifest: Any = None,
        approved_batches_by_id: Mapping[str, Any] | None = None,
        connection: duckdb.DuckDBPyConnection | None = None,
    ) -> pd.DataFrame:
        """Read committed factor values with inclusive UTC nanosecond bounds (lock-free)."""
        plan = self.plan_read(
            factor_id=factor_id,
            factor_identity_hash=factor_identity_hash,
            frequency=frequency,
            slot_id=slot_id,
            session_view=session_view,
            instruments=instruments,
            start_utc=start_utc,
            end_utc=end_utc,
            session_start=session_start,
            session_end=session_end,
            approved_manifest=approved_manifest,
            approved_batches_by_id=approved_batches_by_id,
        )
        self._last_read_plan = plan
        return reader.read_factor_values(plan, connection)

    def read_factor_wide(self, **filters: Any) -> pd.DataFrame:
        """Pivot UTC timestamps into columns keyed by factor, identity and instrument."""
        frame = self.read_factor_values(**filters)
        return frame.pivot(
            index="timestamp_utc",
            columns=["factor_id", "factor_identity_hash", "instrument_id"],
            values="factor_value",
        ).sort_index(axis=1)

    def recover_uncommitted(self, *, write_owner: str | None = None) -> int:
        """Recover orphaned uncommitted writer shards/staging leftovers owned by ``write_owner``."""
        owner = write_owner if write_owner is not None else self.write_owner
        if not isinstance(owner, str) or not owner.strip():
            raise ValueError("recover_uncommitted requires a non-empty write_owner")
        return writer.recover_uncommitted(
            root=self.root, parquet_root=self.parquet_root, identities_path=self.identities_path,
            batches_path=self.batches_path, write_lock=self._write_lock, load_committed_state=self._load_committed_state,
            write_owner=owner,
        )

    def publish_isolated_attempts(self, run_id: str, **kwargs: Any) -> Any:
        """Pre-clean owned leftovers under writer lock and deterministically commit isolated attempts."""
        from .attempt_publisher import publish_isolated_attempts as _publish
        return _publish(self, run_id, **kwargs)

    def verify_store(
        self, *, factor_id: str | None = None, frequency: str | None = None,
        slot_id: str | None = None, factor_identity_hash: str | None = None,
    ) -> dict[str, Any]:
        """Read-only consistency check reconciling disk shards and staging with JSONL ledger."""
        return verifier.verify_store(
            self.root, self.parquet_root, self.identities_path, self.batches_path,
            factor_id=factor_id, frequency=frequency, slot_id=slot_id, factor_identity_hash=factor_identity_hash,
        )


_DEFAULT_APPEND_FACTOR_VALUES = MarketFactorValueStore.append_factor_values
