"""Isolated attempts/ staging and single-publisher crash-recovery commits."""
from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from utils.slots import CalendarSlot

from ._attempt_core import (
    ATTEMPT_DATA_FILENAME,
    ATTEMPT_MANIFEST_SCHEMA_VERSION,
    MANIFEST_FILENAME,
    AttemptArtifact,
    AttemptPublishError,
    AttemptPublishResult,
    AttemptPublisher,
    _ATTEMPT_ARROW_SCHEMA,
    _REQUIRED_STORE_ATTRS,
    _REQUIRED_STORE_METHODS,
    _SAFE_SEG_RE,
    _ValidatedAttempt,
    _cleanup_pre_marker_staging_locked,
    _fsync_atomic_replace,
    _load_validated_attempt,
    _pos_int,
    _reject_dup_keys,
    _require_store_contract,
    _safe_seg,
    assert_publish_retry_recovery,
    cleanup_run_attempt_temps,
    publish_isolated_attempts,
    write_isolated_attempt,
)
from .bridge import save_factor_values
from .schema import FactorWriteReceipt
from .store import MarketFactorValueStore


class _AttemptStagingStore(MarketFactorValueStore):
    def __init__(self, live_store: MarketFactorValueStore, attempts_root: Path, meta: tuple[str, int, str, str | None]) -> None:
        super().__init__(live_store.root, write_owner=live_store.write_owner)
        self._live_store, self._attempts_root, self._meta = live_store, attempts_root, meta
        self.artifact: AttemptArtifact | None = None
        self.captured_calendar: Any = None

    def _load_committed_state(self) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
        return self._live_store._load_committed_state()

    def append_factor_values(
        self, df: pd.DataFrame, *, identity_record: Mapping[str, Any] | None = None,
        calendar: CalendarSlot | Mapping[str, CalendarSlot] | None = None,
        strict_source_build_id: bool = False, write_owner: str | None = None, revision_id: str | None = None,
    ) -> FactorWriteReceipt:
        run_id, seq, worker_id, default_rev = self._meta
        self.captured_calendar = calendar
        art = write_isolated_attempt(
            self._attempts_root, run_id=run_id, attempt_seq=seq, worker_id=worker_id, df=df,
            identity_record=identity_record, calendar=calendar, strict_source_build_id=strict_source_build_id,
            revision_id=(revision_id if revision_id is not None else default_rev),
        )
        self.artifact = art
        return FactorWriteReceipt(
            str(df["batch_id"].iloc[0]), art.factor_id, art.factor_identity_hash,
            str(df["frequency"].iloc[0]), str(df["session_view"].iloc[0]),
            art.row_count, 0, (), dt.datetime.now(dt.timezone.utc).isoformat(),
        )


def stage_factor_values_attempt(
    factor: Any, live_store: MarketFactorValueStore, *, attempts_root: str | Path,
    run_id: str, attempt_seq: int, worker_id: str, revision_id: str | None = None, **save_kwargs: Any,
) -> tuple[AttemptArtifact, Any]:
    proxy = _AttemptStagingStore(live_store, Path(attempts_root).expanduser().resolve(), (run_id, attempt_seq, worker_id, revision_id))
    save_factor_values(factor, proxy, **save_kwargs)
    if proxy.artifact is None:
        raise AttemptPublishError(f"Staging produced no attempt artifact for factor_id={save_kwargs.get('factor_id')!r}")
    return proxy.artifact, proxy.captured_calendar
