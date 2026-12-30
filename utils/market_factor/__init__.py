"""Append-only, versioned market factor value store (Scheme B).

Storage layout under an explicit store root:
  - parquet_data/factor_id=<fid>/frequency=<freq>/year_month=<YYYY-MM>/*.parquet (ZSTD)
  - identities.jsonl: append-only identity registry (factor_value_identities)
  - batches.jsonl: append-only committed shard manifest
  - .ledger.lock: POSIX fcntl.flock advisory lock protecting writers only

Readers never acquire the writer lock and never glob uncommitted Parquet files;
all reads and DuckDB views resolve strictly through committed batch records in
batches.jsonl. Note: fcntl.flock requires a POSIX host (macOS/Linux).
"""
from __future__ import annotations

import datetime as dt
try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms (e.g. Windows)
    fcntl = None
import hashlib
import inspect
import json
import os
import pickle
import re
import shutil
import uuid
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype

from utils.contracts.bar_contracts import DuplicateKeyError
from utils.bars.catalog import BarCatalog, table_exists
from utils.code_version import resolve_code_version
from utils.session_calendar import SessionCalendar
from utils.time_axis import BarSchedule, Frequency

from .attempt_publisher import (
    AttemptPublishError, AttemptPublisher, assert_publish_retry_recovery, publish_isolated_attempts, write_isolated_attempt,
)
from .bridge import (
    save_bar_factor_values,
    save_factor_values,
)
from .identity import (
    _validate_identity_record as validate_identity_record,
    build_identity_record,
    compute_factor_identity_hash,
)
from .schema import (
    DEFAULT_ROW_GROUP_SIZE,
    IDENTITY_COLUMNS,
    LEAF_ARROW_SCHEMA,
    LEAF_COLUMNS,
    MARKET_FACTOR_IDENTITY_SCHEMA_VERSION,
    SUPPORTED_IDENTITY_SCHEMA_VERSIONS,
    NAN_CANONICAL_BITS,
    TABLE_COLUMNS,
    VALID_ADJUSTMENTS,
    VALID_ANALYSIS_MODES,
    VALID_BUCKET_STRATEGIES,
    VALID_VIEWS,
    VIEW_COLUMNS,
    FactorReadPlan,
    FactorValueConflictError,
    FactorWriteReceipt,
    canonical_float_bits,
    sql_canonical_float,
    validate_factor_id,
    validate_sha256_hex,
)
from .publish_manifest import (
    DEFAULT_APPROVED_VIEW_NAME,
    PUBLISH_MANIFEST_SCHEMA_VERSION,
    PublishedFactorEntry,
    PublishManifest,
    apply_approved_publish,
    approved_view_sql,
    create_approved_view,
    load_publish_manifest,
    read_approved_values,
    remove_published_factor,
    rollback_to_last_known_good,
)
from .store import (
    MarketFactorValueStore,
)

__all__ = [
    "Any",
    "AttemptPublishError",
    "AttemptPublisher",
    "BarCatalog",
    "BarSchedule",
    "DEFAULT_APPROVED_VIEW_NAME",
    "DEFAULT_ROW_GROUP_SIZE",
    "DuplicateKeyError",
    "FactorReadPlan",
    "FactorValueConflictError",
    "FactorWriteReceipt",
    "Frequency",
    "IDENTITY_COLUMNS",
    "Iterator",
    "LEAF_ARROW_SCHEMA",
    "LEAF_COLUMNS",
    "MARKET_FACTOR_IDENTITY_SCHEMA_VERSION",
    "Mapping",
    "MarketFactorValueStore",
    "NAN_CANONICAL_BITS",
    "PUBLISH_MANIFEST_SCHEMA_VERSION",
    "Path",
    "PublishManifest",
    "PublishedFactorEntry",
    "Sequence",
    "SessionCalendar",
    "SUPPORTED_IDENTITY_SCHEMA_VERSIONS",
    "TABLE_COLUMNS",
    "VALID_ADJUSTMENTS",
    "VALID_ANALYSIS_MODES",
    "VALID_BUCKET_STRATEGIES",
    "VALID_VIEWS",
    "VIEW_COLUMNS",
    "annotations",
    "apply_approved_publish",
    "approved_view_sql",
    "asdict",
    "assert_publish_retry_recovery",
    "build_identity_record",
    "canonical_float_bits",
    "compute_factor_identity_hash",
    "contextmanager",
    "create_approved_view",
    "dataclass",
    "dt",
    "duckdb",
    "fcntl",
    "hashlib",
    "inspect",
    "is_bool_dtype",
    "is_complex_dtype",
    "is_numeric_dtype",
    "json",
    "load_publish_manifest",
    "np",
    "os",
    "pa",
    "pd",
    "pickle",
    "pq",
    "publish_isolated_attempts",
    "re",
    "read_approved_values",
    "remove_published_factor",
    "resolve_code_version",
    "rollback_to_last_known_good",
    "save_bar_factor_values",
    "save_factor_values",
    "shutil",
    "sql_canonical_float",
    "table_exists",
    "uuid",
    "validate_factor_id",
    "validate_identity_record",
    "validate_sha256_hex",
    "write_isolated_attempt",
]
