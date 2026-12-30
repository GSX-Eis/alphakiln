"""Low-level isolated attempts/ staging and single-publisher commit core (store-independent)."""
from __future__ import annotations

import datetime as dt, hashlib, json, os, re, shutil, tempfile
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd, pyarrow as pa, pyarrow.parquet as pq
from utils.contracts.bar_contracts import DuplicateKeyError
from utils.slots import CalendarSlot
from utils.time_axis import Frequency
from . import ledger, writer
from .identity import _validate_identity_record
from .schema import LEAF_ARROW_SCHEMA, TABLE_COLUMNS, VALID_VIEWS, FactorWriteReceipt, _canonical_json, _require_nonempty_str, validate_factor_id, validate_sha256_hex
from .validation import _prepare_batch, _validate_text_series

ATTEMPT_MANIFEST_SCHEMA_VERSION = "market_factor_attempt.v1"
MANIFEST_FILENAME, ATTEMPT_DATA_FILENAME = "MANIFEST.json", "values.parquet"
_SAFE_SEG_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
_YEAR_MONTH_RE = re.compile(r"\d{4}-\d{2}")
_REQUIRED_MANIFEST_KEYS: frozenset[str] = frozenset({
    "schema_version", "status", "run_id", "attempt_seq", "worker_id", "attempt_id", "sort_key",
    "factor_id", "factor_identity_hash", "frequency", "session_view", "batch_id", "row_count",
    "year_months", "data_file", "data_sha256", "strict_source_build_id", "created_at",
})
_ATTEMPT_ARROW_SCHEMA = pa.schema([(c, {f.name: f.type for f in LEAF_ARROW_SCHEMA}.get(c, pa.string())) for c in TABLE_COLUMNS])


class AttemptPublishError(RuntimeError):
    """Raised fail-closed when no valid complete attempt can be published."""
@dataclass(frozen=True)
class AttemptArtifact:
    run_id: str; attempt_seq: int; worker_id: str; attempt_id: str; attempt_dir: Path; manifest_path: Path
    data_path: Path; factor_id: str; factor_identity_hash: str; row_count: int; year_months: tuple[str, ...]; data_sha256: str
@dataclass(frozen=True)
class AttemptPublishResult:
    run_id: str; write_owner: str; cleaned_uncommitted: int
    receipts: dict[str, FactorWriteReceipt]; selected_attempts: dict[str, str]; skipped_attempts: tuple[dict[str, str], ...]
class _ValidatedAttempt(NamedTuple):
    attempt_id: str; sort_key: tuple[int, str, str]; factor_id: str; factor_identity_hash: str
    frequency: str; session_view: str; data_path: Path; batch_id: str
    calendar_hashes: tuple[tuple[str, str], ...]; code_versions: frozenset[str]
    identity_record: dict[str, Any] | None; strict_source_build_id: bool; revision_id: str | None


def _safe_seg(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value or value in (".", "..") or _SAFE_SEG_RE.fullmatch(value) is None: raise ValueError(f"{name} must be a safe path segment [A-Za-z0-9_.-], got {value!r}")
    return value
def _pos_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1: raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _fsync_atomic_replace(target: Path, *, text: str | None = None, table: pa.Table | None = None) -> str:
    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
        tmp_path = Path(tmp_name)
        if text is not None:
            try: handle = os.fdopen(fd, "w", encoding="utf-8")
            except OSError:
                with suppress(OSError): os.close(fd)
                raise
            with handle: handle.write(text); handle.flush(); os.fsync(handle.fileno())
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        else:
            os.close(fd); assert table is not None
            pq.write_table(table, str(tmp_path), compression="zstd")
            with tmp_path.open("rb") as fh:
                os.fsync(fh.fileno()); digest = hashlib.sha256(fh.read()).hexdigest()
        os.replace(tmp_path, target); tmp_path = None
        return digest
    finally:
        if tmp_path is not None:
            with suppress(OSError): tmp_path.unlink(missing_ok=True)


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj: raise ValueError(f"Duplicate JSON key in attempt manifest: {k!r}")
        obj[k] = v
    return obj
def cleanup_run_attempt_temps(attempts_root: str | Path, run_id: str) -> int:
    """Remove orphaned *.tmp files inside attempts/<run_id>/ left by terminated workers."""
    run_dir = Path(attempts_root).expanduser().resolve() / _safe_seg(run_id, "run_id")
    if not run_dir.is_dir(): return 0
    removed = 0
    for path in run_dir.rglob("*.tmp"):
        if path.is_file():
            with suppress(OSError): path.unlink(); removed += 1
    return removed


def write_isolated_attempt(
    attempts_root: str | Path, *, run_id: str, attempt_seq: int, worker_id: str, df: pd.DataFrame,
    identity_record: Mapping[str, Any] | None = None, calendar: CalendarSlot | Mapping[str, CalendarSlot] | None = None,
    strict_source_build_id: bool = False, revision_id: str | None = None,
) -> AttemptArtifact:
    """Write a single-factor attempt payload and atomic MANIFEST.json into attempts/<run_id>/."""
    safe_run, seq, safe_worker = _safe_seg(run_id, "run_id"), _pos_int(attempt_seq, "attempt_seq"), _safe_seg(worker_id, "worker_id")
    validated_rev = _require_nonempty_str(revision_id, "revision_id") if revision_id is not None else None
    if not isinstance(df, pd.DataFrame) or df.empty or any(c not in df.columns for c in TABLE_COLUMNS):
        raise ValueError("write_isolated_attempt requires a non-empty DataFrame with all TABLE_COLUMNS")
    if calendar is not None: _prepare_batch(df, calendar=calendar)
    else:
        for col in ("factor_id", "factor_identity_hash", "frequency", "session_view"):
            if not _validate_text_series(df[col], col): raise ValueError(f"Single attempt must share one {col}")
    if not _validate_text_series(df["batch_id"], "batch_id"):
        raise ValueError("Single attempt must share one batch_id")
    fid, fhash = validate_factor_id(str(df["factor_id"].iloc[0])), validate_sha256_hex(str(df["factor_identity_hash"].iloc[0]), "factor_identity_hash")
    parsed_freq, view = Frequency.parse(str(df["frequency"].iloc[0])), _require_nonempty_str(str(df["session_view"].iloc[0]), "session_view")
    if not parsed_freq.is_valid or view not in VALID_VIEWS: raise ValueError(f"Invalid frequency={df['frequency'].iloc[0]!r} or session_view={view!r}")
    batch_id = _require_nonempty_str(str(df["batch_id"].iloc[0]), "batch_id")
    validated_id = _validate_identity_record(identity_record, expected_hash=fhash, expected_factor_id=fid, expected_frequency=parsed_freq.canonical, expected_session_view=view, for_write=True) if identity_record is not None else None
    frame = df.loc[:, list(TABLE_COLUMNS)].copy()
    frame["timestamp_utc"], frame["created_at"], frame["frequency"] = pd.to_datetime(frame["timestamp_utc"], utc=True).dt.as_unit("ns"), pd.to_datetime(frame["created_at"], utc=True).dt.as_unit("ns"), parsed_freq.canonical
    if frame["timestamp_utc"].isna().any() or frame["created_at"].isna().any(): raise ValueError("timestamp_utc and created_at must not contain NaT")
    if calendar is None and frame.duplicated(subset=["instrument_id", "timestamp_utc"]).any(): raise DuplicateKeyError("Duplicate primary keys in attempt DataFrame")
    year_months = tuple(sorted({str(s)[:7] for s in frame["session_id"].astype(str).tolist()}))
    attempt_id = f"attempt_{seq:02d}_{safe_worker}"
    attempt_dir = Path(attempts_root).expanduser().resolve() / safe_run / attempt_id
    attempt_dir.mkdir(parents=True, exist_ok=True)
    data_path, manifest_path = attempt_dir / ATTEMPT_DATA_FILENAME, attempt_dir / MANIFEST_FILENAME
    data_sha256 = _fsync_atomic_replace(data_path, table=pa.Table.from_pandas(frame, schema=_ATTEMPT_ARROW_SCHEMA, preserve_index=False))
    manifest = {
        "schema_version": ATTEMPT_MANIFEST_SCHEMA_VERSION, "status": "complete", "run_id": safe_run, "attempt_seq": seq,
        "worker_id": safe_worker, "attempt_id": attempt_id, "sort_key": [fid, fhash, seq, safe_worker, attempt_id],
        "factor_id": fid, "factor_identity_hash": fhash, "frequency": parsed_freq.canonical, "session_view": view,
        "batch_id": batch_id, "row_count": int(len(frame)), "year_months": list(year_months), "data_file": ATTEMPT_DATA_FILENAME,
        "data_sha256": data_sha256, "identity_record": validated_id, "strict_source_build_id": bool(strict_source_build_id),
        "revision_id": validated_rev, "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    _fsync_atomic_replace(manifest_path, text=_canonical_json(manifest) + "\n")
    return AttemptArtifact(safe_run, seq, safe_worker, attempt_id, attempt_dir, manifest_path, data_path, fid, fhash, int(len(frame)), year_months, data_sha256)


_REQUIRED_STORE_ATTRS = ("root", "parquet_root", "identities_path", "batches_path", "attempts_root", "write_owner")
_REQUIRED_STORE_METHODS = ("_write_lock", "_load_committed_state", "append_factor_values", "verify_store")


def _require_store_contract(store: Any) -> Any:
    if not all(hasattr(store, attr) for attr in _REQUIRED_STORE_ATTRS) or not all(
        callable(getattr(store, method, None)) for method in _REQUIRED_STORE_METHODS
    ):
        raise TypeError("store must be a MarketFactorValueStore")
    return store


def _extract_identity_signature(clean: Any) -> tuple[tuple[tuple[str, str], ...], frozenset[str]]:
    ch = clean.calendar_hash
    if isinstance(ch, str):
        cal_hashes = tuple((str(inst), ch) for inst in clean.inst_uniques)
    elif isinstance(ch, dict):
        cal_hashes = tuple((str(inst), str(ch[inst])) for inst in clean.inst_uniques)
    else:
        cal_hashes = tuple(sorted({(str(i), str(c)) for i, c in zip(clean.instrument_id, ch)}))
    cv = clean.code_version
    code_versions = frozenset((cv,)) if isinstance(cv, str) else frozenset(str(v) for v in pd.unique(cv))
    return cal_hashes, code_versions


def _matches_identity_record(
    calendar_hashes: tuple[tuple[str, str], ...],
    code_versions: frozenset[str],
    identity_record: Mapping[str, Any],
) -> str | None:
    exp_cals = json.loads(identity_record["identity_payload_json"])["calendar_hash"]
    for inst, cal_hash in calendar_hashes:
        expected = exp_cals.get(inst) if isinstance(exp_cals, dict) else exp_cals
        if cal_hash != expected:
            return "calendar_hash_mismatch"
    if code_versions != frozenset((identity_record["code_version"],)):
        return "code_version_mismatch"
    return None


def _check_committable_against_identities(
    cand: _ValidatedAttempt, identities: Mapping[str, Mapping[str, Any]],
) -> str | None:
    existing_id_rec = identities.get(cand.factor_identity_hash)
    if existing_id_rec is None:
        return "missing_identity_record_for_unregistered_hash" if cand.identity_record is None else None
    try:
        registered = _validate_identity_record(
            existing_id_rec,
            expected_hash=cand.factor_identity_hash,
            expected_factor_id=cand.factor_id,
            expected_frequency=cand.frequency,
            expected_session_view=cand.session_view,
            for_write=True,
        )
    except (ValueError, TypeError, KeyError):
        return "registered_identity_mismatch"
    return _matches_identity_record(cand.calendar_hashes, cand.code_versions, registered)


def _load_validated_attempt(
    cand_dir: Path,
    *,
    expected_run_id: str,
    resolve_cal: Callable[[str], Any],
    expected_factor_ids: frozenset[str] | None = None,
) -> tuple[_ValidatedAttempt | None, str | None, str | None]:
    manifest_path = cand_dir / MANIFEST_FILENAME
    if not manifest_path.is_file(): return None, "missing_manifest", None
    parsed_fid: str | None = None
    try:
        m = json.loads(manifest_path.read_text(encoding="utf-8"), object_pairs_hook=_reject_dup_keys)
        if not isinstance(m, dict): return None, "non_object_manifest", None
        if isinstance(raw_fid := m.get("factor_id"), str) and raw_fid.strip(): parsed_fid = raw_fid
        if not (_REQUIRED_MANIFEST_KEYS <= m.keys()):
            return None, "missing_manifest_keys", parsed_fid
        if m["schema_version"] != ATTEMPT_MANIFEST_SCHEMA_VERSION or m["status"] != "complete" or m["run_id"] != expected_run_id or m["data_file"] != ATTEMPT_DATA_FILENAME:
            return None, "invalid_manifest_header", parsed_fid
        seq, worker_id = _pos_int(m["attempt_seq"], "attempt_seq"), _safe_seg(m["worker_id"], "worker_id")
        attempt_id = _safe_seg(m["attempt_id"], "attempt_id")
        if attempt_id != f"attempt_{seq:02d}_{worker_id}" or attempt_id != cand_dir.name:
            return None, "attempt_id_mismatch", parsed_fid
        if not isinstance(m["factor_id"], str): return None, "invalid_factor_id", parsed_fid
        fid = parsed_fid = validate_factor_id(m["factor_id"])
        if expected_factor_ids is not None and fid not in expected_factor_ids:
            return None, "unexpected_factor_id", None
        if not isinstance(m["factor_identity_hash"], str) or not isinstance(m["data_sha256"], str):
            return None, "invalid_manifest_hash", parsed_fid
        fhash = validate_sha256_hex(m["factor_identity_hash"], "factor_identity_hash")
        freq_raw = _require_nonempty_str(m["frequency"], "frequency")
        parsed_freq = Frequency.parse(freq_raw)
        if not parsed_freq.is_valid or parsed_freq.canonical != freq_raw:
            return None, "invalid_frequency", parsed_fid
        view = _require_nonempty_str(m["session_view"], "session_view")
        if view not in VALID_VIEWS: return None, "invalid_session_view", parsed_fid
        batch_id = _require_nonempty_str(m["batch_id"], "batch_id")
        row_count, expected_sha = _pos_int(m["row_count"], "row_count"), validate_sha256_hex(m["data_sha256"], "data_sha256")
        raw_yms = m["year_months"]
        if not isinstance(raw_yms, list) or not raw_yms or any(not isinstance(ym, str) or _YEAR_MONTH_RE.fullmatch(ym) is None for ym in raw_yms):
            return None, "invalid_year_months", parsed_fid
        if not isinstance(m["strict_source_build_id"], bool):
            return None, "invalid_strict_source_build_id", parsed_fid
        dt.datetime.fromisoformat(_require_nonempty_str(m["created_at"], "created_at"))
        sk = m["sort_key"]
        if not isinstance(sk, list) or len(sk) != 5 or type(sk[2]) is not int or sk != [fid, fhash, seq, worker_id, attempt_id]:
            return None, "invalid_sort_key", parsed_fid
        id_rec = (
            _validate_identity_record(
                m["identity_record"], expected_hash=fhash, expected_factor_id=fid,
                expected_frequency=parsed_freq.canonical, expected_session_view=view, for_write=True,
            )
            if m.get("identity_record") is not None else None
        )
        rev = _require_nonempty_str(m["revision_id"], "revision_id") if m.get("revision_id") is not None else None
        data_path = cand_dir / ATTEMPT_DATA_FILENAME
        if not data_path.is_file() or not data_path.resolve().is_relative_to(cand_dir.resolve()): return None, "missing_data_file", parsed_fid
        if hashlib.sha256(data_path.read_bytes()).hexdigest() != expected_sha: return None, "data_sha256_mismatch", parsed_fid
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        return None, f"validation_error:{type(exc).__name__}", parsed_fid
    if (fcal := resolve_cal(fid)) is None:
        raise ValueError(f"calendar (CalendarSlot or instrument->CalendarSlot mapping) is required to publish factor_id={fid!r}")
    df = None
    try:
        df = pq.read_table(str(data_path)).to_pandas()
        if len(df) != row_count or any(c not in df.columns for c in TABLE_COLUMNS): return None, "corrupt_parquet_payload", parsed_fid
        if not bool((df["factor_id"] == fid).all()) or not bool((df["factor_identity_hash"] == fhash).all()): return None, "payload_identity_mismatch", parsed_fid
        if not bool((df["batch_id"] == batch_id).all()): return None, "payload_batch_id_mismatch", parsed_fid
        clean = _prepare_batch(df, calendar=fcal)
        if clean.frequency != parsed_freq.canonical or clean.session_view != view or clean.batch_id != batch_id:
            return None, "payload_manifest_mismatch", parsed_fid
        actual_yms = tuple(sorted({str(s)[:7] for s in clean.sid_uniques.tolist()}))
        if tuple(raw_yms) != actual_yms:
            return None, "year_months_mismatch", parsed_fid
        cal_hashes, code_versions = _extract_identity_signature(clean)
        if id_rec is not None and (mismatch := _matches_identity_record(cal_hashes, code_versions, id_rec)) is not None:
            return None, mismatch, parsed_fid
        return _ValidatedAttempt(
            cand_dir.name, (seq, worker_id, cand_dir.name), fid, fhash, parsed_freq.canonical, view,
            data_path, clean.batch_id, cal_hashes, code_versions, id_rec, m["strict_source_build_id"], rev,
        ), None, parsed_fid
    except (OSError, ValueError, TypeError, KeyError, pa.ArrowException, DuplicateKeyError) as exc:
        return None, f"validation_error:{type(exc).__name__}", parsed_fid
    finally:
        del df


def _cleanup_pre_marker_staging_locked(root: Path, committed_batches: list[dict[str, Any]], run_batch_ids: set[str], write_owner: str) -> int:
    committed_bids = {str(b.get("batch_id") or "") for b in committed_batches if b.get("status") == "committed"}
    removed = 0
    for entry in (root.iterdir() if root.is_dir() else ()):
        if not entry.is_dir(): continue
        prefix = ".staging-" if entry.name.startswith(".staging-") else (".init-staging-" if entry.name.startswith(".init-staging-") else None)
        if prefix is None or not any(bid not in committed_bids and entry.name.startswith(f"{prefix}{bid}-") for bid in run_batch_ids): continue
        if any(c.suffix == ".parquet" or c.name != ".writer_meta.json" for c in entry.iterdir()): continue
        if (meta_path := entry / ".writer_meta.json").is_file():
            try:
                if isinstance(meta := json.loads(meta_path.read_text(encoding="utf-8")), dict) and meta.get("write_owner") not in (None, write_owner): continue
            except (OSError, json.JSONDecodeError): pass
        shutil.rmtree(entry, ignore_errors=True); removed += 1
    return removed


class AttemptPublisher:
    """Single locked publisher with owned orphan pre-cleanup and bounded deterministic winner commit."""
    def __init__(self, store: Any, *, attempts_root: str | Path | None = None, write_owner: str | None = None) -> None:
        _require_store_contract(store)
        owner = write_owner if write_owner is not None else store.write_owner
        if not isinstance(owner, str) or not owner.strip(): raise ValueError("AttemptPublisher requires a non-empty write_owner")
        self.store, self.write_owner = store, owner
        self.attempts_root = Path(attempts_root).expanduser().resolve() if attempts_root is not None else store.attempts_root

    def publish_run(
        self, run_id: str, *, calendar: CalendarSlot | Mapping[str, CalendarSlot] | None = None,
        calendars_by_factor: Mapping[str, CalendarSlot | Mapping[str, CalendarSlot]] | None = None,
        expected_factor_ids: Sequence[str] | None = None,
    ) -> AttemptPublishResult:
        safe_run = _safe_seg(run_id, "run_id"); run_dir = self.attempts_root / safe_run
        if not run_dir.is_dir(): raise AttemptPublishError(f"Attempt run directory does not exist: {run_dir}")
        expected_set = (
            frozenset(validate_factor_id(f) for f in expected_factor_ids)
            if expected_factor_ids is not None
            else None
        )
        _rcal = lambda fid: calendars_by_factor[fid] if (calendars_by_factor is not None and fid in calendars_by_factor) else calendar
        valid_by_factor: dict[str, list[_ValidatedAttempt]] = {}; skipped: list[dict[str, str]] = []; failed_factors: set[str] = set()
        for entry in sorted(run_dir.iterdir(), key=lambda p: p.name):
            if not entry.is_dir() or entry.name.startswith("."): continue
            valid, reason, parsed_fid = _load_validated_attempt(
                entry,
                expected_run_id=safe_run,
                resolve_cal=_rcal,
                expected_factor_ids=expected_set,
            )
            if valid is not None: valid_by_factor.setdefault(valid.factor_id, []).append(valid)
            else:
                skipped.append({"attempt_id": entry.name, "reason": reason or "invalid_attempt"})
                if parsed_fid is not None: failed_factors.add(parsed_fid)
        if expected_set is not None:
            if missing := sorted(expected_set - set(valid_by_factor)): raise AttemptPublishError(f"Missing valid attempts for expected factors {missing}; skipped={skipped}")
        elif orphaned := sorted(failed_factors - set(valid_by_factor)):
            raise AttemptPublishError(f"All attempts corrupt/incomplete for factor(s) {orphaned}; skipped={skipped}")
        if not valid_by_factor: raise AttemptPublishError(f"No valid complete attempts found under {run_dir}; skipped={skipped}")
        receipts, selected = {}, {}
        with self.store._write_lock():
            identities, committed_batches = self.store._load_committed_state()
            committable_by_factor: dict[str, list[_ValidatedAttempt]] = {}
            for fid, cands in sorted(valid_by_factor.items()):
                for cand in cands:
                    if (incompat := _check_committable_against_identities(cand, identities)) is None:
                        committable_by_factor.setdefault(fid, []).append(cand)
                    else:
                        skipped.append({"attempt_id": cand.attempt_id, "reason": incompat})
                        failed_factors.add(fid)
            if expected_set is not None:
                if missing := sorted(expected_set - set(committable_by_factor)):
                    raise AttemptPublishError(f"Missing committable attempts for expected factors {missing}; skipped={skipped}")
            elif orphaned := sorted(failed_factors - set(committable_by_factor)):
                raise AttemptPublishError(f"All attempts uncommittable/corrupt for factor(s) {orphaned}; skipped={skipped}")
            if not committable_by_factor:
                raise AttemptPublishError(f"No committable complete attempts found under {run_dir}; skipped={skipped}")
            ledger._trim_unterminated_trailing_line(self.store.identities_path)
            ledger._trim_unterminated_trailing_line(self.store.batches_path)
            if (rev_path := getattr(self.store, "revision_bindings_path", None)) is not None:
                ledger._trim_unterminated_trailing_line(rev_path)
            winners = {fid: min(cands, key=lambda x: x.sort_key) for fid, cands in sorted(committable_by_factor.items())}
            run_bids = {c.batch_id for cands in committable_by_factor.values() for c in cands}
            cleaned = writer._cleanup_uncommitted_owned_locked(self.store.root, self.store.parquet_root, committed_batches, self.write_owner)
            cleaned += _cleanup_pre_marker_staging_locked(self.store.root, committed_batches, run_bids, self.write_owner)
            for fid, w in winners.items():
                df = pq.read_table(str(w.data_path)).to_pandas()
                try: receipts[fid] = self.store.append_factor_values(df, identity_record=w.identity_record, calendar=_rcal(fid), strict_source_build_id=w.strict_source_build_id, write_owner=self.write_owner, revision_id=w.revision_id)
                finally: del df
                selected[fid] = w.attempt_id
        return AttemptPublishResult(safe_run, self.write_owner, cleaned, receipts, selected, tuple(skipped))


def publish_isolated_attempts(store: Any, run_id: str, **kwargs: Any) -> AttemptPublishResult:
    return AttemptPublisher(store, attempts_root=kwargs.pop("attempts_root", None), write_owner=kwargs.pop("write_owner", None)).publish_run(run_id, **kwargs)
def assert_publish_retry_recovery(store: Any, expected_shards: int, *, expected_batches: int = 1, factor_id: str | None = None) -> dict[str, Any]:
    """Programmatically verify post-recovery store invariants after publish crash/retry."""
    _require_store_contract(store)
    exp_s, exp_b = _pos_int(expected_shards, "expected_shards"), _pos_int(expected_batches, "expected_batches")
    full = store.verify_store()
    if full.get("ok") is not True or any(full.get(k) != [] for k in ("uncommitted_shards", "staging_leftovers", "missing_shards", "corrupt_ledger_lines")): raise AssertionError(f"Full store recovery invariant violated: {full!r}")
    report = full if factor_id is None else store.verify_store(factor_id=factor_id)
    if report.get("ok") is not True or report.get("batch_count") != exp_b or report.get("committed_shard_count") != exp_s: raise AssertionError(f"Publish retry recovery invariant violated: expected ok=True, batch_count={exp_b}, committed_shard_count={exp_s}; got {report!r}")
    return report
