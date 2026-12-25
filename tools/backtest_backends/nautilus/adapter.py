"""Parent-side Nautilus Trader backend adapter (job protocol v2 staging).

Job protocol v2 layout: ``job/run_spec.json``, ``job/signal_pack/<manifest>+deploy_manifest.json``,
``job/snapshot/<manifest>+manifest.json``, ``job/rules/{fees,margin_rates,price_limits,trading_sessions}.parquet``,
``job/rules/{rules_meta.json,source_rules.{json,yaml,yml}}``, and empty schema-only ``job/record_schema/<table>.parquet``.
``run_spec.json`` extends launcher fields with ``signal_file``, ``signal_file_sha256``, ``snapshot_dir``,
``snapshot_manifest_file``, ``rules_dir``, ``rules_sha256``, ``record_schema_dir``, ``frequency``,
``lot_rounding``, ``leverage``, ``target_weight_basis``, ``slippage_rate``, ``missing_execution_bar_policy``,
``roll_close_fallback_policy``, ``calendar_hash``, ``view``,
``sessions``, ``contracts``, ``spread_groups``, and ``backend_config_sha256``, and ``job_protocol_version``. Snapshot bars carry scheduled ``end_utc``.
Daily ``price_limits.parquet`` timestamps match snapshot bar starts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
import hashlib
import json
import keyword
import math
from numbers import Integral, Real
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from utils.contracts.execution_rules import ExecutionRulesError, build_rule_tables, load_execution_rules_from_bytes
from targets._contracts.manifest import verify_deploy_manifest
from targets._contracts.normalization import DEPLOY_MANIFEST_FILENAME, DeployTargetError
from targets.signal_export.exporter import TARGET_POSITIONS_JSONL_FILENAME, TARGET_POSITIONS_PARQUET_FILENAME
from tools.backtest_backends.registry import BacktestBackendError
from tools.backtest_backends.snapshot import (
    AUX_SNAPSHOT_ROLES,
    MANIFEST_FILENAME,
    SNAPSHOT_ROLE_BARS,
    SnapshotExportError,
    _publish_staged_snapshot,
    compute_stable_snapshot_sha256,
    read_backtest_snapshot_manifest,
    resolve_backtest_snapshot_tables,
)
from utils.contracts.execution_record import TABLE_SCHEMAS, BackendId
from utils.session_calendar import calendar_annual_sessions
from utils.slots.contracts import UNSUPPORTED_INSTRUMENT_KINDS, UNSUPPORTED_PNL_MODELS, qty_step_precision, to_decimal
from utils.time_axis import BarSchedule, Frequency

_NAUTILUS_DIR = Path(__file__).resolve().parent
STRATEGIES_DIR = _NAUTILUS_DIR / "strategies"
_STRATEGIES_PKG_PREFIX = "tools.backtest_backends.nautilus.strategies."
_ALLOWED_LOT_ROUNDING = frozenset({"floor"})
_ALLOWED_WEIGHT_BASES = frozenset({"notional", "margin"})
_ALLOWED_MARGIN_POLICIES = frozenset({"clip", "raise"})
_ALLOWED_LIQ_POLICIES = frozenset({"liquidate", "record", "raise"})
_ALLOWED_MISSING_BAR_POLICIES = frozenset({"raise", "hold"})
_ALLOWED_ROLL_FALLBACK_POLICIES = frozenset({"raise", "last_close"})


@dataclass(frozen=True)
class ResolvedNativeStrategy:
    strategy_ref: str
    class_name: str
    source_path: Path
    source_sha256: str
    params_path: Path | None = None
    params_sha256: str | None = None


def resolve_nautilus_strategy(
    strategy_ref: Any, strategy_params: Any = None, *, strategies_dir: Path | None = None
) -> ResolvedNativeStrategy:
    """Resolve and hash a native Nautilus strategy strictly inside ``STRATEGIES_DIR``."""
    if not isinstance(strategy_ref, str) or not strategy_ref or "\x00" in strategy_ref or strategy_ref.count(":") != 1:
        raise BacktestBackendError(f"Invalid strategy_ref {strategy_ref!r}; expected '<module>:<Class>'")
    mod_raw, cls_name = strategy_ref.split(":", 1)
    if mod_raw.startswith(_STRATEGIES_PKG_PREFIX):
        mod_raw = mod_raw[len(_STRATEGIES_PKG_PREFIX) :]
    if not mod_raw or "/" in mod_raw or "\\" in mod_raw or ".." in mod_raw:
        raise BacktestBackendError(f"strategy_ref module escapes strategies directory: {strategy_ref!r}")
    parts = mod_raw.split(".")
    bad_ident = lambda s: not s or not s.isascii() or not s.isidentifier() or keyword.iskeyword(s)
    if any(bad_ident(p) for p in parts) or bad_ident(cls_name):
        raise BacktestBackendError(f"Invalid strategy_ref identifier: {strategy_ref!r}")
    root = STRATEGIES_DIR if strategies_dir is None else strategies_dir
    if root.is_symlink() or not root.is_dir():
        raise BacktestBackendError(f"Strategies directory must be an existing non-symlink directory: {root}")
    cur = root
    for part in (*parts[:-1], f"{parts[-1]}.py"):
        if (cur := cur / part).is_symlink():
            raise BacktestBackendError(f"strategy_ref symlink not allowed: {cur}")
    resolved = cur.resolve(strict=False)
    if not resolved.is_relative_to(root.resolve()) or not resolved.is_file():
        raise BacktestBackendError(f"strategy_ref module not found inside strategies directory: {strategy_ref!r}")
    src_sha = hashlib.sha256(resolved.read_bytes()).hexdigest()
    params_path, params_sha = None, None
    if strategy_params is not None and str(strategy_params).strip():
        if not isinstance(strategy_params, (str, os.PathLike)) or "\x00" in str(strategy_params):
            raise BacktestBackendError(f"Invalid strategy_params path: {strategy_params!r}")
        p = Path(strategy_params).expanduser()
        if p.is_symlink() or not p.is_file():
            raise BacktestBackendError(f"strategy_params must be an existing non-symlink file: {p}")
        raw_bytes = p.read_bytes()
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON root must be an object")
            json.dumps(parsed, allow_nan=False)
        except (UnicodeDecodeError, ValueError) as exc:
            raise BacktestBackendError(f"strategy_params invalid JSON: {exc}") from exc
        params_path, params_sha = p.resolve(), hashlib.sha256(raw_bytes).hexdigest()
    return ResolvedNativeStrategy(f"{mod_raw}:{cls_name}", cls_name, resolved, src_sha, params_path, params_sha)


def _stage_native_strategy(
    ref: Any, params: Any, strat_dir: Path, job_resolved: Path, exp_src: Any, exp_params: Any
) -> dict[str, Any]:
    res = resolve_nautilus_strategy(ref, params)
    if not isinstance(exp_src, str) or res.source_sha256 != exp_src:
        raise BacktestBackendError(f"strategy_source_sha256 mismatch: expected {exp_src!r}, got {res.source_sha256!r}")
    if res.params_sha256 != exp_params:
        raise BacktestBackendError(f"strategy_params_sha256 mismatch: expected {exp_params!r}, got {res.params_sha256!r}")
    _checked_job_subdir(strat_dir, job_resolved, "strategy")
    src_bytes = res.source_path.read_bytes()
    dst_src = _atomic_write(strat_dir / "strategy.py", job_resolved, "strategy.py", lambda p: p.write_bytes(src_bytes))
    if hashlib.sha256(dst_src.read_bytes()).hexdigest() != res.source_sha256:
        raise BacktestBackendError("Staged strategy.py sha256 verification failed")
    out = dict(
        strategy_ref=res.strategy_ref,
        strategy_file="strategy/strategy.py",
        strategy_class=res.class_name,
        strategy_source_sha256=res.source_sha256,
    )
    if res.params_path is not None and res.params_sha256 is not None:
        p_bytes = res.params_path.read_bytes()
        dst_p = _atomic_write(strat_dir / "params.json", job_resolved, "params.json", lambda p: p.write_bytes(p_bytes))
        if hashlib.sha256(dst_p.read_bytes()).hexdigest() != res.params_sha256:
            raise BacktestBackendError("Staged params.json sha256 verification failed")
        out.update(strategy_params_file="strategy/params.json", strategy_params_sha256=res.params_sha256)
    return out


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _checked_rel(root: Path, relpath: str, label: str) -> Path:
    if not isinstance(relpath, str) or not relpath.strip() or "\x00" in relpath:
        raise BacktestBackendError(f"{label}: invalid relative path {relpath!r}")
    rel = Path(relpath)
    if rel.is_absolute() or ".." in rel.parts:
        raise BacktestBackendError(f"{label}: path escapes root ({relpath!r})")
    cur = root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise BacktestBackendError(f"{label}: symlink not allowed ({cur})")
    return cur


def _checked_job_subdir(path: Path, job_resolved: Path, label: str) -> Path:
    if path.is_symlink() or not path.resolve(strict=False).is_relative_to(job_resolved):
        raise BacktestBackendError(f"Unsafe {label} path under job_dir: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _atomic_write(target: Path, job_resolved: Path, label: str, writer: Any) -> Path:
    dst = _checked_rel(target.parent, target.name, label)
    if not dst.resolve(strict=False).is_relative_to(job_resolved):
        raise BacktestBackendError(f"{label}: target escapes job_dir ({dst})")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=dst.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        writer(tmp_path)
        os.replace(tmp_path, dst)
    finally:
        tmp_path.unlink(missing_ok=True)
    return dst


def _write_json_atomic(
    payload: Mapping[str, Any], target: Path, job_resolved: Path, label: str,
    *, protected: Sequence[Path] = (), expected_under_id: tuple[int, int] | None = None,
) -> None:
    from utils.protected_paths import write_bytes_anchored
    raw = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    try:
        write_bytes_anchored(target, raw, protected=protected, label=label, must_be_under=job_resolved, expected_under_id=expected_under_id)
    except ValueError as exc:
        raise BacktestBackendError(f"{label}: {exc}") from exc


def _stage_manifest_files(
    src_dir: Path, dst_dir: Path, job_resolved: Path, items: Sequence[tuple[str, str | None]], label: str,
    *, expected_manifest: Any = "snapshot", protected: Sequence[Path] = (),
) -> None:
    if src_dir.is_symlink() or not src_dir.is_dir():
        raise BacktestBackendError(f"{label} source must be an existing non-symlink directory: {src_dir}")
    if dst_dir.is_symlink() or not dst_dir.resolve(strict=False).is_relative_to(job_resolved):
        raise BacktestBackendError(f"{label} target must be a non-symlink inside job_dir: {dst_dir}")
    src_resolved, dst_resolved = src_dir.resolve(), dst_dir.resolve(strict=False)
    if dst_resolved != src_resolved and (
        src_resolved.is_relative_to(dst_resolved) or dst_resolved.is_relative_to(src_resolved)
    ):
        raise BacktestBackendError(f"{label} source and target overlap as ancestors: {src_dir} vs {dst_dir}")
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{dst_dir.name}.", dir=job_resolved))
    try:
        for relpath, expected_sha in items:
            src = _checked_rel(src_dir, relpath, f"source {relpath!r}")
            src_real = src.resolve()
            if not src_real.is_relative_to(src_resolved) or not src_real.is_file():
                raise BacktestBackendError(f"Source file missing or escapes source directory: {relpath!r}")
            dst = _checked_rel(stage_dir, relpath, f"target {relpath!r}")
            if not dst.resolve(strict=False).is_relative_to(job_resolved):
                raise BacktestBackendError(f"Target path escapes job_dir: {relpath!r}")
            data = src_real.read_bytes()
            src_sha = hashlib.sha256(data).hexdigest()
            if expected_sha is not None and src_sha != expected_sha:
                raise BacktestBackendError(f"Source sha256 mismatch for {relpath!r}: {src_sha} != {expected_sha}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            if hashlib.sha256(dst.read_bytes()).hexdigest() != (expected_sha or src_sha):
                raise BacktestBackendError(f"Staged sha256 mismatch for {relpath!r}")
        _publish_staged_snapshot(stage_dir, job_resolved, dst_dir, protected=protected, expected_manifest=expected_manifest)
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)


def _stage_signal_pack(
    src_dir: Path, dst_dir: Path, job_resolved: Path, *, protected: Sequence[Path] = (),
) -> tuple[str, str, Any, pd.DataFrame]:
    try:
        src_manifest = verify_deploy_manifest(src_dir)
    except DeployTargetError as exc:
        raise BacktestBackendError(f"Signal pack manifest verification failed: {exc}") from exc
    items = [(e.path, e.sha256) for e in src_manifest.artifacts] + [(DEPLOY_MANIFEST_FILENAME, None)]
    _stage_manifest_files(src_dir, dst_dir, job_resolved, items, "signal_pack", expected_manifest="signal_pack", protected=protected)
    try:
        staged_manifest = verify_deploy_manifest(dst_dir)
    except DeployTargetError as exc:
        raise BacktestBackendError(f"Staged signal pack verification failed: {exc}") from exc
    by_path = {e.path: e.sha256 for e in staged_manifest.artifacts}
    for fname, is_pq in ((TARGET_POSITIONS_PARQUET_FILENAME, True), (TARGET_POSITIONS_JSONL_FILENAME, False)):
        if fname in by_path:
            staged = dst_dir / fname
            if is_pq:
                return fname, by_path[fname], staged_manifest, pd.read_parquet(staged)
            lines = [ln for ln in staged.read_text(encoding="utf-8").splitlines() if ln.strip()]
            return fname, by_path[fname], staged_manifest, pd.DataFrame([json.loads(ln) for ln in lines])
    raise BacktestBackendError(f"Signal pack missing target_positions artifact: {dst_dir}")


def _stage_snapshot(
    src_dir: Path, dst_dir: Path, job_resolved: Path, frequency: str, *, protected: Sequence[Path] = (),
) -> tuple[Any, pd.DataFrame, dict[str, dict[str, Any]]]:
    src_manifest = read_backtest_snapshot_manifest(src_dir)
    try:
        resolve_backtest_snapshot_tables(src_manifest.tables)
    except SnapshotExportError as exc:
        raise BacktestBackendError(str(exc)) from exc
    files_sha = {entry.relpath: entry.sha256 for entry in src_manifest.files}
    items: list[tuple[str, str | None]] = []
    for info in src_manifest.tables.values():
        if isinstance(info, Mapping) and isinstance(info.get("relpath"), str):
            rel, verified_sha = info["relpath"], files_sha.get(info["relpath"])
            if verified_sha is None or (isinstance(info.get("sha256"), str) and info["sha256"] != verified_sha):
                raise BacktestBackendError(f"Snapshot table {rel!r} missing or mismatched in manifest.files")
            items.append((rel, verified_sha))
    items.append((MANIFEST_FILENAME, None))
    _stage_manifest_files(src_dir, dst_dir, job_resolved, items, "snapshot_dir", expected_manifest="snapshot", protected=protected)
    staged_manifest = read_backtest_snapshot_manifest(dst_dir)
    try:
        by_role = resolve_backtest_snapshot_tables(staged_manifest.tables)
    except SnapshotExportError as exc:
        raise BacktestBackendError(str(exc)) from exc
    req_cols = {"instrument_id", "timestamp_utc", "open", "high", "low", "close"}
    frames = [pq.read_table(dst_dir / info["relpath"]).to_pandas() for _, info in by_role[SNAPSHOT_ROLE_BARS]]
    if any(not req_cols.issubset(df.columns) for df in frames):
        raise BacktestBackendError(f"Snapshot role='bars' table missing required OHLC columns: {dst_dir}")
    bars = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0].copy()
    if "frequency" not in bars.columns:
        bars["frequency"] = frequency
    aux_payload = {
        role: {"table": tname, "role": role, "relpath": info["relpath"], "path": f"snapshot/{info['relpath']}", "sha256": info["sha256"], "row_count": int(info.get("row_count", 0))}
        for role in sorted(AUX_SNAPSHOT_ROLES) if (entries := by_role.get(role)) for tname, info in (entries[0],)
    }
    return staged_manifest, bars, aux_payload


def _extract_slot_sessions(slot: Any, snap_manifest: Any) -> tuple[Any, str, str, str, list[dict[str, str]]]:
    cal, view = getattr(slot, "calendar", None), getattr(getattr(slot, "bar_feed", None), "view", None)
    cal_hash = getattr(cal, "calendar_hash", None)
    if not isinstance(cal_hash, str) or not cal_hash.strip() or not isinstance(view, str) or not view.strip():
        raise BacktestBackendError("slot must expose valid calendar.calendar_hash and bar_feed.view")
    raw_tz = getattr(cal, "timezone", None) or getattr(getattr(slot, "market_db_profile", None), "timezone", None)
    cal_tz = raw_tz.strip() if isinstance(raw_tz, str) else ""
    try:
        if not cal_tz:
            raise ZoneInfoNotFoundError("empty")
        ZoneInfo(cal_tz)
    except ZoneInfoNotFoundError as exc:
        raise BacktestBackendError(f"Invalid calendar timezone {raw_tz!r}: {exc}") from exc
    view, pit = view.strip(), snap_manifest.pit_metadata
    if pit.get("calendar_hash") != cal_hash:
        raise BacktestBackendError(f"Slot calendar_hash ({cal_hash}) != snapshot ({pit.get('calendar_hash')})")
    if pit.get("view") != view:
        raise BacktestBackendError(f"Slot view ({view!r}) != snapshot view ({pit.get('view')!r})")
    dw = snap_manifest.date_window
    sessions: list[dict[str, str]] = []
    for day_ts in cal.sessions(str(dw["start"]), str(dw["label_end"])):
        sid = day_ts.strftime("%Y-%m-%d")
        sess_obj = cal.session_on(sid, view)
        if sess_obj is None or not sess_obj.segments:
            raise BacktestBackendError(f"Calendar has no {view} segments for session {sid!r}")
        sessions.append(
            {"session_id": sid, "end_utc": pd.Timestamp(sess_obj.segments[-1][1]).tz_convert("UTC").isoformat()}
        )
    if not sessions:
        raise BacktestBackendError(f"Declared snapshot window {dw['start']}..{dw['label_end']} contains no sessions")
    return cal, cal_hash, cal_tz, view, sessions


def _spec_field(spec: Any, key: str, default: Any = None) -> Any:
    return spec.get(key, default) if isinstance(spec, Mapping) else getattr(spec, key, default)


def _opt_date_iso(raw: Any) -> str | None:
    if isinstance(raw, date):
        return raw.isoformat()
    return str(raw).strip() if isinstance(raw, str) and raw.strip() else None


def _validate_contract_specs(
    contracts: Sequence[str], raw_specs: Any, *, slot: Any = None
) -> tuple[dict[str, dict[str, Any]], str]:
    if not isinstance(raw_specs, Mapping):
        raise BacktestBackendError("Nautilus prepare_job requires 'contract_specs' mapping input")
    universe = getattr(slot, "universe", None) if slot is not None else None
    prof_ccy = getattr(getattr(slot, "market_db_profile", None), "currency", None) if slot is not None else None
    out: dict[str, dict[str, Any]] = {}
    settle_ccys: set[str] = set()
    for cid in contracts:
        spec = raw_specs.get(cid)
        if spec is None:
            raise BacktestBackendError(f"Missing contract_specs entry for contract {cid!r}")
        slot_spec = None
        if universe is not None and hasattr(universe, "instrument_spec"):
            try:
                slot_spec = universe.instrument_spec(cid)
            except (KeyError, LookupError, ValueError):
                slot_spec = None
        for src in (spec, slot_spec):
            if src is None:
                continue
            if (pm := _spec_field(src, "pnl_model")) in UNSUPPORTED_PNL_MODELS:
                raise BacktestBackendError(f"Unsupported pnl_model {pm!r} for {cid!r}: fail-closed")
            if (ik := _spec_field(src, "instrument_kind")) in UNSUPPORTED_INSTRUMENT_KINDS:
                raise BacktestBackendError(f"Unsupported instrument_kind {ik!r} for {cid!r}: fail-closed")
        raw_mult, raw_exp = _spec_field(spec, "multiplier"), _spec_field(spec, "expiry_date")
        if raw_mult is None or isinstance(raw_mult, bool) or not math.isfinite(float(raw_mult)) or float(raw_mult) <= 0:
            raise BacktestBackendError(f"Invalid contract_specs multiplier {raw_mult!r} for {cid!r}")
        raw_ls, raw_qs = _spec_field(spec, "lot_size"), _spec_field(spec, "qty_step")
        if raw_ls is not None and (isinstance(raw_ls, bool) or not isinstance(raw_ls, Integral) or int(raw_ls) < 1):
            raise BacktestBackendError(f"Invalid contract_specs lot_size {raw_ls!r} for {cid!r}")
        if raw_qs is not None:
            if isinstance(raw_qs, bool) or not isinstance(raw_qs, Real) or not math.isfinite(float(raw_qs)) or float(raw_qs) <= 0:
                raise BacktestBackendError(f"Invalid contract_specs qty_step {raw_qs!r} for {cid!r}")
            qty_step = float(raw_qs)
            if raw_ls is not None and to_decimal(qty_step) != Decimal(int(raw_ls)):
                raise BacktestBackendError(f"Conflicting contract_specs qty_step ({qty_step}) and lot_size ({int(raw_ls)}) for {cid!r}")
        else:
            qty_step = float(int(raw_ls)) if raw_ls is not None else 1.0
        raw_mq, raw_mn = _spec_field(spec, "min_qty"), _spec_field(spec, "min_notional", 0.0)
        if raw_mq is not None and (isinstance(raw_mq, bool) or not isinstance(raw_mq, Real) or not math.isfinite(float(raw_mq)) or float(raw_mq) <= 0):
            raise BacktestBackendError(f"Invalid contract_specs min_qty {raw_mq!r} for {cid!r}")
        if raw_mn is not None and (isinstance(raw_mn, bool) or not isinstance(raw_mn, Real) or not math.isfinite(float(raw_mn)) or float(raw_mn) < 0):
            raise BacktestBackendError(f"Invalid contract_specs min_notional {raw_mn!r} for {cid!r}")
        min_qty = qty_step if raw_mq is None else float(raw_mq)
        min_notional = 0.0 if raw_mn is None else float(raw_mn)
        asset_class = str(_spec_field(spec, "asset_class") or _spec_field(slot_spec, "asset_class") or "").strip().lower() or None
        raw_ik = _spec_field(spec, "instrument_kind") or _spec_field(slot_spec, "instrument_kind")
        inst_kind = "dated_futures" if (asset_class == "futures" and raw_ik in (None, "spot")) else str(raw_ik or "spot").strip()
        raw_ccy = _spec_field(spec, "settlement_currency") or _spec_field(spec, "currency") or _spec_field(slot_spec, "settlement_currency") or _spec_field(slot_spec, "currency") or prof_ccy
        if not isinstance(raw_ccy, str) or not raw_ccy.strip():
            raise BacktestBackendError(f"Missing settlement_currency for contract {cid!r}")
        settle_ccys.add(settle_ccy := raw_ccy.strip().upper())
        raw_venue = _spec_field(spec, "venue") or _spec_field(slot_spec, "venue") or (cid.rsplit(".", 1)[1] if "." in cid else None)
        if not isinstance(raw_venue, str) or not raw_venue.strip():
            raise BacktestBackendError(f"Missing venue for contract {cid!r}")
        has_exp_key = (not isinstance(spec, Mapping)) or ("expiry_date" in spec)
        out[cid] = dict(
            multiplier=float(raw_mult), expiry_date=_opt_date_iso(raw_exp) if has_exp_key else _opt_date_iso(_spec_field(slot_spec, "expiry_date")),
            delisting_date=_opt_date_iso(_spec_field(spec, "delisting_date")) or _opt_date_iso(_spec_field(slot_spec, "delisting_date")),
            lot_size=int(qty_step) if (qty_step >= 1.0 and qty_step.is_integer()) else None,
            qty_step=qty_step, min_qty=min_qty, min_notional=min_notional, size_precision=qty_step_precision(qty_step),
            instrument_kind=inst_kind, asset_class=asset_class,
            pnl_model=_spec_field(spec, "pnl_model") or _spec_field(slot_spec, "pnl_model", "linear") or "linear",
            venue=raw_venue.strip(), settlement_currency=settle_ccy,
        )
    if len(settle_ccys) != 1:
        raise BacktestBackendError(f"Nautilus job requires a single shared settlement_currency across all contracts, got {sorted(settle_ccys)}")
    return out, next(iter(settle_ccys))


def _extract_spread_groups(sig_df: pd.DataFrame) -> dict[str, list[dict[str, str | None]]]:
    if "spread_group_id" not in sig_df.columns:
        return {}
    leg_iter = sig_df["leg_id"] if "leg_id" in sig_df.columns else (None for _ in range(len(sig_df)))
    groups: dict[str, set[tuple[str | None, str]]] = {}
    for inst, sg, leg in zip(sig_df["instrument_id"], sig_df["spread_group_id"], leg_iter):
        if sg is None or pd.isna(sg) or not str(sg).strip():
            continue
        leg_str = str(leg).strip() if leg is not None and not pd.isna(leg) and str(leg).strip() else None
        groups.setdefault(str(sg).strip(), set()).add((leg_str, str(inst).strip()))
    return {
        sg: [{"leg_id": leg, "contract_id": cid} for leg, cid in sorted(pairs, key=lambda p: (p[0] or "", p[1]))]
        for sg, pairs in sorted(groups.items())
        if len(pairs) >= 2
    }


def _stage_rules_file(
    rules_input: Any, rules_dir: Path, job_resolved: Path, expected_sha: Any
) -> tuple[str, Path, bytes]:
    if rules_input is None:
        raise BacktestBackendError("Nautilus prepare_job requires 'rules_file' input")
    rules_path = Path(rules_input)
    if rules_path.is_symlink() or not rules_path.is_file():
        raise BacktestBackendError(f"rules_file must be an existing non-symlink file: {rules_path}")
    rules_bytes = rules_path.read_bytes()
    actual_sha = hashlib.sha256(rules_bytes).hexdigest()
    if not isinstance(expected_sha, str) or actual_sha != expected_sha:
        raise BacktestBackendError(f"rules_sha256 mismatch: expected {expected_sha!r}, got {actual_sha!r}")
    _checked_job_subdir(rules_dir, job_resolved, "rules_dir")
    suffix = rules_path.suffix.lower()
    staged_name = f"source_rules{suffix}" if suffix in (".yaml", ".yml", ".json") else "source_rules.json"
    dst = _atomic_write(
        rules_dir / staged_name, job_resolved, staged_name, lambda p: p.write_bytes(rules_bytes)
    )
    staged_bytes = dst.read_bytes()
    if hashlib.sha256(staged_bytes).hexdigest() != actual_sha:
        raise BacktestBackendError(f"Staged {staged_name} sha256 verification failed")
    return actual_sha, dst, staged_bytes


def _prepare_rules_bars(
    bars_df: pd.DataFrame, cal: Any, frequency: str, view: str, sessions: Sequence[Mapping[str, str]],
    *, bucket_strategy: str,
) -> tuple[pd.DataFrame, dict[tuple[str, str], pd.Timestamp]]:
    freq_obj = Frequency.parse(frequency)
    sched = BarSchedule(cal, freq_obj, view=view, bucket_strategy=bucket_strategy)
    start_to_sess = {
        pd.Timestamp(ts): item["session_id"]
        for item in sessions
        for ts in sched.for_session(item["session_id"])["start_utc"]
    }
    ts_utc = pd.to_datetime(bars_df["timestamp_utc"], utc=True)
    mapped = [start_to_sess.get(pd.Timestamp(t)) for t in ts_utc]
    if any(s is None for s in mapped):
        raise BacktestBackendError("Snapshot bar timestamp_utc is outside declared calendar bar schedule")
    rules_bars = bars_df.drop(columns=[c for c in ("session_id", "session_date") if c in bars_df.columns]).copy()
    rules_bars["session_id"] = mapped
    snap_ts_by_sess: dict[tuple[str, str], pd.Timestamp] = {}
    if freq_obj.kind == "session":
        grid = cal.bar_grid(
            frequency, sessions[0]["session_id"], sessions[-1]["session_id"], view=view, bucket_strategy="session"
        )
        anchor_by_sess = dict(zip(grid["session_id"].astype(str), pd.to_datetime(grid["timestamp_utc"], utc=True)))
        snap_ts_by_sess = {
            (str(c).strip(), str(s)): pd.Timestamp(t) for c, s, t in zip(rules_bars["instrument_id"], mapped, ts_utc)
        }
        rules_bars["timestamp_utc"] = pd.Series(mapped, index=rules_bars.index).map(anchor_by_sess)
    valid_bar_starts = {
        item["session_id"]: sorted({int(pd.Timestamp(ts).value) for ts in sched.for_session(item["session_id"])["start_utc"]})
        for item in sessions
    }
    return rules_bars, snap_ts_by_sess, valid_bar_starts


class NautilusBackendAdapter:
    """External L2 event-driven backtest adapter backed by isolated Nautilus Trader."""

    backend_id: BackendId = BackendId.NAUTILUS
    implemented: bool = True

    def lockfile_path(self) -> Path:
        return _NAUTILUS_DIR / "uv.lock"

    def runner_source_path(self) -> Path:
        return _NAUTILUS_DIR / "runner.py"

    def build_command(self, env_dir: Path, job_dir: Path) -> Sequence[str]:
        """Run runner.py by file path so package __init__.py never pulls main-repo deps."""
        py = env_dir / "bin" / "python"
        if not py.exists() and os.name == "nt":
            py = env_dir / "Scripts" / "python.exe"
        return [str(py), str(self.runner_source_path()), "--job", str(job_dir)]

    def prepare_job(self, job_dir: Path, run_spec: Mapping[str, Any], inputs: Mapping[str, Any]) -> None:
        """Stage signal_pack, snapshot, S3 rule tables, schemas, and run_spec.json under job_dir."""
        if job_dir.is_symlink():
            raise BacktestBackendError(f"job_dir must not be a symlink: {job_dir}")
        job_dir.mkdir(parents=True, exist_ok=True)
        job_resolved = job_dir.resolve()
        sig_src, snap_src = inputs.get("signal_pack"), inputs.get("snapshot_dir")
        if sig_src is None or snap_src is None:
            raise BacktestBackendError("Nautilus prepare_job requires 'signal_pack' and 'snapshot_dir' inputs")
        protected_paths = tuple(Path(p) for p in inputs.get("protected_paths", ()))
        raw_job_id = inputs.get("expected_job_dir_id")
        if raw_job_id is not None and (not isinstance(raw_job_id, tuple) or len(raw_job_id) != 2 or not all(type(v) is int for v in raw_job_id)):
            raise BacktestBackendError("expected_job_dir_id must be a 2-tuple of ints")
        expected_job_dir_id: tuple[int, int] | None = raw_job_id
        sig_filename, sig_sha, sig_manifest, sig_df = _stage_signal_pack(
            Path(sig_src), job_dir / "signal_pack", job_resolved, protected=protected_paths,
        )
        frequency = sig_manifest.frequency
        snap_manifest, bars_df, aux_tables = _stage_snapshot(
            Path(snap_src), job_dir / "snapshot", job_resolved, frequency, protected=protected_paths,
        )
        actual_snap_sha = compute_stable_snapshot_sha256(snap_manifest)
        if run_spec.get("snapshot_manifest_sha256") != actual_snap_sha:
            raise BacktestBackendError(f"snapshot_manifest_sha256 mismatch: {actual_snap_sha!r}")
        if run_spec.get("bundle_hash") != sig_manifest.bundle_hash:
            raise BacktestBackendError(f"bundle_hash mismatch: {sig_manifest.bundle_hash!r}")
        pit = snap_manifest.pit_metadata
        if (pit.get("signal_bundle_hash"), pit.get("signal_manifest_hash")) != (
            sig_manifest.bundle_hash,
            sig_manifest.manifest_hash,
        ):
            raise BacktestBackendError("Staged signal_pack identity disagrees with snapshot pit_metadata")
        cal, cal_hash, cal_tz, view, sessions = _extract_slot_sessions(inputs.get("slot"), snap_manifest)

        inner = dict(run_spec.get("run_spec") or {}) if isinstance(run_spec.get("run_spec"), Mapping) else {}
        if "lot_rounding" in inner:
            raw_lr = inner["lot_rounding"]
            if not isinstance(raw_lr, str) or raw_lr.strip().lower() not in _ALLOWED_LOT_ROUNDING:
                raise BacktestBackendError(f"Unsupported lot_rounding {raw_lr!r}; expected 'floor'")
            lot_rounding = raw_lr.strip().lower()
        else:
            lot_rounding = "floor"
        raw_lev = inner.get("leverage", 1.0)
        if isinstance(raw_lev, bool) or not isinstance(raw_lev, (int, float)) or not math.isfinite(float(raw_lev)) or float(raw_lev) <= 0.0:
            raise BacktestBackendError(f"Invalid leverage {raw_lev!r}; expected positive finite number")
        leverage = float(raw_lev)
        raw_basis = inner.get("target_weight_basis", "notional")
        if not isinstance(raw_basis, str) or raw_basis.strip().lower() not in _ALLOWED_WEIGHT_BASES:
            raise BacktestBackendError(f"Unsupported target_weight_basis {raw_basis!r}; expected 'notional' or 'margin'")
        target_weight_basis = raw_basis.strip().lower()
        raw_slip = inner.get("slippage_rate", 0.0)
        if isinstance(raw_slip, bool) or not isinstance(raw_slip, (int, float)) or not math.isfinite(float(raw_slip)) or float(raw_slip) < 0.0:
            raise BacktestBackendError(f"Invalid slippage_rate {raw_slip!r}; expected non-negative finite number")
        slippage_rate = float(raw_slip)
        raw_mp = inner.get("insufficient_margin_policy", "clip")
        if not isinstance(raw_mp, str) or raw_mp.strip().lower() not in _ALLOWED_MARGIN_POLICIES:
            raise BacktestBackendError(
                f"Unsupported insufficient_margin_policy {raw_mp!r}; expected 'clip' or 'raise'"
            )
        insufficient_margin_policy = raw_mp.strip().lower()
        raw_lp = inner.get("liquidation_policy", "liquidate")
        if not isinstance(raw_lp, str) or raw_lp.strip().lower() not in _ALLOWED_LIQ_POLICIES:
            raise BacktestBackendError(
                f"Unsupported liquidation_policy {raw_lp!r}; expected 'liquidate', 'record', or 'raise'"
            )
        liquidation_policy = raw_lp.strip().lower()
        raw_mbp = inner.get("missing_execution_bar_policy", "raise")
        if not isinstance(raw_mbp, str) or raw_mbp.strip().lower() not in _ALLOWED_MISSING_BAR_POLICIES:
            raise BacktestBackendError(
                f"Unsupported missing_execution_bar_policy {raw_mbp!r}; expected 'raise' or 'hold'"
            )
        missing_execution_bar_policy = raw_mbp.strip().lower()
        raw_rfp = inner.get("roll_close_fallback_policy", "raise")
        if not isinstance(raw_rfp, str) or raw_rfp.strip().lower() not in _ALLOWED_ROLL_FALLBACK_POLICIES:
            raise BacktestBackendError(
                f"Unsupported roll_close_fallback_policy {raw_rfp!r}; expected 'raise' or 'last_close'"
            )
        roll_close_fallback_policy = raw_rfp.strip().lower()
        raw_cids = (*bars_df["instrument_id"], *sig_df["instrument_id"])
        contracts = sorted({str(c).strip() for c in raw_cids if isinstance(c, str) and c.strip()})
        specs_by_cid, settlement_currency = _validate_contract_specs(contracts, inputs.get("contract_specs"), slot=inputs.get("slot"))
        venues = sorted({str(sp["venue"]) for sp in specs_by_cid.values()})
        if len(venues) > 1 and cal_tz not in ("UTC", "Etc/UTC"):
            raise BacktestBackendError(f"Multi-venue Nautilus job requires a shared UTC calendar, got timezone={cal_tz!r}")
        raw_vc, venue_capitals = inner.get("venue_capitals"), None
        if raw_vc is not None:
            if not isinstance(raw_vc, Mapping) or not raw_vc:
                raise BacktestBackendError("venue_capitals must be a non-empty mapping of venue -> positive capital")
            venue_capitals = {}
            for vk, vv in raw_vc.items():
                if not isinstance(vk, str) or not vk.strip() or isinstance(vv, bool) or not isinstance(vv, (int, float)) or not math.isfinite(float(vv)) or float(vv) <= 0.0:
                    raise BacktestBackendError(f"Invalid venue_capitals entry ({vk!r}: {vv!r})")
                venue_capitals[vk.strip()] = float(vv)
            if set(venue_capitals) != set(venues):
                raise BacktestBackendError(f"venue_capitals keys ({sorted(venue_capitals)}) must match job venues ({venues})")
            if inner.get("initial_capital") is not None and not math.isclose(sum(venue_capitals.values()), float(inner["initial_capital"]), rel_tol=0.0, abs_tol=1e-6):
                raise BacktestBackendError(f"Sum of venue_capitals ({sum(venue_capitals.values())}) != initial_capital ({inner['initial_capital']})")
        rules_dir = job_dir / "rules"
        rules_file_sha, staged_rules_path, staged_rules_bytes = _stage_rules_file(
            inputs.get("rules_file"), rules_dir, job_resolved, inner.get("rules_sha256")
        )
        init_prev = inner.get("initial_prev_close")
        init_prev_map = (
            {str(k).strip(): float(v) for k, v in init_prev.items()} if isinstance(init_prev, Mapping) else None
        )
        bucket_strategy = pit.get("bucket_strategy")
        if not isinstance(bucket_strategy, str) or "end_utc" not in bars_df:
            raise BacktestBackendError("Snapshot must declare bucket_strategy and bar end_utc for Nautilus job v2")
        rules_bars, snap_ts_by_sess, valid_bar_starts = _prepare_rules_bars(
            bars_df, cal, frequency, view, sessions, bucket_strategy=bucket_strategy,
        )
        raw_specs = inputs.get("contract_specs")
        inst_meta = {
            cid: {
                **({"product_root": pr.strip()} if isinstance(pr, str) and pr.strip() else {}),
                "instrument_kind": specs_by_cid[cid]["instrument_kind"],
            }
            for cid in contracts
            for sp in (raw_specs.get(cid) if isinstance(raw_specs, Mapping) else None,)
            for pr in (_spec_field(sp, "product_root") if sp is not None else None,)
        }
        try:
            ruleset = load_execution_rules_from_bytes(
                staged_rules_bytes, suffix=staged_rules_path.suffix, label=str(staged_rules_path)
            )
            if ruleset.carry_model.kind == "funding_rate" or ruleset.margin_model.kind == "isolated_cross_mmr" or ruleset.margin_model.liquidation_price_source == "mark_price":
                raise BacktestBackendError(
                    "nautilus backend does not natively support funding_rate or mark-price/isolated_cross_mmr liquidation; "
                    "route perpetual funding/isolated-MMR strategies to 'crypto_perp_native'"
                )
            if ruleset.fill_model.kind not in ("bar_open", "l2_orderbook"):
                raise BacktestBackendError(
                    f"nautilus backend does not support fill_model.kind={ruleset.fill_model.kind!r}; expected 'bar_open' or 'l2_orderbook'"
                )
            if ruleset.fill_model.kind == "l2_orderbook" and "orderbook_l2" not in aux_tables:
                raise BacktestBackendError("fill_model.kind='l2_orderbook' requires orderbook_l2 auxiliary snapshot table")
            rt = build_rule_tables(
                contracts,
                rules_bars,
                inputs["slot"],
                rules=ruleset,
                initial_prev_close=init_prev_map,
                bucket_strategy=bucket_strategy,
                instrument_metadata=inst_meta or None,
            )
        except ExecutionRulesError as exc:
            raise BacktestBackendError(f"Failed to build execution rule tables: {exc}") from exc

        fees_rows = rt.fees.to_pylist()
        fcols = set(rt.fees.column_names)
        for row in fees_rows:
            cid = str(row["contract_id"])
            sp = specs_by_cid[cid]
            for col, key, tol in (("point_value", "multiplier", 0.0), ("qty_step", "qty_step", 1e-12),
                                  ("min_qty", "min_qty", 1e-12), ("min_notional", "min_notional", 1e-12)):
                if col in fcols:
                    v = row.get(col)
                    if v is None or not math.isfinite(float(v)) or abs(float(v) - sp[key]) > tol:
                        raise BacktestBackendError(f"fees.parquet {col} ({v!r}) != {key} ({sp[key]!r}) for {cid!r}")
            if "lot_size" in fcols and sp["lot_size"] is not None:
                ls = row.get("lot_size")
                if ls is None or isinstance(ls, bool) or int(ls) != sp["lot_size"]:
                    raise BacktestBackendError(f"fees.parquet lot_size ({ls!r}) != contract_specs lot_size ({sp['lot_size']!r}) for {cid!r}")
        tick_by_cid = {str(r["contract_id"]): float(r["tick_size"]) for r in fees_rows}

        limits_tbl = rt.price_limits
        if snap_ts_by_sess and limits_tbl.num_rows > 0:
            ldf = limits_tbl.to_pandas()
            ldf["timestamp_utc"] = [
                snap_ts_by_sess.get((str(c), str(s)), t)
                for c, s, t in zip(ldf["contract_id"], ldf["session_id"], ldf["timestamp_utc"])
            ]
            limits_tbl = pa.Table.from_pandas(ldf, schema=limits_tbl.schema, preserve_index=False)
        rule_files = {
            "fees.parquet": rt.fees,
            "margin_rates.parquet": rt.margin_rates,
            "price_limits.parquet": limits_tbl,
            "trading_sessions.parquet": rt.trading_sessions,
        }
        for fname, tbl in rule_files.items():
            _atomic_write(rules_dir / fname, job_resolved, fname, lambda p, t=tbl: pq.write_table(t, p))
        meta = dict(
            rules_sha256=rules_file_sha,
            limit_reference=rt.limit_reference,
            price_limits_enabled=bool(ruleset.price_limit_model.enabled),
            calendar_hash=rt.calendar_hash,
        )
        _write_json_atomic(meta, rules_dir / "rules_meta.json", job_resolved, "rules_meta.json", protected=protected_paths, expected_under_id=expected_job_dir_id)
        schema_dir = _checked_job_subdir(job_dir / "record_schema", job_resolved, "record_schema")
        for tname, schema in TABLE_SCHEMAS.items():
            empty = pa.Table.from_pydict({f.name: [] for f in schema}, schema=schema)
            _atomic_write(
                schema_dir / f"{tname}.parquet",
                job_resolved,
                f"record_schema/{tname}",
                lambda p, t=empty: pq.write_table(t, p),
            )
        contracts_payload = [
            {
                "contract_id": c, "multiplier": sp["multiplier"], "expiry_date": sp["expiry_date"],
                "tick_size": tick_by_cid[c], "lot_size": sp["lot_size"], "qty_step": sp["qty_step"],
                "min_qty": sp["min_qty"], "min_notional": sp["min_notional"], "size_precision": sp["size_precision"],
                "instrument_kind": sp["instrument_kind"], "pnl_model": sp["pnl_model"],
                "venue": sp["venue"], "settlement_currency": sp["settlement_currency"],
                **({k: sp[k] for k in ("asset_class", "delisting_date") if sp[k]}),
            }
            for c in contracts for sp in (specs_by_cid[c],)
        ]
        strategy_fields: dict[str, Any] = {}
        strat_ref = inputs.get("strategy_ref") if inputs.get("strategy_ref") is not None else inner.get("strategy_ref")
        strat_params = inputs.get("strategy_params")
        if strat_ref is not None or strat_params is not None or inner.get("strategy_source_sha256") is not None:
            if strat_ref is None:
                raise BacktestBackendError("strategy_params / strategy_source_sha256 requires strategy_ref")
            strategy_fields = _stage_native_strategy(
                strat_ref,
                strat_params,
                job_dir / "strategy",
                job_resolved,
                inner.get("strategy_source_sha256"),
                inner.get("strategy_params_sha256"),
            )
        spec_out = {**dict(run_spec)}
        spec_out.update(
            job_protocol_version=2,
            signal_file=f"signal_pack/{sig_filename}",
            signal_file_sha256=sig_sha,
            snapshot_dir="snapshot",
            snapshot_manifest_file=f"snapshot/{MANIFEST_FILENAME}",
            aux_tables=aux_tables,
            rules_dir="rules",
            rules_sha256=rules_file_sha,
            record_schema_dir="record_schema",
            frequency=frequency,
            lot_rounding=lot_rounding,
            leverage=leverage,
            target_weight_basis=target_weight_basis,
            slippage_rate=slippage_rate,
            insufficient_margin_policy=insufficient_margin_policy,
            liquidation_policy=liquidation_policy,
            missing_execution_bar_policy=missing_execution_bar_policy,
            roll_close_fallback_policy=roll_close_fallback_policy,
            calendar_hash=cal_hash,
            calendar_id=getattr(cal, "calendar_id", None),
            calendar_timezone=cal_tz,
            settlement_currency=settlement_currency,
            venues=venues,
            **({"venue_capitals": venue_capitals} if venue_capitals is not None else {}),
            price_limits_enabled=bool(ruleset.price_limit_model.enabled),
            carry_model_kind=ruleset.carry_model.kind,
            margin_model_kind=ruleset.margin_model.kind,
            liquidation_price_source=ruleset.margin_model.liquidation_price_source,
            fill_model_kind=ruleset.fill_model.kind,
            periods_per_year=float(calendar_annual_sessions(cal)),
            view=view,
            sessions=sessions,
            valid_bar_starts=valid_bar_starts,
            contracts=contracts_payload,
            spread_groups=_extract_spread_groups(sig_df),
            backend_config_sha256=_canonical_sha256(inner),
            **strategy_fields,
        )
        _write_json_atomic(spec_out, job_dir / "run_spec.json", job_resolved, "run_spec.json", protected=protected_paths, expected_under_id=expected_job_dir_id)
