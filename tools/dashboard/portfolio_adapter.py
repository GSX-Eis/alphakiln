"""Strictly read-only Factor Synthesis and VectorBT/local backtest adapter."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
import json
import math
import re
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote

import numpy as np
import pandas as pd
import pandas_market_calendars as pmc

from utils.contracts.bar_contracts import sha256_file
from utils.contracts.execution_result import RATIO_KEYS, ratio_status
from utils.contracts.execution_record import (
    ExecutionRecordError, IMPORT_VERDICT_FILENAME, RECORD_METADATA_FILENAME, RETIRED_SCHEMA_VERSIONS,
    SCHEMA_VERSION as _EXEC_RECORD_SCHEMA, read_execution_record,
)
from utils.session_calendar import BINANCE_UTC, UTC_24X7
from utils.time_axis import Frequency

from . import analytics as da

_CALENDARS_24X7 = frozenset({"24/7", "24X7", UTC_24X7, BINANCE_UTC})
_CALENDARS_252 = frozenset({"XNYS", "NYSE", "XNAS", "NASDAQ", "XSHG", "LOCAL_A_SHARE_XSHG_CROSSCHECKED"})
_STANDARD_CALENDAR_ALIASES = _CALENDARS_24X7 | _CALENDARS_252 | frozenset({
    "NQ", "ES", "CME", "CME_EQUITY", "CMEGLOBEX_EQUITY", "CME GLOBEX EQUITY",
    "CN_FUTURES", "XSHE", "SHFE", "DCE", "CZCE", "CFFEX", "INE", "GFEX",
    "HKEX", "XHKG", "XLON", "XTKS",
})
_STANDARD_DAILY_CONSTANTS = (252.0, 365.0, 365.25, 366.0)


@lru_cache(maxsize=1)
def _known_standard_calendars() -> frozenset[str]:
    return _STANDARD_CALENDAR_ALIASES | frozenset(str(n).strip().upper() for n in pmc.get_calendar_names())

_SYNTH_MARKERS = frozenset({"summary.json", "result.json", "manifest.json", "strategy_bundle_manifest.json", "strategy_bundle", "strategy_bundles", "scores.csv"})
_BT_FILES = ("backtest/returns.csv", "returns.csv", "equity_curve.csv")
_EXEC_RECORD_FILES = ("execution_record/record.json", "record.json")
_METHOD_LABELS = {"weighted_sum": "Weighted Sum", "lasso": "LASSO", "elasticnet": "ElasticNet", "size_conditional_elasticnet": "ElasticNet", "lightgbm": "LightGBM", "ridge": "Ridge", "pca": "PCA"}
_NON_FACTOR_COLS = frozenset({"", "date", "timestamp", "dt", "train_end", "validation_start", "window", "unnamed: 0"})
_WEIGHT_COLS = frozenset({"weight", "actual_weight", "target_weight", "decision_target_weight"})
_SHARED_PARENT_CONTEXT_KEYS = frozenset({"correlation_constraints", "preselection", "execution_profile", "frequency", "calendar_id", "periods_per_year", "bars_per_year", "cost_model", "cost_bps", "commission_rate", "slippage"})
_RUN_ERRORS = (OSError, LookupError, ValueError, TypeError, AttributeError, OverflowError)
_ABS_TS_RE = re.compile(r"^\d{4}(?:-\d{2}-\d{2}|/\d{2}/\d{2}|\d{4})(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$", re.IGNORECASE)
_EMPTY_POS = {"available": False, "degraded_reason": "positions.csv not found; turnover and holding concentration unavailable", "turnover_basis": None, "timestamps": [], "turnover": [], "holding_count": [], "hhi": [], "top1_weight": []}


def _validate_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not run_id.strip() or run_id != run_id.strip():
        raise PermissionError("Invalid run_id")
    for c in (run_id, unquote(run_id), unquote(unquote(run_id))):
        if not c or "\x00" in c or "\\" in c or "/" in c or c in (".", ".."):
            raise PermissionError(f"Path traversal forbidden in run_id: {run_id!r}")
    return run_id

def _mapping(value: Any) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _reported_ratio(key: str, primary: Mapping, *sources: Mapping, trial: Mapping | None = None) -> tuple[float | None, Mapping | None]:
    trial = trial or {}
    detail = _mapping(_mapping(trial.get("metric_status")).get(key))
    if (primary.get(key) == 0 and key not in _mapping(primary.get("metric_status")) and detail
            and (trial.get(key) == 0 if detail.get("status") == "valid" else trial.get(key) is None)):
        primary = trial
    for source in (primary, trial, *sources):
        if key in _mapping(source.get("metric_status")):
            status = ratio_status(source, key)
            return (_first_finite(source.get(key)) if status.get("status") == "valid" else None), status
        value = _first_finite(source.get(key), source.get(key.removesuffix("_ratio")))
        if value == 0:
            return None, ratio_status({key: value}, key)
        if value is not None:
            return value, None
    return None, None


def _items(value: Any) -> list:
    return value if isinstance(value, list) else []


def _run_id(root: Path, run_dir: Path, dir_id: str, meta: Mapping) -> str:
    if root == run_dir:
        try:
            rid = _validate_run_id(meta.get("run_id"))
            if re.fullmatch(r"[A-Za-z0-9_.-]+", rid):
                return rid
        except PermissionError:
            pass
    return dir_id


def _resolve_root(raw_dir: str | Path | None) -> Path | None:
    try:
        return Path(raw_dir).expanduser().resolve() if raw_dir is not None and str(raw_dir).strip() else None
    except (OSError, RuntimeError):
        return None

def _resolve_contained(root: Path, candidate: Path) -> Path:
    try:
        resolved = candidate.resolve()
    except (OSError, RuntimeError) as exc:
        raise PermissionError(f"Unresolvable path: {candidate.name!r}") from exc
    if not resolved.is_relative_to(root) or resolved == root:
        raise PermissionError(f"Path escapes mounted root: {candidate.name!r}")
    return resolved

def _read_safe(root: Path, path: Path, *, kind: str) -> Any:
    if not (path.exists() or path.is_symlink()):
        return None
    resolved = _resolve_contained(root, path)
    try:
        if not resolved.is_file():
            return None
        return json.loads(resolved.read_text(encoding="utf-8"), parse_constant=lambda _: math.nan) if kind == "json" else pd.read_csv(resolved)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return None

def _is_safe_dir(root: Path, path: Path) -> bool:
    try:
        return (r := path.resolve()).is_relative_to(root) and r.is_dir()
    except (OSError, RuntimeError):
        return False

def _iter_safe_subdirs(parent: Path, root: Path) -> list[Path]:
    if not _is_safe_dir(root, parent):
        return []
    try:
        return [c for c in sorted(parent.iterdir(), key=lambda p: p.name) if not c.name.startswith(".") and _is_safe_dir(root, c)]
    except OSError:
        return []

def _safe_exists(root: Path, path: Path) -> bool:
    try:
        return (path.exists() or path.is_symlink()) and path.resolve().is_relative_to(root) and path.exists()
    except (OSError, RuntimeError):
        return False


def _find_execution_record_dir(root: Path, run_dir: Path) -> Path | None:
    for rel in ("execution_record", "."):
        cand = run_dir if rel == "." else run_dir / rel
        if cand != root and cand.is_symlink():
            continue
        rec_json = cand / "record.json"
        if rec_json.is_symlink() or not _safe_exists(root, rec_json):
            continue
        obj = _read_safe(root, rec_json, kind="json")
        if isinstance(obj, Mapping) and (
            obj.get("schema_version") == _EXEC_RECORD_SCHEMA
            or obj.get("schema_version") in RETIRED_SCHEMA_VERSIONS
        ):
            return cand.resolve()
    return None


def _has_markers(d: Path, root: Path, *, mode: str) -> bool:
    if not _is_safe_dir(root, d):
        return False
    if mode == "backtest":
        return (
            any(_safe_exists(root, d / rel) for rel in _BT_FILES)
            or _safe_exists(root, d / "strategy_bundle" / "backtest" / "returns.csv")
            or _find_execution_record_dir(root, d) is not None
        )
    if any(_safe_exists(root, d / m) for m in _SYNTH_MARKERS):
        return True
    try:
        if any(d.glob("lasso_weights_*.csv")) or any(d.glob("lasso_model_bundle_*.json")):
            return True
    except OSError:
        return False
    return any(_safe_exists(root, p / "result.json") for p in _iter_safe_subdirs(d / "attempts", root))


def _discover_runs(root: Path | None, *, mode: str, max_depth: int = 4) -> list[tuple[str, Path]]:
    if root is None or not root.is_dir():
        return []
    out, seen_ids = [], set()

    def _walk(cur: Path, depth: int) -> None:
        if not _is_safe_dir(root, cur):
            return
        if mode == "backtest" and (
            any(_safe_exists(root, cur / r) for r in _BT_FILES)
            or (not _is_safe_dir(root, cur / "strategy_bundles") and _safe_exists(root, cur / "strategy_bundle" / "backtest" / "returns.csv"))
            or _find_execution_record_dir(root, cur) is not None
        ):
            cand_dirs = [cur]
        elif mode == "synthesis" and _is_safe_dir(root, bd := cur / "strategy_bundles") and (subs := [s for s in _iter_safe_subdirs(bd, root) if _has_markers(s, root, mode="synthesis")]):
            cand_dirs = subs
        elif mode == "synthesis" and _has_markers(cur, root, mode="synthesis"):
            cand_dirs = [cur]
        else:
            if depth < max_depth:
                for child in _iter_safe_subdirs(cur, root):
                    _walk(child, depth + 1)
            return
        for d in cand_dirs:
            base = root.name if d == root else ("__".join(p for p in d.relative_to(root).parts if p != "strategy_bundles") or d.name)
            rid, idx = base, 2
            while rid in seen_ids:
                rid, idx = f"{base}_{idx}", idx + 1
            seen_ids.add(rid)
            out.append((rid, d))

    _walk(root, 0)
    return out


def _normalize_method(raw: Any) -> tuple[str, str]:
    key = str(raw or "").strip().lower()
    return (key, _METHOD_LABELS.get(key, str(raw).strip())) if key else ("unknown", "Unknown")

def _first_finite(*vals: Any) -> float | None:
    return next((f for v in vals if (f := da._finite_float(v)) is not None), None)

def _parse_numeric_map(raw: Any) -> dict[str, float]:
    return {str(k): val for k, v in raw.items() if (val := da._finite_float(v)) is not None} if isinstance(raw, Mapping) else {}


def _safe_rel_path(root: Path, base_dir: Path, rel_path: Any) -> Path | None:
    if not isinstance(rel_path, str) or not rel_path.strip() or "\x00" in rel_path or "\\" in rel_path:
        return None
    pure = PurePosixPath(rel_path.strip())
    if pure.is_absolute() or ".." in pure.parts:
        return None
    cand = base_dir / pure.as_posix()
    try:
        if not (cand.exists() or cand.is_symlink()):
            return None
        res = cand.resolve()
        return res if res.is_relative_to(base_dir.resolve()) and res.is_relative_to(root) and res.is_file() else None
    except (OSError, RuntimeError):
        return None


def _verify_manifest_provenance(root: Path, run_dir: Path) -> dict[str, Any]:
    sb_dir = run_dir / "strategy_bundle"
    mpath = bdir = raw = None
    for mp, bd in ((sb_dir / "manifest.json", sb_dir), (run_dir / "manifest.json", run_dir),
                   (run_dir / "strategy_bundle_manifest.json", sb_dir if _is_safe_dir(root, sb_dir) else run_dir)):
        if isinstance((obj := _read_safe(root, mp, kind="json")), Mapping):
            mpath, bdir, raw = mp, bd, dict(obj)
            break
    if raw is None or mpath is None or bdir is None:
        return {"bundle_sha256": None, "schema_version": None, "manifest_path": None, "verification_status": "unavailable", "bundle_hash_valid": None, "artifacts": []}
    specs = [(f"{it.get('artifact_type', 'model')}[{i}]", it.get("path"), it.get("sha256")) for i, it in enumerate(_items(raw.get("model_artifacts"))) if isinstance(it, Mapping)]
    specs.extend((k, e.get("path"), e.get("sha256")) for k in ("backtest_returns", "backtest_nav") if isinstance((e := raw.get(k)), Mapping))
    if "execution_result_ref" in raw:
        specs.append(("execution_result", raw.get("execution_result_ref"), raw.get("execution_result_sha256")))
    if isinstance((ra := raw.get("artifacts")), Sequence) and not isinstance(ra, (str, bytes)):
        specs.extend((str(it.get("name") or it.get("artifact_type") or f"artifact_{i}"), it.get("path"), it.get("sha256")) for i, it in enumerate(ra) if isinstance(it, Mapping))
    elif isinstance(ra, Mapping):
        specs.extend((str(k), it.get("path"), it.get("sha256")) for k, it in ra.items() if isinstance(it, Mapping))
    artifacts = []
    for name, rel_p, exp_raw in specs:
        exp = str(exp_raw).strip() if isinstance(exp_raw, str) and exp_raw.strip() else None
        try:
            act = sha256_file(res) if (res := _safe_rel_path(root, bdir, rel_p)) is not None else None
        except OSError:
            act = None
        artifacts.append({"name": name, "path": str(rel_p) if rel_p is not None else None, "expected_sha256": exp, "actual_sha256": act,
                          "status": "missing" if act is None else ("unverified" if exp is None else ("verified" if act == exp else "mismatch"))})
    bh = raw.get("bundle_hash") if isinstance(raw.get("bundle_hash"), str) else None
    hv = None
    sts = {a["status"] for a in artifacts}
    v_st = "mismatch" if "mismatch" in sts else ("missing" if "missing" in sts else ("partial" if "unverified" in sts else ("artifact_only" if artifacts else "unavailable")))
    if raw.get("schema_version") == "strategy_bundle.v1":
        from factor_synthesis.strategy_bundle import StrategyBundleError, compute_bundle_hash, verify_strategy_bundle
        try:
            hv = bh is not None and compute_bundle_hash(raw) == bh
            if mpath.resolve() != (bdir / "manifest.json").resolve():
                raise ValueError("Noncanonical manifest path")
            verify_strategy_bundle(bdir)
        except StrategyBundleError:
            v_st = "missing" if "missing" in sts else "mismatch"
        except _RUN_ERRORS:
            v_st = "mismatch"
        else:
            v_st = "verified"

    return {"bundle_sha256": bh, "schema_version": raw.get("schema_version"),
            "manifest_path": str(mpath.relative_to(root)) if mpath.resolve().is_relative_to(root) else mpath.name,
            "verification_status": v_st, "bundle_hash_valid": hv, "artifacts": artifacts, "raw_manifest": raw, "bundle_dir": bdir}

def _iter_own_metadata(root: Path, run_dir: Path) -> list[Mapping[str, Any]]:
    dirs = list(attempts[-1:]) if (attempts := _iter_safe_subdirs(run_dir / "attempts", root)) else []
    return [obj for d in (*dirs, run_dir) for fn in ("result.json", "summary.json")
            if isinstance((obj := _read_safe(root, d / fn, kind="json")), Mapping)]


def _load_run_metadata(root: Path, run_dir: Path) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    if run_dir.parent.name == "strategy_bundles" and _is_safe_dir(root, run_dir.parent.parent):
        for fn in ("result.json", "summary.json"):
            if isinstance((obj := _read_safe(root, run_dir.parent.parent / fn, kind="json")), Mapping):
                merged.update({k: v for k, v in obj.items() if k in _SHARED_PARENT_CONTEXT_KEYS})
    for obj in _iter_own_metadata(root, run_dir):
        merged.update(obj)
    return merged


def _trial_backtest(root: Path, run_dir: Path, meta: Mapping, manifest: Mapping | None) -> Mapping:
    trial_id = _mapping(_mapping(manifest).get("rebalance_config")).get("trial_id") if manifest is not None else meta.get("trial_id")
    if manifest is not None and not trial_id:
        return {}
    sources = [meta]
    if trial_id and run_dir.parent.name == "strategy_bundles" and _is_safe_dir(root, run_dir.parent.parent):
        sources.extend(reversed(_iter_own_metadata(root, run_dir.parent.parent)))
    for source in sources:
        metrics = _mapping(source.get("metrics"))
        rows = _items(metrics.get("backtest_runs")) or [metrics.get("backtest_summary")]
        if not trial_id and len(rows) != 1:
            continue
        matches = [row for row in rows if isinstance(row, Mapping) and row.get("trial_id")
                   and (not trial_id or row["trial_id"] == trial_id)]
        if len(matches) == 1:
            return matches[0]
    return {}


def _extract_weights_map(root: Path, run_dir: Path, meta: Mapping[str, Any], bdir: Path, raw_manifest: Mapping[str, Any] | None) -> tuple[dict[str, float], str | None, Path | None]:
    _csv = lambda df: ({str(c): v for c in df.columns if str(c).strip().lower() not in _NON_FACTOR_COLS and (v := da._finite_float(df.iloc[-1][c])) is not None} if df is not None and not df.empty else {})
    _bnd = lambda obj: next((p for k in ("weights", "blend_weights") if isinstance(obj, Mapping) and isinstance(ms := _mapping(obj.get("index")).get("models"), list) and ms and isinstance(ms[-1], Mapping) and (p := _parse_numeric_map(ms[-1].get(k)))), {})
    if isinstance(raw_manifest, Mapping):
        for it in _items(raw_manifest.get("model_artifacts")):
            if isinstance(it, Mapping) and (res := _safe_rel_path(root, bdir, rel := it.get("path"))) is not None:
                at = str(it.get("artifact_type") or "")
                if (at == "model_weights" or res.suffix.lower() == ".csv") and (p := _csv(_read_safe(root, res, kind="csv"))):
                    return p, str(rel), res
                if (at == "model_bundle" or res.suffix.lower() == ".json") and (p := _bnd(_read_safe(root, res, kind="json"))):
                    return p, str(rel), res
    metrics = meta.get("metrics") if isinstance(meta.get("metrics"), Mapping) else {}
    for sn, cont in (("summary", meta), ("metrics", metrics)):
        for k in ("weights", "model_weights", "factor_weights", "blend_weights"):
            if p := _parse_numeric_map(cont.get(k)):
                return p, f"{sn}.{k}", None
    for sdir in (run_dir, bdir, bdir / "models", run_dir / "models"):
        if _is_safe_dir(root, sdir):
            try:
                for bp in sorted(sdir.glob("*model_bundle*.json")):
                    if p := _bnd(_read_safe(root, bp, kind="json")):
                        return p, bp.name, bp.resolve()
                for wc in sorted(sdir.glob("lasso_weights_*.csv")):
                    if p := _csv(_read_safe(root, wc, kind="csv")):
                        return p, wc.name, wc.resolve()
            except OSError:
                continue
    if (sdf := _read_safe(root, run_dir / "scores.csv", kind="csv")) is not None and not sdf.empty:
        cl = {str(c).strip().lower(): str(c) for c in sdf.columns}
        fc, wc = next((cl[k] for k in ("factor", "factor_id", "feature", "name") if k in cl), None), next((cl[k] for k in ("weight", "score", "importance", "coef") if k in cl), None)
        if fc and wc and (p := {fn: v for _, r in sdf.iterrows() if (fn := str(r[fc]).strip()) and (v := da._finite_float(r[wc])) is not None}):
            return p, "scores.csv", (run_dir / "scores.csv").resolve()
    return {}, None, None


def _candidate_ic(root: Path, run_dir: Path, bdir: Path, manifest: Mapping, meta: Mapping) -> Mapping:
    config = _mapping(manifest.get("rebalance_config"))
    name = config.get("synthesis_name") or meta.get("synthesis_name")
    trial = config.get("trial_id") or manifest.get("trial_id") or meta.get("trial_id")
    sources = []
    ref = _safe_rel_path(root, bdir, manifest.get("execution_result_ref"))
    if ref is not None:
        sources.append(_mapping(_read_safe(root, ref, kind="json")))
    has_ic = lambda src: "ic_summaries" in _mapping(src.get("metrics")) or "ic_summaries" in src
    if (own_ic := next((obj for obj in reversed(_iter_own_metadata(root, run_dir)) if has_ic(obj)), None)) is not None:
        sources.append(own_ic)
    sources.append(manifest)
    if run_dir.parent.name == "strategy_bundles" and _is_safe_dir(root, run_dir.parent.parent):
        sources.extend(_mapping(_read_safe(root, run_dir.parent.parent / fn, kind="json"))
                       for fn in ("result.json", "summary.json"))
    for source in sources:
        rows = _items(_mapping(source.get("metrics")).get("ic_summaries")) or _items(source.get("ic_summaries"))
        matches = [r for r in rows if isinstance(r, Mapping)
                   and ((name is not None and r.get("synthesis_name") == name)
                        or (trial is not None and r.get("trial_id") == trial))
                   and (not name or not r.get("synthesis_name") or r["synthesis_name"] == name)
                   and (not trial or not r.get("trial_id") or r["trial_id"] == trial)]
        exact_trial = [r for r in matches if trial is not None and r.get("trial_id") == trial]
        matches = exact_trial or matches
        if len(matches) == 1:
            return matches[0]
    # Direct run-level metrics apply only when no ic_summaries exist and not a multi-candidate sub-bundle.
    if (run_dir == root or run_dir.parent.name != "strategy_bundles") and not any(has_ic(source) for source in sources):
        return {"overall_ic": _first_finite(meta.get("overall_ic"), _mapping(meta.get("metrics")).get("overall_ic")),
                "overall_ir": _first_finite(meta.get("overall_ir"), _mapping(meta.get("metrics")).get("overall_ir"))}
    return {}


def _check_display_source(prov: dict, root: Path, bdir: Path, source: Path | None, names: set[str]) -> None:
    if prov["verification_status"] == "verified" and not any(
        source is not None and a["name"] in names and _safe_rel_path(root, bdir, a["path"]) == source
        for a in prov["artifacts"]
    ):
        prov["verification_status"] = "partial"


def _parse_synthesis_run(root: Path, dir_id: str, run_dir: Path) -> dict[str, Any]:
    meta, prov = _load_run_metadata(root, run_dir), _verify_manifest_provenance(root, run_dir)
    raw_manifest, bdir = prov.pop("raw_manifest", None), prov.pop("bundle_dir", run_dir)
    run_id = _run_id(root, run_dir, dir_id, meta)
    own_m = next((om.get(k) for fn in ("result.json", "summary.json") if isinstance((om := _read_safe(root, run_dir / fn, kind="json")), Mapping) for k in ("synthesis_method", "method", "model_type") if om.get(k)), None)
    raw_m = own_m or (raw_manifest.get("synthesis_method") if isinstance(raw_manifest, Mapping) else None) or meta.get("synthesis_method") or meta.get("method") or meta.get("model_type") or ("lasso" if list(run_dir.glob("lasso_weights_*.csv")) else ("weighted_sum" if isinstance(meta.get("blend_weights"), Mapping) else None))
    mkey, mlabel = _normalize_method(raw_m)
    wmap, wsrc, weight_path = _extract_weights_map(root, run_dir, meta, bdir, raw_manifest)
    if wmap:
        _check_display_source(prov, root, bdir, weight_path,
                              {a["name"] for a in prov["artifacts"] if a["name"] not in {"execution_result", "backtest_returns", "backtest_nav"}})
    total_abs = sum(abs(float(v)) for v in wmap.values())
    wlist = [{"factor_id": k, "weight": float(v), "abs_weight": abs(float(v)), "share_pct": (abs(float(v)) / total_abs * 100.0) if total_abs > 0.0 else 0.0, "source": wsrc}
             for k, v in sorted(wmap.items(), key=lambda kv: (-abs(kv[1]), kv[0]))]
    shares = sorted((a / total_abs for v in wmap.values() if (a := abs(float(v))) > 0.0), reverse=True) if total_abs > 0.0 else []
    hhi = float(sum(p * p for p in shares)) if shares else None
    conc = {"hhi": hhi, "effective_n": (1.0 / hhi) if hhi else None, "top1_share": shares[0] if shares else None, "top3_share": float(sum(shares[:3])) if shares else None, "top5_share": float(sum(shares[:5])) if shares else None, "nonzero_count": len(shares), "total_count": len(wlist)}
    metrics = meta.get("metrics") if isinstance(meta.get("metrics"), Mapping) else {}
    splits = meta.get("splits") if isinstance(meta.get("splits"), Mapping) else {}
    tr = next((x for x in (meta.get("train_metrics"), metrics.get("train"), splits.get("train")) if isinstance(x, Mapping)), {})
    oos = next((x for x in (meta.get("oos_metrics"), metrics.get("oos"), splits.get("oos")) if isinstance(x, Mapping)), {})
    perf = raw_manifest.get("performance_summary") if isinstance(raw_manifest, Mapping) and isinstance(raw_manifest.get("performance_summary"), Mapping) else {}
    trial = _trial_backtest(root, run_dir, meta, raw_manifest)
    sharpe, sharpe_status = _reported_ratio("sharpe_ratio", perf, meta, metrics, trial=trial)
    ic = _candidate_ic(root, run_dir, bdir, _mapping(raw_manifest), meta)
    tr_ic, oos_ic = _first_finite(meta.get("train_ic"), metrics.get("train_ic"), tr.get("ic"), tr.get("rank_ic")), _first_finite(meta.get("oos_ic"), metrics.get("oos_ic"), oos.get("ic"), oos.get("rank_ic"))
    s_metrics = {
        "train_ic": tr_ic, "oos_ic": oos_ic, "train_icir": _first_finite(meta.get("train_icir"), metrics.get("train_icir"), tr.get("icir")),
        "oos_icir": _first_finite(meta.get("oos_icir"), metrics.get("oos_icir"), oos.get("icir")),
        "train_sharpe": _first_finite(meta.get("train_sharpe"), metrics.get("train_sharpe"), tr.get("sharpe"), tr.get("sharpe_ratio")),
        "oos_sharpe": _first_finite(meta.get("oos_sharpe"), metrics.get("oos_sharpe"), oos.get("sharpe"), oos.get("sharpe_ratio")),
        "oos_retention": _first_finite(meta.get("oos_retention"), metrics.get("oos_retention"), da.compute_oos_retention(tr_ic, oos_ic)),
        "overall_ic": _first_finite(ic.get("overall_ic")),
        "overall_ir": _first_finite(ic.get("overall_ir")),
        "annual_return": _first_finite(perf.get("annual_return"), meta.get("annual_return"), metrics.get("annual_return")),
        "sharpe_ratio": sharpe,
        **({"metric_status": {"sharpe_ratio": sharpe_status}} if sharpe_status is not None else {}),
        "max_drawdown": _first_finite(perf.get("max_drawdown"), meta.get("max_drawdown"), metrics.get("max_drawdown")),
    }
    raw_cmp = meta.get("method_comparisons") or meta.get("methods")
    cmps = [{"method": _normalize_method(it.get("method") or it.get("synthesis_method") or it.get("name"))[0],
             "label": str(it.get("label") or it.get("name") or _normalize_method(it.get("method"))[1]),
             "sharpe_ratio": _reported_ratio("sharpe_ratio", it)[0],
             **{k: _first_finite(it.get(k)) for k in ("train_ic", "oos_ic", "train_sharpe", "oos_sharpe", "overall_ic", "annual_return", "max_drawdown")}}
            for it in (raw_cmp if isinstance(raw_cmp, Sequence) and not isinstance(raw_cmp, (str, bytes)) else ()) if isinstance(it, Mapping)] or [
        {"method": mkey, "label": mlabel, **{k: s_metrics.get(k) for k in ("train_ic", "oos_ic", "train_sharpe", "oos_sharpe", "overall_ic", "sharpe_ratio", "annual_return", "max_drawdown")}}]
    cc = meta.get("correlation_constraints") if isinstance(meta.get("correlation_constraints"), Mapping) else {}
    pre = meta.get("preselection") if isinstance(meta.get("preselection"), Mapping) else {}
    return da.json_safe({
        "run_id": run_id, "display_name": str(meta.get("display_name") or meta.get("strategy_id") or (raw_manifest.get("strategy_id") if isinstance(raw_manifest, Mapping) else None) or run_id),
        "synthesis_method": mkey, "method_label": mlabel, "factor_count": len(wlist) or len(_items(_mapping(raw_manifest).get("factors"))),
        "weights": wlist, "concentration": conc, "metrics": s_metrics, "method_comparisons": cmps,
        "correlation_constraints": {"max_correlation": _first_finite(cc.get("max_correlation"), cc.get("threshold"), pre.get("max_correlation"), meta.get("max_correlation")),
                                    "strategy": cc.get("strategy") or pre.get("strategy"), "candidate_factor_count": cc.get("candidate_factor_count") or pre.get("candidate_count"),
                                    "selected_factor_count": cc.get("selected_factor_count") or pre.get("selected_count"),
                                    "dropped_factors": _items(cc.get("dropped_factors")) or _items(pre.get("dropped_factors")), "note": cc.get("note") or pre.get("note")},
        "bundle_sha256": prov["bundle_sha256"], "verification_status": prov["verification_status"], "provenance": {**prov, "raw_metadata": meta},
    })


def _observed_series_frequency(
    parsed_ts: pd.DatetimeIndex, session_dates: Sequence[str] | None = None,
) -> tuple[str, float | None]:
    """Classify observed return-series granularity without guessing missing bar frequencies."""
    n = len(parsed_ts)
    if n == 0:
        return "empty", None
    if n == 1:
        return "single", None
    diffs_sec = np.diff(parsed_ts.asi8) / 1e9
    min_step_sec = float(np.min(diffs_sec))
    has_same_day_dups = (
        len(set(session_dates)) < len(session_dates)
        if session_dates is not None
        else bool(parsed_ts.normalize().duplicated().any())
    )
    if has_same_day_dups or min_step_sec < 18 * 3600:
        return "intraday", min_step_sec
    return "daily", min_step_sec


def _parse_declared_frequency(raw_freq: str) -> tuple[str | None, int | None]:
    freq = raw_freq.strip().lower()
    if freq in ("1d", "d", "daily"):
        return "daily", None
    if freq in ("1w", "w", "weekly"):
        return "weekly", None
    parsed = Frequency.parse(freq)
    if parsed.kind == "intraday" and parsed.minutes is not None:
        return "intraday", int(parsed.minutes)
    return None, None


def _resolve_periods_per_year(
    meta: Mapping[str, Any],
    raw_manifest: Mapping[str, Any] | None,
    *extra_sources: Mapping[str, Any] | None,
    parsed_ts: pd.DatetimeIndex | None = None,
    session_dates: Sequence[str] | None = None,
    is_execution_record: bool = False,
) -> tuple[float | None, str]:
    sources = tuple(_mapping(src) for src in (meta, raw_manifest, *extra_sources))
    obs_kind, min_step_sec = (
        _observed_series_frequency(parsed_ts, session_dates)
        if parsed_ts is not None
        else ("unknown", None)
    )
    calendar = ""
    freq_raw = ""
    for source in sources:
        if not calendar and (cal_val := str(source.get("calendar_id") or "").strip().upper()):
            calendar = cal_val
        if not freq_raw and (fr_val := str(source.get("frequency") or "").strip().lower()):
            freq_raw = fr_val
    freq_kind, freq_minutes = _parse_declared_frequency(freq_raw)

    derived_ppy: float | None = None
    derived_note = f"periods_per_year_unknown:{calendar or 'unknown'}:{freq_raw or 'unknown'}"
    mismatch_note: str | None = None

    if freq_kind == "weekly":
        if obs_kind == "intraday":
            mismatch_note = "frequency_mismatch:declared_weekly_on_intraday"
        else:
            derived_ppy, derived_note = 52.0, "frequency:1w"
    elif freq_kind == "daily":
        if obs_kind == "intraday":
            mismatch_note = "frequency_mismatch:declared_daily_on_intraday"
        elif calendar in _CALENDARS_24X7:
            derived_ppy, derived_note = 365.0, f"calendar:{calendar}:1d"
        elif calendar in _CALENDARS_252:
            derived_ppy, derived_note = 252.0, f"calendar:{calendar}:1d"
    elif freq_kind == "intraday" and freq_minutes is not None:
        if obs_kind == "daily":
            if is_execution_record:
                if calendar in _CALENDARS_24X7:
                    derived_ppy, derived_note = 365.0, f"calendar:{calendar}:session_daily"
                elif calendar in _CALENDARS_252:
                    derived_ppy, derived_note = 252.0, f"calendar:{calendar}:session_daily"
                else:
                    derived_ppy, derived_note = 252.0, "execution_record:session_daily"
            else:
                mismatch_note = f"frequency_mismatch:declared_{freq_raw}_on_daily"
        elif obs_kind == "intraday" and min_step_sec is not None and min_step_sec < freq_minutes * 60 - 1e-6:
            mismatch_note = f"frequency_mismatch:observed_finer_than_{freq_raw}"
        elif calendar in _CALENDARS_24X7 and freq_minutes < 1440 and 1440 % freq_minutes == 0:
            derived_ppy, derived_note = 365.0 * (1440 // freq_minutes), f"calendar:{calendar}:{freq_raw}"
    elif is_execution_record and obs_kind in ("daily", "single"):
        if calendar in _CALENDARS_24X7:
            derived_ppy, derived_note = 365.0, f"calendar:{calendar}:session_daily"
        elif calendar in _CALENDARS_252:
            derived_ppy, derived_note = 252.0, f"calendar:{calendar}:session_daily"
        else:
            derived_ppy, derived_note = 252.0, "execution_record:session_daily"
    elif obs_kind == "intraday":
        derived_note = f"periods_per_year_unknown:{calendar or 'unknown'}:intraday"

    for source in sources:
        for key in ("periods_per_year", "bars_per_year"):
            if (exp := da._finite_float(source.get(key))) is not None and exp > 0:
                if mismatch_note is not None:
                    return None, mismatch_note
                is_sparse_custom_intraday = (
                    bool(calendar)
                    and calendar not in _known_standard_calendars()
                    and not any(math.isclose(exp, c, rel_tol=0.0, abs_tol=1e-9) for c in _STANDARD_DAILY_CONSTANTS)
                )
                if obs_kind == "intraday" and exp <= 366.0 and not is_sparse_custom_intraday:
                    return None, f"frequency_mismatch:explicit_{key}_daily_on_intraday"
                if obs_kind == "daily" and exp > 366.0:
                    return None, f"frequency_mismatch:explicit_{key}_intraday_on_daily"
                if freq_kind == "intraday" and obs_kind != "daily" and exp <= 366.0 and not is_sparse_custom_intraday:
                    return None, f"frequency_mismatch:explicit_{key}_daily_for_{freq_raw}"
                if freq_kind == "daily" and exp > 366.0:
                    return None, f"frequency_mismatch:explicit_{key}_intraday_for_{freq_raw}"
                if (
                    calendar in _CALENDARS_24X7
                    and obs_kind == "intraday"
                    and min_step_sec is not None
                    and min_step_sec < (365.0 * 86400.0) / exp - 1e-6
                ):
                    return None, f"frequency_mismatch:explicit_{key}_coarser_than_observed"
                if (
                    derived_ppy is not None
                    and derived_note != "execution_record:session_daily"
                    and not math.isclose(exp, derived_ppy, rel_tol=1e-6, abs_tol=1e-6)
                ):
                    return None, f"frequency_mismatch:explicit_{key}_conflicts_with_{derived_note}"
                return exp, f"explicit:{key}"

    if mismatch_note is not None:
        return None, mismatch_note
    return derived_ppy, derived_note


def _compute_return_kpis(returns: np.ndarray, *, periods_per_year: float | None, annualization_note: str | None = None) -> dict[str, Any]:
    returns = returns[~np.isnan(returns)]
    if (n := int(returns.size)) == 0:
        return {"n_bars": 0, "total_return": None, "annual_return": None, "annual_volatility": None, "sharpe": None, "sortino": None, "calmar": None, "max_drawdown": None, "win_rate": None, "bar_win_rate": None, "annualization_note": annualization_note, "annualization_basis": annualization_note}
    eq = np.cumprod(1.0 + returns)
    tot, mdd, bwr = float(eq[-1] - 1.0), float(np.min(eq / np.maximum(1.0, np.maximum.accumulate(eq)) - 1.0)), float(np.mean(returns > 0.0))
    if periods_per_year is None or periods_per_year <= 0.0:
        return {"n_bars": n, "total_return": tot, "annual_return": None, "annual_volatility": None, "sharpe": None, "sortino": None, "calmar": None, "max_drawdown": mdd, "win_rate": bwr, "bar_win_rate": bwr, "annualization_note": annualization_note, "annualization_basis": annualization_note}
    try:
        ann = (1.0 + tot) ** (periods_per_year / n) - 1.0 if (1.0 + tot) > 0.0 else -1.0
    except OverflowError:
        ann = None
    mr, sr, ddd = float(np.mean(returns)), (float(np.std(returns, ddof=1)) if n >= 2 else 0.0), math.sqrt(float(np.mean(np.minimum(returns, 0.0) ** 2)))
    ann_vol = sr * math.sqrt(periods_per_year) if n >= 2 else None
    return {"n_bars": n, "total_return": tot, "annual_return": ann, "annual_volatility": ann_vol, "sharpe": (mr / sr) * math.sqrt(periods_per_year) if n >= 2 and sr > 0.0 else None,
            "sortino": (mr / ddd) * math.sqrt(periods_per_year) if n >= 2 and ddd > 0.0 else None, "calmar": (ann / abs(mdd)) if ann is not None and mdd < -1e-12 else None,
            "max_drawdown": mdd, "win_rate": bwr, "bar_win_rate": bwr, "annualization_note": annualization_note, "annualization_basis": annualization_note}


def _parse_absolute_timestamps(values: pd.Series) -> pd.DatetimeIndex:
    raw = values.astype(str).str.strip()
    valid_fmt = values.notna() & raw.str.fullmatch(_ABS_TS_RE)
    ts = pd.to_datetime(raw.where(valid_fmt), utc=True, format="ISO8601", errors="coerce")
    if ts.isna().any():
        raise ValueError("Invalid or non-absolute timestamps")
    return pd.DatetimeIndex(ts)


def _compute_monthly_returns(parsed_ts: pd.DatetimeIndex, returns: np.ndarray) -> list[dict[str, Any]]:
    if len(parsed_ts) == 0 or returns.size == 0:
        return []
    valid = ~np.isnan(returns)
    if not np.any(valid):
        return []
    df = pd.DataFrame({"year": parsed_ts.year[valid].astype(int), "month": parsed_ts.month[valid].astype(int), "ret": returns[valid]})
    rows = []
    for y, yg in df.groupby("year", sort=True):
        months: list[float | None] = [None] * 12
        for m, mg in yg.groupby("month", sort=True):
            months[int(m) - 1] = float(np.prod(1.0 + mg["ret"].to_numpy(dtype=np.float64)) - 1.0)
        rows.append({"year": int(y), "months": months, "annual": float(np.prod(1.0 + yg["ret"].to_numpy(dtype=np.float64)) - 1.0)})
    return rows


def _ordered_timestamps(values: pd.Series) -> pd.DatetimeIndex:
    ts = _parse_absolute_timestamps(values)
    if ts.duplicated().any():
        raise ValueError("Duplicate timestamps")
    return ts


def _read_positions_series(root: Path, run_dir: Path, timestamps: Sequence[str], timeline: pd.DatetimeIndex) -> tuple[dict[str, Any], float | None]:
    try:
        df = _read_safe(root, run_dir / "positions.csv", kind="csv")
        if df is None or df.empty:
            raise ValueError("positions.csv missing, unreadable or empty")
        cl = {str(c).strip().lower(): str(c) for c in df.columns}
        dc = next((cl[k] for k in ("date", "timestamp", "dt") if k in cl), None)
        sc = next((cl[k] for k in ("symbol", "stock_code", "asset", "instrument", "code") if k in cl), None)
        vc = next((cl[k] for k in ("actual_weight", "weight", "target_weight", "decision_target_weight", "position", "notional", "market_value", "value") if k in cl), None)
        if dc is None or (sc and not vc):
            raise ValueError("positions.csv invalid schema")
        ts = _parse_absolute_timestamps(df[dc])
        if sc and df[sc].isna().any():
            raise ValueError("positions.csv invalid symbol")
        df[dc] = ts
        is_wt = bool(vc and vc.strip().lower() in _WEIGHT_COLS)
        if sc:
            df[vc] = pd.to_numeric(df[vc], errors="coerce")
            wide = df.pivot(index=dc, columns=sc, values=vc)
        else:
            wide = df.set_index(dc).apply(pd.to_numeric, errors="coerce")
        wide = wide.replace([np.inf, -np.inf], np.nan).sort_index()
        if wide.empty or not wide.index.is_unique or wide.isna().any().any():
            raise ValueError("positions.csv contains missing or non-finite observations")
        indices = timeline.get_indexer(pd.DatetimeIndex(wide.index))
        if np.any(indices < 0) or np.any(np.diff(indices) != 1):
            raise ValueError("positions.csv has observations outside the backtest axis or across gaps")
        reason = None if len(indices) == len(timeline) else "positions.csv covers only part of the backtest axis"
        to, cnt, hhi, top1, prev = [], [], [], [], None
        for row in wide.to_numpy(dtype=np.float64):
            abs_r = np.abs(row)
            gross = float(abs_r.sum())
            if not math.isfinite(gross):
                raise ValueError("positions.csv gross exposure is non-finite")
            nw = (row / gross) if gross > 1e-12 else np.zeros_like(row)
            sh = np.abs(nw)
            cnt.append(int(np.sum(abs_r > 1e-12)))
            hhi.append(float(np.sum(sh * sh)) if gross > 1e-12 else None)
            top1.append(float(np.max(sh)) if gross > 1e-12 else None)
            vec = row if is_wt else nw
            to.append(0.0 if prev is None else float(0.5 * np.sum(np.abs(vec - prev))))
            prev = vec
        avg_to = float(np.mean(to[1:])) if len(to) > 1 else to[0]
        if not np.isfinite(to).all() or not math.isfinite(avg_to):
            raise ValueError("positions.csv turnover is non-finite")
        return {"available": True, "degraded_reason": reason, "turnover_basis": "portfolio_weight_delta" if is_wt else "gross_normalized_notional_proxy",
                "timestamps": [timestamps[i] for i in indices], "turnover": to, "holding_count": cnt, "hhi": hhi, "top1_weight": top1}, avg_to
    except _RUN_ERRORS as exc:
        return {**_EMPTY_POS, "degraded_reason": str(exc) if type(exc) is ValueError else f"positions.csv unavailable: {type(exc).__name__}"}, None


def _parse_backtest_series(root: Path, run_dir: Path) -> tuple[list[str], pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray, list[float | None] | None, Path, bool, str]:
    cands = [run_dir / rel for rel in _BT_FILES] + [run_dir / "strategy_bundle" / "backtest" / "returns.csv"]
    src = next((p for p in cands if p.exists() or p.is_symlink()), None)
    if src is None or (df := _read_safe(root, src, kind="csv")) is None or df.empty:
        raise LookupError(f"Backtest series missing or empty in {run_dir.name!r}")
    cl = {str(c).strip().lower(): str(c) for c in df.columns}
    dc = next((cl[k] for k in ("date", "timestamp", "dt") if k in cl), None)
    if dc is None:
        raise ValueError(f"Missing timestamp column in {src.name}")
    rc = next((cl[k] for k in ("net_return", "return", "returns", "daily_return") if k in cl), None)
    ec = next((cl[k] for k in ("equity", "nav", "portfolio_value", "value") if k in cl), None)
    brc, bec = next((cl[k] for k in ("benchmark_return", "bm_return") if k in cl), None), next((cl[k] for k in ("benchmark", "benchmark_equity", "benchmark_nav") if k in cl), None)
    parsed_ts = _ordered_timestamps(df[dc])
    order = np.argsort(parsed_ts.asi8, kind="mergesort")
    df = df.iloc[order]
    parsed_ts = parsed_ts[order]
    ts = [str(v).strip() for v in df[dc].tolist()]
    if rc is not None:
        rets = pd.to_numeric(df[rc], errors="coerce").to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(rets)):
            raise ValueError(f"Non-finite return value in {src.name}")
        eq = np.cumprod(1.0 + rets)
        dd = eq / np.maximum(1.0, np.maximum.accumulate(eq)) - 1.0
        norm_basis = "unit_initial_capital; strategy returns compounded from pre-bar capital = 1"
    elif ec is not None:
        eq = pd.to_numeric(df[ec], errors="coerce").to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(eq)) or np.any(eq <= 0.0):
            raise ValueError(f"Invalid equity value in {src.name}")
        rets = np.full_like(eq, np.nan)
        if eq.size > 1:
            rets[1:] = eq[1:] / eq[:-1] - 1.0
        eq = eq / eq[0]
        if not np.isfinite(eq).all() or not np.isfinite(rets[1:]).all():
            raise ValueError(f"Non-finite normalized NAV in {src.name}")
        dd = eq / np.maximum.accumulate(eq) - 1.0
        norm_basis = "observed_first_bar_anchor; NAV first observation = 1 (no pre-anchor return fabricated)"
    else:
        raise ValueError(f"Missing returns/equity columns in {src.name}")
    bm: list[float | None] | None = None
    if brc is not None and np.any(np.isfinite(bm_r := pd.to_numeric(df[brc], errors="coerce").to_numpy(dtype=np.float64))):
        anchor = next((i for i, v in enumerate(bm_r) if np.isfinite(v)), None)
        if anchor is not None:
            rel_gap = next((i for i, v in enumerate(bm_r[anchor:]) if not np.isfinite(v)), len(bm_r) - anchor)
            bm_cum = np.cumprod(1.0 + bm_r[anchor : anchor + rel_gap])
            tail_none: list[float | None] = [None] * (len(bm_r) - anchor - rel_gap)
            if anchor == 0:
                if rc is None:
                    bm_anchor = float(bm_cum[0])
                    if math.isfinite(bm_anchor) and bm_anchor > 1e-12:
                        scaled = [float(v / bm_anchor) if math.isfinite(float(v / bm_anchor)) else None for v in bm_cum]
                        bm = scaled + tail_none
                        norm_basis = "observed_common_anchor; strategy NAV and benchmark returns aligned to 1 at first common observation (pre-anchor benchmark return excluded from display)"
                    else:
                        norm_basis = f"{norm_basis}; benchmark omitted because benchmark return anchor is non-positive"
                else:
                    bm = [float(v) for v in bm_cum] + tail_none
                    norm_basis = "unit_initial_capital; strategy and benchmark returns compounded from pre-bar capital = 1"
            else:
                anchor_eq = float(eq[anchor])
                if not (math.isfinite(anchor_eq) and anchor_eq > 1e-12):
                    norm_basis = f"{norm_basis}; benchmark omitted because strategy equity at first valid benchmark bar is non-positive"
                else:
                    bm_anchor = float(bm_cum[0])
                    if math.isfinite(bm_anchor) and bm_anchor > 1e-12:
                        scaled = [
                            val if math.isfinite(val := float(anchor_eq * (v / bm_anchor))) else None
                            for v in bm_cum
                        ]
                        bm = ([None] * anchor + scaled + tail_none) if any(v is not None for v in scaled) else None
                        norm_basis = (
                            "late_benchmark_aligned_at_first_observation; historical strategy equity prefix preserved and "
                            "benchmark returns aligned to strategy equity at first valid benchmark bar (pre-anchor benchmark return excluded from display)"
                        )
                    else:
                        norm_basis = f"{norm_basis}; benchmark omitted because benchmark return anchor is non-positive"
    elif bec is not None and np.any(np.isfinite(bm_eq := pd.to_numeric(df[bec], errors="coerce").to_numpy(dtype=np.float64))):
        anchor = next((i for i, v in enumerate(bm_eq) if np.isfinite(v) and v > 0.0), None)
        if anchor is not None:
            anchor_eq = float(eq[anchor])
            if math.isfinite(anchor_eq) and anchor_eq > 1e-12:
                if anchor == 0:
                    eq = eq / anchor_eq
                    bm_vals = [float(v / bm_eq[0]) if np.isfinite(v) and v > 0 and math.isfinite(float(v / bm_eq[0])) else None for v in bm_eq]
                    norm_basis = (
                        "observed_common_anchor; strategy and benchmark NAV normalized to 1 at first common observation"
                        if rc is None else
                        "observed_common_anchor; display equity and benchmark aligned to 1 at first common observation while KPI/drawdown/Brush/monthly retain all strategy return samples"
                    )
                else:
                    bm_vals = [float(anchor_eq * (v / bm_eq[anchor])) if np.isfinite(v) and v > 0 and math.isfinite(float(anchor_eq * (v / bm_eq[anchor]))) else None for v in bm_eq[anchor:]]
                    norm_basis = "late_benchmark_aligned_at_first_observation; historical strategy equity prefix preserved and benchmark aligned to strategy equity at first valid benchmark bar"
                bm = ([None] * anchor + bm_vals) if any(v is not None for v in bm_vals) else None
            else:
                norm_basis = f"{norm_basis}; benchmark omitted because strategy equity at first valid benchmark bar is non-positive"
    return ts, parsed_ts, rets, eq, dd, bm, src.resolve(), rc is None, norm_basis


def _positions_series_from_record(pos_df: pd.DataFrame, timestamps: Sequence[str]) -> tuple[dict[str, Any], float | None]:
    by_day: dict[str, dict[str, float]] = {}
    if not pos_df.empty:
        for s_date, inst, qty in zip(pos_df["session_date"], pos_df["instrument_id"], pos_df["qty"]):
            q = da._finite_float(qty)
            if q is not None and abs(q) > 1e-12:
                by_day.setdefault(str(s_date), {})[str(inst)] = q
    to, cnt, hhi, top1 = [], [], [], []
    prev: dict[str, float] | None = None
    for s_date in timestamps:
        cur = by_day.get(s_date, {})
        gross = float(sum(abs(v) for v in cur.values()))
        cnt.append(len(cur))
        hhi.append(float(sum((abs(v) / gross) ** 2 for v in cur.values())) if gross > 1e-12 else None)
        top1.append(float(max(abs(v) / gross for v in cur.values())) if gross > 1e-12 else None)
        nw = {k: v / gross for k, v in cur.items()} if gross > 1e-12 else {}
        to.append(0.0 if prev is None else float(0.5 * sum(abs(nw.get(k, 0.0) - prev.get(k, 0.0)) for k in set(nw) | set(prev))))
        prev = nw
    avg_to = float(np.mean(to[1:])) if len(to) > 1 else (to[0] if to else 0.0)
    return {
        "available": True, "degraded_reason": None, "turnover_basis": "gross_normalized_qty_proxy",
        "timestamps": list(timestamps), "turnover": to, "holding_count": cnt, "hhi": hhi, "top1_weight": top1,
    }, avg_to


def _parse_execution_record_run(
    root: Path, dir_id: str, run_dir: Path, rec_dir: Path, *,
    brush_start: str | None = None, brush_end: str | None = None, include_series: bool = True,
) -> dict[str, Any]:
    if not rec_dir.resolve().is_relative_to(root):
        raise PermissionError(f"Execution record escapes mounted root: {dir_id!r}")
    meta = _load_run_metadata(root, run_dir)
    record_manifest = rec_dir / RECORD_METADATA_FILENAME
    record_sha256 = None if record_manifest.is_symlink() else sha256_file(record_manifest)
    rec_meta_raw = _mapping(_read_safe(root, record_manifest, kind="json")) if not record_manifest.is_symlink() else {}
    rec = read_execution_record(rec_dir)
    status, failed_check, gate_passed = "artifact_only", None, None
    verdict_path, run_meta_path = run_dir / IMPORT_VERDICT_FILENAME, run_dir / "run_meta.json"
    run_meta = _mapping(_read_safe(root, run_meta_path, kind="json")) if not run_meta_path.is_symlink() else {}
    if not verdict_path.is_symlink() and not run_meta_path.is_symlink():
        verdict = _mapping(_read_safe(root, verdict_path, kind="json"))
        run_key = verdict.get("run_key")
        if (
            isinstance(run_key, str) and run_key and run_key == run_meta.get("run_key")
            and isinstance(verdict.get("ok"), bool)
            and record_sha256 is not None and verdict.get("record_sha256") == record_sha256
            and not record_manifest.is_symlink() and sha256_file(record_manifest) == record_sha256
        ):
            status = "verified" if verdict["ok"] else "rejected"
            if status == "verified" and isinstance(verdict.get("gate_passed"), bool):
                gate_passed = verdict["gate_passed"]
            elif status == "rejected" and isinstance(verdict.get("failed_check_id"), str):
                failed_check = verdict["failed_check_id"]
    rm = rec.metadata
    eq_df = rec.equity.to_pandas().sort_values("timestamp_utc", kind="mergesort")
    if eq_df.empty and status != "rejected":
        raise LookupError(f"Execution record equity table is empty in {run_dir.name!r}")
    sess_dates = [str(v).strip() for v in eq_df["session_date"].tolist()]
    session_ts = _parse_absolute_timestamps(eq_df["session_date"])
    raw_ts_utc = pd.DatetimeIndex(pd.to_datetime(eq_df["timestamp_utc"], utc=True))
    obs_kind, _ = _observed_series_frequency(raw_ts_utc, sess_dates)
    is_daily = obs_kind != "intraday"
    if is_daily:
        ts = sess_dates
        parsed_ts = session_ts
    else:
        parsed_ts = raw_ts_utc
        if parsed_ts.duplicated().any():
            raise ValueError("Duplicate timestamps in execution record equity table")
        ts = [t.isoformat() for t in parsed_ts]
    eq = eq_df["equity"].to_numpy(dtype=np.float64)
    pnl = eq_df["pnl"].to_numpy(dtype=np.float64)
    init_cap = float(eq[0] - pnl[0]) if eq.size else None
    if init_cap is None:
        rets = dd = eq
        norm_basis = None
    elif math.isfinite(init_cap) and init_cap > 0.0:
        prev_eq = np.empty_like(eq)
        prev_eq[0], prev_eq[1:] = init_cap, eq[:-1]
        valid = np.isfinite(prev_eq) & (prev_eq > 0.0)
        rets = np.where(valid, pnl / np.where(valid, prev_eq, 1.0), np.nan)
        dd = eq / np.maximum(init_cap, np.maximum.accumulate(eq)) - 1.0
        norm_basis = "execution_record_raw_equity; drawdown anchored at initial_capital = equity[0] - pnl[0]"
    else:
        rets = np.full_like(eq, np.nan)
        if eq.size > 1:
            valid = eq[:-1] > 0.0
            rets[1:] = np.where(valid, eq[1:] / np.where(valid, eq[:-1], 1.0) - 1.0, np.nan)
        peaks = np.maximum.accumulate(eq)
        dd = np.where(peaks > 0.0, eq / np.where(peaks > 0.0, peaks, 1.0) - 1.0, 0.0)
        norm_basis = "execution_record_raw_equity; non-positive initial capital fallback"
    ppy, ann_note = _resolve_periods_per_year(
        run_meta, rec_meta_raw, meta, parsed_ts=raw_ts_utc, session_dates=sess_dates, is_execution_record=True,
    )
    comp = _compute_return_kpis(rets, periods_per_year=ppy, annualization_note=ann_note)
    if sess_dates:
        pos_series, avg_to = _positions_series_from_record(rec.daily_positions.to_pandas(), list(dict.fromkeys(sess_dates)))
    else:
        pos_series, avg_to = {**_EMPTY_POS, "degraded_reason": "Execution record equity table is empty"}, None
    run_id = _run_id(root, run_dir, dir_id, meta)
    backend = rm.backend_id.value
    rec_rel = str((rec_dir / "record.json").resolve().relative_to(root)) if rec_dir.resolve() != root else "record.json"
    prov = {
        "bundle_sha256": rm.bundle_hash, "schema_version": rm.schema_version, "manifest_path": rec_rel,
        "verification_status": status, "bundle_hash_valid": None, "artifacts": [],
    }
    base = {
        "run_id": run_id, "display_name": str(meta.get("display_name") or meta.get("strategy_id") or run_id),
        "backend": backend, "backend_version": rm.backend_version,
        "start_date": ts[0] if ts else None, "end_date": ts[-1] if ts else None,
        "has_benchmark": False, "normalization_basis": norm_basis,
        "kpis": {**comp, "win_rate": comp["bar_win_rate"], "win_rate_basis": "bar_return_positive_ratio",
                 "turnover": None, "avg_bar_turnover": avg_to, "turnover_basis": pos_series["turnover_basis"],
                 "cost_model": "execution_record", "cost_bps": None, "trade_count": int(rec.fills.num_rows)},
        "bundle_sha256": rm.bundle_hash, "verification_status": status,
        "failed_check_id": failed_check, "gate_passed": gate_passed,
    }
    if not include_series:
        return da.json_safe(base)
    bs = _parse_absolute_timestamps(pd.Series([brush_start]))[0] if brush_start else None
    be = _parse_absolute_timestamps(pd.Series([brush_end]))[0] if brush_end else None
    sel = [i for i, t in enumerate(parsed_ts) if (bs is None or t >= bs) and (be is None or t <= be)]
    sub = _compute_return_kpis(rets[sel] if sel else np.empty(0, dtype=np.float64), periods_per_year=ppy, annualization_note=ann_note)
    return da.json_safe({
        **base, "series": {"timestamps": ts, "equity": [float(v) for v in eq], "benchmark": None, "drawdown": [float(v) for v in dd], "returns": [float(v) for v in rets]},
        "monthly_returns": _compute_monthly_returns(session_ts, rets), "positions_series": pos_series,
        "brush_summary": {"is_brushed": bs is not None or be is not None,
                          "start_utc": ts[sel[0]] if sel else (brush_start if ts else None),
                          "end_utc": ts[sel[-1]] if sel else (brush_end if ts else None), **sub},
        "provenance": {**prov, "raw_metadata": meta, "normalization_basis": norm_basis},
    })


def _parse_backtest_run(root: Path, dir_id: str, run_dir: Path, *, brush_start: str | None = None, brush_end: str | None = None, include_series: bool = True) -> dict[str, Any]:
    if not any(_safe_exists(root, run_dir / r) for r in _BT_FILES) and not _safe_exists(root, run_dir / "strategy_bundle" / "backtest" / "returns.csv"):
        if (rec_dir := _find_execution_record_dir(root, run_dir)) is not None:
            return _parse_execution_record_run(root, dir_id, run_dir, rec_dir, brush_start=brush_start, brush_end=brush_end, include_series=include_series)
    meta, prov = _load_run_metadata(root, run_dir), _verify_manifest_provenance(root, run_dir)
    raw_manifest = prov.pop("raw_manifest", None)
    bdir = prov.pop("bundle_dir", run_dir)
    run_id = _run_id(root, run_dir, dir_id, meta)
    ts, parsed_ts, rets, eq, dd, bm, source, nav_only, norm_basis = _parse_backtest_series(root, run_dir)
    _check_display_source(prov, root, bdir, source, {"backtest_returns", "backtest_nav"})
    run_meta_path = run_dir / "run_meta.json"
    run_meta = _mapping(_read_safe(root, run_meta_path, kind="json")) if not run_meta_path.is_symlink() else {}
    ppy, ann_note = _resolve_periods_per_year(run_meta, meta, raw_manifest, parsed_ts=parsed_ts)
    comp = _compute_return_kpis(rets, periods_per_year=ppy, annualization_note=ann_note)
    perf = raw_manifest.get("performance_summary") if isinstance(raw_manifest, Mapping) and isinstance(raw_manifest.get("performance_summary"), Mapping) else {}
    pos_series, avg_to = _read_positions_series(root, run_dir, ts, parsed_ts)
    if nav_only:
        # NAV anchors are not realized return observations; do not override derived statistics.
        perf = {k: v for k, v in perf.items() if k in {"trade_count", "annual_turnover", "win_rate", "metric_status"}}
    kpi_meta = {} if nav_only else meta
    trial = {} if nav_only else _trial_backtest(root, run_dir, meta, raw_manifest)
    reported_ratios = {}
    ratio_statuses = {}
    for key in RATIO_KEYS:
        value, status = _reported_ratio(key, perf, kpi_meta, _mapping(kpi_meta.get("metrics")), trial=trial)
        name = key.removesuffix("_ratio")
        reported_ratios[name] = value if value is not None or status is not None else comp[name]
        if status is not None:
            ratio_statuses[key] = status
    ep = (meta.get("execution_profile") if isinstance(meta.get("execution_profile"), Mapping) else None) or (
        raw_manifest.get("execution_profile") if isinstance(raw_manifest, Mapping) and isinstance(raw_manifest.get("execution_profile"), Mapping) else {})
    comm, slip = _first_finite(meta.get("commission_rate"), ep.get("commission_rate")), _first_finite(meta.get("slippage"), ep.get("slippage"))
    cost_bps = _first_finite(meta.get("cost_bps"), ep.get("cost_bps"), (((comm or 0.0) + (slip or 0.0)) * 10000.0 if (comm is not None or slip is not None) else None))
    pwr, ann_to = _first_finite(perf.get("win_rate"), meta.get("win_rate")), _first_finite(perf.get("annual_turnover"), meta.get("annual_turnover"))
    cmodel = meta.get("cost_model") or ep.get("cost_model") or ep.get("fill_model")
    base = {
        "run_id": run_id, "display_name": str(meta.get("display_name") or meta.get("strategy_id") or (raw_manifest.get("strategy_id") if isinstance(raw_manifest, Mapping) else None) or run_id),
        "backend": str(meta["backend"]) if meta.get("backend") else None,
        "start_date": ts[0] if ts else None, "end_date": ts[-1] if ts else None, "has_benchmark": bm is not None,
        "normalization_basis": norm_basis,
        "kpis": {**comp, "total_return": _first_finite(perf.get("total_return"), kpi_meta.get("total_return"), comp["total_return"]),
                 "annual_return": _first_finite(perf.get("annual_return"), kpi_meta.get("annual_return"), comp["annual_return"]),
                 **reported_ratios, "metric_status": ratio_statuses,
                 "max_drawdown": _first_finite(perf.get("max_drawdown"), kpi_meta.get("max_drawdown"), comp["max_drawdown"]),
                 "win_rate": pwr if pwr is not None else comp["bar_win_rate"], "win_rate_basis": "trade" if pwr is not None else "bar_return_positive_ratio",
                 "turnover": ann_to if ann_to is not None else _first_finite(meta.get("turnover")), "avg_bar_turnover": avg_to,
                 "turnover_basis": "annual_turnover" if ann_to is not None else pos_series.get("turnover_basis"),
                 "cost_model": str(cmodel) if cmodel else None, "cost_bps": cost_bps,
                 "trade_count": perf.get("trade_count") if perf.get("trade_count") is not None else meta.get("trade_count")},
        "bundle_sha256": prov["bundle_sha256"], "verification_status": prov["verification_status"],
    }
    if not include_series:
        return da.json_safe(base)
    bs = _parse_absolute_timestamps(pd.Series([brush_start]))[0] if brush_start else None
    be = _parse_absolute_timestamps(pd.Series([brush_end]))[0] if brush_end else None
    sel = [i for i, t in enumerate(parsed_ts) if (bs is None or t >= bs) and (be is None or t <= be)]
    sub = _compute_return_kpis(rets[sel] if sel else np.empty(0, dtype=np.float64), periods_per_year=ppy, annualization_note=ann_note)
    return da.json_safe({
        **base, "series": {"timestamps": ts, "equity": [float(v) for v in eq], "benchmark": bm, "drawdown": [float(v) for v in dd], "returns": [float(v) for v in rets]},
        "monthly_returns": _compute_monthly_returns(parsed_ts, rets), "positions_series": pos_series,
        "brush_summary": {"is_brushed": bs is not None or be is not None, "start_utc": ts[sel[0]] if sel else brush_start, "end_utc": ts[sel[-1]] if sel else brush_end, **sub},
        "provenance": {**prov, "raw_metadata": meta, "normalization_basis": norm_basis},
    })


def inspect_portfolio_mounts(*, synthesis_dir: str | Path | None = None, backtest_dir: str | Path | None = None) -> dict[str, Any]:
    s_root, b_root = _resolve_root(synthesis_dir), _resolve_root(backtest_dir)
    return {"synthesis_mounted": bool(s_root is not None and s_root.is_dir()), "synthesis_dir": str(s_root) if s_root is not None else None,
            "synthesis_run_count": len(_discover_runs(s_root, mode="synthesis")),
            "backtest_mounted": bool(b_root is not None and b_root.is_dir()), "backtest_dir": str(b_root) if b_root is not None else None,
            "backtest_run_count": len(_discover_runs(b_root, mode="backtest"))}

def _list_runs(raw_dir: str | Path | None, *, mode: str, parser: Callable[[Path, str, Path], dict[str, Any]]) -> tuple[bool, list[dict[str, Any]]]:
    if (root := _resolve_root(raw_dir)) is None or not root.is_dir():
        return False, []
    runs = []
    for dir_id, rdir in _discover_runs(root, mode=mode):
        try:
            runs.append(parser(root, dir_id, rdir))
        except _RUN_ERRORS:
            continue
    return True, runs

def _resolve_run_detail(raw_dir: str | Path | None, run_id: str, *, mode: str, parser: Callable[[Path, str, Path], dict[str, Any]], label: str) -> dict[str, Any]:
    clean_id = _validate_run_id(run_id)
    if (root := _resolve_root(raw_dir)) is None or not root.is_dir():
        raise LookupError(f"{label} directory is not mounted")
    for dir_id, rdir in _discover_runs(root, mode=mode):
        resolved_id: str | None = None
        try:
            resolved_id = _run_id(root, rdir, dir_id, _load_run_metadata(root, rdir))
            if clean_id in (resolved_id, dir_id):
                return parser(root, dir_id, rdir)
        except (PermissionError, ExecutionRecordError):
            if clean_id in (dir_id, resolved_id):
                raise
        except _RUN_ERRORS:
            continue
    if (cand := root / clean_id).exists() or cand.is_symlink():
        res = _resolve_contained(root, cand)
        if res.is_dir():
            markers = (*_BT_FILES, *_EXEC_RECORD_FILES, "strategy_bundle/backtest/returns.csv") if mode == "backtest" else tuple(_SYNTH_MARKERS)
            if any((res / m).is_symlink() and not _safe_exists(root, res / m) for m in markers):
                raise PermissionError(f"Path escapes mounted root: {clean_id!r}")
    raise LookupError(f"Unknown {label.lower()} run_id: {clean_id!r}")

def build_synthesis_runs_payload(synthesis_dir: str | Path | None, *, method: str | None = None, search: str | None = None) -> dict[str, Any]:
    mounted, runs = _list_runs(synthesis_dir, mode="synthesis", parser=_parse_synthesis_run)
    if not mounted:
        return {"mounted": False, "runs": [], "total_count": 0, "methods": [], "method_comparisons": []}
    mf = method.strip().lower() if isinstance(method, str) and method.strip() and method.strip().lower() != "all" else None
    sf = search.strip().lower() if isinstance(search, str) and search.strip() else None
    filt = [r for r in runs if (mf is None or r["synthesis_method"] == mf) and (sf is None or sf in r["run_id"].lower() or sf in r["display_name"].lower() or sf in r["method_label"].lower())]
    return da.json_safe({"mounted": True, "runs": filt, "total_count": len(filt), "methods": sorted({r["synthesis_method"] for r in runs if r.get("synthesis_method")}),
                         "method_comparisons": [{"run_id": r["run_id"], "method": r["synthesis_method"], "label": r["method_label"], **r["metrics"]} for r in filt]})

def build_synthesis_detail_payload(synthesis_dir: str | Path | None, run_id: str) -> dict[str, Any]:
    return _resolve_run_detail(synthesis_dir, run_id, mode="synthesis", parser=_parse_synthesis_run, label="Synthesis")

def build_backtest_runs_payload(backtest_dir: str | Path | None, *, search: str | None = None) -> dict[str, Any]:
    mounted, runs = _list_runs(backtest_dir, mode="backtest", parser=lambda r, d, p: _parse_backtest_run(r, d, p, include_series=False))
    if not mounted:
        return {"mounted": False, "runs": [], "total_count": 0}
    if isinstance(search, str) and (sf := search.strip().lower()):
        runs = [r for r in runs if sf in r["run_id"].lower() or sf in r["display_name"].lower()]
    return da.json_safe({"mounted": True, "runs": runs, "total_count": len(runs)})

def build_backtest_detail_payload(backtest_dir: str | Path | None, run_id: str, *, brush_start: str | None = None, brush_end: str | None = None) -> dict[str, Any]:
    return _resolve_run_detail(backtest_dir, run_id, mode="backtest", parser=lambda r, d, p: _parse_backtest_run(r, d, p, brush_start=brush_start, brush_end=brush_end, include_series=True), label="Backtest")
