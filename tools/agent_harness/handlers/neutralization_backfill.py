"""Handle backfill-bar-neutralization CLI requests with strict preflight boundaries."""
from __future__ import annotations

import argparse
import errno
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

from tools.agent_harness.neutralization_backfill import (
    _same_file_or_path, backfill_bar_neutralizations, resolve_factor_store,
)
from tools.agent_harness import runner
from tools.agent_harness.handlers.time_series import _validate_bar_output_paths
from tools.agent_harness.runner import HarnessResult
from backtest_and_analysis.bar_evaluation import BarEvaluationPreconditionError
from utils.local_outputs import json_compatible
from utils.market_factor import MarketFactorValueStore
from utils.protected_paths import (
    collect_protected_readonly_paths, expand_db_sidecar_paths, raw_output_root,
    require_anchored_io, validate_output_path, write_bytes_anchored,
)


def _parse_csv_modes(raw: str | None) -> tuple[str, ...] | None:
    if raw is None:
        return None
    modes = tuple(item.strip() for item in raw.split(",") if item.strip())
    if not modes:
        raise ValueError("--neutralization-modes must not be empty when provided")
    return modes


def _parse_csv_horizons(raw: str | None) -> tuple[int, ...]:
    items = [item.strip() for item in str(raw or "").split(",") if item.strip()]
    if not items or any((h := int(item)) <= 0 for item in items):
        raise ValueError("--horizons must specify positive integers")
    return tuple(int(item) for item in items)


def _parse_daily_frequency(raw: str | None) -> str:
    freq = str(raw or "").strip().lower()
    if freq != "1d":
        raise ValueError(f"Unsupported --frequency {raw!r}; daily backfill only supports '1d'")
    return freq


def _path_views(path: Path) -> tuple[Path, ...]:
    for probe in (path, path.parent):
        try:
            os.stat(probe)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise
    entry, res = path.parent.resolve() / path.name, path.resolve()
    return (res,) if entry == res else (res, entry)


def _check_target(
    path: Path, label: str, *, expect_dir: bool, protected: tuple[Path, ...] = (),
    mount_root: str | Path | None = None,
) -> None:
    try:
        validate_output_path(path, label=label, protected=protected, expect_dir=expect_dir, mount_root=mount_root)
    except ValueError as exc:
        raise BarEvaluationPreconditionError(f"{label} target is in a protected location: {exc}") from exc
    for v in (path, *_path_views(path)):
        if any("state" in candidate.parts for candidate in (v, v.resolve())):
            raise BarEvaluationPreconditionError(f"{label} target is in a protected location: {v}")
    if (expect_dir and path.exists() and not path.is_dir()) or (not expect_dir and path.is_dir()):
        raise BarEvaluationPreconditionError(f"{label} has invalid path type: {path}")
    for parent in path.parents:
        if (parent.is_symlink() or parent.exists()) and not parent.is_dir():
            raise BarEvaluationPreconditionError(f"{label} parent path is not a directory: {parent}")


def _collect_protected_sets(
    market_db: Path, store: MarketFactorValueStore, *, pool_config: Path | None = None,
) -> tuple[set[Path], set[Path], set[tuple[int, int]]]:
    p_dirs: set[Path] = {store.root.resolve(), store.parquet_root.resolve()}
    p_files: set[Path] = set()
    p_inodes: set[tuple[int, int]] = set()

    def _add_file(path: Path) -> None:
        p_files.add(path.resolve())
        try:
            if path.exists():
                st = os.stat(path)
                p_inodes.add((st.st_dev, st.st_ino))
        except OSError:
            pass

    protected_inputs = [*expand_db_sidecar_paths(market_db), store.identities_path, store.batches_path, store.lock_path]
    if pool_config is not None:
        protected_inputs.append(pool_config)
    for path in protected_inputs:
        _add_file(path)
    if store.root.is_dir():
        seen_dirs: set[tuple[int, int]] = set()
        for cur, dirs, files in os.walk(store.root, followlinks=True):
            cur_path = Path(cur)
            try:
                st = os.stat(cur_path)
            except OSError:
                dirs[:] = []
                continue
            key = (st.st_dev, st.st_ino)
            if key in seen_dirs:
                dirs[:] = []
                continue
            seen_dirs.add(key)
            p_dirs.add(cur_path.resolve())
            for name in files:
                _add_file(cur_path / name)
    for item in store._committed_shards():
        sp = store.parquet_root / item["part_path"]
        _add_file(sp)
        for anc in sp.parents:
            if anc == store.root:
                break
            if anc.is_symlink():
                p_dirs.add(anc.resolve())
    return p_dirs, p_files, p_inodes


def _validate_all_write_targets(
    *, market_db: Path, results_db: Path, raw_results_db: Path, store: MarketFactorValueStore,
    output_root: Path, output_dir: Path, pub_root: Path, json_out: str, run_id: str = "",
    pool_config: Path | None = None,
) -> tuple[Path, ...]:
    """Validate every write, lock/WAL, receipt, publication, and read-only target before any write."""
    if run_id and ("/" in run_id or "\\" in run_id or Path(run_id).is_absolute() or run_id in {".", ".."}):
        raise BarEvaluationPreconditionError(f"Invalid --run-id path component: {run_id!r}")
    market_sidecars = expand_db_sidecar_paths(market_db)
    try:
        protected = collect_protected_readonly_paths(
            repo_root=runner.REPO_ROOT,
            extra_readonly=(*market_sidecars, store.root, pool_config),
            include_env=True, include_env_bindings=True,
        )
    except ValueError as exc:
        raise BarEvaluationPreconditionError(f"Protected path configuration invalid: {exc}") from exc
    _check_target(output_root, "output_root", expect_dir=True, protected=protected)
    root_res, dir_res, pub_res = output_root.resolve(), output_dir.resolve(), pub_root.resolve()
    if not dir_res.is_relative_to(root_res) or not pub_res.is_relative_to(root_res):
        raise BarEvaluationPreconditionError(f"output_dir escapes output_root: {dir_res} / {root_res}")

    results_targets = (
        (results_db, "results_db"), (Path(f"{results_db}.write.lock"), "results_db_lock"), (Path(f"{results_db}.wal"), "results_db_wal"),
        (raw_results_db, "results_db"), (Path(f"{raw_results_db}.write.lock"), "results_db_lock"), (Path(f"{raw_results_db}.wal"), "results_db_wal"),
    )
    dir_targets = [(output_root, "output_root"), (output_dir, "output_dir"), (pub_root, "publication_dir")]
    file_targets: list[tuple[Path, str]] = [*results_targets]
    for rp in runner._result_output_paths(output_dir, ""):
        if any(not v.is_relative_to(root_res) for v in _path_views(rp)):
            raise BarEvaluationPreconditionError(f"summary path escapes output_root: {rp}")
        file_targets.append((rp, "receipt_path"))
    if json_out:
        raw_json_out = Path(json_out).expanduser()
        if any(v.is_relative_to(pub_res) for v in _path_views(raw_json_out)):
            raise BarEvaluationPreconditionError(f"json_out overlaps publication_dir: {raw_json_out} / {pub_res}")
        file_targets.extend([(raw_json_out, "json_out"), (runner._result_output_paths(output_dir, json_out)[-1], "receipt_path")])

    for target, label in dir_targets:
        _check_target(target, label, expect_dir=True, protected=protected)
    for target, label in file_targets:
        _check_target(target, label, expect_dir=False, protected=protected)

    planned_dirs = {v for d, _ in dir_targets for v in _path_views(d)} | {v.parent for f, _ in file_targets for v in _path_views(f)}
    for f, label in file_targets:
        for fv in _path_views(f):
            for pd_dir in planned_dirs:
                if pd_dir == fv or fv in pd_dir.parents:
                    raise BarEvaluationPreconditionError(f"{label} conflicts with planned directory: {fv} / {pd_dir}")

    p_dirs, p_files, p_inodes = _collect_protected_sets(market_db, store, pool_config=pool_config)
    all_targets, file_labels, results_labels = [*dir_targets, *file_targets], {l for _, l in file_targets}, {"results_db", "results_db_lock", "results_db_wal"}
    for db_path, db_label in (*results_targets, *((p, "market_db") for p in market_sidecars)):
        _validate_bar_output_paths(db_path, output_dir, json_out, pub_root, database_label=db_label)
        res_db = db_path.resolve()
        for target, t_label in all_targets:
            if db_label in results_labels and t_label in results_labels:
                continue
            res_t = target.resolve()
            if _same_file_or_path(target, db_path) or res_db in res_t.parents or (
                t_label == "results_db" and res_t in res_db.parents
            ) or (db_label in results_labels and t_label == "publication_dir" and res_t in res_db.parents):
                raise BarEvaluationPreconditionError(f"{t_label} conflicts with {db_label}: {res_t} / {res_db}")

    for target, t_label in all_targets:
        for v in _path_views(target):
            if any(v == pd_dir or pd_dir in v.parents for pd_dir in p_dirs):
                raise BarEvaluationPreconditionError(f"{t_label} conflicts with read-only store dir: {v}")
            if v in p_files or any(pf in v.parents for pf in p_files) or (t_label in file_labels and any(v in pf.parents for pf in p_files)):
                raise BarEvaluationPreconditionError(f"{t_label} conflicts with read-only input file: {v}")
        if target.exists() and ((st := os.stat(target)).st_dev, st.st_ino) in p_inodes:
            raise BarEvaluationPreconditionError(f"{t_label} aliases read-only input inode: {target}")
    return protected


def _complete_backfill_anchored(
    result: HarnessResult, *, output_root: Path, json_out: str, protected: tuple[Path, ...],
) -> HarnessResult:
    encoded = (json.dumps(json_compatible(result.to_dict()), ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n").encode("utf-8")
    try:
        for summary_path in runner._result_output_paths(result.output_dir, ""):
            write_bytes_anchored(summary_path, encoded, protected=protected, label="summary_path", must_be_under=output_root)
        if json_out:
            write_bytes_anchored(json_out, encoded, protected=protected, label="--json-out")
    except (OSError, ValueError) as exc:
        if result.ok:
            failed = runner._failure_result(
                action=result.action, output_dir=result.output_dir, run_id=result.run_id,
                command=result.command, started_at=result.started_at, mode=result.mode,
                reason="backfill_bar_neutralization_precondition_failed",
                exit_code=runner.EXIT_PRECONDITION, metrics={"error": str(exc)}, artifacts=[],
            )
            failed.error["message"] = str(exc)
            return failed
        result.metrics = {**result.metrics, "receipt_write_error": str(exc)}
    return result


def _handle_backfill_bar_neutralization(args: argparse.Namespace) -> HarnessResult:
    from tools.agent_harness.time_series_analysis import BarEvaluationStoreFailure

    started_at = runner._utc_now()
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_out = str(args.json_out or "")
    fallback_dir = Path(runner.DEFAULT_OUTPUT_ROOT) / "backfill-bar-neutralization" / "preflight"
    common: dict[str, Any] = {
        "action": "backfill-bar-neutralization", "output_dir": fallback_dir,
        "run_id": run_id, "command": ["backfill-bar-neutralization"], "started_at": started_at,
    }
    try:
        require_anchored_io("backfill-bar-neutralization")
        raw_out_root = raw_output_root(args.output_root, default_root=runner._default_output_root())
        raw_output_dir = runner._output_dir("backfill-bar-neutralization", raw_out_root, run_id)
        raw_pub_root = raw_output_dir / "bar_evaluations"
        modes, horizons, frequency = _parse_csv_modes(args.neutralization_modes), _parse_csv_horizons(args.horizons), _parse_daily_frequency(args.frequency)
        market_db, raw_results_db = Path(args.market_db).expanduser().resolve(), Path(args.results_db).expanduser()
        results_db = raw_results_db.resolve()
        pool_config = Path(args.pool_config).expanduser().resolve() if args.pool_config else None
        store = resolve_factor_store(results_db, args.factor_store_root)
        protected = _validate_all_write_targets(
            market_db=market_db, results_db=results_db, raw_results_db=raw_results_db, store=store, output_root=raw_out_root,
            output_dir=raw_output_dir, pub_root=raw_pub_root, json_out=json_out, run_id=str(args.run_id or ""),
            pool_config=pool_config,
        )
        output_root = raw_out_root.resolve()
        output_dir = raw_output_dir.resolve()
        pub_root = raw_pub_root.resolve()
        common["output_dir"] = output_dir
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError) as exc:
        result = runner._failure_result(
            **common, mode="preflight", reason="backfill_bar_neutralization_precondition_failed",
            exit_code=runner.EXIT_PRECONDITION, metrics={"error": str(exc)}, artifacts=[],
        )
        result.error["message"] = str(exc)
        return result

    mode = "dry_run" if args.dry_run else "execute"
    try:
        summary = backfill_bar_neutralizations(
            market_db=market_db, results_db=raw_results_db, factor_store_root=args.factor_store_root,
            publication_dir=raw_pub_root, factor_ids=args.factor_ids, factor_identity_hashes=args.factor_identity_hashes,
            pool_name=args.pool_name, pool_config_path=args.pool_config,
            frequency=frequency, slot_id=args.slot_id, start_date=args.start_date,
            end_date=args.end_date, neutralization_modes=modes, horizons=horizons, entry_offset_bars=args.entry_offset_bars,
            n_quantiles=args.n_quantiles, min_cross_section_size=args.min_cross_section_size, max_loss=args.max_loss,
            winsorize_method=args.winsorize_method, winsorize_percentile=args.winsorize_percentile, mad_n=args.mad_n,
            min_group=args.min_group, min_stocks=args.min_stocks, price_table=args.price_table,
            fundamental_table=args.fundamental_table, industry_table=args.industry_table,
            run_id=run_id, dry_run=bool(args.dry_run),
        )
    except BarEvaluationStoreFailure as exc:
        result = runner._failure_result(**common, mode=mode, reason=exc.code, exit_code=exc.exit_code, metrics={**exc.details, "cleanup": exc.cleanup}, artifacts=[])
        result.error = {"code": exc.code, "message": str(exc), "details": dict(exc.details), "cleanup": exc.cleanup}
        return _complete_backfill_anchored(result, output_root=output_root, json_out=json_out, protected=protected)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, duckdb.Error) as exc:
        result = runner._failure_result(**common, mode=mode, reason="backfill_bar_neutralization_precondition_failed", exit_code=runner.EXIT_PRECONDITION, metrics={"error": str(exc)}, artifacts=[])
        result.error["message"] = str(exc)
        return _complete_backfill_anchored(result, output_root=output_root, json_out=json_out, protected=protected)

    artifacts = runner._common_artifacts(output_dir) + ([] if args.dry_run else list(summary.get("artifacts", [])))
    return _complete_backfill_anchored(
        runner._success_result(**common, mode=mode, reason="dry_run" if args.dry_run else "ok", metrics=summary, artifacts=artifacts),
        output_root=output_root, json_out=json_out, protected=protected,
    )
