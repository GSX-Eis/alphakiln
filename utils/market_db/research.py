"""Resolve explicit research market databases and validate synthesis outputs."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import os
from pathlib import Path

from .bindings import resolve_market_db_path
from .profile import is_market_db_id
from .storage import market_db_sidecar_path


def resolve_research_market_db(db_id: str) -> Path:
    if not is_market_db_id(db_id):
        raise ValueError("--market-db requires a db_id from QUANT_DATA_BINDINGS.market_dbs")
    return resolve_market_db_path(db_id)


def same_database(left: Path, right: Path) -> bool:
    return left == right or (left.exists() and right.exists() and left.samefile(right))


def synthesis_market_db_paths(config: Mapping) -> tuple[str | None, str | None]:
    from utils.data_store import binding_contract

    bindings = binding_contract(config.get("data_bindings"))
    if bindings and (
        bindings.get("input_backend") != "parquet_snapshot"
        or bool(bindings.get("input_db"))
        or bool(bindings.get("inputs"))
        or config.get("data_bindings") is not None
    ):
        raise ValueError("--market-db requires Scheme B inputs and conflicts with frozen DuckDB factor bindings")
    database = config.get("database", {})
    price = database.get("price_db", {}).get("duckdb_path")
    return price or config.get("slot_db"), database.get("local_db", {}).get("duckdb_path")


def check_synthesis_market_outputs(
    source: Path | None,
    config: dict,
    execution_dir: Path,
    return_series_dir: str | Path,
    *,
    files: Sequence[str | Path] = (),
    directories: Sequence[Path] = (),
    cwd: Path | None = None,
    protected: Sequence[Path] = (),
    mount_root: str | Path | None = None,
) -> tuple[Path, tuple[int, int]] | None:
    """Check synthesis output files and namespaces before any producer can write; return captured mount identity."""
    from utils.output_paths import bind_output_defaults
    from utils.protected_paths import capture_mount_root, expand_db_sidecar_paths, validate_output_path, verify_mount_root

    cwd = cwd or Path.cwd()
    source_items = expand_db_sidecar_paths(source) if source is not None else ()
    protected_items = tuple(dict.fromkeys((*source_items, *protected)))
    protected_paths = {*protected_items, *(item.resolve() for item in protected_items)}
    verified_mount_info = verify_mount_root(mount_root, label="Output") if mount_root is not None else None
    verified_mount = verified_mount_info[0] if verified_mount_info is not None else None

    def check(raw_path: str | Path, *, tree: bool = False, check_protected: bool = True) -> Path:
        raw = Path(raw_path).expanduser()
        path = raw if raw.is_absolute() else (cwd / raw)
        path_mount: Path | None = None
        if verified_mount is not None:
            try:
                cand_res = path.resolve()
                if cand_res == verified_mount or cand_res.is_relative_to(verified_mount):
                    path_mount = verified_mount
            except (OSError, RuntimeError):
                path_mount = verified_mount
        try:
            return validate_output_path(
                path,
                label=f"Output {path}",
                protected=protected_items if check_protected else (),
                expect_dir=True if tree else None,
                mount_root=path_mount,
            )
        except ValueError as exc:
            if source is not None and ("overlaps protected" in str(exc) or "symlink" in str(exc)):
                raise ValueError(
                    f"Output {path} overlaps the selected market database or its profile ({source}): {exc}"
                ) from exc
            raise

    exec_resolved = check(execution_dir, tree=True, check_protected=False)
    captured_mount_info = (
        verified_mount_info
        if verified_mount_info is not None
        else capture_mount_root(exec_resolved, label="Output")
    )
    for directory in directories:
        if directory:
            check(directory, tree=True)
    for path in (*files, *(execution_dir / name for name in (
        "output_bindings.json", "resolved_output_paths.json", "benchmark_reports.json",
        "algorithm_model_evidence.json", "strategy_bundle_manifest.json",
    ))):
        if path:
            check(path)

    if source is not None:
        result_db = synthesis_market_db_paths(config)[1]
    else:
        from utils.data_store import resolve_database_config

        result_db = ((resolve_database_config(config).get("database") or {}).get("local_db") or {}).get("duckdb_path")
    if result_db:
        check(result_db)
    resolved = bind_output_defaults(config, directory=execution_dir)
    settings, cache = resolved["output_settings"], resolved["cache_settings"]
    trees = [
        *directories, return_series_dir,
        (Path(return_series_dir) / "execution_records") if return_series_dir else None,
        cache.get("cache_dir"), cache.get("parquet_dir"),
        *(settings.get(key) for key in ("weights_output_dir", "model_output_dir", "diagnostics_output_dir")),
        *(execution_dir / name for name in ("strategy_bundle", "strategy_bundles", "diagnostics", "mlruns")),
        *execution_dir.glob(".strategy_bundle_staging_*"),
    ]
    if settings.get("save_alignment_data"):
        trees.append(settings.get("alignment_output_dir", "outputs/synthesis/alignment"))
    benchmark = config.get("performance_evaluation", {}).get("benchmark_suite", {})
    if benchmark.get("enabled") and benchmark.get("cache_fixed_benchmarks", True):
        trees.append(benchmark.get("fixed_cache_dir", "outputs/synthesis/benchmark_cache"))
    if config.get("use_precomputed_returns"):
        trees.append("./cache")
    for method in config.get("synthesis_methods", {}).values():
        prepared = method.get("size_conditioning", {}).get("prepared_cache", {})
        if prepared.get("enabled", True):
            trees.append(prepared.get("cache_root"))

    # Existing symlinks and hard links can escape an otherwise disjoint output directory.
    linked_input = any(item.exists() and item.stat().st_nlink > 1 for item in protected_paths)
    visited: set[Path] = set()
    for directory in filter(None, trees):
        root = check(directory, tree=True)
        for parent, subdirs, names in os.walk(root, followlinks=True):
            target = check(parent, tree=True)
            if target in visited:
                subdirs.clear()
                continue
            visited.add(target)
            for name in names:
                child = Path(parent) / name
                if linked_input or child.is_symlink():
                    check(child)
    return captured_mount_info
