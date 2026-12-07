"""Run input loaders against recoverable staging, then publish to the input store."""

from __future__ import annotations

import hashlib, json, os, subprocess, sys, time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, is_dataclass, replace as replace_dataset
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb

from utils import file_lock
from utils.data_store import _open_duckdb, canonical, digest
from utils.duckdb_lock import connect_read_only_when_unlocked, current_wait_budget, duckdb_wait_budget
from utils.input_store import publish_input_batch, publish_price_factors
from utils.local_outputs import managed_output, write_json

OUTPUT_TAIL_LINES, DEFAULT_SUBPROCESS_TIMEOUT_SEC = 20, 1800


class DataImportError(Exception):
    """Raised when input-batch staging, validation, or publication fails."""


@dataclass(frozen=True)
class InputDatasetSpec:
    """Lightweight dataset specification for standalone input-batch orchestration."""
    name: str
    source: str
    table: str = ""
    role: str = "input"
    import_mode: str = "upsert"
    loader_script: str = ""
    loader_args: tuple[str, ...] = ()
    append_only: bool = False
    timeout_sec: float = 0
    tables: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.tables and (len(set(self.tables)) != len(self.tables) or self.table not in self.tables or any(not isinstance(t, str) or not t.strip() for t in self.tables)):
            raise ValueError("data tables must be distinct and include the primary table")
        if self.import_mode not in {"upsert", "snapshot"}:
            raise ValueError("data import_mode must be upsert or snapshot")


@contextmanager
def _exclusive_file_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as lock_file, file_lock.locked(lock_file, file_lock.LOCK_EX):
        yield


def _read_aliases_conn(conn) -> dict[str, str]:
    if not conn.execute("SELECT count(*) FROM information_schema.tables WHERE table_schema='meta' AND table_name='input_aliases'").fetchone()[0]:
        return {}
    return dict(conn.execute("SELECT alias_table,target_table FROM meta.input_aliases").fetchall())


def _normalize_table_names(tables: Sequence[str], aliases: dict[str, str]) -> set[str]:
    return {aliases.get(t if "." in t else "main." + t, t).removeprefix("main.") for t in tables}


def _input_catalog_snapshot(db_path: Path) -> tuple[dict[str, Any], dict[str, str]]:
    """Read current input heads and alias rules from ``db_path`` in one read-only open."""
    resolved = str(db_path.expanduser().resolve())
    contract: dict[str, Any] = {"schema_version": 1, "input_db": resolved, "output_db": "", "inputs": {}, "outputs": {}, "evaluations": {}}
    if not db_path.exists():
        return contract, {}
    candidates: dict[str, list[tuple[bool, dict[str, str]]]] = {}
    with connect_read_only_when_unlocked(resolved) as conn:
        aliases = _read_aliases_conn(conn)
        has_heads = conn.execute("SELECT count(*) FROM information_schema.tables WHERE table_schema='meta' AND table_name='input_heads'").fetchone()[0]
        heads = dict(conn.execute("SELECT target_table,version FROM meta.input_heads").fetchall()) if has_heads else {}
        unmatched = {t for t in heads if not t.startswith("archive.")}
        if not conn.execute("SELECT count(*) FROM information_schema.tables WHERE table_schema='meta' AND table_name='datasets'").fetchone()[0]:
            if unmatched:
                raise ValueError(f"Published input head is missing: {min(unmatched)}")
            return contract, aliases
        for target, physical, version in conn.execute("SELECT target_table,physical_table,version FROM meta.datasets ORDER BY target_table,version").fetchall():
            if target.startswith("archive."):
                continue
            ref = {"role": "input", "table": target, "version": version}
            preferred = version == heads[target] if target in heads else physical == target
            if preferred:
                unmatched.discard(target)
            candidates.setdefault(target.removeprefix("main."), []).append((preferred, ref))
        if unmatched:
            raise ValueError(f"Published input head is missing: {min(unmatched)}")
        for alias, choices in candidates.items():
            preferred = [ref for is_head, ref in choices if is_head] or [ref for _, ref in choices]
            unique = {ref["version"]: ref for ref in preferred}
            if len(unique) != 1:
                raise ValueError(f"Input table needs an explicit current version: {alias}")
            contract["inputs"][alias] = next(iter(unique.values()))
    return contract, aliases


def _input_catalog_bindings(db_path: Path) -> dict[str, Any]:
    """Read current input heads from ``db_path`` without failing on an uninitialized store."""
    return _input_catalog_snapshot(db_path)[0]


def source_snapshot(dataset: Any, repo_root: Path | str) -> dict[str, str]:
    """Hash all input data files and declared manifest/argument files for a dataset."""
    root, repo_root = Path(dataset.source).expanduser(), Path(repo_root)
    if root.is_file():
        files = [root]
    else:
        files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".csv", ".gz", ".parquet", ".zip", ".jsonl"})
        if not files:
            files = sorted(root.rglob("*.json"))
        else:
            files += sorted(p for p in root.rglob("*.json") if p.name in {"manifest.json", "schema.json", "replace_conflicts.json"} or p.name.endswith((".manifest.json", "_universe.json")))
    seen = {p.resolve() for p in files}
    for arg in getattr(dataset, "loader_args", ()):
        path = Path(arg).expanduser()
        path = path if path.is_absolute() else repo_root / path
        if path.is_file() and path.resolve() not in seen:
            files.append(path)
            seen.add(path.resolve())
    if not files:
        raise ValueError(f"No source data files for {dataset.name}")
    hashes: dict[str, str] = {}
    for path in files:
        with path.open("rb") as handle:
            hashes[str(path.resolve())] = hashlib.file_digest(handle, "sha256").hexdigest()
    return hashes


def _loader_dependencies(script: Path | str, repo_root: Path | str) -> dict[str, str]:
    script_path, root = Path(script), Path(repo_root)
    paths = set(script_path.parent.glob("*.py")) | set((root / "data_pipeline/loaders").glob("*.py")) | set((root / "utils").glob("*.py"))
    return {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def verify_input_publication(db_path: Path | str, publication: dict[str, Any]) -> dict[str, Any]:
    """Verify a publication receipt against committed DuckDB rows and surface source gaps."""
    rows = publication.get("results", [])
    if not publication.get("ok") or not rows:
        raise ValueError("No published input batch to verify")
    with connect_read_only_when_unlocked(db_path) as conn:
        for result in rows:
            ref = result["ref"]
            stored = conn.execute("SELECT result_json FROM meta.input_batches WHERE batch_id=? AND target_table=?", [result["batch_id"], ref["table"]]).fetchone()
            if not stored or json.loads(stored[0]) != result:
                raise ValueError("Input publication receipt does not match the committed batch")
            if ref["role"] != "input" or not conn.execute("SELECT 1 FROM meta.datasets WHERE target_table=? AND version=? LIMIT 1", [ref["table"], ref["version"]]).fetchone():
                raise ValueError("Published input version is missing")
    verification: dict[str, Any] = {"ok": True, "versions": [result["ref"] for result in rows]}
    if (gaps := [result for result in rows if result.get("research_ready") is False]):
        verification.update(ok=False, research_ready=False, error="Published input retains source gaps", source_gaps=gaps)
    return verification


def _published_batch(db_path: Path | str, metadata: dict[str, Any], dataset: Any) -> dict[str, Any] | None:
    """Short-circuit repeat imports when an identical batch is already committed and complete."""
    path = Path(db_path)
    if not path.exists():
        return None
    with connect_read_only_when_unlocked(path) as conn:
        if not conn.execute("SELECT count(*) FROM information_schema.tables WHERE table_schema='meta' AND table_name='input_batches'").fetchone()[0]:
            return None
        previous = conn.execute("SELECT result_json FROM meta.input_batches WHERE metadata_json=? ORDER BY target_table", [canonical(metadata)]).fetchall()
        if not previous:
            return None
        results = [json.loads(row[0]) for row in previous]
        aliases = _read_aliases_conn(conn)
        declared_tables = getattr(dataset, "tables", ())
        expected = _normalize_table_names(declared_tables or (dataset.table,), aliases)
        actual = {row["ref"]["table"].removeprefix("main.") for row in results}
        if (declared_tables and (len(expected) != len(declared_tables) or actual != expected)) or (
            not declared_tables and not expected <= actual
        ):
            raise DataImportError("Published multi-table batch has an incomplete write set")
        for result in results:
            ref = result["ref"]
            if not conn.execute("SELECT 1 FROM meta.datasets WHERE target_table=? AND version=? LIMIT 1", [ref["table"], ref["version"]]).fetchone():
                raise DataImportError("Published input batch has a missing dataset version")
        return {"dataset": dataset.name, "table": dataset.table, "ok": True, "already_imported": True, "publication": {"ok": True, "results": results}}


def _run_loader_subprocess(
    *, loader_script: Path, repo_root: Path, dataset: Any, db_path: Path, replace: bool,
    timeout_sec: float, env_overrides: dict[str, str] | None = None, python_executable: str | None = None,
) -> dict[str, Any]:
    py = python_executable or sys.executable
    cmd = ([py, str(loader_script), *getattr(dataset, "loader_args", ()), "--db", str(db_path)]
           if getattr(dataset, "loader_script", "")
           else [py, str(loader_script), "--dataset", dataset.name, "--source", dataset.source, "--db", str(db_path), *(["--replace"] if replace else [])])
    started = time.monotonic()
    try:
        with managed_output(None, "data-loader") as (temporary, lease):
            proc = subprocess.run(
                cmd, cwd=str(repo_root), **file_lock.subprocess_lease_kwargs((lease,)),
                env=os.environ | {"TMPDIR": str(temporary), "TMP": str(temporary), "TEMP": str(temporary)} | (env_overrides or {}),
                capture_output=True, text=True, timeout=timeout_sec,
            )
            proc.check_returncode()
    except subprocess.CalledProcessError as exc:
        proc = subprocess.CompletedProcess(cmd, exc.returncode, exc.stdout, exc.stderr)
    except subprocess.TimeoutExpired:
        return {"dataset": dataset.name, "table": dataset.table, "ok": False, "exit_code": None, "elapsed_sec": round(time.monotonic() - started, 1), "error": f"loader timed out after {timeout_sec}s", "output_tail": []}
    lines = [line for line in (proc.stdout + "\n" + proc.stderr).splitlines() if line.strip()]
    return {"dataset": dataset.name, "table": dataset.table, "ok": proc.returncode == 0, "exit_code": proc.returncode, "elapsed_sec": round(time.monotonic() - started, 1),
            "error": "" if proc.returncode == 0 else f"loader exited with code {proc.returncode}", "output_tail": lines[-OUTPUT_TAIL_LINES:]}


def _scope_dataset(dataset: Any, *, source: str, loader_args: tuple[str, ...]) -> Any:
    return replace_dataset(dataset, source=source, loader_args=loader_args) if (is_dataclass(dataset) and not isinstance(dataset, type)) else SimpleNamespace(**{**vars(dataset), "source": source, "loader_args": loader_args})


def import_versioned_dataset(
    repo_root: Path | str, config: Any, dataset: Any, script: Path | str, db_path: Path | str, *,
    replace: bool = False, datasets: Sequence[Any] = (), subprocess_timeout_sec: float = DEFAULT_SUBPROCESS_TIMEOUT_SEC, python_executable: str = "",
) -> dict[str, Any]:
    """Run an input loader in recoverable staging and publish atomically via ``input_store``."""
    repo_root, script, db_path = Path(repo_root), Path(script), Path(db_path)
    if not getattr(dataset, "table", ""):
        raise DataImportError(f"Input dataset {dataset.name} must declare its table")
    if replace and getattr(dataset, "append_only", False):
        return {"dataset": dataset.name, "table": dataset.table, "ok": False, "error": "append-only dataset does not support --replace"}
    loader_args, monthly = tuple(getattr(dataset, "loader_args", ())), script.name == "import_price_backfill_duckdb.py"
    if monthly and "--partition" not in loader_args:
        partitions = sorted(Path(dataset.source).glob("????-??/manifest.json"))
        if not partitions:
            raise DataImportError("No validated monthly price partitions")
        results = []
        for manifest in partitions:
            res = import_versioned_dataset(repo_root, config, _scope_dataset(dataset, source=str(manifest.parent), loader_args=(*loader_args, "--partition", manifest.parent.name)),
                                           script, db_path, replace=False, datasets=datasets, subprocess_timeout_sec=subprocess_timeout_sec, python_executable=python_executable)
            if not res["ok"]:
                return {**res, "completed_partitions": len(results)}
            results.extend(res["publication"]["results"])
        return {"ok": True, "dataset": dataset.name, "table": dataset.table, "partitions": len(partitions), "publication": {"ok": True, "results": results}}

    wrapper_cfg, import_cfg = getattr(config, "wrapper", None), getattr(config, "data_import", None)
    python_bin = python_executable or getattr(wrapper_cfg, "python_executable", "") or sys.executable
    timeout_sec = getattr(dataset, "timeout_sec", 0) or getattr(import_cfg, "subprocess_timeout_sec", 0) or subprocess_timeout_sec
    configured_datasets = tuple(getattr(import_cfg, "datasets", ()) or datasets or (dataset,))
    hashes, declared_tables = source_snapshot(dataset, repo_root), tuple(getattr(dataset, "tables", ()))
    metadata = {
        "dataset": dataset.name, "source": str(Path(dataset.source).resolve()), "source_hash": digest(hashes), "source_files": hashes,
        "loader_hash": hashlib.sha256(script.read_bytes()).hexdigest(), "loader_dependencies": _loader_dependencies(script, repo_root),
        "loader_python": python_bin, "loader": str(script), "loader_args": list(loader_args),
        "tables": list(declared_tables), "replace": replace or getattr(dataset, "import_mode", "upsert") == "snapshot", "engine_version": duckdb.__version__,
    }
    if (previous := _published_batch(db_path, metadata, dataset)):
        return previous
    (contract, aliases), target_db = _input_catalog_snapshot(db_path), str(db_path.expanduser().resolve())
    batch_root = db_path.parent / "imports" / digest({"target_db": target_db, "metadata": metadata, "parents": contract["inputs"]})
    with _exclusive_file_lock(batch_root / "batch.lock"):
        if (previous := _published_batch(db_path, metadata, dataset)):
            return previous
        staging, receipt = batch_root / "staging.duckdb", batch_root / "loader.json"
        reusing_receipt = receipt.exists()
        if reusing_receipt:
            loaded = json.loads(receipt.read_text(encoding="utf-8"))
            if loaded.get("target_db") != target_db or loaded["metadata"] != metadata or loaded["parents"] != contract["inputs"]:
                raise DataImportError("Input staging identity changed")
            if not staging.is_file():
                raise DataImportError(f"Input loader receipt exists but staging is missing: {staging}")
            result = loaded["loader_result"]
        else:
            for leftover in (staging, Path(f"{staging}.wal")):
                leftover.unlink(missing_ok=True)
            result = _run_loader_subprocess(
                loader_script=script, repo_root=repo_root, dataset=dataset, db_path=staging, replace=replace, timeout_sec=timeout_sec, python_executable=python_bin,
                env_overrides={"QUANT_DATA_BINDINGS": "{}", "QUANT_OUTPUT_CONTEXT": "{}", "QUANT_INPUT_PARENT_BINDINGS": json.dumps(contract),
                               "QUANT_INPUT_BATCH_STAGING": "1", "QUANT_INPUT_BATCH_REPLACE": "1" if metadata["replace"] else "0"},
            )
            if not result["ok"]:
                return {**result, "staging": str(staging)}
            if source_snapshot(dataset, repo_root) != hashes:
                raise DataImportError("Input files changed while the loader was running")
            if _loader_dependencies(script, repo_root) != metadata["loader_dependencies"]:
                raise DataImportError("Input loader dependencies changed while the batch was running")
            if not staging.is_file():
                raise DataImportError("Loader reported success without producing this batch's staging database")
        with _open_duckdb(str(staging), read_only=True) as conn:
            tables = [r[0] for r in conn.execute("SELECT table_name FROM information_schema.tables WHERE table_schema='main' AND table_type='BASE TABLE' ORDER BY table_name").fetchall()]
        allowed = set(contract["inputs"]) | {t.removeprefix("main.") for d in configured_datasets if getattr(d, "role", "input") == "input" for t in (getattr(d, "tables", ()) or (getattr(d, "table", ""),)) if t}
        if not tables or set(tables) - allowed:
            raise DataImportError(f"Loader produced empty or unregistered staging tables: {tables}")
        if declared_tables:
            if set(tables) != {t.removeprefix("main.") for t in declared_tables}:
                raise DataImportError(f"Loader staging tables do not match its declared write set: {tables}")
        elif not _normalize_table_names((dataset.table,), aliases) <= _normalize_table_names(tables, aliases):
            raise DataImportError(f"Loader staging tables do not match its declared write set: {tables}")
        if not reusing_receipt:
            write_json(receipt, {"target_db": target_db, "metadata": metadata, "parents": contract["inputs"], "loader_result": result})
        publisher = publish_price_factors if script.name == "import_price_factor_refresh_duckdb.py" else publish_input_batch
        outer = current_wait_budget()
        pub_timeout = float(timeout_sec) if outer is None else min(float(timeout_sec), outer[0])
        pub_interval = (min(1.0, max(0.005, pub_timeout / 5)) if pub_timeout > 0 else 1.0) if outer is None else outer[1]
        with duckdb_wait_budget(pub_timeout, interval_sec=pub_interval, run_id=outer[2] if outer is not None else ""):
            publication = publisher(db_path, staging, tables=tables, metadata=metadata, parents=contract["inputs"], replace=metadata["replace"])
            write_json(batch_root / "published.json", publication)
            if monthly:
                verify_input_publication(db_path, publication)
                staging.unlink()
        return {**result, "publication": publication, "staging": str(staging)}