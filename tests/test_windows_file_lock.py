"""Tests for cross-platform utils.file_lock, local_outputs fallback, and fcntl-free imports."""

from __future__ import annotations

import errno
import os
import shutil
import subprocess
import sys
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from typing import Any

import pytest

from utils import file_lock
from utils.local_outputs import managed_output, output_lock, reserve_output_directory, stage_demo_output

REPO_ROOT = Path(__file__).resolve().parents[1]

PUBLIC_FCNTL_FREE_MODULE_GROUPS = {
    "storage-utils": [
        "utils.file_lock", "utils.local_outputs", "utils.duckdb_lock", "utils.duckdb_results_writer",
        "utils.market_factor", "utils.market_factor.ledger",
        "utils.database_copy", "utils.data_revision",
    ],
    "forward-returns": ["utils.file_lock", "backtest_and_analysis.forward_returns_calculator"],
    "signal-export": ["utils.file_lock", "targets.signal_export.exporter"],
    "cli-and-alignment": [
        "utils.file_lock", "tools.agent_harness.alignment",
        "tools.alignment.alignment_cycle", "tools.agent_harness.cli",
    ],
}

DATA_PLANE_FCNTL_FREE_MODULES = [
    "utils.duckdb_lock",
    "data_pipeline.input_batches",
    "data_pipeline.data_queries",
    "data_pipeline.data_ops",
    "tools.agent_harness.handlers.data",
]


def _module_exists_on_disk(module_name: str) -> bool:
    rel = REPO_ROOT.joinpath(*module_name.split("."))
    return rel.with_suffix(".py").is_file() or (rel / "__init__.py").is_file()


_THREAD_LIMIT_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def _run_fcntl_free_import_check(modules: list[str]) -> None:
    script = (
        "import importlib, sys\n"
        "sys.modules['fcntl'] = None\n"
        "for name in sys.argv[1:]:\n"
        "    importlib.import_module(name)\n"
        "if 'utils.market_factor' in sys.modules:\n"
        "    assert sys.modules['utils.market_factor'].fcntl is None\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, *modules], cwd=REPO_ROOT, env=os.environ | _THREAD_LIMIT_ENV,
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize(
    "group",
    [pytest.param("signal-export", marks=pytest.mark.slow) if g == "signal-export" else g for g in PUBLIC_FCNTL_FREE_MODULE_GROUPS],
)
def test_public_modules_import_without_fcntl_in_fresh_subprocess(group: str) -> None:
    _run_fcntl_free_import_check(PUBLIC_FCNTL_FREE_MODULE_GROUPS[group])


def test_data_plane_modules_import_without_fcntl_when_present() -> None:
    """CB-2 / CB-8: single cold-start subprocess fcntl-free check for private data-plane modules."""
    present = [mod for mod in DATA_PLANE_FCNTL_FREE_MODULES if _module_exists_on_disk(mod)]
    if present:
        _run_fcntl_free_import_check(present)


def _is_win_symlink_privilege_error(exc: OSError) -> bool:
    return os.name == "nt" and getattr(exc, "winerror", None) == 1314


def _link_or_copy(src: Path, dst: Path) -> None:
    is_dir = src.is_dir()
    try:
        dst.symlink_to(src, target_is_directory=is_dir)
    except OSError as exc:
        if not _is_win_symlink_privilege_error(exc):
            raise
        if is_dir:
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(src, dst)


def test_public_whitelist_decoupled_from_private_data_plane_modules(tmp_path: Path) -> None:
    """CB-2: stripped public tree without datasets.py, duckdb_lock.py, or datasets.yaml works cleanly."""
    public_repo = tmp_path / "public_repo"
    pub_utils = public_repo / "utils"
    pub_slots_pkg = pub_utils / "slots"
    pub_jq = pub_utils / "jq_ashare_local"
    pub_slots_jq = public_repo / "slots" / "jq_ashare_local"
    for d in (pub_slots_pkg, pub_jq, pub_slots_jq):
        d.mkdir(parents=True)
    excluded_cfg = (REPO_ROOT / "config" / "markets" / "cn_equity" / "slots" / "datasets.yaml").resolve()
    for src in (REPO_ROOT / "config").rglob("*"):
        if src.is_file() and src.resolve() != excluded_cfg and "__pycache__" not in src.parts:
            dst = public_repo / "config" / src.relative_to(REPO_ROOT / "config")
            dst.parent.mkdir(parents=True, exist_ok=True)
            _link_or_copy(src, dst)
    assert not (public_repo / "config" / "markets" / "cn_equity" / "slots" / "datasets.yaml").exists()
    for entry in (REPO_ROOT / "utils").iterdir():
        if entry.name not in {"slots", "jq_ashare_local", "__pycache__"}:
            _link_or_copy(entry, pub_utils / entry.name)
    for entry in (REPO_ROOT / "utils" / "slots").iterdir():
        if entry.name not in {"datasets.py", "__init__.py", "__pycache__"}:
            _link_or_copy(entry, pub_slots_pkg / entry.name)
    shutil.copy2(REPO_ROOT / "utils" / "slots" / "__init__.py", pub_slots_pkg / "__init__.py")
    for entry in (REPO_ROOT / "utils" / "jq_ashare_local").glob("*.py"):
        if entry.name == "aux_features.py":
            shutil.copy2(entry, pub_jq / entry.name)
        else:
            _link_or_copy(entry, pub_jq / entry.name)
    _link_or_copy(REPO_ROOT / "slots" / "__init__.py", public_repo / "slots" / "__init__.py")
    _link_or_copy(REPO_ROOT / "slots" / "research.py", public_repo / "slots" / "research.py")
    for entry in (REPO_ROOT / "slots" / "jq_ashare_local").glob("*.py"):
        _link_or_copy(entry, pub_slots_jq / entry.name)

    script = (
        "from pathlib import Path; import sys\n"
        "pub = Path(sys.argv[2]).resolve()\n"
        "import utils.slots; assert Path(utils.slots.__file__).resolve().is_relative_to(pub)\n"
        "from utils.duckdb_lock import acquire_exclusive_write_conn\n"
        "with acquire_exclusive_write_conn(sys.argv[1]) as s: s.conn.execute('CREATE TABLE t AS SELECT 1 AS v')\n"
        "from utils.jq_ashare_local import aux_features as aux\n"
        "assert Path(aux.__file__).resolve().is_relative_to(pub) and aux._REGISTRY.fallback_used is True\n"
        "assert aux._source('valuation_daily', 'pe_ratio').clock == 'session_close'\n"
        "import pandas as pd\n"
        "from utils.slots import pit_manifest\n"
        "assert 'utils.slots.datasets' not in sys.modules\n"
        "assert pit_manifest.compute_pit_available_at_utc(pd.Series(['2024-03-20']), clock_kind='published', timezone='Asia/Shanghai').iloc[0] == pd.Timestamp('2024-03-20T16:00:00Z')\n"
        "try:\n"
        "    aux._source('security_master', 'end_date')\n"
        "except ValueError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('security_master must remain rejected in public fallback')\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | _THREAD_LIMIT_ENV
    proc = subprocess.run([sys.executable, "-c", script, str(tmp_path / "public_write.duckdb"), str(public_repo)], cwd=public_repo, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout
    if _module_exists_on_disk("utils.slots.datasets"):
        from utils.slots.datasets import load_dataset_manifest
        from utils.slots.pit_manifest import validate_manifest_aux_schema

        bars_manifest = REPO_ROOT / "config" / "markets" / "cn_equity_bars_v1" / "slots" / "datasets.yaml"
        if bars_manifest.is_file():
            assert validate_manifest_aux_schema(load_dataset_manifest(bars_manifest), expected_slot_id="cn_equity_bars")
        with pytest.raises(ValueError, match="DatasetManifest"):
            validate_manifest_aux_schema(object())  # type: ignore[arg-type]


def test_import_succeeds_without_fcntl_or_msvcrt_and_flock_diagnoses_cleanly() -> None:
    script = (
        "import sys\n"
        "for name in ('fcntl', 'msvcrt', '_posixsubprocess'):\n"
        "    sys.modules[name] = None\n"
        "from utils import file_lock\n"
        "try:\n"
        "    file_lock.flock(0, file_lock.LOCK_EX)\n"
        "except RuntimeError as exc:\n"
        "    assert 'fcntl' in str(exc) and 'msvcrt' in str(exc)\n"
        "else:\n"
        "    raise AssertionError('expected RuntimeError when no lock backend is available')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def _make_stateful_fake_msvcrt(monkeypatch):
    held_inodes: dict[tuple[int, int], set[int]] = {}
    fd_to_key: dict[int, tuple[int, int]] = {}
    events: list[tuple[int, int]] = []
    real_close = os.close

    def release(fd: int, key: tuple[int, int] | None) -> None:
        holders = held_inodes.get(key) if key is not None else None
        if holders:
            holders.discard(fd)
            if not holders:
                held_inodes.pop(key, None)

    def locking(fd: int, mode: int, nbytes: int) -> None:
        st = os.fstat(fd)
        key = (st.st_dev, st.st_ino)
        events.append((mode, nbytes))
        if mode == 0:
            release(fd, key)
            fd_to_key.pop(fd, None)
            return
        if held_inodes.get(key) and fd not in held_inodes[key]:
            raise OSError(errno.EACCES, "lock held")
        held_inodes.setdefault(key, set()).add(fd)
        fd_to_key[fd] = key

    def tracked_close(fd: int) -> None:
        release(fd, fd_to_key.pop(fd, None))
        real_close(fd)

    monkeypatch.setattr(os, "close", tracked_close)
    return SimpleNamespace(LK_UNLCK=0, LK_LOCK=1, LK_NBLCK=2, locking=locking), held_inodes, events


def test_local_outputs_and_stage_demo_work_without_posix_open_flags_or_fcntl(
    tmp_path: Path, monkeypatch
) -> None:
    fake_msvcrt, held_inodes, events = _make_stateful_fake_msvcrt(monkeypatch)
    monkeypatch.setattr(file_lock, "_fcntl", None)
    monkeypatch.setattr(file_lock, "_msvcrt", fake_msvcrt)
    monkeypatch.delattr(os, "O_DIRECTORY", raising=False)
    monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)

    out_dir = tmp_path / "demo_out"
    with reserve_output_directory(out_dir, overwrite=False):
        assert len(held_inodes) == 1
    assert not held_inodes

    with stage_demo_output(out_dir, overwrite=True) as staged:
        (staged / "artifact.txt").write_text("ok", encoding="utf-8")
        (staged / "summary.json").write_text('{"status": "ok"}\n', encoding="utf-8")
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "artifact.txt").read_text(encoding="utf-8") == "ok"

    symlink_target = tmp_path / "symlink_out"
    try:
        symlink_target.symlink_to(out_dir)
    except OSError as exc:
        if not _is_win_symlink_privilege_error(exc):
            raise
    else:
        with pytest.raises(ValueError, match="not a file or symlink"):
            with reserve_output_directory(symlink_target, overwrite=True):
                pass

    with output_lock(tmp_path, create=False) as missing_fd:
        assert missing_fd is None

    with managed_output(tmp_path, "win-lease") as (entry_dir, lease_fd):
        assert isinstance(lease_fd, int)
        assert (entry_dir / ".managed-output.json").is_file()
        assert held_inodes
    assert not held_inodes
    assert any(mode == fake_msvcrt.LK_UNLCK for mode, _ in events)


def test_stage_demo_output_never_publishes_a_staged_reserve_lock(
    tmp_path: Path, monkeypatch
) -> None:
    # Force the fallback that creates target/.reserve.lock on every platform.
    monkeypatch.delattr(os, "O_DIRECTORY", raising=False)
    monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)

    out_dir = tmp_path / "demo_out"
    with stage_demo_output(out_dir, overwrite=True) as staged:
        (staged / ".reserve.lock").write_text("staged", encoding="utf-8")
        (staged / "summary.json").write_text('{"status": "ok"}\n', encoding="utf-8")

    lock_path = out_dir / ".reserve.lock"
    assert lock_path.is_file() and lock_path.read_bytes() == b""
    assert (out_dir / "summary.json").is_file()


def test_managed_output_closes_entry_lock_before_rmtree_and_skips_active_reader(
    tmp_path: Path, monkeypatch
) -> None:
    from contextlib import ExitStack
    from utils import local_outputs as lo

    real_rmtree = lo.shutil.rmtree

    def windows_rmtree(path, *args, **kwargs):
        with (Path(path) / ".gc.lock").open("r+b") as lock_handle:
            try:
                file_lock.flock(lock_handle, file_lock.LOCK_EX | file_lock.LOCK_NB)
            except BlockingIOError as exc:
                raise PermissionError(13, "Windows: open lock cannot be deleted") from exc
            file_lock.flock(lock_handle, file_lock.LOCK_UN)
        with output_lock(tmp_path / "tmp", exclusive=True) as outer_fd:
            assert outer_fd is None
        return real_rmtree(path, *args, **kwargs)

    with monkeypatch.context() as patcher:
        patcher.setattr(lo.shutil, "rmtree", windows_rmtree)
        with managed_output(tmp_path, "cleanup-order") as (entry_dir, _fd):
            (entry_dir / "payload.txt").write_text("ok", encoding="utf-8")
        assert not entry_dir.exists()

    with ExitStack() as reader_stack:
        with managed_output(tmp_path, "active-reader") as (entry_dir, _fd):
            (entry_dir / "payload.txt").write_text("keep", encoding="utf-8")
            assert reader_stack.enter_context(output_lock(entry_dir)) is not None
        assert entry_dir.exists()
        assert (entry_dir / "payload.txt").read_text(encoding="utf-8") == "keep"


def test_subprocess_lease_kwargs_posix_and_windows(monkeypatch) -> None:
    monkeypatch.setattr(file_lock.os, "name", "posix")
    assert file_lock.subprocess_lease_kwargs((5, 7)) == {"pass_fds": (5, 7)}
    assert file_lock.subprocess_lease_kwargs(()) == {"pass_fds": ()}

    monkeypatch.setattr(
        file_lock.os,
        "set_handle_inheritable",
        lambda *_a: (_ for _ in ()).throw(AssertionError("should not set handle inheritable")),
        raising=False,
    )
    monkeypatch.setattr(file_lock.os, "name", "nt")
    assert file_lock.subprocess_lease_kwargs((5, 7)) == {}
    assert file_lock.subprocess_lease_kwargs(()) == {}


@pytest.mark.parametrize("conflict_errno", [errno.EACCES, errno.EDEADLK])
@pytest.mark.parametrize("open_mode", ["w+b", "a+b"])
def test_msvcrt_backend_zero_byte_seek_conflict_and_finally_unlock(
    tmp_path: Path, monkeypatch, conflict_errno: int, open_mode: str
) -> None:
    events: list[tuple[str, int, int, int, int]] = []
    held_by_other = False
    raise_io = False

    def fake_locking(fd: int, mode: int, nbytes: int) -> None:
        offset = os.lseek(fd, 0, os.SEEK_CUR)
        size = os.fstat(fd).st_size
        events.append(("locking", mode, nbytes, offset, size))
        if raise_io:
            raise OSError(errno.EIO, "disk failure")
        if mode == 2 and held_by_other:  # LK_NBLCK
            raise OSError(conflict_errno, "lock contention")

    fake_msvcrt = SimpleNamespace(LK_UNLCK=0, LK_LOCK=1, LK_NBLCK=2, locking=fake_locking)
    monkeypatch.setattr(file_lock, "_fcntl", None)
    monkeypatch.setattr(file_lock, "_msvcrt", fake_msvcrt)
    # Must never write before acquiring lock; simulate byte 0 already locked against writes.
    monkeypatch.setattr(
        file_lock.os,
        "write",
        lambda *_args: (_ for _ in ()).throw(PermissionError(errno.EACCES, "byte 0 locked")),
    )

    lock_path = tmp_path / "zero.lock"
    with lock_path.open(open_mode) as handle:
        assert lock_path.stat().st_size == 0
        with pytest.raises(RuntimeError, match="boom"):
            with file_lock.locked(handle, file_lock.LOCK_EX | file_lock.LOCK_NB):
                raise RuntimeError("boom")

        assert events == [
            ("locking", fake_msvcrt.LK_NBLCK, 1, 0, 0),
            ("locking", fake_msvcrt.LK_UNLCK, 1, 0, 0),
        ]

        events.clear()
        held_by_other = True
        with pytest.raises(BlockingIOError):
            file_lock.flock(handle, file_lock.LOCK_EX | file_lock.LOCK_NB)
        assert events == [("locking", fake_msvcrt.LK_NBLCK, 1, 0, 0)]

        events.clear()
        held_by_other = False
        raise_io = True
        with pytest.raises(OSError) as exc_info:
            file_lock.flock(handle, file_lock.LOCK_EX | file_lock.LOCK_NB)
        assert exc_info.value.errno == errno.EIO and not isinstance(exc_info.value, BlockingIOError)


def test_msvcrt_backend_blocking_retries_contention_and_stops_on_io_error(
    tmp_path: Path, monkeypatch
) -> None:
    calls: list[int] = []
    errors = [OSError(errno.EDEADLK, "still held"), OSError(errno.EACCES, "still held"), None]

    def fake_locking(_fd: int, mode: int, _nbytes: int) -> None:
        calls.append(mode)
        err = errors.pop(0)
        if err is not None:
            raise err

    fake_msvcrt = SimpleNamespace(LK_UNLCK=0, LK_LOCK=1, LK_NBLCK=2, locking=fake_locking)
    monkeypatch.setattr(file_lock, "_fcntl", None)
    monkeypatch.setattr(file_lock, "_msvcrt", fake_msvcrt)
    monkeypatch.setattr(file_lock.time, "sleep", lambda _s: None)

    with (tmp_path / "blocking.lock").open("w+b") as handle:
        file_lock.flock(handle, file_lock.LOCK_EX)
        assert calls == [1, 1, 1]

        calls.clear()
        errors[:] = [OSError(errno.EBADF, "bad fd")]
        with pytest.raises(OSError) as exc_info:
            file_lock.flock(handle, file_lock.LOCK_EX)
        assert exc_info.value.errno == errno.EBADF
        assert calls == [1]
        with pytest.raises(ValueError, match="Unsupported lock operation"):
            file_lock.flock(handle, 0)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX fcntl semantics")
@pytest.mark.parametrize("mode_name", ["exclusive", "shared"])
@pytest.mark.parametrize("release_mode", ["unlock", "close_only"])
def test_posix_cross_process_lock_semantics(
    tmp_path: Path, mode_name: str, release_mode: str
) -> None:
    lock_path = tmp_path / f"{mode_name}_{release_mode}.lock"
    hold_op = "LOCK_EX" if mode_name == "exclusive" else "LOCK_SH"
    holder_code = (
        "import sys\n"
        "from utils import file_lock\n"
        "op = getattr(file_lock, sys.argv[2])\n"
        "release_mode = sys.argv[3]\n"
        "f = open(sys.argv[1], 'a+', encoding='utf-8')\n"
        "file_lock.flock(f.fileno(), op)\n"
        "print('LOCKED', flush=True)\n"
        "sys.stdin.readline()\n"
        "if release_mode == 'unlock':\n"
        "    file_lock.flock(f.fileno(), file_lock.LOCK_UN)\n"
        "f.close()\n"
        "print('RELEASED', flush=True)\n"
        "sys.stdin.readline()\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", holder_code, str(lock_path), hold_op, release_mode],
        cwd=REPO_ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None and proc.stdin is not None
        assert proc.stdout.readline().strip() == "LOCKED"
        with lock_path.open("a+", encoding="utf-8") as probe:
            with pytest.raises(BlockingIOError):
                file_lock.flock(probe.fileno(), file_lock.LOCK_EX | file_lock.LOCK_NB)
            if mode_name == "shared":
                file_lock.flock(probe.fileno(), file_lock.LOCK_SH | file_lock.LOCK_NB)
                file_lock.flock(probe.fileno(), file_lock.LOCK_UN)
        proc.stdin.write("release\n")
        proc.stdin.flush()
        assert proc.stdout.readline().strip() == "RELEASED"
        # Verify release works while child process is still alive (covers close-without-LOCK_UN).
        with lock_path.open("a+", encoding="utf-8") as probe:
            file_lock.flock(probe.fileno(), file_lock.LOCK_EX | file_lock.LOCK_NB)
            file_lock.flock(probe.fileno(), file_lock.LOCK_UN)
        proc.stdin.write("exit\n")
        proc.stdin.flush()
        assert proc.wait(timeout=5) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_alignment_cycle_script_ignores_cwd_decoy_utils(tmp_path: Path) -> None:
    decoy_pkg = tmp_path / "utils"
    decoy_pkg.mkdir()
    (decoy_pkg / "__init__.py").write_text("", encoding="utf-8")
    (decoy_pkg / "file_lock.py").write_text(
        "raise RuntimeError('decoy cwd file_lock should never be imported')\n",
        encoding="utf-8",
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-m", "tools.alignment.alignment_cycle", "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize("os_name,expect_recheck", [("posix", True), ("nt", False)])
def test_windows_ingest_skip_and_worker_resource_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, os_name: str, expect_recheck: bool) -> None:
    import duckdb
    from tools.remote import contracts, manifest, pack, worker as worker_mod
    from backtest_and_analysis.bar_evaluation import ingest
    db, calls = tmp_path / f"{os_name}.duckdb", []
    duckdb.connect(str(db)).close()
    def _recheck(p: Path) -> Path:
        calls.append(Path(p))
        if not expect_recheck:
            raise PermissionError(errno.EACCES, "Access is denied", str(p))
        return Path(p)
    monkeypatch.setattr(ingest, "_validate_db_target_path", _recheck)
    monkeypatch.setattr(ingest, "os", SimpleNamespace(name=os_name))
    with ingest._write_transaction(db) as conn:
        assert conn.execute("SELECT 1").fetchone() == (1,)
    assert calls == ([db] if expect_recheck else [])
    if not expect_recheck:
        src, job = tmp_path / "src", tmp_path / "job"
        (src / "tools").mkdir(parents=True)
        (src / "tools" / "__init__.py").write_text("", encoding="utf-8")
        (src / "tools" / "t.py").write_text("print('ok')\n", encoding="utf-8")
        pack.pack_job(contracts.JobSpec(job_id="win-rss", command="python", argv=("tools/t.py",), executor="colab", source_hash="pending", binding_hash=None, profile_hash=None, output_context={"domain": "synthetic"}, date_window={"start": "2024-01-01", "feature_end": "2024-06-30", "label_end": "2024-07-15"}, created_at="2026-12-01T00:00:00+00:00", schema_version=contracts.SCHEMA_VERSION), src, job)
        monkeypatch.setattr(worker_mod, "resource", None)
        res = worker_mod.run_remote_job(job, local_mode=True, work_root=tmp_path / "work")
        assert manifest.read_result_bundle(Path(res["result_dir"]) / "bundle.json", verify_hash=True, root_dir=Path(res["result_dir"])).runtime_metadata["peak_rss_bytes"] == 0


_WIN32_RESERVED_CHECK_DIRS = (
    "slots",
    "utils",
    "tools",
    "backtest_and_analysis",
    "factor_synthesis",
    "factor_mining",
    "targets",
    "data_pipeline",
    "config",
    "examples",
    "tests",
)


def _find_reserved_windows_paths(
    root: Path, dirs: tuple[str, ...] = _WIN32_RESERVED_CHECK_DIRS
) -> list[str]:
    hits: list[str] = []
    for dirname in dirs:
        base = root / dirname
        if not base.exists():
            continue
        for path in base.rglob("*"):
            parts = path.relative_to(root).parts
            if "__pycache__" in parts or ".pytest_cache" in parts:
                continue
            if any(PureWindowsPath(part).is_reserved() for part in parts):
                hits.append(path.relative_to(root).as_posix())
    return sorted(hits)


def test_core_repo_paths_have_no_windows_reserved_names() -> None:
    assert _find_reserved_windows_paths(REPO_ROOT) == []


def test_windows_symlink_fallback_only_catches_winerror_1314(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_dir = tmp_path / "src_dir"
    (src_dir / "__pycache__").mkdir(parents=True)
    (src_dir / "__pycache__" / "ignored.pyc").write_bytes(b"pyc")
    (src_dir / "mod.py").write_text("x = 1\n", encoding="utf-8")
    src_file = tmp_path / "src.txt"
    src_file.write_text("hello", encoding="utf-8")

    def _raise_1314(self, target, target_is_directory=False):
        err = OSError(errno.EACCES, "A required privilege is not held by the client")
        err.winerror = 1314
        raise err

    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setattr(Path, "symlink_to", _raise_1314)
    dst_dir, dst_file = tmp_path / "dst_dir", tmp_path / "dst.txt"
    _link_or_copy(src_dir, dst_dir)
    _link_or_copy(src_file, dst_file)
    assert (dst_dir / "mod.py").read_text(encoding="utf-8") == "x = 1\n"
    assert not (dst_dir / "__pycache__").exists()
    assert dst_file.read_text(encoding="utf-8") == "hello"

    def _raise_eacces(self, target, target_is_directory=False):
        raise OSError(errno.EACCES, "permission denied")

    monkeypatch.setattr(Path, "symlink_to", _raise_eacces)
    with pytest.raises(OSError, match="permission denied"):
        _link_or_copy(src_file, tmp_path / "fail_nt.txt")

    monkeypatch.setattr(os, "name", "posix")
    monkeypatch.setattr(Path, "symlink_to", _raise_1314)
    with pytest.raises(OSError, match="privilege"):
        _link_or_copy(src_file, tmp_path / "fail_posix.txt")


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        pytest.param(
            (
                "jq_ashare_local/aux.py",
                "NUL.pyc",
                "LPT1.pyo",
                "jq_ashare_local/__pycache__/aux.cpython-312.pyc",
                "ok.py",
            ),
            ["slots/LPT1.pyo", "slots/NUL.pyc", "slots/jq_ashare_local/aux.py"],
            id="reviewer_sample_pyc_outside_cache_not_skipped",
        ),
        pytest.param(
            (
                "COM1/helper.py",
                ".pytest_cache/v/CON.txt",
                "jq_ashare_local/aux_features.py",
            ),
            ["slots/COM1/helper.py"],
            id="reserved_dir_caught_and_pytest_cache_ignored",
        ),
    ],
)
def test_reserved_names_guard_lexical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: tuple[str, ...], expected: list[str]
) -> None:
    (tmp_path / "slots").mkdir()
    monkeypatch.setattr(Path, "rglob", lambda self, pattern: iter(self / name for name in names))
    assert _find_reserved_windows_paths(tmp_path, ("slots",)) == expected


def test_native_signal_export_bytes_match_manifest_cross_platform(tmp_path: Path) -> None:
    """NERE-3242 P1-1: native signal_export on Windows/POSIX preserves exact UTF-8 LF bytes & sha256."""
    from dataclasses import asdict
    import hashlib
    import json
    import stat
    from factor_synthesis import BundleArtifactRef, StrategyBundle, StrategyFactorSpec, write_strategy_bundle
    from factor_synthesis.strategy_bundle import sha256_file
    from targets.signal_export.exporter import export_signal_artifacts
    from utils.slots import ExecutionProfile

    src = tmp_path / "src"
    src.mkdir()
    files = {
        "models/weights.json": json.dumps({"index": {"models": [{"train_end": "2023-02-24", "weights": {"alpha": 1.0}, "feature_names": ["alpha"]}]}, "metadata": {"method": "weighted_sum"}}) + "\n",
        "backtest/returns.csv": "date,net_return\n2023-03-01,0.01\n",
        "backtest/nav.csv": "date,nav\n2023-03-01,1.01\n",
        "provenance/execution_result.json": json.dumps({"schema_version": "execution_result.v1", "command": "factor-synthesis", "run_id": "r", "execution_id": "e", "config_sha256": "c" * 64, "metrics": {}, "artifacts": [], "execution": {"expected": 1, "completed": 1, "failed": 0, "errors": [], "status": "succeeded"}}),
    }
    src_map: dict[str, Path] = {}
    for rel, txt in files.items():
        fp = src / Path(rel).name
        fp.write_text(txt, encoding="utf-8")
        src_map[rel] = fp

    def _ref(rel: str, atype: str) -> BundleArtifactRef:
        return BundleArtifactRef(path=rel, sha256=sha256_file(src_map[rel]), artifact_type=atype, size_bytes=src_map[rel].stat().st_size)

    ep = ExecutionProfile(entry_price_field="close", exit_price_field="close", min_entry_offset_bars=0, exit_adjustment=0, return_unit="decimal", gap_rule="endpoints_only", boundary_policy="cross_session", allow_short=False, commission_bps=2.5, sell_tax_bps=0.0, slippage_bps=1.0, benchmark_instrument=None)
    bundle = StrategyBundle(
        strategy_id="win_native_byte_parity", slot_id="declarative_custom", slot_config_hash="1" * 64, calendar_hash="2" * 64,
        slot_data_fingerprint={"snapshot": "declarative_crypto"}, frequency="1d",
        factors=(StrategyFactorSpec(factor_id="alpha", factor_identity_hash="3" * 64, frequency="1d"),),
        synthesis_method="weighted_sum", model_artifacts=(_ref("models/weights.json", "model_bundle"),),
        preprocessing_params={"preprocess": {"alpha": "none"}}, random_seed=42,
        rebalance_config={"rebalance_freq": "weekly", "selection_mode": "top_k", "top_k": 2},
        execution_profile=asdict(ep), universe_filter={"use_dynamic_pools": False}, allow_short=False, benchmark_instrument=None,
        performance_summary={"annual_return": 0.14, "sharpe_ratio": 1.35, "max_drawdown": -0.07, "annual_turnover": 1.8},
        backtest_returns=_ref("backtest/returns.csv", "backtest_returns"), backtest_nav=_ref("backtest/nav.csv", "backtest_nav"),
        execution_result_ref="provenance/execution_result.json", execution_result_sha256=sha256_file(src_map["provenance/execution_result.json"]),
    )
    bdir = tmp_path / "bundle"
    write_strategy_bundle(bundle, bdir, source_files=src_map)
    out_dir = tmp_path / "signals"
    rows = [{"timestamp_utc": "2024-03-01T07:00:00Z", "session_id": "2024-03-01",
             "instrument_id": "000001.XSHE", "target_weight": 0.5}]
    manifest = export_signal_artifacts(bdir, out_dir, target_positions=rows, formats=("jsonl",))
    assert (out_dir / "deploy_manifest.json").is_file()
    for entry in manifest.artifacts:
        saved = (out_dir / entry.path).read_bytes()
        assert len(saved) == entry.size_bytes
        assert hashlib.sha256(saved).hexdigest() == entry.sha256
        if entry.path.endswith(".jsonl"):
            assert b"\r\n" not in saved
    if os.name == "posix":
        assert stat.S_IMODE((out_dir / "deploy_manifest.json").stat().st_mode) == 0o600


def test_native_snapshot_publish_and_anchored_write_cross_platform(tmp_path: Path) -> None:
    """NERE-3253 CB-7: native write_bytes_anchored, safe_cleanup_owned_dir, and snapshot publish work on Windows & POSIX."""
    import hashlib
    from tools.backtest_backends import snapshot
    from tools.remote.contracts import SnapshotFileEntry, SnapshotManifest
    from tools.remote.manifest import compute_manifest_content_sha256, write_snapshot_manifest
    from utils.protected_paths import safe_cleanup_owned_dir, write_bytes_anchored

    def _stage_snap(dst: Path, payload: bytes) -> Path:
        rel = "partitions/bars/part-0001.parquet"
        part = dst / rel
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(payload)
        sha = hashlib.sha256(payload).hexdigest()
        draft = SnapshotManifest(
            mode="general", snapshot_id="win_snap", content_sha256="0" * 64,
            files=(SnapshotFileEntry(relpath=rel, sha256=sha, size_bytes=len(payload), role="bars", table="bars"),),
            tables={"bars": {"relpath": rel, "sha256": sha, "role": "bars", "row_count": 1}},
            market_db_profile_hash=None, binding_hash=None,
            date_window={"start": "2026-01-01", "feature_end": "2026-01-02", "label_end": "2026-01-02"},
            pit_metadata={}, created_at="2026-01-01T00:00:00Z",
        )
        write_snapshot_manifest(dst / snapshot.MANIFEST_FILENAME, draft.__class__(**{**draft.__dict__, "content_sha256": compute_manifest_content_sha256(draft)}))
        return part

    # 1. Anchored write & protected-path refusal
    ro_file = tmp_path / "readonly.duckdb"
    ro_file.write_bytes(b"RO")
    out_file = tmp_path / "out" / "summary.json"
    assert write_bytes_anchored(out_file, b'{"ok":true}\n', protected=(ro_file,)) == out_file.resolve()
    assert out_file.read_bytes() == b'{"ok":true}\n'
    with pytest.raises(ValueError, match="overlaps protected"):
        write_bytes_anchored(ro_file, b"BAD", protected=(ro_file,))

    # 2. Owned-dir cleanup & unowned refusal
    rec_dir = tmp_path / "exec" / "execution_record"
    rec_dir.mkdir(parents=True)
    (rec_dir / "record.json").write_text("{}", encoding="utf-8")
    (rec_dir / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="unowned or unsafe"):
        safe_cleanup_owned_dir(rec_dir, controlled_root=tmp_path / "exec", protected=(), allowed_filenames=frozenset({"record.json"}))
    (rec_dir / "keep.txt").unlink()
    safe_cleanup_owned_dir(rec_dir, controlled_root=tmp_path / "exec", protected=(), allowed_filenames=frozenset({"record.json"}))
    assert not rec_dir.exists()

    # 3. Snapshot first publish, second safe replace, and 1-byte tamper refusal
    s1, s2, job = tmp_path / "s1", tmp_path / "s2", tmp_path / "job"
    live = job / "snapshot"
    _stage_snap(s1, b"PARQUET_V1")
    _stage_snap(s2, b"PARQUET_V2")
    snapshot._publish_staged_snapshot(s1, job, live)
    assert (live / "partitions/bars/part-0001.parquet").read_bytes() == b"PARQUET_V1"
    snapshot._publish_staged_snapshot(s2, job, live)
    assert (live / "partitions/bars/part-0001.parquet").read_bytes() == b"PARQUET_V2"
    (live / "partitions/bars/part-0001.parquet").write_bytes(b"XARQUET_V2")
    with pytest.raises(snapshot.SnapshotExportError, match="digest/size mismatch"):
        snapshot._publish_staged_snapshot(s1, job, live)
    assert not list(job.glob(".snapshot_publish_*"))


def test_native_builtin_and_whitelisted_strategy_loader_cross_platform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3253 CB-7: native strategy_loader resolves built-in & whitelisted external strategies on Windows & POSIX."""
    from tools.backtest_backends import strategy_loader as sl
    from tools.backtest_backends.crypto_perp_native import STRATEGIES_DIR as PERP_STRATEGIES_DIR
    from tools.backtest_backends.registry import BacktestBackendError

    # 1. Built-in strategy resolution & loading works without ALPHAKILN_STRATEGY_ROOTS.
    monkeypatch.delenv(sl.OPERATOR_STRATEGY_ROOTS_ENV, raising=False)
    res_builtin = sl.resolve_strategy("multi_event_hedge:MultiEventHedgeStrategy", builtin_dir=PERP_STRATEGIES_DIR)
    assert res_builtin.is_external is False and len(res_builtin.source_sha256) == 64
    cls_builtin = sl.load_strategy_class(res_builtin)
    assert cls_builtin.__name__ == "MultiEventHedgeStrategy"

    # 2. Whitelisted external strategy + params work; escalation & MCP disable fail closed.
    ext_root, outside = tmp_path / "ext_root", tmp_path / "outside"
    ext_root.mkdir()
    outside.mkdir()
    (ext_root / "win_strat.py").write_text("class WinStrat:\n    TAG = 'WIN_OK'\n", encoding="utf-8")
    pfile = tmp_path / "p.json"
    pfile.write_text('{"x": 1}\n', encoding="utf-8")
    monkeypatch.setenv(sl.OPERATOR_STRATEGY_ROOTS_ENV, str(ext_root))
    res_ext = sl.resolve_strategy("win_strat:WinStrat", pfile, builtin_dir=PERP_STRATEGIES_DIR)
    assert res_ext.is_external is True and sl.load_strategy_class(res_ext).TAG == "WIN_OK"
    assert sl.load_strategy_params(res_ext) == {"x": 1}
    with pytest.raises(BacktestBackendError, match="outside operator-authorized"):
        sl.resolve_allowed_strategy_roots([str(outside)])
    with sl.disable_external_strategy_loading():
        with pytest.raises(BacktestBackendError, match="disabled"):
            sl.resolve_strategy("win_strat:WinStrat", builtin_dir=PERP_STRATEGIES_DIR)


def test_native_win32_pin_directory_blocks_rename_until_exit(tmp_path: Path) -> None:
    """NERE-3253 R2 P0-1: real Windows kernel FILE_LIST_DIRECTORY without FILE_SHARE_DELETE blocks dir rename while allowing child I/O."""
    from utils.protected_paths import pin_directory_path

    if os.name != "nt":
        pytest.skip("requires Windows kernel FILE_SHARE_DELETE enforcement")
    pinned = tmp_path / "pinned_dir"
    pinned.mkdir()
    renamed = tmp_path / "renamed_dir"
    st = os.lstat(pinned)
    with pin_directory_path(pinned, expected=(st.st_dev, st.st_ino), label="win_pin") as (hid, verify_fn):
        assert hid == (st.st_dev, st.st_ino)
        verify_fn()
        with pytest.raises(OSError):
            os.rename(pinned, renamed)
        tmp_child, dst_child = pinned / "a.tmp", pinned / "a.txt"
        tmp_child.write_bytes(b"ok")
        os.replace(tmp_child, dst_child)
        assert dst_child.read_bytes() == b"ok"
        os.unlink(dst_child)
    os.rename(pinned, renamed)
    assert renamed.is_dir() and not pinned.exists()


def test_native_anchored_write_on_128_bit_file_id_volume(tmp_path: Path) -> None:
    """NERE-3253 R2 P1-2 (Reviewer verbatim): 128-bit st_ino Windows volumes match full-width file ID."""
    from utils.protected_paths import write_bytes_anchored

    if os.name != "nt" or os.lstat(tmp_path.resolve()).st_ino < (1 << 64):
        pytest.skip("requires a Windows temp volume with a 128-bit file ID")
    target = tmp_path / "summary.json"
    assert write_bytes_anchored(target, b"{}", protected=()) == target.resolve()
    assert target.read_bytes() == b"{}"


def test_native_signal_export_publish_replace_and_failure_preserves_prior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3267 (T2-C): real cross-platform signal_export first publish, safe replace, mid-publish failure rollback, and protected refusal."""
    from dataclasses import asdict
    import json
    from factor_synthesis import BundleArtifactRef, StrategyBundle, StrategyFactorSpec, write_strategy_bundle
    from factor_synthesis.strategy_bundle import sha256_file
    from targets._contracts.manifest import verify_deploy_manifest
    from targets._contracts.normalization import DEPLOY_MANIFEST_FILENAME, TARGET_ARTIFACT_INTEGRITY_FAILED, DeployTargetError
    from targets.signal_export import exporter as sig_exp
    from utils.slots import ExecutionProfile

    src = tmp_path / "src"
    src.mkdir()
    files = {
        "models/weights.json": json.dumps({"index": {"models": [{"train_end": "2023-02-24", "weights": {"alpha": 1.0}, "feature_names": ["alpha"]}]}, "metadata": {"method": "weighted_sum"}}) + "\n",
        "backtest/returns.csv": "date,net_return\n2023-03-01,0.01\n",
        "backtest/nav.csv": "date,nav\n2023-03-01,1.01\n",
        "provenance/execution_result.json": json.dumps({"schema_version": "execution_result.v1", "command": "factor-synthesis", "run_id": "r", "execution_id": "e", "config_sha256": "c" * 64, "metrics": {}, "artifacts": [], "execution": {"expected": 1, "completed": 1, "failed": 0, "errors": [], "status": "succeeded"}}),
    }
    src_map: dict[str, Path] = {}
    for rel, txt in files.items():
        fp = src / Path(rel).name
        fp.write_text(txt, encoding="utf-8")
        src_map[rel] = fp

    def _ref(rel: str, atype: str) -> BundleArtifactRef:
        return BundleArtifactRef(path=rel, sha256=sha256_file(src_map[rel]), artifact_type=atype, size_bytes=src_map[rel].stat().st_size)

    ep = ExecutionProfile(entry_price_field="close", exit_price_field="close", min_entry_offset_bars=0, exit_adjustment=0, return_unit="decimal", gap_rule="endpoints_only", boundary_policy="cross_session", allow_short=False, commission_bps=2.5, sell_tax_bps=0.0, slippage_bps=1.0, benchmark_instrument=None)
    bundle = StrategyBundle(
        strategy_id="win_native_publish_replace", slot_id="declarative_custom", slot_config_hash="1" * 64, calendar_hash="2" * 64,
        slot_data_fingerprint={"snapshot": "declarative_crypto"}, frequency="1d",
        factors=(StrategyFactorSpec(factor_id="alpha", factor_identity_hash="3" * 64, frequency="1d"),),
        synthesis_method="weighted_sum", model_artifacts=(_ref("models/weights.json", "model_bundle"),),
        preprocessing_params={"preprocess": {"alpha": "none"}}, random_seed=42,
        rebalance_config={"rebalance_freq": "weekly", "selection_mode": "top_k", "top_k": 2},
        execution_profile=asdict(ep), universe_filter={"use_dynamic_pools": False}, allow_short=False, benchmark_instrument=None,
        performance_summary={"annual_return": 0.14, "sharpe_ratio": 1.35, "max_drawdown": -0.07, "annual_turnover": 1.8},
        backtest_returns=_ref("backtest/returns.csv", "backtest_returns"), backtest_nav=_ref("backtest/nav.csv", "backtest_nav"),
        execution_result_ref="provenance/execution_result.json", execution_result_sha256=sha256_file(src_map["provenance/execution_result.json"]),
    )
    bdir = tmp_path / "bundle"
    write_strategy_bundle(bundle, bdir, source_files=src_map)

    ro_dir = tmp_path / "ro_protected"
    ro_dir.mkdir()
    bound_db = tmp_path / "bound_market.duckdb"
    bound_db.write_bytes(b"KEEP_DB")
    bound_wal = Path(f"{bound_db}.wal")
    bound_wal.write_bytes(b"KEEP_WAL")
    monkeypatch.setenv("QUANT_PROTECTED_READONLY_ROOTS", str(ro_dir))
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {"m1": str(bound_db)}}))

    rows_v1 = [{"timestamp_utc": "2024-03-01T07:00:00Z", "session_id": "2024-03-01", "instrument_id": "000001.XSHE", "target_weight": 0.4}]
    rows_v2 = [{"timestamp_utc": "2024-03-01T07:00:00Z", "session_id": "2024-03-01", "instrument_id": "000001.XSHE", "target_weight": 0.6}]
    rows_v3 = [{"timestamp_utc": "2024-03-01T07:00:00Z", "session_id": "2024-03-01", "instrument_id": "000001.XSHE", "target_weight": 0.8}]

    # Direct API blocks protected readonly root and bound DB/sidecar without writing.
    for bad in (ro_dir, ro_dir / "child", bound_db, bound_wal):
        with pytest.raises(DeployTargetError) as exc_info:
            sig_exp.export_signal_artifacts(bdir, bad, target_positions=rows_v1, formats=("jsonl",))
        assert exc_info.value.code == TARGET_ARTIFACT_INTEGRITY_FAILED
    assert not list(ro_dir.iterdir()) and bound_db.read_bytes() == b"KEEP_DB" and bound_wal.read_bytes() == b"KEEP_WAL"

    # 1. First publish (v1), 2. Safe replace (v2), 3. Mid-publish failure preserves verified v2 verbatim.
    out_dir = tmp_path / "signals_live"
    m1 = sig_exp.export_signal_artifacts(bdir, out_dir, target_positions=rows_v1, formats=("jsonl",), created_at_utc="2024-03-01T08:00:00Z")
    assert verify_deploy_manifest(out_dir).manifest_hash == m1.manifest_hash

    m2 = sig_exp.export_signal_artifacts(bdir, out_dir, target_positions=rows_v2, formats=("jsonl",), created_at_utc="2024-03-01T09:00:00Z")
    assert m2.manifest_hash != m1.manifest_hash
    v2_bytes = {name: (out_dir / name).read_bytes() for name in ("target_positions.jsonl", "trade_orders.jsonl", DEPLOY_MANIFEST_FILENAME)}

    real_replace = os.replace

    def _fail_orders(src: object, dst: object, **kw: object) -> None:
        if Path(str(dst)).name == "trade_orders.jsonl":
            raise OSError(errno.EIO, "injected failure")
        real_replace(src, dst, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(sig_exp.os, "replace", _fail_orders)
    with pytest.raises(DeployTargetError) as exc_info:
        sig_exp.export_signal_artifacts(bdir, out_dir, target_positions=rows_v3, formats=("jsonl",), created_at_utc="2024-03-01T10:00:00Z")
    assert exc_info.value.code == TARGET_ARTIFACT_INTEGRITY_FAILED
    for name, expected in v2_bytes.items():
        assert (out_dir / name).read_bytes() == expected
    assert verify_deploy_manifest(out_dir).manifest_hash == m2.manifest_hash
    assert not list(out_dir.glob(".signal_export_stage_*")) and not list(out_dir.glob(".signal_export_backup_*"))


@pytest.fixture(scope="module")
def _win_e2e_backtest_fixture(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Module-scoped synthetic crypto-perp DuckDB, declarative SlotConfig YAML, and v2 signal pack."""
    from dataclasses import asdict
    import json
    import duckdb
    import pandas as pd
    import yaml
    from factor_synthesis import BundleArtifactRef, StrategyBundle, StrategyFactorSpec, write_strategy_bundle
    from factor_synthesis.strategy_bundle import sha256_file
    from targets.signal_export.exporter import export_signal_artifacts
    from tools.agent_harness import cli as _harness_cli  # warm module imports in fixture setup
    from tools.agent_harness.handlers import backtest as _bt_handler, gates as _gates_handler
    from targets.jq_cloud import verifier as _jq_verifier
    from utils.bars.catalog import CatalogEntry, register_entry
    from utils.market_db import init_market_db, load_market_db_profile_yaml
    from slots.research import open_research_slot, resolve_research_slot
    from utils.session_calendar import SessionCalendar
    from utils.slots import ExecutionProfile

    assert _harness_cli is not None and _bt_handler is not None and _gates_handler is not None and _jq_verifier is not None
    root = tmp_path_factory.mktemp("win_bt_e2e")
    profile = load_market_db_profile_yaml(REPO_ROOT / "config/markets/crypto_binance_um_perp/database.yaml")
    cal = SessionCalendar("UTC_24X7", "2026-03-01", "2026-03-10")
    db_path = root / "perp_market.duckdb"
    init_market_db(db_path, profile)
    bars_df = pd.DataFrame([
        {"instrument_id": "SYNUSDT.BINANCE", "timestamp_utc": pd.Timestamp("2026-03-02T00:00:00Z"), "open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0, "volume": 1000.0},
        {"instrument_id": "SYNUSDT.BINANCE", "timestamp_utc": pd.Timestamp("2026-03-03T00:00:00Z"), "open": 101.0, "high": 104.0, "low": 100.0, "close": 103.0, "volume": 1200.0},
        {"instrument_id": "SYNUSDT.BINANCE", "timestamp_utc": pd.Timestamp("2026-03-04T00:00:00Z"), "open": 103.0, "high": 105.0, "low": 102.0, "close": 104.0, "volume": 1100.0},
    ])
    mark_df = pd.DataFrame([
        {"instrument_id": "SYNUSDT.BINANCE", "timestamp_utc": pd.Timestamp("2026-03-02T00:00:00Z"), "end_utc": pd.Timestamp("2026-03-03T00:00:00Z"), "mark_open": 100.0, "mark_high": 102.0, "mark_low": 99.0, "mark_close": 101.0, "index_close": 101.0},
        {"instrument_id": "SYNUSDT.BINANCE", "timestamp_utc": pd.Timestamp("2026-03-03T00:00:00Z"), "end_utc": pd.Timestamp("2026-03-04T00:00:00Z"), "mark_open": 101.0, "mark_high": 104.0, "mark_low": 100.0, "mark_close": 103.0, "index_close": 103.0},
        {"instrument_id": "SYNUSDT.BINANCE", "timestamp_utc": pd.Timestamp("2026-03-04T00:00:00Z"), "end_utc": pd.Timestamp("2026-03-05T00:00:00Z"), "mark_open": 103.0, "mark_high": 105.0, "mark_low": 102.0, "mark_close": 104.0, "index_close": 104.0},
    ])
    funding_df = pd.DataFrame([
        {"instrument_id": "SYNUSDT.BINANCE", "timestamp_utc": pd.Timestamp("2026-03-03T08:00:00Z"), "funding_rate": 0.0001},
    ])
    meta_df = pd.DataFrame([{
        "instrument_id": "SYNUSDT.BINANCE", "exchange": "BINANCE", "asset_class": "crypto",
        "calendar_id": cal.calendar_id, "timezone": "UTC", "point_value": 1.0,
        "qty_step": 0.01, "min_qty": 0.01, "min_notional": 0.0,
        "instrument_kind": "linear_perp", "venue": "BINANCE", "settlement_currency": "USDT", "pnl_model": "linear",
        "price_adjustment": "none",
    }])
    with duckdb.connect(str(db_path)) as conn:
        conn.register("_bars", bars_df)
        conn.register("_marks", mark_df)
        conn.register("_funding", funding_df)
        conn.register("_meta", meta_df)
        conn.execute("CREATE TABLE perp_bars_1d AS SELECT * FROM _bars")
        conn.execute("CREATE TABLE mark_and_index_bars AS SELECT * FROM _marks")
        conn.execute("CREATE TABLE funding_rates AS SELECT * FROM _funding")
        conn.execute("CREATE TABLE instrument_metadata AS SELECT * FROM _meta")
        register_entry(conn, CatalogEntry("1d", "perp_bars_1d", calendar_hash=cal.calendar_hash))

    slot_yaml = root / "perp_slot.yaml"
    slot_yaml.write_text(yaml.safe_dump({
        "schema_version": 1,
        "slot_id": "win_e2e_crypto_perp_1d",
        "market_domain": profile.market_domain,
        "calendar": {"provider": "pmc", "options": {"calendar_id": "UTC_24X7", "start": "2026-03-01", "end": "2026-03-10"}},
        "bar_feed": {
            "provider": "duckdb_table",
            "options": {
                "path": str(db_path), "table": "perp_bars_1d", "frequency": "1d", "timestamp_anchor": "bar_start",
                "source_timezone": "UTC", "volume_mode": "interval", "data_version": "win_e2e_v1",
                "column_mapping": {"timestamp_utc": "timestamp_utc", "instrument_id": "instrument_id", "open": "open", "high": "high", "low": "low", "close": "close", "volume": "volume"},
            },
        },
        "universe": {"provider": "static", "options": {"instruments": {"SYNUSDT.BINANCE": {"asset_class": "crypto", "currency": "USDT", "instrument_kind": "linear_perp", "qty_step": 0.01, "min_qty": 0.01}}}},
        "aux_features": {"provider": "none"},
        "microstructure": {"provider": "open"},
        "execution_profile": {"entry_price_field": "open", "exit_price_field": "open", "min_entry_offset_bars": 0, "exit_adjustment": 0, "return_unit": "decimal", "gap_rule": "endpoints_only", "boundary_policy": "cross_session"},
    }), encoding="utf-8")

    bindings_json = json.dumps({"market_dbs": {profile.db_id: str(db_path)}})
    old_bindings = os.environ.get("QUANT_DATA_BINDINGS")
    os.environ["QUANT_DATA_BINDINGS"] = bindings_json
    try:
        slot_cfg, slot_base = resolve_research_slot(str(slot_yaml), None, root)
        src = root / "bundle_src"
        src.mkdir()
        files = {
            "models/weights.json": json.dumps({"index": {"models": [{"train_end": "2026-02-28", "weights": {"alpha": 1.0}, "feature_names": ["alpha"]}]}, "metadata": {"method": "weighted_sum"}}) + "\n",
            "backtest/returns.csv": "date,net_return\n2026-03-02,0.01\n",
            "backtest/nav.csv": "date,nav\n2026-03-02,1.01\n",
            "provenance/execution_result.json": json.dumps({"schema_version": "execution_result.v1", "command": "factor-synthesis", "run_id": "r", "execution_id": "e", "config_sha256": "c" * 64, "metrics": {}, "artifacts": [], "execution": {"expected": 1, "completed": 1, "failed": 0, "errors": [], "status": "succeeded"}}),
        }
        src_map: dict[str, Path] = {}
        for rel, txt in files.items():
            fp = src / Path(rel).name
            fp.write_text(txt, encoding="utf-8")
            src_map[rel] = fp

        def _ref(rel: str, atype: str) -> BundleArtifactRef:
            return BundleArtifactRef(path=rel, sha256=sha256_file(src_map[rel]), artifact_type=atype, size_bytes=src_map[rel].stat().st_size)

        ep = ExecutionProfile(entry_price_field="open", exit_price_field="open", min_entry_offset_bars=0, exit_adjustment=0, return_unit="decimal", gap_rule="endpoints_only", boundary_policy="cross_session", allow_short=True, commission_bps=2.0, sell_tax_bps=0.0, slippage_bps=0.0, benchmark_instrument=None)
        bdir, pack_dir = root / "bundle", root / "signal_pack_v2"
        with open_research_slot(profile.db_id, slot_cfg, slot_base) as (slot_obj, _):
            bundle = StrategyBundle(
                strategy_id="win_backtest_cli_e2e", slot_id=slot_obj.slot_id, slot_config_hash=slot_obj.slot_config_hash,
                calendar_hash=slot_obj.calendar.calendar_hash, slot_data_fingerprint={"snapshot": "win_e2e"}, frequency="1d",
                factors=(StrategyFactorSpec(factor_id="alpha", factor_identity_hash="3" * 64, frequency="1d"),),
                synthesis_method="weighted_sum", model_artifacts=(_ref("models/weights.json", "model_bundle"),),
                preprocessing_params={"preprocess": {"alpha": "none"}}, random_seed=42,
                rebalance_config={"rebalance_freq": "daily", "selection_mode": "top_k", "top_k": 1},
                execution_profile=asdict(ep), universe_filter={"use_dynamic_pools": False}, allow_short=True, benchmark_instrument=None,
                performance_summary={"annual_return": 0.1, "sharpe_ratio": 1.0, "max_drawdown": -0.05, "annual_turnover": 1.0},
                backtest_returns=_ref("backtest/returns.csv", "backtest_returns"), backtest_nav=_ref("backtest/nav.csv", "backtest_nav"),
                execution_result_ref="provenance/execution_result.json", execution_result_sha256=sha256_file(src_map["provenance/execution_result.json"]),
            )
            write_strategy_bundle(bundle, bdir, source_files=src_map)
            export_signal_artifacts(
                bdir, pack_dir, market_db=profile.db_id, slot=slot_obj,
                target_positions=[
                    {"timestamp_utc": "2026-03-02T00:00:00Z", "session_id": "2026-03-02", "instrument_id": "SYNUSDT.BINANCE", "target_weight": 0.3},
                    {"timestamp_utc": "2026-03-03T00:00:00Z", "session_id": "2026-03-03", "instrument_id": "SYNUSDT.BINANCE", "target_weight": 0.5},
                ],
            )
    finally:
        if old_bindings is None:
            os.environ.pop("QUANT_DATA_BINDINGS", None)
        else:
            os.environ["QUANT_DATA_BINDINGS"] = old_bindings
    return {"db_path": db_path, "slot_yaml": slot_yaml, "pack_dir": pack_dir, "bindings_json": bindings_json}


def test_native_standard_backtest_cli_e2e_and_publish_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    _win_e2e_backtest_fixture: dict[str, Any],
) -> None:
    """NERE-3267 (T2-C): real cross-platform standard `backtest` CLI E2E (first run, replace, protected refusal) + gates/local_outputs/verifier."""
    import json
    from targets._contracts.alignment import AlignmentCheckItem, AlignmentReport
    from targets.jq_cloud import verifier as jq_verifier
    from tools.agent_harness import cli as harness_cli
    from tools.agent_harness.handlers import gates as gates_handler
    from utils.contracts.execution_record import read_execution_record
    from utils.local_outputs import write_json

    db_path = _win_e2e_backtest_fixture["db_path"]
    slot_yaml = _win_e2e_backtest_fixture["slot_yaml"]
    pack_dir = _win_e2e_backtest_fixture["pack_dir"]
    monkeypatch.setenv("QUANT_DATA_BINDINGS", _win_e2e_backtest_fixture["bindings_json"])

    rules_path = REPO_ROOT / "config/markets/crypto_binance_um_perp/rules.yaml"
    cfg_path = tmp_path / "bt_cfg.json"
    cfg_path.write_text(json.dumps({"backtest": {"rules_path": str(rules_path), "initial_capital": 100_000.0, "margin_mode": "isolated"}}), encoding="utf-8")
    out_root, json_out = tmp_path / "bt_out", tmp_path / "bt_result.json"

    # 1. Cold standard backtest CLI run (auto-routes to crypto_perp_native with real declarative slot YAML, zero mocks).
    rc1 = harness_cli.main([
        "backtest", "--bundle", str(pack_dir), "--slot", str(slot_yaml), "--config", str(cfg_path),
        "--output-root", str(out_root), "--json-out", str(json_out), "--run-id", "win_run1",
    ])
    p1 = json.loads(capsys.readouterr().out)
    assert rc1 == 0 and p1["ok"] is True and p1["backend"] == "crypto_perp_native" and p1["metrics"]["reused"] is False, p1.get("error")
    assert json.loads(json_out.read_text(encoding="utf-8"))["command"]["run_id"] == "win_run1"
    rec_path = next(a["path"] for a in p1["artifacts"] if a["artifact_type"] == "execution_record")
    assert read_execution_record(rec_path).fills.num_rows > 0

    # 2. Second run with updated config replaces outputs cleanly via anchored I/O.
    cfg_path.write_text(json.dumps({"backtest": {"rules_path": str(rules_path), "initial_capital": 150_000.0, "margin_mode": "isolated"}}), encoding="utf-8")
    rc2 = harness_cli.main([
        "backtest", "--bundle", str(pack_dir), "--slot", str(slot_yaml), "--config", str(cfg_path),
        "--output-root", str(out_root), "--json-out", str(json_out), "--run-id", "win_run2",
    ])
    p2 = json.loads(capsys.readouterr().out)
    assert rc2 == 0 and p2["ok"] is True and p2["backend"] == "crypto_perp_native" and p2["metrics"]["reused"] is False, p2.get("error")
    assert json.loads(json_out.read_text(encoding="utf-8"))["command"]["run_id"] == "win_run2"

    # 3. Protected DB sidecar target for --json-out fails closed with zero overwrite.
    db_wal = Path(f"{db_path}.wal")
    db_wal.write_bytes(b"KEEP_WAL_WIN")
    rc3 = harness_cli.main([
        "backtest", "--bundle", str(pack_dir), "--slot", str(slot_yaml), "--config", str(cfg_path),
        "--output-root", str(out_root), "--json-out", str(db_wal), "--run-id", "win_run3",
    ])
    p3 = json.loads(capsys.readouterr().out)
    assert rc3 == 2 and p3["ok"] is False and db_wal.read_bytes() == b"KEEP_WAL_WIN"

    # 4. Native cross-platform anchored writes in gates, jq_cloud verifier, and local_outputs.
    gate_target = tmp_path / "gate_native" / "res.json"
    auth, _ = gates_handler._write_authorized_json(gate_target, {"ok": True}, protected_inputs=())
    assert json.loads(gate_target.read_text(encoding="utf-8")) == {"ok": True}
    gates_handler._unlink_authorized_target(auth, protected_inputs=())
    assert not gate_target.exists()

    rep_dir = tmp_path / "rep_native"
    rep_dir.mkdir()
    jq_verifier._write_report(AlignmentReport("jq_cloud", True, "a" * 64, (AlignmentCheckItem("ok", True),), (), {}, 0.0, ""), rep_dir)
    assert (rep_dir / jq_verifier.ALIGNMENT_REPORT_FILENAME).is_file()

    lo_target = tmp_path / "lo_native.json"
    write_json(lo_target, {"status": "ok"})
    assert json.loads(lo_target.read_text(encoding="utf-8")) == {"status": "ok"}
    with pytest.raises(ValueError, match="overlaps protected"):
        write_json(db_wal, {"bad": True})
    assert db_wal.read_bytes() == b"KEEP_WAL_WIN"
