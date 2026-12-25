"""Contract and Spec-First counterexample tests for tools/backtest_backends."""
from __future__ import annotations

import ast, json, os, re, subprocess, sys, time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

import tools.backtest_backends.env as env_mod
from tools.backtest_backends import (
    BackendEnvironmentError, BackendNotImplementedError, BackendNotRegisteredError,
    ENV_ROOT_ENV_VAR, EXIT_CONFIG_ERROR, EXIT_RUNTIME_ERROR, EXIT_SUCCESS,
    FailureReason, VnpyBackendStub, check_env, compute_run_key, env_dir_for,
    get_backend, launch_backend, lease_env, repair_command_for, sha256_file, sync_env,
)
from utils.contracts.execution_record import BackendId

REPO_ROOT = Path(__file__).resolve().parents[1]
_HEX_A, _HEX_B, _HEX_C = "a" * 64, "b" * 64, "c" * 64

_FAKE_RUNNER_SRC = '''import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path
def _write_record(d: Path, bh: str, sh: str, bid: str, config_sha: str) -> None:
    import pyarrow as pa, pyarrow.parquet as pq
    d.mkdir(parents=True, exist_ok=True); ts, s, f = pa.timestamp("ns", tz="UTC"), pa.string(), pa.float64()
    tbls = {
        "fills": pa.table({k: pa.array([], type=t) for k, t in (("fill_id", s), ("timestamp_utc", ts), ("instrument_id", s),
            ("side", s), ("qty", f), ("price", f), ("multiplier", f), ("fee", f), ("leg_id", s), ("spread_group_id", s))}),
        "daily_positions": pa.table({"session_date": pa.array([], s), "instrument_id": pa.array([], s), "qty": pa.array([], f)}),
        "equity": pa.table({"timestamp_utc": pa.array([], ts), "session_date": pa.array([], s), "equity": pa.array([], f), "pnl": pa.array([], f)}),
        "costs": pa.table({"session_date": pa.array([], s), "commission": pa.array([], f), "slippage": pa.array([], f), "other": pa.array([], f)}),
        "cashflows": pa.table({k: pa.array([], type=t) for k, t in (("cashflow_id", s), ("timestamp_utc", ts),
            ("session_date", s), ("instrument_id", s), ("venue", s), ("kind", s), ("amount", f), ("currency", s), ("fx_rate_to_base", f))}),
    }
    meta = {}
    for n, t in tbls.items():
        p = d / f"{n}.parquet"; pq.write_table(t, p)
        meta[n] = {"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    (d / "record.json").write_text(json.dumps({"schema_version": "execution_record.v2", "bundle_hash": bh,
        "signal_file_sha256": "1"*64, "snapshot_manifest_sha256": sh, "backend_id": bid,
        "backend_version": "0.1.0-fake", "backend_config_sha256": config_sha, "tables": meta}), encoding="utf-8")
ap = argparse.ArgumentParser(); ap.add_argument("--job", required=True)
job = Path(ap.parse_args().job); spec = json.loads((job / "run_spec.json").read_text(encoding="utf-8"))
mode = spec["run_spec"].get("mode", "ok")
if mode == "sleep_with_grandchild":
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    (job / "grandchild.pid").write_text(str(child.pid), encoding="utf-8"); time.sleep(60); raise SystemExit(0)
if mode == "dump_env":
    (job / "observed.json").write_text(json.dumps({"cwd": os.getcwd(), "env": dict(os.environ)}), encoding="utf-8")
if mode == "exit_config": raise SystemExit(2)
if mode == "bad_record":
    out = Path(spec["output_record_dir"]); out.mkdir(parents=True, exist_ok=True)
    (out / "record.json").write_text("{broken", encoding="utf-8"); raise SystemExit(0)
cnt = job.parent / "run_count.txt"
cnt.write_text(str((int(cnt.read_text()) if cnt.exists() else 0) + 1), encoding="utf-8")
encoded = json.dumps(spec["run_spec"], sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
config_sha = "2"*64 if mode == "wrong_config" else hashlib.sha256(encoded.encode("utf-8")).hexdigest()
_write_record(Path(spec["output_record_dir"]), spec["bundle_hash"], spec["snapshot_manifest_sha256"], spec["backend_id"], config_sha)
'''


class _FakeAdapter:
    backend_id, implemented = BackendId.NAUTILUS, True
    def __init__(self, lockfile: Path, runner: Path, *, module_name: str | None = None) -> None:
        self._lockfile, self._runner, self._module = lockfile, runner, module_name
    def lockfile_path(self) -> Path: return self._lockfile
    def runner_source_path(self) -> Path: return self._runner
    def prepare_job(self, job_dir: Path, run_spec: Mapping[str, Any], inputs: Mapping[str, Path]) -> None:
        (job_dir / "inputs.json").write_text(json.dumps({k: str(v) for k, v in inputs.items()}), encoding="utf-8")
    def build_command(self, env_dir: Path, job_dir: Path) -> Sequence[str]:
        py = str(env_dir / "bin" / "python")
        return [py, "-m", self._module, "--job", str(job_dir)] if self._module else [py, str(self._runner), "--job", str(job_dir)]


def _make_fake_env(adapter: _FakeAdapter, env_root: Path, *, recorded_sha: str | None = None) -> Path:
    lock_sha = sha256_file(adapter.lockfile_path())
    target = env_dir_for(adapter.backend_id, lock_sha, env_root=env_root)
    (target / "bin").mkdir(parents=True, exist_ok=True)
    py_bin = target / "bin" / "python"
    py_bin.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    py_bin.chmod(0o755)
    (target / env_mod.ENV_META_FILENAME).write_text(
        json.dumps({"backend_id": adapter.backend_id.value, "lockfile_sha256": recorded_sha or lock_sha}), encoding="utf-8"
    )
    return target


def _run(adapter: Any, exec_dir: Path, env_root: Path | None, *, bundle: str = _HEX_A, mode: str = "ok", **kw: Any) -> Any:
    return launch_backend(adapter, execution_dir=exec_dir, bundle_hash=bundle, snapshot_manifest_sha256=_HEX_B,
                          run_spec={"mode": mode}, env_root=env_root, **kw)


@pytest.fixture()
def fake_setup(tmp_path: Path) -> tuple[_FakeAdapter, Path, Path]:
    lockfile, runner = tmp_path / "uv.lock", tmp_path / "fake_runner.py"
    lockfile.write_text("version = 1\n", encoding="utf-8"); runner.write_text(_FAKE_RUNNER_SRC, encoding="utf-8")
    return _FakeAdapter(lockfile, runner), tmp_path / "envs", tmp_path / "exec"


@pytest.mark.parametrize("case", ["missing", "mismatch_meta", "mismatch_prev_dir"])
def test_env_missing_or_mismatch_fail_closed_no_install(fake_setup: Any, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    adapter, env_root, exec_dir = fake_setup
    calls: list[Any] = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: calls.append(("run", a)))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: calls.append(("Popen", a)))
    if case == "mismatch_meta":
        _make_fake_env(adapter, env_root, recorded_sha=_HEX_C); expected = "backend_env_mismatch"
    elif case == "mismatch_prev_dir":
        _make_fake_env(adapter, env_root); adapter.lockfile_path().write_text("version = 2\n", encoding="utf-8"); expected = "backend_env_mismatch"
    else:
        expected = "backend_env_missing"
    chk = check_env(adapter, env_root=env_root)
    assert chk.status == expected and chk.repair_command == repair_command_for(adapter.backend_id)
    res = _run(adapter, exec_dir, env_root)
    assert (not res.ok) and res.exit_code == EXIT_CONFIG_ERROR and res.failure_reason == FailureReason(expected)
    assert res.repair_command == repair_command_for(adapter.backend_id) and calls == []


def test_timeout_kills_process_group_including_grandchild(fake_setup: Any) -> None:
    adapter, env_root, exec_dir = fake_setup
    _make_fake_env(adapter, env_root)
    res = _run(adapter, exec_dir, env_root, mode="sleep_with_grandchild", timeout_sec=0.35)
    assert (not res.ok) and res.exit_code == EXIT_RUNTIME_ERROR and res.failure_reason == FailureReason.BACKEND_TIMEOUT
    gpid = int((exec_dir / "job" / "grandchild.pid").read_text(encoding="utf-8").strip())
    for _ in range(10):
        try:
            os.kill(gpid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    pytest.fail(f"grandchild pid {gpid} survived process-group kill")


def test_subprocess_env_whitelist_and_cwd(fake_setup: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter, env_root, exec_dir = fake_setup
    _make_fake_env(adapter, env_root)
    monkeypatch.setenv("QUANT_DATA_BINDINGS", '{"db": "/secret/path.duckdb"}')
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-secret-token-value")
    monkeypatch.setenv(ENV_ROOT_ENV_VAR, str(env_root))
    assert _run(adapter, exec_dir, None, mode="dump_env").ok
    observed = json.loads((exec_dir / "job" / "observed.json").read_text(encoding="utf-8"))
    assert Path(observed["cwd"]).resolve() == exec_dir.resolve()
    assert "QUANT_DATA_BINDINGS" not in observed["env"] and "OPENAI_API_KEY" not in observed["env"]


def test_run_key_reuse_and_lockfile_invalidation(fake_setup: Any) -> None:
    adapter, env_root, exec_dir = fake_setup
    _make_fake_env(adapter, env_root)
    first = _run(adapter, exec_dir, env_root)
    assert first.ok and (not first.reused) and first.exit_code == EXIT_SUCCESS
    assert (exec_dir / "run_count.txt").read_text(encoding="utf-8") == "1"
    second = _run(adapter, exec_dir, env_root)
    assert second.ok and second.reused and second.run_key == first.run_key
    assert (exec_dir / "run_count.txt").read_text(encoding="utf-8") == "1"
    adapter.lockfile_path().write_text("version = 2\n", encoding="utf-8")
    _make_fake_env(adapter, env_root)
    third = _run(adapter, exec_dir, env_root)
    assert third.ok and (not third.reused) and third.run_key != first.run_key
    assert (exec_dir / "run_count.txt").read_text(encoding="utf-8") == "2"


@pytest.mark.parametrize("case", ["new_record", "cached_record"])
def test_record_config_must_match_parent_run_spec(fake_setup: Any, case: str) -> None:
    adapter, env_root, exec_dir = fake_setup
    _make_fake_env(adapter, env_root)
    if case == "new_record":
        res = _run(adapter, exec_dir, env_root, mode="wrong_config")
        assert res.failure_reason == FailureReason.RECORD_REJECTED
        assert "backend_config_sha256" in res.error
        assert not (exec_dir / "run_meta.json").exists()
    else:
        first = _run(adapter, exec_dir, env_root)
        assert first.ok
        record_json = first.record_dir / "record.json"
        raw = json.loads(record_json.read_text())
        record_json.write_text(json.dumps({**raw, "backend_config_sha256": _HEX_C}))
        res = _run(adapter, exec_dir, env_root)
        assert res.ok and not res.reused and res.run_key == first.run_key
        assert res.metadata.backend_config_sha256 == raw["backend_config_sha256"]


_EXEC_CALLS = frozenset({"run", "Popen", "call", "check_call", "check_output", "system", "popen"})
_CMD_RE, _PREFILTER_RE = re.compile(r"(?:^|\s)(?:uv\s+sync|uv\s+pip|pip3?\s+install)(?:\s|$)"), re.compile(r"\b(?:uv|pip3?)\b|--frozen")

def _str_consts(node: ast.AST) -> list[str]:
    return [n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)]

def test_static_no_uv_or_pip_install_outside_sync_env() -> None:
    if not (REPO_ROOT / ".git").exists():
        pytest.skip("requires a Git checkout")
    ls = subprocess.run(["git", "-C", str(REPO_ROOT), "ls-files", "--", "*.py"], capture_output=True, text=True, check=True)
    violations: list[str] = []
    for rel in sorted(p for p in ls.stdout.splitlines() if p and not p.startswith("tests/") and "/tests/" not in p):
        py_file = REPO_ROOT / rel
        if not py_file.is_file() or not _PREFILTER_RE.search(src := py_file.read_text(encoding="utf-8")):
            continue
        tree = ast.parse(src, filename=rel)
        parents = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
        bindings: dict[str, list[str]] = {}
        for node in ast.walk(tree):
            targets = node.targets if isinstance(node, ast.Assign) else ([node.target] if isinstance(node, ast.AnnAssign) and node.value else [])
            if targets and (val := getattr(node, "value", None)) is not None and (rhs := _str_consts(val)):
                for t in targets:
                    if isinstance(t, ast.Name):
                        bindings.setdefault(t.id, []).extend(rhs)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func.attr if isinstance(node.func, ast.Attribute) else (node.func.id if isinstance(node.func, ast.Name) else "")
            if fn not in _EXEC_CALLS:
                continue
            strs = _str_consts(node) + [s for sub in (*node.args, *(kw.value for kw in node.keywords))
                                        for n in ast.walk(sub) if isinstance(n, ast.Name) for s in bindings.get(n.id, ())]
            if not (any(s == "uv" or _CMD_RE.search(s) for s in strs) or ("sync" in strs and "--frozen" in strs)
                    or (("pip" in strs or "pip3" in strs) and "install" in strs)):
                continue
            enclosing, cur = [], node
            while cur is not None:
                if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    enclosing.append(cur.name)
                cur = parents.get(cur)
            if not (rel == "tools/backtest_backends/env.py" and "sync_env" in enclosing):
                violations.append(f"{rel}:{node.lineno}")
    assert violations == [], f"Forbidden uv/pip install subprocess calls found: {violations}"


@pytest.mark.parametrize(("folder", "args"), [
    ("tools", 'cmd = ["pip", "install", "example"]\nsubprocess.run(cmd)'),
    ("factors", 'subprocess.run(["pip", "install", "example"])'),
])
def test_install_guard_detects_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: str, args: str) -> None:
    source = tmp_path / folder / "bad.py"
    source.parent.mkdir(); source.write_text("import subprocess\n" + args + "\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "--", str(source)], check=True)
    scan = test_static_no_uv_or_pip_install_outside_sync_env
    monkeypatch.setitem(scan.__globals__, "REPO_ROOT", tmp_path)
    with pytest.raises(AssertionError, match="bad.py"):
        scan()


def test_vnpy_backend_raises_not_implemented_fail_closed(tmp_path: Path) -> None:
    for call in (lambda: get_backend(BackendId.VNPY), lambda: get_backend("vnpy"), lambda: VnpyBackendStub().lockfile_path(),
                 lambda: check_env(BackendId.VNPY, env_root=tmp_path), lambda: sync_env(BackendId.VNPY, env_root=tmp_path),
                 lambda: _run(BackendId.VNPY, tmp_path / "exec", tmp_path)):
        with pytest.raises(BackendNotImplementedError):
            call()
    with pytest.raises(BackendNotRegisteredError):
        get_backend("nonexistent_backend")

def test_sync_env_fails_when_uv_missing(fake_setup: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter, env_root, _ = fake_setup
    monkeypatch.setattr("tools.backtest_backends.env.shutil.which", lambda _name: None)
    with pytest.raises(BackendEnvironmentError, match="uv executable not found"):
        sync_env(adapter, env_root=env_root)


def _patch_fake_uv(monkeypatch: pytest.MonkeyPatch, *, check_argv: bool = False) -> None:
    monkeypatch.delenv(ENV_ROOT_ENV_VAR, raising=False)
    monkeypatch.setattr("tools.backtest_backends.env.shutil.which", lambda _: "/fake/uv")
    def fake_uv(argv: Sequence[str], *, env: Mapping[str, str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if check_argv:
            assert list(argv) == ["/fake/uv", "sync", "--frozen", "--no-dev"] and len(kwargs["pass_fds"]) == 1
        py = Path(env["UV_PROJECT_ENVIRONMENT"]) / "bin" / "python"
        py.parent.mkdir(); py.symlink_to(sys.executable)
        return subprocess.CompletedProcess(argv, 0, "", "")
    monkeypatch.setattr(subprocess, "run", fake_uv)

def test_sync_managed_env(fake_setup: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter, _, _ = fake_setup; _patch_fake_uv(monkeypatch, check_argv=True)
    synced = sync_env(adapter, task_root=tmp_path); assert synced.status == "ok"
    with lease_env(adapter, task_root=tmp_path) as (chk, lease_fd):
        assert chk.status == "ok" and isinstance(lease_fd, int) and chk.env_dir.name == f"backtest-env-{adapter.backend_id.value}-{synced.lockfile_sha256[:16]}"

def test_lease_env_binds_single_lockfile_read(fake_setup: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter, _, _ = fake_setup; _patch_fake_uv(monkeypatch)
    monkeypatch.setattr(env_mod, "sha256_file", lambda _p: _HEX_A)
    assert sync_env(adapter, task_root=tmp_path).status == "ok"
    reads: list[str] = []
    monkeypatch.setattr(env_mod, "sha256_file", lambda _p: (reads.append(_HEX_A if not reads else _HEX_B), reads[-1])[1])
    with lease_env(adapter, task_root=tmp_path) as (chk, lease_fd):
        assert chk.status == "ok" and isinstance(lease_fd, int) and chk.lockfile_sha256 == _HEX_A and chk.env_dir.name.endswith(_HEX_A[:16]) and len(reads) == 1

def test_lease_env_never_ok_without_lease(fake_setup: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter, _, _ = fake_setup; _patch_fake_uv(monkeypatch)
    real, fired = env_mod._check_target, []
    def racing(*args: Any) -> Any:
        if not fired:
            fired.append(1); sync_env(adapter, task_root=tmp_path)
        return real(*args)
    monkeypatch.setattr(env_mod, "_check_target", racing)
    with lease_env(adapter, task_root=tmp_path) as (chk, lease_fd):
        assert fired and chk.status == "backend_env_missing" and lease_fd is None and chk.repair_command == repair_command_for(adapter.backend_id)


@pytest.mark.parametrize("next_bundle", [_HEX_A, _HEX_C])
def test_failed_run_cannot_replace_reusable_record(fake_setup: Any, next_bundle: str) -> None:
    adapter, env_root, exec_dir = fake_setup; _make_fake_env(adapter, env_root)
    adapter.runner_source_path().write_text(_FAKE_RUNNER_SRC + '\nif mode == "fail_after_record": raise SystemExit(3)\n', encoding="utf-8")
    first = _run(adapter, exec_dir, env_root, bundle=_HEX_A, mode="ok")
    assert first.ok
    assert _run(adapter, exec_dir, env_root, bundle=next_bundle, mode="fail_after_record").exit_code == EXIT_RUNTIME_ERROR
    again = _run(adapter, exec_dir, env_root, bundle=_HEX_A, mode="ok")
    assert again.ok and again.metadata is not None and again.metadata.bundle_hash == _HEX_A
    assert again.metadata.backend_config_sha256 == first.metadata.backend_config_sha256

def test_reject_record_for_wrong_bundle(fake_setup: Any) -> None:
    adapter, env_root, exec_dir = fake_setup; _make_fake_env(adapter, env_root)
    adapter.runner_source_path().write_text(_FAKE_RUNNER_SRC.replace('spec["bundle_hash"]', repr(_HEX_C)), encoding="utf-8")
    assert _run(adapter, exec_dir, env_root).failure_reason == FailureReason.RECORD_REJECTED


def test_nonexecutable_backend_python(fake_setup: Any) -> None:
    adapter, env_root, exec_dir = fake_setup
    (_make_fake_env(adapter, env_root) / "bin" / "python").chmod(0o644)
    r = _run(adapter, exec_dir, env_root)
    assert r.exit_code == EXIT_CONFIG_ERROR and r.repair_command == repair_command_for(adapter.backend_id)
    assert r.failure_reason in {FailureReason.BACKEND_ENV_MISSING, FailureReason.BACKEND_ENV_MISMATCH}

@pytest.mark.parametrize("mode,expected_reason,expected_exit", [
    ("exit_config", FailureReason.BACKEND_FAILED, EXIT_CONFIG_ERROR), ("bad_record", FailureReason.RECORD_REJECTED, EXIT_RUNTIME_ERROR),
])
def test_launcher_error_classification(fake_setup: Any, mode: str, expected_reason: FailureReason, expected_exit: int) -> None:
    adapter, env_root, exec_dir = fake_setup; _make_fake_env(adapter, env_root)
    res = _run(adapter, exec_dir, env_root, mode=mode)
    assert (not res.ok) and res.failure_reason == expected_reason and res.exit_code == expected_exit


@pytest.mark.parametrize("backend_kind", [
    pytest.param("fake", id="fake"),
    pytest.param(BackendId.VNPY, marks=pytest.mark.skip(reason="vnpy backend is a Phase-1 placeholder; un-skip when implemented"), id="vnpy"),
])
def test_adapter_contract_parametrized(fake_setup: Any, backend_kind: str | BackendId) -> None:
    adapter, env_root, exec_dir = fake_setup
    exec_dir.mkdir(parents=True, exist_ok=True)
    mod_runner = exec_dir / "fake_backend_runner.py"
    mod_runner.write_text(_FAKE_RUNNER_SRC, encoding="utf-8")
    target = _FakeAdapter(adapter.lockfile_path(), mod_runner, module_name="fake_backend_runner") if backend_kind == "fake" else get_backend(backend_kind)
    _make_fake_env(target, env_root)
    key = compute_run_key(bundle_hash=_HEX_A, snapshot_manifest_sha256=_HEX_B, run_spec={"mode": "ok"},
                          lockfile_sha256=sha256_file(target.lockfile_path()), runner_source_sha256=sha256_file(target.runner_source_path()))
    res = _run(target, exec_dir, env_root)
    assert res.ok and res.run_key == key and res.metadata is not None


def test_nere3272_protocol_split_and_unified_cache_digest_invalidation(tmp_path: Path) -> None:
    """NERE-3272 Spec-First #3: adapter protocols split cleanly and 1-byte source edits invalidate unified run_key."""
    from tools.backtest_backends import (
        BacktestBackendError, InProcessBackendAdapter, SubprocessBackendAdapter,
        compute_adapter_run_key, compute_runner_source_sha256,
    )
    from tools.backtest_backends.crypto_perp_native import CryptoPerpNativeBackendAdapter
    from tools.backtest_backends.nautilus.adapter import NautilusBackendAdapter

    cp_adp = CryptoPerpNativeBackendAdapter()
    na_adp = NautilusBackendAdapter()
    assert isinstance(cp_adp, InProcessBackendAdapter)
    assert not isinstance(cp_adp, SubprocessBackendAdapter)
    assert not hasattr(cp_adp, "build_command")
    assert isinstance(na_adp, SubprocessBackendAdapter)
    assert not isinstance(na_adp, InProcessBackendAdapter)
    with pytest.raises(BacktestBackendError, match="in-process"):
        launch_backend(
            cp_adp, execution_dir=tmp_path / "exec_cp",
            bundle_hash=_HEX_A, snapshot_manifest_sha256=_HEX_B, run_spec={"mode": "ok"},
        )

    # Copy all 4 runner_source_paths into tmp_path and mutate 1 byte of each to verify unified run_key invalidation.
    src_copies: dict[str, Path] = {}
    for orig in cp_adp.runner_source_paths():
        dst = tmp_path / orig.name
        dst.write_bytes(orig.read_bytes())
        src_copies[orig.name] = dst
    assert set(src_copies) == {"engine.py", "strategy.py", "_l2_stream.py", "_slippage.py"}

    class _CopyAdapter:
        backend_id, implemented, in_process = BackendId.CRYPTO_PERP_NATIVE, True, True
        def runner_source_path(self) -> Path: return src_copies["engine.py"]
        def runner_source_paths(self) -> tuple[Path, ...]:
            return tuple(src_copies[n] for n in ("engine.py", "strategy.py", "_l2_stream.py", "_slippage.py"))

    copy_adp = _CopyAdapter()
    base_sha = compute_runner_source_sha256(copy_adp)
    assert base_sha == cp_adp.runner_source_sha256()
    base_key = compute_adapter_run_key(
        copy_adp, bundle_hash=_HEX_A, snapshot_manifest_sha256=_HEX_B,
        run_spec={"mode": "ok"}, lockfile_sha256=_HEX_C,
    )
    for target_name in ("_l2_stream.py", "_slippage.py", "strategy.py", "engine.py"):
        orig_bytes = src_copies[target_name].read_bytes()
        try:
            src_copies[target_name].write_bytes(orig_bytes + b"\n")
            new_key = compute_adapter_run_key(
                copy_adp, bundle_hash=_HEX_A, snapshot_manifest_sha256=_HEX_B,
                run_spec={"mode": "ok"}, lockfile_sha256=_HEX_C,
            )
            assert new_key != base_key, f"1-byte edit to {target_name} failed to invalidate run_key"
        finally:
            src_copies[target_name].write_bytes(orig_bytes)


def test_nere3272_r1_p1_2_backend_env_rejects_in_process_backend(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """NERE-3272 R1 P1-2: check_env/sync_env/lease_env and CLI backend-env sync return controlled errors for in-process backends."""
    from tools.agent_harness import cli, runner

    with pytest.raises(BackendEnvironmentError, match="in-process"):
        check_env(BackendId.CRYPTO_PERP_NATIVE, env_root=tmp_path / "envs")
    with pytest.raises(BackendEnvironmentError, match="in-process"):
        sync_env(BackendId.CRYPTO_PERP_NATIVE, env_root=tmp_path / "envs")
    with pytest.raises(BackendEnvironmentError, match="in-process"):
        with lease_env(BackendId.CRYPTO_PERP_NATIVE, env_root=tmp_path / "envs"):
            pass

    rc = cli.main([
        "backend-env", "sync", "crypto_perp_native",
        "--output-root", str(tmp_path / "out"),
    ])
    payload = json.loads(capsys.readouterr().out)
    assert rc == runner.EXIT_PRECONDITION
    assert payload["ok"] is False
    assert payload["error"]["message"]
