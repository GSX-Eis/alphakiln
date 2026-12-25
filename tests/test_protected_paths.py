"""Contract & security boundary tests for utils/protected_paths.py and all 6 callers (NERE-3236)."""
from __future__ import annotations

import errno
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from targets._contracts.normalization import TARGET_ARTIFACT_INTEGRITY_FAILED, DeployTargetError
from targets.jq_cloud import compiler as jq_compiler
from tools import _mcp_worker as mcp_worker
from tools.agent_harness import cli as harness_cli
from tools.agent_harness.handlers import backtest as bt_handler
from tools.agent_harness.handlers import deploy as deploy_handler
from tools.agent_harness.handlers import gates as gates_handler
from tools.agent_harness import neutralization_backfill as nb
from utils.market_db.research import check_synthesis_market_outputs
from utils.market_db.storage import market_db_sidecar_path
from utils.protected_paths import (
    collect_protected_readonly_paths,
    is_forbidden_exact_root,
    paths_overlap,
    safe_cleanup_owned_dir,
    validate_output_path,
    write_bytes_anchored,
)

# Construct volume mount paths via Path joining to stay compliant with Guard 4 / leak guard.
_VOL_ROOT = Path("/Volumes")
_VOL_DISK = _VOL_ROOT / "ExternalDisk"
_VOL_SUB = _VOL_DISK / "alphakiln_outputs" / "run_01"


# ---------------------------------------------------------------------------
# 1. Exact volume/filesystem root ban vs external volume subdir allow + synthesis.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("candidate", "expected"),
    [
        (Path("/"), True),
        (_VOL_ROOT, True),
        (_VOL_DISK, True),
        (_VOL_DISK / ".", True),
        (_VOL_SUB, False),
        (_VOL_DISK / "runs", False),
    ],
    ids=["fs_root", "volumes_root", "disk_root", "disk_root_dot", "disk_nested_sub", "disk_direct_sub"],
)
def test_exact_volume_root_ban_allows_subdirs(candidate: Path, expected: bool) -> None:
    assert is_forbidden_exact_root(candidate) is expected


@pytest.mark.parametrize("bad_root", [Path("/"), _VOL_ROOT, _VOL_DISK], ids=["fs_root", "volumes", "disk_root"])
def test_validate_output_path_rejects_exact_roots(bad_root: Path) -> None:
    with pytest.raises(ValueError, match="filesystem or volume root"):
        validate_output_path(bad_root, label="output_dir")


def test_external_volume_subdir_allowed_and_synthesis_subtree_compatible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulated external volume subdir passes validate_output_path and synthesis subtree check."""
    fake_ext_sub = _VOL_DISK / "runs" / "syn_01"
    real_sub = tmp_path / "sim_ext" / "runs" / "syn_01"
    real_sub.mkdir(parents=True)

    # _protected_output_paths must NOT contain exact mount or disk roots.
    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{}")
    protected = bt_handler._protected_output_paths({})
    assert all(p != _VOL_ROOT and not is_forbidden_exact_root(p) for p in protected)

    # Direct validate_output_path on a simulated external mount subdir (mocking resolve to real_sub).
    orig_resolve = Path.resolve

    def _fake_resolve(self: Path, *a: Any, **kw: Any) -> Path:
        if self == fake_ext_sub or fake_ext_sub in self.parents:
            rel = self.relative_to(fake_ext_sub)
            return orig_resolve(real_sub / rel, *a, **kw)
        return orig_resolve(self, *a, **kw)

    monkeypatch.setattr(Path, "resolve", _fake_resolve)
    out = validate_output_path(fake_ext_sub, label="output_dir", protected=protected)
    assert out == real_sub.resolve()

    # synthesis.py -> check_synthesis_market_outputs must allow external subdir and reject exact disk root.
    check_synthesis_market_outputs(
        None, {}, fake_ext_sub, fake_ext_sub / "returns",
        files=(fake_ext_sub / "summary.json",), directories=(fake_ext_sub,), protected=protected,
    )
    with pytest.raises(ValueError, match="filesystem or volume root"):
        check_synthesis_market_outputs(
            None, {}, _VOL_DISK, _VOL_DISK / "returns",
            directories=(_VOL_DISK,), protected=protected,
        )


# ---------------------------------------------------------------------------
# 2. Bidirectional readonly overlap, DB sidecars, and dual env vars
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sidecar_ext", ["", ".market_profile.json", ".wal", ".shm", ".tmp", ".journal"])
def test_bound_db_and_all_sidecars_and_parent_dir_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sidecar_ext: str,
) -> None:
    db_dir = tmp_path / "ro_db_dir"
    db_dir.mkdir()
    db_path = db_dir / "market.duckdb"
    db_path.write_bytes(b"KEEP_DB")
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {"m1": str(db_path)}}))
    protected = collect_protected_readonly_paths(include_env=True, include_env_bindings=True)

    target = Path(f"{db_path}{sidecar_ext}") if sidecar_ext else db_path
    with pytest.raises(ValueError, match="overlaps protected"):
        validate_output_path(target, label="--json-out", protected=protected, expect_dir=False)
    # Parent directory containing the bound DB must also be rejected (bidirectional containment).
    with pytest.raises(ValueError, match="overlaps protected"):
        validate_output_path(db_dir, label="--output-root", protected=protected, expect_dir=True)
    assert db_path.read_bytes() == b"KEEP_DB"


@pytest.mark.parametrize("env_var", ["QUANT_PROTECTED_READONLY_ROOTS", "QUANT_PROTECTED_ROOTS"])
def test_both_protected_root_env_vars_enforced_bidirectionally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env_var: str,
) -> None:
    ro_root = tmp_path / "ro_root"
    ro_root.mkdir()
    other_var = "QUANT_PROTECTED_ROOTS" if env_var == "QUANT_PROTECTED_READONLY_ROOTS" else "QUANT_PROTECTED_READONLY_ROOTS"
    monkeypatch.delenv(other_var, raising=False)
    monkeypatch.setenv(env_var, f"{tmp_path / 'other_ro'}{os.pathsep}{ro_root}")

    protected = collect_protected_readonly_paths(include_env=True)
    with pytest.raises(ValueError, match="overlaps protected"):
        validate_output_path(ro_root / "sub", label="output_dir", protected=protected)
    with pytest.raises(ValueError, match="overlaps protected"):
        validate_output_path(tmp_path, label="output_dir", protected=protected)


def test_malformed_env_bindings_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{not-valid-json")
    with pytest.raises(ValueError, match="Invalid QUANT_DATA_BINDINGS"):
        collect_protected_readonly_paths(include_env_bindings=True)


# ---------------------------------------------------------------------------
# 3. Parent symlink escape, file identity (hardlink), and stat fail-closed
# ---------------------------------------------------------------------------


def test_parent_symlink_escape_and_hardlink_identity_rejected(tmp_path: Path) -> None:
    ro_dir = tmp_path / "readonly"
    ro_dir.mkdir()
    secret = ro_dir / "input.json"
    secret.write_bytes(b"ORIGINAL")

    # Parent symlink pointing into readonly directory.
    sym_parent = tmp_path / "link_parent"
    sym_parent.symlink_to(ro_dir)
    with pytest.raises(ValueError, match="must not traverse a symlink"):
        validate_output_path(sym_parent / "nested" / "out.json", label="--json-out", protected=(ro_dir,), expect_dir=False)

    # Hardlink to protected file inside an otherwise unrelated directory.
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    hardlink = other_dir / "alias.json"
    os.link(secret, hardlink)
    assert paths_overlap(hardlink, secret) is True
    with pytest.raises(ValueError, match="overlaps protected"):
        validate_output_path(hardlink, label="--json-out", protected=(secret,), expect_dir=False)
    assert secret.read_bytes() == b"ORIGINAL"


def test_lstat_permission_error_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "locked" / "out"
    orig_lstat = os.lstat

    def _boom(path: Any, *a: Any, **kw: Any) -> os.stat_result:
        if Path(path) == target.parent:
            raise PermissionError(errno.EACCES, "denied", str(path))
        return orig_lstat(path, *a, **kw)

    monkeypatch.setattr(os, "lstat", _boom)
    with pytest.raises(ValueError, match="cannot verify symlink safety"):
        validate_output_path(target, label="output_dir")


# ---------------------------------------------------------------------------
# 4. Anchored cleanup ownership & anchored write boundary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("hazard", ["unowned_file", "subdir", "symlink", "hardlink_protected"])
def test_safe_cleanup_owned_dir_refuses_unowned_or_unsafe_entries(tmp_path: Path, hazard: str) -> None:
    exec_dir = tmp_path / "cache" / "run1"
    rec_dir = exec_dir / "record"
    rec_dir.mkdir(parents=True)
    (rec_dir / "record.json").write_text("{}", encoding="utf-8")

    protected_file = tmp_path / "ro_secret.json"
    protected_file.write_bytes(b"DO_NOT_DELETE")

    if hazard == "unowned_file":
        (rec_dir / "user_notes.txt").write_text("keep", encoding="utf-8")
    elif hazard == "subdir":
        (rec_dir / "nested").mkdir()
    elif hazard == "symlink":
        (rec_dir / "fills.parquet").symlink_to(protected_file)
    elif hazard == "hardlink_protected":
        os.link(protected_file, rec_dir / "fills.parquet")

    with pytest.raises(ValueError, match="unowned or unsafe"):
        safe_cleanup_owned_dir(
            rec_dir, controlled_root=exec_dir, protected=(protected_file,),
            allowed_filenames=bt_handler._OWNED_RECORD_FILENAMES, label="record_dir",
        )
    assert rec_dir.is_dir() and protected_file.read_bytes() == b"DO_NOT_DELETE"


def test_safe_cleanup_owned_dir_removes_valid_owned_record_and_anchored_write(tmp_path: Path) -> None:
    exec_dir = tmp_path / "cache" / "run_ok"
    rec_dir = exec_dir / "record"
    rec_dir.mkdir(parents=True)
    (rec_dir / "record.json").write_text("{}", encoding="utf-8")
    (rec_dir / "fills.parquet").write_bytes(b"ok")
    (rec_dir / ".record.json.abc.tmp").write_bytes(b"tmp")

    safe_cleanup_owned_dir(
        rec_dir, controlled_root=exec_dir, protected=(),
        allowed_filenames=bt_handler._OWNED_RECORD_FILENAMES, label="record_dir",
    )
    assert not rec_dir.exists() and exec_dir.is_dir()

    out_file = tmp_path / "anchored" / "sub" / "summary.json"
    written = write_bytes_anchored(out_file, b'{"ok": true}\n', protected=(), must_be_under=tmp_path / "anchored")
    assert written == out_file.resolve() and out_file.read_bytes() == b'{"ok": true}\n'


# ---------------------------------------------------------------------------
# 5. All 6 callers end-to-end boundary coverage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target_kind", ["config_file", "cfg_rules_file", "cfg_market_db_wal", "strategy_params"])
def test_backtest_post_parse_input_protection_refuses_overwrite_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target_kind: str,
) -> None:
    """Backtest validates --json-out against parsed config/rules/market_db/strategy_params before writing failure summary."""
    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{}")
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    rules_file = tmp_path / "rules.yaml"
    rules_file.write_text("schema_version: execution_rules.v1\n", encoding="utf-8")
    mdb_file = tmp_path / "custom_market.duckdb"
    mdb_file.write_bytes(b"MDB")
    mdb_wal = Path(f"{mdb_file}.wal")
    mdb_wal.write_bytes(b"KEEP_WAL")
    params_file = tmp_path / "params.json"
    params_file.write_text('{"k": 1}\n', encoding="utf-8")
    cfg_file = tmp_path / "bt.yaml"
    cfg_file.write_text(
        json.dumps({"backtest": {"rules_path": str(rules_file), "market_db": str(mdb_file), "timeout_sec": 0}}),
        encoding="utf-8",
    )

    target_map = {
        "config_file": (cfg_file, cfg_file.read_bytes()),
        "cfg_rules_file": (rules_file, rules_file.read_bytes()),
        "cfg_market_db_wal": (mdb_wal, b"KEEP_WAL"),
        "strategy_params": (params_file, params_file.read_bytes()),
    }
    json_out_target, expected_bytes = target_map[target_kind]
    out_root = tmp_path / "out"
    argv = [
        "backtest", "--bundle", str(bundle_dir), "--config", str(cfg_file),
        "--output-root", str(out_root), "--json-out", str(json_out_target),
    ]
    if target_kind == "strategy_params":
        argv.extend(["--strategy-params", str(params_file)])

    args = harness_cli.build_parser().parse_args(argv)
    res = bt_handler._handle_backtest(args)
    assert res.ok is False and res.exit_code != 0
    assert json_out_target.read_bytes() == expected_bytes
    assert not out_root.exists()


def test_backtest_rejects_volume_root_output_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{}")
    args = harness_cli.build_parser().parse_args([
        "backtest", "--bundle", str(tmp_path / "bundle"), "--output-root", str(_VOL_DISK),
    ])
    res = bt_handler._handle_backtest(args)
    assert res.ok is False and "filesystem or volume root" in res.error["message"]


def test_backtest_protects_resolved_strategy_source_from_json_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After resolving --strategy-ref, --json-out pointing to strategy source is rejected without overwrite."""
    from tools.backtest_backends.nautilus import adapter as na

    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{}")
    sroot = tmp_path / "strategies"
    sroot.mkdir()
    src = sroot / "sample_strat.py"
    src.write_text("class Sample:\n    pass\n", encoding="utf-8")
    orig_bytes = src.read_bytes()
    monkeypatch.setattr(na, "STRATEGIES_DIR", sroot)

    out_root = tmp_path / "out"
    args = harness_cli.build_parser().parse_args([
        "backtest", "--backend", "nautilus", "--bundle", str(tmp_path / "missing_bundle"),
        "--strategy-ref", "sample_strat:Sample", "--output-root", str(out_root), "--json-out", str(src),
    ])
    res = bt_handler._handle_backtest(args)
    assert res.ok is False and src.read_bytes() == orig_bytes and not out_root.exists()


def test_deploy_and_mcp_share_identical_output_validation_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI deploy and MCP export_strategy_dry_run reject the exact same volume root, symlink, env root, and input overlaps."""
    from tests.test_public_mcp import _make_minimal_signal_bundle

    bdir = _make_minimal_signal_bundle(tmp_path / "bundle")
    ro_env = tmp_path / "ro_env"
    ro_env.mkdir()
    monkeypatch.setenv("QUANT_PROTECTED_READONLY_ROOTS", str(ro_env))
    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{}")

    sym_dir = tmp_path / "sym_out"
    sym_dir.symlink_to(tmp_path / "real_target")
    (tmp_path / "real_target").mkdir()

    for bad_out in (_VOL_DISK, sym_dir / "child", ro_env / "sub", bdir):
        with pytest.raises(ValueError):
            deploy_handler.validate_export_output_dir(bad_out, target_name="signal_export", bundle_dir=bdir)
        mcp_res = mcp_worker._run_export_strategy_dry_run(
            {"bundle_dir": str(bdir), "target": "signal_export", "output_dir": str(bad_out)},
        )
        assert mcp_res["ok"] is False and mcp_res["exit_code"] == 2

    # Legitimate disjoint output succeeds identically in both.
    ok_out = tmp_path / "safe_export"
    assert deploy_handler.validate_export_output_dir(ok_out, target_name="signal_export", bundle_dir=bdir) == ok_out.resolve()
    mcp_ok = mcp_worker._run_export_strategy_dry_run(
        {"bundle_dir": str(bdir), "target": "signal_export", "output_dir": str(ok_out)},
    )
    assert mcp_ok["ok"] is True and mcp_ok["dry_run"] is True


def test_gates_rejects_volume_root_parent_symlink_and_env_readonly_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ro_env = tmp_path / "gate_ro"
    ro_env.mkdir()
    monkeypatch.setenv("QUANT_PROTECTED_READONLY_ROOTS", str(ro_env))
    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{}")

    real_out = tmp_path / "real_out"
    real_out.mkdir()
    sym_parent = tmp_path / "sym_gate_parent"
    sym_parent.symlink_to(real_out)

    assert gates_handler._is_writable_output_dir(_VOL_DISK) is False
    assert gates_handler._is_writable_output_dir(sym_parent / "run") is False
    assert gates_handler._is_writable_output_dir(ro_env / "run") is False
    assert gates_handler._is_writable_output_dir(real_out / "run") is True

    # Simulated external volume subdir passes gates exact-root + overlap checks.
    fake_ext_gate = _VOL_DISK / "runs" / "gate_01"
    orig_resolve = Path.resolve
    monkeypatch.setattr(
        Path, "resolve",
        lambda self, *a, **kw: orig_resolve(real_out / self.relative_to(fake_ext_gate), *a, **kw)
        if (self == fake_ext_gate or fake_ext_gate in self.parents)
        else orig_resolve(self, *a, **kw),
    )
    assert gates_handler._is_writable_output_dir(fake_ext_gate) is False  # unmounted non-existent parent
    monkeypatch.setattr(Path, "exists", lambda self: True if self == fake_ext_gate.parent else os.path.exists(self))
    monkeypatch.setattr(Path, "is_dir", lambda self: True if self == fake_ext_gate.parent else os.path.isdir(self))
    monkeypatch.setattr(os, "access", lambda p, m: True if Path(p) == fake_ext_gate.parent else True)
    assert gates_handler._is_writable_output_dir(fake_ext_gate) is True

    with pytest.raises(gates_handler._GateHandlerError):
        gates_handler._assert_authorized_write_target(_VOL_DISK / ".." / "x", protected_inputs=())
    with pytest.raises(gates_handler._GateHandlerError):
        gates_handler._assert_authorized_write_target(sym_parent / "out.json", protected_inputs=())


def test_jq_cloud_compiler_rejects_volume_root_symlink_env_root_and_parent_of_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bdir = tmp_path / "bundle_src"
    bdir.mkdir()
    ro_env = tmp_path / "jq_ro"
    ro_env.mkdir()
    monkeypatch.setenv("QUANT_PROTECTED_READONLY_ROOTS", str(ro_env))
    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{}")

    monkeypatch.setattr(jq_compiler, "resolve_verified_bundle_with_dir", lambda src, bundle_dir=None: (SimpleNamespace(), bdir))
    monkeypatch.setattr(jq_compiler, "collect_compilation_inputs", lambda *a, **kw: ([], SimpleNamespace()))

    sym_parent = tmp_path / "jq_sym"
    sym_parent.symlink_to(tmp_path)

    for bad_out in (_VOL_DISK, ro_env / "sub", tmp_path, sym_parent / "out"):
        with pytest.raises(DeployTargetError) as exc_info:
            jq_compiler.export_bundle(bdir, bad_out)
        assert exc_info.value.code == TARGET_ARTIFACT_INTEGRITY_FAILED


def test_neutralization_backfill_protects_sidecars_env_roots_and_allows_external_subdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    market_db = tmp_path / "market.duckdb"
    market_db.write_bytes(b"DUCK_FAKE")
    store_root = tmp_path / "store"
    store_root.mkdir()
    ro_new = tmp_path / "ro_new"
    ro_old = tmp_path / "ro_old"
    ro_new.mkdir(); ro_old.mkdir()
    monkeypatch.setenv("QUANT_PROTECTED_READONLY_ROOTS", str(ro_new))
    monkeypatch.setenv("QUANT_PROTECTED_ROOTS", str(ro_old))
    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{}")

    # Exact volume roots rejected; simulated external subdir NOT treated as protected.
    assert nb._is_protected_path(_VOL_ROOT) is True
    assert nb._is_protected_path(_VOL_DISK) is True
    assert nb._is_protected_path(_VOL_SUB / "res.duckdb") is False
    assert nb._is_protected_path(ro_new / "res.duckdb") is True
    assert nb._is_protected_path(ro_old / "res.duckdb") is True

    # market_db sidecars & parent symlink rejected by _validate_write_boundaries.
    sym_dir = tmp_path / "sym_nb"
    sym_dir.symlink_to(tmp_path)
    for bad_target, match in (
        (Path(f"{market_db}.wal"), "differ from read-only market_db"),
        (market_db_sidecar_path(market_db), "differ from read-only market_db"),
        (ro_new / "out.duckdb", "protected"),
        (ro_old / "out.duckdb", "protected"),
        (sym_dir / "out.duckdb", "protected"),
    ):
        with pytest.raises(ValueError, match=match):
            nb._validate_write_boundaries(bad_target, market_db=market_db, store_root=store_root)
