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
from tools.agent_harness.handlers import _backtest_config as bt_cfg, _backtest_executors as bt_exec, backtest as bt_handler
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
    protected = bt_cfg._protected_output_paths({})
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


@pytest.mark.parametrize("hazard", ["unowned_file", "hidden_tmp", "subdir", "symlink", "hardlink_protected"])
def test_safe_cleanup_owned_dir_refuses_unowned_or_unsafe_entries(tmp_path: Path, hazard: str) -> None:
    exec_dir = tmp_path / "cache" / "run1"
    rec_dir = exec_dir / "record"
    rec_dir.mkdir(parents=True)
    (rec_dir / "record.json").write_text("{}", encoding="utf-8")

    protected_file = tmp_path / "ro_secret.json"
    protected_file.write_bytes(b"DO_NOT_DELETE")

    if hazard == "unowned_file":
        (rec_dir / "user_notes.txt").write_text("keep", encoding="utf-8")
    elif hazard == "hidden_tmp":
        (rec_dir / ".stray.tmp").write_text("keep", encoding="utf-8")
    elif hazard == "subdir":
        (rec_dir / "nested").mkdir()
    elif hazard == "symlink":
        (rec_dir / "fills.parquet").symlink_to(protected_file)
    elif hazard == "hardlink_protected":
        os.link(protected_file, rec_dir / "fills.parquet")

    with pytest.raises(ValueError, match="unowned or unsafe|protected identity"):
        safe_cleanup_owned_dir(
            rec_dir, controlled_root=exec_dir, protected=(protected_file,),
            allowed_filenames=bt_exec._OWNED_RECORD_FILENAMES, label="record_dir",
        )
    assert rec_dir.is_dir() and protected_file.read_bytes() == b"DO_NOT_DELETE"


def test_safe_cleanup_owned_dir_removes_valid_owned_record_and_anchored_write(tmp_path: Path) -> None:
    exec_dir = tmp_path / "cache" / "run_ok"
    rec_dir = exec_dir / "record"
    rec_dir.mkdir(parents=True)
    (rec_dir / "record.json").write_text("{}", encoding="utf-8")
    (rec_dir / "fills.parquet").write_bytes(b"ok")

    safe_cleanup_owned_dir(
        rec_dir, controlled_root=exec_dir, protected=(),
        allowed_filenames=bt_exec._OWNED_RECORD_FILENAMES, label="record_dir",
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
    """CLI deploy and MCP export-strategy --dry-run reject the exact same volume root, symlink, env root, and input overlaps."""
    from tests.test_public_mcp import _make_minimal_signal_bundle

    bdir = _make_minimal_signal_bundle(tmp_path / "bundle")
    ro_env = tmp_path / "ro_env"
    ro_env.mkdir()
    monkeypatch.setenv("QUANT_PROTECTED_READONLY_ROOTS", str(ro_env))
    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{}")

    sym_dir = tmp_path / "sym_out"
    sym_dir.symlink_to(tmp_path / "real_target")
    (tmp_path / "real_target").mkdir()

    def _run_mcp_dry(out_path: Path) -> dict[str, object]:
        return mcp_worker._handle_request({
            "entrypoint": "agent_harness",
            "cwd": str(tmp_path),
            "env": dict(os.environ),
            "argv": [
                "export-strategy", f"--bundle-dir={bdir}", "--target=signal_export",
                f"--output-dir={out_path}", "--dry-run",
            ],
        })

    for bad_out in (_VOL_DISK, sym_dir / "child", ro_env / "sub", bdir):
        with pytest.raises(ValueError):
            deploy_handler.validate_export_output_dir(bad_out, target_name="signal_export", bundle_dir=bdir)
        mcp_res = _run_mcp_dry(bad_out)
        assert mcp_res["ok"] is False and mcp_res["exit_code"] == 2

    # Legitimate disjoint output succeeds identically in both.
    ok_out = tmp_path / "safe_export"
    assert deploy_handler.validate_export_output_dir(ok_out, target_name="signal_export", bundle_dir=bdir) == ok_out.resolve()
    mcp_ok = _run_mcp_dry(ok_out)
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

    # Legacy dead _is_protected_path helper is removed; write boundaries route through utils.protected_paths.
    assert not hasattr(nb, "_is_protected_path")

    # Mounted external volume subdir allows explicitly authorized results DB; unmounted or exact root rejected.
    fake_vol = tmp_path / "fake_ext_vol"
    fake_vol.mkdir()
    mounted = {"flag": True}
    monkeypatch.setattr(os.path, "ismount", lambda p: mounted["flag"] and Path(p) == fake_vol.resolve())
    ext_db = fake_vol / "runs" / "res.duckdb"
    assert nb._validate_write_boundaries(ext_db, market_db=market_db, store_root=store_root, mount_root=fake_vol) == ext_db.resolve()

    mounted["flag"] = False
    with pytest.raises(ValueError, match="not mounted"):
        nb._validate_write_boundaries(ext_db, market_db=market_db, store_root=store_root, mount_root=fake_vol)

    # market_db sidecars, protected env roots, exact volume roots, state segment, & parent symlink rejected.
    sym_dir = tmp_path / "sym_nb"
    sym_dir.symlink_to(tmp_path)
    for bad_target, match in (
        (_VOL_DISK, "protected"),
        (Path(f"{market_db}.wal"), "differ from read-only market_db"),
        (market_db_sidecar_path(market_db), "differ from read-only market_db"),
        (ro_new / "out.duckdb", "protected"),
        (ro_old / "out.duckdb", "protected"),
        (tmp_path / "state" / "out.duckdb", "protected"),
        (sym_dir / "out.duckdb", "protected"),
    ):
        with pytest.raises(ValueError, match=match):
            nb._validate_write_boundaries(bad_target, market_db=market_db, store_root=store_root)


# ---------------------------------------------------------------------------
# 6. Gate 1 R1 P0/P1 regressions (including Reviewer verbatim P1 repros)
# ---------------------------------------------------------------------------


def test_export_binding_preflight_emits_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """R1 P1-1: malformed QUANT_DATA_BINDINGS emits structured JSON and exit code 2 with zero writes."""
    from tools.agent_harness.cli import main

    receipt_root = tmp_path / "receipts"
    monkeypatch.setenv("ALPHAKILN_OUTPUTS_DIR", str(receipt_root))
    monkeypatch.setenv("QUANT_DATA_BINDINGS", "[]")
    rc = main([
        "export-strategy", "--target", "signal_export",
        "--bundle-dir", str(tmp_path / "bundle"),
        "--output-dir", str(tmp_path / "export"),
    ])
    assert rc == 2
    assert isinstance(json.loads(capsys.readouterr().out), dict)
    assert not receipt_root.exists()


def test_output_validation_preserves_path_characters(tmp_path: Path) -> None:
    """R1 P1-2: leading/trailing spaces in valid POSIX paths are preserved verbatim."""
    if os.name != "posix":
        pytest.skip("POSIX trailing-space path")
    requested = tmp_path / "trial results "
    assert validate_output_path(requested) == requested.resolve()


def test_backtest_cli_market_db_overrides_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R1 P1-3: CLI --market-db overrides config market_db before output protection runs."""
    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{}")
    for name in ("QUANT_PROTECTED_READONLY_ROOTS", "QUANT_PROTECTED_ROOTS"):
        monkeypatch.delenv(name, raising=False)
    out = tmp_path / "out"
    config = tmp_path / "backtest.json"
    config.write_text(json.dumps({"backtest": {"market_db": str(out / "unused.duckdb")}}), encoding="utf-8")
    missing_bundle = tmp_path / "missing-bundle"
    args = harness_cli.build_parser().parse_args([
        "backtest", "--bundle", str(missing_bundle), "--config", str(config),
        "--output-root", str(out), "--market-db", str(tmp_path / "selected.duckdb"),
    ])
    result = bt_handler._handle_backtest(args)
    assert result.exit_code == 2
    assert str(missing_bundle) in result.error["message"]


def test_backtest_unconfirmed_inputs_and_strategy_param_error_write_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R1 P0-1 & P0-5: unconfirmed config, bad strategy params, and @sha256 binding carrier never get overwritten."""
    import hashlib
    from tools.backtest_backends.nautilus import adapter as na

    # 1. @sha256 binding transport file itself is protected against --json-out overwrite.
    carrier = tmp_path / "bindings.json"
    carrier_bytes = b'{"market_dbs": {}}'
    carrier.write_bytes(carrier_bytes)
    carrier_sha = hashlib.sha256(carrier_bytes).hexdigest()
    monkeypatch.setenv("QUANT_DATA_BINDINGS", f"@sha256:{carrier_sha}:{carrier}")
    out1 = tmp_path / "out1"
    res1 = bt_handler._handle_backtest(harness_cli.build_parser().parse_args([
        "backtest", "--bundle", str(tmp_path / "missing"), "--output-root", str(out1), "--json-out", str(carrier),
    ]))
    assert res1.ok is False and carrier.read_bytes() == carrier_bytes and not out1.exists()

    # 2. Valid strategy_ref + invalid strategy_params JSON still protects strategy source before failure.
    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{}")
    sroot = tmp_path / "strategies"
    sroot.mkdir()
    src = sroot / "my_strat.py"
    src.write_text("class MyStrat:\n    pass\n", encoding="utf-8")
    orig_src = src.read_bytes()
    bad_params = tmp_path / "bad_params.json"
    bad_params.write_text("{not-json", encoding="utf-8")
    monkeypatch.setattr(na, "STRATEGIES_DIR", sroot)
    out2 = tmp_path / "out2"
    res2 = bt_handler._handle_backtest(harness_cli.build_parser().parse_args([
        "backtest", "--backend", "nautilus", "--bundle", str(tmp_path / "missing"),
        "--strategy-ref", "my_strat:MyStrat", "--strategy-params", str(bad_params),
        "--output-root", str(out2), "--json-out", str(src),
    ]))
    assert res2.ok is False and src.read_bytes() == orig_src and not out2.exists()

    # 3. Malformed --config leaves outputs unauthorized so --json-out is NOT written.
    bad_cfg = tmp_path / "broken.json"
    bad_cfg.write_text("{bad", encoding="utf-8")
    out3, json_out3 = tmp_path / "out3", tmp_path / "out3_res.json"
    res3 = bt_handler._handle_backtest(harness_cli.build_parser().parse_args([
        "backtest", "--bundle", str(tmp_path / "missing"), "--config", str(bad_cfg),
        "--output-root", str(out3), "--json-out", str(json_out3),
    ]))
    assert res3.ok is False and not out3.exists() and not json_out3.exists()


def test_missing_dir_fd_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit dir_fd primitives still fail closed when _HAS_DIR_FD is False, while path-level APIs use safe fallback."""
    from utils import protected_paths as pp

    monkeypatch.setattr(pp, "_HAS_DIR_FD", False)
    with pytest.raises(ValueError, match="directory-descriptor anchored I/O"):
        pp.require_anchored_io("explicit_fd")
    with pytest.raises(ValueError, match="directory-descriptor anchored I/O"):
        with pp.open_anchored_dir(tmp_path, label="explicit_fd"):
            pass

    target = tmp_path / "no_fd" / "out.json"
    written = pp.write_bytes_anchored(target, b"{}", protected=())
    assert written == target.resolve() and target.read_bytes() == b"{}"

    rec_dir = tmp_path / "exec" / "record"
    rec_dir.mkdir(parents=True)
    (rec_dir / "record.json").write_text("{}", encoding="utf-8")
    pp.safe_cleanup_owned_dir(rec_dir, controlled_root=tmp_path / "exec", protected=(), allowed_filenames=frozenset({"record.json"}))
    assert not rec_dir.exists()


def test_gates_and_backfill_preserve_raw_output_root_symlinks_and_market_db_sidecars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R1 P0-4 & P0-5: gates & backfill reject symlinked raw --output-root and market DB sidecar receipts."""
    from tools.agent_harness.handlers import neutralization_backfill as nb_cli

    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{}")
    real_out = tmp_path / "real_out"
    real_out.mkdir()
    sym_out = tmp_path / "sym_out"
    sym_out.symlink_to(real_out)

    # Gates rejects raw symlinked --output-root and exact volume root before resolving.
    for bad_root in (sym_out, _VOL_DISK):
        gate_args = harness_cli.build_parser().parse_args([
            "gate-evaluate", "--request", str(tmp_path / "missing_req.json"),
            "--output-root", str(bad_root),
        ])
        payload, rc = gates_handler.handle_gate_evaluate(gate_args)
        assert rc == 2 and payload["execution"]["status"] == "failed"
    assert not list(real_out.iterdir())

    # Backfill CLI rejects raw symlinked --output-root and market_db .wal/.shm/.tmp/.journal sidecars as --json-out.
    mdb = tmp_path / "market.duckdb"
    mdb.write_bytes(b"DUCK_FAKE")
    res_db = tmp_path / "results.duckdb"
    store_dir = tmp_path / "store"
    store_dir.mkdir()
    for bad_out_root, bad_json in (
        (sym_out, ""),
        (tmp_path / "ok_out", str(Path(f"{mdb}.wal"))),
        (tmp_path / "ok_out", str(Path(f"{mdb}.shm"))),
        (tmp_path / "ok_out", str(Path(f"{mdb}.tmp"))),
        (tmp_path / "ok_out", str(Path(f"{mdb}.journal"))),
    ):
        argv = [
            "backfill-bar-neutralization", "--market-db", str(mdb), "--results-db", str(res_db),
            "--factor-store-root", str(store_dir), "--output-root", str(bad_out_root),
            *(["--json-out", bad_json] if bad_json else []),
        ]
        res = nb_cli._handle_backfill_bar_neutralization(harness_cli.build_parser().parse_args(argv))
        assert res.ok is False and res.exit_code == 2
        if bad_json:
            assert not Path(bad_json).exists()
    assert not list(real_out.iterdir())


def test_binding_transport_preserves_path_characters(tmp_path, monkeypatch):
    import hashlib
    import os
    import pytest
    from utils.protected_paths import load_env_data_bindings

    if os.name != "posix":
        pytest.skip("POSIX trailing-space path")
    binding_file = tmp_path / "bindings.json "
    data = b"{}"
    binding_file.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    monkeypatch.setenv("QUANT_DATA_BINDINGS", f"@sha256:{digest}:{binding_file}")
    assert load_env_data_bindings() == ({}, (binding_file.resolve(),))


def test_backfill_without_dir_fd_returns_json(tmp_path, monkeypatch, capsys):
    import json
    from tools.agent_harness.cli import main
    from utils import protected_paths

    monkeypatch.setattr(protected_paths, "_HAS_DIR_FD", False)
    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{}")
    out = tmp_path / "out"
    rc = main(["backfill-bar-neutralization", "--dry-run",
               "--market-db", str(tmp_path / "missing.duckdb"),
               "--results-db", str(tmp_path / "results.duckdb"),
               "--output-root", str(out)])
    assert rc == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False
    assert not out.exists()


# ---------------------------------------------------------------------------
# 7. NERE-3242 (S1b) Spec-First adversarial tests: dir_fd primitives & 4 publishers
# ---------------------------------------------------------------------------


def _make_verified_snapshot_dir(snap_dir: Path, payload: bytes = b"PARQUET_DATA_V1") -> Path:
    """Create a minimal content-addressed SnapshotManifest + partition file on disk."""
    import hashlib
    from tools.remote.contracts import SnapshotFileEntry, SnapshotManifest
    from tools.remote.manifest import compute_manifest_content_sha256, write_snapshot_manifest

    rel = "partitions/bars/part-0001.parquet"
    part = snap_dir / rel
    part.parent.mkdir(parents=True, exist_ok=True)
    part.write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()
    draft = SnapshotManifest(
        mode="general",
        snapshot_id="snap_test_01",
        content_sha256="0" * 64,
        files=(SnapshotFileEntry(relpath=rel, sha256=sha, size_bytes=len(payload), role="bars", table="bars"),),
        tables={"bars": {"relpath": rel, "sha256": sha, "role": "bars", "row_count": 1}},
        market_db_profile_hash=None,
        binding_hash=None,
        date_window={"start": "2026-01-01", "feature_end": "2026-01-02", "label_end": "2026-01-02"},
        pit_metadata={},
        created_at="2026-01-01T00:00:00Z",
    )
    from dataclasses import replace
    manifest = replace(draft, content_sha256=compute_manifest_content_sha256(draft))
    write_snapshot_manifest(snap_dir / "manifest.json", manifest)
    return part


@pytest.mark.parametrize("target_kind", ["read_file_at", "launcher_meta", "snapshot_manifest", "snapshot_partition"])
def test_s1b_fifo_nonblocking_preflight_fails_closed_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target_kind: str,
) -> None:
    """Spec-First #1 (R3 P0-4): FIFO in read_file_at / launcher / snapshot fails closed in <1s without blocking or deleting."""
    if not hasattr(os, "mkfifo"):
        pytest.skip("POSIX mkfifo required")
    import time
    from contextlib import contextmanager
    from tools.backtest_backends import launcher as launcher_mod
    from tools.backtest_backends.snapshot import SnapshotExportError, _publish_staged_snapshot
    from utils.contracts.execution_record import BackendId, ExecutionRecordError
    from utils.protected_paths import open_anchored_dir, read_file_at

    t0 = time.monotonic()
    if target_kind == "read_file_at":
        fifo = tmp_path / "pipe.json"
        os.mkfifo(fifo)
        with open_anchored_dir(tmp_path, label="fifo_dir") as (dfd, _, _):
            with pytest.raises(ValueError, match="not a safe regular file"):
                read_file_at(dfd, "pipe.json", label="pipe.json")
        assert os.path.lexists(fifo)
    elif target_kind == "launcher_meta":
        runner_src = tmp_path / "dummy_runner.py"
        runner_src.write_text("# runner\n", encoding="utf-8")
        exec_dir = tmp_path / "exec_fifo"
        rec_dir = exec_dir / launcher_mod.RECORD_DIRNAME
        rec_dir.mkdir(parents=True)
        keep_rec = rec_dir / "record.json"
        keep_rec.write_bytes(b'{"keep": true}')
        os.mkfifo(exec_dir / launcher_mod.RUN_META_FILENAME)
        dummy_adapter = SimpleNamespace(backend_id=BackendId.NAUTILUS, implemented=True, runner_source_path=lambda: runner_src)

        @contextmanager
        def _ok_lease(*a: Any, **kw: Any):
            yield SimpleNamespace(status="ok", lockfile_sha256="0" * 64, env_dir=tmp_path, repair_command=None, detail=None), None

        monkeypatch.setattr(launcher_mod, "lease_env", _ok_lease)
        with pytest.raises(ExecutionRecordError, match="unsafe cache cleanup"):
            launcher_mod.launch_backend(
                dummy_adapter, execution_dir=exec_dir, bundle_hash="a" * 64,
                snapshot_manifest_sha256="b" * 64, run_spec={"backend": "nautilus"},
            )
        assert keep_rec.read_bytes() == b'{"keep": true}'
        assert os.path.lexists(exec_dir / launcher_mod.RUN_META_FILENAME)
    else:
        stage_dir = tmp_path / "stage"
        _make_verified_snapshot_dir(stage_dir, b"NEW_DATA_V2")
        job_dir = tmp_path / "job"
        snap_dir = job_dir / "snapshot"
        part = _make_verified_snapshot_dir(snap_dir, b"OLD_DATA_V1")
        if target_kind == "snapshot_manifest":
            (snap_dir / "manifest.json").unlink()
            os.mkfifo(snap_dir / "manifest.json")
        else:
            part.unlink()
            os.mkfifo(part)
        with pytest.raises(SnapshotExportError, match="unowned snapshot"):
            _publish_staged_snapshot(
                stage_dir, job_dir, snap_dir,
                stage_relpaths=frozenset({"manifest.json", "partitions/bars/part-0001.parquet"}),
            )
        assert sorted(p.name for p in job_dir.iterdir()) == ["snapshot"]
        if target_kind == "snapshot_manifest":
            assert part.read_bytes() == b"OLD_DATA_V1"
    assert time.monotonic() - t0 < 1.0


@pytest.mark.parametrize(
    "case",
    ["unowned_record_preserves_meta", "unowned_meta_schema", "unowned_meta_non_json", "bad_backend_id", "protected_meta_inode"],
)
def test_s1b_launcher_preflights_full_cache_ownership_before_any_deletion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    """Spec-First #2 (R2 P0-1): launcher verifies run_meta.json and execution_record/ before deleting either."""
    from contextlib import contextmanager
    from tools.backtest_backends import launcher as launcher_mod
    from utils.contracts.execution_record import BackendId, ExecutionRecordError

    runner_src = tmp_path / "dummy_runner.py"
    runner_src.write_text("# runner\n", encoding="utf-8")
    exec_dir = tmp_path / f"exec_{case}"
    rec_dir = exec_dir / launcher_mod.RECORD_DIRNAME
    rec_dir.mkdir(parents=True)
    meta_path = exec_dir / launcher_mod.RUN_META_FILENAME
    valid_meta = json.dumps({"backend_id": "nautilus", "run_key": "old-key", "record_dir": launcher_mod.RECORD_DIRNAME})
    protected: tuple[Path, ...] = ()

    if case == "unowned_record_preserves_meta":
        meta_path.write_text(valid_meta, encoding="utf-8")
        (rec_dir / "keep_me.txt").write_bytes(b"KEEP_REC")
    elif case == "unowned_meta_schema":
        meta_path.write_text(json.dumps({"backend_id": "nautilus", "run_key": "k", "record_dir": launcher_mod.RECORD_DIRNAME, "extra": 1}), encoding="utf-8")
        (rec_dir / "record.json").write_text("{}", encoding="utf-8")
    elif case == "unowned_meta_non_json":
        meta_path.write_text("not-json-user-notes", encoding="utf-8")
        (rec_dir / "record.json").write_text("{}", encoding="utf-8")
    elif case == "bad_backend_id":
        meta_path.write_text(json.dumps({"backend_id": "unknown_engine", "run_key": "k", "record_dir": launcher_mod.RECORD_DIRNAME}), encoding="utf-8")
        (rec_dir / "record.json").write_text("{}", encoding="utf-8")
    else:
        secret = tmp_path / "ro_meta.json"
        secret.write_text(valid_meta, encoding="utf-8")
        os.link(secret, meta_path)
        (rec_dir / "record.json").write_text("{}", encoding="utf-8")
        protected = (secret,)

    meta_before = meta_path.read_bytes()
    rec_files_before = {p.name: p.read_bytes() for p in rec_dir.iterdir()}
    dummy_adapter = SimpleNamespace(backend_id=BackendId.NAUTILUS, implemented=True, runner_source_path=lambda: runner_src)

    @contextmanager
    def _ok_lease(*a: Any, **kw: Any):
        yield SimpleNamespace(status="ok", lockfile_sha256="0" * 64, env_dir=tmp_path, repair_command=None, detail=None), None

    monkeypatch.setattr(launcher_mod, "lease_env", _ok_lease)
    with pytest.raises(ExecutionRecordError, match="unsafe cache cleanup"):
        launcher_mod.launch_backend(
            dummy_adapter, execution_dir=exec_dir, bundle_hash="a" * 64,
            snapshot_manifest_sha256="b" * 64, run_spec={"backend": "nautilus"}, protected=protected,
        )
    assert meta_path.read_bytes() == meta_before
    assert {p.name: p.read_bytes() for p in rec_dir.iterdir()} == rec_files_before


@pytest.mark.parametrize("tamper_kind", ["flip_1_byte_same_size", "append_1_byte", "undeclared_file", "manifest_hash_tamper"])
def test_s1b_snapshot_publish_rejects_disk_content_tamper_and_preserves_original(
    tmp_path: Path, tamper_kind: str,
) -> None:
    """Spec-First #3 (R3 P0-2): modifying 1 byte of a manifest-declared file blocks snapshot swap and leaves zero temp dirs."""
    from tools.backtest_backends.snapshot import SnapshotExportError, _publish_staged_snapshot

    stage_dir = tmp_path / "stage"
    _make_verified_snapshot_dir(stage_dir, b"NEW_SNAPSHOT_PAYLOAD")
    job_dir = tmp_path / "job"
    snap_dir = job_dir / "snapshot"
    part = _make_verified_snapshot_dir(snap_dir, b"OLD_SNAPSHOT_PAYLOAD")

    if tamper_kind == "flip_1_byte_same_size":
        part.write_bytes(b"XLD_SNAPSHOT_PAYLOAD")
    elif tamper_kind == "append_1_byte":
        part.write_bytes(b"OLD_SNAPSHOT_PAYLOAD!")
    elif tamper_kind == "undeclared_file":
        (snap_dir / "user_notes.txt").write_bytes(b"KEEP_USER")
    else:
        m_path = snap_dir / "manifest.json"
        m_obj = json.loads(m_path.read_text(encoding="utf-8"))
        m_obj["content_sha256"] = "f" * 64
        m_path.write_text(json.dumps(m_obj), encoding="utf-8")

    expected_part_bytes = part.read_bytes()
    with pytest.raises(SnapshotExportError, match="Refusing to replace"):
        _publish_staged_snapshot(
            stage_dir, job_dir, snap_dir,
            stage_relpaths=frozenset({"manifest.json", "partitions/bars/part-0001.parquet"}),
        )
    assert part.read_bytes() == expected_part_bytes
    assert sorted(p.name for p in job_dir.iterdir()) == ["snapshot"]


def test_s1b_snapshot_publish_succeeds_for_valid_existing_snapshot_and_3arg_caller(tmp_path: Path) -> None:
    """Valid existing snapshot swaps cleanly via dir_fd with zero leftover temp/backup dirs (3-arg caller compatible)."""
    from tools.backtest_backends.snapshot import _publish_staged_snapshot

    stage_dir = tmp_path / "stage"
    _make_verified_snapshot_dir(stage_dir, b"V2_PAYLOAD")
    job_dir = tmp_path / "job"
    snap_dir = job_dir / "snapshot"
    _make_verified_snapshot_dir(snap_dir, b"V1_PAYLOAD")

    _publish_staged_snapshot(stage_dir, job_dir, snap_dir)
    assert (snap_dir / "partitions" / "bars" / "part-0001.parquet").read_bytes() == b"V2_PAYLOAD"
    assert sorted(p.name for p in job_dir.iterdir()) == ["snapshot"]


def test_s1b_signal_export_rollback_preserves_exact_source_mode_under_umask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spec-First #4 (R3 P0-3): existing 0o600 managed files stay 0o600 after rollback under umask 0o022."""
    import stat
    from targets.signal_export import exporter as sig_exp
    from tests.test_public_mcp import _make_minimal_signal_bundle
    from utils.protected_paths import open_anchored_dir, write_file_at

    # Direct write_file_at exact_mode unit check under restrictive/permissive umasks.
    old_umask = os.umask(0o022)
    try:
        with open_anchored_dir(tmp_path, label="mode_dir") as (dfd, _, _):
            write_file_at(dfd, "strict_600.bin", b"secret", mode=0o600, exact_mode=True)
            write_file_at(dfd, "exact_664.bin", b"group", mode=0o664, exact_mode=True)
        assert stat.S_IMODE((tmp_path / "strict_600.bin").stat().st_mode) == 0o600
        assert stat.S_IMODE((tmp_path / "exact_664.bin").stat().st_mode) == 0o664

        bdir = _make_minimal_signal_bundle(tmp_path / "bundle")
        out_dir = tmp_path / "sig_out"
        pos = [{"timestamp_utc": "2024-03-01T07:00:00Z", "session_id": "2024-03-01", "instrument_id": "000001.XSHE", "target_weight": 0.5}]
        sig_exp.export_signal_artifacts(bdir, out_dir, target_positions=pos, formats=("jsonl",), created_at_utc="2024-03-01T08:00:00Z")

        managed = ("target_positions.jsonl", "trade_orders.jsonl", "deploy_manifest.json")
        orig_bytes: dict[str, bytes] = {}
        for fname in managed:
            fp = out_dir / fname
            os.chmod(fp, 0o600)
            assert stat.S_IMODE(fp.stat().st_mode) == 0o600
            orig_bytes[fname] = fp.read_bytes()

        monkeypatch.setattr(
            sig_exp, "verify_deploy_manifest",
            lambda *_a, **_kw: (_ for _ in ()).throw(DeployTargetError("injected fail", code=TARGET_ARTIFACT_INTEGRITY_FAILED)),
        )
        with pytest.raises(DeployTargetError, match="injected fail"):
            sig_exp.export_signal_artifacts(bdir, out_dir, target_positions=pos, formats=("jsonl",), created_at_utc="2024-03-01T09:00:00Z")

        for fname in managed:
            fp = out_dir / fname
            assert stat.S_IMODE(fp.stat().st_mode) == 0o600
            assert fp.read_bytes() == orig_bytes[fname]
        assert not list(out_dir.glob(".signal_export_stage_*"))
        assert not list(out_dir.glob(".signal_export_backup_*"))
    finally:
        os.umask(old_umask)


def test_s1b_cleanup_owned_tree_at_identity_bound_refuses_drift_and_cleans_normal(tmp_path: Path) -> None:
    """Spec-First #5 (R3 P0-1): cleanup_owned_tree_at with child_fd + expected_id refuses rmdir on inode drift and cleans normally."""
    from utils.protected_paths import cleanup_owned_tree_at, mkdir_temp_at, open_anchored_dir, write_file_at

    with open_anchored_dir(tmp_path, label="parent") as (parent_fd, _, _):
        # 1. Drift scenario: swap directory name to a sibling directory with a different inode.
        name, child_fd, child_id = mkdir_temp_at(parent_fd, ".stage_", label="stage")
        try:
            write_file_at(child_fd, "a.json", b"{}", mode=0o600)
            os.rename(name, "relocated_stage", src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
            os.mkdir(name, 0o700, dir_fd=parent_fd)
            (tmp_path / name / "innocent.txt").write_bytes(b"DO_NOT_DELETE")
            with pytest.raises(ValueError, match="identity drifted"):
                cleanup_owned_tree_at(
                    parent_fd, name, allowed_relpaths=frozenset({"a.json"}),
                    label="stage", child_fd=child_fd, expected_id=child_id,
                )
            assert (tmp_path / name / "innocent.txt").read_bytes() == b"DO_NOT_DELETE"
            assert (tmp_path / "relocated_stage" / "a.json").read_bytes() == b"{}"
        finally:
            os.close(child_fd)

        # 2. Normal failure cleanup removes owned files and directory via open child_fd with zero leftovers.
        ok_name, ok_fd, ok_id = mkdir_temp_at(parent_fd, ".clean_", label="clean_stage")
        try:
            write_file_at(ok_fd, "ok.json", b'{"v": 1}', mode=0o600)
            cleanup_owned_tree_at(
                parent_fd, ok_name, allowed_relpaths=frozenset({"ok.json"}),
                label="clean_stage", child_fd=ok_fd, expected_id=ok_id,
            )
        finally:
            os.close(ok_fd)
        assert not (tmp_path / ok_name).exists()


def test_s1b_jq_cloud_publish_failure_cleans_stage_with_zero_leftovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spec-First #5b (jq_cloud): os.rename failure cleans staged .jq-cloud-* dir via stage_fd without leftovers."""
    from tests.test_target_jq_cloud import _build_cloud_bundle

    bundle, bdir, factor_files, req_path, _ = _build_cloud_bundle(tmp_path)
    out_dir = tmp_path / "jq_fail_out"
    orig_rename = os.rename

    def _boom_rename(src: Any, dst: Any, *a: Any, **kw: Any) -> None:
        if str(src).startswith(".jq-cloud-"):
            raise OSError(errno.EACCES, "injected rename failure")
        orig_rename(src, dst, *a, **kw)

    monkeypatch.setattr(jq_compiler.os, "rename", _boom_rename)
    with pytest.raises(DeployTargetError, match="Cannot publish JoinQuant artifacts"):
        jq_compiler.export_bundle(
            bundle, out_dir, bundle_dir=bdir, factor_files=factor_files,
            requirements_path=req_path,
        )
    assert not out_dir.exists()
    assert not list(tmp_path.glob(".jq-cloud-*"))


# ---------------------------------------------------------------------------
# 8. NERE-3242 Gate 1 R1 P0-1..P0-6 & P1-1 regressions
# ---------------------------------------------------------------------------


def test_s1b_snapshot_keeps_backup_when_restore_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R1 P0-1 (Reviewer verbatim): failed publish + failed restore preserves sole backup and cleans sibling."""
    from tools.backtest_backends import snapshot

    stage, job = tmp_path / "stage", tmp_path / "job"
    live = job / "snapshot"
    _make_verified_snapshot_dir(stage, b"new")
    old = _make_verified_snapshot_dir(live, b"old")
    rel = old.relative_to(live)
    rename = os.rename

    def fail_publish_and_restore(src: Any, dst: Any, **kw: Any) -> None:
        if dst == live.name:
            raise OSError(errno.EIO, "injected rename failure")
        rename(src, dst, **kw)

    monkeypatch.setattr(os, "rename", fail_publish_and_restore)
    with pytest.raises(snapshot.SnapshotExportError, match="injected rename failure.*preserved backup"):
        snapshot._publish_staged_snapshot(stage, job, live)
    (backup,) = job.glob(".snapshot_backup_*")
    assert (backup / rel).read_bytes() == b"old"
    assert not list(job.glob(".snapshot_publish_*"))


def test_s1b_snapshot_rolls_back_backup_on_post_swap_value_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R1 P0-1: ValueError from sibling identity check after backup swap rolls back live snapshot."""
    from tools.backtest_backends import snapshot

    stage, job = tmp_path / "stage", tmp_path / "job"
    live = job / "snapshot"
    _make_verified_snapshot_dir(stage, b"new")
    old = _make_verified_snapshot_dir(live, b"old")
    rel = old.relative_to(live)
    orig_stat = os.stat
    swapped = False

    def drift_sibling(path: Any, *a: Any, **kw: Any) -> os.stat_result:
        nonlocal swapped
        if isinstance(path, str) and path.startswith(".snapshot_publish_") and not swapped:
            swapped = True
            return orig_stat(job)
        return orig_stat(path, *a, **kw)

    monkeypatch.setattr(os, "stat", drift_sibling)
    with pytest.raises(snapshot.SnapshotExportError, match="drifted before publish"):
        snapshot._publish_staged_snapshot(stage, job, live)
    assert (live / rel).read_bytes() == b"old"
    assert not list(job.glob(".snapshot_backup_*"))


def test_s1b_deploy_manifest_defaults_to_owner_only_0600(tmp_path: Path) -> None:
    """R1 P0-3: both signal_export and jq_cloud publish deploy_manifest.json with 0o600 under umask 0o022."""
    import stat
    from targets.signal_export.exporter import export_signal_artifacts
    from tests.test_public_mcp import _make_minimal_signal_bundle
    from tests.test_target_jq_cloud import _build_cloud_bundle

    old_umask = os.umask(0o022)
    try:
        sig_bundle = _make_minimal_signal_bundle(tmp_path / "bundle")
        rows = [{"timestamp_utc": "2024-03-01T07:00:00Z", "session_id": "2024-03-01", "instrument_id": "000001.XSHE", "target_weight": 0.5}]
        export_signal_artifacts(sig_bundle, tmp_path / "signals", target_positions=rows, formats=("jsonl",))
        cf = tmp_path / "cloud_fixture"
        cf.mkdir()
        bundle, bdir, factors, req, _ = _build_cloud_bundle(cf)
        jq_compiler.export_bundle(bundle, tmp_path / "cloud", bundle_dir=bdir, factor_files=factors, requirements_path=req)

        for name in ("signals", "cloud"):
            mode = stat.S_IMODE((tmp_path / name / "deploy_manifest.json").stat().st_mode)
            assert mode == 0o600, f"{name}/deploy_manifest.json mode={oct(mode)}"
    finally:
        os.umask(old_umask)


@pytest.mark.parametrize("case", ["empty_dir", "deploy_manifest_in_snapshot", "wrong_target_id_in_signal_pack"])
def test_s1b_snapshot_rejects_empty_dir_and_cross_manifest_type(tmp_path: Path, case: str) -> None:
    """R1 P0-4: existing snapshot requires SnapshotManifest (empty dir & deploy_manifest rejected); signal_pack checks target_id."""
    from targets._contracts.manifest import DeployArtifactEntry, DeployArtifactManifest, write_deploy_manifest
    from tools.backtest_backends.snapshot import SnapshotExportError, _publish_staged_snapshot
    import hashlib

    stage, job = tmp_path / "stage", tmp_path / "job"
    _make_verified_snapshot_dir(stage, b"new")
    live = job / "snapshot"
    live.mkdir(parents=True)
    expected_kind = "snapshot"

    if case in ("deploy_manifest_in_snapshot", "wrong_target_id_in_signal_pack"):
        data = b"artifact"
        (live / "a.txt").write_bytes(data)
        tid = "signal_export" if case == "deploy_manifest_in_snapshot" else "jq_cloud"
        m = DeployArtifactManifest(
            target_id=tid, strategy_id="s1", bundle_hash="a" * 64, slot_id="jq_ashare_local",
            frequency="1d", created_at_utc="2026-01-01T00:00:00Z",
            artifacts=(DeployArtifactEntry("a.txt", hashlib.sha256(data).hexdigest(), "other", len(data)),),
            metadata={},
        )
        write_deploy_manifest(m, live)
        if case == "wrong_target_id_in_signal_pack":
            expected_kind = "signal_pack"

    with pytest.raises(SnapshotExportError, match="Refusing to replace unowned"):
        _publish_staged_snapshot(stage, job, live, expected_manifest=expected_kind)  # type: ignore[arg-type]
    assert live.is_dir() and not list(job.glob(".snapshot_publish_*"))


def test_s1b_nautilus_write_json_atomic_respects_protected_paths(tmp_path: Path) -> None:
    """R1 P0-5: Nautilus _write_json_atomic writes run_spec.json via dir_fd and rejects protected hardlinks."""
    from tools.backtest_backends.nautilus.adapter import _write_json_atomic
    from tools.backtest_backends.registry import BacktestBackendError

    job_dir = tmp_path / "job"
    job_dir.mkdir()
    secret = tmp_path / "ro_secret.json"
    secret.write_bytes(b"KEEP_SECRET")
    os.link(secret, job_dir / "run_spec.json")

    with pytest.raises(BacktestBackendError, match="protected"):
        _write_json_atomic({"k": 1}, job_dir / "run_spec.json", job_dir.resolve(), "run_spec.json", protected=(secret,))
    assert secret.read_bytes() == b"KEEP_SECRET"


def test_s1b_creation_failure_cleanup_checks_identity_before_unlink_or_rmdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R1 P0-6: write_file_at checks identity before unlink on write error; mkdir_temp_at never rmdirs unverified dir."""
    from utils.protected_paths import mkdir_temp_at, open_anchored_dir, write_file_at

    with open_anchored_dir(tmp_path, label="root") as (dfd, _, _):
        # 1. write_file_at: if file name is swapped during os.write failure, cleanup refuses to unlink the replacement.
        orig_write = os.write

        def fail_after_swap(fd: int, buf: Any) -> int:
            os.rename("target.tmp", "orig.tmp", src_dir_fd=dfd, dst_dir_fd=dfd)
            (tmp_path / "target.tmp").write_bytes(b"REPLACEMENT")
            raise OSError(errno.EIO, "disk full")

        monkeypatch.setattr(os, "write", fail_after_swap)
        with pytest.raises(ValueError, match="identity drifted before cleanup"):
            write_file_at(dfd, "target.tmp", b"payload", label="target.tmp")
        monkeypatch.setattr(os, "write", orig_write)
        assert (tmp_path / "target.tmp").read_bytes() == b"REPLACEMENT"

        # 2. mkdir_temp_at: when os.open fails after os.mkdir, unverified dir is NOT blindly rmdir'd.
        orig_open = os.open

        def fail_dir_open(path: Any, flags: int, *a: Any, **kw: Any) -> int:
            if isinstance(path, str) and path.startswith(".unverified_"):
                raise OSError(errno.EACCES, "cannot open created dir")
            return orig_open(path, flags, *a, **kw)

        monkeypatch.setattr(os, "open", fail_dir_open)
        with pytest.raises(ValueError, match="identity unverified"):
            mkdir_temp_at(dfd, ".unverified_", label="tmp_sub")
        monkeypatch.setattr(os, "open", orig_open)
        assert len(list(tmp_path.glob(".unverified_*"))) == 1


def test_s1b_export_on_platform_without_dir_fd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R1 P1-1 (Reviewer verbatim): signal_export and jq_cloud retain equivalent-protection export when _HAS_DIR_FD is False."""
    import hashlib
    import stat
    from targets.signal_export.exporter import export_signal_artifacts
    from tests.test_public_mcp import _make_minimal_signal_bundle
    from tests.test_target_jq_cloud import _build_cloud_bundle
    from utils import protected_paths

    sig_bundle = _make_minimal_signal_bundle(tmp_path / "bundle")
    cf = tmp_path / "cloud_fixture"
    cf.mkdir()
    bundle, bdir, factors, req, _ = _build_cloud_bundle(cf)
    monkeypatch.setattr(protected_paths, "_HAS_DIR_FD", False)
    rows = [{"timestamp_utc": "2024-03-01T07:00:00Z", "session_id": "2024-03-01",
             "instrument_id": "000001.XSHE", "target_weight": 0.5}]
    sig = export_signal_artifacts(sig_bundle, tmp_path / "signals",
                                  target_positions=rows, formats=("jsonl",))
    jq = jq_compiler.export_bundle(bundle, tmp_path / "cloud", bundle_dir=bdir,
                                   factor_files=factors, requirements_path=req)
    assert (sig.target_id, jq.target_id) == ("signal_export", "jq_cloud")
    for name, manifest in (("signals", sig), ("cloud", jq)):
        root = tmp_path / name
        assert (root / "deploy_manifest.json").is_file()
        for entry in manifest.artifacts:
            saved = (root / entry.path).read_bytes()
            assert len(saved) == entry.size_bytes
            assert hashlib.sha256(saved).hexdigest() == entry.sha256
        if os.name == "posix":
            assert stat.S_IMODE((root / "deploy_manifest.json").stat().st_mode) == 0o600


def test_s1b_expected_under_id_rejects_drifted_job_dir_before_write(tmp_path: Path) -> None:
    """R2 P0-5: mismatched expected_under_id fails closed before creating or overwriting target file."""
    from tools.backtest_backends.nautilus.adapter import _write_json_atomic
    from tools.backtest_backends.registry import BacktestBackendError

    job_dir = tmp_path / "job"
    job_dir.mkdir()
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    ost = os.lstat(other_dir)
    wrong_id = (ost.st_dev, ost.st_ino)

    # Missing must_be_under with expected_under_id fails closed immediately.
    with pytest.raises(ValueError, match="expected_under_id requires must_be_under"):
        write_bytes_anchored(job_dir / "x.json", b"{}", protected=(), expected_under_id=wrong_id)

    # Non-existent target is not created when expected_under_id mismatches.
    new_target = job_dir / "new_spec.json"
    with pytest.raises(ValueError, match="identity drifted"):
        write_bytes_anchored(new_target, b'{"a":1}', protected=(), must_be_under=job_dir, expected_under_id=wrong_id)
    assert not new_target.exists()

    # Existing target is untouched when Nautilus _write_json_atomic sees mismatched job_dir id.
    existing = job_dir / "run_spec.json"
    existing.write_bytes(b"ORIGINAL_SPEC")
    with pytest.raises(BacktestBackendError, match="identity drifted"):
        _write_json_atomic({"k": 2}, existing, job_dir.resolve(), "run_spec.json", expected_under_id=wrong_id)
    assert existing.read_bytes() == b"ORIGINAL_SPEC"


def test_s1b_non_dir_fd_cleanup_refuses_drift_and_jq_preserves_user_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2 P0-6: non-dir_fd cleanup verifies creation-time ids; jq_cloud replace error preserves user-created root dir."""
    from tests.test_target_jq_cloud import _build_cloud_bundle
    from utils import protected_paths

    # 1. File inode drift inside flat temp dir aborts cleanup without deleting replacement.
    td = tmp_path / "flat_stage"
    td.mkdir()
    dst = os.lstat(td)
    dir_id = (dst.st_dev, dst.st_ino)
    fid = protected_paths.write_file_exclusive_path(td / "a.txt", b"v1")
    (td / "a.txt").rename(tmp_path / "a_moved.txt")
    (td / "a.txt").write_bytes(b"SWAPPED")
    swapped_st = os.lstat(td / "a.txt")
    assert (swapped_st.st_dev, swapped_st.st_ino) != fid
    assert protected_paths.cleanup_flat_dir_by_ids(td, expected_dir_id=dir_id, owned_reg_ids={"a.txt": fid}) is False
    assert (td / "a.txt").read_bytes() == b"SWAPPED"

    # 2. Directory inode drift aborts cleanup without rmdir'ing replacement dir.
    td2 = tmp_path / "flat_dir_drift"
    td2.mkdir()
    d2st = os.lstat(td2)
    dir2_id = (d2st.st_dev, d2st.st_ino)
    td2.rename(tmp_path / "flat_dir_moved")
    td2.mkdir()
    d2_swapped = os.lstat(td2)
    assert (d2_swapped.st_dev, d2_swapped.st_ino) != dir2_id
    (td2 / "keep.txt").write_bytes(b"KEEP")
    assert protected_paths.cleanup_flat_dir_by_ids(td2, expected_dir_id=dir2_id, owned_reg_ids={}) is False
    assert (td2 / "keep.txt").read_bytes() == b"KEEP"

    # 3. jq_cloud non-dir_fd os.replace failure preserves user-provided existing empty root dir.
    cf = tmp_path / "cloud_fix"
    cf.mkdir()
    bundle, bdir, factors, req, _ = _build_cloud_bundle(cf)
    user_root = tmp_path / "user_empty_root"
    user_root.mkdir()
    monkeypatch.setattr(protected_paths, "_HAS_DIR_FD", False)
    orig_replace = os.replace

    def _boom_replace(src: Any, dst: Any, *a: Any, **kw: Any) -> None:
        if Path(dst) == user_root.resolve():
            raise OSError(errno.EACCES, "injected replace failure")
        orig_replace(src, dst, *a, **kw)

    monkeypatch.setattr(jq_compiler.os, "replace", _boom_replace)
    with pytest.raises(DeployTargetError, match="Cannot publish JoinQuant artifacts"):
        jq_compiler.export_bundle(bundle, user_root, bundle_dir=bdir, factor_files=factors, requirements_path=req)
    assert user_root.is_dir() and not list(tmp_path.glob(".jq-cloud-*"))


def test_s1b_non_dir_fd_writes_pass_o_binary_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R2 P1-1: signal_export and jq_cloud non-dir_fd writes bitwise include os.O_BINARY."""
    from targets.signal_export.exporter import export_signal_artifacts
    from tests.test_public_mcp import _make_minimal_signal_bundle
    from tests.test_target_jq_cloud import _build_cloud_bundle
    from utils import protected_paths

    sentinel = 0x40000000
    seen_flags: list[tuple[str, int]] = []
    real_open = os.open

    def _capture_open(path: Any, flags: int, *a: Any, **kw: Any) -> int:
        if flags & os.O_EXCL:
            seen_flags.append((Path(path).name, flags))
        return real_open(path, flags & ~sentinel, *a, **kw)

    sig_bundle = _make_minimal_signal_bundle(tmp_path / "bundle")
    cf = tmp_path / "cloud_fix"
    cf.mkdir()
    bundle, bdir, factors, req, _ = _build_cloud_bundle(cf)
    monkeypatch.setattr(protected_paths, "_HAS_DIR_FD", False)
    monkeypatch.setattr(protected_paths.os, "O_BINARY", sentinel, raising=False)
    monkeypatch.setattr(protected_paths.os, "open", _capture_open)

    rows = [{"timestamp_utc": "2024-03-01T07:00:00Z", "session_id": "2024-03-01",
             "instrument_id": "000001.XSHE", "target_weight": 0.5}]
    export_signal_artifacts(sig_bundle, tmp_path / "signals", target_positions=rows, formats=("jsonl",))
    jq_compiler.export_bundle(bundle, tmp_path / "cloud", bundle_dir=bdir, factor_files=factors, requirements_path=req)

    assert len(seen_flags) >= 6
    assert all(bool(flags & sentinel) for _, flags in seen_flags), f"Missing O_BINARY in: {seen_flags}"


def test_s1b_launcher_forces_verified_job_dir_id_and_merges_protected_paths(tmp_path: Path) -> None:
    """R3 P0-1a: caller inputs cannot override launcher's verified expected_job_dir_id or strip protected_paths."""
    from tests.test_backtest_backend_framework import _FakeAdapter, _make_fake_env
    from tools.backtest_backends.launcher import launch_backend

    lockfile, runner = tmp_path / "uv.lock", tmp_path / "runner.py"
    lockfile.write_text("version = 1\n", encoding="utf-8")
    runner.write_text("raise SystemExit(2)\n", encoding="utf-8")
    captured: dict[str, Any] = {}

    class _CaptureAdapter(_FakeAdapter):
        def prepare_job(self, job_dir: Path, run_spec: Any, inputs: Any) -> None:
            captured["job_dir"] = job_dir
            captured["inputs"] = dict(inputs)

    adapter = _CaptureAdapter(lockfile, runner)
    env_root = tmp_path / "envs"
    _make_fake_env(adapter, env_root)
    prot_file = tmp_path / "readonly.duckdb"
    prot_file.write_bytes(b"DB")
    exec_dir = tmp_path / "exec"

    launch_backend(
        adapter,
        execution_dir=exec_dir,
        bundle_hash="a" * 64,
        snapshot_manifest_sha256="b" * 64,
        run_spec={"mode": "exit_config"},
        inputs={"expected_job_dir_id": None, "protected_paths": ()},
        env_root=env_root,
        protected=(prot_file,),
    )
    jst = os.lstat(captured["job_dir"])
    assert captured["inputs"]["expected_job_dir_id"] == (jst.st_dev, jst.st_ino)
    assert prot_file in captured["inputs"]["protected_paths"]


def test_s1b_expected_under_id_fails_closed_when_bound_base_deleted(tmp_path: Path) -> None:
    """R3 P0-1b: deleted bound base raises ValueError without recreating it; valid anchor still creates subdirs."""
    from utils.protected_paths import open_anchored_dir

    # 1. Deleted bound job_dir must NOT be recreated by write_bytes_anchored or open_anchored_dir(create=True).
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    jst = os.lstat(job_dir)
    job_id = (jst.st_dev, jst.st_ino)
    job_dir.rmdir()

    with pytest.raises(ValueError, match="anchored directory open failed"):
        write_bytes_anchored(job_dir / "run_spec.json", b"{}", protected=(), must_be_under=job_dir, expected_under_id=job_id)
    assert not job_dir.exists()

    with pytest.raises(ValueError, match="anchored directory open failed"):
        with open_anchored_dir(job_dir, protected=(), must_be_under=job_dir, expected_under_id=job_id, create=True):
            pass
    assert not job_dir.exists()

    # 2. Positive case: verified existing exec_dir anchor still allows creating nested job subdir.
    exec_dir = tmp_path / "exec"
    exec_dir.mkdir()
    est = os.lstat(exec_dir)
    exec_id = (est.st_dev, est.st_ino)
    nested_job = exec_dir / "job"
    with open_anchored_dir(nested_job, protected=(), must_be_under=exec_dir, expected_under_id=exec_id, create=True) as (_, res, nid):
        assert res == nested_job.resolve()
        nst = os.lstat(nested_job)
        assert nid == (nst.st_dev, nst.st_ino)
    assert nested_job.is_dir()


def test_s1b_write_file_exclusive_path_never_calls_path_chmod(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R3 P0-2: write_file_exclusive_path never falls back to post-close path-based os.chmod."""
    from utils import protected_paths

    chmod_calls: list[Any] = []
    monkeypatch.delattr(protected_paths.os, "fchmod", raising=False)
    monkeypatch.setattr(protected_paths.os, "chmod", lambda *a, **kw: chmod_calls.append((a, kw)))

    target = tmp_path / "manifest.json"
    file_id = protected_paths.write_file_exclusive_path(target, b'{"ok":true}\n', mode=0o600, exact_mode=True)
    assert chmod_calls == []
    assert target.read_bytes() == b'{"ok":true}\n'
    st = os.lstat(target)
    assert file_id == (st.st_dev, st.st_ino)


# ---------------------------------------------------------------------------
# 9. NERE-3253 (CB-7) Non-dir_fd / Windows fallback contract regressions
# ---------------------------------------------------------------------------


def test_cb7_write_bytes_anchored_and_safe_cleanup_no_dir_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CB-7: non-dir_fd write_bytes_anchored & safe_cleanup_owned_dir enforce symlinks, protected overlap, roots, O_BINARY, and drift."""
    from utils import protected_paths as pp

    monkeypatch.setattr(pp, "_HAS_DIR_FD", False)
    sentinel = 0x40000000
    seen_flags: list[int] = []
    real_open = os.open

    def _capture_open(path: Any, flags: int, *a: Any, **kw: Any) -> int:
        if flags & os.O_EXCL:
            seen_flags.append(flags)
        return real_open(path, flags & ~sentinel, *a, **kw)

    monkeypatch.setattr(pp.os, "O_BINARY", sentinel, raising=False)
    monkeypatch.setattr(pp.os, "open", _capture_open)

    # 1. Normal write & overwrite succeed and bitwise include O_BINARY.
    base = tmp_path / "out_base"
    base.mkdir()
    bst = os.lstat(base)
    base_id = (bst.st_dev, bst.st_ino)
    out = base / "sub" / "result.json"
    assert pp.write_bytes_anchored(out, b'{"v":1}\n', protected=(), must_be_under=base, expected_under_id=base_id) == out.resolve()
    assert pp.write_bytes_anchored(out, b'{"v":2}\n', protected=(), must_be_under=base, expected_under_id=base_id) == out.resolve()
    assert out.read_bytes() == b'{"v":2}\n' and len(seen_flags) == 2 and all(f & sentinel for f in seen_flags)

    # 2. Rejects volume root, symlink leaf, symlink parent, protected source & hardlink, and deleted/drifted base.
    secret = tmp_path / "readonly.duckdb"
    secret.write_bytes(b"SECRET_DB")
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(base)
    sym_leaf = base / "sym_leaf.json"
    sym_leaf.symlink_to(secret)
    hard_leaf = base / "hard_leaf.json"
    os.link(secret, hard_leaf)

    with pytest.raises(ValueError, match="filesystem or volume root"):
        pp.write_bytes_anchored(_VOL_DISK, b"{}", protected=())
    with pytest.raises(ValueError, match="symlink"):
        pp.write_bytes_anchored(sym_parent / "x.json", b"{}", protected=())
    with pytest.raises(ValueError, match="symlink"):
        pp.write_bytes_anchored(sym_leaf, b"{}", protected=())
    with pytest.raises(ValueError, match="overlaps protected"):
        pp.write_bytes_anchored(secret, b"{}", protected=(secret,))
    with pytest.raises(ValueError, match="overlaps protected|protected"):
        pp.write_bytes_anchored(hard_leaf, b"{}", protected=(secret,))
    assert secret.read_bytes() == b"SECRET_DB"

    # Base dir drift (rename-aside avoids ext4 inode reuse) & deleted bound base must NOT recreate.
    drift_base = tmp_path / "drift_base"
    drift_base.mkdir()
    dst = os.lstat(drift_base)
    orig_drift_id = (dst.st_dev, dst.st_ino)
    drift_base.rename(tmp_path / "drift_base_moved")
    drift_base.mkdir()
    assert (os.lstat(drift_base).st_dev, os.lstat(drift_base).st_ino) != orig_drift_id
    with pytest.raises(ValueError, match="identity drifted"):
        pp.write_bytes_anchored(drift_base / "a.json", b"{}", protected=(), must_be_under=drift_base, expected_under_id=orig_drift_id)
    assert not (drift_base / "a.json").exists()

    del_base = tmp_path / "del_base"
    del_base.mkdir()
    del_id = (os.lstat(del_base).st_dev, os.lstat(del_base).st_ino)
    del_base.rmdir()
    with pytest.raises(ValueError, match="anchored directory open failed"):
        pp.write_bytes_anchored(del_base / "a.json", b"{}", protected=(), must_be_under=del_base, expected_under_id=del_id)
    assert not del_base.exists()

    # 3. Temp-file drift before os.replace refuses replace and leaves swapped file untouched.
    orig_replace = os.replace

    def _swap_tmp_before_replace(src: Any, dst: Any) -> None:
        sp = Path(src)
        sp.rename(sp.parent / "moved_orig.tmp")
        sp.write_bytes(b"INTRUDER")
        raise OSError(errno.EIO, "replace aborted after swap")

    monkeypatch.setattr(pp.os, "replace", _swap_tmp_before_replace)
    with pytest.raises(ValueError, match="identity drifted and was left untouched"):
        pp.write_bytes_anchored(base / "swap_test.json", b'{"x":1}', protected=())
    monkeypatch.setattr(pp.os, "replace", orig_replace)
    intruders = [p for p in base.glob(".swap_test-*.tmp") if p.read_bytes() == b"INTRUDER"]
    assert len(intruders) == 1

    # 4. safe_cleanup_owned_dir under _HAS_DIR_FD=False rejects unowned/symlink/hardlink and cleans owned dirs.
    exec_root = tmp_path / "exec_clean"
    rec = exec_root / "record"
    rec.mkdir(parents=True)
    (rec / "record.json").write_text("{}", encoding="utf-8")
    (rec / "stray.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="unowned or unsafe"):
        pp.safe_cleanup_owned_dir(rec, controlled_root=exec_root, protected=(secret,), allowed_filenames=frozenset({"record.json"}))
    assert (rec / "stray.txt").exists()
    (rec / "stray.txt").unlink()
    pp.safe_cleanup_owned_dir(rec, controlled_root=exec_root, protected=(secret,), allowed_filenames=frozenset({"record.json"}))
    assert not rec.exists()


def test_cb7_export_backtest_snapshot_and_publish_no_dir_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CB-7: export_backtest_snapshot & _publish_staged_snapshot under _HAS_DIR_FD=False (publish, replace, tamper refusal, rollback)."""
    from tests.test_backtest_backend_snapshot import _build_synthetic_fixture
    from tools.backtest_backends import snapshot
    from utils import protected_paths as pp

    fx_dir = tmp_path / "fx"
    fx_dir.mkdir()
    db_path, signal_dir, slot, _, _, _ = _build_synthetic_fixture(fx_dir)
    bindings = {"market_dbs": {"cn_fut_snap": str(db_path)}}
    exec_dir = tmp_path / "exec_snap"
    monkeypatch.setattr(pp, "_HAS_DIR_FD", False)

    # 1. First publish + second safe replace succeed with zero temp leftovers.
    r1 = snapshot.export_backtest_snapshot(signal_dir, exec_dir, slot=slot, data_bindings=bindings)
    r2 = snapshot.export_backtest_snapshot(signal_dir, exec_dir, slot=slot, data_bindings=bindings)
    assert r1.manifest_sha256 == r2.manifest_sha256 and r2.snapshot_dir.is_dir()
    assert not list((exec_dir / "job").glob(".snapshot_publish_*"))
    assert not list((exec_dir / "job").glob(".snapshot_backup_*"))

    # 2. Tampering 1 byte of an existing snapshot file refuses replacement and preserves existing dir.
    part_path = r2.snapshot_dir / r2.manifest.files[0].relpath
    orig_bytes = part_path.read_bytes()
    tampered = bytes([orig_bytes[0] ^ 0xFF]) + orig_bytes[1:]
    part_path.write_bytes(tampered)
    with pytest.raises(snapshot.SnapshotExportError, match="digest/size mismatch"):
        snapshot.export_backtest_snapshot(signal_dir, exec_dir, slot=slot, data_bindings=bindings)
    assert part_path.read_bytes() == tampered
    assert not list((exec_dir / "job").glob(".snapshot_publish_*"))

    # 3. Publish failure after swap rolls back cleanly; double failure preserves sole backup.
    stage, job = tmp_path / "stage_rb", tmp_path / "job_rb"
    live = job / "snapshot"
    _make_verified_snapshot_dir(stage, b"new_v2")
    old_file = _make_verified_snapshot_dir(live, b"old_v1")
    rel = old_file.relative_to(live)
    orig_rename = os.rename
    fail_once = True

    def _fail_publish_only(src: Any, dst: Any) -> None:
        nonlocal fail_once
        if Path(dst).name == "snapshot" and Path(src).name.startswith(".snapshot_publish_") and fail_once:
            fail_once = False
            raise OSError(errno.EIO, "publish failed")
        orig_rename(src, dst)

    monkeypatch.setattr(snapshot.os, "rename", _fail_publish_only)
    with pytest.raises(snapshot.SnapshotExportError, match="publish failed"):
        snapshot._publish_staged_snapshot(stage, job, live)
    assert (live / rel).read_bytes() == b"old_v1"
    assert not list(job.glob(".snapshot_publish_*")) and not list(job.glob(".snapshot_backup_*"))

    def _fail_publish_and_restore(src: Any, dst: Any) -> None:
        if Path(dst).name == "snapshot":
            raise OSError(errno.EIO, "both failed")
        orig_rename(src, dst)

    monkeypatch.setattr(snapshot.os, "rename", _fail_publish_and_restore)
    with pytest.raises(snapshot.SnapshotExportError, match="both failed.*preserved backup"):
        snapshot._publish_staged_snapshot(stage, job, live)
    (backup,) = job.glob(".snapshot_backup_*")
    assert (backup / rel).read_bytes() == b"old_v1" and not list(job.glob(".snapshot_publish_*"))


def test_cb7_launcher_no_dir_fd_run_reuse_cleanup_and_tamper_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CB-7: launcher under _HAS_DIR_FD=False supports run, reuse, safe cache invalidation, and refuses unowned/drifted artifacts."""
    from tests.test_backtest_backend_framework import _FAKE_RUNNER_SRC, _FakeAdapter, _make_fake_env
    from tools.backtest_backends.launcher import launch_backend
    from utils import protected_paths as pp
    from utils.contracts.execution_record import ExecutionRecordError

    lockfile, runner_py = tmp_path / "uv.lock", tmp_path / "runner.py"
    lockfile.write_text("version = 1\n", encoding="utf-8")
    runner_py.write_text(_FAKE_RUNNER_SRC, encoding="utf-8")
    adapter = _FakeAdapter(lockfile, runner_py)
    env_root, exec_dir = tmp_path / "envs", tmp_path / "exec"
    _make_fake_env(adapter, env_root)
    monkeypatch.setattr(pp, "_HAS_DIR_FD", False)

    # 1. First launch writes run_spec + record + run_meta; second launch reuses cache; third invalidates & cleans safely.
    res1 = launch_backend(adapter, execution_dir=exec_dir, bundle_hash="a" * 64, snapshot_manifest_sha256="b" * 64, run_spec={"mode": "ok"}, env_root=env_root)
    assert res1.ok and not res1.reused
    res2 = launch_backend(adapter, execution_dir=exec_dir, bundle_hash="a" * 64, snapshot_manifest_sha256="b" * 64, run_spec={"mode": "ok"}, env_root=env_root)
    assert res2.ok and res2.reused
    res3 = launch_backend(adapter, execution_dir=exec_dir, bundle_hash="c" * 64, snapshot_manifest_sha256="b" * 64, run_spec={"mode": "ok"}, env_root=env_root)
    assert res3.ok and not res3.reused

    # 2. Unowned file inside execution_record refuses cache cleanup and stays untouched.
    unowned = exec_dir / "execution_record" / "user_keep.txt"
    unowned.write_bytes(b"KEEP_ME")
    with pytest.raises(ExecutionRecordError, match="Refusing unsafe cache cleanup"):
        launch_backend(adapter, execution_dir=exec_dir, bundle_hash="d" * 64, snapshot_manifest_sha256="b" * 64, run_spec={"mode": "ok"}, env_root=env_root)
    assert unowned.read_bytes() == b"KEEP_ME"

    # 3. Drifting job_dir during prepare_job fails closed.
    class _DriftAdapter(_FakeAdapter):
        def prepare_job(self, job_dir: Path, run_spec: Any, inputs: Any) -> None:
            job_dir.rename(job_dir.parent / "job_moved")
            job_dir.mkdir()
            (job_dir / "run_spec.json").write_text("{}", encoding="utf-8")

    drift_adapter = _DriftAdapter(lockfile, runner_py)
    _make_fake_env(drift_adapter, env_root)
    with pytest.raises(ExecutionRecordError, match="identity drifted"):
        launch_backend(drift_adapter, execution_dir=tmp_path / "exec_drift", bundle_hash="a" * 64, snapshot_manifest_sha256="b" * 64, run_spec={"mode": "ok"}, env_root=env_root)


def test_cb7_r1_p1_snapshot_path_publish_has_bounded_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gate 1 R1 P1-1 (Reviewer verbatim): non-dir_fd snapshot publish streams 16 MiB partition within 8 MiB peak."""
    import tracemalloc
    from tools.backtest_backends import snapshot
    from utils import protected_paths as pp

    monkeypatch.setattr(pp, "_HAS_DIR_FD", False)
    stage, job = tmp_path / "stage", tmp_path / "job"
    stage.mkdir()
    rel = "partition.parquet"
    with (stage / rel).open("wb") as handle:
        handle.truncate(16 << 20)
    live = job / "snapshot"
    tracemalloc.start()
    try:
        snapshot._publish_staged_snapshot(stage, job, live, stage_relpaths=frozenset({rel}))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert (live / rel).stat().st_size == 16 << 20
    assert peak < (8 << 20)


def test_cb7_r1_p0_pinned_tree_carried_file_ids_and_win32_no_share_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gate 1 R1 P0-1: carried file ids block drifted cleanup; mid-delete dir drift aborts; Win32 pin omits FILE_SHARE_DELETE."""
    import ctypes
    from types import SimpleNamespace
    from utils import protected_paths as pp

    # 1. Carried verified file identity mismatch refuses cleanup and preserves swapped file.
    snap = tmp_path / "backup_snap"
    (snap / "partitions").mkdir(parents=True)
    part = snap / "partitions" / "p.parquet"
    part.write_bytes(b"ORIG")
    orig_st = os.lstat(part)
    orig_id = (orig_st.st_dev, orig_st.st_ino)
    part.rename(tmp_path / "orig_saved.parquet")
    part.write_bytes(b"SWAPPED_BEFORE_CLEANUP")
    assert (os.lstat(part).st_dev, os.lstat(part).st_ino) != orig_id
    with pytest.raises(ValueError, match="identity drifted from verified digest"):
        pp.cleanup_owned_tree_path(
            snap, allowed_relpaths=frozenset({"partitions/p.parquet"}),
            expected_file_ids={"partitions/p.parquet": orig_id},
        )
    assert part.read_bytes() == b"SWAPPED_BEFORE_CLEANUP"

    # 2. Mid-delete directory drift during tree cleanup aborts before unlinking replacement.
    tdir = tmp_path / "mid_drift"
    tdir.mkdir()
    f1, f2 = tdir / "a.txt", tdir / "b.txt"
    f1.write_bytes(b"1"); f2.write_bytes(b"2")
    orig_unlink = os.unlink

    def _drift_after_first_unlink(p: Any) -> None:
        orig_unlink(p)
        if Path(p) == f1:
            tdir.rename(tmp_path / "mid_drift_moved")
            tdir.mkdir()
            (tdir / "b.txt").write_bytes(b"INNOCENT")

    monkeypatch.setattr(pp.os, "unlink", _drift_after_first_unlink)
    with pytest.raises(ValueError, match="identity"):
        pp.cleanup_owned_tree_path(tdir, allowed_relpaths=frozenset({"a.txt", "b.txt"}))
    monkeypatch.setattr(pp.os, "unlink", orig_unlink)
    assert (tdir / "b.txt").read_bytes() == b"INNOCENT"

    # 3. Win32 pin requests FILE_LIST_DIRECTORY|FILE_READ_ATTRIBUTES|SYNCHRONIZE (0x00100081),
    # omits FILE_SHARE_DELETE, uses msvcrt.open_osfhandle + os.fstat for full 128-bit st_ino / 64-bit st_dev,
    # closes via os.close(fd) (never CloseHandle), and closes raw handle if open_osfhandle fails.
    import stat as stat_mod, sys
    pin_dir = tmp_path / "win_pin"
    pin_dir.mkdir()
    big_dev, big_ino = (1 << 40) | 0x5678, (1 << 80) | 0x1234
    fake_st = SimpleNamespace(st_mode=stat_mod.S_IFDIR | 0o755, st_dev=big_dev, st_ino=big_ino, st_reparse_tag=0)
    calls: list[tuple[str, Any]] = []
    real_fstat, real_close, real_lstat = os.fstat, os.close, os.lstat

    class _FakeK32:
        def __init__(self) -> None:
            self.CreateFileW = _create_file
            self.CloseHandle = _close_handle

    def _create_file(path: str, access: int, share: int, sec: Any, disp: int, flags: int, tmpl: Any) -> int:
        calls.append(("CreateFileW", (access, share, disp, flags)))
        return 1234

    def _close_handle(handle: int) -> int:
        calls.append(("CloseHandle", handle))
        return 1

    fake_k32 = _FakeK32()
    fake_wt = SimpleNamespace(
        DWORD=ctypes.c_uint32, LPCWSTR=ctypes.c_wchar_p, LPVOID=ctypes.c_void_p,
        HANDLE=ctypes.c_void_p, BOOL=ctypes.c_int,
    )
    fake_fd = 98765
    fake_msvcrt = SimpleNamespace(open_osfhandle=lambda h, fl: (calls.append(("open_osfhandle", (h, fl))), fake_fd)[1])

    with monkeypatch.context() as mp:
        mp.setattr(pp.os, "name", "nt")
        mp.setattr(ctypes, "WinDLL", lambda *_a, **_kw: fake_k32, raising=False)
        mp.setattr(ctypes, "wintypes", fake_wt, raising=False)
        mp.setitem(sys.modules, "msvcrt", fake_msvcrt)
        mp.setattr(pp.os, "fstat", lambda fd: fake_st if fd == fake_fd else real_fstat(fd))
        mp.setattr(pp.os, "lstat", lambda p: fake_st if os.fspath(p) == os.fspath(pin_dir) else real_lstat(p))
        mp.setattr(pp.os, "close", lambda fd: calls.append(("os.close", fd)) if fd == fake_fd else real_close(fd))
        with pp.pin_directory_path(pin_dir, expected=(big_dev, big_ino), label="win_pin") as (hid, verify_fn):
            verify_fn()
            assert hid == (big_dev, big_ino)
    assert calls[0][0] == "CreateFileW"
    access, share, disp, flags = calls[0][1]
    assert access == 0x00100081  # FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES | SYNCHRONIZE
    assert share == 0x00000003 and (share & 0x00000004) == 0  # NO FILE_SHARE_DELETE
    assert disp == 3 and (flags & 0x02200000) == 0x02200000  # OPEN_EXISTING, BACKUP_SEMANTICS | OPEN_REPARSE_POINT
    assert ("os.close", fake_fd) in calls and not any(c[0] == "CloseHandle" for c in calls)

    # NERE-3259: anchor root (path.parent == path) is exempt from fstat link rejection without instantiating Path(...),
    # while a non-root directory carrying a mount-point reparse tag is still rejected and its fd is closed.
    root_dir = Path(pin_dir.anchor)
    reparse_tag = 0xA0000003
    link_fst = SimpleNamespace(st_mode=stat_mod.S_IFDIR | 0o755, st_dev=big_dev, st_ino=big_ino, st_reparse_tag=reparse_tag)
    calls.clear()
    with monkeypatch.context() as mp:
        mp.setattr(pp.os, "name", "nt")
        mp.setattr(pp, "_WIN_LINK_REPARSE_TAGS", frozenset({reparse_tag}))
        mp.setattr(ctypes, "WinDLL", lambda *_a, **_kw: fake_k32, raising=False)
        mp.setattr(ctypes, "wintypes", fake_wt, raising=False)
        mp.setitem(sys.modules, "msvcrt", fake_msvcrt)
        mp.setattr(pp.os, "fstat", lambda fd: link_fst if fd == fake_fd else real_fstat(fd))
        mp.setattr(pp.os, "lstat", lambda p: fake_st if os.fspath(p) in (os.fspath(root_dir), os.fspath(pin_dir)) else real_lstat(p))
        mp.setattr(pp.os, "close", lambda fd: calls.append(("os.close", fd)) if fd == fake_fd else real_close(fd))
        with pp.pin_directory_path(root_dir, expected=(big_dev, big_ino), label="win_root") as (hid, verify_fn):
            verify_fn()
            assert hid == (big_dev, big_ino)
        with pytest.raises(ValueError, match="symlink not allowed"):
            with pp.pin_directory_path(pin_dir, expected=(big_dev, big_ino), label="win_pin"):
                pass
    assert calls.count(("os.close", fake_fd)) == 2

    # open_osfhandle failure closes the raw Win32 handle without leaking.
    calls.clear()
    bad_msvcrt = SimpleNamespace(open_osfhandle=lambda *_a: (_ for _ in ()).throw(OSError("osfhandle failed")))
    with monkeypatch.context() as mp:
        mp.setattr(pp.os, "name", "nt")
        mp.setattr(ctypes, "WinDLL", lambda *_a, **_kw: fake_k32, raising=False)
        mp.setattr(ctypes, "wintypes", fake_wt, raising=False)
        mp.setitem(sys.modules, "msvcrt", bad_msvcrt)
        with pytest.raises(OSError, match="osfhandle failed"):
            with pp.pin_directory_path(pin_dir, label="win_pin"):
                pass
    assert ("CloseHandle", 1234) in calls

    # 4. Nested subdirs (partitions/bars/p.parquet) are pinned during _copy_stage_into_path and
    # cleanup_owned_tree_path, and each dir pin is released right before its own os.rmdir while parent stays pinned.
    from contextlib import contextmanager
    from tools.backtest_backends import snapshot

    stage_n, dst_n = tmp_path / "nested_stage", tmp_path / "nested_dst"
    (stage_n / "partitions" / "bars").mkdir(parents=True)
    (stage_n / "partitions" / "bars" / "p.parquet").write_bytes(b"NESTED")
    dst_n.mkdir()
    dst_n_id = (os.lstat(dst_n).st_dev, os.lstat(dst_n).st_ino)
    active_pins: set[Path] = set()
    copy_pin_snaps: list[set[Path]] = []
    unlink_pin_snaps: list[tuple[Path, set[Path]]] = []
    rmdir_pin_snaps: list[tuple[Path, set[Path]]] = []
    real_pin = pp.pin_directory_path
    real_copy = pp.copy_regular_file_exclusive_path
    real_rmdir = os.rmdir

    @contextmanager
    def _track_pin(path: Path, *a: Any, **kw: Any):
        with real_pin(path, *a, **kw) as res:
            active_pins.add(Path(path))
            try: yield res
            finally: active_pins.discard(Path(path))

    def _track_copy(src: Path, dst: Path, *a: Any, **kw: Any):
        copy_pin_snaps.append(set(active_pins))
        return real_copy(src, dst, *a, **kw)

    def _track_unlink(p: Any) -> None:
        unlink_pin_snaps.append((Path(p), set(active_pins)))
        orig_unlink(p)

    def _track_rmdir(p: Any) -> None:
        rmdir_pin_snaps.append((Path(p), set(active_pins)))
        real_rmdir(p)

    with monkeypatch.context() as mp:
        mp.setattr(pp, "pin_directory_path", _track_pin)
        mp.setattr(snapshot, "pin_directory_path", _track_pin)
        mp.setattr(snapshot, "copy_regular_file_exclusive_path", _track_copy)
        mp.setattr(pp.os, "unlink", _track_unlink)
        mp.setattr(pp.os, "rmdir", _track_rmdir)
        copied_ids: dict[str, tuple[int, int]] = {}
        snapshot._copy_stage_into_path(stage_n, dst_n, dst_n_id, frozenset({"partitions/bars/p.parquet"}), copied_ids)
        assert not active_pins
        assert {stage_n, stage_n / "partitions", stage_n / "partitions" / "bars", dst_n, dst_n / "partitions", dst_n / "partitions" / "bars"}.issubset(copy_pin_snaps[0])

        pp.cleanup_owned_tree_path(dst_n, allowed_relpaths=frozenset({"partitions/bars/p.parquet"}), expected_id=dst_n_id, expected_file_ids=copied_ids)
        assert not active_pins and not dst_n.exists()
    assert {dst_n.parent, dst_n, dst_n / "partitions", dst_n / "partitions" / "bars"}.issubset(unlink_pin_snaps[0][1])
    for rm_path, pins_at_rm in rmdir_pin_snaps:
        assert rm_path not in pins_at_rm and rm_path.parent in pins_at_rm


# ---------------------------------------------------------------------------
# 10. NERE-3267 (T2-C) Path-safety symmetry across exporter, verifier, local_outputs, gates, launcher
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_dir_fd", [True, False], ids=["posix_dir_fd", "no_dir_fd"])
def test_t2c_signal_export_direct_api_protection_and_publish_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_dir_fd: bool,
) -> None:
    """Spec-First #1 (I5/I6): direct exporter.py API blocks readonly roots, symlinks, DB sidecars, and preserves verified prior on mid-publish failure."""
    from targets.signal_export import exporter as sig_exp
    from targets._contracts.manifest import verify_deploy_manifest
    from tests.test_public_mcp import _make_minimal_signal_bundle
    from utils import protected_paths as pp

    if not use_dir_fd:
        monkeypatch.setattr(pp, "_HAS_DIR_FD", False)
    ro_dir = tmp_path / "ro_root"
    ro_dir.mkdir()
    db_dir = tmp_path / "db_dir"
    db_dir.mkdir()
    db_path = db_dir / "market.duckdb"
    db_path.write_bytes(b"KEEP_DB")
    wal_path = Path(f"{db_path}.wal")
    shm_path = Path(f"{db_path}.shm")
    wal_path.write_bytes(b"KEEP_WAL")
    shm_path.write_bytes(b"KEEP_SHM")
    monkeypatch.setenv("QUANT_PROTECTED_READONLY_ROOTS", str(ro_dir))
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {"m1": str(db_path)}}))

    bdir = _make_minimal_signal_bundle(tmp_path / "bundle")
    pos_v1 = [{"timestamp_utc": "2024-03-01T07:00:00Z", "session_id": "2024-03-01", "instrument_id": "000001.XSHE", "target_weight": 0.4}]
    pos_v2 = [{"timestamp_utc": "2024-03-01T07:00:00Z", "session_id": "2024-03-01", "instrument_id": "000001.XSHE", "target_weight": 0.6}]
    pos_v3 = [{"timestamp_utc": "2024-03-01T07:00:00Z", "session_id": "2024-03-01", "instrument_id": "000001.XSHE", "target_weight": 0.8}]

    sym_to_ro = tmp_path / "sym_ro"
    sym_to_ro.symlink_to(ro_dir)
    for bad_target in (ro_dir, ro_dir / "nested", sym_to_ro, sym_to_ro / "child", db_dir, db_path, wal_path, shm_path):
        with pytest.raises(DeployTargetError) as exc_info:
            sig_exp.export_signal_artifacts(bdir, bad_target, target_positions=pos_v1, formats=("jsonl",))
        assert exc_info.value.code == TARGET_ARTIFACT_INTEGRITY_FAILED
    assert not list(ro_dir.iterdir())
    assert db_path.read_bytes() == b"KEEP_DB" and wal_path.read_bytes() == b"KEEP_WAL" and shm_path.read_bytes() == b"KEEP_SHM"

    # Managed destination symlink/hardlink pointing to protected DB sidecar inside an otherwise clean dir is rejected.
    bad_dir = tmp_path / "bad_managed"
    bad_dir.mkdir()
    (bad_dir / "deploy_manifest.json").symlink_to(wal_path)
    with pytest.raises(DeployTargetError) as exc_info:
        sig_exp.export_signal_artifacts(bdir, bad_dir, target_positions=pos_v1, formats=("jsonl",))
    assert exc_info.value.code == TARGET_ARTIFACT_INTEGRITY_FAILED and wal_path.read_bytes() == b"KEEP_WAL"

    bad_hard = tmp_path / "bad_hard"
    bad_hard.mkdir()
    os.link(shm_path, bad_hard / "trade_orders.jsonl")
    with pytest.raises(DeployTargetError) as exc_info:
        sig_exp.export_signal_artifacts(bdir, bad_hard, target_positions=pos_v1, formats=("jsonl",))
    assert exc_info.value.code == TARGET_ARTIFACT_INTEGRITY_FAILED and shm_path.read_bytes() == b"KEEP_SHM"

    # Full lifecycle: first publish (v1) -> normal replace (v2) -> mid-publish failure retains verified v2 with zero leftovers.
    assert not hasattr(sig_exp, "_BUILTIN_OS_REPLACE")
    out_dir = tmp_path / "live_export"
    m1 = sig_exp.export_signal_artifacts(bdir, out_dir, target_positions=pos_v1, formats=("jsonl",), created_at_utc="2024-03-01T08:00:00Z")
    assert verify_deploy_manifest(out_dir).manifest_hash == m1.manifest_hash

    m2 = sig_exp.export_signal_artifacts(bdir, out_dir, target_positions=pos_v2, formats=("jsonl",), created_at_utc="2024-03-01T09:00:00Z")
    assert m2.manifest_hash != m1.manifest_hash
    v2_snap = {name: (out_dir / name).read_bytes() for name in ("target_positions.jsonl", "trade_orders.jsonl", "deploy_manifest.json")}

    real_replace = os.replace
    saw_dir_fd: list[bool] = []

    def _fail_orders_replace(src: Any, dst: Any, **kw: Any) -> None:
        saw_dir_fd.append("src_dir_fd" in kw and "dst_dir_fd" in kw)
        if Path(dst).name == "trade_orders.jsonl":
            raise OSError(errno.EIO, "injected mid-publish replace failure")
        real_replace(src, dst, **kw)

    monkeypatch.setattr(sig_exp.os, "replace", _fail_orders_replace)
    with pytest.raises(DeployTargetError) as exc_info:
        sig_exp.export_signal_artifacts(bdir, out_dir, target_positions=pos_v3, formats=("jsonl",), created_at_utc="2024-03-01T10:00:00Z")
    assert exc_info.value.code == TARGET_ARTIFACT_INTEGRITY_FAILED
    assert all(saw_dir_fd) if use_dir_fd else not any(saw_dir_fd)
    for name, expected_bytes in v2_snap.items():
        assert (out_dir / name).read_bytes() == expected_bytes
    assert verify_deploy_manifest(out_dir).manifest_hash == m2.manifest_hash
    assert not list(out_dir.glob(".signal_export_stage_*")) and not list(out_dir.glob(".signal_export_backup_*"))


def test_t2c_gates_no_dir_fd_fallback_and_drift_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spec-First #2/#3: gates.py delegates to write_bytes_anchored under _HAS_DIR_FD=False, blocking symlinks/escapes/drift."""
    from utils import protected_paths as pp

    monkeypatch.setattr(pp, "_HAS_DIR_FD", False)
    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{}")
    ro_dir = tmp_path / "gate_ro"
    ro_dir.mkdir()
    monkeypatch.setenv("QUANT_PROTECTED_READONLY_ROOTS", str(ro_dir))

    out_dir = tmp_path / "gate_out"
    target = out_dir / "nested" / "result.json"
    auth1, sha1 = gates_handler._write_authorized_json(target, {"v": 1}, protected_inputs=())
    assert target.read_text(encoding="utf-8").strip() == '{\n  "v": 1\n}'
    assert auth1.resolved_path == target.resolve() and len(sha1) == 64

    # Subsequent write using expected_target updates cleanly.
    auth2, _ = gates_handler._write_authorized_json(target, {"v": 2}, protected_inputs=(), expected_target=auth1)
    assert json.loads(target.read_text(encoding="utf-8")) == {"v": 2}

    # Swapping leaf file (keeping old file alive via rename to avoid ext4 inode reuse) is caught fail-closed.
    moved_old = out_dir / "nested" / "old_alive.json"
    target.rename(moved_old)
    target.write_text('{"intruder": true}\n', encoding="utf-8")
    assert (os.lstat(target).st_dev, os.lstat(target).st_ino) != auth2.file_id
    with pytest.raises(gates_handler._GateHandlerError) as exc_info:
        gates_handler._write_authorized_json(target, {"v": 3}, protected_inputs=(), expected_target=auth2)
    assert exc_info.value.error_code == "GATE_PROTECTED_PATH_CONFLICT"
    assert json.loads(target.read_text(encoding="utf-8")) == {"intruder": True}

    # Symlink parent and protected readonly dir fail closed under _HAS_DIR_FD=False.
    sym_dir = tmp_path / "sym_gate"
    sym_dir.symlink_to(out_dir)
    for bad in (sym_dir / "x.json", ro_dir / "x.json", out_dir / ".." / "escape.json"):
        with pytest.raises(gates_handler._GateHandlerError):
            gates_handler._write_authorized_json(bad, {"bad": True}, protected_inputs=())

    # _unlink_authorized_target also works under _HAS_DIR_FD=False and rejects drifted file identity.
    ev = out_dir / "evidence.json"
    auth_ev, _ = gates_handler._write_authorized_json(ev, {"ev": 1}, protected_inputs=())
    gates_handler._unlink_authorized_target(auth_ev, protected_inputs=())
    assert not ev.exists()


@pytest.mark.parametrize("use_dir_fd", [True, False], ids=["posix_dir_fd", "no_dir_fd"])
def test_t2c_launcher_run_meta_rejects_drifted_exec_dir_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_dir_fd: bool,
) -> None:
    """Spec-First #2/#3: launcher.py:326 passes expected_under_id=exec_id and refuses run_meta write on exec_dir drift."""
    from tests.test_backtest_backend_framework import _FAKE_RUNNER_SRC, _FakeAdapter, _make_fake_env
    from tools.backtest_backends import launcher as launcher_mod
    from utils import protected_paths as pp

    if not use_dir_fd:
        monkeypatch.setattr(pp, "_HAS_DIR_FD", False)
    lockfile, runner_py = tmp_path / "uv.lock", tmp_path / "runner.py"
    lockfile.write_text("version = 1\n", encoding="utf-8")
    runner_py.write_text(_FAKE_RUNNER_SRC, encoding="utf-8")
    adapter = _FakeAdapter(lockfile, runner_py)
    env_root, exec_dir = tmp_path / "envs", tmp_path / "exec_drift_meta"
    _make_fake_env(adapter, env_root)

    # Keep original exec_dir alive under a sibling name to prevent ext4 inode reuse when drifting right before run_meta write.
    orig_validate = launcher_mod._validate_record_binding
    kept_aside = tmp_path / "exec_kept_alive"

    def _drift_exec_after_record_validation(record_dir: Path, ed: Path, **kw: Any) -> Any:
        meta = orig_validate(record_dir, ed, **kw)
        ed.rename(kept_aside)
        ed.mkdir()
        assert (os.lstat(ed).st_dev, os.lstat(ed).st_ino) != (os.lstat(kept_aside).st_dev, os.lstat(kept_aside).st_ino)
        return meta

    monkeypatch.setattr(launcher_mod, "_validate_record_binding", _drift_exec_after_record_validation)
    with pytest.raises(ValueError, match="identity drifted"):
        launcher_mod.launch_backend(
            adapter, execution_dir=exec_dir, bundle_hash="a" * 64,
            snapshot_manifest_sha256="b" * 64, run_spec={"mode": "ok"}, env_root=env_root,
        )
    assert not (exec_dir / launcher_mod.RUN_META_FILENAME).exists()


@pytest.mark.parametrize("use_dir_fd", [True, False], ids=["posix_dir_fd", "no_dir_fd"])
def test_t2c_verifier_and_local_outputs_reject_protected_and_symlink_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_dir_fd: bool,
) -> None:
    """Spec-First #2: jq_cloud/verifier.py and utils/local_outputs.py use write_bytes_anchored and reject protected/symlink paths."""
    from targets._contracts.alignment import AlignmentCheckItem, AlignmentReport
    from targets.jq_cloud import verifier as jq_verifier
    from utils import local_outputs as lo
    from utils import protected_paths as pp

    if not use_dir_fd:
        monkeypatch.setattr(pp, "_HAS_DIR_FD", False)
    ro_dir = tmp_path / "ro_dir"
    ro_dir.mkdir()
    db_path = tmp_path / "bound.duckdb"
    db_path.write_bytes(b"KEEP_BOUND_DB")
    wal_path = Path(f"{db_path}.wal")
    wal_path.write_bytes(b"KEEP_BOUND_WAL")
    monkeypatch.setenv("QUANT_PROTECTED_READONLY_ROOTS", str(ro_dir))
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {"m1": str(db_path)}}))

    real_dir = tmp_path / "safe_dir"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_dir)
    sym_leaf = real_dir / jq_verifier.ALIGNMENT_REPORT_FILENAME
    sym_leaf.symlink_to(wal_path)

    dummy_report = AlignmentReport("jq_cloud", True, "a" * 64, (AlignmentCheckItem("ok", True),), (), {}, 0.0, "")
    for bad_root in (ro_dir, sym_dir, real_dir):
        with pytest.raises(ValueError, match="overlaps protected|symlink"):
            jq_verifier._write_report(dummy_report, bad_root)
    sym_leaf.unlink()
    jq_verifier._write_report(dummy_report, real_dir)
    assert json.loads((real_dir / jq_verifier.ALIGNMENT_REPORT_FILENAME).read_text(encoding="utf-8")) == dummy_report.to_dict()

    # local_outputs.write_json rejects protected roots, bound DB/sidecar, and symlink targets/parents.
    sym_json = real_dir / "sym.json"
    sym_json.symlink_to(wal_path)
    for bad_json in (ro_dir / "a.json", db_path, wal_path, sym_dir / "a.json", sym_json):
        with pytest.raises(ValueError, match="overlaps protected|symlink"):
            lo.write_json(bad_json, {"x": 1})
    assert db_path.read_bytes() == b"KEEP_BOUND_DB" and wal_path.read_bytes() == b"KEEP_BOUND_WAL"

    ok_json = real_dir / "ok.json"
    lo.write_json(ok_json, {"x": 1, "nan": float("nan")})
    assert json.loads(ok_json.read_text(encoding="utf-8")) == {"x": 1, "nan": None}

    # local_outputs.check_output_directory & reserve_output_directory reject protected roots & symlink parents.
    for bad_dir in (ro_dir / "sub", sym_dir / "sub"):
        with pytest.raises(ValueError, match="overlaps protected|symlink"):
            lo.check_output_directory(bad_dir, overwrite=True)
        with pytest.raises(ValueError, match="overlaps protected|symlink"):
            with lo.reserve_output_directory(bad_dir, overwrite=True):
                pass


def test_t2c_r1_p0_signal_export_pins_stage_and_backup_dirs_no_dir_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gate 1 R1 P0-1: non-dir_fd signal_export pins stage & backup dirs across writes/publish/rollback and unpins before rmdir."""
    from contextlib import contextmanager
    from targets.signal_export import exporter as sig_exp
    from tests.test_public_mcp import _make_minimal_signal_bundle
    from utils import protected_paths as pp

    monkeypatch.setattr(pp, "_HAS_DIR_FD", False)
    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{}")
    bdir = _make_minimal_signal_bundle(tmp_path / "bundle")
    out_dir = tmp_path / "live_pin"
    pos1 = [{"timestamp_utc": "2024-03-01T07:00:00Z", "session_id": "2024-03-01", "instrument_id": "000001.XSHE", "target_weight": 0.25}]
    pos2 = [{"timestamp_utc": "2024-03-01T07:00:00Z", "session_id": "2024-03-01", "instrument_id": "000001.XSHE", "target_weight": 0.55}]
    sig_exp.export_signal_artifacts(bdir, out_dir, target_positions=pos1, formats=("jsonl",))

    active_pins: set[Path] = set()
    write_pins: list[tuple[Path, set[Path]]] = []
    replace_pins: list[tuple[Path, set[Path]]] = []
    rmdir_pins: list[tuple[Path, set[Path]]] = []
    real_pin = pp.pin_directory_path
    real_write = pp.write_file_exclusive_path
    real_replace = os.replace
    real_rmdir = os.rmdir

    @contextmanager
    def _track_pin(path: Path, *a: Any, **kw: Any):
        with real_pin(path, *a, **kw) as res:
            active_pins.add(Path(path))
            try: yield res
            finally: active_pins.discard(Path(path))

    def _track_write(path: Path, *a: Any, **kw: Any):
        write_pins.append((Path(path), set(active_pins)))
        return real_write(path, *a, **kw)

    def _track_replace(src: Any, dst: Any, **kw: Any) -> None:
        replace_pins.append((Path(src), set(active_pins)))
        if Path(src).parent.name.startswith(".signal_export_stage_") and Path(dst).name == "trade_orders.jsonl":
            raise OSError(errno.EIO, "injected publish error")
        real_replace(src, dst, **kw)

    def _track_rmdir(p: Any) -> None:
        rmdir_pins.append((Path(p), set(active_pins)))
        real_rmdir(p)

    with monkeypatch.context() as mp:
        mp.setattr(sig_exp, "pin_directory_path", _track_pin)
        mp.setattr(sig_exp, "write_file_exclusive_path", _track_write)
        mp.setattr(sig_exp.os, "replace", _track_replace)
        mp.setattr(pp.os, "rmdir", _track_rmdir)
        with pytest.raises(DeployTargetError):
            sig_exp.export_signal_artifacts(bdir, out_dir, target_positions=pos2, formats=("jsonl",))

    out_res = out_dir.resolve()
    assert not active_pins
    assert write_pins and all(out_res in pins and fp.parent in pins for fp, pins in write_pins)
    assert any(fp.parent.name.startswith(".signal_export_stage_") for fp, _ in write_pins)
    assert any(fp.parent.name.startswith(".signal_export_backup_") for fp, _ in write_pins)
    assert replace_pins and all(out_res in pins and src.parent in pins for src, pins in replace_pins)
    assert any(src.parent.name.startswith(".signal_export_stage_") for src, _ in replace_pins)
    assert any(src.parent.name.startswith(".signal_export_backup_") for src, _ in replace_pins)
    assert len(rmdir_pins) == 2
    for rm_dir, pins in rmdir_pins:
        assert rm_dir not in pins and out_res in pins


@pytest.mark.parametrize("use_dir_fd", [True, False], ids=["posix_dir_fd", "no_dir_fd"])
def test_t2c_r1_p0_stage_demo_output_anchored_publish_and_drift_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_dir_fd: bool,
) -> None:
    """Gate 1 R1 P0-2: stage_demo_output anchors publish/cleanup to pre-verified dir identity and publishes summary.json last."""
    from utils import local_outputs as lo
    from utils import protected_paths as pp

    if not use_dir_fd:
        monkeypatch.setattr(pp, "_HAS_DIR_FD", False)
    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{}")

    # 1. Normal publish keeps summary.json strictly last and uses dir_fd on POSIX.
    out_ok = tmp_path / "demo_ok"
    publish_order: list[tuple[str, bool]] = []
    real_replace = os.replace

    def _rec_replace(src: Any, dst: Any, **kw: Any) -> None:
        publish_order.append((Path(dst).name, "src_dir_fd" in kw and "dst_dir_fd" in kw))
        real_replace(src, dst, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(lo.os, "replace", _rec_replace)
        with lo.stage_demo_output(out_ok, overwrite=True) as staged:
            (staged / "a_artifact.txt").write_text("A", encoding="utf-8")
            (staged / "z_artifact.txt").write_text("Z", encoding="utf-8")
            (staged / "summary.json").write_text('{"ok": true}\n', encoding="utf-8")
    assert [name for name, _ in publish_order] == ["a_artifact.txt", "z_artifact.txt", "summary.json"]
    assert all(used_fd for _, used_fd in publish_order) if use_dir_fd else not any(used_fd for _, used_fd in publish_order)
    assert not list(out_ok.glob(".demo-*"))

    # 2. Swapping output_dir aside during caller execution (keeping old dir alive to prevent inode reuse) never writes into intruder dir.
    out_drift = tmp_path / "demo_drift"
    moved_orig = tmp_path / "demo_orig_alive"
    if use_dir_fd:
        with lo.stage_demo_output(out_drift, overwrite=True) as staged:
            (staged / "data.txt").write_text("NEW", encoding="utf-8")
            (staged / "summary.json").write_text('{"ok": true}\n', encoding="utf-8")
            out_drift.rename(moved_orig)
            out_drift.mkdir()
        assert not (out_drift / "summary.json").exists() and not (out_drift / "data.txt").exists()
        assert (moved_orig / "summary.json").is_file() and (moved_orig / "data.txt").read_text(encoding="utf-8") == "NEW"
        assert not list(moved_orig.glob(".demo-*"))
    else:
        with pytest.raises(ValueError, match="identity drifted|identity invalid"):
            with lo.stage_demo_output(out_drift, overwrite=True) as staged:
                (staged / "data.txt").write_text("NEW", encoding="utf-8")
                (staged / "summary.json").write_text('{"ok": true}\n', encoding="utf-8")
                out_drift.rename(moved_orig)
                out_drift.mkdir()
        assert not (out_drift / "summary.json").exists() and not (out_drift / "data.txt").exists()


@pytest.mark.parametrize("use_dir_fd", [True, False], ids=["posix_dir_fd", "no_dir_fd"])
def test_t2c_r1_p0_gates_uses_committed_ids_without_post_write_lstat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_dir_fd: bool,
) -> None:
    """Gate 1 R1 P0-3: _write_authorized_json takes parent/file IDs directly from write_bytes_anchored_with_ids without post-write lstat."""
    from utils import protected_paths as pp

    if not use_dir_fd:
        monkeypatch.setattr(pp, "_HAS_DIR_FD", False)
    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{}")

    target = tmp_path / "gate_ids" / "evidence.json"
    real_writer = gates_handler.write_bytes_anchored_with_ids
    real_lstat = os.lstat
    after_write = False
    post_write_lstats: list[Any] = []

    def _wrapped_writer(*a: Any, **kw: Any):
        nonlocal after_write
        res = real_writer(*a, **kw)
        after_write = True
        return res

    def _watch_lstat(p: Any, *a: Any, **kw: Any):
        if after_write:
            post_write_lstats.append(p)
        return real_lstat(p, *a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(gates_handler, "write_bytes_anchored_with_ids", _wrapped_writer)
        mp.setattr(gates_handler.os, "lstat", _watch_lstat)
        auth, sha = gates_handler._write_authorized_json(target, {"ev": 1}, protected_inputs=())

    assert post_write_lstats == [] and len(sha) == 64
    pst, fst = os.lstat(target.parent), os.lstat(target)
    assert auth.ancestor_id == (pst.st_dev, pst.st_ino) and auth.file_id == (fst.st_dev, fst.st_ino)
    gates_handler._unlink_authorized_target(auth, protected_inputs=())
    assert not target.exists()


def test_t2c_post_replace_check_failure_keeps_prior(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from targets._contracts.manifest import verify_deploy_manifest
    from targets.signal_export import exporter as exp
    from tests.test_public_mcp import _make_minimal_signal_bundle
    from utils import protected_paths as pp
    monkeypatch.setattr(pp, "_HAS_DIR_FD", False)
    bundle, out = _make_minimal_signal_bundle(tmp_path / "bundle"), tmp_path / "live"
    row = dict(timestamp_utc="2024-03-01T07:00:00Z", session_id="2024-03-01",
               instrument_id="000001.XSHE", target_weight=0.25)
    prior = exp.export_signal_artifacts(bundle, out, target_positions=[row], formats=("jsonl",))
    artifact = out / "target_positions.jsonl"
    saved, real_pin = artifact.read_bytes(), exp.pin_directory_path
    @contextmanager
    def pin_with_io_error(path, *args, **kwargs):
        with real_pin(path, *args, **kwargs) as (identity, verify):
            def check():
                verify()
                if path.name.startswith(".signal_export_stage_") and artifact.read_bytes() != saved:
                    raise OSError(errno.EIO, "post-publish verification error")
            yield identity, check
    monkeypatch.setattr(exp, "pin_directory_path", pin_with_io_error)
    with pytest.raises(DeployTargetError, match="post-publish verification error"):
        exp.export_signal_artifacts(bundle, out, target_positions=[dict(row, target_weight=0.55)], formats=("jsonl",))
    assert artifact.read_bytes() == saved and verify_deploy_manifest(out).manifest_hash == prior.manifest_hash


def test_t2c_post_replace_unrecoverable_rollback_preserves_backup(tmp_path, monkeypatch):
    """Gate 1 R2 P0: when post-replace check fails AND rollback cannot complete, recoverable backup is preserved."""
    from contextlib import contextmanager
    from targets.signal_export import exporter as exp
    from tests.test_public_mcp import _make_minimal_signal_bundle
    from utils import protected_paths as pp

    monkeypatch.setattr(pp, "_HAS_DIR_FD", False)
    bundle, out = _make_minimal_signal_bundle(tmp_path / "bundle"), tmp_path / "live"
    row = dict(timestamp_utc="2024-03-01T07:00:00Z", session_id="2024-03-01",
               instrument_id="000001.XSHE", target_weight=0.25)
    exp.export_signal_artifacts(bundle, out, target_positions=[row], formats=("jsonl",))
    artifact = out / "target_positions.jsonl"
    saved, real_pin = artifact.read_bytes(), exp.pin_directory_path

    @contextmanager
    def pin_fail_root_after_replace(path, *args, **kwargs):
        with real_pin(path, *args, **kwargs) as (identity, verify):
            def check():
                verify()
                if Path(path) == out.resolve() and artifact.read_bytes() != saved:
                    raise OSError(errno.EIO, "root verification failed after replace")
            yield identity, check

    monkeypatch.setattr(exp, "pin_directory_path", pin_fail_root_after_replace)
    with pytest.raises(DeployTargetError, match="preserved backup"):
        exp.export_signal_artifacts(bundle, out, target_positions=[dict(row, target_weight=0.55)], formats=("jsonl",))
    (backup_dir,) = out.glob(".signal_export_backup_*")
    assert (backup_dir / "target_positions.jsonl").read_bytes() == saved


# ---------------------------------------------------------------------------
# 8. NERE-3299 (AK-1): Write-time external mount liveness & identity protection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["posix_dir_fd", "no_dir_fd"])
def test_ak1_local_and_mounted_external_volume_write_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    """Spec-First #1 & #2: local path (no mount_root) and mounted external subdir both succeed with (st_dev, st_ino) anchoring."""
    from utils import protected_paths as pp

    if mode == "no_dir_fd":
        monkeypatch.setattr(pp, "_HAS_DIR_FD", False)

    # Spec-First #1: normal local path without external mount_root.
    local_dir = tmp_path / "runs" / "r1"
    assert pp.validate_output_path(local_dir, label="output_dir") == local_dir.resolve()
    local_file = local_dir / "summary.json"
    assert pp.write_bytes_anchored(local_file, b'{"local": true}\n', protected=()) == local_file.resolve()
    assert local_file.read_bytes() == b'{"local": true}\n'

    # Spec-First #2: mounted external volume subdir keeps (st_dev, st_ino) anchored.
    fake_vol = tmp_path / "fake_vol"
    fake_vol.mkdir()
    vol_res = fake_vol.resolve()
    monkeypatch.setattr(os.path, "ismount", lambda p: Path(p) == vol_res)

    verified_root, mount_id = pp.verify_mount_root(fake_vol)
    assert verified_root == vol_res
    vol_st = os.lstat(vol_res)
    assert mount_id == (vol_st.st_dev, vol_st.st_ino)

    ext_dir = fake_vol / "runs" / "r1"
    assert pp.validate_output_path(ext_dir, label="output_dir", mount_root=fake_vol) == ext_dir.resolve()
    if mode == "posix_dir_fd":
        with pp.open_anchored_dir(
            ext_dir, mount_root=fake_vol, expected_mount_id=mount_id, create=True,
        ) as (dfd, res, dir_id):
            fst = os.fstat(dfd)
            assert res == ext_dir.resolve()
            assert dir_id == (fst.st_dev, fst.st_ino)
            assert dir_id[0] == mount_id[0]
    else:
        res, dir_id = pp.ensure_dir_identity_path(
            ext_dir, mount_root=fake_vol, expected_mount_id=mount_id, create=True,
        )
        assert res == ext_dir.resolve() and dir_id[0] == mount_id[0]

    # File both in nested subdir and directly under mount_root succeeds; exact mount_root or escape rejected.
    nested_file = ext_dir / "metrics.json"
    direct_file = fake_vol / "summary.json"
    assert pp.write_bytes_anchored(nested_file, b'{"ok": 1}\n', protected=(), mount_root=fake_vol, expected_mount_id=mount_id) == nested_file.resolve()
    assert pp.write_bytes_anchored(direct_file, b'{"ok": 2}\n', protected=(), mount_root=fake_vol, expected_mount_id=mount_id) == direct_file.resolve()
    assert nested_file.read_bytes() == b'{"ok": 1}\n' and direct_file.read_bytes() == b'{"ok": 2}\n'

    with pytest.raises(ValueError, match="strict path inside external mount root"):
        pp.validate_output_path(fake_vol, label="output_dir", mount_root=fake_vol)
    with pytest.raises(ValueError, match="strict path inside external mount root"):
        pp.validate_output_path(tmp_path / "outside" / "r1", label="output_dir", mount_root=fake_vol)
    with pytest.raises(ValueError, match="concrete external mount root"):
        pp.verify_mount_root(Path("/"))
    with pytest.raises(ValueError, match="concrete external mount root"):
        pp.verify_mount_root(_VOL_ROOT)


@pytest.mark.parametrize("mode", ["posix_dir_fd", "no_dir_fd"])
@pytest.mark.parametrize("condition", ["missing_mount", "unmounted", "file_not_dir", "symlink_mount"])
def test_ak1_missing_or_unmounted_mount_root_rejected_without_creating_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, condition: str,
) -> None:
    """Spec-First #3: missing, unmounted, non-dir, or symlinked mount_root is rejected with zero local directories created."""
    from utils import protected_paths as pp

    if mode == "no_dir_fd":
        monkeypatch.setattr(pp, "_HAS_DIR_FD", False)

    fake_vol = tmp_path / "fake_vol"
    if condition == "unmounted":
        fake_vol.mkdir()
        monkeypatch.setattr(os.path, "ismount", lambda p: False)
    elif condition == "missing_mount":
        monkeypatch.setattr(os.path, "ismount", lambda p: False)
    elif condition == "file_not_dir":
        fake_vol.write_bytes(b"not-a-dir")
        monkeypatch.setattr(os.path, "ismount", lambda p: True)
    else:
        real_dir = tmp_path / "real_vol"
        real_dir.mkdir()
        fake_vol.symlink_to(real_dir)
        monkeypatch.setattr(os.path, "ismount", lambda p: True)

    target_dir = fake_vol / "runs" / "r1"
    with pytest.raises(ValueError):
        pp.validate_output_path(target_dir, label="output_dir", mount_root=fake_vol)
    if mode == "posix_dir_fd":
        with pytest.raises(ValueError):
            with pp.open_anchored_dir(target_dir, mount_root=fake_vol, create=True):
                pass
    else:
        with pytest.raises(ValueError):
            pp.ensure_dir_identity_path(target_dir, mount_root=fake_vol, create=True)
    with pytest.raises(ValueError):
        pp.write_bytes_anchored(target_dir / "out.json", b"{}", protected=(), mount_root=fake_vol)

    if condition == "missing_mount":
        assert not fake_vol.exists()
    elif condition == "unmounted":
        assert list(fake_vol.iterdir()) == []
    elif condition == "symlink_mount":
        assert list((tmp_path / "real_vol").iterdir()) == []


@pytest.mark.parametrize("mode", ["posix_dir_fd", "no_dir_fd"])
@pytest.mark.parametrize(
    "scenario",
    [
        "ismount_drops_during_walk",
        "ismount_drops_before_mkdir",
        "mount_identity_drifts_before_mkdir",
        "mount_replaced_after_preflight",
        "ismount_drops_before_rename",
    ],
)
def test_ak1_toctou_unmount_or_identity_drift_fails_closed_zero_residue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, scenario: str,
) -> None:
    """Spec-First #4: post-preflight unmount or mount (st_dev, st_ino) drift fails closed with zero directory/file residue."""
    from utils import protected_paths as pp

    if mode == "no_dir_fd":
        monkeypatch.setattr(pp, "_HAS_DIR_FD", False)

    fake_vol = tmp_path / "fake_vol"
    fake_vol.mkdir()
    vol_res = fake_vol.resolve()
    target_dir = fake_vol / "runs" / "r1"

    if scenario == "ismount_drops_during_walk":
        calls = {"n": 0}

        def _drop_on_second(p: Any) -> bool:
            if Path(p) != vol_res:
                return False
            calls["n"] += 1
            return calls["n"] == 1

        monkeypatch.setattr(os.path, "ismount", _drop_on_second)
        with pytest.raises(ValueError, match="not mounted"):
            if mode == "posix_dir_fd":
                with pp.open_anchored_dir(target_dir, mount_root=fake_vol, create=True):
                    pass
            else:
                pp.ensure_dir_identity_path(target_dir, mount_root=fake_vol, create=True)
        assert list(fake_vol.iterdir()) == []
    elif scenario == "ismount_drops_before_mkdir":
        calls = {"n": 0}

        def _drop_on_third(p: Any) -> bool:
            if Path(p) != vol_res:
                return False
            calls["n"] += 1
            return calls["n"] <= 2

        monkeypatch.setattr(os.path, "ismount", _drop_on_third)
        with pytest.raises(ValueError, match="not mounted"):
            if mode == "posix_dir_fd":
                with pp.open_anchored_dir(target_dir, mount_root=fake_vol, create=True):
                    pass
            else:
                pp.ensure_dir_identity_path(target_dir, mount_root=fake_vol, create=True)
        assert list(fake_vol.iterdir()) == []
    elif scenario == "mount_identity_drifts_before_mkdir":
        swapped_dir = tmp_path / "old_vol_detached"
        calls = {"n": 0}

        def _swap_before_mkdir(p: Any) -> bool:
            if Path(p) != vol_res:
                return False
            calls["n"] += 1
            if calls["n"] == 3 and not swapped_dir.exists():
                vol_res.rename(swapped_dir)
                vol_res.mkdir()
            return True

        monkeypatch.setattr(os.path, "ismount", _swap_before_mkdir)
        with pytest.raises(ValueError, match="identity invalid or drifted|identity drifted"):
            if mode == "posix_dir_fd":
                with pp.open_anchored_dir(target_dir, mount_root=fake_vol, create=True):
                    pass
            else:
                pp.ensure_dir_identity_path(target_dir, mount_root=fake_vol, create=True)
        assert list(vol_res.iterdir()) == []
        assert swapped_dir.exists() and list(swapped_dir.iterdir()) == []
    elif scenario == "mount_replaced_after_preflight":
        monkeypatch.setattr(os.path, "ismount", lambda p: Path(p) == vol_res)
        _, orig_mount_id = pp.verify_mount_root(fake_vol)
        detached = tmp_path / "detached_orig"
        vol_res.rename(detached)
        vol_res.mkdir()
        with pytest.raises(ValueError, match="identity drifted"):
            if mode == "posix_dir_fd":
                with pp.open_anchored_dir(target_dir, mount_root=fake_vol, expected_mount_id=orig_mount_id, create=True):
                    pass
            else:
                pp.ensure_dir_identity_path(target_dir, mount_root=fake_vol, expected_mount_id=orig_mount_id, create=True)
        assert list(vol_res.iterdir()) == []
        assert list(detached.iterdir()) == []
    else:
        existing_sub = fake_vol / "runs"
        existing_sub.mkdir()
        out_file = existing_sub / "result.json"
        mounted = {"ok": True}
        monkeypatch.setattr(os.path, "ismount", lambda p: mounted["ok"] and Path(p) == vol_res)

        if mode == "posix_dir_fd":
            orig_write = pp.write_file_at

            def _drop_after_stage(*a: Any, **kw: Any) -> tuple[int, int]:
                res = orig_write(*a, **kw)
                mounted["ok"] = False
                return res

            monkeypatch.setattr(pp, "write_file_at", _drop_after_stage)
        else:
            orig_write = pp.write_file_exclusive_path

            def _drop_after_stage(*a: Any, **kw: Any) -> tuple[int, int]:
                res = orig_write(*a, **kw)
                mounted["ok"] = False
                return res

            monkeypatch.setattr(pp, "write_file_exclusive_path", _drop_after_stage)

        with pytest.raises(ValueError, match="not mounted"):
            pp.write_bytes_anchored(out_file, b'{"x": 1}\n', protected=(), mount_root=fake_vol)
        assert not out_file.exists()
        assert list(existing_sub.iterdir()) == []


@pytest.mark.parametrize(
    "fault",
    ["oserror", "not_implemented", "returns_none", "returns_int_one", "returns_str_truthy", "ismount_missing"],
)
def test_ak1_unreliable_mount_detection_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str,
) -> None:
    """Spec-First #5: OSError, missing ismount, or non-bool unreliable return fails closed for external targets."""
    from utils import protected_paths as pp

    fake_vol = tmp_path / "fake_vol"
    fake_vol.mkdir()
    target = fake_vol / "runs" / "r1"

    if fault == "oserror":
        monkeypatch.setattr(os.path, "ismount", lambda p: (_ for _ in ()).throw(OSError(errno.EIO, "mount probe failed")))
    elif fault == "not_implemented":
        monkeypatch.setattr(os.path, "ismount", lambda p: (_ for _ in ()).throw(NotImplementedError("unsupported")))
    elif fault == "returns_none":
        monkeypatch.setattr(os.path, "ismount", lambda p: None)
    elif fault == "returns_int_one":
        monkeypatch.setattr(os.path, "ismount", lambda p: 1)
    elif fault == "returns_str_truthy":
        monkeypatch.setattr(os.path, "ismount", lambda p: "mounted")
    else:
        monkeypatch.setattr(os.path, "ismount", None)

    with pytest.raises(ValueError, match="mount"):
        pp.validate_output_path(target, label="output_dir", mount_root=fake_vol)
    with pytest.raises(ValueError, match="mount"):
        with pp.open_anchored_dir(target, mount_root=fake_vol, create=True):
            pass
    assert list(fake_vol.iterdir()) == []

    # Normal local path without external mount_root remains unaffected.
    local_target = tmp_path / "local_ok" / "r1"
    assert pp.validate_output_path(local_target, label="output_dir") == local_target.resolve()


@pytest.mark.parametrize(
    "conflict",
    [
        "quant_protected_roots",
        "quant_protected_readonly_roots",
        "bound_db_exact",
        "bound_db_wal",
        "bound_db_profile",
        "bound_db_parent_dir",
        "gates_db_suffix",
    ],
)
def test_ak1_protected_roots_and_bound_db_deny_always_wins_on_mounted_volume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, conflict: str,
) -> None:
    """Spec-First #6: protected env roots, bound market_db (exact/sidecar/parent), and gate DB suffix always reject even when mounted."""
    from utils import protected_paths as pp

    fake_vol = tmp_path / "fake_vol"
    fake_vol.mkdir()
    vol_res = fake_vol.resolve()
    monkeypatch.setattr(os.path, "ismount", lambda p: Path(p) == vol_res)

    ro_sub = fake_vol / "protected_area"
    ro_sub.mkdir()
    db_dir = fake_vol / "market_data"
    db_dir.mkdir()
    bound_db = db_dir / "cn_equity.duckdb"
    bound_db.write_bytes(b"KEEP_DB")

    monkeypatch.delenv("QUANT_PROTECTED_ROOTS", raising=False)
    monkeypatch.delenv("QUANT_PROTECTED_READONLY_ROOTS", raising=False)
    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {"m1": str(bound_db)}}))

    if conflict == "quant_protected_roots":
        monkeypatch.setenv("QUANT_PROTECTED_ROOTS", str(ro_sub))
        target, expect_dir = ro_sub / "out", True
    elif conflict == "quant_protected_readonly_roots":
        monkeypatch.setenv("QUANT_PROTECTED_READONLY_ROOTS", str(ro_sub))
        target, expect_dir = ro_sub / "out", True
    elif conflict == "bound_db_exact":
        target, expect_dir = bound_db, False
    elif conflict == "bound_db_wal":
        target, expect_dir = Path(f"{bound_db}.wal"), False
    elif conflict == "bound_db_profile":
        target, expect_dir = market_db_sidecar_path(bound_db), False
    elif conflict == "bound_db_parent_dir":
        target, expect_dir = db_dir, True
    else:
        with pytest.raises(gates_handler._GateHandlerError) as exc_info:
            gates_handler._assert_authorized_write_target(
                fake_vol / "runs" / "out.duckdb", protected_inputs=(), mount_root=fake_vol,
            )
        assert exc_info.value.error_code == "GATE_PROTECTED_PATH_CONFLICT"
        assert bound_db.read_bytes() == b"KEEP_DB"
        return

    protected = pp.collect_protected_readonly_paths(include_env=True, include_env_bindings=True)
    with pytest.raises(ValueError, match="overlaps protected"):
        pp.validate_output_path(target, label="output_path", protected=protected, expect_dir=expect_dir, mount_root=fake_vol)
    assert bound_db.read_bytes() == b"KEEP_DB"


def test_ak1_consolidated_callers_enforce_mount_protection_and_unmounted_volume_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Consolidated callers (research.py, gates, deploy, implicit volume path) enforce mount liveness consistently."""
    from tests.test_public_mcp import _make_minimal_signal_bundle
    from utils import protected_paths as pp

    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{}")
    fake_vol = tmp_path / "fake_vol"
    fake_vol.mkdir()
    vol_res = fake_vol.resolve()
    mounted = {"flag": True}
    monkeypatch.setattr(os.path, "ismount", lambda p: mounted["flag"] and Path(p) == vol_res)

    bdir = _make_minimal_signal_bundle(tmp_path / "bundle")
    ext_syn = fake_vol / "syn_run"
    ext_gate_file = fake_vol / "gate_run" / "result.json"
    ext_deploy = fake_vol / "deploy_out"

    # Mounted: all callers allow strict subdirs under fake_vol.
    check_synthesis_market_outputs(
        None, {}, ext_syn, ext_syn / "returns",
        files=(ext_syn / "summary.json",), directories=(ext_syn,), mount_root=fake_vol,
    )
    assert gates_handler._is_writable_output_dir(fake_vol / "gate_run", mount_root=fake_vol) is True
    auth = gates_handler._assert_authorized_write_target(ext_gate_file, protected_inputs=(), mount_root=fake_vol)
    assert auth.resolved_path == ext_gate_file.resolve()
    assert deploy_handler.validate_export_output_dir(
        ext_deploy, target_name="signal_export", bundle_dir=bdir, mount_root=fake_vol,
    ) == ext_deploy.resolve()

    # Unmounted: all callers reject fail-closed and create nothing.
    mounted["flag"] = False
    with pytest.raises(ValueError, match="not mounted"):
        check_synthesis_market_outputs(
            None, {}, ext_syn, ext_syn / "returns",
            files=(ext_syn / "summary.json",), directories=(ext_syn,), mount_root=fake_vol,
        )
    assert gates_handler._is_writable_output_dir(fake_vol / "gate_run", mount_root=fake_vol) is False
    with pytest.raises(gates_handler._GateHandlerError) as gate_exc:
        gates_handler._assert_authorized_write_target(ext_gate_file, protected_inputs=(), mount_root=fake_vol)
    assert gate_exc.value.error_code == "GATE_PROTECTED_PATH_CONFLICT"
    with pytest.raises(ValueError, match="not mounted"):
        deploy_handler.validate_export_output_dir(
            ext_deploy, target_name="signal_export", bundle_dir=bdir, mount_root=fake_vol,
        )
    assert list(fake_vol.iterdir()) == []

    # Implicit macOS volume mount root fails closed when unmounted even without explicit mount_root kwarg
    # (simulated via lstat/ismount monkeypatch so the test never probes host volume directories).
    unmounted_vol = _VOL_ROOT / "UnmountedTestVol_AK1"
    unmounted_vol_sub = unmounted_vol / "runs" / "r1"
    orig_lstat = os.lstat

    def _fake_lstat(p: Any, *a: Any, **kw: Any) -> os.stat_result:
        if Path(p) == unmounted_vol or unmounted_vol in Path(p).parents:
            raise FileNotFoundError(errno.ENOENT, "simulated unmounted volume", str(p))
        return orig_lstat(p, *a, **kw)

    monkeypatch.setattr(os, "lstat", _fake_lstat)
    with pytest.raises(ValueError, match="missing or inaccessible|not mounted"):
        pp.validate_output_path(unmounted_vol_sub, label="output_dir")


@pytest.mark.parametrize("use_dir_fd", [True, False])
def test_mount_drops_after_first_mkdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_dir_fd: bool) -> None:
    """Gate 1 R1 P1-1 (Reviewer verbatim): multi-level mkdir rolls back newly-created empty dirs on mid-walk unmount."""
    from utils import protected_paths as pp

    if use_dir_fd and not pp.supports_anchored_dir_fd():
        pytest.skip("dir_fd unavailable")
    monkeypatch.setattr(pp, "_HAS_DIR_FD", use_dir_fd)
    mount = (tmp_path / "fake_mount").resolve()
    mount.mkdir()
    runs = mount / "runs"
    monkeypatch.setattr(os.path, "ismount", lambda p: Path(p) == mount and not runs.exists())
    with pytest.raises(ValueError, match="not mounted"):
        pp.write_bytes_anchored(
            runs / "r1" / "out.json", b"{}", protected=(), mount_root=mount,
        )
    assert list(mount.iterdir()) == []


@pytest.mark.parametrize("use_dir_fd", [True, False])
@pytest.mark.parametrize(
    "scenario",
    ["direct_child_ok", "drops_before_stage", "drops_before_publish", "identity_drifts_before_stage"],
)
def test_ak1_r1_p0_jq_cloud_direct_volume_child_preserves_mount_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_dir_fd: bool, scenario: str,
) -> None:
    """Gate 1 R1 P0-1: jq_cloud captures mount_root & identity from full output_dir (including direct child of volume root)."""
    from tests.test_target_jq_cloud import _build_cloud_bundle
    from utils import protected_paths as pp

    if use_dir_fd and not pp.supports_anchored_dir_fd():
        pytest.skip("dir_fd unavailable")
    monkeypatch.setattr(pp, "_HAS_DIR_FD", use_dir_fd)
    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{}")

    bundle, bundle_dir, factor_files, req_path, _ = _build_cloud_bundle(tmp_path)
    fake_vol = (tmp_path / "sim_vol").resolve()
    fake_vol.mkdir()
    direct_out = fake_vol / "export_01"

    # Simulate auto-detection (mount_root=None) recognizing fake_vol as volume mount root for its strict children only.
    orig_infer = pp.external_volume_mount_root
    monkeypatch.setattr(
        pp, "external_volume_mount_root",
        lambda p: fake_vol if (p != fake_vol and p.is_relative_to(fake_vol)) else orig_infer(p),
    )

    mounted = {"ok": True}
    monkeypatch.setattr(os.path, "ismount", lambda p: mounted["ok"] and Path(p) == fake_vol)

    export_kw = dict(bundle_dir=bundle_dir, factor_files=factor_files, requirements_path=req_path)
    if scenario == "direct_child_ok":
        manifest = jq_compiler.export_bundle(bundle, direct_out, **export_kw)
        assert manifest.target_id == "jq_cloud"
        assert (direct_out / "deploy_manifest.json").is_file()
        return

    if scenario == "drops_before_stage":
        orig_compile = jq_compiler.compile_single_file_strategy

        def _drop_during_compile(*a: Any, **kw: Any) -> str:
            res = orig_compile(*a, **kw)
            mounted["ok"] = False
            return res

        monkeypatch.setattr(jq_compiler, "compile_single_file_strategy", _drop_during_compile)
    elif scenario == "drops_before_publish":
        if use_dir_fd:
            orig_write = jq_compiler.write_file_at

            def _drop_after_stage(*a: Any, **kw: Any) -> tuple[int, int]:
                res = orig_write(*a, **kw)
                mounted["ok"] = False
                return res

            monkeypatch.setattr(jq_compiler, "write_file_at", _drop_after_stage)
        else:
            orig_write = jq_compiler.write_file_exclusive_path

            def _drop_after_stage(*a: Any, **kw: Any) -> tuple[int, int]:
                res = orig_write(*a, **kw)
                mounted["ok"] = False
                return res

            monkeypatch.setattr(jq_compiler, "write_file_exclusive_path", _drop_after_stage)
    else:
        detached = (tmp_path / "detached_vol").resolve()
        orig_compile = jq_compiler.compile_single_file_strategy

        def _swap_vol(*a: Any, **kw: Any) -> str:
            res = orig_compile(*a, **kw)
            fake_vol.rename(detached)
            fake_vol.mkdir()
            return res

        monkeypatch.setattr(jq_compiler, "compile_single_file_strategy", _swap_vol)

    with pytest.raises(DeployTargetError) as exc_info:
        jq_compiler.export_bundle(bundle, direct_out, **export_kw)
    assert exc_info.value.code == TARGET_ARTIFACT_INTEGRITY_FAILED
    assert not direct_out.exists()
    assert list(fake_vol.iterdir()) == []


@pytest.mark.parametrize("failure_mode", ["unmount_after_preflight", "identity_drift_after_preflight"])
def test_ak1_r1_p0_synthesizer_carries_mount_identity_to_execution_dir_and_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_mode: str,
) -> None:
    """Gate 1 R1 P0-2 (synthesis): synthesizer enforces captured mount identity when creating execution_dir and writing artifacts."""
    from factor_synthesis.orchestration.synthesizer import FactorSynthesizer
    from utils import output_paths as out_paths_mod
    from utils import protected_paths as pp

    fake_vol = (tmp_path / "syn_vol").resolve()
    fake_vol.mkdir()
    exec_dir = fake_vol / "runs" / "syn_r1"
    cfg_file = Path(__file__).resolve().parents[1] / "config" / "synthesis" / "presets" / "lasso.yaml"

    # Auto-detect fake_vol as external volume mount root for strict descendants.
    orig_infer = pp.external_volume_mount_root
    monkeypatch.setattr(
        pp, "external_volume_mount_root",
        lambda p: fake_vol if (p != fake_vol and p.is_relative_to(fake_vol)) else orig_infer(p),
    )

    mounted = {"ok": True}
    detached = (tmp_path / "syn_detached").resolve()
    monkeypatch.setattr(os.path, "ismount", lambda p: mounted["ok"] and Path(p) == fake_vol)
    monkeypatch.setattr(out_paths_mod, "execution_directory", lambda *a, **kw: exec_dir)

    orig_capture = pp.capture_mount_root

    def _capture_then_fail(*a: Any, **kw: Any):
        info = orig_capture(*a, **kw)
        if failure_mode == "unmount_after_preflight":
            mounted["ok"] = False
        else:
            fake_vol.rename(detached)
            fake_vol.mkdir()
        return info

    monkeypatch.setattr(pp, "capture_mount_root", _capture_then_fail)
    with pytest.raises(ValueError, match="not mounted|identity drifted"):
        FactorSynthesizer(config_path=str(cfg_file))
    assert not exec_dir.exists()
    assert list(fake_vol.iterdir()) == []
    if failure_mode == "identity_drift_after_preflight":
        assert list(detached.iterdir()) == []


@pytest.mark.parametrize("stage", ["mounted_ok", "drops_before_pub_dir", "drops_before_results_db_write"])
def test_ak1_r1_p0_neutralization_backfill_enforces_write_time_mount_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str,
) -> None:
    """Gate 1 R1 P0-2 (backfill): backfill carries mount identity into pub_dir creation and results_db ingest while allowing mounted DB writes."""
    import numpy as np
    import pandas as pd
    from tests.test_neutralization_backfill import _seed_market_db, _write_factor_to_store
    from utils.market_factor import MarketFactorValueStore

    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{}")
    dates = pd.bdate_range("2024-01-02", periods=10)
    stocks = [f"{i:06d}.XSHE" for i in range(1, 7)]
    market_db = tmp_path / "market.duckdb"
    _seed_market_db(market_db, dates, stocks)
    store_root = tmp_path / "factor_store"
    store = MarketFactorValueStore(store_root)
    rng = np.random.default_rng(7)
    factor_df = pd.DataFrame(rng.normal(size=(6, len(stocks))), index=dates[:6], columns=stocks)
    _write_factor_to_store(store, market_db, factor_id="f_ak1", factor_df=factor_df)

    fake_vol = (tmp_path / "bf_vol").resolve()
    fake_vol.mkdir()
    pub_root = fake_vol / "pub"
    res_db = fake_vol / "res" / "eval.duckdb"
    mounted = {"ok": True}
    monkeypatch.setattr(os.path, "ismount", lambda p: mounted["ok"] and Path(p) == fake_vol)

    bf_kw = dict(
        market_db=market_db, results_db=res_db, factor_store_root=store_root,
        publication_dir=pub_root, factor_ids=["f_ak1"], neutralization_modes=["raw"],
        horizons=(1,), min_cross_section_size=3, min_stocks=3, min_group=2,
        mount_root=fake_vol,
    )
    if stage == "mounted_ok":
        summary = nb.backfill_bar_neutralizations(**bf_kw)
        assert summary["dry_run"] is False and summary["inserted_count"] >= 1
        assert res_db.is_file() and pub_root.is_dir()
        return

    if stage == "drops_before_pub_dir":
        orig_gen = nb.generate_neutralized_variants

        def _drop_before_pub(*a: Any, **kw: Any):
            out = orig_gen(*a, **kw)
            mounted["ok"] = False
            return out

        monkeypatch.setattr(nb, "generate_neutralized_variants", _drop_before_pub)
        with pytest.raises(ValueError, match="not mounted"):
            nb.backfill_bar_neutralizations(**bf_kw)
        assert not pub_root.exists() and not res_db.exists()
        assert list(fake_vol.iterdir()) == []
        return

    # drops_before_results_db_write: pub_dir published while mounted, then drive drops right before results_db ingest.
    orig_map = nb._map_publication_modes

    def _drop_before_ingest(*a: Any, **kw: Any):
        out = orig_map(*a, **kw)
        mounted["ok"] = False
        return out

    monkeypatch.setattr(nb, "_map_publication_modes", _drop_before_ingest)
    with pytest.raises(ValueError, match="not mounted"):
        nb.backfill_bar_neutralizations(**bf_kw)
    assert not res_db.exists() and not res_db.parent.exists()


@pytest.mark.parametrize(
    "downstream_stage",
    [
        "publish_drops_after_labels_before_dir",
        "publish_drops_before_shutil_move",
        "ingest_drops_after_payload_parse_before_lock",
        "ingest_drops_after_flock_before_open_duckdb",
    ],
)
def test_ak1_r2_p0_backfill_downstream_publish_ingest_and_lock_unmount_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, downstream_stage: str,
) -> None:
    """Gate 1 R2 P0: downstream publish, ingest, and duckdb_lock enforce carried mount identity at actual write boundaries."""
    import numpy as np
    import pandas as pd
    from backtest_and_analysis.bar_evaluation import ingest as ingest_mod
    from backtest_and_analysis.evaluation.labels import UnifiedReturnLabeler
    from tests.test_neutralization_backfill import _seed_market_db, _write_factor_to_store
    from tools.agent_harness import time_series_analysis as tsa
    from utils import duckdb_lock as dlock
    from utils.market_factor import MarketFactorValueStore

    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{}")
    dates = pd.bdate_range("2024-01-02", periods=10)
    stocks = [f"{i:06d}.XSHE" for i in range(1, 7)]
    market_db = tmp_path / "market.duckdb"
    _seed_market_db(market_db, dates, stocks)
    store_root = tmp_path / "factor_store"
    store = MarketFactorValueStore(store_root)
    rng = np.random.default_rng(11)
    factor_df = pd.DataFrame(rng.normal(size=(6, len(stocks))), index=dates[:6], columns=stocks)
    _write_factor_to_store(store, market_db, factor_id="f_ak1_r2", factor_df=factor_df)

    fake_vol = (tmp_path / "bf_r2_vol").resolve()
    fake_vol.mkdir()
    pub_root = fake_vol / "pub"
    res_db = fake_vol / "res" / "eval.duckdb"
    mounted = {"ok": True}
    monkeypatch.setattr(os.path, "ismount", lambda p: mounted["ok"] and Path(p) == fake_vol)

    bf_kw = dict(
        market_db=market_db, results_db=res_db, factor_store_root=store_root,
        publication_dir=pub_root, factor_ids=["f_ak1_r2"], neutralization_modes=["raw"],
        horizons=(1,), min_cross_section_size=3, min_stocks=3, min_group=2,
        mount_root=fake_vol,
    )

    if downstream_stage == "publish_drops_after_labels_before_dir":
        orig_label = UnifiedReturnLabeler.label

        def _drop_after_label(self: Any, *a: Any, **kw: Any):
            out = orig_label(self, *a, **kw)
            mounted["ok"] = False
            return out

        monkeypatch.setattr(UnifiedReturnLabeler, "label", _drop_after_label)
        with pytest.raises(ValueError, match="not mounted"):
            nb.backfill_bar_neutralizations(**bf_kw)
        assert not pub_root.exists() and not res_db.exists()
        assert list(fake_vol.iterdir()) == []
        return

    if downstream_stage == "publish_drops_before_shutil_move":
        detached = (tmp_path / "bf_r2_detached").resolve()
        orig_pub_one = tsa._publish_one_legacy_variant

        def _swap_after_stage(*a: Any, **kw: Any):
            out = orig_pub_one(*a, **kw)
            fake_vol.rename(detached)
            fake_vol.mkdir()
            return out

        monkeypatch.setattr(tsa, "_publish_one_legacy_variant", _swap_after_stage)
        with pytest.raises(ValueError, match="identity drifted"):
            nb.backfill_bar_neutralizations(**bf_kw)
        # Local replacement dir stays completely clean (no pub_dir, no .staging_*, no rmtree touch on drifted dir).
        assert list(fake_vol.iterdir()) == []
        assert not res_db.exists()
        # Original detached volume never received a published variant directory outside .staging_*.
        factor_dirs = [p for p in (detached / "pub").rglob("*") if p.is_dir() and p.name.startswith("f_ak1_r2_")]
        assert len(factor_dirs) == 1
        assert all(child.name.startswith(".staging_") for child in factor_dirs[0].iterdir())
        return

    if downstream_stage == "ingest_drops_after_payload_parse_before_lock":
        orig_parse = ingest_mod._validate_and_prepare_payload

        def _drop_after_parse(*a: Any, **kw: Any):
            out = orig_parse(*a, **kw)
            mounted["ok"] = False
            return out

        monkeypatch.setattr(ingest_mod, "_validate_and_prepare_payload", _drop_after_parse)
        with pytest.raises(tsa.BarEvaluationStoreFailure) as exc_info:
            nb.backfill_bar_neutralizations(**bf_kw)
        assert isinstance(exc_info.value.__cause__, ValueError) and "not mounted" in str(exc_info.value.__cause__)
        assert not res_db.parent.exists()
        assert not Path(f"{res_db}.write.lock").exists()
        assert not res_db.exists()
        return

    # ingest_drops_after_flock_before_open_duckdb: volume detached/replaced after flock, before _open_duckdb.
    detached = (tmp_path / "bf_r2_lock_detached").resolve()
    orig_flock = dlock.file_lock.flock

    def _swap_after_flock(fd: int, op: int) -> None:
        orig_flock(fd, op)
        if (op & dlock.file_lock.LOCK_EX) and not detached.exists():
            fake_vol.rename(detached)
            fake_vol.mkdir()

    monkeypatch.setattr(dlock.file_lock, "flock", _swap_after_flock)
    with pytest.raises(tsa.BarEvaluationStoreFailure) as exc_info:
        nb.backfill_bar_neutralizations(**bf_kw)
    assert isinstance(exc_info.value.__cause__, ValueError) and "identity drifted" in str(exc_info.value.__cause__)
    # Local replacement directory has zero residue; original detached volume has no DB and retains its lock file.
    assert not res_db.exists()
    assert not Path(f"{res_db}.write.lock").exists()
    assert not res_db.parent.exists()
    assert list(fake_vol.iterdir()) == []
    assert not (detached / "res" / "eval.duckdb").exists()
    assert (detached / "res" / "eval.duckdb.write.lock").is_file()


@pytest.mark.parametrize("drop_point", ["before_mkdir", "before_tempdir", "before_replace"])
def test_ak1_r3_p0_write_evaluation_artifacts_leaf_mount_drop_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drop_point: str,
) -> None:
    """Gate 1 R3 P0-1a: write_evaluation_artifacts enforces mount identity at mkdir, staging, and os.replace."""
    import pandas as pd
    from backtest_and_analysis.time_series import artifacts as art_mod
    from backtest_and_analysis.time_series.contracts import ResultIdentity
    from backtest_and_analysis.time_series.evaluator import EvaluationResult, RESULT_SCHEMA_VERSION
    from utils import protected_paths as pp

    fake_vol = (tmp_path / "art_vol").resolve()
    fake_vol.mkdir()
    mounted = {"ok": True}
    monkeypatch.setattr(os.path, "ismount", lambda p: mounted["ok"] and Path(p) == fake_vol)
    _, mount_id = pp.verify_mount_root(fake_vol)

    ts = pd.Timestamp("2024-01-02T07:00:00Z")
    ts_exit = pd.Timestamp("2024-01-03T07:00:00Z")
    labels = pd.DataFrame({
        "signal_timestamp": pd.DatetimeIndex([ts, ts]),
        "signal_available_at": pd.DatetimeIndex([ts, ts]),
        "instrument_id": ["000001.XSHE", "000002.XSHE"],
        "frequency": ["1d", "1d"],
        "horizon_bars": [1, 1],
        "entry_offset_bars": [1, 1],
        "entry_timestamp": pd.DatetimeIndex([ts, ts]),
        "exit_bar_timestamp": pd.DatetimeIndex([ts_exit, ts_exit]),
        "exit_timestamp": pd.DatetimeIndex([ts_exit, ts_exit]),
        "entry_price": [10.0, 20.0],
        "exit_price": [10.1, 19.8],
        "price_change_points": [0.1, -0.2],
        "return_pct": [1.0, -1.0],
        "status": ["valid", "valid"],
        "exclusion_reason": [None, None],
        "factor_value": [1.0, 2.0],
    })
    ev_result = EvaluationResult(
        analysis_mode="cross_sectional",
        per_bar_labels=labels,
        ic_by_horizon=pd.DataFrame({"horizon_bars": [1], "ic": [0.5]}),
        quantile_stats=pd.DataFrame({"horizon_bars": [1], "quantile": [1], "mean_return": [0.01]}),
        exclusion_summary={},
        cross_sections=pd.DataFrame({"timestamp_utc": [ts], "count": [2]}),
        data_identity={"frequencies": ["1d"], "slot_id": "synthetic"},
        calendar_identity={"calendar_hash": "c" * 64},
        ic_inference={},
    )
    res_ident = ResultIdentity(
        config_hash="b" * 64,
        input_file_hashes={"bars": "a" * 64},
        calendar_hash="c" * 64,
        code_version="synthetic",
        result_schema_version=RESULT_SCHEMA_VERSION,
    )
    dest = fake_vol / "pub" / "eval_leaf"
    detached = (tmp_path / "art_detached").resolve()

    if drop_point == "before_mkdir":
        mounted["ok"] = False
    elif drop_point == "before_tempdir":
        orig_json_val = art_mod._json_value

        def _swap_before_temp(v: Any) -> Any:
            out = orig_json_val(v)
            if isinstance(v, dict) and "result_schema_version" in v and not detached.exists():
                fake_vol.rename(detached)
                fake_vol.mkdir()
            return out

        monkeypatch.setattr(art_mod, "_json_value", _swap_before_temp)
    else:
        orig_write_text = Path.write_text

        def _swap_before_replace(self: Path, *a: Any, **kw: Any) -> int:
            written = orig_write_text(self, *a, **kw)
            if self.name == "summary.json" and not detached.exists():
                fake_vol.rename(detached)
                fake_vol.mkdir()
            return written

        monkeypatch.setattr(Path, "write_text", _swap_before_replace)

    with pytest.raises(ValueError, match="not mounted|identity drifted"):
        art_mod.write_evaluation_artifacts(
            ev_result, dest, result_identity=res_ident, config={"k": 1},
            mount_root=fake_vol, expected_mount_id=mount_id,
        )
    assert not dest.exists()
    assert list(fake_vol.iterdir()) == []
    if detached.exists():
        assert not (detached / "pub" / "eval_leaf" / "summary.json").exists()


def test_ak1_r3_p0_duckdb_lock_retry_rechecks_mount_before_second_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gate 1 R3 P0-1b: _retry_on_duckdb_lock re-verifies mount identity before every retry _open_duckdb call."""
    import duckdb
    from utils import duckdb_lock as dlock
    from utils import protected_paths as pp

    fake_vol = (tmp_path / "lock_retry_vol").resolve()
    fake_vol.mkdir()
    mounted = {"ok": True}
    monkeypatch.setattr(os.path, "ismount", lambda p: mounted["ok"] and Path(p) == fake_vol)
    _, mount_id = pp.verify_mount_root(fake_vol)

    res_db = fake_vol / "res" / "eval.duckdb"
    open_calls = {"n": 0}

    def _conflict_then_unmount(path: str, *, read_only: bool = False) -> Any:
        open_calls["n"] += 1
        mounted["ok"] = False
        raise duckdb.IOException(f"IO Error: Could not set lock on file {path!r}")

    monkeypatch.setattr(dlock, "_open_duckdb", _conflict_then_unmount)
    with pytest.raises(ValueError, match="not mounted"):
        with dlock.acquire_exclusive_write_conn(
            res_db, retry_interval_sec=0.01, mount_root=fake_vol, expected_mount_id=mount_id,
        ):
            pass
    assert open_calls["n"] == 1
    assert not res_db.exists()


def test_check_synthesis_market_outputs_allows_sibling_market_db_in_execution_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NERE-3346: execution_dir may share a parent with market_db while files/trees/mounts stay fail-closed."""
    db_path = tmp_path / "result.tmp"
    db_path.write_bytes(b"DUCK_FAKE")
    sidecar = market_db_sidecar_path(db_path)
    sidecar.write_text("{}", encoding="utf-8")

    # Sibling coexistence in execution_dir succeeds when files and output subtrees stay disjoint.
    assert check_synthesis_market_outputs(
        db_path, {}, tmp_path, tmp_path / "returns", files=(tmp_path / "result.json",),
    ) is None

    # Colliding output file, sidecar, output subtree, or execution_dir inside a protected root still fail closed.
    ro_dir = tmp_path / "ro_root"
    ro_dir.mkdir()
    for bad_exec, bad_files, bad_ret, extra_prot in (
        (tmp_path, (db_path,), tmp_path / "returns", ()),
        (tmp_path, (sidecar,), tmp_path / "returns", ()),
        (tmp_path, (tmp_path / "result.json",), tmp_path, ()),
        (ro_dir / "sub", (ro_dir / "sub" / "result.json",), ro_dir / "sub" / "returns", (ro_dir,)),
    ):
        with pytest.raises(ValueError, match="overlaps"):
            check_synthesis_market_outputs(
                db_path, {}, bad_exec, bad_ret, files=bad_files, protected=extra_prot,
            )

    # Unmounted external volume for execution_dir still fails closed.
    fake_vol = (tmp_path / "unmounted_syn").resolve()
    fake_vol.mkdir()
    monkeypatch.setattr(os.path, "ismount", lambda p: False)
    with pytest.raises(ValueError, match="not mounted"):
        check_synthesis_market_outputs(
            db_path, {}, fake_vol / "run", fake_vol / "run" / "returns",
            files=(fake_vol / "run" / "result.json",), mount_root=fake_vol,
        )

    # Dynamic composite CSV write allows sibling execution_dir==db.parent while enforcing full protection on the CSV.
    import logging
    import pandas as pd
    from factor_synthesis.orchestration.synthesizer import FactorSynthesizer

    monkeypatch.setenv("QUANT_DATA_BINDINGS", json.dumps({"market_dbs": {"m1": str(db_path)}}))
    stub = SimpleNamespace(
        logger=logging.getLogger("test_composite_csv_prot"),
        _execution_metrics={"synthesis_diagnostics": []},
        _execution_artifacts=[],
        execution_dir=tmp_path,
        frequency="1d",
        result_writer=object(),
        _output_mount_info=None,
        _resolve_active_synthesis_name=lambda f, s: s or "syn",
    )
    series = pd.Series([1.0], index=pd.Index(["2026-01-05"]))
    FactorSynthesizer._record_skipped_alphalens_diagnostic(
        stub, series, "alpha", ["A"], {}, run_alphalens=True, synthesis_name="syn", reuse_evidence=None,
    )
    csv_out = tmp_path / "composite_scores_syn_alpha.csv"
    assert csv_out.is_file() and db_path.read_bytes() == b"DUCK_FAKE"
    # Colliding composite CSV hardlinked to protected market_db must be refused without overwriting db_path.
    collide_csv = tmp_path / "composite_scores_syn_beta.csv"
    os.link(db_path, collide_csv)
    with pytest.raises(ValueError, match="overlaps protected|protected identity"):
        FactorSynthesizer._record_skipped_alphalens_diagnostic(
            stub, series, "beta", ["A"], {}, run_alphalens=True, synthesis_name="syn", reuse_evidence=None,
        )
    assert db_path.read_bytes() == b"DUCK_FAKE"
