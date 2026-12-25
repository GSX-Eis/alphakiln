"""Spec-First security, redaction, MCP lock, and I5 same-byte tests for strategy_loader."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import pytest

from tests import test_backtest_backend_native_strategy as native_t
from tests import test_backtest_backend_nautilus_runner as s9b
from tools import _mcp_worker as mcp_worker
from tools.agent_harness import parser as harness_parser
from tools.agent_harness.handlers import backtest as bt_handler
from tools.backtest_backends.launcher import compute_run_key
from tools.backtest_backends.nautilus import adapter as na
from tools.backtest_backends.registry import BacktestBackendError
from tools.backtest_backends import strategy_loader as sl

_base = s9b._base


def _write_ext_strategy(path: Path, cls_name: str = "ExtStrat", marker: str = "V1") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"from dataclasses import dataclass, fields\n"
        f"@dataclass\nclass _Cfg:\n    n: int = 1\n"
        f"assert fields(_Cfg)[0].type is int\n"
        f"class {cls_name}:\n"
        f"    MARKER = {marker!r}\n",
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# Spec-First #1: Operator Authorization & Config Narrowing (Anti-Escalation)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("env_mode", "cfg_mode", "err_sub"),
    [
        ("unset", "root_b", "without ALPHAKILN_STRATEGY_ROOTS"),
        ("root_a", "root_b", "outside operator-authorized"),
        ("root_a", "both", "outside operator-authorized"),
        ("root_a", "prefix_collision", "outside operator-authorized"),
        ("root_a", "bare_str", "must be a list"),
        ("root_a", "bad_elem", "Invalid backtest.allowed_strategy_roots"),
    ],
)
def test_ce1_config_allowed_roots_cannot_escalate_operator_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env_mode: str, cfg_mode: str, err_sub: str,
) -> None:
    """CE #1: Task config allowed_strategy_roots cannot expand beyond operator ALPHAKILN_STRATEGY_ROOTS."""
    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    root_a_evil = tmp_path / "root_a_evil"
    for d in (root_a, root_b, root_a_evil):
        d.mkdir()

    if env_mode == "unset":
        monkeypatch.delenv(sl.OPERATOR_STRATEGY_ROOTS_ENV, raising=False)
    else:
        monkeypatch.setenv(sl.OPERATOR_STRATEGY_ROOTS_ENV, str(root_a))

    cfg_map: dict[str, Any] = {
        "root_b": [str(root_b)],
        "both": [str(root_a), str(root_b)],
        "prefix_collision": [str(root_a_evil)],
        "bare_str": str(root_a),
        "bad_elem": [123],
    }
    with pytest.raises(BacktestBackendError, match=err_sub):
        sl.resolve_allowed_strategy_roots(cfg_map[cfg_mode])


def test_ce1_config_narrowing_allows_subdir_and_blocks_sibling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CE #1: Narrowing to root_a/sub permits root_a/sub strategies and rejects root_a/other."""
    builtin = tmp_path / "builtin"
    root_a = tmp_path / "root_a"
    sub = root_a / "sub"
    builtin.mkdir()
    sub_strat = _write_ext_strategy(sub / "ok_strat.py", "OkStrat", "SUB")
    other_strat = _write_ext_strategy(root_a / "other_strat.py", "OtherStrat", "OTHER")

    monkeypatch.setenv(sl.OPERATOR_STRATEGY_ROOTS_ENV, str(root_a))
    # Narrowed via module ref and absolute file path
    res_mod = sl.resolve_strategy("ok_strat:OkStrat", builtin_dir=builtin, allowed_strategy_roots=[str(sub)])
    res_abs = sl.resolve_strategy(f"{sub_strat}:OkStrat", builtin_dir=builtin, allowed_strategy_roots=[str(sub)])
    assert res_mod.is_external is True and res_mod.source_path == sub_strat.resolve()
    assert res_mod.strategy_ref == "ok_strat:OkStrat" and res_abs.strategy_ref == "ok_strat:OkStrat"
    assert res_mod.source_sha256 == res_abs.source_sha256

    # Sibling outside narrowed subdir is rejected
    with pytest.raises(BacktestBackendError, match="not found inside strategies directory"):
        sl.resolve_strategy("other_strat:OtherStrat", builtin_dir=builtin, allowed_strategy_roots=[str(sub)])
    with pytest.raises(BacktestBackendError, match="outside allowed strategy roots"):
        sl.resolve_strategy(f"{other_strat}:OtherStrat", builtin_dir=builtin, allowed_strategy_roots=[str(sub)])

    # Empty list narrows to builtin-only
    with pytest.raises(BacktestBackendError, match="not found inside strategies directory"):
        sl.resolve_strategy("ok_strat:OkStrat", builtin_dir=builtin, allowed_strategy_roots=[])


def test_ce1_cli_config_escalation_fails_closed_without_writing(
    tmp_path: Path, _base: tuple[Any, Any, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CE #1 (CLI): backtest.allowed_strategy_roots escalation fails closed with zero output writes."""
    root_a, root_b = tmp_path / "root_a", tmp_path / "root_b"
    root_a.mkdir(); root_b.mkdir()
    _write_ext_strategy(root_b / "ext_b.py", "ExtB")
    monkeypatch.setenv(sl.OPERATOR_STRATEGY_ROOTS_ENV, str(root_a))
    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{}")
    cfg = tmp_path / "bt.json"
    cfg.write_text(json.dumps({"backtest": {"allowed_strategy_roots": [str(root_b)]}}), encoding="utf-8")
    out_root, json_out = tmp_path / "out", tmp_path / "res.json"
    args = harness_parser.build_parser().parse_args([
        "backtest", "--bundle", str(_base[2]), "--backend", "nautilus",
        "--config", str(cfg), "--strategy-ref", "ext_b:ExtB",
        "--output-root", str(out_root), "--json-out", str(json_out),
    ])
    res = bt_handler._handle_backtest(args)
    assert res.ok is False and res.exit_code == 2
    assert "outside operator-authorized" in (res.error or {}).get("message", "")
    assert not out_root.exists() and not json_out.exists()


# ---------------------------------------------------------------------------
# Spec-First #2: Low-Trust Entrypoint (MCP) Hard-Disable
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ref_mode", ["ext_module", "ext_abs_path", "cfg_roots"])
def test_ce2_mcp_worker_hard_disables_external_strategies(
    tmp_path: Path, _base: tuple[Any, Any, Path], monkeypatch: pytest.MonkeyPatch, ref_mode: str,
) -> None:
    """CE #2: _mcp_worker._handle_request blocks external strategies even when ALPHAKILN_STRATEGY_ROOTS is set."""
    ext_root = tmp_path / "ext_root"
    ext_file = _write_ext_strategy(ext_root / "mcp_ext.py", "McpExt")
    cfg = tmp_path / "bt.json"
    cfg.write_text(json.dumps({"backtest": {"allowed_strategy_roots": [str(ext_root)]}}), encoding="utf-8")
    out_root = tmp_path / "out"

    argv = ["backtest", "--bundle", str(_base[2]), "--backend", "nautilus", "--output-root", str(out_root), "--dry-run"]
    if ref_mode == "ext_module":
        argv.extend(["--strategy-ref", "mcp_ext:McpExt"])
    elif ref_mode == "ext_abs_path":
        argv.extend(["--strategy-ref", f"{ext_file}:McpExt"])
    else:
        argv.extend(["--config", str(cfg), "--strategy-ref", "active_passive_chase:ActivePassiveChaseStrategy"])

    req_env = {**os.environ, sl.OPERATOR_STRATEGY_ROOTS_ENV: str(ext_root), "QUANT_DATA_BINDINGS": "{}"}
    resp = mcp_worker._handle_request({
        "id": 1, "entrypoint": "agent_harness", "argv": argv, "cwd": str(tmp_path), "env": req_env,
    })
    assert resp["ok"] is False and resp["exit_code"] == 2
    err_msg = (resp.get("error") or {}).get("message", "")
    assert "disabled" in err_msg.lower()


def test_ce2_mcp_context_still_allows_builtin_and_blocks_direct_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CE #2: Under disable_external_strategy_loading(), built-in works while direct external load fails."""
    ext_root = tmp_path / "ext_root"
    ext_file = _write_ext_strategy(ext_root / "ext_mod.py", "ExtMod")
    monkeypatch.setenv(sl.OPERATOR_STRATEGY_ROOTS_ENV, str(ext_root))
    with sl.disable_external_strategy_loading():
        builtin_res = na.resolve_nautilus_strategy("active_passive_chase:ActivePassiveChaseStrategy")
        assert builtin_res.is_external is False
        with pytest.raises(BacktestBackendError, match="disabled"):
            na.resolve_nautilus_strategy("ext_mod:ExtMod")
        with pytest.raises(BacktestBackendError, match="disabled"):
            na.resolve_nautilus_strategy(f"{ext_file}:ExtMod")
        with pytest.raises(BacktestBackendError, match="disabled"):
            na.resolve_nautilus_strategy("ext_mod:ExtMod", allowed_strategy_roots=[str(ext_root)])


# ---------------------------------------------------------------------------
# Spec-First #3: Step-by-Step Symlinks, Traversal, Ambiguity, S1 Protection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    [
        "env_root_symlink",
        "env_parent_symlink",
        "cfg_root_symlink",
        "src_file_symlink",
        "src_parent_symlink_mod",
        "src_parent_symlink_abs",
        "params_file_symlink",
        "params_parent_symlink",
        "traversal_env_root",
        "traversal_cfg_root",
        "traversal_abs_ref",
        "traversal_rel_py_ref",
        "traversal_params",
        "ambiguous_two_roots",
    ],
)
def test_ce3_stepwise_symlink_traversal_and_ambiguity_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    """CE #3: Symlinks at any level (root/source/params/parents), '..' traversal, and root ambiguity fail closed."""
    builtin = tmp_path / "builtin"
    real_a = tmp_path / "real_a"
    real_b = tmp_path / "real_b"
    builtin.mkdir(); real_a.mkdir(); real_b.mkdir()
    real_strat_a = _write_ext_strategy(real_a / "s.py", "S", "A")
    real_strat_b = _write_ext_strategy(real_b / "s.py", "S", "B")
    real_params = tmp_path / "params_dir" / "p.json"
    real_params.parent.mkdir()
    real_params.write_text('{"k": 1}', encoding="utf-8")

    monkeypatch.setenv(sl.OPERATOR_STRATEGY_ROOTS_ENV, str(real_a))
    ref: str = "s:S"
    params: str | None = None
    cfg_roots: Any = None

    if case == "env_root_symlink":
        link_root = tmp_path / "link_root"
        link_root.symlink_to(real_a)
        monkeypatch.setenv(sl.OPERATOR_STRATEGY_ROOTS_ENV, str(link_root))
    elif case == "env_parent_symlink":
        link_parent = tmp_path / "link_parent"
        link_parent.symlink_to(tmp_path / "real_a")
        nested = real_a / "child"
        nested.mkdir()
        monkeypatch.setenv(sl.OPERATOR_STRATEGY_ROOTS_ENV, str(link_parent / "child"))
    elif case == "cfg_root_symlink":
        link_sub = real_a / "link_sub"
        link_sub.symlink_to(real_b)
        cfg_roots = [str(link_sub)]
    elif case == "src_file_symlink":
        (real_a / "sym_s.py").symlink_to(real_strat_b)
        ref = "sym_s:S"
    elif case == "src_parent_symlink_mod":
        (real_a / "sym_pkg").symlink_to(real_b)
        ref = "sym_pkg.s:S"
    elif case == "src_parent_symlink_abs":
        (real_a / "sym_pkg").symlink_to(real_b)
        ref = f"{real_a / 'sym_pkg' / 's.py'}:S"
    elif case == "params_file_symlink":
        sym_p = tmp_path / "sym_p.json"
        sym_p.symlink_to(real_params)
        params = str(sym_p)
    elif case == "params_parent_symlink":
        sym_dir = tmp_path / "sym_pdir"
        sym_dir.symlink_to(real_params.parent)
        params = str(sym_dir / "p.json")
    elif case == "traversal_env_root":
        monkeypatch.setenv(sl.OPERATOR_STRATEGY_ROOTS_ENV, f"{real_a}/../real_b")
    elif case == "traversal_cfg_root":
        cfg_roots = [f"{real_a}/../real_b"]
    elif case == "traversal_abs_ref":
        ref = f"{real_a}/../real_b/s.py:S"
    elif case == "traversal_rel_py_ref":
        ref = "../real_b/s.py:S"
    elif case == "traversal_params":
        params = f"{real_params.parent}/../params_dir/p.json"
    elif case == "ambiguous_two_roots":
        monkeypatch.setenv(sl.OPERATOR_STRATEGY_ROOTS_ENV, f"{real_a}{os.pathsep}{real_b}")
        ref = "s:S"

    assert real_strat_a.is_file() and real_strat_b.is_file()
    with pytest.raises(BacktestBackendError):
        sl.resolve_strategy(ref, params, builtin_dir=builtin, allowed_strategy_roots=cfg_roots)


def test_ce3_external_strategy_and_params_registered_as_protected_readonly(
    tmp_path: Path, _base: tuple[Any, Any, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CE #3 (S1): Resolved external strategy source & params cannot be overwritten via --json-out."""
    ext_root = tmp_path / "ext_priv"
    ext_src = _write_ext_strategy(ext_root / "guard_strat.py", "GuardStrat")
    orig_src = ext_src.read_bytes()
    bad_params = tmp_path / "bad_params.json"
    bad_params.write_text("{invalid", encoding="utf-8")
    orig_params = bad_params.read_bytes()

    monkeypatch.setenv(sl.OPERATOR_STRATEGY_ROOTS_ENV, str(ext_root))
    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{}")

    # Attempt to overwrite external source via --json-out even when params JSON fails
    out1 = tmp_path / "out1"
    res1 = bt_handler._handle_backtest(harness_parser.build_parser().parse_args([
        "backtest", "--backend", "nautilus", "--bundle", str(_base[2]),
        "--strategy-ref", f"{ext_src}:GuardStrat", "--strategy-params", str(bad_params),
        "--output-root", str(out1), "--json-out", str(ext_src),
    ]))
    assert res1.ok is False and ext_src.read_bytes() == orig_src and not out1.exists()

    # Attempt to overwrite params file via --json-out
    out2 = tmp_path / "out2"
    res2 = bt_handler._handle_backtest(harness_parser.build_parser().parse_args([
        "backtest", "--backend", "nautilus", "--bundle", str(_base[2]),
        "--strategy-ref", "guard_strat:GuardStrat", "--strategy-params", str(bad_params),
        "--output-root", str(out2), "--json-out", str(bad_params),
    ]))
    assert res2.ok is False and bad_params.read_bytes() == orig_params and not out2.exists()

    # Attempt to overwrite unauthorized external source via --json-out on auth failure
    monkeypatch.delenv(sl.OPERATOR_STRATEGY_ROOTS_ENV, raising=False)
    out3 = tmp_path / "out3"
    res3 = bt_handler._handle_backtest(harness_parser.build_parser().parse_args([
        "backtest", "--backend", "nautilus", "--bundle", str(_base[2]),
        "--strategy-ref", f"{ext_src}:GuardStrat",
        "--output-root", str(out3), "--json-out", str(ext_src),
    ]))
    assert res3.ok is False and ext_src.read_bytes() == orig_src and not out3.exists()


# ---------------------------------------------------------------------------
# Spec-First #4: Anti-Leak Redaction in Command Echo & Public Artifacts
# ---------------------------------------------------------------------------


def test_ce4_external_paths_source_and_params_redacted_from_public_outputs(
    tmp_path: Path, _base: tuple[Any, Any, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CE #4: External absolute path, source code, and params values never appear in summary, command echo, or run_spec."""
    secret_dir_token = "SECRET_PRIVATE_ROOT_9981"
    secret_code_token = "SECRET_ALPHA_FORMULA_7742"
    secret_param_token = "SECRET_PARAM_VAL_5531"
    ext_root = tmp_path / secret_dir_token / "strats"
    ext_src = _write_ext_strategy(ext_root / "alpha_ext.py", "AlphaExt", secret_code_token)
    params_dir = tmp_path / "SECRET_PARAMS_DIR_4419"
    params_dir.mkdir()
    params_file = params_dir / "secret_cfg.json"
    params_file.write_text(json.dumps({"token": secret_param_token, "qty": 1}), encoding="utf-8")

    monkeypatch.setenv(sl.OPERATOR_STRATEGY_ROOTS_ENV, str(ext_root))
    monkeypatch.setenv("QUANT_DATA_BINDINGS", "{}")

    ts = s9b._seg_start(_base, "2026-01-05", 0)
    env = native_t._prep(
        tmp_path / "d", _base,
        [s9b._bar(ts, "RB2605.SHFE", 100.0, 101.0)],
        [s9b._sig(ts, 0.0, "RB2605.SHFE")],
    )
    cfg = tmp_path / "bt.json"
    cfg.write_text(json.dumps({"backtest": {"rules_path": str(env["rp"]), "allowed_strategy_roots": [str(ext_root)]}}), encoding="utf-8")
    out_root, json_out = tmp_path / "out", tmp_path / "out_res.json"
    monkeypatch.setattr(bt_handler, "_resolve_slot", lambda *_a, **_kw: env["slot"])

    res = bt_handler._handle_backtest(harness_parser.build_parser().parse_args([
        "backtest", "--backend", "nautilus", "--bundle", str(env["pack"]),
        "--market-db", str(env["db"]), "--config", str(cfg),
        "--strategy-ref", f"{ext_src}:AlphaExt",
        "--strategy-params", str(params_file),
        "--output-root", str(out_root), "--json-out", str(json_out), "--dry-run",
    ]))
    assert res.ok is True, res.error
    summary_text = json_out.read_text(encoding="utf-8")
    for secret in (secret_dir_token, secret_code_token, secret_param_token, "SECRET_PARAMS_DIR_4419", "secret_cfg.json"):
        assert secret not in summary_text
    assert "--strategy-ref" in res.command and "alpha_ext:AlphaExt" in res.command
    assert sl.REDACTED_STRATEGY_PARAMS in res.command

    # Also verify record.json metadata written via execution_record contract carries only hashes
    from utils.contracts.execution_record import BackendId, TABLE_SCHEMAS, write_execution_record
    import pyarrow as pa

    resolved = na.resolve_nautilus_strategy(f"{ext_src}:AlphaExt", params_file, allowed_strategy_roots=[str(ext_root)])
    rec_dir = tmp_path / "rec"
    empty_tables = {name: pa.Table.from_pydict({f.name: [] for f in schema}, schema=schema) for name, schema in TABLE_SCHEMAS.items()}
    write_execution_record(
        rec_dir,
        **empty_tables,
        bundle_hash="b" * 64,
        signal_file_sha256="a" * 64,
        snapshot_manifest_sha256="d" * 64,
        backend_id=BackendId.NAUTILUS,
        backend_version="1.231.0-test",
        backend_config_sha256="c" * 64,
        strategy_source_sha256=resolved.source_sha256,
        strategy_params_sha256=resolved.params_sha256,
    )
    record_text = (rec_dir / "record.json").read_text(encoding="utf-8")
    for secret in (secret_dir_token, secret_code_token, secret_param_token, "SECRET_PARAMS_DIR_4419", "secret_cfg.json"):
        assert secret not in record_text
    assert resolved.source_sha256 in record_text and resolved.params_sha256 in record_text

    # Also verify failure path (unsupported backend) redacts command echo
    fail_json = tmp_path / "fail_res.json"
    res_fail = bt_handler._handle_backtest(harness_parser.build_parser().parse_args([
        "backtest", "--backend", "vectorbt_native", "--bundle", str(env["pack"]),
        "--strategy-ref", f"{ext_src}:AlphaExt", "--strategy-params", str(params_file),
        "--output-root", str(tmp_path / "out_fail"), "--json-out", str(fail_json),
    ]))
    assert res_fail.ok is False
    fail_text = fail_json.read_text(encoding="utf-8")
    for secret in (secret_dir_token, secret_code_token, secret_param_token, "SECRET_PARAMS_DIR_4419", "secret_cfg.json"):
        assert secret not in fail_text


# ---------------------------------------------------------------------------
# Spec-First #5: I5 Same-Byte Execution, 1-Byte Cache Invalidation, Nautilus Staging
# ---------------------------------------------------------------------------


def test_ce5_i5_same_byte_execution_and_cache_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CE #5 (I5): load_strategy_class executes only the exact hashed bytes (TOCTOU-immune); 1-byte edits alter run_key."""
    builtin, ext_root = tmp_path / "builtin", tmp_path / "ext"
    builtin.mkdir()
    src = _write_ext_strategy(ext_root / "my_ext.py", "MyExt", "ORIGINAL_V1")
    pp = tmp_path / "p.json"
    pp.write_text('{"k": 1}', encoding="utf-8")
    monkeypatch.setenv(sl.OPERATOR_STRATEGY_ROOTS_ENV, str(ext_root))

    r1 = sl.resolve_strategy("my_ext:MyExt", pp, builtin_dir=builtin)
    k1 = compute_run_key(
        bundle_hash="b" * 64, snapshot_manifest_sha256="s" * 64,
        run_spec={"strategy_ref": r1.strategy_ref, "strategy_source_sha256": r1.source_sha256, "strategy_params_sha256": r1.params_sha256},
        lockfile_sha256="l" * 64, runner_source_sha256="r" * 64,
    )

    # Mutate disk file AFTER resolution: load_strategy_class MUST still execute r1's original verified bytes!
    _write_ext_strategy(src, "MyExt", "TAMPERED_V2")
    cls1 = sl.load_strategy_class(r1, expected_sha256=r1.source_sha256)
    assert cls1.MARKER == "ORIGINAL_V1"
    assert sl.load_strategy_params(r1, expected_sha256=r1.params_sha256) == {"k": 1}

    # Wrong expected_sha256 fails closed
    with pytest.raises(BacktestBackendError, match="strategy_source_sha256 mismatch"):
        sl.load_strategy_class(r1, expected_sha256="0" * 64)

    # Re-resolving after 1-byte source change refreshes sha256 and run_key
    r2 = sl.resolve_strategy("my_ext:MyExt", pp, builtin_dir=builtin)
    k2 = compute_run_key(
        bundle_hash="b" * 64, snapshot_manifest_sha256="s" * 64,
        run_spec={"strategy_ref": r2.strategy_ref, "strategy_source_sha256": r2.source_sha256, "strategy_params_sha256": r2.params_sha256},
        lockfile_sha256="l" * 64, runner_source_sha256="r" * 64,
    )
    assert r2.source_sha256 != r1.source_sha256 and k2 != k1
    assert sl.load_strategy_class(r2).MARKER == "TAMPERED_V2"

    # 1-byte params change refreshes params_sha256 and run_key
    pp.write_bytes(pp.read_bytes() + b" ")
    r3 = sl.resolve_strategy("my_ext:MyExt", pp, builtin_dir=builtin)
    k3 = compute_run_key(
        bundle_hash="b" * 64, snapshot_manifest_sha256="s" * 64,
        run_spec={"strategy_ref": r3.strategy_ref, "strategy_source_sha256": r3.source_sha256, "strategy_params_sha256": r3.params_sha256},
        lockfile_sha256="l" * 64, runner_source_sha256="r" * 64,
    )
    assert r3.params_sha256 != r2.params_sha256 and k3 != k2


def test_ce5_nautilus_prepare_job_stages_whitelisted_external_strategy_and_redacts_spec(
    tmp_path: Path, _base: tuple[Any, Any, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CE #5: Nautilus prepare_job forwards allowed_strategy_roots, verifies sha256, stages bytes, and redacts paths."""
    root_a = tmp_path / "SECRET_OP_ROOT_8812"
    sub = root_a / "sub"
    ext_src = _write_ext_strategy(sub / "staged_ext.py", "StagedExt", "SECRET_SRC_MARKER")
    pp = tmp_path / "SECRET_PARAMS_8812.json"
    pp.write_text('{"secret_key": "SECRET_VAL_8812"}', encoding="utf-8")

    monkeypatch.setenv(sl.OPERATOR_STRATEGY_ROOTS_ENV, str(root_a))
    resolved = na.resolve_nautilus_strategy(f"{ext_src}:StagedExt", pp, allowed_strategy_roots=[str(sub)])

    ts = s9b._seg_start(_base, "2026-01-05", 0)
    env = native_t._prep(
        tmp_path / "d", _base,
        [s9b._bar(ts, "RB2605.SHFE", 100.0, 101.0)],
        [s9b._sig(ts, 0.0, "RB2605.SHFE")],
    )
    jdir = tmp_path / "job"
    payload = {
        "bundle_hash": env["snap"].manifest.pit_metadata["signal_bundle_hash"],
        "snapshot_manifest_sha256": env["snap"].manifest_sha256,
        "run_spec": {
            "rules_sha256": env["rsha"],
            "strategy_ref": resolved.strategy_ref,
            "strategy_source_sha256": resolved.source_sha256,
            "strategy_params_sha256": resolved.params_sha256,
        },
    }
    inputs = {
        "signal_pack": env["pack"],
        "snapshot_dir": env["snap"].snapshot_dir,
        "slot": env["slot"],
        "contract_specs": env["specs"],
        "rules_file": env["rp"],
        "strategy_ref": f"{resolved.source_path}:{resolved.class_name}",
        "strategy_params": resolved.params_path,
        "allowed_strategy_roots": [str(sub)],
    }
    na.NautilusBackendAdapter().prepare_job(jdir, payload, inputs)

    spec_text = (jdir / "run_spec.json").read_text(encoding="utf-8")
    spec_out = json.loads(spec_text)
    assert spec_out["strategy_ref"] == "staged_ext:StagedExt"
    assert spec_out["strategy_source_sha256"] == resolved.source_sha256
    assert spec_out["strategy_params_sha256"] == resolved.params_sha256
    assert "SECRET_OP_ROOT_8812" not in spec_text
    assert "SECRET_PARAMS_8812" not in spec_text
    assert "SECRET_SRC_MARKER" not in spec_text
    assert "SECRET_VAL_8812" not in spec_text
    assert hashlib.sha256((jdir / "strategy" / "strategy.py").read_bytes()).hexdigest() == resolved.source_sha256
    assert hashlib.sha256((jdir / "strategy" / "params.json").read_bytes()).hexdigest() == resolved.params_sha256

    # Mutating source on disk before staging must fail closed on sha256 mismatch
    ext_src.write_bytes(ext_src.read_bytes() + b"\n")
    with pytest.raises(BacktestBackendError, match="strategy_source_sha256 mismatch"):
        na.NautilusBackendAdapter().prepare_job(tmp_path / "job_tampered", payload, inputs)


def test_ce2_mcp_worker_main_process_locks_external_strategies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CE #2: tools._mcp_worker.main() invokes the process-wide external strategy lock immediately at startup."""
    ext_root = tmp_path / "ext"
    _write_ext_strategy(ext_root / "sub_ext.py", "SubExt")
    monkeypatch.setattr(sl, "_PROCESS_EXTERNAL_STRATEGIES_LOCKED_OFF", False)
    monkeypatch.setattr(sys.stdout, "flush", lambda: (_ for _ in ()).throw(RuntimeError("stop-after-lock")))
    with pytest.raises(RuntimeError, match="stop-after-lock"):
        mcp_worker.main()
    assert sl.external_strategy_loading_allowed() is False
    assert sl.resolve_allowed_strategy_roots(None, env={sl.OPERATOR_STRATEGY_ROOTS_ENV: str(ext_root)}) == ()
    with pytest.raises(BacktestBackendError, match="disabled"):
        sl.resolve_allowed_strategy_roots([str(ext_root)], env={sl.OPERATOR_STRATEGY_ROOTS_ENV: str(ext_root)})
