"""Tests for JoinQuant gapfill subprocess isolation under in-repo .venv layouts (NERE-3757 CB9)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import venv

import pytest

from _jq_gapfill_isolation import (
    BLOCKED_REPO_PACKAGES,
    build_isolation_bootstrap,
    run_isolated_extractor,
)


def _populate_fake_repo(fake_repo: Path) -> None:
    """Create blocked repo packages plus a non-blocked sentinel module at repo root."""
    fake_repo.mkdir(parents=True, exist_ok=True)
    for pkg in BLOCKED_REPO_PACKAGES:
        pkg_dir = fake_repo / pkg
        pkg_dir.mkdir(parents=True, exist_ok=True)
        (pkg_dir / "__init__.py").write_text("SENTINEL = 'repo'\n", encoding="utf-8")
    (fake_repo / "data_pipeline" / "extractors.py").write_text("X = 1\n", encoding="utf-8")
    (fake_repo / "repo_only_helper.py").write_text("HELPER = True\n", encoding="utf-8")
    src_dir = fake_repo / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "src_only_helper.py").write_text("SRC_HELPER = True\n", encoding="utf-8")


def _write_probe_script(path: Path, third_party_mod: str) -> None:
    path.write_text(
        "import importlib, importlib.util, json, os, sys\n"
        f"mod = importlib.import_module({third_party_mod!r})\n"
        "blocked_results = {}\n"
        f"for pkg in {BLOCKED_REPO_PACKAGES!r}:\n"
        "    spec_none = importlib.util.find_spec(pkg) is None\n"
        "    try:\n"
        "        importlib.import_module(pkg)\n"
        "        err = None\n"
        "    except ModuleNotFoundError as exc:\n"
        "        err = type(exc).__name__\n"
        "    blocked_results[pkg] = {'find_spec_is_none': spec_none, 'import_error': err}\n"
        "try:\n"
        "    import data_pipeline.extractors\n"
        "    sub_err = None\n"
        "except ModuleNotFoundError as exc:\n"
        "    sub_err = type(exc).__name__\n"
        "non_blocked_errors = {}\n"
        "for helper in ('repo_only_helper', 'src_only_helper'):\n"
        "    try:\n"
        "        importlib.import_module(helper)\n"
        "        non_blocked_errors[helper] = None\n"
        "    except ModuleNotFoundError as exc:\n"
        "        non_blocked_errors[helper] = type(exc).__name__\n"
        "print(json.dumps({\n"
        "    'third_party_value': getattr(mod, 'VALUE', None),\n"
        "    'third_party_file': os.path.realpath(mod.__file__),\n"
        "    'blocked': blocked_results,\n"
        "    'sub_err': sub_err,\n"
        "    'non_blocked_errors': non_blocked_errors,\n"
        "    'sys_path': list(sys.path),\n"
        "}))\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize("site_dir_name", ["site-packages", "dist-packages"])
def test_cb9_isolation_preserves_simulated_in_repo_venv_site_packages(
    tmp_path: Path, site_dir_name: str
) -> None:
    """Simulated repo_root/.venv/lib/python3.12/{site,dist}-packages stays importable while repo packages stay blocked."""
    fake_repo = tmp_path / "repo"
    _populate_fake_repo(fake_repo)
    venv_site = fake_repo / ".venv" / "lib" / "python3.12" / site_dir_name
    venv_site.mkdir(parents=True)

    # Third-party dummy package inside in-repo .venv site-packages.
    vendor_pkg = venv_site / "fake_third_party_pkg"
    vendor_pkg.mkdir()
    (vendor_pkg / "__init__.py").write_text("VALUE = 'ok-from-in-repo-venv'\n", encoding="utf-8")
    # Also place a wheel-style blocked package inside site-packages to verify meta_path blocking still holds.
    (venv_site / "data_pipeline.py").write_text("WHEEL_COPY = True\n", encoding="utf-8")

    probe_dir = tmp_path / "probe_dir"
    probe_dir.mkdir()
    probe = probe_dir / "probe.py"
    _write_probe_script(probe, "fake_third_party_pkg")

    bootstrap = build_isolation_bootstrap(
        repo_root=fake_repo,
        extra_sys_paths=[probe_dir],
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = os.pathsep.join(
        [str(fake_repo), str(fake_repo / "src"), str(venv_site), "."]
    )
    proc = subprocess.run(
        [sys.executable, "-c", bootstrap, str(probe)],
        cwd=str(fake_repo),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    payload = json.loads(proc.stdout.strip())
    assert payload["third_party_value"] == "ok-from-in-repo-venv"
    assert os.path.realpath(str(venv_site)) in payload["third_party_file"]
    for pkg in BLOCKED_REPO_PACKAGES:
        assert payload["blocked"][pkg] == {
            "find_spec_is_none": True,
            "import_error": "ModuleNotFoundError",
        }
    assert payload["sub_err"] == "ModuleNotFoundError"
    assert payload["non_blocked_errors"] == {
        "repo_only_helper": "ModuleNotFoundError",
        "src_only_helper": "ModuleNotFoundError",
    }
    real_repo = os.path.normcase(os.path.realpath(str(fake_repo)))
    real_src = os.path.normcase(os.path.realpath(str(fake_repo / "src")))
    real_site = os.path.normcase(os.path.realpath(str(venv_site)))
    norm_sys_path = [os.path.normcase(os.path.realpath(p)) for p in payload["sys_path"] if p]
    assert "" not in payload["sys_path"]
    assert "." not in payload["sys_path"]
    assert real_repo not in norm_sys_path
    assert real_src not in norm_sys_path
    assert real_site in norm_sys_path


def test_cb9_isolation_preserves_real_in_repo_venv_and_strips_editable_pth(tmp_path: Path) -> None:
    """A real repo_root/.venv keeps its site-packages while stripping editable .pth repo paths and blocking repo packages."""
    fake_repo = tmp_path / "repo"
    _populate_fake_repo(fake_repo)
    venv_dir = fake_repo / ".venv"
    builder = venv.EnvBuilder(with_pip=False, symlinks=(os.name != "nt"))
    builder.create(venv_dir)
    env_exe = builder.ensure_directories(venv_dir).env_exe

    site_packages = Path(
        subprocess.check_output(
            [env_exe, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True,
        ).strip()
    )
    (site_packages / "dummy_vendor_lib.py").write_text("VALUE = 'real-venv-vendor'\n", encoding="utf-8")
    # Simulate an editable install .pth exposing repo_root and repo_root/src.
    (site_packages / "editable_repo.pth").write_text(
        f"{fake_repo}\n{fake_repo / 'src'}\n",
        encoding="utf-8",
    )
    # Also simulate a wheel-installed blocked package in site-packages.
    (site_packages / "alphakiln.py").write_text("WHEEL = True\n", encoding="utf-8")

    probe_dir = tmp_path / "probe_dir"
    probe_dir.mkdir()
    probe = probe_dir / "probe_real_venv.py"
    _write_probe_script(probe, "dummy_vendor_lib")

    proc = run_isolated_extractor(
        probe,
        [],
        cwd=fake_repo,
        repo_root=fake_repo,
        extra_sys_paths=[],
        python_executable=env_exe,
        timeout=30,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    payload = json.loads(proc.stdout.strip())
    assert payload["third_party_value"] == "real-venv-vendor"
    assert os.path.realpath(str(site_packages)) in payload["third_party_file"]
    for pkg in BLOCKED_REPO_PACKAGES:
        assert payload["blocked"][pkg] == {
            "find_spec_is_none": True,
            "import_error": "ModuleNotFoundError",
        }
    assert payload["sub_err"] == "ModuleNotFoundError"
    assert payload["non_blocked_errors"] == {
        "repo_only_helper": "ModuleNotFoundError",
        "src_only_helper": "ModuleNotFoundError",
    }
    real_repo = os.path.normcase(os.path.realpath(str(fake_repo)))
    real_site = os.path.normcase(os.path.realpath(str(site_packages)))
    norm_sys_path = [os.path.normcase(os.path.realpath(p)) for p in payload["sys_path"] if p]
    assert "" not in payload["sys_path"]
    assert "." not in payload["sys_path"]
    assert real_repo not in norm_sys_path
    assert real_site in norm_sys_path
