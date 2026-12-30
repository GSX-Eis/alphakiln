"""Subprocess import-isolation helper for standalone JoinQuant gapfill extractor tests."""
from __future__ import annotations

from collections.abc import Sequence
import os
from pathlib import Path
import subprocess
import sys

BLOCKED_REPO_PACKAGES: tuple[str, ...] = (
    "data_pipeline",
    "utils",
    "slots",
    "alphakiln",
)


def build_isolation_bootstrap(
    *,
    repo_root: Path,
    extra_sys_paths: Sequence[Path],
    blocked_packages: Sequence[str] = BLOCKED_REPO_PACKAGES,
    pre_exec_checks: Sequence[str] = (),
) -> str:
    """Return Python 3.6+ bootstrap code blocking repo packages under editable/wheel installs."""
    dedup_paths: list[str] = []
    for path in extra_sys_paths:
        entry = str(path)
        if entry not in dedup_paths:
            dedup_paths.append(entry)
    blocked_tuple = tuple(blocked_packages)
    checks_block = "\n".join(pre_exec_checks)
    return (
        "import importlib, importlib.util, os, runpy, sys, sysconfig\n"
        f"_blocked = frozenset({blocked_tuple!r})\n"
        f"_repo_root = os.path.normcase(os.path.realpath({str(repo_root)!r}))\n"
        f"_extra = {dedup_paths!r}\n"
        "def _is_under(path, root):\n"
        "    return path == root or path.startswith(root + os.sep)\n"
        "_sysconfig_dirs = set()\n"
        "for _key in ('purelib', 'platlib', 'stdlib', 'platstdlib'):\n"
        "    _p = sysconfig.get_paths().get(_key)\n"
        "    if _p:\n"
        "        try:\n"
        "            _pr = os.path.normcase(os.path.realpath(_p))\n"
        "        except OSError:\n"
        "            _pr = None\n"
        "        if _pr and _pr != _repo_root and not _is_under(_repo_root, _pr):\n"
        "            _sysconfig_dirs.add(_pr)\n"
        "def _is_preserved_site_or_stdlib(real):\n"
        "    if real == _repo_root:\n"
        "        return False\n"
        "    for _d in _sysconfig_dirs:\n"
        "        if _is_under(real, _d):\n"
        "            return True\n"
        "    if _is_under(real, _repo_root):\n"
        "        _rel = os.path.relpath(real, _repo_root)\n"
        "        _parts = [part.lower() for part in _rel.split(os.sep) if part]\n"
        "        if 'site-packages' in _parts or 'dist-packages' in _parts:\n"
        "            return True\n"
        "    return False\n"
        "def _should_strip_sys_path(entry):\n"
        "    if not entry or os.path.normpath(entry) == '.':\n"
        "        return True\n"
        "    try:\n"
        "        real = os.path.normcase(os.path.realpath(entry))\n"
        "    except OSError:\n"
        "        return False\n"
        "    if not _is_under(real, _repo_root):\n"
        "        return False\n"
        "    return not _is_preserved_site_or_stdlib(real)\n"
        "sys.path[:] = list(_extra) + [p for p in sys.path if p not in _extra and not _should_strip_sys_path(p)]\n"
        "for _name in list(sys.modules):\n"
        "    if _name.split('.', 1)[0] in _blocked:\n"
        "        del sys.modules[_name]\n"
        "class _BlockingFinderProxy:\n"
        "    def __init__(self, wrapped):\n"
        "        self._wrapped = wrapped\n"
        "    def _is_blocked(self, fullname):\n"
        "        return isinstance(fullname, str) and fullname.split('.', 1)[0] in _blocked\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if self._is_blocked(fullname):\n"
        "            return None\n"
        "        fn = getattr(self._wrapped, 'find_spec', None)\n"
        "        return None if fn is None else fn(fullname, path, target)\n"
        "    def __getattr__(self, attr):\n"
        "        return getattr(self._wrapped, attr)\n"
        "def _is_editable_finder(finder):\n"
        "    name = (getattr(finder, '__name__', '') or type(finder).__name__).lower()\n"
        "    mod = (getattr(finder, '__module__', '') or '').lower()\n"
        "    return 'editable' in name or 'editable' in mod\n"
        "sys.meta_path[:] = [_BlockingFinderProxy(f) for f in sys.meta_path if not _is_editable_finder(f)]\n"
        "importlib.invalidate_caches()\n"
        "for _pkg in _blocked:\n"
        "    assert importlib.util.find_spec(_pkg) is None, 'blocked package still findable: ' + _pkg\n"
        f"{checks_block}\n"
        "sys.argv = sys.argv[1:]\n"
        "try:\n"
        "    runpy.run_path(sys.argv[0], run_name='__main__')\n"
        "except SystemExit as _exc:\n"
        "    _code = _exc.code\n"
        "else:\n"
        "    _code = 0\n"
        "_leaked = [m for m in sys.modules if m.split('.', 1)[0] in _blocked]\n"
        "assert not _leaked, 'blocked repo modules imported in standalone run: ' + repr(_leaked)\n"
        "raise SystemExit(_code)\n"
    )


def run_isolated_extractor(
    script_path: Path,
    script_args: Sequence[str],
    *,
    cwd: Path,
    repo_root: Path,
    extra_sys_paths: Sequence[Path],
    python_executable: str = sys.executable,
    extra_python_args: Sequence[str] = (),
    pre_exec_checks: Sequence[str] = (),
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a standalone extractor script in a subprocess with repo packages blocked."""
    dedup_paths: list[str] = []
    for path in (*extra_sys_paths, script_path.parent):
        entry = str(path)
        if entry not in dedup_paths:
            dedup_paths.append(entry)
    bootstrap = build_isolation_bootstrap(
        repo_root=repo_root,
        extra_sys_paths=[Path(p) for p in dedup_paths],
        pre_exec_checks=pre_exec_checks,
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = os.pathsep.join(dedup_paths)
    return subprocess.run(
        [python_executable, *extra_python_args, "-c", bootstrap, str(script_path), *script_args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
