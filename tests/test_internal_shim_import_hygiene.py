"""Static AST guard preventing internal production imports of deprecated bar/factor shims."""
from __future__ import annotations

import ast
from importlib.util import resolve_name
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

DEPRECATED_INTERNAL_SHIMS: frozenset[str] = frozenset({
    "utils.bar_catalog",
    "utils.bar_quality",
    "utils.bar_builder",
    "utils.futures_roll",
    "utils.continuous_bars",
    "utils.market_factor_store",
    "utils.bar_evaluation_store",
})
_SHIM_STEM_BYTES: tuple[bytes, ...] = tuple(
    shim.split(".", 1)[1].encode("ascii") for shim in DEPRECATED_INTERNAL_SHIMS
)
RETIRED_SHIM_FILES: tuple[str, ...] = tuple(
    f"{shim.replace('.', '/')}.py" for shim in sorted(DEPRECATED_INTERNAL_SHIMS)
)

EXCLUDED_REL_PATHS: frozenset[str] = frozenset()

_SKIP_ROOT_DIRS: frozenset[str] = frozenset({
    "work",
    "reports",
    "docs",
    "results",
    "data",
    "outputs",
    "state",
    "cache",
    "tmp",
    "logs",
    "mlruns",
    "build",
    "dist",
    "artifacts",
})
_SKIP_ANY_DIRS: frozenset[str] = frozenset({
    "__pycache__",
    "node_modules",
    "venv",
})


def _is_skipped_dir(dirname: str, *, at_root: bool) -> bool:
    return (
        dirname.startswith(".")
        or dirname in _SKIP_ANY_DIRS
        or (at_root and dirname in _SKIP_ROOT_DIRS)
        or "venv" in dirname.lower()
        or dirname.endswith(".egg-info")
    )


def _resolve_import_targets(rel: str, node: ast.Import | ast.ImportFrom) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if node.level > 0:
        pkg_parts = rel.split("/")[:-1]
        up = node.level - 1
        if up > len(pkg_parts):
            return []
        base = ".".join(pkg_parts[: len(pkg_parts) - up] if up > 0 else pkg_parts)
        mod = f"{base}.{node.module}" if (base and node.module) else (node.module or base)
    else:
        mod = node.module or ""
    if not mod:
        return []
    targets = [mod]
    for alias in node.names:
        if alias.name != "*":
            targets.append(f"{mod}.{alias.name}")
    return targets


def _match_deprecated_shim(target: str) -> str | None:
    for shim in DEPRECATED_INTERNAL_SHIMS:
        if target == shim or target.startswith(f"{shim}."):
            return shim
    return None


def _collect_import_aliases(tree: ast.Module) -> tuple[set[str], set[str]]:
    importlib_aliases = {"importlib"}
    import_module_aliases = {"import_module"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "importlib":
                    importlib_aliases.add(alias.asname or "importlib")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "importlib":
            for alias in node.names:
                if alias.name == "import_module":
                    import_module_aliases.add(alias.asname or "import_module")
    return importlib_aliases, import_module_aliases


def _resolve_dynamic_import_targets(
    node: ast.Call,
    importlib_aliases: set[str],
    import_module_aliases: set[str],
) -> list[str]:
    fn = node.func
    is_import_module = (
        (isinstance(fn, ast.Name) and fn.id in import_module_aliases)
        or (
            isinstance(fn, ast.Attribute)
            and fn.attr == "import_module"
            and isinstance(fn.value, ast.Name)
            and fn.value.id in importlib_aliases
        )
    )
    is_builtin_import = (
        (isinstance(fn, ast.Name) and fn.id == "__import__")
        or (
            isinstance(fn, ast.Attribute)
            and fn.attr == "__import__"
            and isinstance(fn.value, ast.Name)
            and fn.value.id == "builtins"
        )
    )
    if not (is_import_module or is_builtin_import):
        return []
    arg = node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg == "name"), None)
    if not (isinstance(arg, ast.Constant) and isinstance(arg.value, str)):
        return []
    target = arg.value
    if target.startswith("."):
        if not is_import_module:
            return []
        pkg_node = (
            node.args[1]
            if len(node.args) >= 2
            else next((kw.value for kw in node.keywords if kw.arg == "package"), None)
        )
        if not (isinstance(pkg_node, ast.Constant) and isinstance(pkg_node.value, str)):
            return []
        try:
            target = resolve_name(target, pkg_node.value)
        except ImportError:
            return []
    return [target]


def find_internal_shim_imports(root: Path) -> list[tuple[str, int, str]]:
    """Return sorted (relative_path, lineno, shim_module) hits in non-doc Python files."""
    hits: list[tuple[str, int, str]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        at_root = Path(dirpath) == root
        dirnames[:] = sorted(d for d in dirnames if not _is_skipped_dir(d, at_root=at_root))
        for fname in sorted(filenames):
            if not fname.endswith(".py"):
                continue
            path = Path(dirpath) / fname
            rel = path.relative_to(root).as_posix()
            if rel in EXCLUDED_REL_PATHS:
                continue
            raw = path.read_bytes()
            if not any(stem in raw for stem in _SHIM_STEM_BYTES):
                continue
            tree = ast.parse(raw.decode("utf-8"), filename=rel)
            importlib_aliases, import_module_aliases = _collect_import_aliases(tree)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    targets = _resolve_import_targets(rel, node)
                elif isinstance(node, ast.Call):
                    targets = _resolve_dynamic_import_targets(node, importlib_aliases, import_module_aliases)
                else:
                    continue
                node_shims = {
                    matched
                    for target in targets
                    if (matched := _match_deprecated_shim(target)) is not None
                }
                for shim in sorted(node_shims):
                    hits.append((rel, node.lineno, shim))
    return sorted(hits)


def _assert_internal_shim_hygiene(root: Path) -> None:
    hits = find_internal_shim_imports(root)
    assert hits == [], f"Unexpected internal shim imports: {hits}"


def test_retired_internal_shim_files_are_removed() -> None:
    remaining = [rel for rel in RETIRED_SHIM_FILES if (ROOT / rel).exists()]
    assert remaining == [], f"Retired internal shim files still exist: {remaining}"


def test_production_code_avoids_retired_internal_bar_and_factor_shims() -> None:
    _assert_internal_shim_hygiene(ROOT)


def test_shim_scanner_detects_top_level_and_deferred_imports_and_skips_excluded(tmp_path: Path) -> None:
    files = {
        "pkg/top_level.py": (
            "import utils.bar_catalog\n"
            "from utils import market_factor_store\n"
            "from utils.bars.catalog import BarCatalog\n"
        ),
        "pkg/deferred.py": (
            "def load():\n"
            "    from utils.continuous_bars import ContinuousBarSource\n"
            "    return ContinuousBarSource\n"
        ),
        "utils/rel_import.py": "from .bar_quality import scan_quality\n",
        "utils/bar_catalog.py": "from .bars.catalog import BarCatalog\nimport utils.bar_builder\n",
        "utils/bar_evaluation_store.py": "from utils.market_factor_store import MarketFactorValueStore\n",
        "tests/test_sample.py": "import utils.bar_catalog\n",
        "work/scratch.py": "import utils.futures_roll\n",
        "reports/summary.py": "import utils.bar_builder\n",
        "docs/snippet.py": "import utils.continuous_bars\n",
        ".venv/lib.py": "import utils.bar_catalog\n",
    }
    for rel, content in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    assert find_internal_shim_imports(tmp_path) == [
        ("pkg/deferred.py", 2, "utils.continuous_bars"),
        ("pkg/top_level.py", 1, "utils.bar_catalog"),
        ("pkg/top_level.py", 2, "utils.market_factor_store"),
        ("tests/test_sample.py", 1, "utils.bar_catalog"),
        ("utils/bar_catalog.py", 2, "utils.bar_builder"),
        ("utils/bar_evaluation_store.py", 1, "utils.market_factor_store"),
        ("utils/rel_import.py", 1, "utils.bar_quality"),
    ]


def test_nested_production_build_is_scanned(tmp_path: Path) -> None:
    p = tmp_path / "scripts/build/assembler.py"
    p.parent.mkdir(parents=True)
    p.write_text("import utils.bar_catalog\n", encoding="utf-8")
    assert find_internal_shim_imports(tmp_path) == [
        ("scripts/build/assembler.py", 1, "utils.bar_catalog")
    ]


def test_market_bar_importer_shim_reintroduction_is_blocked(tmp_path: Path) -> None:
    p = tmp_path / "data_pipeline/loaders/market_bar_importer.py"
    p.parent.mkdir(parents=True)
    p.write_text(
        "from utils.bar_builder import build_bars\n"
        "import utils.bar_catalog; import utils.bar_catalog as bc\n",
        encoding="utf-8",
    )
    assert find_internal_shim_imports(tmp_path) == [
        ("data_pipeline/loaders/market_bar_importer.py", 1, "utils.bar_builder"),
        ("data_pipeline/loaders/market_bar_importer.py", 2, "utils.bar_catalog"),
        ("data_pipeline/loaders/market_bar_importer.py", 2, "utils.bar_catalog"),
    ]
    try:
        _assert_internal_shim_hygiene(tmp_path)
    except AssertionError as exc:
        assert "Unexpected internal shim imports" in str(exc)
    else:
        raise AssertionError("Expected zero-tolerance failure when market_bar_importer reintroduces shim imports")


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            'from importlib import import_module\nimport_module("utils.bar_evaluation_store")\n',
            [("tests/test_example.py", 2, "utils.bar_evaluation_store")],
        ),
        (
            'import importlib\nimportlib.import_module("utils.market_factor_store")\n',
            [("tests/test_example.py", 2, "utils.market_factor_store")],
        ),
        (
            'import importlib as il\nil.import_module(".bar_catalog", package="utils")\n',
            [("tests/test_example.py", 2, "utils.bar_catalog")],
        ),
        (
            'from importlib import import_module as im\nim(name="utils.futures_roll")\n',
            [("tests/test_example.py", 2, "utils.futures_roll")],
        ),
        (
            'import logging\nlogging.getLogger("utils.bar_quality")\nmsg = "utils.bar_evaluation_store"\n',
            [],
        ),
        (
            'from importlib import import_module\nimport_module("utils.bars.catalog")\n',
            [],
        ),
    ],
)
def test_literal_retired_shim_import_is_detected(
    tmp_path: Path, source: str, expected: list[tuple[str, int, str]],
) -> None:
    p = tmp_path / "tests" / "test_example.py"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(source, encoding="utf-8")
    assert find_internal_shim_imports(tmp_path) == expected
