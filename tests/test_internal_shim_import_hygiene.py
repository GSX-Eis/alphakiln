"""Static AST guard preventing internal production imports of deprecated bar/factor shims."""
from __future__ import annotations

import ast
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DEPRECATED_INTERNAL_SHIMS: frozenset[str] = frozenset({
    "utils.bar_catalog",
    "utils.bar_quality",
    "utils.bar_builder",
    "utils.futures_roll",
    "utils.continuous_bars",
    "utils.market_factor_store",
})
_SHIM_STEM_BYTES: tuple[bytes, ...] = tuple(
    shim.split(".", 1)[1].encode("ascii") for shim in DEPRECATED_INTERNAL_SHIMS
)

EXCLUDED_REL_PATHS: frozenset[str] = frozenset({
    "utils/bar_catalog.py",
    "utils/bar_quality.py",
    "utils/bar_builder.py",
    "utils/futures_roll.py",
    "utils/continuous_bars.py",
    "utils/market_factor_store.py",
    "utils/bar_evaluation_store.py",
})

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
    "tests",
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


def find_internal_shim_imports(root: Path) -> list[tuple[str, int, str]]:
    """Return sorted (relative_path, lineno, shim_module) hits in non-test production Python files."""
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
            for node in ast.walk(tree):
                if not isinstance(node, (ast.Import, ast.ImportFrom)):
                    continue
                node_shims = {
                    matched
                    for target in _resolve_import_targets(rel, node)
                    if (matched := _match_deprecated_shim(target)) is not None
                }
                for shim in sorted(node_shims):
                    hits.append((rel, node.lineno, shim))
    return sorted(hits)


def _assert_internal_shim_hygiene(root: Path) -> None:
    hits = find_internal_shim_imports(root)
    assert hits == [], f"Unexpected internal shim imports: {hits}"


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
        "tests/test_ignored.py": "import utils.bar_catalog\n",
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
