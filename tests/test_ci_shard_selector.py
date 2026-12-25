"""Unit tests for tools/ci_shard_selector.py and workflow CI shard contracts."""
from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from tools import ci_shard_selector


def test_partition_shards_four_way_exact_cover_disjoint_and_balanced() -> None:
    files = [f"tests/test_mod_{i:02d}.py" for i in range(12)]
    weights = {
        "tests/test_mod_00.py": 100,
        "tests/test_mod_01.py": 80,
        "tests/test_mod_02.py": 70,
        "tests/test_mod_03.py": 60,
        "tests/test_mod_04.py": 40,
        "tests/test_mod_05.py": 35,
        "tests/test_mod_06.py": 30,
        "tests/test_mod_07.py": 25,
        "tests/test_mod_08.py": 20,
        "tests/test_mod_09.py": 15,
        "tests/test_mod_10.py": 10,
        "tests/test_mod_11.py": 5,
    }
    sizes = {path: (idx + 1) * 100 for idx, path in enumerate(files)}

    shards = ci_shard_selector.partition_shards(files, weights, sizes, total_shards=4)
    assert len(shards) == 4

    # Union equals full set and pairwise intersections are empty.
    flat = [item for bucket in shards for item in bucket]
    assert sorted(flat) == sorted(files)
    assert len(set(flat)) == len(files)
    for i in range(4):
        assert shards[i] == sorted(shards[i])
        for j in range(i + 1, 4):
            assert set(shards[i]).isdisjoint(shards[j])

    # LPT balance: total weight = 490, ideal = 122.5; every shard must be well balanced.
    shard_loads = [sum(weights[p] for p in bucket) for bucket in shards]
    assert sum(shard_loads) == sum(weights.values())
    assert max(shard_loads) - min(shard_loads) <= 10

    # Deterministic regardless of input order.
    reversed_shards = ci_shard_selector.partition_shards(
        list(reversed(files)),
        weights,
        sizes,
        total_shards=4,
    )
    assert reversed_shards == shards


@pytest.mark.parametrize(
    ("files", "total_shards", "expected"),
    [
        ([], 4, [[], [], [], []]),
        (["tests/test_a.py"], 1, [["tests/test_a.py"]]),
        (["tests/test_a.py", "tests/test_b.py"], 4, [["tests/test_a.py"], ["tests/test_b.py"], [], []]),
    ],
)
def test_partition_shards_empty_and_boundary_counts(
    files: list[str],
    total_shards: int,
    expected: list[list[str]],
) -> None:
    weights = {p: 1 for p in files}
    sizes = {p: 10 for p in files}
    assert ci_shard_selector.partition_shards(files, weights, sizes, total_shards) == expected


def test_partition_shards_deterministic_tie_breaking_by_size_then_path() -> None:
    files = ["tests/test_c.py", "tests/test_a.py", "tests/test_b.py", "tests/test_d.py"]
    weights = {p: 5 for p in files}
    sizes = {
        "tests/test_a.py": 100,
        "tests/test_b.py": 200,
        "tests/test_c.py": 200,
        "tests/test_d.py": 50,
    }
    shards = ci_shard_selector.partition_shards(files, weights, sizes, total_shards=2)
    # Ordered: b(200), c(200), a(100), d(50).
    # b -> shard0, c -> shard1; tied on (5, 200, 1), a -> shard0 (index 0), d -> shard1.
    assert shards == [["tests/test_a.py", "tests/test_b.py"], ["tests/test_c.py", "tests/test_d.py"]]

    # When byte_loads differ at equal test weight, the smaller byte load receives the next file.
    uneven_sizes = {
        "tests/test_b.py": 300,
        "tests/test_c.py": 200,
        "tests/test_a.py": 100,
        "tests/test_d.py": 50,
    }
    uneven_shards = ci_shard_selector.partition_shards(files, weights, uneven_sizes, total_shards=2)
    assert uneven_shards == [["tests/test_b.py", "tests/test_d.py"], ["tests/test_a.py", "tests/test_c.py"]]


@pytest.mark.parametrize(
    ("files", "weights", "sizes", "total_shards"),
    [
        (["tests/test_a.py"], {"tests/test_a.py": 1}, {"tests/test_a.py": 1}, 0),
        (["tests/test_a.py"], {"tests/test_a.py": 1}, {"tests/test_a.py": 1}, -2),
        (["tests/test_a.py"], {"tests/test_a.py": 1}, {"tests/test_a.py": 1}, True),
        (["tests/test_a.py", "tests/test_a.py"], {"tests/test_a.py": 1}, {"tests/test_a.py": 1}, 2),
        (["tests/test_a.py"], {"tests/test_a.py": -1}, {"tests/test_a.py": 1}, 2),
        (["tests/test_a.py"], {"tests/test_a.py": 1}, {"tests/test_a.py": -5}, 2),
    ],
)
def test_partition_shards_invalid_inputs_fail_closed(
    files: list[str],
    weights: dict[str, int],
    sizes: dict[str, int],
    total_shards: int,
) -> None:
    with pytest.raises(ValueError):
        ci_shard_selector.partition_shards(files, weights, sizes, total_shards)


def test_discover_test_files_reads_pyproject_testpaths(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\ntestpaths = ["tests", "extra/unit", "single_test.py"]\n',
        encoding="utf-8",
    )
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_alpha.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    (tmp_path / "tests" / "_helper.py").write_text("X = 1\n", encoding="utf-8")
    (tmp_path / "extra" / "unit").mkdir(parents=True)
    (tmp_path / "extra" / "unit" / "beta_test.py").write_text("def test_b(): pass\n", encoding="utf-8")
    (tmp_path / "single_test.py").write_text("def test_s(): pass\n", encoding="utf-8")

    discovered = ci_shard_selector.discover_test_files(tmp_path)
    assert discovered == ["extra/unit/beta_test.py", "single_test.py", "tests/test_alpha.py"]


def test_select_shard_and_cli_main_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n',
        encoding="utf-8",
    )
    tdir = tmp_path / "tests"
    tdir.mkdir()
    (tdir / "test_big.py").write_text("def test_1(): pass\ndef test_2(): pass\ndef test_3(): pass\n", encoding="utf-8")
    (tdir / "test_small.py").write_text("def test_4(): pass\n", encoding="utf-8")

    def fake_run(cmd, cwd, capture_output, text, check):
        assert "--collect-only" in cmd
        stdout = "\n".join(
            [
                "tests/test_big.py::test_1",
                "tests/test_big.py::test_2",
                "tests/test_big.py::test_3",
                "tests/test_small.py::test_4",
            ]
        )
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(ci_shard_selector.subprocess, "run", fake_run)

    s1 = ci_shard_selector.select_shard(tmp_path, 1, 2, "not slow")
    s2 = ci_shard_selector.select_shard(tmp_path, 2, 2, "not slow")
    assert s1 == ["tests/test_big.py"]
    assert s2 == ["tests/test_small.py"]

    rc = ci_shard_selector.main(
        ["--root", str(tmp_path), "--shard-index", "2", "--shard-total", "2", "--marker-expr", "not slow"]
    )
    assert rc == 0
    assert capsys.readouterr().out.strip().splitlines() == ["tests/test_small.py"]

    with pytest.raises(ValueError, match="shard_index"):
        ci_shard_selector.select_shard(tmp_path, 0, 2)
    with pytest.raises(ValueError, match="shard_index"):
        ci_shard_selector.select_shard(tmp_path, 3, 2)
    with pytest.raises(RuntimeError, match="has no test files"):
        ci_shard_selector.main(["--root", str(tmp_path), "--shard-index", "3", "--shard-total", "3"])


def test_select_shard_raises_when_no_tests_or_collect_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "tests").mkdir()
    with pytest.raises(RuntimeError, match="No public test files discovered"):
        ci_shard_selector.select_shard(tmp_path, 1, 2)

    (tmp_path / "tests" / "test_one.py").write_text("def test_x(): pass\n", encoding="utf-8")

    def fail_run(cmd, cwd, capture_output, text, check):
        return subprocess.CompletedProcess(cmd, 2, stdout="", stderr="collection error")

    monkeypatch.setattr(ci_shard_selector.subprocess, "run", fail_run)
    with pytest.raises(RuntimeError, match="pytest --collect-only failed"):
        ci_shard_selector.select_shard(tmp_path, 1, 1)
