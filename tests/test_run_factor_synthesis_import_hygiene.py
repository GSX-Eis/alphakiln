"""Import hygiene and CLI runtime initialization tests for ``run_factor_synthesis``."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import random
import subprocess
import sys
import warnings

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT = REPO_ROOT / "run_factor_synthesis.py"

_FORBIDDEN_TOP_LEVEL_CALLS: set[tuple[str, ...]] = {
    ("random", "seed"),
    ("np", "random", "seed"),
    ("numpy", "random", "seed"),
    ("sys", "path", "append"),
    ("sys", "path", "insert"),
    ("sys", "path", "extend"),
    ("warnings", "filterwarnings"),
    ("warnings", "simplefilter"),
    ("os", "environ", "setdefault"),
    ("os", "environ", "update"),
}


def _attr_chain(node: ast.AST) -> tuple[str, ...] | None:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return tuple(reversed(parts))
    return None


def _is_main_guard(node: ast.stmt) -> bool:
    if not isinstance(node, ast.If):
        return False
    test = node.test
    return (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id == "__name__"
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Eq)
        and len(test.comparators) == 1
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value == "__main__"
    )


def _iter_top_level_exec_nodes(stmts: list[ast.stmt]):
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if _is_main_guard(stmt):
            continue
        yield stmt
        if isinstance(stmt, ast.If):
            yield from _iter_top_level_exec_nodes(stmt.body)
            yield from _iter_top_level_exec_nodes(stmt.orelse)
        elif isinstance(stmt, ast.Try):
            yield from _iter_top_level_exec_nodes(stmt.body)
            for h in stmt.handlers:
                yield from _iter_top_level_exec_nodes(h.body)
            yield from _iter_top_level_exec_nodes(stmt.orelse)
            yield from _iter_top_level_exec_nodes(stmt.finalbody)
        elif isinstance(stmt, (ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While)):
            yield from _iter_top_level_exec_nodes(stmt.body)


def test_run_factor_synthesis_ast_has_no_top_level_side_effects() -> None:
    """Module top-level statements must not mutate env, RNG, sys.path, or warnings."""
    source = ENTRYPOINT.read_text(encoding="utf-8")
    lines = source.splitlines()
    assert len(lines) < 300, f"run_factor_synthesis.py must stay <300 lines, got {len(lines)}"

    tree = ast.parse(source, filename=str(ENTRYPOINT))
    top_level_nodes = list(_iter_top_level_exec_nodes(tree.body))

    for stmt in top_level_nodes:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "numpy", f"Unexpected top-level numpy import at line {node.lineno}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] != "numpy", f"Unexpected top-level numpy import at line {node.lineno}"
            if isinstance(node, ast.Call):
                chain = _attr_chain(node.func)
                if chain in _FORBIDDEN_TOP_LEVEL_CALLS:
                    raise AssertionError(f"Forbidden top-level call {'.'.join(chain)} at line {node.lineno}")
            if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for tgt in targets:
                    if isinstance(tgt, ast.Subscript) and _attr_chain(tgt.value) == ("os", "environ"):
                        raise AssertionError(f"Forbidden top-level os.environ write at line {node.lineno}")

    main_fn = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"),
        None,
    )
    assert main_fn is not None, "run_factor_synthesis.py must define main()"
    main_calls = [
        n.func.id
        for n in ast.walk(main_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    ]
    assert "_configure_cli_runtime" in main_calls, "main() must call _configure_cli_runtime()"


def test_run_factor_synthesis_clean_subprocess_import_hygiene() -> None:
    """True cold subprocess import leaves all 5 process states intact; _configure_cli_runtime applies CLI defaults."""
    env = os.environ.copy()
    env.pop("PYTHONHASHSEED", None)

    script = r"""
import os
import random
import sys
import warnings
import numpy as np

# Snapshot all 5 process states BEFORE the very first cold import of run_factor_synthesis.
random.seed(781)
random.random()
np.random.seed(781)
np.random.normal()  # populate non-trivial MT19937 cursor & Gaussian cache (has_gauss=1)
env0 = os.environ.get("PYTHONHASHSEED")
r0 = random.getstate()
nr0 = np.random.get_state()
p0 = list(sys.path)
w0 = list(warnings.filters)

import run_factor_synthesis  # noqa: E402

nr1 = np.random.get_state()
assert os.environ.get("PYTHONHASHSEED") == env0 and env0 is None, (
    f"Cold import mutated PYTHONHASHSEED={os.environ.get('PYTHONHASHSEED')!r}"
)
assert random.getstate() == r0, "Cold import mutated Python random RNG state"
assert nr0[0] == nr1[0], "Cold import mutated NumPy RNG algorithm"
np.testing.assert_array_equal(nr0[1], nr1[1])
assert nr0[2:] == nr1[2:], "Cold import mutated NumPy MT19937 cursor or Gaussian cache"
assert sys.path == p0, "Cold import mutated sys.path"
assert warnings.filters == w0, "Cold import mutated warnings.filters"
assert "factor_synthesis" not in sys.modules, "Cold import eagerly loaded factor_synthesis"
assert "pandas" not in sys.modules, "Cold import eagerly loaded pandas"

assert run_factor_synthesis.GLOBAL_RANDOM_SEED == 42
exported = set(dir(run_factor_synthesis))
for sym in (
    "_resolve_pipeline_symbol",
    "__getattr__",
    "__dir__",
    "FactorSynthesizer",
    "EvaluationEngine",
    "ForwardReturnsCalculator",
    "ResultWriter",
    "MonthlyPoolResultWriter",
    "VectorBTBacktestRunner",
    "core_load_factor_data",
    "core_calculate_forward_returns",
    "validate_regime_placeholders",
    "MONTHLY_WRITER_AVAILABLE",
    "_LAZY_PIPELINE_IMPORTS",
    "subprocess",
    "_configure_cli_runtime",
    "main",
):
    assert sym in exported, f"Missing symbol from dir(run_factor_synthesis): {sym}"
assert "factor_synthesis" not in sys.modules, "dir(run_factor_synthesis) triggered eager import"

# Verify _configure_cli_runtime() contract and idempotency.
repo_root = os.path.dirname(os.path.abspath(run_factor_synthesis.__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != repo_root and p != repo_root]
assert repo_root not in sys.path

run_factor_synthesis._configure_cli_runtime()
assert os.environ.get("PYTHONHASHSEED") == "0"
assert repo_root in sys.path
assert ("ignore", None, Warning, None, 0) in warnings.filters

r_cli = random.getstate()
nr_cli = np.random.get_state()
r_sample = random.random()
nr_sample = float(np.random.random())
random.seed(42)
np.random.seed(42)
assert r_cli == random.getstate()
nr_ref = np.random.get_state()
assert nr_cli[0] == nr_ref[0]
np.testing.assert_array_equal(nr_cli[1], nr_ref[1])
assert nr_cli[2:] == nr_ref[2:]
assert r_sample == random.random()
assert nr_sample == float(np.random.random())

path_len_after_first = len(sys.path)
os.environ["PYTHONHASHSEED"] = "777"
run_factor_synthesis._configure_cli_runtime()
assert len(sys.path) == path_len_after_first, "sys.path append must be idempotent"
assert os.environ.get("PYTHONHASHSEED") == "777", "Existing PYTHONHASHSEED must not be overwritten"
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def _numpy_states_equal(s0: tuple, s1: tuple) -> bool:
    return bool(s0[0] == s1[0] and np.array_equal(s0[1], s1[1]) and s0[2:] == s1[2:])


def _assert_configure_cli_runtime_contract_and_cursor_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import run_factor_synthesis

    # Counterexample sensitivity on an isolated RandomState (does not touch process-global RNG).
    rng = np.random.RandomState(12345)
    rng.normal()
    base_state = rng.get_state()
    cursor_only_mutated = (
        base_state[0],
        base_state[1].copy(),
        0 if base_state[2] != 0 else 1,
        base_state[3],
        base_state[4],
    )
    assert not _numpy_states_equal(base_state, cursor_only_mutated)

    orig_r = random.getstate()
    orig_nr = np.random.get_state()
    orig_path = list(sys.path)
    orig_filters = list(warnings.filters)
    repo_root = os.path.dirname(os.path.abspath(run_factor_synthesis.__file__))
    try:
        monkeypatch.delenv("PYTHONHASHSEED", raising=False)
        sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != repo_root and p != repo_root]
        warnings.filters[:] = [f for f in warnings.filters if f != ("ignore", None, Warning, None, 0)]
        random.seed(12345)
        np.random.seed(12345)
        np.random.normal()

        run_factor_synthesis._configure_cli_runtime()
        assert os.environ.get("PYTHONHASHSEED") == "0"
        assert repo_root in sys.path
        assert ("ignore", None, Warning, None, 0) in warnings.filters
        r_cli = random.getstate()
        nr_cli = np.random.get_state()

        random.seed(run_factor_synthesis.GLOBAL_RANDOM_SEED)
        np.random.seed(run_factor_synthesis.GLOBAL_RANDOM_SEED)
        assert r_cli == random.getstate()
        assert _numpy_states_equal(nr_cli, np.random.get_state())

        path_len = len(sys.path)
        monkeypatch.setenv("PYTHONHASHSEED", "777")
        run_factor_synthesis._configure_cli_runtime()
        assert len(sys.path) == path_len
        assert os.environ.get("PYTHONHASHSEED") == "777"
    finally:
        random.setstate(orig_r)
        np.random.set_state(orig_nr)
        sys.path[:] = orig_path
        warnings.filters[:] = orig_filters


def test_run_factor_synthesis_configure_cli_runtime_and_full_rng_cursor_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fast default-suite check: _configure_cli_runtime contract/idempotency + MT19937 cursor sensitivity."""
    _assert_configure_cli_runtime_contract_and_cursor_guard(monkeypatch)


def test_cli_hygiene_probe_preserves_numpy_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fast default-suite probe must preserve pre-existing global Python/NumPy RNG states."""
    import run_factor_synthesis  # ensure transitive imports finish before capturing baseline

    saved_py = random.getstate()
    saved_np = np.random.get_state()
    try:
        random.seed(6789)
        np.random.seed(6789)
        before_py = random.getstate()
        before_np = np.random.get_state()
        with monkeypatch.context() as mp:
            _assert_configure_cli_runtime_contract_and_cursor_guard(mp)
        after_py = random.getstate()
        after_np = np.random.get_state()
        assert before_py == after_py
        assert _numpy_states_equal(before_np, after_np)
    finally:
        random.setstate(saved_py)
        np.random.set_state(saved_np)


def test_run_factor_synthesis_lazy_exports_and_monkeypatch_compat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fast check: PEP 562 lazy resolution, caching, __dir__, and pipeline export key parity."""
    import run_factor_synthesis

    # Real lightweight lazy export (avoids ~4s cold vectorbt/alphalens import in isolated xdist workers).
    from run_factor_synthesis import connect_read_only_with_retry
    from utils.duckdb_results_writer import connect_read_only_with_retry as real_connect

    assert connect_read_only_with_retry is real_connect
    assert "connect_read_only_with_retry" in vars(run_factor_synthesis)

    # Verify _PIPELINE_EXPORT_NAMES matches synthesizer._LAZY_PIPELINE_IMPORTS via AST (zero heavy import).
    synth_src = (REPO_ROOT / "factor_synthesis/orchestration/synthesizer.py").read_text(encoding="utf-8")
    synth_tree = ast.parse(synth_src, filename="synthesizer.py")
    base_lazy_keys: set[str] | None = None
    for node in synth_tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "_LAZY_PIPELINE_IMPORTS":
            assert isinstance(node.value, ast.Dict)
            base_lazy_keys = {
                k.value for k in node.value.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)
            }
            break
    assert base_lazy_keys is not None
    assert set(run_factor_synthesis._PIPELINE_EXPORT_NAMES) == base_lazy_keys

    exported = set(dir(run_factor_synthesis))
    assert set(run_factor_synthesis._LAZY_EXPORTS) <= exported
    assert base_lazy_keys <= exported
    assert "FactorSynthesizer" in exported

    sentinel = object()
    monkeypatch.setattr(run_factor_synthesis, "connect_read_only_with_retry", sentinel)
    assert run_factor_synthesis.connect_read_only_with_retry is sentinel
    with pytest.raises(AttributeError):
        getattr(run_factor_synthesis, "nonexistent_facade_symbol_xyz")


@pytest.mark.slow
def test_run_factor_synthesis_real_orchestration_exports_compat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full scientific-stack check: lazy facade preserves real exports and FactorSynthesizer._runtime_dep."""
    import run_factor_synthesis
    from factor_synthesis.orchestration.synthesizer import (
        FactorSynthesizer as BaseFactorSynthesizer,
        _LAZY_PIPELINE_IMPORTS as BASE_PIPELINE_IMPORTS,
    )
    from run_factor_synthesis import (
        EvaluationEngine,
        FactorSynthesizer,
        ForwardReturnsCalculator,
        MONTHLY_WRITER_AVAILABLE,
        MonthlyPoolResultWriter,
        ResultWriter,
        VectorBTBacktestRunner,
        _LAZY_PIPELINE_IMPORTS,
        core_calculate_forward_returns,
        core_load_factor_data,
        validate_regime_placeholders,
    )

    assert issubclass(FactorSynthesizer, BaseFactorSynthesizer)
    assert callable(EvaluationEngine) and callable(ForwardReturnsCalculator)
    assert callable(ResultWriter) and callable(VectorBTBacktestRunner)
    assert callable(core_load_factor_data) and callable(core_calculate_forward_returns)
    assert callable(validate_regime_placeholders)
    assert isinstance(MONTHLY_WRITER_AVAILABLE, bool)
    assert MonthlyPoolResultWriter is None or callable(MonthlyPoolResultWriter)
    assert _LAZY_PIPELINE_IMPORTS == BASE_PIPELINE_IMPORTS

    sentinel_engine = object()
    sentinel_writer = object()
    monkeypatch.setattr(run_factor_synthesis, "EvaluationEngine", sentinel_engine)
    monkeypatch.setattr(run_factor_synthesis, "ResultWriter", sentinel_writer)
    synth = object.__new__(FactorSynthesizer)
    assert synth._runtime_dep("EvaluationEngine", None) is sentinel_engine
    assert synth._runtime_dep("ResultWriter", None) is sentinel_writer


def test_pipeline_resolver_honors_facade_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """_resolve_pipeline_symbol must look up _resolve_orchestration_pipeline_symbol via module attr, not bypass globals."""
    import run_factor_synthesis as facade

    marker = object()
    key = "run_weighted_sum_synthesis"
    monkeypatch.setitem(vars(facade), key, None)
    monkeypatch.delitem(vars(facade), key)
    monkeypatch.setitem(vars(facade), "_resolve_orchestration_pipeline_symbol", lambda name: marker)
    assert facade._resolve_pipeline_symbol(key) is marker


def test_run_factor_synthesis_main_invokes_configure_cli_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """main() resolves FactorSynthesizer before _configure_cli_runtime() and configures runtime before synth init."""
    import run_factor_synthesis

    events: list[str] = []
    cfg = tmp_path / "cfg.json"
    cfg.write_text("{}", encoding="utf-8")
    out_result = tmp_path / "exec" / "result.json"

    class _StubSynth:
        def __init__(self, config_path: str, **kwargs) -> None:
            events.append("synth_init")

        def run_synthesis(self, *, execution, metrics) -> None:
            events.append("run_synthesis")
            execution.update(expected=1, completed=1, failed=0, errors=[])
            metrics.update(ic_summaries=[])

    def resolve() -> type:
        events.append("resolve_synth")
        return _StubSynth

    monkeypatch.setitem(vars(run_factor_synthesis), "FactorSynthesizer", None)
    monkeypatch.delitem(vars(run_factor_synthesis), "FactorSynthesizer")
    monkeypatch.setattr(run_factor_synthesis, "_build_factor_synthesizer_class", resolve)
    monkeypatch.setattr(
        run_factor_synthesis,
        "_configure_cli_runtime",
        lambda: events.append("configure_cli_runtime"),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_factor_synthesis.py",
            "--config",
            str(cfg),
            "--result-out",
            str(out_result),
            "--execution-id",
            "hygiene_e1",
        ],
    )

    run_factor_synthesis.main()
    assert events[-3:] == ["configure_cli_runtime", "synth_init", "run_synthesis"]
    assert events.index("resolve_synth") < len(events) - 3
