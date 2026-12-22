import json
import os
from pathlib import Path

from utils.config import load_config
from utils.config.schemas.evaluation import EvaluationDefaultsConfig

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_PROJECT_ROOT = (
    Path.cwd().resolve()
    if any(part in ("site-packages", "dist-packages") for part in _PACKAGE_ROOT.parts)
    else _PACKAGE_ROOT
)
_DEFAULT_EVAL_CONFIG_PATH = _PACKAGE_ROOT / "config/evaluation/defaults.yaml"
_EMPTY_BINDINGS = ("", "{}", "null")


def resolve_input_duckdb_path() -> str:
    """Resolve input DuckDB path from QUANT_DATA_BINDINGS, env var, or repo relative default."""
    raw_bindings = os.environ.get("QUANT_DATA_BINDINGS", "").strip()
    if raw_bindings not in _EMPTY_BINDINGS:
        try:
            from utils.data_store import binding_contract

            bound = binding_contract().get("input_db")
        except ImportError:
            bound = json.loads(raw_bindings).get("input_db") if not raw_bindings.startswith("@sha256:") else None
        if bound:
            return str(bound)
    env_path = os.environ.get("QUANTATION_INPUT_DUCKDB_PATH", "").strip()
    if env_path:
        return str(Path(env_path).expanduser())
    return str(_PROJECT_ROOT / "data/duckdb/input.duckdb")


def _load_evaluation_defaults(
    config_path: Path | None = None,
    *,
    _raw_payload: dict | None = None,
) -> dict:
    """Load and schema-validate package defaults, then resolve workspace-relative and bound paths."""
    if _raw_payload is not None:
        EvaluationDefaultsConfig.model_validate(_raw_payload)
        config = dict(_raw_payload)
    else:
        defaults_path = Path(config_path) if config_path is not None else _DEFAULT_EVAL_CONFIG_PATH
        config = dict(load_config(defaults_path, EvaluationDefaultsConfig).raw)
    rel_paths = dict(config.pop("relative_paths"))
    config["factor_dir"] = str(_PROJECT_ROOT / rel_paths["factor_dir"])
    config["cache_dir"] = str(_PROJECT_ROOT / rel_paths["cache_dir"])
    config["duckdb_path"] = resolve_input_duckdb_path()
    config["results_duckdb_path"] = str(_PROJECT_ROOT / rel_paths["results_duckdb_path"])
    config["results_parquet_dir"] = str(_PROJECT_ROOT / rel_paths["results_parquet_dir"])
    return config


def __getattr__(name: str):
    """Lazily initialize module-level defaults so cold CLI runs read YAML once."""
    if name in {"CONFIG", "_DEFAULT_RESULTS_DUCKDB_PATH"}:
        config = _load_evaluation_defaults()
        globals()["CONFIG"] = config
        globals()["_DEFAULT_RESULTS_DUCKDB_PATH"] = config["results_duckdb_path"]
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "<run_path>":
    # runpy.run_path() returns a plain globals dict without invoking PEP 562 __getattr__.
    CONFIG = __getattr__("CONFIG")
    _DEFAULT_RESULTS_DUCKDB_PATH = __getattr__("_DEFAULT_RESULTS_DUCKDB_PATH")
