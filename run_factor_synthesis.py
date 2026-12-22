"""因子合成主程序 CLI 入口与兼容门面。"""

from __future__ import annotations

import importlib
import logging
import os
import random
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any, Dict

GLOBAL_RANDOM_SEED = 42

_LAZY_EXPORTS: Dict[str, tuple[str, str]] = {
    "EvaluationEngine": ("backtest_and_analysis.evaluation", "EvaluationEngine"),
    "ForwardReturnsCalculator": ("backtest_and_analysis.forward_returns_calculator", "ForwardReturnsCalculator"),
    "ResultWriter": ("backtest_and_analysis.result_writer", "ResultWriter"),
    "MonthlyPoolResultWriter": ("backtest_and_analysis.monthly_pool_result_writer", "MonthlyPoolResultWriter"),
    "VectorBTBacktestRunner": ("factor_synthesis.vectorbt_adapter", "VectorBTBacktestRunner"),
    "core_calculate_forward_returns": ("factor_synthesis.core", "calculate_forward_returns"),
    "core_load_factor_data": ("factor_synthesis.core", "load_factor_data"),
    "_build_backtest_signature": ("factor_synthesis.orchestration.backtest_bridge", "build_backtest_signature"),
    "_merge_replay_scores_into_parent_cache": (
        "factor_synthesis.orchestration.backtest_bridge",
        "merge_replay_scores_into_parent_cache",
    ),
    "_pure_blend_fallback_factor": ("factor_synthesis.orchestration.backtest_bridge", "pure_blend_fallback_factor"),
    "_safe_float": ("factor_synthesis.orchestration.backtest_bridge", "safe_float"),
    "_build_lasso_bundle_model": ("factor_synthesis.orchestration.bundle_emitter", "build_lasso_bundle_model"),
    "_build_lasso_selection_record": ("factor_synthesis.orchestration.bundle_emitter", "build_lasso_selection_record"),
    "_build_lightgbm_bundle_payload": ("factor_synthesis.orchestration.bundle_emitter", "build_lightgbm_bundle_payload"),
    "_collect_lasso_model_artifacts": ("factor_synthesis.orchestration.bundle_emitter", "collect_lasso_model_artifacts"),
    "_collect_lightgbm_index_models": ("factor_synthesis.orchestration.bundle_emitter", "collect_lightgbm_index_models"),
    "_finite_float": ("factor_synthesis.orchestration.bundle_emitter", "finite_float"),
    "_lasso_bundle_blend_ratio": ("factor_synthesis.orchestration.bundle_emitter", "lasso_bundle_blend_ratio"),
    "_materialize_parent_baseline_contract": (
        "factor_synthesis.orchestration.bundle_emitter",
        "materialize_parent_baseline_contract",
    ),
    "_LAZY_PIPELINE_IMPORTS": ("factor_synthesis.orchestration.synthesizer", "_LAZY_PIPELINE_IMPORTS"),
    "MONTHLY_WRITER_AVAILABLE": ("factor_synthesis.orchestration.synthesizer", "MONTHLY_WRITER_AVAILABLE"),
    "_BaseFactorSynthesizer": ("factor_synthesis.orchestration.synthesizer", "FactorSynthesizer"),
    "_bounded_prediction_window": ("factor_synthesis.orchestration.synthesizer", "_bounded_prediction_window"),
    "_build_algorithm_model_evidence": ("factor_synthesis.orchestration.synthesizer", "_build_algorithm_model_evidence"),
    "_lasso_outer_fold_diagnostics": ("factor_synthesis.orchestration.synthesizer", "_lasso_outer_fold_diagnostics"),
    "_lightgbm_synthesis_diagnostics": ("factor_synthesis.orchestration.synthesizer", "_lightgbm_synthesis_diagnostics"),
    "_max_or_none": ("factor_synthesis.orchestration.synthesizer", "_max_or_none"),
    "_mean_or_none": ("factor_synthesis.orchestration.synthesizer", "_mean_or_none"),
    "_model_attributions": ("factor_synthesis.orchestration.synthesizer", "_model_attributions"),
    "_number_summary": ("factor_synthesis.orchestration.synthesizer", "_number_summary"),
    "_resolve_orchestration_pipeline_symbol": ("factor_synthesis.orchestration.synthesizer", "_resolve_pipeline_symbol"),
    "_sha256_file": ("factor_synthesis.orchestration.synthesizer", "_sha256_file"),
    "_write_algorithm_model_evidence": ("factor_synthesis.orchestration.synthesizer", "_write_algorithm_model_evidence"),
    "validate_regime_placeholders": ("factor_synthesis.orchestration.synthesizer", "validate_regime_placeholders"),
    "connect_read_only_with_retry": ("utils.duckdb_results_writer", "connect_read_only_with_retry"),
}

_PIPELINE_EXPORT_NAMES: tuple[str, ...] = (
    "run_lasso_synthesis",
    "run_lightgbm_synthesis",
    "run_pca_synthesis",
    "run_size_conditional_synthesis",
    "run_weighted_sum_synthesis",
    "write_size_conditional_diagnostics",
    "InsufficientSurvivingFactorsError",
    "load_or_build_size_conditional_snapshot",
    "prepare_size_conditional_panel",
    "size_conditional_snapshot_identity",
)


def _configure_cli_runtime() -> None:
    """Initialize CLI-only process state (hash seed, RNG seeds, sys.path, warning filters)."""
    import numpy as np

    # [FIX] 固定 PYTHONHASHSEED 以确保 set/dict 迭代顺序可重复
    if os.environ.get("PYTHONHASHSEED") is None:
        os.environ["PYTHONHASHSEED"] = "0"

    # [FIX] 固定全局随机种子以确保可重复性
    random.seed(GLOBAL_RANDOM_SEED)
    np.random.seed(GLOBAL_RANDOM_SEED)

    repo_root = os.path.dirname(os.path.abspath(__file__))
    if repo_root not in sys.path:
        sys.path.append(repo_root)
    warnings.filterwarnings("ignore")


def _build_factor_synthesizer_class() -> type:
    """Create the root facade subclass lazily so cold imports stay side-effect free."""
    from factor_synthesis.orchestration.synthesizer import (
        FactorSynthesizer as _BaseFactorSynthesizer,
    )

    class FactorSynthesizer(_BaseFactorSynthesizer):
        """因子合成器主类（保留根目录模块级 monkeypatch 兼容钩子）。"""

        def _repo_root(self) -> Path:
            return Path(__file__).resolve().parent

        def _runtime_dep(self, name: str, default: Any) -> Any:
            return globals().get(name, default)

    FactorSynthesizer.__qualname__ = "FactorSynthesizer"
    return FactorSynthesizer


def _resolve_pipeline_symbol(name: str) -> Any:
    """Resolve a lazily imported pipeline symbol while honoring module monkeypatches."""
    if name in globals():
        return globals()[name]
    resolver = getattr(sys.modules[__name__], "_resolve_orchestration_pipeline_symbol")
    return resolver(name)


def __getattr__(name: str) -> Any:
    if name == "FactorSynthesizer":
        value = _build_factor_synthesizer_class()
        globals()[name] = value
        return value
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        if name == "MonthlyPoolResultWriter":
            try:
                value = getattr(importlib.import_module(module_name), attr_name)
            except ImportError:  # pragma: no cover - optional writer dependency
                value = None
        else:
            value = getattr(importlib.import_module(module_name), attr_name)
        globals()[name] = value
        return value
    if name in _PIPELINE_EXPORT_NAMES:
        return _resolve_pipeline_symbol(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | {"FactorSynthesizer"} | set(_LAZY_EXPORTS) | set(_PIPELINE_EXPORT_NAMES))


def main():
    """主函数 - 内存模式因子合成和分析"""
    # Resolve FactorSynthesizer before _configure_cli_runtime() so transitive
    # scientific-stack imports cannot overwrite CLI warning filters or sys.path.
    getattr(sys.modules[__name__], "FactorSynthesizer")
    _configure_cli_runtime()
    import argparse

    parser = argparse.ArgumentParser(description="因子合成系统")
    parser.add_argument(
        "--config",
        type=str,
        default="./config/synthesis/presets/lasso.yaml",
        help="配置文件路径（支持 .yaml/.yml 与 legacy/runtime .json）",
    )
    parser.add_argument(
        "--return-series-output-dir",
        type=str,
        default="",
        help="可选：输出每个 VectorBT candidate 的逐期收益 CSV+metadata",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default="",
        help="可选：写入收益序列 metadata 的 harness run id",
    )
    parser.add_argument(
        "--slot-config",
        type=str,
        default="",
        help="可选：MarketSlot SlotConfig YAML/JSON 路径或 jq_ashare_local",
    )
    parser.add_argument(
        "--slot-id",
        type=str,
        default="",
        help="可选：显式校验的 MarketSlot slot_id",
    )
    parser.add_argument(
        "--factor-values-store",
        type=str,
        default="",
        help="可选：方案 B MarketFactorValueStore 根目录",
    )
    parser.add_argument(
        "--frequency",
        type=str,
        default="",
        help="可选：合成与回测频率 (如 1d, 5min, 1h)",
    )
    parser.add_argument("--market-db", help="Database ID in QUANT_DATA_BINDINGS.market_dbs")
    parser.add_argument("--result-out", default="")
    parser.add_argument("--execution-id", default="")
    parser.add_argument(
        "--emit-target-positions",
        action="store_true",
        help="可选：为期货回测额外写出具体合约级目标权重 Parquet",
    )
    args = parser.parse_args()
    if not Path(args.config).is_file():
        parser.error(f"配置文件不存在: {args.config}；请显式传入 --config <path>")
    from utils.output_paths import execution_directory, process_output_environment

    directory = Path(args.result_out).resolve().parent if args.result_out else execution_directory()
    if not args.result_out:
        args.result_out = str(directory / "result.json")
    if not args.execution_id:
        args.execution_id = directory.name
    if not args.run_id:
        args.run_id = args.execution_id
    return_series_dir = args.return_series_output_dir or str(directory / "returns")
    from utils.config.schemas.synthesis import SynthesisPresetConfig, load_synthesis_config_dict

    cfg_path = Path(args.config).resolve()
    repo_cfg_root = (Path(__file__).resolve().parent / "config").resolve()
    cfg_root = repo_cfg_root if cfg_path.is_relative_to(repo_cfg_root) else None
    raw_config = load_synthesis_config_dict(cfg_path, config_root=cfg_root, schema=SynthesisPresetConfig)
    market_db = args.market_db if args.market_db is not None else raw_config.get("market_db")
    if market_db is not None:
        from utils.market_db.research import check_synthesis_market_outputs, resolve_research_market_db

        try:
            check_synthesis_market_outputs(
                resolve_research_market_db(market_db),
                raw_config,
                directory,
                return_series_dir,
                files=(args.result_out,),
            )
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            parser.error(str(exc))
    with process_output_environment(directory):
        config_path = args.config

        print("=" * 60)
        print("因子合成系统启动 (内存模式)")
        print("=" * 60)
        print("\n🚀 开始因子合成和alphalens分析...")
        from utils.contracts.execution_result import execution_result

        with execution_result(
            args.result_out,
            command="factor-synthesis",
            run_id=args.run_id,
            execution_id=args.execution_id,
            config_path=config_path,
        ) as result:
            synth_kwargs: Dict[str, Any] = {
                "return_series_output_dir": return_series_dir,
                "run_id": args.run_id,
            }
            if market_db is not None:
                synth_kwargs["market_db"] = market_db
            if args.slot_config:
                synth_kwargs["slot_config"] = args.slot_config
            if args.slot_id:
                synth_kwargs["slot_id"] = args.slot_id
            if args.factor_values_store:
                synth_kwargs["factor_values_store"] = args.factor_values_store
            if args.frequency:
                synth_kwargs["frequency"] = args.frequency
            if args.emit_target_positions:
                synth_kwargs["emit_target_positions"] = True
            synthesizer_cls = getattr(sys.modules[__name__], "FactorSynthesizer")
            synthesizer = synthesizer_cls(config_path, **synth_kwargs)
            synthesizer._execution_artifacts = result["artifacts"]
            synthesizer.run_synthesis(execution=result["execution"], metrics=result["metrics"])

        print("\n" + "=" * 60)
        print("✅ 因子合成和分析任务完成")
        print("💾 IC/IR/分层收益结果已保存到数据库")
        print("🔍 合成因子未保存，仅保留分析结果")
        print("=" * 60)


if __name__ == "__main__":
    main()
