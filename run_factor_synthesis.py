"""因子合成主程序 CLI 入口与兼容门面。"""

from __future__ import annotations

import logging
import os
import random
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any, Dict

# [FIX] 固定 PYTHONHASHSEED 以确保 set/dict 迭代顺序可重复
# 必须在 import numpy/pandas 之前设置
if os.environ.get("PYTHONHASHSEED") is None:
    os.environ["PYTHONHASHSEED"] = "0"

import numpy as np

# [FIX] 固定全局随机种子以确保可重复性
GLOBAL_RANDOM_SEED = 42
random.seed(GLOBAL_RANDOM_SEED)
np.random.seed(GLOBAL_RANDOM_SEED)

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

from backtest_and_analysis.alphalens_runner import AlphalensRunner
from backtest_and_analysis.result_writer import ResultWriter
from factor_synthesis.core import (
    calculate_forward_returns as core_calculate_forward_returns,
    load_factor_data as core_load_factor_data,
)
from factor_synthesis.orchestration.backtest_bridge import (
    build_backtest_signature as _build_backtest_signature,
    merge_replay_scores_into_parent_cache as _merge_replay_scores_into_parent_cache,
    pure_blend_fallback_factor as _pure_blend_fallback_factor,
    safe_float as _safe_float,
)
from factor_synthesis.orchestration.bundle_emitter import (
    build_lasso_bundle_model as _build_lasso_bundle_model,
    build_lasso_selection_record as _build_lasso_selection_record,
    build_lightgbm_bundle_payload as _build_lightgbm_bundle_payload,
    collect_lasso_model_artifacts as _collect_lasso_model_artifacts,
    collect_lightgbm_index_models as _collect_lightgbm_index_models,
    finite_float as _finite_float,
    lasso_bundle_blend_ratio as _lasso_bundle_blend_ratio,
    materialize_parent_baseline_contract as _materialize_parent_baseline_contract,
)
from factor_synthesis.orchestration.synthesizer import (
    _LAZY_PIPELINE_IMPORTS,
    MONTHLY_WRITER_AVAILABLE,
    FactorSynthesizer as _BaseFactorSynthesizer,
    _bounded_prediction_window,
    _build_algorithm_model_evidence,
    _lasso_outer_fold_diagnostics,
    _lightgbm_synthesis_diagnostics,
    _max_or_none,
    _mean_or_none,
    _model_attributions,
    _number_summary,
    _resolve_pipeline_symbol as _resolve_orchestration_pipeline_symbol,
    _sha256_file,
    _write_algorithm_model_evidence,
    validate_regime_placeholders,
)
from factor_synthesis.vectorbt_adapter import VectorBTBacktestRunner
from utils.duckdb_results_writer import connect_read_only_with_retry

try:
    from backtest_and_analysis.monthly_pool_result_writer import MonthlyPoolResultWriter
except ImportError:  # pragma: no cover - optional writer dependency
    MonthlyPoolResultWriter = None  # type: ignore[assignment]


def _resolve_pipeline_symbol(name: str) -> Any:
    """Resolve a lazily imported pipeline symbol while honoring module monkeypatches."""
    if name in globals():
        return globals()[name]
    return _resolve_orchestration_pipeline_symbol(name)


def __getattr__(name: str) -> Any:
    if name in _LAZY_PIPELINE_IMPORTS:
        return _resolve_pipeline_symbol(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_PIPELINE_IMPORTS))


class FactorSynthesizer(_BaseFactorSynthesizer):
    """因子合成器主类（保留根目录模块级 monkeypatch 兼容钩子）。"""

    def _repo_root(self) -> Path:
        return Path(__file__).resolve().parent

    def _runtime_dep(self, name: str, default: Any) -> Any:
        return globals().get(name, default)


def main():
    """主函数 - 内存模式因子合成和分析"""
    import argparse

    parser = argparse.ArgumentParser(description="因子合成系统")
    parser.add_argument(
        "--config",
        type=str,
        default="./config/factor_synthesis_config.json",
        help="配置文件路径",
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
    args = parser.parse_args()
    from utils.output_paths import execution_directory, process_output_environment

    directory = Path(args.result_out).resolve().parent if args.result_out else execution_directory()
    if not args.result_out:
        args.result_out = str(directory / "result.json")
    if not args.execution_id:
        args.execution_id = directory.name
    if not args.run_id:
        args.run_id = args.execution_id
    return_series_dir = args.return_series_output_dir or str(directory / "returns")
    from tools.agent_harness._json_io import _safe_read_json

    raw_config = _safe_read_json(Path(args.config))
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
        if not os.path.exists(config_path):
            parser.error(f"配置文件不存在: {config_path}")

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
            synthesizer = FactorSynthesizer(config_path, **synth_kwargs)
            synthesizer._execution_artifacts = result["artifacts"]
            synthesizer.run_synthesis(execution=result["execution"], metrics=result["metrics"])

        print("\n" + "=" * 60)
        print("✅ 因子合成和分析任务完成")
        print("💾 IC/IR/分层收益结果已保存到数据库")
        print("🔍 合成因子未保存，仅保留分析结果")
        print("=" * 60)


if __name__ == "__main__":
    main()
