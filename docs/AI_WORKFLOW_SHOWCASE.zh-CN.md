# 合成 Bar 上的 AI 因子研究工作流

[English](AI_WORKFLOW_SHOWCASE.md) · 简体中文

Agent 针对一个虚构市场状态提出两个候选传感器。每个传感器观测到同一状态的不同含噪测量值。生成器利用该状态产生**下一根** Bar 的收益。传感器与收益样本对服从总体相关系数约 0.35 的高斯分布，对应两个传感器校验所声明的正向效应场景。Agent 还在同一 Bar 网格上登记了一个常收益对照组、一个常信号对照组，以及一个仅含 8 个有效因子观测值的稀疏对照组。无需任何真实市场数据或账号。

## 复现实验

在源码检出目录中，先通过 `python3 -m pip install '.[viz]'` 安装演示依赖，并在已激活该环境的可写目录中运行：

```bash
python3 -m examples.ai_workflow_showcase > showcase.json
```

该[脚本](../examples/ai_workflow_showcase.py)会将本次新建的证据目录打印到 stderr，并保存预登记记录、CSV 输入、配置文件、预检响应、评测 JSON 与 stderr、带哈希的产物以及回读与看板计划。每一步操作均通过公开 CLI 入口执行。

1. 在运行 CLI 之前先冻结研究假设、候选族、1-Bar 预测期、训练与 OOS 起止时间戳、交易成本以及描述性训练筛选条件。玩具回测的入选资格要求至少 512 对有效训练样本、Spearman IC 不低于 0.20 且置信区间达到 `calibrated_pass`。
2. 先运行 `time-series-analysis --dry-run` 进行预检，再用相同配置开启诊断运行评测。从训练切分读取缺失 IC 原因与区间可用性，验证每个候选账本均使用已登记的训练切分，并将记录的试验导入同一 Holm 多重检验族。脚本还会预检一个将 OOS 置于训练结束前的配置，以展示结构化 CLI 报错。
3. 将两个入选信号等权合成，并通过 `time-series-analysis --results-db` 运行合成结果使其写入 DuckDB。在合成 OOS 切片中，利用合成信号符号以固定双边 2 bps 成本交易每段非重叠的 1-Bar 开盘到收盘收益标签。该步使用评测器真实标签时间戳，属于玩具级交易模拟。
4. 针对同一 DuckDB 运行 `read-bar-evaluations --factor-name equal_weight` 与 `dashboard --dry-run`，并在两步操作前后对比数据库字节校验以验证只读性。

有关校准与试验完整性的解读参见[统计门禁说明](../skills/factor-research/references/statistical_gates.md)。由于单标的时间序列评测采用 Moving-Block Bootstrap v2 生成经校准的置信区间（`calibration_status`），并不计算原始频率学 `p_value`，因此 `trial_family` 中出现 `p_value: null`（以及由此产生的 `missing_p_value_candidates`、`selection_complete: false` 和 `best: null`）属于**预期契约**而非报错。若需查看非空原始 Adaptive HAC p 值及 Holm 多重检验校正，可运行 [French 快速上手 Notebook](../examples/french_quickstart.ipynb) 中的 Kenneth French 49 行业截面基准（详见[公开数据市场库](PUBLIC_MARKET_DATABASES.md)）。

## 实测输出记录

以下节选自 Python 3.12 环境的一次实跑输出。短样本对照具有有限 IC，但未落入已登记的校准域内。

```json
{
  "precondition": {
    "ok": false,
    "exit_code": 2,
    "error": {"code": "time_series_precondition_failed", "message": "Expected train_end < oos_start"}
  },
  "candidates": {
    "sensor_a": {"eligible_for_toy_backtest": true, "sample_count": 512, "spearman_ic": 0.3464501901157002, "calibration_status": "calibrated_pass"},
    "sensor_b": {"eligible_for_toy_backtest": true, "sample_count": 512, "spearman_ic": 0.35383237274121376, "calibration_status": "calibrated_pass"},
    "constant_return_control": {"eligible_for_toy_backtest": false, "spearman_ic": null, "reason": "constant_return", "calibration_status": "uncalibrated"},
    "constant_signal_control": {"eligible_for_toy_backtest": false, "spearman_ic": null, "reason": "constant_factor", "calibration_status": "uncalibrated"},
    "short_sample": {"eligible_for_toy_backtest": false, "sample_count": 8, "spearman_ic": -0.07142857142857142, "calibration_status": "uncalibrated"}
  },
  "trial_family": {
    "method": "holm",
    "attempt_count": 5,
    "pending_candidates": [],
    "missing_p_value_candidates": [
      ["sensor_a", 1], ["sensor_b", 1], ["constant_return_control", 1],
      ["constant_signal_control", 1], ["short_sample", 1]
    ],
    "selection_complete": false,
    "best": null
  },
  "synthesis": {"factors": ["sensor_a", "sensor_b"], "results_db_status": "inserted"},
  "toy_backtest": {"oos_trades": 532},
  "read_back": {"run_count": 1, "dashboard_read_only": true}
}
```
