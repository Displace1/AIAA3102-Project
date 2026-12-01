# 冻结的正式任务模型（Task 1 / Task 2）

这两个目录是 `final_agent4` 冻结运行导出的最终模型，可直接用于推理，不需要重跑 Agent、不需要 API Key、不需要任何标签。

| 目录 | 任务 | 适配器 | 验证 / 测试 | 预测行数 |
|---|---|---|---|---|
| `task1/` | In-Vehicle Coupon Recommendation | `tabular_hist_gradient_boosting` | 0.7507 / **0.7631**（accuracy） | 2,537 |
| `task2/` | Headlines CTR | `text_pair_embedding_logistic` | 0.7670 / **0.7432**（accuracy） | 3,232 |

## 目录结构

每个任务目录就是一个最小运行目录，`main.py --predict-run` 可以直接读取：

```text
task1/
├── solution_lock.json      锁记录：solution_locked / test_evaluation_completed / test_used_for_selection=false
├── run_manifest.json       运行环境、依赖版本、配置指纹
└── final/
    ├── final_model.joblib  导出模型（Task 2 为 embedding 上训练的逻辑回归 + 决策阈值 0.54）
    ├── final_solution.json 选中实验、验证分数、阈值决策、测试分数
    ├── artifact_hashes.json 各产物 SHA-256
    ├── test_metrics.json   测试集指标
    ├── test_predictions.csv 测试集预测（结果文件）
    └── test_predictions.npy
```

## 用法

```bash
# 表格任务：输入是特征矩阵 .npy
python main.py --predict-run predict_packages/task1 \
  --input-data /path/to/C_test.npy \
  --prediction-output-dir /path/to/out_task1

# 文本对任务：输入是含两列文本的 CSV
python main.py --predict-run predict_packages/task2 \
  --input-data /path/to/headline_pairs.csv \
  --prediction-output-dir /path/to/out_task2
```

输出目录必须为空或不存在；成功后生成 `predictions.csv`、`predictions.npy`、`prediction_manifest.json`。加载前会校验最终模型的 SHA-256。

Task 2 需要句向量编码器 `BAAI/bge-large-en-v1.5`（约 1.3 GB）。离线机器上把 `HF_HOME` 指向已有缓存，并设置 `HF_HUB_OFFLINE=1`。

## 已验证

在产生这些模型的同一集群环境（Python 3.12.16 / scikit-learn 1.9.1）上，用上面的命令重跑各自测试集：

- Task 1：2,537 行预测，与 `final/test_predictions.npy` **逐元素完全一致**；
- Task 2：3,232 行预测，与 `final/test_predictions.npy` **逐元素完全一致**。

## 来源

| 任务 | 运行 ID |
|---|---|
| Task 1 | `llm_task1_20261201_005056_647688` |
| Task 2 | `llm_task2_20261201_005057_969882` |

完整运行目录（含每次实验的模型、计划、指标与 LLM 调用日志）留在集群 `final_agent_cluster/fa4/runs_llm_freeze/`；仓库只保留上述导出物与 `_cluster_results/` 下的记录。
