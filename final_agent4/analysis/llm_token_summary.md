# LLM planner freeze: per-task token usage

Model: `DeepSeek-V4.1-Flash`, planner mode: **llm**

Code fingerprint: `3e6a9c17d96de8220e5be54c24932a983e3a5674f9f242e8eb7f4ddefb4a82e0`  
Frozen at: 2026-11-30T17:15:37+0800  
Host: cpu1-31

## Per task

| 任务 | test | 95% CI | 实验数 | LLM 调用 | 输入 token | 输出 token | 总 token | 费用 (¥) | 结束原因 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| 20news_4class | 0.9249 | [0.8983, 0.9451] | 6 | 5 | 28,511 | 4,895 | 33,406 | 0.0481 | maximum_runtime_reached |
| ag_news | 0.9178 | [0.9138, 0.9216] | 3 | 1 | 4,076 | 500 | 4,576 | 0.0061 | maximum_runtime_reached |
| cifar10 | 0.8820 | [0.8605, 0.9005] | 8 | 8 | 68,997 | 10,151 | 79,148 | 0.1096 | maximum_experiments_reached |
| credit_card | 0.9996 | [0.9994, 0.9998] | 8 | 9 | 58,529 | 11,426 | 69,955 | 0.1042 | maximum_experiments_reached |
| mrpc | 0.6691 | [0.6287, 0.7071] | 8 | 9 | 59,244 | 14,666 | 73,910 | 0.1179 | maximum_experiments_reached |
| qqp | 0.5768 | [0.5656, 0.5879] | 7 | 8 | 48,217 | 15,281 | 63,498 | 0.1093 | maximum_runtime_reached |
| sms_spam | 0.9904 | [0.9812, 0.9951] | 6 | 4 | 21,493 | 4,068 | 25,561 | 0.0378 | no_validation_improvement |
| task1 | 0.7631 | [0.7462, 0.7792] | 7 | 6 | 35,896 | 7,837 | 43,733 | 0.0672 | no_validation_improvement |
| task2 | 0.7444 | [0.7291, 0.7592] | 8 | 9 | 61,121 | 15,236 | 76,357 | 0.1221 | maximum_experiments_reached |
| yelp_full | 0.5674 | [0.5529, 0.5818] | 3 | 1 | 4,131 | 345 | 4,476 | 0.0055 | maximum_runtime_reached |
| **合计** | | | | **60** | **390,215** | **84,405** | **474,620** | **0.7278** | |

完成 10/10 个任务。
总花费 ¥0.7278；若每个任务都顶到上限，总预算为 ¥200.00。实际用量是上限的 0.36%。

## 这份表不能和什么比较

`freeze_record_cluster.json` 是**确定性 planner** 的结果，token 恒为 0。两者回答的是不同问题：那份衡量固定基线列表能达到什么，这份衡量 planner 如何探索及其成本。把两组数字并排或取平均都是错的。