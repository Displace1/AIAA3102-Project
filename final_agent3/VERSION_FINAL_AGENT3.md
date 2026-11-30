# final_agent3：可由 planner 选择配对形式的版本

代码指纹 `e7a0963faa9dfffc7d9d6c7eb70fed1e082ba3e07fabeae8b320b710adb14bbc`（63 个源文件，覆盖 `main.py` / `superagent/` / `adapters/` / `configs/`）。

## 与前一版的区别

仓库里现在有三个版本，区别只在两文本任务的配对形式：

| 目录 | `PAIR_FORMS` | 默认形式 | 说明 |
|---|---|---|---|
| `final_agent` | `("diff",)` | `[A−B]` | 早期版本，只有差值 |
| `final_agent2` | `("a_and_diff", "diff")` | `[A, A−B]` | 加入 A，但确定性基线里没有对照 |
| **`final_agent3`** | `("a_and_diff", "diff")` | `[A, A−B]` | **两种形式成对出现在基线列表，planner 可按任务选择** |

`final_agent3` 相对 `final_agent2` 的关键改动不是「支持两种形式」（那版已经支持），而是**让两种形式在同等条件下都被测到**：

- `exp_005` 用 `a_and_diff`（bge-large，C=0.5，char 块）
- `exp_006` 用 `diff`（**其余超参完全相同**）
- `initial_deterministic_experiments` 对文本对任务从 2 提到 6，因此这两个对照必定会跑

在此之前，`exp_006` 虽然存在于列表里，但只有前 2 个基线会自动执行，其余靠 planner 提议——而历史所有运行里 planner 从未提议过 `diff` 对照。

## 为什么两种形式都要留

实测三个任务，两种形式的最优选择依赖任务本身：

| 任务 | `[A−B]` macro_f1 | `[A, A−B]` macro_f1 | 优势方 | 差值 |
|---|---:|---:|---|---:|
| **qqp**（问句对，判断是否重复） | 0.4227 | **0.6799** | `a_and_diff` | **+25.72pp** |
| **task2**（标题对，判断哪个更吸引点击） | **0.7666** | 0.7602 | `diff` | +0.64pp |

两组都是同批次、同编码器、同 C、同词法块的直接对照，只有 `pair_form` 不同。

qqp 上差 25.72pp，task2 上差 0.64pp（噪声内）。**不存在全局最优形式**：固定用 `diff` 会让 qqp 损失 25.72pp，固定用 `a_and_diff` 会让 task2 损失 0.64pp。让 planner 按任务选择是唯一兼顾两者的做法。

机理上说得通：差值只编码「两个文本差多少」，丢掉了「各自在说什么」。判断「是否同义/是否重复」需要后一种信息；判断「哪个更好」只需要前者。

## 本版本的实测结果

`task2` 是用本版本指纹（`e7a0963f`）跑的：

| 任务 | test | 95% CI | 实验数 | 停止原因 |
|---|---:|---|---:|---|
| task2 | **0.74319** | [0.7278, 0.7580] | 9 | 验证无提升 |

9 个实验中包含 `exp_005`（`a_and_diff`，验证 0.7602）与 `exp_006`（`diff`，验证 0.7666）的对照，最终选中 exp_006。

`qqp` 的对照结果是 planner 自行提议的（当时指纹 `9f8da977`，尚未含确定性 exp_006），结论有效但代码版本与本版不同：

| 任务 | test | 实验数 |
|---|---:|---:|
| qqp | **0.72347** | 8 |

## 尚未完成

**本版本没有在集群上完整跑过全部 10 个任务。** 现有 10 个任务的记录跨越 4 个代码指纹：

| 指纹 | 任务 | 说明 |
|---|---|---|
| `3e6a9c17` | 20news_4class, ag_news, cifar10, credit_card, sms_spam, task1 | 第一轮：只有 `[A−B]`，40 分钟上限 |
| `7efebf09` | yelp_full | 150 分钟预算版 |
| `9f8da977` | mrpc, qqp | 有 `a_and_diff`，但基线无 `diff` 对照 |
| **`e7a0963f`** | **task2** | **本版本** |

因此不能把十个结果当作同一个 agent 的成绩并列。若报告需要单一版本的完整结果，需用本版本重跑全部任务（约 6 小时集群时间，LLM 成本约 ¥1）。

## 验证

```
python -m unittest discover -s tests -q
# Ran 572 tests ... OK (skipped=1)

python -m analysis.validate_pair_baselines
# every text-pair task runs both pair forms under equal conditions
```

`validate_pair_baselines` 检查每个文本对任务的基线窗口里确实同时出现两种形式，且 `max_experiments` 给 planner 留了探索空间。
