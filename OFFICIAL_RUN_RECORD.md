# AIAA3102 SuperAgent — Official Run Record

Recorded on: 2026-12-01 (Asia/Shanghai).

This record covers the frozen version that produced every number in the final
report. It replaces the 2026-11-19 record written for the earlier Python
implementation; that record is retained in Section 7 as history.

## 1. Frozen version

| Field | Value |
| --- | --- |
| Code fingerprint (SHA-256) | `d2e51266e78865d00f653462ee49491f33e9349cc9a2f21205470f1cf4d781b1` |
| Files covered | 64 `.py` files: `main.py`, `superagent/`, `adapters/`, `analysis/freeze_all_tasks.py` |
| Frozen at | `2026-12-01T00:50:43+0800` |
| Frozen code | `final_agent4/` |
| Run host | `cpu1-57` — Linux-5.4.0-155-generic-x86_64-with-glibc2.31, 64 CPUs |
| Python / NumPy / SciPy / scikit-learn | 3.12.16 / 2.5.5 / 1.18.1 / 1.9.1 |
| PyTorch / sentence-transformers | 2.15.0+cpu / 4.1.0 |
| Planner | DeepSeek-V4.1-Flash (LLM mode), RMB 20.00 per task |
| Thread pinning | `OMP_NUM_THREADS=8` |

The fingerprint is a SHA-256 over the relative path and content of every `.py`
file under those four paths, taken in sorted order; it covers 64 files. JSON
files (task configurations, model pricing) are not part of it.

## 2. Scope

Ten tasks were run to completion on this fingerprint: the two released course
tasks and eight proxy tasks the team selected to exercise the four input
modalities. One further task, the text-pair set MRPC, was also run on the same
fingerprint but is excluded from the report and from the totals below; Section 6
explains why.

## 3. Totals

| Quantity | Value |
| --- | --- |
| Tasks | 10 |
| Completed experiments | 88 |
| Planner calls | 84 |
| Tokens | 798,626 |
| Model cost | RMB 1.1784 |
| Loop time (sum over tasks) | 477.6 min |

Loop time is the sum of per-task loop durations; the tasks ran concurrently on a
cluster, so it is not wall-clock span. Cost is computed per call from the logged
token counts at the official standard prices of 2026-10-21 (RMB 1.00 per million
input tokens, RMB 4.00 per million output tokens, no cache discount, no
promotional credit).

## 4. Per-task results

| Task | Modality | Metric | Experiments | Stop reason | Locked | Validation | Test | Tokens | Cost (RMB) | Loop (min) |
| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Task 1 (Coupon) | Tabular | accuracy | 7 | no validation improvement | exp_004 | 0.7507 | 0.7631 | 51,599 | 0.0789 | 4.4 |
| Task 2 (Headlines) | Text pair | accuracy | 9 | no validation improvement | exp_006 | 0.7670 | 0.7432 | 27,908 | 0.0402 | 13.2 |
| `sms_spam` | Single text | macro-f1 | 6 | no validation improvement | exp_006 | 0.9704 | 0.9794 | 25,287 | 0.0364 | 5.4 |
| `ag_news` | Single text | macro-f1 | 12 | maximum experiments reached | exp_009 | 0.9294 | 0.9308 | 187,437 | 0.2717 | 78.3 |
| `20news_4class` | Single text | macro-f1 | 11 | no validation improvement | exp_008 | 0.9294 | 0.9251 | 115,651 | 0.1661 | 36.1 |
| `qqp` | Text pair | macro-f1 | 8 | no validation improvement | exp_005 | 0.6799 | 0.6985 | 28,178 | 0.0437 | 42.8 |
| `yelp_full` | Single text | macro-f1 | 7 | no validation improvement | exp_005 | 0.6351 | 0.6318 | 45,889 | 0.0699 | 127.2 |
| `credit_card` | Tabular | macro-f1 | 11 | planner requested stop | exp_008 | 0.9307 | 0.9467 | 147,896 | 0.2265 | 27.9 |
| CIFAR-10 | Image | accuracy | 7 | maximum runtime reached | exp_007 | 0.9010 | 0.9000 | 44,754 | 0.0622 | 128.7 |
| `trec6` | Single text | macro-f1 | 10 | planner requested stop | exp_010 | 0.8552 | 0.8691 | 124,027 | 0.1827 | 13.6 |

Validation and test values are on the task's own selection metric. The locked
experiment is the one selected by validation score alone; the test column was
computed after locking and never fed back.

## 5. Released tasks

### Task 1 (Coupon)

- Run ID: `llm_task1_20261201_005056_647688`
- Run type: `development_run`, planner mode `llm`
- Started / finished: `2026-12-01T00:50:52+0800` — `2026-12-01T00:55:22+0800`
- Modality detected: tabular; selection metric: `accuracy`
- Experiments completed: 7; stop reason: `no_validation_improvement`
- Locked experiment: `exp_004` (tabular_hist_gradient_boosting)
- Validation accuracy: 0.750739
- Test accuracy: 0.763106 over 2,537 rows
- Other test diagnostics: macro-F1 0.758669; ROC-AUC 0.838764; PR-AP 0.862184
- Test split used for selection: `false`; final evaluation completed: `true`
- Final model SHA-256: `60c5df0f09894e9a76f8ad383c7f4a1247ecc7fbb181d40a7a540bbd34ef08ed`
- Test predictions SHA-256: `aa5613cae56d3bfbee686ac63aaf6b737f878453a84d14646a21b7370778df38`
- Artifact verification: `passed` (every hash in `artifact_hashes.json` recomputed after transfer)

### Task 2 (Headlines)

- Run ID: `llm_task2_20261201_005057_969882`
- Run type: `development_run`, planner mode `llm`
- Started / finished: `2026-12-01T00:50:54+0800` — `2026-12-01T01:06:09+0800`
- Modality detected: text pair; selection metric: `accuracy`
- Experiments completed: 9; stop reason: `no_validation_improvement`
- Locked experiment: `exp_006` (text_pair_embedding_logistic)
- Validation accuracy: 0.767021
- Test accuracy: 0.743193 over 3,232 rows
- Other test diagnostics: macro-F1 0.742083; ROC-AUC 0.825728; PR-AP 0.819745
- Test split used for selection: `false`; final evaluation completed: `true`
- Final model SHA-256: `059f35ae8fc2b1c4a3280caa733cf25e2eb1e72a6c9d15bf3ea44febdd84ad50`
- Test predictions SHA-256: `701cbd6ffaded5676e1c0f75587bc4f93d6da9fb8651d7686ea5f5fc6ace1182`
- Artifact verification: `passed` (every hash in `artifact_hashes.json` recomputed after transfer)

## 6. Excluded run: MRPC

`mrpc` completed 6 experiments on the same fingerprint and is kept in
`_cluster_results/` for completeness. It is excluded from the report and from the
totals above: its two lexical adapters return the majority-class macro-F1 exactly
(0.4147) and the best embedding run reaches 0.5443, so the task measured its
own difficulty rather than a difference between representations. Counting it
would give 94 experiments over eleven tasks (482.9 minutes).

## 7. Superseded record

An earlier implementation (`superagent_project/`, Python 3.14.6 on Windows,
git tag `final-superagent-v1`) was frozen on 2026-11-19 and produced Task 1
0.7611 and Task 2 0.6810. Those numbers are not comparable with Section 5: the
codebase, the environment, the adapter list and the search budget all differ.
The report treats them as history and does not report them as results.

Directory summary for anyone reading the repository:

| Directory | Status |
| --- | --- |
| `final_agent4/` | **Frozen version that produced the reported results** |
| `final_agent3/`, `final_agent2/`, `final_agent/` | Earlier versions, kept for the development history in Section 3 of the report |
| `try_2/` … `try_5/`, `superagent_project/` | Earlier exploratory implementations, not reported |
| `predict_packages/` (inside `final_agent4/`) | Exported final models for the two released tasks |

## 8. Artifacts and reproduction

`final_agent4/_cluster_results/` holds the execution record of these runs:
`logs_only/runs_llm_freeze/` has, per task, the planner decisions, plans, LLM
call log with token counts, the cost ledger, per-experiment metrics and the
solution lock; `metrics/` has the lock and test payload of each task; and
`fa4_record.json` is the aggregated freeze record used to write this document.

`final_agent4/predict_packages/task1` and `.../task2` are minimal run
directories holding the exported final model, its hashes, the recorded test
predictions and the lock record, so that inference can be reproduced without
re-running the agent:

```bash
python main.py --predict-run predict_packages/task1 \
  --input-data <C_test.npy> --prediction-output-dir out_task1
```

Both packages were verified twice. Every file matched the SHA-256 recorded in
`artifact_hashes.json`. Re-running `--predict-run` on each test split in the
frozen environment reproduced `final/test_predictions.npy` element for element
(2,537 rows for Task 1, 3,232 for Task 2); scoring those predictions against the
released labels returns 0.7631 and 0.7432, the values in Section 5.
