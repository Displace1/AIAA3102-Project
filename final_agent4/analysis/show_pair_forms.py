"""Which pair form did each experiment actually use?

Reads the recorded plan, so the form is what the run really requested rather
than what the registry was supposed to propose. Needed whenever two experiments
differ only in pair form: their scores are only comparable if that is the sole
difference, and checking the plan is how that gets verified instead of assumed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
print(f"{'exp':<8}{'pair_form':<14}{'encoder':<22}{'C':>6}{'word':>7}{'char':>7}"
      f"{'feat':>8}{'emb':>7}{'x':>4}{'val_f1':>9}")
for directory in sorted((run / "experiments").glob("exp_*")):
    plan_path = directory / "plan.json"
    metrics_path = directory / "metrics.json"
    if not plan_path.is_file():
        continue
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    hyperparameters = plan.get("hyperparameters") or {}
    form = hyperparameters.get("pair_form") or "-"
    encoder = (hyperparameters.get("embedding_model") or "-").split("/")[-1]
    c_value = hyperparameters.get("C")

    metrics = {}
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    total = metrics.get("feature_count")
    dimension = metrics.get("embedding_dim")
    lexical = metrics.get("lexical_blocks") or {}
    lexical_width = (lexical.get("word") or 0) + (lexical.get("char") or 0)
    embedding_width = (total - lexical_width) if total else None
    multiple = (f"{embedding_width / dimension:.0f}"
                if embedding_width and dimension else "-")
    f1 = metrics.get("f1_macro")

    print(f"{directory.name:<8}{form:<14}{encoder:<22}"
          f"{(f'{c_value:g}' if isinstance(c_value, float) else '-'):>6}"
          f"{'yes' if hyperparameters.get('concat_tfidf') else '-':>7}"
          f"{'yes' if hyperparameters.get('concat_char_tfidf') else '-':>7}"
          f"{str(total or '-'):>8}{str(embedding_width or '-'):>7}{multiple:>4}"
          f"{(f'{f1:.4f}' if isinstance(f1, float) else '-'):>9}")
