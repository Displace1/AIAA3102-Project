"""Inject measured cross-task lessons into the planner prompt, filtered by modality.

Why filter instead of dumping everything
----------------------------------------
Each lesson only means something for the modality it was measured on. Telling a
tabular task that "subtracting bag-of-words vectors fails on long sentence pairs"
is pure noise that costs tokens and dilutes attention. Filtering keeps the added
prompt around 250 tokens instead of 500.

Why a separate module
---------------------
Two reasons. First, the planner stays readable. Second, the lessons can be
switched off per run, which is what makes an A/B comparison possible: the same
code path produces both arms, so any difference is attributable to the lessons
rather than to a refactor.

Design constraint carried over from try_4
-----------------------------------------
The lessons must never name a dataset or a task. Selection by task identity is
prohibited, so every lesson is phrased as a condition on the data profile. The
loader validates that: a lesson containing a forbidden name raises at load time
rather than silently reaching the model.
"""
from __future__ import annotations

import json
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "configs" / "planner_lessons.json"

# Names that would amount to choosing a method by task identity. Checked against
# every lesson's text.
FORBIDDEN = (
    "task1", "task 1", "task2", "task 2", "coupon", "headline",
    "covertype", "kdd", "newsgroup", "fashion", "bank marketing",
    "breast cancer", "credit card", "mrpc", "qqp", "yelp", "sms",
    "wine", "cifar",
)


class LessonLibraryError(ValueError):
    pass


def load_lessons(path=None):
    """Read and validate the lesson library.

    Validation is deliberately strict: an unnoticed dataset name in the prompt
    would be a compliance problem, and a silent one at that.
    """
    source = Path(path) if path is not None else DEFAULT_PATH
    if not source.is_file():
        raise LessonLibraryError(f"lesson library not found: {source}")
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
    except ValueError as error:
        raise LessonLibraryError(f"lesson library is not valid JSON: {error}")

    lessons = document.get("lessons")
    if not isinstance(lessons, list) or not lessons:
        raise LessonLibraryError("lesson library has no lessons")

    seen = set()
    for lesson in lessons:
        for field in ("id", "modalities", "title", "text"):
            if not lesson.get(field):
                raise LessonLibraryError(
                    f"lesson {lesson.get('id', '?')} is missing {field}")
        if lesson["id"] in seen:
            raise LessonLibraryError(f"duplicate lesson id: {lesson['id']}")
        seen.add(lesson["id"])
        # The title and text are what reach the model; evidence is for humans.
        haystack = f"{lesson['title']} {lesson['text']}".lower()
        for name in FORBIDDEN:
            if name in haystack:
                raise LessonLibraryError(
                    f"lesson {lesson['id']} names {name!r}; lessons must "
                    f"describe data conditions, not tasks")
    return lessons


def lessons_for(lessons, modality):
    """Lessons that apply to this modality, preserving library order."""
    if not modality:
        return []
    return [lesson for lesson in lessons if modality in lesson["modalities"]]


def format_lessons(selected):
    """Render the selected lessons as prompt text.

    Numbered and titled so the model can refer to them in its reason field,
    which makes the reasoning auditable after the run.
    """
    if not selected:
        return ""
    lines = ["LESSONS FROM EARLIER MEASUREMENTS ON UNRELATED DATA:"]
    for lesson in selected:
        lines.append(f"- [{lesson['id']}] {lesson['text']}")
    lines.append(
        "These describe how methods behaved elsewhere. They are context, not "
        "instructions: the current data may differ, so state in your reason "
        "which consideration drove the choice.")
    return "\n".join(lines)


def lessons_block(modality, path=None):
    """Convenience: load, filter, render. Returns "" when nothing applies."""
    return format_lessons(lessons_for(load_lessons(path), modality))
