"""Injected planner lessons: modality filtering, the off switch, and compliance.

Three properties matter, and the third is a rule rather than a preference:

1. **Off by default.** An unchanged config must produce a prompt identical to
   before, or every prior result becomes non-comparable.

2. **Filtered by modality.** A tabular task must not receive lessons about
   sentence pairs. That is noise, it costs tokens, and it dilutes attention on
   the instructions that matter.

3. **No task or dataset names.** The assignment forbids selecting methods by
   task identity. Lessons therefore describe data conditions. This is enforced
   at load time, so a careless edit fails loudly instead of quietly reaching
   the model.
"""
import json
import tempfile
import unittest
from pathlib import Path

from superagent.llm.experiment_planner import LLMExperimentPlanner
from superagent.llm.planner_lessons import (
    FORBIDDEN,
    LessonLibraryError,
    format_lessons,
    lessons_block,
    lessons_for,
    load_lessons,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LIBRARY = PROJECT_ROOT / "configs" / "planner_lessons.json"


class FakeClient:
    def chat(self, **kwargs):
        return {"content": '{"action":"stop","reason":"test"}',
                "usage": {"prompt_tokens": 0, "completion_tokens": 0,
                          "total_tokens": 0},
                "cost": {"total_cost_rmb": "0.00000000"}}


def planner(use_lessons):
    return LLMExperimentPlanner(
        llm_client=FakeClient(), temperature=0.1, max_tokens=2048,
        max_response_attempts=1, use_lessons=use_lessons)


def system_message(use_lessons, modality):
    messages = planner(use_lessons)._build_messages(
        data_profile={"modality": modality},
        experiment_history=[], existing_plans=[],
        remaining_budget_rmb="20.00000000",
        next_experiment_id="exp_003",
        adapter_specs={"some_adapter": {"modality": modality,
                                        "parameters": {}}},
    )
    return messages[0]["content"]


class LibraryTest(unittest.TestCase):
    def test_library_loads(self):
        lessons = load_lessons(LIBRARY)
        self.assertGreaterEqual(len(lessons), 9)

    def test_every_lesson_has_required_fields(self):
        for lesson in load_lessons(LIBRARY):
            for field in ("id", "modalities", "title", "text"):
                self.assertTrue(lesson.get(field), f"{lesson['id']} {field}")

    def test_no_lesson_names_a_task_or_dataset(self):
        """The compliance rule, checked over the text that reaches the model."""
        for lesson in load_lessons(LIBRARY):
            haystack = f"{lesson['title']} {lesson['text']}".lower()
            for name in FORBIDDEN:
                self.assertNotIn(
                    name, haystack,
                    f"lesson {lesson['id']} leaks {name!r}")

    def test_a_leaking_library_is_rejected(self):
        """A careless edit must fail at load time, not at inference time."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(json.dumps({"lessons": [{
                "id": "X1", "modalities": ["text"],
                "title": "test", "text": "On Covertype this cost 5pp."}]}),
                encoding="utf-8")
            with self.assertRaises(LessonLibraryError) as ctx:
                load_lessons(path)
            self.assertIn("covertype", str(ctx.exception).lower())

    def test_missing_library_is_an_error(self):
        with self.assertRaises(LessonLibraryError):
            load_lessons("/nonexistent/lessons.json")

    def test_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dup.json"
            entry = {"id": "X1", "modalities": ["text"], "title": "t",
                     "text": "body"}
            path.write_text(json.dumps({"lessons": [entry, entry]}),
                            encoding="utf-8")
            with self.assertRaises(LessonLibraryError):
                load_lessons(path)


class FilteringTest(unittest.TestCase):
    def setUp(self):
        self.lessons = load_lessons(LIBRARY)

    def test_tabular_excludes_text_pair_lessons(self):
        ids = {l["id"] for l in lessons_for(self.lessons, "tabular")}
        self.assertIn("L1", ids)
        self.assertNotIn("L5", ids, "L5 is about sentence pairs")

    def test_text_pair_includes_the_pair_lesson(self):
        ids = {l["id"] for l in lessons_for(self.lessons, "text_pair")}
        self.assertIn("L5", ids)
        self.assertNotIn("L1", ids, "L1 is about tabular weighting")

    def test_universal_lessons_appear_everywhere(self):
        for modality in ("tabular", "text", "text_pair", "image"):
            ids = {l["id"] for l in lessons_for(self.lessons, modality)}
            self.assertIn("L3", ids, f"L3 should apply to {modality}")
            self.assertIn("L6", ids, f"L6 should apply to {modality}")

    def test_unknown_modality_yields_nothing(self):
        self.assertEqual(lessons_for(self.lessons, "audio"), [])

    def test_block_is_shorter_for_tabular_than_for_all(self):
        """Filtering should actually save tokens, not just reorder."""
        tabular = lessons_block("tabular", LIBRARY)
        everything = format_lessons(self.lessons)
        self.assertLess(len(tabular), len(everything))


class PromptTest(unittest.TestCase):
    def test_disabled_by_default_matches_no_lessons(self):
        text = system_message(False, "text_pair")
        self.assertNotIn("LESSONS FROM EARLIER", text)

    def test_enabled_adds_the_block(self):
        text = system_message(True, "text_pair")
        self.assertIn("LESSONS FROM EARLIER", text)
        self.assertIn("[L5]", text)

    def test_enabling_changes_the_prompt(self):
        off = system_message(False, "text")
        on = system_message(True, "text")
        self.assertNotEqual(off, on)
        self.assertTrue(on.startswith(off),
                        "lessons must be appended, not interleaved")

    def test_injected_prompt_still_names_no_dataset(self):
        for modality in ("tabular", "text", "text_pair", "image"):
            text = system_message(True, modality).lower()
            for name in FORBIDDEN:
                self.assertNotIn(name, text,
                                 f"{modality} prompt leaks {name!r}")

    def test_image_gets_the_universal_lessons_only(self):
        text = system_message(True, "image")
        self.assertIn("[L3]", text)
        self.assertNotIn("[L1]", text)
        self.assertNotIn("[L5]", text)

    def test_lessons_are_marked_as_context_not_instructions(self):
        text = system_message(True, "text")
        self.assertIn("not\ninstructions".replace("\n", " "), text
                      .replace("\n", " "))


if __name__ == "__main__":
    unittest.main()
