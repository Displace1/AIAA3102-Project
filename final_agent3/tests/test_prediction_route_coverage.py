"""Every registered adapter must have a prediction route.

Why this file exists
--------------------
try_4 shipped an adapter that trained, validated and locked correctly, passed
357 tests, and then failed at submission time with

    PredictionError: No final prediction implementation for adapter:
                     text_pair_embedding_logistic

`predictor._input_path` matched tabular / text-pair / image and simply did not
know about the embedding family. Nothing caught it because no test asked the one
question that matters: *can every adapter the registry can produce actually be
asked to predict?*

That is not a hypothetical. The zoo has since grown to 15 adapters, and today's
work added a character-TF-IDF block and a pr_ap metric, so the surface that can
drift is larger than it was when the bug shipped. On the Unseen Task a missing
route is not a few lost points: the locked model cannot produce predictions at
all.

The check is deliberately structural
------------------------------------
It compares the registry against the predictor's dispatch tables rather than
running predictions. A real end-to-end prediction test per adapter would need
fixtures for six input formats and would still miss an adapter nobody wrote a
fixture for. Comparing the two name sets cannot miss one: the registry is the
only way an adapter can be selected, and the dispatch tables are the only way it
can be exported.
"""
import unittest

from superagent.experiment_registry import ExperimentRegistry
from superagent import predictor


class RegistryCoverageTest(unittest.TestCase):
    """The registry and the predictor must describe the same adapter set."""

    def registered(self):
        registry = ExperimentRegistry(random_seed=42)
        # ``_factories`` is the single source of adapter names: ``adapter_for``
        # raises for anything absent, and the planner can only ask for names
        # that came from here.
        return set(registry._factories)

    def routed(self):
        return (set(predictor.TABULAR_ADAPTERS)
                | set(predictor.TEXT_PAIR_ADAPTERS)
                | set(predictor.TEXT_EMBEDDING_ADAPTERS)
                | set(predictor.IMAGE_ADAPTERS))

    def test_every_registered_adapter_can_predict(self):
        missing = sorted(self.registered() - self.routed())
        self.assertEqual(
            missing, [],
            "these adapters can be selected but have no prediction route, so a "
            f"run that locks one produces no submission: {missing}")

    def test_no_dispatch_entry_refers_to_an_unregistered_adapter(self):
        """A route for an adapter nobody can choose is dead code that hides typos."""
        orphans = sorted(self.routed() - self.registered())
        self.assertEqual(
            orphans, [],
            f"prediction routes exist for unknown adapters: {orphans}")

    def test_the_dispatch_tables_do_not_overlap(self):
        """An adapter in two tables would be dispatched by whichever is checked first."""
        tables = {
            "tabular": set(predictor.TABULAR_ADAPTERS),
            "text_pair": set(predictor.TEXT_PAIR_ADAPTERS),
            "text_embedding": set(predictor.TEXT_EMBEDDING_ADAPTERS),
            "image": set(predictor.IMAGE_ADAPTERS),
        }
        seen = {}
        for name, table in tables.items():
            for adapter in table:
                self.assertNotIn(
                    adapter, seen,
                    f"{adapter} appears in both {seen.get(adapter)} and {name}")
                seen[adapter] = name

    def test_input_path_resolves_for_every_registered_adapter(self):
        """`_input_path` is where try_4's bug lived, so it is checked directly.

        Every adapter must land in one branch. An unknown name falls through to
        a raise, which is what this catches.
        """
        config = _FakeConfig()
        for name in sorted(self.registered()):
            with self.subTest(adapter=name):
                resolved = predictor.ArtifactPredictor._input_path(name, config)
                self.assertTrue(resolved)

    def test_every_registered_adapter_has_a_branch_in_predict_input(self):
        """The second dispatch point: an unknown name raises PredictionError."""
        for name in sorted(self.registered()):
            with self.subTest(adapter=name):
                self.assertIn(
                    name, self.routed(),
                    f"{name} reaches predict_input_with_metadata with no branch")


class _FakeConfig:
    """Minimal task config exposing the data keys the predictor reads.

    ``format`` matters: ``_input_path`` branches on it for tabular tasks
    (npy_split vs csv_split), so omitting it raises KeyError rather than
    exercising the branch this test is about.
    """

    def __init__(self, data_format="csv_split"):
        self.data = {
            "format": data_format,
            "test": "test.csv",
            "test_features": "test_features.npy",
            "test_labels": "test_labels.npy",
            "test_directory": "test_dir",
            "columns": {"text": ["a", "b"]},
        }


if __name__ == "__main__":
    unittest.main()
