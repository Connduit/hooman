import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from neuromorphic_ai.concept_language import HybridSubwordVocabulary
from neuromorphic_ai.baselines import (
    DenseOnlineLanguageModel,
    NGramBaseline,
    UnigramBaseline,
)
from tools.prepare_benchmark import split_lines
from tools.serious_experiment import DenseLastTokenBaseline, RunTracker, event_metrics


class SeriousExperimentTests(unittest.TestCase):
    def test_dense_baseline_reports_held_out_metrics(self) -> None:
        vocabulary = HybridSubwordVocabulary(
            "the motor is hot . the motor is safe .",
            min_word_frequency=1,
        )
        baseline = DenseLastTokenBaseline(vocabulary)
        baseline.train("the motor is hot .")
        metrics = baseline.evaluate("the motor is safe .")

        self.assertGreater(metrics["perplexity"], 0.0)
        self.assertGreaterEqual(metrics["top_k_accuracy"], metrics["token_accuracy"])

    def test_event_metrics_report_sparse_activity(self) -> None:
        vocabulary = HybridSubwordVocabulary("the motor is hot .", min_word_frequency=1)
        metrics = event_metrics("the motor is hot .", vocabulary, hidden_size=16)

        self.assertGreater(metrics["input_events"], 0)
        self.assertGreaterEqual(metrics["estimated_event_sparsity"], 0.0)
        self.assertLessEqual(metrics["estimated_event_sparsity"], 1.0)

    def test_stronger_baselines_report_language_metrics(self) -> None:
        vocabulary = HybridSubwordVocabulary(
            "the motor is hot . the motor is safe .",
            min_word_frequency=1,
        )
        for baseline in (
            UnigramBaseline(vocabulary),
            NGramBaseline(vocabulary, order=2),
            DenseOnlineLanguageModel(vocabulary, context_size=3),
        ):
            baseline.train("the motor is hot .")
            metrics = baseline.evaluate("the motor is safe .")
            self.assertIn("cross_entropy", metrics)
            self.assertGreater(metrics["perplexity"], 0.0)

    def test_corpus_split_deduplicates_and_preserves_disjoint_lines(self) -> None:
        train, validation, test = split_lines(
            "a one\nb two\nb two\nc three\nd four\ne five\n",
            seed=2,
            validation_ratio=0.2,
            test_ratio=0.2,
        )
        groups = [set(train.splitlines()), set(validation.splitlines()), set(test.splitlines())]
        self.assertEqual(sum(len(group) for group in groups), 5)
        self.assertFalse(groups[0] & groups[1])
        self.assertFalse(groups[0] & groups[2])
        self.assertFalse(groups[1] & groups[2])

    def test_run_tracker_persists_epoch_records_and_status(self) -> None:
        with TemporaryDirectory() as directory:
            tracker = RunTracker(Path(directory))
            tracker.start({"epochs_total": 2})
            tracker.update(
                phase="validation",
                epoch=1,
                progress_percent=100,
            )
            tracker.record("epoch_completed", {"epoch": 1})
            tracker.finish(True, phase="finished", epoch=2)

            status = tracker.read()
            records = (Path(directory) / "epochs.jsonl").read_text().splitlines()

        self.assertEqual(status["state"], "completed")
        self.assertEqual(status["epoch"], 2)
        self.assertGreaterEqual(len(records), 3)


if __name__ == "__main__":
    unittest.main()
