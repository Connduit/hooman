import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from neuromorphic_ai.core import (
    ContinualSpikingClassifier,
    EpisodicReplay,
    accuracy,
    load_sensor_csv,
    make_dataset,
)


class ContinualSpikingClassifierTests(unittest.TestCase):
    def test_model_learns_temporal_patterns(self) -> None:
        train = make_dataset(samples_per_class=20, seed=11)
        test = make_dataset(samples_per_class=10, seed=12)
        model = ContinualSpikingClassifier(12, 48, 3, seed=11)

        before = accuracy(model, test)
        for _ in range(10):
            for pattern in train:
                model.learn(pattern)
        after = accuracy(model, test)

        self.assertGreater(after, before)
        self.assertGreaterEqual(after, 0.75)

    def test_prediction_is_a_valid_class(self) -> None:
        example = make_dataset(samples_per_class=1, seed=13)[0]
        model = ContinualSpikingClassifier(12, 24, 3, seed=13)
        self.assertIn(model.predict(example.spikes), {0, 1, 2})

    def test_replay_memory_is_bounded(self) -> None:
        examples = make_dataset(samples_per_class=3, seed=14)
        replay = EpisodicReplay(capacity=4, seed=14)
        for example in examples:
            replay.add(example)
        self.assertEqual(len(replay), 4)
        self.assertLessEqual(len(replay.sample(10)), 4)

    def test_plasticity_changes_reservoir_synapses(self) -> None:
        example = make_dataset(samples_per_class=1, seed=15)[0]
        model = ContinualSpikingClassifier(
            12,
            24,
            3,
            seed=15,
            plasticity_rate=0.01,
        )
        before = [row[:] for row in model.reservoir.input_weights]
        model.learn(example)
        self.assertNotEqual(before, model.reservoir.input_weights)

    def test_replay_preserves_a_previous_task(self) -> None:
        task_a = make_dataset(
            samples_per_class=15,
            classes=4,
            labels=(0, 1),
            seed=16,
        )
        task_b = make_dataset(
            samples_per_class=15,
            classes=4,
            labels=(2, 3),
            seed=17,
        )
        test_a = make_dataset(
            samples_per_class=10,
            classes=4,
            labels=(0, 1),
            seed=18,
        )
        test_b = make_dataset(
            samples_per_class=10,
            classes=4,
            labels=(2, 3),
            seed=19,
        )
        model = ContinualSpikingClassifier(
            12,
            24,
            4,
            seed=16,
            replay_capacity=64,
            replay_per_update=6,
        )
        for pattern in task_a:
            model.learn(pattern)
        before = accuracy(model, test_a)
        for pattern in task_b:
            model.learn(pattern)

        self.assertGreaterEqual(before, 0.75)
        self.assertGreaterEqual(accuracy(model, test_a), 0.75)
        self.assertGreaterEqual(accuracy(model, test_b), 0.75)

    def test_sensor_csv_becomes_labeled_spike_sequences(self) -> None:
        csv_data = """sequence_id,label,timestamp,temperature,vibration
a,cool,0,10,0.1
a,cool,1,11,0.2
a,cool,2,12,0.1
b,hot,0,80,0.9
b,hot,1,82,0.8
b,hot,2,81,0.9
"""
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sensors.csv"
            path.write_text(csv_data, encoding="utf-8")
            patterns, labels = load_sensor_csv(path)

        self.assertEqual(len(patterns), 2)
        self.assertEqual(labels, {"cool": 0, "hot": 1})
        self.assertEqual(len(patterns[0].spikes), 3)
        self.assertEqual(len(patterns[0].spikes[0]), 2)


if __name__ == "__main__":
    unittest.main()
