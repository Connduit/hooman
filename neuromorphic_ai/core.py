"""A dependency-free spiking continual-learning prototype.

This is intentionally small and inspectable.  The hidden recurrent reservoir is
the stable part of the model; the readout is the plastic part that learns online.
It can run with the Python standard library only.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


Vector = list[float]
SequenceOfSpikes = list[list[float]]


def dot(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def softmax(values: Sequence[float]) -> Vector:
    maximum = max(values)
    exponentials = [math.exp(value - maximum) for value in values]
    total = sum(exponentials)
    return [value / total for value in exponentials]


@dataclass(frozen=True)
class Pattern:
    spikes: SequenceOfSpikes
    label: int


def make_pattern(
    label: int,
    *,
    classes: int = 3,
    time_steps: int = 24,
    input_size: int = 12,
    noise: float = 0.02,
    rng: random.Random,
) -> Pattern:
    """Create a temporal spike pattern with class-specific timing.

    Each class has a preferred input channel and a different firing phase.
    The task is deliberately small so that continual learning is easy to
    observe without external datasets or packages.
    """

    preferred_channel = (label * 3) % input_size
    phase = 2 + label * 5
    spikes: SequenceOfSpikes = []

    for time in range(time_steps):
        frame = [0.0] * input_size
        if (time - phase) % 6 == 0:
            frame[preferred_channel] = 1.0
            frame[(preferred_channel + 1) % input_size] = 1.0
        for channel in range(input_size):
            if rng.random() < noise:
                frame[channel] = 1.0 - frame[channel]
        spikes.append(frame)

    return Pattern(spikes=spikes, label=label)


def make_dataset(
    *,
    samples_per_class: int,
    classes: int = 3,
    seed: int = 7,
    labels: Sequence[int] | None = None,
) -> list[Pattern]:
    rng = random.Random(seed)
    selected_labels = list(range(classes)) if labels is None else list(labels)
    dataset = [
        make_pattern(label, classes=classes, rng=rng)
        for label in selected_labels
        for _ in range(samples_per_class)
    ]
    rng.shuffle(dataset)
    return dataset


def load_sensor_csv(
    path: str | Path,
    *,
    label_column: str = "label",
    sequence_column: str = "sequence_id",
) -> tuple[list[Pattern], dict[str, int]]:
    """Load labeled temporal sensor sequences from a CSV file.

    Expected format:

    ``sequence_id,label,temperature,vibration``

    Each row is one timestep. Rows with the same sequence id form one example.
    All columns except the sequence id, label, and optional timestamp must be
    numeric sensor features. Values are converted to deterministic rate-coded
    spikes so the same sensor sequence always produces the same spikes.
    """

    with Path(path).open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if not reader.fieldnames:
            raise ValueError("CSV file must have a header row")
        required = {label_column, sequence_column}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
        feature_columns = [
            column
            for column in reader.fieldnames
            if column not in {label_column, sequence_column, "timestamp"}
        ]
        if not feature_columns:
            raise ValueError("CSV must contain at least one sensor feature column")

        grouped: dict[str, list[tuple[str, list[float]]]] = {}
        for row_number, row in enumerate(reader, start=2):
            sequence_id = row[sequence_column]
            label = row[label_column]
            try:
                values = [float(row[column]) for column in feature_columns]
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Non-numeric sensor value on CSV row {row_number}"
                ) from error
            grouped.setdefault(sequence_id, []).append((label, values))

    if not grouped:
        raise ValueError("CSV contains no sensor rows")

    minimums = [
        min(values[index] for rows in grouped.values() for _, values in rows)
        for index in range(len(feature_columns))
    ]
    maximums = [
        max(values[index] for rows in grouped.values() for _, values in rows)
        for index in range(len(feature_columns))
    ]
    labels = sorted({label for rows in grouped.values() for label, _ in rows})
    label_map = {label: index for index, label in enumerate(labels)}
    patterns: list[Pattern] = []

    for rows in grouped.values():
        sequence_label = rows[0][0]
        if any(label != sequence_label for label, _ in rows):
            raise ValueError("Every sequence must have exactly one label")
        encoded: SequenceOfSpikes = []
        for time, (_, values) in enumerate(rows):
            frame = []
            for feature, value in enumerate(values):
                span = maximums[feature] - minimums[feature]
                normalized = 0.5 if span == 0 else (
                    (value - minimums[feature]) / span
                )
                phase = ((time * 7 + feature * 3) % 10) / 10.0
                frame.append(1.0 if normalized > phase else 0.0)
            encoded.append(frame)
        patterns.append(Pattern(spikes=encoded, label=label_map[sequence_label]))

    return patterns, label_map


class SpikingReservoir:
    """A fixed leaky-integrate-and-fire recurrent feature extractor."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        *,
        seed: int = 7,
        leak: float = 0.82,
        threshold: float = 1.0,
    ) -> None:
        rng = random.Random(seed)
        self.hidden_size = hidden_size
        self.leak = leak
        self.threshold = threshold
        self.input_weights = [
            [rng.uniform(-0.9, 0.9) for _ in range(input_size)]
            for _ in range(hidden_size)
        ]
        self.recurrent_weights = [
            [rng.uniform(-0.25, 0.25) for _ in range(hidden_size)]
            for _ in range(hidden_size)
        ]
        self.membrane = [0.0] * hidden_size

    def reset(self) -> None:
        self.membrane = [0.0] * self.hidden_size

    def run(self, spike_sequence: SequenceOfSpikes) -> tuple[Vector, SequenceOfSpikes]:
        """Run the LIF reservoir and return normalized spike counts."""

        self.reset()
        counts = [0.0] * self.hidden_size
        previous_spikes = [0.0] * self.hidden_size
        spike_history: SequenceOfSpikes = []

        for input_spikes in spike_sequence:
            next_spikes = [0.0] * self.hidden_size

            for neuron in range(self.hidden_size):
                input_current = dot(self.input_weights[neuron], input_spikes)
                recurrent_current = dot(
                    self.recurrent_weights[neuron],
                    previous_spikes,
                )
                self.membrane[neuron] = (
                    self.leak * self.membrane[neuron]
                    + input_current
                    + recurrent_current
                )
                if self.membrane[neuron] >= self.threshold:
                    next_spikes[neuron] = 1.0
                    self.membrane[neuron] -= self.threshold

            for neuron, spike in enumerate(next_spikes):
                counts[neuron] += spike
            previous_spikes = next_spikes
            spike_history.append(next_spikes)

        scale = max(1.0, float(len(spike_sequence)))
        return [count / scale for count in counts], spike_history

    def encode(self, spike_sequence: SequenceOfSpikes) -> Vector:
        counts, _ = self.run(spike_sequence)
        return counts

    def adapt(
        self,
        spike_sequence: SequenceOfSpikes,
        *,
        learning_rate: float = 0.002,
        target_rate: float = 0.12,
    ) -> None:
        """Apply bounded local Hebbian plasticity with homeostatic control."""

        _, spike_history = self.run(spike_sequence)
        for input_frame, output_frame in zip(spike_sequence, spike_history):
            for neuron, post_spike in enumerate(output_frame):
                activity_error = post_spike - target_rate
                for channel, pre_spike in enumerate(input_frame):
                    self.input_weights[neuron][channel] += (
                        learning_rate * activity_error * pre_spike
                    )
                self.input_weights[neuron] = [
                    max(-1.0, min(1.0, weight))
                    for weight in self.input_weights[neuron]
                ]


class EpisodicReplay:
    """Bounded memory for replaying representative past experiences."""

    def __init__(self, capacity: int = 128, *, seed: int = 7) -> None:
        if capacity < 0:
            raise ValueError("capacity must be non-negative")
        self._items: deque[Pattern] = deque(maxlen=capacity)
        self._rng = random.Random(seed)

    def add(self, pattern: Pattern) -> None:
        if self._items.maxlen:
            self._items.append(pattern)

    def sample(self, count: int) -> list[Pattern]:
        if count <= 0 or not self._items:
            return []
        return self._rng.sample(list(self._items), min(count, len(self._items)))

    def __len__(self) -> int:
        return len(self._items)


class ContinualSpikingClassifier:
    """A spiking reservoir with a trainable online readout.

    The reservoir is a stable, low-plasticity representation.  Only the readout
    changes during learning, which provides a simple first continual-learning
    architecture and makes forgetting measurable.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        classes: int,
        *,
        seed: int = 7,
        replay_capacity: int = 0,
        replay_per_update: int = 0,
        plasticity_rate: float = 0.0,
    ) -> None:
        self.reservoir = SpikingReservoir(
            input_size,
            hidden_size,
            seed=seed,
        )
        rng = random.Random(seed + 1)
        self.weights = [
            [rng.uniform(-0.05, 0.05) for _ in range(hidden_size)]
            for _ in range(classes)
        ]
        self.bias = [0.0] * classes
        self.replay = EpisodicReplay(replay_capacity, seed=seed + 2)
        self.replay_per_update = replay_per_update
        self.plasticity_rate = plasticity_rate

    def features(self, spikes: SequenceOfSpikes) -> Vector:
        return self.reservoir.encode(spikes)

    def predict(self, spikes: SequenceOfSpikes) -> int:
        features = self.features(spikes)
        scores = [
            dot(weights, features) + bias
            for weights, bias in zip(self.weights, self.bias)
        ]
        return max(range(len(scores)), key=scores.__getitem__)

    def learn(
        self,
        pattern: Pattern,
        *,
        learning_rate: float = 0.8,
    ) -> float:
        """Apply one local readout update and return cross-entropy loss."""

        self.replay.add(pattern)
        loss = self._update_readout(pattern, learning_rate=learning_rate)
        if self.plasticity_rate:
            self.reservoir.adapt(
                pattern.spikes,
                learning_rate=self.plasticity_rate,
            )
        for replay_pattern in self.replay.sample(self.replay_per_update):
            self._update_readout(replay_pattern, learning_rate=learning_rate * 0.5)
        return loss

    def _update_readout(
        self,
        pattern: Pattern,
        *,
        learning_rate: float,
    ) -> float:
        features = self.features(pattern.spikes)
        scores = [
            dot(weights, features) + bias
            for weights, bias in zip(self.weights, self.bias)
        ]
        probabilities = softmax(scores)
        loss = -math.log(max(probabilities[pattern.label], 1e-12))

        for output, probability in enumerate(probabilities):
            error = (1.0 if output == pattern.label else 0.0) - probability
            for feature, value in enumerate(features):
                self.weights[output][feature] += learning_rate * error * value
            self.bias[output] += learning_rate * error

        return loss


class DenseOnlineBaseline:
    """A conventional dense online classifier using flattened input frames."""

    def __init__(self, input_size: int, time_steps: int, classes: int) -> None:
        self.feature_count = input_size * time_steps
        self.weights = [
            [0.0] * self.feature_count for _ in range(classes)
        ]
        self.bias = [0.0] * classes

    def _features(self, spikes: SequenceOfSpikes) -> Vector:
        return [value for frame in spikes for value in frame]

    def predict(self, spikes: SequenceOfSpikes) -> int:
        features = self._features(spikes)
        scores = [
            dot(weights, features) + bias
            for weights, bias in zip(self.weights, self.bias)
        ]
        return max(range(len(scores)), key=scores.__getitem__)

    def learn(self, pattern: Pattern, *, learning_rate: float = 0.03) -> None:
        features = self._features(pattern.spikes)
        prediction = self.predict(pattern.spikes)
        if prediction == pattern.label:
            return
        for feature, value in enumerate(features):
            self.weights[pattern.label][feature] += learning_rate * value
            self.weights[prediction][feature] -= learning_rate * value
        self.bias[pattern.label] += learning_rate
        self.bias[prediction] -= learning_rate


def accuracy(model: object, dataset: Iterable[Pattern]) -> float:
    examples = list(dataset)
    if not examples:
        return 0.0
    correct = sum(model.predict(example.spikes) == example.label for example in examples)
    return correct / len(examples)


def train_and_report(
    *,
    epochs: int = 12,
    samples_per_class: int = 30,
    hidden_size: int = 48,
    seed: int = 7,
    replay_capacity: int = 0,
    replay_per_update: int = 0,
    plasticity_rate: float = 0.0,
) -> None:
    classes = 3
    train = make_dataset(
        samples_per_class=samples_per_class,
        classes=classes,
        seed=seed,
    )
    test = make_dataset(
        samples_per_class=20,
        classes=classes,
        seed=seed + 100,
    )
    snn = ContinualSpikingClassifier(
        12,
        hidden_size,
        classes,
        seed=seed,
        replay_capacity=replay_capacity,
        replay_per_update=replay_per_update,
        plasticity_rate=plasticity_rate,
    )
    dense = DenseOnlineBaseline(12, 24, classes)

    for epoch in range(epochs):
        for pattern in train:
            snn.learn(pattern)
            dense.learn(pattern)
        if epoch in (0, epochs - 1):
            print(
                f"epoch={epoch + 1:02d} "
                f"snn_accuracy={accuracy(snn, test):.3f} "
                f"dense_accuracy={accuracy(dense, test):.3f}"
            )

    print("\nSequential retention check:")
    task_a = [example for example in test if example.label < 2]
    task_b = [example for example in test if example.label == 2]
    print(f"task_a_accuracy={accuracy(snn, task_a):.3f}")
    print(f"task_b_accuracy={accuracy(snn, task_b):.3f}")


def sequential_retention_report(
    *,
    samples_per_class: int = 20,
    hidden_size: int = 48,
    replay_capacity: int = 0,
    replay_per_update: int = 0,
    seed: int = 7,
) -> None:
    """Train on disjoint tasks and report retention after each task."""

    task_a = make_dataset(
        samples_per_class=samples_per_class,
        classes=4,
        labels=(0, 1),
        seed=seed,
    )
    task_b = make_dataset(
        samples_per_class=samples_per_class,
        classes=4,
        labels=(2, 3),
        seed=seed + 1,
    )
    test_a = make_dataset(
        samples_per_class=10,
        classes=4,
        labels=(0, 1),
        seed=seed + 10,
    )
    test_b = make_dataset(
        samples_per_class=10,
        classes=4,
        labels=(2, 3),
        seed=seed + 11,
    )
    model = ContinualSpikingClassifier(
        12,
        hidden_size,
        4,
        seed=seed,
        replay_capacity=replay_capacity,
        replay_per_update=replay_per_update,
    )

    for pattern in task_a:
        model.learn(pattern)
    task_a_before = accuracy(model, test_a)
    for pattern in task_b:
        model.learn(pattern)

    task_a_after = accuracy(model, test_a)
    task_b_after = accuracy(model, test_b)
    print("\nSequential retention report:")
    print(f"task_a_before={task_a_before:.3f}")
    print(f"task_a_after={task_a_after:.3f}")
    print(f"task_b_after={task_b_after:.3f}")
    print(f"task_a_forgetting={task_a_before - task_a_after:+.3f}")


def train_sensor_csv(
    path: str | Path,
    *,
    epochs: int = 12,
    hidden_size: int = 48,
    replay_capacity: int = 128,
    replay_per_update: int = 4,
    seed: int = 7,
) -> None:
    """Train and evaluate the SNN on labeled sensor sequences from CSV."""

    patterns, label_map = load_sensor_csv(path)
    if len(patterns) < 2:
        raise ValueError("CSV training requires at least two sequences")
    rng = random.Random(seed)
    shuffled = patterns[:]
    rng.shuffle(shuffled)
    split = max(1, int(len(shuffled) * 0.8))
    split = min(split, len(shuffled) - 1)
    train = shuffled[:split]
    test = shuffled[split:]
    input_size = len(train[0].spikes[0])
    model = ContinualSpikingClassifier(
        input_size,
        hidden_size,
        len(label_map),
        seed=seed,
        replay_capacity=replay_capacity,
        replay_per_update=replay_per_update,
    )

    for epoch in range(epochs):
        rng.shuffle(train)
        for pattern in train:
            model.learn(pattern)
        if epoch in (0, epochs - 1):
            print(f"epoch={epoch + 1:02d} sensor_accuracy={accuracy(model, test):.3f}")

    readable_labels = {index: label for label, index in label_map.items()}
    print(f"loaded_sequences={len(patterns)}")
    print(f"train_sequences={len(train)}")
    print(f"test_sequences={len(test)}")
    print(f"labels={readable_labels}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        help="Train on labeled temporal sensor sequences instead of synthetic data.",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--hidden", type=int, default=48)
    parser.add_argument("--replay-capacity", type=int, default=0)
    parser.add_argument("--replay-per-update", type=int, default=0)
    parser.add_argument(
        "--plasticity-rate",
        type=float,
        default=0.0,
        help="Enable bounded input-synapse plasticity when greater than zero.",
    )
    parser.add_argument(
        "--sequential-demo",
        action="store_true",
        help="Also run disjoint-task retention evaluation.",
    )
    args = parser.parse_args()
    if args.csv:
        train_sensor_csv(
            args.csv,
            epochs=args.epochs,
            hidden_size=args.hidden,
            replay_capacity=args.replay_capacity,
            replay_per_update=args.replay_per_update,
        )
    else:
        train_and_report(
            epochs=args.epochs,
            samples_per_class=args.samples,
            hidden_size=args.hidden,
            replay_capacity=args.replay_capacity,
            replay_per_update=args.replay_per_update,
            plasticity_rate=args.plasticity_rate,
        )
        if args.sequential_demo:
            sequential_retention_report(
            samples_per_class=args.samples,
            hidden_size=args.hidden,
            replay_capacity=args.replay_capacity,
            replay_per_update=args.replay_per_update,
            )
