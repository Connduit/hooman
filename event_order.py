"""Train and evaluate a small spiking detector on synthetic event pairs."""

import math
import random
from collections.abc import Iterator
from dataclasses import dataclass

WINDOW_MS = 20
TAU_MS = 20.0


@dataclass(frozen=True)
class Event:
    time_ms: int
    channel: str


@dataclass(frozen=True)
class Trial:
    events: tuple[Event, ...]
    target_time_ms: int | None


def make_trials(count: int, seed: int, onset_ms: range) -> list[Trial]:
    """Balance targets, reversed pairs, and A-B pairs outside the window."""
    random_source = random.Random(seed)
    trials = []
    for _ in range(count):
        start = random_source.choice(onset_ms)
        short_gap = random_source.randint(1, WINDOW_MS)
        long_gap = random_source.randint(WINDOW_MS + 1, 3 * WINDOW_MS)
        trials.extend([
            Trial((Event(start, "A"), Event(start + short_gap, "B")), start + short_gap),
            Trial((Event(start, "B"), Event(start + short_gap, "A")), None),
            Trial((Event(start, "A"), Event(start + long_gap, "B")), None),
            Trial((Event(start, "B"), Event(start + long_gap, "A")), None),
        ])
    random_source.shuffle(trials)
    return trials


def timestamp_detection(events: tuple[Event, ...]) -> int | None:
    last_a = None
    for event in events:
        if event.channel == "A":
            last_a = event.time_ms
        elif last_a is not None and 0 < event.time_ms - last_a <= WINDOW_MS:
            return event.time_ms
    return None


def readout_inputs(events: tuple[Event, ...]) -> Iterator[tuple[int, float]]:
    """Yield the A neuron's leaky trace when an input spike arrives on B."""
    voltage = 0.0
    last_time = 0
    for event in events:
        elapsed = event.time_ms - last_time
        voltage *= math.exp(-elapsed / TAU_MS)
        last_time = event.time_ms
        if event.channel == "A":
            voltage = 1.0
        elif event.channel == "B":
            yield event.time_ms, voltage


@dataclass(frozen=True)
class Readout:
    weight: float
    bias: float

    def detect(self, events: tuple[Event, ...]) -> int | None:
        for time_ms, voltage in readout_inputs(events):
            if self.weight * voltage + self.bias >= 0:
                return time_ms
        return None


def train(trials: list[Trial]) -> Readout:
    # Fit the B-gated output threshold with weighted logistic loss.
    samples = [
        (voltage, time_ms == trial.target_time_ms)
        for trial in trials
        for time_ms, voltage in readout_inputs(trial.events)
    ]
    weight = 0.0
    bias = 0.0
    for _ in range(6000):
        weight_gradient = 0.0
        bias_gradient = 0.0
        for voltage, target in samples:
            score = weight * voltage + bias
            probability = 0.5 * (1.0 + math.tanh(score / 2.0))
            error = (probability - target) * (3 if target else 1)
            weight_gradient += error * voltage
            bias_gradient += error
        weight -= 2.0 * weight_gradient / len(samples)
        bias -= 2.0 * bias_gradient / len(samples)
    return Readout(weight, bias)


def main() -> None:
    training = make_trials(120, seed=1, onset_ms=range(100))
    held_out = make_trials(120, seed=2, onset_ms=range(100, 200))
    fixed = Readout(weight=1.0, bias=-math.exp(-WINDOW_MS / TAU_MS))
    learned = train(training)
    print(f"Training trials: {len(training)} | Held-out trials: {len(held_out)}")
    print(f"Learned readout: weight={learned.weight:.3f}, bias={learned.bias:.3f}")
    target_count = sum(trial.target_time_ms is not None for trial in held_out)
    negative_count = len(held_out) - target_count
    for name, detect in (
        ("Timestamp rule", timestamp_detection),
        ("Fixed spiking readout", fixed.detect),
        ("Learned spiking readout", learned.detect),
    ):
        predictions = [detect(trial.events) for trial in held_out]
        misses = sum(
            trial.target_time_ms is not None and prediction != trial.target_time_ms
            for trial, prediction in zip(held_out, predictions)
        )
        false_alarms = sum(
            prediction is not None and prediction != trial.target_time_ms
            for trial, prediction in zip(held_out, predictions)
        )
        print(
            f"{name}: {misses}/{target_count} missed targets, "
            f"{false_alarms}/{negative_count} false alarms"
        )


if __name__ == "__main__":
    main()
