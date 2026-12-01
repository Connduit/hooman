"""Trainable event detector with leaky per-channel state."""

import json
import math
import tempfile
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from event_order import Event


class TemporalDetector:
    """Learn which combinations of current and recent channels predict a spike."""

    def __init__(self, channels: tuple[str, ...], tau_ms: float = 20.0):
        if not channels or len(set(channels)) != len(channels):
            raise ValueError("channels must be nonempty and unique")
        if not math.isfinite(tau_ms) or tau_ms <= 0:
            raise ValueError("tau_ms must be finite and positive")
        self.channels = channels
        self.tau_ms = tau_ms
        self.weights = {channel: [0.0] * (len(channels) + 1) for channel in channels}

    def features(self, events: Iterable[Event]) -> Iterator[tuple[Event, list[float]]]:
        last_seen: dict[str, int] = {}
        last_time = -1
        for event in events:
            if event.channel not in self.weights:
                raise ValueError(f"unknown event channel {event.channel!r}")
            if event.time_ms <= last_time:
                raise ValueError("events must have nonnegative, strictly increasing times")
            last_time = event.time_ms
            features = [1.0]
            for channel in self.channels:
                previous = last_seen.get(channel)
                features.append(
                    0.0 if previous is None
                    else math.exp(-(event.time_ms - previous) / self.tau_ms)
                )
            yield event, features
            last_seen[event.channel] = event.time_ms

    def _score(self, channel: str, features: list[float]) -> float:
        return sum(weight * feature for weight, feature in zip(self.weights[channel], features))

    @staticmethod
    def _error(score: float, target: bool) -> float:
        return 0.5 * (1.0 + math.tanh(score / 2.0)) - target

    def fit(self, streams: Iterable[tuple[list[Event], set[int]]], epochs: int = 400) -> None:
        samples = [
            (event.channel, features, event.time_ms in targets)
            for events, targets in streams
            for event, features in self.features(events)
        ]
        if not samples:
            raise ValueError("training requires at least one event")
        counts = {channel: 0 for channel in self.channels}
        for channel, _, _ in samples:
            counts[channel] += 1

        for _ in range(epochs):
            gradients = {
                channel: [0.0] * len(weights) for channel, weights in self.weights.items()
            }
            for channel, features, target in samples:
                error = self._error(self._score(channel, features), target)
                for index, feature in enumerate(features):
                    gradients[channel][index] += error * feature
            for channel, weights in self.weights.items():
                if counts[channel]:
                    for index, gradient in enumerate(gradients[channel]):
                        weights[index] -= 2.0 * gradient / counts[channel]

    def predict(self, events: Iterable[Event]) -> list[int]:
        spikes = []
        for event, features in self.features(events):
            if self._score(event.channel, features) >= 0:
                spikes.append(event.time_ms)
        return spikes


    def adapt(
        self,
        events: Iterable[Event],
        feedback: Callable[[Event], bool | None],
        learning_rate: float = 0.5,
    ) -> Iterator[tuple[Event, bool]]:
        """Yield each prediction, then apply feedback when iteration resumes."""
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        for event, features in self.features(events):
            score = self._score(event.channel, features)
            yield event, score >= 0
            target = feedback(event)
            if target is not None:
                error = self._error(score, target)
                weights = self.weights[event.channel]
                for index, feature in enumerate(features):
                    weights[index] -= learning_rate * error * feature

    def save(self, path: Path) -> None:
        """Atomically replace a checkpoint with the current learned parameters."""
        checkpoint = {
            "version": 1,
            "channels": self.channels,
            "tau_ms": self.tau_ms,
            "weights": self.weights,
        }
        with tempfile.NamedTemporaryFile(
            dir=path.parent, mode="w", encoding="utf-8", delete=False
        ) as file:
            temporary = Path(file.name)
            try:
                json.dump(checkpoint, file, allow_nan=False)
                file.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path) -> "TemporalDetector":
        """Restore learned parameters. Each new stream starts with empty traces."""
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("unsupported checkpoint version")
        channels = data.get("channels")
        tau_ms = data.get("tau_ms")
        weights = data.get("weights")
        if not isinstance(channels, list) or not all(isinstance(c, str) for c in channels):
            raise ValueError("invalid checkpoint channels")
        if type(tau_ms) not in (int, float):
            raise ValueError("invalid checkpoint time constant")
        detector = cls(tuple(channels), tau_ms)
        if not isinstance(weights, dict) or weights.keys() != detector.weights.keys():
            raise ValueError("invalid checkpoint weight channels")
        for row in weights.values():
            if not isinstance(row, list) or len(row) != len(channels) + 1:
                raise ValueError("invalid checkpoint weight dimensions")
            if not all(type(value) in (int, float) and math.isfinite(value) for value in row):
                raise ValueError("invalid checkpoint weight")
        detector.weights = weights
        return detector
