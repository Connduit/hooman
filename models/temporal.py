"""Trainable event detector with leaky per-channel state."""

import math
from collections.abc import Iterable, Iterator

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
                score = sum(
                    weight * feature
                    for weight, feature in zip(self.weights[channel], features)
                )
                probability = 0.5 * (1.0 + math.tanh(score / 2.0))
                error = probability - target
                for index, feature in enumerate(features):
                    gradients[channel][index] += error * feature
            for channel, weights in self.weights.items():
                if counts[channel]:
                    for index, gradient in enumerate(gradients[channel]):
                        weights[index] -= 2.0 * gradient / counts[channel]

    def predict(self, events: Iterable[Event]) -> list[int]:
        spikes = []
        for event, features in self.features(events):
            score = sum(
                weight * feature
                for weight, feature in zip(self.weights[event.channel], features)
            )
            if score >= 0:
                spikes.append(event.time_ms)
        return spikes
