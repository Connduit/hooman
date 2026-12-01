"""Ground word events in a small vocabulary of action and world signals."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Signal:
    kind: str
    value: str = ""


@dataclass(frozen=True)
class Move:
    item: str
    source: str
    destination: str


class GroundedLanguage:
    """Learn token-to-signal connections and bind signals in sequence."""

    SEQUENCE = ("move", "object", "from", "location", "to", "location")

    def __init__(self, memory_ms: int = 1000):
        if memory_ms <= 0:
            raise ValueError("memory_ms must be positive")
        self.memory_ms = memory_ms
        self.synapses: dict[str, dict[Signal, float]] = {}

    def observe(self, words: Sequence[str], signals: Sequence[Signal]) -> None:
        """Learn from synchronized word events and teacher-provided signals."""
        if len(words) != len(signals):
            raise ValueError("each word needs an aligned teaching signal")

        for word, signal in zip(words, signals):
            weights = self.synapses.setdefault(word.casefold(), {})
            weight = weights.get(signal, 0.0)
            weights[signal] = weight + 0.5 * (1.0 - weight)

    def _activate(self, word: str) -> Signal | None:
        weights = self.synapses.get(word.casefold(), {})
        candidates = sorted(weights, key=weights.__getitem__, reverse=True)
        if not candidates:
            return None
        winner = candidates[0]
        if len(candidates) > 1 and weights[winner] - weights[candidates[1]] < 0.1:
            return None
        return winner

    def interpret(self, events: Iterable[tuple[int, str]]) -> Move | None:
        """Consume timestamped words and emit a move after a complete instruction."""
        bindings: list[str] = []
        previous_ms = -1
        started_ms = None

        for time_ms, word in events:
            if time_ms <= previous_ms:
                raise ValueError("word times must be nonnegative and increasing")
            previous_ms = time_ms
            signal = self._activate(word)
            if signal is None:
                return None
            if started_ms is not None and time_ms - started_ms > self.memory_ms:
                return None
            if signal.kind == "skip":
                continue
            if len(bindings) == len(self.SEQUENCE) or signal.kind != self.SEQUENCE[len(bindings)]:
                return None
            if started_ms is None:
                started_ms = time_ms
            bindings.append(signal.value)

        if len(bindings) != len(self.SEQUENCE):
            return None
        return Move(item=bindings[1], source=bindings[3], destination=bindings[5])
