"""Burst-driven word recognition and recurrent role binding."""

import math
from collections.abc import Iterable, Iterator, Sequence

from models.language import Move, Signal


class SpikingLanguage:
    """Learn word synapses and role transitions from aligned demonstrations."""

    BURST_OFFSETS_MS = (0, 5, 10)
    MEMBRANE_TAU_MS = 15.0
    ROLE_TAU_MS = 500.0
    MIN_ROLE_ACTIVITY = 0.2
    WORD_THRESHOLD = 0.65
    WORD_MARGIN = 0.1

    def __init__(self):
        self.synapses: dict[str, dict[Signal, float]] = {}
        self.transitions: dict[tuple[str, str], str] = {}

    @classmethod
    def burst(cls, time_ms: int, word: str) -> Iterator[tuple[int, str]]:
        for offset in cls.BURST_OFFSETS_MS:
            yield time_ms + offset, word.casefold()

    def observe(self, words: Sequence[str], signals: Sequence[Signal]) -> None:
        """Use a teaching signal to reinforce recently active input synapses."""
        if len(words) != len(signals):
            raise ValueError("each word needs an aligned teaching signal")
        previous = "start"
        learned = {}
        for signal in signals:
            if signal.kind == "skip":
                continue
            role = signal.kind
            if signal.kind == "location" and previous in ("from", "to"):
                role = "source" if previous == "from" else "destination"
            learned[previous, signal.kind] = role
            previous = "start" if role == "continue" else role
        self.transitions.update(learned)

        for word, signal in zip(words, signals):
            # The teaching signal arrives at the end of the word burst.
            spikes = tuple(self.burst(0, word))
            final_ms = spikes[-1][0]
            eligibility = sum(
                math.exp(-(final_ms - time_ms) / self.MEMBRANE_TAU_MS)
                for time_ms, _ in spikes
            ) / len(spikes)
            weights = self.synapses.setdefault(spikes[0][1], {})
            weight = weights.get(signal, 0.0)
            weights[signal] = weight + 0.7 * eligibility * (1.0 - weight)

    def _word_spike(self, spikes: Sequence[tuple[int, str]]) -> Signal | None:
        voltage: dict[Signal, float] = {}
        previous_ms = spikes[0][0]
        for time_ms, channel in spikes:
            decay = math.exp(-(time_ms - previous_ms) / self.MEMBRANE_TAU_MS)
            previous_ms = time_ms
            for signal, weight in self.synapses.get(channel, {}).items():
                voltage[signal] = voltage.get(signal, 0.0) * decay + weight

        # Read out at burst end. Competing populations suppress ambiguous outputs.
        candidates = sorted(voltage, key=voltage.__getitem__, reverse=True)
        if not candidates:
            return None
        winner = candidates[0]
        runner_up = voltage[candidates[1]] if len(candidates) > 1 else 0.0
        if voltage[winner] < self.WORD_THRESHOLD or voltage[winner] - runner_up < self.WORD_MARGIN:
            return None
        return winner

    def _active(self, age_ms: int) -> bool:
        return math.exp(-age_ms / self.ROLE_TAU_MS) >= self.MIN_ROLE_ACTIVITY

    def _read_move(self, bindings: dict[str, tuple[str, int]], time_ms: int) -> Move | None:
        required = ("object", "source", "destination")
        if not all(
            name in bindings and self._active(time_ms - bindings[name][1])
            for name in required
        ):
            return None
        return Move(*(bindings[name][0] for name in required))

    def interpret(self, events: Iterable[tuple[int, str]]) -> Move | None:
        """Decode one action for callers using the original command interface."""
        moves = self.interpret_sequence(events)
        return moves[0] if moves is not None and len(moves) == 1 else None

    def interpret_sequence(self, events: Iterable[tuple[int, str]]) -> list[Move] | None:
        """Decode all clauses, or abstain if any clause is invalid or incomplete."""
        role = "start"
        role_time_ms = None
        previous_end_ms = -1
        bindings: dict[str, tuple[str, int]] = {}
        moves: list[Move] = []

        for start_ms, word in events:
            if start_ms <= previous_end_ms:
                raise ValueError("word bursts must have nonnegative, nonoverlapping times")
            spikes = tuple(self.burst(start_ms, word))
            previous_end_ms = spikes[-1][0]
            signal = self._word_spike(spikes)
            if signal is None:
                return None
            if role_time_ms is not None and not self._active(previous_end_ms - role_time_ms):
                return None
            if signal.kind == "skip":
                continue
            next_role = self.transitions.get((role, signal.kind))
            if next_role is None:
                return None

            role_time_ms = previous_end_ms
            if next_role == "continue":
                if role != "destination":
                    return None
                move = self._read_move(bindings, previous_end_ms)
                if move is None:
                    return None
                moves.append(move)
                bindings.clear()
                role = "start"
            else:
                role = next_role
                bindings[role] = (signal.value, role_time_ms)

        if role != "destination":
            return None
        move = self._read_move(bindings, previous_end_ms)
        if move is None:
            return None
        moves.append(move)
        return moves
