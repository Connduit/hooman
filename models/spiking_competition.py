"""Fixed-weight selection by leaky integration and shared inhibition."""

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

from models.competition import Candidate, SearchResult, Value


@dataclass
class SpikeActivity:
    cue_spikes: int = 0
    synaptic_deliveries: int = 0
    candidate_spikes: int = 0
    inhibitory_spikes: int = 0
    simulated_ms: int = 0


class SpikingCompetition:
    """Race candidate units to threshold on fresh cue bursts each attempt."""

    BURST_MS = (0, 5, 10)
    TAU_MS = 15.0
    THRESHOLD = 0.6
    DEFAULT_WEIGHT = 0.3

    def __init__(self, weights: Mapping[str, float] | None = None):
        self.weights = dict(weights or {})
        if any(not math.isfinite(weight) or not 0 <= weight <= 1 for weight in self.weights.values()):
            raise ValueError("cue weights must be finite and between zero and one")
        self.activity = SpikeActivity()

    def _race(self, candidates: Sequence[Candidate[Value]]) -> int | None:
        routes: dict[str, list[int]] = {}
        for index, candidate in enumerate(candidates):
            for cue in dict.fromkeys(candidate.cues):
                routes.setdefault(cue, []).append(index)
        if not routes:
            return None

        voltage = [0.0] * len(candidates)
        previous_ms = 0
        for time_ms in self.BURST_MS:
            decay = math.exp(-(time_ms - previous_ms) / self.TAU_MS)
            voltage = [value * decay for value in voltage]
            previous_ms = time_ms
            for cue, destinations in routes.items():
                weight = self.weights.get(cue, self.DEFAULT_WEIGHT)
                self.activity.cue_spikes += 1
                self.activity.synaptic_deliveries += len(destinations)
                for index in destinations:
                    voltage[index] += weight

            # The first spike activates shared inhibition for the rest of this
            # decision. Same-tick spikes are resolved in candidate input order.
            winner = None
            inhibited = False
            for index, value in enumerate(voltage):
                if value >= self.THRESHOLD and not inhibited:
                    winner = index
                    self.activity.candidate_spikes += 1
                    inhibited = True
                    self.activity.inhibitory_spikes += 1
            if winner is not None:
                self.activity.simulated_ms += time_ms
                return winner

        self.activity.simulated_ms += self.BURST_MS[-1]
        return None

    def search(
        self,
        candidates: Iterable[Candidate[Value]],
        verify: Callable[[Value], bool],
        *,
        budget: int,
    ) -> SearchResult[Value]:
        if budget < 0:
            raise ValueError("budget must be nonnegative")
        self.activity = SpikeActivity()
        pending = list(candidates)
        attempts = 0
        while pending and attempts < budget:
            winner = self._race(pending)
            if winner is None:
                break
            candidate = pending.pop(winner)
            attempts += 1
            if verify(candidate.value):
                return SearchResult(candidate, attempts)
        return SearchResult(None, attempts)
