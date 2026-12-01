"""Sparse candidate ranking with verifier-gated local weight updates."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Generic, TypeVar

Value = TypeVar("Value")


@dataclass(frozen=True)
class Candidate(Generic[Value]):
    value: Value
    cues: tuple[str, ...]


@dataclass(frozen=True)
class SearchResult(Generic[Value]):
    choice: Candidate[Value] | None
    attempts: int


class Competition:
    """Retrieve cue strengths, try the strongest candidates, and use feedback."""

    def __init__(self):
        self.weights: dict[str, float] = {}

    def search(
        self,
        candidates: Iterable[Candidate[Value]],
        verify: Callable[[Value], bool],
        *,
        budget: int,
        learn: bool = True,
    ) -> SearchResult[Value]:
        if budget < 0:
            raise ValueError("budget must be nonnegative")
        pending = list(candidates)
        attempts = 0
        while pending and attempts < budget:
            best = max(
                range(len(pending)),
                key=lambda index: sum(self.weights.get(cue, 0.0) for cue in pending[index].cues),
            )
            candidate = pending.pop(best)
            accepted = verify(candidate.value)
            attempts += 1
            if learn:
                reward = 1.0 if accepted else -1.0
                for cue in candidate.cues:
                    weight = self.weights.get(cue, 0.0)
                    self.weights[cue] = weight + 0.1 * (reward - weight)
            if accepted:
                return SearchResult(candidate, attempts)
        return SearchResult(None, attempts)
