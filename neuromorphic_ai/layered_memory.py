"""Layered memory for a continually learning neuromorphic agent.

The layers deliberately have different plasticity:

* StableKnowledge is loaded once and never overwritten.
* AdaptiveMemory updates confidence-weighted facts.
* EpisodicMemory keeps recent experiences in a bounded store.
* ExternalMemory retrieves relevant documents without changing model weights.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from typing import Iterable


def terms(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


@dataclass(frozen=True)
class MemoryResult:
    source: str
    text: str
    score: float


@dataclass
class AdaptiveFact:
    value: str
    confidence: float
    updates: int = 1


@dataclass(frozen=True)
class Episode:
    text: str
    importance: float


class StableKnowledge:
    """Foundational knowledge that is protected from online updates."""

    def __init__(self, facts: dict[str, str] | None = None) -> None:
        self._facts = dict(facts or {})

    def add(self, key: str, value: str) -> None:
        if key in self._facts:
            raise ValueError(f"stable fact already exists: {key}")
        self._facts[key] = value

    def search(self, query: str) -> list[MemoryResult]:
        query_terms = terms(query)
        results = []
        for key, value in self._facts.items():
            overlap = len(query_terms & terms(f"{key} {value}"))
            if overlap:
                results.append(MemoryResult("stable", f"{key}: {value}", overlap))
        return sorted(results, key=lambda result: result.score, reverse=True)


class AdaptiveMemory:
    """Confidence-aware memory for facts that can change over time."""

    def __init__(self) -> None:
        self._facts: dict[str, AdaptiveFact] = {}

    def learn(self, key: str, value: str, *, confidence: float = 0.6) -> None:
        confidence = max(0.0, min(1.0, confidence))
        existing = self._facts.get(key)
        if existing is None or confidence >= existing.confidence:
            self._facts[key] = AdaptiveFact(value, confidence)
        else:
            existing.confidence = (existing.confidence + confidence) / 2.0
        if existing is not None:
            self._facts[key].updates += 1

    def search(self, query: str) -> list[MemoryResult]:
        query_terms = terms(query)
        results = []
        for key, fact in self._facts.items():
            overlap = len(query_terms & terms(f"{key} {fact.value}"))
            if overlap:
                results.append(
                    MemoryResult(
                        "adaptive",
                        f"{key}: {fact.value} (confidence={fact.confidence:.2f})",
                        overlap * fact.confidence,
                    )
                )
        return sorted(results, key=lambda result: result.score, reverse=True)


class EpisodicMemory:
    """Recent experience buffer used for recall and later consolidation."""

    def __init__(self, capacity: int = 256) -> None:
        if capacity <= 0:
            raise ValueError("episodic capacity must be positive")
        self._episodes: deque[Episode] = deque(maxlen=capacity)

    def remember(self, text: str, *, importance: float = 0.5) -> None:
        self._episodes.append(Episode(text, max(0.0, min(1.0, importance))))

    def search(self, query: str) -> list[MemoryResult]:
        query_terms = terms(query)
        results = []
        for episode in self._episodes:
            overlap = len(query_terms & terms(episode.text))
            if overlap:
                results.append(
                    MemoryResult(
                        "episodic",
                        episode.text,
                        overlap + episode.importance,
                    )
                )
        return sorted(results, key=lambda result: result.score, reverse=True)

    def important(self, threshold: float = 0.8) -> Iterable[Episode]:
        return (episode for episode in self._episodes if episode.importance >= threshold)

    def __len__(self) -> int:
        return len(self._episodes)


@dataclass(frozen=True)
class Document:
    title: str
    text: str


class ExternalMemory:
    """A lightweight retrieval layer for documents and sensor reports."""

    def __init__(self, documents: Iterable[Document] = ()) -> None:
        self._documents = list(documents)

    def add(self, title: str, text: str) -> None:
        self._documents.append(Document(title, text))

    def search(self, query: str, *, limit: int = 3) -> list[MemoryResult]:
        query_terms = terms(query)
        scored = []
        for document in self._documents:
            overlap = len(query_terms & terms(f"{document.title} {document.text}"))
            if overlap:
                scored.append(
                    MemoryResult("external", f"{document.title}: {document.text}", overlap)
                )
        return sorted(scored, key=lambda result: result.score, reverse=True)[:limit]


class LayeredMemory:
    """Coordinates all memory layers and supports selective consolidation."""

    def __init__(
        self,
        *,
        stable: StableKnowledge | None = None,
        adaptive: AdaptiveMemory | None = None,
        episodic: EpisodicMemory | None = None,
        external: ExternalMemory | None = None,
    ) -> None:
        self.stable = stable or StableKnowledge()
        self.adaptive = adaptive or AdaptiveMemory()
        self.episodic = episodic or EpisodicMemory()
        self.external = external or ExternalMemory()

    def remember(self, text: str, *, importance: float = 0.5) -> None:
        self.episodic.remember(text, importance=importance)

    def retrieve(self, query: str, *, limit: int = 8) -> list[MemoryResult]:
        results = (
            self.stable.search(query)
            + self.adaptive.search(query)
            + self.episodic.search(query)
            + self.external.search(query)
        )
        return sorted(results, key=lambda result: result.score, reverse=True)[:limit]

    def consolidate(self, *, threshold: float = 0.8) -> int:
        """Promote important episodes into adaptive memory using a simple key."""

        promoted = 0
        for episode in self.episodic.important(threshold):
            words = sorted(terms(episode.text))
            if words:
                self.adaptive.learn(" ".join(words[:3]), episode.text, confidence=episode.importance)
                promoted += 1
        return promoted
